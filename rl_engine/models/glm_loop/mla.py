# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict GLM-5.4 MLA Q/KV norm + interleaved RoPE path (RFC #1388 row 14).

This module implements the row-14 contract on top of the strict primitives:

* low-rank Q/KV RMSNorm (full latent width, FP32 arithmetic, one cast)
* QK split 192 (nope) + 64 (RoPE), V 256
* GPT-J interleaved RoPE with arbitrary position offsets
* cached vs reconstructed KV comparison
* a separate DSA indexer rotation entry point (see ``rope.py``)

Projection GEMM and RMSNorm are integration points for rows 13/12. The
``strict_linear`` / ``strict_rmsnorm`` helpers below are the explicit
reference path used until those rows land; they never silently switch to a
different kernel.
"""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import GlmMlaConfig, GlmMlaWeights
from .rope import apply_interleaved_rope

# ``torch.set_float32_matmul_precision`` is process-global, not thread-local.
# Serialize the set/matmul/restore window so concurrent strict_linear callers
# cannot observe or restore each other's precision setting. Other threads in
# the process still see the temporary "highest" setting; callers must not
# mutate process-wide precision concurrently with strict_linear.
_STRICT_LINEAR_LOCK = threading.Lock()


def strict_linear(x: Tensor, weight: Tensor, *, out_dtype: torch.dtype | None = None) -> Tensor:
    """Reference projection GEMM in FP32 with one final cast (row 13 hook).

    The FP32 arithmetic is pinned against the process environment: autocast
    is disabled (a BF16 autocast region would otherwise downcast every FP32
    output) and the matmul precision policy is forced to ``"highest"`` so a
    global TF32 setting cannot leak in (matching ``_mm_strict_fp32`` in
    ``rl_engine/models/deepseek_v4/lora.py`` on main).

    ``float32_matmul_precision`` is process-global, so strict_linear callers
    are serialized by a lock and the restore is skipped if another thread
    changed the setting during the window. Do not mutate process-wide matmul
    precision concurrently with strict_linear calls.
    """
    if x.dim() != 2:
        raise ValueError(f"strict_linear expects 2-D input [T, in], got {tuple(x.shape)}")
    if weight.dim() != 2:
        raise ValueError(f"strict_linear expects 2-D weight [out, in], got {tuple(weight.shape)}")
    if x.shape[1] != weight.shape[1]:
        raise ValueError(
            f"strict_linear inner dimension mismatch: x {tuple(x.shape)} vs weight "
            f"{tuple(weight.shape)}"
        )
    if x.device != weight.device:
        raise ValueError(
            f"strict_linear device mismatch: x on {x.device}, weight on {weight.device}"
        )
    target = x.dtype if out_dtype is None else out_dtype
    with _STRICT_LINEAR_LOCK:
        prev = torch.get_float32_matmul_precision()
        changed = prev != "highest"
        if changed:
            torch.set_float32_matmul_precision("highest")
        try:
            with torch.autocast(device_type=x.device.type, enabled=False):
                y = torch.matmul(x.float(), weight.float().t())
        finally:
            if changed and torch.get_float32_matmul_precision() == "highest":
                torch.set_float32_matmul_precision(prev)
    return y.to(target)


def strict_rmsnorm(
    x: Tensor,
    weight: Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Reference RMSNorm over the last dimension in FP32 with one final cast (row 12 hook)."""
    if x.dim() < 1:
        raise ValueError("strict_rmsnorm expects at least a 1-D tensor")
    if weight.dim() != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError(f"RMSNorm weight must be [{x.shape[-1]}], got {tuple(weight.shape)}")
    if x.device != weight.device:
        raise ValueError(f"RMSNorm device mismatch: x on {x.device}, weight on {weight.device}")
    if not isinstance(eps, (int, float)) or eps < 0:
        raise ValueError(f"RMSNorm eps must be non-negative, got {eps!r}")
    x32 = x.float()
    var = (x32 * x32).mean(dim=-1, keepdim=True)
    y = x32 * torch.rsqrt(var + float(eps))
    y = y * weight.float()
    target = x.dtype if out_dtype is None else out_dtype
    return y.to(target)


@dataclass
class MlaQ:
    q_nope: Tensor  # [T, H, qk_nope]
    q_rope: Tensor  # [T, H, qk_rope], rotated
    q_latent: Tensor  # [T, q_lora_rank], before norm
    q_norm: Tensor  # [T, q_lora_rank], after norm


@dataclass
class MlaKV:
    k_nope: Tensor  # [T, H, qk_nope]
    k_rope: Tensor  # [T, 1, qk_rope], rotated and shared across heads
    v: Tensor  # [T, H, v_head_dim], not rotated
    kv_latent: Tensor  # [T, kv_lora_rank], after norm
    k_rope_raw: Tensor  # [T, qk_rope], before rotation
    positions: Tensor  # [T]


@dataclass
class MlaQKV:
    q_nope: Tensor
    q_rope: Tensor
    k_nope: Tensor
    k_rope: Tensor
    v: Tensor
    q_latent: Tensor
    q_norm: Tensor
    kv_latent: Tensor
    k_rope_raw: Tensor
    positions: Tensor


@dataclass
class MlaKVCache:
    """KV cache snapshot supporting both latent and expanded representations."""

    positions: Tensor  # [T]
    kv_latent: Tensor  # [T, kv_lora_rank], normed
    k_rope_raw: Tensor  # [T, qk_rope], pre-rotation
    k_nope: Tensor | None = None
    k_rope: Tensor | None = None
    v: Tensor | None = None
    store_expanded: bool = False
    # Snapshot of the explicit RoPE table rows at cache.positions used to
    # build the stored expansion (None means the default table). Storing a
    # copy (not the caller's tensor) detects in-place table updates instead
    # of comparing the table to itself.
    expansion_cos_sin_cache: Tensor | None = None
    # Theta used with the default table when the stored expansion was built.
    expansion_theta: float | None = None
    # Weak reference and mutation key of kv_b_proj at expansion time; a
    # replaced or in-place-updated projection invalidates the stored KV.
    expansion_kv_b_ref: weakref.ReferenceType | None = None
    expansion_kv_b_key: tuple | None = None


def _kv_b_weight_state(weight: Tensor) -> tuple:
    """Lightweight identity/mutation key for kv_b_proj cache validation."""
    try:
        version = int(weight._version)
    except RuntimeError:
        version = None
    return (
        weight.data_ptr(),
        version,
        str(weight.device),
        str(weight.dtype),
        tuple(weight.shape),
    )


def validate_mla_weights(weights: GlmMlaWeights, config: GlmMlaConfig) -> None:
    expected = {
        "q_a_proj": (config.q_lora_rank, config.hidden_size),
        "q_a_norm": (config.q_lora_rank,),
        "q_b_proj": (config.q_proj_out, config.q_lora_rank),
        "kv_a_proj": (config.kv_a_out, config.hidden_size),
        "kv_a_norm": (config.kv_lora_rank,),
        "kv_b_proj": (config.kv_proj_out, config.kv_lora_rank),
    }
    device = None
    for name, shape in expected.items():
        value = getattr(weights, name)
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if not value.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {value.dtype}")
        if tuple(value.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
        if device is None:
            device = value.device
        elif value.device != device:
            raise ValueError(f"{name} is on {value.device}, expected {device}")


def _validate_explicit_table(
    cos_sin_cache: Tensor, config: GlmMlaConfig, device: torch.device
) -> None:
    if not isinstance(cos_sin_cache, Tensor):
        raise TypeError("cos_sin_cache must be a Tensor or None")
    if cos_sin_cache.device != device:
        raise ValueError(f"cos_sin_cache is on {cos_sin_cache.device}, expected {device}")
    if cos_sin_cache.dtype != torch.float32:
        raise ValueError(
            "RoPE table must be FP32 to keep the strict rounding contract, "
            f"got {cos_sin_cache.dtype}"
        )
    if cos_sin_cache.dim() != 2 or cos_sin_cache.shape[-1] != config.qk_rope_head_dim:
        raise ValueError(
            f"RoPE table must be [max_len, {config.qk_rope_head_dim}], "
            f"got shape {tuple(cos_sin_cache.shape)}"
        )


def _validate_positions_bound(
    positions: Tensor,
    config: GlmMlaConfig,
    device: torch.device,
    *,
    cos_sin_cache: Tensor | None,
    validate_table: bool,
) -> None:
    if not positions.numel():
        return
    if int(positions.min()) < 0:
        raise ValueError("positions must be non-negative")
    if not validate_table:
        return
    max_pos = int(positions.max())
    if cos_sin_cache is None:
        if max_pos >= config.max_position:
            raise ValueError(
                f"position {max_pos} is outside the configured range "
                f"[0, {config.max_position}); pass an explicit cos_sin_cache for longer contexts"
            )
        return
    _validate_explicit_table(cos_sin_cache, config, device)
    if max_pos >= cos_sin_cache.shape[0]:
        raise ValueError(
            f"position {max_pos} is outside the RoPE table " f"(max_len={cos_sin_cache.shape[0]})"
        )


def _validate_inputs(
    hidden: Tensor,
    positions: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    validate_table: bool = True,
) -> Tensor:
    if not isinstance(hidden, Tensor) or hidden.dim() != 2:
        raise ValueError(f"hidden must be a 2-D tensor [T, {config.hidden_size}]")
    if hidden.shape[1] != config.hidden_size:
        raise ValueError(
            f"hidden width {hidden.shape[1]} does not match config.hidden_size "
            f"{config.hidden_size}"
        )
    if not hidden.is_floating_point():
        raise TypeError(f"hidden must be floating point, got {hidden.dtype}")
    if not isinstance(positions, Tensor) or positions.dim() != 1:
        raise ValueError("positions must be a 1-D tensor [T]")
    if positions.device != hidden.device:
        raise ValueError(
            f"positions are on {positions.device}, hidden is on {hidden.device}; "
            "move positions explicitly instead of relying on an implicit device copy"
        )
    if positions.shape[0] != hidden.shape[0]:
        raise ValueError(
            f"positions length {positions.shape[0]} does not match token count {hidden.shape[0]}"
        )
    if positions.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError(
            f"positions must be an integer tensor, got {positions.dtype}; "
            "a floating/bool tensor would be silently truncated by .long()"
        )
    validate_mla_weights(weights, config)
    if weights.q_a_proj.device != hidden.device:
        raise ValueError(f"weights are on {weights.q_a_proj.device}, hidden is on {hidden.device}")
    _validate_positions_bound(
        positions,
        config,
        hidden.device,
        cos_sin_cache=cos_sin_cache,
        validate_table=validate_table,
    )
    return positions.long()


def _project_q_latent(
    hidden: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    q_latent = strict_linear(hidden, weights.q_a_proj, out_dtype=out_dtype)
    q_norm = strict_rmsnorm(q_latent, weights.q_a_norm, config.rms_norm_eps, out_dtype=out_dtype)
    return q_latent, q_norm


def _project_kv_latent(
    hidden: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    kv_a = strict_linear(hidden, weights.kv_a_proj, out_dtype=out_dtype)
    if kv_a.shape[-1] != config.kv_a_out:
        raise ValueError(
            f"kv_a output width {kv_a.shape[-1]} does not match config.kv_a_out {config.kv_a_out}"
        )
    kv_raw = kv_a[:, : config.kv_lora_rank]
    # Copy the RoPE slice so a latent cache does not pin the discarded columns
    # of the full kv_a projection through a view's storage.
    k_rope_raw = kv_a[:, config.kv_lora_rank :].clone()
    kv_latent = strict_rmsnorm(kv_raw, weights.kv_a_norm, config.rms_norm_eps, out_dtype=out_dtype)
    return kv_latent, k_rope_raw, kv_raw


def _expand_kv_latent(
    kv_latent: Tensor,
    k_rope_raw: Tensor,
    positions: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    tokens = kv_latent.shape[0]
    kv = strict_linear(kv_latent, weights.kv_b_proj, out_dtype=out_dtype)
    if kv.shape[-1] != config.kv_proj_out:
        raise ValueError(
            f"kv_b output width {kv.shape[-1]} does not match config.kv_proj_out "
            f"{config.kv_proj_out}"
        )
    kv = kv.view(tokens, config.num_heads, config.qk_nope_head_dim + config.v_head_dim)
    k_nope = kv[..., : config.qk_nope_head_dim]
    v = kv[..., config.qk_nope_head_dim :]
    k_rope = apply_interleaved_rope(
        k_rope_raw.unsqueeze(1),
        positions,
        rope_dim=config.qk_rope_head_dim,
        theta=config.rope_theta,
        cos_sin_cache=cos_sin_cache,
        out_dtype=out_dtype,
        max_position=config.max_position,
    )
    return k_nope, k_rope, v


def mla_q_rope(
    hidden: Tensor,
    positions: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> MlaQ:
    pos = _validate_inputs(hidden, positions, weights, config, cos_sin_cache=cos_sin_cache)
    q_latent, q_norm = _project_q_latent(hidden, weights, config, out_dtype=out_dtype)
    q = strict_linear(q_norm, weights.q_b_proj, out_dtype=out_dtype)
    if q.shape[-1] != config.q_proj_out:
        raise ValueError(
            f"q_b output width {q.shape[-1]} does not match config.q_proj_out {config.q_proj_out}"
        )
    q = q.view(hidden.shape[0], config.num_heads, config.qk_head_dim)
    q_nope = q[..., : config.qk_nope_head_dim]
    q_rope_raw = q[..., config.qk_nope_head_dim :]
    q_rope = apply_interleaved_rope(
        q_rope_raw,
        pos,
        rope_dim=config.qk_rope_head_dim,
        theta=config.rope_theta,
        cos_sin_cache=cos_sin_cache,
        out_dtype=out_dtype,
        max_position=config.max_position,
    )
    return MlaQ(q_nope=q_nope, q_rope=q_rope, q_latent=q_latent, q_norm=q_norm)


def mla_kv_rope(
    hidden: Tensor,
    positions: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> MlaKV:
    pos = _validate_inputs(hidden, positions, weights, config, cos_sin_cache=cos_sin_cache)
    kv_latent, k_rope_raw, _ = _project_kv_latent(hidden, weights, config, out_dtype=out_dtype)
    k_nope, k_rope, v = _expand_kv_latent(
        kv_latent,
        k_rope_raw,
        pos,
        weights,
        config,
        cos_sin_cache=cos_sin_cache,
        out_dtype=out_dtype,
    )
    return MlaKV(
        k_nope=k_nope,
        k_rope=k_rope,
        v=v,
        kv_latent=kv_latent,
        k_rope_raw=k_rope_raw,
        positions=pos,
    )


def build_mla_kv_cache(
    hidden: Tensor,
    positions: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    store_expanded: bool = False,
    cos_sin_cache: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> MlaKVCache:
    """Build a KV cache snapshot in latent form, optionally pre-expanded."""
    pos = _validate_inputs(
        hidden,
        positions,
        weights,
        config,
        cos_sin_cache=cos_sin_cache,
        validate_table=bool(store_expanded) or cos_sin_cache is not None,
    )
    kv_latent, k_rope_raw, _ = _project_kv_latent(hidden, weights, config, out_dtype=out_dtype)
    cache = MlaKVCache(
        positions=pos.clone(),
        kv_latent=kv_latent,
        k_rope_raw=k_rope_raw,
        store_expanded=bool(store_expanded),
    )
    if store_expanded:
        k_nope, k_rope, v = _expand_kv_latent(
            kv_latent,
            k_rope_raw,
            pos,
            weights,
            config,
            cos_sin_cache=cos_sin_cache,
            out_dtype=out_dtype,
        )
        cache.k_nope = k_nope
        cache.k_rope = k_rope
        cache.v = v
        cache.expansion_cos_sin_cache = (
            None if cos_sin_cache is None else cos_sin_cache[pos].clone()
        )
        cache.expansion_theta = float(config.rope_theta)
        cache.expansion_kv_b_ref = weakref.ref(weights.kv_b_proj)
        cache.expansion_kv_b_key = _kv_b_weight_state(weights.kv_b_proj)
    return cache


def reconstruct_mla_kv(
    cache: MlaKVCache,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> MlaKV:
    """Return KV from a cache; latent caches are rebuilt with the same strict path.

    A pre-expanded cache is returned as stored only when the request is
    compatible with it (no alternate ``cos_sin_cache`` and ``out_dtype``
    unset or equal to the cached dtype); otherwise the expanded tensors are
    recomputed from the latent state with the requested parameters, so the
    two cache forms cannot diverge.
    """
    validate_mla_weights(weights, config)
    weight_device = weights.q_a_proj.device
    for name, value in (
        ("positions", cache.positions),
        ("kv_latent", cache.kv_latent),
        ("k_rope_raw", cache.k_rope_raw),
    ):
        if not isinstance(value, Tensor):
            raise TypeError(f"cache {name} must be a Tensor")
        if name != "positions" and not value.is_floating_point():
            raise TypeError(f"cache {name} must be floating point, got {value.dtype}")
        if value.device != weight_device:
            raise ValueError(f"cache {name} is on {value.device}, expected {weight_device}")
    tokens = cache.kv_latent.shape[0]
    if cache.positions.shape[0] != tokens:
        raise ValueError("cache positions and kv_latent row counts differ")
    if cache.positions.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError(f"cache positions must be an integer tensor, got {cache.positions.dtype}")
    if cache.positions.numel() and int(cache.positions.min()) < 0:
        raise ValueError("cache positions must be non-negative")
    if tuple(cache.kv_latent.shape) != (tokens, config.kv_lora_rank):
        raise ValueError(
            f"cache kv_latent must be [T, {config.kv_lora_rank}], got "
            f"{tuple(cache.kv_latent.shape)}"
        )
    if tuple(cache.k_rope_raw.shape) != (tokens, config.qk_rope_head_dim):
        raise ValueError(
            f"cache k_rope_raw must be [T, {config.qk_rope_head_dim}], got "
            f"{tuple(cache.k_rope_raw.shape)}"
        )
    if cos_sin_cache is not None:
        _validate_explicit_table(cos_sin_cache, config, weight_device)
        if cache.positions.numel() and int(cache.positions.max()) >= cos_sin_cache.shape[0]:
            raise ValueError(
                f"cache position {int(cache.positions.max())} is outside the RoPE table "
                f"(max_len={cos_sin_cache.shape[0]})"
            )
    stored_cache = cache.expansion_cos_sin_cache
    if stored_cache is not None:
        if not isinstance(stored_cache, Tensor):
            raise TypeError("cache expansion_cos_sin_cache must be a Tensor or None")
        if stored_cache.device != weight_device:
            raise ValueError(
                f"cache expansion_cos_sin_cache is on {stored_cache.device}, "
                f"expected {weight_device}"
            )
        if stored_cache.dtype != torch.float32:
            raise ValueError(
                "cache expansion_cos_sin_cache must be FP32, " f"got {stored_cache.dtype}"
            )
        if tuple(stored_cache.shape) != (tokens, config.qk_rope_head_dim):
            raise ValueError(
                f"cache expansion_cos_sin_cache must be [T, {config.qk_rope_head_dim}], "
                f"got {tuple(stored_cache.shape)}"
            )
    expanded_ready = (
        cache.store_expanded
        and cache.k_nope is not None
        and cache.k_rope is not None
        and cache.v is not None
    )
    if expanded_ready:
        expected_expanded = {
            "k_nope": (tokens, config.num_heads, config.qk_nope_head_dim),
            "k_rope": (tokens, 1, config.qk_rope_head_dim),
            "v": (tokens, config.num_heads, config.v_head_dim),
        }
        for name, shape in expected_expanded.items():
            value = getattr(cache, name)
            if not isinstance(value, Tensor):
                raise TypeError(f"cache {name} must be a Tensor")
            if value.device != weight_device:
                raise ValueError(f"cache {name} is on {value.device}, expected {weight_device}")
            if tuple(value.shape) != shape:
                raise ValueError(f"cache {name} must be {shape}, got {tuple(value.shape)}")
            if not value.is_floating_point():
                raise TypeError(f"cache {name} must be floating point, got {value.dtype}")
        expanded_dtype = cache.k_nope.dtype
        for name in ("k_rope", "v"):
            value = getattr(cache, name)
            if value.dtype != expanded_dtype:
                raise ValueError(
                    f"cache {name} dtype {value.dtype} does not match k_nope dtype {expanded_dtype}"
                )
    if stored_cache is None:
        table_matches = (
            cos_sin_cache is None
            and cache.expansion_theta is not None
            and cache.expansion_theta == float(config.rope_theta)
        )
    else:
        table_matches = (
            cos_sin_cache is not None
            and stored_cache.device == cos_sin_cache.device
            and torch.equal(cos_sin_cache[cache.positions.long()], stored_cache)
        )
    weight_matches = False
    if cache.expansion_kv_b_ref is not None and cache.expansion_kv_b_key is not None:
        ref_weight = cache.expansion_kv_b_ref()
        weight_matches = (
            ref_weight is weights.kv_b_proj
            and cache.expansion_kv_b_key == _kv_b_weight_state(weights.kv_b_proj)
        )
    if (
        expanded_ready
        and table_matches
        and weight_matches
        and (out_dtype is None or out_dtype == cache.k_nope.dtype)
    ):
        return MlaKV(
            k_nope=cache.k_nope,
            k_rope=cache.k_rope,
            v=cache.v,
            kv_latent=cache.kv_latent,
            k_rope_raw=cache.k_rope_raw,
            positions=cache.positions,
        )
    if cos_sin_cache is None and cache.positions.numel():
        max_pos = int(cache.positions.max())
        if max_pos >= config.max_position:
            raise ValueError(
                f"cache position {max_pos} is outside the configured range "
                f"[0, {config.max_position}); pass an explicit cos_sin_cache "
                "for longer contexts"
            )
    k_nope, k_rope, v = _expand_kv_latent(
        cache.kv_latent,
        cache.k_rope_raw,
        cache.positions.long(),
        weights,
        config,
        cos_sin_cache=cos_sin_cache,
        out_dtype=out_dtype,
    )
    return MlaKV(
        k_nope=k_nope,
        k_rope=k_rope,
        v=v,
        kv_latent=cache.kv_latent,
        k_rope_raw=cache.k_rope_raw,
        positions=cache.positions,
    )


def mla_qkv_rope(
    hidden: Tensor,
    positions: Tensor,
    weights: GlmMlaWeights,
    config: GlmMlaConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> MlaQKV:
    """Run the full Q and KV path; returns nope/rope slices and V."""
    pos = _validate_inputs(hidden, positions, weights, config, cos_sin_cache=cos_sin_cache)
    q = mla_q_rope(
        hidden,
        pos,
        weights,
        config,
        cos_sin_cache=cos_sin_cache,
        out_dtype=out_dtype,
    )
    kv = mla_kv_rope(
        hidden,
        pos,
        weights,
        config,
        cos_sin_cache=cos_sin_cache,
        out_dtype=out_dtype,
    )
    return MlaQKV(
        q_nope=q.q_nope,
        q_rope=q.q_rope,
        k_nope=kv.k_nope,
        k_rope=kv.k_rope,
        v=kv.v,
        q_latent=q.q_latent,
        q_norm=q.q_norm,
        kv_latent=kv.kv_latent,
        k_rope_raw=kv.k_rope_raw,
        positions=pos,
    )


__all__ = [
    "MlaKV",
    "MlaKVCache",
    "MlaQ",
    "MlaQKV",
    "build_mla_kv_cache",
    "mla_kv_rope",
    "mla_q_rope",
    "mla_qkv_rope",
    "reconstruct_mla_kv",
    "strict_linear",
    "strict_rmsnorm",
    "validate_mla_weights",
]
