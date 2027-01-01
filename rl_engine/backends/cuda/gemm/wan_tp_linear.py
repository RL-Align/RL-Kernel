# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 tensor-parallel linear, LoRA, and RMSNorm (RFC #1352 row 24).

Contract ``wan-tp-linear-v1``:
- Follows ``h3-parallel-v2`` fixed-reduction-tree discipline so ``TP=1``, ``TP=2``,
  and ``TP=4`` produce **bitwise identical** outputs on identical inputs and weights:
  - A canonical leaf count (``canonical_splits``, default ``4``) partitions the
    reduced dimension ``K`` (for row-parallel linear and LoRA ``A``) or ``H``
    (for distributed RMSNorm) into contiguous leaf blocks.
  - Each rank computes its owned leaf partials in FP32 and folds them pairwise
    with a fixed binary tree (``((L0 + L1) + (L2 + L3))``).
  - Across ranks (``tp_size > 1``), reductions reuse RL-Kernel's existing
    :class:`~rl_engine.distributed.algorithms.collectives.DeterministicCollective`
    (``cuda_ipc_fixed_tree``) — balanced binary rank tree matching the exact
    nested prefixes of the ``tp_size=1`` leaf tree.
  - The one-GPU reference (``tp_size=1``) uses the **exact same** canonical
    leaf partition and binary FP32 reduction tree, and supports full backward
    (``x``, ``weight``, ``bias``, ``lora_a``, ``lora_b``). ``tp_size > 1`` is
    rollout-only and fails fast when gradients are requested.
- Because the result depends on ``canonical_splits`` and differs from flat
  Row 07/13 reductions, callers must record :func:`wan_tp_profile_spec` and
  verify compatibility via :func:`validate_wan_tp_profile_compatibility`.
- Explicitly excludes ``TP=8`` for Wan 1.3B (``num_heads=12`` is not divisible by 8).
- Supports unmerged LoRA (row 13 ``wan-lora-linear-v1`` contract):
  - Column-parallel linear: replicated input, output-sharded ``W`` and ``lora_b``
    (reuses Row 07 ``wan_token_linear`` / Row 13 ``wan_lora_linear``).
  - Row-parallel linear: K-sharded input, ``W``, and ``lora_a``; reduces base
    FP32 partial and LoRA intermediate ``z = x @ A^T`` separately with the same
    canonical binary FP32 tree, rounds ``z`` once to BF16 in ``gemm="fast"``
    mode, computes ``scale * (z @ B^T)`` in FP32, adds to the reduced FP32 base
    sum + FP32 ``bias``, and casts once to ``out_dtype``.
- Supports distributed RMSNorm across TP ranks (Wan QK-RMSNorm across full
  projected width) with the same canonical binary FP32 sum-of-squares tree.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.gemm import wan_lora_linear as wlora
from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton
from rl_engine.distributed.algorithms.collectives import (
    DeterministicCollective,
    collective_for_group,
)

CONTRACT = "wan-tp-linear-v1"
ROW_NUMBER = "24"
ROW_NAME = "tp_linear"
BACKEND_ID = "cuda.wan.tp_linear"
REDUCTION_TREE_ID = "balanced_binary_fp32"
DEFAULT_CANONICAL_SPLITS = 4
GEMM_MODES = ("fast", "ieee")


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def validate_wan_tp_config(
    tp_size: int,
    *,
    num_heads: int | None = None,
    hidden_size: int | None = None,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
) -> None:
    """Validate Wan tensor-parallel topology and canonical binary reduction tree."""
    if not isinstance(tp_size, int) or isinstance(tp_size, bool) or not _is_power_of_two(tp_size):
        raise ValueError(f"tp_size must be a positive power of 2, got {tp_size!r}")
    if (
        not isinstance(canonical_splits, int)
        or isinstance(canonical_splits, bool)
        or not _is_power_of_two(canonical_splits)
    ):
        raise ValueError(
            f"canonical_splits must be a positive power of 2, got {canonical_splits!r}"
        )
    if num_heads is not None and num_heads % tp_size != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by tp_size ({tp_size}); "
            f"TP={tp_size} is excluded for {num_heads}-head Wan models"
        )
    if tp_size > canonical_splits or canonical_splits % tp_size != 0:
        raise ValueError(f"tp_size ({tp_size}) must divide canonical_splits ({canonical_splits})")
    if hidden_size is not None and hidden_size % canonical_splits != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) must be divisible by "
            f"canonical_splits ({canonical_splits})"
        )


def _check_gemm(gemm: str) -> None:
    if gemm not in GEMM_MODES:
        raise ValueError(f"unknown gemm mode {gemm!r}; expected one of {GEMM_MODES}")


def _reject_tp_grad_if_needed(
    tp_size: int,
    tensors: tuple[torch.Tensor | None, ...],
    op_name: str,
) -> None:
    """Fail fast when gradients are requested on rollout-only ``tp_size > 1`` calls."""
    if tp_size > 1 and torch.is_grad_enabled():
        if any(t is not None and t.requires_grad for t in tensors):
            raise RuntimeError(
                f"{op_name} with tp_size={tp_size} (> 1) is rollout-only and does not "
                "support autograd backward; use tp_size=1 on the trainer with the same "
                "canonical_splits profile or wrap rollout in torch.no_grad()."
            )


def wan_tp_profile_spec(
    *,
    tp_size: int,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
    gemm: str = "fast",
    collective_backend: str | None = None,
) -> dict[str, Any]:
    """Return the recorded profile schema for strict Wan TP reductions."""
    _check_gemm(gemm)
    validate_wan_tp_config(tp_size, canonical_splits=canonical_splits)
    if collective_backend is None:
        resolved_collective = "none" if tp_size == 1 else DeterministicCollective.backend_id
    else:
        resolved_collective = collective_backend
    return {
        "contract": CONTRACT,
        "row_number": ROW_NUMBER,
        "row_name": ROW_NAME,
        "backend_id": BACKEND_ID,
        "reduction_tree": REDUCTION_TREE_ID,
        "canonical_splits": int(canonical_splits),
        "tp_size": int(tp_size),
        "gemm": gemm,
        "collective_backend": resolved_collective,
    }


def validate_wan_tp_profile_compatibility(
    rollout_profile: Mapping[str, Any],
    trainer_profile: Mapping[str, Any],
) -> None:
    """Reject comparing a Wan TP rollout against an incompatible trainer profile.

    Allows differing ``tp_size`` (e.g. rollout ``tp_size=4`` vs trainer ``tp_size=1``),
    but requires identical ``contract``, ``reduction_tree``, ``canonical_splits``,
    and ``gemm`` mode so flat Row 07/13 profiles or different leaf counts cannot be
    silently compared against a tree-reduced rollout.
    """
    required_equal = ("contract", "reduction_tree", "canonical_splits", "gemm")
    for name, prof in (("rollout_profile", rollout_profile), ("trainer_profile", trainer_profile)):
        if prof.get("contract") != CONTRACT:
            raise ValueError(
                f"{name} contract must be {CONTRACT!r}, got {prof.get('contract')!r} "
                "(cannot compare tree-reduced TP profile against flat Row 07/13 profile)"
            )
        if prof.get("reduction_tree") != REDUCTION_TREE_ID:
            raise ValueError(
                f"{name} reduction_tree must be {REDUCTION_TREE_ID!r}, "
                f"got {prof.get('reduction_tree')!r}"
            )
    for key in required_equal:
        rv = rollout_profile.get(key)
        tv = trainer_profile.get(key)
        if rv != tv:
            raise ValueError(
                f"Wan TP profile mismatch on {key!r}: rollout={rv!r} vs trainer={tv!r}"
            )


def pairwise_tree_reduce_fp32(parts: list[torch.Tensor]) -> torch.Tensor:
    """Reduce a power-of-two list of FP32 tensors with a fixed pairwise binary tree.

    For 4 tensors ``[a, b, c, d]`` computes ``((a + b) + (c + d))``.
    """
    if not parts:
        raise ValueError("pairwise_tree_reduce_fp32 requires at least one tensor")
    if not _is_power_of_two(len(parts)):
        raise ValueError(f"pairwise_tree_reduce_fp32 requires power-of-two count, got {len(parts)}")
    level = [p.float() if p.dtype != torch.float32 else p for p in parts]
    while len(level) > 1:
        next_level: list[torch.Tensor] = []
        for idx in range(0, len(level), 2):
            next_level.append(level[idx] + level[idx + 1])
        level = next_level
    return level[0]


def _resolve_deterministic_collective(
    partial_fp32: torch.Tensor,
    *,
    group: Any | None,
    collective: Any | None,
) -> Any:
    if collective is not None:
        return collective
    target_group = group if group is not None else dist.group.WORLD
    min_bytes = int(partial_fp32.numel() * partial_fp32.element_size())
    coll = collective_for_group(
        target_group,
        min_size_bytes=min_bytes,
        device=partial_fp32.device,
    )
    if coll is None:
        raise RuntimeError(
            "wan_tp_linear with tp_size > 1 requires an active DeterministicCollective "
            "or process group"
        )
    return coll


def _collective_all_reduce_fp32(
    partial_fp32: torch.Tensor,
    *,
    group: Any | None,
    collective: Any | None,
) -> torch.Tensor:
    """Reduce FP32 rank partials using RL-Kernel's ``DeterministicCollective``."""
    if partial_fp32.dtype != torch.float32:
        raise ValueError(f"expected float32 partial tensor, got {partial_fp32.dtype}")
    coll = _resolve_deterministic_collective(partial_fp32, group=group, collective=collective)
    return coll.all_reduce(partial_fp32.contiguous())


def _leaf_gemm_fp32(
    a_2d: torch.Tensor,
    b_2d: torch.Tensor,
    *,
    b_t: bool,
    gemm: str,
) -> torch.Tensor:
    if gemm == "fast":
        return wtl.gemm(a_2d, b_2d, out_dtype=torch.float32, b_t=b_t)
    return wtl_triton.triton_ieee_gemm(a_2d, b_2d, out_dtype=torch.float32, b_t=b_t)


def _round_factor_bf16(factor: torch.Tensor) -> torch.Tensor:
    return factor.detach().to(torch.bfloat16).contiguous()


def _row_parallel_forward_tp1_impl(
    x_2d: torch.Tensor,
    w_2d: torch.Tensor,
    bias_c: torch.Tensor | None,
    a_bf16: torch.Tensor | None,
    b_bf16: torch.Tensor | None,
    lora_scale: float,
    canonical_splits: int,
    gemm: str,
    resolved_out: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    k_local = x_2d.shape[-1]
    leaf_k = k_local // canonical_splits
    base_leaves = [
        _leaf_gemm_fp32(
            x_2d[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
            w_2d[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
            b_t=True,
            gemm=gemm,
        )
        for i in range(canonical_splits)
    ]
    acc_fp32 = pairwise_tree_reduce_fp32(base_leaves)

    z_saved: torch.Tensor | None = None
    if a_bf16 is not None and b_bf16 is not None:
        z_leaves = [
            _leaf_gemm_fp32(
                x_2d[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
                a_bf16[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
                b_t=True,
                gemm=gemm,
            )
            for i in range(canonical_splits)
        ]
        z_fp32 = pairwise_tree_reduce_fp32(z_leaves)
        if gemm == "fast":
            z_mid = z_fp32.to(torch.bfloat16)
            delta_fp32 = wtl.gemm(z_mid, b_bf16, out_dtype=torch.float32, b_t=True)
            z_saved = z_mid
        else:
            delta_fp32 = wtl_triton.triton_ieee_gemm(
                z_fp32, b_bf16, out_dtype=torch.float32, b_t=True
            )
            z_saved = z_fp32
        acc_fp32 = acc_fp32 + float(lora_scale) * delta_fp32

    if bias_c is not None:
        acc_fp32 = acc_fp32 + bias_c.float()
    return acc_fp32.to(resolved_out), z_saved


class _WanTpRowParallelLinearFn(torch.autograd.Function):
    """Differentiable ``tp_size=1`` row-parallel linear matching the TP canonical tree."""

    @staticmethod
    def forward(
        ctx,
        x_shard: torch.Tensor,
        weight_shard: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a: torch.Tensor | None,
        lora_b: torch.Tensor | None,
        lora_scale: float,
        canonical_splits: int,
        gemm: str,
        resolved_out: torch.dtype,
    ) -> torch.Tensor:
        orig_shape = tuple(x_shard.shape)
        x_2d = x_shard.detach().reshape(-1, orig_shape[-1]).contiguous()
        w_2d = weight_shard.detach().contiguous()
        bias_c = bias.detach().contiguous() if bias is not None else None
        has_lora = lora_a is not None and lora_b is not None
        a_bf16 = _round_factor_bf16(lora_a) if has_lora else None
        b_bf16 = _round_factor_bf16(lora_b) if has_lora else None

        y_2d, z_saved = _row_parallel_forward_tp1_impl(
            x_2d,
            w_2d,
            bias_c,
            a_bf16,
            b_bf16,
            float(lora_scale),
            int(canonical_splits),
            gemm,
            resolved_out,
        )
        ctx.save_for_backward(
            x_2d,
            w_2d,
            bias_c if bias_c is not None else x_2d,
            a_bf16 if a_bf16 is not None else x_2d,
            b_bf16 if b_bf16 is not None else x_2d,
            z_saved if z_saved is not None else x_2d,
        )
        ctx.has_bias = bias_c is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.has_lora = has_lora
        ctx.a_dtype = lora_a.dtype if has_lora else None
        ctx.b_dtype = lora_b.dtype if has_lora else None
        ctx.lora_scale = float(lora_scale)
        ctx.gemm = gemm
        ctx.x_dtype = x_shard.dtype
        ctx.orig_shape = orig_shape
        return y_2d.view(*orig_shape[:-1], w_2d.shape[0])

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_2d, w_2d, bias_saved, a_saved, b_saved, z_saved = ctx.saved_tensors
        dy_2d = grad_y.detach().reshape(-1, w_2d.shape[0]).contiguous()
        need_x, need_w, need_bias, need_a, need_b = ctx.needs_input_grad[:5]

        d_x = None
        d_w = None
        d_bias = None
        d_a = None
        d_b = None

        lora_dx = None
        if ctx.has_lora:
            a_bf16 = a_saved
            b_bf16 = b_saved
            z = z_saved
            s = ctx.lora_scale
            if ctx.gemm == "fast" and dy_2d.dtype == torch.bfloat16:
                if need_b:
                    d_b_f = wtl.gemm(dy_2d, z, out_dtype=torch.float32, a_t=True)
                    d_b = (s * d_b_f).to(ctx.b_dtype)
                if need_x or need_a:
                    dz_f = s * wtl.gemm(dy_2d, b_bf16, out_dtype=torch.float32)
                    dz_m = dz_f.to(torch.bfloat16)
                    if need_a:
                        d_a = wtl.gemm(dz_m, x_2d, out_dtype=ctx.a_dtype, a_t=True)
                    if need_x:
                        lora_dx = wtl.gemm(dz_m, a_bf16, out_dtype=torch.float32)
            else:
                if need_b:
                    d_b_f = wtl_triton.triton_ieee_gemm(dy_2d, z, out_dtype=torch.float32, a_t=True)
                    d_b = (s * d_b_f).to(ctx.b_dtype)
                if need_x or need_a:
                    dz_f = s * wtl_triton.triton_ieee_gemm(dy_2d, b_bf16, out_dtype=torch.float32)
                    if need_a:
                        d_a = wtl_triton.triton_ieee_gemm(
                            dz_f, x_2d, out_dtype=ctx.a_dtype, a_t=True
                        )
                    if need_x:
                        lora_dx = wtl_triton.triton_ieee_gemm(dz_f, a_bf16, out_dtype=torch.float32)

        if need_x:
            if dy_2d.dtype == torch.bfloat16:
                base_dx = wtl.gemm(dy_2d, w_2d, out_dtype=torch.float32)
            else:
                base_dx = wtl_triton.triton_ieee_gemm(dy_2d, w_2d, out_dtype=torch.float32)
            total_dx = base_dx if lora_dx is None else (base_dx + lora_dx)
            d_x = total_dx.to(ctx.x_dtype).view(ctx.orig_shape)

        if need_w:
            if dy_2d.dtype == torch.bfloat16:
                d_w = wtl.gemm(dy_2d, x_2d, out_dtype=w_2d.dtype, a_t=True)
            else:
                d_w = wtl_triton.triton_ieee_gemm(dy_2d, x_2d, out_dtype=w_2d.dtype, a_t=True)

        if need_bias and ctx.has_bias:
            d_bias = wtl_triton.triton_dbias(dy_2d, out_dtype=ctx.bias_dtype)

        return d_x, d_w, d_bias, d_a, d_b, None, None, None, None


def wan_tp_column_parallel_linear(
    x: torch.Tensor,
    weight_shard: torch.Tensor,
    bias_shard: torch.Tensor | None = None,
    *,
    lora_a: torch.Tensor | None = None,
    lora_b_shard: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    gemm: str = "fast",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Column-parallel linear (replicated ``x``, output-sharded ``W``/``bias``/``lora_b``).

    Reuses Row 07 ``wan_token_linear`` (or Row 13 ``wan_lora_linear`` when unmerged
    LoRA factors are provided) so each rank's output shard matches the ``TP=1``
    slice bitwise.
    """
    _check_gemm(gemm)
    resolved_out = x.dtype if out_dtype is None else out_dtype
    if lora_a is None and lora_b_shard is None:
        return wtl.wan_token_linear(
            x,
            weight_shard,
            bias_shard,
            out_dtype=resolved_out,
        )
    if lora_a is None or lora_b_shard is None:
        raise ValueError("lora_a and lora_b_shard must both be provided or both be None")
    return wlora.wan_lora_linear(
        x,
        weight_shard,
        lora_a,
        lora_b_shard,
        bias=bias_shard,
        scale=lora_scale,
        gemm=gemm,
        out_dtype=resolved_out,
    )


def wan_tp_row_parallel_linear(
    x_shard: torch.Tensor,
    weight_shard: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group: Any | None = None,
    collective: Any | None = None,
    tp_size: int = 1,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
    lora_a_shard: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    gemm: str = "fast",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Row-parallel linear with canonical binary FP32 K-reduction tree.

    - For ``tp_size == 1``: supports full autograd backward (``x``, ``weight``,
      ``bias``, ``lora_a``, ``lora_b``) while executing the exact same
      ``canonical_splits`` binary FP32 forward reduction tree.
    - For ``tp_size > 1``: rollout-only (raises ``RuntimeError`` if gradients
      are requested) and reduces rank partials through RL-Kernel's
      :class:`DeterministicCollective`.
    """
    _check_gemm(gemm)
    validate_wan_tp_config(
        tp_size,
        hidden_size=weight_shard.shape[1] * tp_size,
        canonical_splits=canonical_splits,
    )
    _reject_tp_grad_if_needed(
        tp_size, (x_shard, weight_shard, bias, lora_a_shard, lora_b), "wan_tp_row_parallel_linear"
    )
    if dist.is_initialized() and (tp_size > 1 or group is not None):
        world_size = int(dist.get_world_size(group=group))
        if world_size != tp_size:
            raise ValueError(f"process group world_size ({world_size}) != tp_size ({tp_size})")
    if x_shard.shape[-1] != weight_shard.shape[1]:
        raise ValueError(
            f"x_shard last dim ({x_shard.shape[-1]}) != "
            f"weight_shard K dim ({weight_shard.shape[1]})"
        )
    if (lora_a_shard is None) != (lora_b is None):
        raise ValueError("lora_a_shard and lora_b must both be provided or both be None")
    if lora_a_shard is not None and lora_a_shard.shape[1] != x_shard.shape[-1]:
        raise ValueError(
            f"lora_a_shard K dim ({lora_a_shard.shape[1]}) != x_shard K dim ({x_shard.shape[-1]})"
        )

    orig_shape = x_shard.shape
    k_local = orig_shape[-1]
    local_leaves = canonical_splits // tp_size
    if k_local % local_leaves != 0:
        raise ValueError(f"local K ({k_local}) must be divisible by local_leaves ({local_leaves})")
    resolved_out = x_shard.dtype if out_dtype is None else out_dtype

    if tp_size == 1:
        return _WanTpRowParallelLinearFn.apply(
            x_shard,
            weight_shard,
            bias,
            lora_a_shard,
            lora_b,
            float(lora_scale),
            int(canonical_splits),
            gemm,
            resolved_out,
        )

    # Rollout-only TP > 1 path via DeterministicCollective.
    x_2d = x_shard.reshape(-1, k_local).contiguous()
    w_2d = weight_shard.contiguous()
    leaf_k = k_local // local_leaves

    base_leaves = [
        _leaf_gemm_fp32(
            x_2d[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
            w_2d[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
            b_t=True,
            gemm=gemm,
        )
        for i in range(local_leaves)
    ]
    base_local = pairwise_tree_reduce_fp32(base_leaves)
    acc_fp32 = _collective_all_reduce_fp32(base_local, group=group, collective=collective)

    if lora_a_shard is not None and lora_b is not None:
        a_bf16 = _round_factor_bf16(lora_a_shard)
        b_bf16 = _round_factor_bf16(lora_b)
        z_leaves = [
            _leaf_gemm_fp32(
                x_2d[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
                a_bf16[:, i * leaf_k : (i + 1) * leaf_k].contiguous(),
                b_t=True,
                gemm=gemm,
            )
            for i in range(local_leaves)
        ]
        z_local = pairwise_tree_reduce_fp32(z_leaves)
        z_fp32 = _collective_all_reduce_fp32(z_local, group=group, collective=collective)
        if gemm == "fast":
            z_mid = z_fp32.to(torch.bfloat16)
            delta_fp32 = wtl.gemm(z_mid, b_bf16, out_dtype=torch.float32, b_t=True)
        else:
            delta_fp32 = wtl_triton.triton_ieee_gemm(
                z_fp32, b_bf16, out_dtype=torch.float32, b_t=True
            )
        acc_fp32 = acc_fp32 + float(lora_scale) * delta_fp32

    if bias is not None:
        acc_fp32 = acc_fp32 + bias.float()

    return acc_fp32.to(resolved_out).reshape(*orig_shape[:-1], weight_shard.shape[0])


def wan_tp_rmsnorm(
    x_shard: torch.Tensor,
    weight_shard: torch.Tensor,
    eps: float = 1e-6,
    *,
    group: Any | None = None,
    collective: Any | None = None,
    tp_size: int = 1,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
) -> torch.Tensor:
    """Distributed RMSNorm across TP ranks using the canonical binary FP32 reduction tree.

    Matches Wan QK-RMSNorm (normalization over the full projected width ``H``
    sharded across ``tp_size`` ranks) bitwise identically across ``TP=1``, ``TP=2``,
    and ``TP=4``. Supports autograd backward for ``tp_size == 1``; raises
    ``RuntimeError`` if gradients are requested with ``tp_size > 1``.
    """
    full_hidden = x_shard.shape[-1] * tp_size
    validate_wan_tp_config(
        tp_size,
        hidden_size=full_hidden,
        canonical_splits=canonical_splits,
    )
    _reject_tp_grad_if_needed(tp_size, (x_shard, weight_shard), "wan_tp_rmsnorm")
    if dist.is_initialized() and (tp_size > 1 or group is not None):
        world_size = int(dist.get_world_size(group=group))
        if world_size != tp_size:
            raise ValueError(f"process group world_size ({world_size}) != tp_size ({tp_size})")
    if weight_shard.shape != (x_shard.shape[-1],):
        raise ValueError(
            f"weight_shard shape {tuple(weight_shard.shape)} != ({x_shard.shape[-1]},)"
        )

    orig_shape = x_shard.shape
    h_local = orig_shape[-1]
    x_2d = x_shard.reshape(-1, h_local).float()
    local_leaves = canonical_splits // tp_size
    leaf_h = h_local // local_leaves

    sq_leaves = [
        torch.sum(
            x_2d[:, i * leaf_h : (i + 1) * leaf_h] * x_2d[:, i * leaf_h : (i + 1) * leaf_h],
            dim=-1,
            keepdim=True,
            dtype=torch.float32,
        )
        for i in range(local_leaves)
    ]
    sq_local = pairwise_tree_reduce_fp32(sq_leaves)
    sq_global = (
        _collective_all_reduce_fp32(sq_local, group=group, collective=collective)
        if tp_size > 1
        else sq_local
    )
    rstd = torch.rsqrt(sq_global / float(full_hidden) + float(eps))
    y_fp32 = x_2d * rstd * weight_shard.float()
    return y_fp32.to(x_shard.dtype).reshape(orig_shape)


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "DEFAULT_CANONICAL_SPLITS",
    "REDUCTION_TREE_ID",
    "ROW_NAME",
    "ROW_NUMBER",
    "pairwise_tree_reduce_fp32",
    "validate_wan_tp_config",
    "validate_wan_tp_profile_compatibility",
    "wan_tp_column_parallel_linear",
    "wan_tp_profile_spec",
    "wan_tp_rmsnorm",
    "wan_tp_row_parallel_linear",
]
