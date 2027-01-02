# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash Unmerged LoRA arithmetic & AdapterManifest schema (RFC #1408 item 19).

Numeric contract ``hy41-unmerged-lora-v1`` (unmerged strictly enforced — frozen
base weights are NEVER mutated or merged so trainer and rollout execute the exact
same deterministic arithmetic graph):

Given BF16 ``x [..., in]``, frozen BF16 ``base_weight [out, in]`` (or precomputed
``base_out``), trainable BF16 ``A [r, in]`` and ``B [out, r]``, and
``scale = alpha / r``:

Forward (autocast disabled):
    1. ``y_base = det_base_linear(x, base_weight)``  (SM90 ``det_gemm`` — CUTLASS or
       deterministic no-split-K cuBLASLt when configured via ``det_gemm_backend()`` —
       else canonical K-tree ``_triton_tree_gemm``; never non-deterministic split-K cuBLAS)
    2. ``h = BF16(lora_ieee_matmul(x, A^T))``        (FP32 IEEE accum, single BF16 round)
    3. ``d = FP32(lora_ieee_matmul(h, B^T))``        (FP32 unrounded delta)
    4. ``y = out_dtype(FP32(y_base) + scale * d [+ FP32(residual)])``
       (two IEEE FP32 ops, single final cast to BF16/FP32).

Note on zero-B identity: when ``B == 0``, ``d == 0.0`` exactly in FP32, so
``FP32(y_base) + scale * 0.0`` preserves ``y_base`` bit-for-bit on BF16 outputs.
Note on ``17a`` latent up-projection: passing ``residual=shared_out`` folds the
shared-expert merge and LoRA delta into the same single final BF16 cast.

Backward (``base_weight`` frozen; exact deterministic FP32 IEEE matmuls):
    ``dd = scale * grad_out.float()``
    ``dB = BF16(dd^T @ h)``
    ``dh = FP32(dd @ B)``
    ``dA = BF16(dh^T @ x)``
    ``dx_lora = FP32(dh @ A)``
    ``dx_base = FP32(grad_out.float() @ W)`` via ``lora_ieee_matmul`` when
        ``out_dtype == torch.float32`` or ``grad_out.dtype == torch.float32``
        (preserving non-BF16-representable FP32 upstream gradients), else
        ``det_base_dinput(BF16(grad_out), base_weight)`` for BF16 outputs.
    ``dx = BF16(FP32(dx_base) + dx_lora)`` (single final cast after combining
        base and LoRA contributions in FP32).

Supports all Hy4.1-flash release targets (harmonized with #1467 and #1470):
- Attention: ``self_attn.{q_a_proj, kv_a_proj_with_mqa, q_b_proj, kv_b_proj,
  linear_gate, o_proj}`` (and packed ``fused_qkv_a_proj`` slices 0, 1).
- Dense layer 0: ``mlp.{gate_proj, up_proj, down_proj}`` (packed ``gate_up_proj``).
- Shared experts: ``mlp.shared_experts.{gate_proj, up_proj, down_proj}``.
- Latent projections: ``mlp.routed_expert_{down,up}_proj`` (``3072 <-> 1536``).
- Routed experts: ``mlp.experts.{e}.{gate_proj, up_proj, down_proj}`` (``1536 <-> 1536``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import (
    det_gemm_backend,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.gemm.det_gemm import _TRITON_AVAILABLE as _TREE_TRITON
from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_tree_gemm
from rl_engine.backends.shared.triton.hy41_flash.unmerged_lora import (
    _TRITON_AVAILABLE,
    IEEE_MATMUL_KERNEL_ID,
    lora_epilogue_add,
    lora_ieee_matmul,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-unmerged-lora-v1"
MANIFEST_SCHEMA_VERSION = "hy41-adapter-manifest-v1"
CANONICAL_ORIENTATION = "A:[r,in],B:[out,r]"

# Supported Hy4.1-flash target leaf names (matching release checkpoint & #1470).
HY41_ATTN_TARGETS = (
    "self_attn.q_a_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.q_b_proj",
    "self_attn.kv_b_proj",
    "self_attn.linear_gate",
    "self_attn.o_proj",
)
HY41_DENSE_MLP_TARGETS = (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
HY41_SHARED_MLP_TARGETS = (
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.up_proj",
    "mlp.shared_experts.down_proj",
)
HY41_LATENT_TARGETS = (
    "mlp.routed_expert_down_proj",
    "mlp.routed_expert_up_proj",
)
HY41_EXPERT_LEAVES = ("gate_proj", "up_proj", "down_proj")

_SUPPORTED_TARGET_PATTERNS = (
    r"model\.layers\.\d+\.self_attn\."
    r"(q_a_proj|kv_a_proj_with_mqa|q_b_proj|kv_b_proj|linear_gate|o_proj)",
    r"model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",
    r"model\.layers\.\d+\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)",
    r"model\.layers\.\d+\.mlp\.routed_expert_(down|up)_proj",
    r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)",
)

_FORBIDDEN_TARGET_PATTERNS = (
    (r"(.*\.)?(lm_head|embed_tokens)", "lm_head and embed_tokens are frozen"),
    (r".*\.self_attn\.(compressed_)?indexer\..+", "IndexPool indexer is frozen"),
    (r".*\.mlp\.gate$", "MoE router gate is frozen"),
    (r".*\.engram_layer\..+", "Engram tables and projections are frozen"),
    (r".*\.(hc_\w+|attn_hc|ffn_hc|hc_head)(\..+)?$", "iHC gates are frozen"),
    (
        r".*\.self_attn\.gate_proj$",
        "Transformers alias rejected; use release name self_attn.linear_gate",
    ),
    (
        r".*\.mlp\.(pre|post)_expert_proj$",
        "Transformers alias rejected; use release name mlp.routed_expert_{down,up}_proj",
    ),
)


class UnmergedLoraError(ValueError):
    """Raised when LoRA manifest, target layout, or unmerged arithmetic contract fails closed."""


def validate_hy41_target_name(target: str) -> None:
    """Validate that ``target`` is a supported Hy4.1-flash release LoRA target name."""
    if not isinstance(target, str) or not target:
        raise UnmergedLoraError(f"target must be a non-empty string, got {target!r}")
    for pat, reason in _FORBIDDEN_TARGET_PATTERNS:
        if re.fullmatch(pat, target):
            raise UnmergedLoraError(f"unsupported Hy4.1-flash LoRA target {target!r}: {reason}")
    if not any(re.fullmatch(pat, target) for pat in _SUPPORTED_TARGET_PATTERNS):
        raise UnmergedLoraError(
            f"unknown Hy4.1-flash LoRA target {target!r}; expected a release target under "
            "'model.layers.<N>.'"
        )


def tensor_sha256(tensor: Tensor) -> str:
    """Compute canonical raw-byte SHA-256 hex digest of a contiguous tensor."""
    t_cpu = tensor.detach().contiguous().cpu()
    raw = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def adapter_pair_checksum(lora_a: Tensor, lora_b: Tensor) -> str:
    """Compute canonical SHA-256 hex checksum of an unmerged ``(A, B)`` LoRA pair."""
    h = hashlib.sha256()
    for tag, t in ((b"A:", lora_a), (b"B:", lora_b)):
        t_cpu = t.detach().contiguous().cpu()
        h.update(tag)
        h.update(str(tuple(t_cpu.shape)).encode("ascii"))
        h.update(str(t_cpu.dtype).encode("ascii"))
        h.update(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class AdapterEntry:
    """Manifest record for a single unmerged LoRA adapter slice (RFC #1408 §3.1)."""

    frozen_base_digest: str
    target: str
    layer: int
    shard: str
    shape: tuple[int, int]  # (out_features, in_features) of adapted projection
    dtype: str
    rank: int
    alpha: float
    orientation: str
    unmerged: bool
    checksum: str
    version: int

    def __post_init__(self) -> None:
        if not self.frozen_base_digest or len(self.frozen_base_digest) < 8:
            raise UnmergedLoraError("frozen_base_digest must be a non-empty digest string")
        validate_hy41_target_name(self.target)
        if not isinstance(self.layer, int) or self.layer < 0:
            raise UnmergedLoraError(f"layer must be a non-negative int, got {self.layer!r}")
        if f"model.layers.{self.layer}." not in self.target:
            raise UnmergedLoraError(
                f"layer={self.layer} does not match target name {self.target!r}"
            )
        if not self.shard:
            raise UnmergedLoraError("shard must be a non-empty identifier")
        if len(self.shape) != 2 or self.shape[0] <= 0 or self.shape[1] <= 0:
            raise UnmergedLoraError(f"shape must be (out>0, in>0), got {self.shape!r}")
        if self.dtype != "bf16":
            raise UnmergedLoraError(
                f"Hy4.1-flash BF16 LoRA requires dtype='bf16', got {self.dtype!r}"
            )
        if not isinstance(self.rank, int) or self.rank <= 0:
            raise UnmergedLoraError(f"rank must be a positive int, got {self.rank!r}")
        if not (math.isfinite(self.alpha) and self.alpha > 0.0):
            raise UnmergedLoraError(f"alpha must be finite and > 0, got {self.alpha!r}")
        if self.orientation != CANONICAL_ORIENTATION:
            raise UnmergedLoraError(
                f"orientation must be {CANONICAL_ORIENTATION!r}, got {self.orientation!r}"
            )
        if self.unmerged is not True:
            raise UnmergedLoraError(
                "silent weight merge is forbidden: AdapterEntry.unmerged must be True"
            )
        if not self.checksum or len(self.checksum) != 64:
            raise UnmergedLoraError(
                f"checksum must be a 64-char SHA-256 hex digest, got {self.checksum!r}"
            )
        if not isinstance(self.version, int) or self.version < 0:
            raise UnmergedLoraError(f"version must be a non-negative int, got {self.version!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frozen_base_digest": self.frozen_base_digest,
            "target": self.target,
            "layer": self.layer,
            "shard": self.shard,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "rank": self.rank,
            "alpha": self.alpha,
            "orientation": self.orientation,
            "unmerged": self.unmerged,
            "checksum": self.checksum,
            "version": self.version,
        }


@dataclass(frozen=True)
class AdapterManifest:
    """Versioned collection of unmerged LoRA entries bound to one frozen base digest."""

    frozen_base_digest: str
    version: int
    entries: tuple[AdapterEntry, ...]
    schema_version: str = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise UnmergedLoraError(f"unsupported schema_version {self.schema_version!r}")
        if not self.entries:
            raise UnmergedLoraError("AdapterManifest must contain at least one AdapterEntry")
        seen: set[tuple[str, str]] = set()
        for entry in self.entries:
            if entry.frozen_base_digest != self.frozen_base_digest:
                raise UnmergedLoraError(
                    f"entry {entry.target!r} frozen_base_digest mismatch: "
                    f"{entry.frozen_base_digest} != {self.frozen_base_digest}"
                )
            if entry.version != self.version:
                raise UnmergedLoraError(
                    f"entry {entry.target!r} version mismatch: {entry.version} != {self.version}"
                )
            key = (entry.target, entry.shard)
            if key in seen:
                raise UnmergedLoraError(f"duplicate manifest entry for {key!r}")
            seen.add(key)

    def digest(self) -> str:
        payload = json.dumps(
            {
                "schema_version": self.schema_version,
                "frozen_base_digest": self.frozen_base_digest,
                "version": self.version,
                "entries": [e.to_dict() for e in self.entries],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def verify_adapters(
        self,
        adapters: Mapping[tuple[str, str], Hy41LoraAdapter] | Mapping[str, Hy41LoraAdapter],
    ) -> None:
        """Verify live adapter tensors against every ``(target, shard)`` manifest entry.

        Accepts either canonical ``{(target, shard): adapter}`` mappings (required for
        multi-shard manifests) or flat ``{target: adapter}`` mappings when every target
        in the manifest has exactly one shard.
        """
        by_key: dict[tuple[str, str], AdapterEntry] = {(e.target, e.shard): e for e in self.entries}
        if not adapters:
            raise UnmergedLoraError(f"missing target adapters: {sorted(by_key)}")

        has_tuple_keys = any(isinstance(k, tuple) for k in adapters)
        has_str_keys = any(isinstance(k, str) for k in adapters)
        if has_tuple_keys and has_str_keys:
            raise UnmergedLoraError(
                "adapters keys must be uniformly (target, shard) tuples or target strings"
            )
        if has_tuple_keys:
            keyed: dict[tuple[str, str], Hy41LoraAdapter] = {}
            for k, ad in adapters.items():
                if (
                    not isinstance(k, tuple)
                    or len(k) != 2
                    or not isinstance(k[0], str)
                    or not isinstance(k[1], str)
                ):
                    raise UnmergedLoraError(f"invalid adapter key {k!r}; expected (target, shard)")
                keyed[k] = ad
        elif has_str_keys:
            shards_by_target: dict[str, list[str]] = {}
            for target, shard in by_key:
                shards_by_target.setdefault(target, []).append(shard)
            ambiguous = sorted(t for t, shards in shards_by_target.items() if len(shards) > 1)
            if ambiguous:
                raise UnmergedLoraError(
                    f"manifest contains multiple shards for target(s) {ambiguous}; "
                    "pass adapters keyed by (target, shard)"
                )
            flat_to_key = {
                target: (target, shards[0]) for target, shards in shards_by_target.items()
            }
            keyed = {}
            for k, ad in adapters.items():
                assert isinstance(k, str)
                keyed[flat_to_key.get(k, (k, ""))] = ad
        else:
            raise UnmergedLoraError(
                "adapters keys must be (target, shard) tuples or target strings"
            )

        missing = sorted(set(by_key) - set(keyed))
        extra = sorted(set(keyed) - set(by_key))
        if missing:
            raise UnmergedLoraError(f"missing target adapters: {missing}")
        if extra:
            raise UnmergedLoraError(f"undeclared target adapters: {extra}")
        for key, entry in by_key.items():
            ad = keyed[key]
            _validate_lora_factors(ad.lora_a, ad.lora_b, ad.in_features, ad.out_features)
            if ad.lora_a.shape[0] != ad.rank:
                raise UnmergedLoraError(
                    f"adapter {key!r} live lora_a rank {ad.lora_a.shape[0]} != {ad.rank}"
                )
            if not bool(torch.isfinite(ad.lora_a).all().item()) or not bool(
                torch.isfinite(ad.lora_b).all().item()
            ):
                raise UnmergedLoraError(f"adapter {key!r} contains non-finite LoRA weights")
            if (ad.out_features, ad.in_features) != entry.shape:
                raise UnmergedLoraError(
                    f"adapter {key!r} shape {(ad.out_features, ad.in_features)} != "
                    f"manifest {entry.shape}"
                )
            if ad.rank != entry.rank:
                raise UnmergedLoraError(f"adapter {key!r} rank {ad.rank} != manifest {entry.rank}")
            if not math.isclose(ad.alpha, entry.alpha, rel_tol=0.0, abs_tol=1e-12):
                raise UnmergedLoraError(
                    f"adapter {key!r} alpha {ad.alpha} != manifest {entry.alpha}"
                )
            got_sum = adapter_pair_checksum(ad.lora_a, ad.lora_b)
            if got_sum != entry.checksum:
                raise UnmergedLoraError(
                    f"adapter {key!r} checksum mismatch: {got_sum} != {entry.checksum}"
                )


class Hy41LoraAdapter(nn.Module):
    """Unmerged BF16 LoRA adapter pair ``A [rank, in]``, ``B [out, rank]``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        *,
        lora_a: Tensor | None = None,
        lora_b: Tensor | None = None,
        device: torch.device | str | None = None,
        seed: int | None = None,
        zero_b: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise UnmergedLoraError(
                f"in_features and out_features must be > 0, got ({in_features}, {out_features})"
            )
        if not isinstance(rank, int) or rank <= 0:
            raise UnmergedLoraError(f"rank must be a positive int, got {rank!r}")
        if not (math.isfinite(alpha) and alpha > 0.0):
            raise UnmergedLoraError(f"alpha must be finite and > 0, got {alpha!r}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)

        if lora_a is not None or lora_b is not None:
            if lora_a is None or lora_b is None:
                raise UnmergedLoraError("must provide both lora_a and lora_b, or neither")
            _validate_lora_factors(lora_a, lora_b, self.in_features, self.out_features)
            if lora_a.shape[0] != self.rank:
                raise UnmergedLoraError(
                    f"lora_a rank {lora_a.shape[0]} != configured rank {self.rank}"
                )
            self.lora_a = nn.Parameter(lora_a)
            self.lora_b = nn.Parameter(lora_b)
        else:
            gen = None
            if seed is not None:
                gen = torch.Generator(device=device or "cpu").manual_seed(int(seed))
            a_f32 = torch.randn(
                rank, in_features, generator=gen, device=device, dtype=torch.float32
            )
            a_bf16 = (a_f32 / math.sqrt(in_features)).to(torch.bfloat16)
            if zero_b:
                b_bf16 = torch.zeros(out_features, rank, device=device, dtype=torch.bfloat16)
            else:
                b_f32 = torch.randn(
                    out_features, rank, generator=gen, device=device, dtype=torch.float32
                )
                b_bf16 = (b_f32 / math.sqrt(rank)).to(torch.bfloat16)
            self.lora_a = nn.Parameter(a_bf16)
            self.lora_b = nn.Parameter(b_bf16)

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def to_manifest_entry(
        self,
        *,
        target: str,
        layer: int,
        frozen_base_digest: str,
        shard: str = "tp0/1",
        version: int = 0,
    ) -> AdapterEntry:
        _validate_lora_factors(self.lora_a, self.lora_b, self.in_features, self.out_features)
        if self.lora_a.shape[0] != self.rank:
            raise UnmergedLoraError(
                f"live lora_a rank {self.lora_a.shape[0]} != configured rank {self.rank}"
            )
        if not bool(torch.isfinite(self.lora_a).all().item()) or not bool(
            torch.isfinite(self.lora_b).all().item()
        ):
            raise UnmergedLoraError(f"adapter for {target!r} contains non-finite LoRA weights")
        return AdapterEntry(
            frozen_base_digest=frozen_base_digest,
            target=target,
            layer=layer,
            shard=shard,
            shape=(self.out_features, self.in_features),
            dtype="bf16",
            rank=self.rank,
            alpha=self.alpha,
            orientation=CANONICAL_ORIENTATION,
            unmerged=True,
            checksum=adapter_pair_checksum(self.lora_a, self.lora_b),
            version=version,
        )


def _validate_lora_factors(
    lora_a: Tensor,
    lora_b: Tensor,
    in_features: int,
    out_features: int,
) -> tuple[int, float]:
    if not isinstance(lora_a, Tensor) or not isinstance(lora_b, Tensor):
        raise TypeError("lora_a and lora_b must be torch.Tensor instances")
    if lora_a.dtype != torch.bfloat16 or lora_b.dtype != torch.bfloat16:
        raise TypeError(
            f"Hy4.1-flash unmerged LoRA factors must be bfloat16, "
            f"got A={lora_a.dtype}, B={lora_b.dtype}"
        )
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise UnmergedLoraError(
            f"lora_a and lora_b must be 2-D, got A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )
    if lora_a.shape[1] != in_features:
        hint = " (appears transposed?)" if lora_a.shape[0] == in_features else ""
        raise UnmergedLoraError(
            f"lora_a must have shape [rank, {in_features}], got {tuple(lora_a.shape)}{hint}"
        )
    rank = int(lora_a.shape[0])
    if rank <= 0:
        raise UnmergedLoraError(f"rank must be > 0, got {rank}")
    if lora_b.shape != (out_features, rank):
        hint = " (appears transposed?)" if lora_b.shape == (rank, out_features) else ""
        raise UnmergedLoraError(
            f"lora_b must have shape [{out_features}, {rank}], got {tuple(lora_b.shape)}{hint}"
        )
    return rank, float(rank)


def _sm90_det_gemm_ready(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device)[0] != 9:
        return False
    if det_gemm_backend() == "cublaslt_nosplitk":
        return True
    marker = getattr(_C, "det_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def _det_base_fwd(x_2d: Tensor, w: Tensor, use_sm90: bool) -> Tensor:
    if use_sm90:
        return det_gemm_linear(x_2d, w)
    return _triton_tree_gemm(x_2d, w.t().contiguous())


def _det_base_dinput(dy_bf16: Tensor, w: Tensor, use_sm90: bool) -> Tensor:
    if use_sm90:
        return det_gemm_linear_input_gradient(dy_bf16, w)
    return _triton_tree_gemm(dy_bf16, w)


class _Hy41FrozenBaseLinearFn(torch.autograd.Function):
    """Autograd wrapper for frozen unadapted slices so ``x.grad`` is preserved."""

    @staticmethod
    def forward(
        ctx, x_2d: Tensor, weight: Tensor, use_sm90: bool, out_dtype: torch.dtype
    ) -> Tensor:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc = x_2d.detach().contiguous()
            wc = weight.detach().contiguous()
            if out_dtype == torch.float32:
                out = lora_ieee_matmul(xc, wc, b_t=True, out_dtype=torch.float32)
            else:
                out = _det_base_fwd(xc, wc, use_sm90).to(out_dtype)
        ctx.save_for_backward(wc)
        ctx.use_sm90 = bool(use_sm90)
        ctx.in_dtype = x_2d.dtype
        ctx.out_dtype = out_dtype
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor | None):
        if grad_out is None or not ctx.needs_input_grad[0]:
            return None, None, None, None
        (wc,) = ctx.saved_tensors
        if grad_out.shape[0] == 0:
            return (
                torch.empty((0, wc.shape[1]), device=wc.device, dtype=ctx.in_dtype),
                None,
                None,
                None,
            )
        with torch.amp.autocast(device_type="cuda", enabled=False):
            if ctx.out_dtype == torch.float32 or grad_out.dtype == torch.float32:
                dx = lora_ieee_matmul(
                    grad_out.to(torch.float32).contiguous(), wc, out_dtype=torch.float32
                )
            else:
                dx = _det_base_dinput(grad_out.to(torch.bfloat16).contiguous(), wc, ctx.use_sm90)
        return dx.to(ctx.in_dtype), None, None, None


class _Hy41UnmergedLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        base_weight: Tensor | None,
        base_out_2d: Tensor | None,
        lora_a: Tensor,
        lora_b: Tensor,
        residual_2d: Tensor | None,
        scale: float,
        use_sm90: bool,
        out_dtype: torch.dtype,
    ) -> Tensor:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc = x_2d.detach().contiguous()
            ac = lora_a.detach().contiguous()
            bc = lora_b.detach().contiguous()
            wc = None if base_weight is None else base_weight.detach().contiguous()
            if base_out_2d is not None:
                y_base = base_out_2d.detach().contiguous()
            else:
                assert wc is not None
                if residual_2d is not None or out_dtype == torch.float32:
                    # Keep y_base in FP32 so lora_epilogue_add performs a single BF16
                    # cast for base + LoRA + residual (RFC #1408 17a single-round contract).
                    y_base = lora_ieee_matmul(xc, wc, b_t=True, out_dtype=torch.float32)
                else:
                    y_base = _det_base_fwd(xc, wc, use_sm90)
            h_bf16 = lora_ieee_matmul(xc, ac, b_t=True, out_dtype=torch.bfloat16)
            delta_f32 = lora_ieee_matmul(h_bf16, bc, b_t=True, out_dtype=torch.float32)
            rc = None if residual_2d is None else residual_2d.detach().contiguous()
            out = lora_epilogue_add(
                y_base, delta_f32, scale=scale, residual=rc, out_dtype=out_dtype
            )
        ctx.save_for_backward(
            xc,
            ac,
            bc,
            h_bf16,
            wc if wc is not None else torch.empty(0, device=xc.device, dtype=torch.bfloat16),
        )
        ctx.has_base_weight = wc is not None
        ctx.has_base_out = base_out_2d is not None
        ctx.has_residual = residual_2d is not None
        ctx.res_dtype = None if residual_2d is None else residual_2d.dtype
        ctx.base_out_dtype = None if base_out_2d is None else base_out_2d.dtype
        ctx.out_dtype = out_dtype
        ctx.scale = float(scale)
        ctx.use_sm90 = bool(use_sm90)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        xc, ac, bc, h_bf16, wc = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_base_out = ctx.has_base_out and ctx.needs_input_grad[2]
        need_a = ctx.needs_input_grad[3]
        need_b = ctx.needs_input_grad[4]
        need_res = ctx.has_residual and ctx.needs_input_grad[5]

        if ctx.has_base_weight and ctx.needs_input_grad[1]:
            raise UnmergedLoraError(
                "frozen base_weight must not require grad in Hy4.1-flash unmerged LoRA"
            )

        dx = d_base_out = da = db = d_res = None
        if not (need_x or need_base_out or need_a or need_b or need_res):
            return dx, None, d_base_out, da, db, d_res, None, None, None

        t_size = xc.shape[0]
        if t_size == 0:
            if need_x:
                dx = torch.empty_like(xc)
            if need_base_out:
                d_base_out = torch.empty(
                    (0, bc.shape[0]), device=xc.device, dtype=ctx.base_out_dtype
                )
            if need_a:
                da = torch.zeros_like(ac)
            if need_b:
                db = torch.zeros_like(bc)
            if need_res:
                d_res = torch.empty((0, bc.shape[0]), device=xc.device, dtype=ctx.res_dtype)
            return dx, None, d_base_out, da, db, d_res, None, None, None

        with torch.amp.autocast(device_type="cuda", enabled=False):
            g_f32 = grad_out.to(torch.float32).contiguous()
            dd = g_f32 * ctx.scale
            launched: list[str] = []

            if need_base_out:
                d_base_out = g_f32.to(ctx.base_out_dtype)
            if need_res:
                d_res = g_f32.to(ctx.res_dtype)

            if need_b:
                db = lora_ieee_matmul(dd, h_bf16, a_t=True, out_dtype=torch.bfloat16)
                launched.append(IEEE_MATMUL_KERNEL_ID)

            dh = None
            if need_a or need_x:
                dh = lora_ieee_matmul(dd, bc, out_dtype=torch.float32)
                launched.append(IEEE_MATMUL_KERNEL_ID)

            if need_a:
                assert dh is not None
                da = lora_ieee_matmul(dh, xc, a_t=True, out_dtype=torch.bfloat16)
                launched.append(IEEE_MATMUL_KERNEL_ID)

            if need_x:
                assert dh is not None
                dx_lora = lora_ieee_matmul(dh, ac, out_dtype=torch.float32)
                launched.append(IEEE_MATMUL_KERNEL_ID)
                if ctx.has_base_weight:
                    if ctx.out_dtype == torch.float32 or grad_out.dtype == torch.float32:
                        dx_base_f32 = lora_ieee_matmul(g_f32, wc, out_dtype=torch.float32)
                        dx = (dx_base_f32 + dx_lora).to(torch.bfloat16)
                        launched.append(IEEE_MATMUL_KERNEL_ID)
                    else:
                        dx_base = _det_base_dinput(
                            grad_out.to(torch.bfloat16).contiguous(), wc, ctx.use_sm90
                        )
                        dx = (dx_base.to(torch.float32) + dx_lora).to(torch.bfloat16)
                        launched.append(
                            "rl_engine.backends.cuda.gemm.det_gemm"
                            if ctx.use_sm90
                            else "rl_engine.backends.shared.triton.gemm.det_gemm._triton_tree_gemm"
                        )
                else:
                    dx = dx_lora.to(torch.bfloat16)

            if launched:
                record_backward(
                    "hy41_unmerged_lora",
                    kernel_id="+".join(dict.fromkeys(launched)),
                    impl="exact_hy41_unmerged_lora_ieee_bwd",
                    family="triton",
                )

        return dx, None, d_base_out, da, db, d_res, None, None, None


def hy41_unmerged_lora_linear(
    x: Tensor,
    lora_a: Tensor,
    lora_b: Tensor,
    *,
    alpha: float,
    base_weight: Tensor | None = None,
    base_out: Tensor | None = None,
    residual: Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    merge: bool = False,
) -> Tensor:
    """Apply deterministic unmerged LoRA: ``FP32(base) + (alpha/r) * (BF16(x A^T) B^T)``."""
    if merge:
        raise UnmergedLoraError(
            "silent weight merge (merge=True) is forbidden under hy41-unmerged-lora-v1"
        )
    if (base_weight is None) == (base_out is None):
        raise UnmergedLoraError("provide exactly one of base_weight or base_out")
    if not isinstance(x, Tensor) or x.ndim < 2:
        raise ValueError(f"x must be a tensor with ndim >= 2, got {type(x)!r}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"x must be bfloat16, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError(f"x must be on CUDA, got {x.device}")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise UnmergedLoraError(f"alpha must be finite and > 0, got {alpha!r}")

    in_features = int(x.shape[-1])
    lead_shape = x.shape[:-1]
    if base_weight is not None:
        if base_weight.ndim != 2 or base_weight.shape[1] != in_features:
            raise UnmergedLoraError(
                f"base_weight must be [out, {in_features}], got {tuple(base_weight.shape)}"
            )
        if base_weight.dtype != torch.bfloat16:
            raise TypeError(f"base_weight must be bfloat16, got {base_weight.dtype}")
        if base_weight.device != x.device:
            raise ValueError(f"base_weight on {base_weight.device}, expected {x.device}")
        if base_weight.requires_grad:
            raise UnmergedLoraError("frozen base_weight must not require grad")
        out_features = int(base_weight.shape[0])
    else:
        assert base_out is not None
        if base_out.shape[:-1] != lead_shape:
            raise UnmergedLoraError(
                f"base_out leading shape {tuple(base_out.shape[:-1])} != x {tuple(lead_shape)}"
            )
        if base_out.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"base_out must be bfloat16 or float32, got {base_out.dtype}")
        if base_out.device != x.device:
            raise ValueError(f"base_out on {base_out.device}, expected {x.device}")
        out_features = int(base_out.shape[-1])

    rank, _ = _validate_lora_factors(lora_a, lora_b, in_features, out_features)
    if lora_a.device != x.device or lora_b.device != x.device:
        raise ValueError("lora_a and lora_b must be on the same device as x")

    if residual is not None:
        if residual.shape != (*lead_shape, out_features):
            raise UnmergedLoraError(
                f"residual shape {tuple(residual.shape)} != {(*lead_shape, out_features)}"
            )
        if residual.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"residual must be bfloat16 or float32, got {residual.dtype}")
        if residual.device != x.device:
            raise ValueError(f"residual on {residual.device}, expected {x.device}")

    use_sm90 = _sm90_det_gemm_ready(x.device)
    if not _TRITON_AVAILABLE or (base_weight is not None and not use_sm90 and not _TREE_TRITON):
        raise RuntimeError("Hy4.1-flash unmerged LoRA requires Triton (and SM90 or K-tree GEMM)")

    scale = float(alpha) / rank
    x_2d = x.reshape(-1, in_features)
    bo_2d = None if base_out is None else base_out.reshape(-1, out_features)
    res_2d = None if residual is None else residual.reshape(-1, out_features)
    out_2d = _Hy41UnmergedLoraLinearFn.apply(
        x_2d, base_weight, bo_2d, lora_a, lora_b, res_2d, scale, use_sm90, out_dtype
    )
    return out_2d.reshape(*lead_shape, out_features)


def hy41_unmerged_lora_packed_slices(
    x: Tensor,
    packed_base_weight: Tensor,
    slice_widths: Sequence[int],
    slice_adapters: Sequence[Hy41LoraAdapter | None],
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Apply unmerged LoRA slices over a packed projection (``fused_qkv_a`` / ``gate_up``).

    Each slice's frozen base rows and optional unmerged LoRA adapter are evaluated
    with the exact same deterministic contract as standalone projections, so packed
    rollout execution and split trainer execution match bit-for-bit.
    """
    if not isinstance(x, Tensor) or x.ndim < 2:
        raise ValueError(f"x must be a tensor with ndim >= 2, got {type(x)!r}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"x must be bfloat16, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError(f"x must be on CUDA, got {x.device}")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")
    if len(slice_widths) == 0 or len(slice_widths) != len(slice_adapters):
        raise UnmergedLoraError(
            "slice_widths and slice_adapters must be non-empty and have identical length"
        )
    if any(w <= 0 for w in slice_widths):
        raise UnmergedLoraError(f"all slice_widths must be > 0, got {tuple(slice_widths)}")
    total_out = sum(int(w) for w in slice_widths)
    in_features = int(x.shape[-1])
    if packed_base_weight.ndim != 2 or packed_base_weight.shape != (total_out, in_features):
        raise UnmergedLoraError(
            f"packed_base_weight must have shape ({total_out}, {in_features}), "
            f"got {tuple(packed_base_weight.shape)}"
        )
    if packed_base_weight.dtype != torch.bfloat16:
        raise TypeError(f"packed_base_weight must be bfloat16, got {packed_base_weight.dtype}")
    if packed_base_weight.device != x.device:
        raise ValueError(f"packed_base_weight on {packed_base_weight.device}, expected {x.device}")
    if packed_base_weight.requires_grad:
        raise UnmergedLoraError("packed_base_weight must be frozen (requires_grad=False)")

    use_sm90 = _sm90_det_gemm_ready(x.device)
    if not _TRITON_AVAILABLE or (not use_sm90 and not _TREE_TRITON):
        raise RuntimeError("Hy4.1-flash unmerged LoRA requires Triton (and SM90 or K-tree GEMM)")
    lead_shape = x.shape[:-1]
    x_2d = x.reshape(-1, in_features)
    outputs: list[Tensor] = []
    offset = 0
    for width, adapter in zip(slice_widths, slice_adapters, strict=True):
        w_slice = packed_base_weight[offset : offset + width].contiguous()
        offset += width
        if adapter is None:
            y_slice = _Hy41FrozenBaseLinearFn.apply(x_2d, w_slice, use_sm90, out_dtype)
            outputs.append(y_slice.reshape(*lead_shape, width))
        else:
            if adapter.out_features != width or adapter.in_features != in_features:
                raise UnmergedLoraError(
                    f"slice adapter shape {(adapter.out_features, adapter.in_features)} != "
                    f"({width}, {in_features})"
                )
            outputs.append(
                hy41_unmerged_lora_linear(
                    x,
                    adapter.lora_a,
                    adapter.lora_b,
                    alpha=adapter.alpha,
                    base_weight=w_slice,
                    out_dtype=out_dtype,
                )
            )
    return torch.cat(outputs, dim=-1)


def hy41_unmerged_lora_reference_fp64(
    x: Tensor,
    lora_a: Tensor,
    lora_b: Tensor,
    *,
    alpha: float,
    base_weight: Tensor | None = None,
    base_out: Tensor | None = None,
    residual: Tensor | None = None,
) -> Tensor:
    """Independent FP64 golden for unmerged LoRA forward (and autograd backward)."""
    if (base_weight is None) == (base_out is None):
        raise UnmergedLoraError("provide exactly one of base_weight or base_out")
    x_d = x.double()
    a_d = lora_a.double()
    b_d = lora_b.double()
    scale = float(alpha) / lora_a.shape[0]
    y_base = F.linear(x_d, base_weight.double()) if base_weight is not None else base_out.double()
    h = F.linear(x_d, a_d)
    delta = F.linear(h, b_d)
    out = y_base + scale * delta
    if residual is not None:
        out = out + residual.double()
    return out


__all__ = [
    "CANONICAL_ORIENTATION",
    "CONTRACT",
    "HY41_ATTN_TARGETS",
    "HY41_DENSE_MLP_TARGETS",
    "HY41_EXPERT_LEAVES",
    "HY41_LATENT_TARGETS",
    "HY41_SHARED_MLP_TARGETS",
    "MANIFEST_SCHEMA_VERSION",
    "AdapterEntry",
    "AdapterManifest",
    "Hy41LoraAdapter",
    "UnmergedLoraError",
    "adapter_pair_checksum",
    "hy41_unmerged_lora_linear",
    "hy41_unmerged_lora_packed_slices",
    "hy41_unmerged_lora_reference_fp64",
    "tensor_sha256",
    "validate_hy41_target_name",
]
