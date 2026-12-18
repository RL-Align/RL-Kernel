# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA sparse attention forward contract; see docs/contracts/dsa_sparse_attn_fwd.md."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor

DSA_SPARSE_FWD_SM90_PROFILE = "kimi-k31-dsa-fwd-flashmla-sm90-v1"
DSA_SPARSE_FWD_SM100_PROFILE = "kimi-k31-dsa-fwd-flashmla-sm100-v1"
DSA_SPARSE_FWD_FLASHMLA_PROFILES = frozenset(
    {
        DSA_SPARSE_FWD_SM90_PROFILE,
        DSA_SPARSE_FWD_SM100_PROFILE,
    }
)
DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE = "kimi-k31-dsa-fwd-reference-fp32-v1"
DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE = "kimi-k31-dsa-fwd-reference-fp64-v1"
DSA_SPARSE_FWD_VALID_PROFILES = frozenset(
    {
        DSA_SPARSE_FWD_SM90_PROFILE,
        DSA_SPARSE_FWD_SM100_PROFILE,
        DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
        DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE,
    }
)

DSA_SPARSE_MAX_TOPK = 2048
DSA_SPARSE_INDEX_ALIGN = 128  # FlashMLA requires topk % 128 == 0 (SM90: 2*64, SM100 head128: 128)
DSA_SPARSE_FLASHMLA_HEAD_BUCKETS = (64, 128)
DSA_SPARSE_SM100_HEAD_BUCKET = 128
DSA_SPARSE_MAX_HEADS = 128
DSA_SPARSE_VALID_GATHER_MODES = frozenset({"auto", "zero_copy", "explicit_gather"})
DSA_SPARSE_INT32_MAX = 0x7FFF_FFFF

KIMI_K31_PINNED_REVISION = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
KIMI_K31_DSA_LAYERS = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    92,
    93,
)

_DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def align_topk_width(width: int, align: int = DSA_SPARSE_INDEX_ALIGN) -> int:
    """Round ``width`` up to the smallest positive multiple of ``align``."""
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    if isinstance(align, bool) or not isinstance(align, int) or align <= 0:
        raise ValueError(f"align must be a positive integer, got {align!r}")
    return ((width + align - 1) // align) * align


def padded_head_count(num_heads: int, *, profile: str = DSA_SPARSE_FWD_SM90_PROFILE) -> int:
    """Return the FlashMLA head bucket covering ``num_heads`` for ``profile``.

    On SM90, FlashMLA uses one unified kernel template for ``H_pad in {64, 128}`` so TP shards
    across both buckets are bit-identical. On SM100 (Blackwell B100/B200), FlashMLA dispatches
    ``head64`` (1-CTA, ``B_TOPK=64``) and ``head128`` (2-CTA, ``B_TOPK=128``) to distinct UMMA
    kernels whose online-softmax rescale boundaries differ by 1-2 ULPs; unifying SM100 onto
    ``H_pad=128`` guarantees exact 0-bit-diff TP invariance across ``TP=1..16``.
    """
    if isinstance(num_heads, bool) or not isinstance(num_heads, int):
        raise ValueError(f"num_heads must be an integer, got {num_heads!r}")
    if not 1 <= num_heads <= DSA_SPARSE_MAX_HEADS:
        raise ValueError(f"num_heads must be in [1, {DSA_SPARSE_MAX_HEADS}], got {num_heads}")
    if profile == DSA_SPARSE_FWD_SM100_PROFILE:
        return DSA_SPARSE_SM100_HEAD_BUCKET
    for bucket in DSA_SPARSE_FLASHMLA_HEAD_BUCKETS:
        if num_heads <= bucket:
            return bucket
    raise ValueError(f"num_heads={num_heads} exceeds supported FlashMLA buckets")


def default_dsa_flashmla_profile(device: torch.device | int | None = None) -> str:
    """Return the strict FlashMLA DSA profile matching ``device`` (SM90 or SM100)."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise ValueError("default_dsa_flashmla_profile requires NVIDIA CUDA")
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    if major == 9:
        return DSA_SPARSE_FWD_SM90_PROFILE
    if major == 10:
        return DSA_SPARSE_FWD_SM100_PROFILE
    raise ValueError(
        f"no strict FlashMLA DSA profile is qualified for SM{major}{minor}; "
        "supported architectures are SM90 (Hopper) and SM100 (Blackwell B100/B200)"
    )


def normalize_packed_kv(kv: Tensor, d_qk: int) -> Tensor:
    """Normalize packed latent KV ``[S_kv, d_qk]`` or ``[S_kv, 1, d_qk]`` to ``[S_kv, 1, d_qk]``."""
    if kv.ndim == 2:
        if kv.shape[1] != d_qk:
            raise ValueError(f"kv must have shape [S_kv, {d_qk}], got {tuple(kv.shape)}")
        return kv.unsqueeze(1)
    if kv.ndim == 3:
        if kv.shape[1] != 1 or kv.shape[2] != d_qk:
            raise ValueError(f"kv must have shape [S_kv, 1, {d_qk}], got {tuple(kv.shape)}")
        return kv
    raise ValueError(f"kv must be 2-D or 3-D, got {kv.ndim}-D tensor {tuple(kv.shape)}")


def normalize_paged_kv(kv_cache: Tensor, d_qk: int) -> Tensor:
    """Normalize paged latent KV to ``[num_blocks, block_size, 1, d_qk]`` without copying."""
    if kv_cache.ndim == 3:
        if kv_cache.shape[2] != d_qk:
            raise ValueError(
                f"kv_cache must have shape [num_blocks, block_size, {d_qk}], "
                f"got {tuple(kv_cache.shape)}"
            )
        return kv_cache.unsqueeze(2)
    if kv_cache.ndim == 4:
        if kv_cache.shape[2] != 1 or kv_cache.shape[3] != d_qk:
            raise ValueError(
                f"kv_cache must have shape [num_blocks, block_size, 1, {d_qk}], "
                f"got {tuple(kv_cache.shape)}"
            )
        return kv_cache
    raise ValueError(
        f"kv_cache must be 3-D or 4-D, got {kv_cache.ndim}-D tensor {tuple(kv_cache.shape)}"
    )


def check_forward_only_grad(q: Tensor, kv: Tensor, indices: Tensor) -> None:
    """Fail closed when differentiable inputs are passed to the forward-only DSA op.

    Sparse indices are a frozen discrete selection (RFC #924 Item 18 policy). Training
    autograd graphs must go through the dedicated Item 18 backward wrapper; calling under
    ``torch.no_grad()`` remains permitted.
    """
    if indices.requires_grad:
        raise ValueError("indices must not require grad (frozen indexer policy)")
    if torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad):
        raise RuntimeError(
            "dsa_sparse_attention_fwd is forward-only; use the Item 18 autograd function "
            "for training or call under torch.no_grad()"
        )


def is_flat_paged_bf16(kv_cache: Tensor, d_qk: int) -> tuple[bool, str]:
    """Check whether a paged KV cache supports zero-copy flat physical-slot indexing.

    Zero-copy flat indexing views ``[num_blocks, block_size, 1, d_qk]`` as
    ``[num_blocks * block_size, 1, d_qk]`` with uniform row stride ``d_qk``.
    This is valid only when:
      1. ``kv_cache`` is BF16 with unit last-dim stride,
      2. intra-block row stride equals ``d_qk`` (contiguous rows within a block),
      3. inter-block stride equals ``block_size * d_qk`` (no padding between blocks), and
      4. ``num_blocks * block_size <= INT32_MAX`` (FlashMLA indices are int32).
    """
    kv4 = normalize_paged_kv(kv_cache, d_qk)
    num_blocks, block_size, _, _ = kv4.shape
    if kv4.dtype != torch.bfloat16:
        return False, f"kv_cache dtype is {kv4.dtype}, expected bfloat16"
    if kv4.stride(3) != 1:
        return False, f"kv_cache last-dim stride is {kv4.stride(3)}, expected 1"
    if block_size > 1 and kv4.stride(1) != d_qk:
        return False, f"kv_cache intra-block stride is {kv4.stride(1)}, expected {d_qk}"
    if num_blocks > 1 and kv4.stride(0) != block_size * d_qk:
        return (
            False,
            f"kv_cache inter-block stride is {kv4.stride(0)}, expected {block_size * d_qk}",
        )
    total_slots = num_blocks * block_size
    if total_slots > DSA_SPARSE_INT32_MAX:
        return False, f"total paged slots {total_slots} exceed int32 max ({DSA_SPARSE_INT32_MAX})"
    return True, "flat contiguous BF16 paged KV cache"


@dataclass(frozen=True)
class DSASparseAttnContract:
    """Numerical and geometric contract for Kimi-K3.1 absorbed sparse MLA forward.

    The absorbed core computes sparse multi-query latent attention over up to ``top_k``
    selected keys per query:
      - ``q``: BF16 ``[T_q, num_heads, kv_lora_rank + qk_extra_head_dim]``
      - ``kv``: BF16 ``[S_kv, 1, kv_lora_rank + qk_extra_head_dim]`` (or paged blocks)
      - ``indices``: int32 ``[T_q, K]`` (``-1`` padded, ``K <= top_k``)

    Before attention runs, every query row's valid indices are canonicalized into
    **strictly ascending logical key order** with ``-1`` padding last (aligned to a
    multiple of 128). The output is BF16 ``[T_q, num_heads, kv_lora_rank]`` and FP32
    natural-log ``lse`` ``[T_q, num_heads]`` (``+inf`` and zero output if a row has
    zero valid keys).
    """

    num_heads: int
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_extra_head_dim: int = 64
    top_k: int = 2048
    softmax_scale: float | None = None
    index_order: str = "ascending"
    use_attn_sink: bool = False
    lse_base: str = "natural"
    kv_dtype: str = "bfloat16"
    profile: str = DSA_SPARSE_FWD_SM90_PROFILE

    def __post_init__(self) -> None:
        for name in ("num_heads", "kv_lora_rank", "qk_nope_head_dim", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if (
            isinstance(self.qk_extra_head_dim, bool)
            or not isinstance(self.qk_extra_head_dim, int)
            or self.qk_extra_head_dim < 0
        ):
            raise ValueError(
                f"qk_extra_head_dim must be a non-negative integer, got {self.qk_extra_head_dim!r}"
            )
        if not 1 <= self.num_heads <= DSA_SPARSE_MAX_HEADS:
            raise ValueError(
                f"num_heads must be in [1, {DSA_SPARSE_MAX_HEADS}], got {self.num_heads}"
            )
        if not 1 <= self.top_k <= DSA_SPARSE_MAX_TOPK:
            raise ValueError(f"top_k must be in [1, {DSA_SPARSE_MAX_TOPK}], got {self.top_k}")
        if self.profile not in DSA_SPARSE_FWD_VALID_PROFILES:
            raise ValueError(
                f"profile must be one of {sorted(DSA_SPARSE_FWD_VALID_PROFILES)}, "
                f"got {self.profile!r}"
            )
        if self.profile in DSA_SPARSE_FWD_FLASHMLA_PROFILES:
            if self.kv_lora_rank != 512:
                raise ValueError(
                    f"FlashMLA profile {self.profile!r} requires kv_lora_rank == 512, "
                    f"got {self.kv_lora_rank}"
                )
            if self.d_qk not in (512, 576):
                raise ValueError(
                    f"FlashMLA profile {self.profile!r} requires d_qk in (512, 576), "
                    f"got {self.d_qk}"
                )
            if self.kv_dtype != "bfloat16":
                raise ValueError(
                    f"FlashMLA profile {self.profile!r} requires kv_dtype == 'bfloat16', "
                    f"got {self.kv_dtype!r}"
                )
        if self.index_order != "ascending":
            raise ValueError(
                "index_order must be 'ascending'; other orderings are unqualified in strict mode"
            )
        if not isinstance(self.use_attn_sink, bool) or self.use_attn_sink:
            raise ValueError("Kimi-K3.1 DSA has no attention sink; use_attn_sink must be False")
        if self.lse_base != "natural":
            raise ValueError("lse_base must be 'natural' (matches FlashMLA and cuDNN backward)")
        if self.kv_dtype not in _DTYPE_BY_NAME:
            raise ValueError(
                f"kv_dtype must be one of {sorted(_DTYPE_BY_NAME)}, got {self.kv_dtype!r}"
            )

        scale = (
            float((self.qk_nope_head_dim + self.qk_extra_head_dim) ** -0.5)
            if self.softmax_scale is None
            else self.softmax_scale
        )
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValueError(f"softmax_scale must be a positive finite float, got {scale!r}")
        object.__setattr__(self, "softmax_scale", float(scale))

    @property
    def d_qk(self) -> int:
        return self.kv_lora_rank + self.qk_extra_head_dim

    @property
    def d_v(self) -> int:
        return self.kv_lora_rank

    @property
    def q_unabsorbed_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_extra_head_dim

    @property
    def resolved_softmax_scale(self) -> float:
        assert self.softmax_scale is not None
        return float(self.softmax_scale)

    @property
    def padded_heads(self) -> int:
        return padded_head_count(self.num_heads, profile=self.profile)

    @property
    def padded_top_k(self) -> int:
        return align_topk_width(self.top_k, DSA_SPARSE_INDEX_ALIGN)

    @property
    def torch_kv_dtype(self) -> torch.dtype:
        return _DTYPE_BY_NAME[self.kv_dtype]

    def _validate_q_and_indices(
        self,
        q: Tensor,
        indices: Tensor,
        *,
        expected_dtype: torch.dtype,
    ) -> tuple[int, int]:
        if q.ndim != 3:
            raise ValueError(f"q must be 3-D [T_q, H, D_qk], got {tuple(q.shape)}")
        t_q, heads, d_qk = q.shape
        if heads != self.num_heads or d_qk != self.d_qk:
            raise ValueError(
                f"q shape {tuple(q.shape)} does not match contract "
                f"[T_q, {self.num_heads}, {self.d_qk}]"
            )
        if q.dtype != expected_dtype:
            raise ValueError(f"q dtype must be {expected_dtype}, got {q.dtype}")
        if q.stride(-1) != 1:
            raise ValueError(f"q must be contiguous on its last dimension, got stride {q.stride()}")

        if indices.ndim != 2:
            raise ValueError(f"indices must be 2-D [T_q, K], got {tuple(indices.shape)}")
        if indices.shape[0] != t_q:
            raise ValueError(f"indices rows ({indices.shape[0]}) must match q tokens ({t_q})")
        k_width = int(indices.shape[1])
        if not 1 <= k_width <= self.top_k:
            raise ValueError(f"indices width must be in [1, {self.top_k}], got {k_width}")
        if indices.dtype != torch.int32:
            raise ValueError(f"indices dtype must be int32, got {indices.dtype}")
        if indices.device != q.device:
            raise ValueError(f"indices must be on {q.device}, got {indices.device}")
        if indices.stride(-1) != 1:
            raise ValueError(
                f"indices must be contiguous on its last dimension, got stride {indices.stride()}"
            )
        return t_q, k_width

    def validate_packed(
        self,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        *,
        seq_starts: Tensor | None = None,
        check_indices: bool = True,
    ) -> Tensor:
        """Validate packed inputs and return KV normalized to ``[S_kv, 1, D_qk]``."""
        expected_dtype = self.torch_kv_dtype
        t_q, _ = self._validate_q_and_indices(q, indices, expected_dtype=expected_dtype)
        kv3 = normalize_packed_kv(kv, self.d_qk)
        if kv3.dtype != expected_dtype:
            raise ValueError(f"kv dtype must be {expected_dtype}, got {kv3.dtype}")
        if kv3.device != q.device:
            raise ValueError(f"kv must be on {q.device}, got {kv3.device}")
        if kv3.stride(-1) != 1:
            raise ValueError(
                f"kv must be contiguous on its last dimension, got stride {kv3.stride()}"
            )
        s_kv = kv3.shape[0]
        if s_kv > DSA_SPARSE_INT32_MAX:
            raise ValueError(f"kv length {s_kv} exceeds int32 max ({DSA_SPARSE_INT32_MAX})")
        if seq_starts is not None:
            if seq_starts.ndim != 1 or seq_starts.shape[0] != t_q:
                raise ValueError(
                    f"seq_starts must have shape [{t_q}], got {tuple(seq_starts.shape)}"
                )
            if seq_starts.dtype != torch.int32:
                raise ValueError(f"seq_starts dtype must be int32, got {seq_starts.dtype}")
            if seq_starts.device != q.device:
                raise ValueError(f"seq_starts must be on {q.device}, got {seq_starts.device}")
            if check_indices and t_q > 0 and bool((seq_starts < 0).any()):
                raise ValueError("seq_starts must be non-negative")
        return kv3

    def validate_paged(
        self,
        q: Tensor,
        kv_cache: Tensor,
        block_table: Tensor,
        token_req: Tensor,
        local_indices: Tensor,
        *,
        seq_lens: Tensor | None = None,
        gather_mode: str = "auto",
        check_indices: bool = True,
    ) -> Tensor:
        """Validate paged inputs and return KV cache normalized to ``[B, BS, 1, D_qk]``."""
        if gather_mode not in DSA_SPARSE_VALID_GATHER_MODES:
            raise ValueError(
                f"gather_mode must be one of {sorted(DSA_SPARSE_VALID_GATHER_MODES)}, "
                f"got {gather_mode!r}"
            )
        expected_dtype = self.torch_kv_dtype
        t_q, _ = self._validate_q_and_indices(q, local_indices, expected_dtype=expected_dtype)
        kv4 = normalize_paged_kv(kv_cache, self.d_qk)
        if kv4.dtype != expected_dtype:
            raise ValueError(f"kv_cache dtype must be {expected_dtype}, got {kv4.dtype}")
        if kv4.device != q.device:
            raise ValueError(f"kv_cache must be on {q.device}, got {kv4.device}")
        if kv4.stride(-1) != 1:
            raise ValueError(
                f"kv_cache must be contiguous on its last dimension, got stride {kv4.stride()}"
            )
        num_blocks, block_size, _, _ = kv4.shape
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError(
                "kv_cache num_blocks and block_size must be positive, "
                f"got {(num_blocks, block_size)}"
            )

        if block_table.ndim != 2 or block_table.dtype != torch.int32:
            raise ValueError(
                f"block_table must be 2-D int32 [R, max_blocks], "
                f"got {tuple(block_table.shape)} {block_table.dtype}"
            )
        if block_table.device != q.device:
            raise ValueError(f"block_table must be on {q.device}, got {block_table.device}")
        if block_table.stride(-1) != 1:
            raise ValueError("block_table must be contiguous on its last dimension")
        num_reqs = block_table.shape[0]

        if token_req.ndim != 1 or token_req.shape[0] != t_q:
            raise ValueError(f"token_req must have shape [{t_q}], got {tuple(token_req.shape)}")
        if token_req.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"token_req must be int32 or int64, got {token_req.dtype}")
        if not check_indices and token_req.dtype != torch.int32:
            raise ValueError(
                "token_req must be int32 when check_indices=False "
                f"(avoids silent int64->int32 truncation and allocations), got {token_req.dtype}"
            )
        if token_req.device != q.device:
            raise ValueError(f"token_req must be on {q.device}, got {token_req.device}")
        if check_indices and t_q > 0:
            req64 = token_req.long()
            if bool((req64 < 0).any() | (req64 >= num_reqs).any()):
                raise ValueError(f"token_req entries must lie in [0, {num_reqs})")

        if seq_lens is not None:
            if seq_lens.ndim != 1 or seq_lens.shape[0] != num_reqs:
                raise ValueError(
                    f"seq_lens must have shape [{num_reqs}], got {tuple(seq_lens.shape)}"
                )
            if seq_lens.dtype != torch.int32:
                raise ValueError(f"seq_lens must be int32, got {seq_lens.dtype}")
            if seq_lens.device != q.device:
                raise ValueError(f"seq_lens must be on {q.device}, got {seq_lens.device}")
            if check_indices and num_reqs > 0:
                max_capacity = block_table.shape[1] * block_size
                if bool((seq_lens < 0).any() | (seq_lens.long() > max_capacity).any()):
                    raise ValueError(f"seq_lens must lie in [0, {max_capacity}]")

        if gather_mode == "zero_copy":
            eligible, reason = is_flat_paged_bf16(kv4, self.d_qk)
            if not eligible:
                raise ValueError(
                    f"gather_mode='zero_copy' rejected non-flat/incompatible kv_cache: {reason}"
                )
        return kv4

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_heads": self.num_heads,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_extra_head_dim": self.qk_extra_head_dim,
            "d_qk": self.d_qk,
            "d_v": self.d_v,
            "top_k": self.top_k,
            "padded_top_k": self.padded_top_k,
            "padded_heads": self.padded_heads,
            "softmax_scale": self.resolved_softmax_scale,
            "index_order": self.index_order,
            "use_attn_sink": self.use_attn_sink,
            "lse_base": self.lse_base,
            "kv_dtype": self.kv_dtype,
            "profile": self.profile,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DSASparseAttnProvenance:
    """Observable execution provenance for RFC #924 Item 06 / #872 operator traces."""

    profile: str
    requested_backend: str
    actual_backend: str
    flashmla_version: str | None
    device_capability: tuple[int, int] | None
    gather_mode_requested: str
    gather_mode_actual: str
    num_heads: int
    padded_heads: int
    d_qk: int
    d_v: int
    top_k: int
    padded_top_k: int
    index_order: str
    softmax_scale: float
    fallback: bool
    contract_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "flashmla_version": self.flashmla_version,
            "device_capability": (
                None if self.device_capability is None else list(self.device_capability)
            ),
            "gather_mode_requested": self.gather_mode_requested,
            "gather_mode_actual": self.gather_mode_actual,
            "num_heads": self.num_heads,
            "padded_heads": self.padded_heads,
            "d_qk": self.d_qk,
            "d_v": self.d_v,
            "top_k": self.top_k,
            "padded_top_k": self.padded_top_k,
            "index_order": self.index_order,
            "softmax_scale": self.softmax_scale,
            "fallback": self.fallback,
            "contract_fingerprint": self.contract_fingerprint,
        }


@dataclass(frozen=True)
class DSASparseAttnAux:
    """Auxiliary outputs saved for Item 18 backward and Item 06 provenance tracing.

    Coordinate space of ``canonical_indices`` (always ordered by strictly ascending logical key
    position per row, with ``-1`` padding aligned to a multiple of 128):
      - Packed mode (``dsa_sparse_attention_fwd``): packed global KV row indices
        (``logical_key + seq_starts[row]`` when ``seq_starts`` is given).
      - Paged ``zero_copy`` mode: flat physical KV slot indices
        (``phys_block * block_size + offset`` indexing ``kv_cache.view(-1, 1, D_qk)``), ordered
        by ascending logical key position (so physical slots themselves need not be monotone).
      - Paged ``explicit_gather`` mode: request-local ascending logical key positions (while
        ``compact_indices`` holds contiguous row indices into ``workspace``).
    """

    canonical_indices: Tensor  # int32 [T_q, 1, K_pad], coordinate space per mode above
    topk_lengths: Tensor  # int32 [T_q], exact valid count per query row
    max_logits: Tensor | None  # FP32 [T_q, H] (natural-log space, -inf if empty)
    provenance: DSASparseAttnProvenance
    workspace: Tensor | None = None  # optional compact BF16 KV workspace if explicit_gather ran
    compact_indices: Tensor | None = None  # optional compact [T_q, 1, K_pad] indices for workspace


def kimi_k31_dsa_sparse_attn_contract(
    text_config: Mapping[str, Any],
    *,
    tp_size: int = 1,
    profile: str = DSA_SPARSE_FWD_SM90_PROFILE,
) -> DSASparseAttnContract:
    """Build and fail-closed validate a contract from Kimi-K3.1-Pro ``text_config``."""
    if isinstance(tp_size, bool) or not isinstance(tp_size, int) or tp_size <= 0:
        raise ValueError(f"tp_size must be a positive integer, got {tp_size!r}")
    if "dsa_config" not in text_config or not isinstance(text_config["dsa_config"], Mapping):
        raise ValueError("Kimi-K3.1 text_config must provide a dsa_config mapping")
    dsa_cfg = text_config["dsa_config"]

    num_heads = int(text_config["num_attention_heads"])
    if num_heads != 96:
        raise ValueError(f"Pinned Kimi-K3.1-Pro expects num_attention_heads == 96, got {num_heads}")
    if num_heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads ({num_heads}) must be divisible by tp_size ({tp_size})"
        )

    kv_lora_rank = int(text_config["kv_lora_rank"])
    qk_nope_head_dim = int(text_config["qk_nope_head_dim"])
    qk_rope_head_dim = int(text_config["qk_rope_head_dim"])
    v_head_dim = int(text_config["v_head_dim"])
    if (kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim) != (512, 128, 64, 128):
        raise ValueError(
            "Pinned Kimi-K3.1-Pro MLA dims must be "
            "(kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128), "
            f"got {(kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim)}"
        )

    if text_config.get("mla_use_nope") is not True:
        raise ValueError("Pinned Kimi-K3.1-Pro DSA requires mla_use_nope=True")
    if text_config.get("rope_scaling") is not None:
        raise ValueError(
            "Pinned Kimi-K3.1-Pro DSA expects rope_scaling=None, "
            f"got {text_config['rope_scaling']!r}"
        )

    quant_cfg = text_config.get("quantization_config")
    if isinstance(quant_cfg, Mapping) and quant_cfg.get("kv_cache_scheme") is not None:
        raise ValueError(
            "Kimi-K3.1 strict WS1 requires uncompressed BF16 latent KV (kv_cache_scheme=None), "
            f"got {quant_cfg.get('kv_cache_scheme')!r}"
        )

    if int(dsa_cfg.get("index_topk_freq", 1)) != 1:
        raise ValueError("Kimi-K3.1 DSA requires index_topk_freq == 1")
    top_k = int(dsa_cfg["index_topk"])
    if top_k != 2048:
        raise ValueError(f"Pinned Kimi-K3.1-Pro DSA expects index_topk == 2048, got {top_k}")

    return DSASparseAttnContract(
        num_heads=num_heads // tp_size,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_extra_head_dim=qk_rope_head_dim,
        top_k=top_k,
        softmax_scale=(qk_nope_head_dim + qk_rope_head_dim) ** -0.5,
        index_order="ascending",
        use_attn_sink=False,
        lse_base="natural",
        kv_dtype="bfloat16",
        profile=profile,
    )


__all__ = [
    "DSA_SPARSE_FLASHMLA_HEAD_BUCKETS",
    "DSA_SPARSE_FWD_FLASHMLA_PROFILES",
    "DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE",
    "DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE",
    "DSA_SPARSE_FWD_SM100_PROFILE",
    "DSA_SPARSE_FWD_SM90_PROFILE",
    "DSA_SPARSE_FWD_VALID_PROFILES",
    "DSA_SPARSE_INDEX_ALIGN",
    "DSA_SPARSE_INT32_MAX",
    "DSA_SPARSE_MAX_HEADS",
    "DSA_SPARSE_MAX_TOPK",
    "DSA_SPARSE_SM100_HEAD_BUCKET",
    "DSA_SPARSE_VALID_GATHER_MODES",
    "DSASparseAttnAux",
    "DSASparseAttnContract",
    "DSASparseAttnProvenance",
    "KIMI_K31_DSA_LAYERS",
    "KIMI_K31_PINNED_REVISION",
    "align_topk_width",
    "check_forward_only_grad",
    "default_dsa_flashmla_profile",
    "is_flat_paged_bf16",
    "kimi_k31_dsa_sparse_attn_contract",
    "normalize_packed_kv",
    "normalize_paged_kv",
    "padded_head_count",
]
