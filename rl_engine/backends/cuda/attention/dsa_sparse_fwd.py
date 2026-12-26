# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SM90/SM100 FlashMLA + native CUDA backend for Kimi-K3.1 DSA sparse attention forward.

Execution pipeline (strict WS1 / RFC #924 Item 17):
  1. Fail-closed capability checks: SM90/SM100 + pinned ``flash_mla`` + compiled ``rl_engine._C``.
  2. Ascending logical canonicalization (``kimi_k31_dsa_canonicalize_indices``) with exact
     ``topk_lengths`` and optional zero-copy physical-slot translation (post-sort, so physical
     block shuffling never perturbs reduction order).
  3. Zero-copy flat paged BF16 view (``gather_mode="auto"`` / ``"zero_copy"``) or exact bit-copy
     vectorized BF16 gather (``kimi_k31_dsa_gather_kv``) for strided/oversized KV caches or
     ``gather_mode="explicit_gather"``.
  4. Exact query head zero-padding to the profile's FlashMLA head bucket (``{64, 128}`` on SM90;
     unified ``128`` on SM100 for full ``TP=1..16`` bit equality) via ``kimi_k31_dsa_pad_q``.
  5. Pinned ``flash_mla_sparse_fwd`` with ``d_v=512``, ``attn_sink=None``, ``topk_length=lengths``,
     returning BF16 ``out [T_q, H, 512]`` and FP32 natural-log ``lse [T_q, H]``.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_FWD_SM90_PROFILE,
    DSA_SPARSE_FWD_SM100_PROFILE,
    DSA_SPARSE_INDEX_ALIGN,
    DSA_SPARSE_INT32_MAX,
    DSA_SPARSE_VALID_GATHER_MODES,
    DSASparseAttnAux,
    DSASparseAttnContract,
    DSASparseAttnProvenance,
    align_topk_width,
    check_forward_only_grad,
    is_flat_paged_bf16,
    normalize_paged_kv,
)
from rl_engine.kernels.ops.cuda.attention.flashmla import require_flashmla

_REQUIRED_EXT_SYMBOLS = (
    "kimi_k31_dsa_canonicalize_indices",
    "kimi_k31_dsa_gather_kv",
    "kimi_k31_dsa_pad_q",
)

# Error-flag bitmask matching csrc/cuda/attention/kimi_k31_dsa_fwd.cu.
_ERROR_FLAG_MESSAGES = (
    (1 << 0, "index smaller than -1"),
    (1 << 1, "index out of bounds (>= kv length or seq_len)"),
    (1 << 2, "duplicate valid key index within a query row"),
    (1 << 3, "logical block index exceeds block_table capacity"),
    (1 << 4, "negative physical block id in block_table"),
    (1 << 5, "physical slot out of bounds [0, total_slots) or overflows int32"),
    (1 << 6, "token_req out of bounds [0, num_reqs)"),
    (1 << 7, "negative seq_starts entry"),
)


def _ext() -> Any:
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError(
            "rl_engine._C extension is not built; build the CUDA extension with "
            "`pip install -e . --no-build-isolation` before invoking the SM90 DSA backend"
        ) from exc
    missing = [name for name in _REQUIRED_EXT_SYMBOLS if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(
            f"rl_engine._C lacks {missing}; rebuild the CUDA extension to include "
            "csrc/cuda/attention/kimi_k31_dsa_fwd.cu"
        )
    return ext


def cuda_dsa_fwd_ext_available() -> bool:
    """Return True when the compiled CUDA helper kernels are present in ``rl_engine._C``."""
    try:
        _ext()
    except RuntimeError:
        return False
    return True


@lru_cache(maxsize=8)
def _flashmla_supports_out(fn: Callable[..., Any]) -> bool:
    try:
        return "out" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _decode_error_flag(bits: int) -> None:
    if bits == 0:
        return
    reasons = [msg for mask, msg in _ERROR_FLAG_MESSAGES if bits & mask]
    if not reasons:
        reasons = [f"unknown error bitmask 0x{bits:x}"]
    raise ValueError(f"DSA sparse index validation failed: {'; '.join(reasons)}")


def _as_contiguous_i32(tensor: Tensor, name: str, *, check_indices: bool = True) -> Tensor:
    if tensor.dtype == torch.int32:
        return tensor if tensor.is_contiguous() else tensor.contiguous()
    if tensor.dtype == torch.int64:
        if not check_indices:
            raise ValueError(
                f"{name} must be int32 when check_indices=False "
                f"(avoids silent int64->int32 truncation and CUDA-graph allocations), "
                f"got {tensor.dtype}"
            )
        if tensor.numel() > 0 and bool(
            ((tensor < -(1 << 31)) | (tensor > DSA_SPARSE_INT32_MAX)).any()
        ):
            raise ValueError(f"{name} int64 entries overflow int32 range")
        return tensor.to(torch.int32).contiguous()
    raise ValueError(f"{name} must be int32 or int64, got {tensor.dtype}")


@dataclass
class DSADecodeBuffers:
    """Preallocated CUDA buffers for allocation-free, CUDA-graph-capturable DSA decode/prefill."""

    max_tokens: int
    k_pad: int
    contract: DSASparseAttnContract
    canonical_indices: Tensor  # int32 [max_tokens, 1, k_pad]
    topk_lengths: Tensor  # int32 [max_tokens]
    out_pad: Tensor  # BF16 [max_tokens, H_pad, d_v]
    error_flag: Tensor  # int32 [1]
    q_pad: Tensor | None = None  # BF16 [max_tokens, H_pad, d_qk]
    workspace: Tensor | None = None  # BF16 [max_tokens * k_pad, 1, d_qk]
    compact_indices: Tensor | None = None  # int32 [max_tokens, 1, k_pad]

    @classmethod
    def allocate(
        cls,
        *,
        max_tokens: int,
        contract: DSASparseAttnContract,
        device: torch.device | str,
        k_width: int | None = None,
        include_workspace: bool = False,
        force_q_pad: bool = False,
    ) -> DSADecodeBuffers:
        """Allocate reusable contiguous CUDA buffers for up to ``max_tokens`` query tokens."""
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"DSADecodeBuffers requires a CUDA device, got {dev}")
        width = contract.top_k if k_width is None else k_width
        if width > contract.top_k:
            raise ValueError(f"k_width ({width}) cannot exceed contract.top_k ({contract.top_k})")
        k_pad = align_topk_width(width, DSA_SPARSE_INDEX_ALIGN)
        h_pad = contract.padded_heads

        canonical_indices = torch.empty((max_tokens, 1, k_pad), dtype=torch.int32, device=dev)
        topk_lengths = torch.empty((max_tokens,), dtype=torch.int32, device=dev)
        out_pad = torch.empty((max_tokens, h_pad, contract.d_v), dtype=torch.bfloat16, device=dev)
        error_flag = torch.zeros((1,), dtype=torch.int32, device=dev)

        need_q_pad = force_q_pad or (contract.num_heads != h_pad)
        q_pad = (
            torch.zeros((max_tokens, h_pad, contract.d_qk), dtype=torch.bfloat16, device=dev)
            if need_q_pad
            else None
        )

        workspace: Tensor | None = None
        compact_indices: Tensor | None = None
        if include_workspace:
            total_rows = max_tokens * k_pad
            if total_rows > DSA_SPARSE_INT32_MAX:
                raise ValueError(
                    f"workspace rows ({total_rows}) exceed int32 max ({DSA_SPARSE_INT32_MAX})"
                )
            workspace = torch.empty(
                (total_rows, 1, contract.d_qk), dtype=torch.bfloat16, device=dev
            )
            compact_indices = torch.empty((max_tokens, 1, k_pad), dtype=torch.int32, device=dev)

        return cls(
            max_tokens=max_tokens,
            k_pad=k_pad,
            contract=contract,
            canonical_indices=canonical_indices,
            topk_lengths=topk_lengths,
            out_pad=out_pad,
            error_flag=error_flag,
            q_pad=q_pad,
            workspace=workspace,
            compact_indices=compact_indices,
        )

    def validate_for(
        self,
        t_q: int,
        k_pad: int,
        contract: DSASparseAttnContract,
        device: torch.device,
        *,
        need_workspace: bool = False,
    ) -> None:
        if t_q > self.max_tokens:
            raise ValueError(
                f"query tokens ({t_q}) exceed DSADecodeBuffers.max_tokens ({self.max_tokens})"
            )
        if k_pad != self.k_pad:
            raise ValueError(f"aligned k_pad ({k_pad}) != DSADecodeBuffers.k_pad ({self.k_pad})")
        if (
            self.contract.num_heads != contract.num_heads
            or self.contract.d_qk != contract.d_qk
            or self.contract.d_v != contract.d_v
        ):
            raise ValueError("DSADecodeBuffers geometry does not match contract")
        if self.canonical_indices.device != device:
            raise ValueError(
                f"DSADecodeBuffers device ({self.canonical_indices.device}) "
                f"!= input device ({device})"
            )
        if need_workspace and (self.workspace is None or self.compact_indices is None):
            raise ValueError(
                "explicit_gather with DSADecodeBuffers requires buffers allocated with "
                "include_workspace=True"
            )


def canonicalize_indices_cuda(
    indices: Tensor,
    *,
    seq_starts: Tensor | None = None,
    max_kv_len: int = -1,
    block_table: Tensor | None = None,
    token_req: Tensor | None = None,
    seq_lens: Tensor | None = None,
    block_size: int = 0,
    total_slots: int = 0,
    align: int = DSA_SPARSE_INDEX_ALIGN,
    check_indices: bool = True,
    out_indices: Tensor | None = None,
    out_lengths: Tensor | None = None,
    error_flag: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run ``kimi_k31_dsa_canonicalize_indices`` on CUDA.

    When ``check_indices=False`` and ``out_indices``/``out_lengths`` are supplied, the call
    performs zero allocations and zero host synchronizations (CUDA-graph safe).
    """
    if not indices.is_cuda or indices.dtype != torch.int32 or indices.ndim != 2:
        raise ValueError(
            f"indices must be CUDA int32 [T_q, K], got {indices.device} {indices.dtype} "
            f"{tuple(indices.shape)}"
        )
    t_q, k_width = indices.shape
    k_pad = align_topk_width(k_width, align)
    device = indices.device

    if out_indices is None:
        out_indices = torch.empty((t_q, 1, k_pad), dtype=torch.int32, device=device)
    if out_lengths is None:
        out_lengths = torch.empty((t_q,), dtype=torch.int32, device=device)

    ext = _ext()
    if t_q == 0:
        return out_indices, out_lengths

    seq_starts_c = (
        None
        if seq_starts is None
        else _as_contiguous_i32(seq_starts, "seq_starts", check_indices=check_indices)
    )
    token_req_c = (
        None
        if token_req is None
        else _as_contiguous_i32(token_req, "token_req", check_indices=check_indices)
    )
    seq_lens_c = (
        None
        if seq_lens is None
        else _as_contiguous_i32(seq_lens, "seq_lens", check_indices=check_indices)
    )

    err_buf: Tensor | None = None
    if check_indices:
        if error_flag is None:
            err_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        else:
            error_flag.zero_()
            err_buf = error_flag

    ext.kimi_k31_dsa_canonicalize_indices(
        indices,
        seq_starts_c,
        int(max_kv_len),
        block_table,
        token_req_c,
        seq_lens_c,
        int(block_size),
        int(total_slots),
        out_indices,
        out_lengths,
        err_buf,
    )
    if err_buf is not None:
        _decode_error_flag(int(err_buf.item()))
    return out_indices, out_lengths


def gather_latent_kv_cuda(
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    canonical_logical_ids: Tensor,
    *,
    check_indices: bool = True,
    workspace: Tensor | None = None,
    compact_indices: Tensor | None = None,
    error_flag: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run ``kimi_k31_dsa_gather_kv`` exact bit-copy BF16 gather on CUDA."""
    d_qk = kv_cache.shape[-1]
    kv4 = normalize_paged_kv(kv_cache, d_qk)
    if not kv4.is_cuda or kv4.dtype != torch.bfloat16:
        raise ValueError(f"kv_cache must be CUDA BF16, got {kv4.device} {kv4.dtype}")
    t_q, _, k_pad = canonical_logical_ids.shape
    total_rows = t_q * k_pad
    device = kv4.device

    if workspace is None:
        workspace = torch.empty((total_rows, 1, d_qk), dtype=torch.bfloat16, device=device)
    if compact_indices is None:
        compact_indices = torch.empty((t_q, 1, k_pad), dtype=torch.int32, device=device)

    ext = _ext()
    if total_rows == 0:
        return workspace, compact_indices

    token_req_c = _as_contiguous_i32(token_req, "token_req", check_indices=check_indices)
    err_buf: Tensor | None = None
    if check_indices:
        if error_flag is None:
            err_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        else:
            error_flag.zero_()
            err_buf = error_flag

    ext.kimi_k31_dsa_gather_kv(
        kv4,
        block_table,
        token_req_c,
        canonical_logical_ids,
        workspace,
        compact_indices,
        err_buf,
    )
    if err_buf is not None:
        _decode_error_flag(int(err_buf.item()))
    return workspace, compact_indices


def pad_q_cuda(
    q: Tensor, padded_heads: int, *, out: Tensor | None = None, zero_tail: bool = True
) -> Tensor:
    """Zero-pad query heads from ``H`` to ``padded_heads`` (64 or 128) on CUDA."""
    if not q.is_cuda or q.dtype != torch.bfloat16 or q.ndim != 3:
        raise ValueError(
            f"q must be CUDA BF16 [T_q, H, D], got {q.device} {q.dtype} {tuple(q.shape)}"
        )
    t_q, num_heads, d_qk = q.shape
    if padded_heads < num_heads:
        raise ValueError(f"padded_heads ({padded_heads}) < num_heads ({num_heads})")
    if num_heads == padded_heads and q.is_contiguous() and out is None:
        return q
    if out is None:
        out = torch.empty((t_q, padded_heads, d_qk), dtype=torch.bfloat16, device=q.device)
        zero_tail = True
    ext = _ext()
    if t_q > 0:
        ext.kimi_k31_dsa_pad_q(q, out, bool(zero_tail))
    return out


def _run_flashmla_core(
    q: Tensor,
    kv_view: Tensor,
    exec_indices: Tensor,
    topk_lengths: Tensor,
    *,
    contract: DSASparseAttnContract,
    fm: Any,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pad queries to 64/128, call pinned ``flash_mla_sparse_fwd``, and slice active heads."""
    t_q, num_heads, _ = q.shape
    h_pad = contract.padded_heads

    if t_q == 0 or kv_view.shape[0] == 0:
        return (
            torch.zeros((t_q, num_heads, contract.d_v), dtype=torch.bfloat16, device=q.device),
            torch.full((t_q, num_heads), float("inf"), dtype=torch.float32, device=q.device),
            torch.full((t_q, num_heads), float("-inf"), dtype=torch.float32, device=q.device),
        )

    if num_heads == h_pad and q.is_contiguous():
        q_pad = q
    else:
        raw_q_pad = None if buffers is None else buffers.q_pad
        has_prezeroed_q_pad = raw_q_pad is not None
        q_pad_buf = raw_q_pad[:t_q] if raw_q_pad is not None else None
        q_pad = pad_q_cuda(q, h_pad, out=q_pad_buf, zero_tail=not has_prezeroed_q_pad)

    out_pad_buf = None if buffers is None else buffers.out_pad[:t_q]
    fn = fm.flash_mla_sparse_fwd
    if out_pad_buf is not None and _flashmla_supports_out(fn):
        out_pad, max_logits_pad, lse_pad = fn(
            q_pad,
            kv_view,
            exec_indices,
            contract.resolved_softmax_scale,
            d_v=contract.d_v,
            attn_sink=None,
            topk_length=topk_lengths,
            out=out_pad_buf,
        )
    else:
        out_pad, max_logits_pad, lse_pad = fn(
            q_pad,
            kv_view,
            exec_indices,
            contract.resolved_softmax_scale,
            contract.d_v,
            None,
            topk_lengths,
        )

    if num_heads == h_pad:
        return out_pad, lse_pad, max_logits_pad
    return out_pad[:, :num_heads, :], lse_pad[:, :num_heads], max_logits_pad[:, :num_heads]


def _make_provenance(
    *,
    contract: DSASparseAttnContract,
    backend_id: str,
    cap: Any,
    gather_mode_requested: str,
    gather_mode_actual: str,
) -> DSASparseAttnProvenance:
    return DSASparseAttnProvenance(
        profile=contract.profile,
        requested_backend=backend_id,
        actual_backend=backend_id,
        flashmla_version=cap.version,
        device_capability=cap.device_capability,
        gather_mode_requested=gather_mode_requested,
        gather_mode_actual=gather_mode_actual,
        num_heads=contract.num_heads,
        padded_heads=contract.padded_heads,
        d_qk=contract.d_qk,
        d_v=contract.d_v,
        top_k=contract.top_k,
        padded_top_k=contract.padded_top_k,
        index_order=contract.index_order,
        softmax_scale=contract.resolved_softmax_scale,
        fallback=False,
        contract_fingerprint=contract.fingerprint(),
    )


def _dsa_sparse_attention_fwd_flashmla(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    expected_profile: str,
    expected_major: int,
    seq_starts: Tensor | None = None,
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Strict SM90/SM100 FlashMLA packed sparse attention forward."""
    arch_label = f"SM{expected_major}0"
    check_forward_only_grad(q, kv, indices)
    if contract.profile != expected_profile:
        raise ValueError(
            f"{arch_label} backend requires contract.profile == {expected_profile!r}, "
            f"got {contract.profile!r}"
        )
    if not q.is_cuda:
        raise ValueError(f"{arch_label} backend requires CUDA tensors, got {q.device}")

    fm, cap = require_flashmla(q.device, supported_majors=(expected_major,))
    _ext()  # Fail closed if CUDA helper symbols were not compiled.

    kv3 = contract.validate_packed(
        q, kv, indices, seq_starts=seq_starts, check_indices=check_indices
    )
    t_q, k_width = indices.shape
    k_pad = align_topk_width(k_width, DSA_SPARSE_INDEX_ALIGN)

    if buffers is not None:
        buffers.validate_for(t_q, k_pad, contract, q.device, need_workspace=False)

    out_idx_buf = None if buffers is None else buffers.canonical_indices[:t_q]
    out_len_buf = None if buffers is None else buffers.topk_lengths[:t_q]
    err_buf = None if buffers is None else buffers.error_flag

    canonical_indices, topk_lengths = canonicalize_indices_cuda(
        indices,
        seq_starts=seq_starts,
        max_kv_len=kv3.shape[0],
        align=DSA_SPARSE_INDEX_ALIGN,
        check_indices=check_indices,
        out_indices=out_idx_buf,
        out_lengths=out_len_buf,
        error_flag=err_buf,
    )

    out, lse, max_logits = _run_flashmla_core(
        q,
        kv3,
        canonical_indices,
        topk_lengths,
        contract=contract,
        fm=fm,
        buffers=buffers,
    )

    if not return_aux:
        return out, lse

    aux = DSASparseAttnAux(
        canonical_indices=canonical_indices,
        topk_lengths=topk_lengths,
        max_logits=max_logits,
        provenance=_make_provenance(
            contract=contract,
            backend_id=expected_profile,
            cap=cap,
            gather_mode_requested="packed",
            gather_mode_actual="packed",
        ),
    )
    return out, lse, aux


def _dsa_sparse_attention_paged_fwd_flashmla(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    local_indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    expected_profile: str,
    expected_major: int,
    seq_lens: Tensor | None = None,
    gather_mode: str = "auto",
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Strict SM90/SM100 FlashMLA paged sparse attention forward."""
    arch_label = f"SM{expected_major}0"
    check_forward_only_grad(q, kv_cache, local_indices)
    if contract.profile != expected_profile:
        raise ValueError(
            f"{arch_label} backend requires contract.profile == {expected_profile!r}, "
            f"got {contract.profile!r}"
        )
    if gather_mode not in DSA_SPARSE_VALID_GATHER_MODES:
        raise ValueError(
            f"gather_mode must be one of {sorted(DSA_SPARSE_VALID_GATHER_MODES)}, "
            f"got {gather_mode!r}"
        )
    if not q.is_cuda:
        raise ValueError(f"{arch_label} backend requires CUDA tensors, got {q.device}")

    fm, cap = require_flashmla(q.device, supported_majors=(expected_major,))
    _ext()  # Fail closed if CUDA helper symbols were not compiled.

    kv4 = contract.validate_paged(
        q,
        kv_cache,
        block_table,
        token_req,
        local_indices,
        seq_lens=seq_lens,
        gather_mode=gather_mode,
        check_indices=check_indices,
    )
    num_blocks, block_size, _, d_qk = kv4.shape
    total_slots = num_blocks * block_size
    t_q, k_width = local_indices.shape
    k_pad = align_topk_width(k_width, DSA_SPARSE_INDEX_ALIGN)

    if gather_mode == "auto":
        eligible, _ = is_flat_paged_bf16(kv4, d_qk)
        actual_mode = "zero_copy" if eligible else "explicit_gather"
    else:
        actual_mode = gather_mode

    if buffers is not None:
        buffers.validate_for(
            t_q, k_pad, contract, q.device, need_workspace=(actual_mode == "explicit_gather")
        )

    out_idx_buf = None if buffers is None else buffers.canonical_indices[:t_q]
    out_len_buf = None if buffers is None else buffers.topk_lengths[:t_q]
    err_buf = None if buffers is None else buffers.error_flag

    workspace_out: Tensor | None = None
    compact_idx_out: Tensor | None = None

    if actual_mode == "zero_copy":
        flat_kv = kv4.view(total_slots, 1, d_qk)
        exec_indices, topk_lengths = canonicalize_indices_cuda(
            local_indices,
            block_table=block_table,
            token_req=token_req,
            seq_lens=seq_lens,
            block_size=block_size,
            total_slots=total_slots,
            align=DSA_SPARSE_INDEX_ALIGN,
            check_indices=check_indices,
            out_indices=out_idx_buf,
            out_lengths=out_len_buf,
            error_flag=err_buf,
        )
        canonical_for_aux = exec_indices
        kv_view = flat_kv
    else:
        max_logical = block_table.shape[1] * block_size
        canonical_logical, topk_lengths = canonicalize_indices_cuda(
            local_indices,
            max_kv_len=max_logical,
            align=DSA_SPARSE_INDEX_ALIGN,
            check_indices=check_indices,
            out_indices=out_idx_buf,
            out_lengths=out_len_buf,
            error_flag=err_buf,
        )
        # Validate per-request seq_lens upper bound in strict mode when provided.
        if check_indices and seq_lens is not None and t_q > 0:
            row_bounds = seq_lens[token_req.long()][:, None]
            ids2d = canonical_logical[:, 0, :]
            if bool(((ids2d >= 0) & (ids2d >= row_bounds)).any()):
                raise ValueError(
                    "DSA sparse index validation failed: local_indices contain entries >= seq_lens"
                )
        ws_buf = (
            None
            if (buffers is None or buffers.workspace is None)
            else buffers.workspace[: t_q * k_pad]
        )
        ci_buf = (
            None
            if (buffers is None or buffers.compact_indices is None)
            else buffers.compact_indices[:t_q]
        )
        workspace_out, compact_idx_out = gather_latent_kv_cuda(
            kv4,
            block_table,
            token_req,
            canonical_logical,
            check_indices=check_indices,
            workspace=ws_buf,
            compact_indices=ci_buf,
            error_flag=err_buf,
        )
        canonical_for_aux = canonical_logical
        exec_indices = compact_idx_out
        kv_view = workspace_out

    out, lse, max_logits = _run_flashmla_core(
        q,
        kv_view,
        exec_indices,
        topk_lengths,
        contract=contract,
        fm=fm,
        buffers=buffers,
    )

    if not return_aux:
        return out, lse

    aux = DSASparseAttnAux(
        canonical_indices=canonical_for_aux,
        topk_lengths=topk_lengths,
        max_logits=max_logits,
        provenance=_make_provenance(
            contract=contract,
            backend_id=expected_profile,
            cap=cap,
            gather_mode_requested=gather_mode,
            gather_mode_actual=actual_mode,
        ),
        workspace=workspace_out,
        compact_indices=compact_idx_out,
    )
    return out, lse, aux


def dsa_sparse_attention_fwd_sm90(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_starts: Tensor | None = None,
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Strict SM90 FlashMLA packed sparse attention forward."""
    return _dsa_sparse_attention_fwd_flashmla(
        q,
        kv,
        indices,
        contract=contract,
        expected_profile=DSA_SPARSE_FWD_SM90_PROFILE,
        expected_major=9,
        seq_starts=seq_starts,
        check_indices=check_indices,
        return_aux=return_aux,
        buffers=buffers,
    )


def dsa_sparse_attention_paged_fwd_sm90(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    local_indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_lens: Tensor | None = None,
    gather_mode: str = "auto",
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Strict SM90 FlashMLA paged sparse attention forward (zero-copy default)."""
    return _dsa_sparse_attention_paged_fwd_flashmla(
        q,
        kv_cache,
        block_table,
        token_req,
        local_indices,
        contract=contract,
        expected_profile=DSA_SPARSE_FWD_SM90_PROFILE,
        expected_major=9,
        seq_lens=seq_lens,
        gather_mode=gather_mode,
        check_indices=check_indices,
        return_aux=return_aux,
        buffers=buffers,
    )


def dsa_sparse_attention_fwd_sm100(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_starts: Tensor | None = None,
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Strict SM100 (Blackwell B100/B200) FlashMLA packed sparse attention forward."""
    return _dsa_sparse_attention_fwd_flashmla(
        q,
        kv,
        indices,
        contract=contract,
        expected_profile=DSA_SPARSE_FWD_SM100_PROFILE,
        expected_major=10,
        seq_starts=seq_starts,
        check_indices=check_indices,
        return_aux=return_aux,
        buffers=buffers,
    )


def dsa_sparse_attention_paged_fwd_sm100(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    local_indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_lens: Tensor | None = None,
    gather_mode: str = "auto",
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Strict SM100 (Blackwell B100/B200) FlashMLA paged sparse attention forward."""
    return _dsa_sparse_attention_paged_fwd_flashmla(
        q,
        kv_cache,
        block_table,
        token_req,
        local_indices,
        contract=contract,
        expected_profile=DSA_SPARSE_FWD_SM100_PROFILE,
        expected_major=10,
        seq_lens=seq_lens,
        gather_mode=gather_mode,
        check_indices=check_indices,
        return_aux=return_aux,
        buffers=buffers,
    )


class DSASparseAttnSM90Op:
    """Semantic-registry callable wrapper for the strict SM90 FlashMLA DSA forward backend."""

    backend_id = DSA_SPARSE_FWD_SM90_PROFILE

    def forward(
        self,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        *,
        contract: DSASparseAttnContract,
        seq_starts: Tensor | None = None,
        check_indices: bool = True,
        return_aux: bool = False,
        buffers: DSADecodeBuffers | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
        return dsa_sparse_attention_fwd_sm90(
            q,
            kv,
            indices,
            contract=contract,
            seq_starts=seq_starts,
            check_indices=check_indices,
            return_aux=return_aux,
            buffers=buffers,
        )

    def forward_paged(
        self,
        q: Tensor,
        kv_cache: Tensor,
        block_table: Tensor,
        token_req: Tensor,
        local_indices: Tensor,
        *,
        contract: DSASparseAttnContract,
        seq_lens: Tensor | None = None,
        gather_mode: str = "auto",
        check_indices: bool = True,
        return_aux: bool = False,
        buffers: DSADecodeBuffers | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
        return dsa_sparse_attention_paged_fwd_sm90(
            q,
            kv_cache,
            block_table,
            token_req,
            local_indices,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            check_indices=check_indices,
            return_aux=return_aux,
            buffers=buffers,
        )

    __call__ = forward


class DSASparseAttnSM100Op:
    """Semantic-registry callable wrapper for the strict SM100 FlashMLA DSA forward backend."""

    backend_id = DSA_SPARSE_FWD_SM100_PROFILE

    def forward(
        self,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        *,
        contract: DSASparseAttnContract,
        seq_starts: Tensor | None = None,
        check_indices: bool = True,
        return_aux: bool = False,
        buffers: DSADecodeBuffers | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
        return dsa_sparse_attention_fwd_sm100(
            q,
            kv,
            indices,
            contract=contract,
            seq_starts=seq_starts,
            check_indices=check_indices,
            return_aux=return_aux,
            buffers=buffers,
        )

    def forward_paged(
        self,
        q: Tensor,
        kv_cache: Tensor,
        block_table: Tensor,
        token_req: Tensor,
        local_indices: Tensor,
        *,
        contract: DSASparseAttnContract,
        seq_lens: Tensor | None = None,
        gather_mode: str = "auto",
        check_indices: bool = True,
        return_aux: bool = False,
        buffers: DSADecodeBuffers | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
        return dsa_sparse_attention_paged_fwd_sm100(
            q,
            kv_cache,
            block_table,
            token_req,
            local_indices,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            check_indices=check_indices,
            return_aux=return_aux,
            buffers=buffers,
        )

    __call__ = forward


__all__ = [
    "DSADecodeBuffers",
    "DSASparseAttnSM100Op",
    "DSASparseAttnSM90Op",
    "canonicalize_indices_cuda",
    "cuda_dsa_fwd_ext_available",
    "dsa_sparse_attention_fwd_sm100",
    "dsa_sparse_attention_fwd_sm90",
    "dsa_sparse_attention_paged_fwd_sm100",
    "dsa_sparse_attention_paged_fwd_sm90",
    "gather_latent_kv_cuda",
    "pad_q_cuda",
]
