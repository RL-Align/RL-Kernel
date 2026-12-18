# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hardware-independent semantic API for Kimi-K3.1 DSA sparse attention forward."""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.dsa_sparse_fwd import (
    DSADecodeBuffers,
    canonicalize_indices_cuda,
    dsa_sparse_attention_fwd_sm90,
    dsa_sparse_attention_fwd_sm100,
    dsa_sparse_attention_paged_fwd_sm90,
    dsa_sparse_attention_paged_fwd_sm100,
    gather_latent_kv_cuda,
)
from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
    DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE,
    DSA_SPARSE_FWD_SM90_PROFILE,
    DSA_SPARSE_FWD_SM100_PROFILE,
    DSA_SPARSE_INDEX_ALIGN,
    DSASparseAttnAux,
    DSASparseAttnContract,
    DSASparseAttnProvenance,
    check_forward_only_grad,
)
from rl_engine.reference.attention.dsa_sparse_attn import (
    canonicalize_indices_reference,
    dsa_sparse_attn_gather_reference,
    dsa_sparse_attn_paged_reference,
    map_paged_slots_reference,
    paged_gather_kv_reference,
)

_VALID_IMPLS = frozenset(
    {"auto", "flashmla_sm90", "flashmla_sm100", "reference_fp32", "reference_fp64"}
)
_VALID_HELPER_IMPLS = frozenset({"auto", "cuda", "reference"})

_PROFILE_TO_IMPL = {
    DSA_SPARSE_FWD_SM90_PROFILE: "flashmla_sm90",
    DSA_SPARSE_FWD_SM100_PROFILE: "flashmla_sm100",
    DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE: "reference_fp32",
    DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE: "reference_fp64",
}


def _resolve_impl(impl: str, contract: DSASparseAttnContract) -> str:
    if impl not in _VALID_IMPLS:
        raise ValueError(f"impl must be one of {sorted(_VALID_IMPLS)}, got {impl!r}")
    if impl == "auto":
        resolved = _PROFILE_TO_IMPL.get(contract.profile)
        if resolved is None:
            raise ValueError(f"no implementation registered for profile {contract.profile!r}")
        return resolved
    return impl


def _device_capability_or_none(device: torch.device) -> tuple[int, int] | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    return (int(major), int(minor))


def _make_reference_provenance(
    *,
    contract: DSASparseAttnContract,
    impl: str,
    device: torch.device,
    gather_mode_requested: str,
    gather_mode_actual: str,
) -> DSASparseAttnProvenance:
    backend_id = (
        DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE
        if impl == "reference_fp32"
        else DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE
    )
    return DSASparseAttnProvenance(
        profile=contract.profile,
        requested_backend=backend_id,
        actual_backend=backend_id,
        flashmla_version=None,
        device_capability=_device_capability_or_none(device),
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


def dsa_canonicalize_indices(
    indices: Tensor,
    *,
    seq_starts: Tensor | None = None,
    align: int = DSA_SPARSE_INDEX_ALIGN,
    check_indices: bool = True,
    max_kv_len: int | None = None,
    block_table: Tensor | None = None,
    token_req: Tensor | None = None,
    seq_lens: Tensor | None = None,
    block_size: int | None = None,
    total_slots: int | None = None,
    out_indices: Tensor | None = None,
    out_lengths: Tensor | None = None,
    impl: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Canonicalize per-query sparse indices into strictly ascending logical key order.

    Pads trailing ``-1`` slots to a multiple of ``align`` (128 for SM90 FlashMLA). When
    ``block_table`` is given, translates sorted logical keys to flat physical KV slots
    post-sort while preserving ascending logical order.
    """
    if impl not in _VALID_HELPER_IMPLS:
        raise ValueError(f"impl must be one of {sorted(_VALID_HELPER_IMPLS)}, got {impl!r}")

    use_cuda = (impl == "cuda") or (impl == "auto" and indices.is_cuda)
    if use_cuda:
        if not indices.is_cuda:
            raise ValueError("impl='cuda' requires CUDA indices tensor")
        return canonicalize_indices_cuda(
            indices,
            seq_starts=seq_starts,
            max_kv_len=-1 if max_kv_len is None else max_kv_len,
            block_table=block_table,
            token_req=token_req,
            seq_lens=seq_lens,
            block_size=0 if block_size is None else block_size,
            total_slots=0 if total_slots is None else total_slots,
            align=align,
            check_indices=check_indices,
            out_indices=out_indices,
            out_lengths=out_lengths,
        )

    if block_table is not None:
        if seq_starts is not None:
            raise ValueError("seq_starts cannot be combined with paged block_table translation")
        if token_req is None or block_size is None:
            raise ValueError("paged canonicalization requires token_req and block_size")
        row_bounds = (
            seq_lens[token_req.long()] if (seq_lens is not None and indices.shape[0] > 0) else None
        )
        logical, lengths = canonicalize_indices_reference(
            indices,
            align=align,
            check_indices=check_indices,
            row_bounds=row_bounds,
        )
        canonical = map_paged_slots_reference(
            logical,
            block_table,
            token_req,
            block_size,
            total_slots=total_slots,
            check_indices=check_indices,
        )
    else:
        canonical, lengths = canonicalize_indices_reference(
            indices,
            seq_starts=seq_starts,
            align=align,
            check_indices=check_indices,
            max_kv_len=max_kv_len,
        )

    if out_indices is not None:
        out_indices.copy_(canonical)
        canonical = out_indices
    if out_lengths is not None:
        out_lengths.copy_(lengths)
        lengths = out_lengths
    return canonical, lengths


def dsa_gather_latent_kv(
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    canonical_logical_ids: Tensor,
    *,
    check_indices: bool = True,
    workspace: Tensor | None = None,
    compact_indices: Tensor | None = None,
    impl: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Exact bit-copy gather from arbitrary-stride paged BF16 KV into a compact workspace."""
    if impl not in _VALID_HELPER_IMPLS:
        raise ValueError(f"impl must be one of {sorted(_VALID_HELPER_IMPLS)}, got {impl!r}")

    use_cuda = (impl == "cuda") or (impl == "auto" and kv_cache.is_cuda)
    if use_cuda:
        if not kv_cache.is_cuda:
            raise ValueError("impl='cuda' requires CUDA kv_cache tensor")
        return gather_latent_kv_cuda(
            kv_cache,
            block_table,
            token_req,
            canonical_logical_ids,
            check_indices=check_indices,
            workspace=workspace,
            compact_indices=compact_indices,
        )

    ws, ci = paged_gather_kv_reference(
        kv_cache,
        block_table,
        token_req,
        canonical_logical_ids,
        check_indices=check_indices,
    )
    if workspace is not None:
        workspace.copy_(ws)
        ws = workspace
    if compact_indices is not None:
        compact_indices.copy_(ci)
        ci = compact_indices
    return ws, ci


def dsa_sparse_attention_fwd(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_starts: Tensor | None = None,
    impl: str = "auto",
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Packed Kimi-K3.1 absorbed DSA sparse attention forward.

    Args:
        q: BF16 ``[T_q, H, 576]`` absorbed query (``[q_nope @ W_kc, q_extra]``).
        kv: BF16 ``[S_kv, 1, 576]`` or ``[S_kv, 576]`` latent KV (``[c_kv, k_extra]``).
        indices: int32 ``[T_q, K]`` selected key indices (``-1`` padded, ``K <= contract.top_k``).
        contract: validated :class:`DSASparseAttnContract`.
        seq_starts: optional int32 ``[T_q]`` per-token sequence offset added after ascending sort.
        impl: ``"auto"`` (resolved strictly from ``contract.profile``), ``"flashmla_sm90"``,
            ``"flashmla_sm100"``, ``"reference_fp32"``, or ``"reference_fp64"``.
        check_indices: validate index bounds/duplicates (set ``False`` for CUDA-graph capture).
        return_aux: also return :class:`DSASparseAttnAux` (canonical indices, lengths, provenance).
        buffers: optional preallocated :class:`DSADecodeBuffers` for allocation-free CUDA graphs.

    Returns:
        ``(out, lse)`` or ``(out, lse, aux)`` where ``out`` is ``[T_q, H, d_v]`` and ``lse`` is
        FP32 natural-log ``[T_q, H]``.
    """
    resolved_impl = _resolve_impl(impl, contract)
    check_forward_only_grad(q, kv, indices)

    if resolved_impl == "flashmla_sm90":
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
    if resolved_impl == "flashmla_sm100":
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

    compute_dtype = torch.float32 if resolved_impl == "reference_fp32" else torch.float64
    kv3 = contract.validate_packed(
        q, kv, indices, seq_starts=seq_starts, check_indices=check_indices
    )
    with torch.no_grad():
        canonical, lengths = canonicalize_indices_reference(
            indices,
            seq_starts=seq_starts,
            align=DSA_SPARSE_INDEX_ALIGN,
            check_indices=check_indices,
            max_kv_len=kv3.shape[0],
        )
        out, lse, max_logits = dsa_sparse_attn_gather_reference(
            q,
            kv3,
            indices,
            contract=contract,
            seq_starts=seq_starts,
            compute_dtype=compute_dtype,
            output_dtype=q.dtype,
            check_indices=False,  # Already strictly checked above.
        )
    if not return_aux:
        return out, lse

    aux = DSASparseAttnAux(
        canonical_indices=canonical,
        topk_lengths=lengths,
        max_logits=max_logits,
        provenance=_make_reference_provenance(
            contract=contract,
            impl=resolved_impl,
            device=q.device,
            gather_mode_requested="packed",
            gather_mode_actual="packed",
        ),
    )
    return out, lse, aux


def dsa_sparse_attention_paged_fwd(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    local_indices: Tensor,
    *,
    contract: DSASparseAttnContract,
    seq_lens: Tensor | None = None,
    gather_mode: str = "auto",
    impl: str = "auto",
    check_indices: bool = True,
    return_aux: bool = False,
    buffers: DSADecodeBuffers | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
    """Paged-KV Kimi-K3.1 absorbed DSA sparse attention forward.

    Defaults to ``gather_mode="auto"`` (zero-copy flat paged-slot indexing when ``kv_cache`` has
    uniform BF16 block stride and ``<= INT32_MAX`` slots, deterministic exact BF16 gather
    otherwise). Both modes are bitwise identical to packed prefill on SM90 and SM100.
    """
    resolved_impl = _resolve_impl(impl, contract)
    check_forward_only_grad(q, kv_cache, local_indices)

    if resolved_impl == "flashmla_sm90":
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
    if resolved_impl == "flashmla_sm100":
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

    compute_dtype = torch.float32 if resolved_impl == "reference_fp32" else torch.float64
    with torch.no_grad():
        (
            out,
            lse,
            max_logits,
            canonical_indices,
            lengths,
            actual_mode,
            workspace,
            compact_indices,
        ) = dsa_sparse_attn_paged_reference(
            q,
            kv_cache,
            block_table,
            token_req,
            local_indices,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            compute_dtype=compute_dtype,
            output_dtype=q.dtype,
            check_indices=check_indices,
        )
    if not return_aux:
        return out, lse

    aux = DSASparseAttnAux(
        canonical_indices=canonical_indices,
        topk_lengths=lengths,
        max_logits=max_logits,
        provenance=_make_reference_provenance(
            contract=contract,
            impl=resolved_impl,
            device=q.device,
            gather_mode_requested=gather_mode,
            gather_mode_actual=actual_mode,
        ),
        workspace=workspace,
        compact_indices=compact_indices,
    )
    return out, lse, aux


class DSASparseAttnReferenceOp:
    """Semantic-registry callable wrapper for the FP32 reference DSA sparse attention forward."""

    backend_id = DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE

    def __init__(self, *, impl: str = "reference_fp32") -> None:
        if impl not in ("reference_fp32", "reference_fp64"):
            raise ValueError(
                f"DSASparseAttnReferenceOp impl must be reference_fp32/fp64, got {impl!r}"
            )
        self.impl = impl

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
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
        return dsa_sparse_attention_fwd(
            q,
            kv,
            indices,
            contract=contract,
            seq_starts=seq_starts,
            impl=self.impl,
            check_indices=check_indices,
            return_aux=return_aux,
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
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, DSASparseAttnAux]:
        return dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            block_table,
            token_req,
            local_indices,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            impl=self.impl,
            check_indices=check_indices,
            return_aux=return_aux,
        )

    __call__ = forward


__all__ = [
    "DSADecodeBuffers",
    "DSASparseAttnReferenceOp",
    "dsa_canonicalize_indices",
    "dsa_gather_latent_kv",
    "dsa_sparse_attention_fwd",
    "dsa_sparse_attention_paged_fwd",
]
