# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SM90/SM100 GPU accuracy, invariance, paged KV, and CUDA-graph tests for Kimi-K3.1 DSA sparse fwd.

Run on an NVIDIA Hopper (SM90) or Blackwell (SM100: B100/B200) GPU after building ``rl_engine._C``
and installing pinned ``flash_mla`` (``1.0.0+a8f794d`` or ``1.0.0+b70aff3``):

    pytest tests/ops/attention/test_dsa_sparse_fwd_k31.py -v
"""

from __future__ import annotations

import importlib

import pytest
import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.dsa_sparse_fwd import (
    DSADecodeBuffers,
    canonicalize_indices_cuda,
    cuda_dsa_fwd_ext_available,
    gather_latent_kv_cuda,
    pad_q_cuda,
)
from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
    DSA_SPARSE_FWD_SM90_PROFILE,
    DSA_SPARSE_FWD_SM100_PROFILE,
    DSASparseAttnContract,
)
from rl_engine.kernels.ops.cuda.attention.flashmla import FlashMlaUnavailable, flashmla_available
from rl_engine.ops.attention.dsa_sparse_fwd import (
    dsa_sparse_attention_fwd,
    dsa_sparse_attention_paged_fwd,
)
from rl_engine.reference.attention.dsa_sparse_attn import (
    canonicalize_indices_reference,
    dsa_sparse_attn_masked_reference,
    dsa_unabsorbed_mla_masked_reference,
    map_paged_slots_reference,
    paged_gather_kv_reference,
)

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]


def _require_flashmla_stack() -> tuple[torch.device, str, str]:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA GPU required")
    device = torch.device("cuda:0")
    major = torch.cuda.get_device_capability(device)[0]
    if major == 9:
        profile, impl = DSA_SPARSE_FWD_SM90_PROFILE, "flashmla_sm90"
    elif major == 10:
        profile, impl = DSA_SPARSE_FWD_SM100_PROFILE, "flashmla_sm100"
    else:
        pytest.skip(f"SM90 Hopper or SM100 Blackwell GPU required, got SM{major}x")
    if not flashmla_available(device, supported_majors=(major,)):
        pytest.skip("Pinned FlashMLA (1.0.0+a8f794d or 1.0.0+b70aff3) not installed")
    if not cuda_dsa_fwd_ext_available():
        pytest.skip("rl_engine._C lacks kimi_k31_dsa_* CUDA kernels; rebuild extension")
    return device, profile, impl


def _assert_bit_equal(a: Tensor, b: Tensor, label: str = "") -> None:
    assert a.shape == b.shape, f"{label}: shape {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{label}: dtype {a.dtype} != {b.dtype}"
    view_dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    va = a.contiguous().view(view_dtype)
    vb = b.contiguous().view(view_dtype)
    diffs = int((va != vb).sum().item())
    assert diffs == 0, f"{label}: expected 0 bit diffs, got {diffs} / {a.numel()}"


def _make_shuffled_paged_cache(
    kv_list: list[Tensor], block_size: int, gen: torch.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    device = kv_list[0].device
    d_qk = kv_list[0].shape[-1]
    req_blocks = [(kv.shape[0] + block_size - 1) // block_size for kv in kv_list]
    max_blocks = max(req_blocks)
    total_used = sum(req_blocks)
    total_blocks = total_used + 13
    kv_cache = torch.randn(
        (total_blocks, block_size, 1, d_qk), generator=gen, device=device, dtype=torch.bfloat16
    )
    perm = torch.randperm(total_blocks, generator=gen, device=device)[:total_used]
    block_table = torch.full((len(kv_list), max_blocks), -1, dtype=torch.int32, device=device)
    seq_lens = torch.tensor([kv.shape[0] for kv in kv_list], dtype=torch.int32, device=device)
    cursor = 0
    for r, kv in enumerate(kv_list):
        s_r = kv.shape[0]
        for lb in range(req_blocks[r]):
            pb = int(perm[cursor].item())
            cursor += 1
            block_table[r, lb] = pb
            lo = lb * block_size
            hi = min(lo + block_size, s_r)
            kv_cache[pb, : hi - lo] = kv[lo:hi]
    return kv_cache.contiguous(), block_table.contiguous(), seq_lens


def test_cuda_helpers_bit_exact_vs_reference() -> None:
    device, _, _ = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(101)

    # 1. Packed canonicalize + seq_starts
    t_q, s_kv, k_w = 24, 3000, 1500
    indices = torch.full((t_q, k_w), -1, dtype=torch.int32, device=device)
    for r in range(t_q):
        n_val = [0, 1, 63, 64, 65, 127, 128, 129, 513, 1500][r % 10]
        if n_val > 0:
            indices[r, :n_val] = torch.randperm(2500, generator=gen, device=device)[:n_val].to(
                torch.int32
            )
    seq_starts = torch.randint(0, 400, (t_q,), generator=gen, device=device, dtype=torch.int32)

    c_cuda, l_cuda = canonicalize_indices_cuda(indices, seq_starts=seq_starts, max_kv_len=s_kv)
    c_ref, l_ref = canonicalize_indices_reference(indices, seq_starts=seq_starts, max_kv_len=s_kv)
    assert torch.equal(c_cuda, c_ref)
    assert torch.equal(l_cuda, l_ref)

    # 2. Paged zero-copy canonicalize + slot translation
    kv_seqs = [
        torch.randn((2560, 1, 576), generator=gen, device=device, dtype=torch.bfloat16),
        torch.randn((2600, 1, 576), generator=gen, device=device, dtype=torch.bfloat16),
    ]
    kv_cache, bt, seq_lens = _make_shuffled_paged_cache(kv_seqs, block_size=64, gen=gen)
    token_req = torch.randint(0, 2, (t_q,), generator=gen, device=device, dtype=torch.int32)
    total_slots = kv_cache.shape[0] * kv_cache.shape[1]

    p_cuda, pl_cuda = canonicalize_indices_cuda(
        indices,
        block_table=bt,
        token_req=token_req,
        seq_lens=seq_lens,
        block_size=64,
        total_slots=total_slots,
    )
    log_ref, pl_ref = canonicalize_indices_reference(indices, row_bounds=seq_lens[token_req.long()])
    p_ref = map_paged_slots_reference(log_ref, bt, token_req, 64, total_slots=total_slots)
    assert torch.equal(p_cuda, p_ref)
    assert torch.equal(pl_cuda, pl_ref)

    # 3. Exact BF16 gather (both flat and strided caches)
    ws_cuda, ci_cuda = gather_latent_kv_cuda(kv_cache, bt, token_req, log_ref)
    ws_ref, ci_ref = paged_gather_kv_reference(kv_cache, bt, token_req, log_ref)
    _assert_bit_equal(ws_cuda, ws_ref, "gather_flat_ws")
    assert torch.equal(ci_cuda, ci_ref)

    multi = torch.randn(
        (kv_cache.shape[0], 2, 64, 1, 576), generator=gen, device=device, dtype=torch.bfloat16
    )
    multi[:, 1] = kv_cache
    ws_s_cuda, ci_s_cuda = gather_latent_kv_cuda(multi[:, 1], bt, token_req, log_ref)
    _assert_bit_equal(ws_s_cuda, ws_ref, "gather_strided_ws")
    assert torch.equal(ci_s_cuda, ci_ref)

    # 4. Query head padding
    for h, h_pad in ((96, 128), (48, 64), (12, 64), (64, 64)):
        q = torch.randn((8, h, 576), generator=gen, device=device, dtype=torch.bfloat16)
        qp = pad_q_cuda(q, h_pad)
        _assert_bit_equal(qp[:, :h, :], q, f"pad_q_active_H={h}")
        if h_pad > h:
            assert torch.all(qp[:, h:, :] == 0)


def test_sm90_accuracy_vs_fp64_masked_and_unabsorbed_mla() -> None:
    device, profile, impl = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(202)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)

    # Reduced sequence fixture so unabsorbed FP64 [T, H, S_kv] fits comfortably.
    t_q, s_kv = 12, 160
    q_nope = torch.randn((t_q, 96, 128), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    q_extra = torch.randn((t_q, 96, 64), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    c_kv = torch.randn((s_kv, 512), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    k_extra = torch.randn((s_kv, 64), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    w_kc = torch.randn((96, 128, 512), generator=gen, device=device, dtype=torch.bfloat16) * 0.08
    w_vc = torch.randn((96, 128, 512), generator=gen, device=device, dtype=torch.bfloat16) * 0.08

    q_abs_nope = torch.einsum("thd,hdm->thm", q_nope.float(), w_kc.float()).to(torch.bfloat16)
    q_abs = torch.cat([q_abs_nope, q_extra], dim=-1).contiguous()
    kv_abs = torch.cat([c_kv, k_extra], dim=-1).unsqueeze(1).contiguous()

    indices = torch.full((t_q, 128), -1, dtype=torch.int32, device=device)
    for r in range(t_q):
        n_val = 0 if r == 2 else min(128, 25 + r * 9)
        if n_val > 0:
            indices[r, :n_val] = torch.randperm(s_kv, generator=gen, device=device)[:n_val].to(
                torch.int32
            )

    out_sm90, lse_sm90, aux = dsa_sparse_attention_fwd(
        q_abs, kv_abs, indices, contract=contract, impl=impl, return_aux=True
    )
    assert aux.provenance.fallback is False
    assert aux.provenance.actual_backend == profile

    # Compare vs FP64 explicit masked dense reference on identical BF16 inputs.
    out_m64, lse_m64, _ = dsa_sparse_attn_masked_reference(
        q_abs,
        kv_abs,
        indices,
        contract=contract,
        compute_dtype=torch.float64,
        output_dtype=torch.float32,
    )
    out_err = float((out_sm90.float() - out_m64).abs().max().item())
    finite = torch.isfinite(lse_m64)
    assert torch.equal(finite, torch.isfinite(lse_sm90))
    lse_err = float((lse_sm90[finite] - lse_m64[finite]).abs().max().item())
    assert out_err < 2.5e-2, f"SM90 vs FP64 masked out max_abs={out_err}"
    assert lse_err < 1.5e-2, f"SM90 vs FP64 masked lse max_abs={lse_err}"

    # Compare vs unabsorbed FP64 MLA reference (validates 192**-0.5 scale & absorption math).
    out_from_sm90 = torch.einsum("thm,hvm->thv", out_sm90.float(), w_vc.float())
    out_unabs, lse_unabs = dsa_unabsorbed_mla_masked_reference(
        q_nope,
        q_extra,
        c_kv,
        k_extra,
        w_kc,
        w_vc,
        indices,
        contract=contract,
        compute_dtype=torch.float64,
    )
    cos = torch.nn.functional.cosine_similarity(
        out_from_sm90[finite].reshape(-1), out_unabs[finite].float().reshape(-1), dim=0
    )
    assert float(cos.item()) > 0.999, f"Unabsorbed MLA cosine similarity too low: {cos.item()}"
    assert float((lse_sm90[finite] - lse_unabs[finite]).abs().max().item()) < 5e-2


def test_real_sparse_selection_above_2048_and_optional_dsa_topk_interop() -> None:
    device, profile, impl = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(303)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)

    from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

    for seq_len in (4096, 8192):
        q = (
            torch.randn((seq_len, 96, 576), generator=gen, device=device, dtype=torch.bfloat16)
            * 0.2
        )
        kv = (
            torch.randn((seq_len, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        )
        logits = torch.randn((64, seq_len), generator=gen, device=device, dtype=torch.float32)
        starts = torch.zeros((64,), dtype=torch.int32, device=device)
        ends = torch.arange(seq_len - 63, seq_len + 1, dtype=torch.int32, device=device)
        topk_idx = stable_topk_per_row_cuda(logits, starts, ends, top_k=2048)

        q_tail = q[-64:]
        out_sm90, lse_sm90 = dsa_sparse_attention_fwd(
            q_tail, kv, topk_idx, contract=contract, impl=impl
        )
        out_ref, lse_ref = dsa_sparse_attention_fwd(
            q_tail, kv, topk_idx, contract=contract, impl="reference_fp32"
        )
        assert float((out_sm90.float() - out_ref.float()).abs().max().item()) < 2.5e-2
        assert float((lse_sm90 - lse_ref).abs().max().item()) < 1.5e-2

        # Verify canonicalization makes unsorted rank order identical to pre-sorted ascending order.
        sorted_idx = topk_idx.sort(dim=-1).values
        out_s, lse_s = dsa_sparse_attention_fwd(
            q_tail, kv, sorted_idx, contract=contract, impl=impl
        )
        _assert_bit_equal(out_sm90, out_s, f"rank_vs_sorted_T={seq_len}_out")
        _assert_bit_equal(lse_sm90, lse_s, f"rank_vs_sorted_T={seq_len}_lse")

    # Optional interop check if PR #932 (rl_engine.ops.attention.dsa_topk) is present.
    try:
        mod = importlib.import_module("rl_engine.ops.attention.dsa_topk")
    except ImportError:
        mod = None
    if mod is not None and hasattr(mod, "dsa_topk_select"):
        s_kv = 3072
        scores = torch.randn((8, s_kv), generator=gen, device=device, dtype=torch.float32)
        q8 = torch.randn((8, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        kv3 = torch.randn((s_kv, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        try:
            idx_op = mod.dsa_topk_select(scores, top_k=2048)
            if isinstance(idx_op, tuple):
                idx_op = idx_op[0]
            out_a, lse_a = dsa_sparse_attention_fwd(
                q8, kv3, idx_op.to(torch.int32), contract=contract, impl=impl
            )
            assert out_a.shape == (8, 96, 512) and lse_a.shape == (8, 96)
        except TypeError:
            pass  # Signature differs; interop exercised when signature matches.


def test_prefill_chunked_decode_batch_and_packing_invariance() -> None:
    device, profile, _ = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(404)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)

    # Two sequences of lengths 180 and 140 packed into one KV buffer
    s0, s1 = 180, 140
    kv0 = torch.randn((s0, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    kv1 = torch.randn((s1, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    q0 = torch.randn((s0, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    q1 = torch.randn((s1, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2

    idx0 = torch.full((s0, 256), -1, dtype=torch.int32, device=device)
    idx1 = torch.full((s1, 256), -1, dtype=torch.int32, device=device)
    for r in range(s0):
        n = min(256, r + 1)
        idx0[r, :n] = torch.randperm(r + 1, generator=gen, device=device)[:n].to(torch.int32)
    for r in range(s1):
        n = min(256, r + 1)
        idx1[r, :n] = torch.randperm(r + 1, generator=gen, device=device)[:n].to(torch.int32)

    # Full single-sequence prefill
    out0_full, lse0_full = dsa_sparse_attention_fwd(q0, kv0, idx0, contract=contract)
    out1_full, lse1_full = dsa_sparse_attention_fwd(q1, kv1, idx1, contract=contract)

    # Packed multi-sequence prefill via seq_starts
    q_pack = torch.cat([q0, q1], dim=0)
    kv_pack = torch.cat([kv0, kv1], dim=0)
    idx_pack = torch.cat([idx0, idx1], dim=0)
    seq_starts = torch.cat(
        [
            torch.zeros((s0,), dtype=torch.int32, device=device),
            torch.full((s1,), s0, dtype=torch.int32, device=device),
        ]
    )
    out_pack, lse_pack = dsa_sparse_attention_fwd(
        q_pack, kv_pack, idx_pack, contract=contract, seq_starts=seq_starts
    )
    _assert_bit_equal(out_pack[:s0], out0_full, "packed_seq0_out")
    _assert_bit_equal(lse_pack[:s0], lse0_full, "packed_seq0_lse")
    _assert_bit_equal(out_pack[s0:], out1_full, "packed_seq1_out")
    _assert_bit_equal(lse_pack[s0:], lse1_full, "packed_seq1_lse")

    # Chunked prefill (chunk size 53)
    chunk_outs, chunk_lses = [], []
    for lo in range(0, s0, 53):
        hi = min(lo + 53, s0)
        co, cl = dsa_sparse_attention_fwd(q0[lo:hi], kv0[:hi], idx0[lo:hi], contract=contract)
        chunk_outs.append(co)
        chunk_lses.append(cl)
    _assert_bit_equal(torch.cat(chunk_outs, dim=0), out0_full, "chunked_prefill_out")
    _assert_bit_equal(torch.cat(chunk_lses, dim=0), lse0_full, "chunked_prefill_lse")

    # Token-by-token decode (last 10 tokens) and batched decode across both sequences
    for t in range(s0 - 10, s0):
        do, dl = dsa_sparse_attention_fwd(
            q0[t : t + 1], kv0[: t + 1], idx0[t : t + 1], contract=contract
        )
        _assert_bit_equal(do, out0_full[t : t + 1], f"decode_t={t}_out")
        _assert_bit_equal(dl, lse0_full[t : t + 1], f"decode_t={t}_lse")

    # Reversed query batch order
    perm = torch.randperm(s0 + s1, generator=gen, device=device)
    out_perm, lse_perm = dsa_sparse_attention_fwd(
        q_pack[perm], kv_pack, idx_pack[perm], contract=contract, seq_starts=seq_starts[perm]
    )
    _assert_bit_equal(out_perm, out_pack[perm], "query_perm_out")
    _assert_bit_equal(lse_perm, lse_pack[perm], "query_perm_lse")


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_paged_zero_copy_and_explicit_gather_match_packed(block_size: int) -> None:
    device, profile, _ = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(500 + block_size)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)

    kv_seqs = [
        torch.randn((260, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((310, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((145, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2,
    ]
    kv_packed = torch.cat(kv_seqs, dim=0)
    starts = [0, 260, 570]

    token_req = torch.tensor([0, 2, 1, 0, 1, 2, 1, 0], dtype=torch.int32, device=device)
    seq_starts = torch.tensor(
        [starts[int(r)] for r in token_req.tolist()], dtype=torch.int32, device=device
    )
    t_q = token_req.numel()
    q = torch.randn((t_q, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2

    local_idx = torch.full((t_q, 256), -1, dtype=torch.int32, device=device)
    for r in range(t_q):
        s_r = kv_seqs[int(token_req[r].item())].shape[0]
        n = 0 if r == 5 else min(256, s_r)
        if n > 0:
            local_idx[r, :n] = torch.randperm(s_r, generator=gen, device=device)[:n].to(torch.int32)

    out_packed, lse_packed = dsa_sparse_attention_fwd(
        q, kv_packed, local_idx, contract=contract, seq_starts=seq_starts
    )

    kv_cache, bt, seq_lens = _make_shuffled_paged_cache(kv_seqs, block_size=block_size, gen=gen)
    out_zc, lse_zc, aux_zc = dsa_sparse_attention_paged_fwd(
        q,
        kv_cache,
        bt,
        token_req,
        local_idx,
        contract=contract,
        seq_lens=seq_lens,
        gather_mode="auto",
        return_aux=True,
    )
    assert aux_zc.provenance.gather_mode_actual == "zero_copy"
    _assert_bit_equal(out_zc, out_packed, f"bs={block_size}_zc_out")
    _assert_bit_equal(lse_zc, lse_packed, f"bs={block_size}_zc_lse")

    out_eg, lse_eg, aux_eg = dsa_sparse_attention_paged_fwd(
        q,
        kv_cache,
        bt,
        token_req,
        local_idx,
        contract=contract,
        seq_lens=seq_lens,
        gather_mode="explicit_gather",
        return_aux=True,
    )
    assert aux_eg.provenance.gather_mode_actual == "explicit_gather"
    _assert_bit_equal(out_eg, out_packed, f"bs={block_size}_eg_out")
    _assert_bit_equal(lse_eg, lse_packed, f"bs={block_size}_eg_lse")

    # Strided multi-layer cache view triggers automatic explicit_gather and matches bit-for-bit
    multi = torch.randn(
        (kv_cache.shape[0], 2, block_size, 1, 576),
        generator=gen,
        device=device,
        dtype=torch.bfloat16,
    )
    multi[:, 1] = kv_cache
    out_st, lse_st, aux_st = dsa_sparse_attention_paged_fwd(
        q,
        multi[:, 1],
        bt,
        token_req,
        local_idx,
        contract=contract,
        seq_lens=seq_lens,
        gather_mode="auto",
        return_aux=True,
    )
    assert aux_st.provenance.gather_mode_actual == "explicit_gather"
    _assert_bit_equal(out_st, out_packed, f"bs={block_size}_strided_out")
    _assert_bit_equal(lse_st, lse_packed, f"bs={block_size}_strided_lse")


def test_index_permutation_tp_head_and_cp_query_sharding_invariance() -> None:
    device, profile, _ = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(606)
    c96 = DSASparseAttnContract(num_heads=96, profile=profile)

    t_q, s_kv = 16, 2500
    q = torch.randn((t_q, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    kv = torch.randn((s_kv, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    idx = torch.full((t_q, 2048), -1, dtype=torch.int32, device=device)
    for r in range(t_q):
        n = 64 + r * 120
        idx[r, :n] = torch.randperm(s_kv, generator=gen, device=device)[:n].to(torch.int32)

    out_base, lse_base = dsa_sparse_attention_fwd(q, kv, idx, contract=c96)

    # 1. Index permutation invariance (random shuffle and reverse)
    idx_shuf = idx.clone()
    for r in range(t_q):
        p = torch.randperm(2048, generator=gen, device=device)
        idx_shuf[r] = idx[r, p]
    out_shuf, lse_shuf = dsa_sparse_attention_fwd(q, kv, idx_shuf, contract=c96)
    _assert_bit_equal(out_base, out_shuf, "idx_shuffle_out")
    _assert_bit_equal(lse_base, lse_shuf, "idx_shuffle_lse")

    # 2. TP head-sharding invariance: H=96 sliced vs direct H=48, 24, 12
    for tp in (2, 4, 8):
        h_loc = 96 // tp
        c_tp = DSASparseAttnContract(num_heads=h_loc, profile=profile)
        for rank in range(tp):
            lo, hi = rank * h_loc, (rank + 1) * h_loc
            o_loc, l_loc = dsa_sparse_attention_fwd(
                q[:, lo:hi, :].contiguous(), kv, idx, contract=c_tp
            )
            _assert_bit_equal(o_loc, out_base[:, lo:hi, :], f"TP={tp}_rank={rank}_out")
            _assert_bit_equal(l_loc, lse_base[:, lo:hi], f"TP={tp}_rank={rank}_lse")

    # 3. Single-GPU CP zigzag & contiguous query-sharding over full KV
    for cp in (2, 4):
        chunk = t_q // (2 * cp)
        for rank in range(cp):
            # Zigzag shard: chunk rank from front + mirror chunk from back
            z_rows = list(range(rank * chunk, (rank + 1) * chunk)) + list(
                range(t_q - (rank + 1) * chunk, t_q - rank * chunk)
            )
            z_idx = torch.tensor(z_rows, dtype=torch.long, device=device)
            oz, lz = dsa_sparse_attention_fwd(q[z_idx], kv, idx[z_idx], contract=c96)
            _assert_bit_equal(oz, out_base[z_idx], f"CP_zigzag={cp}_rank={rank}_out")
            _assert_bit_equal(lz, lse_base[z_idx], f"CP_zigzag={cp}_rank={rank}_lse")

            # Contiguous shard
            c_lo, c_hi = rank * (t_q // cp), (rank + 1) * (t_q // cp)
            oc, lc = dsa_sparse_attention_fwd(q[c_lo:c_hi], kv, idx[c_lo:c_hi], contract=c96)
            _assert_bit_equal(oc, out_base[c_lo:c_hi], f"CP_contig={cp}_rank={rank}_out")
            _assert_bit_equal(lc, lse_base[c_lo:c_hi], f"CP_contig={cp}_rank={rank}_lse")


def test_boundary_topk_lengths_and_unselected_nan_isolation() -> None:
    device, profile, _ = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(707)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)

    boundary = [0, 1, 63, 64, 65, 127, 128, 129, 2047, 2048]
    s_kv = 2500
    q = (
        torch.randn((len(boundary), 96, 576), generator=gen, device=device, dtype=torch.bfloat16)
        * 0.2
    )
    kv = torch.randn((s_kv, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    idx = torch.full((len(boundary), 2048), -1, dtype=torch.int32, device=device)
    for r, n in enumerate(boundary):
        if n > 0:
            idx[r, :n] = torch.randperm(s_kv, generator=gen, device=device)[:n].to(torch.int32)

    out_clean, lse_clean = dsa_sparse_attention_fwd(q, kv, idx, contract=contract)
    assert torch.all(out_clean[0] == 0)
    assert torch.all(torch.isposinf(lse_clean[0]))

    # Plant NaN in EVERY unselected KV row for each query row individually
    for r, n in enumerate(boundary):
        kv_nan = torch.full_like(kv, float("nan"))
        if n > 0:
            sel = idx[r, :n].long()
            kv_nan[sel] = kv[sel]
        o_r, l_r = dsa_sparse_attention_fwd(q[r : r + 1], kv_nan, idx[r : r + 1], contract=contract)
        _assert_bit_equal(o_r, out_clean[r : r + 1], f"nan_iso_n={n}_out")
        _assert_bit_equal(l_r, lse_clean[r : r + 1], f"nan_iso_n={n}_lse")

    # Empty t_q == 0 and empty s_kv == 0
    o0, l0 = dsa_sparse_attention_fwd(
        torch.empty((0, 96, 576), dtype=torch.bfloat16, device=device),
        kv,
        torch.empty((0, 128), dtype=torch.int32, device=device),
        contract=contract,
    )
    assert o0.shape == (0, 96, 512) and l0.shape == (0, 96)

    oe, le = dsa_sparse_attention_fwd(
        q[:2],
        torch.empty((0, 1, 576), dtype=torch.bfloat16, device=device),
        torch.full((2, 128), -1, dtype=torch.int32, device=device),
        contract=contract,
    )
    assert torch.all(oe == 0) and torch.all(torch.isposinf(le))


@pytest.mark.parametrize("gather_mode", ["zero_copy", "explicit_gather"])
def test_cuda_graph_capture_and_mutated_replay(gather_mode: str) -> None:
    device, profile, _ = _require_flashmla_stack()
    gen = torch.Generator(device=device).manual_seed(808)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)

    b, block_size, blocks_per_req = 4, 64, 8
    total_blocks = b * blocks_per_req + 10
    kv_cache = (
        torch.randn(
            (total_blocks, block_size, 1, 576), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.2
    )
    block_table = torch.randint(
        0, total_blocks, (b, blocks_per_req), generator=gen, device=device, dtype=torch.int32
    )
    token_req = torch.arange(b, dtype=torch.int32, device=device)
    seq_lens = torch.full((b,), blocks_per_req * block_size, dtype=torch.int32, device=device)
    q = torch.randn((b, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    local_idx = torch.full((b, 256), -1, dtype=torch.int32, device=device)
    total_ctx = blocks_per_req * block_size
    for r in range(b):
        local_idx[r, :192] = torch.randperm(total_ctx, generator=gen, device=device)[:192].to(
            torch.int32
        )

    buffers = DSADecodeBuffers.allocate(
        max_tokens=b,
        contract=contract,
        device=device,
        k_width=256,
        include_workspace=(gather_mode == "explicit_gather"),
    )

    # Warmup before capture
    for _ in range(3):
        dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            block_table,
            token_req,
            local_idx,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            check_indices=False,
            buffers=buffers,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, lse_g = dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            block_table,
            token_req,
            local_idx,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            check_indices=False,
            buffers=buffers,
        )
    torch.cuda.synchronize()

    # Replay twice with mutated q, block_table, and local_idx in place
    for step in range(2):
        q.copy_(torch.randn((b, 96, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2)
        block_table.copy_(
            torch.randint(
                0,
                total_blocks,
                (b, blocks_per_req),
                generator=gen,
                device=device,
                dtype=torch.int32,
            )
        )
        new_idx = torch.full((b, 256), -1, dtype=torch.int32, device=device)
        for r in range(b):
            n = 100 + step * 37 + r * 11
            new_idx[r, :n] = torch.randperm(total_ctx, generator=gen, device=device)[:n].to(
                torch.int32
            )
        local_idx.copy_(new_idx)

        graph.replay()
        torch.cuda.synchronize()

        out_eager, lse_eager = dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            block_table,
            token_req,
            local_idx,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode=gather_mode,
            check_indices=True,
        )
        _assert_bit_equal(out_g, out_eager, f"graph_{gather_mode}_step={step}_out")
        _assert_bit_equal(lse_g, lse_eager, f"graph_{gather_mode}_step={step}_lse")


def test_fail_closed_gpu_negative_controls() -> None:
    device, profile, impl = _require_flashmla_stack()
    contract = DSASparseAttnContract(num_heads=96, profile=profile)
    q = torch.randn((2, 96, 576), device=device, dtype=torch.bfloat16)
    kv = torch.randn((16, 1, 576), device=device, dtype=torch.bfloat16)

    # 1. Duplicate index
    dup_idx = torch.tensor([[3, 1, 3, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="duplicate"):
        dsa_sparse_attention_fwd(q, kv, dup_idx, contract=contract)

    # 2. Index < -1
    neg_idx = torch.tensor([[0, -2, -1, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="-1"):
        dsa_sparse_attention_fwd(q, kv, neg_idx, contract=contract)

    # 3. OOB index
    oob_idx = torch.tensor([[0, 16, -1, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="out of bounds"):
        dsa_sparse_attention_fwd(q, kv, oob_idx, contract=contract)

    # 4. Negative seq_starts
    with pytest.raises(ValueError, match="seq_starts"):
        dsa_sparse_attention_fwd(
            q,
            kv,
            torch.tensor([[0, 1, -1, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device),
            contract=contract,
            seq_starts=torch.tensor([-1, 0], dtype=torch.int32, device=device),
        )

    # 5. Paged negative block id and seq_lens OOB
    kv_cache = torch.randn((4, 16, 1, 576), device=device, dtype=torch.bfloat16)
    bt = torch.tensor([[0, -1]], dtype=torch.int32, device=device)
    req = torch.tensor([0, 0], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="negative physical block"):
        dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            bt,
            req,
            torch.tensor([[16, -1, -1, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device),
            contract=contract,
            gather_mode="zero_copy",
        )

    with pytest.raises(ValueError, match="out of bounds|seq_lens"):
        dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            torch.tensor([[0, 1]], dtype=torch.int32, device=device),
            req,
            torch.tensor([[12, -1, -1, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device),
            contract=contract,
            seq_lens=torch.tensor([10], dtype=torch.int32, device=device),
            gather_mode="zero_copy",
        )

    # 6. Strided cache rejected under zero_copy
    multi = torch.randn((4, 2, 16, 1, 576), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="zero_copy"):
        dsa_sparse_attention_paged_fwd(
            q,
            multi[:, 0],
            torch.tensor([[0, 1]], dtype=torch.int32, device=device),
            req,
            torch.tensor([[0, -1, -1, -1], [1, -1, -1, -1]], dtype=torch.int32, device=device),
            contract=contract,
            gather_mode="zero_copy",
        )

    # 7. Wrong contract profile rejected on active FlashMLA backend
    c_ref = DSASparseAttnContract(num_heads=96, profile=DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE)
    valid_idx = torch.tensor([[0, 1, -1, -1], [0, -1, -1, -1]], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="profile"):
        dsa_sparse_attention_fwd(q, kv, valid_idx, contract=c_ref, impl=impl)

    # 8. Forward-only grad guard on active FlashMLA backend (rejected under grad, ok under no_grad)
    q_grad = q.clone().requires_grad_(True)
    kv_grad = kv.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="forward-only"):
        dsa_sparse_attention_fwd(q_grad, kv, valid_idx, contract=contract)
    with pytest.raises(RuntimeError, match="forward-only"):
        dsa_sparse_attention_fwd(q, kv_grad, valid_idx, contract=contract)
    with torch.no_grad():
        o_ng, l_ng = dsa_sparse_attention_fwd(q_grad, kv_grad, valid_idx, contract=contract)
        assert not o_ng.requires_grad and not l_ng.requires_grad

    # 9. int64 token_req rejected when check_indices=False (avoids silent wrap / CUDA-graph alloc)
    req_i64 = torch.tensor([0, 0], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="int32"):
        dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            torch.tensor([[0, 1]], dtype=torch.int32, device=device),
            req_i64,
            valid_idx,
            contract=contract,
            check_indices=False,
        )

    # 10. Wrong-architecture FlashMLA backend fails closed (SM90 on SM100 or SM100 on SM90)
    wrong_profile = (
        DSA_SPARSE_FWD_SM90_PROFILE
        if profile == DSA_SPARSE_FWD_SM100_PROFILE
        else DSA_SPARSE_FWD_SM100_PROFILE
    )
    wrong_impl = "flashmla_sm90" if impl == "flashmla_sm100" else "flashmla_sm100"
    c_wrong_arch = DSASparseAttnContract(num_heads=96, profile=wrong_profile)
    with pytest.raises(FlashMlaUnavailable):
        dsa_sparse_attention_fwd(q, kv, valid_idx, contract=c_wrong_arch, impl=wrong_impl)
