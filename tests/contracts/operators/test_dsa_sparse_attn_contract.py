# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU unit tests for the Kimi-K3.1 DSA sparse attention forward contract and references."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
    DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE,
    DSA_SPARSE_FWD_SM90_PROFILE,
    DSA_SPARSE_FWD_SM100_PROFILE,
    KIMI_K31_DSA_LAYERS,
    DSASparseAttnContract,
    align_topk_width,
    is_flat_paged_bf16,
    kimi_k31_dsa_sparse_attn_contract,
    padded_head_count,
)
from rl_engine.ops.attention.dsa_sparse_fwd import (
    dsa_canonicalize_indices,
    dsa_gather_latent_kv,
    dsa_sparse_attention_fwd,
    dsa_sparse_attention_paged_fwd,
)
from rl_engine.reference.attention.dsa_sparse_attn import (
    canonicalize_indices_reference,
    dsa_sparse_attn_gather_reference,
    dsa_sparse_attn_masked_reference,
    dsa_unabsorbed_mla_masked_reference,
)
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.runtime.semantic_registry import OperatorRequirements

pytestmark = pytest.mark.unit


def _kimi_k31_text_config() -> dict:
    return {
        "hidden_size": 7168,
        "num_attention_heads": 96,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "rope_scaling": None,
        "quantization_config": {"kv_cache_scheme": None},
        "dsa_config": {
            "dsa_layers": list(KIMI_K31_DSA_LAYERS),
            "index_topk": 2048,
            "index_head_dim": 128,
            "index_num_heads": 32,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
    }


def _make_shuffled_paged_cache(
    kv_list: list[torch.Tensor], block_size: int, seed: int = 13
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-length KV tensors [S_r, 1, D] into a shuffled paged cache."""
    gen = torch.Generator().manual_seed(seed)
    d_qk = kv_list[0].shape[-1]
    dtype = kv_list[0].dtype
    req_blocks = [(kv.shape[0] + block_size - 1) // block_size for kv in kv_list]
    max_blocks = max(req_blocks)
    total_used = sum(req_blocks)
    total_blocks = total_used + 5
    kv_cache = torch.randn((total_blocks, block_size, 1, d_qk), generator=gen, dtype=dtype)
    perm = torch.randperm(total_blocks, generator=gen)[:total_used].tolist()
    block_table = torch.full((len(kv_list), max_blocks), -1, dtype=torch.int32)
    seq_lens = torch.tensor([kv.shape[0] for kv in kv_list], dtype=torch.int32)

    cursor = 0
    for r, kv in enumerate(kv_list):
        s_r = kv.shape[0]
        for lb in range(req_blocks[r]):
            pb = perm[cursor]
            cursor += 1
            block_table[r, lb] = pb
            lo = lb * block_size
            hi = min(lo + block_size, s_r)
            kv_cache[pb, : hi - lo] = kv[lo:hi]
    return kv_cache, block_table, seq_lens


@pytest.mark.parametrize(
    "tp_size,expected_heads,expected_pad",
    [(1, 96, 128), (2, 48, 64), (4, 24, 64), (8, 12, 64), (16, 6, 64)],
)
def test_kimi_k31_config_factory_tp_shards(
    tp_size: int, expected_heads: int, expected_pad: int
) -> None:
    cfg = _kimi_k31_text_config()
    contract = kimi_k31_dsa_sparse_attn_contract(cfg, tp_size=tp_size)
    assert contract.num_heads == expected_heads
    assert contract.padded_heads == expected_pad
    assert contract.d_qk == 576
    assert contract.d_v == 512
    assert contract.top_k == 2048
    assert contract.padded_top_k == 2048
    assert math.isclose(contract.resolved_softmax_scale, 192.0**-0.5, rel_tol=0.0, abs_tol=1e-12)
    assert contract.index_order == "ascending"
    assert contract.use_attn_sink is False
    assert contract.lse_base == "natural"
    assert contract.profile == DSA_SPARSE_FWD_SM90_PROFILE
    assert len(contract.fingerprint()) == 64

    # SM100 unifies all TP head counts onto H_pad=128 for full TP=1..16 bit equality.
    contract_sm100 = kimi_k31_dsa_sparse_attn_contract(
        cfg, tp_size=tp_size, profile=DSA_SPARSE_FWD_SM100_PROFILE
    )
    assert contract_sm100.num_heads == expected_heads
    assert contract_sm100.padded_heads == 128
    assert padded_head_count(expected_heads, profile=DSA_SPARSE_FWD_SM100_PROFILE) == 128
    assert contract_sm100.profile == DSA_SPARSE_FWD_SM100_PROFILE
    assert contract_sm100.fingerprint() != contract.fingerprint()


def test_kimi_k31_config_factory_matches_release_config_if_present() -> None:
    release_path = (
        Path(__file__).resolve().parents[3]
        / "rl_engine"
        / "models"
        / "kimi_k31"
        / "release_config.json"
    )
    if not release_path.exists():
        pytest.skip("rl_engine/models/kimi_k31/release_config.json not present on this base branch")
    payload = json.loads(release_path.read_text(encoding="utf-8"))
    contract = kimi_k31_dsa_sparse_attn_contract(payload["text_config"], tp_size=1)
    assert contract.num_heads == 96
    assert contract.d_qk == 576
    assert contract.d_v == 512
    assert contract.top_k == 2048
    assert math.isclose(contract.resolved_softmax_scale, 192.0**-0.5, rel_tol=0.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.update({"mla_use_nope": False}),
        lambda c: c.update({"rope_scaling": {"type": "yarn", "factor": 2.0}}),
        lambda c: c.update({"num_attention_heads": 64}),
        lambda c: c.update({"kv_lora_rank": 256}),
        lambda c: c.update({"qk_rope_head_dim": 32}),
        lambda c: c["quantization_config"].update({"kv_cache_scheme": "fp8"}),
        lambda c: c["dsa_config"].update({"index_topk": 1024}),
        lambda c: c["dsa_config"].update({"index_topk_freq": 2}),
        lambda c: c.pop("dsa_config"),
    ],
)
def test_kimi_k31_config_factory_rejects_drift(mutator) -> None:
    cfg = copy.deepcopy(_kimi_k31_text_config())
    mutator(cfg)
    with pytest.raises(ValueError):
        kimi_k31_dsa_sparse_attn_contract(cfg)


def test_contract_validation_and_helpers() -> None:
    assert align_topk_width(1) == 128
    assert align_topk_width(128) == 128
    assert align_topk_width(129) == 256
    assert align_topk_width(2048) == 2048
    assert padded_head_count(1) == 64
    assert padded_head_count(64) == 64
    assert padded_head_count(65) == 128
    assert padded_head_count(96) == 128

    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, index_order="descending")
    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, use_attn_sink=True)
    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, lse_base="log2")
    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, profile="unknown-profile")
    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, kv_lora_rank=256, profile=DSA_SPARSE_FWD_SM90_PROFILE)
    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, softmax_scale=float("nan"))
    with pytest.raises(ValueError):
        DSASparseAttnContract(num_heads=96, top_k=2049)


def test_is_flat_paged_bf16_detection() -> None:
    flat_3d = torch.empty((16, 64, 576), dtype=torch.bfloat16)
    ok, _ = is_flat_paged_bf16(flat_3d, 576)
    assert ok

    flat_4d = torch.empty((16, 64, 1, 576), dtype=torch.bfloat16)
    ok, _ = is_flat_paged_bf16(flat_4d, 576)
    assert ok

    # Strided multi-layer slice: stride(0) != block_size * 576
    multi = torch.empty((16, 2, 64, 576), dtype=torch.bfloat16)
    strided = multi[:, 0, :, :]
    ok, reason = is_flat_paged_bf16(strided, 576)
    assert not ok
    assert "inter-block stride" in reason

    fp32 = torch.empty((16, 64, 576), dtype=torch.float32)
    ok, reason = is_flat_paged_bf16(fp32, 576)
    assert not ok
    assert "dtype" in reason


def test_gather_reference_matches_masked_dense_reference() -> None:
    gen = torch.Generator().manual_seed(7)
    contract = DSASparseAttnContract(
        num_heads=4,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_extra_head_dim=8,
        top_k=32,
        kv_dtype="float64",
        profile=DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE,
    )
    t_q, s_kv, k_w = 12, 48, 16
    q = torch.randn((t_q, 4, contract.d_qk), generator=gen, dtype=torch.float64) * 0.4
    kv = torch.randn((s_kv, 1, contract.d_qk), generator=gen, dtype=torch.float64) * 0.4
    indices = torch.full((t_q, k_w), -1, dtype=torch.int32)
    for r in range(t_q):
        if r == 5:
            continue  # Empty row test (n_valid = 0)
        n_val = 1 if r == 0 else min(k_w, r + 3)
        indices[r, :n_val] = torch.randperm(s_kv, generator=gen)[:n_val].to(torch.int32)

    out_g64, lse_g64, max_g64 = dsa_sparse_attn_gather_reference(
        q, kv, indices, contract=contract, compute_dtype=torch.float64
    )
    out_m64, lse_m64, max_m64 = dsa_sparse_attn_masked_reference(
        q, kv, indices, contract=contract, compute_dtype=torch.float64
    )
    assert float((out_g64 - out_m64).abs().max()) < 1e-12
    finite_mask = torch.isfinite(lse_g64)
    assert torch.equal(finite_mask, torch.isfinite(lse_m64))
    assert float((lse_g64[finite_mask] - lse_m64[finite_mask]).abs().max()) < 1e-6
    assert float((max_g64[finite_mask] - max_m64[finite_mask]).abs().max()) < 1e-6

    # Empty row 5 checks
    assert torch.all(out_g64[5] == 0)
    assert torch.all(torch.isposinf(lse_g64[5]))
    assert torch.all(torch.isneginf(max_g64[5]))

    # FP32 parity check
    c32 = DSASparseAttnContract(
        num_heads=4,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_extra_head_dim=8,
        top_k=32,
        kv_dtype="float32",
        profile=DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
    )
    out_g32, lse_g32, _ = dsa_sparse_attn_gather_reference(
        q.float(), kv.float(), indices, contract=c32, compute_dtype=torch.float32
    )
    out_m32, lse_m32, _ = dsa_sparse_attn_masked_reference(
        q.float(), kv.float(), indices, contract=c32, compute_dtype=torch.float32
    )
    assert float((out_g32 - out_m32).abs().max()) < 1e-5
    assert float((lse_g32[finite_mask] - lse_m32[finite_mask]).abs().max()) < 1e-5


def test_absorbed_core_matches_unabsorbed_mla_reference() -> None:
    gen = torch.Generator().manual_seed(19)
    h, d_c, d_nope, d_extra, d_v_head = 6, 48, 24, 12, 20
    contract = DSASparseAttnContract(
        num_heads=h,
        kv_lora_rank=d_c,
        qk_nope_head_dim=d_nope,
        qk_extra_head_dim=d_extra,
        top_k=32,
        kv_dtype="float64",
        profile=DSA_SPARSE_FWD_REFERENCE_FP64_PROFILE,
    )
    assert math.isclose(contract.resolved_softmax_scale, (d_nope + d_extra) ** -0.5)

    t_q, s_kv = 10, 40
    q_nope = torch.randn((t_q, h, d_nope), generator=gen, dtype=torch.float64) * 0.3
    q_extra = torch.randn((t_q, h, d_extra), generator=gen, dtype=torch.float64) * 0.3
    c_kv = torch.randn((s_kv, d_c), generator=gen, dtype=torch.float64) * 0.3
    k_extra = torch.randn((s_kv, d_extra), generator=gen, dtype=torch.float64) * 0.3
    w_kc = torch.randn((h, d_nope, d_c), generator=gen, dtype=torch.float64) * 0.2
    w_vc = torch.randn((h, d_v_head, d_c), generator=gen, dtype=torch.float64) * 0.2

    indices = torch.full((t_q, 14), -1, dtype=torch.int32)
    for r in range(t_q):
        n_val = 0 if r == 3 else min(14, r + 4)
        if n_val > 0:
            indices[r, :n_val] = torch.randperm(s_kv, generator=gen)[:n_val].to(torch.int32)

    # Absorbed formulation: q_abs = [q_nope @ W_kc, q_extra], kv = [c_kv, k_extra]
    q_abs_nope = torch.einsum("thd,hdm->thm", q_nope, w_kc)
    q_abs = torch.cat([q_abs_nope, q_extra], dim=-1)
    kv_abs = torch.cat([c_kv, k_extra], dim=-1).unsqueeze(1)

    out_latent, lse_abs, _ = dsa_sparse_attn_gather_reference(
        q_abs, kv_abs, indices, contract=contract, compute_dtype=torch.float64
    )
    out_from_abs = torch.einsum("thm,hvm->thv", out_latent, w_vc)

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
    assert float((out_from_abs - out_unabs).abs().max()) < 1e-12
    finite = torch.isfinite(lse_abs)
    assert torch.equal(finite, torch.isfinite(lse_unabs))
    assert float((lse_abs[finite] - lse_unabs[finite]).abs().max()) < 1e-6


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_paged_reference_matches_packed_and_permutations(block_size: int) -> None:
    gen = torch.Generator().manual_seed(41 + block_size)
    contract = DSASparseAttnContract(
        num_heads=4,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_extra_head_dim=8,
        top_k=32,
        kv_dtype="bfloat16",
        profile=DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
    )
    kv_seqs = [
        torch.randn((35, 1, contract.d_qk), generator=gen, dtype=torch.bfloat16) * 0.3,
        torch.randn((70, 1, contract.d_qk), generator=gen, dtype=torch.bfloat16) * 0.3,
        torch.randn((19, 1, contract.d_qk), generator=gen, dtype=torch.bfloat16) * 0.3,
    ]
    kv_packed = torch.cat(kv_seqs, dim=0)
    starts_by_req = [0, 35, 105]

    token_req = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int32)
    seq_starts = torch.tensor([starts_by_req[int(r)] for r in token_req], dtype=torch.int32)
    t_q = token_req.numel()
    q = torch.randn((t_q, 4, contract.d_qk), generator=gen, dtype=torch.bfloat16) * 0.3

    local_indices = torch.full((t_q, 12), -1, dtype=torch.int32)
    for r in range(t_q):
        s_len = kv_seqs[int(token_req[r])].shape[0]
        if r == 4:
            continue  # Empty query row
        n_val = min(12, s_len)
        local_indices[r, :n_val] = torch.randperm(s_len, generator=gen)[:n_val].to(torch.int32)

    out_packed, lse_packed, aux_packed = dsa_sparse_attention_fwd(
        q,
        kv_packed,
        local_indices,
        contract=contract,
        seq_starts=seq_starts,
        impl="reference_fp32",
        return_aux=True,
    )
    assert aux_packed.provenance.actual_backend == DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE
    assert aux_packed.provenance.fallback is False

    # Shuffled-order input indices must be bitwise identical after canonicalization.
    local_perm = local_indices.clone()
    for r in range(t_q):
        p = torch.randperm(local_indices.shape[1], generator=gen)
        local_perm[r] = local_indices[r, p]
    out_perm, lse_perm = dsa_sparse_attention_fwd(
        q,
        kv_packed,
        local_perm,
        contract=contract,
        seq_starts=seq_starts,
        impl="reference_fp32",
    )
    assert torch.equal(out_packed.view(torch.int16), out_perm.view(torch.int16))
    assert torch.equal(lse_packed.view(torch.int32), lse_perm.view(torch.int32))

    # Flat paged cache: auto -> zero_copy, explicit_gather -> bitwise equal
    kv_cache, block_table, seq_lens = _make_shuffled_paged_cache(kv_seqs, block_size=block_size)
    out_auto, lse_auto, aux_auto = dsa_sparse_attention_paged_fwd(
        q,
        kv_cache,
        block_table,
        token_req,
        local_perm,
        contract=contract,
        seq_lens=seq_lens,
        gather_mode="auto",
        impl="reference_fp32",
        return_aux=True,
    )
    assert aux_auto.provenance.gather_mode_actual == "zero_copy"
    assert torch.equal(out_packed.view(torch.int16), out_auto.view(torch.int16))
    assert torch.equal(lse_packed.view(torch.int32), lse_auto.view(torch.int32))

    out_eg, lse_eg, aux_eg = dsa_sparse_attention_paged_fwd(
        q,
        kv_cache,
        block_table,
        token_req,
        local_perm,
        contract=contract,
        seq_lens=seq_lens,
        gather_mode="explicit_gather",
        impl="reference_fp32",
        return_aux=True,
    )
    assert aux_eg.provenance.gather_mode_actual == "explicit_gather"
    assert aux_eg.workspace is not None
    assert aux_eg.compact_indices is not None
    assert torch.equal(out_packed.view(torch.int16), out_eg.view(torch.int16))
    assert torch.equal(lse_packed.view(torch.int32), lse_eg.view(torch.int32))

    # Strided paged cache (e.g., layer view): auto selects explicit_gather, zero_copy fails closed
    multi = torch.zeros((kv_cache.shape[0], 2, block_size, 1, contract.d_qk), dtype=torch.bfloat16)
    multi[:, 1] = kv_cache
    strided_cache = multi[:, 1]
    out_strided, lse_strided, aux_strided = dsa_sparse_attention_paged_fwd(
        q,
        strided_cache,
        block_table,
        token_req,
        local_perm,
        contract=contract,
        seq_lens=seq_lens,
        gather_mode="auto",
        impl="reference_fp32",
        return_aux=True,
    )
    assert aux_strided.provenance.gather_mode_actual == "explicit_gather"
    assert torch.equal(out_packed.view(torch.int16), out_strided.view(torch.int16))
    assert torch.equal(lse_packed.view(torch.int32), lse_strided.view(torch.int32))

    with pytest.raises(ValueError, match="zero_copy"):
        dsa_sparse_attention_paged_fwd(
            q,
            strided_cache,
            block_table,
            token_req,
            local_perm,
            contract=contract,
            seq_lens=seq_lens,
            gather_mode="zero_copy",
            impl="reference_fp32",
        )


def test_empty_inputs_and_negative_controls() -> None:
    contract = DSASparseAttnContract(
        num_heads=4,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_extra_head_dim=8,
        top_k=32,
        kv_dtype="bfloat16",
        profile=DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE,
    )
    # t_q == 0
    q0 = torch.empty((0, 4, contract.d_qk), dtype=torch.bfloat16)
    kv = torch.randn((10, 1, contract.d_qk), dtype=torch.bfloat16)
    idx0 = torch.empty((0, 16), dtype=torch.int32)
    out0, lse0, aux0 = dsa_sparse_attention_fwd(
        q0, kv, idx0, contract=contract, impl="reference_fp32", return_aux=True
    )
    assert out0.shape == (0, 4, 32)
    assert lse0.shape == (0, 4)
    assert aux0.canonical_indices.shape == (0, 1, 128)
    assert aux0.topk_lengths.shape == (0,)

    # s_kv == 0 with all -1 indices
    q2 = torch.randn((2, 4, contract.d_qk), dtype=torch.bfloat16)
    kv0 = torch.empty((0, 1, contract.d_qk), dtype=torch.bfloat16)
    idx_all_neg = torch.full((2, 16), -1, dtype=torch.int32)
    out_e, lse_e = dsa_sparse_attention_fwd(
        q2, kv0, idx_all_neg, contract=contract, impl="reference_fp32"
    )
    assert torch.all(out_e == 0)
    assert torch.all(torch.isposinf(lse_e))

    # Duplicate valid index rejected
    with pytest.raises(ValueError, match="duplicate"):
        canonicalize_indices_reference(torch.tensor([[3, 1, 3, -1]], dtype=torch.int32))

    # Index < -1 rejected
    with pytest.raises(ValueError, match="-1"):
        canonicalize_indices_reference(torch.tensor([[0, -2, -1, -1]], dtype=torch.int32))

    # Out-of-bounds index rejected
    with pytest.raises(ValueError, match="max_kv_len"):
        canonicalize_indices_reference(
            torch.tensor([[0, 10, -1, -1]], dtype=torch.int32), max_kv_len=10
        )

    # Unknown impl fails closed
    with pytest.raises(ValueError, match="impl"):
        dsa_sparse_attention_fwd(q2, kv, idx_all_neg, contract=contract, impl="nonexistent")

    # SM90 & SM100 impls on CPU fail closed (and profile mismatches fail closed)
    c_sm90 = DSASparseAttnContract(num_heads=96, profile=DSA_SPARSE_FWD_SM90_PROFILE)
    c_sm100 = DSASparseAttnContract(num_heads=96, profile=DSA_SPARSE_FWD_SM100_PROFILE)
    q_cpu = torch.randn((1, 96, 576), dtype=torch.bfloat16)
    kv_cpu = torch.randn((4, 1, 576), dtype=torch.bfloat16)
    idx_cpu = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA"):
        dsa_sparse_attention_fwd(q_cpu, kv_cpu, idx_cpu, contract=c_sm90, impl="flashmla_sm90")
    with pytest.raises(ValueError, match="CUDA"):
        dsa_sparse_attention_fwd(q_cpu, kv_cpu, idx_cpu, contract=c_sm100, impl="flashmla_sm100")
    with pytest.raises(ValueError, match="profile"):
        dsa_sparse_attention_fwd(q_cpu, kv_cpu, idx_cpu, contract=c_sm90, impl="flashmla_sm100")
    with pytest.raises(ValueError, match="profile"):
        dsa_sparse_attention_fwd(q_cpu, kv_cpu, idx_cpu, contract=c_sm100, impl="flashmla_sm90")

    # Forward-only grad guard: fails closed when grad mode is active, allowed under torch.no_grad
    q_grad = q2.clone().requires_grad_(True)
    kv_grad = kv.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="forward-only"):
        dsa_sparse_attention_fwd(q_grad, kv, idx_all_neg, contract=contract, impl="reference_fp32")
    with pytest.raises(RuntimeError, match="forward-only"):
        dsa_sparse_attention_fwd(q2, kv_grad, idx_all_neg, contract=contract, impl="reference_fp32")
    with torch.no_grad():
        out_ng, lse_ng = dsa_sparse_attention_fwd(
            q_grad, kv_grad, idx_all_neg, contract=contract, impl="reference_fp32"
        )
        assert not out_ng.requires_grad and not lse_ng.requires_grad

    # Paged forward-only grad guard & int64 token_req rejection when check_indices=False
    kv_cache = torch.randn((2, 4, 1, contract.d_qk), dtype=torch.bfloat16)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    req_i32 = torch.tensor([0, 0], dtype=torch.int32)
    req_i64 = torch.tensor([0, 0], dtype=torch.int64)
    kv_cache_grad = kv_cache.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="forward-only"):
        dsa_sparse_attention_paged_fwd(
            q_grad,
            kv_cache,
            bt,
            req_i32,
            idx_all_neg,
            contract=contract,
            impl="reference_fp32",
        )
    with pytest.raises(RuntimeError, match="forward-only"):
        dsa_sparse_attention_paged_fwd(
            q2,
            kv_cache_grad,
            bt,
            req_i32,
            idx_all_neg,
            contract=contract,
            impl="reference_fp32",
        )
    with pytest.raises(ValueError, match="int32"):
        dsa_sparse_attention_paged_fwd(
            q2,
            kv_cache,
            bt,
            req_i64,
            idx_all_neg,
            contract=contract,
            check_indices=False,
            impl="reference_fp32",
        )
    # OOB int64 token_req (which would wrap to 0 in int32) is rejected under check_indices=True
    req_wrap = torch.tensor([1 << 32, 0], dtype=torch.int64)
    with pytest.raises(ValueError, match="token_req"):
        dsa_sparse_attention_paged_fwd(
            q2,
            kv_cache,
            bt,
            req_wrap,
            idx_all_neg,
            contract=contract,
            check_indices=True,
            impl="reference_fp32",
        )


def test_helper_apis_and_semantic_registry_registration() -> None:
    indices = torch.tensor([[5, -1, 1, 3], [-1, -1, -1, -1]], dtype=torch.int32)
    canon, lens = dsa_canonicalize_indices(indices, align=128, impl="reference")
    assert canon.shape == (2, 1, 128)
    assert canon[0, 0, :4].tolist() == [1, 3, 5, -1]
    assert lens.tolist() == [3, 0]

    kv_cache = torch.randn((3, 4, 1, 16), dtype=torch.bfloat16)
    bt = torch.tensor([[2, 0]], dtype=torch.int32)
    req = torch.tensor([0, 0], dtype=torch.int32)
    ws, ci = dsa_gather_latent_kv(kv_cache, bt, req, canon, impl="reference")
    assert ws.shape == (256, 1, 16)
    assert ci[0, 0, :4].tolist() == [0, 1, 2, -1]
    assert torch.equal(ws[0, 0], kv_cache[2, 1, 0])  # logical 1 -> block 0 -> phys 2, off 1
    assert torch.equal(ws[2, 0], kv_cache[0, 1, 0])  # logical 5 -> block 1 -> phys 0, off 1

    # Verify semantic registry resolves and instantiates both descriptors
    session = KernelRegistry().semantic.session()
    res_sm90 = session.resolve(
        semantic_op="dsa_sparse_attention_fwd",
        requested_backend="kimi-k31-dsa-fwd-flashmla-sm90-v1",
        target="rollout",
        requirements=OperatorRequirements(device="cuda", dtype="bfloat16"),
    )
    assert res_sm90.descriptor.backend_id == DSA_SPARSE_FWD_SM90_PROFILE
    assert res_sm90.descriptor.determinism_or_alignment_properties["index_order"] == "ascending"
    sm90_op = session.instantiate(res_sm90)
    assert sm90_op.backend_id == DSA_SPARSE_FWD_SM90_PROFILE

    res_sm100 = session.resolve(
        semantic_op="dsa_sparse_attention_fwd",
        requested_backend="kimi-k31-dsa-fwd-flashmla-sm100-v1",
        target="rollout",
        requirements=OperatorRequirements(device="cuda", dtype="bfloat16"),
    )
    assert res_sm100.descriptor.backend_id == DSA_SPARSE_FWD_SM100_PROFILE
    assert res_sm100.descriptor.determinism_or_alignment_properties["architecture"] == "sm100"
    assert res_sm100.descriptor.determinism_or_alignment_properties["padded_heads"] == 128
    sm100_op = session.instantiate(res_sm100)
    assert sm100_op.backend_id == DSA_SPARSE_FWD_SM100_PROFILE

    res_ref = session.resolve(
        semantic_op="dsa_sparse_attention_fwd",
        requested_backend="kimi-k31-dsa-fwd-reference-fp32-v1",
        target="training",
        requirements=OperatorRequirements(device="cpu", dtype="float32"),
    )
    assert res_ref.descriptor.backend_id == DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE
    ref_op = session.instantiate(res_ref)
    assert ref_op.backend_id == DSA_SPARSE_FWD_REFERENCE_FP32_PROFILE


def test_build_config_includes_kimi_k31_dsa_fwd_on_cuda_only(monkeypatch) -> None:
    from torch.utils import cpp_extension

    from build_tools import extensions

    def fake_extension(**kwargs):
        return kwargs

    monkeypatch.setattr(cpp_extension, "CUDAExtension", fake_extension)
    monkeypatch.delenv("TORCH_MUSA_ARCH_LIST", raising=False)
    monkeypatch.delenv("FORCE_MUSA", raising=False)
    monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_MOE_SM90", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_DET_GEMM_SM90", raising=False)

    # CUDA SM90 build includes kimi_k31_dsa_fwd.cu
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    (cuda_ext,) = extensions.get_extensions()
    assert "csrc/cuda/attention/kimi_k31_dsa_fwd.cu" in cuda_ext["sources"]

    # ROCm build excludes CUDA-only kimi_k31_dsa_fwd.cu
    monkeypatch.setattr(torch.version, "hip", "test", raising=False)
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx950")
    (rocm_ext,) = extensions.get_extensions()
    assert "csrc/cuda/attention/kimi_k31_dsa_fwd.cu" not in rocm_ext["sources"]
