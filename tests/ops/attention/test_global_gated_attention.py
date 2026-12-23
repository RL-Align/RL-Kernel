# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for Muse Glimmer global gated attention (RFC #501 F4).

Covers the contract constants, the references (FP64, FP32 golden, pinned eager BF16, paged
KV cache), the judgment helpers and the fail-closed validation of the public entry points.
The GPU behaviour (CUDA == Triton, invariance, accuracy) is in
``test_global_gated_attention_gpu.py``.
"""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.operators import gated_attention as contract
from rl_engine.models.muse_glimmer.operator_trace import NODE_KIND_ROWS
from rl_engine.models.muse_glimmer.workload import OFFICIAL_FINGERPRINT, OFFICIAL_FROZEN_SEMANTICS
from rl_engine.ops.attention import gated_attention as ops
from rl_engine.reference.attention import gated_attention as ref

pytestmark = pytest.mark.unit


def _inputs(lengths, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    q = torch.randn(total, 32, 128, generator=g).to(dtype)
    k = torch.randn(total, 2, 128, generator=g).to(dtype)
    v = torch.randn(total, 2, 128, generator=g).to(dtype)
    gate = torch.randn(total, 4096, generator=g).to(dtype)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return q, k, v, gate, cu


# ------------------------------------------------------------------ contract


def test_contract_matches_the_fingerprint():
    cfg = OFFICIAL_FINGERPRINT
    assert contract.NUM_Q_HEADS == cfg["num_attention_heads"]
    assert contract.NUM_KV_HEADS == cfg["num_key_value_heads"]
    assert contract.HEAD_DIM == cfg["head_dim"]
    assert contract.GQA_GROUP == OFFICIAL_FROZEN_SEMANTICS["attention"]["gqa_group_size"]
    gate = OFFICIAL_FROZEN_SEMANTICS["output_gate"]
    assert (gate["form"], gate["granularity"], gate["width"]) == ("sigmoid", "elementwise", 4096)
    assert OFFICIAL_FROZEN_SEMANTICS["global_layers"] == {
        "mask": "causal",
        "positional_encoding": "none",
    }
    assert contract.MAX_CONTEXT == 131072


def test_contract_constants_are_single_fp32_roundings():
    assert contract.CONSTANTS_HEX == {
        "SCALE_LOG2": "0x3E0293EE",
        "SM_SCALE": "0x3DB504F3",
        "LOG2E": "0x3FB8AA3B",
    }
    exact = 128**-0.5 * math.log2(math.e)
    assert contract.SCALE_LOG2 == torch.tensor(exact, dtype=torch.float32).item()
    assert contract.CHUNK_KV % contract.BLOCK_N == 0
    assert contract.GQA_GROUP % contract.CANONICAL_HEAD_GROUP == 0


def test_trace_nodes_owned_by_this_row():
    owned = {kind for kind, row in NODE_KIND_ROWS.items() if row == "global_gated_attention"}
    assert owned == {"attention_global", "output_gate_global"}


@pytest.mark.parametrize(
    "length,bounds",
    [
        (9, [0, 2, 4, 6, 8, 9, 9, 9, 9]),
        (513, [0, 65, 130, 195, 260, 325, 390, 455, 513]),
        (777, [0, 98, 196, 294, 392, 490, 588, 686, 777]),
    ],
)
def test_canonical_query_chunk_boundaries(length, bounds):
    assert list(ref.canonical_query_chunks(length)) == list(
        zip(bounds[:-1], bounds[1:], strict=True)
    )


def test_canonical_query_chunks_cover_the_sequence():
    for length in (0, 1, 7, 8, 9, 64, 1000, 4097):
        chunks = ref.canonical_query_chunks(length)
        assert len(chunks) == contract.CANONICAL_QUERY_CHUNKS
        assert chunks[0][0] == 0 and chunks[-1][1] == length
        assert all(a <= b for a, b in chunks)
        assert all(chunks[i][1] == chunks[i + 1][0] for i in range(len(chunks) - 1))
        width = -(-length // 8) if length else 0
        assert all(b - a <= width for a, b in chunks)


# ------------------------------------------------------------------ references


def test_fp64_reference_matches_a_dense_masked_softmax():
    q, k, v, gate, cu = _inputs([5, 3], dtype=torch.float64)
    out = ref.gated_attention_fp64(q, k, v, gate, cu)
    for start, end in ((0, 5), (5, 8)):
        n = end - start
        for h in (0, 17, 31):
            s = (q[start:end, h] @ k[start:end, h // 16].T) * 128**-0.5
            s = s.masked_fill(~torch.ones(n, n, dtype=torch.bool).tril(), float("-inf"))
            expect = torch.softmax(s, -1) @ v[start:end, h // 16]
            expect = expect * torch.sigmoid(gate[start:end, h * 128 : (h + 1) * 128])
            torch.testing.assert_close(
                out[start:end, h * 128 : (h + 1) * 128], expect, rtol=0, atol=1e-12
            )


def test_references_agree_within_their_precision():
    q, k, v, gate, cu = _inputs([1, 17, 40])
    fp64 = ref.gated_attention_fp64(q, k, v, gate, cu)
    fp32 = ref.gated_attention_fp32(q, k, v, gate, cu)
    eager = ref.gated_attention_eager_bf16(q, k, v, gate, cu)
    assert (fp32.double() - fp64).abs().max() < 1e-5
    assert (eager.double() - fp64).abs().max() < 5e-2
    assert eager.dtype == torch.bfloat16


def test_fp64_reference_is_differentiable_on_bf16_inputs():
    q, k, v, gate, cu = _inputs([3, 4])
    leaves = [t.double().requires_grad_() for t in (q, k, v, gate)]
    ref.gated_attention_fp64(*leaves, cu).sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in leaves)


def test_paged_reference_matches_training_layout():
    q, k, v, gate, cu = _inputs([37])
    k_cache = torch.zeros(5, 16, 2, 128, dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    pages = torch.tensor([3, 0, 4], dtype=torch.int32)
    slots = pages.long()[torch.arange(37) // 16] * 16 + torch.arange(37) % 16
    ref.write_kv_cache_reference(k, v, k_cache, v_cache, slots)
    assert torch.equal(ref.gather_paged_kv(k_cache, pages[None], 0, 37), k)
    full = ref.gated_attention_fp64(q, k, v, gate, cu)
    # the last 5 tokens as a chunked-prefill step over the cache
    tail = ref.paged_gated_attention_fp64(
        q[32:],
        gate[32:],
        k_cache,
        v_cache,
        cu_seqlens_q=torch.tensor([0, 5], dtype=torch.int32),
        block_table=pages[None],
        seq_lens=torch.tensor([37], dtype=torch.int32),
    )
    torch.testing.assert_close(tail, full[32:], rtol=0, atol=0)


def test_write_kv_cache_reference_skips_negative_slots():
    k = torch.ones(2, 2, 128, dtype=torch.bfloat16)
    cache = torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16)
    ref.write_kv_cache_reference(k, k, cache, cache.clone(), torch.tensor([-1, 3]))
    assert cache[0, 3].eq(1).all() and cache[0, :3].eq(0).all()


# ------------------------------------------------------------------ judgment


def test_judge_tensor_flags_a_single_bad_head():
    q, k, v, gate, cu = _inputs([6, 9])
    good = ref.gated_attention_fp64(q, k, v, gate, cu)
    bad = good.clone()
    bad[6:, 5 * 128 : 6 * 128] *= 1.05
    ok = ref.judge_tensor("y", good, good, cu, 32, tau=1e-3)
    assert ok.ok and ok.worst_normalized_err == 0.0
    verdict = ref.judge_tensor("y", bad, good, cu, 32, tau=1e-3)
    assert not verdict.normalized_ok and verdict.worst_slice == (1, 5)


def test_dq_needs_both_normalized_error_checks():
    # The small head passes the raw and elementwise bounds, but its error
    # exceeds 0.088 even with the denominator floored at 0.1 * RMS.
    cu = torch.tensor([0, 1], dtype=torch.int32)
    reference = torch.tensor([[0.01, 1.0]], dtype=torch.float64)
    candidate = torch.tensor([[0.02, 1.0]], dtype=torch.float64)
    verdict = ref.judge_tensor("dq", candidate, reference, cu, 2, contract.TAU["dq"])
    assert verdict.normalized_ok and verdict.elementwise_ok
    assert verdict.worst_floored_dq_err > contract.TAU_FLOORED["dq"]
    assert not verdict.ok


def test_judge_tensor_structural_zero_and_finiteness():
    q, k, v, gate, cu = _inputs([4])
    r = ref.gated_attention_fp64(q, k, v, gate, cu)
    rows = torch.zeros(4, dtype=torch.bool)
    rows[2] = True
    c = r.clone()
    c[2] = 0
    r2 = r.clone()
    r2[2] = 0
    assert ref.judge_tensor("y", c, r2, cu, 32, tau=1.0, structural_zero_rows=rows).ok
    c[2, 0] = 1e-30
    assert not ref.judge_tensor("y", c, r2, cu, 32, tau=1.0, structural_zero_rows=rows).ok
    c[2, 0] = float("nan")
    assert not ref.judge_tensor("y", c, r2, cu, 32, tau=1.0).finite_ok


# ------------------------------------------------------------------ fail-closed validation


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"window": 2048}, "no sliding window"),
        ({"softcap": 30.0}, "no softcap"),
        ({"rope": True}, "RoPE"),
        ({"scale": 0.1}, "softmax scale"),
        ({"layer_kind": "sliding_attention"}, "full_attention layers only"),
    ],
)
def test_non_global_requests_fail_closed(kwargs, message):
    q, k, v, gate, cu = _inputs([3])
    with pytest.raises(ValueError, match=message):
        ops.global_gated_attention_forward(q, k, v, gate, cu, 3, backend="triton", **kwargs)
    with pytest.raises(ValueError, match=message):
        ops.global_gated_attention(q, k, v, gate, cu, 3, backend="cuda", **kwargs)


def test_unknown_backend_fails_closed():
    q, k, v, gate, cu = _inputs([3])
    with pytest.raises(ValueError, match="backend"):
        ops.global_gated_attention_forward(q, k, v, gate, cu, 3, backend="pytorch")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda t: {**t, "q": t["q"].float()}, "q must be BF16"),
        (lambda t: {**t, "k": t["k"][:, :1].contiguous()}, "k must have shape"),
        (lambda t: {**t, "v": t["v"].transpose(0, 1).contiguous().transpose(0, 1)}, "contiguous"),
        (lambda t: {**t, "gate": t["gate"][:, :128].contiguous()}, "gate must have shape"),
        (lambda t: {**t, "cu": t["cu"].long()}, "int32"),
        (lambda t: {**t, "cu": torch.tensor([0, 2], dtype=torch.int32)}, "end at the token count"),
        (lambda t: {**t, "cu": torch.tensor([0, 4, 3], dtype=torch.int32)}, "non-decreasing"),
        (lambda t: {**t, "max_seqlen": 1}, "max_seqlen"),
    ],
)
def test_malformed_training_inputs_fail_closed(mutate, message):
    q, k, v, gate, cu = _inputs([3])
    t = mutate({"q": q, "k": k, "v": v, "gate": gate, "cu": cu, "max_seqlen": 3})
    with pytest.raises(ValueError, match=message):
        ops.global_gated_attention_forward(
            t["q"], t["k"], t["v"], t["gate"], t["cu"], t["max_seqlen"], backend="triton"
        )


def test_cpu_tensors_fail_closed_without_fallback():
    q, k, v, gate, cu = _inputs([3])
    with pytest.raises(ValueError, match="requires a GPU"):
        ops.global_gated_attention_forward(q, k, v, gate, cu, 3, backend="triton")


def _paged(q_len=1, kv_len=20, pages=3):
    q, _, _, gate, _ = _inputs([q_len])
    cache = torch.zeros(pages, 16, 2, 128, dtype=torch.bfloat16)
    return dict(
        q=q,
        gate=gate,
        k_cache=cache,
        v_cache=cache.clone(),
        cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        seq_lens=torch.tensor([kv_len], dtype=torch.int32),
        max_seqlen_q=q_len,
    )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda a: {**a, "k_cache": torch.zeros(3, 32, 2, 128, dtype=torch.bfloat16)}, "16"),
        (lambda a: {**a, "seq_lens": torch.tensor([40], dtype=torch.int32)}, "fit the block"),
        (lambda a: {**a, "seq_lens": torch.tensor([0], dtype=torch.int32)}, "cover its new"),
        (lambda a: {**a, "block_table": torch.tensor([[0, 7]], dtype=torch.int32)}, "outside"),
        (lambda a: {**a, "block_table": torch.tensor([[0, 1]], dtype=torch.int64)}, "int32"),
    ],
)
def test_malformed_paged_inputs_fail_closed(mutate, message):
    args = mutate(_paged())
    with pytest.raises(ValueError, match=message):
        ops.global_gated_attention_paged(**args, backend="triton")


def test_split_schedule_rejects_multi_token_rows():
    with pytest.raises(ValueError, match="single-token"):
        ops._resolve_schedule("split", 2)
    assert ops._resolve_schedule("auto", 1) == "split"
    assert ops._resolve_schedule("auto", 2) == "monolithic"


def test_write_kv_cache_validates_slots():
    k = torch.zeros(2, 2, 128, dtype=torch.bfloat16)
    cache = torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a GPU"):
        ops.write_kv_cache(k, k, cache, cache, torch.tensor([0, 1]), backend="triton")


@pytest.mark.parametrize("batch", [8191, 8192, 65535])
def test_batch_limit_counts_sequences_not_chunks(batch):
    assert ops._check_lengths([0] * batch + [1], 1, 1)[-1] == 1


def test_batch_exceeding_grid_z_fails_closed():
    with pytest.raises(ValueError, match="grid.z"):
        ops._check_lengths([0] * 65537, 0, 0)


def test_all_empty_references_and_gradients():
    q, k, v, gate, cu = _inputs([0, 0])
    for fn in (ref.gated_attention_fp64, ref.gated_attention_fp32, ref.gated_attention_eager_bf16):
        leaves = [x.requires_grad_() for x in (q, k, v, gate)]
        y = fn(*leaves, cu)
        assert y.shape == (0, 4096)
        assert all(t.numel() == 0 for t in torch.autograd.grad(y.sum(), leaves))
        assert ref.normalized_errors(y, y, cu, 32) == []
    args = _paged(q_len=0, kv_len=0)
    args.pop("max_seqlen_q")
    assert ref.paged_gated_attention_fp64(**args).shape == (0, 4096)


def test_validate_slots_before_cache_mutation():
    ops._check_slots(torch.tensor([-1, -1, 15, 0, -5]), 16)
    ops._check_slots(torch.empty(0, dtype=torch.int64), 0)
    with pytest.raises(ValueError, match="duplicate"):
        ops._check_slots(torch.tensor([1, -1, 0, 1]), 16)
    with pytest.raises(ValueError, match="outside"):
        ops._check_slots(torch.tensor([16]), 16)
    _, k, v, _, _ = _inputs([2])
    cache = torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="duplicate"):
        ref.write_kv_cache_reference(k, v, cache, cache.clone(), torch.tensor([0, 0]))
    assert not cache.any()


@pytest.mark.parametrize("name", ["q", "gate", "k_cache", "v_cache"])
def test_paged_rejects_autograd(name):
    args = _paged()
    args[name].requires_grad_()
    with pytest.raises(RuntimeError, match="autograd"):
        ops.global_gated_attention_paged(**args, backend="triton")
