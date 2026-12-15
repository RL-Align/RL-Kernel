# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests: Kimi-K3.1 DSA top-k contract, packed ranges and index mapping (golden impl)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.dsa_topk import (
    DSA_TOPK_PROFILE,
    DSATopKContract,
    kimi_k31_dsa_topk_contract,
    validate_cu_seqlens,
)
from rl_engine.ops.attention.dsa_topk import (
    dsa_topk_decode,
    dsa_topk_prefill,
    dsa_topk_select,
    packed_causal_ranges,
    sort_indices_ascending,
    to_global_indices,
)

K31_TEXT_CONFIG = {
    "dsa_config": {
        "index_topk": 2048,
        "index_num_heads": 32,
        "index_head_dim": 128,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
}
C = DSATopKContract(top_k=8)


def _scores(rows, width, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.relu(torch.randn(rows, width, generator=gen) - 1.0)  # many exact zeros


def _i32(*v):
    return torch.tensor(v, dtype=torch.int32)


def test_contract_from_pinned_config():
    c = kimi_k31_dsa_topk_contract(K31_TEXT_CONFIG)
    assert (c.top_k, c.tie_rule, c.profile) == (2048, "larger_index", DSA_TOPK_PROFILE)


def test_contract_rejects_index_sharing_and_bad_fields():
    cfg = {"dsa_config": {**K31_TEXT_CONFIG["dsa_config"], "index_topk_freq": 2}}
    with pytest.raises(ValueError, match="index_topk_freq"):
        kimi_k31_dsa_topk_contract(cfg)
    for bad in (0, -1, 2049, True, 1.5):
        with pytest.raises(ValueError):
            DSATopKContract(top_k=bad)
    with pytest.raises(ValueError, match="tie_rule"):
        DSATopKContract(top_k=8, tie_rule="smaller_index")
    with pytest.raises(ValueError, match="profile"):
        DSATopKContract(top_k=8, profile="other")


def test_tie_rule_prefers_larger_index():
    scores = torch.zeros(1, 10)
    out = dsa_topk_select(scores, _i32(0), _i32(10), contract=C, impl="golden")
    assert out[0].tolist() == [9, 8, 7, 6, 5, 4, 3, 2]
    out = dsa_topk_select(scores, _i32(0), _i32(5), contract=C, impl="golden")
    assert out[0].tolist() == [4, 3, 2, 1, 0, -1, -1, -1]


def test_fewer_visible_keys_select_all_padded():
    s = _scores(3, 20)
    out = dsa_topk_select(s, _i32(0, 2, 5), _i32(3, 4, 5), contract=C, impl="golden")
    assert sorted(out[0][:3].tolist()) == [0, 1, 2] and (out[0][3:] == -1).all()
    assert sorted(out[1][:2].tolist()) == [0, 1] and (out[1][2:] == -1).all()
    assert (out[2] == -1).all()  # empty row


def test_packed_causal_ranges_and_global_indices():
    cu = torch.tensor([0, 3, 3, 7])
    starts, ends, seq = packed_causal_ranges(cu)
    assert starts.tolist() == [0, 0, 0, 3, 3, 3, 3]
    assert ends.tolist() == [1, 2, 3, 4, 5, 6, 7] and seq.tolist() == starts.tolist()
    s2, e2, _ = packed_causal_ranges(cu, query_start=2, query_end=5)
    assert s2.tolist() == [0, 3, 3] and e2.tolist() == [3, 4, 5]
    local = _i32(2, 0, -1), _i32(1, -1, -1)
    glob = to_global_indices(torch.stack([local[0], local[1]]), _i32(0, 3))
    assert glob.tolist() == [[2, 0, -1], [4, -1, -1]]


def test_prefill_global_indices_stay_inside_own_document():
    cu = torch.tensor([0, 6, 15, 20])
    scores = _scores(20, 20, seed=3)
    out = dsa_topk_prefill(scores, cu, contract=C, impl="golden")
    for q in range(20):
        seq = int(torch.bucketize(torch.tensor(q), cu[1:], right=True))
        lo = int(cu[seq])
        valid = out[q][out[q] >= 0]
        assert valid.numel() == min(8, q - lo + 1)
        assert bool(((valid >= lo) & (valid <= q)).all())
        assert valid.unique().numel() == valid.numel()


def test_prefill_row_equals_decode_row_bitwise():
    cu = torch.tensor([0, 40])
    scores = _scores(40, 40, seed=5)
    pre = dsa_topk_prefill(scores, cu, contract=C, impl="golden")
    for t in range(40):
        row = scores[t : t + 1, : t + 1].contiguous()
        dec = dsa_topk_decode(row, _i32(t + 1), contract=C, impl="golden")
        assert torch.equal(dec[0], pre[t])
    padded = torch.zeros(1, 64)
    padded[0, :40] = scores[39]
    assert torch.equal(dsa_topk_decode(padded, _i32(40), contract=C, impl="golden")[0], pre[39])


def test_cp_query_shard_matches_unsharded_global_indices():
    cu = torch.tensor([0, 11, 30])
    scores = _scores(30, 30, seed=7)
    full = dsa_topk_prefill(scores, cu, contract=C, impl="golden")
    for lo, hi in ((0, 7), (7, 19), (19, 30)):
        part = dsa_topk_prefill(
            scores[lo:hi], cu, contract=C, query_start=lo, query_end=hi, impl="golden"
        )
        assert torch.equal(part, full[lo:hi])


def test_sort_indices_ascending():
    x = torch.tensor([[5, 2, 9, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    assert sort_indices_ascending(x).tolist() == [[2, 5, 9, -1], [-1, -1, -1, -1]]


def test_fail_closed_validation():
    s = _scores(2, 8)
    ok = (_i32(0, 0), _i32(4, 8))
    with pytest.raises(ValueError, match="FP32"):
        dsa_topk_select(s.double(), *ok, contract=C, impl="golden")
    with pytest.raises(ValueError, match="2-D"):
        dsa_topk_select(s[0], *ok, contract=C, impl="golden")
    with pytest.raises(ValueError, match="int32"):
        dsa_topk_select(s, ok[0].long(), ok[1], contract=C, impl="golden")
    with pytest.raises(ValueError, match="int32"):
        dsa_topk_select(s, _i32(0), _i32(4), contract=C, impl="golden")
    for starts, ends in (
        (_i32(-1, 0), _i32(4, 8)),
        (_i32(5, 0), _i32(4, 8)),
        (_i32(0, 0), _i32(4, 9)),
    ):
        with pytest.raises(ValueError, match="row ranges"):
            dsa_topk_select(s, starts, ends, contract=C, impl="golden")
    with pytest.raises(ValueError, match="impl"):
        dsa_topk_select(s, *ok, contract=C, impl="triton")
    for cu in (torch.tensor([1, 5]), torch.tensor([0, 5, 3]), torch.tensor([[0, 1]]),
               torch.tensor([0.0, 1.0]), torch.tensor([], dtype=torch.int64)):  # fmt: skip
        with pytest.raises(ValueError, match="cu_seqlens"):
            validate_cu_seqlens(cu)
    with pytest.raises(ValueError, match="query range"):
        packed_causal_ranges(torch.tensor([0, 4]), query_start=2, query_end=9)
    with pytest.raises(ValueError, match="int32"):
        to_global_indices(torch.zeros(1, 2, dtype=torch.int64), _i32(0))


@pytest.mark.parametrize("value", [True, 1.5, "2048", None])
def test_reject_coerced_topk(value):
    with pytest.raises(ValueError, match="top_k must be an integer"):
        kimi_k31_dsa_topk_contract({"dsa_config": {"index_topk": value}})


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_reject_coerced_frequency(value):
    with pytest.raises(ValueError, match="index_topk_freq"):
        kimi_k31_dsa_topk_contract({"dsa_config": {"index_topk": 2048, "index_topk_freq": value}})


@pytest.mark.parametrize("cfg", [None, {}, {"dsa_config": None}, {"dsa_config": {}}])
def test_missing_config(cfg):
    with pytest.raises(ValueError, match="config"):
        kimi_k31_dsa_topk_contract(cfg)


def test_default_frequency():
    assert kimi_k31_dsa_topk_contract({"dsa_config": {"index_topk": 2048}}).top_k == 2048


def test_roofline_counts_actual_topk_work():
    from benchmarks.benchmark_kimi_k31_dsa_topk import roofline_points

    points = roofline_points({
        "decode": {"N=1 W=8192": {"torch.topk": 1.0, "stable_topk": 1.0}},
        "prefill": {"T=5120": {"torch.topk (2048-query chunks)": 1.0, "stable_topk": 1.0}},
    })
    decode, strict_decode, prefill, strict_prefill = points
    assert decode.bytes == 8192 * 4 + 2048 * 12
    assert strict_decode.bytes == 8192 * 4 + 8 + 2048 * 4
    assert prefill.flops == 2048 * 4096 + 1024 * 5120
    assert prefill.bytes == prefill.flops * 4 + 3072 * 2048 * 12
    assert strict_prefill.flops == 5120 * 5121 // 2
    assert strict_prefill.bytes == strict_prefill.flops * 4 + 5120 * (8 + 2048 * 4)
