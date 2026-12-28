# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 router / R3 ablation: combine kernel, strict controls, drift signatures."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.moe.k31_combine import ep_rank_combine, k31_moe_combine


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "k31_moe_combine")


pytestmark = pytest.mark.skipif(not _ready(), reason="CUDA rl_engine._C with k31_moe_combine")


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


# --------------------------------------------------------------------------- combine kernel


def _rows_inv(t, slots, hidden, dtype, seed, rows_per_token=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = t * slots
    rows = (torch.randn(n, hidden, generator=g, device="cuda") * 3).to(dtype)
    inv = torch.randperm(n, generator=g, device="cuda").view(t, slots)
    return rows, inv


@pytest.mark.parametrize("slots", [1, 2, 7, 16, 18, 32])
@pytest.mark.parametrize("rows_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_combine_matches_golden(slots, rows_dtype, out_dtype):
    from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda

    rows, inv = _rows_inv(33, slots, 7168, rows_dtype, slots)
    assert _same(k31_moe_combine_cuda(rows, inv, out_dtype), k31_moe_combine(rows, inv, out_dtype))


def test_combine_is_dispatch_order_invariant():
    """Any row layout (any EP partition's dispatch order) gives the same bytes."""
    from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda

    rows, inv = _rows_inv(64, 18, 7168, torch.bfloat16, 5)
    ref = k31_moe_combine_cuda(rows, inv, torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(9)
    for _ in range(3):
        p = torch.randperm(rows.shape[0], generator=g, device="cuda")  # new layout: row p[i]
        new_rows = torch.empty_like(rows)
        new_rows[p] = rows
        assert _same(k31_moe_combine_cuda(new_rows, p[inv], torch.bfloat16), ref)
    # a token's bytes do not depend on the other tokens in the batch
    one = k31_moe_combine_cuda(rows, inv[5:6], torch.bfloat16)
    assert _same(one, ref[5:6])


def test_combine_ep_rank_order_differs_from_slot_order():
    rows, inv = _rows_inv(256, 18, 7168, torch.float32, 3)
    ids = torch.stack([torch.randperm(898, device="cuda")[:18] for _ in range(256)])
    slot = k31_moe_combine(rows, inv, torch.float32)
    ep = ep_rank_combine(rows, inv, ids, 113, torch.float32)
    assert not _same(slot, ep)
    assert (slot - ep).abs().max().item() < 1e-3


# --------------------------------------------------------------------------- the layer


@pytest.fixture(scope="module")
def layer():
    pytest.importorskip("deep_gemm")
    try:
        from rl_engine.kernels.ops.cuda.matmul.deepgemm import require_deepgemm

        require_deepgemm(torch.device("cuda"))
        import rl_engine._C as ext

        if not hasattr(ext, "sm90_moe_fc1_forward"):
            pytest.skip("build with KERNEL_ALIGN_MOE_SM90=1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"DeepGEMM / SM90 MoE unavailable: {exc}")
    from rl_engine.ops.moe.k31_moe_layer import K31MoEConfig, K31ReducedMoE

    model = K31ReducedMoE(K31MoEConfig(ffn=128, vocab=2048, seed=3))
    x, t = model.make_tokens(512, seed=11)
    return model, x, t


def _cmp(model, a, b):
    from rl_engine.ops.moe.k31_moe_ablation import compare

    return compare(a, b, model.bias)


def test_a0_strict_decode_batches_bitwise(layer):
    model, x, t = layer
    train = model.forward(x, t, grad=True, hash_rows=True)
    for b in (1, 8, 64):
        n = {1: 24, 8: 64, 64: 512}[b]
        dec = model.forward_chunked(x[:n], t[:n], b, grad_tokens=n, hash_rows=True)
        r = _cmp(model, dec, train)
        assert r["bitwise_zero"], (b, r["first_divergent_boundary"], r["boundaries"])
        assert r["routing"]["set_diff_frac"] == 0 == r["drift"]["logp_max_abs"]
        assert r["drift"]["dx_max_abs"] == 0


def test_r3_replay_of_strict_ids_equals_recompute(layer):
    """A3: replaying strict ids changes nothing, bit for bit."""
    model, x, t = layer
    ref = model.forward(x, t, grad=True, hash_rows=True)
    dec = model.forward_chunked(x, t, 8, hash_rows=True)
    r3 = model.forward(x, t, replay_ids=dec.ids, grad=True, hash_rows=True)
    r = _cmp(model, ref, r3)
    assert r["bitwise_zero"], r["first_divergent_boundary"]
    assert _same(r3.weights, ref.weights) and _same(r3.ids, ref.ids)


def test_c0_c1_c2_controls(layer):
    from rl_engine.ops.moe.k31_moe_ablation import index_run

    model, x, t = layer
    ref = model.forward(x, t, grad=True, hash_rows=True)
    # C0 batch invariance
    for b in (7, 100):
        got = model.forward_chunked(x, t, b, grad_tokens=x.shape[0], hash_rows=True)
        assert _cmp(model, ref, got)["bitwise_zero"]
    # C1 token reorder
    p = torch.randperm(x.shape[0], device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    inv = torch.empty_like(p)
    inv[p] = torch.arange(x.shape[0], device="cuda")
    got = index_run(model.forward(x[p], t[p], grad=True, hash_rows=True), inv)
    assert _cmp(model, ref, got)["bitwise_zero"]
    # C2 run to run
    assert _cmp(model, ref, model.forward(x, t, grad=True, hash_rows=True))["bitwise_zero"]


def test_a1_native_router_drifts(layer):
    model, x, t = layer
    train = model.forward(x, t, router="native", grad=True, hash_rows=True)
    dec = model.forward_chunked(x[:64], t[:64], 1, router="native", grad_tokens=64, hash_rows=True)
    r = _cmp(model, dec, train)
    assert not r["bitwise_zero"]
    assert r["first_divergent_boundary"] == "router_logits"  # cuBLAS shape-dependent bits
    assert r["routing"]["logit_token_mismatch_frac"] > 0
    assert r["routing"]["max_gate_weight_diff"] > 0
    assert r["drift"]["dx_max_abs"] > 0  # FP32 dX sees the weight bits; MXFP8 hides them in out


def test_a2_native_r3_has_no_routing_divergence_but_drift(layer):
    model, x, t = layer
    dec = model.forward_chunked(x[:64], t[:64], 1, router="native", hash_rows=True)
    train = model.forward(x, t, router="native", grad=False, hash_rows=True)
    replay = train.ids.clone()
    replay[:64] = dec.ids
    r3 = model.forward(x, t, router="native", replay_ids=replay, hash_rows=True)
    r = _cmp(model, dec, r3)
    assert r["routing"]["set_diff_frac"] == 0 and r["routing"]["order_diff_frac"] == 0
    assert r["routing"]["max_gate_weight_diff"] > 0  # weights come from the train logits
    assert r["first_divergent_boundary"] == "router_logits"


def test_compare_reports_routing_flip_separately(layer):
    """A hand-made 16/17 flip: routing group lights up, the gap is reported."""
    import copy

    model, x, t = layer
    ref = model.forward(x[:64], t[:64], hash_rows=True)
    got = copy.copy(ref)
    ids = ref.ids.clone()
    runner_up = torch.sigmoid(ref.logits) + model.bias
    runner_up.scatter_(1, ids.long(), -1.0)
    ids[3, 15] = runner_up[3].argmax().int()
    got.ids = ids
    r = _cmp(model, ref, got)
    assert r["routing"]["set_diff_frac"] == 1 / 64 and r["routing"]["order_diff_frac"] == 1 / 64
    assert r["first_divergent_boundary"] == "router_ids_set" and r["first_divergent_token"] == 3
    assert r["cutoff_gap"]["flipped_tokens"] == 1 and r["cutoff_gap"]["flipped_min"] > 0


def test_a4_combine_order_signature(layer):
    model, x, t = layer
    ref = model.forward(x, t, grad=True, hash_rows=True)
    for order in ("expert_id", "ep_rank", "ep_rank_bf16"):
        r = _cmp(model, ref, model.forward(x, t, order=order, grad=True, hash_rows=True))
        assert r["routing"]["set_diff_frac"] == 0 == r["routing"]["order_diff_frac"]
        assert r["boundaries"]["expert_out"]["tokens"] == 0  # the rows themselves are identical
        assert r["drift"]["dx_mismatch_frac"] > 0  # FP32 fan-in is order dependent
        if order == "ep_rank_bf16":  # BF16 partials: the forward output drifts too
            assert r["first_divergent_boundary"] == "combine"
            assert r["drift"]["out_mismatch_frac"] > 0


def test_a5_act_quant_signature(layer):
    model, x, t = layer
    off = model.forward(x, t, expert="bf16", quant=False, grad=True, hash_rows=True)
    on = model.forward(x, t, expert="bf16", quant=True, grad=True, hash_rows=True)
    r = _cmp(model, off, on)
    assert r["routing"]["set_diff_frac"] == 0 and r["routing"]["max_gate_weight_diff"] == 0
    assert r["first_divergent_boundary"] == "expert_out"
    assert r["drift"]["out_max_abs"] > 0 and r["drift"]["dx_max_abs"] > 0


def test_a6_slot_order_signature(layer):
    from rl_engine.ops.moe.k31_moe_layer import native_slot_perm

    model, x, t = layer
    ref = model.forward(x, t, grad=True, hash_rows=True)
    perm = native_slot_perm(ref.logits, model.bias, ref.ids)
    got = model.forward(x, t, slot_perm=perm, grad=True, hash_rows=True)
    r = _cmp(model, ref, got)
    assert r["routing"]["set_diff_frac"] == 0
    assert r["routing"]["order_diff_frac"] > 0.9  # unsorted order differs from rank order
    assert r["boundaries"]["expert_out"]["tokens"] == 0
    assert r["first_divergent_boundary"] == "router_ids_order"
    assert r["drift"]["dx_mismatch_frac"] > 0


def test_empty_ep_and_mixed_device_combine():
    import rl_engine._C as ext

    rows = torch.empty(0, 128, device="cuda")
    inv = torch.empty(0, 16, dtype=torch.long, device="cuda")
    assert ep_rank_combine(rows, inv, inv, 16).shape == rows.shape
    with pytest.raises(RuntimeError, match="share a CUDA device"):
        ext.k31_moe_combine(rows, inv.cpu(), rows)
