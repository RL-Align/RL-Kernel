# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item 28: 13-layer Kimi-K3.1 chain on real tensors - AttnRes block boundary, packed attention,
sparse top-k over more than 2048 valid history (H20, strict env).

Needs the 13-layer real-tensor cache (``K31_TEXT13L_CACHE`` or /root/autodl-tmp/work/k31_text13l),
a CUDA SM90 device, ``CUBLAS_WORKSPACE_CONFIG=:16:8`` and ``CUBLASLT_WORKSPACE_SIZE=1``. The
4-layer equivalence tests (just-in-time experts, offloaded store) use the item-27 cache.
"""

import json
import os

import pytest
import torch

from rl_engine.validation.k31_chain import weights as W

_ok, _why = W.cache_available(W.cache_dir_13l(), layers=13)
_ok4, _why4 = W.cache_available()
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (H20)")
_strict = pytest.mark.skipif(
    os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8"
    or os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1",
    reason="strict det-GEMM env (CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1)",
)
need13 = [
    pytest.mark.skipif(not _ok, reason=_why or "13-layer tensor cache missing"),
    _gpu,
    _strict,
]
need4 = [
    pytest.mark.skipif(not _ok4, reason=_why4 or "4-layer tensor cache missing"),
    _gpu,
    _strict,
]


def _mark(marks):
    def deco(fn):
        for m in marks:
            fn = m(fn)
        return fn

    return deco


@pytest.fixture(scope="module")
def weights13():
    return W.ChainWeights(W.cache_dir_13l(), layers=13, experts="auto")


@pytest.fixture(scope="module")
def matrix(weights13):
    from rl_engine.validation.k31_chain.ablations13 import (
        ABLATIONS_13L,
        CHAIN_KWARGS_13L,
        DECODE_TOKENS_13L,
        EXPECTED_13L,
        LENGTHS_13L,
        SEED_13L,
    )
    from rl_engine.validation.k31_chain.chain import build_fixture
    from rl_engine.validation.k31_chain.matrix import Matrix

    fx = build_fixture(weights13, LENGTHS_13L, SEED_13L)
    return Matrix(
        weights13,
        fx,
        decode_tokens=DECODE_TOKENS_13L,
        ablations=ABLATIONS_13L,
        expected=EXPECTED_13L,
        chain_kwargs=CHAIN_KWARGS_13L,
    )


# --------------------------------------------------------------------------- provenance / layout


@_mark(need13)
def test_manifest_provenance_13_layers():
    path = W.cache_dir_13l()
    s = W.verify_manifest(path)
    assert s["tensors"] >= 2600 and s["bytes"] > 24e9
    m = json.load(open(os.path.join(path, "manifest.json")))
    assert sorted(int(k) for k in m["expert_subsets"]) == list(range(1, 13))
    for layer in range(1, 13):
        sub = m["expert_subsets"][str(layer)]
        assert len(sub) == 32 and sub == sorted(set(sub))
        cal = m["expert_calibration"][str(layer)]
        assert cal["subset"] == sub
        # layers 1-3 reuse the item-27 subsets (4-layer fixture); 4-12 use the 13-layer fixture
        assert cal["router_tokens"] == (2848 if layer <= 3 else sum(m_lengths()))
        assert m["expert_coverage_13l"][str(layer)]["subset_slot_coverage"] > 0.1
    for layer in range(4, 13):
        key = f"language_model.model.layers.{layer}.self_attn.o_proj.weight"
        ent = m["tensors"][key]
        assert len(ent["sha256"]) == 64 and ent["source_shard"].endswith(".safetensors")
        assert ent["file"] == f"layer{layer}.safetensors"
    for layer in range(0, 4):  # layers 0..3 are shared with the item-27 cache by symlink
        assert os.path.realpath(os.path.join(path, f"layer{layer}.safetensors")).endswith(
            f"k31_text4l/layer{layer}.safetensors"
        ) or not os.path.islink(os.path.join(path, f"layer{layer}.safetensors"))


def m_lengths():
    from rl_engine.validation.k31_chain.ablations13 import LENGTHS_13L

    return LENGTHS_13L


@_mark(need13)
def test_layer_types_3kda_1dsa(weights13):
    kinds = [lw.kind for lw in weights13.layers]
    assert kinds == ["kda", "kda", "kda", "dsa"] * 3 + ["kda"]
    assert [i for i, k in enumerate(kinds) if k == "dsa"] == [3, 7, 11]
    for i, lw in enumerate(weights13.layers):
        has_idx = any(k.startswith("self_attn.indexer.") for k in lw.t)
        assert has_idx == (lw.kind == "dsa"), i
        assert ("self_attn.q_a_proj.weight" in lw.t) == (lw.kind == "dsa")
        assert ("self_attn.q_conv1d.weight" in lw.t) == (lw.kind == "kda")
        assert lw.mlp == ("dense" if i == 0 else "moe")
    from rl_engine.contracts.diagnostics import k31_13layer as ax

    assert ax.DSA_LAYERS_0BASED == (3, 7, 11) and ax.COMMIT_LAYERS == (0, 12)


def test_boundary_semantics_match_the_public_code_and_the_item07_fixture():
    """``layer_idx % 12 == 0`` commits (0 and 12); the 1-based item-07 flag marks 12 = layer 11."""
    pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("item-07 fixture synthesis needs CUDA")
    from rl_engine.contracts.diagnostics import k31_13layer as ax
    from rl_engine.validation.k31_capacity_fixture import fixtures as fx07
    from rl_engine.validation.k31_chain.chain import StrictOps

    bundle = fx07._build_fixture(
        "k31_13layer_attnres_boundary", 13, packed_seqlens=(2560, 512), materialize_weights=False
    )
    flagged_1b = [s.layer_idx_1based for s in bundle.layer_specs if s.is_attn_res_boundary]
    assert flagged_1b == [12]  # LAST layer of block 0 (0-based 11)
    assert [s.attn_res_block_id for s in bundle.layer_specs] == [0] * 12 + [1]
    ops = StrictOps()
    assert [i for i in range(13) if ops.commit_layer(i)] == [0, 12] == list(ax.COMMIT_LAYERS)
    assert ax.FIRST_COMPLETED_BLOCK_READER == 12 == flagged_1b[0]
    assert bundle.crosses_attn_res_boundary
    assert [s.attention_kind for s in bundle.layer_specs] == [
        k for k, _ in ax.LAYER_PLAN_13L
    ]  # same 3 KDA : 1 DSA layout as the fixture of item 07


@_mark(need13)
def test_fixture_lengths_exceed_index_topk(matrix):
    lengths = matrix.fx.lengths
    assert sorted(lengths, reverse=True)[:2] == [max(lengths), sorted(lengths)[1]]
    assert sum(1 for n in lengths if n > 2048 + 16) == 2  # two requests keep dropping in decode
    assert min(lengths) < 2048


# --------------------------------------------------------------------------- boundary state


@_mark(need13)
def test_history_boundary_traces_the_block_commit(matrix):
    """Slot 0 = embedding, slot 1 = the committed summary = the prefix entering layer 12."""
    H = 7168
    res = matrix.baselines() or matrix.base_train
    st = res.store
    emb = st.buf[(-1, "embedding", "embed")]
    h = {li: st.buf[(li, "attnres", "history")] for li in range(13)}
    assert all(v.shape[1] == 3 * H for v in h.values())  # fixed padded shape: 3 slots
    for li in range(13):
        slot0, slot1, slot2 = h[li][:, :H], h[li][:, H : 2 * H], h[li][:, 2 * H :]
        assert torch.equal(slot0, emb), li
        assert not bool(slot2.any()), li
        if li < 12:
            assert not bool(slot1.any()), li  # not committed yet
        else:
            commit = st.buf[(12, "attnres", "block_commit")]
            assert torch.equal(slot1, commit)
            assert torch.equal(commit, st.buf[(11, "attnres", "layer_out")])
    assert (0, "attnres", "block_commit") in st.buf and (12, "attnres", "block_commit") in st.buf
    assert not any(k[0] not in (0, 12) and k[2] == "block_commit" for k in st.buf)
    # layer 12's attention-side mix reads ONE history entry, its MLP-side mix reads TWO
    from rl_engine.ops.norm.attn_res import attn_res_mix
    from rl_engine.validation.k31_chain.chain import CT

    lw = matrix.w.layers[12]
    rows = torch.arange(0, matrix.fx.total, 97)
    dev = torch.device(matrix.w.device)

    def rows_(t):
        return t[rows.to(t.device)].to(dev).contiguous()

    prefix_in = rows_(st.buf[(11, "attnres", "layer_out")])
    hist_pre = rows_(emb).unsqueeze(1)
    a = attn_res_mix(
        prefix_in, hist_pre, lw["self_attention_res_norm.weight"],
        lw["self_attention_res_proj.weight"], contract=CT["attn_res"],
    )  # fmt: skip
    assert torch.equal(a, rows_(st.buf[(12, "attnres", "attn_mix")]))
    hist_post = rows_(h[12])[:, : 2 * H].reshape(-1, 2, H).contiguous()
    m = attn_res_mix(
        rows_(st.buf[(12, "attnres", "prefix_attn")]), hist_post, lw["mlp_res_norm.weight"],
        lw["mlp_res_proj.weight"], contract=CT["attn_res"],
    )  # fmt: skip
    assert torch.equal(m, rows_(st.buf[(12, "attnres", "mlp_mix")]))
    # the prefix of layer 12 restarts after the commit: prefix_attn == attn_out there
    assert torch.equal(
        st.buf[(12, "attnres", "prefix_attn")], st.buf[(12, "attention", "attn_out")]
    )


@_mark(need13)
def test_dsa_history_over_2048_at_every_dsa_layer_train_and_rollout(matrix):
    """Measured from the recorded ``dsa_topk`` boundaries, not assumed."""
    from rl_engine.validation.k31_chain.ablations13 import dsa_history_report
    from rl_engine.validation.k31_chain.config import layer_schedule

    matrix.baselines()
    sched = layer_schedule(13)
    for name, run in (("train", matrix.base_train), ("rollout", matrix.base_roll)):
        rep = dsa_history_report(run.store, matrix.fx.cu, sched)
        assert sorted(rep) == [3, 7, 11], name
        for li, per in rep.items():
            reqs = per["requests"]
            for r in (0, 1):  # the two long requests
                e = reqs[r]
                assert e["length"] > 2048 and e["rows_filled"] == e["length"]
                assert e["rows_over_topk"] == e["length"] - 2048
                assert e["kept_equals_topk_on_all_over_rows"], (name, li, r)
                assert e["max_dropped_keys"] == e["length"] - 2048 >= 40, (name, li, r)
                assert e["sampled_rows_unique_and_causal"], (name, li, r)
            short = reqs[2]  # control: no keys dropped
            assert short["rows_over_topk"] == 0 and short["max_dropped_keys"] == 0
            assert short["kept_equals_valid_on_short_rows"]
    # rollout decode rows (the last decode_tokens of each request) select from > 2048 valid keys
    dec = matrix.decode_tokens
    st = matrix.base_roll.store
    for li in (3, 7, 11):
        idx = st.buf[(li, "indexer_topk", "dsa_topk")]
        for r in (0, 1):
            lo, hi = matrix.fx.cu[r], matrix.fx.cu[r + 1]
            valid = torch.arange(1, hi - lo + 1)[-dec:]
            kept = (idx[hi - dec : hi] >= 0).sum(1).cpu()
            assert bool((valid > 2048).all()) and bool((kept == 2048).all()), (li, r)
            assert bool(((valid - kept) >= 1).all())


# --------------------------------------------------------------------------- matrix rows


@_mark(need13)
def test_A0_strict_train_vs_rollout_bitwise_all_13_layers(matrix):
    row = matrix.A0()
    assert row["bitwise_zero"], row["first_drift"]
    from rl_engine.contracts.diagnostics.k31_13layer import boundary_sequence_13l

    assert row["compared_boundaries"] == len(boundary_sequence_13l())
    assert row["trace_identical"] and row["logp_bitwise_equal"]
    # every program-order boundary of the contract was really recorded
    keys = {(k[0], k[2]) for k in matrix.base_train.store.order}
    missing = [b for b in boundary_sequence_13l() if b not in keys]
    assert not missing, missing[:5]


@_mark(need13)
def test_C0_batch_composition(matrix):
    assert matrix.C0()["bitwise_zero"]


@_mark(need13)
def test_C1_request_reorder(matrix):
    assert matrix.C1()["bitwise_zero"]


@_mark(need13)
def test_C2_run_to_run(matrix):
    assert matrix.C2()["bitwise_zero"]


@_mark(need13)
def test_backward_rows_bitwise(matrix):
    row = matrix.backward_rows()
    assert row["bitwise_zero"] and row["grad_boundaries"] == 15  # embed + 13 layers + final


@_mark(need13)
@pytest.mark.parametrize("key", ["A1", "A2", "A3", "A4", "A5", "A6", "A6b", "A7", "A8"])
def test_ablation_detected_with_correct_first_drift(matrix, key):
    row = matrix.ablation(key)
    assert row["detected"], f"{key} not detected"
    assert row["first_drift_correct"], (key, row["first_drift"], row["expected_first_drift"])
    assert row["growth"][0]["mismatch_rows"] > 0
    f = row["first_drift"]
    if key in ("A6", "A7"):
        assert f["layer"] == 12 and f["name"] == "history"
    if key == "A6b":
        assert f["layer"] == 11
    if key == "A8":
        # first token whose history exceeds 2048 valid keys
        assert f["name"] == "dsa_topk" and f["layer"] == 3 and f["pos_in_request"] >= 2048


@_mark(need13)
def test_A6_late_commit_never_commits_the_second_block(matrix):
    row = matrix.rows.get("A6") or matrix.ablation("A6")
    assert any("block_commit" in k and "12" in k for k in row["boundaries_only_in_strict"])


@_mark(need13)
def test_hf_reference_reports_drift_not_zero(matrix):
    d = matrix.hf_reference()
    assert not d["bitwise_zero"] and d["first_drift"] is not None
    assert d["logp_max_abs_diff"] > 0 and d["rows"] == matrix.fx.total


@_mark(need13)
def test_restricted_router_never_selects_excluded_experts(matrix):
    matrix.baselines()
    st = matrix.base_train.store
    for li in range(1, 13):
        ids = st.buf[(li, "router", "moe_ids")].long()
        allowed = matrix.w.layers[li].expert_mask.to(ids.device)
        assert bool(allowed[ids].all()) and ids.shape[1] == 16


@_mark(need13)
def test_unknown_ablation_fails_closed(matrix):
    with pytest.raises(KeyError):
        matrix.ablation("A9")


@_mark(need13)
def test_strict_chain_calls_the_history_kernel_and_fails_closed(matrix, monkeypatch):
    from rl_engine.ops.norm import k31_attn_res_history as kern
    from rl_engine.validation.k31_chain import chain as C

    assert C.StrictOps().meta("history").profile == kern.K31_ATTN_RES_HISTORY_PROFILE
    calls = {"n": 0}
    real = kern._C

    class Spy:
        def __getattr__(self, n):
            return getattr(real, n)

        def k31_attn_res_history_commit(self, *a):
            calls["n"] += 1
            return real.k31_attn_res_history_commit(*a)

    monkeypatch.setattr(kern, "_C", Spy())
    fx_small = _small_fx(matrix)
    chain = C.K31Chain(matrix.w, **{"trace_history": True})
    chain.run_train(fx_small, record=False)
    # layer 0 commits into an empty history (a zero-copy view); layer 12 runs the kernel
    assert calls["n"] == 1

    class Missing:
        def __getattr__(self, n):
            if n == "k31_attn_res_history_commit":
                raise AttributeError(n)
            return getattr(real, n)

    monkeypatch.setattr(kern, "_C", Missing())
    with pytest.raises(RuntimeError, match="no silent fallback"):
        C.K31Chain(matrix.w).run_train(fx_small, record=False)


def _small_fx(matrix):
    from rl_engine.validation.k31_chain.chain import build_fixture

    return build_fixture(matrix.w, (64, 40), 7)


# --------------------------------------------------------------------------- 4-layer equivalence


@_mark(need4)
def test_jit_expert_dequant_is_byte_identical_to_eager_on_the_4_layer_chain():
    """Packed experts dequantised on use give the exact bytes of the pre-dequantised weights."""
    from rl_engine.validation.k31_chain.boundaries import compare_stores
    from rl_engine.validation.k31_chain.chain import K31Chain, build_fixture

    eager = W.ChainWeights(layers=4, experts="eager")
    jit = W.ChainWeights(layers=4, experts="jit")
    assert jit.experts_mode == "jit" and not jit.layers[1].experts and jit.layers[1].packed
    for e in jit.layers[1].expert_ids[:3]:
        a, b = eager.layers[1].expert(e), jit.layers[1].expert(e)
        for w in ("w1", "w3", "w2"):
            assert torch.equal(a[w].view(torch.int16), b[w].view(torch.int16))
    fx = build_fixture(eager, (160, 72, 33), 11)
    ra = K31Chain(eager).run_train(fx)
    rb = K31Chain(jit).run_train(fx)
    rep = compare_stores(ra.store, rb.store, fx.cu)
    assert rep.bitwise_zero and rep.compared > 80
    assert torch.equal(ra.logp.view(torch.int32), rb.logp.view(torch.int32))
    ro_a = K31Chain(eager).run_rollout(fx, chunk=64, decode_tokens=8)
    ro_b = K31Chain(jit).run_rollout(fx, chunk=64, decode_tokens=8)
    assert compare_stores(ro_a.store, ro_b.store, fx.cu).bitwise_zero
    assert torch.equal(ro_a.logp.view(torch.int32), ro_b.logp.view(torch.int32))


@_mark(need4)
def test_offloaded_store_equals_device_store_on_the_4_layer_chain():
    """Host-resident boundary buffers + put-time fingerprints change nothing observable."""
    from rl_engine.validation.k31_chain.boundaries import compare_stores
    from rl_engine.validation.k31_chain.chain import K31Chain, build_fixture

    w = W.ChainWeights(layers=4)
    fx = build_fixture(w, (150, 41), 5)
    dev = K31Chain(w, offload_store=False).run_train(fx)
    off = K31Chain(w, offload_store=True).run_train(fx)
    assert off.store.offload and not dev.store.offload
    assert dev.store.order == off.store.order
    for key in dev.store.order:
        assert torch.equal(dev.store.fingerprints(key), off.store.fingerprints(key)), key
        assert torch.equal(dev.store.buf[key].cpu(), off.store.buf[key]), key
    assert compare_stores(dev.store, off.store, fx.cu).bitwise_zero
    ro_dev = K31Chain(w, offload_store=False).run_rollout(fx, chunk=64, decode_tokens=6)
    ro_off = K31Chain(w, offload_store=True).run_rollout(fx, chunk=64, decode_tokens=6)
    assert compare_stores(ro_dev.store, ro_off.store, fx.cu).bitwise_zero
    # offloaded store still localises a real drift identically
    abl = _ablated_rollout(w, fx, offload=True)
    abl_dev = _ablated_rollout(w, fx, offload=False)
    r1 = compare_stores(dev.store, abl, fx.cu)
    r2 = compare_stores(dev.store, abl_dev, fx.cu)
    assert r1.first is not None and (r1.first.layer, r1.first.name, r1.first.row) == (
        r2.first.layer,
        r2.first.name,
        r2.first.row,
    )


def _ablated_rollout(w, fx, offload):
    from rl_engine.validation.k31_chain.chain import A5Bf16AttnRes, K31Chain

    return (
        K31Chain(w, A5Bf16AttnRes(), offload_store=offload)
        .run_rollout(fx, chunk=64, decode_tokens=6)
        .store
    )


@_mark(need4)
def test_four_layer_chain_still_uses_the_history_kernel_with_old_boundaries():
    """The 4-layer chain keeps its boundary list (no history boundaries unless asked for)."""
    from rl_engine.contracts.diagnostics.k31_chain import boundary_sequence
    from rl_engine.validation.k31_chain.chain import K31Chain, build_fixture

    w = W.ChainWeights(layers=4)
    fx = build_fixture(w, (96, 32), 3)
    r = K31Chain(w).run_train(fx)
    got = {(k[0], k[2]) for k in r.store.order}
    assert got == set(boundary_sequence())
    r2 = K31Chain(w, trace_history=True).run_train(fx)
    extra = {(k[0], k[2]) for k in r2.store.order} - got
    assert extra == {(0, "block_commit")} | {(i, "history") for i in range(4)}
