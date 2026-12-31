# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Long-horizon streaming drift and cache rebuild (RFC #1015 row 45)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from benchmarks.vidu_s3 import long_stream_drift_gate as G
from benchmarks.vidu_s3._gate import Gate
from rl_engine.models.vidu_s3 import long_stream as L
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.joint_attention import JointAttention
from rl_engine.models.vidu_s3.lora import LoRASpec, init_adapter
from rl_engine.models.vidu_s3.replay_provider import ProviderError, ReplayProvider
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import Kernels
from tests.models.vidu_s3.test_vs3_replay_provider import DENSE, fake_lora

from .conftest import fa4_available

VARIANTS = ["avatar-pro", "avatar-mini"]
EDITING = ["editing-pro", "editing-mini"]


@pytest.fixture(scope="module", autouse=True)
def _one_cpu_thread():
    """Bitwise CPU comparisons need a fixed reduction order: with several threads two identical
    runs of the golden CPU path were seen to differ on one host (H100 node, 2 x 24-core EPYC)."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


LONG = 104  # body chunks; with the head 105 chunks, 100+ evictions' worth of rolling


def _fx(variant, *, device="cpu", layers=2):
    cfg = S.tiny_config(variant, layers)
    return cfg, S.random_fixture(cfg, seed=layers, device=device)


def _replay_kernels(cfg, backend="golden"):
    return Kernels(
        joint_attention=JointAttention.for_numerics(cfg.numerics, backend=backend, self_replay=True)
    )


@pytest.fixture(scope="module", params=VARIANTS + EDITING)
def long_session(request):
    cfg, fx = _fx(request.param)
    if not cfg.is_avatar:
        editing = S.random_editing_inputs(cfg, chunks=LONG + 1, seed=21, grid=(2, 2))
        return cfg, fx, editing, S.rollout(fx, editing, keep=True)
    inputs = S.random_inputs(
        cfg,
        chunks=LONG,
        seed=21,
        grid=(2, 2),
        prompt_changes=(30, 71),
        reference_changes=(50, 90),
    )
    ro = S.rollout(fx, inputs, keep=True)
    return cfg, fx, inputs, ro


# ----------------------------------------------------------------------------- long-stream gate


def test_long_stream_window_sweep_is_bitwise_equal(long_session):
    cfg, fx, inputs, ro = long_session
    assert inputs.num_chunks == LONG + 1
    assert ro.evicted == L.expected_evicted(cfg, inputs.num_chunks)
    first = 1 if cfg.is_avatar else 0  # Editing has no clean head: frame 0 is replayed too
    windows = L.tile_windows(inputs.num_chunks, 13, first=first)
    assert windows[0][0] == first and windows[-1][1] == LONG
    result = L.sweep(fx, inputs, ro, windows, lambda: _replay_kernels(cfg))
    assert result.first_differing_chunk is None, result.windows
    assert all(w["pass"] for w in result.windows)
    assert [r["chunk"] for r in result.per_chunk] == list(range(first, LONG + 1))
    assert result.max_abs == 0.0 and result.max_rel_l2 == 0.0
    assert all(r["entries"] > 0 for r in result.per_chunk)


def test_long_stream_reruns_give_equal_digests(long_session):
    cfg, fx, inputs, ro = long_session
    again = S.rollout(fx, inputs, keep=False)
    assert L.ledger_digest(again.ledger) == L.ledger_digest(ro.ledger)
    windows = [(1, 13), (92, LONG)]
    a = L.sweep(fx, inputs, ro, windows, lambda: _replay_kernels(cfg))
    b = L.sweep(fx, inputs, ro, windows, lambda: _replay_kernels(cfg))
    assert a.replay_digest == b.replay_digest


def test_rolling_window_never_grows_past_the_cache(long_session):
    cfg, fx, inputs, ro = long_session
    n = cfg.numerics
    kept = {r.chunk for r in ro.trace} - set(ro.evicted)
    assert len(kept) == (1 + (n.sink_frames - 1) // n.chunk_frames) + (
        (n.cache_frames - n.sink_frames) // n.chunk_frames
    )
    assert max(kept) == LONG and 0 in kept


@pytest.mark.parametrize("arm", ["reordered-accumulation", "smaller-window"])
@pytest.mark.parametrize("variant", VARIANTS + EDITING)
def test_non_strict_arms_show_the_metric_is_sensitive(variant, arm):
    cfg, fx = _fx(variant)
    make = S.random_inputs if cfg.is_avatar else S.random_editing_inputs
    # A reordered FP32 sum often rounds to the same BF16 value. On a 2 x 2 grid that can hide
    # the arm completely, depending on the seed and the CPU's vector width; 6 x 6 shows it.
    grid = (6, 6) if arm == "reordered-accumulation" else (2, 2)
    inputs = make(cfg, chunks=24, seed=3, grid=grid)
    ro = S.rollout(fx, inputs, keep=True)
    windows = L.tile_windows(inputs.num_chunks, 8, first=1 if cfg.is_avatar else 0)
    if arm == "reordered-accumulation":
        res = L.sweep(
            fx, inputs, ro, windows, lambda: Kernels(attention=L.reordered_attention), grad=False
        )
        differing = sum(not r["bitwise_equal"] for r in res.per_chunk)
        assert differing > len(res.per_chunk) // 2, (differing, len(res.per_chunk))
    else:
        short = L.with_cache_frames(fx, cfg.numerics.cache_frames - cfg.numerics.chunk_frames)
        res = L.sweep(
            fx,
            inputs,
            ro,
            windows,
            lambda: _replay_kernels(cfg),
            replay_fx=short,
            grad=False,
        )
        # one chunk shorter: the cache evicts one chunk earlier, so the first
        # window replayed after the shorter cache fills drifts, none before
        assert res.first_differing_chunk == L.cache_chunks(cfg) == 7
    assert res.max_abs > 0 and res.max_rel_l2 > 0
    assert any(not w["pass"] for w in res.windows)


def test_chunk_drift_pools_entries_and_locates_first_chunk():
    cfg, fx = _fx("avatar-mini")
    inputs = S.random_inputs(cfg, chunks=6, seed=4, grid=(2, 2))
    ro = S.rollout(fx, inputs, keep=True)
    trace = list(ro.trace)
    bad = trace[2].committed_latent.clone()
    bad[0, 0] += 0.5
    trace[2] = replace(trace[2], committed_latent=bad)
    rp = S.replay(fx, inputs, trace, (4, 5), grad=False, keep=True)
    rows = L.chunk_drift(ro.ledger, rp.ledger, [4, 5], prefix_kv_below=4)
    prefix = [r for r in rows if r.get("stream") == "prefix_kv"]
    # chunk 2 is the perturbed one; later prefix chunks inherit it through attention
    assert min(r["chunk"] for r in prefix if not r["bitwise_equal"]) == 2
    assert [r["chunk"] for r in rows if r.get("stream") != "prefix_kv" and not r["bitwise_equal"]]
    assert all(r["rel_l2"] > 0 for r in rows if not r["bitwise_equal"])


# ----------------------------------------------------------------------------- cache rebuild


def _cond_inputs(cfg, *, chunks=12, cache_references=True):
    chunks = max(chunks, 7)  # the reference update sits at chunk 7
    inputs = S.random_inputs(
        cfg, chunks=chunks, seed=8, grid=(2, 2), prompt_changes=(4,), reference_changes=(7,)
    )
    return replace(inputs, cache_references=cache_references)


def test_pro_caption_and_reference_kv_rebuild_exactly_at_updates():
    cfg, fx = _fx("avatar-pro")
    inputs = _cond_inputs(cfg)
    with L.probe_conditions() as events:
        S.rollout(fx, inputs)
    assert L.rebuild_chunks(events, "caption") == [0, 4]
    assert L.rebuild_chunks(events, "reference") == [0, 7]
    # a rebuild happens on the first evaluation of the chunk only; the rest reuse it
    for chunk in (0, 4):
        assert L.first_eval_only(events, "caption", chunk)
    for chunk in (0, 7):
        assert L.first_eval_only(events, "reference", chunk)


def test_pro_reference_cache_off_rebuilds_every_evaluation():
    cfg, fx = _fx("avatar-pro")
    inputs = _cond_inputs(cfg, chunks=5, cache_references=False)
    with L.probe_conditions() as events:
        S.rollout(fx, inputs)
    refs = [e for e in events if e.kind == "reference"]
    assert refs and not any(e.hit for e in refs)
    assert L.rebuild_chunks(events, "caption") == [0, 4]


def test_reference_removal_drops_the_cache():
    cfg, fx = _fx("avatar-pro")
    inputs = _cond_inputs(cfg, chunks=6)
    refs = list(inputs.references)
    refs[3:] = [None] * len(refs[3:])
    gone = replace(inputs, references=tuple(refs))
    with L.probe_conditions() as events:
        S.rollout(fx, gone)
    assert all(e.none for e in events if e.kind == "reference" and e.chunk >= 3)
    again = list(gone.references)
    again[5] = inputs.references[0]  # the old references object returns: must rebuild
    with L.probe_conditions() as events:
        S.rollout(fx, replace(gone, references=tuple(again)))
    assert 5 in L.rebuild_chunks(events, "reference")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("update", ["prompt", "reference"])
def test_post_update_chunks_equal_a_fresh_stream_at_the_same_position(variant, update):
    cfg, fx = _fx(variant)
    kw = {"prompt_changes": (5,)} if update == "prompt" else {"reference_changes": (5,)}
    inputs = S.random_inputs(cfg, chunks=11, seed=9, grid=(2, 2), **kw)
    ro = S.rollout(fx, inputs, keep=True)
    # a fresh session (empty condition caches) starting at the update chunk, with the
    # history KV recomputed from the committed latents, must give the same bytes
    for window in [(5, 5), (5, 8), (5, 11)]:
        rp = S.replay(fx, inputs, ro.trace, window, kernels=_replay_kernels(cfg), keep=True)
        report = S.parity_report(ro.ledger, rp.ledger, window)
        assert report["pass"], report
    # the update is not ignored: without it the stream is identical before chunk 5
    # and differs from chunk 5 on
    if update == "prompt":
        flat = replace(
            inputs, prompts=tuple(p if i != 5 else None for i, p in enumerate(inputs.prompts))
        )
    else:
        refs = list(inputs.references)
        refs[5:] = [refs[4]] * len(refs[5:])
        flat = replace(inputs, references=tuple(refs))
    no_update = S.rollout(fx, flat, keep=True)
    rows = L.chunk_drift(ro.ledger, no_update.ledger, range(1, 12))
    first = next(r["chunk"] for r in rows if not r["bitwise_equal"])
    assert first == 5
    assert all(r["rel_l2"] > 0 for r in rows if r["chunk"] >= 5 and r["chunk"] <= 6)


def test_caption_cache_is_keyed_by_the_chunk_that_set_the_prompt():
    """Actual behavior: the key is the chunk index of the prompt, not its content."""
    cfg, fx = _fx("avatar-pro")
    inputs = S.random_inputs(cfg, chunks=6, seed=2, grid=(2, 2), prompt_changes=(3,))
    assert (
        inputs.prompt_at(2)[0] == 0 and inputs.prompt_at(3)[0] == 3 and inputs.prompt_at(5)[0] == 3
    )
    # an identical caption given again at chunk 3 still rebuilds (new key) and gives equal bytes
    same = list(inputs.prompts)
    same[3] = inputs.prompts[0]
    again = replace(inputs, prompts=tuple(same))
    with L.probe_conditions() as events:
        a = S.rollout(fx, again, keep=True)
    assert L.rebuild_chunks(events, "caption") == [0, 3]
    b = S.rollout(fx, replace(inputs, prompts=(inputs.prompts[0],) + (None,) * 6), keep=True)
    assert L.chunk_drift(b.ledger, a.ledger, range(1, 7))[-1]["bitwise_equal"]


def test_reference_cache_is_keyed_by_object_identity_in_place_edits_are_stale():
    """Actual behavior (a limitation, not a goal): the reference KV cache keys on ``is``.

    A new ``References`` object always rebuilds (even with equal content), but an
    in-place edit of the latents of the *same* object between chunks is not seen
    and the cached KV is reused. Callers must pass a new object on every update.
    """
    cfg, fx = _fx("avatar-pro")
    base = S.random_inputs(cfg, chunks=5, seed=6, grid=(2, 2))
    ref = base.references[0]
    edited = S.References([x.clone() for x in ref.latents], ref.grids)
    edited.latents[0][0, 0] += 1.0
    swapped = list(base.references)
    swapped[3:] = [edited] * len(swapped[3:])
    new_object = S.rollout(fx, replace(base, references=tuple(swapped)), keep=True)

    # the same object edited in place is an identity hit: the lookup cannot see the edit
    cache = S.ConditionCache()
    cache.store_references(ref, [(torch.zeros(1), torch.zeros(1))])
    assert cache.reference_kv(ref, True) is not None
    ref.latents[0][0, 0] += 1.0
    stale = cache.reference_kv(ref, True)
    ref.latents[0][0, 0] -= 1.0
    assert stale is not None  # identity hit despite the changed content
    assert cache.reference_kv(S.References(list(ref.latents), ref.grids), True) is None
    no_update = S.rollout(fx, base, keep=True)
    rows = L.chunk_drift(no_update.ledger, new_object.ledger, range(1, 6))
    assert next(r["chunk"] for r in rows if not r["bitwise_equal"]) == 3


# ----------------------------------------------------------------------------- ledgers


def test_drift_ledger_measures_what_a_kept_ledger_measures():
    cfg, fx = _fx("editing-mini")
    inputs = S.random_editing_inputs(cfg, chunks=9, seed=4, grid=(2, 2))
    host = L.HostLedger()
    S.rollout(fx, inputs, ledger=host)
    kept = S.rollout(fx, inputs, keep=True)
    assert L.ledger_digest(host) == L.ledger_digest(kept.ledger)
    kernels = Kernels(attention=lambda q, k, v: ops.attention(q, k, v) * (1 + 2**-4))
    lean = L.DriftLedger(host)
    S.replay(fx, inputs, kept.trace, (3, 8), kernels=kernels, grad=False, ledger=lean)
    full = S.replay(fx, inputs, kept.trace, (3, 8), kernels=kernels, grad=False, keep=True)
    rows = L.chunk_drift(host, lean, range(3, 9), prefix_kv_below=3)
    assert rows == L.chunk_drift(kept.ledger, full.ledger, range(3, 9), prefix_kv_below=3)
    assert any(r["max_abs"] > 0 for r in rows) and not lean._tensors
    assert all(r["latent_rel_l2"] > 0 for r in rows if r.get("stream") != "prefix_kv")
    layers = L.layer_drift(lean, 3)
    assert len(layers) == cfg.num_layers and min(layers) > 0
    # chunk -1 is the prefilled condition KV; it is part of the compared prefix
    assert [r["chunk"] for r in rows if r.get("stream") == "prefix_kv"] == [-1, 0, 1, 2]


def test_a_missing_or_reshaped_entry_is_an_infinite_drift():
    ref = L.HostLedger()
    ref.record(torch.ones(2), chunk=0, name="a")
    ref.record(torch.ones(2), chunk=1, name="a")
    got = L.DriftLedger(ref)
    got.record(torch.ones(3), chunk=0, name="a")
    rows = L.chunk_drift(ref, got, [0, 1])
    assert [r["entries_differing"] for r in rows] == [1, 1]
    assert all(r["max_abs"] == float("inf") for r in rows)


@pytest.mark.parametrize(
    "other",
    [torch.zeros(6), torch.zeros(2, 3, dtype=torch.int32)],
    ids=["shape", "dtype"],
)
def test_equal_bytes_in_another_layout_are_an_infinite_drift(other):
    ref = L.HostLedger()
    ref.record(torch.zeros(2, 3), chunk=0, stream="video", name="hidden")
    got, kept = L.DriftLedger(ref), L.HostLedger("replay")
    for ledger in (got, kept):
        ledger.record(other, chunk=0, stream="video", name="hidden")
    assert ref.entries[0].digest == got.entries[0].digest
    row = L.chunk_drift(ref, got, [0])[0]
    assert row == L.chunk_drift(ref, kept, [0])[0]
    assert (row["entries_differing"], row["max_abs"]) == (1, float("inf"))
    assert L.layer_drift(got, 0) == [float("inf")]


# ----------------------------------------------------------------------------- Editing updates


@pytest.mark.parametrize("variant", EDITING)
def test_editing_conditions_are_computed_once_and_never_read_again(variant):
    """An Editing session holds its conditions for good: changing its inputs later has no effect."""
    cfg, fx = _fx(variant)
    inputs = S.random_editing_inputs(cfg, chunks=12, seed=5, grid=(2, 2))
    plain = S.rollout(fx, inputs)
    live = replace(inputs)

    def edit(chunk):
        if chunk == 6:
            live.caption = inputs.caption + 1
            live.references = S.References(
                [x + 1 for x in inputs.references.latents], inputs.references.grids
            )

    with L.probe_conditions() as events:
        edited = S.rollout(fx, live, before_chunk=edit)
    assert L.computed_chunks(events, "conditions") == [-1]
    assert L.computed_chunks(events, "source") == (list(range(12)) if cfg.is_pro else [])
    assert L.ledger_digest(edited.ledger) == L.ledger_digest(plain.ledger)


def test_switch_session_restarts_with_the_remaining_source_frames():
    cfg, _ = _fx("editing-mini")
    inputs = S.random_editing_inputs(cfg, chunks=6, seed=5, grid=(2, 2))
    new = L.switch_session(inputs, 4, caption=inputs.caption + 1)
    assert new.num_chunks == 2 and new.source[0] is inputs.source[4]
    assert new.references is inputs.references and new.seed == inputs.seed
    with pytest.raises(ValueError, match="source frames"):
        L.switch_session(inputs, 6)


def test_without_update_removes_exactly_one_update():
    cfg, _ = _fx("avatar-mini")
    inputs = S.random_inputs(cfg, chunks=8, prompt_changes=(3,), reference_changes=(4, 6))
    flat = L.without_update(inputs, "reference", 4)
    assert flat.references[4] is flat.references[5] is inputs.references[3]
    assert flat.references[6] is inputs.references[6]
    assert L.without_update(inputs, "prompt", 3).prompt_at(5)[0] == 0
    for kind, chunk in (("prompt", 4), ("reference", 5), ("source", 3)):
        with pytest.raises(ValueError):
            L.without_update(inputs, kind, chunk)


# ----------------------------------------------------------------------------- adapter versions


def _provider(variant, chunks=9):
    cfg, fx = _fx(variant)
    make = S.random_inputs if cfg.is_avatar else S.random_editing_inputs
    ad = init_adapter(cfg, range(2), LoRASpec(4, 8.0, kinds=DENSE), seed=3, b_zero=False)
    inputs = make(cfg, chunks=chunks, seed=2, grid=(2, 2))
    return ReplayProvider(fx, inputs, component=variant, adapter=ad, linear_fn=fake_lora)


@pytest.mark.parametrize("variant", ["avatar-mini", "editing-pro"])
def test_an_adapter_update_inside_a_stream_is_refused(variant):
    p = _provider(variant)

    def update(chunk):
        if chunk == 4:
            with torch.no_grad():
                p.adapter.parameters()[1].mul_(1.5)
            p.adapter.version += 1

    linear = torch.nn.functional.linear
    with pytest.raises(ProviderError, match="from 0 to 1 before chunk 4"):
        p.rollout(before_chunk=update)
    assert p.trace_version is None and torch.nn.functional.linear is linear
    # let through, the trace has no version, so no replay of it counts as on-policy
    ro = p.rollout(before_chunk=lambda c: update(c), allow_mixed=True, keep=True)
    assert sorted(set(p.chunk_versions)) == [1, 2] and p.trace_version is None
    out = p.forward(ro.trace, (6, 8), grad=False)
    assert not out.on_policy
    assert not S.parity_report(ro.ledger, out.ledger, (6, 8))["pass"]
    assert p.rollout().trace and p.trace_version == 2  # a new stream under one version is fine


def test_an_update_during_the_last_chunk_is_refused():
    p = _provider("avatar-mini", chunks=2)
    seen = []

    def version():
        seen.append(1)
        return 0 if len(seen) < 5 else 1  # start, chunks 0..2, then the check after the stream

    p._version_source = version
    with pytest.raises(ProviderError, match="during the last chunk"):
        p.rollout()


# ----------------------------------------------------------------------------- the gate


@pytest.mark.parametrize("variant", G.VARIANTS)
def test_every_gate_check_passes_on_a_tiny_fixture(variant):
    _, fx = _fx(variant)
    # 6 x 6: a smaller grid can hide the reversed-order control (see the arm test above)
    s = G.make_session(fx, chunks=22, window=8, grid=(6, 6), seed=1, device="cpu", arm="golden")
    g = Gate("t")
    # a large step: the tiny fixture must show the update in every chunk
    G.run(g, s, G.PARTS, rank=4, lr=2e-2, grad_chunks=2, switch_frames=9, linear_fn=fake_lora)
    assert all(c["pass"] for c in g.checks), [c for c in g.checks if not c["pass"]]
    names = {c["name"].split(".golden.")[1] for c in g.checks}
    assert {
        "replay_equals_rollout_on_every_chunk",
        "control_differs.reversed_kv_order",
        "lora.replay_equals_rollout_after_sync",
        "lora.mid_stream_sync_is_refused",
        "lora.mixed_stream_is_detected",
        "lora.rebuilt_stream_continues_bitwise",
    } <= names
    assert {"rollout", "sweep", "lora.v1", "lora.v1.sweep", "lora.continued"} <= set(s.digests)


def test_compare_needs_equal_digests_of_the_same_streams():
    a = {"variants": ["avatar-mini"], "chunks": 104, "stream_digests": {"x": "1", "y": "2"}}
    assert G.compare(a, a)["pass"]
    assert G.compare(a, {**a, "stream_digests": {"x": "1", "y": "3"}})["differing"] == ["y"]
    assert not G.compare(a, {**a, "stream_digests": {"x": "1"}})["pass"]
    assert not G.compare({**a, "stream_digests": {}}, {**a, "stream_digests": {}})["pass"]


# ----------------------------------------------------------------------------- CUDA


@pytest.mark.skipif(not fa4_available(), reason="needs CUDA and the FA4 CuTe core")
@pytest.mark.parametrize("variant", VARIANTS + EDITING)
def test_strict_long_stream_matches_on_cuda(variant):
    cfg, fx = _fx(variant, device="cuda")
    updates = {"prompt_changes": (9,), "reference_changes": (15,)} if cfg.is_avatar else {}
    make = S.random_inputs if cfg.is_avatar else S.random_editing_inputs
    inputs = make(cfg, chunks=24, seed=5, grid=(2, 2), device="cuda", **updates)
    strict = Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="fa4"))
    with S.deterministic_algorithms():
        ro = S.rollout(fx, inputs, kernels=strict, keep=True)
        res = L.sweep(
            fx,
            inputs,
            ro,
            L.tile_windows(inputs.num_chunks, 8, first=1 if cfg.is_avatar else 0),
            lambda: _replay_kernels(cfg, "fa4"),
        )
    assert res.first_differing_chunk is None, res.windows
    assert res.max_abs == 0.0


def test_reports_of_different_lengths_do_not_compare_as_equal():
    a = {"variants": ["avatar-mini"], "chunks": 104, "stream_digests": {"avatar-mini.v": "d"}}
    assert G.compare(a, dict(a))["pass"]
    short = G.compare(a, a | {"chunks": 26})
    assert not short["same_source"] and not short["pass"]


def test_an_unknown_arm_is_an_error(monkeypatch, tmp_path, capsys):
    argv = ["gate", "--out", str(tmp_path / "r.json"), "--arms", "strict,goldn"]
    monkeypatch.setattr(G.sys, "argv", argv)
    with pytest.raises(SystemExit):
        G.main()
    assert "arms are strict and golden" in capsys.readouterr().err
