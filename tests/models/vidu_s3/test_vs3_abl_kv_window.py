# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 49 ablation: KV window / re-rope choices (CPU, 2-layer tiny fixtures)."""

from __future__ import annotations

import pytest

from benchmarks.vidu_s3 import _ablation as A
from benchmarks.vidu_s3 import _ablation_stream as AS
from benchmarks.vidu_s3 import abl_kv_window as W
from rl_engine.models.vidu_s3 import streaming as S


def _run(variant="avatar-pro", *, sink=4, cache=10, chunks=5, **kw):
    cfg = AS.make_cfg(variant, 2, sink=sink, cache=cache)
    fx = S.random_fixture(cfg, seed=2)
    si = AS.make_inputs(cfg, body_frames=3 * chunks, chunk=3, seed=1)
    return AS.stream(fx, si, **kw)


def test_geometry_and_validation():
    assert AS.geometry_for_chunk(3) == (4, 19)
    with pytest.raises(ValueError):
        AS.make_cfg("avatar-pro", 2, sink=4, cache=11)  # window is not whole chunks
    with pytest.raises(ValueError):
        AS.make_cfg("avatar-pro", 2, timesteps=(0.0, 0.5))  # must end at 1


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
@pytest.mark.parametrize("mode", ["cached_roped", "absolute"])
def test_kv_modes_agree_with_released_until_the_first_eviction(variant, mode):
    ref, got = _run(variant), _run(variant, kv_mode=mode)
    # cache 10 = head + 3 chunks; chunk 4's commit evicts chunk 2, chunk 5 is the first to see it
    assert ref.evicted == [2, 3]
    cmp = AS.compare_chunks(ref, got)
    assert cmp["first_drift_chunk"] == 5
    assert all(r["latent_rel_l2"] == 0 for r in cmp["per_chunk"] if r["chunk"] < 5)
    assert cmp["final_latent_rel_l2"] > 0


def test_released_rule_is_deterministic_and_noise_is_shared():
    a, b = _run(), _run()
    assert AS.compare_chunks(a, b)["first_drift_chunk"] is None
    assert a.ledger.noise == b.ledger.noise


def test_sink_clean_off_changes_the_committed_sink_kv():
    cmp = AS.compare_chunks(_run(), _run(sink_clean=False))
    assert cmp["first_drift_chunk"] is not None


def test_bigger_cache_drifts_only_after_the_small_one_evicts():
    ref = _run(cache=10)
    big = _run(cache=19)
    cmp = AS.compare_chunks(ref, big)
    assert big.evicted == [] and ref.evicted
    # chunk 5 is the first to see a different history (chunk 2 evicted from the small cache)
    assert cmp["first_drift_chunk"] == 5


def test_editing_probe_first_drift_is_the_first_eviction():
    res = W.editing_probe(quick=True)
    assert res["sink_window_grid"]["sink=1,cache=7"]["final_rel_l2"] == 0
    # cache 13 holds frame 1 at frame 8 where the released cache (7) has dropped it
    assert res["sink_window_grid"]["sink=1,cache=13"]["first_drift_frame"] == 8
    stale = res["kv_mode"]["sink=1,cache=7,cached_roped"]["vs_same_geometry_released_rule"]
    assert stale["first_drift_frame"] == 8 and stale["final_rel_l2"] > 0
    gap = res["kv_mode"]["sink=1,cache=7,absolute"]["vs_same_geometry_released_rule"]
    assert gap["first_drift_frame"] == 8 and gap["final_rel_l2"] > 0


def test_editing_probe_is_reproducible():
    assert A.results_digest(W.editing_probe(True)) == A.results_digest(W.editing_probe(True))
