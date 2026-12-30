# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 18. Comparison checks run even before the task 07 dependency lands."""

import hashlib
import json
import os
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

from rl_engine.validation.ablation.dsv41_1214_ablation_prefix_cache_toolcall import (
    CUTS,
    Chunk,
    Request,
    cache_rows,
    check_restore,
    compare,
    prefix_bytes,
    verify_result,
)


def chunk(start, end):
    n = end - start
    return Chunk(
        Request("a", tuple(range(7)), 1125),
        start,
        torch.zeros(n, 2, dtype=torch.bfloat16),
        tuple(torch.zeros(n, 4, 2, dtype=torch.bfloat16) for _ in range(3)),
        torch.zeros(n, dtype=torch.float32),
    )


def test_first_change_is_layer_then_absolute_position():
    cold = chunk(0, 6)
    a, b = chunk(2, 5), chunk(5, 6)
    clean = compare(cold, [a, b], 2)
    verify_result(dict(clean, control="none"))
    assert clean["first_stream"] is clean["first_hidden"] is clean["logp"]["first"] is None
    with pytest.raises(ValueError, match="undetected"):
        verify_result(dict(clean, control="drop_pair"))

    a.streams[2][0, 0, :] = 1
    b.streams[1][0, 3, 0] = -0.0
    a.hidden[2, 0] = 1
    a.logp[1] = -0.0
    b.logp[0] = -2
    row = compare(cold, [a, b], 2)
    assert row["first_stream"] == {"layer": 1, "position": 5}
    assert row["stream_diff_cells"] == [0, 1, 2]
    assert row["first_hidden"] == 4
    assert row["chunk_ends"] == [5, 6]
    assert row["logp"] == {"n": 4, "mismatch": 2, "first": 3, "mean_abs": 0.5, "max_abs": 2}
    with pytest.raises(ValueError, match="diverged"):
        verify_result(dict(row, control="none"))


@pytest.mark.parametrize("change", [{"branch": "b"}, {"ids": (*range(6), 42)}, {"seed": 1126}])
def test_reject_different_trajectory_target_or_weights(change):
    part = chunk(2, 6)
    part.request = replace(part.request, **change)
    with pytest.raises(ValueError, match="mismatch"):
        compare(chunk(0, 6), [part], 2)


@pytest.mark.parametrize(
    "spans", [[], [(2, 5)], [(2, 3), (4, 6)], [(2, 4), (3, 6)], [(4, 6), (2, 4)]]
)
def test_reject_missing_overlapping_or_reordered_chunks(spans):
    with pytest.raises(ValueError):
        compare(chunk(0, 6), [chunk(*span) for span in spans], 2)


def test_reject_invalid_observations():
    with pytest.raises(ValueError, match="valid 1214"):
        Request("a", (1, 129280), 0)
    cold, part = chunk(0, 6), chunk(2, 6)
    with pytest.raises(ValueError, match="nonempty suffix"):
        compare(cold, [part], 6)
    with pytest.raises(ValueError, match="float32"):
        compare(cold, [replace(part, logp=part.logp.half())], 2)
    with pytest.raises(ValueError, match="incomplete"):
        compare(cold, [replace(part, streams=part.streams[:-1])], 2)
    for t in (part.hidden, part.streams[2], part.logp):
        t[0] = float("inf")
        with pytest.raises(ValueError, match="nonfinite"):
            compare(cold, [part], 2)
        t.zero_()


@pytest.mark.parametrize("block,data,width", [(32, 576, 584), (64, 128, 132)])
def test_shuffled_pages_with_split_scales_and_padding(block, data, width):
    raw = torch.zeros(3, block * width + 256, dtype=torch.uint8)
    cache = raw[:, : block * width].view(3, block, width)
    table = torch.tensor([[2, 1, -1]])
    raw[2, : block * data] = 11
    raw[1, :data] = 17
    raw[1, block * data : block * data + width - data] = 19
    raw[1, block * width :] = 23
    rows = cache_rows(cache, table, 0, block + 1)
    assert rows.shape == (block + 1, width)
    assert (rows[:-1, :data] == 11).all() and not rows[:-1, data:].any()
    assert (rows[-1, :data] == 17).all() and (rows[-1, data:] == 19).all()
    with pytest.raises(ValueError, match="invalid physical"):
        cache_rows(cache, table, 0, 2 * block + 1)


@pytest.fixture
def row07():
    if find_spec("tests.models.deepseek_v41.test_dsv41_prefix_cache") is None:
        pytest.skip("requires row 07 prefix cache and fixture (#1134)")
    from tests.models.deepseek_v41 import test_dsv41_prefix_cache

    return test_dsv41_prefix_cache


@pytest.mark.parametrize("prefix", [127, 128])
def test_restore_checks_source_shared_pages_private_tails_and_pair(row07, prefix):
    from rl_engine.models.deepseek_v41 import Dsv41Config, toy_config

    cfg = Dsv41Config.from_dict({**toy_config(), "moe_intermediate_size": 256})
    layers = row07._make_cpu_engine_layers(cfg, reqs=3, max_len=256, seed=prefix)
    store = row07.PrefixCacheStore(cfg)
    snap = store.capture(tuple(range(prefix)), layers, req_row=0)
    saved = prefix_bytes(cfg, layers, 0, prefix)
    for row in (1, 2):
        store.restore(snap, layers, target_row=row)
    check_restore(cfg, layers, snap, 0, [1, 2], saved)
    with pytest.raises(ValueError, match="duplicate"):
        check_restore(cfg, layers, snap, 0, [1, 1], saved)

    if prefix % 2:
        layer = layers[1]
        ring = layer.ring[layer.ring_blocks[2], (prefix - 1) % layer.ring.shape[1]]
        ring[-1] = float("nan")
        with pytest.raises(ValueError, match="nonfinite"):
            check_restore(cfg, layers, snap, 0, [1, 2], saved)
        store.restore(snap, layers, target_row=2)
        layer.idx_k_table[2, 1] = layer.idx_k_table[1, 1]
        with pytest.raises(ValueError, match="aliased partial"):
            check_restore(cfg, layers, snap, 0, [1, 2], saved)
    else:
        layer = layers[0]
        page = layer.swa_table[0, 0]
        layer.swa[page].view(-1)[32 * 576] ^= 1
        with pytest.raises(ValueError, match="prefix bytes changed"):
            check_restore(cfg, layers, snap, 0, [1, 2], saved, after=True)


@pytest.fixture
def meta(row07):
    root = os.environ.get("DSV41_1214_META")
    if not root:
        pytest.skip("set DSV41_1214_META to the pinned 1214 metadata directory")
    return Path(root)


def test_real_parallel_results_and_rejected_even_pair(meta):
    from benchmarks.dsv41_1214_ablation_prefix_cache_toolcall import common, replay, trajectories

    requests, turn, ends = trajectories(meta, 1125)
    a, b = requests
    assert [len(a.ids), len(b.ids)] == [246, 251]
    assert (turn, common(a.ids, b.ids), ends) == (110, 115, [211, 214])
    assert a.ids[-1] == b.ids[-1] == a.ids[turn - 1]
    # Pin both complete trajectories, including marker spellings and call order.
    digest = hashlib.sha256(json.dumps([a.ids, b.ids]).encode()).hexdigest()
    assert digest == "01721e2e923e1ce874441517b783382c6dc93316e5a4568dd6ad5e7e054fc418"
    with pytest.raises(ValueError, match="even cut"):
        replay(None, [chunk(0, 6)], 2, scenario="fault", control="drop_pair")


def test_sm90_toolcall_replay(meta):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90 CUDA")
    from benchmarks.dsv41_1214_ablation_prefix_cache_toolcall import run

    report = run(meta)
    rows = report["rows"]
    assert len(rows) == len(CUTS) + 10
    assert report["strict_predictions"] == 3244 and report["strict_mismatches"] == 0
    assert [r["prefix"] for r in rows if r["scenario"] == "boundary"] == list(CUTS)
    assert [r["prefix"] for r in rows if r["scenario"] == "recapture"] == [191]
    for scenario, starts in (("parallel", [115, 115]), ("mixed", [127, 0])):
        a, b = [r for r in rows if r["scenario"] == scenario]
        assert [a["prefix"], b["prefix"]] == starts
        assert a["batch_order"] == [["0", "1"], ["1", "0"], ["0", "1"]]
        assert a["chunk_ends"] == [211, 244, 245] and b["chunk_ends"] == [214, 249, 250]
    controls = [r for r in rows if r["scenario"] == "fault"]
    assert [(r["control"], r["prefix"]) for r in controls] == [
        ("drop_pair", 127),
        ("drop_history", 127),
        ("drop_history", 128),
    ]
    for row in controls:
        p = row["prefix"]
        assert row["first_window"] == (p if row["control"] == "drop_history" else None)
        assert row["first_stream"] == {"layer": 1, "position": p}
        assert row["first_hidden"] == row["logp"]["first"] == p
        assert row["logp"]["mismatch"] > 0
