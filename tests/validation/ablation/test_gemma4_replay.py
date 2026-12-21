# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json

import pytest
import torch

from rl_engine.validation.ablation._gemma4_replay import FLOATS, plan


def _inputs():
    def row(**context):
        return dict(
            replay_id="same-state",
            sample_id=0,
            position=3,
            layer_index=1,
            out=torch.tensor([[0.0, 1.0]]),
            **context,
        )

    return {
        "C0": {
            "baseline": row(ownership_id="h", partition_id="a"),
            "repartitioned": row(ownership_id="h", partition_id="b"),
        },
        "C1": {"alone": row(batch_size=1), "batch": row(batch_size=2)},
        "C2": {"prefill": row(query_count=4), "decode": row(query_count=1)},
    }


def _saved(pairs, checks=None):
    report, local = plan(
        (), set(), lambda c: {"out": ((1, 2), FLOATS)}, None, pairs, checks, layered=True
    )
    assert not local and not report["arms"]
    assert report["repeat_control"] is report["runtime_outputs"] is None
    return report["control_pairs"]


def test_saved_controls_validate_context_and_keep_signed_zero():
    pairs = _inputs()
    assert all(r["bitwise_equal"] for r in _saved(pairs).values())
    pairs["C2"]["decode"]["out"][0, 0] = -0.0
    selected = _saved(pairs, ["C2"])
    assert list(selected) == ["C2"]
    result = selected["C2"]
    assert not result["bitwise_equal"] and result["first_drift"] == "out"
    assert result["first_mismatch_index"] == {"out": [0, 0]}
    assert result["signed_zero_only"] == {"out": True}
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize(
    "row,key,value",
    [
        ("C0", "ownership_id", "other"),
        ("C0", "partition_id", " a "),
        ("C1", "batch_size", 1),
        ("C1", "batch_size", True),
        ("C2", "query_count", 2),
        ("C2", "query_count", 5),
        ("C2", "position", 4),
        ("C2", "position", 3.0),
        ("C2", "sample_id", False),
        ("C2", "replay_id", ""),
        ("C2", "layer_index", 4),
        ("C2", "out", torch.zeros(2)),
        ("C2", "out", torch.zeros(1, 2, dtype=torch.float16)),
        ("C2", "out", torch.tensor([[1.0, torch.nan]])),
        ("C2", "out", torch.empty(1, 2, device="meta")),
    ],
)
def test_incomparable_snapshot(row, key, value):
    pairs = _inputs()
    next(reversed(pairs[row].values()))[key] = value
    with pytest.raises(ValueError, match=key):
        _saved(pairs)


def test_saved_rows_with_different_offsets_require_disjoint_storage():
    pairs = _inputs()
    pair = pairs["C2"]
    buffer = torch.zeros(1, 4)
    pair["prefill"]["out"] = buffer[:, :2]
    pair["decode"]["out"] = buffer[:, 1:3]
    with pytest.raises(ValueError, match="independent snapshots"):
        _saved(pairs)

    pair["decode"]["out"] = buffer[:, 2:]
    assert _saved(pairs)["C2"]["bitwise_equal"]


def test_missing_fields_and_same_storage_cannot_pass():
    for value in (None, {}, {"C3": {}}, {"C1": {"alone": {}}}):
        with pytest.raises(ValueError):
            _saved(value)
    pairs = _inputs()
    pair = pairs["C1"]
    pair["batch"]["out"] = pair["alone"]["out"].detach()
    with pytest.raises(ValueError, match="independent"):
        _saved(pairs)
    for v in pair.values():
        del v["out"]
        v["typo"] = torch.ones(1)
    with pytest.raises(ValueError, match="subset"):
        _saved(pairs)
    del pair["batch"]["typo"]
    with pytest.raises(ValueError, match="identical"):
        _saved(pairs)


@pytest.mark.parametrize(
    "checks", [[], "C1", ["C2", "C2"], ["C3"], ["runtime_outputs"], ["repeat_control"]]
)
def test_invalid_selection(checks):
    with pytest.raises(ValueError):
        _saved(_inputs(), checks)
