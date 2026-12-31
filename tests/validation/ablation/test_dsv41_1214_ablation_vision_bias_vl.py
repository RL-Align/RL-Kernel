# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 19 comparisons also run without the pending CUDA vision dependency."""

import os
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.validation.ablation.dsv41_1214_ablation_vision_bias_vl import (
    IMAGE_ID,
    STAGES,
    Route,
    Scores,
    Trace,
    check_layout,
    compare,
    compare_image,
    compare_routes,
    compare_scores,
    verify,
    verify_subset,
)


def test_slot_layout_checks_order_grid_and_raw_mask():
    dev = torch.device("cpu")
    types = torch.tensor([0, 1, 1, 2, 3])
    im = SimpleNamespace(
        n_vit_h=1,
        n_vit_w=4,
        sample_index=0,
        start=1,
        types=types,
        patches=torch.zeros(4, 3, 14, 14, dtype=torch.bfloat16),
    )
    ids = [4] + [IMAGE_ID] * 5
    slots = [-1] + types.tolist()
    check_layout(ids, slots, [im], 1, dev)
    for bad in (
        {"start": 2},
        {"start": -1},
        {"types": types.flip(0)},
        {"n_vit_h": 4},
        {"patches": im.patches.float()},
        {"sample_index": 1},
    ):
        with pytest.raises(ValueError):
            check_layout(ids, slots, [SimpleNamespace(**(vars(im) | bad))], 1, dev)
    with pytest.raises(ValueError, match="mask"):
        check_layout([4] * 6, slots, [im], 1, dev)
    with pytest.raises(ValueError, match="count"):
        check_layout(ids, slots, [im], 2, dev)
    with pytest.raises(ValueError, match="span"):
        check_layout(ids, slots, [im, im], 2, dev)


def test_reject_wrong_release_and_incomplete_or_cast_gate():
    identity = {
        "hf_revision": "expected",
        "verified_files": {"model.safetensors.index.json": {"sha256": "index"}},
    }
    manifest = {"revision": "old", "source_index_sha256": "index"}
    data = {
        "layers.0.ffn.gate.weight": torch.empty((384, 5120), dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias": torch.zeros(384),
    }
    with pytest.raises(ValueError, match="revision"):
        verify_subset(data, 1, manifest, identity)
    manifest["revision"] = "expected"
    with pytest.raises(ValueError, match="missing .*bias_vl"):
        verify_subset(data, 1, manifest, identity)
    data["layers.0.ffn.gate.bias_vl"] = torch.zeros(384, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="invalid .*bias_vl"):
        verify_subset(data, 1, manifest, identity)


def test_stage_cells_include_signed_zero_and_merge():
    ref = {name: torch.zeros(1, 1024, dtype=torch.bfloat16) for name in STAGES}
    ref["aligner"] = torch.zeros(1, 5120, dtype=torch.bfloat16)
    ref["merged"] = torch.zeros(4, 5120, dtype=torch.bfloat16)
    other = {k: x.clone() for k, x in ref.items()}
    other["block_30"][0, 1] = -0.0
    other["merged"][1, :2] = 1
    result = compare_image(ref, other, 1, 1)
    assert len(result) == 36
    assert result["block_30"] == {"cells": 1024, "differing_cells": 1}
    assert result["merged"]["differing_cells"] == 2
    del other["block_01"]
    with pytest.raises(ValueError, match="stage"):
        compare_image(ref, other, 1, 1)


def route(n=4):
    return Route(
        torch.zeros(n, 384), torch.arange(6, dtype=torch.int32).repeat(n, 1), torch.ones(n, 6)
    )


def test_order_set_and_weight_only_are_disjoint():
    a, b = route(), route()
    b.ids[0, :2] = torch.tensor([1, 0])
    b.ids[1, 0] = 6
    b.weights[2, 0] = 0
    b.weights[3, 1] = 0
    mask = torch.tensor([True, True, True, False])
    stats = compare_routes(a, b, mask)
    r = stats["image"]
    assert r["rows"] == 3 and r["changed_slots"] == 3 and r["ordered_rows"] == 2
    assert r["membership_rows"] == r["order_only_rows"] == r["weight_only_rows"] == 1
    assert stats["text"]["weight_rows"] == 1 and stats["text"]["first_position"] == 3
    b.ids[1, 0] = 1
    with pytest.raises(ValueError, match="duplicate"):
        compare_routes(a, b, mask)


def scores():
    return Scores(
        torch.tensor([2, 3, IMAGE_ID, 4, 5]),
        torch.tensor([0, 3]),
        torch.tensor([3, 5]),
        torch.zeros(2),
    )


def test_predictions_map_to_current_text_and_next_text():
    a = scores()
    b = replace(a, logp=torch.tensor([0.0, -0.0]))
    assert compare_scores(a, b) == dict(rows=2, mismatch=1, first_position=3, mean_abs=0, max_abs=0)
    for bad in (
        replace(b, positions=torch.tensor([1, 3])),
        replace(b, targets=torch.tensor([3, 4])),
        replace(b, ids=b.ids + 1),
        replace(b, logp=b.logp.half()),
        replace(b, logp=torch.empty(0)),
        replace(b, logp=torch.tensor([0.0, float("nan")])),
    ):
        with pytest.raises(ValueError):
            compare_scores(a, bad)


def trace():
    x = torch.zeros(5, 4, 5120, dtype=torch.bfloat16)
    return Trace(
        scores(),
        [route(5) for _ in range(7)],
        [x.clone() for _ in range(7)],
        x[:, 0],
        torch.zeros(5, 1, 24, dtype=torch.long),
        x,
        x.clone(),
    )


def test_distinguish_same_input_bias_from_propagation_and_logp():
    a, b = trace(), trace()
    verify(compare(a, b), "repeat")
    with pytest.raises(ValueError, match="undetected"):
        verify(compare(a, b), "text_bias", 3)
    b.routes[3].ids[2, 0] = 10
    b.streams[3][2, 0, 0] = 1
    b.streams[5][0, 0, 0] = 2
    b.routes[5].ids[4, 1] = 7
    row = compare(a, b)
    verify(row, "text_bias", 3)
    assert row["first_stream"] == {"layer": 3, "position": 2}
    assert row["logp"]["mismatch"] == 0
    with pytest.raises(ValueError, match="changed image"):
        verify(row, "restored")
    b.routes[3].weights[4, 0] = 0
    with pytest.raises(ValueError, match="changed text"):
        verify(compare(a, b), "text_bias", 3)
    b.routes.pop()
    with pytest.raises(ValueError, match="missing layer"):
        compare(a, b)


def test_gate_and_history_cannot_be_conflated():
    a, b = trace(), trace()
    b.gate_out[2, 0, 0] = b.streams[1][2, 0, 0] = 1
    verify(compare(a, b), "gate_on_images")
    b.hashes[3:] = 1
    with pytest.raises(ValueError, match="history"):
        verify(compare(a, b), "gate_on_images")
    b.gate_out.zero_()
    b.streams[1].zero_()
    b.gate_out[3, 0, 0] = b.streams[1][3, 0, 0] = 1
    verify(compare(a, b), "allow_history")
    b.hashes[4] = 0
    with pytest.raises(ValueError, match="post-image"):
        verify(compare(a, b), "allow_history")


def test_history_rejects_gate_drift_past_the_three_token_window():
    a, b = trace(), trace()
    for t in (a, b):
        t.scores = Scores(
            torch.tensor([IMAGE_ID, 2, 3, 4, 5]),
            torch.tensor([1, 2, 3]),
            torch.tensor([3, 4, 5]),
            torch.zeros(3),
        )
    b.hashes[:4] = 1
    b.gate_out[1:4, 0, 0] = b.streams[1][1:4, 0, 0] = 1
    verify(compare(a, b), "allow_history")
    b.gate_out[4, 0, 0] = 1
    with pytest.raises(ValueError, match="outside the post-image window"):
        verify(compare(a, b), "allow_history")


@pytest.mark.parametrize(
    "gates, directory",
    [(1, "DSV41_1214_VISION_DIR"), (7, "DSV41_1214_VISION_7G_DIR")],
    ids=["L0", "L0-L6"],
)
def test_sm90_component_run_and_hook_restoration(gates, directory):
    if find_spec("rl_engine.models.deepseek_v41.vision") is None:
        pytest.skip("requires #1135")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90 CUDA")
    if not os.environ.get(directory) or not os.environ.get("DSV41_1214_META"):
        pytest.skip(f"requires {directory} and DSV41_1214_META")
    from benchmarks.dsv41_1214_ablation_vision_bias_vl import run
    from rl_engine.kernels.ops.cuda import router
    from rl_engine.models.deepseek_v41 import engram, model, moe

    def originals():
        return (
            router.route_topk_cuda,
            moe.route_topk_vl_cuda,
            model.engram_forward,
            engram.engram_image_gate_mask,
            engram.mask_engram_windows_for_images,
        )

    hooks = originals()
    report = {}
    run(
        SimpleNamespace(
            meta=Path(os.environ["DSV41_1214_META"]),
            vision_dir=Path(os.environ[directory]),
            gate_layers=gates,
            trace_dir=None,
            device="cuda",
        ),
        report,
    )
    assert originals() == hooks
    assert report["status"] == "passed" and report["fallback"] is False
    assert report["weights"]["released_gate_layers"] == list(range(gates))
    assert len(report["inputs"]["raw_ids"]) == 478
    assert len(report["inputs"]["prediction_positions"]) == 97
    for backend in ("triton", "deepgemm"):
        cases = report["vision"][backend]
        assert len(cases) == 9 and all(case["gemm_calls"][backend] == 131 for case in cases)
        assert all(case["ok"] for case in cases[3:])
    rows = {row["control"]: row for row in report["controls"] if row["control"] != "text_bias"}
    bias = [row for row in report["controls"] if row["control"] == "text_bias"]
    assert report["inputs"]["chunk_ends"] == [268, 278, 472, 478]
    assert rows["chunked"]["logp"]["mismatch"] == 0
    assert len(rows) == 6 and all(row["ok"] for row in report["controls"])
    assert [row["intervention_layer"] for row in bias] == list(range(gates))
    for i, row in enumerate(bias):
        r = row["layers"][i]["route"]
        assert r["text"]["rows"] == 100 and r["text"]["first_position"] is None
        img = r["image"]
        assert img["rows"] == 378 and img["first_position"] == 84
        assert img["ordered_rows"] == img["membership_rows"] + img["order_only_rows"]
        assert row["first_stream"] == dict(layer=i, position=85 if i == 0 else 84)
        if i == 0:
            assert (img["ordered_rows"], img["membership_rows"]) == (374, 324)
        if i == 6:
            # No subsequent attention layer can propagate the image change to text.
            assert (img["ordered_rows"], img["membership_rows"]) == (374, 299)
            assert row["logp"]["mismatch"] == 0 and row["logp"]["first_position"] is None
        else:
            assert row["logp"]["mismatch"] == 14 and row["logp"]["first_position"] == 268
    for control, layer, pos in (
        ("gate_on_images", 1, 84),
        ("allow_history", 1, 268),
    ):
        assert rows[control]["first_stream"] == dict(layer=layer, position=pos)
        assert rows[control]["logp"]["first_position"] == 268
        assert rows[control]["logp"]["mismatch"] == 14
    assert [p["position"] for p in rows["allow_history"]["engram_l1"]["post_image"]] == [
        268,
        269,
        270,
        472,
        473,
        474,
    ]
