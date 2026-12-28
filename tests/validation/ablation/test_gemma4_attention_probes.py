# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import math

import pytest
import torch

from rl_engine.models.gemma.gemma4_operator_trace import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    Gemma4Spec,
)
from rl_engine.validation.ablation.gemma4_attention_probes import (
    _rotate,
    run_attention_window_mask_ablation,
    run_rope_family_ablation,
)

from . import test_gemma4_overlay

gemma_device = test_gemma4_overlay.device


@pytest.mark.parametrize("layer,dim,heads", [(4, 256, 16), (5, 512, 4)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swap_rope_at_fixed_geometry(gemma_device, layer, dim, heads, dtype):
    q = torch.zeros(2, 32, dim, dtype=dtype, device=gemma_device)
    k = torch.zeros(2, heads, dim, dtype=dtype, device=gemma_device)
    # Both families rotate pair 0 identically. Only sliding rotates pair D/8.
    # Position 1 keeps all cosines positive so signed zero cannot obscure K drift.
    q[:, :, 0] = 1
    k[:, :, dim // 8] = 1
    pos = torch.tensor([0, 1], device=gemma_device)
    report = run_rope_family_ablation(q, k, pos, layer_index=layer)
    assert report["probe"]["task"] == "ablation_rope_family"
    assert report["probe"]["row"] == "A1"
    assert report["layer_type"] == (SLIDING_ATTENTION if layer == 4 else FULL_ATTENTION)
    assert report["injected_family"] != report["layer_type"]
    assert report["first_drift"] == "rope_k"
    assert report["mismatches"] == {"rope_q": 0, "rope_k": 2 * heads}
    assert report["arms"]["sliding_vs_proportional_rope"]["signed_zero_only"] == {"rope_k": False}
    assert json.loads(json.dumps(report)) == report
    zero = run_rope_family_ablation(q, k, pos * 0, layer_index=layer)
    assert zero["first_drift"] is None


def test_long_position_preserves_signed_zero_evidence(gemma_device):
    q = torch.zeros(1, 32, 256, device=gemma_device)
    k = q[:, :16]
    pos = torch.tensor([8192], device=gemma_device)
    params = Gemma4Spec.from_manifest().rope_parameters
    a = _rotate(q, k, pos, params[SLIDING_ATTENTION])["rope_q"]
    b = _rotate(q, k, pos, params[FULL_ATTENTION])["rope_q"]
    assert torch.equal(a, b)
    changed_signs = int((a.signbit() != b.signbit()).sum().item())
    assert changed_signs > 0
    report = run_rope_family_ablation(q, k, pos, layer_index=0)
    assert report["first_drift"] == "rope_q"
    assert report["mismatches"]["rope_q"] == changed_signs
    assert report["arms"]["sliding_vs_proportional_rope"]["signed_zero_only"] == {
        "rope_q": True,
        "rope_k": True,
    }


def test_proportional_rope_pairing_and_denominator(gemma_device):
    x = torch.zeros(1, 1, 512, device=gemma_device)
    x[0, 0, :256] = 1
    result = _rotate(
        x,
        x,
        torch.tensor([1], device=gemma_device),
        {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25},
    )
    for y in result.values():
        for i in (0, 1, 63):
            angle = 1e6 ** (-2 * i / 512)
            assert y[0, 0, i].item() == pytest.approx(math.cos(angle), abs=1e-6)
            assert y[0, 0, 256 + i].item() == pytest.approx(math.sin(angle), abs=1e-6)
        assert torch.equal(y[..., 64:256], x[..., 64:256])
        assert torch.equal(y[..., 320:], x[..., 320:])


@pytest.mark.parametrize("layer", [0, 5])
def test_exact_window_edges_and_future_keys(gemma_device, layer):
    scores = torch.zeros(3, 1027, dtype=torch.bfloat16, device=gemma_device)
    positions = torch.tensor([1023, 1024, 1025], dtype=torch.int32, device=gemma_device)
    report = run_attention_window_mask_ablation(scores, positions, layer_index=layer)
    assert set(report["arms"]) == {"sliding_window_boundary"}
    window = report["arms"]["sliding_window_boundary"]
    assert window["probe"]["task"] == "ablation_attention_window_mask"
    assert window["probe"]["row"] == "A3"
    assert window["first_drift"] == "allowed"
    # Query 1023 has 1024 keys in both arms. The next two lose 1 and 2 keys.
    assert window["mismatches"] == {"allowed": 3, "lse": 2, "probabilities": 1025 + 1026}
    assert window["newly_visible"] == (3 if layer == 0 else 0)
    assert window["newly_hidden"] == (0 if layer == 0 else 3)
    assert json.loads(json.dumps(report)) == report


@pytest.mark.parametrize("layer", [4, 59])
def test_vision_groups_do_not_leak_between_blocks(gemma_device, layer):
    types = torch.tensor([0, 1, 1, 2, 0, 2, 2, 0], device=gemma_device)
    scores = torch.zeros(8, 8, device=gemma_device)
    positions = torch.arange(8, device=gemma_device)
    result = run_attention_window_mask_ablation(
        scores, positions, layer_index=layer, mm_token_type_ids=types
    )
    assert result["arms"]["sliding_window_boundary"]["first_drift"] is None
    vision = result["arms"]["vision_bidirectional_mask"]
    assert vision["probe"]["task"] == "ablation_attention_window_mask"
    # Only (1, 2), (1, 3), (2, 3), (5, 6) can change.
    assert vision["mismatches"] == {"allowed": 4, "lse": 3, "probabilities": 4 + 4 + 7}
    assert vision["newly_visible"] == (0 if layer == 4 else 4)
    assert vision["newly_hidden"] == (4 if layer == 4 else 0)
    text = run_attention_window_mask_ablation(
        scores, positions, layer_index=layer, mm_token_type_ids=types * 0
    )
    assert text["arms"]["vision_bidirectional_mask"]["first_drift"] is None


def test_window_and_vision_are_separate_interventions(gemma_device):
    types = torch.ones(1026, dtype=torch.long, device=gemma_device)
    scores = torch.zeros(1, 1026, device=gemma_device)
    positions = torch.tensor([1024], device=gemma_device)
    result = run_attention_window_mask_ablation(
        scores, positions, layer_index=0, mm_token_type_ids=types
    )
    window, vision = (
        result["arms"][k] for k in ("sliding_window_boundary", "vision_bidirectional_mask")
    )
    assert (window["newly_visible"], window["newly_hidden"]) == (1, 0)
    assert (vision["newly_visible"], vision["newly_hidden"]) == (0, 1)


def test_attention_rejects_incomparable_inputs():
    q = torch.ones(1, 32, 256)
    k = torch.ones(1, 16, 256)
    pos = torch.tensor([0])
    for layer in (-1, 60, True):
        with pytest.raises(ValueError, match="layer_index"):
            run_rope_family_ablation(q, k, pos, layer_index=layer)
    with pytest.raises(ValueError, match="geometry"):
        run_rope_family_ablation(q, k, pos, layer_index=5)
    with pytest.raises(ValueError, match="positions"):
        run_rope_family_ablation(q, k, pos + 262144, layer_index=0)
    with pytest.raises(ValueError, match="finite"):
        run_attention_window_mask_ablation(torch.tensor([[torch.inf]]), pos, layer_index=1)
    for bad in (pos - 1, pos + 1, pos.float(), pos[None], pos.to("meta")):
        with pytest.raises(ValueError, match="query_positions"):
            run_attention_window_mask_ablation(torch.zeros(1, 1), bad, layer_index=1)
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        run_attention_window_mask_ablation(
            torch.zeros(1, 1), pos, layer_index=1, mm_token_type_ids=pos + 3
        )


@pytest.mark.parametrize(
    "override",
    [
        {"rope_type": "dynamic"},
        {"rope_type": None},
        {"factor": 2.0},
        {"factor": True},
        {"factor": float("nan")},
        {"partial_rotary_factor": -0.5},
        {"rope_theta": float("inf")},
        {"new_scaling": 2},
    ],
)
def test_unknown_rope_policies_fail_closed(override):
    x = torch.ones(1, 1, 256)
    params = {"rope_type": "default", "rope_theta": 1e4, **override}
    with pytest.raises(ValueError):
        _rotate(x, x, torch.tensor([1]), params)


def test_runtime_only_does_not_run_the_injected_rope(monkeypatch):
    spec = Gemma4Spec.from_manifest()
    monkeypatch.setitem(spec.rope_parameters[FULL_ATTENTION], "factor", 2.0)
    monkeypatch.setitem(spec.rope_parameters[SLIDING_ATTENTION], "factor", 1.0)
    monkeypatch.setattr(Gemma4Spec, "from_manifest", lambda: spec)
    q = torch.ones(1, 32, 256)
    k = q[:, :16]
    runtime = run_rope_family_ablation(
        q,
        k,
        torch.tensor([0]),
        layer_index=0,
        runtime_outputs={"rope_k": k.clone()},
        checks=["runtime_outputs"],
    )
    assert runtime["runtime_outputs"]["bitwise_equal"] and not runtime["arms"]
    assert runtime["repeat_control"] is None
    with pytest.raises(ValueError, match="factor"):
        run_rope_family_ablation(q, k, torch.tensor([0]), layer_index=0)


def test_runtime_mask_and_rope_report_original_coordinates(gemma_device):
    q = torch.ones(3, 32, 256, device=gemma_device)
    k = q[:, :16]
    rows = torch.tensor([False, True, True], device=gemma_device)
    pos = torch.zeros(3, dtype=torch.long, device=gemma_device)
    observed = k.clone()
    observed[0, 0, 0] = 2
    result = run_rope_family_ablation(
        q, k, pos, layer_index=0, active_mask=rows, runtime_outputs={"rope_k": observed}
    )
    assert result["runtime_outputs"]["bitwise_equal"]
    assert result["repeat_control"]["bitwise_equal"]
    observed[2, 3, 4] += 1
    bad = run_rope_family_ablation(
        q,
        k,
        pos,
        layer_index=0,
        active_mask=rows,
        runtime_outputs={"rope_k": observed, "rope_q": q},
    )
    assert bad["runtime_outputs"]["first_drift"] == "rope_k"
    assert bad["runtime_outputs"]["first_mismatch_index"] == {"rope_k": [2, 3, 4]}
    assert bad["first_drift"] is None

    positions = torch.arange(3, device=gemma_device)
    scores = q.new_zeros(3, 3)
    allowed = torch.ones_like(scores, dtype=torch.bool).tril()
    good = run_attention_window_mask_ablation(
        scores, positions, layer_index=0, runtime_outputs={"allowed": allowed}
    )
    assert good["runtime_outputs"]["bitwise_equal"]
    allowed[1, 2] = True
    bad = run_attention_window_mask_ablation(
        scores,
        positions,
        layer_index=0,
        runtime_outputs={"allowed": allowed},
        active_mask=rows,
        checks=["runtime_outputs"],
    )
    assert bad["runtime_outputs"]["first_mismatch_index"] == {"allowed": [1, 2]}
    assert not bad["arms"] and bad["repeat_control"] is None
    with pytest.raises(ValueError, match="allowed"):
        run_attention_window_mask_ablation(
            scores, positions, layer_index=0, runtime_outputs={"allowed": allowed.float()}
        )
    with pytest.raises(ValueError, match="vision_bidirectional_mask"):
        run_attention_window_mask_ablation(
            scores, positions, layer_index=0, checks=["vision_bidirectional_mask"]
        )
    with pytest.raises(ValueError, match="active_mask"):
        run_rope_family_ablation(q, k, pos, layer_index=0, active_mask=~torch.ones_like(rows))


@pytest.mark.parametrize(
    "run,key",
    [
        (run_rope_family_ablation, "rope_k"),
        (run_attention_window_mask_ablation, "allowed"),
    ],
)
def test_saved_attention_controls(run, key):
    tensor = torch.ones(1, 16, 256) if key == "rope_k" else torch.ones(1, 4, dtype=torch.bool)

    def snap(**kw):
        return dict(
            replay_id="same",
            sample_id="s",
            position=3,
            layer_index=0,
            **{key: tensor.clone()},
            **kw,
        )

    pairs = {
        "C0": {
            "baseline": snap(ownership_id="h", partition_id="a"),
            "repartitioned": snap(ownership_id="h", partition_id="b"),
        },
        "C1": {"alone": snap(batch_size=1), "batch": snap(batch_size=2)},
        "C2": {"prefill": snap(query_count=4), "decode": snap(query_count=1)},
    }
    assert all(c["bitwise_equal"] for c in run(control_pairs=pairs)["control_pairs"].values())
    pairs["C2"]["decode"][key].flatten()[0] = 0
    saved = run(control_pairs=pairs, checks=["C2"])
    assert list(saved["control_pairs"]) == ["C2"]
    assert saved["control_pairs"]["C2"]["first_drift"] == key
    for v in pairs["C2"].values():
        v[key] = torch.ones(1, 1)
    with pytest.raises(ValueError):
        run(control_pairs=pairs)


def test_capture_from_native_rope_and_one_ulp(gemma_device):
    from rl_engine.reference.rope.rope import NativeRoPEOp

    q = torch.ones(3, 32, 256, device=gemma_device)
    k = q[:, :16]
    pos = torch.tensor([0, 17, 8192], device=gemma_device)
    actual = NativeRoPEOp()(k.transpose(0, 1)[None], pos, theta=10000.0)[0].transpose(0, 1)

    def check():
        return run_rope_family_ablation(
            q, k, pos, layer_index=4, runtime_outputs={"rope_k": actual}, checks=["runtime_outputs"]
        )["runtime_outputs"]

    assert check()["bitwise_equal"]
    actual[2, 3, 4] = torch.nextafter(actual[2, 3, 4], actual.new_tensor(torch.inf))
    observed = check()
    assert observed["mismatches"] == {"rope_k": 1}
    assert observed["first_mismatch_index"] == {"rope_k": [2, 3, 4]}
    assert observed["signed_zero_only"] == {"rope_k": False}


@pytest.mark.parametrize("layer,seed", [(4, 0), (5, 26)])
def test_active_mask_keeps_full_reduction_shape(gemma_device, layer, seed, monkeypatch):
    from rl_engine.validation.ablation import gemma4_attention_probes as probes

    scores = torch.randn(3, 1025, generator=torch.Generator().manual_seed(seed)).to(gemma_device)
    pos = torch.tensor([1022, 1023, 1024], device=gemma_device)
    last = pos == 1024
    keys = torch.arange(1025, device=gemma_device)
    visible = keys <= pos[:, None]
    if layer == 4:
        visible &= keys > pos[:, None] - 1024
    lse = scores.masked_fill(~visible, -torch.inf).logsumexp(-1)
    lse[0] += 1  # The inactive row is still computed, but must not be scored.
    original = probes._capture_mask

    def inspect(x, allowed):
        assert x.shape == allowed.shape == (3, 1025)
        return original(x, allowed)

    monkeypatch.setattr(probes, "_capture_mask", inspect)
    report = run_attention_window_mask_ablation(
        scores, pos, layer_index=layer, active_mask=last, runtime_outputs={"lse": lse}
    )
    assert report["runtime_outputs"]["bitwise_equal"]
    assert report["arms"]["sliding_window_boundary"]["mismatches"]["allowed"] == 1


def test_active_mask_scores_rope_after_rotation(monkeypatch):
    from rl_engine.validation.ablation import gemma4_attention_probes as probes

    def inspect(q, k, pos, params):
        assert len(q) == len(k) == len(pos) == 3
        return _rotate(q, k, pos, params)

    monkeypatch.setattr(probes, "_rotate", inspect)
    q = torch.zeros(3, 32, 256)
    k = q[:, :16].clone()
    k[:, :, 32] = 1
    active = torch.tensor([False, False, True])
    report = run_rope_family_ablation(
        q, k, torch.ones(3, dtype=torch.long), layer_index=4, active_mask=active
    )
    assert report["mismatches"]["rope_k"] == 32
