# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests of the Kimi-K3.1 pipeline stage map (RFC #924 item 33)."""

from __future__ import annotations

import dataclasses

import pytest

from rl_engine.contracts.operators.attn_res import attn_res_layer_schedule
from rl_engine.models.kimi_k31.pipeline_map import (
    K31StageMap,
    StageMapError,
    assign_checkpoint_keys,
    lora_key_layer,
    plan_stages,
    stage_footprint_bytes,
    validate_stage_map,
)
from rl_engine.validation.models import k31_pipeline as kp

pytestmark = pytest.mark.unit


def test_13_layer_block_aligned_is_nemo_split():
    m = plan_stages(13, 2)
    assert m.cuts == (12,)
    (b,) = m.boundaries()
    assert (b.layer, b.entries, b.mid_block, b.receiver_pushes) == (12, 1, False, True)
    assert [(s.entries_in, s.entries_out) for s in m.stages] == [(0, 1), (1, 2)]
    with pytest.raises(StageMapError, match="without splitting a block"):
        plan_stages(13, 4)


@pytest.mark.parametrize(
    "cuts, entries, mid",
    [
        ((6,), [1], [True]),
        ((3, 7, 12), [1, 1, 1], [True, True, False]),
        ((4, 8, 11), [1, 1, 1], [True, True, True]),
        ((1, 12), [1, 1], [True, False]),
    ],
)
def test_cuts_inside_a_block_carry_the_schedule_entries(cuts, entries, mid):
    m = plan_stages(13, len(cuts) + 1, cuts=cuts)
    assert m.policy == "cuts"
    sched = attn_res_layer_schedule(13)
    assert [b.entries for b in m.boundaries()] == entries
    assert [b.entries for b in m.boundaries()] == [sched[c].entries_in for c in cuts]
    assert [b.mid_block for b in m.boundaries()] == mid
    assert m.stages[-1].entries_out == 2  # output mix over [b0, b1, final h]


def test_even_layers_pp8_on_13_layers():
    m = plan_stages(13, 8, policy="even_layers")
    assert m.cuts == (2, 4, 6, 8, 10, 11, 12)
    assert [s.hi - s.lo for s in m.stages] == [2, 2, 2, 2, 2, 1, 1, 1]


def test_93_layer_maps():
    assert plan_stages(93, 2).cuts == (48,)
    assert plan_stages(93, 4).cuts == (24, 48, 72)
    m8 = plan_stages(93, 8)
    assert m8.cuts == (12, 24, 36, 48, 60, 72, 84)
    assert [s.entries_out for s in m8.stages] == list(range(1, 9))
    assert not validate_stage_map(m8)["mid_block_cuts"]
    with pytest.raises(StageMapError):
        plan_stages(93, 16)
    m16 = plan_stages(93, 16, policy="even_layers")
    rep = validate_stage_map(m16)
    assert rep["mid_block_cuts"] and rep["block_start_cuts"]
    assert max(s.entries_out for s in m16.stages) == 8


def test_wire_bytes_per_token():
    b = plan_stages(93, 8).boundaries()[-1]
    assert b.entries == 7
    assert b.wire_bytes_per_token(7168) == 8 * 7168 * 2
    assert b.wire_shapes(16, 7168) == {"hidden": (16, 7168), "block_residual": (16, 7, 7168)}


@pytest.mark.parametrize(
    "cuts", [(0,), (13,), (5, 5), (7, 3)]
)
def test_bad_cuts_refused(cuts):
    with pytest.raises(StageMapError):
        plan_stages(13, len(cuts) + 1, cuts=cuts)


def test_tampered_map_refused():
    m = plan_stages(13, 2, cuts=(6,))
    s0, s1 = m.stages
    gap = K31StageMap(13, 12, "cuts", (s0, dataclasses.replace(s1, lo=7)))
    with pytest.raises(StageMapError, match="hold layers"):
        validate_stage_map(gap)
    wrong_k = K31StageMap(13, 12, "cuts", (s0, dataclasses.replace(s1, entries_in=2)))
    with pytest.raises(StageMapError, match="block entries"):
        validate_stage_map(wrong_k)


def test_key_ownership():
    m = plan_stages(13, 4, cuts=(3, 7, 12))
    assert m.owner("language_model.model.embed_tokens.weight") == 0
    assert m.owner("language_model.lm_head.weight") == 3
    assert m.owner("language_model.model.output_attn_res_proj.weight") == 3
    assert m.owner("language_model.model.layers.7.mlp_res_proj.weight") == 2
    assert m.owner("layers.11.attn.o_proj.lora_B") == 2
    assert m.owner("layers.12.shared_mlp.shared_down_proj.lora_A") == 3
    assert lora_key_layer("vision_tower.encoder.blocks.0.x") is None
    with pytest.raises(StageMapError):
        m.owner("vision_tower.encoder.blocks.0.wqkv.weight")
    with pytest.raises(StageMapError):
        m.owner("layers.13.attn.q_proj.lora_A")


def test_every_lora_key_on_exactly_one_stage():
    dims = kp.FixtureDims.k31()
    keys = kp.expected_lora_keys(13, dims)
    for cuts in ((12,), (6,), (3, 7, 12), (2, 4, 6, 8, 10, 11, 12)):
        m = plan_stages(13, len(cuts) + 1, cuts=cuts)
        owners = {k: m.owner(k) for k in keys}
        for s in m.stages:
            mine = sorted(k for k, o in owners.items() if o == s.pp_rank)
            expect = sorted(
                k for k in keys if s.lo <= int(k.split(".")[1]) < s.hi
            )
            assert mine == expect


def test_full_93_layer_checkpoint_keys_assigned_once():
    from rl_engine.models.kimi_k31.config import KimiK31Config, load_release_config_dict

    cfg = KimiK31Config.from_dict(load_release_config_dict())
    m = plan_stages(93, 4)
    rep = validate_stage_map(m, cfg)
    owned = assign_checkpoint_keys(m, cfg)
    total = set(cfg.iter_expected_parameter_keys(include_vision=False))
    flat = [k for keys in owned.values() for k in keys]
    assert len(flat) == len(set(flat)) == len(total) == rep["checkpoint_keys_total"]
    assert "language_model.model.embed_tokens.weight" in owned[0]
    assert "language_model.lm_head.weight" in owned[3]
    per = rep["per_stage"]
    assert sum(len(p["dsa_layers"]) for p in per) == 24
    assert sum(len(p["kda_layers"]) for p in per) == 69
    assert per[0]["dense_layers"] == [0]
    assert [p["attn_res_blocks"] for p in per] == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_footprint_per_stage_sums_to_checkpoint():
    from rl_engine.validation.k31_capacity_fixture.capacity import (
        KimiK31Spec,
        compute_checkpoint_footprint,
    )

    spec = KimiK31Spec()
    full = compute_checkpoint_footprint(spec, include_vision=False).total_bytes
    for pp in (2, 4, 8):
        rows = stage_footprint_bytes(plan_stages(93, pp), spec)
        total = sum(r["total_bytes"] for r in rows)
        assert abs(total - full) / full < 1e-4
        assert rows[0]["embedding_bytes"] > 0 and rows[-1]["head_bytes"] > 0


def test_wire_and_handoff_problems():
    a = {"layer": 6, "hidden": "torch.bfloat16", "block_residual": "torch.bfloat16",
         "entries": 1, "width": 7168, "block_residual_grad": False}  # fmt: skip
    assert kp.wire_problems([(a, None), (None, a)]) == []
    bad = dict(a, hidden="torch.float32")
    assert "hidden" in kp.wire_problems([(bad, None), (None, a)])[0]
    drop = dict(a, entries=0)
    assert "entries" in kp.wire_problems([(drop, None), (None, a)])[0]

    def rep(stage, lo, hi, fs=None, fr=None):
        return {"stage": stage, "lo": lo, "hi": hi,
                "forward": {"sent": fs or {}, "received": fr or {}},
                "backward": {"sent": {}, "received": {}}}  # fmt: skip

    sent = {"0|6|hidden": "x", "0|6|block_residual": "y"}
    good = [rep(0, 0, 6, fs=sent), rep(1, 6, 13, fr=dict(sent))]
    assert kp.handoff_problems(good, 1, train=False) == []
    changed = [rep(0, 0, 6, fs=sent), rep(1, 6, 13, fr=dict(sent, **{"0|6|hidden": "z"}))]
    assert "arrived changed" in kp.handoff_problems(changed, 1, train=False)[0]


def test_block_residual_gradient_rule():
    # block start 0 is the frozen embedding output: no gradient crosses while k == 1
    assert not kp.block_residual_needs_grad(1)
    assert kp.block_residual_needs_grad(2)
    assert kp.block_residual_needs_grad(1, embedding_trainable=True)
    m = plan_stages(25, 3, cuts=(6, 18))
    assert [b.entries for b in m.boundaries()] == [1, 2]


def test_control_kinds():
    with pytest.raises(ValueError):
        kp.Control("nonsense", 3)
    assert kp.layer_kind(3) == "dsa" and kp.layer_kind(12) == "kda" and kp.layer_kind(92) == "dsa"
