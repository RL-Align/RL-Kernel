# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

FIXTURE = Path(__file__).parent / "fixtures/config.json"


def test_released_config_and_original_layers():
    c = DeepSeekV41Config.from_json(FIXTURE)
    t = c.text
    assert (t["hidden_size"], t["num_hidden_layers"], t["rms_norm_eps"]) == (5120, 40, 1e-20)
    plans = c.plan_layers((0, 1, 2, 3))
    assert [p.original_layer_id for p in plans] == [0, 1, 2, 3]
    assert [p.engram for p in plans] == [False, True, False, False]
    assert [p.kv_source_layer_id for p in plans] == [None, None, 2, 2]
    assert [p.index_source_layer_id for p in plans] == [None, None, 2, 2]
    assert plans[2].owns_kv and not plans[3].owns_kv
    for i in (8, 14, 20):
        assert c.layer_plan(i).owns_kv
    for i in (24, 28, 32, 36):
        assert c.layer_plan(i).owns_index and not c.layer_plan(i).owns_kv
    assert c.layer_plan(14).engram and c.layer_plan(20).compress_ratio == 1
    assert c.layer_plan(39).candidate_source_layer_id == 20
    t["rms_norm_eps"] = 1e-6
    assert c.text["rms_norm_eps"] == 1e-20


def test_official_inference_config_agrees():
    c = DeepSeekV41Config.from_json(FIXTURE)
    infer = json.loads(FIXTURE.with_name("inference_config.json").read_text())
    aliases = {
        "dim": "hidden_size",
        "n_layers": "num_hidden_layers",
        "norm_eps": "rms_norm_eps",
        "kv_source_layers": "kv_source_layer_ids",
        "index_source_layers": "index_source_layer_ids",
        "n_activated_experts": "num_experts_per_tok",
        "moe_inter_dim": "moe_intermediate_size",
    }
    for key, target in aliases.items():
        assert infer[key] == c.text[target]
    assert infer["compress_ratios"] == c.text["compress_ratios"]


@pytest.mark.parametrize("ids", [(3,), (24,), (2, 2), (40,), ()])
def test_incomplete_layer_selections_fail(ids):
    with pytest.raises(ValueError):
        DeepSeekV41Config.from_json(FIXTURE).plan_layers(ids)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(model_type="deepseek_v4"),
        lambda c: c["text_config"].pop("rms_norm_eps"),
        lambda c: c["text_config"].update(compress_ratios=[0] * 40),
        lambda c: c["text_config"].update(kv_source_layer_ids=[8, 2]),
        lambda c: c["text_config"].update(index_source_layer_ids=[8, 14, 20]),
        lambda c: c["quantization_config"].update(weight_block_size=[128, 128]),
    ],
)
def test_v4_defaults_and_bad_sources_rejected(mutate):
    raw = json.loads(FIXTURE.read_text())
    mutate(raw)
    with pytest.raises(ValueError):
        DeepSeekV41Config(raw)


def test_role_table_matches_released_structure():
    rows = DeepSeekV41Config.from_json(FIXTURE).role_table()
    assert len(rows) == 40
    assert [r["segment"] for r in rows] == ["encoder"] * 20 + ["decoder"] * 20
    assert [r["layer"] for r in rows if r["role"] == "swa_only"] == [0, 1]
    assert [r["layer"] for r in rows if r["role"] == "kv_source"] == [2, 8, 14, 20]
    assert [r["layer"] for r in rows if r["role"] == "index_source"] == [24, 28, 32, 36]
    assert [r["layer"] for r in rows if r["engram"]] == [1, 14]
    assert [r["layer"] for r in rows if r["produces_candidates"]] == [20]
    assert [r["layer"] for r in rows if r["selects_in_candidates"]] == [24, 28, 32, 36]
    assert [r["layer"] for r in rows if r["dspark_tap"]] == [37, 38, 39]
    assert all(r["candidate_source"] is None for r in rows[:20])
    assert rows[23]["reuses_selection"] and rows[23]["index_source"] == 20


@pytest.mark.parametrize(
    "name,encoder,decoder",
    [
        ("4+4", range(0, 4), (20, 21, 22, 24)),
        ("10+10", range(0, 10), range(20, 30)),
        ("15+15", range(0, 15), range(20, 35)),
        ("20+20", range(0, 20), range(20, 40)),
    ],
)
def test_reduced_profiles(name, encoder, decoder):
    p = DeepSeekV41Config.from_json(FIXTURE).reduced_profile(name)
    assert p.encoder_layer_ids == tuple(encoder)
    assert p.decoder_layer_ids == tuple(decoder)
    assert p.pp2_stages == (p.encoder_layer_ids, p.decoder_layer_ids)
    assert p.layer_ids == tuple(sorted(p.layer_ids))
    assert p.to_dict()["revision"] == "08c8657f02291e11b6f6b63e0e16014f8e748518"


def test_reduced_profile_fingerprints_are_distinct_and_stable():
    c = DeepSeekV41Config.from_json(FIXTURE)
    prints = {n: c.reduced_profile(n).fingerprint for n in ("4+4", "10+10", "15+15", "20+20")}
    assert len(set(prints.values())) == 4
    assert c.reduced_profile("4+4").fingerprint == prints["4+4"]


@pytest.mark.parametrize(
    "encoder,decoder",
    [
        ((0, 1, 3), (20, 21, 24)),  # rule 1: 3 needs KV source 2
        ((0, 1, 2, 3), (21, 22, 24)),  # rule 1: decoder needs source 20
        ((0, 1, 2, 3), (20, 21, 22, 23)),  # rule 2: no candidate-restricted selector
        ((0, 1, 2, 3), (20, 24)),  # rule 2: no selection-reuse layer
        ((0, 1, 2, 3), ()),  # CED: decoder half missing
        ((0, 1, 2, 20), (21, 24)),  # decoder layer in encoder list
        ((0, 1), (2, 20, 21, 24)),  # encoder layer in decoder list
    ],
)
def test_invalid_reduced_selection_fails_closed(encoder, decoder):
    with pytest.raises(ValueError):
        DeepSeekV41Config.from_json(FIXTURE).validate_reduced(encoder, decoder)


def test_unknown_reduced_profile_rejected():
    with pytest.raises(ValueError):
        DeepSeekV41Config.from_json(FIXTURE).reduced_profile("8+8")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t.update(candidate_source_layer_id=24),
        lambda t: t.update(engram_layer_ids=[1, 22], engram_num_embeddings=[1, 1]),
        lambda t: t.update(dspark_target_layer_ids=[5]),
    ],
)
def test_ced_boundary_inconsistencies_rejected(mutate):
    raw = json.loads(FIXTURE.read_text())
    mutate(raw["text_config"])
    with pytest.raises(ValueError):
        DeepSeekV41Config(raw)


@pytest.mark.parametrize(
    "tp,pp,dp", [(1, 1, 1), (1, 2, 1), (2, 1, 1), (2, 2, 1), (1, 2, 2), (4, 2, 1), (2, 2, 2)]
)
def test_requested_topology_arithmetic(tp, pp, dp):
    DeepSeekV41Config.from_json(FIXTURE).validate_topology(
        tp=tp, pp=pp, dp=dp, world_size=tp * pp * dp
    )
