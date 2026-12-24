# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest

from rl_engine.models.glm_loop.architecture_fingerprint import build_slot_records, verify_weights

pytestmark = pytest.mark.unit


def make_cfg(prelude, loop, coda, full):
    """The fields of the released ``config.json`` that describe the slots."""
    layers = range(prelude + loop + coda)
    text = {
        "loop_prelude_layers": prelude,
        "loop_layers": loop,
        "loop_cycles": 2,
        "loop_coda_layers": coda,
        "indexer_types": ["full" if layer in full else "shared" for layer in layers],
        "mlp_layer_types": ["dense" if layer < 3 else "sparse" for layer in layers],
    }
    return {"architectures": ["GlmLoopForConditionalGeneration"], "text_config": text}


def test_release_slots():
    full = [0, 1, 2, *range(6, 78, 4)]
    records = build_slot_records(make_cfg(26, 28, 24, full))
    assert [record.layer for record in records] == [*range(54), *range(26, 54), *range(54, 78)]
    assert [record.visit for record in records] == [0] * 54 + [1] * 28 + [0] * 24
    assert [record.caches[-1] for record in records] == list(range(106))
    assert [record.caches[:-1] for record in records[54:82]] == [(slot,) for slot in range(26, 54)]
    assert all(len(record.caches) == 1 for record in records[:54] + records[82:])
    sources = [max(layer for layer in full if layer <= record.layer) for record in records]
    sources[82:] = [layer + 28 for layer in sources[82:]]  # the core ran twice before
    assert [record.index_source for record in records] == sources
    assert [record.layer for record in records if record.dense] == [0, 1, 2]
    gates = {slot: record.gate for slot, record in enumerate(records) if record.gate}
    assert gates == {53: "loop_region_gate_1_0", 81: "loop_region_gate_1_1"}


def test_shared_coda():
    """A coda that starts with a shared layer reads the selection of the first visit."""
    records = build_slot_records(make_cfg(7, 4, 4, [0, 1, 2, 6, 10]))
    assert len(records) == 19
    assert records[14] == (10, 1, (10, 14), 10, False, "loop_region_gate_1_1")
    assert records[15] == (11, 0, (15,), 10, False, None)


def test_older_release():
    """GLM-5.2 and GLM-5.3 have the same sizes, but no loop."""
    with pytest.raises(ValueError, match=r"^\['GlmMoeDsaForCausalLM'\] is not GLM-5\.4$"):
        build_slot_records({"architectures": ["GlmMoeDsaForCausalLM"]})


def test_weight_names():
    records = build_slot_records(make_cfg(4, 2, 1, [0, 1, 2, 5]))
    prefix = "model.language_model.layers"
    names = {f"{prefix}.{n}.mlp.up_proj.weight" for n in range(3)}
    names |= {f"{prefix}.{n}.mlp.gate.weight" for n in range(3, 8)}  # 7 is the prediction layer
    names |= {f"{prefix}.{n}.self_attn.indexer.wk.weight" for n in (0, 1, 2, 5, 7)}
    names |= {f"loop_region_gate_1_{visit}.weight" for visit in range(2)}
    extra = {"model.visual.blocks.0.mlp.up_proj.weight", f"{prefix}.0.mlp.up_proj.weight_scale_inv"}
    verify_weights(records, names | extra)
    for changed in (
        f"{prefix}.70.mlp.gate.weight",  # an extra layer, its number starts like that of layer 7
        f"{prefix}.3.mlp.up_proj.weight",
        f"{prefix}.4.self_attn.indexer.wk.weight",
        "loop_region_gate_1_1.weight",
        "loop_region_gate_1_10.weight",
    ):
        with pytest.raises(ValueError, match=f"^{changed}: the slots and the shard index disagree"):
            verify_weights(records, names ^ {changed})
