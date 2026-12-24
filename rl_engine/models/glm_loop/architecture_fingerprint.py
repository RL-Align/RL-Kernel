# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Execution slots of the GLM-5.4 decoder and the weights they share (RFC #1388 row 03)."""

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple


class SlotRecord(NamedTuple):
    """One run of a decoder layer. Its slot is its place in the order they run."""

    layer: int  # owns the weights
    visit: int
    caches: tuple[int, ...]  # slots whose KV it reads, its own last
    index_source: int  # slot whose indexer selects the positions in the first cache
    dense: bool
    gate: str | None  # damp gate that ends this visit of the core


def build_slot_records(config: Mapping) -> list[SlotRecord]:
    """The slots that a GLM-5.4 ``config.json`` describes, 106 for the release."""
    if config["architectures"] != ["GlmLoopForConditionalGeneration"]:
        raise ValueError(f"{config['architectures']} is not GLM-5.4")
    text = config["text_config"]
    core = range(text["loop_prelude_layers"], text["loop_prelude_layers"] + text["loop_layers"])
    order = [(layer, 0) for layer in range(core.stop)]
    order += [(layer, visit) for visit in range(1, text["loop_cycles"]) for layer in core]
    order += [(layer, 0) for layer in range(core.stop, core.stop + text["loop_coda_layers"])]
    records: list[SlotRecord] = []
    for slot, (layer, visit) in enumerate(order):
        if not visit and text["indexer_types"][layer] == "full":
            source = slot
        # The first visit of a core layer is the slot with the number of the layer.
        caches = (layer, slot) if visit else (slot,)
        index_source = records[layer].index_source if visit else source
        dense = text["mlp_layer_types"][layer] == "dense"
        gate = f"loop_region_gate_1_{visit}" if layer == core[-1] else None
        records.append(SlotRecord(layer, visit, caches, index_source, dense, gate))
    return records


def verify_weights(records: Sequence[SlotRecord], names: Iterable[str]) -> None:
    """Check layer kinds and gates by shard index name, skipping the next-token prediction layer."""
    needed = {f"{record.gate}.weight" for record in records if record.gate}
    for slot, record in enumerate(records):
        prefix = f"model.language_model.layers.{record.layer}"
        needed.add(f"{prefix}.mlp.{'up_proj' if record.dense else 'gate'}.weight")
        if record.index_source == slot:
            needed.add(f"{prefix}.self_attn.indexer.wk.weight")
    kinds = {re.sub(r"\d", "", name) for name in needed}
    stored = {name for name in names if re.sub(r"\d", "", name) in kinds}
    prediction = f"model.language_model.layers.{records[-1].layer + 1}."
    stored = {name for name in stored if not name.startswith(prediction)}
    if stored != needed:
        raise ValueError(f"{min(stored ^ needed)}: the slots and the shard index disagree")
