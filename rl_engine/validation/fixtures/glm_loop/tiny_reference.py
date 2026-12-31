# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tiny CPU-only reference for the GLM-5.4 15-layer/19-slot loop topology.

RFC #1388 work item 04 (``capacity_and_fixture``). This reference keeps the
frozen 7 prelude + 4 loop x 2 visits + 4 coda = 19 slot topology but uses tiny
dimensions (hidden 64, 4 routed experts, 2 top-k, index_topk 8). It executes
deterministic stand-in attention and router operations and records a trace of
slot order, cache reads/writes, index-source selection, gate application,
expert IDs, and per-slot state hashes.

This module is deliberately not a numerical attention oracle (row 08) or a
numerical router reference (row 24/25): it validates fixture/remap/topology
contracts on CPU and exposes hook points for those later references.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch

from rl_engine.validation.fixtures.glm_loop import fixture
from rl_engine.validation.fixtures.glm_loop.fixture import (
    FixtureError,
    canonical_json,
    fixture_config,
    is_tiny_config,
    reference_slot_records,
    tensor_sha256,
    tensors_bitwise_equal,
    text_config,
    validate_fixture_config,
)

TINY_WEIGHTS_SEED = 20261224

AttentionHook = Callable[[Any, torch.Tensor, tuple[torch.Tensor, ...]], torch.Tensor]
RouterHook = Callable[[Any, torch.Tensor, torch.Tensor], torch.Tensor]


class TinyReferenceError(FixtureError):
    """Raised when tiny reference inputs, weights, or traces violate the contract."""


@dataclass(frozen=True)
class SlotContext:
    """Metadata passed to injectable attention and router stand-ins."""

    slot: int
    layer: int
    visit: int
    caches: tuple[int, ...]
    index_source: int
    indexer_ran: bool
    dense: bool
    config: Mapping[str, Any]
    weights: Mapping[str, torch.Tensor] | None = None


@dataclass
class TinyWeights:
    """Deterministic tiny CPU weights; physical layer weights are shared by visit."""

    config: dict[str, Any]
    seed: int
    embed: torch.Tensor
    lm_head: torch.Tensor
    final_norm: torch.Tensor
    layers: dict[int, dict[str, torch.Tensor]]
    gates: list[dict[str, torch.Tensor]]

    def for_layer(self, layer: int) -> dict[str, torch.Tensor]:
        if layer not in self.layers:
            raise TinyReferenceError(f"unknown physical layer {layer}")
        return self.layers[layer]

    def validate(self) -> None:
        validate_fixture_config(self.config)
        if not is_tiny_config(self.config):
            raise TinyReferenceError("TinyWeights requires the frozen tiny fixture config")
        tc = text_config(self.config)
        h = int(tc["hidden_size"])
        vocab = int(tc["vocab_size"])
        experts = int(tc["n_routed_experts"])
        layers = int(tc["num_hidden_layers"])
        cycles = int(tc["loop_cycles"])
        for name, tensor in (
            ("embed", self.embed),
            ("lm_head", self.lm_head),
            ("final_norm", self.final_norm),
        ):
            if not isinstance(tensor, torch.Tensor) or not bool(torch.isfinite(tensor).all()):
                raise TinyReferenceError(f"TinyWeights {name} must be a finite tensor")
        if tuple(self.embed.shape) != (vocab, h) or tuple(self.lm_head.shape) != (vocab, h):
            raise TinyReferenceError("TinyWeights embed/lm_head shapes mismatch")
        if tuple(self.final_norm.shape) != (h,):
            raise TinyReferenceError("TinyWeights final_norm shape mismatch")
        if set(self.layers) != set(range(layers)):
            raise TinyReferenceError("TinyWeights layer keys mismatch")
        mlp_types = list(tc["mlp_layer_types"])
        for layer in range(layers):
            weight = self.layers[layer]
            if tuple(weight["attn"].shape) != (h, h):
                raise TinyReferenceError(f"layer {layer} attention weight shape mismatch")
            if tuple(weight["norm"].shape) != (h,):
                raise TinyReferenceError(f"layer {layer} norm weight shape mismatch")
            if mlp_types[layer] == "dense":
                if tuple(weight["mlp"].shape) != (h, h):
                    raise TinyReferenceError(f"dense layer {layer} mlp weight shape mismatch")
            else:
                if tuple(weight["shared"].shape) != (h, h):
                    raise TinyReferenceError(f"sparse layer {layer} shared weight shape mismatch")
                if tuple(weight["router"].shape) != (experts, h):
                    raise TinyReferenceError(f"sparse layer {layer} router shape mismatch")
                if tuple(weight["experts"].shape) != (experts, h, h):
                    raise TinyReferenceError(f"sparse layer {layer} expert shape mismatch")
        if len(self.gates) != cycles:
            raise TinyReferenceError("TinyWeights gate count mismatch")
        for idx, gate in enumerate(self.gates):
            if tuple(gate["weight"].shape) != (1, h) or tuple(gate["bias"].shape) != (1,):
                raise TinyReferenceError(f"gate {idx} shape mismatch")


def _seed_for(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}:tiny_reference:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _randn(seed: int, name: str, shape: tuple[int, ...], scale: float = 1.0) -> torch.Tensor:
    # Reuse the dispatch-independent fixture generator (torch.rand + erfinv)
    # so tiny reference weights are byte-identical across ATEN_CPU_CAPABILITY.
    out = fixture.generate_normal_fp32(shape, seed=_seed_for(seed, name))
    if scale != 1.0:
        out.mul_(float(scale))
    if not bool(torch.isfinite(out).all()):
        raise TinyReferenceError(f"non-finite stand-in weights generated for {name}")
    return out


def make_tiny_weights(
    config: Mapping[str, Any] | None = None, *, seed: int = TINY_WEIGHTS_SEED
) -> TinyWeights:
    """Build deterministic tiny stand-in weights (float32, CPU-only)."""
    cfg = fixture_config(tiny=True, format="bf16") if config is None else dict(config)
    validate_fixture_config(cfg)
    if not is_tiny_config(cfg):
        raise TinyReferenceError(
            "tiny reference requires the frozen tiny fixture config "
            "(hidden_size=64, vocab_size=128, n_routed_experts=4)"
        )
    tc = text_config(cfg)
    h = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    experts = int(tc["n_routed_experts"])
    layers = int(tc["num_hidden_layers"])
    cycles = int(tc["loop_cycles"])
    mlp_types = list(tc["mlp_layer_types"])
    inv_sqrt_h = 1.0 / (float(h) ** 0.5)
    embed = _randn(seed, "embed", (vocab, h), inv_sqrt_h)
    lm_head = _randn(seed, "lm_head", (vocab, h), inv_sqrt_h)
    final_norm = 1.0 + 0.1 * _randn(seed, "final_norm", (h,))
    layer_weights: dict[int, dict[str, torch.Tensor]] = {}
    for layer in range(layers):
        weights: dict[str, torch.Tensor] = {
            "attn": _randn(seed, f"layers.{layer}.attn", (h, h), inv_sqrt_h),
            "norm": 1.0 + 0.1 * _randn(seed, f"layers.{layer}.norm", (h,)),
        }
        if mlp_types[layer] == "dense":
            weights["mlp"] = _randn(seed, f"layers.{layer}.mlp", (h, h), inv_sqrt_h)
        else:
            weights["shared"] = _randn(seed, f"layers.{layer}.shared", (h, h), inv_sqrt_h)
            weights["router"] = _randn(seed, f"layers.{layer}.router", (experts, h), inv_sqrt_h)
            weights["experts"] = _randn(
                seed, f"layers.{layer}.experts", (experts, h, h), inv_sqrt_h
            )
        layer_weights[layer] = weights
    gates = [
        {
            "weight": _randn(seed, f"gates.{cycle}.weight", (1, h), inv_sqrt_h),
            "bias": torch.zeros((1,), dtype=torch.float32),
        }
        for cycle in range(cycles)
    ]
    weights_obj = TinyWeights(
        config=json.loads(canonical_json(cfg)),
        seed=int(seed),
        embed=embed,
        lm_head=lm_head,
        final_norm=final_norm,
        layers=layer_weights,
        gates=gates,
    )
    weights_obj.validate()
    return weights_obj


def validate_expert_ids(
    ids: Any, n_experts: int, *, context: str = "expert ids"
) -> tuple[tuple[int, ...], ...]:
    """Validate per-token top-k expert IDs: integer, in range, unique per token."""
    n_experts = int(n_experts)
    if n_experts <= 0:
        raise TinyReferenceError("n_experts must be positive")
    if isinstance(ids, torch.Tensor):
        if ids.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TinyReferenceError(f"{context}: ids tensor must have integer dtype")
        if ids.ndim != 2:
            raise TinyReferenceError(f"{context}: ids tensor must be 2D [tokens, top_k]")
        rows_raw = ids.tolist()
    else:
        try:
            rows_raw = list(ids)
        except TypeError as exc:
            raise TinyReferenceError(f"{context}: ids must be a sequence of expert ids") from exc
        if rows_raw and isinstance(rows_raw[0], int) and not isinstance(rows_raw[0], bool):
            rows_raw = [rows_raw]
    if not rows_raw:
        raise TinyReferenceError(f"{context}: ids must not be empty")
    rows: list[tuple[int, ...]] = []
    for row_idx, row in enumerate(rows_raw):
        if isinstance(row, (str, bytes)):
            raise TinyReferenceError(f"{context}: token {row_idx} must be a sequence of expert ids")
        try:
            values = list(row)
        except TypeError as exc:
            raise TinyReferenceError(
                f"{context}: token {row_idx} must be a sequence of expert ids"
            ) from exc
        if not values:
            raise TinyReferenceError(f"{context}: token {row_idx} has no expert ids")
        parsed: list[int] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TinyReferenceError(
                    f"{context}: token {row_idx} has non-integer expert id {value!r}"
                )
            if value < 0 or value >= n_experts:
                raise TinyReferenceError(
                    f"{context}: expert id {value} out of range [0, {n_experts})"
                )
            parsed.append(value)
        if len(set(parsed)) != len(parsed):
            raise TinyReferenceError(
                f"{context}: duplicate expert ids for token {row_idx}: {parsed}"
            )
        rows.append(tuple(parsed))
    return tuple(rows)


@dataclass(frozen=True)
class SlotTrace:
    slot: int
    layer: int
    visit: int
    cache_keys: tuple[int, ...]
    index_source_slot: int
    indexer_ran: bool
    expert_ids: tuple[tuple[int, ...], ...] | None
    gate: str | None
    weight_key: str
    topk_selection: tuple[int, ...] | None
    input_hash: str
    output_hash: str


@dataclass
class TinyTrace:
    config: dict[str, Any]
    slots: tuple[SlotTrace, ...]
    routing_streams: dict[int, dict[int, tuple[tuple[int, ...], ...]]]
    logits: torch.Tensor
    input_ids: tuple[int, ...]
    weight_seed: int
    output_hash: str

    def validate(self) -> None:
        validate_tiny_trace(self)

    def summary(self) -> dict[str, Any]:
        return {
            "slots": [
                {
                    "slot": s.slot,
                    "layer": s.layer,
                    "visit": s.visit,
                    "cache_keys": list(s.cache_keys),
                    "index_source_slot": s.index_source_slot,
                    "indexer_ran": s.indexer_ran,
                    "expert_ids": (
                        [list(row) for row in s.expert_ids] if s.expert_ids is not None else None
                    ),
                    "gate": s.gate,
                    "weight_key": s.weight_key,
                    "input_hash": s.input_hash,
                    "output_hash": s.output_hash,
                }
                for s in self.slots
            ],
            "output_hash": self.output_hash,
            "weight_seed": self.weight_seed,
        }


def _default_attention(
    ctx: SlotContext, hidden: torch.Tensor, banks: tuple[torch.Tensor, ...], layer_weights: dict
) -> torch.Tensor:
    del ctx
    mean_bank = torch.stack(banks, dim=0).mean(dim=0)
    return torch.tanh((hidden + mean_bank) @ layer_weights["attn"])


def _parse_gate_cycle(gate_name: str) -> int:
    try:
        return int(gate_name.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise TinyReferenceError(f"invalid loop gate name {gate_name!r}") from exc


def tiny_reference_forward(
    input_ids: torch.Tensor | Sequence[int],
    weights: TinyWeights | None = None,
    *,
    attention: AttentionHook | None = None,
    router: RouterHook | None = None,
    config: Mapping[str, Any] | None = None,
    weights_seed: int = TINY_WEIGHTS_SEED,
) -> TinyTrace:
    """Execute the 19-slot tiny topology and return a validated trace.

    ``attention(ctx, hidden, banks) -> Tensor[T, H]`` and
    ``router(ctx, hidden, gate_weight) -> Tensor[T, top_k]`` are optional hooks;
    defaults are deterministic stand-ins that only exercise slot ordering,
    cache reads/writes, index-source reuse, gates, and expert-ID routing.
    """
    if config is None:
        if weights is not None:
            config = weights.config
        else:
            config = fixture_config(tiny=True, format="bf16")
    cfg = dict(config)
    validate_fixture_config(cfg)
    if not is_tiny_config(cfg):
        raise TinyReferenceError(
            "tiny reference requires the frozen tiny fixture config "
            "(hidden_size=64, vocab_size=128, n_routed_experts=4)"
        )
    tc = text_config(cfg)
    h = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    n_experts = int(tc["n_routed_experts"])
    top_k = int(tc["num_experts_per_tok"])
    cycles = int(tc["loop_cycles"])
    index_topk = int(tc["index_topk"])
    mlp_types = list(tc["mlp_layer_types"])
    indexer_types = list(tc["indexer_types"])

    if weights is None:
        weights_obj = make_tiny_weights(cfg, seed=weights_seed)
    else:
        weights_obj = weights
        weights_obj.validate()
        if canonical_json(weights_obj.config) != canonical_json(cfg):
            raise TinyReferenceError("weights config does not match tiny reference config")

    if not isinstance(input_ids, torch.Tensor):
        if isinstance(input_ids, (str, bytes)):
            raise TinyReferenceError("input_ids must be a tensor or sequence of token ids")
        try:
            sequence = list(input_ids)
        except TypeError as exc:
            raise TinyReferenceError("input_ids must be a tensor or sequence of token ids") from exc
        validated_sequence: list[int] = []
        for index, value in enumerate(sequence):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TinyReferenceError(
                    f"input_ids[{index}] must be an integer token id, got {value!r}"
                )
            if value < 0 or value >= vocab:
                raise TinyReferenceError(f"input_ids must be in [0, {vocab})")
            validated_sequence.append(value)
        if not validated_sequence:
            raise TinyReferenceError("input_ids must be a non-empty 1D token sequence")
        ids_tensor = torch.tensor(validated_sequence, dtype=torch.long)
    else:
        ids_tensor = input_ids
    if not isinstance(ids_tensor, torch.Tensor):
        raise TinyReferenceError("input_ids must be a tensor or sequence of token ids")
    if ids_tensor.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TinyReferenceError("input_ids must have an integer dtype")
    if ids_tensor.ndim != 1 or ids_tensor.numel() == 0:
        raise TinyReferenceError("input_ids must be a non-empty 1D token sequence")
    ids_cpu = ids_tensor.to(device="cpu", dtype=torch.long).contiguous()
    if int(ids_cpu.min()) < 0 or int(ids_cpu.max()) >= vocab:
        raise TinyReferenceError(f"input_ids must be in [0, {vocab})")
    token_ids = tuple(int(v) for v in ids_cpu.tolist())
    tokens = len(token_ids)

    records = reference_slot_records(cfg)
    fixture.validate_slot_records(records, cfg)

    hidden = weights_obj.embed[ids_cpu].clone()  # [T, H]
    cache_banks: dict[int, torch.Tensor] = {}
    selections: dict[int, tuple[int, ...]] = {}
    routing_streams: dict[int, dict[int, tuple[tuple[int, ...], ...]]] = {
        visit: {} for visit in range(cycles)
    }
    gates_order: list[str] = []
    slot_traces: list[SlotTrace] = []

    for record in records:
        layer_weights = weights_obj.for_layer(record.layer)
        weight_key = f"layer.{record.layer}"
        input_hash = tensor_sha256(hidden)
        h_norm = hidden * layer_weights["norm"]
        if record.slot in cache_banks:
            raise TinyReferenceError(f"slot {record.slot} cache bank already exists")
        cache_banks[record.slot] = h_norm
        cache_keys = tuple(int(c) for c in record.caches)
        try:
            banks = tuple(cache_banks[key] for key in cache_keys)
        except KeyError as exc:
            raise TinyReferenceError(
                f"slot {record.slot} reads missing cache key {exc.args[0]}"
            ) from exc

        full_indexer = indexer_types[record.layer] == "full"
        indexer_ran = record.visit == 0 and full_indexer
        if indexer_ran:
            scores = h_norm.sum(dim=-1)
            k = min(index_topk, tokens)
            idx = torch.topk(scores, k).indices.sort().values
            selection = tuple(int(v) for v in idx.tolist())
            selections[record.slot] = selection
            topk_selection: tuple[int, ...] | None = selection
        else:
            if record.index_source not in selections:
                raise TinyReferenceError(
                    f"slot {record.slot}: index_source {record.index_source} has no "
                    "first-visit top-k selection (indexer must not rerun on visit1)"
                )
            topk_selection = selections[record.index_source]

        ctx = SlotContext(
            slot=record.slot,
            layer=record.layer,
            visit=record.visit,
            caches=cache_keys,
            index_source=record.index_source,
            indexer_ran=indexer_ran,
            dense=record.dense,
            config=cfg,
            weights=layer_weights,
        )
        if attention is not None:
            attn_out = attention(ctx, h_norm, banks)
        else:
            attn_out = _default_attention(ctx, h_norm, banks, layer_weights)
        if not isinstance(attn_out, torch.Tensor) or tuple(attn_out.shape) != (tokens, h):
            raise TinyReferenceError(
                f"slot {record.slot} attention hook returned invalid output; "
                f"expected tensor shape {(tokens, h)}"
            )
        if not bool(torch.isfinite(attn_out).all()):
            raise TinyReferenceError(f"slot {record.slot} attention output is non-finite")
        hidden = hidden + attn_out

        expert_ids: tuple[tuple[int, ...], ...] | None = None
        if record.dense:
            mlp_out = torch.tanh(hidden @ layer_weights["mlp"])
            hidden = hidden + mlp_out
        else:
            gate_weight = layer_weights["router"]
            if router is not None:
                ids = router(ctx, hidden, gate_weight)
                if not isinstance(ids, torch.Tensor):
                    raise TinyReferenceError("router hook must return a torch.Tensor")
            else:
                logits_r = hidden @ gate_weight.T
                ids = torch.topk(logits_r, top_k, dim=-1).indices
                ids = torch.sort(ids, dim=-1).values
            if ids.ndim != 2 or int(ids.shape[0]) != tokens or int(ids.shape[1]) != top_k:
                raise TinyReferenceError(
                    f"slot {record.slot} router ids must have shape {(tokens, top_k)}, "
                    f"got {tuple(ids.shape)}"
                )
            expert_ids = validate_expert_ids(
                ids, n_experts, context=f"slot {record.slot} expert ids"
            )
            ids_t = torch.tensor(expert_ids, dtype=torch.long)
            logits_r = hidden @ gate_weight.T
            selected_scores = torch.sigmoid(torch.gather(logits_r, 1, ids_t))
            weights_norm = selected_scores / selected_scores.sum(dim=-1, keepdim=True)
            all_experts = torch.einsum("th,ehd->ted", hidden, layer_weights["experts"])
            selected = torch.gather(
                all_experts,
                1,
                ids_t.unsqueeze(-1).expand(-1, -1, h),
            )
            routed_out = (selected * weights_norm.unsqueeze(-1)).sum(dim=1)
            shared_out = torch.tanh(hidden @ layer_weights["shared"])
            hidden = hidden + torch.tanh(routed_out) + shared_out
            if record.layer in routing_streams[record.visit]:
                raise TinyReferenceError(
                    f"duplicate routing stream entry for visit {record.visit} layer {record.layer}"
                )
            routing_streams[record.visit][record.layer] = expert_ids

        if record.gate is not None:
            cycle = _parse_gate_cycle(record.gate)
            if not (0 <= cycle < len(weights_obj.gates)):
                raise TinyReferenceError(f"gate cycle {cycle} out of range")
            gate_params = weights_obj.gates[cycle]
            gate_value = torch.sigmoid(hidden @ gate_params["weight"].T + gate_params["bias"])
            hidden = hidden * gate_value
            gates_order.append(record.gate)

        output_hash = tensor_sha256(hidden)
        slot_traces.append(
            SlotTrace(
                slot=record.slot,
                layer=record.layer,
                visit=record.visit,
                cache_keys=cache_keys,
                index_source_slot=record.index_source,
                indexer_ran=indexer_ran,
                expert_ids=expert_ids,
                gate=record.gate,
                weight_key=weight_key,
                topk_selection=topk_selection,
                input_hash=input_hash,
                output_hash=output_hash,
            )
        )

    if mlp_types and len(gates_order) != cycles:
        raise TinyReferenceError(f"expected {cycles} gate applications, got {len(gates_order)}")
    hidden = hidden * weights_obj.final_norm
    logits = hidden @ weights_obj.lm_head.T
    if tuple(logits.shape) != (tokens, vocab) or not bool(torch.isfinite(logits).all()):
        raise TinyReferenceError("tiny reference logits are invalid or non-finite")
    trace = TinyTrace(
        config=json.loads(canonical_json(cfg)),
        slots=tuple(slot_traces),
        routing_streams=routing_streams,
        logits=logits.detach().clone(),
        input_ids=token_ids,
        weight_seed=int(weights_obj.seed),
        output_hash=tensor_sha256(logits),
    )
    validate_tiny_trace(trace)
    return trace


def validate_tiny_trace(trace: TinyTrace) -> None:
    """Validate all topology/remap/cache/index-source/expert-ID/gate invariants."""
    if not isinstance(trace, TinyTrace):
        raise TinyReferenceError("expected a TinyTrace")
    config = trace.config
    validate_fixture_config(config)
    if not is_tiny_config(config):
        raise TinyReferenceError("trace config must be the frozen tiny fixture config")
    tc = text_config(config)
    h = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    n_experts = int(tc["n_routed_experts"])
    top_k = int(tc["num_experts_per_tok"])
    cycles = int(tc["loop_cycles"])
    index_topk = int(tc["index_topk"])
    prelude = int(tc["loop_prelude_layers"])
    loop_layers = int(tc["loop_layers"])
    coda = int(tc["loop_coda_layers"])
    indexer_types = list(tc["indexer_types"])
    expected_records = reference_slot_records(config)
    n_slots = len(expected_records)
    tokens = len(trace.input_ids)
    if tokens == 0:
        raise TinyReferenceError("trace input_ids must not be empty")
    for token in trace.input_ids:
        if isinstance(token, bool) or not isinstance(token, int) or not (0 <= token < vocab):
            raise TinyReferenceError(f"trace input token id out of range: {token!r}")
    if len(trace.slots) != n_slots:
        raise TinyReferenceError(f"trace has {len(trace.slots)} slots, expected {n_slots}")
    if not isinstance(trace.logits, torch.Tensor) or tuple(trace.logits.shape) != (
        tokens,
        vocab,
    ):
        raise TinyReferenceError("trace logits shape mismatch")
    if not bool(torch.isfinite(trace.logits).all()):
        raise TinyReferenceError("trace logits contain non-finite values")
    if trace.output_hash != tensor_sha256(trace.logits):
        raise TinyReferenceError("trace output_hash does not match logits")

    visit1_slots = {
        prelude + visit * loop_layers + i for visit in range(1, cycles) for i in range(loop_layers)
    }
    coda_start_slot = prelude + loop_layers * cycles
    first_visit_slot_by_layer = {r.layer: r.slot for r in expected_records if r.visit == 0}
    cache_union: set[int] = set()
    selections: dict[int, tuple[int, ...]] = {}
    gate_events: list[tuple[int, str]] = []
    routing_expected: dict[int, dict[int, tuple[tuple[int, ...], ...]]] = {
        visit: {} for visit in range(cycles)
    }
    weight_keys: dict[int, str] = {}

    for trace_slot, record in zip(trace.slots, expected_records, strict=True):
        if trace_slot.slot != record.slot:
            raise TinyReferenceError(
                f"slot order mismatch at position {record.slot}: trace slot {trace_slot.slot}"
            )
        if (
            trace_slot.layer != record.layer
            or trace_slot.visit != record.visit
            or tuple(trace_slot.cache_keys) != tuple(record.caches)
            or trace_slot.index_source_slot != record.index_source
            or trace_slot.gate != record.gate
        ):
            raise TinyReferenceError(
                f"slot {record.slot} metadata mismatch: expected "
                f"(layer={record.layer}, visit={record.visit}, caches={record.caches}, "
                f"index_source={record.index_source}, gate={record.gate!r}) got "
                f"(layer={trace_slot.layer}, visit={trace_slot.visit}, "
                f"caches={trace_slot.cache_keys}, "
                f"index_source={trace_slot.index_source_slot}, gate={trace_slot.gate!r})"
            )
        expected_weight_key = f"layer.{record.layer}"
        if trace_slot.weight_key != expected_weight_key:
            raise TinyReferenceError(
                f"slot {record.slot} weight_key {trace_slot.weight_key!r} != "
                f"{expected_weight_key!r}"
            )
        if record.layer in weight_keys and weight_keys[record.layer] != trace_slot.weight_key:
            raise TinyReferenceError(
                f"layer {record.layer} visits do not share the same weight object key"
            )
        weight_keys[record.layer] = trace_slot.weight_key

        full_indexer = indexer_types[record.layer] == "full"
        expected_ran = record.visit == 0 and full_indexer
        if trace_slot.indexer_ran != expected_ran:
            raise TinyReferenceError(
                f"slot {record.slot} indexer_ran={trace_slot.indexer_ran}, expected {expected_ran}"
            )
        if record.visit > 0:
            first_record = next(
                r for r in expected_records if r.layer == record.layer and r.visit == 0
            )
            if trace_slot.index_source_slot == record.slot:
                raise TinyReferenceError(
                    f"visit1 slot {record.slot} must not reuse its own slot as index_source"
                )
            if trace_slot.index_source_slot != first_record.index_source:
                raise TinyReferenceError(
                    f"visit1 slot {record.slot} index_source "
                    f"{trace_slot.index_source_slot} != paired first-visit "
                    f"{first_record.index_source}"
                )
        if (
            record.visit == 0
            and record.slot >= coda_start_slot
            and not full_indexer
            and trace_slot.index_source_slot in visit1_slots
        ):
            raise TinyReferenceError(
                f"coda slot {record.slot} must use the first-visit index source, not "
                f"visit1 slot {trace_slot.index_source_slot}"
            )

        if expected_ran:
            if trace_slot.topk_selection is None:
                raise TinyReferenceError(
                    f"producer slot {record.slot} did not record a top-k selection"
                )
            selection = tuple(trace_slot.topk_selection)
            expected_len = min(index_topk, tokens)
            if len(selection) != expected_len or len(set(selection)) != len(selection):
                raise TinyReferenceError(f"slot {record.slot} top-k selection invalid: {selection}")
            if any(
                isinstance(v, bool) or not isinstance(v, int) or not (0 <= v < tokens)
                for v in selection
            ):
                raise TinyReferenceError(f"slot {record.slot} top-k selection out of range")
            selections[record.slot] = selection
        else:
            source = trace_slot.index_source_slot
            if source not in selections:
                raise TinyReferenceError(
                    f"slot {record.slot} index_source {source} has no prior selection"
                )
            if source >= record.slot:
                raise TinyReferenceError(
                    f"slot {record.slot} index_source {source} must precede the slot"
                )
            if source in visit1_slots:
                raise TinyReferenceError(
                    f"slot {record.slot} index_source {source} must be a first-visit slot"
                )
            if (
                trace_slot.topk_selection is None
                or tuple(trace_slot.topk_selection) != selections[source]
            ):
                raise TinyReferenceError(
                    f"slot {record.slot} top-k selection does not reuse index_source slot {source}"
                )

        cache_union.update(trace_slot.cache_keys)
        if record.slot not in trace_slot.cache_keys:
            raise TinyReferenceError(f"slot {record.slot} does not own its cache key")

        if record.dense:
            if trace_slot.expert_ids is not None:
                raise TinyReferenceError(f"dense slot {record.slot} must not record expert ids")
        else:
            if trace_slot.expert_ids is None:
                raise TinyReferenceError(f"MoE slot {record.slot} missing expert ids")
            rows = validate_expert_ids(
                trace_slot.expert_ids,
                n_experts,
                context=f"slot {record.slot} expert ids",
            )
            if len(rows) != tokens or any(len(row) != top_k for row in rows):
                raise TinyReferenceError(
                    f"slot {record.slot} expert ids shape must be {tokens}x{top_k}"
                )
            if record.visit not in routing_streams_expected_visits(cycles):
                raise TinyReferenceError(f"slot {record.slot} invalid visit {record.visit}")
            if record.layer in routing_expected[record.visit]:
                raise TinyReferenceError(
                    f"duplicate MoE routing for visit {record.visit} layer {record.layer}"
                )
            routing_expected[record.visit][record.layer] = rows

        if trace_slot.gate is not None:
            gate_events.append((record.slot, trace_slot.gate))

        for hash_name, digest in (
            ("input_hash", trace_slot.input_hash),
            ("output_hash", trace_slot.output_hash),
        ):
            if not isinstance(digest, str) or len(digest) != 64:
                raise TinyReferenceError(
                    f"slot {record.slot} {hash_name} is not a sha256 hex digest"
                )

    if cache_union != set(range(n_slots)):
        raise TinyReferenceError(
            f"cache keys must cover slots 0..{n_slots - 1}, got {sorted(cache_union)}"
        )
    if trace.routing_streams is None:
        raise TinyReferenceError("trace routing_streams is missing")
    if set(trace.routing_streams) != set(routing_expected):
        raise TinyReferenceError(
            f"routing stream visits {sorted(trace.routing_streams)} != {sorted(routing_expected)}"
        )
    if len(routing_expected) > 1:
        stream_objects = [id(trace.routing_streams[v]) for v in sorted(trace.routing_streams)]
        if len(set(stream_objects)) != len(stream_objects):
            raise TinyReferenceError("visit routing streams must be independent objects")
    for visit, expected_stream in routing_expected.items():
        actual = trace.routing_streams[visit]
        if not isinstance(actual, Mapping):
            raise TinyReferenceError(f"routing stream visit {visit} is not a mapping")
        if set(actual) != set(expected_stream):
            raise TinyReferenceError(
                f"routing stream visit {visit} layers {sorted(actual)} != {sorted(expected_stream)}"
            )
        for layer, rows in expected_stream.items():
            actual_rows = actual[layer]
            normalized = validate_expert_ids(
                actual_rows,
                n_experts,
                context=f"routing stream visit {visit} layer {layer}",
            )
            if len(normalized) != len(rows) or any(len(row) != top_k for row in normalized):
                raise TinyReferenceError(
                    f"routing stream visit {visit} layer {layer} shape must be {tokens}x{top_k}"
                )
            if normalized != rows:
                raise TinyReferenceError(
                    f"routing stream visit {visit} layer {layer} disagrees with slot "
                    "expert ids (visit streams must not be swapped)"
                )
    expected_gates = [(r.slot, r.gate) for r in expected_records if r.gate is not None]
    if gate_events != expected_gates:
        raise TinyReferenceError(f"gate events {gate_events} != expected {expected_gates}")
    if len(gate_events) != len(set(gate_events)):
        raise TinyReferenceError(f"duplicate gate events: {gate_events}")
    # Visit1 stream must exist independently for loop MoE layers.
    for visit in range(1, cycles):
        if not routing_expected[visit]:
            raise TinyReferenceError(f"visit {visit} routing stream is empty")
    if not isinstance(trace.weight_seed, int) or isinstance(trace.weight_seed, bool):
        raise TinyReferenceError("trace weight_seed must be an integer")
    del h, prelude, coda, first_visit_slot_by_layer


def routing_streams_expected_visits(cycles: int) -> set[int]:
    return set(range(int(cycles)))


def tiny_traces_equal(a: TinyTrace, b: TinyTrace) -> bool:
    """Bitwise/logical trace equality for determinism tests."""
    if a.input_ids != b.input_ids or a.weight_seed != b.weight_seed:
        return False
    if a.output_hash != b.output_hash or a.slots != b.slots:
        return False
    if a.routing_streams != b.routing_streams:
        return False
    if not tensors_bitwise_equal(a.logits, b.logits):
        return False
    return canonical_json(a.config) == canonical_json(b.config)
