# SPDX-License-Identifier: Apache-2.0
"""Validate unsharded checkpoint metadata and account for each logical load."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from rl_engine.validation.fixtures.qwen3_6_checkpoint import FixtureError
from rl_engine.validation.fixtures.qwen3_6_layout import Shape

from .topology import ExpertFormat, HybridModelTopology
from .weight_mapping import (
    FUSED_GATE_UP_SHARDS,
    EngineName,
    ExclusionReason,
    LogicalTensorSpec,
    ShardId,
    build_weight_mapping,
    classify_excluded_hf_key,
)

_LAYER_NAME = re.compile(
    r"(?:model\.language_model|module\.module\.decoder|model)\.layers\.(\d+)\.(.+)"
)
_SGLANG_FULL_ATTENTION = frozenset(("qkv_proj", "o_proj", "q_norm", "k_norm"))
_DTYPE_ALIASES = {
    "bf16": "bfloat16",
    "f16": "float16",
    "fp16": "float16",
    "f32": "float32",
    "fp32": "float32",
}


def _normalize_dtype(name: str) -> str:
    name = name.lower().removeprefix("torch.")
    return _DTYPE_ALIASES.get(name, name)


class WeightLoadError(ValueError):
    """Invalid or incomplete checkpoint weight coverage."""


@dataclass(frozen=True)
class LoadPolicy:
    require_full_layers: bool = True
    allow_visual: bool = False
    allow_mtp: bool = False
    expert_format: ExpertFormat = "fused"
    sglang_fuse_shared_expert: bool = False
    enforce_dtype: bool = True
    expected_base_dtype: str = "bfloat16"


@dataclass(frozen=True)
class LoadReport:
    target_engine: EngineName
    loaded_count: int
    expected_count: int
    excluded_keys: Mapping[ExclusionReason, tuple[str, ...]]
    per_layer_loaded: Mapping[int, int]
    routed_expert_slots_loaded: Mapping[int, int]
    shared_expert_gates_loaded: tuple[int, ...]


@dataclass(frozen=True)
class _Part:
    rule: LogicalTensorSpec
    shape: Shape
    expert_id: int | None
    shard_id: ShardId | None


def _megatron_shard(rule: LogicalTensorSpec) -> ShardId | None:
    if rule.megatron_transform == "attn_qkv_interleave_with_gate":
        return rule.hf_name.rsplit(".", 2)[-2].removesuffix("_proj")
    if rule.megatron_transform == "chunk_gate_up":
        gate = rule.hf_name.endswith(".gate_proj.weight")
        if rule.role == "shared_expert":
            return 0 if gate else 1
        return "w1" if gate else "w3"
    return None


def _parts(rule: LogicalTensorSpec, engine: EngineName) -> tuple[_Part, ...]:
    if rule.role == "routed_expert" and rule.expert_id is None:
        experts, *shape = rule.hf_shape
        if rule.hf_name.endswith("gate_up_proj"):
            width, hidden = shape
            return tuple(
                _Part(rule, (width // 2, hidden), expert, shard)
                for expert in range(experts)
                for shard in FUSED_GATE_UP_SHARDS
            )
        down_shard = None if engine == "megatron" else "w2"
        return tuple(_Part(rule, tuple(shape), expert, down_shard) for expert in range(experts))
    shard = None
    if engine == "megatron":
        shard = _megatron_shard(rule)
    elif engine == "sglang":
        shard = rule.sglang_shard_id
    expert = rule.expert_id
    if rule.role == "shared_expert" and engine != "sglang":
        expert = None
    return (_Part(rule, rule.hf_shape, expert, shard),)


def _packed_shape(parts: Sequence[_Part], grouped: bool) -> Shape:
    if grouped:
        experts = Counter(part.expert_id for part in parts)
        first = parts[0]
        rows = sum(part.shape[0] for part in parts if part.expert_id == first.expert_id)
        return (len(experts), rows, *first.shape[1:])
    return (sum(part.shape[0] for part in parts), *parts[0].shape[1:])


class LoadExactlyOnceGuard:
    """Track complete loads of mapped physical names and their packed shards.

    SGLang fusion accepts mapped expert names and rejects standalone shared-expert
    weight keys to prevent duplicate loads.
    """

    def __init__(
        self,
        topology: HybridModelTopology,
        *,
        target_engine: EngineName,
        policy: LoadPolicy | None = None,
    ) -> None:
        self._topology = topology
        self._engine = target_engine
        self._policy = policy if policy is not None else LoadPolicy()
        self._expected_base_dtype = _normalize_dtype(self._policy.expected_base_dtype)
        if target_engine not in ("hf", "megatron", "sglang"):
            raise WeightLoadError(f"Unknown target engine {target_engine!r}")
        if self._policy.require_full_layers:
            try:
                topology.spec.validate_official()
            except FixtureError as error:
                raise WeightLoadError(str(error)) from error
            if tuple((layer.layer_idx, layer.kind) for layer in topology.layers) != tuple(
                enumerate(topology.spec.layer_types)
            ):
                raise WeightLoadError("The official topology requires all 40 layers in order")

        self._rules = build_weight_mapping(
            topology,
            expert_format=self._policy.expert_format,
            sglang_fuse_shared_expert=(
                target_engine == "sglang" and self._policy.sglang_fuse_shared_expert
            ),
        )
        groups: dict[str, list[_Part]] = defaultdict(list)
        self._expected_per_rule: dict[str, int] = {}
        for rule in self._rules:
            name = getattr(rule, f"{target_engine}_name")
            parts = _parts(rule, target_engine)
            groups[name].extend(parts)
            self._expected_per_rule[rule.logical_id] = len(parts)
        self._sources = dict(groups)
        self._grouped = {
            name
            for name, parts in groups.items()
            if (target_engine == "sglang" and name.endswith((".w13_weight", ".w2_weight")))
            or (parts[0].rule.role == "routed_expert" and parts[0].rule.expert_id is None)
        }
        self._source_shapes = {
            name: _packed_shape(parts, name in self._grouped) for name, parts in groups.items()
        }
        self._seen: set[_Part] = set()
        self._loaded_per_rule: Counter[str] = Counter()
        self._excluded: dict[ExclusionReason, dict[str, None]] = defaultdict(dict)

    def expected_source_shapes(self) -> dict[str, Shape]:
        """Return shapes when each source key contains its complete packed value."""
        return self._source_shapes.copy()

    def _unexpected(self, name: str) -> WeightLoadError:
        match = _LAYER_NAME.fullmatch(name)
        if match:
            index, path = match.groups()
            layer = int(index)
            if 0 <= layer < len(self._topology.layers):
                kind = self._topology.layer_kind(layer)
                linear = path.startswith(("linear_attn.", "self_attention.linear_attn."))
                full = path.startswith(
                    (
                        "self_attn.",
                        "self_attention.linear_qkv.",
                        "self_attention.linear_proj.",
                        "self_attention.q_layernorm.",
                        "self_attention.k_layernorm.",
                    )
                ) or (self._engine == "sglang" and path.split(".")[0] in _SGLANG_FULL_ATTENTION)
                if (linear and kind == "full_attention") or (full and kind == "linear_attention"):
                    return WeightLoadError(f"{name}: layer kind mismatch ({kind})")
                if (
                    self._engine == "sglang"
                    and self._policy.sglang_fuse_shared_expert
                    and path.startswith("mlp.shared_expert.")
                ):
                    return WeightLoadError(
                        f"{name}: shared expert double load: independent key conflicts with fusion"
                    )
        return WeightLoadError(f"{name}: unexpected tensor or expert/shard slot")

    def record(
        self,
        source_name: str,
        *,
        shape: Shape,
        dtype: str,
        expert_id: int | None = None,
        shard_id: ShardId | None = None,
    ) -> list[LogicalTensorSpec] | ExclusionReason:
        """Record a complete source value, or a selected expert and/or packed shard."""
        if (
            isinstance(expert_id, bool)
            or isinstance(shard_id, bool)
            or (isinstance(shard_id, tuple) and any(isinstance(slot, bool) for slot in shard_id))
        ):
            raise WeightLoadError(f"{source_name}: expert and shard IDs cannot be boolean")
        reason = classify_excluded_hf_key(source_name)
        if reason is not None:
            self._excluded[reason][source_name] = None
            if (reason == "visual" and not self._policy.allow_visual) or (
                reason == "mtp" and not self._policy.allow_mtp
            ):
                raise WeightLoadError(f"{source_name}: {reason} tensor excluded")
            return reason

        parts: Sequence[_Part] = self._sources.get(source_name, ())
        if expert_id is not None or shard_id is not None:
            parts = tuple(
                part
                for part in parts
                if (expert_id is None or expert_id == part.expert_id)
                and (shard_id is None or shard_id == part.shard_id)
            )
        if not parts:
            raise self._unexpected(source_name)
        expected_shape = (
            self._source_shapes[source_name]
            if expert_id is None and shard_id is None
            else _packed_shape(parts, source_name in self._grouped and expert_id is None)
        )
        if tuple(shape) != expected_shape:
            raise WeightLoadError(f"{source_name}: shape {tuple(shape)}; expected {expected_shape}")

        rules = list(dict.fromkeys(part.rule for part in parts))
        dtype = _normalize_dtype(dtype)
        for rule in rules:
            expected_dtype = rule.required_dtype
            if expected_dtype is None and self._policy.enforce_dtype:
                expected_dtype = self._expected_base_dtype
            if expected_dtype is not None and dtype != expected_dtype:
                raise WeightLoadError(f"{source_name}: dtype {dtype}; expected {expected_dtype}")
        for part in parts:
            if part in self._seen:
                raise WeightLoadError(
                    f"{source_name}: duplicate load of {part.rule.hf_name} "
                    f"(expert_id={part.expert_id}, shard_id={part.shard_id})"
                )
        self._seen.update(parts)
        self._loaded_per_rule.update(part.rule.logical_id for part in parts)
        return rules

    def finalize(self) -> LoadReport:
        missing = [
            rule.hf_name
            for rule in self._rules
            if self._loaded_per_rule[rule.logical_id] != self._expected_per_rule[rule.logical_id]
        ]
        if missing:
            raise WeightLoadError(
                f"missing {len(missing)} tensors: {', '.join(sorted(missing)[:5])}"
            )

        per_layer = Counter(rule.layer_idx for rule in self._rules if rule.layer_idx is not None)
        expert_slots: dict[int, set[int]] = defaultdict(set)
        for part in self._seen:
            if part.rule.role == "routed_expert":
                assert part.rule.layer_idx is not None and part.expert_id is not None
                expert_slots[part.rule.layer_idx].add(part.expert_id)
        shared_expert_gates = tuple(
            sorted(
                rule.layer_idx
                for rule in self._rules
                if rule.role == "shared_expert_gate" and rule.layer_idx is not None
            )
        )
        return LoadReport(
            target_engine=self._engine,
            loaded_count=len(self._loaded_per_rule),
            expected_count=len(self._rules),
            excluded_keys=MappingProxyType(
                {reason: tuple(keys) for reason, keys in self._excluded.items()}
            ),
            per_layer_loaded=MappingProxyType(dict(sorted(per_layer.items()))),
            routed_expert_slots_loaded=MappingProxyType(
                {layer: len(slots) for layer, slots in sorted(expert_slots.items())}
            ),
            shared_expert_gates_loaded=shared_expert_gates,
        )


def verify_checkpoint_mapping(
    tensor_meta: Mapping[str, tuple[Shape, str]],
    topology: HybridModelTopology,
    *,
    target_engine: EngineName = "hf",
    policy: LoadPolicy | None = None,
) -> LoadReport:
    """Validate a complete inventory. Use record directly for streaming shards."""
    guard = LoadExactlyOnceGuard(topology, target_engine=target_engine, policy=policy)
    for name, (shape, dtype) in tensor_meta.items():
        guard.record(name, shape=shape, dtype=dtype)
    return guard.finalize()
