# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pure-CPU capacity and topology planning validator for Miles on Qwen3.6."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
INT64_MAX = (1 << 63) - 1
MAX_REASONABLE_RANKS = 4096

TASK1_MODEL_MANIFEST_PATH = "configs/models/qwen3_6_35b_a3b.json"
TASK1_MODEL_MANIFEST_ID = "qwen3_6_35b_a3b_text_v1"
TASK1_MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
TASK1_MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
TASK3_HARDWARE_MANIFEST_PATH = "configs/hardware/qwen3_6_miles_h100.json"
TASK3_HARDWARE_MANIFEST_ID = "qwen3_6_miles_h100"
TASK3_H100_GPU_MODEL = "NVIDIA H100 80GB HBM3"
TASK5_ORDINARY_PROFILE_PATH = (
    "configs/integrations/orchestrators/miles/qwen3_6_hopper_bf16_ordinary.json"
)
TASK5_ORDINARY_PROFILE_ID = "miles_qwen3_6_hopper_bf16_ordinary"
TASK5_MTP_PROFILE_PATH = "configs/integrations/orchestrators/miles/qwen3_6_hopper_mtp_upstream.json"
TASK5_MTP_PROFILE_ID = "miles_qwen3_6_hopper_mtp_upstream"
TASK5_PR_REF = "#1269"

DTYPE_BYTES: dict[str, int] = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int8": 1,
    "uint8": 1,
}

DEVICE_UNIT_BYTES: dict[str, int] = {
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KiB": 1024,
    "MiB": 1024**2,
    "GiB": 1024**3,
    "TiB": 1024**4,
}

DEVICE_MEMORY_COMPONENTS: tuple[str, ...] = (
    "train_weights_bytes",
    "rollout_weights_bytes",
    "gradients_bytes",
    "master_params_bytes",
    "optimizer_states_bytes",
    "kv_cache_bytes",
    "gdn_recurrent_state_bytes",
    "gdn_conv_state_bytes",
    "activations_bytes",
    "comm_buffers_bytes",
    "graph_capture_buffers_bytes",
    "phase_temp_buffers_bytes",
)

HOST_MEMORY_COMPONENTS: tuple[str, ...] = (
    "cpu_optimizer_offload_bytes",
    "host_resident_weights_bytes",
    "transfer_staging_buffers_bytes",
    "process_overhead_bytes",
)

PARALLEL_GROUP_KEYS: tuple[str, ...] = ("tp", "pp", "cp", "ep", "etp", "sp", "dp")
VALID_ROLES = frozenset({"training", "rollout"})
VALID_PLACEMENT_MODES = frozenset(
    {"colocated_time_multiplexed", "colocated_concurrent", "disaggregated"}
)
VALID_MEASUREMENT_STATUSES = frozenset({"pending", "measured"})
VALID_KV_SHARD_SOURCES = frozenset({"attention_tp", "replicated", "explicit_per_rank"})
VALID_PURPOSES = frozenset({"planning", "lower_bound_overflow_proof"})
VALID_HW_REF_STATUSES = frozenset({"task3_single_h100_reference", "independent_planning_target"})
VALID_PROVISIONING_STATUSES = frozenset({"pending", "provisioned"})

REQUIRED_MULTI_NODE_NETWORK_FIELDS: tuple[str, ...] = (
    "nic",
    "fabric",
    "transport",
    "software_version",
    "driver_version",
)
_MEASUREMENT_KEYS = frozenset(
    {
        "status",
        "rank_peaks",
        "host_peaks",
        "command",
        "collection_method",
        "evidence_refs",
        "run_identity",
    }
)
_RANK_PEAK_KEYS = frozenset(
    {
        "node_id",
        "role",
        "local_rank",
        "device_id",
        "allocated_peak_bytes",
        "reserved_peak_bytes",
    }
)
_HOST_PEAK_KEYS = frozenset({"node_id", "host_peak_bytes"})
_RUN_IDENTITY_KEYS = frozenset(
    {
        "model_manifest_id",
        "model_id",
        "model_revision",
        "hardware_identity",
        "software_stack",
    }
)
_DEVICE_KEYS = frozenset(DEVICE_MEMORY_COMPONENTS)
_HOST_KEYS = frozenset(HOST_MEMORY_COMPONENTS)
_PHASE_KEYS = frozenset(
    {
        "name",
        "role",
        "lifecycle_window",
        "buffer_lifetime",
        "shared_buffer_with",
        "node_shared_host",
        "shared_resource_id",
        "has_unknown_workspace",
        "device",
        "allocator_overhead_bytes",
        "host",
        "host_overhead_bytes",
    }
)
_UNPROVISIONED_PLACEHOLDER_RE = re.compile(
    r"\b(?:tbd|planned|pending|unprovisioned|unknown|n/a|todo|tba)\b",
    re.IGNORECASE,
)
_HARDWARE_IDENTITY_RE = re.compile(r"^(\d+)x(\d+)\s+(.+)$")
TASK3_H100_CANONICAL_BYTES = 80_000_000_000
_REQUIRED_PHASE_OVERHEAD_KEYS = frozenset(
    {
        "activations_bytes",
        "comm_buffers_bytes",
        "graph_capture_buffers_bytes",
        "phase_temp_buffers_bytes",
        "allocator_overhead_bytes",
        "host_resident_weights_bytes",
        "transfer_staging_buffers_bytes",
        "process_overhead_bytes",
        "host_overhead_bytes",
    }
)
_OPTIONAL_PHASE_OVERHEAD_KEYS = frozenset({"has_unknown_workspace"})
_ALLOWED_PHASE_OVERHEAD_KEYS = _REQUIRED_PHASE_OVERHEAD_KEYS | _OPTIONAL_PHASE_OVERHEAD_KEYS
_TP_REPLICATED_SUFFIXES: tuple[str, ...] = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".mlp.gate.weight",
    ".mlp.shared_expert_gate.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".linear_attn.norm.weight",
)

_REQUIRED_COMMON_SCENARIO_KEYS: tuple[str, ...] = (
    "scenario_id",
    "description",
    "ordinary_baseline_eligible",
    "mtp",
    "device_model",
    "device_memory_capacity",
    "device_memory_unit",
    "host_memory_capacity_bytes",
    "node_count",
    "devices_per_node",
    "headroom",
    "phase_overlap",
    "placement",
    "parallelism",
    "kv_replication",
    "gdn_sharding",
    "workload",
    "network",
    "measurement",
)


def require_exact_int(
    value: Any,
    *,
    field: str,
    minimum: int = 0,
    maximum: int | None = INT64_MAX,
) -> int:
    """Validate that value is an exact Python int (not bool/float/str) in bounds."""
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{field} must be an exact int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise OverflowError(f"{field} exceeds maximum {maximum}, got {value}")
    return value


def _require_optional_exact_int(
    value: Any,
    *,
    field: str,
    minimum: int = 0,
    maximum: int | None = INT64_MAX,
) -> int | None:
    if value is None:
        return None
    return require_exact_int(value, field=field, minimum=minimum, maximum=maximum)


def _require_bool(value: Any, *, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be a bool, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _reject_extra_keys(mapping: Mapping[str, Any], allowed: frozenset[str], *, ctx: str) -> None:
    extra = sorted(set(mapping.keys()) - allowed)
    if extra:
        raise ValueError(f"{ctx} has unexpected keys: {extra}")


def _checked_add(left: int, right: int, *, field: str) -> int:
    a = require_exact_int(left, field=f"{field}.left", minimum=0)
    b = require_exact_int(right, field=f"{field}.right", minimum=0)
    total = a + b
    if total > INT64_MAX:
        raise OverflowError(f"{field} exceeds INT64_MAX ({INT64_MAX})")
    return total


def _checked_sum(values: Sequence[int], *, field: str) -> int:
    total = 0
    for idx, val in enumerate(values):
        total = _checked_add(total, val, field=f"{field}[{idx}]")
    return total


def require_dtype_bytes(dtype: str, *, field: str = "dtype") -> int:
    """Return exact element width in bytes for a supported dtype name."""
    if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
        raise ValueError(f"{field} has unsupported dtype {dtype!r}")
    return DTYPE_BYTES[dtype]


def device_unit_bytes(capacity: int, unit: str) -> int:
    """Convert an integer memory capacity to exact bytes with strict SI/IEC distinction."""
    cap = require_exact_int(capacity, field="device_memory_capacity", minimum=1)
    if not isinstance(unit, str) or unit not in DEVICE_UNIT_BYTES:
        raise ValueError(
            f"Unsupported device_memory_unit {unit!r}; expected one of {sorted(DEVICE_UNIT_BYTES)}"
        )
    return checked_product(cap, DEVICE_UNIT_BYTES[unit], field="device_memory_capacity_bytes")


def checked_product(*values: int, field: str) -> int:
    """Multiply exact non-negative integers and reject INT64 overflow on operands or result."""
    if not values:
        raise ValueError(f"{field} requires at least one operand")
    operands = [
        require_exact_int(raw, field=f"{field}[{idx}]", minimum=0, maximum=INT64_MAX)
        for idx, raw in enumerate(values)
    ]
    product = 1
    for operand in operands:
        product *= operand
        if product > INT64_MAX:
            raise OverflowError(f"{field} exceeds INT64_MAX ({INT64_MAX})")
    return product


def shard_bytes_exact(
    total_params: int,
    *,
    dtype: str,
    replicas: int = 1,
    shards: int = 1,
    field: str = "shard",
) -> int:
    """Compute exact per-rank byte count when total_params divides evenly across shards."""
    params = require_exact_int(total_params, field=f"{field}.total_params", minimum=0)
    rep = require_exact_int(replicas, field=f"{field}.replicas", minimum=1)
    num_shards = require_exact_int(shards, field=f"{field}.shards", minimum=1)
    width = require_dtype_bytes(dtype, field=f"{field}.dtype")
    if params % num_shards != 0:
        raise ValueError(
            f"{field}: total_params ({params}) is not divisible by shards ({num_shards}); "
            "use shard_bytes_explicit for non-uniform per-rank allocation"
        )
    return checked_product(params // num_shards, rep, width, field=f"{field}_bytes")


def shard_bytes_explicit(
    per_rank_params: Sequence[int],
    *,
    dtype: str,
    replicas: int = 1,
    field: str = "explicit_shard",
) -> tuple[int, ...]:
    """Compute exact byte counts from explicit (possibly non-uniform) per-rank param counts."""
    if isinstance(per_rank_params, (str, bytes)) or not per_rank_params:
        raise ValueError(f"{field}.per_rank_params must be a non-empty sequence of ints")
    rep = require_exact_int(replicas, field=f"{field}.replicas", minimum=1)
    width = require_dtype_bytes(dtype, field=f"{field}.dtype")
    return tuple(
        checked_product(p, rep, width, field=f"{field}[{idx}]")
        for idx, p in enumerate(per_rank_params)
    )


def resolve_kv_heads_per_rank(
    total_kv_heads: int,
    tp_size: int,
    *,
    replication_factor: int | None = None,
    per_rank_kv_heads: Sequence[int] | None = None,
    ep_size: int | None = None,
    max_tp_size: int | None = MAX_REASONABLE_RANKS,
) -> tuple[int, ...]:
    """Resolve KV heads per TP rank explicitly without ever inferring from EP."""
    if ep_size is not None:
        raise ValueError("KV head sharding must not be inferred from EP (ep_size was supplied)")
    kv_heads = require_exact_int(total_kv_heads, field="total_kv_heads", minimum=1)
    tp = require_exact_int(tp_size, field="tp_size", minimum=1)
    if max_tp_size is not None and tp > max_tp_size:
        raise ValueError(f"tp_size ({tp}) exceeds MAX_REASONABLE_RANKS ({max_tp_size})")
    rep = (
        1
        if replication_factor is None
        else require_exact_int(replication_factor, field="replication_factor", minimum=1)
    )
    expected_total = checked_product(kv_heads, rep, field="replicated_kv_heads")
    if per_rank_kv_heads is not None:
        if isinstance(per_rank_kv_heads, (str, bytes)) or len(per_rank_kv_heads) != tp:
            raise ValueError(f"per_rank_kv_heads must have length equal to tp_size ({tp})")
        resolved = tuple(
            require_exact_int(val, field=f"per_rank_kv_heads[{idx}]", minimum=1)
            for idx, val in enumerate(per_rank_kv_heads)
        )
        if sum(resolved) != expected_total:
            raise ValueError(
                f"per_rank_kv_heads sum ({sum(resolved)}) must equal "
                f"total_kv_heads * replication_factor ({expected_total})"
            )
        return resolved
    if expected_total % tp != 0:
        raise ValueError(
            f"replicated_kv_heads ({expected_total}) is not divisible by tp_size ({tp}); "
            "declare explicit replication_factor or per_rank_kv_heads"
        )
    per_rank = expected_total // tp
    return tuple(per_rank for _ in range(tp))


def full_attention_kv_cache_bytes(
    *,
    batch_size: int,
    seq_len: int,
    num_full_attention_layers: int,
    kv_heads_on_rank: int,
    head_dim: int,
    dtype: str,
) -> int:
    """Exact byte count for full-attention K+V cache on one rank (no EP parameter)."""
    width = require_dtype_bytes(dtype, field="kv_cache.dtype")
    layers = require_exact_int(
        num_full_attention_layers, field="num_full_attention_layers", minimum=0
    )
    if layers > 0:
        require_exact_int(batch_size, field="batch_size", minimum=1)
        require_exact_int(seq_len, field="seq_len", minimum=1)
        require_exact_int(kv_heads_on_rank, field="kv_heads_on_rank", minimum=1)
        require_exact_int(head_dim, field="head_dim", minimum=1)
    return checked_product(
        batch_size,
        seq_len,
        layers,
        2,
        kv_heads_on_rank,
        head_dim,
        width,
        field="kv_cache_bytes",
    )


def gdn_recurrent_state_bytes(
    *,
    concurrent_seqs: int,
    num_gdn_layers: int,
    num_value_heads_on_rank: int,
    key_head_dim: int,
    value_head_dim: int,
    dtype: str,
) -> int:
    """Exact byte count for GDN recurrent state [v_heads, k_dim, v_dim] per sequence on one rank."""
    width = require_dtype_bytes(dtype, field="gdn_recurrent_state.dtype")
    layers = require_exact_int(num_gdn_layers, field="num_gdn_layers", minimum=0)
    if layers > 0:
        require_exact_int(concurrent_seqs, field="concurrent_seqs", minimum=1)
        require_exact_int(num_value_heads_on_rank, field="num_value_heads_on_rank", minimum=1)
        require_exact_int(key_head_dim, field="key_head_dim", minimum=1)
        require_exact_int(value_head_dim, field="value_head_dim", minimum=1)
    return checked_product(
        concurrent_seqs,
        layers,
        num_value_heads_on_rank,
        key_head_dim,
        value_head_dim,
        width,
        field="gdn_recurrent_state_bytes",
    )


def gdn_conv_state_bytes(
    *,
    concurrent_seqs: int,
    num_gdn_layers: int,
    conv_channels_on_rank: int,
    conv_state_width: int,
    dtype: str,
) -> int:
    """Exact byte count for GDN causal conv1d ring buffer per sequence on one rank."""
    width = require_dtype_bytes(dtype, field="gdn_conv_state.dtype")
    layers = require_exact_int(num_gdn_layers, field="num_gdn_layers", minimum=0)
    if layers > 0:
        require_exact_int(concurrent_seqs, field="concurrent_seqs", minimum=1)
        require_exact_int(conv_channels_on_rank, field="conv_channels_on_rank", minimum=1)
        require_exact_int(conv_state_width, field="conv_state_width", minimum=1)
    return checked_product(
        concurrent_seqs,
        layers,
        conv_channels_on_rank,
        conv_state_width,
        width,
        field="gdn_conv_state_bytes",
    )


def _model_text_shapes(model_manifest: Mapping[str, Any]) -> tuple[dict[str, Any], list[str], dict]:
    from rl_engine.validation.fixtures.qwen3_6_layout import checkpoint_shapes

    cfg = model_manifest["model_identity"]["config_fingerprint"]
    interval = require_exact_int(
        cfg["full_attention_interval"], field="full_attention_interval", minimum=1
    )
    num_layers = require_exact_int(cfg["num_hidden_layers"], field="num_hidden_layers", minimum=1)
    layer_types = [
        "full_attention" if (idx + 1) % interval == 0 else "linear_attention"
        for idx in range(num_layers)
    ]
    text_shapes = checkpoint_shapes(cfg, layer_types, vision=None, mtp_layers=0)
    return cfg, layer_types, text_shapes


def compute_rank_weight_bytes(
    model_manifest: Mapping[str, Any],
    *,
    pp_stage: int,
    tp: int,
    pp: int,
    ep: int,
    etp: int,
    kv_heads_on_rank: int,
    dtype: str = "bfloat16",
) -> int:
    """Compute exact per-rank text-backbone weight bytes with TP replication and PP placement.

    Aligns with Megatron-LM:
    - embed_tokens lives on stage 0 (TP-sharded across vocab).
    - lm_head lives on stage pp-1 (TP-sharded across vocab).
    - final_layernorm (model.language_model.norm.weight) lives on stage pp-1 (TP-replicated).
    - router gate (mlp.gate.weight), layer norms, shared_expert_gate, q_norm, k_norm, and
      linear_attn.norm are replicated on every TP rank (Megatron router.py).
    - k_proj and v_proj scale by kv_heads_on_rank / total_kv_heads so explicit KV replication
      above total_kv_heads is preserved accurately.
    """
    cfg, layer_types, text_shapes = _model_text_shapes(model_manifest)
    num_layers = len(layer_types)
    require_exact_int(pp, field="pp", minimum=1)
    require_exact_int(pp_stage, field="pp_stage", minimum=0, maximum=pp - 1)
    require_exact_int(tp, field="tp", minimum=1)
    require_exact_int(ep, field="ep", minimum=1)
    require_exact_int(etp, field="etp", minimum=1)
    width = require_dtype_bytes(dtype, field="weight.dtype")
    total_kv_heads = require_exact_int(
        cfg["num_key_value_heads"], field="num_key_value_heads", minimum=1
    )
    require_exact_int(kv_heads_on_rank, field="kv_heads_on_rank", minimum=1)
    if num_layers % pp != 0:
        raise ValueError(f"num_hidden_layers ({num_layers}) is not divisible by pp ({pp})")
    total_experts = require_exact_int(cfg["num_experts"], field="num_experts", minimum=1)
    if total_experts % ep != 0:
        raise ValueError(f"num_experts ({total_experts}) is not divisible by ep ({ep})")

    per_stage = num_layers // pp
    lo = pp_stage * per_stage
    hi = lo + per_stage
    total_bytes = 0

    for name, shape in text_shapes.items():
        elems = math.prod(shape)
        if name == "model.language_model.embed_tokens.weight":
            if pp_stage != 0:
                continue
            if elems % tp != 0:
                raise ValueError(f"{name} ({elems}) not divisible by tp ({tp})")
            tensor_bytes = checked_product(elems // tp, width, field=name)
        elif name == "lm_head.weight":
            if pp_stage != pp - 1:
                continue
            if elems % tp != 0:
                raise ValueError(f"{name} ({elems}) not divisible by tp ({tp})")
            tensor_bytes = checked_product(elems // tp, width, field=name)
        elif name == "model.language_model.norm.weight":
            if pp_stage != pp - 1:
                continue
            tensor_bytes = checked_product(elems, width, field=name)
        else:
            layer_idx = int(name.split(".")[3])
            if not (lo <= layer_idx < hi):
                continue
            if ".mlp.experts." in name:
                divisor = checked_product(ep, etp, field="ep_etp")
                if elems % divisor != 0:
                    raise ValueError(f"{name} ({elems}) not divisible by ep*etp ({divisor})")
                tensor_bytes = checked_product(elems // divisor, width, field=name)
            elif name.endswith(_TP_REPLICATED_SUFFIXES):
                tensor_bytes = checked_product(elems, width, field=name)
            elif name.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
                if elems % total_kv_heads != 0:
                    raise ValueError(f"{name} ({elems}) not divisible by total_kv_heads")
                tensor_bytes = checked_product(
                    elems // total_kv_heads, kv_heads_on_rank, width, field=name
                )
            else:
                if elems % tp != 0:
                    raise ValueError(f"{name} ({elems}) not divisible by tp ({tp})")
                tensor_bytes = checked_product(elems // tp, width, field=name)
        total_bytes = _checked_add(total_bytes, tensor_bytes, field="rank_weight_bytes")
    return total_bytes


def compute_text_model_param_breakdown(model_manifest: Mapping[str, Any]) -> dict[str, int]:
    """Derive exact text-only and MTP-extra parameter counts from the Task 1 model manifest."""
    from rl_engine.validation.fixtures.qwen3_6_layout import checkpoint_shapes

    identity = model_manifest["model_identity"]
    cfg, layer_types, text_shapes = _model_text_shapes(model_manifest)
    mtp_layers = require_exact_int(
        cfg.get("mtp_num_hidden_layers", 0), field="mtp_num_hidden_layers", minimum=0
    )
    with_mtp = checkpoint_shapes(cfg, layer_types, vision=None, mtp_layers=mtp_layers)
    mtp_only = {k: v for k, v in with_mtp.items() if k not in text_shapes}

    text_params = sum(math.prod(shape) for shape in text_shapes.values())
    expert_params = sum(
        math.prod(shape) for name, shape in text_shapes.items() if ".mlp.experts." in name
    )
    non_expert_params = text_params - expert_params
    mtp_extra_params = sum(math.prod(shape) for shape in mtp_only.values())
    width = require_dtype_bytes(cfg["dtype"], field="config_fingerprint.dtype")
    active_experts = require_exact_int(
        cfg["num_experts_per_tok"], field="num_experts_per_tok", minimum=1
    )
    total_experts = require_exact_int(cfg["num_experts"], field="num_experts", minimum=1)
    active_params_approx = non_expert_params + (expert_params * active_experts) // total_experts

    return {
        "num_linear_attention_layers": layer_types.count("linear_attention"),
        "num_full_attention_layers": layer_types.count("full_attention"),
        "text_params": text_params,
        "text_bf16_bytes": checked_product(text_params, width, field="text_bf16_bytes"),
        "expert_params": expert_params,
        "expert_bf16_bytes": checked_product(expert_params, width, field="expert_bf16_bytes"),
        "non_expert_params": non_expert_params,
        "non_expert_bf16_bytes": checked_product(
            non_expert_params, width, field="non_expert_bf16_bytes"
        ),
        "mtp_extra_params": mtp_extra_params,
        "mtp_extra_bf16_bytes": checked_product(
            mtp_extra_params, width, field="mtp_extra_bf16_bytes"
        ),
        "active_params_approx": active_params_approx,
        "snapshot_tensor_total_size_bytes": require_exact_int(
            identity["weight_snapshot"]["tensor_total_size_bytes"],
            field="weight_snapshot.tensor_total_size_bytes",
            minimum=1,
        ),
    }


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def _validate_manifest_header(data: Mapping[str, Any]) -> None:
    if not isinstance(data, Mapping):
        raise ValueError("Capacity manifest must be a JSON object")
    version = data.get("schema_version")
    if isinstance(version, bool) or type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {version!r}; expected exact int 1")
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Capacity manifest must contain a non-empty 'scenarios' list")
    seen_ids: set[str] = set()
    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, Mapping):
            raise ValueError(f"scenarios[{idx}] must be a mapping")
        sid = _require_non_empty_str(sc.get("scenario_id"), field=f"scenarios[{idx}].scenario_id")
        if sid in seen_ids:
            raise ValueError(f"duplicate scenario_id {sid!r}")
        seen_ids.add(sid)


def load_capacity_manifest(path: str | Path) -> dict[str, Any]:
    """Read and parse a capacity/topology JSON manifest rejecting duplicate keys."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw, object_pairs_hook=_no_duplicate_keys_hook)
    if not isinstance(data, dict):
        raise ValueError("Capacity manifest must be a JSON object")
    _validate_manifest_header(data)
    return data


def _canonical_groups(size: int, group_size: int) -> list[list[int]]:
    if size % group_size != 0:
        raise ValueError(f"world_size ({size}) is not divisible by group_size ({group_size})")
    return [list(range(start, start + group_size)) for start in range(0, size, group_size)]


def _strided_groups(size: int, group_size: int, stride: int) -> list[list[int]]:
    if size % group_size != 0:
        raise ValueError(f"world_size ({size}) is not divisible by group_size ({group_size})")
    groups: list[list[int]] = []
    used: set[int] = set()
    for base in range(size):
        if base in used:
            continue
        group = [base + k * stride for k in range(group_size)]
        if all(0 <= r < size and r not in used for r in group):
            groups.append(group)
            used.update(group)
    if len(groups) != size // group_size:
        raise ValueError(
            f"Unable to build orthogonal groups for size={size}, group_size={group_size}, "
            f"stride={stride}"
        )
    return groups


def _build_process_groups(
    world_size: int,
    *,
    tp: int,
    pp: int,
    cp: int,
    dp: int,
    ep: int,
    etp: int,
    sp_enabled: bool,
    engine_gpus: int | None = None,
) -> dict[str, list[list[int]]]:
    if engine_gpus is not None and engine_gpus < world_size:
        if world_size % engine_gpus != 0:
            raise ValueError(
                f"world_size ({world_size}) is not divisible by engine_gpus ({engine_gpus})"
            )
        num_engines = world_size // engine_gpus
        tp_g: list[list[int]] = []
        cp_g: list[list[int]] = []
        pp_g: list[list[int]] = []
        ep_g: list[list[int]] = []
        etp_g: list[list[int]] = []
        sp_g: list[list[int]] = []
        local_dp = engine_gpus // (tp * pp * cp)
        if local_dp < 1 or (tp * pp * cp * local_dp != engine_gpus):
            raise ValueError(
                f"engine_gpus ({engine_gpus}) must divide evenly by tp*pp*cp ({tp * pp * cp})"
            )
        for eng_idx in range(num_engines):
            base = eng_idx * engine_gpus
            sub = _build_process_groups(
                engine_gpus,
                tp=tp,
                pp=pp,
                cp=cp,
                dp=local_dp,
                ep=ep,
                etp=etp,
                sp_enabled=sp_enabled,
                engine_gpus=None,
            )
            for target, key in (
                (tp_g, "tp"),
                (cp_g, "cp"),
                (pp_g, "pp"),
                (ep_g, "ep"),
                (etp_g, "etp"),
                (sp_g, "sp"),
            ):
                target.extend([[base + r for r in g] for g in sub[key]])
        # Build global DP groups by merging identical (pp_stage, cp_coord, tp_coord) across engines
        pp_stage_of = _pp_stage_map(pp_g)
        cp_pos_of = {r: idx for g in cp_g for idx, r in enumerate(g)}
        tp_pos_of = {r: idx for g in tp_g for idx, r in enumerate(g)}
        dp_buckets: dict[tuple[int, int, int], list[int]] = {}
        for r in range(world_size):
            bkey = (pp_stage_of[r], cp_pos_of[r], tp_pos_of[r])
            dp_buckets.setdefault(bkey, []).append(r)
        dp_g = [dp_buckets[k] for k in sorted(dp_buckets)]
        if len(dp_g) != world_size // dp or any(len(g) != dp for g in dp_g):
            raise ValueError(
                f"Unable to build orthogonal multi-engine DP groups for world_size={world_size}, "
                f"engine_gpus={engine_gpus}, dp={dp}"
            )
        return {
            "tp": tp_g,
            "pp": pp_g,
            "cp": cp_g,
            "ep": ep_g,
            "etp": etp_g,
            "sp": sp_g,
            "dp": dp_g,
        }

    tp_g = _canonical_groups(world_size, tp)
    cp_g = _strided_groups(world_size, cp, tp) if cp > 1 else _canonical_groups(world_size, 1)
    dp_g = _strided_groups(world_size, dp, tp * cp) if dp > 1 else _canonical_groups(world_size, 1)
    pp_g = (
        _strided_groups(world_size, pp, world_size // pp)
        if pp > 1
        else _canonical_groups(world_size, 1)
    )
    etp_g = _canonical_groups(world_size, etp)
    if ep > 1:
        stage_width = world_size // pp
        if stage_width % (ep * etp) != 0:
            raise ValueError(f"stage_width ({stage_width}) is not divisible by ep*etp ({ep * etp})")
        ep_g = []
        for s_start in range(0, world_size, stage_width):
            local_ep = _strided_groups(stage_width, ep, etp)
            ep_g.extend([[s_start + r for r in g] for g in local_ep])
    else:
        ep_g = _canonical_groups(world_size, 1)
    sp_g = copy.deepcopy(tp_g) if sp_enabled else _canonical_groups(world_size, 1)
    return {
        "tp": tp_g,
        "pp": pp_g,
        "cp": cp_g,
        "ep": ep_g,
        "etp": etp_g,
        "sp": sp_g,
        "dp": dp_g,
    }


def _pp_stage_map(pp_groups: Sequence[Sequence[int]]) -> dict[int, int]:
    stage_of: dict[int, int] = {}
    for group in pp_groups:
        for stage_idx, rank in enumerate(group):
            stage_of[rank] = stage_idx
    return stage_of


def _tp_pos_map(tp_groups: Sequence[Sequence[int]]) -> dict[int, int]:
    pos_of: dict[int, int] = {}
    for group in tp_groups:
        for tp_idx, rank in enumerate(group):
            pos_of[rank] = tp_idx
    return pos_of


def _derive_role_expected_bytes(
    *,
    role: str,
    model_manifest: Mapping[str, Any],
    role_par: Mapping[str, Any],
    pp_stage: int,
    tp_pos: int,
    kv_heads_on_rank: int,
    gdn: Mapping[str, Any],
    workload: Mapping[str, Any],
) -> dict[str, int]:
    cfg = model_manifest["model_identity"]["config_fingerprint"]
    tp = int(role_par["tp"])
    pp = int(role_par["pp"])
    cp = int(role_par["cp"])
    ep = int(role_par["ep"])
    etp = int(role_par["etp"])
    # Enforce exact head divisibility for BOTH training and rollout before any early return
    q_heads = require_exact_int(cfg["num_attention_heads"], field="num_attention_heads", minimum=1)
    if q_heads % tp != 0:
        raise ValueError(f"{role}: num_attention_heads ({q_heads}) is not divisible by tp ({tp})")
    v_heads = require_exact_int(
        gdn["linear_num_value_heads"], field="gdn_sharding.linear_num_value_heads", minimum=1
    )
    k_heads = require_exact_int(
        gdn["linear_num_key_heads"], field="gdn_sharding.linear_num_key_heads", minimum=1
    )
    if v_heads % tp != 0:
        raise ValueError(
            f"{role}: gdn_sharding.linear_num_value_heads ({v_heads}) not divisible by tp ({tp})"
        )
    if k_heads % tp != 0:
        raise ValueError(
            f"{role}: gdn_sharding.linear_num_key_heads ({k_heads}) not divisible by tp ({tp})"
        )
    v_local = v_heads // tp
    k_local = k_heads // tp
    precision = str(workload["precision"])
    w_bytes = compute_rank_weight_bytes(
        model_manifest,
        pp_stage=pp_stage,
        tp=tp,
        pp=pp,
        ep=ep,
        etp=etp,
        kv_heads_on_rank=kv_heads_on_rank,
        dtype=precision,
    )
    if role == "training":
        grad_w = require_dtype_bytes(str(workload["grad_dtype"]), field="workload.grad_dtype")
        master_w = require_dtype_bytes(str(workload["master_dtype"]), field="workload.master_dtype")
        opt_w = require_dtype_bytes(
            str(workload["optimizer_dtype"]), field="workload.optimizer_dtype"
        )
        opt_slots = require_exact_int(
            workload["optimizer_states_per_param"],
            field="workload.optimizer_states_per_param",
            minimum=1,
        )
        p_width = require_dtype_bytes(precision, field="workload.precision")
        params_on_rank = w_bytes // p_width
        grad_bytes = checked_product(params_on_rank, grad_w, field="gradients_bytes")
        master_total = checked_product(params_on_rank, master_w, field="master_params_total")
        opt_total = checked_product(
            params_on_rank, opt_w, opt_slots, field="optimizer_states_total"
        )
        offload = workload["offload"]
        cpu_master = _require_bool(
            offload.get("cpu_master_offload"), field="workload.offload.cpu_master_offload"
        )
        cpu_opt = _require_bool(
            offload.get("cpu_optimizer_offload"), field="workload.offload.cpu_optimizer_offload"
        )
        return {
            "train_weights_bytes": w_bytes,
            "rollout_weights_bytes": 0,
            "gradients_bytes": grad_bytes,
            "master_params_bytes": 0 if cpu_master else master_total,
            "optimizer_states_bytes": 0 if cpu_opt else opt_total,
            "kv_cache_bytes": 0,
            "gdn_recurrent_state_bytes": 0,
            "gdn_conv_state_bytes": 0,
            "cpu_optimizer_offload_bytes": _checked_add(
                master_total if cpu_master else 0,
                opt_total if cpu_opt else 0,
                field="cpu_optimizer_offload_bytes",
            ),
        }

    # rollout role
    full_layers_total = require_exact_int(
        cfg["num_hidden_layers"], field="num_hidden_layers", minimum=1
    ) // require_exact_int(cfg["full_attention_interval"], field="interval", minimum=1)
    gdn_layers_total = (
        require_exact_int(cfg["num_hidden_layers"], field="num_hidden_layers", minimum=1)
        - full_layers_total
    )
    if full_layers_total % pp != 0 or gdn_layers_total % pp != 0:
        raise ValueError(f"Hybrid layer counts must divide evenly by pp ({pp})")
    full_layers_local = full_layers_total // pp
    gdn_layers_local = gdn_layers_total // pp
    seq_len = require_exact_int(
        workload["sequence_length"], field="workload.sequence_length", minimum=1
    )
    if seq_len % cp != 0:
        raise ValueError(f"workload.sequence_length ({seq_len}) not divisible by rollout cp ({cp})")
    conc = require_exact_int(
        workload["concurrent_sequences"], field="workload.concurrent_sequences", minimum=1
    )
    kv_bytes = full_attention_kv_cache_bytes(
        batch_size=conc,
        seq_len=seq_len // cp,
        num_full_attention_layers=full_layers_local,
        kv_heads_on_rank=kv_heads_on_rank,
        head_dim=require_exact_int(cfg["head_dim"], field="head_dim", minimum=1),
        dtype=precision,
    )
    k_dim = require_exact_int(
        gdn["linear_key_head_dim"], field="gdn_sharding.linear_key_head_dim", minimum=1
    )
    v_dim = require_exact_int(
        gdn["linear_value_head_dim"], field="gdn_sharding.linear_value_head_dim", minimum=1
    )
    conv_channels = _checked_add(
        checked_product(2, k_local, k_dim, field="gdn_k_channels"),
        checked_product(v_local, v_dim, field="gdn_v_channels"),
        field="gdn_qkv_channels",
    )
    gdn_rec = gdn_recurrent_state_bytes(
        concurrent_seqs=conc,
        num_gdn_layers=gdn_layers_local,
        num_value_heads_on_rank=v_local,
        key_head_dim=k_dim,
        value_head_dim=v_dim,
        dtype=str(gdn["state_dtype"]),
    )
    gdn_conv = gdn_conv_state_bytes(
        concurrent_seqs=conc,
        num_gdn_layers=gdn_layers_local,
        conv_channels_on_rank=conv_channels,
        conv_state_width=require_exact_int(
            gdn["conv_state_width"], field="gdn_sharding.conv_state_width", minimum=1
        ),
        dtype=str(gdn["conv_dtype"]),
    )
    return {
        "train_weights_bytes": 0,
        "rollout_weights_bytes": w_bytes,
        "gradients_bytes": 0,
        "master_params_bytes": 0,
        "optimizer_states_bytes": 0,
        "kv_cache_bytes": kv_bytes,
        "gdn_recurrent_state_bytes": gdn_rec,
        "gdn_conv_state_bytes": gdn_conv,
        "cpu_optimizer_offload_bytes": 0,
    }


def _validate_workload(workload: Mapping[str, Any]) -> None:
    if not isinstance(workload, Mapping):
        raise ValueError("workload must be a mapping")
    require_dtype_bytes(str(workload.get("precision", "")), field="workload.precision")
    require_dtype_bytes(str(workload.get("grad_dtype", "")), field="workload.grad_dtype")
    require_dtype_bytes(str(workload.get("master_dtype", "")), field="workload.master_dtype")
    require_dtype_bytes(str(workload.get("optimizer_dtype", "")), field="workload.optimizer_dtype")
    require_exact_int(
        workload.get("optimizer_states_per_param"),
        field="workload.optimizer_states_per_param",
        minimum=1,
    )
    require_exact_int(
        workload.get("micro_batch_size"), field="workload.micro_batch_size", minimum=1
    )
    require_exact_int(workload.get("sequence_length"), field="workload.sequence_length", minimum=1)
    require_exact_int(
        workload.get("concurrent_sequences"), field="workload.concurrent_sequences", minimum=1
    )
    offload = workload.get("offload")
    if not isinstance(offload, Mapping):
        raise ValueError("workload.offload must be a mapping")
    _require_bool(
        offload.get("cpu_optimizer_offload"), field="workload.offload.cpu_optimizer_offload"
    )
    _require_bool(offload.get("cpu_master_offload"), field="workload.offload.cpu_master_offload")
    for sharding_key in ("dp_optimizer_sharding", "dp_optimizer_sharding_assumed"):
        if sharding_key in offload:
            flag = _require_bool(offload[sharding_key], field=f"workload.offload.{sharding_key}")
            if flag:
                raise ValueError(
                    f"DP optimizer sharding ({sharding_key}=True) is not yet modeled in Task 7"
                )


def _validate_phase_overhead_defaults(ov_defaults: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(ov_defaults, Mapping):
        raise ValueError("phase_overhead_defaults must be a mapping")
    _reject_extra_keys(ov_defaults, VALID_ROLES, ctx="phase_overhead_defaults")
    validated: dict[str, dict[str, Any]] = {}
    for role, block in ov_defaults.items():
        if not isinstance(block, Mapping):
            raise ValueError(f"phase_overhead_defaults.{role} must be a mapping")
        _reject_extra_keys(
            block, _ALLOWED_PHASE_OVERHEAD_KEYS, ctx=f"phase_overhead_defaults.{role}"
        )
        missing = sorted(_REQUIRED_PHASE_OVERHEAD_KEYS - set(block.keys()))
        if missing:
            raise ValueError(f"phase_overhead_defaults.{role} missing required keys: {missing}")
        norm: dict[str, Any] = {}
        for key in _REQUIRED_PHASE_OVERHEAD_KEYS:
            norm[key] = _require_optional_exact_int(
                block[key], field=f"phase_overhead_defaults.{role}.{key}", minimum=0
            )
        if "has_unknown_workspace" in block:
            norm["has_unknown_workspace"] = _require_bool(
                block["has_unknown_workspace"],
                field=f"phase_overhead_defaults.{role}.has_unknown_workspace",
            )
        else:
            norm["has_unknown_workspace"] = False
        validated[str(role)] = norm
    return validated


def _validate_schedule_entries(
    schedule: Any,
    *,
    expected_windows: Sequence[Mapping[str, Any]],
) -> None:
    if not isinstance(schedule, list):
        raise ValueError("placement.time_multiplexing_schedule must be a list")
    if not schedule:
        raise ValueError("time_multiplexed=True requires non-empty time_multiplexing_schedule")
    seen_names: set[str] = set()
    sched_norm: set[tuple[str, tuple[str, ...]]] = set()
    for idx, item in enumerate(schedule):
        if not isinstance(item, Mapping):
            raise ValueError(f"time_multiplexing_schedule[{idx}] must be a mapping")
        w_name = _require_non_empty_str(
            item.get("window"), field=f"time_multiplexing_schedule[{idx}].window"
        )
        if w_name in seen_names:
            raise ValueError(f"duplicate window {w_name!r} in time_multiplexing_schedule")
        seen_names.add(w_name)
        roles = item.get("roles")
        if not isinstance(roles, list) or not roles:
            raise ValueError(f"time_multiplexing_schedule[{idx}].roles must be non-empty")
        role_set: set[str] = set()
        for r in roles:
            if not isinstance(r, str) or r not in VALID_ROLES:
                raise ValueError(
                    f"time_multiplexing_schedule[{idx}].roles contains invalid role {r!r}"
                )
            if r in role_set:
                raise ValueError(f"duplicate role {r!r} in time_multiplexing_schedule[{idx}]")
            role_set.add(r)
        if len(role_set) > 1:
            raise ValueError(f"time_multiplexing_schedule[{idx}] cannot overlap multiple roles")
        sched_norm.add((w_name, tuple(sorted(role_set))))
    exp_norm = {
        (str(w["window"]), tuple(sorted(str(r) for r in w["roles"]))) for w in expected_windows
    }
    if sched_norm != exp_norm:
        raise ValueError("time_multiplexing_schedule must match phase_overlap.windows exactly")


def expand_declarative_scenario(
    scenario: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Deterministically expand a compact declarative scenario into full rank & phase tables."""
    if "ranks" in scenario:
        raise ValueError(
            "Scenario must be either compact declarative (phase_overhead_defaults) or "
            "expanded (ranks), not both"
        )
    if scenario["mtp"].get("enabled") is True:
        raise ValueError(
            "MTP-enabled budget expansion is not supported in ordinary Task 7 planning"
        )
    _validate_workload(scenario["workload"])
    node_count = require_exact_int(scenario["node_count"], field="node_count", minimum=1)
    devices_per_node = require_exact_int(
        scenario["devices_per_node"], field="devices_per_node", minimum=1
    )
    total_gpus = checked_product(node_count, devices_per_node, field="total_physical_gpus")
    if total_gpus > MAX_REASONABLE_RANKS:
        raise ValueError(f"total_physical_gpus ({total_gpus}) exceeds MAX_REASONABLE_RANKS")

    if "phase_overhead_defaults" not in scenario:
        raise ValueError("Declarative scenario missing 'phase_overhead_defaults'")
    ov_defaults = _validate_phase_overhead_defaults(scenario["phase_overhead_defaults"])

    expanded = copy.deepcopy(dict(scenario))
    placement = expanded["placement"]
    windows = expanded["phase_overlap"]["windows"]
    time_mux = _require_bool(placement.get("time_multiplexed"), field="placement.time_multiplexed")
    if "time_multiplexing_schedule" in placement:
        if time_mux:
            _validate_schedule_entries(
                placement["time_multiplexing_schedule"], expected_windows=windows
            )
        elif placement["time_multiplexing_schedule"] not in ([], None):
            raise ValueError("time_multiplexing_schedule must be empty when time_multiplexed=False")
    else:
        placement["time_multiplexing_schedule"] = copy.deepcopy(windows) if time_mux else []

    expanded.pop("phase_overhead_defaults")
    workload = expanded["workload"]
    gdn = expanded["gdn_sharding"]
    kv_cfg = expanded["kv_replication"]
    kv_total_h = require_exact_int(
        kv_cfg.get("total_kv_heads"), field="kv_replication.total_kv_heads", minimum=1
    )
    kv_tp_s = require_exact_int(kv_cfg.get("tp_size"), field="kv_replication.tp_size", minimum=1)
    if kv_tp_s > MAX_REASONABLE_RANKS:
        raise ValueError(f"kv_replication.tp_size ({kv_tp_s}) exceeds MAX_REASONABLE_RANKS")
    kv_per_rank_map = resolve_kv_heads_per_rank(
        kv_total_h,
        kv_tp_s,
        replication_factor=_require_optional_exact_int(
            kv_cfg.get("replication_factor"), field="kv_replication.replication_factor", minimum=1
        ),
        per_rank_kv_heads=kv_cfg.get("per_rank_kv_heads"),
    )

    train_gpu_count = require_exact_int(
        placement.get("train_gpu_count"), field="placement.train_gpu_count", minimum=0
    )
    if train_gpu_count > MAX_REASONABLE_RANKS:
        raise ValueError(
            f"placement.train_gpu_count ({train_gpu_count}) exceeds MAX_REASONABLE_RANKS"
        )
    rollout_gpu_count = require_exact_int(
        placement.get("rollout_gpu_count"), field="placement.rollout_gpu_count", minimum=0
    )
    if rollout_gpu_count > MAX_REASONABLE_RANKS:
        raise ValueError(
            f"placement.rollout_gpu_count ({rollout_gpu_count}) exceeds MAX_REASONABLE_RANKS"
        )
    mode = placement.get("mode")

    ranks: list[dict[str, Any]] = []
    for role in ("training", "rollout"):
        role_count = train_gpu_count if role == "training" else rollout_gpu_count
        if role_count == 0:
            continue
        if role not in ov_defaults:
            raise ValueError(f"phase_overhead_defaults missing role {role!r}")
        par = expanded["parallelism"][role]
        ws = require_exact_int(par["world_size"], field=f"parallelism.{role}.world_size", minimum=1)
        if ws > MAX_REASONABLE_RANKS:
            raise ValueError(f"parallelism.{role}.world_size ({ws}) exceeds MAX_REASONABLE_RANKS")
        if ws != role_count:
            raise ValueError(f"parallelism.{role}.world_size ({ws}) != role count ({role_count})")
        tp = require_exact_int(par["tp"], field=f"parallelism.{role}.tp", minimum=1)
        pp = require_exact_int(par["pp"], field=f"parallelism.{role}.pp", minimum=1)
        cp = require_exact_int(par["cp"], field=f"parallelism.{role}.cp", minimum=1)
        dp = require_exact_int(par["dp"], field=f"parallelism.{role}.dp", minimum=1)
        ep = require_exact_int(par["ep"], field=f"parallelism.{role}.ep", minimum=1)
        etp = require_exact_int(par["etp"], field=f"parallelism.{role}.etp", minimum=1)
        sp_enabled = _require_bool(par["sp_enabled"], field=f"parallelism.{role}.sp_enabled")
        if tp * pp * cp * dp != ws:
            raise ValueError(f"parallelism.{role}: tp*pp*cp*dp != world_size ({ws})")
        if "process_groups" not in par:
            eng_for_pg = (
                require_exact_int(
                    placement["rollout_engine_gpus"],
                    field="placement.rollout_engine_gpus",
                    minimum=1,
                )
                if (role == "rollout" and "rollout_engine_gpus" in placement)
                else None
            )
            raw_pg = _build_process_groups(
                ws,
                tp=tp,
                pp=pp,
                cp=cp,
                dp=dp,
                ep=ep,
                etp=etp,
                sp_enabled=sp_enabled,
                engine_gpus=eng_for_pg,
            )
            offset_val = _require_optional_exact_int(
                par.get("global_rank_offset"),
                field=f"parallelism.{role}.global_rank_offset",
                minimum=0,
            )
            base_offset = 0 if offset_val is None else offset_val
            if base_offset:
                raw_pg = {
                    dim: [[r + base_offset for r in g] for g in groups]
                    for dim, groups in raw_pg.items()
                }
            par["process_groups"] = raw_pg
        else:
            offset_val = _require_optional_exact_int(
                par.get("global_rank_offset"),
                field=f"parallelism.{role}.global_rank_offset",
                minimum=0,
            )
            base_offset = 0 if offset_val is None else offset_val
        stage_of = _pp_stage_map(par["process_groups"]["pp"])
        tp_pos_of = _tp_pos_map(par["process_groups"]["tp"])
        ov = ov_defaults[role]
        matching_windows = [w["window"] for w in windows if role in w["roles"]]
        if len(matching_windows) != 1:
            raise ValueError(
                f"Compact declarative scenario requires exactly 1 window for role {role!r}, "
                f"got {matching_windows}"
            )
        win_name = matching_windows[0]

        for idx in range(role_count):
            phys_idx = (
                (train_gpu_count + idx) if (mode == "disaggregated" and role == "rollout") else idx
            )
            nid = f"node-{phys_idx // devices_per_node}"
            dev = phys_idx % devices_per_node
            gr = base_offset + idx
            tp_pos = tp_pos_of[gr]
            kv_local = (
                kv_per_rank_map[tp_pos]
                if tp == len(kv_per_rank_map)
                else resolve_kv_heads_per_rank(
                    kv_total_h,
                    tp,
                    replication_factor=max(1, tp // kv_total_h),
                )[tp_pos]
            )
            derived = _derive_role_expected_bytes(
                role=role,
                model_manifest=model_manifest,
                role_par=par,
                pp_stage=stage_of[gr],
                tp_pos=tp_pos,
                kv_heads_on_rank=kv_local,
                gdn=gdn,
                workload=workload,
            )
            # Owner accounting: training owns CPU offload; rollout never duplicates it
            host_opt = derived["cpu_optimizer_offload_bytes"] if role == "training" else 0
            phase = {
                "name": "train_fwd_bwd_opt" if role == "training" else "rollout_decode",
                "role": role,
                "lifecycle_window": win_name,
                "buffer_lifetime": f"{role}_window_only",
                "shared_buffer_with": None,
                "node_shared_host": False,
                "shared_resource_id": None,
                "has_unknown_workspace": ov["has_unknown_workspace"],
                "device": {
                    "train_weights_bytes": derived["train_weights_bytes"],
                    "rollout_weights_bytes": derived["rollout_weights_bytes"],
                    "gradients_bytes": derived["gradients_bytes"],
                    "master_params_bytes": derived["master_params_bytes"],
                    "optimizer_states_bytes": derived["optimizer_states_bytes"],
                    "kv_cache_bytes": derived["kv_cache_bytes"],
                    "gdn_recurrent_state_bytes": derived["gdn_recurrent_state_bytes"],
                    "gdn_conv_state_bytes": derived["gdn_conv_state_bytes"],
                    "activations_bytes": ov["activations_bytes"],
                    "comm_buffers_bytes": ov["comm_buffers_bytes"],
                    "graph_capture_buffers_bytes": ov["graph_capture_buffers_bytes"],
                    "phase_temp_buffers_bytes": ov["phase_temp_buffers_bytes"],
                },
                "allocator_overhead_bytes": ov["allocator_overhead_bytes"],
                "host": {
                    "cpu_optimizer_offload_bytes": host_opt,
                    "host_resident_weights_bytes": ov["host_resident_weights_bytes"],
                    "transfer_staging_buffers_bytes": ov["transfer_staging_buffers_bytes"],
                    "process_overhead_bytes": ov["process_overhead_bytes"],
                },
                "host_overhead_bytes": ov["host_overhead_bytes"],
            }
            ranks.append(
                {
                    "node_id": nid,
                    "role": role,
                    "global_rank": gr,
                    "local_rank": dev,
                    "device_id": dev,
                    "phases": [phase],
                }
            )
    expanded["ranks"] = ranks
    return expanded


def _validate_process_groups(
    role: str,
    spec: Mapping[str, Any],
    *,
    actual_global_ranks: set[int],
    num_experts: int = 256,
) -> dict[str, list[list[int]]]:
    prefix = f"parallelism.{role}"
    world_size = require_exact_int(spec.get("world_size"), field=f"{prefix}.world_size", minimum=1)
    if world_size > MAX_REASONABLE_RANKS or world_size != len(actual_global_ranks):
        raise ValueError(
            f"{prefix}.world_size ({world_size}) must match actual global_rank count "
            f"({len(actual_global_ranks)})"
        )
    dims = {
        key: require_exact_int(spec.get(key), field=f"{prefix}.{key}", minimum=1)
        for key in PARALLEL_GROUP_KEYS
    }
    attn_prod = checked_product(
        dims["tp"], dims["pp"], dims["cp"], dims["dp"], field=f"{prefix}.attn_product"
    )
    if attn_prod != world_size:
        raise ValueError(
            f"{prefix}: tp*pp*cp*dp ({attn_prod}) must equal world_size ({world_size})"
        )
    exp_pp_prod = checked_product(dims["ep"], dims["etp"], dims["pp"], field=f"{prefix}.ep_etp_pp")
    if exp_pp_prod > world_size or world_size % exp_pp_prod != 0:
        raise ValueError(
            f"{prefix}: ep*etp*pp ({exp_pp_prod}) must divide world_size ({world_size})"
        )
    if num_experts % dims["ep"] != 0:
        raise ValueError(
            f"{prefix}: num_experts ({num_experts}) not divisible by ep ({dims['ep']})"
        )
    sp_enabled = _require_bool(spec.get("sp_enabled"), field=f"{prefix}.sp_enabled")
    if sp_enabled and dims["sp"] != dims["tp"]:
        raise ValueError(
            f"{prefix}: sp ({dims['sp']}) must equal tp ({dims['tp']}) when sp_enabled"
        )
    if not sp_enabled and dims["sp"] != 1:
        raise ValueError(f"{prefix}: sp ({dims['sp']}) must be 1 when sp_enabled is False")
    # Global rank range must be strictly 0..world_size-1 unless explicit offset declared
    offset = _require_optional_exact_int(
        spec.get("global_rank_offset"), field=f"{prefix}.global_rank_offset", minimum=0
    )
    base_offset = 0 if offset is None else offset
    if actual_global_ranks != set(range(base_offset, base_offset + world_size)):
        end_r = base_offset + world_size - 1
        raise ValueError(f"{prefix}: global_ranks must be contiguous {base_offset}..{end_r}")

    # Megatron moe_layer.py:706-710 requires SP for MoE training whenever attention TP > 1
    if role == "training" and num_experts > 1 and dims["tp"] > 1 and not sp_enabled:
        raise ValueError(
            f"{prefix}: sequence_parallel (sp_enabled=True) is required for MoE training when "
            "tp > 1 (Megatron moe_layer.py:706-710)"
        )

    groups = spec.get("process_groups")
    if not isinstance(groups, Mapping):
        raise ValueError(f"{prefix}.process_groups must be a mapping")
    expected_sorted = sorted(actual_global_ranks)
    normalized: dict[str, list[list[int]]] = {}
    group_of: dict[str, dict[int, frozenset[int]]] = {}

    for key in PARALLEL_GROUP_KEYS:
        if key not in groups:
            raise ValueError(f"{prefix}.process_groups missing {key!r}")
        group_list = groups[key]
        if not isinstance(group_list, list) or not group_list:
            raise ValueError(f"{prefix}.process_groups.{key} must be a non-empty list of groups")
        seen: list[int] = []
        norm_key: list[list[int]] = []
        gmap: dict[int, frozenset[int]] = {}
        for idx, member in enumerate(group_list):
            if not isinstance(member, list) or len(member) != dims[key]:
                raise ValueError(f"{prefix}.process_groups.{key}[{idx}] must have size {dims[key]}")
            ranks_in_group = [
                require_exact_int(rank, field=f"{prefix}.process_groups.{key}[{idx}]", minimum=0)
                for rank in member
            ]
            seen.extend(ranks_in_group)
            norm_key.append(ranks_in_group)
            fset = frozenset(ranks_in_group)
            for r in ranks_in_group:
                gmap[r] = fset
        if sorted(seen) != expected_sorted:
            raise ValueError(
                f"{prefix}.process_groups.{key} must partition actual global_ranks exactly"
            )
        normalized[key] = norm_key
        group_of[key] = gmap

    if sp_enabled:
        if normalized["sp"] != normalized["tp"]:
            raise ValueError(
                f"{prefix}: sp process_groups must match tp process_groups in membership and order"
            )

    # Full Cartesian connectivity + commutation + ordered coordinates + pairwise orthogonality
    pos_of: dict[str, dict[int, int]] = {}
    for key, groups_for_key in normalized.items():
        pmap: dict[int, int] = {}
        for g in groups_for_key:
            for pos, r in enumerate(g):
                pmap[r] = pos
        pos_of[key] = pmap

    for grid_name, grid_dims in (
        ("attention", ("tp", "cp", "dp", "pp")),
        ("expert", ("etp", "ep", "pp")),
    ):
        for i, d_a in enumerate(grid_dims):
            for d_b in grid_dims[i + 1 :]:
                for r in expected_sorted:
                    inter = group_of[d_a][r] & group_of[d_b][r]
                    if len(inter) != 1:
                        raise ValueError(
                            f"{prefix}: {grid_name} process_groups {d_a!r} and {d_b!r} are not "
                            f"orthogonal at rank {r} (intersection={sorted(inter)})"
                        )
                    ab_union: set[int] = set()
                    for x in group_of[d_a][r]:
                        ab_union.update(group_of[d_b][x])
                    ba_union: set[int] = set()
                    for y in group_of[d_b][r]:
                        ba_union.update(group_of[d_a][y])
                    if ab_union != ba_union:
                        raise ValueError(
                            f"{prefix}: {grid_name} grid {d_a!r}/{d_b!r} fails Cartesian "
                            f"commutation at rank {r}"
                        )
                # Ordered coordinate check: within each d_a group, d_b coordinate is constant
                for g in normalized[d_a]:
                    b_coords = {pos_of[d_b][r] for r in g}
                    if len(b_coords) != 1:
                        raise ValueError(
                            f"{prefix}: {grid_name} group {d_a!r} {g} varies {d_b!r} coordinates "
                            f"{sorted(b_coords)} (ordered Cartesian violation)"
                        )
                for g in normalized[d_b]:
                    a_coords = {pos_of[d_a][r] for r in g}
                    if len(a_coords) != 1:
                        raise ValueError(
                            f"{prefix}: {grid_name} group {d_b!r} {g} varies {d_a!r} coordinates "
                            f"{sorted(a_coords)} (ordered Cartesian violation)"
                        )
    # BFS connectivity check over attention grid must visit every rank
    start_r = expected_sorted[0]
    visited: set[int] = {start_r}
    frontier = [start_r]
    while frontier:
        cur = frontier.pop()
        for dim in ("tp", "cp", "dp", "pp"):
            for nxt in group_of[dim][cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    frontier.append(nxt)
    if visited != actual_global_ranks:
        raise ValueError(
            f"{prefix}: attention Cartesian grid is not connected "
            f"(reached {len(visited)} of {len(actual_global_ranks)} ranks)"
        )
    # ALL non-PP groups (tp, cp, dp, sp, ep, etp) must lie strictly inside a single PP stage
    pp_stage_of = _pp_stage_map(normalized["pp"])
    for non_pp_dim in ("tp", "cp", "dp", "sp", "ep", "etp"):
        for g_idx, g in enumerate(normalized[non_pp_dim]):
            stages = {pp_stage_of[r] for r in g}
            if len(stages) > 1:
                raise ValueError(
                    f"{prefix}: {non_pp_dim} group[{g_idx}] {g} crosses multiple PP stages "
                    f"({sorted(stages)})"
                )
    return normalized


def _validate_phase(phase: Mapping[str, Any], *, rank_role: str, ctx: str) -> None:
    if not isinstance(phase, Mapping):
        raise ValueError(f"{ctx} must be a mapping")
    _reject_extra_keys(phase, _PHASE_KEYS, ctx=ctx)
    _require_non_empty_str(phase.get("name"), field=f"{ctx}.name")
    phase_role = _require_non_empty_str(phase.get("role"), field=f"{ctx}.role")
    if phase_role != rank_role:
        raise ValueError(f"{ctx}: phase.role ({phase_role!r}) must match rank.role ({rank_role!r})")
    _require_non_empty_str(phase.get("lifecycle_window"), field=f"{ctx}.lifecycle_window")
    _require_non_empty_str(phase.get("buffer_lifetime"), field=f"{ctx}.buffer_lifetime")
    _require_bool(phase.get("has_unknown_workspace"), field=f"{ctx}.has_unknown_workspace")
    node_shared = _require_bool(phase.get("node_shared_host"), field=f"{ctx}.node_shared_host")
    if node_shared:
        _require_non_empty_str(phase.get("shared_resource_id"), field=f"{ctx}.shared_resource_id")

    device = phase.get("device")
    if not isinstance(device, Mapping):
        raise ValueError(f"{ctx}.device must be a mapping")
    _reject_extra_keys(device, _DEVICE_KEYS, ctx=f"{ctx}.device")
    for key in DEVICE_MEMORY_COMPONENTS:
        if key not in device:
            raise ValueError(f"{ctx}.device missing component {key!r}")
        _require_optional_exact_int(device[key], field=f"{ctx}.device.{key}", minimum=0)
    if "allocator_overhead_bytes" not in phase:
        raise ValueError(f"{ctx} missing 'allocator_overhead_bytes'")
    _require_optional_exact_int(
        phase["allocator_overhead_bytes"], field=f"{ctx}.allocator_overhead_bytes", minimum=0
    )

    host = phase.get("host")
    if not isinstance(host, Mapping):
        raise ValueError(f"{ctx}.host must be a mapping")
    _reject_extra_keys(host, _HOST_KEYS, ctx=f"{ctx}.host")
    for key in HOST_MEMORY_COMPONENTS:
        if key not in host:
            raise ValueError(f"{ctx}.host missing component {key!r}")
        _require_optional_exact_int(host[key], field=f"{ctx}.host.{key}", minimum=0)
    if "host_overhead_bytes" not in phase:
        raise ValueError(f"{ctx} missing 'host_overhead_bytes'")
    _require_optional_exact_int(
        phase["host_overhead_bytes"], field=f"{ctx}.host_overhead_bytes", minimum=0
    )


def _compute_actual_cross_node_flags(
    role_groups: Mapping[str, dict[str, list[list[int]]]],
    node_of: Mapping[tuple[str, int], str],
) -> dict[str, bool]:
    ep_cross = False
    tp_cp_cross = False
    pp_cross = False
    for role, groups in role_groups.items():
        if any(len({node_of[(role, r)] for r in g}) > 1 for g in groups["ep"]):
            ep_cross = True
        if any(len({node_of[(role, r)] for r in g}) > 1 for g in groups["tp"] + groups["cp"]):
            tp_cp_cross = True
        if any(len({node_of[(role, r)] for r in g}) > 1 for g in groups["pp"]):
            pp_cross = True
    return {"ep": ep_cross, "tp_cp": tp_cp_cross, "pp": pp_cross}


def _validate_network(
    network: Mapping[str, Any],
    *,
    node_count: int,
    actual_cross: Mapping[str, bool],
) -> None:
    if not isinstance(network, Mapping):
        raise ValueError("network must be a mapping")
    ep_flag = _require_bool(
        network.get("cross_node_ep_expected"), field="network.cross_node_ep_expected"
    )
    tp_cp_flag = _require_bool(
        network.get("cross_node_tp_cp_expected"), field="network.cross_node_tp_cp_expected"
    )
    pp_flag = _require_bool(
        network.get("cross_node_pp_expected"), field="network.cross_node_pp_expected"
    )

    if node_count == 1:
        if network.get("scope") != "single_node":
            raise ValueError("single_node scenario must set network.scope='single_node'")
        for key in ("inter_node_fabric", *REQUIRED_MULTI_NODE_NETWORK_FIELDS):
            if network.get(key) not in (None, ""):
                raise ValueError(
                    f"single_node scenario must not fabricate inter-node field network.{key}"
                )
        if ep_flag or tp_cp_flag or pp_flag:
            raise ValueError("single_node scenario cannot set cross_node_*_expected=True")
        return

    if network.get("scope") != "multi_node":
        raise ValueError("multi_node scenario must set network.scope='multi_node'")
    prov = network.get("provisioning_status", "pending")
    if prov not in VALID_PROVISIONING_STATUSES:
        raise ValueError(
            f"network.provisioning_status must be one of {sorted(VALID_PROVISIONING_STATUSES)}"
        )
    for key in REQUIRED_MULTI_NODE_NETWORK_FIELDS:
        _require_non_empty_str(network.get(key), field=f"network.{key}")
    if ep_flag != actual_cross["ep"]:
        raise ValueError(
            f"network.cross_node_ep_expected ({ep_flag}) contradicts actual process_groups "
            f"({actual_cross['ep']})"
        )
    if tp_cp_flag != actual_cross["tp_cp"]:
        raise ValueError(
            f"network.cross_node_tp_cp_expected ({tp_cp_flag}) contradicts actual process_groups "
            f"({actual_cross['tp_cp']})"
        )
    if pp_flag != actual_cross["pp"]:
        raise ValueError(
            f"network.cross_node_pp_expected ({pp_flag}) contradicts actual process_groups "
            f"({actual_cross['pp']})"
        )
    if not (ep_flag or tp_cp_flag or pp_flag):
        raise ValueError(
            "multi_node scenario must have real cross-node EP, TP/CP, or PP traffic "
            "(independent replicas do not satisfy RFC #642)"
        )


def _validate_measurement(
    measurement: Mapping[str, Any],
    *,
    scenario: Mapping[str, Any],
    ranks: Sequence[Mapping[str, Any]],
) -> None:
    if not isinstance(measurement, Mapping):
        raise ValueError("measurement must be a mapping")
    _reject_extra_keys(measurement, _MEASUREMENT_KEYS, ctx="measurement")
    status = measurement.get("status")
    if status not in VALID_MEASUREMENT_STATUSES:
        allowed = sorted(VALID_MEASUREMENT_STATUSES)
        raise ValueError(f"measurement.status must be one of {allowed}, got {status!r}")

    if status == "pending":
        for field in (
            "rank_peaks",
            "host_peaks",
            "command",
            "collection_method",
            "run_identity",
        ):
            if measurement.get(field) is not None:
                raise ValueError(f"pending measurement must leave {field!r} as null/None")
        evidence = measurement.get("evidence_refs")
        if evidence not in (None, []):
            raise ValueError("pending measurement must not carry evidence_refs")
        return

    # Multi-node measured runs must explicitly declare provisioning_status='provisioned'
    if scenario["node_count"] >= 2:
        net = scenario["network"]
        if net.get("provisioning_status") != "provisioned":
            raise ValueError(
                "measured multi_node scenario requires explicit provisioning_status='provisioned'"
            )
        for field in ("inter_node_fabric", *REQUIRED_MULTI_NODE_NETWORK_FIELDS):
            val = str(net.get(field, ""))
            if _UNPROVISIONED_PLACEHOLDER_RE.search(val):
                raise ValueError(
                    f"measured multi_node network.{field} ({val!r}) cannot contain "
                    "unprovisioned placeholder words"
                )

    _require_non_empty_str(measurement.get("command"), field="measurement.command")
    _require_non_empty_str(
        measurement.get("collection_method"), field="measurement.collection_method"
    )
    evidence = measurement.get("evidence_refs")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("measured measurement requires non-empty evidence_refs")
    for idx, ref in enumerate(evidence):
        _require_non_empty_str(ref, field=f"measurement.evidence_refs[{idx}]")

    run_identity = measurement.get("run_identity")
    if not isinstance(run_identity, Mapping):
        raise ValueError("measured measurement requires run_identity mapping")
    _reject_extra_keys(run_identity, _RUN_IDENTITY_KEYS, ctx="measurement.run_identity")
    for identity_field in _RUN_IDENTITY_KEYS:
        id_val = run_identity.get(identity_field)
        if identity_field == "software_stack":
            if not isinstance(id_val, Mapping) or not id_val:
                raise ValueError(
                    "measured measurement.run_identity.software_stack must be non-empty"
                )
            for sw_k, sw_v in id_val.items():
                _require_non_empty_str(sw_k, field="measurement.run_identity.software_stack key")
                _require_non_empty_str(
                    sw_v, field=f"measurement.run_identity.software_stack[{sw_k!r}]"
                )
        else:
            _require_non_empty_str(id_val, field=f"measurement.run_identity.{identity_field}")

    if run_identity["model_manifest_id"] != TASK1_MODEL_MANIFEST_ID:
        raise ValueError(
            f"measurement.run_identity.model_manifest_id must equal {TASK1_MODEL_MANIFEST_ID!r}"
        )
    if run_identity["model_id"] != TASK1_MODEL_ID:
        raise ValueError(f"measurement.run_identity.model_id must equal {TASK1_MODEL_ID!r}")
    if run_identity["model_revision"] != TASK1_MODEL_REVISION:
        raise ValueError(
            f"measurement.run_identity.model_revision must equal {TASK1_MODEL_REVISION!r}"
        )
    hw_id = str(run_identity["hardware_identity"]).strip()
    match = _HARDWARE_IDENTITY_RE.match(hw_id)
    if match is None:
        raise ValueError(
            f"measurement.run_identity.hardware_identity ({hw_id!r}) must match "
            "'<nodes>x<gpus_per_node> <device_model>'"
        )
    id_nodes = int(match.group(1))
    id_devs = int(match.group(2))
    id_model = match.group(3).strip()
    if id_nodes != scenario["node_count"] or id_devs != scenario["devices_per_node"]:
        raise ValueError(
            f"measurement.run_identity.hardware_identity topology {id_nodes}x{id_devs} "
            f"does not match scenario {scenario['node_count']}x{scenario['devices_per_node']}"
        )
    if id_model != str(scenario["device_model"]):
        raise ValueError(
            f"measurement.run_identity.hardware_identity model ({id_model!r}) does not match "
            f"scenario device_model ({scenario['device_model']!r})"
        )

    expected_rank_keys = {(r["node_id"], r["role"], r["local_rank"], r["device_id"]) for r in ranks}
    rank_peaks = measurement.get("rank_peaks")
    if not isinstance(rank_peaks, list) or len(rank_peaks) != len(expected_rank_keys):
        raise ValueError(
            f"measured measurement.rank_peaks must have exactly {len(expected_rank_keys)} entries"
        )
    seen_rank_keys: set[tuple[str, str, int, int]] = set()
    for idx, entry in enumerate(rank_peaks):
        if not isinstance(entry, Mapping):
            raise ValueError(f"measurement.rank_peaks[{idx}] must be a mapping")
        _reject_extra_keys(entry, _RANK_PEAK_KEYS, ctx=f"measurement.rank_peaks[{idx}]")
        rank_key = (
            _require_non_empty_str(entry.get("node_id"), field=f"rank_peaks[{idx}].node_id"),
            _require_non_empty_str(entry.get("role"), field=f"rank_peaks[{idx}].role"),
            require_exact_int(
                entry.get("local_rank"), field=f"rank_peaks[{idx}].local_rank", minimum=0
            ),
            require_exact_int(
                entry.get("device_id"), field=f"rank_peaks[{idx}].device_id", minimum=0
            ),
        )
        if rank_key in seen_rank_keys or rank_key not in expected_rank_keys:
            raise ValueError(
                f"measurement.rank_peaks[{idx}] has invalid or duplicate rank {rank_key}"
            )
        seen_rank_keys.add(rank_key)
        alloc = require_exact_int(
            entry.get("allocated_peak_bytes"),
            field=f"rank_peaks[{idx}].allocated_peak_bytes",
            minimum=0,
            maximum=INT64_MAX,
        )
        resv = require_exact_int(
            entry.get("reserved_peak_bytes"),
            field=f"rank_peaks[{idx}].reserved_peak_bytes",
            minimum=0,
            maximum=INT64_MAX,
        )
        if resv < alloc:
            raise ValueError(
                f"measurement.rank_peaks[{idx}]: reserved_peak_bytes ({resv}) < "
                f"allocated_peak_bytes ({alloc})"
            )

    expected_nodes = {r["node_id"] for r in ranks}
    host_peaks = measurement.get("host_peaks")
    if not isinstance(host_peaks, list) or len(host_peaks) != len(expected_nodes):
        raise ValueError(
            f"measured measurement.host_peaks must have exactly {len(expected_nodes)} entries"
        )
    seen_nodes: set[str] = set()
    for idx, entry in enumerate(host_peaks):
        if not isinstance(entry, Mapping):
            raise ValueError(f"measurement.host_peaks[{idx}] must be a mapping")
        _reject_extra_keys(entry, _HOST_PEAK_KEYS, ctx=f"measurement.host_peaks[{idx}]")
        nid = _require_non_empty_str(entry.get("node_id"), field=f"host_peaks[{idx}].node_id")
        if nid in seen_nodes or nid not in expected_nodes:
            raise ValueError(f"measurement.host_peaks[{idx}] has invalid or duplicate node {nid!r}")
        seen_nodes.add(nid)
        require_exact_int(
            entry.get("host_peak_bytes"),
            field=f"host_peaks[{idx}].host_peak_bytes",
            minimum=0,
            maximum=INT64_MAX,
        )


def _validate_windows(
    phase_overlap: Mapping[str, Any],
    *,
    present_roles: set[str],
    placement_mode: str,
    time_mux: bool,
    schedule: Sequence[Any],
    shared_physical_device: bool,
) -> list[dict[str, Any]]:
    if not isinstance(phase_overlap, Mapping):
        raise ValueError("phase_overlap must be a mapping")
    raw_windows = phase_overlap.get("windows")
    if not isinstance(raw_windows, list) or not raw_windows:
        raise ValueError("phase_overlap.windows must be a non-empty list")

    seen_names: set[str] = set()
    covered_roles: set[str] = set()
    normalized: list[dict[str, Any]] = []
    has_overlapping_roles = False
    for idx, item in enumerate(raw_windows):
        if not isinstance(item, Mapping):
            raise ValueError(f"phase_overlap.windows[{idx}] must be a mapping")
        w_name = _require_non_empty_str(
            item.get("window"), field=f"phase_overlap.windows[{idx}].window"
        )
        if w_name in seen_names:
            raise ValueError(f"duplicate window {w_name!r} in phase_overlap.windows")
        seen_names.add(w_name)
        roles = item.get("roles")
        if not isinstance(roles, list) or not roles:
            raise ValueError(f"phase_overlap.windows[{idx}].roles must be a non-empty list")
        role_set: set[str] = set()
        for r in roles:
            if not isinstance(r, str) or r not in VALID_ROLES:
                raise ValueError(f"phase_overlap.windows[{idx}].roles contains invalid role {r!r}")
            if r in role_set:
                raise ValueError(f"duplicate role {r!r} in window {w_name!r}")
            role_set.add(r)
        if len(role_set) > 1:
            has_overlapping_roles = True
        covered_roles.update(role_set)
        normalized.append({"window": w_name, "roles": sorted(role_set)})

    missing_roles = sorted(present_roles - covered_roles)
    if missing_roles:
        raise ValueError(f"phase_overlap.windows fails to cover roles {missing_roles}")

    overlap_declared = _require_bool(
        phase_overlap.get("train_rollout_overlap"), field="phase_overlap.train_rollout_overlap"
    )
    if overlap_declared != has_overlapping_roles:
        raise ValueError(
            f"phase_overlap.train_rollout_overlap ({overlap_declared}) contradicts actual "
            f"window role overlap ({has_overlapping_roles})"
        )

    if shared_physical_device:
        if placement_mode == "colocated_time_multiplexed":
            if not time_mux or not schedule:
                raise ValueError(
                    "colocated_time_multiplexed with shared physical devices requires "
                    "time_multiplexed=True and non-empty time_multiplexing_schedule"
                )
            if has_overlapping_roles:
                raise ValueError(
                    "colocated_time_multiplexed windows must not overlap training and rollout"
                )
        elif placement_mode == "colocated_concurrent":
            if not has_overlapping_roles:
                raise ValueError(
                    "colocated_concurrent with shared physical devices requires overlapping window"
                )

    if time_mux:
        _validate_schedule_entries(schedule, expected_windows=normalized)
    elif schedule not in ([], None):
        raise ValueError("time_multiplexing_schedule must be empty when time_multiplexed=False")
    return normalized


def validate_scenario(
    scenario: Mapping[str, Any],
    *,
    model_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly validate one capacity/topology scenario definition and return normalized dict."""
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario must be a mapping")
    for key in _REQUIRED_COMMON_SCENARIO_KEYS:
        if key not in scenario:
            raise ValueError(f"scenario missing required key {key!r}")

    if "ranks" not in scenario:
        if model_manifest is None:
            raise ValueError("Declarative scenario without 'ranks' requires model_manifest")
        working: dict[str, Any] = expand_declarative_scenario(scenario, model_manifest)
    else:
        if "phase_overhead_defaults" in scenario:
            raise ValueError(
                "Scenario must be either compact declarative (phase_overhead_defaults) or "
                "expanded (ranks), not both"
            )
        if scenario["ranks"] is None:
            raise ValueError("ranks must be a non-empty list")
        working = dict(scenario)

    _require_non_empty_str(working["scenario_id"], field="scenario_id")
    _require_non_empty_str(working["description"], field="description")
    _require_non_empty_str(working["device_model"], field="device_model")

    purpose = working.get("purpose", "planning")
    if purpose not in VALID_PURPOSES:
        raise ValueError(f"purpose must be one of {sorted(VALID_PURPOSES)}, got {purpose!r}")
    hw_ref_status = working.get("hardware_reference_status", "task3_single_h100_reference")
    if hw_ref_status not in VALID_HW_REF_STATUSES:
        raise ValueError(f"Invalid hardware_reference_status {hw_ref_status!r}")
    if "H200" in working["device_model"] and hw_ref_status != "independent_planning_target":
        raise ValueError(
            "H200 scenario must set hardware_reference_status='independent_planning_target'"
        )

    eligible = _require_bool(
        working["ordinary_baseline_eligible"], field="ordinary_baseline_eligible"
    )
    mtp = working["mtp"]
    if not isinstance(mtp, Mapping):
        raise ValueError("mtp must be a mapping")
    mtp_enabled = _require_bool(mtp.get("enabled"), field="mtp.enabled")
    if mtp_enabled and eligible:
        raise ValueError("MTP-enabled scenario cannot claim ordinary_baseline_eligible=True")

    dev_cap_bytes = device_unit_bytes(
        working["device_memory_capacity"], working["device_memory_unit"]
    )
    if hw_ref_status == "task3_single_h100_reference":
        if working["device_model"] != TASK3_H100_GPU_MODEL or dev_cap_bytes != (
            TASK3_H100_CANONICAL_BYTES
        ):
            raise ValueError(
                f"task3_single_h100_reference requires exact model {TASK3_H100_GPU_MODEL!r} and "
                f"nominal capacity {TASK3_H100_CANONICAL_BYTES} B decimal SI, got "
                f"{working['device_model']!r} / {dev_cap_bytes} B"
            )
    _require_optional_exact_int(
        working["host_memory_capacity_bytes"], field="host_memory_capacity_bytes", minimum=0
    )
    node_count = require_exact_int(working["node_count"], field="node_count", minimum=1)
    devices_per_node = require_exact_int(
        working["devices_per_node"], field="devices_per_node", minimum=1
    )
    total_physical_gpus = checked_product(node_count, devices_per_node, field="total_physical_gpus")

    headroom = working["headroom"]
    if not isinstance(headroom, Mapping):
        raise ValueError("headroom must be a mapping")
    require_exact_int(headroom.get("device_bytes"), field="headroom.device_bytes", minimum=0)
    require_exact_int(headroom.get("host_bytes"), field="headroom.host_bytes", minimum=0)

    _validate_workload(working["workload"])

    placement = working["placement"]
    if not isinstance(placement, Mapping):
        raise ValueError("placement must be a mapping")
    mode = placement.get("mode")
    if mode not in VALID_PLACEMENT_MODES:
        raise ValueError(
            f"placement.mode must be one of {sorted(VALID_PLACEMENT_MODES)}, got {mode!r}"
        )
    train_gpus = require_exact_int(
        placement.get("train_gpu_count"), field="placement.train_gpu_count", minimum=0
    )
    rollout_gpus = require_exact_int(
        placement.get("rollout_gpu_count"), field="placement.rollout_gpu_count", minimum=0
    )
    time_mux = _require_bool(placement.get("time_multiplexed"), field="placement.time_multiplexed")
    schedule = placement.get("time_multiplexing_schedule")
    if not isinstance(schedule, list):
        raise ValueError("placement.time_multiplexing_schedule must be a list")

    if train_gpus > total_physical_gpus or rollout_gpus > total_physical_gpus:
        raise ValueError(
            f"Role GPU count (train={train_gpus}, rollout={rollout_gpus}) exceeds "
            f"total physical GPUs ({total_physical_gpus})"
        )
    if train_gpus + rollout_gpus > total_physical_gpus:
        if mode == "disaggregated":
            raise ValueError(
                "disaggregated placement cannot exceed total physical GPUs with "
                "train_gpu_count + rollout_gpu_count"
            )
        explicit_concurrent = (
            mode == "colocated_concurrent"
            and placement.get("explicit_concurrent_colocation") is True
        )
        if not explicit_concurrent and (not time_mux or not schedule):
            raise ValueError(
                f"Combined train ({train_gpus}) + rollout ({rollout_gpus}) exceeds "
                f"total physical GPUs ({total_physical_gpus}); explicit time_multiplexing "
                "with a non-overlapping schedule (or explicit_concurrent_colocation=True) "
                "is required"
            )

    ranks = working["ranks"]
    if not isinstance(ranks, list) or not ranks:
        raise ValueError("ranks must be a non-empty list")

    seen_local: set[tuple[str, str, int]] = set()
    seen_device_role: set[tuple[str, str, int]] = set()
    seen_global_role: set[tuple[str, int]] = set()
    physical_device_roles: dict[tuple[str, int], set[str]] = {}
    role_counts: dict[str, int] = {"training": 0, "rollout": 0}
    role_global_ranks: dict[str, set[int]] = {"training": set(), "rollout": set()}
    node_of_role_rank: dict[tuple[str, int], str] = {}
    distinct_nodes: set[str] = set()

    for idx, rank in enumerate(ranks):
        if not isinstance(rank, Mapping):
            raise ValueError(f"ranks[{idx}] must be a mapping")
        nid = _require_non_empty_str(rank.get("node_id"), field=f"ranks[{idx}].node_id")
        role = _require_non_empty_str(rank.get("role"), field=f"ranks[{idx}].role")
        if role not in role_counts:
            raise ValueError(f"ranks[{idx}].role must be 'training' or 'rollout', got {role!r}")
        global_rank = require_exact_int(
            rank.get("global_rank"), field=f"ranks[{idx}].global_rank", minimum=0
        )
        local_rank = require_exact_int(
            rank.get("local_rank"), field=f"ranks[{idx}].local_rank", minimum=0
        )
        device_id = require_exact_int(
            rank.get("device_id"), field=f"ranks[{idx}].device_id", minimum=0
        )
        if device_id >= devices_per_node:
            raise ValueError(
                f"ranks[{idx}].device_id ({device_id}) out of range [0, {devices_per_node})"
            )
        if local_rank >= devices_per_node:
            raise ValueError(
                f"ranks[{idx}].local_rank ({local_rank}) out of range [0, {devices_per_node})"
            )
        if (nid, role, local_rank) in seen_local:
            raise ValueError(f"duplicate local_rank for {(nid, role, local_rank)}")
        if (nid, role, device_id) in seen_device_role:
            raise ValueError(f"duplicate device_id for {(nid, role, device_id)}")
        if (role, global_rank) in seen_global_role:
            raise ValueError(f"duplicate global_rank for {(role, global_rank)}")
        seen_local.add((nid, role, local_rank))
        seen_device_role.add((nid, role, device_id))
        seen_global_role.add((role, global_rank))
        distinct_nodes.add(nid)
        role_counts[role] += 1
        role_global_ranks[role].add(global_rank)
        node_of_role_rank[(role, global_rank)] = nid
        physical_device_roles.setdefault((nid, device_id), set()).add(role)

        phases = rank.get("phases")
        if not isinstance(phases, list) or not phases:
            raise ValueError(f"ranks[{idx}].phases must be a non-empty list")
        for p_idx, phase in enumerate(phases):
            _validate_phase(phase, rank_role=role, ctx=f"ranks[{idx}].phases[{p_idx}]")

    if len(distinct_nodes) != node_count:
        raise ValueError(
            f"ranks span {len(distinct_nodes)} distinct nodes, expected node_count={node_count}"
        )
    shared_phys = any(len(roles) > 1 for roles in physical_device_roles.values())
    if mode == "disaggregated" and shared_phys:
        raise ValueError("disaggregated placement cannot share a physical device across roles")
    if role_counts["training"] != train_gpus or role_counts["rollout"] != rollout_gpus:
        raise ValueError(
            f"rank counts {role_counts} do not match placement "
            f"(training={train_gpus}, rollout={rollout_gpus})"
        )

    present_roles = {role for role, cnt in role_counts.items() if cnt > 0}
    windows = _validate_windows(
        working["phase_overlap"],
        present_roles=present_roles,
        placement_mode=mode,
        time_mux=time_mux,
        schedule=schedule,
        shared_physical_device=shared_phys,
    )
    window_names = {w["window"] for w in windows}
    window_roles = {w["window"]: set(w["roles"]) for w in windows}
    hit_window_roles: set[tuple[str, str]] = set()
    active_ranks_by_win_role: dict[tuple[str, str], set[int]] = {}
    active_roles_by_win_phys: dict[tuple[str, tuple[str, int]], set[str]] = {}
    for idx, rank in enumerate(ranks):
        for p_idx, phase in enumerate(rank["phases"]):
            w_name = phase["lifecycle_window"]
            if w_name not in window_names:
                raise ValueError(
                    f"ranks[{idx}].phases[{p_idx}] references unlisted window {w_name!r}"
                )
            if rank["role"] not in window_roles[w_name]:
                raise ValueError(
                    f"ranks[{idx}].phases[{p_idx}] role {rank['role']!r} not in window {w_name!r}"
                )
            hit_window_roles.add((w_name, str(rank["role"])))
            active_ranks_by_win_role.setdefault((w_name, str(rank["role"])), set()).add(
                int(rank["global_rank"])
            )
            active_roles_by_win_phys.setdefault(
                (w_name, (str(rank["node_id"]), int(rank["device_id"]))), set()
            ).add(str(rank["role"]))
    for w in windows:
        for role_name in w["roles"]:
            if role_name in present_roles and (w["window"], role_name) not in hit_window_roles:
                raise ValueError(
                    f"phase_overlap window {w['window']!r} declares role {role_name!r} with no "
                    "matching phase (phantom/empty window)"
                )
    if shared_phys:
        has_real_same_dev_overlap = any(len(rs) > 1 for rs in active_roles_by_win_phys.values())
        if mode == "colocated_concurrent" and not has_real_same_dev_overlap:
            raise ValueError(
                "colocated_concurrent requires at least one physical device hosting both "
                "training and rollout in the same window"
            )
        if mode == "colocated_time_multiplexed" and has_real_same_dev_overlap:
            raise ValueError(
                "colocated_time_multiplexed cannot host both training and rollout on the same "
                "physical device in the same window"
            )

    parallelism = working["parallelism"]
    if not isinstance(parallelism, Mapping):
        raise ValueError("parallelism must be a mapping")
    num_experts = (
        require_exact_int(
            model_manifest["model_identity"]["config_fingerprint"]["num_experts"],
            field="num_experts",
            minimum=1,
        )
        if model_manifest is not None
        else 256
    )
    role_groups: dict[str, dict[str, list[list[int]]]] = {}
    for role, expected_count in role_counts.items():
        if expected_count == 0:
            continue
        if role not in parallelism:
            raise ValueError(f"parallelism missing role {role!r}")
        role_groups[role] = _validate_process_groups(
            role,
            parallelism[role],
            actual_global_ranks=role_global_ranks[role],
            num_experts=num_experts,
        )

    # Every active (window, role) must contain complete collective groups; include DP for
    # synchronized training windows (train_fwd_bwd_opt) without restricting independent rollout DP
    for (w_name, role_name), active_rs in active_ranks_by_win_role.items():
        groups = role_groups[role_name]
        check_dims = (
            ("tp", "cp", "ep", "etp", "pp", "dp")
            if role_name == "training"
            else ("tp", "cp", "ep", "etp", "pp")
        )
        for dim in check_dims:
            for g_idx, g in enumerate(groups[dim]):
                g_set = set(g)
                inter = g_set & active_rs
                if inter and inter != g_set:
                    raise ValueError(
                        f"window {w_name!r} role {role_name!r} splits {dim} group[{g_idx}] {g}; "
                        f"only {sorted(inter)} active"
                    )

    kv = working["kv_replication"]
    if not isinstance(kv, Mapping):
        raise ValueError("kv_replication must be a mapping")
    shard_source = kv.get("shard_source")
    if not isinstance(shard_source, str) or shard_source not in VALID_KV_SHARD_SOURCES:
        raise ValueError(
            f"kv_replication.shard_source must be one of {sorted(VALID_KV_SHARD_SOURCES)}, "
            f"got {shard_source!r}"
        )
    kv_total_heads = require_exact_int(
        kv.get("total_kv_heads"), field="kv_replication.total_kv_heads", minimum=1
    )
    kv_tp_size = require_exact_int(kv.get("tp_size"), field="kv_replication.tp_size", minimum=1)
    if kv_tp_size > MAX_REASONABLE_RANKS:
        raise ValueError(
            f"kv_replication.tp_size ({kv_tp_size}) exceeds MAX_REASONABLE_RANKS "
            f"({MAX_REASONABLE_RANKS})"
        )
    if "rollout" in parallelism and kv_tp_size != parallelism["rollout"]["tp"]:
        raise ValueError(
            f"kv_replication.tp_size ({kv_tp_size}) must match rollout tp "
            f"({parallelism['rollout']['tp']})"
        )
    kv_rep_factor = _require_optional_exact_int(
        kv.get("replication_factor"), field="kv_replication.replication_factor", minimum=1
    )
    kv_per_rank = resolve_kv_heads_per_rank(
        kv_total_heads,
        kv_tp_size,
        replication_factor=kv_rep_factor,
        per_rank_kv_heads=kv.get("per_rank_kv_heads"),
    )

    # Mandatory complete rollout engine identity & per-engine group boundaries (SGLang)
    if rollout_gpus > 0:
        for req_eng_key in (
            "rollout_engine_gpus",
            "num_rollout_engines",
            "rollout_engine_stage_gpus",
        ):
            if req_eng_key not in placement:
                raise ValueError(f"placement.{req_eng_key} is required when rollout_gpus > 0")
        eng_gpus = require_exact_int(
            placement["rollout_engine_gpus"], field="placement.rollout_engine_gpus", minimum=1
        )
        if rollout_gpus % eng_gpus != 0:
            raise ValueError(
                f"rollout_gpu_count ({rollout_gpus}) must be divisible by "
                f"rollout_engine_gpus ({eng_gpus})"
            )
        expected_n_eng = rollout_gpus // eng_gpus
        n_eng = require_exact_int(
            placement["num_rollout_engines"], field="placement.num_rollout_engines", minimum=1
        )
        if n_eng != expected_n_eng:
            raise ValueError(
                f"num_rollout_engines ({n_eng}) * rollout_engine_gpus ({eng_gpus}) != "
                f"rollout_gpu_count ({rollout_gpus})"
            )
        r_par = parallelism["rollout"]
        r_pp = int(r_par["pp"])
        if eng_gpus % r_pp != 0:
            raise ValueError(
                f"rollout_engine_gpus ({eng_gpus}) must be divisible by rollout pp ({r_pp})"
            )
        stage_w = eng_gpus // r_pp
        declared_sw = require_exact_int(
            placement["rollout_engine_stage_gpus"],
            field="placement.rollout_engine_stage_gpus",
            minimum=1,
        )
        if declared_sw != stage_w:
            raise ValueError(
                f"rollout_engine_stage_gpus ({declared_sw}) != "
                f"rollout_engine_gpus // rollout_pp ({stage_w})"
            )
        attn_min = checked_product(int(r_par["tp"]), int(r_par["cp"]), field="rollout_attn_tp_cp")
        if stage_w % attn_min != 0:
            raise ValueError(
                f"rollout_engine_gpus per stage ({stage_w}) is incompatible with "
                f"rollout tp*cp ({attn_min}) (SGLang runtime_context.py:294-310)"
            )
        moe_min = checked_product(int(r_par["ep"]), int(r_par["etp"]), field="rollout_moe_ep_etp")
        if stage_w % moe_min != 0:
            raise ValueError(
                f"rollout_engine_gpus per stage ({stage_w}) is incompatible with "
                f"rollout ep*etp ({moe_min}) (SGLang runtime_context.py:294-310)"
            )
        # NO TP/CP/ETP/EP/PP group may cross independent rollout engine boundaries!
        r_offset = _require_optional_exact_int(
            r_par.get("global_rank_offset"),
            field="parallelism.rollout.global_rank_offset",
            minimum=0,
        )
        base_r = 0 if r_offset is None else r_offset
        for eng_dim in ("tp", "cp", "etp", "ep", "pp"):
            for g_idx, g in enumerate(role_groups["rollout"][eng_dim]):
                eng_ids = {(gr - base_r) // eng_gpus for gr in g}
                if len(eng_ids) > 1:
                    raise ValueError(
                        f"rollout {eng_dim} group[{g_idx}] {g} spans multiple "
                        f"{eng_gpus}-GPU engines ({sorted(eng_ids)})"
                    )

    gdn = working["gdn_sharding"]
    if not isinstance(gdn, Mapping):
        raise ValueError("gdn_sharding must be a mapping")
    for gdn_key in (
        "num_gdn_layers",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "conv_state_width",
    ):
        require_exact_int(gdn.get(gdn_key), field=f"gdn_sharding.{gdn_key}", minimum=1)
    if gdn["conv_state_width"] > gdn["linear_conv_kernel_dim"]:
        raise ValueError("gdn_sharding.conv_state_width cannot exceed linear_conv_kernel_dim")
    state_dtype = _require_non_empty_str(gdn.get("state_dtype"), field="gdn_sharding.state_dtype")
    conv_dtype = _require_non_empty_str(gdn.get("conv_dtype"), field="gdn_sharding.conv_dtype")
    require_dtype_bytes(state_dtype, field="gdn_sharding.state_dtype")
    require_dtype_bytes(conv_dtype, field="gdn_sharding.conv_dtype")

    # Deterministic check against Task 1 model_manifest when supplied
    if model_manifest is not None:
        if mtp_enabled:
            raise ValueError("MTP-enabled budget validation is not supported in ordinary Task 7")
        cfg = model_manifest["model_identity"]["config_fingerprint"]
        if eligible and working["workload"]["precision"] != cfg["dtype"]:
            raise ValueError(
                f"ordinary_baseline_eligible=True requires precision={cfg['dtype']!r}, "
                f"got {working['workload']['precision']!r}"
            )
        if kv_total_heads != cfg["num_key_value_heads"]:
            raise ValueError(
                f"kv_replication.total_kv_heads ({kv_total_heads}) != Task 1 "
                f"({cfg['num_key_value_heads']})"
            )
        expected_gdn_layers = cfg["num_hidden_layers"] - (
            cfg["num_hidden_layers"] // cfg["full_attention_interval"]
        )
        expected_gdn = {
            "num_gdn_layers": expected_gdn_layers,
            "linear_num_key_heads": cfg["linear_num_key_heads"],
            "linear_num_value_heads": cfg["linear_num_value_heads"],
            "linear_key_head_dim": cfg["linear_key_head_dim"],
            "linear_value_head_dim": cfg["linear_value_head_dim"],
            "linear_conv_kernel_dim": cfg["linear_conv_kernel_dim"],
            "conv_state_width": cfg["linear_conv_kernel_dim"] - 1,
            "state_dtype": cfg["mamba_ssm_dtype"],
            "conv_dtype": cfg["dtype"],
        }
        for gk, gexp in expected_gdn.items():
            if gdn[gk] != gexp:
                raise ValueError(
                    f"gdn_sharding.{gk} ({gdn[gk]!r}) does not match Task 1 ({gexp!r})"
                )
        for role, groups in role_groups.items():
            par = parallelism[role]
            stage_of = _pp_stage_map(groups["pp"])
            tp_pos_of = _tp_pos_map(groups["tp"])
            for r in ranks:
                if r["role"] != role:
                    continue
                gr = int(r["global_rank"])
                tp_pos = tp_pos_of[gr]
                kv_local = (
                    kv_per_rank[tp_pos]
                    if par["tp"] == len(kv_per_rank)
                    else resolve_kv_heads_per_rank(
                        kv_total_heads,
                        par["tp"],
                        replication_factor=max(1, par["tp"] // kv_total_heads),
                    )[tp_pos]
                )
                expected = _derive_role_expected_bytes(
                    role=role,
                    model_manifest=model_manifest,
                    role_par=par,
                    pp_stage=stage_of[gr],
                    tp_pos=tp_pos,
                    kv_heads_on_rank=kv_local,
                    gdn=gdn,
                    workload=working["workload"],
                )
                for p in r["phases"]:
                    dev = p["device"]
                    for field in (
                        "train_weights_bytes",
                        "rollout_weights_bytes",
                        "gradients_bytes",
                        "master_params_bytes",
                        "optimizer_states_bytes",
                        "kv_cache_bytes",
                        "gdn_recurrent_state_bytes",
                        "gdn_conv_state_bytes",
                    ):
                        actual = dev[field]
                        if actual != expected[field]:
                            raise ValueError(
                                f"{working['scenario_id']} rank {role}:{gr} phase {p['name']!r}: "
                                f"{field} ({actual}) does not match Task 1 derived "
                                f"({expected[field]})"
                            )
                    if role == "training":
                        actual_off = p["host"]["cpu_optimizer_offload_bytes"]
                        if actual_off != expected["cpu_optimizer_offload_bytes"]:
                            raise ValueError(
                                f"{working['scenario_id']} rank {role}:{gr}: "
                                f"cpu_optimizer_offload_bytes ({actual_off}) does not match "
                                f"derived ({expected['cpu_optimizer_offload_bytes']})"
                            )
                    elif role == "rollout":
                        if p["host"]["cpu_optimizer_offload_bytes"] not in (0, None):
                            raise ValueError(
                                f"{working['scenario_id']} rank rollout:{gr}: rollout must not "
                                "duplicate training cpu_optimizer_offload_bytes"
                            )

    actual_cross = _compute_actual_cross_node_flags(role_groups, node_of_role_rank)
    _validate_network(working["network"], node_count=node_count, actual_cross=actual_cross)
    _validate_measurement(working["measurement"], scenario=working, ranks=ranks)
    return working


def _evaluate_phase(phase: Mapping[str, Any]) -> dict[str, Any]:
    device_map = phase["device"]
    host_map = phase["host"]
    missing_device = [k for k in DEVICE_MEMORY_COMPONENTS if device_map[k] is None]
    if phase["allocator_overhead_bytes"] is None:
        missing_device.append("allocator_overhead_bytes")
    if phase["has_unknown_workspace"]:
        missing_device.append("unknown_workspace")

    missing_host = [k for k in HOST_MEMORY_COMPONENTS if host_map[k] is None]
    if phase["host_overhead_bytes"] is None:
        missing_host.append("host_overhead_bytes")

    device_known = [device_map[k] for k in DEVICE_MEMORY_COMPONENTS if device_map[k] is not None]
    if phase["allocator_overhead_bytes"] is not None:
        device_known.append(phase["allocator_overhead_bytes"])
    device_subtotal = _checked_sum(device_known, field=f"phase.{phase['name']}.device")

    host_known = [host_map[k] for k in HOST_MEMORY_COMPONENTS if host_map[k] is not None]
    if phase["host_overhead_bytes"] is not None:
        host_known.append(phase["host_overhead_bytes"])
    host_subtotal = _checked_sum(host_known, field=f"phase.{phase['name']}.host")

    device_complete = not missing_device
    host_complete = not missing_host
    return {
        "name": phase["name"],
        "role": phase["role"],
        "lifecycle_window": phase["lifecycle_window"],
        "buffer_lifetime": phase["buffer_lifetime"],
        "node_shared_host": phase["node_shared_host"],
        "shared_resource_id": phase.get("shared_resource_id"),
        "host_components": dict(host_map),
        "host_overhead_bytes": phase["host_overhead_bytes"],
        "device_complete": device_complete,
        "host_complete": host_complete,
        "device_missing": missing_device,
        "host_missing": missing_host,
        "device_known_subtotal_bytes": device_subtotal,
        "device_total_bytes": device_subtotal if device_complete else None,
        "host_known_subtotal_bytes": host_subtotal,
        "host_total_bytes": host_subtotal if host_complete else None,
    }


def evaluate_scenario_budget(
    scenario: Mapping[str, Any],
    *,
    model_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and compute exact integer-byte peak budgets with fail-closed fit status.

    Note: Without ``model_manifest``, this performs structural and aggregation validation only;
    pass the Task 1 model manifest for full deterministic cross-validation of weights, caches,
    GDN dimensions, and ordinary BF16 precision.
    """
    working = validate_scenario(scenario, model_manifest=model_manifest)
    device_cap = device_unit_bytes(working["device_memory_capacity"], working["device_memory_unit"])
    host_cap = working["host_memory_capacity_bytes"]
    dev_headroom = int(working["headroom"]["device_bytes"])
    host_headroom = int(working["headroom"]["host_bytes"])
    windows = working["phase_overlap"]["windows"]

    rank_reports: list[dict[str, Any]] = []
    any_unknown = host_cap is None
    known_subtotal_exceeds = False
    any_complete_exceeds = False

    window_device_known: dict[tuple[str, str, str], int] = {}
    window_device_unknown: set[tuple[str, str, str]] = set()
    window_host_known: dict[tuple[str, str], int] = {}
    window_host_unknown: set[tuple[str, str]] = set()
    shared_host_values: dict[tuple[str, str, str], tuple[dict[str, Any], Any, int, bool]] = {}
    shared_host_owners: dict[tuple[str, str, str], set[tuple[str, int]]] = {}
    # Persistent training CPU offload is node-scoped (independent of GPU colocated mode!)
    persistent_train_offload_by_node: dict[str, int] = {}
    persistent_train_offload_unknown_nodes: set[str] = set()

    for rank in working["ranks"]:
        nid = str(rank["node_id"])
        dev_str = str(rank["device_id"])
        role = str(rank["role"])
        gr = int(rank["global_rank"])
        eval_phases = [_evaluate_phase(p) for p in rank["phases"]]
        rank_dev_unknown = any(not p["device_complete"] for p in eval_phases)
        rank_host_unknown = any(not p["host_complete"] for p in eval_phases)
        if rank_dev_unknown or rank_host_unknown:
            any_unknown = True

        known_max_dev = max(p["device_known_subtotal_bytes"] for p in eval_phases)
        peak_dev = None if rank_dev_unknown else known_max_dev
        known_max_host = max(p["host_known_subtotal_bytes"] for p in eval_phases)
        peak_host = None if rank_host_unknown else known_max_host

        if _checked_add(known_max_dev, dev_headroom, field="rank_dev_with_headroom") > device_cap:
            known_subtotal_exceeds = True
            if not rank_dev_unknown:
                any_complete_exceeds = True

        # Record persistent training CPU offload once per owning training rank
        if role == "training":
            off_vals = [p["host_components"]["cpu_optimizer_offload_bytes"] for p in eval_phases]
            if any(v is None for v in off_vals):
                persistent_train_offload_unknown_nodes.add(nid)
            known_off = max((int(v) for v in off_vals if v is not None), default=0)
            persistent_train_offload_by_node[nid] = _checked_add(
                persistent_train_offload_by_node.get(nid, 0),
                known_off,
                field=f"persistent_train_offload.{nid}",
            )

        for w in windows:
            w_name = str(w["window"])
            if role not in w["roles"]:
                continue
            matching = [p for p in eval_phases if p["lifecycle_window"] == w_name]
            if not matching:
                continue

            # Independent device aggregation (max across phases in same window)
            dev_win_val = max(p["device_known_subtotal_bytes"] for p in matching)
            dev_win_unknown = any(not p["device_complete"] for p in matching)
            dkey = (nid, dev_str, w_name)
            window_device_known[dkey] = _checked_add(
                window_device_known.get(dkey, 0),
                dev_win_val,
                field=f"window_device.{dkey}",
            )
            if dev_win_unknown:
                window_device_unknown.add(dkey)

            # Independent host aggregation (exclude training cpu_optimizer_offload here when
            # colocated because it is tracked once as persistent node-level owner state)
            host_win_unknown = any(not p["host_complete"] for p in matching)
            hkey = (nid, w_name)
            if host_win_unknown:
                window_host_unknown.add(hkey)
            shared_candidates = [p for p in matching if p["node_shared_host"]]
            unshared_candidates = [p for p in matching if not p["node_shared_host"]]

            def _unshared_host_bytes(phase_item: Mapping[str, Any]) -> int:
                total = int(phase_item["host_known_subtotal_bytes"])
                if phase_item["role"] == "training":
                    off_v = phase_item["host_components"]["cpu_optimizer_offload_bytes"]
                    if off_v is not None:
                        total -= int(off_v)
                return total

            rank_unshared_host = max(
                (_unshared_host_bytes(p) for p in unshared_candidates), default=0
            )
            window_host_known[hkey] = _checked_add(
                window_host_known.get(hkey, 0),
                rank_unshared_host,
                field=f"window_host.{hkey}",
            )
            for p in shared_candidates:
                hc = p["host_components"]
                if hc["process_overhead_bytes"] not in (0, None):
                    raise ValueError(
                        "node_shared_host cannot include per-rank process_overhead_bytes"
                    )
                if hc["cpu_optimizer_offload_bytes"] not in (0, None):
                    raise ValueError(
                        "node_shared_host cannot merge distinct rank cpu_optimizer_offload_bytes"
                    )
                res_id = str(p["shared_resource_id"])
                skey = (nid, w_name, res_id)
                owner = (role, gr)
                shared_host_owners.setdefault(skey, set()).add(owner)
                comp_sig = dict(hc)
                oh_sig = p["host_overhead_bytes"]
                subtotal = int(p["host_known_subtotal_bytes"])
                if role == "training":
                    off_v = hc["cpu_optimizer_offload_bytes"]
                    if off_v is not None:
                        subtotal -= int(off_v)
                entry = (comp_sig, oh_sig, subtotal, bool(p["host_complete"]))
                if skey in shared_host_values:
                    prev_comp, prev_oh, prev_sub, prev_complete = shared_host_values[skey]
                    if (
                        prev_comp != comp_sig
                        or prev_oh != oh_sig
                        or prev_sub != subtotal
                        or prev_complete != bool(p["host_complete"])
                    ):
                        raise ValueError(
                            f"Conflicting node_shared_host components for shared_resource_id="
                            f"{res_id!r} on {nid}/{w_name}"
                        )
                    continue
                shared_host_values[skey] = entry
                window_host_known[hkey] = _checked_add(
                    window_host_known.get(hkey, 0),
                    subtotal,
                    field=f"window_shared_host.{skey}",
                )

        rank_reports.append(
            {
                "node_id": nid,
                "role": role,
                "global_rank": rank["global_rank"],
                "local_rank": rank["local_rank"],
                "device_id": rank["device_id"],
                "peak_device_bytes": peak_dev,
                "known_subtotal_max_device_bytes": known_max_dev,
                "peak_host_bytes": peak_host,
                "known_subtotal_max_host_bytes": known_max_host,
                "phases": eval_phases,
            }
        )

    # Add persistent training CPU offload EXACTLY ONCE per node window (regardless of GPU mode)
    for hkey in list(window_host_known.keys()):
        nid = hkey[0]
        window_host_known[hkey] = _checked_add(
            window_host_known[hkey],
            persistent_train_offload_by_node.get(nid, 0),
            field=f"window_persistent_offload.{hkey}",
        )
        if nid in persistent_train_offload_unknown_nodes:
            window_host_unknown.add(hkey)

    node_ids = sorted({str(r["node_id"]) for r in working["ranks"]})
    node_reports: dict[str, dict[str, Any]] = {}
    global_dev_known_max = 0
    global_host_known_max = 0
    for nid in node_ids:
        per_dev_known: dict[str, int] = {}
        per_dev_peak: dict[str, int | None] = {}
        dev_keys = sorted({k[1] for k in window_device_known if k[0] == nid})
        for dev_str in dev_keys:
            matching_dkeys = [k for k in window_device_known if k[0] == nid and k[1] == dev_str]
            max_known = max(window_device_known[k] for k in matching_dkeys)
            global_dev_known_max = max(global_dev_known_max, max_known)
            per_dev_known[dev_str] = max_known
            dev_has_unknown = any(k in window_device_unknown for k in matching_dkeys)
            per_dev_peak[dev_str] = None if dev_has_unknown else max_known
            if _checked_add(max_known, dev_headroom, field="node_dev_with_headroom") > device_cap:
                known_subtotal_exceeds = True
                if not dev_has_unknown:
                    any_complete_exceeds = True

        matching_hkeys = [k for k in window_host_known if k[0] == nid]
        host_known_max = max((window_host_known[k] for k in matching_hkeys), default=0)
        global_host_known_max = max(global_host_known_max, host_known_max)
        host_has_unknown = any(k in window_host_unknown for k in matching_hkeys)
        host_peak = None if host_has_unknown else host_known_max
        if host_cap is not None:
            if (
                _checked_add(host_known_max, host_headroom, field="node_host_with_headroom")
                > host_cap
            ):
                known_subtotal_exceeds = True
                if not host_has_unknown:
                    any_complete_exceeds = True

        node_reports[nid] = {
            "per_device_peak_bytes": per_dev_peak,
            "per_device_known_subtotal_bytes": per_dev_known,
            "peak_host_bytes": host_peak,
            "known_subtotal_max_host_bytes": host_known_max,
            "host_capacity_bytes": host_cap,
        }

    if any_unknown:
        fit = "unknown"
    elif any_complete_exceeds:
        fit = "does_not_fit"
    else:
        fit = "fits"

    # Runtime FP32 A_log delta per (role, global_rank) using real PP stage GDN layer slices.
    # Only applies when declared weight precision is <4B and the rank carries non-zero weights.
    present_roles = {str(r["role"]) for r in working["ranks"]}
    gdn_layers = require_exact_int(
        working["gdn_sharding"]["num_gdn_layers"], field="gdn_sharding.num_gdn_layers", minimum=1
    )
    v_heads = require_exact_int(
        working["gdn_sharding"]["linear_num_value_heads"],
        field="gdn_sharding.linear_num_value_heads",
        minimum=1,
    )
    weight_width = require_dtype_bytes(
        str(working["workload"]["precision"]), field="workload.precision"
    )
    fp32_extra_per_elem = max(0, 4 - weight_width)
    layer_types_for_alog: list[str] | None = None
    if model_manifest is not None:
        m_cfg = model_manifest["model_identity"]["config_fingerprint"]
        m_interval = require_exact_int(
            m_cfg["full_attention_interval"], field="full_attention_interval", minimum=1
        )
        m_num_layers = require_exact_int(
            m_cfg["num_hidden_layers"], field="num_hidden_layers", minimum=1
        )
        layer_types_for_alog = [
            "full_attention" if (idx + 1) % m_interval == 0 else "linear_attention"
            for idx in range(m_num_layers)
        ]

    stage_of_by_role: dict[str, dict[int, int]] = {}
    for role_name, r_par in working["parallelism"].items():
        if role_name not in present_roles:
            continue
        stage_of_by_role[role_name] = _pp_stage_map(r_par["process_groups"]["pp"])

    a_log_by_rank: dict[tuple[str, int], int] = {}
    a_log_by_role: dict[str, int] = {r_name: 0 for r_name in present_roles}
    for r_item in working["ranks"]:
        r_role = str(r_item["role"])
        r_gr = int(r_item["global_rank"])
        r_par = working["parallelism"][r_role]
        r_pp = int(r_par["pp"])
        r_tp = int(r_par["tp"])
        r_stage = stage_of_by_role[r_role][r_gr]
        if layer_types_for_alog is not None:
            per_stage = len(layer_types_for_alog) // r_pp
            lo = r_stage * per_stage
            hi = lo + per_stage
            layers_local = sum(1 for lt in layer_types_for_alog[lo:hi] if lt == "linear_attention")
        else:
            if gdn_layers % r_pp != 0:
                raise ValueError(
                    f"{r_role}: num_gdn_layers ({gdn_layers}) not divisible by pp ({r_pp}); "
                    "pass model_manifest for exact non-uniform PP stage GDN counts"
                )
            layers_local = gdn_layers // r_pp
        v_local = v_heads // min(r_tp, v_heads)
        w_key = "train_weights_bytes" if r_role == "training" else "rollout_weights_bytes"
        has_nonzero_weight = any((p["device"][w_key] or 0) > 0 for p in r_item["phases"])
        if not has_nonzero_weight or fp32_extra_per_elem == 0:
            delta_r = 0
        else:
            delta_r = checked_product(
                layers_local,
                v_local,
                fp32_extra_per_elem,
                field=f"runtime_a_log_fp32_delta_bytes.{r_role}.{r_gr}",
            )
        a_log_by_rank[(r_role, r_gr)] = delta_r
        if delta_r > a_log_by_role[r_role]:
            a_log_by_role[r_role] = delta_r
    a_log_delta = max(a_log_by_role.values(), default=0)

    # Track runtime-adjusted device peak (adding only each active rank's own A_log FP32 delta)
    rt_window_device_known: dict[tuple[str, str, str], int] = {}
    rt_global_dev_max = 0
    rt_any_dev_exceeds = False

    # Compute window totals with exact per-rank A_log delta on each (node, device, window)
    for dkey, base_val in window_device_known.items():
        nid, dev_str, w_name = dkey
        extra = 0
        for r_item in working["ranks"]:
            if str(r_item["node_id"]) == nid and str(r_item["device_id"]) == dev_str:
                if any(p["lifecycle_window"] == w_name for p in r_item["phases"]):
                    extra = _checked_add(
                        extra,
                        a_log_by_rank.get((str(r_item["role"]), int(r_item["global_rank"])), 0),
                        field=f"rt_a_log_extra.{dkey}",
                    )
        rt_val = _checked_add(base_val, extra, field=f"rt_window_device.{dkey}")
        rt_window_device_known[dkey] = rt_val
        rt_global_dev_max = max(rt_global_dev_max, rt_val)
        if _checked_add(rt_val, dev_headroom, field="rt_dev_with_headroom") > device_cap:
            if dkey not in window_device_unknown:
                rt_any_dev_exceeds = True

    rt_any_host_exceeds = False
    if host_cap is not None:
        for hkey, hval in window_host_known.items():
            if _checked_add(hval, host_headroom, field="rt_host_with_headroom") > host_cap:
                if hkey not in window_host_unknown:
                    rt_any_host_exceeds = True

    any_dev_unknown = bool(window_device_unknown)
    if any_unknown:
        rt_fit = "unknown"
    elif rt_any_dev_exceeds or rt_any_host_exceeds:
        rt_fit = "does_not_fit"
    else:
        rt_fit = "fits"

    return {
        "scenario_id": working["scenario_id"],
        "purpose": working.get("purpose", "planning"),
        "device_model": working["device_model"],
        "device_capacity_bytes": device_cap,
        "headroom_device_bytes": dev_headroom,
        "headroom_host_bytes": host_headroom,
        "min_required_device_bytes_lower_bound": _checked_add(
            global_dev_known_max, dev_headroom, field="min_required_device_bytes_lower_bound"
        ),
        "min_required_host_bytes_lower_bound": _checked_add(
            global_host_known_max, host_headroom, field="min_required_host_bytes_lower_bound"
        ),
        "runtime_a_log_fp32_delta_bytes": a_log_delta,
        "runtime_a_log_fp32_delta_bytes_by_role": a_log_by_role,
        "runtime_adjusted_device_peak_bytes": None if any_dev_unknown else rt_global_dev_max,
        "runtime_adjusted_fit": rt_fit,
        "fit": fit,
        "known_subtotal_exceeds_capacity": known_subtotal_exceeds,
        "measurement_status": working["measurement"]["status"],
        "ranks": rank_reports,
        "nodes": node_reports,
    }


def cross_validate_references(
    manifest: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Cross-validate manifest references against Task 1, Task 3, and optional Task 5 files."""
    _validate_manifest_header(manifest)
    root = Path(__file__).resolve().parents[4] if repo_root is None else Path(repo_root)
    refs = manifest.get("references")
    if not isinstance(refs, Mapping):
        raise ValueError("manifest missing 'references' mapping")

    t1_ref = refs.get("task1_model_manifest")
    if not isinstance(t1_ref, Mapping):
        raise ValueError("manifest.references missing task1_model_manifest")
    if t1_ref.get("manifest_id") != TASK1_MODEL_MANIFEST_ID:
        raise ValueError("manifest.references.task1_model_manifest.manifest_id mismatch")
    t1_path = root / str(t1_ref.get("path", TASK1_MODEL_MANIFEST_PATH))
    if not t1_path.is_file():
        raise ValueError(f"Task 1 model manifest not found at {t1_path}")
    t1_data = json.loads(t1_path.read_text(encoding="utf-8"))
    if t1_data.get("manifest_id") != TASK1_MODEL_MANIFEST_ID:
        raise ValueError(
            f"Task 1 manifest_id mismatch: {t1_data.get('manifest_id')!r} "
            f"!= {TASK1_MODEL_MANIFEST_ID!r}"
        )
    identity = t1_data["model_identity"]
    if identity.get("model_id") != TASK1_MODEL_ID:
        raise ValueError(
            f"Task 1 model_id mismatch: {identity.get('model_id')!r} != {TASK1_MODEL_ID!r}"
        )
    if identity.get("revision") != TASK1_MODEL_REVISION:
        raise ValueError(
            f"Task 1 revision mismatch: {identity.get('revision')!r} != {TASK1_MODEL_REVISION!r}"
        )
    cfg = identity["config_fingerprint"]
    expected_cfg = {
        "num_hidden_layers": 40,
        "full_attention_interval": 4,
        "hidden_size": 2048,
        "num_experts": 256,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "dtype": "bfloat16",
        "mtp_num_hidden_layers": 1,
    }
    for key, expected in expected_cfg.items():
        if cfg.get(key) != expected:
            raise ValueError(
                f"Task 1 config_fingerprint.{key} mismatch: {cfg.get(key)!r} != {expected!r}"
            )
    breakdown = compute_text_model_param_breakdown(t1_data)
    if "model_sizing_summary" in manifest:
        summary = manifest["model_sizing_summary"]
        if not isinstance(summary, Mapping) or set(summary.keys()) != set(breakdown.keys()):
            raise ValueError("manifest.model_sizing_summary keys mismatch")
        for sk, expected_val in breakdown.items():
            actual_val = summary[sk]
            if isinstance(actual_val, bool) or type(actual_val) is not int:
                raise ValueError(
                    f"manifest.model_sizing_summary.{sk} must be an exact int, "
                    f"got {type(actual_val).__name__}"
                )
            if actual_val != expected_val:
                raise ValueError(
                    f"manifest.model_sizing_summary.{sk} mismatch: {actual_val} != {expected_val}"
                )

    t3_ref = refs.get("task3_hardware_manifest")
    if not isinstance(t3_ref, Mapping):
        raise ValueError("manifest.references missing task3_hardware_manifest")
    if t3_ref.get("manifest_id") != TASK3_HARDWARE_MANIFEST_ID:
        raise ValueError("manifest.references.task3_hardware_manifest.manifest_id mismatch")
    t3_path = root / str(t3_ref.get("path", TASK3_HARDWARE_MANIFEST_PATH))
    if not t3_path.is_file():
        raise ValueError(f"Task 3 hardware manifest not found at {t3_path}")
    t3_data = json.loads(t3_path.read_text(encoding="utf-8"))
    if t3_data.get("manifest_id") != TASK3_HARDWARE_MANIFEST_ID:
        raise ValueError(
            f"Task 3 manifest_id mismatch: {t3_data.get('manifest_id')!r} "
            f"!= {TASK3_HARDWARE_MANIFEST_ID!r}"
        )
    if t3_data["hardware"].get("gpu_model") != TASK3_H100_GPU_MODEL:
        raise ValueError("Task 3 hardware gpu_model mismatch")
    if t3_data["hardware"].get("compute_capability") != "9.0":
        raise ValueError("Task 3 hardware compute_capability mismatch")

    def _check_task5(ref_key: str, default_path: str, expected_id: str, expect_mtp: bool) -> dict:
        entry = refs.get(ref_key)
        if not isinstance(entry, Mapping):
            raise ValueError(f"manifest.references missing {ref_key}")
        if entry.get("profile_id") != expected_id:
            raise ValueError(f"manifest.references.{ref_key}.profile_id mismatch")
        rel = str(entry.get("path", default_path))
        if rel != default_path:
            raise ValueError(
                f"manifest.references.{ref_key}.path ({rel!r}) must equal canonical path "
                f"{default_path!r}"
            )
        full = root / rel
        if not full.is_file():
            return {
                "status": "missing_unmerged_reference",
                "path": rel,
                "expected_profile_id": expected_id,
                "pr": TASK5_PR_REF,
                "message": (
                    f"Task 5 profile {expected_id!r} ({rel}) is not present on this branch "
                    f"(pending PR {TASK5_PR_REF} merge); referenced explicitly without assuming "
                    "local availability."
                ),
            }
        profile = json.loads(full.read_text(encoding="utf-8"))
        if profile.get("profile_id") != expected_id:
            raise ValueError(
                f"Task 5 profile_id mismatch at {rel}: {profile.get('profile_id')!r} "
                f"!= {expected_id!r}"
            )
        mtp_block = profile.get("mtp")
        if not isinstance(mtp_block, Mapping):
            raise ValueError(f"Task 5 {rel} missing mtp mapping")
        enabled = _require_bool(mtp_block.get("enabled"), field=f"{rel}.mtp.enabled")
        training = _require_bool(mtp_block.get("training"), field=f"{rel}.mtp.training")
        spec_dec = _require_bool(
            mtp_block.get("speculative_decoding"), field=f"{rel}.mtp.speculative_decoding"
        )
        eligible = _require_bool(
            profile.get("ordinary_baseline_eligible"), field=f"{rel}.ordinary_baseline_eligible"
        )
        scope = profile.get("scope")
        if not isinstance(scope, Mapping):
            raise ValueError(f"Task 5 {rel} requires a 'scope' mapping")
        acc_str = _require_non_empty_str(
            scope.get("acceptance_scope"), field=f"{rel}.scope.acceptance_scope"
        )
        ord_dec = _require_bool(scope.get("ordinary_decode"), field=f"{rel}.scope.ordinary_decode")
        if expect_mtp:
            if acc_str != "upstream_mtp_reference_only":
                raise ValueError(
                    f"Task 5 MTP profile {rel} scope.acceptance_scope ({acc_str!r}) "
                    "must equal 'upstream_mtp_reference_only'"
                )
            if ord_dec:
                raise ValueError(f"Task 5 MTP profile {rel} scope.ordinary_decode must be False")
        else:
            if acc_str != "rfc642_task5_ordinary_bf16_hopper_baseline":
                raise ValueError(
                    f"Task 5 ordinary profile {rel} scope.acceptance_scope ({acc_str!r}) "
                    "must equal 'rfc642_task5_ordinary_bf16_hopper_baseline'"
                )
            if not ord_dec:
                raise ValueError(f"Task 5 ordinary profile {rel} must declare ordinary_decode=True")
            if (
                _require_bool(scope.get("lora_adapters"), field=f"{rel}.scope.lora_adapters")
                is not False
            ):
                raise ValueError(f"Task 5 ordinary profile {rel} scope.lora_adapters must be False")
            if (
                _require_bool(
                    scope.get("prefill_decode_disaggregation"),
                    field=f"{rel}.scope.prefill_decode_disaggregation",
                )
                is not False
            ):
                raise ValueError(
                    f"Task 5 ordinary profile {rel} "
                    "scope.prefill_decode_disaggregation must be False"
                )
        if scope.get("dtype") != "bfloat16":
            raise ValueError(f"Task 5 profile {rel} requires scope.dtype='bfloat16'")
        if _require_bool(scope.get("text_only"), field=f"{rel}.scope.text_only") is not True:
            raise ValueError(f"Task 5 profile {rel} scope.text_only must be True")
        if (
            _require_bool(scope.get("vision_inputs"), field=f"{rel}.scope.vision_inputs")
            is not False
        ):
            raise ValueError(f"Task 5 profile {rel} scope.vision_inputs must be False")
        if (
            _require_bool(scope.get("fp8_quantization"), field=f"{rel}.scope.fp8_quantization")
            is not False
        ):
            raise ValueError(f"Task 5 profile {rel} scope.fp8_quantization must be False")
        s_mtp_en = _require_bool(scope.get("mtp_enabled"), field=f"{rel}.scope.mtp_enabled")
        s_mtp_tr = _require_bool(scope.get("mtp_training"), field=f"{rel}.scope.mtp_training")
        s_spec = _require_bool(
            scope.get("speculative_decoding"), field=f"{rel}.scope.speculative_decoding"
        )
        if (s_mtp_en, s_mtp_tr, s_spec) != (enabled, training, spec_dec):
            raise ValueError(
                f"Task 5 {rel} scope MTP flags {(s_mtp_en, s_mtp_tr, s_spec)} do not match "
                f"top-level mtp block {(enabled, training, spec_dec)}"
            )
        p_model = profile.get("model")
        if not isinstance(p_model, Mapping):
            raise ValueError(f"Task 5 {rel} requires a 'model' mapping")
        if p_model.get("manifest_id") != TASK1_MODEL_MANIFEST_ID:
            raise ValueError(f"Task 5 {rel} model.manifest_id mismatch")
        if p_model.get("model_id") != TASK1_MODEL_ID:
            raise ValueError(f"Task 5 {rel} model.model_id mismatch")
        if p_model.get("revision") != TASK1_MODEL_REVISION:
            raise ValueError(f"Task 5 {rel} model.revision mismatch")
        if p_model.get("dtype") != "bfloat16":
            raise ValueError(f"Task 5 {rel} model.dtype must be 'bfloat16'")
        if expect_mtp:
            if not (enabled and training and spec_dec) or eligible:
                raise ValueError(
                    f"Task 5 MTP profile {rel} must set mtp enabled/training/"
                    "speculative_decoding=True and ordinary_baseline_eligible=False"
                )
        else:
            if enabled or training or spec_dec or not eligible:
                raise ValueError(
                    f"Task 5 ordinary profile {rel} must disable MTP and be baseline eligible"
                )
        return {
            "status": "verified",
            "path": rel,
            "profile_id": expected_id,
            "ordinary_baseline_eligible": eligible,
        }

    return {
        "task1": {
            "status": "verified",
            "path": str(t1_ref.get("path", TASK1_MODEL_MANIFEST_PATH)),
            "manifest_id": t1_data["manifest_id"],
            "model_param_breakdown": breakdown,
            "raw_manifest": t1_data,
        },
        "task3": {
            "status": "verified",
            "path": str(t3_ref.get("path", TASK3_HARDWARE_MANIFEST_PATH)),
            "manifest_id": t3_data["manifest_id"],
        },
        "task5_ordinary": _check_task5(
            "task5_ordinary_profile",
            TASK5_ORDINARY_PROFILE_PATH,
            TASK5_ORDINARY_PROFILE_ID,
            expect_mtp=False,
        ),
        "task5_mtp": _check_task5(
            "task5_mtp_profile",
            TASK5_MTP_PROFILE_PATH,
            TASK5_MTP_PROFILE_ID,
            expect_mtp=True,
        ),
    }


def evaluate_manifest(
    manifest: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Cross-validate references, expand & check every scenario, and check matrix coverage."""
    _validate_manifest_header(manifest)
    xref = cross_validate_references(manifest, repo_root=repo_root)
    t1_raw = xref["task1"].pop("raw_manifest")
    evaluated = [
        evaluate_scenario_budget(scenario, model_manifest=t1_raw)
        for scenario in manifest["scenarios"]
    ]
    # RFC #642 Section 9 matrix-level coverage check across multi-node scenarios
    multi = [sc for sc in manifest["scenarios"] if sc["node_count"] >= 2]
    if multi:
        covers_ep = any(sc["network"]["cross_node_ep_expected"] for sc in multi)
        covers_tp_cp = any(sc["network"]["cross_node_tp_cp_expected"] for sc in multi)
        if not (covers_ep and covers_tp_cp):
            raise ValueError(
                "Multi-node scenario matrix must collectively cover cross-node EP and TP/CP"
            )
    return {
        "schema_version": manifest["schema_version"],
        "references": xref,
        "scenarios": evaluated,
    }
