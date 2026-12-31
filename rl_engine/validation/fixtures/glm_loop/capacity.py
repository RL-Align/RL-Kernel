# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Analytic capacity budget for the GLM-5.4 15-layer fixture (1x H20 96GB).

RFC #1388 work item 04 (``capacity_and_fixture``). Pure arithmetic over the
frozen fixture schema: HBM, host RAM, storage, KV cache, indexer top-k and
replay, routing replay, and LoRA adapter sync. These values are analytic
estimates, not H20 measurements; every unmeasured input is reported through
``requires_measurement`` / ``missing_inputs`` and the separate H20
``ValidationReport`` schema uses ``pass | pending | blocked``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from rl_engine.validation.fixtures.glm_loop import fixture

CAPACITY_SCHEMA = "rlkernel.glm54_fixture_capacity.v1"
CAPACITY_SUITE_SCHEMA = "rlkernel.glm54_fixture_capacity.suite.v1"
VALIDATION_SCHEMA = "rlkernel.glm54_fixture_validation.v1"

GIB = 2**30
GB = 10**9

DEFAULT_DEVICE: dict[str, Any] = {
    "name": "H20-96GB",
    "nominal_gb": 96.0,
    "safety_fraction": 0.90,
}
DEFAULT_ACTIVATION_RESERVE_GIB = 8.0
DEFAULT_CUDA_NCCL_MARGIN_GIB = 4.0
FITS_MARGIN_GIB = 1.0
TIGHT_FRACTION = 0.95
TRAINER_OPT_GRAD_GIB = 0.30
GENERATOR_PEAK_GIB = 8.0
RECOMMENDED_MIN_HOST_RAM_GIB = 64.0
RECOMMENDED_FREE_STORAGE_GB = 100.0
METADATA_STORAGE_GB = 0.05

DEFAULT_LORA_RANK = 16
DEFAULT_LORA_ALPHA = 32
LORA_TARGET_CATEGORIES = [
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "o_proj",
    "dense/shared gate_proj/up_proj/down_proj",
]

ACTIVATION_ASSUMPTION = (
    "seq>=8192, microbatch 1, full recompute, chunked logits; PENDING H20 measurement"
)

HBM_COMPONENT_KEYS = (
    "base_weights",
    "trainer_opt_grad",
    "rollout_adapter",
    "kv_cache",
    "indexer_topk",
    "indexer_replay",
    "routing_replay",
    "activation_workspace_reserve",
    "cuda_nccl_margin",
)

SCENARIOS: dict[str, dict[str, Any]] = {
    "S2": {
        "base_copies": 1,
        "trainer_present": True,
        "rollout_present": False,
        "kv_tokens": 0,
        "replay_responses": 0,
        "replay_tokens": 0,
        "replay_placement": "host_or_disk",
        "activation_reserve_gib": DEFAULT_ACTIVATION_RESERVE_GIB,
        "cuda_nccl_margin_gib": DEFAULT_CUDA_NCCL_MARGIN_GIB,
        "seq_len": 4096,
    },
    "S3": {
        "base_copies": 1,
        "trainer_present": True,
        "rollout_present": True,
        "kv_tokens": 8192,
        "replay_responses": 16,
        "replay_tokens": 4096,
        "replay_placement": "host_or_disk",
        "activation_reserve_gib": DEFAULT_ACTIVATION_RESERVE_GIB,
        "cuda_nccl_margin_gib": DEFAULT_CUDA_NCCL_MARGIN_GIB,
        "seq_len": 8192,
    },
    "S4": {
        "base_copies": 2,
        "trainer_present": True,
        "rollout_present": True,
        "kv_tokens": 8192,
        "replay_responses": 16,
        "replay_tokens": 4096,
        "replay_placement": "host_or_disk",
        "activation_reserve_gib": DEFAULT_ACTIVATION_RESERVE_GIB,
        "cuda_nccl_margin_gib": DEFAULT_CUDA_NCCL_MARGIN_GIB,
        "seq_len": 8192,
    },
    "S5": {
        "base_copies": 2,
        "trainer_present": True,
        "rollout_present": True,
        "kv_tokens": 65536,
        "replay_responses": 16,
        "replay_tokens": 4096,
        "replay_placement": "hbm",
        "activation_reserve_gib": DEFAULT_ACTIVATION_RESERVE_GIB,
        "cuda_nccl_margin_gib": DEFAULT_CUDA_NCCL_MARGIN_GIB,
        "seq_len": 65536,
    },
}

REQUIRED_SCENARIO_KEYS = (
    "base_copies",
    "trainer_present",
    "rollout_present",
    "kv_tokens",
    "replay_responses",
    "replay_tokens",
    "replay_placement",
    "activation_reserve_gib",
    "cuda_nccl_margin_gib",
)

MEASURED_CAPACITY_KEYS = (
    "hbm_peak_gib",
    "host_ram_peak_gib",
    "sync_ms",
    "sync_bandwidth_gbs",
    "activation_workspace_gib",
)

MEASURED_VALIDATION_KEYS = (
    "peak_hbm_allocated_gib",
    "peak_hbm_reserved_gib",
    "host_peak_rss_gib",
    "storage_used_gb",
    "sync_ms",
    "sync_bandwidth_gbs",
)

# Minimal required validation groups aligned with the frozen design and the
# fixture validation command (CPU tests + fixture manifest/schema/remap/
# scales/roundtrip validation). Every supplied check value must be a bool.
REQUIRED_VALIDATION_CHECKS = ("cpu_tests", "fixture_validate")


def _resolve_config(config: Mapping[str, Any] | None, format: str) -> dict[str, Any]:
    if format not in ("bf16", "mxfp8"):
        raise ValueError(f"unsupported fixture format {format!r}")
    if config is None:
        return fixture.fixture_config(format=format)
    return dict(config)


def _round6(value: float) -> float:
    return round(float(value), 6)


def _lora_linear(in_features: int, out_features: int, rank: int) -> int:
    return int(rank) * (int(in_features) + int(out_features))


def lora_targets(
    config: Mapping[str, Any] | None = None,
    *,
    rank: int = DEFAULT_LORA_RANK,
    alpha: int = DEFAULT_LORA_ALPHA,
) -> dict[str, Any]:
    """Derive the frozen LoRA targets and parameter/byte counts from the schema."""
    cfg = fixture.fixture_config(format="bf16") if config is None else dict(config)
    cfg_format = fixture.validate_fixture_config(cfg)
    tc = fixture.text_config(cfg)
    layers = int(tc["num_hidden_layers"])
    mlp_types = list(tc["mlp_layer_types"])
    schema = fixture.tensor_schema(cfg, cfg_format)
    entries: list[dict[str, Any]] = []
    attention_modules = (
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "o_proj",
    )
    for layer in range(layers):
        p = f"{fixture.MODEL_PREFIX}layers.{layer}."
        for module in attention_modules:
            name = f"{p}self_attn.{module}.weight"
            shape = schema[name].shape
            out_features, in_features = shape[0], shape[1]
            entries.append(
                {
                    "module": f"layers.{layer}.self_attn.{module}",
                    "group": "attention",
                    "in": in_features,
                    "out": out_features,
                    "params": _lora_linear(in_features, out_features, rank),
                }
            )
        mlp_modules = ("gate_proj", "up_proj", "down_proj")
        if mlp_types[layer] == "dense":
            for module in mlp_modules:
                name = f"{p}mlp.{module}.weight"
                shape = schema[name].shape
                entries.append(
                    {
                        "module": f"layers.{layer}.mlp.{module}",
                        "group": "dense_mlp",
                        "in": shape[1],
                        "out": shape[0],
                        "params": _lora_linear(shape[1], shape[0], rank),
                    }
                )
        else:
            for module in mlp_modules:
                name = f"{p}mlp.shared_experts.{module}.weight"
                shape = schema[name].shape
                entries.append(
                    {
                        "module": f"layers.{layer}.mlp.shared_experts.{module}",
                        "group": "shared_experts",
                        "in": shape[1],
                        "out": shape[0],
                        "params": _lora_linear(shape[1], shape[0], rank),
                    }
                )
    modules = len(entries)
    tensors = modules * 2
    params = sum(entry["params"] for entry in entries)
    breakdown: dict[str, dict[str, int]] = {}
    for entry in entries:
        group = entry["group"]
        bucket = breakdown.setdefault(group, {"modules": 0, "params": 0})
        bucket["modules"] += 1
        bucket["params"] += entry["params"]
    return {
        "rank": int(rank),
        "alpha": int(alpha),
        "modules": modules,
        "tensors": tensors,
        "params": int(params),
        "bytes": int(params) * 2,
        "fp32_staging_bytes": int(params) * 4,
        "targets": list(LORA_TARGET_CATEGORIES),
        "breakdown": breakdown,
        "entries": entries,
    }


def _moe_slots(config: Mapping[str, Any]) -> int:
    return sum(1 for record in fixture.reference_slot_records(config) if not record.dense)


def kv_cache_bytes_per_token(
    config: Mapping[str, Any] | None = None, *, slots: int | None = None
) -> int:
    """BF16 MLA KV cache bytes per token across all independent slots."""
    cfg = _resolve_config(config, "bf16")
    tc = fixture.text_config(cfg)
    if slots is None:
        slots = fixture.num_slots(cfg)
    if int(slots) < 0:
        raise ValueError("slots must be non-negative")
    return int(slots) * (int(tc["kv_lora_rank"]) + int(tc["qk_rope_head_dim"])) * 2


def topk_bytes_per_token(
    config: Mapping[str, Any] | None = None, *, topk_slots: int | None = None
) -> int:
    """int32 indexer top-k cache bytes per token across ``topk_slots`` slots."""
    cfg = _resolve_config(config, "bf16")
    tc = fixture.text_config(cfg)
    if topk_slots is None:
        topk_slots = fixture.num_slots(cfg)
    if int(topk_slots) < 0:
        raise ValueError("topk_slots must be non-negative")
    return int(topk_slots) * int(tc["index_topk"]) * 4


def routing_replay_bytes_per_token(config: Mapping[str, Any] | None = None) -> int:
    """int32 routed expert IDs per token for all visited MoE slots."""
    cfg = _resolve_config(config, "bf16")
    tc = fixture.text_config(cfg)
    return _moe_slots(cfg) * int(tc["num_experts_per_tok"]) * 4


def weight_payload_bytes(format: str = "bf16", config: Mapping[str, Any] | None = None) -> int:
    if format not in ("bf16", "mxfp8"):
        raise ValueError(f"unsupported fixture format {format!r}")
    if config is None:
        cfg = fixture.fixture_config(format=format)
    else:
        cfg = dict(config)
        if fixture.config_format(cfg) != format:
            cfg = fixture.fixture_config(format=format, tiny=fixture.is_tiny_config(cfg))
    return int(fixture.schema_stats(cfg, format).payload_bytes)


def indexer_topk_producer_slots(config: Mapping[str, Any] | None = None) -> int:
    cfg = _resolve_config(config, "bf16")
    return sum(1 for kind in fixture.text_config(cfg)["indexer_types"] if kind == "full")


def _parse_scenario(
    scenario: str | Mapping[str, Any],
) -> tuple[str, dict[str, Any], list[str]]:
    blocking: list[str] = []
    if isinstance(scenario, str):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
        return scenario, dict(SCENARIOS[scenario]), blocking
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario must be a scenario name or mapping")
    raw = dict(scenario)
    name = str(raw.get("name", "custom"))
    parsed: dict[str, Any] = {}
    for key in REQUIRED_SCENARIO_KEYS:
        if key not in raw:
            blocking.append(f"scenario.{key} missing")
            parsed[key] = {
                "base_copies": 0,
                "trainer_present": False,
                "rollout_present": False,
                "kv_tokens": 0,
                "replay_responses": 0,
                "replay_tokens": 0,
                "replay_placement": "host_or_disk",
                "activation_reserve_gib": DEFAULT_ACTIVATION_RESERVE_GIB,
                "cuda_nccl_margin_gib": DEFAULT_CUDA_NCCL_MARGIN_GIB,
            }[key]
        else:
            parsed[key] = raw[key]
    int_keys = ("base_copies", "kv_tokens", "replay_responses", "replay_tokens")
    for key in int_keys:
        value = parsed[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            blocking.append(f"scenario.{key} invalid: {value!r}")
            parsed[key] = 0
    for key in ("activation_reserve_gib", "cuda_nccl_margin_gib"):
        value = parsed[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            blocking.append(f"scenario.{key} invalid: {value!r}")
            parsed[key] = 0.0
        else:
            parsed[key] = float(value)
    for key in ("trainer_present", "rollout_present"):
        if not isinstance(parsed[key], bool):
            blocking.append(f"scenario.{key} invalid: {parsed[key]!r}")
            parsed[key] = bool(parsed[key])
    placement = parsed["replay_placement"]
    if placement not in ("host_or_disk", "hbm"):
        blocking.append(f"scenario.replay_placement invalid: {placement!r}")
        parsed["replay_placement"] = "host_or_disk"
    if "topk_slots" in raw:
        value = raw["topk_slots"]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            blocking.append(f"scenario.topk_slots invalid: {value!r}")
        else:
            parsed["topk_slots"] = value
    if "seq_len" in raw:
        parsed["seq_len"] = raw["seq_len"]
    return name, parsed, blocking


def _parse_device(device: Mapping[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = dict(DEFAULT_DEVICE)
    if device is not None:
        if not isinstance(device, Mapping):
            raise ValueError("device must be a mapping")
        merged.update(dict(device))
    raw_nominal = merged["nominal_gb"]
    raw_safety = merged["safety_fraction"]
    if isinstance(raw_nominal, bool) or not isinstance(raw_nominal, (int, float)):
        raise ValueError("device nominal_gb must be a number")
    if isinstance(raw_safety, bool) or not isinstance(raw_safety, (int, float)):
        raise ValueError("device safety_fraction must be a number")
    nominal_gb = float(raw_nominal)
    safety_fraction = float(raw_safety)
    if not math.isfinite(nominal_gb) or nominal_gb <= 0:
        raise ValueError("device nominal_gb must be positive")
    if not math.isfinite(safety_fraction) or not (0 < safety_fraction <= 1):
        raise ValueError("device safety_fraction must be in (0, 1]")
    nominal_gib = nominal_gb * GB / GIB
    safety_limit = nominal_gib * safety_fraction
    return {
        "name": str(merged.get("name", f"H20-{nominal_gb:g}GB")),
        "nominal_gb": nominal_gb,
        "nominal_gib": round(nominal_gib, 3),
        "nominal_gib_exact": nominal_gib,
        "safety_fraction": safety_fraction,
        "safety_limit_gib": round(safety_limit, 3),
        "safety_limit_gib_exact": safety_limit,
        "fits_limit_gib": round(safety_limit - FITS_MARGIN_GIB, 3),
        "fits_limit_gib_exact": safety_limit - FITS_MARGIN_GIB,
        "tight_limit_gib": round(nominal_gib * TIGHT_FRACTION, 3),
        "tight_limit_gib_exact": nominal_gib * TIGHT_FRACTION,
    }


def _parse_measured(measured: Mapping[str, Any] | None) -> dict[str, float | None]:
    out: dict[str, float | None] = {key: None for key in MEASURED_CAPACITY_KEYS}
    if measured is None:
        return out
    if not isinstance(measured, Mapping):
        raise ValueError("measured must be a mapping")
    for key, value in measured.items():
        if key not in out:
            raise ValueError(f"unknown measured override {key!r}")
        if value is None:
            out[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"measured.{key} must be a number")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError(f"measured.{key} must be finite and non-negative")
        out[key] = numeric
    return out


def analyze_capacity(
    scenario: str | Mapping[str, Any] = "S3",
    *,
    config: Mapping[str, Any] | None = None,
    format: str = "bf16",
    device: Mapping[str, Any] | None = None,
    measured: Mapping[str, Any] | None = None,
    provenance: str = "synthetic",
    seed: int = fixture.BASE_SEED,
) -> dict[str, Any]:
    """Build a ``CapacityReport`` dict for a scenario (analytic, 4 dimensions)."""
    if provenance not in ("synthetic", "sliced"):
        raise ValueError(f"unsupported provenance {provenance!r}; choose synthetic or sliced")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    cfg = _resolve_config(config, format)
    fixture.validate_fixture_config(cfg, format=format)
    scenario_name, scenario_in, blocking = _parse_scenario(scenario)
    device_info = _parse_device(device)
    measured_in = _parse_measured(measured)
    lora = lora_targets(cfg)
    n_slots = fixture.num_slots(cfg)
    topk_slots = int(scenario_in.get("topk_slots", n_slots))
    base_copies = int(scenario_in["base_copies"])
    trainer_present = bool(scenario_in["trainer_present"])
    rollout_present = bool(scenario_in["rollout_present"])
    kv_tokens = int(scenario_in["kv_tokens"])
    replay_responses = int(scenario_in["replay_responses"])
    replay_tokens = int(scenario_in["replay_tokens"])
    replay_placement = str(scenario_in["replay_placement"])
    activation_value = measured_in["activation_workspace_gib"]
    activation_measured = activation_value is not None
    activation_gib = (
        float(activation_value)
        if activation_value is not None
        else float(scenario_in["activation_reserve_gib"])
    )
    margin_gib = float(scenario_in["cuda_nccl_margin_gib"])

    base_bytes = weight_payload_bytes(format, cfg)
    kv_bpt = kv_cache_bytes_per_token(cfg, slots=n_slots)
    topk_bpt = topk_bytes_per_token(cfg, topk_slots=topk_slots)
    routing_bpt = routing_replay_bytes_per_token(cfg)
    replay_token_count = replay_responses * replay_tokens
    indexer_replay_bytes = replay_token_count * topk_bpt if replay_placement == "hbm" else 0
    routing_replay_bytes = replay_token_count * routing_bpt if replay_token_count else 0

    components = {
        "base_weights": _round6(base_copies * base_bytes / GIB),
        "trainer_opt_grad": _round6(TRAINER_OPT_GRAD_GIB if trainer_present else 0.0),
        "rollout_adapter": _round6(lora["bytes"] / GIB if rollout_present else 0.0),
        "kv_cache": _round6(kv_tokens * kv_bpt / GIB),
        "indexer_topk": _round6(kv_tokens * topk_bpt / GIB),
        "indexer_replay": _round6(indexer_replay_bytes / GIB),
        "routing_replay": _round6(routing_replay_bytes / GIB),
        "activation_workspace_reserve": _round6(activation_gib),
        "cuda_nccl_margin": _round6(margin_gib),
    }
    if tuple(components) != HBM_COMPONENT_KEYS:
        raise AssertionError("HBM component schema drift")
    total_gib = _round6(math.fsum(components.values()))

    producer_slots = indexer_topk_producer_slots(cfg)
    producer_topk_bpt = topk_bytes_per_token(cfg, topk_slots=producer_slots)
    producer_sensitivity = {
        f"topk_slots_{producer_slots}": {
            "indexer_topk": _round6(kv_tokens * producer_topk_bpt / GIB),
            "indexer_replay": _round6(
                replay_token_count * producer_topk_bpt / GIB if replay_placement == "hbm" else 0.0
            ),
        }
    }

    missing_measurements: list[str] = []
    measured_hbm = measured_in["hbm_peak_gib"]
    activation_override = activation_value is not None
    if measured_hbm is None:
        missing_measurements.append("h20_measured_hbm")
    elif not activation_override:
        missing_measurements.append("h20_measured_activation")
    hbm_requires_measurement = measured_hbm is None or not activation_override
    host_ram_requires_measurement = measured_in["host_ram_peak_gib"] is None
    if host_ram_requires_measurement:
        missing_measurements.append("h20_measured_host_ram")
    sync_requires_measurement = (
        measured_in["sync_ms"] is None or measured_in["sync_bandwidth_gbs"] is None
    )
    if sync_requires_measurement:
        missing_measurements.append("sync_timing")

    verdict_basis = float(measured_hbm) if measured_hbm is not None else total_gib
    if blocking:
        verdict = "blocked"
    elif verdict_basis <= device_info["fits_limit_gib_exact"]:
        verdict = "fits"
    elif verdict_basis <= device_info["tight_limit_gib_exact"]:
        verdict = "tight"
    else:
        verdict = "blocked"

    hbm_dim: dict[str, Any] = {
        "components_gib": components,
        "total_gib": total_gib,
        "safety_limit_gib": device_info["safety_limit_gib"],
        "verdict": verdict,
        "verdict_basis_gib": _round6(verdict_basis),
        "requires_measurement": hbm_requires_measurement,
        "topk_producer_sensitivity_gib": producer_sensitivity,
        "topk_slots": topk_slots,
    }
    if measured_hbm is not None:
        hbm_dim["measured_peak_hbm_gib"] = _round6(measured_hbm)

    cpu_base_backup_gib = round(weight_payload_bytes("bf16", cfg) / GIB, 3)
    host_ram_dim: dict[str, Any] = {
        "generator_peak_gib": GENERATOR_PEAK_GIB,
        "cpu_base_backup_gib": cpu_base_backup_gib,
        "replay_buffer_gib": None,
        "process_overhead_gib": None,
        "recommended_min_gib": RECOMMENDED_MIN_HOST_RAM_GIB,
        "requires_measurement": host_ram_requires_measurement,
        "basis": "shard<=2GiB streaming; native smoke may use --lora-base-cpu-backup",
    }
    if measured_in["host_ram_peak_gib"] is not None:
        host_ram_dim["measured_peak_gib"] = _round6(measured_in["host_ram_peak_gib"])

    bf16_bytes = weight_payload_bytes("bf16", cfg)
    mxfp8_bytes = weight_payload_bytes("mxfp8", cfg)
    storage_dim = {
        "bf16_payload_gb": round(bf16_bytes / GB, 3),
        "mxfp8_payload_gb": round(mxfp8_bytes / GB, 3),
        "metadata_gb": METADATA_STORAGE_GB,
        "total_payload_gb": round((bf16_bytes + mxfp8_bytes) / GB + METADATA_STORAGE_GB, 3),
        "recommended_free_gb": RECOMMENDED_FREE_STORAGE_GB,
    }
    sync_dim = {
        "lora_tensors": lora["tensors"],
        "lora_modules": lora["modules"],
        "lora_params": lora["params"],
        "lora_payload_bytes": lora["bytes"],
        "fp32_staging_bytes": lora["fp32_staging_bytes"],
        "measured_ms": measured_in["sync_ms"],
        "measured_bandwidth_gbs": measured_in["sync_bandwidth_gbs"],
        "requires_measurement": sync_requires_measurement,
    }

    device_out = {
        "name": device_info["name"],
        "nominal_gb": device_info["nominal_gb"],
        "nominal_gib": device_info["nominal_gib"],
        "safety_fraction": device_info["safety_fraction"],
        "safety_limit_gib": device_info["safety_limit_gib"],
        "fits_limit_gib": device_info["fits_limit_gib"],
        "tight_limit_gib": device_info["tight_limit_gib"],
    }
    replay_out = {
        "responses": replay_responses,
        "replay_tokens": replay_tokens,
        "topk_slots": topk_slots,
        "placement": replay_placement,
    }
    activation_out = {
        "reserve_gib": _round6(activation_gib),
        "assumption": (
            "measured activation_workspace_gib override"
            if activation_measured
            else ACTIVATION_ASSUMPTION
        ),
        "measured": activation_measured,
    }
    lora_out = {
        "rank": lora["rank"],
        "alpha": lora["alpha"],
        "modules": lora["modules"],
        "tensors": lora["tensors"],
        "params": lora["params"],
        "targets": list(lora["targets"]),
    }
    scenario_out: dict[str, Any] = {
        "name": scenario_name,
        "device": device_out,
        "base_copies": base_copies,
        "trainer_present": trainer_present,
        "rollout_present": rollout_present,
        "replay_placement": replay_placement,
        "kv_tokens": kv_tokens,
        "replay": replay_out,
        "activation": activation_out,
        "lora": lora_out,
    }
    if "seq_len" in scenario_in:
        scenario_out["seq_len"] = scenario_in["seq_len"]

    missing_inputs = list(missing_measurements) + list(blocking)
    est_peak_gib = fixture.estimated_synthetic_peak_gib(cfg, format)
    notes = [
        "analytic values; not H20 measurements",
        "HBM components are rounded to 6 decimal GiB so component sums match exactly; "
        "design tables display 2-3 decimals",
        "storage.total_payload_gb includes metadata_gb (bf16 + mxfp8 + metadata)",
        f"host_ram: shard<=2GiB streaming with in-place FP32 scaling and pre-generation "
        f"flush; estimated synthetic tensor peak {est_peak_gib:.3f} GiB before "
        f"process/allocator overhead (budget {GENERATOR_PEAK_GIB} GiB)",
        "routing replay counts int32 expert IDs only (weights excluded; "
        "row 24/25 replay schema may extend)",
        "topk_slots is the conservative all-slot convention; producer_slots="
        f"{producer_slots} sensitivity is reported separately",
    ]
    if replay_placement == "host_or_disk" and replay_token_count:
        notes.append(
            "replay is on host_or_disk so HBM indexer_replay=0; routing replay is "
            "included as a small HBM component"
        )
    if measured_hbm is not None and not activation_override:
        notes.append(
            "measured hbm_peak_gib covers total HBM, but activation_workspace_gib is "
            "still an assumed reserve (h20_measured_activation remains pending)"
        )
    if blocking:
        notes.append("blocked by missing/invalid scenario inputs: " + "; ".join(blocking))

    return {
        "schema": CAPACITY_SCHEMA,
        "fixture": {
            "id": fixture.fixture_id(cfg),
            "format": format,
            "provenance": provenance,
            "seed": seed if provenance == "synthetic" else None,
        },
        "scenario": scenario_out,
        "dimensions": {
            "hbm": hbm_dim,
            "host_ram": host_ram_dim,
            "storage": storage_dim,
            "sync": sync_dim,
        },
        "measured": dict(measured_in),
        "verdict": verdict,
        "requires_measurement": bool(missing_measurements),
        "missing_inputs": missing_inputs,
        "blocking_issues": list(blocking),
        "notes": notes,
    }


def build_capacity_report(
    scenario: str | Mapping[str, Any] = "S3", **kwargs: Any
) -> dict[str, Any]:
    """Alias for :func:`analyze_capacity` with the full keyword interface."""
    return analyze_capacity(scenario, **kwargs)


def build_validation_report(
    analytic: Mapping[str, Any] | None = None,
    *,
    scenario: str | Mapping[str, Any] = "S3",
    config: Mapping[str, Any] | None = None,
    format: str = "bf16",
    device: Mapping[str, Any] | None = None,
    hardware: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    fixture_hashes: Mapping[str, Any] | None = None,
    measured: Mapping[str, Any] | None = None,
    checks: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Build the separate H20 ``ValidationReport`` (``pass | pending | blocked``)."""
    if analytic is None:
        analytic_dict = analyze_capacity(scenario, config=config, format=format, device=device)
    else:
        analytic_dict = dict(analytic)
    scenario_block = analytic_dict.get("scenario", {})
    device_block = scenario_block.get("device", {})
    nominal_gb = float(device_block.get("nominal_gb", DEFAULT_DEVICE["nominal_gb"]))
    safety_fraction = float(device_block.get("safety_fraction", DEFAULT_DEVICE["safety_fraction"]))
    nominal_gib = nominal_gb * GB / GIB
    safety_limit_gib = nominal_gib * safety_fraction
    safety_limit_gb = nominal_gb * safety_fraction

    measured_out: dict[str, Any] = {key: None for key in (*MEASURED_VALIDATION_KEYS, "oom", "swap")}
    if measured is not None:
        if not isinstance(measured, Mapping):
            raise ValueError("measured must be a mapping")
        for key, value in measured.items():
            if key not in measured_out:
                raise ValueError(f"unknown validation measured field {key!r}")
            if key in ("oom", "swap"):
                if value is not None and not isinstance(value, bool):
                    raise ValueError(f"measured.{key} must be a boolean")
                measured_out[key] = value
            else:
                if value is None:
                    measured_out[key] = None
                else:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"measured.{key} must be a number")
                    numeric = float(value)
                    if not math.isfinite(numeric) or numeric < 0:
                        raise ValueError(f"measured.{key} must be finite and non-negative")
                    measured_out[key] = numeric

    missing: list[str] = []
    if not isinstance(hardware, Mapping) or not hardware:
        missing.append("hardware")
    if not isinstance(software, Mapping) or not software:
        missing.append("software")
    if not isinstance(fixture_hashes, Mapping) or not fixture_hashes:
        missing.append("fixture_hashes")
    if not isinstance(checks, Mapping) or not checks:
        missing.append("checks")
    else:
        for name, value in checks.items():
            if not isinstance(value, bool):
                raise ValueError(f"checks.{name} must be a boolean")
        for name in REQUIRED_VALIDATION_CHECKS:
            if name not in checks:
                missing.append(f"checks.{name}")
    for key in MEASURED_VALIDATION_KEYS:
        if measured_out[key] is None:
            missing.append(f"measured.{key}")
    for key in ("oom", "swap"):
        if measured_out[key] is None:
            missing.append(f"measured.{key}")

    analytic_verdict = analytic_dict.get("verdict")
    analytic_missing = [
        str(item)
        for item in analytic_dict.get("missing_inputs", [])
        if isinstance(item, str) and item.startswith("scenario.")
    ]
    for item in analytic_missing:
        if item not in missing:
            missing.append(item)

    blocking: list[str] = []
    if analytic_verdict == "blocked":
        blocking.append("analytic_verdict_blocked")
    analytic_issues = analytic_dict.get("blocking_issues")
    if isinstance(analytic_issues, (list, tuple)):
        for issue in analytic_issues:
            reason = f"analytic:{issue}"
            if reason not in blocking:
                blocking.append(reason)
    if isinstance(checks, Mapping):
        for name, passed in checks.items():
            if not passed:
                blocking.append(f"check_failed:{name}")
    if measured_out["oom"] is True:
        blocking.append("oom_observed")
    if measured_out["swap"] is True:
        blocking.append("swap_observed")
    peaks = [
        float(measured_out[key])
        for key in ("peak_hbm_allocated_gib", "peak_hbm_reserved_gib")
        if measured_out[key] is not None
    ]
    peak_gib = max(peaks) if peaks else None
    if peak_gib is not None and peak_gib > safety_limit_gib + 1e-9:
        blocking.append(
            f"peak_hbm_{peak_gib:.3f}_gib_exceeds_safety_limit_{safety_limit_gib:.3f}_gib"
        )

    if blocking:
        status = "blocked"
    elif missing:
        status = "pending"
    else:
        status = "pass"

    if peak_gib is None:
        headroom_gib = None
        headroom_gb = None
    else:
        headroom_gib = round(safety_limit_gib - peak_gib, 3)
        headroom_gb = round(safety_limit_gb - peak_gib * GIB / GB, 3)

    return {
        "schema": VALIDATION_SCHEMA,
        "hardware": dict(hardware) if isinstance(hardware, Mapping) else None,
        "software": dict(software) if isinstance(software, Mapping) else None,
        "fixture_hashes": dict(fixture_hashes) if isinstance(fixture_hashes, Mapping) else None,
        "scenario": scenario_block,
        "measured": measured_out,
        "analytic": analytic_dict,
        "safety_limit_gb": round(safety_limit_gb, 3),
        "safety_limit_gib": round(safety_limit_gib, 3),
        "headroom_gb": headroom_gb,
        "headroom_gib": headroom_gib,
        "status": status,
        "missing_inputs": missing,
        "blocking_reasons": blocking,
    }


def _device_from_cli(device_gb: float, safety_fraction: float) -> dict[str, Any]:
    name = "H20-96GB" if abs(device_gb - 96.0) < 1e-9 else f"H20-{device_gb:g}GB"
    return {
        "name": name,
        "nominal_gb": device_gb,
        "safety_fraction": safety_fraction,
    }


def _print_human(report: Mapping[str, Any]) -> None:
    hbm = report["dimensions"]["hbm"]
    measured_peak = hbm.get("measured_peak_hbm_gib")
    measured_suffix = (
        f", measured_peak_hbm_gib={float(measured_peak):.3f}" if measured_peak is not None else ""
    )
    print(
        f"{report['scenario'].get('name', '')} {report['fixture']['format']}: "
        f"analytic_total {hbm['total_gib']:.3f} GiB / safety "
        f"{hbm['safety_limit_gib']:.3f} GiB "
        f"-> {report['verdict']} (requires_measurement={report['requires_measurement']}"
        f"{measured_suffix})"
    )
    for name, value in hbm["components_gib"].items():
        print(f"  {name}: {value:.3f} GiB")
    if report["missing_inputs"]:
        print("  missing: " + ", ".join(str(item) for item in report["missing_inputs"]))


def run_budget_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GLM-5.4 15-layer fixture capacity CLI")
    parser.add_argument("--format", choices=("bf16", "mxfp8"), default="bf16")
    parser.add_argument("--device-gb", type=float, default=96.0)
    parser.add_argument("--safety-fraction", type=float, default=0.90)
    parser.add_argument("--scenario", default="S3", choices=(*sorted(SCENARIOS), "all"))
    parser.add_argument("--measured-json", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    if args.scenario == "all" and args.measured_json is not None:
        parser.error(
            "--measured-json cannot be combined with --scenario all; "
            "measurements are single-scenario overrides"
        )
    device = _device_from_cli(args.device_gb, args.safety_fraction)
    measured: dict[str, Any] | None = None
    if args.measured_json is not None:
        try:
            loaded = json.loads(args.measured_json)
        except json.JSONDecodeError as exc:
            parser.error(f"--measured-json is not valid JSON: {exc}")
        if loaded is not None and not isinstance(loaded, Mapping):
            parser.error("--measured-json must be a JSON object or null")
        measured = None if loaded is None else dict(loaded)
    if args.scenario == "all":
        try:
            reports = {
                name: analyze_capacity(name, format=args.format, device=device, measured=measured)
                for name in sorted(SCENARIOS)
            }
        except ValueError as exc:
            parser.error(str(exc))
        if args.as_json:
            print(
                json.dumps(
                    {"schema": CAPACITY_SUITE_SCHEMA, "reports": reports},
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            for report in reports.values():
                _print_human(report)
        return 0
    try:
        report = analyze_capacity(
            args.scenario, format=args.format, device=device, measured=measured
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human(report)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_budget_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
