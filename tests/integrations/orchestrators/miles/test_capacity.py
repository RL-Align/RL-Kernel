# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from rl_engine.integrations.orchestrators.miles.capacity import (
    DEVICE_MEMORY_COMPONENTS,
    INT64_MAX,
    TASK1_MODEL_ID,
    TASK1_MODEL_MANIFEST_ID,
    TASK1_MODEL_MANIFEST_PATH,
    TASK1_MODEL_REVISION,
    TASK3_HARDWARE_MANIFEST_PATH,
    TASK5_MTP_PROFILE_ID,
    TASK5_MTP_PROFILE_PATH,
    TASK5_ORDINARY_PROFILE_ID,
    TASK5_ORDINARY_PROFILE_PATH,
    checked_product,
    compute_rank_weight_bytes,
    compute_text_model_param_breakdown,
    cross_validate_references,
    device_unit_bytes,
    evaluate_manifest,
    evaluate_scenario_budget,
    expand_declarative_scenario,
    full_attention_kv_cache_bytes,
    gdn_conv_state_bytes,
    gdn_recurrent_state_bytes,
    load_capacity_manifest,
    resolve_kv_heads_per_rank,
    shard_bytes_exact,
    shard_bytes_explicit,
    validate_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
CAPACITY_MANIFEST_PATH = (
    REPO_ROOT / "configs/integrations/orchestrators/miles/qwen3_6_capacity_topologies.json"
)


def _zero_device_components(**overrides: int | None) -> dict[str, int | None]:
    components: dict[str, int | None] = {name: 0 for name in DEVICE_MEMORY_COMPONENTS}
    components.update(overrides)
    return components


def _make_phase(
    name: str,
    *,
    role: str = "training",
    lifecycle_window: str | None = None,
    buffer_lifetime: str = "phase_local",
    allocator_overhead_bytes: int | None = 0,
    host_overhead_bytes: int | None = 0,
    cpu_optimizer_offload_bytes: int | None = 0,
    host_resident_weights_bytes: int | None = 0,
    transfer_staging_buffers_bytes: int | None = 0,
    process_overhead_bytes: int | None = 0,
    shared_buffer_with: str | None = None,
    node_shared_host: bool = False,
    shared_resource_id: str | None = None,
    has_unknown_workspace: bool = False,
    **device_overrides: int | None,
) -> dict[str, Any]:
    return {
        "name": name,
        "role": role,
        "lifecycle_window": lifecycle_window or name,
        "buffer_lifetime": buffer_lifetime,
        "shared_buffer_with": shared_buffer_with,
        "node_shared_host": node_shared_host,
        "shared_resource_id": shared_resource_id,
        "has_unknown_workspace": has_unknown_workspace,
        "device": _zero_device_components(**device_overrides),
        "allocator_overhead_bytes": allocator_overhead_bytes,
        "host": {
            "cpu_optimizer_offload_bytes": cpu_optimizer_offload_bytes,
            "host_resident_weights_bytes": host_resident_weights_bytes,
            "transfer_staging_buffers_bytes": transfer_staging_buffers_bytes,
            "process_overhead_bytes": process_overhead_bytes,
        },
        "host_overhead_bytes": host_overhead_bytes,
    }


def _make_groups(size: int, group_size: int) -> list[list[int]]:
    assert size % group_size == 0
    return [list(range(start, start + group_size)) for start in range(0, size, group_size)]


def _strided_groups(size: int, group_size: int, stride: int) -> list[list[int]]:
    groups: list[list[int]] = []
    used: set[int] = set()
    for base in range(size):
        if base in used:
            continue
        group = [base + k * stride for k in range(group_size)]
        if all(0 <= r < size and r not in used for r in group):
            groups.append(group)
            used.update(group)
    assert len(groups) == size // group_size
    return groups


def _make_role_parallelism(
    world_size: int,
    *,
    tp: int = 1,
    pp: int = 1,
    cp: int = 1,
    ep: int = 1,
    etp: int = 1,
    sp: int | None = None,
    dp: int | None = None,
    sp_enabled: bool = False,
) -> dict[str, Any]:
    resolved_dp = world_size // (tp * pp * cp) if dp is None else dp
    resolved_sp = (tp if sp_enabled else 1) if sp is None else sp
    tp_g = _make_groups(world_size, tp)
    cp_g = _strided_groups(world_size, cp, tp) if cp > 1 else _make_groups(world_size, 1)
    dp_g = (
        _strided_groups(world_size, resolved_dp, tp * cp)
        if resolved_dp > 1
        else _make_groups(world_size, 1)
    )
    pp_g = (
        _strided_groups(world_size, pp, world_size // pp) if pp > 1 else _make_groups(world_size, 1)
    )
    etp_g = _make_groups(world_size, etp)
    ep_g = _strided_groups(world_size, ep, etp) if ep > 1 else _make_groups(world_size, 1)
    sp_g = copy.deepcopy(tp_g) if sp_enabled else _make_groups(world_size, 1)
    return {
        "world_size": world_size,
        "tp": tp,
        "pp": pp,
        "cp": cp,
        "ep": ep,
        "etp": etp,
        "sp": resolved_sp,
        "dp": resolved_dp,
        "sp_enabled": sp_enabled,
        "process_groups": {
            "tp": tp_g,
            "pp": pp_g,
            "cp": cp_g,
            "ep": ep_g,
            "etp": etp_g,
            "sp": sp_g,
            "dp": dp_g,
        },
    }


def _make_pending_measurement() -> dict[str, Any]:
    return {
        "status": "pending",
        "rank_peaks": None,
        "host_peaks": None,
        "command": None,
        "collection_method": None,
        "evidence_refs": [],
        "run_identity": None,
    }


def _make_measured_measurement(scenario: dict[str, Any]) -> dict[str, Any]:
    rank_peaks = [
        {
            "node_id": r["node_id"],
            "role": r["role"],
            "local_rank": r["local_rank"],
            "device_id": r["device_id"],
            "allocated_peak_bytes": 1000,
            "reserved_peak_bytes": 1200,
        }
        for r in scenario["ranks"]
    ]
    node_ids = sorted({r["node_id"] for r in scenario["ranks"]})
    host_peaks = [{"node_id": nid, "host_peak_bytes": 5000} for nid in node_ids]
    return {
        "status": "measured",
        "rank_peaks": rank_peaks,
        "host_peaks": host_peaks,
        "command": "python -m miles.train --dry-run",
        "collection_method": "torch.cuda.max_memory_allocated/reserved + cgroup memory.peak",
        "evidence_refs": ["logs/task7/run_001/peaks.json"],
        "run_identity": {
            "model_manifest_id": TASK1_MODEL_MANIFEST_ID,
            "model_id": TASK1_MODEL_ID,
            "model_revision": TASK1_MODEL_REVISION,
            "hardware_identity": (
                f"{scenario['node_count']}x{scenario['devices_per_node']} "
                f"{scenario['device_model']}"
            ),
            "software_stack": {"torch": "2.14.1+cu130", "miles": "0.1.3"},
        },
    }


def _make_minimal_scenario(
    *,
    scenario_id: str = "unit_4gpu",
    node_count: int = 1,
    devices_per_node: int = 2,
    device_capacity: int = 80,
    device_unit: str = "GB",
    host_capacity_bytes: int | None = 10000,
    placement_mode: str = "colocated_time_multiplexed",
    time_multiplexed: bool = True,
    explicit_concurrent_colocation: bool = False,
    train_gpu_count: int | None = None,
    rollout_gpu_count: int | None = None,
    headroom_device_bytes: int = 0,
    headroom_host_bytes: int = 0,
    phases_train: list[dict[str, Any]] | None = None,
    phases_rollout: list[dict[str, Any]] | None = None,
    parallelism: dict[str, Any] | None = None,
    network: dict[str, Any] | None = None,
    mtp_enabled: bool = False,
    ordinary_baseline_eligible: bool = True,
    windows: list[dict[str, Any]] | None = None,
    hw_ref_status: str = "independent_planning_target",
) -> dict[str, Any]:
    total_gpus = node_count * devices_per_node
    train_n = total_gpus if train_gpu_count is None else train_gpu_count
    rollout_n = total_gpus if rollout_gpu_count is None else rollout_gpu_count
    ranks: list[dict[str, Any]] = []
    default_train = [_make_phase("train_fwd_bwd", role="training", train_weights_bytes=100)]
    default_rollout = [_make_phase("rollout_decode", role="rollout", rollout_weights_bytes=80)]
    if placement_mode == "disaggregated":
        for i in range(train_n):
            nid = i // devices_per_node
            dev = i % devices_per_node
            ranks.append(
                {
                    "node_id": f"node-{nid}",
                    "role": "training",
                    "global_rank": i,
                    "local_rank": dev,
                    "device_id": dev,
                    "phases": copy.deepcopy(
                        phases_train if phases_train is not None else default_train
                    ),
                }
            )
        for j in range(rollout_n):
            idx = train_n + j
            nid = idx // devices_per_node
            dev = idx % devices_per_node
            ranks.append(
                {
                    "node_id": f"node-{nid}",
                    "role": "rollout",
                    "global_rank": j,
                    "local_rank": dev,
                    "device_id": dev,
                    "phases": copy.deepcopy(
                        phases_rollout if phases_rollout is not None else default_rollout
                    ),
                }
            )
    else:
        for i in range(train_n):
            nid = i // devices_per_node
            dev = i % devices_per_node
            ranks.append(
                {
                    "node_id": f"node-{nid}",
                    "role": "training",
                    "global_rank": i,
                    "local_rank": dev,
                    "device_id": dev,
                    "phases": copy.deepcopy(
                        phases_train if phases_train is not None else default_train
                    ),
                }
            )
        for j in range(rollout_n):
            nid = j // devices_per_node
            dev = j % devices_per_node
            ranks.append(
                {
                    "node_id": f"node-{nid}",
                    "role": "rollout",
                    "global_rank": j,
                    "local_rank": dev,
                    "device_id": dev,
                    "phases": copy.deepcopy(
                        phases_rollout if phases_rollout is not None else default_rollout
                    ),
                }
            )

    if parallelism is None:
        parallelism = {
            "training": _make_role_parallelism(train_n, tp=1, ep=train_n),
            "rollout": _make_role_parallelism(rollout_n, tp=1, ep=rollout_n),
        }

    if network is None:
        if node_count == 1:
            network = {
                "scope": "single_node",
                "intra_node_fabric": "NVLink",
                "inter_node_fabric": None,
                "nic": None,
                "fabric": None,
                "transport": None,
                "software_version": None,
                "driver_version": None,
                "cross_node_ep_expected": False,
                "cross_node_tp_cp_expected": False,
                "cross_node_pp_expected": False,
            }
        else:
            network = {
                "scope": "multi_node",
                "provisioning_status": "pending",
                "intra_node_fabric": "NVLink",
                "inter_node_fabric": "InfiniBand (TBD at provisioning)",
                "nic": "IB HCA (TBD at provisioning)",
                "fabric": "InfiniBand Fat-Tree (planned; TBD)",
                "transport": "NCCL over RDMA (planned; TBD)",
                "software_version": "NCCL (TBD at provisioning)",
                "driver_version": "NVIDIA Driver >=550 (TBD at provisioning)",
                "cross_node_ep_expected": True,
                "cross_node_ep_note": "EP all-to-all crosses nodes",
                "cross_node_tp_cp_expected": False,
                "cross_node_tp_cp_note": "TP/CP stay intra-node",
                "cross_node_pp_expected": False,
                "cross_node_pp_note": "PP disabled",
            }

    if windows is None:
        if time_multiplexed:
            windows = [
                {"window": "train_fwd_bwd", "roles": ["training"]},
                {"window": "rollout_decode", "roles": ["rollout"]},
            ]
        elif explicit_concurrent_colocation or placement_mode == "disaggregated":
            windows = [{"window": "active", "roles": ["training", "rollout"]}]
            for r in ranks:
                for p in r["phases"]:
                    p["lifecycle_window"] = "active"
        else:
            windows = [
                {"window": "train_fwd_bwd", "roles": ["training"]},
                {"window": "rollout_decode", "roles": ["rollout"]},
            ]

    schedule = copy.deepcopy(windows) if time_multiplexed else []
    overlap_bool = any(len(set(w["roles"])) > 1 for w in windows)
    return {
        "scenario_id": scenario_id,
        "description": "Synthetic unit test scenario",
        "purpose": "planning",
        "ordinary_baseline_eligible": ordinary_baseline_eligible,
        "hardware_reference_status": hw_ref_status,
        "mtp": {"enabled": mtp_enabled},
        "device_model": "NVIDIA H100 80GB HBM3",
        "device_memory_capacity": device_capacity,
        "device_memory_unit": device_unit,
        "host_memory_capacity_bytes": host_capacity_bytes,
        "node_count": node_count,
        "devices_per_node": devices_per_node,
        "headroom": {
            "device_bytes": headroom_device_bytes,
            "host_bytes": headroom_host_bytes,
        },
        "phase_overlap": {
            "train_rollout_overlap": overlap_bool,
            "windows": windows,
            "note": "Explicit lifecycle windows",
        },
        "placement": {
            "mode": placement_mode,
            "train_gpu_count": train_n,
            "rollout_gpu_count": rollout_n,
            "time_multiplexed": time_multiplexed,
            "explicit_concurrent_colocation": explicit_concurrent_colocation,
            "rollout_engine_gpus": rollout_n,
            "num_rollout_engines": 1,
            "rollout_engine_stage_gpus": rollout_n,
            "time_multiplexing_schedule": schedule,
        },
        "parallelism": parallelism,
        "kv_replication": {
            "total_kv_heads": 2,
            "tp_size": 1,
            "replication_factor": 1,
            "shard_source": "attention_tp",
            "per_rank_kv_heads": [2],
        },
        "gdn_sharding": {
            "num_gdn_layers": 30,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "conv_state_width": 3,
            "state_dtype": "float32",
            "conv_dtype": "bfloat16",
        },
        "workload": {
            "precision": "bfloat16",
            "grad_dtype": "bfloat16",
            "master_dtype": "float32",
            "optimizer_dtype": "float32",
            "optimizer_states_per_param": 2,
            "recompute": "full",
            "micro_batch_size": 1,
            "sequence_length": 2048,
            "concurrent_sequences": 4,
            "offload": {"cpu_optimizer_offload": False, "cpu_master_offload": False},
        },
        "ranks": ranks,
        "network": network,
        "measurement": _make_pending_measurement(),
    }


def _load_task1() -> dict[str, Any]:
    return json.loads((REPO_ROOT / TASK1_MODEL_MANIFEST_PATH).read_text(encoding="utf-8"))


def _filled_declarative_s0(*, host_cap: int = 1_000_000_000_000) -> dict[str, Any]:
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    sc = copy.deepcopy(manifest["scenarios"][0])
    sc["host_memory_capacity_bytes"] = host_cap
    for role in ("training", "rollout"):
        sc["phase_overhead_defaults"][role] = {k: 0 for k in sc["phase_overhead_defaults"][role]}
    return sc


# ---------------------------------------------------------------------------
# Group 1: Exact integer bytes, overflow, divisibility, units, offload
# ---------------------------------------------------------------------------


def test_device_unit_bytes_distinguishes_decimal_si_and_binary_iec():
    assert device_unit_bytes(80, "GB") == 80_000_000_000
    assert device_unit_bytes(80, "GiB") == 80 * (1024**3)
    assert device_unit_bytes(141, "GB") == 141_000_000_000
    assert device_unit_bytes(1024, "B") == 1024
    assert device_unit_bytes(80, "GB") < device_unit_bytes(80, "GiB")
    with pytest.raises(ValueError, match="unit"):
        device_unit_bytes(80, "gb_invalid")


@pytest.mark.parametrize("bad_value", [True, False, 1.5, "100", -1, None])
def test_checked_product_rejects_non_exact_or_negative_integers(bad_value):
    with pytest.raises((TypeError, ValueError)):
        checked_product(bad_value, 2, field="test_field")


def test_checked_product_catches_int64_overflow_including_zero_factor():
    with pytest.raises(OverflowError):
        checked_product(INT64_MAX, 2, field="huge_allocation")
    with pytest.raises((OverflowError, ValueError)):
        checked_product(0, 2**80, field="huge_zero_operand")


def test_shard_bytes_exact_and_non_divisible_rejection():
    assert shard_bytes_exact(1000, dtype="bfloat16", replicas=1, shards=4) == 500
    assert shard_bytes_exact(1000, dtype="float32", replicas=2, shards=4) == 2000
    with pytest.raises(ValueError, match="not divisible"):
        shard_bytes_exact(1001, dtype="bfloat16", replicas=1, shards=4)
    assert shard_bytes_explicit([300, 300, 200, 201], dtype="bfloat16") == (600, 600, 400, 402)


def test_cpu_optimizer_offload_single_variable_switch_and_conservation():
    model = _load_task1()
    s_cpu = _filled_declarative_s0(host_cap=1_000_000_000_000)

    # Single-variable toggle 1: disable ONLY cpu_master_offload
    s_no_master = copy.deepcopy(s_cpu)
    s_no_master["workload"]["offload"]["cpu_master_offload"] = False
    r_nm = evaluate_scenario_budget(s_no_master, model_manifest=model)
    assert r_nm["ranks"][0]["peak_device_bytes"] == 84_011_357_184
    assert r_nm["nodes"]["node-0"]["peak_host_bytes"] == 336_045_428_736
    assert r_nm["fit"] == "does_not_fit"

    # Single-variable toggle 2: disable ONLY cpu_optimizer_offload
    s_no_opt = copy.deepcopy(s_cpu)
    s_no_opt["workload"]["offload"]["cpu_optimizer_offload"] = False
    r_no = evaluate_scenario_budget(s_no_opt, model_manifest=model)
    assert r_no["ranks"][0]["peak_device_bytes"] == 126_017_035_776
    assert r_no["nodes"]["node-0"]["peak_host_bytes"] == 168_022_714_368
    assert r_no["fit"] == "does_not_fit"

    # Both offloaded vs neither offloaded
    s_gpu = copy.deepcopy(s_cpu)
    s_gpu["workload"]["offload"]["cpu_optimizer_offload"] = False
    s_gpu["workload"]["offload"]["cpu_master_offload"] = False
    r_cpu = evaluate_scenario_budget(s_cpu, model_manifest=model)
    r_gpu = evaluate_scenario_budget(s_gpu, model_manifest=model)
    assert r_cpu["ranks"][0]["peak_device_bytes"] == 42_005_678_592
    assert r_gpu["ranks"][0]["peak_device_bytes"] == 42_005_678_592 + 126_017_035_776
    assert r_cpu["nodes"]["node-0"]["peak_host_bytes"] == 4 * 126_017_035_776
    assert r_gpu["nodes"]["node-0"]["peak_host_bytes"] == 0
    assert r_cpu["fit"] == "fits"
    assert r_gpu["fit"] == "does_not_fit"


def test_model_param_breakdown_matches_qwen3_6_text_and_separates_mtp():
    manifest = _load_task1()
    breakdown = compute_text_model_param_breakdown(manifest)
    assert breakdown["num_linear_attention_layers"] == 30
    assert breakdown["num_full_attention_layers"] == 10
    assert breakdown["text_params"] == 34_660_610_688
    assert breakdown["text_bf16_bytes"] == 69_321_221_376
    assert breakdown["expert_params"] == 32_212_254_720
    assert breakdown["non_expert_params"] == 2_448_355_968
    assert breakdown["mtp_extra_params"] == 844_640_768
    assert breakdown["mtp_extra_bf16_bytes"] == 1_689_281_536
    assert breakdown["snapshot_tensor_total_size_bytes"] == 71_903_645_408
    assert breakdown["active_params_approx"] < breakdown["text_params"] // 8


def test_tp2_replicated_weights_and_pp2_stage_placement_are_exact():
    model = _load_task1()
    s0 = compute_rank_weight_bytes(model, pp_stage=0, tp=1, pp=2, ep=8, etp=1, kv_heads_on_rank=2)
    s1 = compute_rank_weight_bytes(model, pp_stage=1, tp=1, pp=2, ep=8, etp=1, kv_heads_on_rank=2)
    assert s0 == 6_474_885_760
    assert s1 == 6_474_889_856
    assert s1 - s0 == 4096

    tp2_ep4 = compute_rank_weight_bytes(
        model, pp_stage=0, tp=2, pp=1, ep=4, etp=1, kv_heads_on_rank=1
    )
    naive = (32_212_254_720 // 4 + 2_448_355_968 // 2) * 2
    assert tp2_ep4 == 18_575_711_616
    assert tp2_ep4 - naive == 21_228_288


# ---------------------------------------------------------------------------
# Group 2: P0-A declarative unknowns, GDN/precision binding, KV/GDN formulas
# ---------------------------------------------------------------------------


def test_p0a_declarative_overheads_preserve_unknown_and_reject_extra_or_missing():
    model = _load_task1()

    # has_unknown_workspace=True must propagate and produce fit='unknown'
    sc_unk = _filled_declarative_s0()
    sc_unk["phase_overhead_defaults"]["training"]["has_unknown_workspace"] = True
    assert evaluate_scenario_budget(sc_unk, model_manifest=model)["fit"] == "unknown"

    # Unexpected key must raise ValueError instead of being silently dropped
    sc_extra = _filled_declarative_s0()
    sc_extra["phase_overhead_defaults"]["training"]["extra_workspace_bytes"] = None
    with pytest.raises(ValueError, match="unexpected"):
        evaluate_scenario_budget(sc_extra, model_manifest=model)

    # Missing required key must raise ValueError instead of defaulting to 0
    sc_miss = _filled_declarative_s0()
    del sc_miss["phase_overhead_defaults"]["training"]["host_resident_weights_bytes"]
    with pytest.raises(ValueError, match="missing"):
        evaluate_scenario_budget(sc_miss, model_manifest=model)


def test_p0a_task1_binds_ordinary_bf16_and_gdn_dimensions():
    model = _load_task1()

    # Ordinary baseline cannot downgrade to int8
    sc_int8 = _filled_declarative_s0()
    sc_int8["workload"]["precision"] = "int8"
    with pytest.raises(ValueError, match="bfloat16|precision"):
        evaluate_scenario_budget(sc_int8, model_manifest=model)

    # GDN value heads=31 with TP2 must be rejected (no silent floor to 30!)
    sc_gdn31 = _filled_declarative_s0()
    sc_gdn31["parallelism"]["training"].update({"tp": 2, "dp": 2, "sp": 2, "sp_enabled": True})
    sc_gdn31["parallelism"]["rollout"].update({"tp": 2, "dp": 2})
    sc_gdn31["kv_replication"].update({"tp_size": 2, "per_rank_kv_heads": [1, 1]})
    sc_gdn31["gdn_sharding"]["linear_num_value_heads"] = 31
    with pytest.raises(ValueError, match="linear_num_value_heads"):
        evaluate_scenario_budget(sc_gdn31, model_manifest=model)

    # GDN state_dtype=uint8 and conv_state_width=1 must be rejected
    sc_u8 = _filled_declarative_s0()
    sc_u8["gdn_sharding"]["state_dtype"] = "uint8"
    with pytest.raises(ValueError, match="state_dtype"):
        evaluate_scenario_budget(sc_u8, model_manifest=model)

    sc_cw1 = _filled_declarative_s0()
    sc_cw1["gdn_sharding"]["conv_state_width"] = 1
    with pytest.raises(ValueError, match="conv_state_width"):
        evaluate_scenario_budget(sc_cw1, model_manifest=model)


def test_full_attention_kv_cache_and_gdn_reject_active_zero_seq_len():
    expected = 2 * 1024 * 10 * 2 * 2 * 256 * 2
    assert (
        full_attention_kv_cache_bytes(
            batch_size=2,
            seq_len=1024,
            num_full_attention_layers=10,
            kv_heads_on_rank=2,
            head_dim=256,
            dtype="bfloat16",
        )
        == expected
    )
    # 0 layers is legally 0 bytes; active layers with 0 seq_len must fail
    assert (
        full_attention_kv_cache_bytes(
            batch_size=1,
            seq_len=0,
            num_full_attention_layers=0,
            kv_heads_on_rank=2,
            head_dim=256,
            dtype="bfloat16",
        )
        == 0
    )
    with pytest.raises(ValueError, match="seq_len"):
        full_attention_kv_cache_bytes(
            batch_size=1,
            seq_len=0,
            num_full_attention_layers=10,
            kv_heads_on_rank=2,
            head_dim=256,
            dtype="bfloat16",
        )
    # GDN formulas: 0 layers allowed; active layers with 0 concurrent_seqs must fail
    assert (
        gdn_recurrent_state_bytes(
            concurrent_seqs=0,
            num_gdn_layers=0,
            num_value_heads_on_rank=32,
            key_head_dim=128,
            value_head_dim=128,
            dtype="float32",
        )
        == 0
    )
    with pytest.raises(ValueError, match="concurrent_seqs"):
        gdn_recurrent_state_bytes(
            concurrent_seqs=0,
            num_gdn_layers=30,
            num_value_heads_on_rank=32,
            key_head_dim=128,
            value_head_dim=128,
            dtype="float32",
        )
    assert (
        gdn_conv_state_bytes(
            concurrent_seqs=0,
            num_gdn_layers=0,
            conv_channels_on_rank=8192,
            conv_state_width=3,
            dtype="bfloat16",
        )
        == 0
    )
    with pytest.raises(ValueError, match="concurrent_seqs"):
        gdn_conv_state_bytes(
            concurrent_seqs=0,
            num_gdn_layers=30,
            conv_channels_on_rank=8192,
            conv_state_width=3,
            dtype="bfloat16",
        )
    with pytest.raises(TypeError):
        full_attention_kv_cache_bytes(
            batch_size=1,
            seq_len=128,
            num_full_attention_layers=10,
            kv_heads_on_rank=1,
            head_dim=256,
            dtype="bfloat16",
            ep_size=8,  # type: ignore[call-arg]
        )


def test_resolve_kv_heads_handles_replication_and_forbids_ep_inference():
    assert resolve_kv_heads_per_rank(2, 1) == (2,)
    assert resolve_kv_heads_per_rank(2, 2) == (1, 1)
    with pytest.raises(ValueError, match="not divisible"):
        resolve_kv_heads_per_rank(2, 4)
    assert resolve_kv_heads_per_rank(2, 4, replication_factor=2) == (1, 1, 1, 1)
    assert resolve_kv_heads_per_rank(
        2, 4, replication_factor=3, per_rank_kv_heads=[2, 2, 1, 1]
    ) == (2, 2, 1, 1)
    with pytest.raises(ValueError, match="sum"):
        resolve_kv_heads_per_rank(2, 4, replication_factor=2, per_rank_kv_heads=[2, 1, 1, 1])
    with pytest.raises(ValueError, match="EP"):
        resolve_kv_heads_per_rank(2, 4, ep_size=4)


@pytest.mark.parametrize("bad_source", ["ep", "expert_parallel", "unknown_source"])
def test_scenario_rejects_invalid_kv_shard_source(bad_source):
    s = _make_minimal_scenario()
    s["kv_replication"]["shard_source"] = bad_source
    with pytest.raises(ValueError, match="shard_source"):
        validate_scenario(s)


def test_gdn_recurrent_and_conv_state_exact_bytes():
    rec = gdn_recurrent_state_bytes(
        concurrent_seqs=4,
        num_gdn_layers=30,
        num_value_heads_on_rank=32,
        key_head_dim=128,
        value_head_dim=128,
        dtype="float32",
    )
    assert rec == 4 * 62_914_560
    conv = gdn_conv_state_bytes(
        concurrent_seqs=4,
        num_gdn_layers=30,
        conv_channels_on_rank=8192,
        conv_state_width=3,
        dtype="bfloat16",
    )
    assert conv == 4 * 1_474_560


# ---------------------------------------------------------------------------
# Group 3: P0-D phantom windows, P0-E CPU offload / shared_resource_id
# ---------------------------------------------------------------------------


def test_p0d_phantom_concurrent_window_and_bad_schedule_rejected():
    # Phantom window listing both roles with no phase assigned to it must fail
    s_phantom = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=150,
        device_unit="B",
        placement_mode="colocated_concurrent",
        time_multiplexed=False,
        explicit_concurrent_colocation=True,
        windows=[
            {"window": "train_fwd_bwd", "roles": ["training"]},
            {"window": "rollout_decode", "roles": ["rollout"]},
            {"window": "phantom", "roles": ["training", "rollout"]},
        ],
    )
    with pytest.raises(ValueError, match="phantom|no phase|empty"):
        validate_scenario(s_phantom)

    # Malformed schedule role 'invalid' must fail
    s_bad_role = _make_minimal_scenario(devices_per_node=2)
    s_bad_role["placement"]["time_multiplexing_schedule"] = [
        {"window": "train_fwd_bwd", "roles": ["invalid"]},
        {"window": "rollout_decode", "roles": ["rollout"]},
    ]
    with pytest.raises(ValueError, match="role|invalid"):
        validate_scenario(s_bad_role)

    # Duplicate schedule entries must fail
    s_dup_sched = _make_minimal_scenario(devices_per_node=2)
    s_dup_sched["placement"]["time_multiplexing_schedule"] = (
        s_dup_sched["placement"]["time_multiplexing_schedule"] * 2
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_scenario(s_dup_sched)

    # Declarative input with explicit [null] schedule must NOT be silently overwritten
    sc_null = _filled_declarative_s0()
    sc_null["placement"]["time_multiplexing_schedule"] = [None]
    with pytest.raises(ValueError, match="schedule"):
        expand_declarative_scenario(sc_null, _load_task1())


def test_p0e_offload_not_double_counted_in_concurrent_and_persists_in_rollout():
    model = _load_task1()

    # Concurrent colocation: training CPU offload (504,068,143,104 B) counted EXACTLY ONCE
    sc_conc = _filled_declarative_s0(host_cap=600_000_000_000)
    sc_conc["placement"]["mode"] = "colocated_concurrent"
    sc_conc["placement"]["time_multiplexed"] = False
    sc_conc["placement"]["explicit_concurrent_colocation"] = True
    sc_conc["phase_overlap"]["train_rollout_overlap"] = True
    sc_conc["phase_overlap"]["windows"] = [{"window": "active", "roles": ["training", "rollout"]}]
    r_conc = evaluate_scenario_budget(sc_conc, model_manifest=model)
    assert r_conc["nodes"]["node-0"]["peak_host_bytes"] == 504_068_143_104
    assert r_conc["fit"] == "fits"

    # Time-multiplexed: rollout staging (+30GB/rank = +120GB) adds onto persistent training offload
    sc_tm = _filled_declarative_s0(host_cap=600_000_000_000)
    sc_tm["phase_overhead_defaults"]["rollout"]["transfer_staging_buffers_bytes"] = 30_000_000_000
    r_tm = evaluate_scenario_budget(sc_tm, model_manifest=model)
    assert r_tm["nodes"]["node-0"]["peak_host_bytes"] == 624_068_143_104
    assert r_tm["fit"] == "does_not_fit"

    # Zeroing rollout's cpu_optimizer_offload on expanded scenario cannot hide training's offload;
    # and setting a non-zero rollout offload must be rejected explicitly
    exp = expand_declarative_scenario(sc_tm, model)
    for r in exp["ranks"]:
        if r["role"] == "rollout":
            r["phases"][0]["host"]["cpu_optimizer_offload_bytes"] = 0
    r_exp = evaluate_scenario_budget(exp, model_manifest=model)
    assert r_exp["nodes"]["node-0"]["peak_host_bytes"] == 624_068_143_104
    exp_bad = copy.deepcopy(exp)
    for r in exp_bad["ranks"]:
        if r["role"] == "rollout":
            r["phases"][0]["host"]["cpu_optimizer_offload_bytes"] = 12345
            break
    with pytest.raises(ValueError, match="rollout must not duplicate"):
        evaluate_scenario_budget(exp_bad, model_manifest=model)


def test_p0e_shared_resource_id_forbids_merging_offload_process_or_mixed_components():
    # Cannot merge per-rank process_overhead_bytes
    s_proc = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=1000,
        phases_train=[
            _make_phase(
                "train_fwd_bwd",
                node_shared_host=True,
                shared_resource_id="res1",
                process_overhead_bytes=100,
            )
        ],
    )
    with pytest.raises(ValueError, match="process_overhead_bytes"):
        evaluate_scenario_budget(s_proc)

    # Cannot merge distinct rank CPU offload shards
    s_off = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=1000,
        phases_train=[
            _make_phase(
                "train_fwd_bwd",
                node_shared_host=True,
                shared_resource_id="res_off",
                cpu_optimizer_offload_bytes=100,
            )
        ],
    )
    with pytest.raises(ValueError, match="cpu_optimizer_offload_bytes"):
        evaluate_scenario_budget(s_off)

    # Same total (100 B) across different host components must be rejected
    s_mix = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=1000,
        phases_train=[
            _make_phase(
                "train_fwd_bwd",
                node_shared_host=True,
                shared_resource_id="res_mix",
                host_resident_weights_bytes=100,
            )
        ],
    )
    s_mix["ranks"][1]["phases"][0]["host"]["host_resident_weights_bytes"] = 0
    s_mix["ranks"][1]["phases"][0]["host"]["transfer_staging_buffers_bytes"] = 100
    with pytest.raises(ValueError, match="conflict|shared_resource_id"):
        evaluate_scenario_budget(s_mix)


def test_host_peak_computed_independently_from_device_max_phase_in_same_window():
    p_dev_heavy = _make_phase(
        "p_dev",
        lifecycle_window="train_win",
        train_weights_bytes=500,
        cpu_optimizer_offload_bytes=1,
    )
    p_host_heavy = _make_phase(
        "p_host",
        lifecycle_window="train_win",
        train_weights_bytes=200,
        cpu_optimizer_offload_bytes=200,
    )
    s = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=100,
        phases_train=[p_dev_heavy, p_host_heavy],
        phases_rollout=[_make_phase("rollout_decode", role="rollout", rollout_weights_bytes=50)],
        windows=[
            {"window": "train_win", "roles": ["training"]},
            {"window": "rollout_decode", "roles": ["rollout"]},
        ],
    )
    result = evaluate_scenario_budget(s)
    assert result["nodes"]["node-0"]["peak_host_bytes"] == 200
    assert result["fit"] == "does_not_fit"


def test_device_only_and_host_only_headroom_overflow_isolated():
    s_dev = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=50000,
        headroom_device_bytes=100,
        headroom_host_bytes=500,
        phases_train=[_make_phase("train_fwd_bwd", train_weights_bytes=920)],
    )
    assert evaluate_scenario_budget(s_dev)["fit"] == "does_not_fit"

    s_host = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=10000,
        device_unit="B",
        host_capacity_bytes=5000,
        headroom_device_bytes=100,
        headroom_host_bytes=500,
        phases_train=[
            _make_phase(
                "train_fwd_bwd",
                train_weights_bytes=100,
                transfer_staging_buffers_bytes=2400,
            )
        ],
    )
    r_host = evaluate_scenario_budget(s_host)
    assert r_host["nodes"]["node-0"]["peak_host_bytes"] == 4800
    assert r_host["fit"] == "does_not_fit"

    s_eq = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=5300,
        headroom_device_bytes=100,
        headroom_host_bytes=500,
        phases_train=[
            _make_phase(
                "train_fwd_bwd",
                train_weights_bytes=900,
                transfer_staging_buffers_bytes=2400,
            )
        ],
    )
    assert evaluate_scenario_budget(s_eq)["fit"] == "fits"


def test_node_host_aggregation_catches_int64_overflow():
    s = _make_minimal_scenario(
        devices_per_node=2,
        device_capacity=1000,
        device_unit="B",
        host_capacity_bytes=INT64_MAX,
        phases_train=[_make_phase("train_fwd_bwd", cpu_optimizer_offload_bytes=2**62)],
    )
    with pytest.raises(OverflowError):
        evaluate_scenario_budget(s)


def test_unknown_component_or_allocator_fails_closed_to_unknown():
    s = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=1_000_000,
        device_unit="B",
        phases_train=[
            _make_phase("train_fwd_bwd", train_weights_bytes=100, allocator_overhead_bytes=None),
        ],
    )
    result = evaluate_scenario_budget(s)
    assert result["fit"] == "unknown"
    assert result["ranks"][0]["peak_device_bytes"] is None
    assert result["ranks"][0]["known_subtotal_max_device_bytes"] == 100

    s2 = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=100,
        device_unit="B",
        phases_train=[
            _make_phase("train_fwd_bwd", train_weights_bytes=250, activations_bytes=None)
        ],
    )
    r2 = evaluate_scenario_budget(s2)
    assert r2["fit"] == "unknown"
    assert r2["known_subtotal_exceeds_capacity"] is True

    s3 = _make_minimal_scenario(devices_per_node=1, host_capacity_bytes=None)
    assert evaluate_scenario_budget(s3)["fit"] == "unknown"


# ---------------------------------------------------------------------------
# Group 4: P0-B engine width, P0-C full Cartesian mesh & SP, P1-1/P1-2
# ---------------------------------------------------------------------------


def test_p0b_rollout_engine_width_rejects_ep_wider_than_engine_and_zero_width():
    s = _make_minimal_scenario(node_count=2, devices_per_node=4)
    s["placement"].update(
        {
            "rollout_engine_gpus": 4,
            "num_rollout_engines": 2,
            "rollout_engine_stage_gpus": 4,
        }
    )
    # Rollout EP=8 cannot fit inside a 4-GPU SGLang engine (must hit ep*etp check)
    with pytest.raises(ValueError, match=r"ep\*etp"):
        validate_scenario(s)

    s_zero = _make_minimal_scenario(devices_per_node=4)
    s_zero["placement"]["rollout_engine_gpus"] = 0
    with pytest.raises(ValueError, match="rollout_engine_gpus"):
        validate_scenario(s_zero)


def test_p0c_cartesian_connectivity_ep_in_pp_global_range_and_moe_ep1_sp():
    # 1. Disconnected 3D grid passing pairwise intersection must be rejected
    s_disc = _make_minimal_scenario(node_count=1, devices_per_node=8)
    s_disc["parallelism"]["training"] = _make_role_parallelism(
        8, tp=2, cp=2, dp=2, pp=1, ep=8, sp_enabled=True
    )
    s_disc["parallelism"]["training"]["process_groups"]["dp"] = [
        [0, 3],
        [1, 2],
        [4, 7],
        [5, 6],
    ]
    with pytest.raises(ValueError, match="connected|Cartesian|orthogonal"):
        validate_scenario(s_disc)

    # 2. EP crossing PP stages ([0..6, 15]) must be rejected
    s_ep_pp = _make_minimal_scenario(node_count=2, devices_per_node=8)
    s_ep_pp["parallelism"]["training"] = _make_role_parallelism(16, tp=1, pp=2, ep=8)
    s_ep_pp["parallelism"]["training"]["process_groups"]["ep"] = [
        [0, 1, 2, 3, 4, 5, 6, 15],
        [8, 9, 10, 11, 12, 13, 14, 7],
    ]
    s_ep_pp["parallelism"]["rollout"] = _make_role_parallelism(16, tp=1, pp=2, ep=8)
    s_ep_pp["network"]["cross_node_ep_expected"] = True
    s_ep_pp["network"]["cross_node_pp_expected"] = True
    with pytest.raises(ValueError, match="PP stage|stage|ordered Cartesian"):
        validate_scenario(s_ep_pp)

    # 3. Replacing global_rank 0 with 999 in both ranks and groups must be rejected
    s_999 = _make_minimal_scenario(node_count=1, devices_per_node=4)
    s_999["ranks"][0]["global_rank"] = 999
    for g_list in s_999["parallelism"]["training"]["process_groups"].values():
        for g in g_list:
            for i, val in enumerate(g):
                if val == 0:
                    g[i] = 999
    with pytest.raises(ValueError, match="0\\.\\.|global_rank"):
        validate_scenario(s_999)

    # 4. MoE training with TP=2, EP=1, SP=False MUST be rejected (Megatron moe_layer.py:706-710)
    s_ep1 = _make_minimal_scenario(node_count=1, devices_per_node=4)
    s_ep1["parallelism"]["training"] = _make_role_parallelism(4, tp=2, dp=2, ep=1, sp_enabled=False)
    with pytest.raises(ValueError, match="sequence_parallel|sp_enabled"):
        validate_scenario(s_ep1)


def test_p1_1_compact_etp2_ep2_and_disaggregated_expansion_work():
    model = _load_task1()

    # 4-GPU TP2/DP2/EP2/ETP2/SP2 must generate orthogonal ETP=[[0,1],[2,3]], EP=[[0,2],[1,3]]
    sc = _filled_declarative_s0()
    sc["parallelism"]["training"] = {
        "world_size": 4,
        "tp": 2,
        "pp": 1,
        "cp": 1,
        "dp": 2,
        "ep": 2,
        "etp": 2,
        "sp": 2,
        "sp_enabled": True,
    }
    sc["parallelism"]["rollout"] = {
        "world_size": 4,
        "tp": 2,
        "pp": 1,
        "cp": 1,
        "dp": 2,
        "ep": 2,
        "etp": 2,
        "sp": 1,
        "sp_enabled": False,
    }
    sc["kv_replication"]["tp_size"] = 2
    sc["kv_replication"]["per_rank_kv_heads"] = [1, 1]
    exp = expand_declarative_scenario(sc, model)
    assert exp["parallelism"]["training"]["process_groups"]["etp"] == [[0, 1], [2, 3]]
    assert exp["parallelism"]["training"]["process_groups"]["ep"] == [[0, 2], [1, 3]]
    validate_scenario(exp, model_manifest=model)

    # Disaggregated 4-GPU (2 train + 2 rollout) assigns disjoint physical devices [0,1] vs [2,3]
    sc_dis = _filled_declarative_s0()
    sc_dis["placement"] = {
        "mode": "disaggregated",
        "train_gpu_count": 2,
        "rollout_gpu_count": 2,
        "time_multiplexed": False,
        "explicit_concurrent_colocation": False,
        "rollout_engine_gpus": 2,
        "num_rollout_engines": 1,
        "rollout_engine_stage_gpus": 2,
    }
    sc_dis["phase_overlap"]["windows"] = [{"window": "active", "roles": ["training", "rollout"]}]
    sc_dis["phase_overlap"]["train_rollout_overlap"] = True
    sc_dis["parallelism"]["training"] = {
        "world_size": 2,
        "tp": 1,
        "pp": 1,
        "cp": 1,
        "dp": 2,
        "ep": 2,
        "etp": 1,
        "sp": 1,
        "sp_enabled": False,
    }
    sc_dis["parallelism"]["rollout"] = copy.deepcopy(sc_dis["parallelism"]["training"])
    exp_dis = expand_declarative_scenario(sc_dis, model)
    t_devs = [r["device_id"] for r in exp_dis["ranks"] if r["role"] == "training"]
    r_devs = [r["device_id"] for r in exp_dis["ranks"] if r["role"] == "rollout"]
    assert set(t_devs).isdisjoint(set(r_devs))
    validate_scenario(exp_dis, model_manifest=model)


def test_p1_2_pre_allocation_limits_and_dp_opt_sharding_rejection():
    model = _load_task1()
    sc = _filled_declarative_s0()
    sc["placement"]["train_gpu_count"] = 4097
    sc["parallelism"]["training"]["world_size"] = 4097
    with pytest.raises(ValueError, match="MAX_REASONABLE_RANKS|exceeds"):
        expand_declarative_scenario(sc, model)

    sc_dp = _filled_declarative_s0()
    sc_dp["workload"]["offload"]["dp_optimizer_sharding_assumed"] = True
    with pytest.raises(ValueError, match="not yet modeled|dp_optimizer_sharding"):
        evaluate_scenario_budget(sc_dp, model_manifest=model)


def test_multi_node_accepts_honest_pp_only_and_rejects_mismatched_flags():
    s_pp = _make_minimal_scenario(
        node_count=2,
        devices_per_node=4,
        parallelism={
            "training": _make_role_parallelism(8, tp=1, pp=2, ep=4),
            "rollout": _make_role_parallelism(8, tp=1, pp=2, ep=4),
        },
    )
    s_pp["placement"]["rollout_engine_stage_gpus"] = 4
    s_pp["network"]["cross_node_ep_expected"] = False
    s_pp["network"]["cross_node_tp_cp_expected"] = False
    s_pp["network"]["cross_node_pp_expected"] = True
    validate_scenario(s_pp)

    s_lie = copy.deepcopy(s_pp)
    s_lie["network"]["cross_node_ep_expected"] = True
    with pytest.raises(ValueError, match="cross_node_ep_expected"):
        validate_scenario(s_lie)


# ---------------------------------------------------------------------------
# Group 5: P0-F hardware/provisioning binding, P0-G Task 5 strict checks
# ---------------------------------------------------------------------------


def test_p0f_measured_hardware_capacity_and_provisioning_strictly_bound():
    # Wrong hardware_identity ("CPU" or "1x8 H200" on 1x4 H100) rejected
    s1 = _make_minimal_scenario(node_count=1, devices_per_node=4)
    s1["measurement"] = _make_measured_measurement(s1)
    s1["measurement"]["run_identity"]["hardware_identity"] = "CPU"
    with pytest.raises(ValueError, match="hardware_identity"):
        validate_scenario(s1)

    s2 = _make_minimal_scenario(node_count=1, devices_per_node=4)
    s2["measurement"] = _make_measured_measurement(s2)
    s2["measurement"]["run_identity"]["hardware_identity"] = "1x8 NVIDIA H200 141GB HBM3e"
    with pytest.raises(ValueError, match="hardware_identity"):
        validate_scenario(s2)

    # Task 3 H100 reference cannot declare 1,000 GB
    s3 = _make_minimal_scenario(
        node_count=1,
        devices_per_node=4,
        device_capacity=1000,
        device_unit="GB",
        hw_ref_status="task3_single_h100_reference",
    )
    with pytest.raises(ValueError, match="80"):
        validate_scenario(s3)

    # Omitted provisioning_status on measured multi_node must be rejected
    s4 = _make_minimal_scenario(node_count=2, devices_per_node=4)
    del s4["network"]["provisioning_status"]
    for f in ("nic", "fabric", "transport", "software_version", "driver_version"):
        s4["network"][f] = f"ib-prod-{f}"
    s4["network"]["inter_node_fabric"] = "IB-NDR"
    s4["measurement"] = _make_measured_measurement(s4)
    with pytest.raises(ValueError, match="provisioning_status"):
        validate_scenario(s4)

    # Planned placeholder word in measured multi_node network rejected
    s5 = copy.deepcopy(s4)
    s5["network"]["provisioning_status"] = "provisioned"
    s5["network"]["fabric"] = "InfiniBand (planned)"
    with pytest.raises(ValueError, match="planned|TBD"):
        validate_scenario(s5)


def test_pending_measurement_rejects_extra_keys_and_fit_status_decoupled():
    s_extra = _make_minimal_scenario()
    s_extra["measurement"]["observed_peak_bytes"] = 999
    with pytest.raises(ValueError, match="unexpected"):
        validate_scenario(s_extra)

    s_evref = _make_minimal_scenario()
    s_evref["measurement"]["evidence_ref"] = "fake/single.log"
    with pytest.raises(ValueError, match="unexpected"):
        validate_scenario(s_evref)

    # Exact 3x2 matrix: fixed scenarios for fits, does_not_fit, unknown x pending/measured
    configs = {
        "fits": _make_minimal_scenario(devices_per_node=1, device_capacity=1000, device_unit="B"),
        "does_not_fit": _make_minimal_scenario(
            devices_per_node=1,
            device_capacity=50,
            device_unit="B",
            phases_train=[_make_phase("train_fwd_bwd", train_weights_bytes=100)],
        ),
        "unknown": _make_minimal_scenario(
            devices_per_node=1,
            device_capacity=1000,
            device_unit="B",
            phases_train=[
                _make_phase("train_fwd_bwd", train_weights_bytes=100, allocator_overhead_bytes=None)
            ],
        ),
    }
    for expected_fit, base in configs.items():
        s_p = copy.deepcopy(base)
        r_p = evaluate_scenario_budget(s_p)
        assert r_p["fit"] == expected_fit and r_p["measurement_status"] == "pending"
        s_m = copy.deepcopy(base)
        s_m["measurement"] = _make_measured_measurement(s_m)
        r_m = evaluate_scenario_budget(s_m)
        assert r_m["fit"] == expected_fit and r_m["measurement_status"] == "measured"


def test_p0g_task5_typo_path_scope_conflict_and_task1_revision_check(tmp_path):
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    t1_src = _load_task1()
    t3_src = json.loads((REPO_ROOT / TASK3_HARDWARE_MANIFEST_PATH).read_text(encoding="utf-8"))
    t1_dst = tmp_path / TASK1_MODEL_MANIFEST_PATH
    t3_dst = tmp_path / TASK3_HARDWARE_MANIFEST_PATH
    t5_ord = tmp_path / TASK5_ORDINARY_PROFILE_PATH
    t5_mtp = tmp_path / TASK5_MTP_PROFILE_PATH
    for p in (t1_dst, t3_dst, t5_ord, t5_mtp):
        p.parent.mkdir(parents=True, exist_ok=True)
    t1_dst.write_text(json.dumps(t1_src), encoding="utf-8")
    t3_dst.write_text(json.dumps(t3_src), encoding="utf-8")

    # Typo path must raise ValueError instead of missing_unmerged_reference
    m_typo = copy.deepcopy(manifest)
    m_typo["references"]["task5_ordinary_profile"]["path"] = "configs/typo.json"
    with pytest.raises(ValueError, match="path"):
        cross_validate_references(m_typo, repo_root=tmp_path)

    # Task 1 model_revision tampering must fail
    t1_bad = copy.deepcopy(t1_src)
    t1_bad["model_identity"]["revision"] = "0000000000000000000000000000000000000000"
    t1_dst.write_text(json.dumps(t1_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        cross_validate_references(manifest, repo_root=tmp_path)
    t1_dst.write_text(json.dumps(t1_src), encoding="utf-8")

    # Ordinary profile with MTP scope conflict must be rejected
    model_block = {
        "manifest_id": TASK1_MODEL_MANIFEST_ID,
        "model_id": TASK1_MODEL_ID,
        "revision": TASK1_MODEL_REVISION,
        "dtype": "bfloat16",
    }
    t5_ord.write_text(
        json.dumps(
            {
                "profile_id": TASK5_ORDINARY_PROFILE_ID,
                "ordinary_baseline_eligible": True,
                "scope": {
                    "acceptance_scope": "rfc642_task5_ordinary_bf16_hopper_baseline",
                    "ordinary_decode": True,
                    "lora_adapters": False,
                    "prefill_decode_disaggregation": False,
                    "dtype": "bfloat16",
                    "text_only": True,
                    "vision_inputs": False,
                    "fp8_quantization": False,
                    "mtp_enabled": True,
                    "mtp_training": True,
                    "speculative_decoding": False,
                },
                "mtp": {"enabled": False, "training": False, "speculative_decoding": False},
                "model": model_block,
            }
        ),
        encoding="utf-8",
    )
    t5_mtp.write_text(
        json.dumps(
            {
                "profile_id": TASK5_MTP_PROFILE_ID,
                "ordinary_baseline_eligible": False,
                "scope": {
                    "acceptance_scope": "upstream_mtp_reference_only",
                    "ordinary_decode": False,
                    "dtype": "bfloat16",
                    "text_only": True,
                    "vision_inputs": False,
                    "fp8_quantization": False,
                    "mtp_enabled": True,
                    "mtp_training": True,
                    "speculative_decoding": True,
                },
                "mtp": {"enabled": True, "training": True, "speculative_decoding": True},
                "model": model_block,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="scope|mtp"):
        cross_validate_references(manifest, repo_root=tmp_path)

    # MTP profile with both training=False and speculative_decoding=False must be rejected
    t5_ord.write_text(
        json.dumps(
            {
                "profile_id": TASK5_ORDINARY_PROFILE_ID,
                "ordinary_baseline_eligible": True,
                "scope": {
                    "acceptance_scope": "rfc642_task5_ordinary_bf16_hopper_baseline",
                    "ordinary_decode": True,
                    "lora_adapters": False,
                    "prefill_decode_disaggregation": False,
                    "dtype": "bfloat16",
                    "text_only": True,
                    "vision_inputs": False,
                    "fp8_quantization": False,
                    "mtp_enabled": False,
                    "mtp_training": False,
                    "speculative_decoding": False,
                },
                "mtp": {"enabled": False, "training": False, "speculative_decoding": False},
                "model": model_block,
            }
        ),
        encoding="utf-8",
    )
    t5_mtp.write_text(
        json.dumps(
            {
                "profile_id": TASK5_MTP_PROFILE_ID,
                "ordinary_baseline_eligible": False,
                "scope": {
                    "acceptance_scope": "upstream_mtp_reference_only",
                    "ordinary_decode": False,
                    "dtype": "bfloat16",
                    "text_only": True,
                    "vision_inputs": False,
                    "fp8_quantization": False,
                    "mtp_enabled": True,
                    "mtp_training": False,
                    "speculative_decoding": False,
                },
                "mtp": {"enabled": True, "training": False, "speculative_decoding": False},
                "model": model_block,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="training|speculative"):
        cross_validate_references(manifest, repo_root=tmp_path)


def test_p1_2_float_model_sizing_summary_rejected():
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    manifest["model_sizing_summary"]["text_params"] = float(
        manifest["model_sizing_summary"]["text_params"]
    )
    with pytest.raises(ValueError, match="exact int|model_sizing_summary"):
        cross_validate_references(manifest, repo_root=REPO_ROOT)


# ---------------------------------------------------------------------------
# Group 6: Exact verification of all 9 real scenarios (incl. S[7] EP4 rollout)
# ---------------------------------------------------------------------------


def test_real_capacity_manifest_all_nine_scenarios_exact():
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    model = _load_task1()
    report = evaluate_manifest(manifest, repo_root=REPO_ROOT)
    by_id = {s["scenario_id"]: s for s in report["scenarios"]}

    expected_bounds = {
        "h100_4gpu_tp1_ep4_cpu_offload": (46_005_678_592, 520_068_143_104, False),
        "h100_4gpu_tp2_ep4_cpu_offload": (41_151_423_232, 461_817_078_784, False),
        "h100_4gpu_tp1_ep4_gpu_master_overflow": (88_011_357_184, 352_045_428_736, True),
        "h200_8gpu_tp1_ep8_cpu_offload": (68_748_878_080, 430_392_819_712, False),
        "h200_8gpu_tp2_ep8_gpu_optimizer": (98_703_831_424, 16_000_000_000, False),
        "h100_8gpu_tp1_ep8_cpu_offload": (68_748_878_080, 430_392_819_712, False),
        "h100_8gpu_tp2_ep8_cpu_offload": (56_613_239_680, 352_724_733_952, False),
        "h100_2x4gpu_tp1_cp8_ep8_cross_node": (68_748_878_080, 223_196_409_856, False),
        "h100_2x8gpu_tp1_pp2_ep8_cross_node": (36_374_449_280, 223_196_475_392, False),
    }
    assert set(by_id) == set(expected_bounds)
    for sid, (dev_lb, host_lb, exceeds) in expected_bounds.items():
        rep = by_id[sid]
        assert rep["fit"] == "unknown"
        assert rep["measurement_status"] == "pending"
        assert rep["min_required_device_bytes_lower_bound"] == dev_lb
        assert rep["min_required_host_bytes_lower_bound"] == host_lb
        assert rep["known_subtotal_exceeds_capacity"] is exceeds

    # S[2] must declare lower_bound_overflow_proof purpose
    assert by_id["h100_4gpu_tp1_ep4_gpu_master_overflow"]["purpose"] == "lower_bound_overflow_proof"

    # Three TP=2 scenarios must declare sp_enabled=True for MoE training
    for tp2_id in (
        "h100_4gpu_tp2_ep4_cpu_offload",
        "h200_8gpu_tp2_ep8_gpu_optimizer",
        "h100_8gpu_tp2_ep8_cpu_offload",
    ):
        tp2_spec = {s["scenario_id"]: s for s in manifest["scenarios"]}[tp2_id]
        assert tp2_spec["parallelism"]["training"]["sp_enabled"] is True

    # S[7] rollout must use two 4-GPU engines with intra-engine EP=4 (21,002,839,296 B/rank)
    s7_spec = {s["scenario_id"]: s for s in manifest["scenarios"]}[
        "h100_2x4gpu_tp1_cp8_ep8_cross_node"
    ]
    assert s7_spec["placement"]["rollout_engine_gpus"] == 4
    assert s7_spec["parallelism"]["rollout"]["ep"] == 4
    assert s7_spec["parallelism"]["rollout"]["cp"] == 1
    assert s7_spec["network"]["cross_node_ep_expected"] is True
    assert s7_spec["network"]["cross_node_tp_cp_expected"] is True
    assert s7_spec["network"]["cross_node_pp_expected"] is False
    s7_exp = expand_declarative_scenario(s7_spec, model)
    assert s7_exp["parallelism"]["rollout"]["process_groups"]["ep"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    s7_roll = [r for r in s7_exp["ranks"] if r["role"] == "rollout"]
    assert all(r["phases"][0]["device"]["rollout_weights_bytes"] == 21_002_839_296 for r in s7_roll)
    assert all(r["phases"][0]["device"]["kv_cache_bytes"] == 335_544_320 for r in s7_roll)

    # S[8] exact PP=2 stage 0 vs stage 1 weights and honest PP-only cross-node flags
    s8_spec = {s["scenario_id"]: s for s in manifest["scenarios"]}[
        "h100_2x8gpu_tp1_pp2_ep8_cross_node"
    ]
    assert s8_spec["network"]["cross_node_ep_expected"] is False
    assert s8_spec["network"]["cross_node_tp_cp_expected"] is False
    assert s8_spec["network"]["cross_node_pp_expected"] is True
    s8_exp = expand_declarative_scenario(s8_spec, model)
    s8_train = {r["global_rank"]: r for r in s8_exp["ranks"] if r["role"] == "training"}
    assert s8_train[0]["phases"][0]["device"]["train_weights_bytes"] == 6_474_885_760
    assert s8_train[8]["phases"][0]["device"]["train_weights_bytes"] == 6_474_889_856

    # Runtime A_log FP32 delta reported honestly
    assert by_id["h100_4gpu_tp1_ep4_cpu_offload"]["runtime_a_log_fp32_delta_bytes"] == 1920
    assert by_id["h100_4gpu_tp2_ep4_cpu_offload"]["runtime_a_log_fp32_delta_bytes"] == 960


# ---------------------------------------------------------------------------
# Group 7: Restored R2 coverage (47->37 audit) + Round 4 P0-A..G & P1-1..2
# ---------------------------------------------------------------------------


def test_r2_non_overlapping_phases_take_max_not_sum():
    p1 = _make_phase("forward", train_weights_bytes=300, activations_bytes=400)
    p2 = _make_phase("backward", train_weights_bytes=300, gradients_bytes=300)
    w = [
        {"window": "forward", "roles": ["training"]},
        {"window": "backward", "roles": ["training"]},
        {"window": "rollout_decode", "roles": ["rollout"]},
    ]
    s = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=1000,
        device_unit="B",
        phases_train=[p1, p2],
        phases_rollout=[_make_phase("rollout_decode", role="rollout", rollout_weights_bytes=200)],
        windows=w,
    )
    result = evaluate_scenario_budget(s)
    train_rank = [r for r in result["ranks"] if r["role"] == "training"][0]
    assert train_rank["peak_device_bytes"] == 700
    assert len(train_rank["phases"]) == 2
    assert result["fit"] == "fits"


def test_r2_concurrent_colocated_roles_sum_and_reject_disjoint_windows():
    s = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=1000,
        device_unit="B",
        placement_mode="colocated_concurrent",
        time_multiplexed=False,
        explicit_concurrent_colocation=True,
        phases_train=[_make_phase("shared", role="training", train_weights_bytes=600)],
        phases_rollout=[_make_phase("shared", role="rollout", rollout_weights_bytes=500)],
    )
    result = evaluate_scenario_budget(s)
    assert result["nodes"]["node-0"]["per_device_peak_bytes"]["0"] == 1100
    assert result["fit"] == "does_not_fit"

    s_disjoint = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=1000,
        device_unit="B",
        placement_mode="colocated_concurrent",
        time_multiplexed=False,
        explicit_concurrent_colocation=True,
        windows=[
            {"window": "train_fwd_bwd", "roles": ["training"]},
            {"window": "rollout_decode", "roles": ["rollout"]},
        ],
    )
    with pytest.raises(ValueError, match="concurrent|overlap"):
        validate_scenario(s_disjoint)


def test_r2_disaggregated_roles_accounted_on_separate_devices():
    s = _make_minimal_scenario(
        devices_per_node=2,
        train_gpu_count=1,
        rollout_gpu_count=1,
        device_capacity=1000,
        device_unit="B",
        placement_mode="disaggregated",
        time_multiplexed=False,
        phases_train=[_make_phase("active", role="training", train_weights_bytes=600)],
        phases_rollout=[_make_phase("active", role="rollout", rollout_weights_bytes=500)],
    )
    result = evaluate_scenario_budget(s)
    assert result["nodes"]["node-0"]["per_device_peak_bytes"]["0"] == 600
    assert result["nodes"]["node-0"]["per_device_peak_bytes"]["1"] == 500
    assert result["fit"] == "fits"


def test_r2_unlisted_window_duplicate_window_role_mismatch_and_extra_device_key():
    s_unlisted = _make_minimal_scenario(
        devices_per_node=1,
        phases_train=[_make_phase("orphan", lifecycle_window="never_listed")],
    )
    with pytest.raises(ValueError, match="unlisted window"):
        validate_scenario(s_unlisted)

    s_dup = _make_minimal_scenario(
        devices_per_node=1,
        windows=[
            {"window": "train_fwd_bwd", "roles": ["training"]},
            {"window": "train_fwd_bwd", "roles": ["training"]},
            {"window": "rollout_decode", "roles": ["rollout"]},
        ],
    )
    with pytest.raises(ValueError, match="duplicate window"):
        validate_scenario(s_dup)

    s_role = _make_minimal_scenario(
        devices_per_node=1,
        phases_train=[_make_phase("train_fwd_bwd", role="rollout")],
    )
    with pytest.raises(ValueError, match="phase.role"):
        validate_scenario(s_role)

    s_extra = _make_minimal_scenario(devices_per_node=1)
    s_extra["ranks"][0]["phases"][0]["device"]["extra_workspace_bytes"] = None
    with pytest.raises(ValueError, match="unexpected"):
        validate_scenario(s_extra)


def test_r2_duplicate_rank_oob_device_disaggregated_share_8plus16_and_8plus8():
    s_oob = _make_minimal_scenario(devices_per_node=2)
    s_oob["ranks"][1]["device_id"] = 2
    with pytest.raises(ValueError, match="device_id"):
        validate_scenario(s_oob)

    s_loc = _make_minimal_scenario(devices_per_node=2)
    s_loc["ranks"][1]["local_rank"] = 0
    with pytest.raises(ValueError, match="duplicate local_rank"):
        validate_scenario(s_loc)

    s_dev = _make_minimal_scenario(devices_per_node=2)
    s_dev["ranks"][1]["device_id"] = 0
    with pytest.raises(ValueError, match="duplicate device_id"):
        validate_scenario(s_dev)

    s_share = _make_minimal_scenario(
        devices_per_node=2,
        train_gpu_count=1,
        rollout_gpu_count=1,
        placement_mode="disaggregated",
        time_multiplexed=False,
    )
    s_share["ranks"][1]["device_id"] = 0
    s_share["ranks"][1]["local_rank"] = 0
    with pytest.raises(ValueError, match="disaggregated"):
        validate_scenario(s_share)

    s_8_16 = _make_minimal_scenario(
        node_count=1,
        devices_per_node=8,
        train_gpu_count=8,
        rollout_gpu_count=16,
        placement_mode="disaggregated",
        time_multiplexed=False,
    )
    with pytest.raises(ValueError, match="exceeds|physical"):
        validate_scenario(s_8_16)

    s_unmux = _make_minimal_scenario(
        node_count=1,
        devices_per_node=8,
        train_gpu_count=8,
        rollout_gpu_count=8,
        placement_mode="colocated_concurrent",
        time_multiplexed=False,
    )
    with pytest.raises(ValueError, match="time_multiplex"):
        validate_scenario(s_unmux)


def test_r2_group_width_product_dp_copy_tp_and_ep_etp_pp_divisibility():
    s_w = _make_minimal_scenario(devices_per_node=4)
    s_w["parallelism"]["training"]["process_groups"]["tp"] = [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="must have size"):
        validate_scenario(s_w)

    s_prod = _make_minimal_scenario(devices_per_node=4)
    s_prod["parallelism"]["training"]["dp"] = 2
    with pytest.raises(ValueError, match="world_size"):
        validate_scenario(s_prod)

    s_orth = _make_minimal_scenario(devices_per_node=4)
    s_orth["parallelism"]["training"] = _make_role_parallelism(4, tp=2, ep=4, sp_enabled=True)
    s_orth["parallelism"]["training"]["process_groups"]["dp"] = [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="orthogonal"):
        validate_scenario(s_orth)

    s_div = _make_minimal_scenario(node_count=2, devices_per_node=4)
    s_div["parallelism"]["training"] = _make_role_parallelism(8, tp=1, pp=2, ep=8, etp=1)
    with pytest.raises(ValueError, match="divide"):
        validate_scenario(s_div)


def test_r2_single_node_fake_network_and_multi_node_no_cross_traffic():
    s_fab = _make_minimal_scenario(node_count=1, devices_per_node=4)
    s_fab["network"]["inter_node_fabric"] = "InfiniBand NDR"
    with pytest.raises(ValueError, match="single_node"):
        validate_scenario(s_fab)

    s_cross = _make_minimal_scenario(node_count=1, devices_per_node=4)
    s_cross["network"]["cross_node_ep_expected"] = True
    with pytest.raises(ValueError, match="cross_node"):
        validate_scenario(s_cross)

    s_none = _make_minimal_scenario(
        node_count=2,
        devices_per_node=4,
        parallelism={
            "training": _make_role_parallelism(8, tp=1, pp=1, ep=4),
            "rollout": _make_role_parallelism(8, tp=1, pp=1, ep=4),
        },
    )
    s_none["network"]["cross_node_ep_expected"] = False
    s_none["network"]["cross_node_tp_cp_expected"] = False
    s_none["network"]["cross_node_pp_expected"] = False
    with pytest.raises(ValueError, match="cross-node|cross_node"):
        validate_scenario(s_none)


@pytest.mark.parametrize(
    "missing_key",
    ["nic", "fabric", "transport", "software_version", "driver_version"],
)
def test_r2_multi_node_requires_complete_network_fields(missing_key):
    s = _make_minimal_scenario(node_count=2, devices_per_node=4)
    s["network"][missing_key] = None
    with pytest.raises(ValueError, match=missing_key):
        validate_scenario(s)


def test_r2_mtp_eligible_rejection_and_pending_six_standard_fields():
    s_mtp = _make_minimal_scenario(mtp_enabled=True, ordinary_baseline_eligible=True)
    with pytest.raises(ValueError, match="MTP"):
        validate_scenario(s_mtp)

    for field, value in [
        ("rank_peaks", [{"allocated_peak_bytes": 1, "reserved_peak_bytes": 1}]),
        ("host_peaks", [{"node_id": "node-0", "host_peak_bytes": 1}]),
        ("command", "python train.py"),
        ("collection_method", "nvml"),
        ("evidence_refs", ["fake.log"]),
        ("run_identity", {"model_manifest_id": "x"}),
    ]:
        s = _make_minimal_scenario()
        s["measurement"][field] = value
        with pytest.raises(ValueError, match="pending"):
            validate_scenario(s)


def test_r2_measured_full_anti_forgery_suite():
    s1 = _make_minimal_scenario(devices_per_node=2)
    s1["measurement"] = _make_measured_measurement(s1)
    s1["measurement"]["evidence_refs"] = []
    with pytest.raises(ValueError, match="evidence_refs"):
        validate_scenario(s1)

    s2 = _make_minimal_scenario(devices_per_node=2)
    s2["measurement"] = _make_measured_measurement(s2)
    s2["measurement"]["rank_peaks"] = s2["measurement"]["rank_peaks"][:-1]
    with pytest.raises(ValueError, match="rank_peaks"):
        validate_scenario(s2)

    s3 = _make_minimal_scenario(devices_per_node=2)
    s3["measurement"] = _make_measured_measurement(s3)
    s3["measurement"]["rank_peaks"][0]["reserved_peak_bytes"] = 500
    s3["measurement"]["rank_peaks"][0]["allocated_peak_bytes"] = 1000
    with pytest.raises(ValueError, match="reserved"):
        validate_scenario(s3)

    s4 = _make_minimal_scenario(node_count=2, devices_per_node=2)
    s4["network"]["provisioning_status"] = "provisioned"
    s4["network"]["inter_node_fabric"] = "InfiniBand-NDR"
    for f in ("nic", "fabric", "transport", "software_version", "driver_version"):
        s4["network"][f] = f"ib-prod-{f}"
    s4["measurement"] = _make_measured_measurement(s4)
    s4["measurement"]["host_peaks"] = s4["measurement"]["host_peaks"][:1]
    with pytest.raises(ValueError, match="host_peaks"):
        validate_scenario(s4)

    s5 = _make_minimal_scenario(devices_per_node=2)
    s5["measurement"] = _make_measured_measurement(s5)
    s5["measurement"]["rank_peaks"][0]["allocated_peak_bytes"] = -1
    with pytest.raises(ValueError, match="allocated_peak_bytes"):
        validate_scenario(s5)

    s6 = _make_minimal_scenario(devices_per_node=2)
    s6["measurement"] = _make_measured_measurement(s6)
    s6["measurement"]["rank_peaks"][0]["global_rank"] = 999
    with pytest.raises(ValueError, match="unexpected"):
        validate_scenario(s6)

    s7 = _make_minimal_scenario(devices_per_node=2)
    s7["measurement"] = _make_measured_measurement(s7)
    s7["measurement"]["run_identity"]["model_revision"] = "deadbeef"
    with pytest.raises(ValueError, match="model_revision"):
        validate_scenario(s7)

    s8 = _make_minimal_scenario(devices_per_node=2)
    s8["measurement"] = _make_measured_measurement(s8)
    s8["measurement"]["run_identity"]["software_stack"] = {"torch": None}
    with pytest.raises(ValueError, match="software_stack"):
        validate_scenario(s8)

    s9 = _make_minimal_scenario(node_count=2, devices_per_node=4)
    s9["measurement"] = _make_measured_measurement(s9)
    with pytest.raises(ValueError, match="provisioning_status"):
        validate_scenario(s9)

    s10 = _make_minimal_scenario(devices_per_node=2)
    s10["measurement"] = _make_measured_measurement(s10)
    s10["measurement"]["host_peaks"][0]["host_peak_bytes"] = 2**63
    with pytest.raises((OverflowError, ValueError)):
        validate_scenario(s10)


def test_r2_duplicate_json_keys_bool_version_and_expanded_tampering(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"schema_version": 1, "schema_version": 1, "scenarios": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_capacity_manifest(dup)

    bool_ver = tmp_path / "bool.json"
    bool_ver.write_text('{"schema_version": true, "scenarios": [{}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_capacity_manifest(bool_ver)

    model = _load_task1()
    exp = expand_declarative_scenario(_filled_declarative_s0(), model)
    tampered_w = copy.deepcopy(exp)
    tampered_w["ranks"][0]["phases"][0]["device"]["train_weights_bytes"] = 0
    with pytest.raises(ValueError, match="train_weights_bytes"):
        evaluate_scenario_budget(tampered_w, model_manifest=model)

    tampered_seq = copy.deepcopy(exp)
    tampered_seq["workload"]["sequence_length"] = 262_144
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        evaluate_scenario_budget(tampered_seq, model_manifest=model)


def test_r2_task1_task3_task5_missing_present_string_bool_and_layer_tamper(tmp_path):
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    t1_src = _load_task1()
    t3_src = json.loads((REPO_ROOT / TASK3_HARDWARE_MANIFEST_PATH).read_text(encoding="utf-8"))
    t1_dst = tmp_path / TASK1_MODEL_MANIFEST_PATH
    t3_dst = tmp_path / TASK3_HARDWARE_MANIFEST_PATH
    t5_ord = tmp_path / TASK5_ORDINARY_PROFILE_PATH
    t5_mtp = tmp_path / TASK5_MTP_PROFILE_PATH
    for p in (t1_dst, t3_dst, t5_ord, t5_mtp):
        p.parent.mkdir(parents=True, exist_ok=True)
    t1_dst.write_text(json.dumps(t1_src), encoding="utf-8")
    t3_dst.write_text(json.dumps(t3_src), encoding="utf-8")

    missing = cross_validate_references(manifest, repo_root=tmp_path)
    assert missing["task1"]["status"] == "verified"
    assert missing["task1"]["manifest_id"] == TASK1_MODEL_MANIFEST_ID
    assert missing["task3"]["status"] == "verified"
    assert missing["task3"]["manifest_id"] == "qwen3_6_miles_h100"
    assert missing["task5_ordinary"]["status"] == "missing_unmerged_reference"
    assert missing["task5_ordinary"]["expected_profile_id"] == TASK5_ORDINARY_PROFILE_ID
    assert "#1269" in missing["task5_ordinary"]["message"]
    assert missing["task5_mtp"]["status"] == "missing_unmerged_reference"

    ord_ok = {
        "profile_id": TASK5_ORDINARY_PROFILE_ID,
        "ordinary_baseline_eligible": True,
        "scope": {
            "acceptance_scope": "rfc642_task5_ordinary_bf16_hopper_baseline",
            "ordinary_decode": True,
            "lora_adapters": False,
            "prefill_decode_disaggregation": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": False,
            "mtp_training": False,
            "speculative_decoding": False,
        },
        "mtp": {"enabled": False, "training": False, "speculative_decoding": False},
        "model": {
            "manifest_id": TASK1_MODEL_MANIFEST_ID,
            "model_id": TASK1_MODEL_ID,
            "revision": TASK1_MODEL_REVISION,
            "dtype": "bfloat16",
        },
    }
    mtp_ok = {
        "profile_id": TASK5_MTP_PROFILE_ID,
        "ordinary_baseline_eligible": False,
        "scope": {
            "acceptance_scope": "upstream_mtp_reference_only",
            "ordinary_decode": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": True,
            "mtp_training": True,
            "speculative_decoding": True,
        },
        "mtp": {"enabled": True, "training": True, "speculative_decoding": True},
        "model": {
            "manifest_id": TASK1_MODEL_MANIFEST_ID,
            "model_id": TASK1_MODEL_ID,
            "revision": TASK1_MODEL_REVISION,
            "dtype": "bfloat16",
        },
    }
    t5_ord.write_text(json.dumps(ord_ok), encoding="utf-8")
    t5_mtp.write_text(json.dumps(mtp_ok), encoding="utf-8")
    present = cross_validate_references(manifest, repo_root=tmp_path)
    assert present["task5_ordinary"]["status"] == "verified"
    assert present["task5_ordinary"]["profile_id"] == TASK5_ORDINARY_PROFILE_ID
    assert present["task5_ordinary"]["ordinary_baseline_eligible"] is True
    assert present["task5_mtp"]["status"] == "verified"
    assert present["task5_mtp"]["profile_id"] == TASK5_MTP_PROFILE_ID
    assert present["task5_mtp"]["ordinary_baseline_eligible"] is False

    # String "false" rejected
    bad_str = copy.deepcopy(mtp_ok)
    bad_str["mtp"]["enabled"] = "false"
    t5_mtp.write_text(json.dumps(bad_str), encoding="utf-8")
    with pytest.raises(ValueError, match="bool"):
        cross_validate_references(manifest, repo_root=tmp_path)
    t5_mtp.write_text(json.dumps(mtp_ok), encoding="utf-8")

    # Task 1 layer count tamper rejected
    t1_bad = copy.deepcopy(t1_src)
    t1_bad["model_identity"]["config_fingerprint"]["num_hidden_layers"] = 32
    t1_dst.write_text(json.dumps(t1_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="num_hidden_layers"):
        cross_validate_references(manifest, repo_root=tmp_path)


# --- Round 4 NEW P0-A..G & P1-1..2 adversarial regressions ---


def test_r4_p0a_mixed_compact_and_expanded_rejected_and_tp32_no_implicit_gdn_rep():
    model = _load_task1()
    sc = _filled_declarative_s0()
    exp = expand_declarative_scenario(sc, model)
    exp["phase_overhead_defaults"] = sc["phase_overhead_defaults"]
    with pytest.raises(ValueError, match="not both"):
        evaluate_scenario_budget(exp, model_manifest=model)

    # TP=32 exceeds 16 query heads and 16 GDN key heads -> must reject
    sc32 = _filled_declarative_s0()
    sc32["devices_per_node"] = 32
    sc32["placement"].update(
        {
            "train_gpu_count": 32,
            "rollout_gpu_count": 32,
            "rollout_engine_gpus": 32,
            "num_rollout_engines": 1,
            "rollout_engine_stage_gpus": 32,
        }
    )
    sc32["parallelism"]["training"].update(
        {"world_size": 32, "tp": 32, "dp": 1, "ep": 32, "sp": 32, "sp_enabled": True}
    )
    sc32["parallelism"]["rollout"].update(
        {"world_size": 32, "tp": 32, "dp": 1, "ep": 32, "sp": 1, "sp_enabled": False}
    )
    sc32["kv_replication"].update(
        {"tp_size": 32, "replication_factor": 16, "per_rank_kv_heads": [1] * 32}
    )
    with pytest.raises(ValueError, match="not divisible|num_attention_heads|linear_num_key_heads"):
        evaluate_scenario_budget(sc32, model_manifest=model)


def test_r4_p0b_rollout_engine_boundaries_all_dims_and_missing_id_rejected():
    # Missing rollout_engine_gpus rejected
    s_miss = _make_minimal_scenario(node_count=2, devices_per_node=4)
    del s_miss["placement"]["rollout_engine_gpus"]
    with pytest.raises(ValueError, match="rollout_engine_gpus"):
        validate_scenario(s_miss)

    # 4-GPU engine with TP=8 rejected
    s_tp8 = _make_minimal_scenario(
        node_count=2,
        devices_per_node=4,
        parallelism={
            "training": _make_role_parallelism(8, tp=1, ep=8),
            "rollout": _make_role_parallelism(8, tp=8, dp=1, ep=4),
        },
    )
    s_tp8["placement"].update(
        {"rollout_engine_gpus": 4, "num_rollout_engines": 2, "rollout_engine_stage_gpus": 4}
    )
    s_tp8["kv_replication"].update(
        {"tp_size": 8, "replication_factor": 4, "per_rank_kv_heads": [1] * 8}
    )
    with pytest.raises(ValueError, match="tp\\*cp|engine"):
        validate_scenario(s_tp8)

    # Two 8-GPU engines with cross-engine PP=2 rejected (ep=4 fits stage_w=4, hits PP boundary)
    s_pp = _make_minimal_scenario(
        node_count=2,
        devices_per_node=8,
        parallelism={
            "training": _make_role_parallelism(16, tp=1, pp=2, ep=8),
            "rollout": _make_role_parallelism(16, tp=1, pp=2, ep=4),
        },
    )
    s_pp["placement"].update(
        {"rollout_engine_gpus": 8, "num_rollout_engines": 2, "rollout_engine_stage_gpus": 4}
    )
    s_pp["network"]["cross_node_ep_expected"] = False
    s_pp["network"]["cross_node_pp_expected"] = True
    with pytest.raises(ValueError, match="multiple 8-GPU engines"):
        validate_scenario(s_pp)

    # Cross-engine ETP=[0,4] rejected
    s_etp = _make_minimal_scenario(
        node_count=2,
        devices_per_node=4,
        parallelism={
            "training": _make_role_parallelism(8, tp=1, ep=8),
            "rollout": _make_role_parallelism(8, tp=1, ep=2, etp=2),
        },
    )
    s_etp["placement"].update(
        {"rollout_engine_gpus": 4, "num_rollout_engines": 2, "rollout_engine_stage_gpus": 4}
    )
    s_etp["parallelism"]["rollout"]["process_groups"]["etp"] = [
        [0, 4],
        [2, 6],
        [1, 5],
        [3, 7],
    ]
    with pytest.raises(ValueError, match="etp|engines|ordered Cartesian"):
        validate_scenario(s_etp)


def test_r4_p0c_dp_crossing_pp_and_reversed_sp_rejected():
    model = _load_task1()
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    s8 = copy.deepcopy(manifest["scenarios"][8])
    s8["host_memory_capacity_bytes"] = 1_000_000_000_000
    for role in ("training", "rollout"):
        s8["phase_overhead_defaults"][role] = {k: 0 for k in s8["phase_overhead_defaults"][role]}
    exp = expand_declarative_scenario(s8, model)
    # Swap 7 and 15 in DP so DP mixes PP stage 0 and stage 1
    exp["parallelism"]["training"]["process_groups"]["dp"] = [
        [0, 1, 2, 3, 4, 5, 6, 15],
        [8, 9, 10, 11, 12, 13, 14, 7],
    ]
    with pytest.raises(ValueError, match="PP stages|stage|ordered Cartesian"):
        validate_scenario(exp, model_manifest=model)

    # Reversed SP order relative to TP must be rejected
    s_sp = _make_minimal_scenario(devices_per_node=4)
    s_sp["parallelism"]["training"] = _make_role_parallelism(4, tp=2, ep=4, sp_enabled=True)
    s_sp["parallelism"]["training"]["process_groups"]["sp"] = [[1, 0], [2, 3]]
    with pytest.raises(ValueError, match="sp process_groups.*order"):
        validate_scenario(s_sp)


def test_r4_p0d_split_ep_group_across_windows_and_expanded_bad_schedule_rejected():
    model = _load_task1()
    sc = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc["placement"]["mode"] = "colocated_concurrent"
    sc["placement"]["time_multiplexed"] = False
    sc["placement"]["explicit_concurrent_colocation"] = True
    sc["phase_overlap"]["train_rollout_overlap"] = True
    sc["phase_overlap"]["windows"] = [{"window": "active", "roles": ["training", "rollout"]}]
    exp = expand_declarative_scenario(sc, model)

    # Split EP=4 across windows A and B so each window sees only 2 ranks of the 4-rank EP group
    exp["phase_overlap"]["windows"] = [
        {"window": "A", "roles": ["training", "rollout"]},
        {"window": "B", "roles": ["training", "rollout"]},
    ]
    for r in exp["ranks"]:
        gr = r["global_rank"]
        if r["role"] == "training":
            r["phases"][0]["lifecycle_window"] = "A" if gr < 2 else "B"
        else:
            r["phases"][0]["lifecycle_window"] = "B" if gr < 2 else "A"
    with pytest.raises(ValueError, match="splits ep group|physical device hosting both"):
        validate_scenario(exp, model_manifest=model)

    # Also trigger splits ep group directly with real same-device overlap on rank 0
    exp2 = copy.deepcopy(exp)
    for r in exp2["ranks"]:
        gr = r["global_rank"]
        if r["role"] == "training":
            r["phases"][0]["lifecycle_window"] = "A" if gr < 2 else "B"
        else:
            r["phases"][0]["lifecycle_window"] = "A" if gr < 2 else "B"
    with pytest.raises(ValueError, match="splits ep group"):
        validate_scenario(exp2, model_manifest=model)

    # Expanded non-time-multiplexed colocated_concurrent scenario with [null] schedule rejected
    sc_conc = _filled_declarative_s0()
    sc_conc["placement"]["mode"] = "colocated_concurrent"
    sc_conc["placement"]["time_multiplexed"] = False
    sc_conc["placement"]["explicit_concurrent_colocation"] = True
    sc_conc["phase_overlap"]["train_rollout_overlap"] = True
    sc_conc["phase_overlap"]["windows"] = [{"window": "active", "roles": ["training", "rollout"]}]
    exp_bad = expand_declarative_scenario(sc_conc, model)
    exp_bad["placement"]["time_multiplexing_schedule"] = [None]
    with pytest.raises(ValueError, match="time_multiplexing_schedule must be empty"):
        validate_scenario(exp_bad)


def test_r4_p0e_same_node_disaggregated_retains_offload_cross_node_isolated():
    model = _load_task1()
    sc = _filled_declarative_s0(host_cap=500_000_000_000)
    sc["placement"] = {
        "mode": "disaggregated",
        "train_gpu_count": 2,
        "rollout_gpu_count": 2,
        "time_multiplexed": False,
        "explicit_concurrent_colocation": False,
        "rollout_engine_gpus": 2,
        "num_rollout_engines": 1,
        "rollout_engine_stage_gpus": 2,
    }
    sc["phase_overlap"]["train_rollout_overlap"] = False
    sc["phase_overlap"]["windows"] = [
        {"window": "train_phase", "roles": ["training"]},
        {"window": "rollout_phase", "roles": ["rollout"]},
    ]
    sc["parallelism"]["training"] = {
        "world_size": 2,
        "tp": 1,
        "pp": 1,
        "cp": 1,
        "dp": 2,
        "ep": 2,
        "etp": 1,
        "sp": 1,
        "sp_enabled": False,
    }
    sc["parallelism"]["rollout"] = copy.deepcopy(sc["parallelism"]["training"])
    sc["phase_overhead_defaults"]["rollout"]["transfer_staging_buffers_bytes"] = 50_000_000_000

    # Same node 2+2 disaggregated: training offload (445,307,599,872 B) persists during rollout
    # (+ 2 * 50 GB staging = 545,307,599,872 B > 500 GB)
    rep = evaluate_scenario_budget(sc, model_manifest=model)
    assert rep["nodes"]["node-0"]["peak_host_bytes"] == 545_307_599_872
    assert rep["fit"] == "does_not_fit"

    # Cross-node disaggregated 3-node x 2-GPU scenario: training EP=4 on node-0/1,
    # rollout single EP=2 engine on node-2, 50 GB/rank staging.
    # Each training rank offloads 126,017,035,776 B (master+2*Adam for 21,002,839,296 B BF16).
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    s7_tpl = copy.deepcopy(manifest["scenarios"][7])
    s7_tpl["scenario_id"] = "cross_node_3x2_host_isolation"
    s7_tpl["node_count"] = 3
    s7_tpl["devices_per_node"] = 2
    s7_tpl["host_memory_capacity_bytes"] = 1_000_000_000_000
    s7_tpl["placement"] = {
        "mode": "disaggregated",
        "train_gpu_count": 4,
        "rollout_gpu_count": 2,
        "time_multiplexed": False,
        "explicit_concurrent_colocation": False,
        "rollout_engine_gpus": 2,
        "num_rollout_engines": 1,
        "rollout_engine_stage_gpus": 2,
    }
    s7_tpl["phase_overlap"] = {
        "train_rollout_overlap": False,
        "windows": [
            {"window": "train_phase", "roles": ["training"]},
            {"window": "rollout_phase", "roles": ["rollout"]},
        ],
        "note": "Disaggregated 3x2 cross-node host isolation check",
    }
    s7_tpl["parallelism"] = {
        "training": {
            "world_size": 4,
            "tp": 1,
            "pp": 1,
            "cp": 1,
            "dp": 4,
            "ep": 4,
            "etp": 1,
            "sp": 1,
            "sp_enabled": False,
        },
        "rollout": {
            "world_size": 2,
            "tp": 1,
            "pp": 1,
            "cp": 1,
            "dp": 2,
            "ep": 2,
            "etp": 1,
            "sp": 1,
            "sp_enabled": False,
        },
    }
    s7_tpl["workload"]["grad_dtype"] = "bfloat16"
    s7_tpl["workload"]["concurrent_sequences"] = 4
    s7_tpl["workload"]["offload"]["cpu_master_offload"] = True
    s7_tpl["workload"]["offload"]["cpu_optimizer_offload"] = True
    s7_tpl["network"]["cross_node_ep_expected"] = True
    s7_tpl["network"]["cross_node_tp_cp_expected"] = False
    s7_tpl["network"]["cross_node_pp_expected"] = False
    for role in ("training", "rollout"):
        s7_tpl["phase_overhead_defaults"][role] = {
            k: 0 for k in s7_tpl["phase_overhead_defaults"][role]
        }
    s7_tpl["phase_overhead_defaults"]["rollout"]["transfer_staging_buffers_bytes"] = 50_000_000_000
    m3 = copy.deepcopy(manifest)
    m3["scenarios"] = [s7_tpl]
    # Note: matrix-level check requires EP + TP/CP across multi-node scenarios, so add S[7]
    m3["scenarios"].append(copy.deepcopy(manifest["scenarios"][7]))
    rep3 = evaluate_manifest(m3, repo_root=REPO_ROOT)
    iso = rep3["scenarios"][0]
    assert iso["nodes"]["node-0"]["peak_host_bytes"] == 252_034_071_552
    assert iso["nodes"]["node-1"]["peak_host_bytes"] == 252_034_071_552
    assert iso["nodes"]["node-2"]["peak_host_bytes"] == 100_000_000_000


def test_r4_p0f_exact_hardware_identity_pending_network_and_canonical_80gb():
    for bad_hw in (
        "11x4 NVIDIA H100 80GB HBM3",
        "1x40 NVIDIA H100 80GB HBM3",
        "1x4 NVIDIA H1000 80GB HBM3",
        "1x4 NVIDIA H100 40GB",
    ):
        s = _make_minimal_scenario(node_count=1, devices_per_node=4)
        s["measurement"] = _make_measured_measurement(s)
        s["measurement"]["run_identity"]["hardware_identity"] = bad_hw
        with pytest.raises(ValueError, match="hardware_identity"):
            validate_scenario(s)

    # All 6 network fields set to 'pending' on measured multi-node must be rejected
    s_net = _make_minimal_scenario(node_count=2, devices_per_node=4)
    s_net["network"]["provisioning_status"] = "provisioned"
    s_net["network"]["inter_node_fabric"] = "pending"
    for f in ("nic", "fabric", "transport", "software_version", "driver_version"):
        s_net["network"][f] = "pending"
    s_net["measurement"] = _make_measured_measurement(s_net)
    with pytest.raises(ValueError, match="placeholder"):
        validate_scenario(s_net)

    # Task 3 H100 reference rejects 80 GiB (only canonical 80 GB SI allowed)
    s_gib = _make_minimal_scenario(
        node_count=1,
        devices_per_node=4,
        device_capacity=80,
        device_unit="GiB",
        hw_ref_status="task3_single_h100_reference",
    )
    with pytest.raises(ValueError, match="80000000000"):
        validate_scenario(s_gib)


def test_r4_p0g_task5_bidirectional_scope_and_model_identity_checks(tmp_path):
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    t1_src = _load_task1()
    t3_src = json.loads((REPO_ROOT / TASK3_HARDWARE_MANIFEST_PATH).read_text(encoding="utf-8"))
    t1_dst = tmp_path / TASK1_MODEL_MANIFEST_PATH
    t3_dst = tmp_path / TASK3_HARDWARE_MANIFEST_PATH
    t5_ord = tmp_path / TASK5_ORDINARY_PROFILE_PATH
    t5_mtp = tmp_path / TASK5_MTP_PROFILE_PATH
    for p in (t1_dst, t3_dst, t5_ord, t5_mtp):
        p.parent.mkdir(parents=True, exist_ok=True)
    t1_dst.write_text(json.dumps(t1_src), encoding="utf-8")
    t3_dst.write_text(json.dumps(t3_src), encoding="utf-8")

    ord_base = {
        "profile_id": TASK5_ORDINARY_PROFILE_ID,
        "ordinary_baseline_eligible": True,
        "scope": {
            "acceptance_scope": "rfc642_task5_ordinary_bf16_hopper_baseline",
            "ordinary_decode": True,
            "lora_adapters": False,
            "prefill_decode_disaggregation": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": False,
            "mtp_training": False,
            "speculative_decoding": False,
        },
        "mtp": {"enabled": False, "training": False, "speculative_decoding": False},
        "model": {
            "manifest_id": TASK1_MODEL_MANIFEST_ID,
            "model_id": TASK1_MODEL_ID,
            "revision": TASK1_MODEL_REVISION,
            "dtype": "bfloat16",
        },
    }
    mtp_base = {
        "profile_id": TASK5_MTP_PROFILE_ID,
        "ordinary_baseline_eligible": False,
        "scope": {
            "acceptance_scope": "upstream_mtp_reference_only",
            "ordinary_decode": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": True,
            "mtp_training": True,
            "speculative_decoding": True,
        },
        "mtp": {"enabled": True, "training": True, "speculative_decoding": True},
        "model": {
            "manifest_id": TASK1_MODEL_MANIFEST_ID,
            "model_id": TASK1_MODEL_ID,
            "revision": TASK1_MODEL_REVISION,
            "dtype": "bfloat16",
        },
    }

    # MTP scope.mtp_* all False while top-level True rejected
    m_bad = copy.deepcopy(mtp_base)
    m_bad["scope"].update(
        {"mtp_enabled": False, "mtp_training": False, "speculative_decoding": False}
    )
    t5_ord.write_text(json.dumps(ord_base), encoding="utf-8")
    t5_mtp.write_text(json.dumps(m_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        cross_validate_references(manifest, repo_root=tmp_path)

    # Ordinary profile with scope.dtype="int8" rejected
    t5_mtp.write_text(json.dumps(mtp_base), encoding="utf-8")
    o_bad_dt = copy.deepcopy(ord_base)
    o_bad_dt["scope"]["dtype"] = "int8"
    t5_ord.write_text(json.dumps(o_bad_dt), encoding="utf-8")
    with pytest.raises(ValueError, match="bfloat16"):
        cross_validate_references(manifest, repo_root=tmp_path)

    # Ordinary profile with tampered model.model_id rejected
    o_bad_mid = copy.deepcopy(ord_base)
    o_bad_mid["model"]["model_id"] = "other/model"
    t5_ord.write_text(json.dumps(o_bad_mid), encoding="utf-8")
    with pytest.raises(ValueError, match="model_id"):
        cross_validate_references(manifest, repo_root=tmp_path)


def test_r4_p1_kv_cap_a_log_int64_per_role_and_non_bool_sharding_flag():
    # Expanded KV tp_size=4097 rejected before allocation
    s_kv = _make_minimal_scenario(devices_per_node=2)
    s_kv["kv_replication"] = {
        "total_kv_heads": 2,
        "tp_size": 4097,
        "replication_factor": 4097,
        "shard_source": "attention_tp",
        "per_rank_kv_heads": None,
    }
    with pytest.raises(ValueError, match="MAX_REASONABLE_RANKS"):
        validate_scenario(s_kv)

    # num_gdn_layers=2**62 triggers OverflowError in checked_product A_log delta
    s_alog = _make_minimal_scenario(devices_per_node=1, device_capacity=1000, device_unit="B")
    s_alog["gdn_sharding"]["num_gdn_layers"] = 2**62
    with pytest.raises(OverflowError):
        evaluate_scenario_budget(s_alog)

    # Per-role A_log delta (training TP2=960 vs rollout TP1=1920)
    s_roles = _make_minimal_scenario(devices_per_node=2, device_capacity=1000, device_unit="B")
    s_roles["parallelism"]["training"] = _make_role_parallelism(2, tp=2, ep=2, sp_enabled=True)
    rep = evaluate_scenario_budget(s_roles)
    assert rep["runtime_a_log_fp32_delta_bytes_by_role"] == {"training": 960, "rollout": 1920}
    assert rep["runtime_a_log_fp32_delta_bytes"] == 1920

    # Non-boolean dp_optimizer_sharding_assumed (1 / "true") must be rejected
    model = _load_task1()
    for bad_flag in (1, "true"):
        sc_flag = _filled_declarative_s0()
        sc_flag["workload"]["offload"]["dp_optimizer_sharding_assumed"] = bad_flag
        with pytest.raises(ValueError, match="bool"):
            evaluate_scenario_budget(sc_flag, model_manifest=model)


# ---------------------------------------------------------------------------
# Round 5 surgical regressions: P0-A, P0-D, P0-F, P0-G, P1-1, P1-2
# ---------------------------------------------------------------------------


def test_r5_p0a_training_only_tp32_rejected_and_train_tp2_rollout_tp1_allowed():
    model = _load_task1()
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    s7 = copy.deepcopy(manifest["scenarios"][7])
    s7["node_count"] = 4
    s7["devices_per_node"] = 8
    s7["host_memory_capacity_bytes"] = 1_000_000_000_000
    s7["placement"].update(
        {
            "train_gpu_count": 32,
            "rollout_gpu_count": 32,
            "rollout_engine_gpus": 4,
            "num_rollout_engines": 8,
            "rollout_engine_stage_gpus": 4,
        }
    )
    # Only training uses illegal TP=32 (16 query / 16 GDN key heads); rollout stays legal TP1/EP4
    s7["parallelism"]["training"].update(
        {
            "world_size": 32,
            "tp": 32,
            "cp": 1,
            "dp": 1,
            "pp": 1,
            "ep": 32,
            "sp": 32,
            "sp_enabled": True,
        }
    )
    s7["parallelism"]["rollout"].update(
        {
            "world_size": 32,
            "tp": 1,
            "cp": 1,
            "dp": 32,
            "pp": 1,
            "ep": 4,
            "sp": 1,
            "sp_enabled": False,
        }
    )
    s7["workload"]["grad_dtype"] = "bfloat16"
    s7["workload"]["concurrent_sequences"] = 4
    for role in ("training", "rollout"):
        s7["phase_overhead_defaults"][role] = {k: 0 for k in s7["phase_overhead_defaults"][role]}
    m_bad = copy.deepcopy(manifest)
    m_bad["scenarios"] = [s7]
    with pytest.raises(ValueError, match="training: num_attention_heads"):
        evaluate_manifest(m_bad, repo_root=REPO_ROOT)

    # Legal control: training TP=2 (SP=True) with rollout TP=1
    sc_ok = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc_ok["parallelism"]["training"].update({"tp": 2, "dp": 2, "sp": 2, "sp_enabled": True})
    sc_ok["parallelism"]["rollout"].update({"tp": 1, "dp": 4, "sp": 1, "sp_enabled": False})
    rep_ok = evaluate_scenario_budget(sc_ok, model_manifest=model)
    assert rep_ok["runtime_a_log_fp32_delta_bytes_by_role"] == {"training": 960, "rollout": 1920}
    assert rep_ok["fit"] == "fits"


def test_r5_p0d_split_training_dp_group_across_windows_rejected():
    model = _load_task1()
    sc = _filled_declarative_s0(host_cap=2_000_000_000_000)
    sc["devices_per_node"] = 8
    sc["placement"].update(
        {
            "mode": "colocated_concurrent",
            "train_gpu_count": 8,
            "rollout_gpu_count": 8,
            "time_multiplexed": False,
            "explicit_concurrent_colocation": True,
            "rollout_engine_gpus": 4,
            "num_rollout_engines": 2,
            "rollout_engine_stage_gpus": 4,
        }
    )
    sc["phase_overlap"]["train_rollout_overlap"] = True
    sc["phase_overlap"]["windows"] = [{"window": "active", "roles": ["training", "rollout"]}]
    sc["parallelism"]["training"].update({"world_size": 8, "dp": 8, "ep": 4})
    sc["parallelism"]["rollout"].update({"world_size": 8, "dp": 8, "ep": 4})
    exp = expand_declarative_scenario(sc, model)

    # Put training 0..3 in window A, training 4..7 + all rollout in window B (splits DP=[0..7])
    exp["phase_overlap"]["windows"] = [
        {"window": "A", "roles": ["training"]},
        {"window": "B", "roles": ["training", "rollout"]},
    ]
    for r in exp["ranks"]:
        if r["role"] == "training":
            r["phases"][0]["lifecycle_window"] = "A" if r["global_rank"] < 4 else "B"
        else:
            r["phases"][0]["lifecycle_window"] = "B"
    with pytest.raises(ValueError, match="splits dp group"):
        validate_scenario(exp, model_manifest=model)


@pytest.mark.parametrize("bad_model", ["NVIDIA H100 40GB", "NVIDIA H1000 40GB"])
def test_r5_p0f_task3_reference_rejects_mismatched_gpu_model_even_when_measured_matches(bad_model):
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    s0 = copy.deepcopy(manifest["scenarios"][0])
    s0["device_model"] = bad_model
    model = _load_task1()
    exp = expand_declarative_scenario(s0, model)
    exp["measurement"] = _make_measured_measurement(exp)
    exp["measurement"]["run_identity"]["hardware_identity"] = f"1x4 {bad_model}"
    with pytest.raises(ValueError, match="task3_single_h100_reference"):
        validate_scenario(exp, model_manifest=model)


def test_r5_p0g_task5_mandatory_model_dtype_text_scope_and_mtp_combos(tmp_path):
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    t1_src = _load_task1()
    t3_src = json.loads((REPO_ROOT / TASK3_HARDWARE_MANIFEST_PATH).read_text(encoding="utf-8"))
    t1_dst = tmp_path / TASK1_MODEL_MANIFEST_PATH
    t3_dst = tmp_path / TASK3_HARDWARE_MANIFEST_PATH
    t5_ord = tmp_path / TASK5_ORDINARY_PROFILE_PATH
    t5_mtp = tmp_path / TASK5_MTP_PROFILE_PATH
    for p in (t1_dst, t3_dst, t5_ord, t5_mtp):
        p.parent.mkdir(parents=True, exist_ok=True)
    t1_dst.write_text(json.dumps(t1_src), encoding="utf-8")
    t3_dst.write_text(json.dumps(t3_src), encoding="utf-8")

    model_block = {
        "manifest_id": TASK1_MODEL_MANIFEST_ID,
        "model_id": TASK1_MODEL_ID,
        "revision": TASK1_MODEL_REVISION,
        "dtype": "bfloat16",
    }
    ord_ok = {
        "profile_id": TASK5_ORDINARY_PROFILE_ID,
        "ordinary_baseline_eligible": True,
        "scope": {
            "acceptance_scope": "rfc642_task5_ordinary_bf16_hopper_baseline",
            "ordinary_decode": True,
            "lora_adapters": False,
            "prefill_decode_disaggregation": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": False,
            "mtp_training": False,
            "speculative_decoding": False,
        },
        "mtp": {"enabled": False, "training": False, "speculative_decoding": False},
        "model": model_block,
    }
    mtp_ok = {
        "profile_id": TASK5_MTP_PROFILE_ID,
        "ordinary_baseline_eligible": False,
        "scope": {
            "acceptance_scope": "upstream_mtp_reference_only",
            "ordinary_decode": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": True,
            "mtp_training": True,
            "speculative_decoding": True,
        },
        "mtp": {"enabled": True, "training": True, "speculative_decoding": True},
        "model": model_block,
    }

    def _run(ord_data: dict[str, Any], mtp_data: dict[str, Any], pattern: str) -> None:
        t5_ord.write_text(json.dumps(ord_data), encoding="utf-8")
        t5_mtp.write_text(json.dumps(mtp_data), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            cross_validate_references(manifest, repo_root=tmp_path)

    # 1. Missing model block
    o_no_model = copy.deepcopy(ord_ok)
    del o_no_model["model"]
    _run(o_no_model, mtp_ok, "model")
    m_no_model = copy.deepcopy(mtp_ok)
    del m_no_model["model"]
    _run(ord_ok, m_no_model, "model")

    # 2. Missing scope.dtype
    o_no_dt = copy.deepcopy(ord_ok)
    del o_no_dt["scope"]["dtype"]
    _run(o_no_dt, mtp_ok, "dtype")

    # 3. acceptance_scope = 'not_ordinary'
    o_not_ord = copy.deepcopy(ord_ok)
    o_not_ord["scope"]["acceptance_scope"] = "not_ordinary"
    _run(o_not_ord, mtp_ok, "acceptance_scope")

    # 4. text_only=False / vision_inputs=True / fp8_quantization=True / missing text_only
    for k, bad_v in (
        ("text_only", False),
        ("vision_inputs", True),
        ("fp8_quantization", True),
    ):
        o_bad_scope = copy.deepcopy(ord_ok)
        o_bad_scope["scope"][k] = bad_v
        _run(o_bad_scope, mtp_ok, k)
    o_miss_text = copy.deepcopy(ord_ok)
    del o_miss_text["scope"]["text_only"]
    _run(o_miss_text, mtp_ok, "text_only")

    # 5. MTP scope.dtype='int8' and MTP training=False (both scope & top-level)
    m_int8 = copy.deepcopy(mtp_ok)
    m_int8["scope"]["dtype"] = "int8"
    _run(ord_ok, m_int8, "dtype")
    m_no_tr = copy.deepcopy(mtp_ok)
    m_no_tr["scope"]["mtp_training"] = False
    m_no_tr["mtp"]["training"] = False
    _run(ord_ok, m_no_tr, "enabled/training/speculative_decoding")


def test_r5_p1_1_multi_engine_pp2_compact_equiv_offset_and_required_engine_fields():
    model = _load_task1()
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    s8 = copy.deepcopy(manifest["scenarios"][8])
    s8["placement"].update(
        {
            "rollout_engine_gpus": 8,
            "num_rollout_engines": 2,
            "rollout_engine_stage_gpus": 4,
        }
    )
    s8["parallelism"]["rollout"].update(
        {"world_size": 16, "tp": 1, "pp": 2, "cp": 1, "dp": 8, "ep": 4, "etp": 1}
    )
    exp_compact = expand_declarative_scenario(s8, model)
    pg_r = exp_compact["parallelism"]["rollout"]["process_groups"]
    assert pg_r["pp"] == [
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
        [8, 12],
        [9, 13],
        [10, 14],
        [11, 15],
    ]
    assert pg_r["dp"] == [
        [0, 1, 2, 3, 8, 9, 10, 11],
        [4, 5, 6, 7, 12, 13, 14, 15],
    ]
    validated = validate_scenario(exp_compact, model_manifest=model)
    assert validated["scenario_id"] == s8["scenario_id"]
    rep_compact = evaluate_scenario_budget(s8, model_manifest=model)
    rep_explicit = evaluate_scenario_budget(exp_compact, model_manifest=model)
    assert rep_compact["nodes"] == rep_explicit["nodes"]

    # Non-zero global_rank_offset=1 on S[7] rollout ranks/groups keeps [1,2,3,4] inside engine 0
    s7 = copy.deepcopy(manifest["scenarios"][7])
    s7_exp = expand_declarative_scenario(s7, model)
    s7_exp["parallelism"]["rollout"]["global_rank_offset"] = 1
    for r in s7_exp["ranks"]:
        if r["role"] == "rollout":
            r["global_rank"] += 1
    r_pg = s7_exp["parallelism"]["rollout"]["process_groups"]
    for dim, groups in r_pg.items():
        r_pg[dim] = [[x + 1 for x in g] for g in groups]
    validate_scenario(s7_exp, model_manifest=model)

    # Missing num_rollout_engines or rollout_engine_stage_gpus must be rejected
    for req_key in ("num_rollout_engines", "rollout_engine_stage_gpus"):
        s_miss = _make_minimal_scenario(node_count=2, devices_per_node=4)
        del s_miss["placement"][req_key]
        with pytest.raises(ValueError, match=req_key):
            validate_scenario(s_miss)


def test_r5_p1_2_runtime_adjusted_fit_boundary_for_a_log_fp32_delta():
    model = _load_task1()
    sc = _filled_declarative_s0(host_cap=1_000_000_000_000)
    # Unified BF16 total: 21,002,839,296 (weights) + 21,002,839,296 (grads) + 33,994,321,408 (act)
    # = 76,000,000,000 B; + 4,000,000,000 B headroom = 80,000,000,000 B exactly
    sc["phase_overhead_defaults"]["training"]["activations_bytes"] = 33_994_321_408
    rep = evaluate_scenario_budget(sc, model_manifest=model)
    assert rep["fit"] == "fits"
    assert rep["runtime_a_log_fp32_delta_bytes_by_role"] == {"training": 1920, "rollout": 1920}
    assert rep["runtime_adjusted_device_peak_bytes"] == 76_000_001_920
    assert rep["runtime_adjusted_fit"] == "does_not_fit"


# ---------------------------------------------------------------------------
# Round 6 surgical regressions: P0 (PP4 A_log / fp32 / zero-wt), P1-1, P1-2, P2
# ---------------------------------------------------------------------------


def test_r6_p0_pp4_non_uniform_gdn_a_log_delta_and_precision_zero_weight_guards():
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    model = _load_task1()

    for act_bytes, expected_peak, expected_rt_fit in (
        (40_309_362_176, 76_000_000_000, "fits"),
        (40_309_362_177, 76_000_000_001, "does_not_fit"),
        (40_309_362_240, 76_000_000_064, "does_not_fit"),
    ):
        sc = _filled_declarative_s0(host_cap=1_000_000_000_000)
        sc["parallelism"]["training"].update({"pp": 4, "dp": 1, "ep": 1})
        sc["phase_overhead_defaults"]["training"]["activations_bytes"] = act_bytes
        m_copy = copy.deepcopy(manifest)
        m_copy["scenarios"][0] = sc
        rep = evaluate_manifest(m_copy, repo_root=REPO_ROOT)["scenarios"][0]
        assert rep["runtime_a_log_fp32_delta_bytes_by_role"] == {
            "training": 512,
            "rollout": 1920,
        }
        assert rep["runtime_adjusted_device_peak_bytes"] == expected_peak
        assert rep["runtime_adjusted_fit"] == expected_rt_fit

    # Non-uniform PP4 without model_manifest must fail closed rather than floor-dividing 30 // 4
    sc_no_model = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc_no_model["parallelism"]["training"].update({"pp": 4, "dp": 1, "ep": 1})
    exp_pp4 = expand_declarative_scenario(sc_no_model, model)
    with pytest.raises(ValueError, match="not divisible by pp"):
        evaluate_scenario_budget(exp_pp4)

    # precision=float32 (ordinary_baseline_eligible=False) yields zero A_log FP32 delta
    sc_fp32 = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc_fp32["ordinary_baseline_eligible"] = False
    sc_fp32["workload"]["precision"] = "float32"
    sc_fp32["phase_overhead_defaults"]["training"]["activations_bytes"] = 12_991_482_112
    rep_fp32 = evaluate_scenario_budget(sc_fp32, model_manifest=model)
    assert rep_fp32["runtime_a_log_fp32_delta_bytes_by_role"] == {"training": 0, "rollout": 0}
    assert rep_fp32["runtime_a_log_fp32_delta_bytes"] == 0
    assert rep_fp32["runtime_adjusted_device_peak_bytes"] == (
        rep_fp32["min_required_device_bytes_lower_bound"] - rep_fp32["headroom_device_bytes"]
    )

    # Zero-weight model-free structural fixture yields zero A_log FP32 delta
    s_zero = _make_minimal_scenario(
        devices_per_node=1,
        device_capacity=1000,
        device_unit="B",
        phases_train=[_make_phase("train_fwd_bwd", role="training", train_weights_bytes=0)],
        phases_rollout=[_make_phase("rollout_decode", role="rollout", rollout_weights_bytes=0)],
    )
    rep_zero = evaluate_scenario_budget(s_zero)
    assert rep_zero["runtime_a_log_fp32_delta_bytes_by_role"] == {"training": 0, "rollout": 0}
    assert rep_zero["runtime_a_log_fp32_delta_bytes"] == 0


def test_r6_p1_1_compact_nonzero_global_rank_offset_equiv_expanded():
    model = _load_task1()
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    for offset in (1, 3):
        s7_base = copy.deepcopy(manifest["scenarios"][7])
        s7_offset = copy.deepcopy(manifest["scenarios"][7])
        s7_offset["parallelism"]["rollout"]["global_rank_offset"] = offset

        rep_compact = evaluate_scenario_budget(s7_offset, model_manifest=model)
        exp_compact = expand_declarative_scenario(s7_offset, model)
        assert exp_compact["parallelism"]["rollout"]["process_groups"]["ep"] == [
            [offset + 0, offset + 1, offset + 2, offset + 3],
            [offset + 4, offset + 5, offset + 6, offset + 7],
        ]
        assert [r["global_rank"] for r in exp_compact["ranks"] if r["role"] == "rollout"] == list(
            range(offset, offset + 8)
        )

        exp_manual = expand_declarative_scenario(s7_base, model)
        exp_manual["parallelism"]["rollout"]["global_rank_offset"] = offset
        for r in exp_manual["ranks"]:
            if r["role"] == "rollout":
                r["global_rank"] += offset
        for dim, groups in exp_manual["parallelism"]["rollout"]["process_groups"].items():
            exp_manual["parallelism"]["rollout"]["process_groups"][dim] = [
                [x + offset for x in g] for g in groups
            ]
        rep_manual = evaluate_scenario_budget(exp_manual, model_manifest=model)
        assert rep_compact == rep_manual


def test_r6_p1_2_host_unknown_preserves_runtime_adjusted_device_peak_bytes():
    model = _load_task1()

    # 1. host_memory_capacity_bytes=None keeps device peak visible while fit is unknown
    sc_hcap = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc_hcap["host_memory_capacity_bytes"] = None
    sc_hcap["phase_overhead_defaults"]["training"]["activations_bytes"] = 33_994_321_408
    r_hcap = evaluate_scenario_budget(sc_hcap, model_manifest=model)
    assert r_hcap["runtime_adjusted_device_peak_bytes"] == 76_000_001_920
    assert r_hcap["runtime_adjusted_fit"] == "unknown"

    # 2. training host process_overhead_bytes=None keeps device peak visible while fit is unknown
    sc_hp = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc_hp["phase_overhead_defaults"]["training"]["activations_bytes"] = 33_994_321_408
    sc_hp["phase_overhead_defaults"]["training"]["process_overhead_bytes"] = None
    r_hp = evaluate_scenario_budget(sc_hp, model_manifest=model)
    assert r_hp["runtime_adjusted_device_peak_bytes"] == 76_000_001_920
    assert r_hp["runtime_adjusted_fit"] == "unknown"

    # 3. training device allocator_overhead_bytes=None hides device peak and marks fit unknown
    sc_da = _filled_declarative_s0(host_cap=1_000_000_000_000)
    sc_da["phase_overhead_defaults"]["training"]["activations_bytes"] = 33_994_321_408
    sc_da["phase_overhead_defaults"]["training"]["allocator_overhead_bytes"] = None
    r_da = evaluate_scenario_budget(sc_da, model_manifest=model)
    assert r_da["runtime_adjusted_device_peak_bytes"] is None
    assert r_da["runtime_adjusted_fit"] == "unknown"


@pytest.mark.parametrize("scope_key", ["lora_adapters", "prefill_decode_disaggregation"])
def test_r6_p2_task5_ordinary_forbids_lora_and_prefill_decode_disaggregation(tmp_path, scope_key):
    manifest = load_capacity_manifest(CAPACITY_MANIFEST_PATH)
    t1_src = _load_task1()
    t3_src = json.loads((REPO_ROOT / TASK3_HARDWARE_MANIFEST_PATH).read_text(encoding="utf-8"))
    t1_dst = tmp_path / TASK1_MODEL_MANIFEST_PATH
    t3_dst = tmp_path / TASK3_HARDWARE_MANIFEST_PATH
    t5_ord = tmp_path / TASK5_ORDINARY_PROFILE_PATH
    t5_mtp = tmp_path / TASK5_MTP_PROFILE_PATH
    for p in (t1_dst, t3_dst, t5_ord, t5_mtp):
        p.parent.mkdir(parents=True, exist_ok=True)
    t1_dst.write_text(json.dumps(t1_src), encoding="utf-8")
    t3_dst.write_text(json.dumps(t3_src), encoding="utf-8")

    model_block = {
        "manifest_id": TASK1_MODEL_MANIFEST_ID,
        "model_id": TASK1_MODEL_ID,
        "revision": TASK1_MODEL_REVISION,
        "dtype": "bfloat16",
    }
    ord_bad = {
        "profile_id": TASK5_ORDINARY_PROFILE_ID,
        "ordinary_baseline_eligible": True,
        "scope": {
            "acceptance_scope": "rfc642_task5_ordinary_bf16_hopper_baseline",
            "ordinary_decode": True,
            "lora_adapters": False,
            "prefill_decode_disaggregation": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": False,
            "mtp_training": False,
            "speculative_decoding": False,
        },
        "mtp": {"enabled": False, "training": False, "speculative_decoding": False},
        "model": model_block,
    }
    ord_bad["scope"][scope_key] = True
    mtp_ok = {
        "profile_id": TASK5_MTP_PROFILE_ID,
        "ordinary_baseline_eligible": False,
        "scope": {
            "acceptance_scope": "upstream_mtp_reference_only",
            "ordinary_decode": False,
            "dtype": "bfloat16",
            "text_only": True,
            "vision_inputs": False,
            "fp8_quantization": False,
            "mtp_enabled": True,
            "mtp_training": True,
            "speculative_decoding": True,
        },
        "mtp": {"enabled": True, "training": True, "speculative_decoding": True},
        "model": model_block,
    }
    t5_ord.write_text(json.dumps(ord_bad), encoding="utf-8")
    t5_mtp.write_text(json.dumps(mtp_ok), encoding="utf-8")
    with pytest.raises(ValueError, match=scope_key):
        cross_validate_references(manifest, repo_root=tmp_path)
