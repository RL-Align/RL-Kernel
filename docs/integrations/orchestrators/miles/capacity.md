# Miles Qwen3.6-35B-A3B Capacity and Topology Plan (RFC #642 Task 7)

This document describes the pure-CPU capacity budget and topology validation contract for
`Qwen/Qwen3.6-35B-A3B` text-only BF16 RL on Miles (Megatron training + SGLang rollout), defined
under [RFC #642](https://github.com/RL-Align/RL-Kernel/issues/642) Task 7 and Section 9.

## Deliverables

- `configs/integrations/orchestrators/miles/qwen3_6_capacity_topologies.json`: compact declarative
  manifest of 9 Hopper scenarios (`4xH100`, `8xH200`, `8xH100`, `2x4xH100`, `2x8xH100`), expanded
  deterministically from Task 1 shapes at validation time (no duplicated per-rank byte dumps).
- `rl_engine/integrations/orchestrators/miles/capacity.py`: pure-CPU expander, exact integer-byte
  validator, orthogonal process-group checker, lifecycle peak aggregator, and strict
  `pending`/`measured` measurement contract checker.
- `tests/integrations/orchestrators/miles/test_capacity.py`: CPU-safe unit and regression suite.

## Quick CPU Usage

Run from the repository root with no GPU required:

```python
from pathlib import Path
from rl_engine.integrations.orchestrators.miles.capacity import (
    evaluate_manifest,
    load_capacity_manifest,
)

manifest = load_capacity_manifest(
    "configs/integrations/orchestrators/miles/qwen3_6_capacity_topologies.json"
)
report = evaluate_manifest(manifest, repo_root=Path("."))
for sc in report["scenarios"]:
    print(
        sc["scenario_id"],
        "fit=", sc["fit"],
        "exceeds_known=", sc["known_subtotal_exceeds_capacity"],
        "min_host_bytes=", sc["min_required_host_bytes_lower_bound"],
        "measurement=", sc["measurement_status"],
    )
```

## Single Source of Truth and Exact Sizing

Derived directly from `rl_engine.validation.fixtures.qwen3_6_layout.checkpoint_shapes` with
`vision=None`:

- Text-only ordinary BF16 backbone (`mtp_layers=0`): `34,660,610,688` params
  (`69,321,221,376` B = `69.321 GB` decimal SI = `64.560 GiB` binary IEC).
  - Routed experts (256/layer): `32,212,254,720` params (`64,424,509,440` BF16 B).
  - Non-expert text weights: `2,448,355,968` params (`4,896,711,936` BF16 B).
- MTP extra layer (excluded from ordinary BF16 decode): `844,640,768` params
  (`1,689,281,536` BF16 B).
- Full HF checkpoint snapshot (`tensor_total_size_bytes`, includes vision tower + MTP):
  `71,903,645,408` B.
- Active parameters per token (8 of 256 experts + non-expert): `~3.45B`, never conflated with
  stored weight, gradient, or optimizer memory.
- **Exact Megatron TP replication and PP stage placement**:
  - Router gate (`mlp.gate.weight` `[256, 2048]`), layer norms, `shared_expert_gate`, `q_norm`,
    `k_norm`, and `linear_attn.norm` are **replicated** on every TP rank (never divided by `TP`).
  - For `PP=2`: `embed_tokens` sits on stage 0 (`6,474,885,760` B at `TP1/EP8`); `lm_head` and
    `final_layernorm` (`norm.weight`, 2,048 elems) sit on stage 1 (`6,474,889,856` B).
  - MoE training with `TP > 1` requires `sp_enabled=True` (`sp` groups == `tp` groups),
    matching Megatron `moe_layer.py:706-710`.
- **Caches**:
  - Full-attention KV (`10` layers, `2` KV heads, `head_dim=256`, K+V, BF16): `20,480 B/token`
    (never inferred from EP).
  - GDN recurrent state (`30` layers, `32` value heads, `128x128`, FP32): `62,914,560 B/seq`
    (`60 MiB/seq`).
  - GDN causal conv1d ring buffer (`30` layers, `qkv=8192`, `conv_state_width=3`, BF16):
    `1,474,560 B/seq`.

## Upstream Reference Status and Boundaries

- **Task 1** (`configs/models/qwen3_6_35b_a3b.json`, `qwen3_6_35b_a3b_text_v1`): merged,
  cross-checked against `model_sizing_summary` and every derivable per-rank byte term.
- **Task 3** (`configs/hardware/qwen3_6_miles_h100.json`, `qwen3_6_miles_h100`): single-card H100
  reference environment. H200 scenarios declare `hardware_reference_status = "independent_planning_target"`.
- **Task 5** (pending PR `#1269`): `miles_qwen3_6_hopper_bf16_ordinary` and
  `miles_qwen3_6_hopper_mtp_upstream`. When absent on disk, `cross_validate_references` emits
  `missing_unmerged_reference`; when present, it validates strict boolean flags and identity fields.
- **Limitations**: this package performs pure-CPU structural planning and consistency checks.
  Without `model_manifest`, `evaluate_scenario_budget` checks structure and aggregation only;
  formal validation requires passing the Task 1 manifest (as `evaluate_manifest` does). It does
  not prove external log authenticity, does not replace live CUDA allocator / activation
  measurement, and does not claim multi-node communication has occurred. Runtime `A_log` FP32
  storage adds `+1,920 B`/rank (TP1/PP1) or `+960 B`/rank (TP2 or PP2) relative to the uniform
  BF16 sizing table; `fit` applies to the uniform-BF16 logical table, while
  `runtime_adjusted_device_peak_bytes` and `runtime_adjusted_fit` include this weight delta only
  (never duplicated onto gradients or optimizer). 4xH100 scenarios declare `grad_dtype=bfloat16`
  (upstream FP32 gradient buffers would add one full weight shard per rank).
  All rollout placements explicitly require `rollout_engine_gpus`, `num_rollout_engines`, and
  `rollout_engine_stage_gpus`.

## Accounting Rules and Measurement Contract

- All arithmetic uses exact Python `int` bytes bounded by `INT64_MAX` across inputs, products,
  sums, headroom additions, and measured host peaks. Pre-allocation caps reject oversized rank or
  topology declarations before building lists.
- Under the declared residency and unsharded-DP assumptions, the evaluator reports
  `min_required_device_bytes_lower_bound` and `min_required_host_bytes_lower_bound` (these lower
  bounds apply to the declared layout and are not universal minimums across alternate sharding or
  offload strategies). DP optimizer sharding is rejected explicitly until modeled.
- Training CPU offload is owned solely by training ranks and persists across colocated windows
  (counted once in concurrent windows and retained during time-multiplexed rollout windows).
  `node_shared_host` cannot merge distinct EP shards or per-rank `process_overhead_bytes`.
- Duplicate JSON keys, bool `schema_version`, unknown overhead/device/host/phase/measurement keys,
  phantom/empty windows, disconnected Cartesian grids, EP groups crossing PP stages, MoE training
  with `TP > 1` without SP, and cross-node flags contradicting actual process groups are rejected.
- `measurement.status` is strictly `"pending"` or `"measured"`, decoupled from `fit`. Measured
  multi-node records require explicit `provisioning_status = "provisioned"` and non-placeholder
  network fields. All 9 scenarios in the manifest currently carry `measurement.status = "pending"`.
