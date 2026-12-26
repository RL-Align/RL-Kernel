# QW4-40 Qwen4 ablation taxonomy overlay

[RFC #923](https://github.com/RL-Align/RL-Kernel/issues/923) row `QW4-40`
(`qwen4_ablation_overlay`) extends the existing
[PR #230](https://github.com/RL-Align/RL-Kernel/pull/230) diagnostic matrix
with Qwen4-specific ablation probes. The CUDA track is claimed here; the ROCm
counterpart remains open.

`rl_engine/validation/ablation/qwen4_overlay.py` provides an additive manifest
and a bitwise boundary comparator. It describes diagnostic cases; it does not
run kernels, choose runtime backends, or replace the existing taxonomy.

## Files touched

| File | Role |
| --- | --- |
| `rl_engine/validation/ablation/qwen4_overlay.py` | Overlay manifest, probe metadata resolver, and boundary comparator |
| `tests/validation/ablation/test_qwen4_overlay.py` | CPU contract tests and three CUDA-only tests |
| `docs/architecture/qwen4-ablation-overlay.md` | This design and usage document |
| `.github/workflows/ci.yml` | Adds the CPU overlay test module to an existing CPU-safe step |

No existing contract, runtime, model, backend, or ablation module is modified.
The CI workflow currently triggers on `main`/`test` only; the added CPU test line
is registered there, and qualification-branch CI on `test-qwen4-35b-a3b` remains
pending branch-policy enablement.

## Goals

- Keep the PR #230 Attention matrix rows `A0`-`A7`, controls `C0`-`C2`, their
  categories, and their expectations unchanged.
- Attach named, one-factor Qwen4 probes for `QW4-41` through `QW4-47` to the
  existing rows or to explicit overlay-scoped entries when no fixed row semantic
  fits.
- Compare caller-aligned finite tensor captures in execution order with a single
  bitwise comparator that requires each probe's declared boundary names, counts
  changed elements (including signed zero), rejects comparability gates before scoring,
  and returns `control_passed` for invariant controls only when nonempty
  required evidence is compared. `control_passed` asserts bitwise equality of
  the supplied captures; it does not prove the intervention was exercised or
  the fixture nondegenerate (non-uniform weights, multiple packed rows, tie or
  partial-block presence, clamp reach); the owning row harness owns fixture
  witnesses.
- Reuse `attention_debug_matrix()` and `attention_debug_matrix_row()` from
  `rl_engine/contracts/diagnostics/attention_matrix.py` as the live source of
  truth for base rows and expectations, and align Qwen4 terminology with the
  QW4-05 precision profile contract and Qwen4 operator/contract docs.

## Non-goals

- Implementing ablation arithmetic, fixtures, kernels, or benchmarks owned by
  `QW4-41` through `QW4-47`. Those rows own their fixtures and measurements.
- Replacing QW4-05 profile eligibility. `PrecisionPair.check_gate(strict=...,
  release=...)` remains authoritative; this overlay is diagnostic-only and does
  not certify a strict or release profile. FP8 KV (`k3_kl ≈ 0.3` known drift in
  RFC #923) and rollout correction terms are comparison-only.
- Adding runtime settings, planner cases, environment variables, or new base
  row identifiers to `attention_debug_matrix()`, `module_debug_matrix()`,
  `IntegrationPlan`, or `operator_ablation_cases()`.
- Enforcing tensor shapes, dtypes beyond the comparator's generic allowlist, or
  replay fields per probe. The caller owns fixed replay identity, boundary
  naming, alignment (active-token slicing, `-1` sentinel padding for QSA
  selections, logical sample/slot alignment), and capture domain, and supplies
  both arms in one common dense dtype/shape/device per boundary. Precision/cast
  captures use the wider lossless dtype (for example BF16/FP16 widened to FP32)
  or raw `uint8` bytes; the comparator never casts, pads, or reorders.
- Replacing the standalone `QW4-43` harness in
  `rl_engine/validation/ablation/qwen4_gdn.py`; it keeps its own local checks.
- Owning QW4-42's block-selection drift signature; that harness owns its
  `{first_order_row, first_set_row, removed_block, added_block}`-style output.
- Running a full model/engine/checkpoint selected-token logprob parity comparison;
  caller-supplied raw correction captures remain diagnostic scope when QW4-47
  promotes its pending probes.
- Claiming ROCm execution or adding a GPU CI job. Active probes accept CPU
  contract captures when their `capture_platforms` include `cpu` (all active
  probes except `hc_fused_unfused_combine_norm`, whose fused provider requires a
  GPU and is CUDA-scoped here) and NVIDIA CUDA captures, and reject ROCm-device
  captures; the whole ROCm track for `QW4-41` through `QW4-47` stays open. The
  two `QW4-46` ROCm-only cells and CUDA probes whose owning row contract is not
  merged are listed as pending metadata.

## Relationship to the existing A0-A7 / C0-C2 taxonomy

`qwen4_ablation_overlay()` returns a fresh copy of `attention_debug_matrix()`
with one additive top-level `qwen4` key. Base consumers can keep calling
`attention_debug_matrix()` directly; overlay consumers accept the base manifest
and this versioned extension.

The overlay reads `attention_debug_matrix()` and `attention_debug_matrix_row()`
live on every call. It validates that the base manifest has the required PR #230
top-level fields (`schema_version`, `method`, `baseline_row`, `cartesian_product`,
`replay_identity`, `row_baseline`, `metrics`, `topology_gate`, `rows`), that
`schema_version` is the accepted literal `rlkernel.attention.debug_matrix.v1`,
that `replay_identity`/`row_baseline` are nonempty strings and
`metrics`/`topology_gate` are nonempty lists of strings, that no pre-existing
`qwen4` key exists, that rows are the exact ordered `A0`-`A7`, `C0`-`C2`, that
`cartesian_product is False`, `baseline_row == "A0"`, and
`method == "fixed_replay_one_at_a_time"`, and that each row equals
`attention_debug_matrix_row(row_id).to_dict()`. The validated base schema version
is recorded in the `qwen4.base_schema_version` envelope field. Metadata changes
within that fixed PR #230 row set propagate live; row-set changes, new base row
IDs, or a new base schema version fail closed until the overlay is versioned.
The same fail-closed base-manifest validation runs in every public overlay entry
point (`qwen4_ablation_overlay()`, `qwen4_probe_metadata()`,
`qwen4_probe_classification()`, and `compare_qwen4_boundaries()`), so an
incompatible base schema or row set is rejected consistently across APIs. Base
validation precedes probe-name resolution as well as comparability-gate,
pending-probe, and tensor handling, so an incompatible base schema fails closed
first even for unknown, pending, or gate probe names.
Attached probe expectations are derived from `attention_debug_matrix_row(row).expected`
at metadata resolution, never duplicated in the static table.

| Row | Base meaning | Inherited expectation |
| --- | --- | --- |
| `A0` | Strict replay baseline | `baseline` (no subprobe attaches) |
| `A1` | Position / RoPE | `diagnostic` |
| `A2` | Q/K preprocessing | `diagnostic` |
| `A3` | Mask / sequence boundary | `diagnostic` |
| `A4` | Topology / head ownership | `rejected` comparability gate |
| `A5` | KV-cache identity / layout | `diagnostic` |
| `A6` | Numerical policy | `diagnostic` |
| `A7` | Distributed schedule | `diagnostic` |
| `C0` | `tp_partition_control` | `exact_zero` |
| `C1` | `batch_composition_control` | `exact_zero` |
| `C2` | `prefill_decode_tail_control` | `exact_zero` |

Subprobe `row` is an attachment/taxonomy key. When a Qwen4 factor matches a
fixed base row or control, the probe inherits that row's expectation; `A4`
probes remain comparability gates and `C0`-`C2` probes remain invariant controls.
When no fixed base row semantic fits, `row` is `null` and `expected` is explicit:
`exact_zero` for an overlay-scoped invariant control, `diagnostic` for an
overlay-scoped diagnostic. Reports group by `task`/`name`/`expected`; base
`row` attachment does not claim the Qwen4 subject is literally the base label.
`A0`, `A1`, `A2`, `A4`, `A5`, `A7`, and `C0` have no active overlay subprobe in
this PR and remain unchanged in the base manifest. `ple_placement_owner_mismatch` is
an overlay-scoped comparability gate (`row: null`, `expected: "rejected"`) so
PLE table-shard ownership is not mislabeled as attention head ownership; the
placement-preservation probe is pending the QW4-11 PLE lookup/conv contract.
These omissions are intentional because the seven Qwen4 ablation rows do not
define RoPE, Q/K-preprocessing, distributed-schedule, or TP-partition factors;
the overlay only attaches probes with matching semantics. Active entries cover
QW4-41..QW4-44 plus the QW4-45 comparability gate; QW4-45 ablation, QW4-46, and
QW4-47 cells are pending metadata until their owning contracts merge.

## Canonical manifest schema

Top-level base fields are the PR #230 manifest fields, unchanged. The additive
`qwen4` envelope has exactly these fields:

```text
qwen4:
  schema_version: "rlkernel.qwen4.ablation.v1"
  work_item: "QW4-40"
  scope: "diagnostic-only"
  platforms: ["cuda"]
  platform_status: {"cuda": "pending_hardware_validation", "rocm": "open"}
  open_rocm_scope: "All ROCm cells for QW4-41..QW4-47 are open; pending_subprobes
    lists the two ROCm-only QW4-46 cells and CUDA pending_contract probes."
  base_schema_version: "rlkernel.attention.debug_matrix.v1"
  subprobes: [<probe metadata>, ...]
  pending_subprobes: [<pending metadata>, ...]
```

`platform_status` values are a closed set: `pending_hardware_validation`,
`validated`, `open`; the module validates them at import. This PR emits
`pending_hardware_validation` for `cuda` and `open` for `rocm`; local execution
is CPU-only, so no `validated` claim is made. `platforms` is the claimed
accelerator target; the comparator additionally accepts CPU contract captures
and reports `platform: "cpu"` in results.

Active probe metadata has exactly these fields:

```text
task_id             "QW4-41" .. "QW4-47"
task                RFC #923 work-item name, e.g. "ablation_kv_fp4"
row                 base row/control ID A0-A7 or C0-C2, or null for overlay entry
name                unique snake_case probe identifier
expected            live inherited base expectation, or explicit diagnostic/exact_zero/rejected
required_boundaries nonempty boundary names required for this probe
capture_platforms   ["cuda"] for hc_fused_unfused_combine_norm, else ["cpu", "cuda"]
description         one-factor baseline-vs-candidate description
```

`required_boundaries` is empty only for a comparability gate probe
(`expected: "rejected"`, including the overlay-scoped PLE placement gate), which
is rejected before any tensor is inspected. Extra caller boundaries are allowed in addition
to required ones. `capture_platforms` is `["cuda"]` for `hc_fused_unfused_combine_norm` (the
fused HC provider requires a GPU and this PR claims the CUDA track), and
`["cpu", "cuda"]` for all other active probes. Pending metadata has exactly `task_id`, `task`, `name`,
`required_boundaries`, `platform`, `status`, and `reason`; pending probes are
never accepted by the comparator; pending entries are intentionally unclassified
(`row`/`expected` are assigned only when a pending probe is promoted to an active
subprobe, so pending entries do not enter taxonomy reports). Pending status pairs are `rocm`/`open` for
ROCm-only RFC cells and `cuda`/`pending_contract` for CUDA-track probes awaiting
the owning row contract. Active QW4-44 probes use the merged QW4-12 combine/norm
contract; the active QW4-45 gate is overlay-scoped (`row: null`, `rejected`)
using only the merged QW4-10 table-shard semantics. Pending `pending_contract` entries cover QW4-22 indexer score, QW4-25 paged
NVFP4 cache, QW4-14/QW4-17 recurrent schedule spans, QW4-44 low-rank/PDL
probes, QW4-45 PLE lookup/conv, QW4-46 router/R3, and QW4-47
rollout-correction probes until their owning contracts merge.

`qwen4_probe_metadata(name)` strips surrounding whitespace, rejects
whitespace-only or non-string names, resolves an active probe to a fresh metadata
record with `expected` derived live from `attention_debug_matrix_row(row)`, and
raises `Qwen4PendingProbeError(AttentionContractError)` for a pending probe or
`AttentionContractError` for an unknown/invalid name. The base
`attention_debug_probe_metadata()` remains unchanged; overlay names are a
separate namespace checked at import time to be unique and disjoint from base
subprobe/control names. `qwen4_probe_classification(name)` resolves an active probe through the
live base row and returns `name`, `task_id`, `category`, `root_cause_axis`,
`root_cause_label`, and `expected` for report aggregation; overlay-scoped
entries return categories `overlay_diagnostic`, `overlay_invariant_control`, or
`overlay_comparability_gate`.

## Probe table

Each probe names one intervention or invariant; descriptions state baseline and
candidate. `expected` is inherited live from `row` when `row` is non-null;
`row: null` entries carry explicit expectations.

| Task | Probe | Row | Expected | Required boundaries | Capture platforms | Description (baseline vs candidate) |
| --- | --- | --- | --- | --- | --- | --- |
| `QW4-41` `ablation_kv_fp4` | `kv_fp4_disabled` | `A6` | `diagnostic` | `kv_logical_k`, `kv_logical_v` | `cpu`, `cuda` | Baseline NVFP4 K/V vs candidate BF16 K/V |
| `QW4-41` `ablation_kv_fp4` | `kv_fp4_k_only` | `A6` | `diagnostic` | `kv_logical_k`, `kv_logical_v` | `cpu`, `cuda` | Baseline NVFP4 K/V vs candidate NVFP4 K + BF16 V |
| `QW4-41` `ablation_kv_fp4` | `kv_fp4_v_only` | `A6` | `diagnostic` | `kv_logical_k`, `kv_logical_v` | `cpu`, `cuda` | Baseline NVFP4 K/V vs candidate BF16 K + NVFP4 V |
| `QW4-41` `ablation_kv_fp4` | `kv_fp8_kv` | `A6` | `diagnostic` | `kv_logical_k`, `kv_logical_v` | `cpu`, `cuda` | Baseline NVFP4 K/V vs candidate E4M3 FP8 K/V (comparison-only) |
| `QW4-41` `ablation_kv_fp4` | `kv_scale_clamp_min_changed` | `A6` | `diagnostic` | `kv_scales_k`, `kv_scales_v` | `cpu`, `cuda` | Baseline E4M3 scale clamp minimum 2^-9 vs candidate minimum 2^-8; maximum 448 unchanged |
| `QW4-41` `ablation_kv_fp4` | `kv_scale_clamp_max_changed` | `A6` | `diagnostic` | `kv_scales_k`, `kv_scales_v` | `cpu`, `cuda` | Baseline E4M3 scale clamp maximum 448 vs candidate maximum 224; minimum 2^-9 unchanged |
| `QW4-41` `ablation_kv_fp4` | `kv_scale_rounding_changed` | `A6` | `diagnostic` | `kv_scales_k`, `kv_scales_v` | `cpu`, `cuda` | Baseline clamp(amax * fp32(1/6)) E4M3 scale vs candidate amax / 6 E4M3 rounding |
| `QW4-41` `ablation_kv_fp4` | `kv_e2m1_code_rounding_changed` | `A6` | `diagnostic` | `kv_codes_k`, `kv_codes_v` | `cpu`, `cuda` | Baseline scaled-midpoint RNE E2M1 codes vs candidate truncation toward zero |
| `QW4-41` `ablation_kv_fp4` | `kv_group_boundary_16` | `A6` | `diagnostic` | `kv_logical_k`, `kv_logical_v` | `cpu`, `cuda` | Baseline 16-element groups from element 0 vs candidate groups shifted by one element |
| `QW4-41` `ablation_kv_fp4` | `kv_partial_qsa_block` | `A6` | `diagnostic` | `kv_logical_k`, `kv_logical_v`, `selected_tokens` | `cpu`, `cuda` | Baseline NVFP4 for all visible K/V vs candidate BF16 for current partial-block K/V only; selected tokens unchanged |
| `QW4-41` `ablation_kv_fp4` | `kv_fp4_batch_composition_control` | `C1` | `exact_zero` | `kv_logical_k`, `kv_logical_v`, `kv_fp4_raw_k`, `kv_fp4_raw_v` | `cpu`, `cuda` | Same NVFP4 row evaluated alone vs in packed batch; dequantized values and raw bytes exact zero |
| `QW4-42` `ablation_qsa_selection` | `qsa_indexer_tie_break_changed` | `null` | `diagnostic` | `selected_block_ids` | `cpu`, `cuda` | Baseline ties break toward larger block ID vs candidate smaller block ID |
| `QW4-42` `ablation_qsa_selection` | `qsa_selection_budget_changed` | `null` | `diagnostic` | `selected_block_ids` | `cpu`, `cuda` | Baseline 512-block budget vs candidate 511-block budget -1 padded to 512 |
| `QW4-42` `ablation_qsa_selection` | `qsa_partial_block_omitted` | `A3` | `diagnostic` | `selected_tokens` | `cpu`, `cuda` | Baseline includes current partial block vs candidate omits it |
| `QW4-42` `ablation_qsa_selection` | `qsa_selection_batch_composition_control` | `C1` | `exact_zero` | `selected_block_ids` | `cpu`, `cuda` | Selected block IDs for a row match alone vs packed batch; exact zero |
| `QW4-43` `ablation_gdn_state` | `gdn_state_dtype_bf16` | `A6` | `diagnostic` | `gdn_output`, `gdn_conv_state`, `gdn_recurrent_state` | `cpu`, `cuda` | Baseline FP32 recurrent state vs candidate BF16 recurrent state, with BF16 convolution history held fixed, captured at common lossless float32 |
| `QW4-43` `ablation_gdn_state` | `gdn_conv_state_reset` | `null` | `diagnostic` | `gdn_output`, `gdn_conv_state`, `gdn_recurrent_state` | `cpu`, `cuda` | Baseline preserved conv history vs candidate reset conv bank at boundary |
| `QW4-43` `ablation_gdn_state` | `gdn_recurrent_state_reset` | `null` | `diagnostic` | `gdn_output`, `gdn_conv_state`, `gdn_recurrent_state` | `cpu`, `cuda` | Baseline preserved recurrent bank vs candidate reset at handoff |
| `QW4-43` `ablation_gdn_state` | `gdn_packed_batch_control` | `C1` | `exact_zero` | `gdn_output`, `gdn_conv_state`, `gdn_recurrent_state` | `cpu`, `cuda` | Packed row compared alone vs in packed batch including both banks; exact zero |
| `QW4-43` `ablation_gdn_state` | `gdn_prefill_decode_tail_control` | `C2` | `exact_zero` | `gdn_output`, `gdn_conv_state`, `gdn_recurrent_state` | `cpu`, `cuda` | Prefill tail vs decode tail at same state including both banks; exact zero |
| `QW4-44` `ablation_hyper_connection` | `hc_fused_unfused_combine_norm` | `null` | `exact_zero` | `hc_residual`, `hc_normalized`, `hc_grad_residual`, `hc_grad_pending`, `hc_grad_alpha`, `hc_grad_weight` | `cuda` | Baseline unfused vs candidate fused combine+norm forward and local gradients byte parity |
| `QW4-44` `ablation_hyper_connection` | `hc_batch_composition_control` | `C1` | `exact_zero` | `hc_residual`, `hc_normalized`, `hc_grad_residual`, `hc_grad_pending`, `hc_grad_alpha`, `hc_grad_weight_rows` | `cpu`, `cuda` | HC residual, normalized, and local gradients row match alone vs packed batch; hc_grad_weight_rows captures target-token FP32 pre-reduction weight-gradient rows; exactly zero |
| `QW4-45` `ablation_ple` | `ple_placement_owner_mismatch` | `null` | `rejected` | none | `cpu`, `cuda` | Logical PLE shard/owner mapping differs (comparability gate) |

Pending probes (ROCm-only cells and probes whose owning row contract is
not merged yet) are reported separately and rejected by the comparator:

| Task | Probe | Required boundaries | Platform | Status | Reason |
| --- | --- | --- | --- | --- | --- |
| `QW4-42` `ablation_qsa_selection` | `qsa_selection_replay_disabled` | `selected_block_ids` | `cuda` | `pending_contract` | `QW4-23 selection replay/export follow-up not merged` |
| `QW4-42` `ablation_qsa_selection` | `qsa_indexer_dtype_fp8` | `indexer_scores`, `selected_block_ids` | `cuda` | `pending_contract` | `QW4-22 indexer score contract not merged` |
| `QW4-43` `ablation_gdn_state` | `gdn_chunk_size_changed` | `gdn_output`, `gdn_conv_state`, `gdn_recurrent_state` | `cuda` | `pending_contract` | `QW4-14/QW4-17 #1023 recurrent ops not merged` |
| `QW4-41` `ablation_kv_fp4` | `kv_cache_page_boundary` | `paged_kv_rows_k`, `paged_kv_rows_v` | `cuda` | `pending_contract` | `QW4-25 paged NVFP4 cache contract not merged` |
| `QW4-46` `ablation_router_r3` | `router_r3_replay_disabled` | `router_logits`, `router_expert_ids`, `moe_output` | `cuda` | `pending_contract` | `QW4-26/QW4-27 router/R3 contract not merged` |
| `QW4-46` `ablation_router_r3` | `router_dtype_bf16` | `router_logits`, `router_expert_ids`, `moe_output` | `cuda` | `pending_contract` | `QW4-26/QW4-27 router/R3 contract not merged` |
| `QW4-46` `ablation_router_r3` | `router_tie_break_changed` | `router_logits`, `router_expert_ids`, `moe_output` | `cuda` | `pending_contract` | `QW4-26/QW4-27 router/R3 contract not merged` |
| `QW4-46` `ablation_router_r3` | `router_shared_expert_gate_disabled` | `router_logits`, `router_expert_ids`, `moe_output` | `cuda` | `pending_contract` | `QW4-26/QW4-27 router/R3 contract not merged` |
| `QW4-46` `ablation_router_r3` | `router_packed_token_identity_control` | `router_logits`, `router_expert_ids`, `moe_output` | `cuda` | `pending_contract` | `QW4-26/QW4-27 router/R3 contract not merged` |
| `QW4-47` `ablation_rollout_correction` | `rollout_token_importance_raw_parity_control` | `selected_token_logprobs` | `cuda` | `pending_contract` | `QW4-47 rollout correction contract not merged` |
| `QW4-47` `ablation_rollout_correction` | `rollout_score_centering_raw_parity_control` | `selected_token_logprobs` | `cuda` | `pending_contract` | `QW4-47 rollout correction contract not merged` |
| `QW4-47` `ablation_rollout_correction` | `rollout_mxfp8_experts` | `expert_output`, `selected_token_logprobs` | `cuda` | `pending_contract` | `QW4-47 rollout correction contract not merged` |
| `QW4-44` `ablation_hyper_connection` | `hc_stream_order_reversed` | `hc_mixed` | `cuda` | `pending_contract` | `QW4-13/#946 HC low-rank mix contract not merged` |
| `QW4-44` `ablation_hyper_connection` | `hc_down_cast_omitted` | `hc_down` | `cuda` | `pending_contract` | `QW4-13/#946 HC low-rank mix contract not merged` |
| `QW4-44` `ablation_hyper_connection` | `hc_silu_cast_omitted` | `hc_silu` | `cuda` | `pending_contract` | `QW4-13/#946 HC low-rank mix contract not merged` |
| `QW4-44` `ablation_hyper_connection` | `hc_up_cast_omitted` | `hc_up` | `cuda` | `pending_contract` | `QW4-13/#946 HC low-rank mix contract not merged` |
| `QW4-44` `ablation_hyper_connection` | `hc_writeback_product_rounded_early` | `hc_residual` | `cuda` | `pending_contract` | `QW4-13/#946 HC low-rank mix contract not merged` |
| `QW4-44` `ablation_hyper_connection` | `hc_pdl_disabled` | `hc_residual`, `hc_normalized`, `hc_grad_residual`, `hc_grad_pending`, `hc_grad_alpha`, `hc_grad_weight` | `cuda` | `pending_contract` | `QW4-13/#946 PDL-chain parity contract not merged` |
| `QW4-45` `ablation_ple` | `ple_hash_collision_redirect` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_ngram_sequence_boundary` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_storage_fp8_roundtrip` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_preserved_placement_load` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_conv_history_reset` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_newest_conv_slot_cleared` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_conv_prefix_resume_control` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-45` `ablation_ple` | `ple_packed_neighbor_control` | `ple_hash_rows`, `ple_lookup`, `ple_residual`, `ple_conv_history` | `cuda` | `pending_contract` | `QW4-11/#1014 PLE lookup/conv contract not merged` |
| `QW4-46` `ablation_router_r3` | `router_rocm_aiter_online_tune` | `router_logits`, `router_expert_ids`, `moe_output` | `rocm` | `open` | `AITER online-tuned selection is ROCm-only; MI35x track is open` |
| `QW4-46` `ablation_router_r3` | `router_rocm_monokernel_mode` | `router_logits`, `router_expert_ids`, `moe_output` | `rocm` | `open` | `Monokernel on/off is ROCm-only; MI35x track is open` |

## Capture responsibility and comparator API

The caller freezes checkpoint, token IDs, selected tokens, masks, positions,
Qwen4-specific state (HC pending state, GDN conv/recurrent banks, QSA selection
and KV payload/scales, MoE routes, PLE prefix/conv state, rollout correction
inputs), and pre-update state; clones captures before in-place operations; and
supplies matching, aligned boundary tensors for both arms in capture order.
The `hc_residual` boundary name denotes the updated forward output
`residual_next` (not the input residual `R`); `hc_normalized` is `N`;
`hc_grad_residual`/`hc_grad_pending`/`hc_grad_alpha` map to the QW4-12 local
gradients `dR`/`du`/`dalpha`. `hc_grad_weight` maps to the call-level local
gradient `dw = cast(LeftFold_{t in call}(FP32(dN_t) * (x_t * rstd_t)))` (where
`dN_t` is the normalized-output cotangent at token `t`), which is shared across
the whole call and is used by `hc_fused_unfused_combine_norm` where both arms
share the same token set. `hc_batch_composition_control`
instead requires `hc_grad_weight_rows`: the target-token FP32 pre-reduction row
contributions `FP32(dN_t) * (x_t * rstd_t)` in logical token order, shape
`[T_target, 4, H]`, before the call-level FP32 left-fold and weight-dtype cast.
Call-level `dw` is not batch-composition invariant when packed neighbor tokens
carry nonzero cotangents (their contributions legitimately change the shared
sum); a harness that captures call-level `dw` can make it comparable only by
zeroing all non-target cotangents, keeping the same target tokens, logical token
order, and FP32 left-fold reduction rule on both arms. This control compares
target-scoped rows directly so packed neighbors may carry arbitrary cotangents.
Qwen4 operator shapes and contracts remain in
`rl_engine/contracts/profiles/precision/qwen4.py`, `rl_engine/models/qwen4/spec.py`,
`rl_engine/contracts/operators/{gdn,qsa_block_select}.py`,
`rl_engine/reference/quant/nvfp4_kv_quant.py`,
`docs/contracts/{nvfp4_kv_quant,qsa_block_select,gdn}.md`, and
`docs/operators/{qwen4-hc-combine-norm,qwen4-ple-hash}.md`. Capture conventions
for QSA selection width (`512` blocks / `2051` tokens with `-1` sentinel padding),
logical active-token slicing, packed-vs-isolated sample alignment, and
GQA/HC/PLE axis order are caller-owned and documented by the owning row harness.

```python
from rl_engine.validation.ablation.qwen4_overlay import (
    Qwen4ComparabilityGateError,
    Qwen4PendingProbeError,
    compare_qwen4_boundaries,
    qwen4_ablation_overlay,
    qwen4_probe_metadata,
)

manifest = qwen4_ablation_overlay()
meta = qwen4_probe_metadata("kv_fp4_disabled")
report = compare_qwen4_boundaries(
    "kv_fp4_disabled",
    {"kv_logical_k": baseline_k, "kv_logical_v": baseline_v},
    {"kv_logical_k": candidate_k, "kv_logical_v": candidate_v},
)
```

`compare_qwen4_boundaries(probe, baseline, candidate)` requires:

- `baseline` and `candidate` are `collections.abc.Mapping[str, torch.Tensor]`
  with nonempty boundary names that are already stripped nonempty strings
  (`name == name.strip()`) and appear in identical order in both mappings.
  Missing/extra coverage, reordered names, duplicate iteration keys (custom
  `Mapping`), and non-mapping inputs raise `ValueError`. Every probe
  `required_boundaries` entry must be present; additional caller-specified
  boundary names are allowed.
- Baseline and candidate are independent captures: `baseline is candidate` is
  rejected, and after tensor validation no nonempty baseline tensor may share
  underlying storage with a nonempty candidate tensor.
- Tensors use `layout == torch.strided`, are non-sparse, non-meta,
  non-quantized, non-complex, non-nested, with matching shape, dtype, and device
  on both sides. Empty tensors (`numel() == 0`) are accepted only for optional
  extra boundaries; required boundaries must be nonempty. Zero-stride expanded
  views are accepted (`is_contiguous()` is not required).
  Supported dtypes are `bool`, `int8`, `uint8`, `int16`, `int32`, `int64`,
  `float16`, `bfloat16`, `float32`, and `float64`; others (including `float8_*`,
  wider unsigned integers, and complex) raise `ValueError`.
- Floating captures must be finite on both sides; integer, boolean, and raw
  `uint8` captures skip the finiteness scan. Element comparison views equal-width
  integer bits (`uint8`/`int16`/`int32`/`int64`) without changing logical
  strides, comparing logical elements and distinguishing signed zero.
- All compared tensors share one platform: `cpu` or NVIDIA `cuda`; CUDA device
  indices may differ across boundaries and are recorded in provenance. ROCm
  (`torch.version.hip is not None` with a CUDA device) and other device types
  raise `ValueError`. Platform resolution is factored into a pure
  `_resolve_capture_platform(device_types, hip_version)` helper documented for
  CPU tests; mixed CPU/CUDA, ROCm, and unsupported labels are covered through
  that helper plus monkeypatching in the comparator.
- Unknown probes raise `AttentionContractError`, pending probes raise
  `Qwen4PendingProbeError(AttentionContractError)`, and comparability gates
  (A4 or overlay-scoped) raise `Qwen4ComparabilityGateError(AttentionContractError)`
  before any tensor is inspected. `AttentionContractError` is a `ValueError` subclass.
- Every required boundary must be nonempty for every active probe; an empty
  required boundary is rejected with `ValueError` during tensor-metadata
  validation (using `numel()`, after shape/dtype/device and platform checks and
  before `isfinite`, bit-view, storage, or mismatch work, so an invalid request
  does not launch comparison kernels on CUDA) even when optional extra
  boundaries are nonempty (no vacuous zero-drift result). Empty optional extra
  boundaries are allowed and included as zero-count entries.

The return value is JSON-serializable:

```text
{
  schema_version: "rlkernel.qwen4.ablation_result.v1",
  scope: "diagnostic-only",
  probe: <active probe metadata dict>,
  platform: "cpu" | "cuda",
  boundaries: [<boundary names in capture order>],
  required_boundaries: [<probe required boundaries>],
  compared_elements: {<boundary name>: <numel>, ...},
  total_compared_elements: <int>,
  first_drift: <first boundary name with a nonzero count, or null>,
  mismatches: {<every boundary name in capture order>: <changed element count>},
  control_passed: <true/false for expected=exact_zero, else null>,
  capture_provenance: {
    <boundary name>: {device: <str(device)>, dtype: <dtype without "torch.">,
                      shape: [<int>, ...]},
    ...
  }
}
```

`mismatches` includes every boundary including zero counts; `boundaries`
preserves capture order independently of JSON object key order; `first_drift`
is the first boundary in capture order with any changed element; `control_passed`
is `true` only when every compared element bit matches for expected `exact_zero`
probes (all required boundaries nonempty), `false` otherwise, and `null` for
diagnostics. `control_passed` does not prove the fixture exercised the
intervention; the row harness owns nondegeneracy witnesses. Timing, latency,
and first query/block localization stay with the owning row harness.
`capture_provenance` records the supplied capture dtype, not the pre-widening
source dtype: for precision/cast probes where source dtype matters, callers
must additionally capture same-encoding raw `uint8` bytes or record the source
dtype in the row-harness report; the overlay cannot distinguish native FP32
from BF16 widened to FP32. The `kv_fp4_batch_composition_control` fixture is
finite; non-finite NVFP4 groups use raw `uint8` scale/code checks in the
QW4-41 harness rather than floating logical boundaries here.

## CUDA implementation plan

No CUDA kernel is added. The overlay is PyTorch metadata plus a raw-bit tensor
comparator, so the same Python code reads CPU and NVIDIA CUDA tensors:

1. `qwen4_ablation_overlay()` reads `attention_debug_matrix()` live, validates
   required fields, absence of an existing `qwen4` key, ordered rows, and row
   equality against `attention_debug_matrix_row()`, then attaches fresh `qwen4`
   metadata.
2. `qwen4_probe_metadata()` resolves active probes with live inherited
   expectations and reports pending ROCm probes as unavailable; base
   `attention_debug_probe_metadata()` is untouched.
3. `compare_qwen4_boundaries()` validates the probe, rejects comparability gates before
   touching tensors, validates mappings/names/order/required boundaries and
   tensor types/metadata/matching devices, resolves the platform via
   `_resolve_capture_platform` and checks the probe `capture_platforms` before
   finiteness/bit-view work, then checks storage independence and computes
   counts and compared-element totals in capture order.
4. Three CUDA-only tests are gated by `cuda_only`; one runs with
   `skipif(not torch.cuda.is_available())` and checks CUDA counts, a
   non-contiguous view, signed zero, platform `cuda`, and CPU-vs-CUDA mismatch;
   the second checks cross-device provenance only when two GPUs are visible; the
   third checks the HC fused/unfused probe with six CUDA capture boundaries.
   `tests/conftest.py` skips `cuda_only` on ROCm, so ROCm cannot satisfy the
   CUDA cases.

## Test strategy

CPU tests are marked `unit` per test (no module marker marking the CUDA-only
tests `unit`). They cover:

- full base-manifest preservation after removing `qwen4`, JSON serializability,
  fresh mutable state per call, rejection of an existing `qwen4` key, every
  missing required base field, a changed `schema_version`, missing/reordered/
  added/altered rows, malformed
  row lookups (including a lookup exception propagating), and isolated
  fail-closed behavior when `attention_debug_matrix_row()` is monkeypatched to
  disagree with the base manifest; the same incompatible base schema/row set
  is rejected by every public API (`qwen4_ablation_overlay`,
  `qwen4_probe_metadata`, `qwen4_probe_classification`,
  `compare_qwen4_boundaries`); a metadata change within the fixed row set
  (for example a monkeypatched row expectation paired with a matching base
  manifest) propagates into probe metadata;
- the active probe core metadata table (`task_id`, `task`, `row`, `name`,
  `expected`, `required_boundaries`, `capture_platforms`) and pending core
  metadata table (`task_id`, `task`, `name`, `required_boundaries`, `platform`,
  `status`) pinned exactly; description and pending reason text checked to be
  nonempty strings with targeted semantic anchors rather than duplicated
  verbatim in tests, plus a documentation consistency test that parses the
  probe tables in this document and checks every field, including descriptions
  and pending reasons, against the live manifest; all `QW4-41`-`QW4-47` tasks
  present across active and pending entries; unique names; names disjoint from
  base subprobe/control names; no probe on `A0`/`A1`/`A2`/`A4`/`A5`/`A7`/`C0`; `C1` and
  `C2` each have an active `exact_zero` probe; the overlay-scoped gate has empty
  required boundaries and `rejected`; pending entries are intentionally
  unclassified; overlay-scoped entries have `row=null` and
  explicit expected; pending entries use only `rocm`/`open` or
  `cuda`/`pending_contract`; literal envelope values pinned, including the
  updated `open_rocm_scope` and `base_schema_version`;
- `qwen4_probe_metadata()` returns a fresh exact dict for every active probe,
  accepts surrounding whitespace, and raises `AttentionContractError` for
  unknown/invalid names and `Qwen4PendingProbeError` for pending probes; live
  inheritance propagates compatible fixed-row expectation changes into both
  metadata resolution and the overlay manifest, while an incompatible live
  `rejected` expectation on a probe with required boundaries fails closed; both
  overlay exception classes are `AttentionContractError`/`ValueError` subclasses;
  the base classifier still rejects overlay names; `qwen4_probe_classification()`
  resolves every active probe through the live base row and returns exact
  expected labels (`Mask / sequence boundary`, `Numerical policy`, or null for
  controls/overlay-scoped probes), follows monkeypatched live row/label metadata,
  and rejects pending probes; semantic classification tests pin
  `kv_partial_qsa_block` to `A6`/`numerical_policy` (KV precision changed,
  selected tokens unchanged) while `qsa_partial_block_omitted` stays on
  `A3`/`mask_sequence_boundary`; GDN dtype description states recurrent state
  is changed with BF16 convolution history held fixed; `QWEN4_PLATFORM_STATUS`
  is immutable; contract-constant
  tests assert the Qwen4 spec/precision/NVFP4 constants referenced by descriptions
  (`OFFICIAL_FINGERPRINT`, `TEXT_SEMANTICS`, `nvfp4_kv_quant`, QW4-05
  dataclass fields), and assert description numeric tokens against those
  constants (clamp bounds, budget/budget-1, group size);
- `compare_qwen4_boundaries()` rejects unknown probes (`AttentionContractError`),
  pending probes (`Qwen4PendingProbeError`), and comparability gates
  (`Qwen4ComparabilityGateError`, including overlay-scoped gates) without
  touching tensors; rejects non-mapping,
  empty/missing/extra/reordered/duplicate (custom `Mapping`)/whitespace/non-string
  names, missing `required_boundaries`, `baseline is candidate`, overlapping
  storage intervals (including partially overlapping external-buffer slices),
  and an empty required boundary for every active probe (parameterized over the
  literal table, including partial-empty multi-boundary diagnostics) with
  `ValueError`; rejects
  non-tensor, sparse/non-strided, meta,
  quantized, complex, nested, mismatched shape/dtype, unsupported dtype
  (float8/wider unsigned), NaN/Inf tensors, and ROCm/unsupported labels via the
  platform helper/mock with `ValueError`; rejects CPU capture of the CUDA-only
  probe via `capture_platforms`; skips `isfinite` for int/bool/uint8
  (verified by monkeypatching); checks every supported dtype's bit-view mapping;
  accepts empty optional extra boundaries, signed zero, strided/singleton/
  expanded views; verifies result schema (`platform`, `boundaries`,
  `required_boundaries`, `compared_elements`, `total_compared_elements`,
  zero-count entries, multi-boundary `first_drift` selecting the earliest
  changed boundary, `control_passed` true/false/null including an allowed extra
  boundary changing a control to false, `capture_provenance`); empty required
  boundaries fail for every probe while empty optional extra boundaries remain
  allowed; an empty required boundary is rejected before the finiteness scan or
  bit-view work (verified by patching `torch.isfinite` and `_element_bits`);
  checks inputs
  are not mutated, result is JSON-serializable, float32 widening of BF16 and
  FP16 with a nontrivial `1.5 + 2^-7` value round-trips bitwise while narrowed
  BF16 capture is rejected by dtype matching, raw uint8 `0x7F` bytes compare,
  and `_resolve_capture_platform` labels `cpu`/`cuda`/`rocm`, rejects
  mixed/unsupported inputs, and is called by the comparator with a mocked
  non-`None` `torch.version.hip` value asserted by mock; a CPU capture reports
  `platform == "cpu"`; mismatched-device rejection is covered by the CUDA-only
  test;
- lightweight real-operator capture tests bind the overlay to merged CPU
  contracts: `hc_combine_norm` packed-vs-alone with nonzero neighbor cotangents
  (reproducing call-level `dw` drift while target-sliced outputs/gradients and
  `hc_grad_weight_rows` pass the C1 control), NVFP4 reference quantization/
  dequantization and raw vLLM row bytes for `kv_fp4_batch_composition_control`,
  QSA golden selection order sensitivity for the same block set, and QW4-43
  `Trace` captures covering both GDN state banks and named boundary mapping;
- the three CUDA-only tests are marked `cuda_only`; one runs with
  `skipif(not torch.cuda.is_available())` and checks CUDA counts, a
  non-contiguous view, an explicit `+0.0` vs `-0.0` CUDA comparison,
  `platform == "cuda"`, and CPU-vs-CUDA mismatch; the other is skipped when
  fewer than two GPUs are visible and checks cross-device `cuda:0`/`cuda:1`
  provenance when available; a third CUDA-only test checks the HC fused/unfused
  probe accepts six CUDA capture boundaries and returns `control_passed`. All
  skip on CPU/ROCm hosts.

```bash
# New overlay contract tests (CPU cases run; CUDA cases skip without a CUDA GPU)
python -m pytest -q tests/validation/ablation/test_qwen4_overlay.py

# Existing #230 taxonomy/matrix regressions
python -m pytest -q tests/validation/ablation/test_attention_debug_taxonomy.py \
  tests/validation/ablation/test_attention_debug_matrix.py \
  tests/validation/ablation/test_module_debug_matrix.py

# Existing Qwen4 ablation coverage, unchanged
python -m pytest -q tests/validation/ablation/test_qwen4_gdn.py

# Lint/type checks and pre-commit for changed files when installed
ruff check rl_engine/validation/ablation/qwen4_overlay.py \
  tests/validation/ablation/test_qwen4_overlay.py
mypy --ignore-missing-imports rl_engine/validation/ablation/qwen4_overlay.py
pre-commit run --files rl_engine/validation/ablation/qwen4_overlay.py \
  tests/validation/ablation/test_qwen4_overlay.py \
  docs/architecture/qwen4-ablation-overlay.md .github/workflows/ci.yml

# Documentation and layout checks when dependencies are installed
mkdocs build --strict -f mkdocs.yaml
python ci/run.py layout -q
```

The local environment has CPU-only PyTorch; the CUDA cases are recorded as skipped.
CUDA hardware validation is pending; ROCm is not claimed. No timing, throughput,
or selected-token parity is claimed.

## Risks and limitations

- The overlay describes and compares caller-supplied captures; it cannot prove
  replay identity. Missing required boundaries are rejected, but an allowed
  extra boundary cannot replace required evidence; callers must supply the
  declared required boundary names and use the wider lossless dtype or raw bytes.
  `control_passed` asserts bitwise equality only; the row harness owns
  nondegenerate fixture witnesses, and probes pending unmerged contracts
  (QW4-22 indexer score, QW4-25 cache page, QW4-14/17 recurrent spans, QW4-44
  low-rank/PDL, QW4-45 PLE lookup/conv, QW4-46 router/R3, QW4-47 rollout
  correction) are registered as pending metadata, not active probes.
- `row` is an attachment/taxonomy key, not a claim that the Qwen4 subject is
  literally the base label; reports must group by `task`/`name`/`expected`.
- Comparability gates (including overlay-scoped gates) cannot produce numerical
  drift by design; changed owner/placement must be resolved before scoring.
- Overlay-scoped invariant/diagnostic entries sit outside `C0`-`C2`; a report
  mapping every control to `C0`-`C2` loses them.
- The comparator does not cast, pad, align, or enforce per-probe tensor shapes;
  mismatched dtypes/shapes raise `ValueError`. Selected-block capacity
  conventions (512 blocks / 2051 tokens) and HC/PLE/router shapes are owned by
  row harnesses and RFC #923 contracts (QW4-11/#1014, QW4-13/#946).
- Call-level HC `hc_grad_weight` (`dw`) is a call-shared FP32 left-fold
  reduction of `FP32(dN_t) * (x_t * rstd_t)` and is not a batch-composition
  invariant when packed neighbors have nonzero cotangents;
  `hc_batch_composition_control` therefore compares target-token FP32
  pre-reduction rows (`hc_grad_weight_rows`), not the call-level sum.
- Floating-point NaN/Inf is rejected; non-finite NVFP4 cases use raw `uint8`
  boundaries. Pass/fail follows repository contracts and tolerances, not this
  diagnostic alone.
- ROCm execution for all seven ablation rows, hardware CUDA validation, and the
  `QW4-46` AITER online-tune / monokernel cells remain open, as do full-model,
  engine, and selected-token logprob comparisons.
