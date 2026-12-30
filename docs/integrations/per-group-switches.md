# Dense operator group switches

Use one `IntegrationPlan` for Megatron training and vLLM rollout. A group
plan selects the same groups on both sides. Existing `from_case_ids()`
plans retain their independent training and rollout routes for Attention,
FFN, and Logp.

| Group | RL-Kernel route |
| --- | --- |
| G1 | RMSNorm and RoPE (shared RoPE on ROCm and CUDA SM90) |
| G2 | QKV, output projection, and FFN GEMM and SwiGLU |
| G3 | Attention and KV reduction |
| G4 | LM-head projection, selected-token logp, and vocab merge order |
| G5 | TP and CP communication, including canonical TP and CP scheduling |

G5 requires G2 because native projection and FFN modules own their
collectives. With G5 disabled, G2 and G4 still select their deterministic
compute paths. The frameworks use native distributed primitives, including
for vocab-statistics gathers and logp backward gradient reductions. G4
continues to merge vocabulary summaries in rank order.

```python
from rl_engine.runtime.plan import IntegrationPlan, configure_integration_environment

plan = IntegrationPlan.from_groups("G2,G4")
configure_integration_environment(plan)
```

- `strict` enables G1–G5 for Dense and raises if a selected group encounters
  an unsupported route.
- `relaxed` requires a nonempty proper subset. Pass explicit
  `groups_override` to `from_mode()`, use `from_groups()`, or choose a
  registered preset (`dense-no-g5` for G1–G4, or the provisional Task 14 preset
  `relaxed-dense-v0` for G1/G3/G4). Neither preset declares finalized
  error bounds yet. Both presets and custom subsets report `validated=False`
  in the plan, ablation harness and worker environment. Relaxed selections
  are ineligible for a bitwise-consistency claim.
- `off` and `observe` disable all groups. `audit` and `auto` retain the
  legacy mode policies.
- G6 and G7 are reserved for MoE. Dense plans reject both.

The launcher exports `RL_KERNEL_GROUPS`, `RL_KERNEL_GROUP_MODE`,
`RL_KERNEL_MODEL_FAMILY`, `RL_KERNEL_PRESET` when applicable, and
`RL_KERNEL_GROUPS_VALIDATED`. Worker routing gives those settings
precedence over the coarse legacy case summaries. Exporting a legacy plan
clears all five group settings. Pass `readback_dir` explicitly when
entering, replacing or leaving a group plan. Otherwise the exporter clears
`RL_KERNEL_READBACK_DIR`. A legacy-to-legacy refresh retains a caller-owned
directory. vLLM starts persisting evidence in the worker at model load.
In vLLM, G3 selects the attention backend
and G4 requires `RL_KERNEL_VLLM_REAL_VOCAB_SIZE` and
`RL_KERNEL_VLLM_PADDED_VOCAB_SIZE`.

## CUDA RoPE

On Hopper with the SM90 extension, G1 routes full-width NeoX rotation
through `RoPESM90Op` and records `rlkernel.rope.aligned.v1` after execution.
Where vLLM's Qwen3 attention runs the Q/K RMSNorm and RoPE in one kernel, the
RoPE record is `rlkernel.qk_norm_rope.fused_sm90.v1`; the bits are the same.
vLLM supplies flattened Q and K, token positions and the rotary base.
Megatron supplies fixed FP32 frequencies in `[S, 1, 1, D]` format. Both
adapters put tokens next to the head dimension before rotation. This keeps
the kernel's table index correct even when Q and K have different head counts.

Megatron supports unfused SBHD and CP=1 packed THD with cumulative sequence
lengths. For THD, a shared frequency table restarts at each sequence and a
full packed table retains per-token offsets. Rows beyond the final cumulative
length use clamped frequency indices, matching Megatron's masked padding.
Partial or interleaved rotation, MLA, inverse rotation, non-unit scaling and
fused Megatron RoPE are outside this contract. The legacy CUDA case API
and the ROCm route are unchanged.

For an unsupported route, strict mode rejects the call before native
execution. A rejected first call leaves zero executions and `unobserved`.
Relaxed mode can run native RoPE and records the actual production backend,
a reason and `deviated_from_preset=True`. This can satisfy
`assert_groups_ready()` in relaxed mode. Strict ablation readback rejects it.

## Execution evidence

`readback()["groups"]` reports installed hooks, the observed backend, call
counts, and fallback reasons by subpath. `assert_groups_ready()` checks the
required subpaths after a workload runs. An unused subpath reports
`unobserved`. G5 as a whole can satisfy readiness with zero calls only when
the runtime confirms TP=CP=1. With TP=1 and CP>1, output projection and
vocabulary reduction are local. The CP collective still requires execution.

In vLLM, dummy runs and profiling cannot satisfy group readiness. During
CUDA or HIP graph capture the worker saves the grouped calls on the graph.
It publishes them after each successful replay for a real request. This
also applies when a dummy forward first traces a compiled model.

Both `execute()` and `record_execution()` require an identifiable backend.
Conflicting backend reports and reported fallback after execution cause an
error without retrying the operator. The run manifest receives the module
counts, execution mode, observed backend and phase history for attention,
FFN and selected-token logp. The top-level `observed_fallbacks` list also
includes native fallbacks on other grouped subpaths.

In relaxed mode, a supported native fallback records its reason and sets
`deviated_from_preset`. A native FFN fallback also records the deviation on
its G5 collective when G5 is enabled. The vLLM sampler returns its original
native result if strict selected-token scoring encounters a supported
fallback after sampling. Structural VIME logp callers can supply
`native_fallback` to enable fallback for their request.

## TP preflight boundaries

Eager TP ranks agree before entering a collective or sampling. Each successful
consensus uses one integer MAX all-reduce and one synchronous scalar read.
TP=1 bypasses both. A cached local decision could let a rank miss a peer's
new rejection, even when its own shapes and weights have not changed.

| Boundary | Megatron checks | vLLM checks |
| --- | ---: | ---: |
| QKV projection | 1 | 0 |
| Row-parallel output projection with reduction | 1 | 1 |
| FFN | 1 | 2 (fatal weight layout, then fallback eligibility) |
| Selected-token logp | 1 | 1 |

These counts describe a supported eager call with TP greater than one.
Installation, tracing and sharing rejection reasons are separate costs.
For Task 12, time the preflight on the same topology as the workload.
Use Gloo for a CPU control group or NCCL for a CUDA device group. The
benchmark reports the median and p95 of the maximum per-call wall time
across ranks, with a TP=1 bypass measurement for comparison. It excludes
model computation and any queued work from a preceding kernel.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m benchmarks.integrations.benchmark_group_preflight --backend gloo
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m benchmarks.integrations.benchmark_group_preflight --backend nccl
```

- Compile-time TP preflight runs during Dynamo tracing and requires all TP
  ranks to enter compilation in lockstep. Identical tensor shapes alone
  cannot prevent a single-rank recompile triggered by differences in strides
  or contiguity. Coordinate dynamic recompiles after warmup, for example
  with `torch.compiler.set_enable_guard_collectives(True)`, or disable them
  with vLLM's post-warmup `fail_on_recompile` guard policy.
- Cross-rank TP preflight during CUDA Graph capture requires a CPU/Gloo-capable
  control group such as vLLM's TP `cpu_group`. For direct capture with an
  NCCL-only device group, such as Megatron's device TP group, validate and
  warm up the route across TP ranks before entering `cuda.graph()`.

## Ablation choices

Single-group runs are valid for G1, G2, G3, and G4. Dropping an individual
group from the full Dense set is valid for G1, G3, G4, and G5. To isolate
G2 with G5 disabled, compare `{G1,G2,G3,G4}` with `{G1,G3,G4}`. Report the
G5-off condition with the result.

Run `tests/integrations/common/test_per_group_switches_gpu.py` with one
visible NVIDIA SM90 GPU (H100 or H200) and an SM90 build.
Set `RL_KERNEL_GROUP_BASELINE` to a local revision of `areal-dev` if the
`upstream/areal-dev` ref is unavailable.
The parity test loads its merge base in a separate process. It requires
unchanged native sources so that both trees can load the same extension.

The tests compare legacy scores to the upstream native rotations. A second
upstream run applies the SM90 operator directly. The grouped adapters rotate
their own Q and K and must match the second run and each other bit for bit.
The five single-GPU G1 selections also run both group readiness and strict
`ReadbackCollector` checks on persisted evidence. Rollout rows with G4
exercise the Task 12 prompt scoring hook. These are fixed-input decoder
block tests with one rank. Full model acceptance requires a separate run.
