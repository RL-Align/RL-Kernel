# Dense operator group switches

Use one `IntegrationPlan` for Megatron training and vLLM rollout. A group
plan selects the same groups on both sides. Existing `from_case_ids()`
plans retain their independent training and rollout routes for Attention,
FFN, and Logp.

| Group | RL-Kernel route |
| --- | --- |
| G1 | RMSNorm and RoPE (shared RoPE on ROCm, native fallback on CUDA) |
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
  `groups_override` to `from_mode()`, use `from_groups()`, or choose the
  `dense-no-g5` preset. The preset names G1–G4 but has no declared error
  bounds. Both the preset and custom subsets report `validated=False`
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

Megatron and vLLM use different native CUDA rotary arithmetic. In a group
plan, strict mode rejects G1.rope before calling the native operator.
The rejected subpath has zero calls and cannot pass `assert_groups_ready()`.
Relaxed G1 calls the native implementation once per request to the hook and
records `megatron.production.rope` or `vllm.production.rope`, a fallback
reason and `deviated_from_preset=True`. The shared ROCm kernel retains
`rlkernel.rope.aligned.v1`. Legacy case plans retain their CUDA behavior.

## Execution evidence

`readback()["groups"]` reports installed hooks, the observed backend, call
counts, and fallback reasons by subpath. `assert_groups_ready()` checks the
required subpaths after a workload runs. An unused subpath reports
`unobserved`. A G5 collective can satisfy readiness with zero calls when
the runtime explicitly confirms both TP and CP are 1.
Compiled calls record executions when the graph runs. CUDA Graph capture
records the calls made during capture. Raw CUDA Graph replay does not
re-enter the host callbacks, so replay does not increment those counts.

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
visible H200 and an SM90 build. Set `RL_KERNEL_GROUP_BASELINE` to a local
revision of `areal-dev` if the `upstream/areal-dev` ref is unavailable.
The parity test loads its merge base in a separate process. It requires
unchanged native sources so that both trees can load the same extension.

The test checks BF16 scores for each framework against its legacy baseline,
then compares both post-RoPE paths using identical rotated Q and K. It
records the mismatch count with independent native rotations separately.
This cannot establish end-to-end strict parity. Separate tests exercise
strict rejection, the single-rank G5 no-op and vLLM sampler fallback.
