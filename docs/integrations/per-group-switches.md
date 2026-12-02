# Dense operator group switches

Use one `IntegrationPlan` for Megatron training and vLLM rollout. A group
plan selects the same groups on both sides. Existing `from_case_ids()`
plans retain their independent training and rollout routes for Attention,
FFN, and Logp.

| Group | RL-Kernel route |
| --- | --- |
| G1 | RMSNorm and RoPE |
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
  `dense-no-g5` preset. The preset carries `validated=True`. Custom
  selections carry `validated=False`. Relaxed selections are ineligible
  for a bitwise-consistency claim.
- `off` and `observe` disable all groups. `audit` and `auto` retain the
  legacy mode policies.
- G6 and G7 are reserved for MoE. Dense plans reject both.

The launcher exports `RL_KERNEL_GROUPS`, `RL_KERNEL_GROUP_MODE`,
`RL_KERNEL_MODEL_FAMILY`, `RL_KERNEL_PRESET` when applicable, and
`RL_KERNEL_GROUPS_VALIDATED`. Worker routing gives those settings
precedence over the coarse legacy case summaries. Exporting a legacy plan
clears all five group settings. In vLLM, G3 selects the attention backend
and G4 requires `RL_KERNEL_VLLM_REAL_VOCAB_SIZE` and
`RL_KERNEL_VLLM_PADDED_VOCAB_SIZE`.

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

Single-H200 acceptance covers BF16 operator routing on both adapters and the
real vLLM sampler's fallback behavior. Parity checks verify 0-bit parity for
each framework's full chained decoder block against an independent
`63235765` baseline, plus cross-framework 0-bit parity on the shared
post-RoPE chain (unifying CUDA RoPE across frameworks is tracked separately).
TP=2 mock and Gloo tests cover collective routing. Real TP=2/4 and CP=2
numerical parity and step-time measurements are pending multi-GPU validation.
