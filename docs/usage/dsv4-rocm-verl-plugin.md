# DeepSeek-V4 ROCm with the RL-Kernel verl Plugin

This Plugin integration targets the `dsv4-rocm` branch. It does not merge or rebase
that branch onto RL-Kernel `main`.

## Integration

- verl imports `rl_engine.integrations.orchestrators.verl.dsv4_plugin` through
  `actor_rollout_ref.model.external_lib`. Importing the module registers the
  `rlk_verl_megatron` EngineRegistry backend.
- The Actor uses RL-Kernel's native Megatron DSV4 engine and ROCm operator bindings.
- The rollout keeps the upstream vLLM worker and receives trainable tensor updates
  through verl's standard bucketed IPC path using `RLKDsv4WorkerExtension`.
  The packed FP4/FP8 base checkpoint is loaded once and remains frozen; each
  update carries a manifest, version and SHA256.
- vLLM's general plugin entry point is enabled with
  `RL_KERNEL_VLLM_INTEGRATION=1`.

## Run

Install the exact verl and vLLM revisions qualified by the AMD run, then install
RL-Kernel in the same ROCm environment. Set all topology variables explicitly:

```bash
pip install -e '.[rocm]'
MODEL_PATH=/models/DeepSeek-V4-Flash DATA=/data/DAPO-Math-17k \
  NNODES=2 NGPUS_PER_NODE=8 ACTOR_PP=2 ACTOR_EP=1 ROLLOUT_TP=8 \
  TOTAL_TRAINING_STEPS=3 bash examples/verl/run_dsv4_rocm_plugin.sh
```

The default three updates are a smoke/regression run, not final 20-step acceptance.
Use pinned checkpoint and data revisions. Keep model, precision, rank layout,
prompt/response IDs and workload identical when comparing the Fork-based run
with the Plugin run.

## Current integration limits

The native DSV4 Actor validator on `dsv4-rocm` currently admits EP1, or EP4
only with PP2 and expert-DP=1. The new Plugin registration does not widen those
numerical/runtime constraints. In particular, the Recipe's EP8 / multi-node
layouts must not be considered Plugin-qualified until the Actor parallel-layout
contract, rank placement and real ROCm execution have been extended and tested.
The launch script intentionally requires explicit topology values instead of
assuming an unqualified M2F/M4 default.

This branch is the DSV4 ROCm integration target. It is not yet qualified for
all M2F/M4 layouts, full-parameter training, PD disaggregation, or every vLLM
release.
