# Native Wan sync for VeRL-Omni

Set the diffusion model's `external_lib` to
`rl_engine.integrations.verl_omni.wan.external` in the training and rollout
processes. This registers both adapters for `WanPipeline` and `dance_grpo`.
The adapters inherit the native model and SDE computations. This is the
shared part of RFC #1352 row 20. It requires explicit binding by the
recipe. Importing the package alone leaves the upstream registry alone.

## Wiring

Use `WanIPCMixin` before the colocated worker extension in the worker's
method resolution order. The extension supplies `_get_zmq_handle`, `device`
and `model_runner.pipeline`. The engine binding owns `rlk_wan_load`,
replica coordination and the live report. During binding call
`pipeline.install_verifier(verify)` with a synchronous callback that
raises on an invalid live binding. Any failed write or failed verification
disables further inference on that pipeline. Recreate failed workers and
their trainer session together.

On the trainer, bind once to the module passed to `prepare_model_inputs`.
Use the complete BF16 checkpoint before attaching adapters. Set
`tensor_model_parallel_size=1` and `lora_dtype=fp32`. Serialize updates
with rollout and replay. Use the colocated server adapter as the sender.

```python
from rl_engine.integrations.verl_omni.wan.external import WanTraining

session = WanTraining.bind_sync(
    module, bind=bind_engine, report=report, world_size=replica_count,
    checkpoint=base_state, model_config=model_config, rollout_config=rollout_config,
)
await session.update(sender, version=0, base=base_state)
# After the last rollout, while the replicas are awake
session.finish_rollout()
# Replay and training can now proceed with the replicas asleep.
# The next update runs with the replicas awake again.
await session.update(sender, version=1, lora=factors, scales=scales)
```

Route the trainer's own `update_weights` through `session.update`. The stock
worker calls the sender without `rlk_version`. In the synchronous trainer's
`on_sample_end`, call `finish_rollout()` on every trainer session after
the last sample and wait for all calls before invoking the parent hook.
The parent calls `sleep_replicas()`, which can unmap the weights. During
replay, `prepare_model_inputs` checks the verified version locally. The
next sync invalidates that evidence. Do not interleave sampling and replay.

Provide materialized, unsharded tensors. Supply both FP32 factors for every
target and a layer-to-scale mapping. A base change with an active adapter
requires the complete adapter in the same update. The receiver stages a
full snapshot before invoking the engine once, so allow space for that copy.
The worker must validate all ranks before mutation and invalidate every
replica on a failed write.

The synchronous `report` callback adapts the row 18 response to the
following local format. It must read live weights for `verify_weights=True`.
Return one entry per rank, numbered from zero. The initial version is
`None` with checkpoint digests and empty active scales. After loading,
include digests for every active tensor, including the base. Use
`rl_engine.moe.contract.tensor_sha256` on each worker tensor.

```python
{
    "rank": rank, "version": version, "digests": digests, "scales": active_scales,
    # Required only when include_specs=True. Shapes are keyed by worker name.
    "specs": {"base": base_shapes, "lora": factor_shapes, "scales": target_scales},
}
```

When binding LoRA targets, report one finite numeric scale per worker layer
in `specs["scales"]`, even before any adapter is active. The trainer checks
these keys against the A/B pairs at binding and rejects scale changes before
transfer. A base-only worker can omit the scale map.

## Validation

Use the RFC versions of VeRL-Omni (`c5e99261b882`), verl (`f4fb2b63`)
and vLLM-Omni (`6039984e`). The CUDA check uses Diffusers 0.43.0 and
PEFT 0.22.0. Run from the repository root with these packages importable.

```sh
python -m pytest -q tests/integrations/verl_omni/test_wan_sync.py
python -m tools.validation.models.wan_native_sync
```

The CUDA check constructs small Wan models locally and exercises the
registered classes and real bucketed IPC with a stand-in worker. It checks
one full update and three factor transfers. It does not launch Ray, run
the strict recipe, or validate the row 18 implementation.
