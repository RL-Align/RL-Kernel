# Qwen3-8B Dense paired profiles and V0->V1 weight update on one Ascend 910B

**Status: local configuration, CPU/mock validation and CPU/Gloo protocol tests only.
Not NPU-qualified.**
This first version covers single-node, single-NPU Qwen3-8B Dense with BF16 weights,
TP=1 and CP=1. PR #892 (`feat/ascend-vllm-rollout-r`) is still open and unmerged;
this branch merges its head content locally and records the exact commit in each
profile's provenance.

## Files

- `configs/integrations/orchestrators/verl/ascend/qwen3-8b-dense-tp1-cp1-native.json`
  — native P path (`production` training and rollout Attention/FFN/LogP).
- `configs/integrations/orchestrators/verl/ascend/qwen3-8b-dense-tp1-cp1-rlkernel.json`
  — RL-Kernel R path (`rl_kernel` training and rollout Attention/FFN/LogP).
- `rl_engine/integrations/orchestrators/verl/ascend_qwen3_8b.py` — schema
  validation, P-vs-R pairing invariants, entry-point resolution, launch command
  construction and the dry-run record builder.
- `rl_engine/integrations/orchestrators/verl/ascend_v0_v1.py` — V0 -> training
  update -> V1 validation harness (CPU/mock adapters by default, device-gated
  `device="npu"` path).
- `rl_engine/integrations/common/weight_update.py` — versioned update coordinator
  and barrier, request/cache epoch registry and vLLM cache fence adapter.
- `scripts/check_ascend_qwen3_8b_paired_config.py` — validation/dry-run CLI.
- `scripts/check_ascend_qwen3_8b_weight_update.py` — V0/V1 harness CLI.

The two profiles pin Qwen3-8B (`Qwen/Qwen3-8B` revision
`b968826d9c46dd6066d109eabc6255188de91218`), Ascend 910B single-node/one-device
topology (TP=1, CP=1, PP=1, DP=1, EP=1, sequence parallelism disabled), software
versions, BF16 precision with FP32 logits/logprob/accumulation, fixed batch and
sequence lengths, sampling (`temperature=1.0`, `top_p=1.0`, `top_k=-1` disabled),
seeds, data (DAPO-Math-17k pinned revision), weight-update policy and the
Attention/FFN/LogP implementation matrix. They differ only in:

- `name`, `description`, `pair.role`, `pair.counterpart`;
- `operators` (`production` vs `rl_kernel` for training and rollout);
- the launch hook/plugin wiring: `RL_KERNEL_*_CASE`, `RL_KERNEL_VLLM_INTEGRATION`,
  the R-only RL-Kernel vLLM vocab env vars, the R-only launcher/training hook
  (`custom_init_path`, #752) and rollout plugin (#892).

Every other field, including model, hardware, software pins, precision, batching,
sampling, data, update policy, paths and defaults, is identical and enforced by
the CPU tests.

## Commands

Run the local validation and dry-run record from the repository root:

```bash
PYTHONPATH=. /tmp/rlk-venv/bin/python scripts/check_ascend_qwen3_8b_paired_config.py \
  --mode validate \
  --config-dir configs/integrations/orchestrators/verl/ascend

PYTHONPATH=. /tmp/rlk-venv/bin/python scripts/check_ascend_qwen3_8b_paired_config.py \
  --mode dry-run \
  --config-dir configs/integrations/orchestrators/verl/ascend \
  --output artifacts/ascend-qwen3-8b-dry-run.json
```

The dry-run record resolves both the native and RL-Kernel entry points (including
the #752 Megatron Ascend hooks and #892 vLLM-Ascend rollout Attention/FFN/LogP
wiring), validates the actual configured entry/hook wiring, emits the planned
launch commands and environment, and leaves correctness (`compared_tokens`,
`raw_bit_mismatches`, `max_abs_dlogp`), `peak_memory`, `step_time`, runtime
`operator_provenance` and all NPU fields as explicitly untested/`null`.

The commands never emit the unverified Vime `--custom-megatron-init-path` flag.
The native path runs `verl.trainer.main_ppo`; the RL-Kernel path runs the
`rl_engine.integrations.orchestrators.verl.launch` wrapper. The RL-Kernel
profile exports
`VERL_USE_EXTERNAL_MODULES=rl_engine.integrations.orchestrators.verl.megatron_worker_init`
so verl 0.6 imports the worker hook in the driver and in every Ray worker
process; importing that module executes the #752
`initialize_from_environment` entry contract in each training worker. The
native P path explicitly strips inherited `VERL_USE_EXTERNAL_MODULES` and
`RL_KERNEL_*` variables before applying its own declared environment, so a
native child launched from a shell that previously ran RL-Kernel never loads
`megatron_worker_init`. Both profiles select
`--config-name=ppo_megatron_trainer` and emit only valid verl 0.6.0 Hydra schema
fields (`data.tokenizer` instead of `actor_rollout_ref.model.tokenizer_path`,
`actor_rollout_ref.actor.megatron.seed` instead of
`actor_rollout_ref.rollout.seed`); the pinned Qwen3-8B model/tokenizer revisions
and architecture fingerprint remain locked in the profile metadata and dry-run
record rather than a rejected Hydra key. The
launcher fails closed with explicit diagnostics when the external
verl/Megatron/Hydra/vLLM stack or hook module is missing, while dry-run
validation still works without those external packages. Rollout uses vLLM's
`vllm.general_plugins` `rl_kernel` entry point (verified against the
declared/installed metadata). Both profiles pin TP=1/CP=1/PP=1 and
`sequence_parallel=false` in the command template, accept only explicitly
allowlisted scalar Hydra `key=value` overrides (rejecting dict/list/quoted
values, nested keys, deletion (`~`), forced/add (`+`/`++`), weak (`?`) and
package overrides), and re-validate the final rendered effective command line
after all overrides are applied at validation, resolver, command construction
and execute paths. Both paths carry an explicit validated `batching.save_freq`
override (overridable with `--save-freq` on both paired paths).

The paired command templates also pin the verl 0.6.0 runtime validation fields
to positive integers consistent with the locked paired profile settings:
`actor_rollout_ref.rollout.name=vllm`,
`actor_rollout_ref.actor.ppo_mini_batch_size`,
`actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu`,
`actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu`,
`actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu`,
`critic.ppo_mini_batch_size` and `critic.ppo_micro_batch_size_per_gpu`.
They also pin `trainer.device=npu`, `trainer.nnodes=1` and
`trainer.n_gpus_per_node=1` to match the profile's declared single-node,
single-device Ascend hardware. Validation rejects any attempt to override or
omit those fields and checks profile-to-config consistency. The real Hydra
1.3.2 compose regression test composes both paired commands against a local
verl 0.6.0 checkout and calls `verl.utils.config.validate_config` directly on
each composed config (configuration validation only; no NPU execution is
claimed). Path overrides from `--paths-file` are merged before effective config
and workspace validation.

`--mode execute` is device-gated and fails closed on this CPU host: it requires a
visible Ascend NPU, the pinned verl/vLLM-Ascend/MindSpeed stack, a valid
workspace/paths and resolvable entry points. When those prerequisites are
present it builds and invokes the resolved commands with safe env/cwd handling
and records structured execution provenance; on this CPU host no end-to-end NPU
result is claimed by this commit.

## Weight-update protocol (Task 40)

`WeightUpdateCoordinator` reuses `WeightUpdateManifest`, `WeightBridge`
publish/import/acknowledge/reject/release, `TrainingStageResult.published_weight_version`
and `RolloutStageResult.weight_version`. One update proceeds as:

1. **Training publish.** After an optimizer step the training worker publishes one
   complete full-state manifest with a strictly increasing `weight_version`.
   LoRA/partial/delta metadata and layout kinds fail closed; the coordinator also
   fails closed when the full-state parameter checksums did not change from the
   previous version.
2. **Drain and fence.** For every rollout worker, `RolloutExecutor.begin_weight_update`
   rejects new requests, waits for in-flight request leases to finish (or times out
   and aborts the update), advances the cache epoch and clears the versioned KV,
   prefix and weight-derived cache registry, then invokes the configured runtime
   cache fence. `VLLMWeightUpdateCacheFence` requires explicit
   `reset_prefix_cache`, `reset_kv_cache` and `refresh_weight_cache` hooks and
   fails closed if the runtime does not expose them.
3. **Install and acknowledge.** Each worker imports the manifest, runs its install
   adapter (`in-process-reload` or `checkpoint-reload` on Ascend), acknowledges the
   exact `update_id` and `weight_version`, and returns an explicit ack. On Ascend the
   first version uses `AscendSharedMemoryTensorBridge` (full-state NPU -> CPU
   staging, then adapter copy back to the device) or `AscendLocalTensorCopyBridge`;
   `cuda-vmm`, `cuda-ipc`, RDMA and CUDA-only install adapters are rejected before
   any data moves.
4. **Activate and commit all workers.** Only after every expected rollout worker
   acknowledged the same update id and version does the coordinator activate the
   new version locally, and only after every worker successfully finalizes does it
   issue the explicit commit to all workers. A worker stays fenced in
   `finalized` state until commit, so no worker serves V1 while a peer can still
   fail finalize. Finalize and commit calls must return an explicit valid
   acknowledgement; a missing/`None` or no-op return fails closed. If a worker
   throws or fails during the commit phase after an earlier peer committed to
   V1, the coordinator rolls committed workers back to V0 when they have not
   served the new version, or quarantines every committed/inconsistent worker
   when rollback is unsafe or impossible, keeping worker serving states and the
   coordinator's active version consistent and blocking generation
   (`coordinator.is_blocked`); generation never advances to the failed version.
   Rollback return values require an explicit validated success signal (`True`,
   `{"ok": true}` or an allowed success `status`); malformed mappings such as
   `{"ok": false}` are failures. If rollback and quarantine both raise, the
   coordinator hard-blocks itself and locally force-fences every affected
   worker so no V1/V0 split serving can continue. Weight versions in
   acknowledgements, generation checks and request fences reject booleans
   explicitly (for example `weight_version=True` is not a valid V1
   acknowledgement).
   Missing, one-sided, mismatched or rejected acknowledgements, failed cache
   fences and failed installs/finalizers abort every worker, restore the
   previous version where safely possible, release the failed manifest and block
   generation.
5. **Post-write fail closed and lineage.** A failing cache reset/invalidator (a
   hook returning `False` or raising) fails closed without activating the new
   version. If a weight reload/install/activation/finalize fails after runtime
   weights may have changed, the worker is quarantined instead of allowing stale
   V0 requests on V1 weights; only an explicit `resync_weight_update()` reinstalls
   the retained committed manifest and clears quarantine. Publishing validates
   `training_result.consumed_weight_version` against the active committed
   version so a stale lineage cannot publish a divergent next version.

`RolloutExecutor.request_scope` / `begin_request(expected_weight_version=...)`
tracks in-flight requests; stale-version requests and stale cache reads/writes
raise `StaleWeightVersionError` / `StaleCacheError`. The V0 -> V1 harness exercises
this full path with two mock rollout workers, a deterministic toy model, shared
memory, the real coordinator/bridge/adapter code and a mock vLLM-Ascend engine:

```bash
PYTHONPATH=. /tmp/rlk-venv/bin/python scripts/check_ascend_qwen3_8b_weight_update.py \
  --device cpu --num-rollout-workers 2 \
  --output artifacts/ascend-qwen3-8b-v0-v1.json

# Negative fault injections must be detected and fail closed:
PYTHONPATH=. /tmp/rlk-venv/bin/python scripts/check_ascend_qwen3_8b_weight_update.py \
  --fault-injection retain-old-weights
PYTHONPATH=. /tmp/rlk-venv/bin/python scripts/check_ascend_qwen3_8b_weight_update.py \
  --fault-injection stale-kv
```

The record reports pinned metadata, per-tensor checksum changes between V0 and V1,
all worker acknowledgements, cache-fence epoch/reset evidence, before/after
trainer-vs-rollout logprob comparisons on the same inputs, generation continuation,
timings and explicit untested fields. `--device npu` fails closed on this CPU host;
when an NPU is visible it also fails closed with an explicit unsupported/missing
real-Qwen3-8B device/model-path error instead of silently running the toy model.
Zero rollout workers or an unknown device is reported as a configuration error,
not as a detected fault injection.

## Tests

```bash
PYTHONPATH=. /tmp/rlk-venv/bin/python -m pytest \
  tests/integrations/orchestrators/verl/test_ascend_qwen3_8b_paired_config.py \
  tests/integrations/orchestrators/verl/test_ascend_v0_v1_harness.py \
  tests/integrations/common/test_weight_update_barrier.py -q
```

## Current limitations

- PR #892 is open; local rollout wiring comes from its head commit
  `a061970da0dcdd0039cd98ccebf452f47d630b97`.
- Only single-node, single-device TP=1/CP=1 Dense is in scope; multi-TP/CP
  selections fail closed in validation.
- Hardware execution, vLLM-Ascend install, NPU memory/timing and end-to-end
  train/rollout logprob parity are untested pending an Ascend 910B host.
- The V0/V1 harness uses a deterministic toy model and mock vLLM-Ascend engine on
  CPU; the NPU harness path fails closed until a real Qwen3-8B device/model path
  replaces the toy model. Real vLLM-Ascend cache-reset hooks may require explicit
  callables when wired into Task 36's verl packaging.
