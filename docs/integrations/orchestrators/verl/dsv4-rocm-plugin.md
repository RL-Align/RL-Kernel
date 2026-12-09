# Native DSV4 ROCm verl Engine Plugin

This opt-in integration targets **RL-Kernel dsv4-rocm**, official verl, and the
original vLLM AMD model. It supplies an EngineRegistry backend, operator binding,
versioned named-tensor weight transport, real parameter readback, and installable
Hydra configuration. It does not require `verl.experimental.rl_kernel`.

**The full original 43-layer M2F/M4 workloads remain BLOCKED.** CPU tests qualify
the integration contracts only. GPU kernels, HIP IPC, hybrid capacity, runtime
placement and 20-step GRPO acceptance have not run. This change is not a
production-ready full-model launcher. The original AMD Recipe and diagnostic
execution paths are unchanged.

## Architecture and entry points

```text
official verl.trainer.main_ppo / V1 sync trainer
  model.external_lib -> orchestrators.verl.plugin
    EngineRegistry(language_model, rlk_dsv4_rocm)
      DSV4ROCmEngine -> existing RLKNativeMegatronEngine
        native MCore model, optimizer, loss ABI and PP/EP schedule
        actor_bindings -> existing ROCm kernels
        logical tokens / declared right padding / raw policy logprobs
        distributed_export -> weight_stream
  official hybrid ActorRolloutRefWorker / naive checkpoint manager
    official BucketedWeightSender -> ZMQ + HIP IPC (or official SHM mode)
      DSV4ROCmWorkerExtension -> WeightTransaction
        original-name vLLM load_weights -> actual local parameter readback
```

The Actor config retains `strategy: megatron`, so official scheduling and config
selection remain native. Its nested engine selects `rlk_dsv4_rocm`. The Plugin
inherits optimizer construction and version updates from the existing engine;
it does not introduce a Trainer or ActorWorker. Native successful optimizer steps
advance the P1 version once. A failing native optimizer step leaves P1 unavailable
and does not acknowledge a new version. The supported strict recipe uses one
optimizer step per sync; skipped or multiple versions fail at the receiving guard.

`worker_cls` handles original quantized loading, ROCm operator binding and
level-one sleep. `worker_extension_cls` subclasses the actual pinned
`vLLMColocateWorkerExtension`. vLLM dynamically adds that extension to the worker
bases; the worker and extension introduce no colliding public methods. The
extension overrides the audited signature
`update_weights_from_ipc(peft_config=None, base_sync_done=False, use_shm=False)`.
vLLM retains scheduling, request draining, KV allocation and cache reset.

The ROCm model comes from vLLM's own registry. This is distinct from CUDA's
custom vLLM Model Plugin, and from the verl **Engine Plugin** provided here.

## Versions and lifecycle

See [sources.lock.json](../../../../examples/dsv4_rocm/sources.lock.json).

| Component | Audited source / evidence |
| --- | --- |
| RL-Kernel | Base `7c307333`; current change belongs only on `dsv4-rocm` |
| Official verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e`, the official upstream base of Fork PR #1 |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0`; record actual distribution version on AMD |
| Transformers | `5.13.1`, matching RL-Kernel's existing dependency |
| Historical torch / Triton / AITER | `2.13.0+rocm10.0.0` / `3.8.0+git669b31ac` / `0.1.29`; historical image evidence, not Plugin GPU qualification |
| Bridge / TE | Existing native adapters target Bridge 0.7; historical TE `2.21.0.dev0`. Actual AMD package/build identities are still required |
| Driver / ROCm runtime / RCCL | Not observable on this CPU host. Capture actual host/runtime/library builds on every AMD node; do not infer these from a torch wheel suffix |
| Checkpoint | Original packed FP4/FP8 safetensors and scales; full sharded import is blocked |

The official #9033 base (`71f27361`) was also inspected. It has moved the vLLM
modules from `vllm_rollout` to `vllm`. This implementation deliberately supports
the audited immutable pin rather than guessing relocated or changed interfaces.
It does not claim compatibility with arbitrary current verl or vLLM versions.

The main config uses **V1 synchronous training**, `hybrid_engine: true`,
`checkpoint_engine.backend: naive`. `rollout.mode: async` names the official
asynchronous serving API; it does not select asynchronous training. Standalone
disaggregated rollout, colocate_async/separate_async trainers, delta transports,
MTP, LoRA and resume are not qualified here.

Sleep is always level one because frozen packed base weights are not resent.
The official server continues to own wake-up and KV/prefix-cache resets. The
Worker permits vLLM's dummy profiling before initial sync, then closes real
forward admission until checkpoint/version-zero verification succeeds.

**Capacity limitation:** official Megatron offload handles DDP parameter storage
and frozen Parameters, but not RLK's registered packed code/scale buffers.
Those buffers can remain resident. No full-model phase-reuse or memory-capacity
claim is made, and the full-model launcher refuses execution.

## Training scope and ownership

The original importer replaces FP8 projections with `CheckpointFP8Linear`/group
modules storing codes and scales as buffers. Routed FP4 experts use packed
buffers with `base_only` expert training. Their codes/scales are frozen.
There are no inserted LoRA adapters. Native BF16/FP32 embedding/head, norms,
mHC, routers and compressor Parameters retain the existing `requires_grad`
decisions. Some routing metadata are nontrainable buffers but still exported.
This is neither a LoRA nor a full-parameter RL claim.

`validate_trainable_export` checks actual live `requires_grad` Parameters against
the names present in `_rlk_checkpoint_export` and their original Parameter map.
`validate_optimizer_coverage` checks native optimizer groups, low-precision
source groups and chained optimizers, including FP32 masters' original sources.
Missing trainable state fails instead of disappearing from weight sync.
Packed frozen buffers are independently loaded on both engines and covered by
the original checkpoint file identity, not repeatedly re-quantized or exported.

`distributed_export` gathers descriptors rather than full pickled weights.
Each rank reports actual PP, dense-DP, EP and expert-DP coordinates. Under the
native TP=CP=ETP=1 layout, `ep=dp % EP` and `expert_dp=dp // EP` must match the
actual MCore rank order. Other orders fail; they do not receive a guessed map.

- A name belongs to exactly one PP stage, as established by the existing
  checkpoint stage loader. Duplicate PP ownership fails.
- Dense names must exist on all dense-DP ranks of that stage with identical
  shape, dtype and SHA256.
- Routed expert names exist only on the ranks owning the contiguous original
  expert interval, replicated across expert DP. Different EP manifests are
  expected; complete rank manifests are not compared for equality.
- One deterministic owner broadcasts each name in sorted order. All Actor
  ranks consume the complete export, one original-dtype tensor at a time, even
  when only local ranks feed particular rollout engines. This uses the Actor
  WORLD group and therefore requires WORLD=PP×dense-DP and TP=CP=1.

The generic ownership planner has synthetic EP-shard CPU tests. This does not
enable EP8 training: the existing native packed loader/dispatcher still admits
only EP1 or EP4 with PP2, dense DP4 and expert DP1.

## Weight synchronization

1. Both engines hash original safetensors files, index metadata and config.
   Hashes include frozen quantized weights/scales. Paths are not part of the
   identity, so equivalent installed paths work on different hosts.
2. The Actor restores its native parameter storage to GPU before exporting,
   matching the official exporter after automatic CPU offload. Ownership and
   per-tensor descriptors are agreed before any tensor broadcast.
3. A uint8 JSON header contains schema, exact weight version, checkpoint SHA256
   and the full exported manifest. Ordinary tensors follow, then an explicit
   count/version trailer. These are ordinary named tensors to the unmodified
   official bucket sender, not a new socket protocol or IPC-handle format.
4. The extension holds one P1 scope across every bucket. Version zero compares
   current rollout bytes without loading over a different original checkpoint.
   Later syncs must be exactly v+1 and preserve the initial manifest name set.
5. Every received tensor is checked for name, duplication, shape, dtype and
   SHA256. Nonlocal PP tensors are checked before the explicit ownership filter.
   Local tensors go through the actual vLLM mapper/loader, including compressor
   fused slices and supported TP vocabulary/sink partitions.
6. `verify_loaded_update` reads live module storage and checks actual loader
   names, local bytes and ownership. Receipts include previous/current hashes
   and whether bytes changed. The receiver retains descriptors only, so no
   borrowed IPC buffer view survives the callback.
7. The standard receiver synchronizes/releases its bucket before the final ACK;
   the extension acknowledges a version only after the complete stream and
   readback succeed. Failure leaves real forward admission closed. Original
   file-based diagnostic code remains independent.
8. `rlk_weight_readback` can be invoked through vLLM collective RPC to re-read
   current storage and compare it to the last IPC receipt. AMD acceptance must
   collect receipts from **every** engine/PP/TP worker, with actual identities.

Official ZMQ/HIP IPC is host-local. Cross-node Actor reconstruction uses native
torch collectives; each colocated rank then sends to its local rollout worker.
The code does not use local IPC handles as an inter-node transport. Official
SHM mode can be passed through unchanged; it requires a bucket large enough for
each individual tensor. The Plugin does not silently switch the configured
transport to compensate for an unsupported HIP build. GPU IPC and its failure
lifecycle still need qualification on the pinned ROCm image.

## Configuration and inspection

The six YAML files provide model_engine, engine, actor, ref, inactive critic and
the GRPO primary config. Both wheel and sdist include them and the ten JSON
profiles. Reference uses the same native language backend with forward_only;
GRPO disables reference KL and Critic construction. There is no registered DSV4
value-model backend. Hydra resolves official groups through its package search
path, with no edits to verl configuration files.

In an environment already built from the locked dependencies:

```bash
python -m pip install --no-deps 'verl @ git+https://github.com/verl-project/verl.git@cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e'
python -m pip install -e '.[verl-rocm]'

export CHECKPOINT=/shared/models/DeepSeek-V4-Flash
export TRAIN_DATA=/shared/data/dapo-train.parquet
export VALIDATION_DATA=/shared/data/dapo-val.parquet
PROFILE=M2F-1 bash examples/dsv4_rocm/run_grpo_plugin.sh --dry-run
```

Inspection prints an exact Hydra command, original split, rank maps and blocker
list. Without `--dry-run`, the launcher exits **2 (BLOCKED)**. Do not bypass this
guard and report its planned command as a tested full-model launcher. No node
IP, RCCL NIC, checkpoint/data path or physical GPU assignment is invented.

| Profiles | Actor TP/PP/EP | Dense DP / expert DP | Rollout TP / engines | Status |
| --- | --- | --- | --- | --- |
| M2F-1/2 | 1/2/8 | 8/1 | 8/2, 4/4 | BLOCKED |
| M2F-3 | 1/2/4 | 8/2 | 8/2 | BLOCKED |
| M2F-4/5 | 1/2/8 | 8/1 | 8/2; cross-node TP or EP | BLOCKED |
| M4-1/2 | 1/4/8 | 8/1 | 8/4, 4/8 | BLOCKED |
| M4-3 | 1/4/4 | 8/2 | 8/4 | BLOCKED |
| M4-4/5 | 1/4/8 | 8/1 | 8/4; cross-node TP or EP | BLOCKED |

M2F uses 2×8 GPUs with 22/21 original layers; M4 uses 4×8 with 11/11/11/10.
Rollout PP=EP=DP=1 **per independent engine**; engine count is not the internal
DP dimension. Cases 1–3 in each family are required; cases 4–5 are extensions.
All full-model cases also require sharded original import on Actor and rollout
projection loaders, EP8 or expert-DP2/PP4 support, exact runtime physical-map
attestation and compatible packed-buffer residency management.

## Validation and AMD handoff

See [the audit](dsv4-rocm-plugin-audit.md) for every Fork PR/file decision, and
[the local validation report](dsv4-rocm-plugin-validation.md) for actual results.

New tests exercise registration/import boundaries with explicit GPU dependency
doubles; an optional pristine official checkout supplies the real EngineRegistry
module and Hydra configuration tree. CPU/Gloo tests use real four-process
transfers. The upstream bucket test uses its real two-process ZMQ/SHM transport
with CPU device services and a documented macOS SHM-name adapter. It is not HIP
IPC or real MCore/vLLM model import evidence.

Before GPU qualification, AMD must resolve the BLOCKED implementation/capacity
items, then run every required M2F/M4 profile in the locked image. Retain actual
source/image/driver/runtime manifests, ordered rank and communicator receipts,
Checkpoint/tokenizer/data hashes, complete Actor export and per-worker rollout
readbacks. Require three effective native GRPO qualification updates, then the
Recipe's five warmups and twenty measured steps. Each measured step must have
zero finite FP32 raw-logprob bit mismatches and mean absolute difference zero,
correct versions, nonzero advantages/gradients, changed trainable weights,
finite loss/rewards, and complete IPC/readback evidence. Compare frozen-input
cross-configuration results against each family's case 1 separately from
independent training trajectories. Report logical throughput, step/phase/sync
times, peak HBM and RCCL communication against a same-environment Fork baseline.

No GPU, E2E, performance improvement or full-model support is certified by the
CPU-only results in this change.
