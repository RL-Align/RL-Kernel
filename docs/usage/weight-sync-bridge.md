# Weight Sync Bridge

The weight sync bridge moves a complete model-weight update from a training
worker to a rollout worker with an explicit version, tensor metadata, and
lifecycle state.

Think of a published update as a sealed package:

- the tensors are the package contents;
- the `WeightUpdateManifest` is the shipping label;
- `import_update(...)` opens the package on the rollout side;
- `acknowledge(...)` says the rollout worker has safely installed it;
- `reject(...)` records a failed install;
- `release(...)` lets both sides drop buffers, file descriptors, or GPU handles.

This protocol matters because rollout workers must never silently read a
half-updated model. Every update is complete, versioned, validated, and released
when it is no longer active.

## At a Glance

```mermaid
flowchart LR
    subgraph Training["Training side"]
        Model["PyTorch / DeepSpeed model"]
        Publisher["WeightPublisher"]
        Model -->|"state_dict + version"| Publisher
    end

    Publisher -->|"WeightUpdateManifest"| Manifest["Manifest\nversion, tensor metadata,\ntransport handles"]

    subgraph Transport["Bridge transport"]
        Local["local-clone"]
        Shm["shared-memory"]
        VMM["cuda-vmm"]
        IPC["cuda-ipc"]
    end

    Manifest --> Transport

    subgraph Rollout["Rollout / inference side"]
        Consumer["WeightConsumer"]
        Executor["RolloutExecutor.update_weights"]
        Runtime["vLLM / rollout runtime"]
        Consumer -->|"import tensors"| Executor
        Executor -->|"install full update"| Runtime
        Runtime -->|"success"| Ack["acknowledge"]
        Runtime -->|"failure"| Reject["reject"]
    end

    Transport --> Consumer
    Ack --> Release["release update buffers"]
    Reject --> Release
```

In plain words: the training worker does not send "some tensors" and hope the
rollout worker guesses what happened. It publishes a labeled, complete update.
The rollout worker imports that exact update, installs it, and then records
whether the install succeeded.

## When to Use It

Use the bridge when a training process publishes new weights and another runtime,
usually rollout or vLLM inference, must install those weights without restarting.

Common flows:

- local tests use `local-clone`;
- CPU cross-process smoke tests use `shared-memory`;
- same-node CUDA zero-copy uses `cuda-vmm` when supported;
- legacy PyTorch CUDA IPC uses `cuda-ipc` when the current driver/runtime can
  rebuild CUDA IPC handles;
- vLLM integration uses a request builder or install adapter on top of the same
  manifest contract.

## Core Objects

| Object | Role |
| --- | --- |
| `TensorDescriptor` | Shape, dtype, stride, byte count, device, and checksum for one tensor. |
| `WeightUpdateManifest` | Immutable public record for one complete weight update. |
| `WeightPublisher` | Training-side protocol: `publish(...)` and `release(...)`. |
| `WeightConsumer` | Rollout-side protocol: `import_update(...)`, `acknowledge(...)`, `reject(...)`, and `release(...)`. |
| `WeightInstallAdapter` | Optional adapter that installs imported tensors into a runtime such as vLLM. |
| `RolloutExecutor.update_weights(...)` | High-level rollout entry point that imports, installs, acknowledges, and activates a manifest. |

## Lifecycle

```mermaid
sequenceDiagram
    participant Train as Training worker
    participant Bridge as Weight bridge
    participant Rollout as Rollout worker

    Train->>Bridge: publish(model, weight_version=N)
    Bridge-->>Train: WeightUpdateManifest
    Train-->>Rollout: send manifest
    Rollout->>Bridge: import_update(manifest)
    Bridge-->>Rollout: tensor mapping
    Rollout->>Rollout: install tensors into runtime
    alt install succeeds
        Rollout->>Bridge: acknowledge(update_id)
    else install fails
        Rollout->>Bridge: reject(update_id, reason)
    end
    Rollout->>Bridge: release(update_id)
    Train->>Bridge: release(update_id)
```

Two rules keep the handoff safe:

1. `weight_version` must increase monotonically on the publisher.
2. A consumer should acknowledge only after the runtime has installed the full
   tensor set.

## Choose a Transport

| Transport | Best for | Copy behavior | Notes |
| --- | --- | --- | --- |
| `local-clone` | Unit tests and single-process contract checks | Copies tensors | Safest baseline. It proves version, manifest, ack, reject, and release semantics. |
| `shared-memory` | CPU tensors across local processes | Zero-copy CPU storage import | Uses Python `multiprocessing.shared_memory`. Good for realistic CPU lifecycle tests. |
| `cuda-vmm` | Same-node CUDA handoff | Zero-copy GPU aliasing | Uses CUDA VMM and POSIX file descriptor export. This is the preferred same-node CUDA zero-copy path when available. |
| `cuda-ipc` | Legacy PyTorch CUDA IPC runtimes | Zero-copy GPU aliasing when supported | Uses PyTorch `reduce_tensor` handles. Some WSL2/driver/runtime combinations reject handle rebuild with `CUDA error: invalid resource handle`; in that case use `cuda-vmm`. |

Create bridges through `make_weight_bridge(...)` when possible:

```python
from rl_engine.integrations.common.weights import make_weight_bridge

training_bridge = make_weight_bridge(
    "shared-memory",
    source_worker="trainer",
    source_rank=0,
)

rollout_bridge = make_weight_bridge(
    "shared-memory",
    source_worker="rollout",
    source_rank=0,
)
```

## Publish and Import Manually

This example uses CPU shared memory so it can run without CUDA:

```python
import torch

from rl_engine.integrations.common.weights import SharedMemoryTensorBridge

model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))

publisher = SharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
consumer = SharedMemoryTensorBridge(source_worker="rollout", source_rank=0)

manifest = publisher.publish(
    model,
    weight_version=1,
    metadata={"step": 1, "layout": {"kind": "full-state"}},
)

try:
    tensors = consumer.import_update(manifest)
    # Install tensors into the rollout runtime here.
    consumer.acknowledge(manifest.update_id)
finally:
    consumer.release(manifest.update_id)
    publisher.release(manifest.update_id)
```

The same lifecycle applies to `local-clone`, `cuda-vmm`, and `cuda-ipc`. The
transport changes how tensor storage is shared, not the public protocol.

## Use `RolloutExecutor.update_weights`

Most rollout code should not call `import_update(...)` directly. Use
`RolloutExecutor.update_weights(...)` so import, optional runtime install,
acknowledgement, active-version tracking, and old-update release happen in one
place.

```python
import torch

from rl_engine.integrations.common.weights import SharedMemoryTensorBridge
from rl_engine.integrations.engines.rollout.interface import RolloutExecutor

model = torch.nn.Linear(4, 4)
publisher = SharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
manifest = publisher.publish(model, weight_version=7)

rollout_bridge = SharedMemoryTensorBridge(source_worker="rollout", source_rank=0)
rollout = RolloutExecutor(weight_bridge=rollout_bridge)

try:
    imported = rollout.update_weights(manifest)
    assert rollout.active_weight_version == 7
    assert set(imported) == set(model.state_dict())
finally:
    rollout.release_weights()
    publisher.release(manifest.update_id)
```

If installation fails, `RolloutExecutor` rejects the update and keeps the
previous active version.

## vLLM Hot-Weight Update

vLLM does not accept a raw manifest object. It expects a runtime-specific request
shape. RL-Kernel provides adapters so the bridge lifecycle stays the same while
vLLM receives the format it expects.

For vLLM IPC:

```python
from rl_engine.integrations.common.weights import VLLMIPCWeightUpdateRequestBuilder

builder = VLLMIPCWeightUpdateRequestBuilder(is_checkpoint_format=False)
request = builder(manifest, imported_cuda_tensors)
llm.init_weight_transfer_engine({"init_info": {}})
llm.update_weights(request)
builder.release(manifest.update_id)
```

For vLLM CUDA VMM external storage, use
`VLLMCUDAVMMExternalStorageAdapter` when the rollout worker can install external
CUDA storage aliases in-process.

The important idea is the same in both paths: keep the publisher-side tensors
alive until vLLM finishes the update, then release the update id.

## CUDA Notes

`cuda-vmm` and `cuda-ipc` are both same-node CUDA transports, but they depend on
different CUDA runtime capabilities.

Use `cuda-vmm` when you need the production-oriented same-node zero-copy path and
the platform supports CUDA VMM export/import.

Use `cuda-ipc` only after validating the runtime. PyTorch CUDA IPC handle rebuild
can fail on some WSL2 or driver combinations with:

```text
CUDA error: invalid resource handle
```

That error means PyTorch could not reopen the CUDA IPC memory handle in the
consumer process. It is a runtime capability blocker, not a manifest validation
failure. The benchmark reports this as `blocked` instead of pretending the
transport succeeded.

## Benchmark and Smoke Tests

Run the local protocol smoke:

```bash
python benchmarks/e2e/benchmark_weight_sync_bridge.py --smoke --mode local
python benchmarks/e2e/benchmark_weight_sync_bridge.py --smoke --mode shared-memory
```

Run CUDA transport probes when CUDA is available:

```bash
python benchmarks/e2e/benchmark_weight_sync_bridge.py --smoke --mode cuda-vmm
python benchmarks/e2e/benchmark_weight_sync_bridge.py --smoke --mode cuda-ipc
```

Run rollout and vLLM paths:

```bash
python benchmarks/e2e/benchmark_weight_sync_bridge.py --smoke --mode rollout-update
```

Install the vLLM extra before running the vLLM benchmark modes:

```bash
pip install -e ".[vllm]"
python benchmarks/e2e/benchmark_weight_sync_bridge.py --mode vllm-cuda-ipc-hot-update --model /path/to/model
python benchmarks/e2e/benchmark_weight_sync_bridge.py --mode vllm-cuda-vmm-external-storage --model /path/to/model
```

The benchmark prints one JSON row with:

- transport mode;
- status: `pass` or `blocked`;
- publish/import/ack/release timing;
- tensor count and byte count;
- active weight version;
- environment notes and precise blocker messages.

## Troubleshooting

| Symptom | What it usually means | What to do |
| --- | --- | --- |
| `weight_version must increase monotonically` | The publisher reused an old version. | Increment the version after every completed training step. |
| `cannot acknowledge update before import_update succeeds` | The consumer acknowledged without importing. | Call `import_update(...)`, install tensors, then acknowledge. |
| `tensor checksum mismatch` | The manifest metadata does not match imported tensor contents. | Treat the update as corrupt or stale and reject it. |
| `CUDA IPC handle reconstruction failed` | Legacy CUDA IPC is not working in this runtime. | Use `cuda-vmm` for same-node CUDA zero-copy, or run CUDA IPC on a validated runtime. |
| `multi-node/RDMA weight transport is not implemented` | The bridge only supports same-node layouts today. | Publish a gathered full-state update on one node, or add a dedicated RDMA/NCCL transport. |

## Production Checklist

Before promoting a new weight handoff path:

- run unit tests for manifest validation and lifecycle state transitions;
- run the benchmark mode for the selected transport;
- prove the rollout runtime installs the full tensor set before acknowledgement;
- keep publisher tensors and handles alive until consumers finish;
- record blocked runtime capabilities explicitly instead of falling back silently;
- release both publisher and consumer update ids during shutdown.

## Strict Weight-Sync Identity

The strict path implements RFC #501 WS2 `weight_sync_identity`. It accepts
trainer and rollout TP sizes of 1, 2, 4, or 8 on one node. The coordinator
validates the logical schema, hashes the trainer shards in canonical order,
and publishes a rank-specific bundle through the existing bridge. A shared
`logical_sync_id` identifies the logical update across both TP groups. Each
rollout rank gets its own `WeightUpdateManifest.update_id` and a
`tp-sharded` layout that identifies its target rank.

Use `CrossTPWeightSyncCoordinator.publish` when the trainer shard mappings
are already available to one process. Use `publish_distributed` when each
trainer process owns its local shards. All trainer ranks call it on the same
Gloo process group with a finite timeout. Group rank 0 supplies one publisher
per rollout rank and returns the manifests for delivery to the rollout group.
The coordinator reads each trainer tensor once. It gathers one logical
tensor, hashes it, and cuts every rollout rank's shard from the same bytes
before reading the next tensor, so the published identity covers exactly the
bytes handed to the bridges. Because each bridge publishes a complete
per-consumer state dict, the trainer group leader holds all target bundles
until they are published: one logical copy of the model, spread over the
target devices. Nothing is published until every tensor is read and the
identity, including the frozen-base pin, is checked. If a later target's
publication fails, the coordinator retracts the handles it already published.
`retract_publication` reopens the weight version on a bridge only for its
newest, never-imported handle, so the same logical update can be retried
while a completed version is still refused. Set
`target_devices` to the publisher's CUDA device for CUDA VMM or CUDA IPC.
The shared-memory bridge publishes CPU tensors, which the rollout adapter can
copy to its rank's CUDA device.

### Canonical bytes and unmerged LoRA

The v1 hash uses SHA-256 of compact, ASCII JSON with sorted object keys.
Each logical tensor record contains `name`, `dtype`, `shape`, and
`sha256`. Records are sorted by name. The dtype string omits the
`torch.` prefix. Replicated tensors compare whole-shard digests across
replicas. Column shards stream raw bytes in rank order. Row shards stream raw
bytes across ranks for each logical row. KV-head replica groups compare
digests, then contribute the raw bytes of one copy per logical head. The
verifier uses a per-rank digest audit when the group leader collects raw
shards. The result is independent of the physical TP size.

`base_weight_hash` covers the base records. In unmerged mode,
`lora_weight_hash` covers separate `lora_A.weight` and `lora_B.weight`
records and adapter metadata sorted by target. Each adapter records its
target, rank, and `alpha_ieee754_le_hex`, the hex encoding of a little-endian
float64. Column and KV-parallel projections replicate A and shard B with
the base projection's rule. Row-parallel projections shard A across input
columns and replicate B. With `lora_mode="none"`, `lora_weight_hash` is JSON
`null`. The top-level `weight_sync_hash` covers the version
`weight-sync-identity-v1`, the base hash, the LoRA mode, and the LoRA hash.

Supply `pinned_base_weight_hash` from a verified initial base checkpoint
when starting with an unmerged update. A verifier can also pin the first
successfully activated full base update. Frozen-base mode requires each
subsequent unmerged update to match both the trainer's expected base hash and
this independent pin.

### Rollout install and sampling

Pass a `WeightSyncIdentityVerifier` and a `StrictWeightInstallAdapter` to
`RolloutExecutor`. Each rank in the configured rollout group calls
`update_weights` with its own manifest for the same logical update.
The adapter's `readback_installed_lora_adapters()` reports the unmerged LoRA
adapters that inference applies, one mapping per adapter with exactly
`target`, `rank`, and `scaling`, the multiplier applied to `B @ A`. Tensor
bytes alone do not determine an adapter's contribution, so unmerged updates
require this readback. The verifier compares the targets and ranks and
compares `scaling` with `alpha / rank` as float64 bits. Other scaling rules,
such as rsLoRA, are rejected. For a base-only update the readback, when
present, must report no adapters.
The adapter's `readback_installed_tensors()` returns the actual parameters
used by inference, including the staged parameters while a candidate is
being verified. Every rank validates the manifest identity and recomputes
identity from its readback before the executor activates the update.

| Adapter mode | After unanimous verification | If any rank rejects the candidate |
| --- | --- | --- |
| Atomic staging | `commit_staged(update_id)` activates the verified buffer. | `abort_staged(update_id)` discards the candidate. The previous verified version remains available to sampling. |
| In-place installation | The verified update clears the sampling guard. | All executors block sampling, retain the previous version number, and record the failed rank-local handle as `tainted_update_id`. A fresh verified update clears the guard. |

Acknowledgement has two collective steps. Every rank first runs the bridge's
`prepare_acknowledgement` checks before an atomic adapter commits. Each rank
sets `acknowledge_attempted` before calling `acknowledge`. If that collective
fails, every rank that attempted the call uses `revoke_acknowledgement`,
including a rank whose call advanced the bridge and then raised. This restores
the previous active bridge state and marks the candidate rejected. A strict
bridge must support both preparation and revocation.

A strict shard is never a complete update. An executor without a verifier
rejects any manifest with strict identity metadata or a `tp-sharded` layout.
A bridge that holds the original publication record rejects a strict
manifest whose metadata differs from the published metadata in any key.

If a commit hook or acknowledgement fails after a swap has started, sampling
stays blocked until recovery. Applications with their own sampling entry
point must call `assert_sampling_allowed()` and coordinate sampling with
installation.

After strict activation, the executor logs and queues any failed release of a
superseded update and returns the imported weights. `pending_weight_releases`
lists the local update IDs, and `weight_release_errors` reports the latest
error for each ID. The next strict activation and `release_weights()` retry
queued releases. Call `flush_pending_weight_releases()` to retry explicitly
and get the IDs still pending. A publisher must keep its transport storage
alive until rollout consumers release their handles.

Successful activation records `weight_sync_provenance` on the executor. It
contains the workload and logical sync IDs, rank-local update ID, weight
version, base and LoRA hashes, LoRA mode, logical sync hash, trainer and
rollout TP, canonical TP, local rank, transport, readback and rank-agreement
flags, final-norm source and shard digest, and the fallback flag.

### Muse-Glimmer-30B policy

Use `reload_final_norm_from_hf` and `make_muse_glimmer_weight_sync_policy`
from `rl_engine.models.muse_glimmer.weight_sync` on both sides. The policy
uses the pinned #558 text schema and canonical TP8. Its vocabulary tensors
hash only the 202,048 real rows. All 704 padding rows through row 202,751
must have zero bytes, including the sign bits of BF16 zeros. K and V each
have two logical KV heads. TP1 stores both, TP2 stores one per rank, and
TP4 and TP8 replicate each head across contiguous groups of two and four
ranks, respectively.

The final norm `model.language_model.norm.weight` must match the original
BF16 bytes. The HF reload verifies the pinned config and index digests, then
verifies the digest of the shard containing the norm. It reads the
safetensors header and payload with the Python standard library. Synthetic
checkpoints must use `require_pinned_checkpoint=False` and provide their
own `expected_shard_sha256`. The resulting provenance identifies a pinned
checkpoint or a fixture. The model policy rejects the fused projection names
`qkv_proj`, `qkvg_proj`, `linear_qkv`, `gate_up_proj`, and `linear_fc1`
during publication, import, and installed-parameter readback.

Muse-Glimmer-1.5-30B uses the same text schema and policy. Pass
`manifest=load_manifest(variant="1.5")` to both functions on both sides; the
default is Muse-Glimmer-30B. The policy carries the manifest's `workload_id`,
and a pinned final norm must come from one of that manifest's shards.

| Invalid input or state | Strict outcome |
| --- | --- |
| One changed bit in an installed rank-local parameter or the transport buffer | All rollout ranks reject. Atomic staging discards the candidate, and in-place installation blocks sampling. |
| Frozen base drift with self-consistent publisher hashes | The verifier rejects against the independent base pin. |
| Wrong HF checkpoint or altered shard | The loader raises `MuseGlimmerWorkloadError`. |
| Trainer and rollout on different Muse Glimmer variants | The verifier rejects the publication's `workload_id` and, for pinned checkpoints, its final-norm shard digest. |
| Final norm stored as `w - 1` or changed by a BF16 `(w - 1) + 1` round trip | Exact BF16 word comparison rejects the update. |
| Merged LoRA, missing A/B partner, shape drift, or missing adapter scale | The strict LoRA contract rejects the update. |
| Installed LoRA target, rank, or scaling differs from the trainer's, with identical tensors | The verifier rejects the readback adapter configuration. |
| Strict identity metadata dropped or edited in transit | The executor or bridge rejects the manifest. |
| One rank fails to acknowledge | Every rank that attempted acknowledgement revokes it, restoring the previous bridge state. |
| One target publication fails | Published handles are retracted, and the same version can be retried. |
| Fused projections | The model policy rejects the tensor names. |
| Norm or KV-head replica divergence | The rollout group rejects on digest disagreement. |
| Nonzero vocab padding bytes | The shard validator raises `WeightManifestValidationError`. |
| Missing rank or mismatched logical sync ID or version | The rollout group rejects or fails closed on the configured collective timeout. |
| Sampling while poisoned | The executor raises `WeightUpdateRejectedError` until a verified sync succeeds. |

### Validation commands

Run these from the repository root. Set up a node-local temporary directory
in each test job before running the commands.

```bash
run_dir=$(mktemp -d /tmp/weight-sync-identity.XXXXXX)
trap 'rm -rf -- "$run_dir"' EXIT
export TMPDIR="$run_dir" XDG_CACHE_HOME="$run_dir" PYTHONDONTWRITEBYTECODE=1

CUDA_VISIBLE_DEVICES="" python -m pytest -v -rs -p no:cacheprovider \
  --basetemp "$run_dir/cpu" \
  tests/integrations/common/test_weight_sync_bridge.py \
  tests/integrations/common/test_weight_sync_identity.py \
  tests/models/muse_glimmer/test_museglimmer_fingerprint.py \
  tests/models/muse_glimmer/test_weight_sync_identity.py

# Run with one visible CUDA GPU.
python -m pytest -v -rs -p no:cacheprovider --basetemp "$run_dir/single-gpu" \
  tests/integrations/common/test_weight_sync_bridge.py \
  tests/integrations/common/test_weight_sync_identity.py \
  tests/models/muse_glimmer/test_weight_sync_identity.py

# Run with at least two visible CUDA GPUs on the same node.
python -m pytest -v -rs -p no:cacheprovider --basetemp "$run_dir/multi-gpu" \
  tests/models/muse_glimmer/test_weight_sync_identity.py -m multi_gpu
```

Two CUDA GPUs exercise TP1→TP2, TP2→TP2, and TP2→TP1. TP4→TP2 requires
four CUDA GPUs. The CPU fixture exercises every TP pairing, including TP8,
through simulated shards.
