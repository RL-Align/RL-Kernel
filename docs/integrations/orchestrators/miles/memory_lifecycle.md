# Miles memory lifecycle

Task 54 adds a CPU-testable contract for memory residency and phase-buffer ownership
across training, weight transfer, and rollout. The report records the order of control
operations and leaves hardware measurements empty until a separate device validation.

## Control flow

Use `ShardingLayoutSpec` to validate each engine's parallel layout. Training MoE with
tensor parallelism greater than one requires sequence parallelism. Attention TP may
shard KV heads and GDN value heads when each head count divides evenly by TP. Expert
parallelism determines expert placement. For replication or a custom layout, declare
`replicated` or `explicit_per_rank` and provide the actual placement in the engine.

Create an `EngineOffloadPolicy` per rollout engine using physical device identities,
qualified by node when device indices can repeat. The overlap with training devices
determines whether that engine needs SGLang memory saving. Initialize NCCL with
`NCCL_GRAPH_REGISTER=0` before creating groups for an offloading engine with CUDA
graphs. The controls validate the environment but do not modify it.

The controller calls `execute_colocated_swap_cycle` with a lifecycle, backend
implementations, and train and transfer callbacks. Keep rollout admission closed
from the idle check through the swap. If rollout is busy at entry, the lifecycle
and pool remain available for retry. In GPU peak mode, the entry sequence is
KV and graph eviction → train wake → rollout weight eviction. SGLang 0.5.22 pauses KV
before its internal flush, so the release wrapper checks idle, flushes explicitly,
synchronizes, releases the requested tags, and synchronizes again. `kv_cache` includes
SGLang's MambaPool recurrent and convolution state. Miles `train.py` always
requests `cuda_graph` for non-interleaved rollout offload. This adapter selects
`cuda_graph` when CUDA graphs are enabled or the policy includes KV eviction.
Weights-only offload with graphs disabled skips the graph tag.

Training tracks `default`, `grad_buffer`, and `param_buffer` separately. LoRA pauses
gradients before default and restores them in reverse order. A DDP gradient storage
reload clears the gradients and records `zeroed_on_reload`. Any intentional discard
requires `discard_grads=True` after gradient synchronization completes. With
rematerialization, keep `param_buffer` resident during sleep for the weight update and
pause it after transfer. Supply the parameter inventory and, when available, its
independent name manifest before waking. FP32, frozen parameters, and expert biases
require extras backups. Precision-aware wake-up uses the HDO copy-back path and
requires CPU optimizer offload. Rematerialization requires CPU training offload
and excludes LoRA.

After reloading the training process groups, the rematerialization backend writes
back masters with `replay_hdo_copy_back()` or `copy_main_params_to_model_params()`.
It then runs `sync_rematerialized_params()`, which must call
`start_param_sync(force_sync=True)` on every model chunk, and
`restore_rematerialize_extras()` to copy the pinned backups into their tensors.
`device_sync()` completes these copies before the controller marks the parameters
resident.

An asleep actor borrows process groups for the update and tears them down on exit.
If reload fails, the backend owns cleanup of any groups it partially created.
Reconnect and export run inside TMS disable. Ordinary asleep exports temporarily
restore the full TMS region, and LoRA restores the default region. The wrapper pauses
these regions again after synchronization succeeds. If synchronization fails, the
lifecycle is terminal, the lease is retired, and potentially referenced storage
remains mapped for the backend to drain. The current train controls bind CPU offload.

## Lease and callback contract

Register each physical allocation under one stable ID in a `PhaseBufferPool`. Use
`reusable_across_phases=True` for an allocation shared across phase boundaries. The
pool permits concurrent readers of one generation and rejects concurrent writes,
stale or foreign handles, and accesses to evicted storage. Serialize control-loop
calls for a lifecycle. Consumer acknowledgements can arrive concurrently.

For IPC, configure a barrier-gated descriptor with every consumer rank. The transfer
callback receives the staging lease and records an acknowledgement only after each
consumer has finished referencing the allocation. Backend methods must raise if the
operation fails. The wrapper waits for producer device synchronization, requires
all acknowledgements, executes the exact group barrier, and then releases the lease.
An exception retires affected leases and blocks new acquisition in that pool. The
backend still owns physical storage and must keep it alive until its consumers have
drained. The first exception, cleanup events, and retirement remain inspectable.

A checkpoint reader and chunked CPU optimizer reuse cannot share pinned optimizer
state. The offload policy rejects the conflicting configuration, and an active
asynchronous checkpoint blocks optimizer entry and new CPU optimizer-state leases.

## Evidence

`sm.evidence().to_dict()` returns JSON-ready phase transitions, residency events, guard
results, per-engine offload decisions, rematerialization coverage, and lease counters.
The device and host component maps use the same names as the capacity planner.
Training and rollout rows expose the planner's `train_phase` and `rollout_phase` window
names while retaining the finer phase names as dictionary keys. Swap and update
rows keep their own lifecycle window names.

The status is always `simulated`. Unavailable allocated, reserved, and host byte
peaks and D2H, H2D, offload, onload, and synchronization timings are JSON `null`.
`record_window_metrics` accepts explicitly synthetic values and keeps a per-phase
maximum for each provided field. Transition durations describe time spent in the
previous controller phase. Actual H100 device peaks, pinned host peaks, transfer
times, and SGLang cache restoration remain pending hardware validation.
