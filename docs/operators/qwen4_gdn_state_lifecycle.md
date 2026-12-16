# QW4-19: initial GDN state lifecycle oracle

Status: H100-validated eager cache adapter and ownership session, December 14, 2026. This does not complete
QW4-19, install a vLLM plugin, or qualify a CUDA runtime.

The eager copy/session tests have now run on H100 with CUDA; the CPU-only milestones
below are historical. Full vLLM runtime integration and strict numerical-kernel
handoff are still outside this result. See the latest GPU evidence section below.

## Latest GPU evidence

On NVIDIA H100 80GB HBM3 with PyTorch 2.8.0+cu129 and CUDA runtime 12.9:

- Final correctness run: **158 passed, zero skipped**.
- Final Compute Sanitizer memcheck: **158 passed, zero skipped, zero memory errors**.
- 24 overhead comparisons cover fork/reset, SD/DS, FP32/BF16 and batches 1/16/128.
- Removing redundant conversions, slot uploads and clones from physical prefix
  copies reduced measured median wall latency by **28.4%–46.4%** versus the initial
  adapter. It remains slower than direct PyTorch copies with precomputed indices.
- Exact source hashes were checked against the local implementation after retrieving
  the logs. The expected empty-graph warning comes from rejecting graph capture;
  graph support is not claimed.

See the [H100 report and raw evidence](../../reports/qw4-19/h100-2026-12-14/README.md).
These runs validate the eager copy/session layer, not a production vLLM scheduler
hook or GPU strict prefill/decode arithmetic. The external interface agreement
remains pending. Historical CPU and pre-GPU handoff notes below explain scope
and reproduce the path to this milestone.

## Dependencies checked

- [Issue #923](https://github.com/RL-Align/RL-Kernel/issues/923) assigns CUDA
  QW4-19 to JLiu4Coding. The maintainer asks for agreement with fusheng-ji on
  QW4-17's state layout before either PR lands.
- [QW4-17 / PR #1023](https://github.com/RL-Align/RL-Kernel/pull/1023), inspected
  at `190fbb99cf2963c62d58ba91a94962f2c202af86`, adds
  `gated_delta_rule_decode_`: one token per request, in-place recurrent-state
  update, using #919's canonical prefill kernel. Its logical bank is
  `[slots, HV, V, K]`, contiguous, FP32 or BF16. Default Qwen4 state is FP32;
  BF16 is a distinct explicit profile, rounding after each token.
- [QW4-14 / PR #1022](https://github.com/RL-Align/RL-Kernel/pull/1022), inspected
  at `2b2def8757cd7ccdb57878e9113ffde3a3b0e62d`, uses convolution history
  `[slots, qkv_channels, W-1]`, oldest first, with explicit channel-layout conversion.
  Qwen4 TP1 has 8192 q|k|v channels and W=4, hence three history values per channel.
- QW4-16 supplies chunked prefill. Neither its merge nor QW4-18 backward is
  required to test lifecycle semantics with existing CPU forward references.
- The linked [QW4-10 reply](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7516528513)
  confirms QW4-11's hash interface; it is not a GDN cache contract or dependency.

After deepening the shallow history, the prototype base was fast-forwarded to
staging `d2ee3873cb29f2e81bc2f9858b3d3003367e96b2`, preserving the local
prototype files. QW4-11 and QW4-18 worktrees are unchanged.

## Pinned vLLM source audit

Source-only inspection of vLLM v0.33.0, revision
`3a4d82f569a9f57054ba81633e9b6c73b34b51fe` (not a runtime validation):

- [mamba_utils.py](https://github.com/vllm-project/vllm/blob/3a4d82f569a9f57054ba81633e9b6c73b34b51fe/vllm/model_executor/layers/mamba/mamba_utils.py):
  GDN recurrent shape is `[HV/TP, V, K]`. Convolution shape defaults to
  `[W-1+num_spec, channels/TP]` (SD); the DS environment setting reverses
  those two axes. The adapter must inspect layout and strides, and must not
  assume that a transposed view satisfies the strict kernel's contiguity contract.
  GDN copy functions include both convolution and temporal state. Speculative
  history extends the allocation; it cannot be treated as an ordinary three-step
  history without explicit handling.
- [backend utils](https://github.com/vllm-project/vllm/blob/3a4d82f569a9f57054ba81633e9b6c73b34b51fe/vllm/v1/attention/backends/utils.py)
  defines `NULL_BLOCK_ID = 0` and separately `PAD_SLOT_ID = -1`.
  [GDN metadata](https://github.com/vllm-project/vllm/blob/3a4d82f569a9f57054ba81633e9b6c73b34b51fe/vllm/v1/attention/backends/gdn_attn.py)
  fills padded decode state indices with `NULL_BLOCK_ID`. Do not forward these
  dummy rows as valid slot-zero updates to the strict sequence API.

These findings identify adapter requirements, not an agreed integration boundary.
The owner's confirmation of channel order and supported engine path is still needed.

### Executable cache-boundary reference

`rl_engine/reference/linear_attn/cache_boundary.py` now specifies physical bank
access independently of vLLM imports. `GDNCacheBoundary` holds caller-owned CPU
banks, with explicit SD/DS convolution layout and TP-local GDN geometry. It
returns independent contiguous logical snapshots and writes both states without
casting. It does not allocate or own request slots, derive prefix identity, or
invoke numerical kernels.

`active_rows` returns original batch-row positions and distinct contiguous slot
indices, dropping zero-valued dummy rows. The caller must apply the same row
selection to numerical inputs and route outputs back to the original rows.
Negative IDs are rejected: vLLM's separate `PAD_SLOT_ID=-1` convention must not
be silently confused with this GDN metadata boundary. Repeated nulls are legal;
repeated active slots are rejected. Empty/all-null batches leave both banks intact.

Both write inputs are validated and snapshotted before mutation, including when
sources alias the destination banks. This is not an atomic concurrent transaction.
The caller still owns synchronization, request leases, prefix/weight identity and
release/reset. Physical banks must be contiguous; unsupported strides and extended
speculative histories fail explicitly. GPU copies, graph-safe row selection, and
actual scheduler integration remain unimplemented. This reference is intended
as the comparator for that production adapter, not its hot-path implementation.

## PR acceptance checklist adapted to QW4-19

| Dimension | Acceptance evidence for this task | Current evidence / gap |
| --- | --- | --- |
| Numerical accuracy | Reuse the pinned recurrence/conv contracts; preserve state without casts. Compare resumed outputs with uninterrupted execution. | Tiny CPU forward fixtures only; GPU dependency qualification and real layer inputs pending. |
| Strict consistency | Zero byte mismatches in both states and outputs across restore, forks, request interleaving, and actual prefill/decode handoff. FP32 and BF16 are separate profiles. | CPU restore/continuation covered; actual chunked prefill, GPU decode, packing and placement pending. |
| Correctness and memory safety | Isolated ownership, stale-handle rejection, release/reset, both-state copy, dummy-row handling, physical strides, and cache invalidation. GPU sanitizer, streams and graph replay checks. | CPU lifecycle cases covered; runtime allocation, sentinel mapping, concurrency and GPU safety pending. |
| Performance | Compare matched cache-copy/reset and full handoff latency with the native runtime; record bytes copied, allocations and memory. | Not measured. No speedup claim. A new numerical-kernel benchmark is not a substitute for adapter overhead. |
| Reproducibility and integration | Pin repository/dependency revisions, environment, commands, seeds and raw logs; exercise real vLLM-owned cache storage. | CPU tests available; production adapter and GPU evidence pending. |

Backward/gradient checks are outside this serving-state lifecycle change. Arithmetic
reduction order, FMA and transcendental choices belong to the reused numerical
operators; the adapter must preserve their declared profiles. Do not claim those
properties from copy tests. CPU tests also do not establish CUDA graph safety,
cross-architecture parity, or full-model correctness.

## What the oracle specifies

`rl_engine/reference/linear_attn/state_lifecycle.py` contains a CPU-only,
single-layer oracle. It receives caller-selected slots and delegates arithmetic
to existing operators in the tests. It is not a replacement allocator/scheduler.

- Acquiring a free slot zeros both recurrent and convolution history. Slot zero
  is a valid logical slot. Active request IDs and slots cannot be reused.
- A request-slot handle becomes invalid after release, even when the same name
  and physical slot are reused. Handles from another bank are rejected.
- Each completed chunk commits both state tensors and its exact new token IDs.
  A stale start offset is rejected; empty calls must leave state unchanged.
- A snapshot owns independent copies of both states and records the exact token
  prefix, layer, policy-weight version, caller context, and GDNContract.
- Restore requires a fresh destination and matching prefix/identity/geometry/dtype.
  It neither casts FP32 to BF16 nor transposes K/V implicitly. Multiple requests
  can fork one prefix without aliasing it or each other.
- The caller context must distinguish positions/masks, adapters, multimodal
  inputs, topology and arithmetic backend where relevant. This reference does
  not derive that identity or prove a caller-supplied hash is correct.

Snapshots are ordinary in-memory data, not authenticated cache entries. Their
tensors can be modified by the caller; restoration validates metadata/shape/dtype
but cannot infer whether supplied state bytes are numerically correct. A negative
control demonstrates the consequence of restoring recurrent state without its
matching convolution history.

The reference stores logical V-major state and uses unequal K/V dimensions in
tests to expose axis swaps. An eventual engine adapter owns physical-layout,
slot-sentinel, channel-order and stride conversion. The legacy CPU single-token
convolution skips index zero, so the tests explicitly translate to a private slot
one; this does not impose a null slot on the QW4-17 interface.

## Validation

```bash
python -m pytest tests/reference/linear_attn/test_gdn_state_lifecycle.py -q
```

On December 14, the lifecycle and existing `test_gdn_sequence.py` suites together
passed **108 tests in 3.54s**, on Windows with PyTorch `2.15.0+cpu`, against
staging base `d2ee3873cb29f2e81bc2f9858b3d3003367e96b2` plus the local prototype.
This is correctness-test duration, not an operator performance measurement.

After adding the physical-boundary reference, the combined command was:

```bash
python -m pytest tests/reference/linear_attn/test_gdn_cache_boundary.py tests/reference/linear_attn/test_gdn_state_lifecycle.py tests/reference/linear_attn/test_gdn_sequence.py -q
```

Result on the same CPU environment/base: **123 passed in 4.30s**, including 15
new physical-boundary cases. Those cover SD/DS and FP32/BF16, strided index vectors,
dummy/untouched slots, nonmonotonic slot selection, signed-zero/NaN byte copies,
aliasing, invalid writes, and rejection of unsupported physical contracts.

The subsequent composed lifecycle/boundary test adds four cases (SD/DS crossed
with FP32/BF16). It runs a CPU arithmetic prefix, copies both states through
physical banks, forks to two nonmonotonic slots among padded rows, restores the
logical lifecycle snapshots, and resumes arithmetic. Outputs and final states
must match uninterrupted execution byte-for-byte, while the other fork's prefix
and unrelated physical slots remain intact. The combined suite now reports
**127 passed in 4.71s**. This still uses token-by-token CPU arithmetic, not actual
chunked GPU prefill or vLLM scheduling.

Integration inspection on December 14 found no GDN/Qwen4/Mamba hooks under
`rl_engine/integrations/engines/rollout/vllm`. The existing runtime plugin is not
automatically an integration point for these references. PR #1023 remains open
and unmerged at the revision listed above, and the issue has no new reply from
fusheng-ji confirming the requested cache boundary. Finalizing a production hook
requires selecting the agreed model/cache boundary and strict kernel revisions;
the CPU helpers should not be installed as a serving implementation.

## Experimental eager adapter (not registered)

`rl_engine/integrations/engines/rollout/vllm/gdn_cache.py` now provides
`EagerGDNCacheAdapter` for caller-owned CPU/CUDA banks. It is separate from the
CPU comparator and is not imported by plugin registration. Its CUDA path is
implemented but unvalidated. No strict arithmetic kernel is selected or invoked.

The adapter supports independent logical reads, checked two-state writes,
copy-before-write prefix forks (including overlapping source/destination slot
sets), and two-state reset. It accepts CPU scheduler indices only and returns
CPU batch-row mappings; state tensors stay on the bank device. It allocates
temporaries, uses the current CUDA stream on that device, and explicitly rejects
graph capture. The caller must synchronize other streams and authorize ownership,
fresh destinations, and matching prefix/weight identities before calling it.
These are copy operations, not transactional request lifecycle enforcement.

Unsupported: speculative history, non-contiguous physical banks, shared storage
between banks, device-resident scheduler indices, and CUDA graphs. SD/DS layouts
and TP-local geometry are explicit; channel ordering is a caller precondition.
No automatic conversion from an unconfirmed vLLM layer cache tuple is provided.

CPU comparison against the independent boundary oracle covers slot routing,
byte preservation, invalid-operation non-mutation, overlapping prefix copies,
null/empty batches, and reset. The full targeted suite passed **132 tests**, with
**5 CUDA parameter cases skipped**, in **3.81s** on the CPU environment above.
No GPU qualification, sanitizer result, or performance claim follows from this.

On a CUDA environment, first require device availability (a skip is not success):

```bash
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python -m pytest tests/integrations/engines/test_gdn_cache_adapter.py -q -rs
compute-sanitizer --tool memcheck python -m pytest tests/integrations/engines/test_gdn_cache_adapter.py -q
```

The adapter and session tests must report no skipped cases on a CUDA host.
These are preliminary copy tests, not the remaining strict prefill/decode,
cross-stream, real vLLM scheduler, graph-compatible adapter, or performance gates.

Tests compose the existing `CausalConv1dUpdateOp` and
`gated_delta_rule_sequence` with tiny deterministic inputs. They compare state and
output bytes for uninterrupted execution, prefix restore and continuation, FP32
and BF16 state profiles independently, interleaved requests, slot reuse, snapshot
forks, stale handles, incompatible identities/dtypes/layouts, and empty requests.
They do not invoke the GPU prefill/decode APIs or a real model checkpoint.

## Work remaining before QW4-19 acceptance

1. Confirm with fusheng-ji the recurrent V-major layout, convolution channel order,
   physical cache layout/strides, and slot-zero/dummy-row behavior at the engine boundary.
2. Deliberately select a reviewed #1023 revision for integration on updated staging.
   Recheck #1023 review findings on strided index tensors and CUDA-graph offset-buffer
   lifetime before depending on them; the inspected head forwards indices unchanged.
3. Implement an adapter around vLLM-owned hybrid-cache allocations and prefix
   metadata, including weight-version invalidation. Keep QSA/PLE cache ownership
   with their respective components; coordinate whole-model reset with QW4-54.
4. Exercise real #1022/#1023 GPU entry points: mixed prefill/decode, cache-hit/miss,
   request release/reallocation, prefix forks, and unrelated-request changes.
   Include index-stride and CUDA-graph reuse cases. GPU stream/copy lifetime is
   outside this sequential CPU oracle.
5. Validate on a rented NVIDIA GPU with pinned versions and real Qwen4 layer data.
   #1023 reports canonical parity with native vLLM 0.33 decode on H100 but not
   B200; native vLLM must not be substituted for the strict kernel based only on
   matching shapes. Report outputs and state mismatches separately.

## Ownership session and current validation

`gdn_session.py` adds `GDNCacheSession` around the eager adapter. It enforces
caller-selected non-null slots, live request leases, stale/foreign-handle rejection,
prefix offsets, same-contract/same-identity restoration, both-state release/reset,
and a quiescent identity transition. `change_identity` requires all requests to
be released and zeros all non-null slots. Holders may retain old snapshots, but
those snapshots fail subsequent identity checks. Weight-version strings must not
be reused for different weights. Shared metadata lives in
`contracts/operators/gdn_state.py`; the independent CPU reference reuses only
these data structures, not adapter implementation.

This is an opt-in host-side layer, not vLLM scheduler registration. Calls must be
serialized and GPU streams ordered externally. Direct engine writes bypass its
ownership checks. It does not infer cache keys, invalidate QSA/PLE state, authenticate
snapshot contents, or implement a global weight-update barrier.

Current local result: **142 passed, 16 CUDA cases skipped**. The new coverage
includes session/reference equivalence, stale leases after reuse, quiescent weight
identity changes, invalid-operation non-mutation, and real CPU conv/recurrence
continuation through the session for SD/DS and FP32/BF16. CUDA-only tests are
prepared for TP1 Qwen4 geometry, explicit producer/consumer stream ordering,
and rejection of graph capture; they have not run on this machine.

## GPU handoff

Local work has reached the NVIDIA GPU validation gate. The local Python is a CPU
build. No GPU result, sanitizer pass, latency, or full vLLM acceptance is claimed.
A single NVIDIA GPU is enough for these synthetic tests; no model checkpoint is
needed. H100 is preferred for later alignment with #1023's reported arithmetic.

Use the pinned staging base above plus these local changes. On the GPU machine,
use a CUDA-enabled PyTorch environment with pytest installed. Run from repository
root, choosing new output directories each time:

```bash
python scripts/validate_qw4_19_cache.py --output artifacts/qw4-19/gpu
python scripts/validate_qw4_19_cache.py --memcheck --output artifacts/qw4-19/memcheck
python scripts/benchmark_qw4_19_cache.py --output artifacts/qw4-19/cache-timings.json
```

The validator records Python/PyTorch/CUDA/device information, installed packages,
HEAD and dirty status, source SHA256 hashes (including untracked implementation),
the exact test command, raw log, JUnit report and summary. GPU mode fails without
NVIDIA CUDA and rejects any skipped test. CPU mode (`--cpu-only`) hides CUDA from
the test subprocess and labels the evidence accordingly. Memcheck requires
`compute-sanitizer` and propagates sanitizer errors through a nonzero exit code.

The full current test selection contains 158 cases: a GPU run should pass all
158 without skips. A successful run qualifies only this eager copy/session layer.
The benchmark records raw wall/event samples for fork/reset, SD/DS, FP32/BF16,
and batches 1/16/128 at Qwen4 TP1 geometry. Its baseline is direct physical
PyTorch copies with precomputed device indices, so results quantify eager adapter
overhead. It is not native vLLM, strict-kernel, or full-model performance evidence.
Run correctness and memcheck before benchmarking. No timings are available yet.

The remaining external interface gate is the owner's confirmation of channel
order and the model/cache hook. #1022 and #1023 remain open and unchanged at the
pinned revisions. Final production binding, actual strict prefill-to-decode GPU
handoff, native vLLM prefix-cache scheduling, and whole-model invalidation still
need that agreement and GPU-backed validation. The current eager adapter rejects
CUDA graphs explicitly; adding a graph-safe path requires device-side routing and
buffer-lifetime qualification rather than removing that guard.
