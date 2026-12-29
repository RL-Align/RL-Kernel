# SGLang eager GDN state

The Task 26 adapter exposes GDN state during the layer forward and processed
length after native result handling. SGLang owns the cache slots, their mapping,
and Reset, Clone and Prefix Reuse. The adapter runs on the original Python call
stack and uses the existing stream ordering and completion checks.

## Configure consumers

Task 26 uses the SGLang 0.5.22 PyPI wheel pinned in the
[Miles H100 manifest](https://github.com/RL-Align/RL-Kernel/blob/bb9c1fecbe77acfcba271243fd405a3bfae9df45/configs/hardware/qwen3_6_miles_h100.json#L30-L40).
[Task 46](https://github.com/RL-Align/RL-Kernel/pull/949) pins the
`sglang-miles` source at [`297e54fd`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90).
The tests below cover the 0.5.22 wheel only.

Install RL-Kernel in that environment. The adapter has no plugin entry
point of its own. Call `install_gdn_state_adapter` from the consuming plugin's
`sglang.srt.plugins` registration function in each process that needs it.
If you use the `SGLANG_PLUGINS` allowlist, include the consuming plugin.

```python
def register():
    # Run this after the consuming plugin decides to enable GDN observation.
    from rl_engine.integrations.engines.rollout.sglang import install_gdn_state_adapter

    install_gdn_state_adapter(
        on_state=inspect_layer,
        on_processed_length=save_completion,
    )
```

SGLang applies registered hooks once after loading the plugins. Install during
registration, before model initialization. The adapter checks SGLang's
active plugin context and raises `RuntimeError` on a first installation outside
registration. The adapter resolves dependencies first. If registration fails,
it tries to restore each hook list, logs any rollback failures and re-raises
the original error. SGLang may continue startup after a plugin error.

Pass the callbacks you need together. A state consumer installs only the
layer and cache hooks. A length consumer installs only the result hook. An
empty call does nothing. Repeating the same callback objects is safe. A
different nonempty configuration raises `RuntimeError` and leaves the first
installation in place. The callbacks are fixed for the process lifetime.

The callbacks run synchronously and independently. State is delivered per
layer during forward. Processed length is delivered per row after native
result handling and has its own batch eligibility checks.

If upgrading from the earlier draft, reinstall editable checkouts and the
test plugin to refresh their entry point metadata. Remove `rl_kernel_gdn_state`
from any allowlist and drop the old adapter environment variable.

## State borrow

The first matching cache lookup delivers `GDNForwardState` before the layer's
native computation. Each supported layer forward delivers at most once, even
if the consumer or the backend reads the cache again. The payload contains
`layer_id` and the native `conv_states`, `ssm_states`, `cache_indices` and `query_start_loc`
tensors. Reset and copy-on-write staged for the prefill have run before the
layer reads the cache.

The hook on `HybridReqToTokenPool.mamba2_layer_cache` also covers
`UnifiedHybridReqToTokenPool`, which inherits that method in 0.5.22.

State delivery requires ordinary prefill or decode (`ForwardBatch.forward_mode`), outside
graph capture, with no active multi-item scoring (MIS) metadata.
ReplaySSM decode skips State delivery because the recurrent state also depends
on buffered updates outside the temporal tensor. Processed Length still
follows its batch eligibility rules.

The consumer borrows the tensors read-only for the duration of its callback.
Use them and any views within that call. Retain only independent data you own,
such as scalars or a deliberately copied test snapshot. Keeping a Python tensor
reference cannot extend a request's slot ownership. The adapter holds no
persistent handle and adds no tensor copies or device synchronization.

Enqueue CUDA reads of borrowed tensors, including copies, on SGLang's current
forward stream. This orders those reads with subsequent native writes and slot
reuse. Returning from the callback ends the Python borrow while queued CUDA
work follows the stream's ordering.

For ordinary eager, row `i` addresses the same physical slot in both state
tensors via `cache_indices[i]`. Only positive slots belong to live requests.
Skip slots `<= 0` even for nonempty ranges. Eager padding uses `0` and CUDA
Graph replay can use `-1`. A live row's input occupies the half-open interval from
`query_start_loc[i]` to `query_start_loc[i + 1]`. Only a nonempty interval on
a live row has input to consume. For example, slots `[5, 0]` with offsets
`[0, 1, 2]` have one live row with one token. The second interval belongs to
padding. Prefill can also have a padded tail beyond the last offset.

## Completion record

`GDNProcessedLength` is an independent record of a completed native batch.
It carries the process-local `forward_iter`, batch row, request ID, cumulative
processed input length, and status. The consumer may retain it. The cumulative
length comes from that batch's CPU metadata and excludes newly sampled tokens
until they enter a forward. It can include an existing prefix after a cache hit.

SGLang reserves [request pool row 0](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/mem_cache/memory_pool.py#L397-L407)
for padding so that dummy reads and writes do not affect live requests.
Real requests receive indices starting at 1.

For `req_pool_indices_cpu[i] <= 0`, the adapter emits a `padding` record with
both `request_id` and `processed_length` set to `None`. This preserves batch row
alignment without attributing progress to a real request.

| Status | Length |
| --- | --- |
| `completed`, `finished` | Cumulative input length accepted for that forward |
| `already_finished`, `retracted`, `discarded`, `padding` | `None` |

The native Overlap queue preserves batch identity. A retracted forward can
produce a record with no length, followed by a completed record for the same
request ID at a new iteration after rescheduling.

Length delivery requires a supported eager GDN generation batch. The check
excludes mixed modes, speculative decoding, disaggregated execution, beam
search, and CUDA Graph batches. It also skips prefill when MIS is enabled on the
backend, even when a specific forward has no active MIS metadata and delivers
State.

If the completed batch lacks a forward iteration, has invalid CPU metadata,
or no longer matches the original request rows, the adapter skips the whole
batch. It logs the first occurrence of each reason with the forward iteration
when available. Unsupported batches are skipped silently.

An ordinary Python exception during observation is logged with its stage and
exception type. Failed state delivery skips that layer. A failed request
snapshot or batch validation skips lengths for that batch. Once validated,
a row construction or callback error skips only that row. The adapter never
retries native execution. Native exceptions propagate, and lengths are
delivered only after the native result handler succeeds.

## Scope and verification

This contract covers ordinary eager GDN prefill and decode. The suite runs
with Overlap enabled and both CUDA Graph paths disabled. Numerical routing is
Task 46. CUDA Graph replay and graph batch buckets are Task 55.

The reference environment uses one NVIDIA GeForce RTX 5060, Qwen3.5-0.8B
in BF16, SGLang 0.5.22, sglang-kernel 0.4.9 and PyTorch 2.14.1+cu130.

| Case | Observed result on the RTX 5060 |
| --- | --- |
| Cancel and reuse | Allocation of slot 1 began during the old Decode write. Native Reset ran after that write and cleared both states. The replacement matched the cold control at all GDN layers and completed lengths 8, 9 and 10. |
| Padding | Native Prefill padded 8 tokens to 16. A padded Decode row used slot 0 and contributed no completion record. The live row matched its shape-matched control. |
| Shared prefix | Two requests cloned a common 512-token snapshot into distinct slots. Both matched controls with independent snapshots, and their updates preserved the shared snapshot. |
| Cold retraction | The retired Decode reported `retracted` with a null length. Recompute resumed at length 14 and matched direct replay. |
| Warm retraction | The retired Decode reported `retracted` with a null length. Resumption reused 512 tokens, computed 8, and matched direct replay at length 520. |

Hopper, MUSA, multi-GPU, and multi-node runs remain unqualified. The padding
case supplies a test-only MLP-sync width to trigger native eager padding on
one rank. Cancellation uses priority scheduling and a microbatch limit of two
with one physical slot. This lets SGLang admit the replacement while the old
result is queued. The test checks that the old write is in flight when allocation
starts, since mapping the slot can synchronize the host in 0.5.22. It also
checks that allocation finishes before the old result is handled. Cancellation
and retraction use controlled CUDA timing. Retraction uses SGLang's test switch.

The CPU CI job runs the adapter's unit tests.

```bash
python -m pytest -q -m unit tests/integrations/engines/rollout/sglang/
```

To run the optional CUDA suite, set `SGLANG_IMAGE` to a local CUDA image
with the pinned SGLang wheel and pytest installed. Use a local Qwen3.5-0.8B
model directory. Build the two wheels in a Python environment with setuptools
and wheel installed. For the adapter-only run, use a build environment without
PyTorch so the RL-Kernel wheel uses its existing pure-Python build path.

```bash
wheel_dir="$(mktemp -d)"
artifact_dir="$(mktemp -d)"
model_dir=/absolute/path/to/Qwen3.5-0.8B
fixture_dir=tests/integrations/engines/rollout/sglang/test_plugin

python -m pip wheel --no-build-isolation --no-deps --wheel-dir "$wheel_dir" . "$fixture_dir"

docker run --rm --pull=never --gpus all --shm-size=1g \
  --env RLK_SGLANG_GDN_TEST_MODEL=/model --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$PWD,target=/repo,readonly" \
  --mount "type=bind,source=$model_dir,target=/model,readonly" \
  --mount "type=bind,source=$wheel_dir,target=/wheels,readonly" \
  --mount "type=bind,source=$artifact_dir,target=/artifacts" \
  --entrypoint bash "${SGLANG_IMAGE:?Set SGLANG_IMAGE to the 0.5.22 test image}" -lc '
    set -e
    python3 -m pip install --no-index --no-deps /wheels/*.whl
    python3 -m pytest -q -p no:cacheprovider --basetemp=/artifacts/eager \
      /repo/tests/integrations/engines/rollout/sglang/test_eager_lifecycle.py
  '
```

The test server loads only the test plugin. The plugin installs the adapter
and its tracing hooks only when the server sets `RLK_GDN_TEST_CONTROL`.
Logs and JSON traces are under the pytest base directory. The suite snapshots
native slots and input offsets before the first layer callback and checks
both the native pool and the delivered layer IDs against the ordered
`linear_attention` layers in the model's `config.json`. For every layer it
checks the delivered slots and offsets against native batch metadata and
verifies that both state tensors are views of that layer in the native pool.

Before launch, the test plugin saves request IDs and CPU sequence lengths
from the scheduler batch. The suite matches completion records by forward
iteration, row and request ID. Accepted lengths must match the corresponding
input lengths. Cancelled and retracted rows must have no length. Each
prefix seed reports 256 tokens with status `completed` and 512 with
`finished`. For prefix cloning and warm retraction, the suite compares the
copy source with the seed's active convolution and recurrent states at 512
tokens. For matched controls it compares state and logit byte hashes and
output token IDs.
