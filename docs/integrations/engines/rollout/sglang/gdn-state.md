# SGLang eager GDN state

The Task 26 adapter exposes GDN state during the layer forward and processed
length after native result handling. SGLang owns the cache slots, their mapping,
and Reset, Clone and Prefix Reuse. The adapter runs on the original Python call
stack and uses the existing stream ordering and completion checks.

## Configure consumers

Install RL-Kernel in the SGLang environment. The adapter has no plugin entry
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
registration, before model initialization. The adapter checks SGLang v0.5.23's
active plugin context and raises `RuntimeError` on a first installation outside
registration. The adapter resolves dependencies first. If registration fails,
it restores the previous hook lists for the affected targets. SGLang logs
plugin registration errors and may continue startup.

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

State delivery requires the ordinary logical prefill or decode mode, outside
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
tensors via `cache_indices[i]`. Slot `0` is reserved for padding. A live row
has a positive slot, and its input occupies the half-open interval from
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

Each callback's ordinary Python exception is logged by location and exception
type. Later callbacks still run and native results are preserved. Callback
return values are ignored. Native exceptions propagate normally, and the
adapter clears its call context on exit. Length delivery requires a successful
native result handler.

## Scope and verification

This contract covers ordinary eager GDN prefill and decode. The suite runs
with Overlap enabled and both CUDA Graph paths disabled. Numerical routing is
Task 46. CUDA Graph replay and graph batch buckets are Task 55.

The reference environment is one NVIDIA GeForce RTX 5060 with Qwen3.5-0.8B
and `lmsysorg/sglang:v0.5.23`, built from SGLang
`297e54fd105e974cdf401e5b4d20253a22c16f90`. All five CUDA cases passed in this
configuration with Overlap enabled.

| Case | Observed result on the RTX 5060 |
| --- | --- |
| Cancel and reuse | Slot 1 changed owner with an old Decode still in flight. Native Reset ran after the old write and cleared both states. The replacement matched the cold control at all GDN layers and completed lengths 8, 9 and 10. |
| Padding | Native Prefill padded 8 tokens to 16. A padded Decode row used slot 0 and contributed no completion record. The live row matched its shape-matched control. |
| Shared prefix | Two requests cloned a common 512-token snapshot into distinct slots. Both matched controls with independent snapshots, and their updates preserved the shared snapshot. |
| Cold retraction | The retired Decode reported `retracted` with a null length. Recompute resumed at length 14 and matched direct replay. |
| Warm retraction | The retired Decode reported `retracted` with a null length. Resumption reused 512 tokens, computed 8, and matched direct replay at length 520. |

Hopper, MUSA, multi-GPU, and multi-node runs remain unqualified. The padding
case supplies a test-only MLP-sync width to trigger native eager padding on
one rank. The cancellation and retraction cases use controlled CUDA timing and
the native retraction test switch. Real memory-pressure endurance is a
separate check.

The CPU CI job runs the adapter's unit tests.

```bash
python -m pytest -q -m unit tests/integrations/engines/rollout/sglang/
```

To run the optional CUDA suite, use a local Qwen3.5-0.8B model directory and
the image above. Build the two wheels in a Python environment with setuptools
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
  --entrypoint bash lmsysorg/sglang:v0.5.23 -lc '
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
