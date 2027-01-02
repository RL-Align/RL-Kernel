# QW4-30 · Qwen4 WS1 prefill and decode consistency

[Issue #923](https://github.com/RL-Align/RL-Kernel/issues/923) requires the same
logical request to produce identical results under changes to packing, chunking
and unrelated requests. Use a fixed, teacher-forced token sequence for every run.

## Run the regression tests

```sh
python -m pytest -q -ra tests/validation/models/test_qwen4_ws1_prefill_decode.py \
    tests/validation/models/test_qwen4_cache_session.py
```

The small fault-injection fixture in the first file reuses the GDN references, PLE n-gram hash, NVFP4 KV quantization
and QSA block selection and token expansion. On CPU it uses the packed GDN
sequence for prefill and mixed calls and the single-token step for decode.
Its optional CUDA test uses the eager step throughout. Both use synthetic
features, PLE filtering, indexer scores and attention aggregation with small
logical caches. Native paged decode and model weights require separate testing.

The second file exercises the [SP1 operator session](#sp1-operator-integration).
It repeats the same batch, then adds 17 to each live token of row 3. It
compares the final GDN, PLE and QSA values and ordered blocks of every
active segment across runs. A separate CPU case moves the KV pages and
compressed keys together after prefill. Negative controls corrupt an open
block, its metadata, a paused row’s scales and the fresh prompt’s PLE state.

On NVIDIA hardware with the CUDA extension and Triton installed, run the
following commands twice. Require all nine operator tests and both sparse
attention fixtures to pass on each run. A skip leaves coverage outstanding.

```sh
python -m pytest -q -ra tests/validation/models/test_qwen4_cache_session.py -k cuda
python -m pytest -q -ra tests/ops/attention/test_qsa_sparse_attention.py \
    -k cuda_train_chunk_and_reordered_decode
```

## Connect a model

```python
from rl_engine.validation.models.qwen4_ws1_prefill_decode import assert_qwen4_prefill_decode

assert_qwen4_prefill_decode(
    make_session, token_ids, attention_mask,
    chunk_ends=(3, 4, 5, 8, 9, 10), decode_tokens=3, include_mixed=True,
)
```

Supply int64 token IDs and a binary non-padding mask of shape `[batch, sequence]`.
Include prompt tokens. This example needs two requests of at least two tokens and at least 14
tokens in the longest one. Cuts count unpadded tokens. The harness keeps at
least one prompt token per live request and reserves up to three for decode.

The factory `make_session(batch_size, max_length, device)` must return a fresh
`PrefillDecodeSession` using the same weights and numerical profile each time.
The batched session stays live while independent singleton sessions replay
prefixes. Share immutable weights and isolate mutable cache storage.

- `prefill(step)` appends one variable-length segment per row. Equal offsets
  in the CPU `cu_seqlens` vector mean zero new tokens.
- `decode(step)` consumes exactly one token per live row. The harness reverses
  live row order and drops finished requests. Index state by `step.rows`, using
  the logical positions in `step.positions`.
- With `include_mixed=True`, implement `mixed(step, *, num_decodes)` as one
  call. The fifth schedule delays the longest request. Its prompt arrives
  after a cached one-token decode in the same batch. Other requests pause,
  then resume in reverse order. The default runs the four separate schedules.
- For eager vLLM, join the runner's request IDs to query offsets and physical
  slots for each step. Exclude empty segments and trailing padding before
  dispatch. Validate that active GDN slots are unique and nonzero. Slot zero
  in the compact local operator bank can hold real data. The initial-state
  mask covers only the prefill rows after the leading decodes. Reset both
  states for fresh prompts. Convert SD history to DS before readback.
- Return a `StepOutput` in packed token order with floating outputs and ordered,
  request-local QSA block IDs. The last dimension has 512 slots.
  Each position `p` sees `(p + 1) // 4` complete blocks. Select up to the
  budget, pad unused entries with `-1` and handle the partial block separately.
- `read_cache(row)` returns a `HybridCache` for the logical prefix, even when
  the row was idle. Include GDN recurrent and convolution state, K/V payload
  and scale bytes in token order, indexer state including the open block,
  raw PLE token history and PLE convolution history. For this adapter, use
  three final GDN convolution columns. Group indexer data by four-token
  blocks, retaining partial state in the last entry. The leading PLE history
  lengths are two tokens and nine convolution inputs (four taps, dilation
  three). Exclude unused capacity and physical slot IDs. Preserve dtypes.
  The adapter translates physical layouts before comparison.
- Keep the input token IDs, positions and offsets unchanged. Masked-out IDs
  may lie outside the vocabulary. Live token IDs must be in [0, 248320).

## Interpret a failure

Every schedule is checked against uninterrupted singleton outputs.
After *each* call, every row's state is compared with a
fresh singleton prefill ending at the same logical position. The harness
copies singleton outputs before reading the cache and snapshots batched state
before replay. Both operations may reuse the adapter’s scratch space. Replayed outputs and ordered selections must also match the
corresponding slice of uninterrupted prefill. This catches state drift even
if the current output rounds to the same value.

This validation runs eagerly. It uses host-visible lengths, synchronizing
checks and fresh replay at each boundary. Runtime includes that replay cost.
Use separate measurements for operator throughput or CUDA graph capture.

For example, `cached decode row=1 end=5 qsa_scales` identifies a scale mismatch
after the fifth token of the second request. Token indices are zero-based and
`end` is exclusive. The [WS1 standard](ws1-numerical-precision-standard.md)
requires matching shapes, dtypes and bytes. Signed zeros differ. Non-finite
floating values fail. Schedule equivalence alone cannot establish accuracy,
backend provenance or full-model logprob parity.

## SP1 operator integration

Use `operator_factory(device)` from `rl_engine.validation.models.qwen4_cache_session`
as the factory above. It shares frozen synthetic PLE weights and creates fresh
cache banks. SP1 geometry comes from QW4-33. The CUDA reference uses QW4-18
training forward in FP32. The scheduled path uses QW4-17 with train_fp32_v1,
including its in-place decode. A mixed call uses packed recurrence with a
leading one-token segment. The PLE branch uses QW4-11 wide CUDA arithmetic.
Its table has fewer rows, with real-width projections and history.

QW4-22 carries pending raw keys and their first position. The reference scores
contiguous keys. A fresh singleton uses the compressor output directly.
On a single-row continuation, gather all completed keys and the full K/V
prefix in logical order, including tokens in the open block for attention.
The continuation tests compare each prefix against uninterrupted prefill.
They cover a one-token prompt, partial blocks (3+5 and 5+4), decode and
reversed pages. One case moves the pages at length 15, checks the cache
immediately and then appends five tokens across the 16-token boundary.

Scheduled requests use a shuffled physical page table. QW4-23
selects ordered blocks. QW4-21 provides the NVFP4 payload and scale bytes.
QW4-24 requires BF16 pages, so dequantization is explicit and cache comparisons
still use the original bytes. The operator test uses the merged [QW4-24 implementation](qsa_sparse_attention.md)
and requires a compiled CUDA extension for compression, scoring, quantization and
selection. No CPU substitution is allowed. CPU runs use reference operators,
reduced PLE width and per-query GQA.

The output comparison concatenates the GDN and PLE activations, gated attention
and LSE in FP32. This exact widening preserves finite BF16 differences. Cache
checks retain original dtypes. A boundary observer can record QW4-29 events
for the last active token of each segment. These observations cover operator
handoffs with synthetic projections, a fixed page table and no checkpoint.
They do not qualify a complete model, a scheduler or QW4-25 page allocation.

## Prefix reuse at a page boundary

The SP1 fixture prefills one parent and forks its state into a second row
at 15, 16 or 17 tokens. Each full 16-token QSA page stays shared. A partial
page, the open indexer block, GDN banks and PLE histories are private.
The child decodes alone, both decode in reverse order with different
suffixes, then the parent catches up. Compare every output and ordered
selection against the corresponding uninterrupted singleton. Compare
all seven logical fields for both rows after every call and after the fork.
Check raw PLE token history directly against the input.

A CPU negative control deliberately shares the writable page at length 15.
The parent overwrites offset 15 while the child reads it for position 16.
The child's output must fail the byte check. This fixture tests a controlled
page table. Live prefix lookup, eviction and reference counting remain
separate runtime checks. The three CUDA fork cases postdate the H100 runs
below and remain unverified on device.

## H100 operator evidence

On 2026-12-29 two independent processes completed the five schedules on one
H100 PCIe with driver 595.112.13, Python 3.12.3, PyTorch 2.8.0+cu129, Triton
3.4.0 and nvcc 12.9.86. The standalone runner built only the NVFP4, QSA
indexer and stable top-k extension bindings. It used base `004aa0a4`,
QSA source `07abc1a9` and the [QW4-29 observer](../validation/qwen4-ws1-forward.md)
with QW4-02 at `51d86a3d`. Both QSA implementation files and the sparse
attention test match the merge at `78036ef3` byte for byte. The session
and schedule harness at `4f9bacd9` match the measured sources. The pytest wrapper
added afterwards uses direct byte comparisons without the trace schema.

- Each base, repeat and changed-neighbor pass made 13 prefill, six decode
  and one mixed call. All token and cache checks passed. The observer
  emitted three records per segment for 52 segments. Only row 3 changed
  (51 records), with 105 unaffected. Both processes agreed on all records.
- The separate shuffled-page indexer comparison matched packed FP32 score
  bits and ordered IDs for 39 queries, including 12 over the 512-block
  budget. QW4-24 also passed its short and 2,055-token addressing fixtures.
- Compute Sanitizer memcheck reported zero errors on the base pass alone.
  Trace backend labels came from the observer. They do not independently
  verify runtime dispatch.

### Single-row continuation follow-up

On 2026-12-29, two fresh processes at `5ff71530` on one H100 NVL with
driver 595.112.13 [passed all eight CUDA cases](../validation/qwen4-ws1-prefill-decode-h100-nvl.txt)
with zero skips. Both used the Python, PyTorch, Triton and nvcc versions
listed above. The six operator cases cover four
single-row split patterns, the five-schedule batch and the indexer budget.
The two QW4-24 fixtures check short and 2,055-token addressing.

The NVL run did not repeat memcheck or regenerate the PCIe trace records.

The measured path reads BF16 attention pages after explicit dequantization.
Direct FP4 reads on SM120, page eviction and reuse in vLLM, real-weight
40-layer replay and selected-token logprob parity require separate evidence.
For a live adapter, retain the request-to-slot mapping before each dispatch,
copy logical histories before eviction, and repeat the same schedules with
the [verified checkpoint](qwen4-checkpoint.md). Report any missing readback
as a coverage gap.
