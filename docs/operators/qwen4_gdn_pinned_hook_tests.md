# QW4-19 pinned #1121 hook fixtures

`tests/integrations/engines/test_gdn_pinned_hook.py` exercises the unmodified
`_core` function from #1121 at `382df4eba198669c344bbe8b64a6bb180baf0a8b`.
The source snapshot and provenance manifest are in
`tests/integrations/engines/fixtures/gdn_1121.*`.

The loader checks the fixture SHA256 and extracts only `_core` with Python's AST.
It supplies torch and context/layout accessors without importing a fake vLLM
package or installing a model hook. The manifest pins local snapshot bytes,
including line endings; its SHA256 is not a Git blob ID. Refreshing it requires
review of the new upstream source and manifest.

Arithmetic is a deterministic CPU test double with small exactly representable
values, independent processing per request and newly allocated returned states.
Outputs depend on both history and recurrence. Comparators use uninterrupted or
individual calls. The missing-history negative control detects incomplete prefix
restoration. These tests do not qualify numerical GDN accuracy, the real provider's
alias/lifetime behavior or the scheduler.

## Coverage

| Property | Cases | Expectation |
| --- | ---: | --- |
| Interior checkpoint → other slot → continuation/decode | 2 | SD/DS; byte-equal outputs/banks, untouched unrelated slots; missing history changes output. |
| Interleaved requests and poisoned-slot reuse | 2 | SD/DS; fresh prefill clears local gathered NaN state; unrelated request unchanged. |
| Padded token and metadata rows | 2 | SD/DS; process only actual requests/tokens. |
| Second segment fails | 2 | SD/DS; neither cache bank committed. Output rollback is not asserted. |
| Invalid interior offset | 3 | Negative, equal-to-length and beyond-length fail before cache mutation. |
| No-request profiling | 1 | Native profiling receives original arguments. |
| Mixed prefill/decode, concurrent decode and multiple prefills | 6 | SD/DS; packed output/banks match individual calls, including fresh/resumed prefills. |
| Request-relative mixed-batch checkpoint | 2 | SD/DS; zero-offset decode checkpoint ignored; prefill offset 3 saves raw history and recurrence after its first 3 tokens. |
| Dummy-only batch | 2 | SD/DS; no arithmetic invocation or output/bank mutation. |
| Later request fails | 2 | SD/DS; earlier request's bank updates are not published. |

December 18: **24 passed**. The original 12 cases were retained, with the failure
fixture changed to valid exporter offset 3. Twelve batch/padding/checkpoint cases
were added. This is CPU control-flow evidence, separate from the December 14 H100
158-case run. The unchanged GPU runner does not include these offline hook tests.

```bash
python -m pytest tests/integrations/engines/test_gdn_pinned_hook.py -q
```

## Confirmed assumptions and remaining limits

- Owners confirmed keeping helpers/fixtures in #1188 against the updated #1121
  hook. vLLM owns slots; #1119 owns refits, scheduler reset and version ACKs.
- Non-speculative eager batches use decode rows before prefill rows; recurrent
  state is FP32. CPU tests preserve history promotion/casts in the upstream hook.
- vLLM reserves slot zero. Fixtures check trailing padding and dummy-only calls;
  they do not validate an erroneous zero inside the declared active-request prefix.
- Checkpoint t is relative to a request's current step. Exporter domain is t=0
  or t>=3; the hook alone is not claimed to reject offsets 1 or 2. History is raw
  pre-convolution input rows t-3 through t-1, oldest first.
- SD/DS physical banks are contiguous in their respective layouts. Arbitrary
  native allocator strides are untested.
- Restoration/reuse is arranged manually by fixtures. Native allocation, prefix
  keys, eviction, cancellation, device metadata, real CUDA arithmetic, same-version
  wake and post-refit engine behavior remain integration gates.

Owner confirmations:
https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7777698333 and
https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7806899916.
