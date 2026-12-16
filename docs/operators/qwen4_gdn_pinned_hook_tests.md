# QW4-19 pinned #1121 hook fixtures

The CPU test `tests/integrations/engines/test_gdn_pinned_hook.py` exercises the
unmodified `_core` function from #1121 at
`412286ee109964b191a2117517468247b1427eb6`. The source snapshot and its provenance
manifest are in `tests/integrations/engines/fixtures/gdn_1121.*`.

The loader checks the fixture SHA256, extracts only `_core` with Python's AST,
and supplies torch plus the context/layout accessors. It neither imports a fake
vLLM package nor installs a model hook. The manifest pins the snapshot's local
bytes, including line endings; its hash is not a Git blob ID. Refreshing the
fixture requires deliberate review of the new upstream revision and its manifest.

Arithmetic is a deterministic CPU test double with small exactly representable
values. Outputs depend on both recurrent state and convolution history, and
returned states own new storage. An uninterrupted call supplies the comparator.
The missing-convolution-history negative control demonstrates that the fixtures
detect incomplete prefix restoration. This does not test the mathematical GDN
recurrence or the alias/lifetime contract of the real numerical provider.

## Coverage

| Property | Cases | Comparator / expectation |
| --- | ---: | --- |
| Interior checkpoint → other slot → continuation/decode | 2 | SD/DS; output and both states match uninterrupted toy arithmetic; null/unrelated slots unchanged; missing conv history changes output. |
| Interleaved requests and poisoned-slot reuse | 2 | SD/DS; independent requests stay isolated; fresh metadata clears local gathered NaN state. |
| Padded tensor and metadata rows | 2 | SD/DS; only actual-token rows and the first live metadata slot are processed. |
| Second segment fails | 2 | SD/DS; neither cache bank is committed. Output rollback is not asserted. |
| Invalid interior checkpoint offset | 3 | Negative, equal-to-length, beyond-length offsets fail before cache mutation. |
| No-request profiling | 1 | Native profiling path receives the original arguments. |

Run locally without CUDA or vLLM:

```bash
python -m pytest tests/integrations/engines/test_gdn_pinned_hook.py -q
```

December 16 result: **12 passed**. This is additional CPU control-flow evidence,
separate from the December 14 H100 run of the earlier 158-test selection. The
GPU runner is unchanged and does not silently include these fixtures in its
historical GPU counts.

## Explicit assumptions and limits

- One live, non-speculative request per hook invocation; FP32 recurrent state.
- Metadata and arithmetic are supplied by test doubles, not a running scheduler.
- Slots 1–4 are live; slot zero is only checked as an untouched padded/unrelated
  block. This does not settle the owner's live-slot-zero or dummy-only semantics.
- Prefix restoration and reuse are manually arranged by the fixture, not actual
  engine allocation, eviction, cancellation or global cache invalidation.
- SD uses physical contiguous `[slots, history, channels]`; the hook's transpose
  yields the channel-first view. Arbitrary engine allocator strides remain untested.
- Tests preserve #1121's history promotion/cast behavior. They do not enable BF16
  recurrent arithmetic or change the numerical provider.
- Device metadata, real CUDA numerical providers, full-model prefix hits, same-
  weight wake and post-refit engine behavior remain integration gates.

The intended production direction is to extend #1121's hook while leaving
#1119's reset/version barrier and vLLM's slot ownership intact. The standalone
eager session remains experimental; it must not be registered as another cache
owner. Interface questions were posted at
https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7765585700.
