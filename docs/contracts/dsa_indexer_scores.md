# Kimi-K3.1 DSA indexer scores

RFC #924 item 15 implements the frozen forward path for the 24 Kimi-K3.1-Pro gated DSA
layers on NVIDIA Hopper SM90. [RFC #924](https://github.com/RL-Align/RL-Kernel/issues/924),
[Kimi-K3.1-Pro release configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json)

## Projections

Build a `DSAIndexerContract.kimi_k31()` or use `from_config(cfg)` and
`from_text_config(text_config)` with mappings or attribute-based objects. The contract pins 32
query heads, head width 128, one shared key, top-2048, top-k frequency and skip offset 1,
zero RoPE dimensions, and affine LayerNorm. The pinned config has `index_rope_dim=0`.
The 24 checkpoint layers each have BF16 `k_norm.weight` and `k_norm.bias` of shape
`[128]`. The optional metadata test reads only the release config, index and shard
headers. Set `RLK_KIMI_K31_CHECKPOINT_DIR` to the pinned release directory to run it.

`dsa_indexer_project(q_lora, hidden, wq_b, wk, k_norm_weight, k_norm_bias, weights_proj)`
returns BF16 `(index_q, index_k, raw_gate)` with shapes `[T, 32, 128]`, `[T, 128]`, and
`[T, 32]`. The input widths are 1536 and 7168. The three projections pin a
Hopper Triton GEMM with fixed output tiles and no Split-K. Each tile traverses K
in ascending order, keeps its tensor-core accumulator in FP32 across all K tiles,
and rounds once to BF16 on store. Tensor offsets use 64-bit arithmetic. The process's
`RL_KERNEL_DET_GEMM_BACKEND` setting does not select the indexer projection backend.
Key LayerNorm reduces the mean and then the centered population
variance in FP32 in ascending dimension order, applies `eps=1e-5`, normalizes by the FP32
standard deviation, and applies both affine parameters before converting to BF16. Q and K
use NoPE. Projections detach the activations and all five indexer parameters, including
LayerNorm weight and bias. [Miles Kimi-K3.1 training integration](https://github.com/radixark/miles/pull/4666)

## Precision profiles

| Profile | Q and K | FP32 head weights | Final column scale |
| --- | --- | --- | --- |
| `dsa-indexer-bf16-v1` | BF16 | `raw_gate.float() * 0.015625` | Identity |
| `dsa-indexer-fp8-cache-v1` | E4M3FN | `(bf16(raw_gate.float() * 32**-0.5).float() * q_scale) * 128**-0.5` | `k_scale[c]` |

`dsa_indexer_weights_bf16(raw_gate)` prepares the BF16 profile weights.
`dsa_indexer_quantize_q_and_gate_fp8(index_q, raw_gate)` returns `q_fp8, q_scale, weights`
for the FP8 profile. For each head, it floors the absolute maximum at `1e-4`, multiplies by
the FP32 reciprocal constant `1/448`, and divides each BF16 value by that scale with
round-to-nearest FP32 division. Quantization saturates at ±448 and rounds to E4M3FN.
With BF16 `raw_gate=1` and FP32 `q_scale=1`, the weight is exactly
`0.015623331069946289`.

`dsa_indexer_quantize_k_fp8(index_k)` returns `k_fp8, k_scale`. It uses the same absolute
maximum floor, FP32 division by 448 to get the scale, FP32 division to compute its
reciprocal, and FP32 multiplication to scale each element before the saturating E4M3FN
cast. For a BF16 key with `amax=1.015625`, the scale is exactly `0.0022670200560241938`.
The SM90 profile accepts `scale_fmt=None` with linear FP32 scales.

The K writer's byte layout, FP8 codes, FP32 scales, and the rounded head weights
follow SGLang at `2dbfb2f6abf84e5571003113c3c779315d75f255`. The strict Q division and
top-2048 agreement are RL-Kernel profile guarantees. Upstream Triton approximate
division can choose a different E4M3FN code on a subnormal midpoint.
[SGLang index cache implementation](https://github.com/sgl-project/sglang/tree/2dbfb2f6abf84e5571003113c3c779315d75f255)

## Packed prefill and paged decode

`dsa_indexer_scores_prefill(q, keys, weights, row_starts, row_ends, contract=...)`
takes explicit valid half-open ranges, or accepts `cu_seqlens` and a packed
`query_start` for a contiguous slice of query rows. Pass `k_scale` for FP8 keys. For
query position `i` in a packed sequence starting at `s`, its range is `[s, i+1)`.
`packed_causal_ranges` supplies the same range vectors for selection.

`dsa_indexer_scores_decode(q, cache, weights, block_table, context_lens, contract=...)`
emits scores in logical history order. Its ranges are `[0, context_lens[r])`, including the
current token when its key has already been stored. `max_context_len` can specify a
padded output width. Unused table entries may contain sentinels. Profile A pages are
BF16 `[num_pages, page_size, 128]`. Profile B pages are `uint8 [num_pages, page_size * 132]`,
with default `page_size=64`. Each page has all its keys followed by all its little-endian
FP32 scales. Given physical page `p`, token offset `o`, and page stride `S` in bytes,
the key starts at `p*S + 128*o` and its scale starts at `p*S + 128*page_size + 4*o`.
The base pointer and page stride must be 4-byte aligned, the byte stride must be 1,
and the page stride must cover the whole page. `dsa_indexer_store_k_fp8(index_k, buf, loc)`
fuses BF16 quantization and cache mutation. `loc` accepts strided vectors of distinct,
in-range physical slots. External writers must initialize every visible key and scale.

For each valid column, the scorer starts from positive zero, accumulates each head dot
in dimension order 0 through 127, applies ReLU, multiplies by its FP32 head weight, and
accumulates weighted terms in head order 0 through 31. Each product uses `__fmul_rn`,
and each sum uses `__fadd_rn`. The FP8 scorer decodes E4M3FN to FP32 and applies the
key scale once after the head sum. Scales and activations used for numerical validation
are finite. The contiguous and paged kernels use the same arithmetic for each logical
key.

## Capture and replay

Keep the default `check=True` for untrusted inputs. It reads GPU metadata to check
values, including distinct cache slots. When the scheduler has already established
the invariants below, specify `check=False` on the store, decode and selection calls.
Shape, dtype, device and output layout checks still run. Use the trusted path with
persistent buffers to avoid host reads and temporary device allocations.

- Supply contiguous BF16 keys and distinct in-range contiguous int64 slots.
  Two writes to one slot are a race. Validate each scheduling update before replay.
- Keep `q` and `weights` contiguous. Use contiguous BF16 pages or the aligned FP8
  layout above. All slots in the visible range must already be initialized.
- Supply a contiguous int32 page table with valid physical pages for every visible
  token, contiguous int32 lengths in `[0, min(width, table_width * page_size)]`
  and an all-zero contiguous int32 vector. The width is a fixed Python integer.
- Use separate FP32 `scores [R, width]` and int32 `ids [R, 2048]` buffers.
  Scores must be contiguous. Indices can have row padding with unit column stride.
  The CUDA scorer writes directly to `out`. Keep tensor addresses stable on replay.

```python
# Profile B. Prepare these buffers and validate the schedule outside capture.
dsa_indexer_store_k_fp8(new_k, cache, slots, contract=contract, check=False)
dsa_indexer_scores_decode(
    q, cache, weights, table, lengths, contract=contract, check=False,
    max_context_len=width, zero_starts=zeros, out=scores,
)
dsa_indexer_topk(scores, zeros, lengths, contract=contract, check=False, out=ids)
```

Persist `dsa_indexer_provenance(contract)` with the training and rollout records
and compare them before using the results. It includes the precision profile,
scorer, selector, dtype, top-k, tie rule and RoPE dimension. A profile change can
change the selected set. The benchmark writes these fields independently of route
logging. End-to-end comparison belongs to the runtime that creates both records.

## Top-2048 handoff and validation

The scorer writes FP32 `-inf` outside every valid range. Pass the exact same ranges to
`dsa_indexer_topk(scores, row_starts, row_ends)`. A score of `-inf` inside a supplied range
is a selectable candidate. The selector emits request-local indices, favors the larger
index at equal score bits, ranks positive zero ahead of negative zero, and pads with
`-1`. The standalone contract pins `selector="stable_topk"`. When item 16 is
available, `DSAIndexerContract.kimi_k31(selector="item16")` explicitly selects it.
A missing requested selector fails at import. No import probes change the route.
Both paths use the same CUDA kernel. The item 16 call receives `check_ranges=False`
because the wrapper already validated the ranges or the scheduler supplied them. [Item 16 and its ordering contract](https://github.com/RL-Align/RL-Kernel/pull/932)

The sequential FP32 reference checks raw bits, including signed zero. The independent
FP64 reference checks mathematical accuracy on standard-normal inputs at
`atol=rtol=1e-4`. The fixed cancellation probes have exact FP32 `+0.0` with FP64 results
`0.0001201629638671875` for BF16 and `0.0009613037109375` for E4M3FN. Both profiles'
non-FMA probes produce `7.62939453125e-6`. Validation records scorer exactness,
isolated Q/K quantization error with the same head weights, and the end-to-end
BF16-to-FP8 profile delta. [Hopper validation](../assets/validation/kimi-k31-dsa-indexer/README.md)
