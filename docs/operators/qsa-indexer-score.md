# Qwen4 QSA indexer block scoring

QW4-22 produces forward-only FP32 logits for Qwen4-35B-A3B's block selector. Each query has four 128-element heads. Each complete four-token block supplies one shared key. Training and rollout can use the same strict scorer, or replay the selected block IDs.

## Inputs and request state

Import the golden functions from `rl_engine.kernels.ops.pytorch.indexer` and the native functions with the `_cuda` suffix from `rl_engine.kernels.ops.cuda.indexer`. Both packages export the model constants and profile type.

- `qsa_compress_keys_mean4(raw_keys, token_cu_seqlens, positions=None)` takes packed BF16 keys shaped `[T, 1, 128]`. In each complete group, it adds keys in token order in FP32, multiplies by 0.25, and rounds once to BF16. It returns pooled keys, int32 cumulative block counts, and the supplied int64 coordinates of each group's first token. Omitted positions start at zero for each request.
- `qsa_compress_keys_mean4_step(raw_keys, token_cu_seqlens, positions, state)` also returns the next `QsaCompressState`. Supply absolute positions shaped `[T]` or `[T, 3]` on every step. State holds BF16 `tail_keys[S, 3, 1, 128]`, int32 `tail_len[S]`, and int64 `tail_first_pos[S]` or `[S, 3]`. Initialize lengths to zero, reorder all three tensors with request identity, and reset reused slots. Each call's block offsets count completions in that call. The open group's tokens remain in the causal tail.
- The caller applies GemmaRMSNorm with the `1 + w` convention and epsilon `1e-6`, applies the model's rotary transform using the query or first-key coordinates, then casts to the selected profile. Both scoring operands use BF16 for `profile="bf16"` or scale-free E4M3FN for `profile="fp8"`.
- Packed scoring takes `q[T,4,128]`, `k[B,1,128]` (also `[B,128]`), query and key cumulative offsets `[S+1]`, and visible counts `[T]`. Paged scoring takes the same Q, `k_cache[P,page_size,1,128]`, `page_table[S,max_pages]`, **`seq_num_blocks[S]`**, `token_to_seq[T]`, and visible counts. The cache accepts nonnegative page, block, and element strides. CUDA uses vector loads for aligned keys with unit element stride and reads other views, including `backing[..., ::2]`, directly. All scoring metadata is int32 on the operands' device. Live page IDs identify physical pages. Unused table slots can hold sentinels. A request with one logical block in a 16-block page can expose at most one block.

`qsa_visible_blocks` uses the one-dimensional logical token index. Index 3 exposes the first block, index 7 the second, and padding at −1 exposes zero. Rotary coordinates may repeat in multimodal input. Eager validation defaults the output width to the largest logical block count, or zero for an empty batch. An explicit width may be smaller if every visible prefix fits.

## Score and selection

The sole bit-exact authority is the PyTorch seven-stage adjacent-pair tree. Each head multiplies 128 decoded values in FP32, adds adjacent products, then pairs adjacent sums until one value remains. ReLU maps nonpositive dots to positive zero and propagates NaN. The four heads contribute with unit weight in order `((r0 + r1) + r2) + r3`. Final NaNs have bits `0x7FC00000`. Every column outside the visible prefix has bits `0xFF800000`.

CUDA decodes E4M3FN through half to FP32. Each warp computes four products per lane using round-to-nearest intrinsics, reduces them locally, then shuffles at offsets 1, 2, 4, 8, and 16. The prefill kernel shares a 16-key tile among four query warps. Decode distributes independent keys across warps. The tree and head order apply to both layouts and profiles. The native op's `provenance(profile)` reports the kernel ID, backend, profile, FP32 accumulator, tree, and fallback status.

Pass the visible counts to the downstream selector so short rows receive the required −1 padding. For 513 tied candidates it returns local IDs 512 through 1 in descending order.

```python
from rl_engine.kernels.ops.cuda.indexer import qsa_indexer_score_packed_cuda
from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

logits = qsa_indexer_score_packed_cuda(q, k, query_cu, block_cu, visible, profile="bf16")
ids = stable_topk_per_row_cuda(logits, torch.zeros_like(visible), visible, top_k=512)
```

## CUDA Graph replay

Validate each metadata snapshot before installing it. Both layouts retain host-side tensor structure checks during capture. With `validate=False` and an explicit integer width, scoring reads all metadata values on device. Compression sizes its outputs per call and uses eager metadata validation.

```python
from rl_engine.kernels.ops.cuda.indexer import (
    qsa_indexer_score_paged_cuda,
    validate_qsa_paged_metadata,
)

# The initial static tensors hold a valid snapshot. W is the fixed output width.
static = (pages, counts, seq, visible)
kwargs = dict(logits_width=W, profile="fp8")
validate_qsa_paged_metadata(q, cache, *static, **kwargs)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    logits = qsa_indexer_score_paged_cuda(q, cache, *static, validate=False, **kwargs)

# On the replay stream, copy a validated snapshot to the captured addresses.
for snapshot in snapshots:
    validate_qsa_paged_metadata(q, cache, *snapshot, **kwargs)
    for dst, src in zip(static, snapshot):
        dst.copy_(src)
    graph.replay()
    consume(logits)  # consume before the next replay overwrites these logits
```

## H200 timings

Measured on one NVIDIA H200 (SM90), PyTorch 2.14.0+cu130 and CUDA 13.0. Each packed request exposes all B blocks to all T queries. Inputs are CUDA-generated normals with seed 22 and standard deviation 1.5, cast to the specified profile. Timings exclude setup, metadata validation, compression, and selection. The CUDA column is the median of 15 event-timed graph replays divided by eight scoring calls per replay. Eager is the median of three calls to the tiled PyTorch tree with the same explicit width. All times are microseconds per scoring call.

| T | B | BF16 CUDA | BF16 eager | FP8 CUDA | FP8 eager |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 1.92 | 354.75 | 1.92 | 340.64 |
| 1 | 512 | 2.10 | 377.73 | 2.06 | 358.53 |
| 1 | 2048 | 2.25 | 371.04 | 2.29 | 369.18 |
| 1 | 8192 | 3.30 | 365.54 | 3.48 | 367.39 |
| 16 | 64 | 5.66 | 369.22 | 5.72 | 363.46 |
| 16 | 512 | 5.87 | 378.56 | 5.95 | 374.85 |
| 16 | 2048 | 7.50 | 383.46 | 7.52 | 376.06 |
| 16 | 8192 | 19.02 | 759.74 | 19.46 | 750.62 |
| 128 | 64 | 5.83 | 374.82 | 5.90 | 365.73 |
| 128 | 512 | 11.28 | 441.95 | 11.34 | 438.75 |
| 128 | 2048 | 34.73 | 1371.30 | 35.65 | 1381.41 |
| 128 | 8192 | 126.56 | 5094.82 | 130.18 | 5097.09 |
| 1024 | 64 | 11.24 | 445.70 | 11.45 | 445.92 |
| 1024 | 512 | 65.31 | 2612.29 | 67.19 | 2625.54 |
| 1024 | 2048 | 249.18 | 10105.57 | 256.21 | 10130.78 |
| 1024 | 8192 | 984.48 | 39910.72 | 1013.76 | 39996.89 |
| 4096 | 64 | 34.64 | 1373.12 | 35.55 | 1377.98 |
| 4096 | 512 | 248.98 | 10121.63 | 256.20 | 10100.67 |
| 4096 | 2048 | 984.51 | 39991.87 | 1012.90 | 40166.50 |
| 4096 | 8192 | 3925.75 | 159609.18 | 4039.12 | 159894.74 |

## Numerical diagnostics

On 64 queries with 2,048 visible candidates each, the same CUDA stable top-512 selector processed each backend's FP32 scores. Sorting each row's selected IDs before comparison measures membership changes independently of ranking changes. All comparisons use the seed and scale above.

| Strict reference | Comparison | Maximum absolute score error | Rows with changed top-512 membership |
|---|---|---:|---:|
| BF16 | vLLM Triton prefill | 4.58e−5 | 0 / 64 |
| FP8 | vLLM Triton prefill | 0.0503845 | 5 / 64 |
| FP8 | SM90 FP8 `torch._scaled_mm`, unit scales, `use_fast_accum=False` | 0.0503845 | 5 / 64 |
| BF16 | Strict FP8 on the same pre-cast samples | 8.14102 | 64 / 64 |

The last row measures input quantization across profiles. For ordinary-range kernel accuracy, the tests instead widen each profile's exact decoded inputs to FP64 and check visible logits at `rtol=1e-4, atol=1e-4`. Separate bit-pattern tests cover overflow, subnormals, signed zero, and NaN.

The vLLM rows ran the unchanged prefill launcher and Triton kernel extracted from the pinned source with 64-block pages. An earlier one-query H200 comparison with only 64 visible candidates found 43 BF16 bit differences (maximum 7.63e−6) and 57 FP8 differences (maximum 7.84e−3). Every candidate fit in top-512 on that fixture. Strict parity across batching, layouts, and replay is governed by the adjacent-pair tree. [Pinned vLLM scoring source](https://github.com/vllm-project/vllm/blob/90d317c06a31765c1ab8326ac1afe60533be01a4/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py)

## Reproduce on Hopper

Run from the checkout in a CUDA PyTorch environment. The DSv4 selector regression requires the repository's pinned `dsv4` extra. A full build uses the following command in that environment.

```bash
export TMPDIR="${TMPDIR:-/tmp}/qwen4_qw4_22_tmp"
export TRITON_CACHE_DIR="${TMPDIR}/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"

KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1 \
  python setup.py build_ext --inplace --build-temp "${TMPDIR}/build"

python -m pytest -v -rs --basetemp="${TMPDIR}/pytest" tests/ops/indexer/
python -m benchmarks.benchmark_qsa_indexer_score
# In an environment with vLLM at the pinned revision:
# python -m benchmarks.benchmark_qsa_indexer_score --vllm
```

The H200 verification run compiled the updated bindings and QSA source with the full-build C++20 flags for SM90a and linked against the `93384d0f` base objects. The scorer uses explicit `__fmul_rn` and `__fadd_rn` at every arithmetic edge and rejects fast math.
