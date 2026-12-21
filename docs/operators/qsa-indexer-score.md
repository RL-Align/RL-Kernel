# Qwen4 QSA indexer block scoring

QW4-22 produces forward-only FP32 logits for Qwen4-35B-A3B's block selector. Each query has four 128-element heads. Each complete four-token block supplies one shared key. Training and rollout can use the same strict scorer, or replay the selected block IDs.

## Inputs and request state

Import the golden functions from `rl_engine.kernels.ops.pytorch.indexer` and the native functions with the `_cuda` suffix from `rl_engine.kernels.ops.cuda.indexer`. Both packages export the model constants and profile type.

- `qsa_compress_keys_mean4(raw_keys, token_cu_seqlens, positions=None)` takes packed BF16 keys shaped `[T, 1, 128]`. In each complete group, it adds keys in token order in FP32, multiplies by 0.25, and rounds once to BF16. It returns pooled keys, int32 cumulative block counts, and the supplied int64 coordinates of each group's first token. Omitted positions start at zero for each request.
- `qsa_compress_keys_mean4_step(raw_keys, token_cu_seqlens, positions, state)` also returns the next `QsaCompressState`. Supply absolute positions shaped `[T]` or `[T, 3]` on every step. State holds BF16 `tail_keys[S, 3, 1, 128]`, int32 `tail_len[S]`, and int64 `tail_first_pos[S]` or `[S, 3]`. Initialize lengths to zero, reorder all three tensors with request identity, and reset reused slots. Each call's block offsets count completions in that call. The open group's tokens remain in the causal tail.
- The caller applies GemmaRMSNorm with the `1 + w` convention and epsilon `1e-6`, applies the model's rotary transform using the query or first-key coordinates, then casts to the selected profile. Both scoring operands use BF16 for `profile="bf16"` or scale-free E4M3FN for `profile="fp8"`.
- Packed scoring takes `q[T,4,128]`, `k[B,1,128]` (also `[B,128]`), query and key cumulative offsets `[S+1]`, and visible counts `[T]`. Paged scoring takes the same Q, `k_cache[P,page_size,1,128]`, `page_table[S,max_pages]`, **`seq_num_blocks[S]`**, `token_to_seq[T]`, and visible counts. The cache accepts nonnegative page, block, and element strides. CUDA uses vector loads for aligned keys with unit element stride and reads other views, including `backing[..., ::2]`, directly. All scoring metadata is int32 on the operands' device. Live page IDs identify physical pages. Unused table slots can hold sentinels. A request with one logical block in a 16-block page can expose at most one block.

`qsa_visible_blocks` uses the request-local logical token index. Index 3 exposes the first block, index 7 the second, and padding at −1 exposes zero. Rotary coordinates may repeat. Transpose axis-major mRoPE positions from `[3,T]` to `[T,3]` before compression, including when `T=3`.

For example, seven accepted tokens leave one committed block and three pending keys. Appending token 7 emits one new block with the coordinates saved for token 4. After transforming and appending it, supply both blocks to packed scoring or set `seq_num_blocks=[2]` for paged scoring. The query at index 7 sees both blocks.

Eager scoring defaults the output width to the largest logical block count, or zero for an empty batch. A smaller explicit width is valid when all visible prefixes fit. Zero requests require empty Q and empty packed K. Paged storage may still be reserved, and a request with no queries can have keys.

## Score and selection

The sole bit-exact authority is the PyTorch seven-stage adjacent-pair tree. Each head multiplies 128 decoded values in FP32, adds adjacent products, then pairs adjacent sums until one value remains. ReLU maps nonpositive dots to positive zero and propagates NaN. The four heads contribute with unit weight in order `((r0 + r1) + r2) + r3`. Final NaNs have bits `0x7FC00000`. Every column outside the visible prefix has bits `0xFF800000`.

CUDA decodes E4M3FN through half to FP32. Each warp computes four products per lane using round-to-nearest intrinsics, reduces them locally, then shuffles at offsets 1, 2, 4, 8, and 16. The prefill kernel shares a 16-key tile among four query warps. Decode distributes independent keys across warps. The tree and head order apply to both layouts and profiles. The native op's `provenance(profile)` reports the kernel ID, backend, profile, FP32 accumulator, tree, and fallback status.

Both scoring layouts produce **request-local columns**. In each row, column zero is the first block of that row's request, including for packed prefill and padded widths. Use [QW4-23](../contracts/qsa_block_select.md) `qsa_select_blocks(logits, query_positions, contract=contract)` with request-local logical positions. For graph capture, pass a validated host `max_position` bound. The separate `qsa_select_blocks_packed` API requires a score matrix with all requests' block columns concatenated. Padding local scores to the combined width can silently change the selected IDs for later requests.

The lower-level selector takes the visible counts directly so short rows receive the required −1 padding. For 513 tied candidates it returns local IDs 512 through 1 in descending order.

```python
import torch

from rl_engine.kernels.ops.cuda.indexer import qsa_indexer_score_packed_cuda
from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

# The selector reads the stored int32 counts. Resolve lazy negative views first.
ends = visible.resolve_neg()
logits = qsa_indexer_score_packed_cuda(q, k, query_cu, block_cu, ends, profile="bf16")
ids = stable_topk_per_row_cuda(logits, torch.zeros_like(ends), ends, top_k=512)
```

Whole-request and incremental compression resolve lazy negative cumulative offsets before allocating block offsets and tail lengths. The CUDA backend requires callable packed, paged and compression bindings. `qsa_indexer_score_provenance` checks the requested backend and describes its capability (`evidence_kind="backend_capability"`). Record a profiler trace when verifying which kernels a workload actually launched.

## CUDA Graph replay

Validate each metadata snapshot before installing it. Buffers must match the captured shapes, dtypes and devices. Both layouts retain host-side tensor structure checks during capture. Only the boolean `False` with an explicit integer width skips content validation. Compression sizes its outputs per call and uses eager metadata validation.

```python
import torch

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
    # A valid snapshot may have a different page table size. Avoid copy_ broadcasting.
    if any(dst.shape != src.shape for dst, src in zip(static, snapshot, strict=True)):
        raise ValueError("snapshot shapes must match the captured buffers")
    for dst, src in zip(static, snapshot, strict=True):
        dst.copy_(src)
    graph.replay()
    consume(logits)  # consume before the next replay overwrites these logits
```

## H200 timings

Measured on one NVIDIA H200 (SM90), PyTorch 2.14.0+cu130 and CUDA 13.0. Each packed request exposes all B blocks to all T queries. Inputs are CUDA-generated normals with seed 22 and standard deviation 1.5, cast to the specified profile. The benchmark warms up each implementation once. Timings exclude setup, metadata validation, compression, and selection. The CUDA column is the median of 15 event-timed graph replays divided by eight scoring calls per replay. Eager is the median of three calls to the tiled PyTorch tree with the same explicit width. All times are microseconds per scoring call.

| T | B | BF16 CUDA | BF16 eager | FP8 CUDA | FP8 eager |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 1.94 | 385.63 | 1.97 | 358.11 |
| 1 | 512 | 2.12 | 407.10 | 2.11 | 379.23 |
| 1 | 2048 | 2.31 | 392.77 | 2.33 | 386.56 |
| 1 | 8192 | 3.46 | 383.74 | 3.65 | 402.78 |
| 16 | 64 | 5.79 | 395.94 | 5.84 | 386.75 |
| 16 | 512 | 5.95 | 397.41 | 6.04 | 385.76 |
| 16 | 2048 | 7.61 | 402.78 | 7.63 | 388.13 |
| 16 | 8192 | 19.30 | 749.73 | 19.91 | 759.33 |
| 128 | 64 | 5.95 | 384.96 | 6.04 | 384.35 |
| 128 | 512 | 11.42 | 444.26 | 11.69 | 441.66 |
| 128 | 2048 | 35.36 | 1361.02 | 36.34 | 1377.60 |
| 128 | 8192 | 129.06 | 5069.66 | 132.62 | 5053.98 |
| 1024 | 64 | 11.49 | 447.42 | 11.61 | 448.48 |
| 1024 | 512 | 66.64 | 2602.66 | 68.40 | 2608.61 |
| 1024 | 2048 | 254.03 | 9978.82 | 261.10 | 10054.59 |
| 1024 | 8192 | 1005.13 | 39579.07 | 1033.56 | 39633.31 |
| 4096 | 64 | 35.44 | 1380.80 | 36.29 | 1374.94 |
| 4096 | 512 | 254.21 | 10016.03 | 261.24 | 9981.09 |
| 4096 | 2048 | 1005.30 | 39715.81 | 1033.49 | 39558.69 |
| 4096 | 8192 | 4005.42 | 158214.34 | 4119.67 | 158079.33 |

## Selection diagnostics on H200

The comparison used the same H200 with PyTorch 2.14.0+cu130, CUDA 13.0 and Triton 3.8.0. A CUDA generator seeded with 22 produced Q then K as FP32 standard normals, scaled by 1.5 before casting. Each of the 64 queries saw all 2,048 candidates. The same CUDA stable top-512 selector processed each backend's scores.

| Strict reference | Comparison | Max visible absolute error | Membership changed | Ordered IDs changed |
|---|---|---:|---:|---:|
| BF16 | vLLM Triton prefill | 4.58e−5 | 0 / 64 | 0 / 64 |
| FP8 | vLLM Triton prefill | 0.0503845 | 5 / 64 | 64 / 64 |
| FP8 | SM90 FP8 `torch._scaled_mm`, unit scales, `use_fast_accum=False` | 0.0503845 | 5 / 64 | 64 / 64 |
| BF16 | Strict FP8 on the same pre-cast samples | 8.14102 | 64 / 64 | 64 / 64 |

`top512_changed` compares sorted IDs to measure membership. `top512_ordered_changed` compares the original ordered IDs and includes every membership change. For FP8 versus vLLM, 59 rows selected the same blocks in a different order. Reuse the strict scorer and selector or replay the ordered IDs when exact selection is required. Score error excludes masked columns because the upstream kernel can leave them unwritten.

The last row measures input quantization across profiles. For ordinary-range kernel accuracy, the tests instead widen each profile's exact decoded inputs to FP64 and check visible logits at `rtol=1e-4, atol=1e-4`. Separate bit-pattern tests cover overflow, subnormals, signed zero, and NaN.

The vLLM rows ran the unchanged `_prefill_logits` launcher and Triton kernel extracted from the [pinned vLLM source](https://github.com/vllm-project/vllm/blob/90d317c06a31765c1ab8326ac1afe60533be01a4/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py) with 64-block pages and PDL disabled. An earlier one-query H200 comparison with only 64 visible candidates found 43 BF16 bit differences (maximum 7.63e−6) and 57 FP8 differences (maximum 7.84e−3). Every candidate fit in top-512 on that fixture. Strict parity across batching, layouts, and replay is governed by the adjacent-pair tree.

## Reproduce on Hopper

Run from the checkout in a CUDA PyTorch environment. The DSv4 selector regression requires the repository's pinned `dsv4` extra. A full build uses the following command in that environment.

```bash
work_dir=$(mktemp -d)
export TRITON_CACHE_DIR="$work_dir/triton"

KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1 \
  python setup.py build_ext --inplace --build-temp "$work_dir/build"

python -m pytest -v -rs --basetemp="$work_dir/pytest" tests/ops/indexer/
python -m pytest -q -ra tests/ops/topk/test_stable_topk{,_cuda}.py
python -m pytest -q -ra tests/contracts/operators/test_qsa_block_select_contract.py \
  tests/ops/attention/test_qsa_block_select_cuda.py
python -m benchmarks.benchmark_qsa_indexer_score
# In an environment with vLLM at the pinned revision:
# python -m benchmarks.benchmark_qsa_indexer_score --vllm
```

The H200 run used the scorer at `df779388` on top of `ae642c06`. The incremental build compiled the bindings, the QSA source and the other changed CUDA sources for SM90a with C++20 and reused unchanged objects from `93384d0f`. The scorer uses explicit `__fmul_rn` and `__fadd_rn` at each arithmetic edge and rejects fast math.
