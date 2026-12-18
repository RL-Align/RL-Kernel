# Kimi-K3.1 DSA indexer validation

2026-12-06. PyTorch 2.14.0+cu130, CUDA 13.0, and a local `rl_engine._C` build with
C++20 and `TORCH_CUDA_ARCH_LIST=9.0a`. Import checks on both GPUs resolved the extension
from the item 15 worktree and confirmed the five DSA indexer symbols. The SM90 and
SM90a scorer disassembly contained FP32 multiply and add instructions and zero `FFMA`
instructions.

## Projection review follow-up

The projection route uses fixed-tile SM90 Triton GEMM with FP32 accumulation across the
full K dimension. The GPU regressions cover the `1 + 2^-10 - 1` residual in all three
projections and the row-26 projection-to-top-2048 path at `T=1` and `T=256` with 4096
keys. The latter runs with the ambient GEMM setting unset, set to `auto`, and set to
`cublaslt_nosplitk`, with the cuBLASLt startup configuration present. Packed-range
regressions exercise a CUDA default device with CPU and CUDA sequence boundaries.

Offline SM90 compilation produced BF16 MMA with FP32 accumulators and a final BF16
conversion for all three projection shapes. On NVIDIA H100 NVL (`cn273`, Slurm `19711824`),
with `RL_KERNEL_DET_GEMM_BACKEND` unset, `tests/ops/attention/test_dsa_indexer_k31.py`
passed **64 tests** (including the 3-projection `1 + 2^-10 - 1` cancellation check, the
`T=1` vs `T=256` end-to-end top-2048 invariance checks across `None`/`auto`/`cublaslt_nosplitk`,
and the `with torch.device("cuda"):` packed prefill checks), `tests/ops/indexer tests/ops/topk`
passed **99 tests (2 skipped)**, and the CPU-only run passed **32 tests (32 Hopper skips)**.

## Initial item 15 test results

| Suite | Environment | Result |
| --- | --- | --- |
| `tests/ops/attention/test_dsa_indexer_k31.py` | H200, `cn276`, Slurm `19712001` | 57 passed |
| `tests/ops/indexer tests/ops/topk` | H200, `cn276`, Slurm `19712001` | 99 passed, 2 skipped for the optional pinned DeepGEMM dependency |
| `tests/ops/attention/test_dsa_indexer_k31.py` | `CUDA_VISIBLE_DEVICES=""` | 31 passed, 26 Hopper skips |

Both profiles matched the sequential FP32 reference by raw bits and passed the FP64
accuracy gate on standard-normal inputs. The score and projection tests exercised
batch sizes 1, 17, 64, and 512. The scoring suite also covered row permutations, packed
causal bounds, chunked prefill, and paged decode. At 4096 and 8192 keys, the aligned
prefill and paged-decode scores and all 2048 selected local indices matched for both
profiles, including the all-`+0.0` tie cases. The handoff also distinguished `+0.0`
from `-0.0` and excluded padded `-inf` by passing the exact ranges.

The compiled SGLang fused writer and the RL-Kernel writer matched on 4,352 BF16
boundary rows at page size 64 and byte stride 8480. The paged scorer read the
SGLang-written pages with zero score bit differences against contiguous scoring.
The IEEE Q path matched its reference bytes and scale bits. The upstream Triton Q
path differed on 78 bytes, and its FP32 head weights matched exactly. The item 16
selector and the standalone fallback returned identical top-2048 indices in the
cross-check. [External parity results](external-parity-hopper-table.md),
[SGLang revision](https://github.com/sgl-project/sglang/tree/2dbfb2f6abf84e5571003113c3c779315d75f255),
[Item 16](https://github.com/RL-Align/RL-Kernel/pull/932)

## H100 NVL latency and drift

Slurm `19711824` on `cn273`, with 17 query rows and shuffled cache pages. Times are in
microseconds and are the median of five batches of 20 CUDA Graph replays. Strict
timings cover scorer launches with prevalidated metadata. PyTorch runs FP32 matmul,
ReLU, head aggregation, and range masking with TF32 disabled. The PyTorch batched
path uses the same logical key slice, already contiguous, to isolate score arithmetic
from cache gathering. The benchmark's minimum I/O bandwidth is based on logical input
and output sizes. Its HBM floor uses the H100 NVL specification of 3900 GB/s.
[Benchmark results](benchmark-h100-nvl-table.md), [GPU specifications](https://www.nvidia.com/en-us/data-center/h100/)

| Keys | BF16 strict prefill | BF16 strict paged | BF16 PyTorch prefill | FP8 strict prefill | FP8 strict paged | FP8 PyTorch prefill |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 22.9 | 23.3 | 26.7 | 23.2 | 23.5 | 28.8 |
| 2048 | 52.5 | 53.0 | 37.8 | 52.0 | 53.0 | 40.1 |
| 4096 | 86.8 | 87.5 | 54.7 | 87.7 | 88.2 | 57.6 |
| 16384 | 294.6 | 299.0 | 153.4 | 294.4 | 299.4 | 156.2 |
| 32768 | 564.8 | 570.9 | 301.0 | 562.5 | 570.6 | 305.2 |

Across the five lengths, strict prefill and paged decode had zero raw-bit score
differences and zero top-2048 rank mismatches. PyTorch's flattened and batched FP32
matmul paths also agreed on these inputs. Both strict non-FMA probes produced
`7.62939453125e-6` on the H100 NVL. The benchmark used the managed foreground
session and restored the keepalive as Slurm step `19711824.25`.

At 4096 keys, the scorer outputs in both profiles had zero raw-bit differences
against the sequential FP32 reference. Maximum absolute errors against the FP64
oracle were `8.17e-7` for BF16 and `6.71e-7` for prequantized FP8. Holding the rounded
head gate fixed, Q/K quantization contributed `0.14097` maximum absolute error and
`0.02620` RMSE. The full Profile B versus Profile A delta was `0.14297` maximum
absolute error, `0.02625` RMSE, and `98.65%` top-2048 set overlap. The lossless Q/K
probe with both scales equal to 1 produced `0.015625` for A and
`0.015623331069946289` for B.

Miles's pinned SM90 Triton scorer differed from strict BF16 scoring by at most
`1.19e-6`, with 10 differing top-2048 ranks and identical selected sets on the
same 4096-key inputs. The environment did not have the optional pinned DeepGEMM
package. [Miles source at the measured revision](https://github.com/radixark/miles/blob/164fafb77cf76d0d1fb7b4c370a3f6728e9f39a5/miles/kernels/attention/dsa/triton/indexer_fwd.py)

## Static checks

Black, isort, Ruff, Flake8, mypy on changed Python files, and `git diff --check`
passed. The full-repository mypy run reported the same 133 errors in 17 files as
the base commit `8990c226`.
