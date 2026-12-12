# Kimi K3.1 grouped experts on one H200

## Tested configuration

Run on 2026-12-13 with PyTorch 2.14.0+cu130, CUDA 13.0, GCC 12.2, SM90a,
C++20, `-O3` and precise FP32 math. The implementation is `fff4452d`
on integration commit `9877b324` (item 10 `068fa75c`, item 21 `6e848c76`,
common base `8990c226`). The strict kernel ID is
`k31-mxfp4-tile8x128-sm90-v1`. The flat grid uses 128 threads and shares
decodes within eight-row uniform groups. Each output follows one ascending
K or N reduction. The [operator guide](../../../operators/mxfp4-grouped-expert-gemm.md)
describes the rounding rules and operator API.

Slurm step `19862270.28` passed 448 tests in `tests/ops/moe`, including all
92 item 22 cases. Two item 10 cases needed the complete second shard.
Two optional comparisons needed `torchao` and `triton_kernels`. These four
cases were skipped. An existing item 21 test triggered a cuBLAS context
initialization warning. The item 22 file alone passed its 18 CPU cases on a
host without CUDA devices. The other 74 require SM90.

The MoE suite exercises full-width synthetic banks, isolated FP32 and FP64
audits, keyed adapter gradients, duplicate keys, reused key storage,
empty chunks, repeated backward, misaligned inputs and graph replay. It
tests invalid keys, offsets, inverse maps and route weights in isolated
CUDA processes. The precision thresholds come from `ws1-c1-v2` for SM90.
For W4A8 they are additional item 22 checks on decoded inputs. The tests
also compare MXFP8 codes and scales byte for byte at both quantization points.

For the complete home fold, two tokens selected the same 16 distinct
experts in different orders on a single owner. The oracle computed each
projection and backward pass directly in router order. In both profiles
and both placements it found zero differing bit patterns in the returned
rows, combined outputs, returned-row gradients, owner input gradients,
latent gradients, route gradients and all four shared adapter gradients.

### Precision across the owner MLP

Each profile and placement ran with no adapters, shared adapters or
per-expert adapters. Each adapter layout covered FC1 alone, FC2 alone and
both together, with rank 3, nonzero B and scale 1.1. Each case used three
rows. Per-expert cases used local experts 0 and 27. Across all 28 cases
the staged FP32 reference matched all observed BF16 outputs and gradients
and the owner FP32 routing derivative bitwise. Isolated FP32 and FP64
checks used the rounded inputs of each stage. No element exceeded its
threshold.

The diagnostic below omits intermediate BF16 rounding, including the
adapter rank activation. FC1 was the first observed projection to differ
in every case. The table reports maximum absolute differences and total
elements per reference precision. These values include rounding effects
from preceding stages. The isolated operation bounds apply only when the
stage inputs are identical. Only weighted SiTU computes an owner `dp`.

| Tensor | Cases | Elements | FP32 max | FP64 max |
| --- | ---: | ---: | ---: | ---: |
| z1 | 28 | 516,096 | 0.00507462 | 0.00507452 |
| h | 28 | 258,048 | 0.00452328 | 0.00452308 |
| y | 28 | 301,056 | 0.00144696 | 0.00144690 |
| dh | 28 | 258,048 | 0.00385523 | 0.00385594 |
| dz1 | 28 | 516,096 | 0.00194818 | 0.00194839 |
| dx | 28 | 301,056 | 0.00138435 | 0.00138409 |
| dp | 14 | 42 | 0.00188786 | 0.00188707 |
| da13 | 16 | 2,494,464 | 0.00128217 | 0.00128274 |
| db13 | 16 | 4,276,224 | 0.00399154 | 0.00399184 |
| da2 | 16 | 2,138,112 | 0.00625354 | 0.00625346 |
| db2 | 16 | 2,494,464 | 0.00162289 | 0.00162274 |

### Independent activation comparison

The independently built item 23 CUDA operator from #931 (`0f13377d`) gave
zero differing bytes for activation outputs and input gradients, with and
without routing weights, and for weighted route gradients at 1, 17, 4095,
4096 and 65536 rows. The comparison used seed 92422.

## Checkpoint and routing

The cached six tensors of layer 1 expert 0 came from shard 02 of
`moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16`.
The audit checked each tensor's SHA-256 and the pinned first rows before
loading. Only expert 0 uses unmodified checkpoint data. The other 15 active
experts use deterministic row rotations. The full 896-expert address space
tests 64-bit indexing through global expert 895.

For each profile, 4096 BF16 inputs and 16 independent upstream batches gave
65,536 route dots. Both profiles had zero bit differences from the independent
32-lane, four-accumulator reference and zero violations against FP32 and
FP64 reductions at `atol=rtol=1e-4`. The maximum absolute errors against
FP64 were `4.72218e-5` (W4A16) and `4.58881e-5` (W4A8).

| Coverage | Result |
| --- | --- |
| Batch prefixes | The first token at T=1 matched T=17, 64, 512 and 2048 for both profiles and both placements without adapters. Returned rows, combined output, row and latent gradients and route gradients had zero differing bits. |
| Simulated EP | At T=17, EP 2, 4, 8, 16 and 32 matched EP=1 on a single H200. All four configurations had zero differing bits for the same five tensors and four per-expert adapter gradients. Both projections used rank 2 and scale 1.1. |
| Frozen dispatcher | The #984 constructor and dispatcher (`03e363f3`, EP=1) exchanged 272 rows through the explicit W4A16 weighted SiTU payload under `no_grad`. Returned outputs, input and route gradients matched item 21 ordering bitwise, including key `INT64_MAX`. |
| Packed weights | SHA-256 was unchanged for both code and both scale buffers in the full bank. |
| Physical EP | Multi-rank NCCL was not exercised. Globally shared trainable adapters require a cross-rank reducer. |

## Exclusive forward timings

Slurm step `19862270.20` measured the integrated build. Step `19862270.16`
measured a development scalar kernel before introducing eight-row reuse.
Both ran on the same H200 using seed 92422, two warmups and five CUDA event
samples per shape. The table shows medians. This is local owner compute
with 16 equally populated active experts in one 28-expert bank, plus
return ordering and a weighted home combine. It excludes transport, input
dispatch, backward and LoRA.

The BMM comparison expands all 16 active experts on every call, with
matching activations, quantization policy, SiTU and combine. It rounds the
GEMM differently. The final column counts differing BF16 output elements
against that comparison. The packed kernel remains slower at every size.
Useful TFLOP/s counts both projections. GB/s counts active packed weights
once, owner input, routing weights and combined output. It is a logical
lower bound on traffic. Roof percentages use a measured 4081.05 GB/s
device copy. Peaks are incremental allocations above resident inputs.

| Profile | T | Scalar ms | Packed ms | BMM ms | TFLOP/s | GB/s | Roof % | Packed peak MiB | BMM peak MiB | BF16 differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A16 | 1 | 1.755 | 1.769 | 0.989 | 0.597 | 158.761 | 3.890 | 0.66 | 672.19 | 62 |
| W4A16 | 8 | 10.114 | 1.483 | 1.006 | 5.702 | 189.994 | 4.656 | 5.25 | 673.50 | 239 |
| W4A16 | 64 | 76.424 | 5.496 | 1.040 | 12.309 | 52.506 | 1.287 | 42.00 | 684.00 | 3,875 |
| W4A16 | 512 | 607.388 | 39.136 | 1.727 | 13.828 | 8.769 | 0.215 | 336.03 | 768.00 | 34,303 |
| W4A16 | 2048 | 2426.017 | 154.230 | 4.509 | 14.035 | 3.439 | 0.084 | 1344.12 | 1360.00 | 143,340 |
| W4A16 | 4096 | 4849.810 | 307.698 | 8.351 | 14.070 | 2.535 | 0.062 | 2688.25 | 2720.00 | 279,827 |
| W4A8 | 1 | 1.841 | 1.901 | 1.093 | 0.556 | 147.736 | 3.620 | 0.66 | 672.57 | 1 |
| W4A8 | 8 | 10.232 | 1.450 | 1.105 | 5.832 | 194.313 | 4.761 | 5.25 | 676.58 | 3 |
| W4A8 | 64 | 76.518 | 5.835 | 1.148 | 11.593 | 49.453 | 1.212 | 42.00 | 708.61 | 1,219 |
| W4A8 | 512 | 607.627 | 41.895 | 2.171 | 12.917 | 8.191 | 0.201 | 336.03 | 964.88 | 7,808 |
| W4A8 | 2048 | 2427.580 | 165.210 | 6.209 | 13.103 | 3.211 | 0.079 | 1344.12 | 1843.50 | 13,764 |
| W4A8 | 4096 | 4856.275 | 329.445 | 11.547 | 13.141 | 2.368 | 0.058 | 2688.25 | 3286.00 | 32,767 |

The 28-expert packed bank occupies 491,323,392 bytes. The load-time validation
clones of 327,548,928 and 163,774,464 bytes become the resident banks.
The benchmark releases the original input allocations before timing.
A full layer contains 15,722,348,544 packed bytes including scales, versus
59,190,018,048 bytes in BF16. The measured peaks include activation
and validation scratch. Neither production GEMM materializes a weight
matrix or its transpose in global memory.

## Reproduction

Run from the repository root in a CUDA environment with a visible SM90 GPU.
The measured build was cross-compiled for SM90a on a CPU host. Its local
build driver selected the Hopper extension sources at configuration time.
The commands below select the same target on a GPU host.
The test, audit and benchmark use seed 92422. The measured extension
had SHA-256 `d1f4e377ba6b7ed9560b63722bb53f7f0d7dd1151c7b1f57480931310edad819`.
The validation command uses an item 10 expert cache with `weights.json`
and six `w{1,2,3}.weight_{packed,scale}.bin` files. The optional router
and dispatcher arguments select the reviewed #984 Python sources by hash.
Raw timing samples and local reports stay in `artifacts/`.

```bash
export PYTHONPATH="$PWD"
export RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1
TORCH_CUDA_ARCH_LIST=9.0a python setup.py build_ext --inplace
out=artifacts/kimi-k31-mxfp4-grouped-gemm
mkdir -p "$out"
python -m pytest -q -ra -o junit_family=legacy --junitxml="$out/matrix.xml" tests/ops/moe
python benchmarks/benchmark_kimi_k31_mxfp4_grouped_gemm.py \
    --tokens 1 8 64 512 2048 4096 --samples 5 --warmups 2 --json "$out/tiled.json"
python benchmarks/validate_kimi_k31_mxfp4_grouped_gemm.py \
    --expert "$EXPERT_CACHE" --router "$ROUTER_984" --dispatcher "$DISPATCHER_984" \
    --json "$out/qualification.json"
```
