# Kimi K3.1 grouped experts on one H200

## Tested configuration

Run on 2026-12-13 with PyTorch 2.14.0+cu130, CUDA 13.0, GCC 12.2, SM90a,
C++20, `-O3` and precise FP32 math. The optimized build at `143b74eb`
uses `k31-mxfp4-tile16x128-sm90-v2`. The comparison build at `26206a05`
uses `k31-mxfp4-tile8x128-sm90-v1`, introduced in `fff4452d`. Both descend
from `9877b324` (item 10 `068fa75c`, item 21 `6e848c76`, common base
`8990c226`). In v2, 128 threads share weight decodes across consecutive
rows of one expert within a 16-row window. Each output keeps the original
ascending K or N order and separate FP32 multiply and add instructions.
The [operator guide](../../../operators/mxfp4-grouped-expert-gemm.md)
describes the rounding rules and operator API.

Slurm step `19862270.45` passed 451 tests in `tests/ops/moe`, including all
95 item 22 cases. Two item 10 cases needed the complete second shard.
Two optional comparisons needed `torchao` and `triton_kernels`. These four
cases were skipped. An existing item 21 test triggered a cuBLAS context
initialization warning. The item 22 file alone passed its 18 CPU cases on a
host without CUDA devices. The other 77 require SM90.

The MoE suite exercises full-width synthetic banks, isolated FP32 and FP64
audits, keyed adapter gradients, duplicate keys, reused key storage,
empty chunks, repeated backward, misaligned inputs and graph replay. It
tests invalid keys, offsets, inverse maps and route weights in isolated
CUDA processes. The precision thresholds come from `ws1-c1-v2` for SM90.
For W4A8 they are additional item 22 checks on decoded inputs. The tests
also compare MXFP8 codes and scales byte for byte at both quantization points.
One-hot inputs exercise every finite E2M1 and E8M0 combination in the
last K block. Unequal groups test short runs, 16-row boundaries and
misaligned loads against independent one-row launches on both projections.
The suite checks that an outdated CUDA kernel ID fails closed.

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

The v1 comparison against the independently built item 23 CUDA operator
from #931 (`0f13377d`) gave
zero differing bytes for activation outputs and input gradients, with and
without routing weights, and for weighted route gradients at 1, 17, 4095,
4096 and 65536 rows. The comparison used seed 92422. The SiTU-GLU
kernel source is unchanged in v2.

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

The same H200 ran the v1 baseline in Slurm step `19862270.42` and v2
in `19862270.45`. Both used seed 92422, two warmups and five CUDA event
samples per shape. The table reports medians. Each call computes both
projections, SiTU, return ordering and a weighted home combine with 16
equally populated active experts in one 28-expert bank. It excludes
transport, input dispatch, backward and LoRA. Speedup is v1 time divided
by v2 time. The old kernel shared weight decodes only for full, aligned
eight-row runs. T=17 and T=97 exercise runs that cross tile boundaries.

### Bitwise comparison

Outside the timed region the benchmark loaded the previous extension and
used the same tensors for both versions. All 18 configurations had zero
differing bit patterns in each of ten tensors. This covers 6,504,087,904
scalar comparisons in total. These include both FP32
projection accumulators and both FP32 input gradients before BF16 rounding,
the SiTU output and input gradient, the home output, returned-row gradient,
FP32 route gradient and folded latent gradient. The comparison reinterprets
the bits as integers and preserves the distinction between the two zeros.
The two builds also retained the same packed-weight hashes.

A separate local check in step `19862270.47` compared the installed v2
extension and backend with the archived v1 extension and backend. With
seed 92422, 37 tokens selected 16 of 28 experts each, giving 17–26 rows
per expert. Both profiles and placements each ran the seven adapter
configurations described above. All 232 tensor comparisons across 28 cases
matched bitwise. They covered the expert rows, home outputs, row gradients,
owner and latent input gradients, route gradients and every active LoRA
parameter gradient. Shared adapters used rank-local gradients. This run
was separate from the timings. All 12 selected installation tests passed.

### Interpreting the timings

The BMM comparison expands all 16 active experts on every call, with
matching activations, quantization policy, SiTU and combine. It rounds the
GEMM differently. The final column counts differing BF16 output elements
between **v2 and BMM**. The packed kernel wins at T=1. Active-only BMM
is faster at the other sizes. At T=16 the isolated W4A16 FC2 projection
in a separate development run was about 4% slower than v1, while the
complete local forward improved by 1.25×.

The TFLOP/s, bandwidth and roof columns describe v2. Useful TFLOP/s counts
both projections. GB/s counts active packed weights once, owner input,
routing weights and combined output. It is a logical lower bound on
traffic. Roof percentages use a measured 4027.18 GB/s device copy. Peaks
are incremental allocations above resident inputs.

| Profile | T | v1 ms | v2 ms | Speedup | BMM ms | TFLOP/s | GB/s | Roof % | v2 peak MiB | BMM peak MiB | BF16 differences vs BMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A16 | 1 | 1.769 | 0.739 | 2.39× | 1.000 | 1.430 | 380.091 | 9.438 | 0.66 | 672.19 | 62 |
| W4A16 | 8 | 1.504 | 1.165 | 1.29× | 1.006 | 7.258 | 241.838 | 6.005 | 5.25 | 673.50 | 239 |
| W4A16 | 16 | 2.072 | 1.662 | 1.25× | 0.999 | 10.176 | 170.118 | 4.224 | 10.50 | 675.00 | 1,292 |
| W4A16 | 17 | 9.820 | 2.188 | 4.49× | 0.999 | 8.213 | 129.275 | 3.210 | 12.11 | 675.19 | 1,032 |
| W4A16 | 64 | 5.497 | 4.276 | 1.29× | 1.032 | 15.818 | 67.477 | 1.676 | 42.00 | 684.00 | 3,875 |
| W4A16 | 97 | 14.532 | 6.544 | 2.22× | 1.061 | 15.666 | 44.707 | 1.110 | 63.76 | 690.19 | 7,244 |
| W4A16 | 512 | 39.094 | 29.704 | 1.32× | 1.724 | 18.219 | 11.553 | 0.287 | 336.03 | 768.00 | 34,303 |
| W4A16 | 2048 | 154.230 | 116.483 | 1.32× | 4.499 | 18.584 | 4.554 | 0.113 | 1344.12 | 1360.00 | 143,340 |
| W4A16 | 4096 | 307.669 | 232.246 | 1.32× | 8.177 | 18.641 | 3.359 | 0.083 | 2688.25 | 2720.00 | 279,827 |
| W4A8 | 1 | 1.823 | 0.846 | 2.15× | 1.096 | 1.249 | 331.888 | 8.241 | 0.66 | 672.57 | 21 |
| W4A8 | 8 | 1.436 | 1.281 | 1.12× | 1.111 | 6.603 | 219.993 | 5.463 | 5.25 | 676.58 | 1 |
| W4A8 | 16 | 1.990 | 1.722 | 1.16× | 1.105 | 9.821 | 164.178 | 4.077 | 10.50 | 682.09 | 8 |
| W4A8 | 17 | 9.812 | 2.277 | 4.31× | 1.115 | 7.892 | 124.217 | 3.084 | 12.11 | 681.73 | 86 |
| W4A8 | 64 | 5.784 | 4.515 | 1.28× | 1.157 | 14.981 | 63.905 | 1.587 | 42.00 | 708.61 | 173 |
| W4A8 | 97 | 15.042 | 7.018 | 2.14× | 1.188 | 14.608 | 41.688 | 1.035 | 63.76 | 727.49 | 1,353 |
| W4A8 | 512 | 41.849 | 31.511 | 1.33× | 2.171 | 17.174 | 10.891 | 0.270 | 336.03 | 964.88 | 3,408 |
| W4A8 | 2048 | 165.210 | 123.837 | 1.33× | 6.208 | 17.480 | 4.283 | 0.106 | 1344.12 | 1843.50 | 16,153 |
| W4A8 | 4096 | 329.388 | 246.797 | 1.33× | 11.541 | 17.542 | 3.161 | 0.078 | 2688.25 | 3286.00 | 32,699 |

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
The test, audit and benchmark use seed 92422. For the bitwise comparison,
set `PREVIOUS_EXTENSION` to the path of a trusted v1 `_C*.so` built at
`26206a05` for the same Python, CUDA and PyTorch ABI. Omit the
`--compare-extension` option for timing alone. The measured SHA-256 values
identify the exact binaries used here.

- v1 `d1f4e377ba6b7ed9560b63722bb53f7f0d7dd1151c7b1f57480931310edad819`
- v2 `7d46d921447d9118c6731359b9c97c6a46d6092f06db4a90cf13de990edab493`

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
python -m pytest -q -ra -o junit_family=legacy --junitxml="$out/v2-suite.xml" tests/ops/moe
python benchmarks/benchmark_kimi_k31_mxfp4_grouped_gemm.py \
    --tokens 1 8 64 512 2048 4096 16 17 97 --samples 5 --warmups 2 \
    --compare-extension "$PREVIOUS_EXTENSION" --json "$out/bitwise-v2.json"
python benchmarks/validate_kimi_k31_mxfp4_grouped_gemm.py \
    --expert "$EXPERT_CACHE" --router "$ROUTER_984" --dispatcher "$DISPATCHER_984" \
    --json "$out/qualification-v2.json"
```
