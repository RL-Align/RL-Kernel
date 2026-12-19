# Kimi K3.1 grouped expert validation on H100 NVL

RFC #924 item 22 uses the [grouped expert operator](../../../operators/mxfp4-grouped-expert-gemm.md)
with exact block-32 BF16 weight decoding, fixed BF16 tensor-core products
and FP32 accumulation. The strict path always applies routing weights in
SiTU before the BF16 store. The home combine folds the 16 returned slots
in router order without another multiplication.

## Comparing the two kernels

The [paired run](h100-weighted-comparison.json) compares the previous
`k31-mxfp4-tile16x128-sm90-v2` kernel at `3c9f2c6e` with
`k31-mxfp4-triton-sm90-v3` at `a3398c23` on one H100 NVL. Both runs select
`route_weight_placement="situ_glu"`. SHA-256 matched across the two runs
for packed weights, scales, latent inputs, route probabilities and upstream
gradients. The previous default applied weights after the down projection
and would change the comparison.

Each token selects the same 16 of 28 local experts. The two projections,
weighted activation and home combine run on one GPU with the EP=32 rank-0
layout. Routing, transport, latent projections and adapters are outside
this measurement. The forward uses `no_grad`. The backward measures the
vector-Jacobian product (VJP) for the owner inputs and route weights on a
retained graph. All timings are median CUDA-event milliseconds after three
warmups and seven samples. The last column counts changed BF16 elements
of the combined forward output out of `T × 3584`.

| Profile | T | v2 forward | v3 forward | v2 VJP | v3 VJP | BF16 changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A16 | 1 | 1.018 | 1.418 | 1.396 | 1.143 | 66 |
| W4A16 | 8 | 1.524 | 1.441 | 2.222 | 1.191 | 298 |
| W4A16 | 64 | 4.961 | 1.499 | 5.019 | 1.213 | 3,932 |
| W4A16 | 512 | 33.024 | 2.493 | 32.858 | 2.127 | 34,310 |
| W4A16 | 2048 | 129.446 | 6.511 | 128.496 | 5.858 | 143,604 |
| W4A16 | 4096 | 257.926 | 11.612 | 255.806 | 10.873 | 281,253 |
| W4A8 | 1 | 1.180 | 1.625 | 1.394 | 1.230 | 1 |
| W4A8 | 8 | 1.688 | 1.580 | 2.232 | 1.194 | 6 |
| W4A8 | 64 | 5.248 | 1.631 | 5.011 | 1.216 | 518 |
| W4A8 | 512 | 35.098 | 2.610 | 32.866 | 2.106 | 2,653 |
| W4A8 | 2048 | 137.526 | 6.740 | 128.509 | 5.876 | 13,447 |
| W4A8 | 4096 | 274.160 | 12.226 | 256.271 | 10.958 | 22,795 |

At T=4096, W4A16 forward improved **22.21×** and the VJP improved
**23.53×**. At T=1 the W4A16 eager forward took **39% longer**. Decoding
16 active W13 matrices needs 672 MiB of transient scratch even for this
single token. The decoder reuses these slots across windows at larger
expert counts. The largest W2 window uses 336 MiB.

**Compatibility.** Tensor cores change the summation order. At T=4096,
1.916% of W4A16 and 0.155% of W4A8 output elements changed. The largest
absolute difference was 1.526e-5 for both synthetic cases. Training and
rollout must use the same new profile, software stack and kernel identity.
The old `grouped-v1` profiles are rejected. The new profiles are
`k31-mxfp4-w4a16-grouped-v2` and `k31-mxfp4-w4a8-grouped-v2`.

## Comparison with active-expert BMM

A [separate run](h100-benchmark.json) decodes the same 16 active matrices
on each projection and calls `torch.bmm` for the baseline. It shares the
weighted SiTU, combine and, for W4A8, activation quantizer with v3. The
CUDA Graph column times only forward replay after warmup and capture.

| Profile | T | v3 eager ms | v3 graph ms | Decode + BMM ms |
| --- | ---: | ---: | ---: | ---: |
| W4A16 | 1 | 1.411 | 0.957 | 0.936 |
| W4A16 | 4096 | 11.668 | 11.617 | 9.797 |
| W4A8 | 1 | 1.824 | 1.074 | 1.164 |
| W4A8 | 4096 | 12.286 | 13.419 | 10.271 |

The strict W4A16 path took 1.19× the BMM time at T=4096. Eager v3
matched both BMM and graph replay bitwise in all 12 measured cases.
These results cover the sampled shapes and inputs only. The strict
contract fixes the tile order independently of cuBLAS and batch size.

## Training with all 896 experts active

Both [full-owner runs](h100-training.json) use synthetic W4A16 banks for
all 896 experts on one GPU at EP=1. Each of 4,096 tokens independently
selects 16 distinct experts. The 65,536 pre-dispatched rows produce 48 to
101 rows per expert. Timing starts after dispatch and includes both
projections, weighted SiTU and the local home combine. The forward records
autograd state. The VJP reuses the retained graph. The table gives medians
from the first run with five samples after two warmups. Memory is the peak
PyTorch allocation above the resident tensors for each timed operation.

| Adapters | Forward ms | VJP ms | Forward MiB | VJP MiB | Repeatable gradients |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 58.591 | 55.899 | 1,936.27 | 1,888.25 | 2 |
| Per-expert rank 8 on W13 and W2 | 67.746 | 85.967 | 2,501.27 | 5,085.25 | 6 |

With `alpha=8`, the repeated VJP returned identical bits for the two
owner inputs (latent rows and probabilities) and the four adapter matrices.
Outputs and gradients were finite. The measurements cover one owner MLP.
They exclude the outer model, optimization and inter-GPU communication.

A second run with the same bank fingerprints measured 66.749 ms forward
and 85.590 ms backward with adapters. After timing it shuffled all 4,096
tokens and split them into microbatches of 1, 2,048 and 2,047. Each
microbatch used the original global token IDs for dispatch. A single
canonical backward session processed them in reverse order. The combined
output, input gradient, route gradient and all four LoRA gradients matched
the unsplit run bit for bit.

## Correctness and checkpoint coverage

The grouped suite passed 86 tests. The wider MoE, SiTU, LoRA and EP
regression passed 750 tests including the grouped suite. Nine tests need
`deep_gemm`, two need the full second checkpoint shard and two need
optional quantization baselines. These 13 tests were skipped. Separate
extension, build and runtime layout checks passed 41 tests.

The [checkpoint audit](h100-qualification.json) uses layer 1 expert 0
from the second shard of
`moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16`.
It checks each tensor against its cached SHA-256 and the pinned first row.
Only expert 0 uses unmodified checkpoint data. The other 15 active experts
use deterministic row rotations. Inactive entries fill out the complete
896-expert address space.

- All 33,030,144 weights in W1, W3 and W2 matched the independent CPU
  decoder bitwise in FP32 and BF16.
- Each profile used 4,096 real-expert rows and 16 upstream gradients.
  All 65,536 route gradients matched the independent 256-virtual-thread
  reduction bitwise. There were zero FP32 or FP64 tolerance violations
  at `atol=rtol=1e-4`. Maximum absolute errors against FP64 were 7.213e-5
  for W4A16 and 7.876e-5 for W4A8.
- For both profiles the first token matched its singleton result at
  T=17, 64, 512 and 2048 for returned rows, combined output, row gradients,
  latent gradients and route gradients.
- With rank-2 per-expert adapters on both projections at T=17, sequential
  owner simulations for EP=2, 4, 8, 16 and 32 matched EP=1 for those five
  tensors and all four adapter gradients. The four full-bank SHA-256
  digests were unchanged.
- The #984 dispatcher at EP=1 matched the W4A16 owner output and both
  gradients bitwise. Physical multi-rank NCCL remains untested.

## Reproduction

The run used SM90a, Python 3.12.16, PyTorch 2.14.0+cu130, CUDA 13.0,
GCC 12.2, Triton 3.8.0 and seed 92422. Triton compiled the 128 × 256 × 64
tile with eight warps and three stages. The generated PTX contains
`wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16`.

Run from the repository root on SM90 with enough memory for the selected
bank size. The 896-expert packed bank occupies 15,722,348,544 bytes before
load-time validation copies, scratch and activations.

```bash
export PYTHONPATH="$PWD"
export RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1
TORCH_CUDA_ARCH_LIST=9.0a python setup.py build_ext --inplace
out=artifacts/kimi-k31-mxfp4-grouped-gemm
python -m pytest -q -ra tests/ops/moe tests/ops/activation/test_situ_glu*.py \
    tests/models/test_k31_lora.py tests/models/kimi_k31/test_moe_ep_contract.py
python -m pytest -q -ra tests/build/test_extension_smoke.py \
    tests/runtime/test_layout_compatibility.py tests/build/test_envs.py \
    tests/build/test_build_platform_collectives.py
python benchmarks/benchmark_kimi_k31_mxfp4_grouped_gemm.py \
    --tokens 1 8 64 512 2048 4096 --warmups 3 --samples 7 --graph --backward \
    --json "$out/benchmark.json"
python benchmarks/benchmark_kimi_k31_mxfp4_grouped_gemm.py \
    --tokens 4096 --warmups 2 --samples 5 --full-owner --json "$out/training.json"
```

For the checkpoint audit set `EXPERT_CACHE` to the directory containing
`weights.json` and six files named `<key>.bin`. The keys are the combinations
of `w1`, `w3` and `w2` with `.weight_packed` and `.weight_scale`.
Each JSON entry contains the corresponding `sha256` field. The
[pinned rows](../kimi-k31-mxfp4-dequant/shard-02-first-rows.json) give
shapes and checkpoint keys.

```bash
python benchmarks/validate_kimi_k31_mxfp4_grouped_gemm.py \
    --expert "$EXPERT_CACHE" --json "$out/qualification.json"
```

To repeat the historical comparison, use separate processes and matching
extension builds for each revision. Reuse the same benchmark input order
and seed. In both revisions set `route_weight_placement="situ_glu"`
explicitly on the EP=32 contract and home combine. Pass
`p_s=p.T.contiguous().flatten()` to the MLP and only the inverse permutation
to the combine. For each T use a separate CUDA generator seeded with
`92422 + T` for the upstream gradient. Compare the raw BF16 output bits
after verifying the four weight digests and each case's input digests.
