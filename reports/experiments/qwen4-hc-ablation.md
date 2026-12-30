# QW4-44 CUDA hyper-connection ablation

RTX 5080 (SM120), WSL2, CUDA 12.8, PyTorch 2.9.1+cu128 and Triton 3.5.1.

Standalone execution on this branch (runs the BF16 cast, stream-order and
write-back rounding ablations plus PyTorch trace CUDA Graph timings without
external PR dependencies):

```sh
python -m pytest -q tests/validation/ablation/test_qwen4_hc_ablation.py
python -m benchmarks.operators.mhc.benchmark_qwen4_hc_ablation
```

Companion operator comparison (`--qw4-13` requires
[RL-Kernel QW4-13 at `fed6746b`](https://github.com/RL-Align/RL-Kernel/pull/946),
`--combine-norm` requires a checkout exposing the QW4-12 `hc_combine_norm_cuda`
fused/split entry points at `a1fd3c8e`, and `--vllm` loads
[vLLM Qwen4 HC at `937ab383`](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/models/qwen4_exp/nvidia/ops/hc.py)):

```sh
python -m benchmarks.operators.mhc.benchmark_qwen4_hc_ablation --qw4-13 --vllm --combine-norm
```

The `--vllm` benchmark separates two projection modes: `vllm_cublas` uses native
PyTorch/cuBLAS `F.linear` projections with vLLM's generic Triton HC operators,
while `vllm_shared_gemm` shares QW4-13's deterministic GEMMs to isolate the
`hc_silu`, `hc_gate_mix` and `hc_combine` epilogue arithmetic.

## Numerical results

The standalone cast, stream-order and product-rounding experiments share an
FP32 `F.linear` emulation. The drift counts use that reference. The separate
QW4-13 comparison uses the padded projection layout (256 rank rows, four
injection rows, twelve padding rows) for every mix variant.

- PDL on/off and `vllm_shared_gemm` produced identical `injection`, `mixed` and
  `residual` bits (`0` mismatches) at 1, 33 and 1024 tokens.
- Replacing the shared deterministic GEMMs with cuBLAS `F.linear` (`vllm_cublas`)
  drifted immediately at `injection` (3, 56 and 20 differing BF16 elements at
  1, 33 and 1024 tokens) and propagated to `mixed` (217, 6,241 and 7,964
  elements).
- The prototype's fused and split combine/norm matched bitwise for both outputs
  and all four gradients with identical cotangents. Its first drift from vLLM
  was the residual, with 2, 4 and 251 differing elements. Enabling explicit
  FP32 FMA in a local experiment made the residual bitwise equal at all three
  sizes. The first remaining differences were 1 and 20 normalized elements at
  1 and 1024 tokens, respectively.
- Dropping a BF16 cast drifted at each targeted intermediate. At 1024 tokens,
  reversing the stream order changed 66 mixed elements and rounding the
  write-back product early changed 2,427,275 residual elements. A constructed
  cancellation fixture also exercises stream order at one token.

A separate check compares vLLM split and fused outputs before timing
(`combine_norm.vllm_split_vs_fused`). In two runs with the same inputs on
SM120, the updated residuals matched bitwise. The normalized outputs differed
in 1, 0 and 20 BF16 elements at 1, 33 and 1024 tokens respectively. The latency
comparison below therefore covers numerically distinct vLLM paths.

## Forward latency on RTX 5080 (SM120)

At one token the strict mix with PDL off took 28.1 µs versus 10.9 µs for
vLLM cuBLAS. At 33 tokens the same paths took 33.0 and 16.3 µs.
Multiplying the one-token difference by 80 serial HC sublayers gives
1.37 ms of extra mix time per decode step. This extrapolation excludes
overlap and other model work. H200 and B200 performance remains unmeasured.

Each cell reports the median of three runs in µs per call. Each graph received
five untimed replays followed by a stream synchronization. Each run took the
median of 36 interleaved CUDA Graph replays with eight calls per replay on a
dedicated stream.

### Companion kernels

| Tokens | Mix PDL off / on / vLLM shared / cuBLAS | Write-back PDL off / on / vLLM | Prototype norm split / fused | vLLM norm split / fused |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.096 / 27.870 / 24.848 / 10.950 | 1.674 / 1.562 / 1.448 | 2.652 / 1.922 | 2.304 / 2.458 |
| 33 | 32.960 / 32.722 / 28.864 / 16.324 | 1.734 / 1.528 / 1.458 | 5.174 / 4.660 | 5.200 / 5.022 |
| 1024 | 131.740 / 131.824 / 127.380 / 133.866 | 10.746 / 10.478 / 9.756 | 22.052 / 20.680 | 19.694 / 18.936 |

### Standalone PyTorch traces

| Tokens | `lowrank_trace` | `write_back_trace` |
| ---: | ---: | ---: |
| 1 | 44.118 | 9.152 |
| 33 | 84.664 | 10.834 |
| 1024 | 819.454 | 148.600 |
