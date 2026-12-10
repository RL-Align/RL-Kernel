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

## Forward latency

Times are µs per call, reported as the median of three runs. Each run times 31
interleaved CUDA Graph replays with eight calls per replay on a dedicated CUDA
stream. The display GPU showed higher run-to-run variation on tiny launches.

| Tokens | Mix: PDL off / PDL on / vLLM shared-GEMM / vLLM cuBLAS | Write-back: PDL off / PDL on / vLLM | Prototype norm: split / fused | vLLM norm: split / fused |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 27.900 / 28.096 / 24.820 / 10.992 | 2.628 / 1.564 / 1.384 | 2.632 / 1.808 | 2.008 / 1.844 |
| 33 | 32.964 / 32.960 / 28.868 / 16.376 | 1.728 / 1.600 / 1.524 | 3.112 / 2.192 | 2.492 / 2.264 |
| 1024 | 132.032 / 132.424 / 128.060 / 134.672 | 10.720 / 10.448 / 9.700 | 21.960 / 20.676 | 19.908 / 19.396 |

On the standalone branch (`qw4_13_available=false`), the PyTorch trace baseline
(`torch_trace`) measured 43.884 / 85.028 / 815.088 µs for `lowrank_trace` and
9.144 / 11.140 / 151.588 µs for `write_back_trace` at 1, 33 and 1024 tokens.
