# QW4-44 CUDA hyper-connection ablation

RTX 5080 (SM120), WSL2, PyTorch 2.9.1+cu128 and Triton 3.5.1. The experiment used
[RL-Kernel QW4-13 at `fed6746b`](https://github.com/RL-Align/RL-Kernel/pull/946),
the local QW4-12 combine/norm prototype at `a1fd3c8e`, and
[vLLM Qwen4 HC at `937ab383`](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/models/qwen4_exp/nvidia/ops/hc.py).
The vLLM comparison loaded the generic Triton operators from that revision and
shared QW4-13's deterministic GEMMs for both low-rank projections.

```sh
python -m pytest -q tests/validation/ablation/test_qwen4_hc_ablation.py
python -m benchmarks.operators.mhc.benchmark_qwen4_hc_ablation --vllm --combine-norm
```

The benchmark uses the QW4-13 operator and timer. `--vllm` enables the vLLM
comparison. `--combine-norm` enables a checkout exposing the QW4-12
`hc_combine_norm_cuda` fused and split entry points.

## Numerical results

- PDL on/off and the shared-GEMM vLLM comparison produced identical mix,
  injection and write-back bits at 1, 33 and 1024 tokens.
- The prototype's fused and split combine/norm matched bitwise for both outputs
  and all four gradients with identical cotangents. Its first drift from vLLM
  was the residual, with 2, 4 and 251 differing elements. Enabling explicit
  FP32 FMA in a local experiment made the residual bitwise equal at all three
  sizes. The first remaining differences were 1 and 20 normalized elements at
  1 and 1024 tokens, respectively.
- The first difference from dropping a BF16 cast appeared at each targeted
  intermediate. At 1024 tokens, reversing the stream order changed 66 mixed
  elements and rounding the write-back product early changed 2,427,275
  residual elements. A constructed cancellation fixture also exercises stream
  order when random inputs happen to produce identical BF16 bits.

## Forward latency

Times are µs per call, reported as the median of three runs. Each run times 31
interleaved CUDA Graph replays with eight calls per replay. The display GPU
showed higher run-to-run variation at one token.

| Tokens | Mix PDL off / on / vLLM | Write-back PDL off / on / vLLM | Prototype norm split / fused | vLLM norm split / fused |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 27.896 / 28.144 / 25.024 | 2.628 / 1.564 / 1.384 | 2.632 / 1.808 | 2.008 / 1.844 |
| 33 | 32.960 / 32.988 / 28.916 | 1.728 / 1.600 / 1.524 | 3.112 / 2.192 | 2.492 / 2.264 |
| 1024 | 131.928 / 132.420 / 127.704 | 10.720 / 10.448 / 9.700 | 21.960 / 20.676 | 19.908 / 19.396 |

The timings cover the standalone operators and the synthetic combine/norm fixture.
