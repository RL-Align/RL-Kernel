# LM-head softcap selected-token log probability

The Muse-Glimmer output head projects hidden states onto the untied vocabulary
weights, scales and softcaps the scores, and returns one FP32 log probability
per token position. This covers the `lm_head`, `logit_softcap` and `logprob`
nodes in the [Muse operator trace](https://github.com/RL-Align/RL-Kernel/pull/558)
for [WS1](https://github.com/RL-Align/RL-Kernel/issues/501).

## Interface

```python
from rl_engine.runtime.registry import kernel_registry

op = kernel_registry.get_op("lm_head_softcap_logprob", device=hidden.device)
logp = op(hidden, weight, target_ids, cap=20.0, multiplier=0.19611613513818404)
```

`hidden` has shape `[..., D]` with at least two dimensions. The weight has shape
`[V, D]`, and `target_ids` and `logp` have the leading shape of `hidden`. All
inputs share a device. Supply both `cap` and `multiplier` by keyword. The Muse
operator requires `cap=20.0`. Targets are int32 or int64 in `[0, V)`.
Filter padding and ignore-index tokens before
calling. The Muse workload uses BF16 weights and inputs, `D=6656`, `V=202048`
and no bias. An optional bias has shape `[V]`. Supported floating-point input
dtypes are FP16, BF16, FP32 and FP64, subject to the backend constraints below.

`softcap_linear_logp` is a registry alias. First-order gradients are available
for hidden, weight and optional bias in their respective input dtypes.

| Backend | Forward | Constraints |
| --- | --- | --- |
| CUDA | Fused projection and softcap, followed by a vocabulary merge | SM90, BF16, hidden width divisible by 32, compiled extension and Triton |
| Triton | Fused partials and merge with masked tails | BF16 inputs, supports ragged hidden widths |
| PyTorch | Fixed-row projection and ordered vocabulary tiles | Matching floating hidden and weight dtypes |

The PyTorch operator returns FP32, including for FP64 diagnostic inputs. It retains
FP64 normalization values for that backward. For FP32 matrix products on CUDA
(including the PyTorch BF16 reference projection), it requires the caller's
matmul precision to be `highest`. If using this reference, configure
`torch.set_float32_matmul_precision("highest")` before starting the workload.
The fused CUDA and Triton operators do not require this setting.

The CUDA forward reuses the TMA and MMA helpers from the fused linear-logprob
implementation. Both GPU backends recompute vocabulary chunks in backward
using the shared fixed-order Triton GEMM and PyTorch's BF16 softcap
derivative. The fused forward avoids allocating the full token-by-vocabulary
logit matrix. In `KernelRegistry`, SM90 CUDA prioritizes CUDA → Triton →
PyTorch (non-SM90 CUDA and ROCm prioritize Triton → PyTorch; CPU/MUSA/NPU
use PyTorch). On mixed NVIDIA systems with the SM90 extension, the cached
LM-head entry routes each call using the device of the hidden tensor. If Triton
is unavailable, the registry selects PyTorch. With
`KERNEL_ALIGN_USE_FAST_MATH=1` set at startup, the registry skips the strict
CUDA implementation. See the
[numerical contract (local proposal)](../contracts/lm-head-softcap-logprob-local-proposal.md)
for the `#558` BF16 stores, proposed 128-tile vocabulary reduction, and
local error thresholds (`0.002` forward max abs / `0.02` gradient nRMS).

## Validation

The independent FP64 comparison covers selected log probability, hidden
gradient and weight gradient. The GPU runner also checks the actual backend
trace and batch invariance. On SM90 it compares CUDA and Triton output and
gradient bytes. Benchmark inputs use 1, 16 and 128 token positions with the
Muse hidden and vocabulary sizes. The primary baseline is native PyTorch
with BF16 projection and softcap and FP32 log-softmax.

On one NVIDIA H800 PCIe (SM90) running PyTorch 2.8.0+cu128 and Triton
3.4.0, all 53 SM90 CUDA and Triton device cases passed with zero skips
alongside the CPU operator, validation, build and dispatch suites. At Muse dimensions, CUDA and
Triton matched byte for byte on the outputs and both input gradients.
For 128 positions, median forward plus backward took 14.965 ms on CUDA,
11.926 ms on Triton and 6.138 ms on native BF16 (2.44× and 1.94× the native
latency, respectively).
Forward peak allocation above the live inputs was 2.31 MiB on CUDA,
2.31 MiB on Triton and 295.97 MiB on native BF16.

On one NVIDIA A100 PCIe 40GB (SM80), the Triton profile completed the full
Muse shape check with the chunked FP64 reference. Of the operator tests,
114 passed and 28 SM90-only cases were skipped. The forward maximum absolute
error was 7.39e-6. The normalized gradient errors were 0.001670 for hidden
states and 0.001678 for weights. At 128 positions, median forward plus
backward took 18.512 ms on Triton and 9.913 ms on native BF16. ROCm remains
unverified.

## Reproduce

```bash
python -m pytest -q tests/ops/logprob/test_softcap_linear_logp.py \
  tests/ops/logprob/test_softcap_validation_runner.py

# SM90 (H100 or H800), CUDA and Triton
bash tools/validation/operators/run_lm_head_softcap_logprob.sh h100 artifacts/lmhead-sm90

# SM80 (A100 or A800), Triton
bash tools/validation/operators/run_lm_head_softcap_logprob.sh a100 artifacts/lmhead-sm80
```

Use Linux with CUDA-enabled PyTorch and its matching Triton package.
Building the SM90 extension requires `nvcc`. Use a fresh results directory.
The script writes `report.md`, `report.json`, pytest results and GPU traces.
The JSON includes individual timing samples, peak allocations and the
tested source digest.
