# BAGEL Flow SDE step and log probability

```python
import torch
from rl_engine.ops.diffusion import BagelSDEStep, bagel_flow_sde_step_logp, bagel_shifted_schedule

schedule = bagel_shifted_schedule(50, timestep_shift=3.0).tolist()
step = BagelSDEStep(schedule[0], schedule[1], noise_level=0.7)
x = torch.randn(2, 256, 64, device="cuda")
v = torch.randn_like(x, dtype=torch.bfloat16).requires_grad_()
with torch.no_grad():
    action, rollout_logp = bagel_flow_sde_step_logp(x, v, step, noise=torch.randn_like(x))
_, train_logp = bagel_flow_sde_step_logp(x, v, step, observed_next=action)
train_logp.sum().backward()
```

Latents and velocity share a device and shape `[B, L, 64]`, with `1 <= B <= 65535`
and `1 <= L <= 4096`. Both accept strided FP32, BF16, or FP16 tensors. Supply one FP32
`noise` or `observed_next` tensor of the same shape and one step per batch.

The operator returns detached FP32 actions with independent storage and FP32 logp `[B]`.
`valid_tokens` sets each row's prefix length. Padding contributes zero to the outputs and
gradients, and CUDA Graph replay uses the lengths recorded during capture.

CPU uses PyTorch. On NVIDIA CUDA, `backend="auto"` requires the native build with fast math
disabled. `backend="pytorch"` selects the diagnostic reference.

## Numerical contract

The FP64-built, FP32-stored schedule ends at zero and gives `dt = t - next_t > 0`.
The SDE uses `eta > 0` and has a separate denominator for the first step. [BAGEL RFC #435](https://github.com/RL-Align/RL-Kernel/issues/435#3-numerical-contract) · [Flow-GRPO BAGEL step](https://github.com/yifan123/flow_grpo/blob/914a82a413923a091cc16a768658b4fdf8aa2111/flow_grpo/bagel/modeling/bagel/bagel.py)

```text
r = next_t if t == 1 else t
scaled_variance = eta**2 * dt / (1 - r)
variance = scaled_variance * t
drift = scaled_variance / 2
offset = -drift * x - (dt + drift * (1 - t)) * velocity
action = x + (offset + sqrt(variance) * noise)  # sampling path
residual = (action - x) - offset
element_logp = -0.5 * (residual**2 / variance + log(2*pi*variance))
```

CUDA sums power-of-two-scaled centered squares in fixed 1024-element FP32 tiles
and merges their partials in a fixed warp reduction before applying the normalizer.
Aligned I/O uses four-element vectors. CUDA converts BF16 and FP16 inputs in the
kernel and writes only requested gradients in their input dtypes. The first-order
VJP holds the action fixed. For extreme gradient scales, the VJP combines FP32
fractions before applying their power-of-two exponents to preserve representable
gradients. Tests compare against FP64 and check bitwise replay and batch/padding
invariance on SM120.

## Reproduce

```bash
RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_USE_FAST_MATH=0 pip install --no-build-isolation -e .
python -m pytest tests/ops/diffusion/test_bagel_flow_sde.py -q
python tools/validation/operators/check_operator.py --op bagel_flow_sde_step_logp \
  --candidate cuda --device cuda --dtype fp32 --batch 2 --seq 32 --check-grad
RL_KERNEL_LOG_STREAM=stderr python -m benchmarks.operators.diffusion.benchmark_bagel_flow_sde
```
