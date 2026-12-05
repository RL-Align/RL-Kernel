# BAGEL Flow SDE step and log probability

BAGEL WS1 samples and rescores image latents for RL training. The caller owns
CFG, RNG, and the trajectory. Logp gradients target the input latent and velocity.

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

- Latents and velocity are FP32, BF16, or FP16 `[B, L, 64]` on the same device,
  with `1 <= B <= 65535` and `1 <= L <= 4096`. Pass exactly one FP32 `noise`
  or `observed_next` tensor of the same shape. CUDA accepts strided inputs.
- Outputs are detached FP32 actions `[B, L, 64]` with independent storage
  and FP32 log probabilities `[B]`. A batch shares one step. Optional
  `valid_tokens` supplies each request's valid prefix length. Padding adds
  zero to logp and returns zero action and gradients. CUDA Graph replay
  uses the prefix lengths captured with the graph.
- CPU uses PyTorch. On NVIDIA CUDA, `backend="auto"` requires the native extension
  to preserve the strict arithmetic profile. Use `backend="pytorch"` to run the
  diagnostic reference explicitly. The CUDA extension provides first-order gradients.

## Numerical contract

Build the shifted grid in FP64 and store it in FP32. It has N−1 transitions
with `dt = t - next_t > 0` and a terminal entry of zero. The first step uses
the second schedule entry in the diffusion denominator. This SDE profile
uses positive noise levels. [BAGEL RFC #435](https://github.com/RL-Align/RL-Kernel/issues/435#3-numerical-contract) · [Flow-GRPO BAGEL step](https://github.com/yifan123/flow_grpo/blob/914a82a413923a091cc16a768658b4fdf8aa2111/flow_grpo/bagel/modeling/bagel/bagel.py)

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

CUDA sums centered squares `residual**2 - variance` in fixed 1024-element
FP32 tiles, using a power-of-two scale, then applies the Gaussian normalizer
once per request. Scoring and the VJP hold the recorded action fixed.
Accuracy is checked against a separate FP64 reference. Replay and batch/padding
invariance require bitwise equality within the tested SM120 CUDA profile.

## Reproduce

```bash
RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_USE_FAST_MATH=0 pip install --no-build-isolation -e .
python -m pytest tests/ops/diffusion/test_bagel_flow_sde.py -q
python tools/validation/operators/check_operator.py --op bagel_flow_sde_step_logp \
  --candidate cuda --device cuda --dtype fp32 --batch 2 --seq 32 --check-grad
RL_KERNEL_LOG_STREAM=stderr python -m benchmarks.operators.diffusion.benchmark_bagel_flow_sde
```

The operator CLI checks logp and its gradients on padded replay. Pytest also
checks sampled actions and bitwise invariance. The benchmark reports eager
latency and extra allocated VRAM for CUDA and PyTorch.
