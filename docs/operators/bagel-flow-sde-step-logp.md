# BAGEL Flow SDE step and log probability

The BAGEL WS1 CUDA operator samples the next image latent and scores a recorded
latent with the same per-request SDE density. The caller provides either
standard-normal noise or the recorded action. The operator returns detached
actions and differentiates the log probability with respect to the current
latent and model velocity.

## Run one step

```python
import torch

from rl_engine.ops.diffusion import (
    BagelSDEStep,
    bagel_flow_sde_step_logp,
    bagel_shifted_schedule,
)

schedule = bagel_shifted_schedule(50, timestep_shift=3.0)
step = BagelSDEStep(schedule[0].item(), schedule[1].item(), noise_level=0.7)
x = torch.randn(2, 256, 64, device="cuda")
v = torch.randn_like(x, dtype=torch.bfloat16).requires_grad_()
noise = torch.randn_like(x)

with torch.no_grad():
    action, rollout_logp = bagel_flow_sde_step_logp(x, v, step, noise=noise)
_, train_logp = bagel_flow_sde_step_logp(x, v, step, observed_next=action)
train_logp.sum().backward()
```

- The input latents and velocity have shape `[B, L, 64]` and dtype
  FP32, BF16, or FP16. Both are converted to FP32 before the CUDA kernel.
  Noise and recorded actions must already be FP32. All tensors are on the
  same device. The CUDA wrapper accepts strided inputs through contiguous copies.
- Each call shares its step parameters across the batch. Valid geometries have
  one or more requests and 1–4096 latent tokens per request, with up to 65535
  requests subject to device memory. Pass one `valid_tokens` prefix length per
  request for right-padded batches. Padding contributes zero to the density
  and returns zero in the action and input gradients. CUDA Graph replay uses
  the lengths captured with the graph.
- The two outputs are FP32 actions `[B, L, 64]` and log probabilities `[B]`.
  Returned actions have independent storage in both modes. The caller owns
  per-request RNG, CFG, the trajectory, and its schedule entries.
- CPU defaults to the eager PyTorch reference. NVIDIA CUDA defaults to the
  native extension and raises on unsupported input or an unavailable build.
  Use `backend="pytorch"` to run the diagnostic FP32 reference on NVIDIA CUDA.
  The native backend implements first-order gradients.

## Numerical contract

`bagel_shifted_schedule` builds the descending N-point grid in FP64 on CPU and
stores it in FP32. Apply the shift supplied by the run configuration, and take
N−1 adjacent transitions with `dt = t - next_t > 0`. At the first step, the
denominator uses `next_t` (the second schedule entry) to keep the diffusion finite.
The terminal entry is 0, so the last transition starts at a positive timestep.
The pinned Flow-GRPO BAGEL implementation supplies the drift and noise convention.
The RL-Kernel RFC specifies the reduction for this operator. [BAGEL RFC #435](https://github.com/RL-Align/RL-Kernel/issues/435#3-numerical-contract) · [Flow-GRPO BAGEL step](https://github.com/yifan123/flow_grpo/blob/914a82a413923a091cc16a768658b4fdf8aa2111/flow_grpo/bagel/modeling/bagel/bagel.py)

```text
r = next_t if t == 1 else t
scaled_variance = eta**2 * (dt / (1 - r))
variance = scaled_variance * t
drift = scaled_variance / 2
offset = -drift * x - (dt + drift * (1 - t)) * velocity
action = x + (offset + sqrt(variance) * noise)  # sampling path
z = ((action - x) - offset) / sqrt(variance)
element_logp = -0.5 * z**2 - log(sqrt(variance)) - 0.5 * log(2*pi)
```

CUDA computes the residual as `(action - x) - offset`. It sums the centered
squares `residual**2 - variance` in FP32 across fixed 1024-element tiles and
applies the centered normalizer once per request. A power-of-two scale keeps
the variance and its reciprocal in range. The tile order stays fixed under
padding. This arithmetic limits cancellation when the summed logp is close to
zero. The VJP holds the action fixed. Use positive noise levels for this profile.

Accuracy checks compare actions, log probabilities and VJPs with the
independent FP64 reference. Strict replay and batch/padding invariance tests
require identical FP32 bits within the native CUDA profile. This profile has
single-device operator evidence on SM120.

## Checks and benchmark

```bash
RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_USE_FAST_MATH=0 pip install --no-build-isolation -e .
python -m pytest tests/ops/diffusion/test_bagel_flow_sde.py -q
python tools/validation/operators/check_operator.py --op bagel_flow_sde_step_logp \
  --candidate cuda --device cuda --dtype fp32 --batch 2 --seq 32 --check-grad
RL_KERNEL_LOG_STREAM=stderr python -m benchmarks.operators.diffusion.benchmark_bagel_flow_sde
```

The benchmark reports median eager CUDA-event latency and extra allocator peak
after input allocation, with the same inputs for native CUDA and PyTorch. The
WS1 checks exercise the operator with explicit noise and synthetic latents.
