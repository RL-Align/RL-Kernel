# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 one-stage sigma grid, paired initial noise and Euler update (RFC #1208 row 04).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``LTX2Scheduler``, ``GaussianNoiser``, ``post_process_latent`` and ``EulerDiffusionStep``.
The tensor operations keep the reference's order and cast points, because both change bits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

STREAM_NAMES = ("video", "audio")

BASE_SHIFT_ANCHOR = 1024
MAX_SHIFT_ANCHOR = 4096
BASE_SHIFT = 0.95
MAX_SHIFT = 2.05
TERMINAL_SIGMA = 0.1
ONE_STAGE_STEPS = 30

# LTX2Scheduler().execute(steps=30) at the pinned commit, captured as FP32 on x86-64 with AVX2
# and AVX-512. Sampling reads these values instead of recomputing them: torch.linspace rounds
# differently in PyTorch's non-SIMD CPU kernels, which moves sigma[6] by 3 ULP.
ONE_STAGE_SIGMAS = (
    0.9999999403953552,
    0.9949570298194885,
    0.9896030426025391,
    0.9839084148406982,
    0.9778395891189575,
    0.9713582396507263,
    0.9644212126731873,
    0.9569781422615051,
    0.9489720463752747,
    0.9403364062309265,
    0.9309937953948975,
    0.9208537936210632,
    0.9098098278045654,
    0.8977352380752563,
    0.8844786882400513,
    0.8698580265045166,
    0.8536507487297058,
    0.8355841040611267,
    0.8153185844421387,
    0.7924267053604126,
    0.7663628458976746,
    0.7364180088043213,
    0.7016562223434448,
    0.6608133316040039,
    0.6121406555175781,
    0.5531478524208069,
    0.48016369342803955,
    0.3875408172607422,
    0.26612043380737305,
    0.10000002384185791,
    0.0,
)


class ScheduleError(ValueError):
    """Raised when a sigma grid, noise handoff or Euler input violates the native contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScheduleError(message)


def token_shift(num_tokens: int) -> float:
    """Return the shift of the sigma distribution, linear in the token count and never clamped."""
    slope = (MAX_SHIFT - BASE_SHIFT) / (MAX_SHIFT_ANCHOR - BASE_SHIFT_ANCHOR)
    return num_tokens * slope + (BASE_SHIFT - slope * BASE_SHIFT_ANCHOR)


def compute_sigma_schedule(
    steps: int = ONE_STAGE_STEPS, num_tokens: int = MAX_SHIFT_ANCHOR
) -> torch.Tensor:
    """Evaluate the reference sigma formula on CPU and return ``steps + 1`` FP32 values.

    The one-stage pipeline does not pass its latent to the scheduler, so ``num_tokens`` stays at
    the 4,096-token anchor even though the P0 video grid has 6,144 tokens.
    """
    _require(steps > 0, f"steps must be positive, got {steps}")
    shift = token_shift(num_tokens)

    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32, device="cpu")
    sigmas = torch.where(t != 0, math.exp(shift) / (math.exp(shift) + (1 / t - 1)), 0)

    # Stretch so that the last nonzero sigma lands on TERMINAL_SIGMA.
    nonzero = sigmas != 0
    one_minus_sigma = 1.0 - sigmas[nonzero]
    scale = one_minus_sigma[-1] / (1.0 - TERMINAL_SIGMA)
    sigmas[nonzero] = 1.0 - one_minus_sigma / scale
    return sigmas


def one_stage_sigmas() -> torch.Tensor:
    """Return the pinned 31-value FP32 grid that both streams share, on CPU."""
    return torch.tensor(ONE_STAGE_SIGMAS, dtype=torch.float32, device="cpu")


def check_one_stage_sigmas(sigmas: torch.Tensor) -> None:
    """Reject any grid that is not bit-identical to the pinned one, naming the first mismatch."""
    expected = one_stage_sigmas()
    _require(sigmas.dtype == torch.float32, f"sigmas must be float32, got {sigmas.dtype}")
    _require(
        sigmas.shape == expected.shape,
        f"sigmas must have shape {tuple(expected.shape)}, got {tuple(sigmas.shape)}",
    )
    actual = sigmas.detach().cpu()
    mismatch = (actual.view(torch.int32) != expected.view(torch.int32)).nonzero()
    if mismatch.numel():
        i = int(mismatch[0, 0])
        raise ScheduleError(
            f"sigma[{i}] is {actual[i].item()!r}, expected the pinned {expected[i].item()!r}"
        )


@dataclass(frozen=True)
class StreamState:
    """One stream's packed latent ``[B, T, C]`` with its clean latent and ``[B, T, 1]`` mask.

    The mask is FP32 in [0, 1]: 1 denoises a token, 0 holds it at ``clean_latent``. Its values are
    checked, which needs a host sync when the mask is on a GPU.
    """

    latent: torch.Tensor
    clean_latent: torch.Tensor
    denoise_mask: torch.Tensor

    def __post_init__(self) -> None:
        _require(
            self.latent.ndim == 3 and self.latent.is_floating_point(),
            "latent must be a floating-point [B, T, C] tensor, "
            f"got {self.latent.dtype} {tuple(self.latent.shape)}",
        )
        _require_like(self.clean_latent, self.latent, "clean_latent")
        mask_shape = (*self.latent.shape[:2], 1)
        _require(
            self.denoise_mask.dtype == torch.float32 and self.denoise_mask.shape == mask_shape,
            f"denoise_mask must be float32 {mask_shape}, "
            f"got {self.denoise_mask.dtype} {tuple(self.denoise_mask.shape)}",
        )
        # NaN fails both comparisons.
        in_range = (self.denoise_mask >= 0) & (self.denoise_mask <= 1)
        if not in_range.all():
            i = tuple((~in_range).nonzero()[0].tolist())
            raise ScheduleError(
                f"denoise_mask{list(i)} is {self.denoise_mask[i].item()}, not in [0, 1]"
            )


def _require_like(tensor: torch.Tensor, latent: torch.Tensor, name: str) -> None:
    # A broadcast or a promoted dtype would still compute, but at different cast points.
    _require(
        tensor.shape == latent.shape and tensor.dtype == latent.dtype,
        f"{name} must match the latent's {latent.dtype} {tuple(latent.shape)}, "
        f"got {tensor.dtype} {tuple(tensor.shape)}",
    )


@dataclass(frozen=True)
class NoiseDraw:
    """One recorded initial-noise draw."""

    stream: str
    noise: torch.Tensor


def draw_initial_noise(
    video: StreamState, audio: StreamState, generator: torch.Generator
) -> tuple[NoiseDraw, NoiseDraw]:
    """Draw both initial noises from the shared generator, video first.

    Noise is drawn in packed layout and in the latent dtype, as the reference does. These are the
    only draws of the rollout: the Euler updates use none.
    """

    def draw(stream: str, latent: torch.Tensor) -> NoiseDraw:
        noise = torch.randn(
            *latent.shape, device=latent.device, dtype=latent.dtype, generator=generator
        )
        return NoiseDraw(stream, noise)

    return draw("video", video.latent), draw("audio", audio.latent)


def apply_initial_noise(
    video: StreamState,
    audio: StreamState,
    draws: tuple[NoiseDraw, ...],
    noise_scale: float = 1.0,
) -> tuple[StreamState, StreamState]:
    """Build both starting states from noise recorded in video-then-audio draw order."""
    order = tuple(draw.stream for draw in draws)
    for i, (actual, expected) in enumerate(zip(order, STREAM_NAMES)):
        _require(actual == expected, f"noise draw {i} is for {actual!r}, expected {expected!r}")
    _require(order == STREAM_NAMES, f"expected noise draws for {STREAM_NAMES}, got {order}")

    def noised(state: StreamState, draw: NoiseDraw) -> StreamState:
        _require_like(draw.noise, state.latent, f"{draw.stream} noise")
        latent = torch.lerp(state.latent.float(), draw.noise.float(), noise_scale)
        latent = torch.lerp(state.clean_latent.float(), latent, state.denoise_mask)
        return replace(state, latent=latent.to(state.latent.dtype))

    return noised(video, draws[0]), noised(audio, draws[1])


def apply_denoise_mask(state: StreamState, denoised: torch.Tensor) -> torch.Tensor:
    """Blend a guided clean prediction with the clean latent, as ``post_process_latent`` does."""
    _require_like(denoised, state.latent, "denoised")
    mask = state.denoise_mask
    blended = denoised * mask + state.clean_latent.float() * (1 - mask)
    return blended.to(state.latent.dtype)


def euler_step(
    state: StreamState, denoised: torch.Tensor, sigmas: torch.Tensor, step_index: int
) -> StreamState:
    """Advance one stream from ``sigmas[step_index]`` to ``sigmas[step_index + 1]``.

    ``denoised`` is the guided clean prediction, not a velocity. ``sigmas`` stays on the host.

    The values of the grid are not checked, except that the current sigma must not be zero, so a
    one-stage caller must run ``check_one_stage_sigmas`` on it first. NaN and Inf in ``denoised``
    are not checked either: they move into the latent, and ``LedgerWriter.end_step`` in
    ``ledger.py`` rejects them.
    """
    _require(
        sigmas.ndim == 1 and sigmas.dtype == torch.float32 and sigmas.device.type == "cpu",
        f"sigmas must be a 1-D float32 CPU tensor, got {sigmas.dtype} {tuple(sigmas.shape)} "
        f"on {sigmas.device}",
    )
    _require(
        0 <= step_index < sigmas.numel() - 1,
        f"step_index must be in [0, {sigmas.numel() - 1}), got {step_index}",
    )
    blended = apply_denoise_mask(state, denoised)
    sigma = sigmas[step_index]
    dt = sigmas[step_index + 1] - sigma
    _require(sigma.item() != 0, f"sigma[{step_index}] is zero, so velocity is undefined")

    sample = state.latent
    # The reference rounds the velocity to the latent dtype before the FP32 update.
    velocity = ((sample.float() - blended.float()) / sigma.item()).to(sample.dtype)
    latent = (sample.float() + velocity.float() * dt).to(sample.dtype)
    return replace(state, latent=latent)
