# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 velocity-to-clean conversion and multimodal guidance (RFC #1208 row 21).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``to_denoised`` in ``ltx_core/utils.py``, and ``MultiModalGuider.calculate`` and ``_masked_std``
in ``ltx_core/components/guiders.py``.
The tensor operations keep the reference's order and cast points, because both change bits.

Guidance combines clean predictions. With the rescale on, combining raw velocities instead gives a
different result, because the rescale factor is a ratio of standard deviations.

A WS1 tier (``docs/contracts/ws1-numerical-precision-standard.md``) applies to one operator on the
inputs that it receives, for its value and its gradients:

- ``velocity_to_clean`` is *elementwise*: each element depends on one element of the latent and
  the velocity. The gradients of the mask and of sigma are sums, so they are a *reduction*;
- ``combine_clean`` without rescale is *elementwise* too, because its sum over the passes has at
  most four terms and never runs over tokens or channels;
- ``combine_clean`` with rescale is a *reduction*: its two standard deviations run over every
  active element of the stream.

``guide_stream`` runs one after the other. In BF16 the result can be outside the tier, because the
reference rounds the clean predictions to BF16 in between and guidance amplifies that rounding.
There the claim is not a tier but equal bits: with the passes in the plan's order, the clean and
guided predictions and the gradients of the latent and the velocities are those of the reference.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from rl_engine.models.ltx.guidance import PASS_IDS, GuidanceParams
from rl_engine.models.ltx.schedule import StreamState


class GuidanceCombineError(ValueError):
    """Raised when an input violates the native guidance contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GuidanceCombineError(message)


def _require_tensor(value: object, name: str) -> None:
    _require(
        isinstance(value, torch.Tensor), f"{name} must be a tensor, got {type(value).__name__}"
    )


def _require_like(tensor: torch.Tensor, reference: torch.Tensor, name: str) -> None:
    _require_tensor(tensor, name)
    # A broadcast or a promoted dtype would still compute, but on different values.
    _require(
        tensor.shape == reference.shape and tensor.dtype == reference.dtype,
        f"{name} must match {reference.dtype} {tuple(reference.shape)}, "
        f"got {tensor.dtype} {tuple(tensor.shape)}",
    )


def velocity_to_clean(
    state: StreamState, velocity: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Convert one pass's raw velocity to a clean prediction in the latent dtype (*elementwise*).

    ``sigma`` is the step's 0-dim FP32 value. Keep it on the CPU, also when the latents are on a
    GPU, because its value is checked. Each token's timestep is ``denoise_mask * sigma``.
    ``velocity`` may have another floating-point dtype than the latent, as the model returns it.
    """
    _require(
        isinstance(sigma, torch.Tensor) and sigma.ndim == 0 and sigma.dtype == torch.float32,
        f"sigma must be a 0-dim float32 tensor, got {sigma!r}",
    )
    _require(0 < sigma.item() <= 1, f"sigma must be in (0, 1], got {sigma.item()!r}")
    _require_tensor(velocity, "velocity")
    _require(
        velocity.shape == state.latent.shape and velocity.is_floating_point(),
        f"velocity must be a floating-point {tuple(state.latent.shape)} tensor, "
        f"got {velocity.dtype} {tuple(velocity.shape)}",
    )
    timesteps = state.denoise_mask * sigma
    return (state.latent.float() - velocity.float() * timesteps).to(state.latent.dtype)


def _masked_std(x: torch.Tensor, active: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Unbiased std over the active elements, without the host sync of ``x[active]``."""
    mean = torch.where(active, x, 0.0).sum() / count
    return torch.where(active, x, mean).std() * ((x.numel() - 1) / (count - 1)).sqrt()


def combine_clean(
    clean: Mapping[str, torch.Tensor], denoise_mask: torch.Tensor, params: GuidanceParams
) -> torch.Tensor:
    """Guide one stream's clean predictions, keyed by pass ID, in FP32.

    The result is *elementwise* without rescale and a *reduction* with it. The rescale factor uses
    every token whose mask is not zero, also a fractional one, at full weight. It is skipped when
    at most one element is active; a token has one element per channel. The output is rounded once,
    to the dtype of ``cond``.

    A pass may be absent only if ``math.isclose`` finds its scale neutral, as in the reference.

    Only types, shapes, dtypes and pass IDs are checked. The function cannot tell a raw velocity
    from a clean prediction, and guiding velocities gives a wrong result.

    NaN and Inf are not checked here. They propagate to the output, also from a pass whose weight
    is zero, and ``LedgerWriter.end_step`` rejects them. If ``cond`` or the guided sum is constant
    over the active elements, rounding decides its standard deviation, so the rescale factor can be
    0, tiny, huge, Inf or NaN. The result can then be Inf, NaN, or finite but meaningless, as in
    the reference.

    A mask value outside [0, 1] is not checked here. ``StreamState`` rejects it when it is built,
    and ``guide_stream`` builds one for each pass.
    """
    unknown = [pass_id for pass_id in clean if pass_id not in PASS_IDS]
    _require(not unknown, f"unknown passes {unknown}, expected a subset of {PASS_IDS}")
    # The reference uses 0.0 for an absent pass, which silently changes the guidance.
    for pass_id, needed, reason in (
        ("cond", True, "guidance"),
        ("uncond", params.needs_uncond, f"cfg_scale={params.cfg_scale}"),
        ("ptb", params.needs_ptb, f"stg_scale={params.stg_scale}"),
        ("mod", params.needs_mod, f"modality_scale={params.modality_scale}"),
    ):
        _require(pass_id in clean or not needed, f"{reason} needs the {pass_id!r} pass")

    _require_tensor(clean["cond"], "clean prediction 'cond'")
    _require_tensor(denoise_mask, "denoise_mask")
    dtype, shape = clean["cond"].dtype, clean["cond"].shape
    for pass_id, x in clean.items():
        _require_like(x, clean["cond"], f"clean prediction {pass_id!r}")
    _require(
        dtype.is_floating_point, f"clean predictions must be floating-point tensors, got {dtype}"
    )
    _require(
        len(shape) == 3
        and denoise_mask.dtype == torch.float32
        and denoise_mask.shape == (*shape[:2], 1),
        f"denoise_mask must be float32 [B, T, 1] for clean predictions {tuple(shape)}, "
        f"got {denoise_mask.dtype} {tuple(denoise_mask.shape)}",
    )
    _require(clean["cond"].numel() > 0, f"clean predictions must not be empty, got {tuple(shape)}")
    _require(
        params.rescale_scale == 0 or shape[0] == 1,
        f"rescale_scale={params.rescale_scale} needs batch size 1, got {shape[0]}: the reference "
        "takes one standard deviation over the whole batch, so a sample's result would depend on "
        "the other samples",
    )

    cond = clean["cond"].float()
    uncond, ptb, mod = (clean[k].float() if k in clean else 0.0 for k in PASS_IDS[1:])
    pred = (
        cond
        + (params.cfg_scale - 1) * (cond - uncond)
        + params.stg_scale * (cond - ptb)
        + (params.modality_scale - 1) * (cond - mod)
    )
    if params.rescale_scale != 0:
        active = (denoise_mask != 0).expand_as(cond)
        count = active.sum()
        factor = _masked_std(cond, active, count) / _masked_std(pred, active, count)
        factor = torch.where(count > 1, factor, 1.0)
        pred = pred * (params.rescale_scale * factor + (1 - params.rescale_scale))
    return pred.to(dtype)


def guide_stream(
    state: StreamState,
    velocities: Mapping[str, torch.Tensor],
    params: GuidanceParams,
    sigma: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Return one stream's clean predictions by pass ID and its guided prediction.

    This is the ``ReduceFn`` of ``ledger.py``. ``velocities`` may hold a pass that only the other
    stream needs. Its clean prediction is returned as well, because the ledger records it.

    In BF16 the guided prediction has the bits of the reference but no WS1 tier; see the module.

    Only types, shapes, dtypes, pass IDs and the ranges of sigma and the mask are checked. Any
    well-formed tensor or ``GuidanceParams`` from another pass, step or stream is accepted, so the
    caller must give the right ones. A ledger replay finds such a mistake only if the replay's own
    callbacks do not repeat it.
    """
    # One contiguous copy of the latent per pass, as in the reference. Autograd then adds the
    # gradients of the passes in one sum instead of rounding to the latent dtype after each
    # addition, and the layout of the latent does not change the bits of the std's gradient.
    passes = max(len(velocities), 1)
    latents = state.latent.repeat(passes, 1, 1).chunk(passes)
    clean = {
        pass_id: velocity_to_clean(replace(state, latent=latent), velocity, sigma)
        for latent, (pass_id, velocity) in zip(latents, velocities.items())
    }
    return clean, combine_clean(clean, state.denoise_mask, params)
