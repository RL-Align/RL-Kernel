# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 raw denoiser callback and ledger order check (RFC #1177 row 20).

First part of the row. The ledger reader and writer and the transition replay build on
rows 02 and 04 and follow once those have merged.
"""

from collections.abc import Callable, Iterable

import torch

VERSION = 1  # trajectory ledger schema

# ``denoise(video, audio, sigma_v, sigma_a, step, null) -> (velocity_v, velocity_a)``. Raw
# velocities, before guidance, shaped like the latents. ``null`` selects the empty-text call.
# The rollout and the training entry point both reach the denoiser through this signature.
DenoiseFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, bool],
    tuple[torch.Tensor, torch.Tensor],
]


def check_order(found: Iterable, expected: Iterable, what: str = "draw") -> None:
    """Raise at the first record that is missing, surplus or out of order.

    Runs before the first denoiser call, so a short or long ledger never costs a rollout.
    """
    found, expected = list(found), list(expected)
    for k, (got, want) in enumerate(zip(found, expected, strict=False)):
        if got != want:
            raise ValueError(f"{what} {k}: expected {want}, found {got}")
    k = min(len(found), len(expected))
    if len(found) > k:
        raise ValueError(f"{what} {k}: expected nothing, found {found[k]}")
    if len(expected) > k:
        raise ValueError(f"{what} {k}: expected {expected[k]}, found nothing")
