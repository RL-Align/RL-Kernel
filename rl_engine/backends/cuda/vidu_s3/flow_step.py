# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 flow-matching Euler step and sealed noise ledger (RFC #1015 row 26).

Euler step (PyTorch eager, reused)
----------------------------------
* Pro: the latent is fp32, ``x + (next_t - t) * v32``.
* Mini: ``x + v_bf16 * (next_t - t)``: the velocity is bf16, so the product rounds to
  bf16 before the fp32 add. The model reads ``bf16(x)`` at every step and the chunk's
  final latent is ``bf16(x)``; :func:`euler_step_mini` returns both.

Both are the released expressions run as they are: an elementwise op is batch-,
position- and packing-invariant by construction, so per the reuse rule there is no
custom kernel (a fused Triton version measured slower than eager on B200). The
backward is eager autograd's (``dx = g``, ``dv = g * dt`` in ``v``'s precision).
All of Mini's ``dt`` values (``s - t`` over the released schedule) are bf16-exact.

Noise
-----
:class:`SealedNoise` owns the released schedule of CPU-generator draws: one
``torch.Generator('cpu')`` seeded once at prefill, then exactly one
``randn([F * H * W, 48], fp32)`` per decode chunk, in chunk order (Mini Avatar rounds
the draw to bf16). ``renoise_avatar_head`` uses its own generator seeded
``(seed + 1) % 2**64``. Every draw is written to a
:class:`~rl_engine.validation.models.vidu_s3_trajectory.Ledger`, so a replay proves it
consumed the same draws in the same order. Out-of-order or repeated draws fail closed.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.reference.vidu_s3 import ops as golden
from rl_engine.validation.models.vidu_s3_trajectory import Ledger

LATENT_CHANNELS = 48


def _check(x: Tensor, v: Tensor, v_dtype: torch.dtype) -> None:
    if x.shape != v.shape:
        raise ValueError(f"latent {tuple(x.shape)} and velocity {tuple(v.shape)} differ")
    if x.dtype != torch.float32:
        raise TypeError("the Euler latent is fp32")
    if v.dtype != v_dtype:
        raise TypeError(f"velocity must be {v_dtype}, got {v.dtype}")
    if x.device != v.device:
        raise ValueError("latent and velocity are on different devices")


def euler_step_pro(x: Tensor, velocity: Tensor, t: float, next_t: float) -> Tensor:
    """Pro: ``x + (next_t - t) * v.float()`` (fp32 latent; ``velocity`` fp32 or bf16)."""
    if velocity.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("Pro velocity must be fp32 or bf16")
    _check(x, velocity, velocity.dtype)
    return golden.euler_step_pro(x, velocity, t, next_t)


def euler_step_mini(x: Tensor, velocity: Tensor, t: float, next_t: float) -> tuple[Tensor, Tensor]:
    """Mini: ``x + v_bf16 * (next_t - t)``; returns ``(x32, bf16(x32))``.

    ``bf16(x32)`` is what the model reads at the next step, and the chunk's output
    latent after the last step.
    """
    _check(x, velocity, torch.bfloat16)
    out = golden.euler_step_mini(x, velocity, t, next_t)
    return out, out.to(torch.bfloat16)


# ----------------------------------------------------------------------------- noise


class SealedNoise:
    """The released per-request noise schedule, with every draw recorded in a ledger.

    ``SealedNoise(seed, bf16_round=...)`` is created at prefill. ``chunk_noise(chunk,
    tokens)`` must be called for chunks ``1, 2, 3, ...`` in order (chunk 0 is the
    prefill head, which draws nothing); anything else raises, because a skipped or
    repeated draw shifts every later chunk's noise.
    """

    def __init__(self, seed: int, *, bf16_round: bool, ledger: Ledger | None = None):
        self.seed = int(seed)
        self.bf16_round = bool(bf16_round)
        self.ledger = ledger
        self._generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self._next_chunk = 1
        self._renoised = False

    @property
    def next_chunk(self) -> int:
        return self._next_chunk

    def chunk_noise(self, chunk: int, tokens: int, channels: int = LATENT_CHANNELS) -> Tensor:
        """One ``[tokens, channels]`` fp32 CPU draw (bf16-rounded values for Mini Avatar)."""
        if chunk != self._next_chunk:
            raise RuntimeError(
                f"sealed noise: chunk {chunk} requested, next draw belongs to chunk "
                f"{self._next_chunk}"
            )
        noise = golden.chunk_noise(self._generator, tokens, channels, bf16_round=self.bf16_round)
        self._next_chunk += 1
        if self.ledger is not None:
            self.ledger.record_noise(noise, chunk=chunk)
        return noise

    def renoise_head(self, tokens: Tensor, t: float) -> Tensor:
        """``renoise_avatar_head``: ``(1 - t) * tokens + t * noise`` from a ``seed + 1`` generator.

        Called at most once per request (at prefill), as the released backbones do.
        """
        if self._renoised:
            raise RuntimeError("sealed noise: renoise_avatar_head already drew for this request")
        self._renoised = True
        rng = torch.Generator(device="cpu").manual_seed((self.seed + 1) % (2**64))
        noise = torch.randn(tokens.shape, generator=rng, device="cpu", dtype=torch.float32)
        if self.ledger is not None:
            self.ledger.record_noise(noise, chunk=0, name="renoise_avatar_head")
        return (1 - t) * tokens + t * noise.to(tokens.device)
