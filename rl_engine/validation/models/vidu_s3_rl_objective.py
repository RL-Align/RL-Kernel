# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RL objective contract for the deterministic few-step Vidu S3 sampler (RFC #1015 row 42).

The released sampler is deterministic given the sealed noise of row 26, so no
log-prob or KL is defined for it. This module is the pure, CPU-only check of the
contract in ``docs/models/vidu_s3/rl_objective_contract.md``:

* :class:`ObjectiveContract` names one objective and one :class:`NoiseLaw`;
* :func:`validate_contract` rejects an objective whose noise law is not declared,
  or a noise law the objective does not use;
* :func:`require_logprob_defined` is the gate any log-prob / KL metric must pass;
* :func:`sde_euler_step` is the released Euler step plus an explicit Gaussian term;
  at ``sigma == 0`` it is the released step bit for bit;
* :class:`SdeStepNoise` draws the per-step noise from its own generator, in a fixed
  order, and records every draw in a row 26 :class:`Ledger`;
* :func:`declared_noise_schedule` / :func:`first_ledger_mismatch` compare the draws
  the contract declares with a ledger's noise record (order, name, shape, dtype).

No weights, no model, no reward model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.reference.vidu_s3 import ops as golden
from rl_engine.validation.models.vidu_s3_trajectory import Ledger

LATENT_CHANNELS = 48
# Seed offsets already used by the released schedule: 0 = chunk generator,
# 1 = renoise_avatar_head. The SDE step noise starts at 2.
RESERVED_SEED_OFFSETS = (0, 1)
STEP_NOISE_PREFIX = "sde_step_noise"

NoiseKind = Literal["none", "gaussian_step"]
OBJECTIVES = ("reward_weighted_regression", "sde_policy_gradient")


class ContractError(ValueError):
    """The declared objective / noise law is inconsistent or incomplete."""


@dataclass(frozen=True)
class NoiseLaw:
    """Explicit per-step noise law.

    ``kind="none"``: the released deterministic sampler (no extra draws).
    ``kind="gaussian_step"``: after Euler step ``k`` (execution order, first executed
    step first) add ``sigma[k] * sqrt(t - s) * eps``, ``eps ~ N(0, I)`` fp32 of the
    latent's shape, drawn from ``torch.Generator('cpu')`` seeded
    ``(seed + seed_offset) % 2**64``. One draw per Euler step, every step, whatever
    ``sigma[k]`` is, so the stream does not depend on the sigma values.
    """

    kind: NoiseKind = "none"
    sigma: tuple[float, ...] = ()
    seed_offset: int = 2


@dataclass(frozen=True)
class ObjectiveContract:
    variant: str
    objective: str
    noise_law: NoiseLaw


def euler_pairs(variant: str) -> list[tuple[float, float]]:
    """``(t, s)`` per Euler step in execution order, as the released loop runs them."""
    ts = NUMERICS[variant].timesteps
    return [(ts[k], ts[k - 1]) for k in range(len(ts) - 1, 0, -1)]


def validate_contract(c: ObjectiveContract) -> None:
    """Fail closed: unknown variant / objective, undeclared or unused noise law."""
    if c.variant not in NUMERICS:
        raise ContractError(f"unknown variant {c.variant!r}")
    if c.objective not in OBJECTIVES:
        raise ContractError(f"unknown objective {c.objective!r}")
    law = c.noise_law
    if law.kind not in ("none", "gaussian_step"):
        raise ContractError(f"unknown noise law kind {law.kind!r}")
    if c.objective == "sde_policy_gradient" and law.kind != "gaussian_step":
        raise ContractError("sde_policy_gradient needs a declared gaussian_step noise law")
    if c.objective == "reward_weighted_regression" and law.kind != "none":
        raise ContractError("reward_weighted_regression samples with the released sampler only")
    _validate_law(c.variant, law)
    if c.objective == "sde_policy_gradient" and any(s == 0 for s in law.sigma):
        raise ContractError("a scored step needs sigma > 0 (sigma = 0 has no density)")


def _validate_law(variant: str, law: NoiseLaw) -> None:
    if law.kind == "none":
        if law.sigma:
            raise ContractError("noise law 'none' must not carry sigma values")
        return
    n = len(euler_pairs(variant))
    if len(law.sigma) != n:
        raise ContractError(f"{variant} has {n} Euler steps, got {len(law.sigma)} sigma values")
    if any(not math.isfinite(s) or s < 0 for s in law.sigma):
        raise ContractError("sigma values must be finite and >= 0")
    if law.seed_offset in RESERVED_SEED_OFFSETS:
        raise ContractError(f"seed offset {law.seed_offset} is used by the released schedule")


def require_logprob_defined(c: ObjectiveContract) -> None:
    """Gate for any log-prob / KL metric: only a validated gaussian_step law defines one."""
    validate_contract(c)
    if c.noise_law.kind != "gaussian_step":
        raise ContractError(
            "log-prob / KL is undefined for the deterministic sampler: declare a noise law first"
        )


def sde_euler_step(
    x: Tensor,
    velocity: Tensor,
    t: float,
    s: float,
    sigma: float,
    eps: Tensor,
    *,
    velocity_bf16: bool,
) -> Tensor:
    """Released Euler step plus ``sigma * sqrt(t - s) * eps`` (fp32 add).

    ``velocity_bf16`` selects the Mini expression ``x + v * (s - t)`` (product rounds
    to bf16); otherwise the Pro one. With ``sigma == 0`` the noise term is skipped, so
    the result is the released step bit for bit (adding ``0 * eps`` would turn ``-0.0``
    into ``+0.0``).
    """
    if not t > s:
        raise ValueError("Euler steps run from larger to smaller t")
    if sigma < 0 or not math.isfinite(sigma):
        raise ValueError("sigma must be finite and >= 0")
    if velocity_bf16:
        mean = golden.euler_step_mini(x, velocity, t, s)
    else:
        mean = golden.euler_step_pro(x, velocity, t, s)
    if sigma == 0:
        return mean
    if eps.shape != mean.shape or eps.dtype != torch.float32:
        raise ValueError("eps must be fp32 with the latent's shape")
    return mean + sigma * math.sqrt(t - s) * eps


class SdeStepNoise:
    """Per-step noise of the declared law, in the declared order, recorded in a ledger.

    Draw ``(chunk, step)`` must follow the previous one: chunks ascend from 1; within a
    chunk the steps run in execution order (the released loop's ``step`` index counts
    down from ``len(timesteps) - 1`` to ``1``). Anything else raises.
    """

    def __init__(
        self, seed: int, variant: str, law: NoiseLaw, ledger: Ledger | None = None
    ) -> None:
        if variant not in NUMERICS or law.kind != "gaussian_step":
            raise ContractError("SdeStepNoise needs a known variant and a gaussian_step law")
        _validate_law(variant, law)
        self.law = law
        self.ledger = ledger
        self._steps = [k for k in range(len(NUMERICS[variant].timesteps) - 1, 0, -1)]
        self._gen = torch.Generator(device="cpu").manual_seed((seed + law.seed_offset) % (2**64))
        self._pos = 0  # index into the flat (chunk, step) sequence

    def _expected(self) -> tuple[int, int]:
        n = len(self._steps)
        return 1 + self._pos // n, self._steps[self._pos % n]

    def draw(self, chunk: int, step: int, tokens: int, channels: int = LATENT_CHANNELS) -> Tensor:
        if (chunk, step) != self._expected():
            raise RuntimeError(
                f"sde step noise: ({chunk}, {step}) requested, next draw is {self._expected()}"
            )
        eps = torch.randn((tokens, channels), generator=self._gen, dtype=torch.float32)
        self._pos += 1
        if self.ledger is not None:
            self.ledger.record_noise(eps, chunk=chunk, name=f"{STEP_NOISE_PREFIX}_s{step}")
        return eps


@dataclass(frozen=True)
class DeclaredDraw:
    chunk: int
    name: str
    shape: tuple[int, ...]
    dtype: str = "torch.float32"


def declared_noise_schedule(
    c: ObjectiveContract,
    *,
    chunks: int,
    tokens: int,
    head_shape: tuple[int, ...] | None = None,
    channels: int = LATENT_CHANNELS,
) -> list[DeclaredDraw]:
    """Every noise draw the contract declares for one request, in draw order.

    ``renoise_avatar_head`` (chunk 0, ``head_shape``) first when the request renoises
    the head; then per chunk ``1..chunks`` the sealed ``chunk_noise`` followed by one
    step draw per Euler step if the law is ``gaussian_step``.
    """
    validate_contract(c)
    out: list[DeclaredDraw] = []
    if head_shape is not None:
        out.append(DeclaredDraw(0, "renoise_avatar_head", tuple(head_shape)))
    steps = [k for k in range(len(NUMERICS[c.variant].timesteps) - 1, 0, -1)]
    for chunk in range(1, chunks + 1):
        out.append(DeclaredDraw(chunk, "chunk_noise", (tokens, channels)))
        if c.noise_law.kind == "gaussian_step":
            for step in steps:
                out.append(DeclaredDraw(chunk, f"{STEP_NOISE_PREFIX}_s{step}", (tokens, channels)))
    return out


def first_ledger_mismatch(declared: list[DeclaredDraw], ledger: Ledger) -> str | None:
    """First difference between the declared draws and the ledger's noise record."""
    for i, (d, e) in enumerate(zip(declared, ledger.noise)):
        got = (e.key.chunk, e.key.name, tuple(e.shape), e.dtype)
        want = (d.chunk, d.name, d.shape, d.dtype)
        if got != want:
            return f"draw {i}: declared {want}, ledger {got}"
    if len(declared) != len(ledger.noise):
        return f"declared {len(declared)} draws, ledger has {len(ledger.noise)}"
    return None
