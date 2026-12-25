# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""REFERENCE routed experts for Hy4.1-flash, plus the interface a real kernel implements.

``Hy41ReferenceExperts`` is plain PyTorch and slow. It stands in for the unquantized BF16
expert GEMMs, which other RFC #1408 rows own. The math follows Transformers
``HYV4FlashExperts``::

    z = BF16(x @ gate_up_proj[e].T)                    [M, 2F], gate then up
    h = BF16(silu(min(gate, 10)) * clamp(up, -10, 10))
    v = BF16(h @ down_proj[e].T)
    y = BF16(p_s * v)                                  the route weight is applied once

A row's bytes must not depend on the other rows of the call: the batch changes between
rollout and training, and expert parallelism changes which experts share a call. CPU
``torch.matmul`` breaks this, and so does CPU ``torch.sigmoid`` when a row falls into the
scalar tail of the vectorized loop. Matrix products here are therefore elementwise FP32
products added in one fixed pairwise tree, and the CPU activation runs one row per call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor

from rl_engine.contracts.operators.clamp_swiglu import ClampSwiGLUState, split_packed
from rl_engine.reference.moe.clamp_swiglu import ClampSwiGLUReference

_MAX_PRODUCTS = 2**28  # FP32 products held at once by one row_local_matmul step


@dataclass(frozen=True, eq=False)
class Hy41ExpertRows:
    """Expert input in expert-major order: ``(local expert, global token, slot)``."""

    x: Tensor  # BF16 [M, D]
    p_s: Tensor  # FP32 [M]
    expert_offsets: Tensor  # int32 [E_local + 1]


class Hy41ExpertCompute(Protocol):
    """What an expert kernel provides to run under expert parallelism.

    Each output row may depend only on its own input row, its ``p_s`` and its expert.
    """

    kernel_id: str
    is_reference: bool
    expert_ids: tuple[int, ...]  # global ids, ascending; position = local expert id
    latent: int

    def forward(self, rows: Hy41ExpertRows) -> tuple[Tensor, Any]:
        """``(y [M, D] BF16 or FP32 with p_s applied, state for backward)``."""
        ...

    def backward(self, state: Any, dy: Tensor) -> tuple[Tensor, Tensor]:
        """``dy`` FP32 ``[M, D]`` to ``(dx [M, D] BF16 or FP32, dp_s FP32 [M])``."""
        ...


def _tree_sum(values: Tensor) -> Tensor:
    """Sum the last dimension in one fixed pairwise order that depends only on its length."""
    while values.shape[-1] > 1:
        half = values.shape[-1] // 2
        paired = values[..., :half] + values[..., half : 2 * half]
        if values.shape[-1] % 2:
            paired = torch.cat((paired, values[..., -1:]), dim=-1)
        values = paired
    return values.squeeze(-1)


def row_local_matmul(x: Tensor, w: Tensor) -> Tensor:
    """FP32 ``x [M, K] @ w [N, K].T``; row ``m`` depends on ``x[m]`` and ``w`` only."""
    xf, wf = x.float(), w.float()
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    step = max(1, _MAX_PRODUCTS // max(1, w.numel()))
    for lo in range(0, x.shape[0], step):
        out[lo : lo + step] = _tree_sum(xf[lo : lo + step, None, :] * wf[None])
    return out


def _clamp_swiglu(gate: Tensor, up: Tensor) -> tuple[Tensor, ClampSwiGLUState]:
    ones = torch.ones(gate.shape[0], dtype=torch.float32, device=gate.device)
    if gate.device.type != "cpu" or gate.shape[0] <= 1:
        return ClampSwiGLUReference.forward(gate, up, ones)
    parts = [
        ClampSwiGLUReference.forward(gate[m : m + 1], up[m : m + 1], ones[m : m + 1])
        for m in range(gate.shape[0])
    ]
    state = ClampSwiGLUState(
        torch.cat([s.sigmoid for _, s in parts]),
        torch.cat([s.silu for _, s in parts]),
        torch.cat([s.unweighted for _, s in parts]),
    )
    return torch.cat([h for h, _ in parts]), state


@dataclass(frozen=True, eq=False)
class _State:
    rows: Hy41ExpertRows
    gate: Tensor
    up: Tensor
    activation: ClampSwiGLUState
    v: Tensor


class Hy41ReferenceExperts:
    """REFERENCE BF16 experts. Base weights are frozen, so there is no weight gradient."""

    kernel_id = "rlk_hy41_reference_bf16_expert_v1"
    is_reference = True

    def __init__(self, expert_ids: Sequence[int], gate_up: Tensor, down: Tensor) -> None:
        ids = tuple(int(e) for e in expert_ids)
        n, two_f, latent = gate_up.shape
        if list(ids) != sorted(set(ids)) or n != len(ids):
            raise ValueError("expert_ids must be ascending, unique and match gate_up")
        if two_f % 2 or down.shape != (n, latent, two_f // 2):
            raise ValueError("gate_up must be [E, 2F, D] and down [E, D, F]")
        if gate_up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
            raise TypeError("reference expert weights must be BF16")
        self.expert_ids, self.latent = ids, latent
        self.gate_up, self.down = gate_up, down

    @classmethod
    def synthesize(
        cls,
        expert_ids: Sequence[int],
        *,
        latent: int,
        ffn: int,
        seed: int,
        device: torch.device | str,
    ) -> Hy41ReferenceExperts:
        """Synthetic weights; an expert's bytes depend on its global id, not on the rank."""
        ids = [int(e) for e in expert_ids]
        dev = torch.device(device)
        gate_up = torch.empty(len(ids), 2 * ffn, latent, dtype=torch.bfloat16, device=dev)
        down = torch.empty(len(ids), latent, ffn, dtype=torch.bfloat16, device=dev)
        generator = torch.Generator(device=dev)
        for i, e in enumerate(ids):
            generator.manual_seed(seed * 100_003 + e)
            # Wide enough that some gate and up values pass the clamp at 10.
            gate_up[i] = torch.randn(2 * ffn, latent, generator=generator, device=dev) * (
                4.0 / latent**0.5
            )
            down[i] = torch.randn(latent, ffn, generator=generator, device=dev) / ffn**0.5
        return cls(ids, gate_up, down)

    def subset(self, expert_ids: Sequence[int]) -> Hy41ReferenceExperts:
        """These experts only, as views when they are a contiguous block."""
        at = [self.expert_ids.index(int(e)) for e in expert_ids]
        if at and at == list(range(at[0], at[0] + len(at))):
            block = slice(at[0], at[0] + len(at))
            return type(self)(expert_ids, self.gate_up[block], self.down[block])
        index = torch.tensor(at, dtype=torch.int64, device=self.gate_up.device)
        return type(self)(expert_ids, self.gate_up[index], self.down[index])

    def _per_expert(self, x: Tensor, offsets: Tensor, weight: Tensor) -> Tensor:
        """``x[m] @ weight[e(m)].T`` with ``weight`` ``[E, N, K]``."""
        out = torch.empty(x.shape[0], weight.shape[1], dtype=torch.float32, device=x.device)
        bounds = offsets.tolist()
        for e, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            if hi > lo:
                out[lo:hi] = row_local_matmul(x[lo:hi], weight[e])
        return out

    @torch.no_grad()
    def forward(self, rows: Hy41ExpertRows) -> tuple[Tensor, _State]:
        z = self._per_expert(rows.x, rows.expert_offsets, self.gate_up).bfloat16()
        gate, up = split_packed(z)
        h, activation = _clamp_swiglu(gate, up)
        v = self._per_expert(h, rows.expert_offsets, self.down).bfloat16()
        y = (v.float() * rows.p_s[:, None]).bfloat16()
        return y, _State(rows, gate, up, activation, v)

    @torch.no_grad()
    def backward(self, state: _State, dy: Tensor) -> tuple[Tensor, Tensor]:
        rows, dyf = state.rows, dy.float()
        dp_s = _tree_sum(dyf * state.v.float())
        dv = (dyf * rows.p_s[:, None]).bfloat16()
        dh = self._per_expert(dv, rows.expert_offsets, self.down.transpose(1, 2)).bfloat16()
        ones = torch.ones_like(rows.p_s)
        dgate, dup = ClampSwiGLUReference.backward(dh, state.gate, state.up, ones, state.activation)
        dz = torch.cat((dgate, dup), dim=1).bfloat16()
        return self._per_expert(dz, rows.expert_offsets, self.gate_up.transpose(1, 2)), dp_s


__all__ = [
    "Hy41ExpertCompute",
    "Hy41ExpertRows",
    "Hy41ReferenceExperts",
    "row_local_matmul",
]
