# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 AdaLN step tables (RFC #1015 row 15).

Released contract (``precompute_adaln``)
----------------------------------------
Every block owns three 4-way AdaLN projections, ``Linear(SiLU(t))`` chunked as
``attn_scale, attn_gate, mlp_scale, mlp_gate`` and returned as
``(1 + s, tanh g, 1 + ms, tanh mg)`` with no shift. They are evaluated once, on
CPU, in bf16, one timestep row per GEMM:

* ``x`` (video): one ``[4, H]`` row per schedule step, ``[S, 4, H]``. Reference
  tokens use the t=0 row (``x_modulation[0]``).
* ``c`` (caption) and ``a`` (audio, Avatar only): the t=0 row only.

SiLU runs in fp32 and is cast back for Mini Avatar (``fp32_silu``) and in bf16
otherwise. The timestep embedding feeding the tables rounds ``time * 1000`` in
bf16 (``0.953125 -> 952``, see :func:`bf16_time_scale`). :func:`step_table`
keeps that contract exactly: the forward runs the released CPU arithmetic, so the
tables are bitwise ``precompute_adaln``'s.

Backward (training)
-------------------
:func:`step_table` is differentiable in the projection weight, bias and the
timestep embeddings. The table gradient arrives in fp32 (pass ``dtype=fp32`` so
the table holds the bf16 values in fp32 and its gradient is not rounded to bf16 on
the way), and:

* ``d_pre = [d_s, d_g * (1 - tanh_g^2), d_ms, d_mg * (1 - tanh_mg^2)]`` (fp32);
* ``d_weight = sum_steps outer(d_pre[s], act[s])`` and ``d_bias = sum_steps d_pre[s]``,
  folded in ascending step order in fp32, one rounding to the parameter dtype;
* ``d_temb[s] = silu'(temb[s]) * (d_pre[s] @ W)``: one ``[1, 4H] x [4H, H]`` product
  per step through main's fixed-order fp32 Triton GEMM (``det_gemm``), so a step's
  gradient does not depend on how many steps are in the call.

Together with :mod:`.sandwich_norm` (whose backward folds the per-token table
gradient per table row) this gives deterministic gradients for the stream, the
branch, the table rows and the projection parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
from torch import Tensor

from rl_engine.backends.shared.triton.gemm import det_gemm as _det_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward

ROW_SCALE, ROW_GATE, ROW_MLP_SCALE, ROW_MLP_GATE = 0, 1, 2, 3
BACKWARD_IMPL = "fp32_tanh_vjp_stepwise_outer_fold_det_gemm_fp32_dinput"


def bf16_time_scale(t: float) -> float:
    """``time * 1000`` as the released embedding forms it: a bf16 product (row 25)."""
    time = torch.tensor([t], dtype=torch.bfloat16)
    return float((time * 1000).float().item())


def _silu(x: Tensor, fp32: bool) -> Tensor:
    return F.silu(x.float()).to(x.dtype) if fp32 else F.silu(x)


def released_rows(temb: Tensor, weight: Tensor, bias: Tensor, *, fp32_silu: bool) -> Tensor:
    """``torch.cat(AdaLN(temb))`` for one ``[1, H]`` row, exactly as the released module."""
    act = _silu(temb, fp32_silu)
    s, g, ms, mg = F.linear(act, weight, bias).chunk(4, dim=-1)
    return torch.cat((1 + s, g.tanh(), 1 + ms, mg.tanh()), dim=0)


def _fp32_gemm(a: Tensor, b: Tensor) -> Tensor:
    """Main's fixed-config, no-split-K Triton GEMM with fp32 operands (``det_gemm``)."""
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    _det_gemm._det_gemm_fp32_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=32,
        PROMOTE_INPUTS=True,
    )
    return c


def _silu_grad_fp32(x: Tensor) -> Tensor:
    x = x.float()
    sig = torch.sigmoid(x)
    return sig * (1 + x * (1 - sig))


def projection_backward(
    d_pre: Tensor,
    temb: Tensor,
    weight: Tensor,
    *,
    fp32_silu: bool,
    needs: Sequence[bool],
    bias_like: tuple[torch.device, torch.dtype],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """``(d_temb, d_weight, d_bias)`` of ``Linear(SiLU(temb))``, one step per row of ``d_pre``."""
    need_temb, need_w, need_b = needs
    dev = weight.device
    steps = d_pre.shape[0]
    d_w = d_b = d_temb = None
    if need_w:
        # The activation the forward GEMM consumed, recomputed with the same CPU ops.
        e_cpu = temb.detach().to("cpu", torch.bfloat16)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            act = _silu(e_cpu, fp32_silu).to(dev, torch.float32)
        d_w = d_pre[0][:, None] * act[0][None, :]
        for s in range(1, steps):
            d_w = d_w + d_pre[s][:, None] * act[s][None, :]
        d_w = d_w.to(weight.dtype)
    if need_b:
        d_b = d_pre[0].clone()
        for s in range(1, steps):
            d_b = d_b + d_pre[s]
        d_b = d_b.to(*bias_like)
    if need_temb:
        if not weight.is_cuda:
            raise RuntimeError("the temb gradient runs a Triton GEMM: weight must be on CUDA")
        w32 = weight.detach()
        rows = [_fp32_gemm(d_pre[s : s + 1].contiguous(), w32) for s in range(steps)]
        d_act = torch.cat(rows)
        e32 = temb.detach().to(dev, torch.float32)
        d_temb = (d_act * _silu_grad_fp32(e32)).to(temb.dtype).to(temb.device)
    return d_temb, d_w, d_b


class _StepTableFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, temb, weight, bias, fp32_silu, out_dtype):
        ctx.fp32_silu = fp32_silu
        ctx.bias_like = (bias.device, bias.dtype)
        steps = temb.shape[0]
        w_cpu = weight.detach().to("cpu", torch.bfloat16)
        b_cpu = bias.detach().to("cpu", torch.bfloat16)
        e_cpu = temb.detach().to("cpu", torch.bfloat16)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            rows = [
                released_rows(e_cpu[s : s + 1], w_cpu, b_cpu, fp32_silu=fp32_silu)
                for s in range(steps)
            ]
            table_cpu = torch.stack(rows)
        table = table_cpu.to(weight.device, out_dtype)
        ctx.save_for_backward(temb, weight, table)
        return table

    @staticmethod
    def backward(ctx, grad):
        temb, weight, table = ctx.saved_tensors
        dev = weight.device
        g = grad.to(dev, torch.float32)
        t = table.to(dev, torch.float32)
        d_pre = torch.stack(
            (
                g[:, ROW_SCALE],
                g[:, ROW_GATE] * (1 - t[:, ROW_GATE] * t[:, ROW_GATE]),
                g[:, ROW_MLP_SCALE],
                g[:, ROW_MLP_GATE] * (1 - t[:, ROW_MLP_GATE] * t[:, ROW_MLP_GATE]),
            ),
            dim=1,
        ).flatten(1)
        d_temb, d_w, d_b = projection_backward(
            d_pre,
            temb,
            weight,
            fp32_silu=ctx.fp32_silu,
            needs=ctx.needs_input_grad[:3],
            bias_like=ctx.bias_like,
        )
        record_backward(
            "vidu_s3_adaln_step_table",
            kernel_id="rl_engine.backends.shared.triton.gemm.det_gemm._det_gemm_fp32_kernel",
            impl=BACKWARD_IMPL,
            family="triton",
        )
        return d_temb, d_w, d_b, None, None


def step_table(
    temb: Tensor,
    weight: Tensor,
    bias: Tensor,
    *,
    fp32_silu: bool,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``[S, 4, H]`` AdaLN rows for ``S`` timestep embeddings (``temb`` is ``[S, H]``).

    The forward is the released CPU bf16 evaluation, one row per GEMM, moved to
    ``weight.device`` and stored as ``dtype`` (bf16 values; fp32 keeps the training
    gradient in fp32). Differentiable in ``temb``, ``weight`` and ``bias``.
    """
    if temb.dim() != 2 or weight.dim() != 2 or bias.dim() != 1:
        raise ValueError("temb must be [S, H], weight [4H, H], bias [4H]")
    hidden = temb.shape[1]
    if weight.shape != (4 * hidden, hidden) or bias.shape != (4 * hidden,):
        raise ValueError(
            f"AdaLN projection must be [{4 * hidden}, {hidden}] + [{4 * hidden}], got "
            f"{tuple(weight.shape)} + {tuple(bias.shape)}"
        )
    if dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("table dtype must be bf16 or fp32")
    return _StepTableFn.apply(temb, weight, bias, bool(fp32_silu), dtype)


class BlockTables(NamedTuple):
    """One block's tables packed as ``[S + 2, 4, H]`` (or ``S + 1`` without audio).

    Rows ``0..S-1`` are the video steps (references use row 0), then caption, then audio.
    """

    table: Tensor
    steps: int
    caption_row: int
    audio_row: int | None

    def video_row(self, step: int) -> int:
        if not 0 <= step < self.steps:
            raise IndexError(f"step {step} out of range [0, {self.steps})")
        return step

    @property
    def reference_row(self) -> int:
        return 0


def block_tables(
    embeddings: Tensor,
    weights: dict[str, Tensor],
    *,
    fp32_silu: bool,
    avatar: bool,
    dtype: torch.dtype = torch.bfloat16,
) -> BlockTables:
    """Per-step video rows plus the fixed t=0 caption/audio rows of one block.

    ``embeddings`` is ``[S, H]``, the schedule's timestep embeddings (row 0 is t=0).
    ``weights`` uses the checkpoint names ``{x,c,a}_adamod.modulate_proj.{weight,bias}``.
    """

    def proj(stream: str, temb: Tensor) -> Tensor:
        return step_table(
            temb,
            weights[f"{stream}_adamod.modulate_proj.weight"],
            weights[f"{stream}_adamod.modulate_proj.bias"],
            fp32_silu=fp32_silu,
            dtype=dtype,
        )

    parts = [proj("x", embeddings), proj("c", embeddings[:1])]
    if avatar:
        parts.append(proj("a", embeddings[:1]))
    steps = embeddings.shape[0]
    return BlockTables(torch.cat(parts), steps, steps, steps + 1 if avatar else None)
