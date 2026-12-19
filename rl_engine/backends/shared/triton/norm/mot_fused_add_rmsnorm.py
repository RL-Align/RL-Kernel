# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-tree BAGEL residual add and routed RMSNorm for CUDA and ROCm."""

import torch
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.mot_fused_add_rmsnorm import EPS, HIDDEN, validate_inputs
from rl_engine.ops.autograd.backward_runtime import record_backward

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _forward(X, R, WU, WG, ORDER, N_UND, Y, U, INV, H: tl.constexpr, EPSILON: tl.constexpr):
        logical = tl.program_id(0)
        row = tl.load(ORDER + logical)
        col = tl.arange(0, 4096)
        valid = col < H
        offset = row * H + col
        u = tl.load(X + offset, valid, other=0.0)
        if R is not None:
            r = tl.load(R + offset, valid, other=0.0)
            u = (u.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
        tl.store(U + offset, u, valid)
        f = u.to(tl.float32)
        mean_sq = tl.div_rn(tl.sum(f * f, 0), H * 1.0)
        inv = tl.div_rn(1.0, tl.sqrt_rn(mean_sq + EPSILON))
        tl.store(INV + row, inv)
        if logical < N_UND:
            weight = tl.load(WU + col, valid, other=0.0)
        else:
            weight = tl.load(WG + col, valid, other=0.0)
        # Qwen2 casts the normalized activation *before* applying the learned scale.
        n = (f * inv).to(tl.bfloat16)
        tl.store(Y + offset, n.to(tl.float32) * weight.to(tl.float32), valid)

    @triton.jit
    def _backward_dx(DY, DU, U, INV, WU, WG, ORDER, N_UND, DX, H: tl.constexpr):
        logical = tl.program_id(0)
        row = tl.load(ORDER + logical)
        col = tl.arange(0, 4096)
        valid = col < H
        offset = row * H + col
        inv = tl.load(INV + row)
        v = tl.load(U + offset, valid, other=0.0).to(tl.float32) * inv
        dy = tl.load(DY + offset, valid, other=0.0).to(tl.float32)
        if logical < N_UND:
            weight = tl.load(WU + col, valid, other=0.0)
        else:
            weight = tl.load(WG + col, valid, other=0.0)
        g = dy * weight.to(tl.float32)
        dot = tl.div_rn(tl.sum(v * g, 0), H * 1.0)
        dx = (g - v * dot) * inv
        if DU is not None:
            dx += tl.load(DU + offset, valid, other=0.0).to(tl.float32)
        tl.store(DX + offset, dx, valid)

    @triton.jit
    def _partial_dw(DY, U, INV, IDS, COUNT, PARTIAL, H: tl.constexpr, ROWS: tl.constexpr):
        # Tile boundaries start at the expert's first logical row, never at a pack offset.
        tile = tl.program_id(0)
        logical = tile * ROWS + tl.arange(0, ROWS)
        valid = logical < COUNT
        rows = tl.load(IDS + logical, valid, other=0)
        inv = tl.load(INV + rows, valid, other=0.0)
        col = tl.program_id(1) * 128 + tl.arange(0, 128)
        offsets = rows[:, None] * H + col[None, :]
        u = tl.load(U + offsets, valid[:, None], other=0.0).to(tl.float32)
        dy = tl.load(DY + offsets, valid[:, None], other=0.0).to(tl.float32)
        n = (u * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        tl.store(PARTIAL + tile * H + col, tl.sum(dy * n, axis=0))

    @triton.jit
    def _merge_dw(PARTIAL, DW, TILES, H: tl.constexpr):
        col = tl.program_id(0) * 128 + tl.arange(0, 128)
        acc = tl.full((128,), 0.0, tl.float32)
        for tile in range(TILES):
            acc += tl.load(PARTIAL + tile * H + col)
        tl.store(DW + col, acc)


_LAUNCH = {"num_warps": 4, "enable_fp_fusion": False}


def _weight_grad(dy, u, inv, ids):
    count = ids.numel()
    if not count:
        return u.new_zeros((HIDDEN,))
    tiles = triton.cdiv(count, 32)
    partial = torch.empty((tiles, HIDDEN), device=u.device, dtype=torch.float32)
    dw = u.new_empty((HIDDEN,))
    _partial_dw[(tiles, HIDDEN // 128)](dy, u, inv, ids, count, partial, HIDDEN, 32, **_LAUNCH)
    _merge_dw[(HIDDEN // 128,)](partial, dw, tiles, HIDDEN, **_LAUNCH)
    return dw


class _MotNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, und_weight, gen_weight, order, n_und):
        ctx.set_materialize_grads(False)
        ctx.n_und = n_und
        y, u = torch.empty_like(x), torch.empty_like(x)
        inv = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        if x.shape[0]:
            with torch.cuda.device(x.device):
                _forward[(x.shape[0],)](
                    x,
                    residual,
                    und_weight,
                    gen_weight,
                    order,
                    n_und,
                    y,
                    u,
                    inv,
                    HIDDEN,
                    EPS,
                    **_LAUNCH,
                )
        ctx.save_for_backward(u, inv, und_weight, gen_weight, order)
        return y, u

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, du):
        u, inv, wu, wg, order = ctx.saved_tensors
        need_x, need_r, need_wu, need_wg = ctx.needs_input_grad[:4]
        n = ctx.n_und
        if dy is None or not order.numel():
            dx = du if du is not None else torch.zeros_like(u)
            dwu = torch.zeros_like(wu) if need_wu else None
            dwg = torch.zeros_like(wg) if need_wg else None
        else:
            dy = dy.contiguous()
            dx = dwu = dwg = None
            with torch.cuda.device(u.device):
                if need_x or need_r:
                    dx = torch.empty_like(u)
                    _backward_dx[(u.shape[0],)](
                        dy,
                        None if du is None else du.contiguous(),
                        u,
                        inv,
                        wu,
                        wg,
                        order,
                        n,
                        dx,
                        HIDDEN,
                        **_LAUNCH,
                    )
                if need_wu:
                    dwu = _weight_grad(dy, u, inv, order[:n])
                if need_wg:
                    dwg = _weight_grad(dy, u, inv, order[n:])
            record_backward(
                "mot_fused_add_rmsnorm",
                kernel_id="triton_mot_fused_add_rmsnorm_bwd",
                impl="fixed_tree",
                family="triton",
            )
        return dx if need_x else None, dx if need_r else None, dwu, dwg, None, None


class MotFusedAddRMSNormTritonOp:
    """Strict BF16 profile. No reference or CPU fallback."""

    def __call__(
        self,
        x,
        residual,
        und_weight,
        gen_weight,
        und_indices=None,
        gen_indices=None,
        eps=EPS,
        *,
        routes=None,
    ):
        if triton is None or not x.is_cuda:
            raise RuntimeError("mot_fused_add_rmsnorm requires Triton on CUDA or ROCm")
        if torch.version.hip is not None:
            arch = torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
            if arch != "gfx942":
                raise RuntimeError("BAGEL ROCm profile requires gfx942")
        elif torch.cuda.get_device_capability(x.device)[0] < 8:
            raise RuntimeError("BAGEL CUDA profile requires SM80 or later")
        routes = validate_inputs(
            x, residual, und_weight, gen_weight, und_indices, gen_indices, eps, routes
        )
        return _MotNorm.apply(
            x.contiguous(),
            None if residual is None else residual.contiguous(),
            und_weight.contiguous(),
            gen_weight.contiguous(),
            routes._order,
            routes._n_und,
        )
