# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper shared SwiGLU with a scalar sigmoid on each original MoE input row."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.moe.shared_expert_gate import (
    gate_backward,
    gate_forward,
    input_gradient,
)
from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.gemm import det_gemm
from rl_engine.contracts.operators.shared_expert import (
    BACKEND_ID,
    FP32_BACKEND_ID,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    validate_shared_expert,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

# Above this row count the down projection reuses each weight across enough
# tiles to amortize promoting it once during packing.
_SMALL_BATCH_ROWS = 256


@triton.jit
def _pack_shared_weights(G, U, D, GU, DT, H: tl.constexpr, MID: tl.constexpr, BLOCK: tl.constexpr):
    # Transpose all three projections in one pass over corresponding tiles.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = i[:, None] * H + h[None, :]
    dst = h[:, None] * (2 * MID) + i[None, :]
    g = tl.load(G + src)
    u = tl.load(U + src)
    d = tl.load(D + h[:, None] * MID + i[None, :])
    tl.store(GU + dst, tl.trans(g))
    tl.store(GU + dst + MID, tl.trans(u))
    tl.store(DT + src, tl.trans(d))


def _project(
    a: Tensor, b: Tensor, dtype: torch.dtype = torch.float32, *, bf16_dot: bool = False
) -> Tensor:
    """Use BF16 operands only for the packed gate/up projection. Accumulate in FP32."""
    m, k = a.shape
    n = b.size(1)
    # Only the independent output tiles vary. Small token batches and the
    # single-row scalar weight gradient need more tiles to fill a Hopper.
    if bf16_dot:
        # Both operands already have BF16 storage. Keep the same K traversal
        # for every token, including single-token decode and graph replay.
        bm = 64 if m <= 1024 else 128
        bn = 64 if m <= 512 else 128
        warps = 4
    elif m <= 64 or (m <= 128 and n == INTERMEDIATE_SIZE):
        bm, bn, warps = 16, 16, 1
    elif m <= 512 and n == INTERMEDIATE_SIZE:
        bm, bn, warps = 32, 32, 2
    elif m <= _SMALL_BATCH_ROWS:
        bm, bn, warps = 32, 64, 4
    else:
        # For larger mixed projections, promote the reused right operand
        # once instead of converting it in every output row tile.
        if k >= 512 and a.dtype == torch.float32:
            b = b.float()
        bm = bn = 64
        warps = 4 if a.dtype == b.dtype else 8

    out = a.new_empty((m, n), dtype=dtype)
    grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
    det_gemm._det_gemm_fp32_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        n,
        1,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=64 if bf16_dot else 32,
        PROMOTE_INPUTS=not bf16_dot,
        num_warps=warps,
    )
    return out


def _mlp_forward(x, gate, up, down, *, backend_id):
    if backend_id not in (BACKEND_ID, FP32_BACKEND_ID):
        raise ValueError(f"Unknown shared_expert backend: {backend_id}")
    # Read the live weights on every invocation, including graph replay.
    h, i, block = HIDDEN_SIZE, INTERMEDIATE_SIZE, 32
    packed = gate.new_empty((h, 2 * i))
    dt_dtype = torch.float32 if x.size(0) > _SMALL_BATCH_ROWS else down.dtype
    dt = down.new_empty((i, h), dtype=dt_dtype)
    _pack_shared_weights[(i // block, h // block)](gate, up, down, packed, dt, h, i, block)
    gu = _project(x, packed, bf16_dot=backend_id == BACKEND_ID)
    del packed
    activation = _C.swiglu_packed_forward(gu)
    return gu, activation, _project(activation, dt)


class _SharedExpert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, down, scalar, backend_id):
        ctx.backend_id = backend_id
        if x.size(0) == 0:
            ctx.save_for_backward(x, gate, up, down, scalar)
            return torch.empty_like(x)

        gu, activation, branch = _mlp_forward(x, gate, up, down, backend_id=backend_id)
        output, probability = gate_forward(x, scalar, branch)

        nx, ng, nu, nd, nq, _ = ctx.needs_input_grad
        need_gu = nx or ng or nu
        ctx.save_for_backward(
            x if ng or nu or nq else None,
            gate if nx else None,
            up if nx else None,
            down if need_gu else None,
            scalar if nx else None,
            gu if need_gu else None,
            activation if nd else None,
            branch if nx or nq else None,
            probability,
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        nx, ng, nu, nd, nq, _ = ctx.needs_input_grad
        if dy.size(0) == 0:
            x, *weights = ctx.saved_tensors
            return (
                torch.empty_like(x) if nx else None,
                *(
                    torch.zeros_like(w) if need else None
                    for w, need in zip(weights, (ng, nu, nd, nq), strict=True)
                ),
                None,
            )

        x, gate, up, down, scalar, gu, activation, branch, probability = ctx.saved_tensors
        dx = dwg = dwu = dwd = dwq = None
        need_gu = nx or ng or nu
        kernels = "_shared_gate_bwd+_det_gemm_fp32_kernel"
        # Use explicit FP32 projections here. The generic GEMM's autograd
        # path would round the incoming gradients before these products.
        with torch.cuda.device(dy.device):
            db, dz = gate_backward(
                dy.resolve_neg().contiguous(),
                branch,
                probability,
                need_branch=need_gu or nd,
                need_logit=nx or nq,
            )
            if nq:
                dwq = _project(dz.T, x, torch.bfloat16)
            if nd:
                dwd = _project(db.T, activation, torch.bfloat16)
            if need_gu:
                dg, du = _C.swiglu_packed_backward(_project(db, down), gu)
                del db
                kernels += "+_C.swiglu_packed_backward"
                if ng and nu:
                    dwg, dwu = _project(torch.cat((dg, du), dim=1).T, x, torch.bfloat16).chunk(2)
                elif ng:
                    dwg = _project(dg.T, x, torch.bfloat16)
                elif nu:
                    dwu = _project(du.T, x, torch.bfloat16)
                if nx:
                    dx = input_gradient(_project(dg, gate), _project(du, up), dz, scalar)
                    kernels += "+_shared_input_grad"
        record_backward("shared_expert", kernel_id=kernels, impl=ctx.backend_id, family="cuda")
        return dx, dwg, dwu, dwd, dwq, None


class SharedExpertOp:
    """Original profile with FP32 operands in all projections."""

    op_class = "reduction"
    backend_id = FP32_BACKEND_ID

    def __call__(
        self,
        x: Tensor,
        gate_weight: Tensor,
        up_weight: Tensor,
        down_weight: Tensor,
        shared_gate_weight: Tensor,
    ) -> Tensor:
        weights = (gate_weight, up_weight, down_weight, shared_gate_weight)
        validate_shared_expert(x, *weights)
        if x.dtype != torch.bfloat16:
            raise TypeError("shared_expert requires BF16 inputs")
        if x.size(1) != HIDDEN_SIZE or gate_weight.size(0) != INTERMEDIATE_SIZE:
            raise ValueError("shared_expert requires hidden width 2048 and intermediate width 512")
        if x.numel() >= 2**31:
            raise ValueError("shared_expert exceeds the GEMM indexing limit")
        if not x.is_cuda or torch.version.hip is not None:
            raise RuntimeError("shared_expert requires NVIDIA CUDA")
        if torch.cuda.get_device_capability(x.device) != (9, 0):
            raise RuntimeError("shared_expert requires Hopper (SM90)")
        if getattr(det_gemm, "_det_gemm_fp32_kernel", None) is None:
            raise RuntimeError("shared_expert requires the Triton FP32 GEMM kernel")
        for symbol in ("swiglu_packed_forward", "swiglu_packed_backward"):
            if not callable(getattr(_C, symbol, None)):
                raise RuntimeError(f"shared_expert requires rl_engine._C.{symbol}")
        with torch.cuda.device(x.device):
            return _SharedExpert.apply(
                x.resolve_neg().contiguous(),
                *(w.resolve_neg().contiguous() for w in weights),
                self.backend_id,
            )


class BF16GateUpSharedExpertOp(SharedExpertOp):
    """Default Hopper profile with BF16 gate/up products and FP32 intermediates."""

    backend_id = BACKEND_ID
