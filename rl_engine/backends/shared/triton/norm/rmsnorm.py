import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32


def reduction_lanes(hidden: int) -> int:
    """Lane count of the declared row reduction (``choose_threads`` in ``rmsnorm.cu``).

    Part of the arithmetic, not a tuning knob: it decides which columns share a partial sum.
    """
    return next((lanes for lanes in (64, 128, 256) if hidden <= lanes), 512)


if _TRITON_AVAILABLE:

    @triton.jit
    def halving_sum(acc, LANES: tl.constexpr):
        """``block_reduce_sum`` of ``rmsnorm.cu``: ``s[i] += s[i + stride]``, stride LANES / 2 .. 1.

        Every ``tl.sum`` here adds two elements, so its own order cannot matter.
        """
        for i in tl.static_range(9):  # 512 lanes at most
            if (LANES >> (i + 1)) > 0:
                acc = tl.sum(tl.reshape(acc, (2, LANES >> (i + 1))), axis=0)
        return tl.sum(acc, axis=0)  # one element left

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X,
        W,
        Y,
        RSTD,
        T: tl.constexpr,
        H: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        LANES: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        if ZERO_CENTERED:
            w = w + 1.0

        # lane j left-folds columns j, j + LANES, ... (fused, as nvcc compiles the CUDA loop)
        acc = tl.zeros([LANES], dtype=tl.float32)
        for tile in tl.static_range(tl.cdiv(H, LANES)):
            cols = tile * LANES + tl.arange(0, LANES)
            part = tl.load(X + row * H + cols, mask=cols < H, other=0.0).to(tl.float32)
            acc = tl.math.fma(part, part, acc)
        ss = halving_sum(acc, LANES)
        rstd = tl.rsqrt(tl.math.div_rn(ss, H) + EPS)
        y = x * rstd * w

        tl.store(Y + row * H + offs, y, mask=mask)
        tl.store(RSTD + row, rstd)

    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        DY,
        X,
        W,
        RSTD,
        DX,
        PARTIAL_DW,
        T: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        LANES: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        dy = tl.load(DY + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row).to(tl.float32)
        if ZERO_CENTERED:
            w = w + 1.0

        gw = dy * w
        # same reduction as the forward, over (dy * w) * x
        acc = tl.zeros([LANES], dtype=tl.float32)
        for tile in tl.static_range(tl.cdiv(H, LANES)):
            cols = tile * LANES + tl.arange(0, LANES)
            m = cols < H
            wp = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                wp = wp + 1.0
            gp = tl.load(DY + row * H + cols, mask=m, other=0.0).to(tl.float32) * wp
            xp = tl.load(X + row * H + cols, mask=m, other=0.0).to(tl.float32)
            acc = tl.math.fma(gp, xp, acc)
        dot = halving_sum(acc, LANES)
        dx = rstd * gw - x * rstd * rstd * rstd * dot / H

        pdw = dy * x * rstd

        tl.store(DX + row * H + offs, dx, mask=mask)
        tl.store(PARTIAL_DW + row * H + offs, pdw, mask=mask)


def _require_triton():
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available for RMSNorm")


def rmsnorm_triton_forward_with_rstd(x, weight, eps: float = 1e-6, zero_centered: bool = False):
    _require_triton()
    assert x.device.type in ("cuda", "hip", "xpu", "musa")
    assert weight.device.type in ("cuda", "hip", "xpu", "musa")
    assert x.dim() == 2 and weight.dim() == 1
    rows, hidden = x.shape
    assert weight.numel() == hidden

    output = torch.empty_like(x)
    rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
    block_hidden = triton.next_power_of_2(hidden)
    assert block_hidden <= 131072, "H too large for this simple Triton kernel"
    _rmsnorm_fwd_kernel[(rows,)](
        x,
        weight,
        output,
        rstd,
        rows,
        hidden,
        eps,
        BLOCK_H=block_hidden,
        LANES=reduction_lanes(hidden),
        ZERO_CENTERED=zero_centered,
        num_warps=1,  # keeps the halving steps in registers and warp shuffles
    )
    return output, rstd


def rmsnorm_triton_backward_rows(grad_out, x, weight, rstd, zero_centered: bool = False):
    _require_triton()
    rows, hidden = x.shape
    dx = torch.empty_like(x)
    partial_dw = torch.empty((rows, hidden), device=x.device, dtype=torch.float32)
    block_hidden = triton.next_power_of_2(hidden)
    _rmsnorm_bwd_dx_kernel[(rows,)](
        grad_out,
        x,
        weight,
        rstd,
        dx,
        partial_dw,
        rows,
        hidden,
        BLOCK_H=block_hidden,
        LANES=reduction_lanes(hidden),
        ZERO_CENTERED=zero_centered,
        # one warp as in the forward; the three row vectors of a wide row need more registers
        num_warps=1 if hidden <= 512 else 4,
    )
    return dx, partial_dw


class RMSNormTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps: float = 1e-6, zero_centered: bool = False):
        assert x.device.type in ("cuda", "hip", "xpu", "musa")
        assert weight.device.type in ("cuda", "hip", "xpu", "musa")
        assert x.dim() == 2 and weight.dim() == 1
        T, H = x.shape
        assert weight.numel() == H

        y, rstd = rmsnorm_triton_forward_with_rstd(x, weight, eps, zero_centered=zero_centered)
        ctx.save_for_backward(x, weight, rstd)
        ctx.zero_centered = zero_centered
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rstd = ctx.saved_tensors
        dx, partial_dw = rmsnorm_triton_backward_rows(
            grad_out, x, weight, rstd, zero_centered=ctx.zero_centered
        )
        dw = reduce_rows_fp32(partial_dw)
        impl = (
            "triton_rmsnorm_zero_centered_dx_declared_fp32_rowfold_dw"
            if ctx.zero_centered
            else "triton_rmsnorm_dx_declared_fp32_rowfold_dw"
        )
        record_backward(
            "rms_norm",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.rmsnorm._rmsnorm_bwd_dx_kernel"
                "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            ),
            impl=impl,
            family="triton",
        )
        return dx, dw.to(weight.dtype), None, None


def rmsnorm_triton(x, weight, eps: float = 1e-6, zero_centered: bool = False):
    return RMSNormTriton.apply(x, weight, eps, zero_centered)


class RMSNormTritonOp:
    """Triton RMSNorm wrapper compatible with the shared operator harness."""

    backward_impl = "triton_rmsnorm_dx_declared_fp32_rowfold_dw"

    def __init__(self, zero_centered: bool = False):
        _require_triton()
        self.zero_centered = zero_centered
        self.backward_impl = (
            "triton_rmsnorm_zero_centered_dx_declared_fp32_rowfold_dw"
            if zero_centered
            else "triton_rmsnorm_dx_declared_fp32_rowfold_dw"
        )

    def __call__(self, x, weight, *, eps: float = 1e-6):
        return self.forward(x, weight, eps=eps)

    def forward(self, x, weight, *, eps: float = 1e-6):
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        y_2d = rmsnorm_triton(x_2d, weight.contiguous(), eps=eps, zero_centered=self.zero_centered)
        return y_2d.view_as(x)

    def parameter_vjp_contributions_fp32(self, *, x, weight, grad_output, eps: float = 1e-6):
        del weight
        x32 = x.float()
        rstd = torch.rsqrt(x32.square().mean(dim=-1) + float(eps))
        rows = grad_output.float() * x32 * rstd.unsqueeze(-1)
        return {"weight": rows}
