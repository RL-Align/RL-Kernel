import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32

if _TRITON_AVAILABLE:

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
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)

        ss = tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(ss / H + EPS)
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
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        dy = tl.load(DY + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row).to(tl.float32)

        gw = dy * w
        dot = tl.sum(gw * x, axis=0)
        dx = rstd * gw - x * rstd * rstd * rstd * dot / H

        pdw = dy * x * rstd

        tl.store(DX + row * H + offs, dx, mask=mask)
        tl.store(PARTIAL_DW + row * H + offs, pdw, mask=mask)


def _require_triton():
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available for RMSNorm")


def rmsnorm_triton_forward_with_rstd(x, weight, eps: float = 1e-6):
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
    _rmsnorm_fwd_kernel[(rows,)](x, weight, output, rstd, rows, hidden, eps, BLOCK_H=block_hidden)
    return output, rstd


def rmsnorm_triton_backward_rows(grad_out, x, weight, rstd):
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
    )
    return dx, partial_dw


_BACKWARD_DX_KERNEL = "rl_engine.backends.shared.triton.norm.rmsnorm._rmsnorm_bwd_dx_kernel"
_BACKWARD_REDUCE_KERNEL = "rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"


def _weight_gradient(rows, weight):
    """The rows are summed in FP32 in a fixed order."""
    return reduce_rows_fp32(rows).to(weight.dtype)


class RMSNormTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        eps: float = 1e-6,
        operator_name: str = "rms_norm",
        record_provenance: bool = True,
    ):
        assert x.device.type in ("cuda", "hip", "xpu", "musa")
        assert weight.device.type in ("cuda", "hip", "xpu", "musa")
        assert x.dim() == 2 and weight.dim() == 1
        T, H = x.shape
        assert weight.numel() == H

        y, rstd = rmsnorm_triton_forward_with_rstd(x, weight, eps)
        ctx.save_for_backward(x, weight, rstd)
        ctx.operator_name = str(operator_name)
        ctx.record_provenance = bool(record_provenance)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rstd = ctx.saved_tensors
        dx, partial_dw = rmsnorm_triton_backward_rows(grad_out.contiguous(), x, weight, rstd)
        dw = None
        if ctx.needs_input_grad[1]:
            dw = _weight_gradient(partial_dw, weight)
        if ctx.record_provenance:
            kernel_id = _BACKWARD_DX_KERNEL
            if ctx.needs_input_grad[1]:
                kernel_id += "+" + _BACKWARD_REDUCE_KERNEL
            record_backward(
                ctx.operator_name,
                kernel_id=kernel_id,
                impl="triton_rmsnorm_dx_declared_fp32_rowfold_dw",
                family="triton",
            )
        return dx, dw, None, None, None


def rmsnorm_triton(
    x,
    weight,
    eps: float = 1e-6,
    *,
    operator_name: str = "rms_norm",
    record_provenance: bool = True,
):
    return RMSNormTriton.apply(x, weight, eps, operator_name, record_provenance)


class RMSNormTritonOp:
    """Triton RMSNorm wrapper compatible with the shared operator harness."""

    def __init__(self, *, operator_name: str = "rms_norm"):
        _require_triton()
        self.operator_name = str(operator_name)

    backward_impl = "triton_rmsnorm_dx_declared_fp32_rowfold_dw"

    def __call__(self, x, weight, *, eps: float = 1e-6, record_provenance: bool = True):
        return self.forward(x, weight, eps=eps, record_provenance=record_provenance)

    def forward(self, x, weight, *, eps: float = 1e-6, record_provenance: bool = True):
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        y_2d = rmsnorm_triton(
            x_2d,
            weight.contiguous(),
            eps=eps,
            operator_name=self.operator_name,
            record_provenance=record_provenance,
        )
        return y_2d.view_as(x)

    def parameter_vjp_contributions_fp32(self, *, x, weight, grad_output, eps: float = 1e-6):
        # The mean of PyTorch adds in an order that depends on the number of rows.
        x_2d = x.contiguous().view(-1, x.shape[-1])
        rstd = rmsnorm_triton_forward_with_rstd(x_2d, weight.contiguous(), eps)[1]
        rows = rmsnorm_dweight_rows_fp32(x, grad_output, rstd=rstd.view(x.shape[:-1]))
        return {"weight": rows}


class _WeightProduct(torch.autograd.Function):
    """``normed * weight``. Autograd would sum the weight gradient in another order."""

    @staticmethod
    def forward(ctx, normed, weight, operator_name: str = "rms_norm"):
        ctx.save_for_backward(normed, weight)
        ctx.operator_name = str(operator_name)
        return normed * weight

    @staticmethod
    def backward(ctx, grad_out):
        normed, weight = ctx.saved_tensors
        rows = (grad_out.float() * normed).reshape(-1, weight.numel())
        dw = _weight_gradient(rows, weight)
        kernel_ids = []
        if ctx.needs_input_grad[0]:
            kernel_ids.append(_BACKWARD_DX_KERNEL)
        if ctx.needs_input_grad[1]:
            kernel_ids.append(_BACKWARD_REDUCE_KERNEL)
        if kernel_ids:
            record_backward(
                ctx.operator_name,
                kernel_id="+".join(kernel_ids),
                impl="triton_two_roundings_dx_declared_fp32_rowfold_dw",
                family="triton",
            )
        return grad_out * weight, dw, None


class TwoRoundingsOp:
    """RMSNorm that rounds to the dtype of ``x`` before and after the weight."""

    def __init__(self, *, operator_name: str = "rms_norm"):
        self.operator_name = str(operator_name)

    def __call__(self, x, weight, *, eps: float):
        trained_weight = weight.requires_grad
        normed = self._normalization(x, weight, eps, record_provenance=not trained_weight)
        if trained_weight:
            return _WeightProduct.apply(normed, weight, self.operator_name)
        return normed * weight

    def parameter_vjp_contributions_fp32(self, *, x, weight, grad_output, eps: float):
        return {"weight": grad_output.float() * self._normalization(x, weight, eps)}

    def _normalization(self, x, weight, eps, *, record_provenance: bool = True):
        return RMSNormTritonOp(operator_name=self.operator_name)(
            x,
            torch.ones_like(weight),
            eps=eps,
            record_provenance=record_provenance,
        )
