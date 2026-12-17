import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32


class RMSNormCuda(torch.autograd.Function):
    """
    PyTorch autograd wrapper for CUDA RMSNorm.
    """

    @staticmethod
    def forward(ctx, x, weight, mask=None, eps=1e-6, zero_centered=False, vectorized=False):
        """
        Forward:
          y = x * rsqrt(mean(x^2) + eps) * w_eff

        w_eff = weight (plain), or (1.0 + weight.float()) with the FP32 cast
        point frozen before the multiply (zero_centered).

        Input:
          x:      [T, H], fp16/bf16/fp32 CUDA tensor
          weight: [H],    fp16/bf16/fp32 CUDA tensor
          mask:   [T],    bool CUDA tensor
          eps:    float

        Output:
          y: [T, H]
        """
        assert x.is_cuda, "x must be CUDA tensor"
        assert weight.is_cuda, "weight must be CUDA tensor"
        assert x.is_contiguous(), "x must be contiguous"
        assert weight.is_contiguous(), "weight must be contiguous"
        assert x.dim() == 2, "x must be [T, H]"
        assert weight.dim() == 1, "weight must be [H]"
        assert x.shape[1] == weight.shape[0], "hidden size mismatch"
        assert _EXT_AVAILABLE and hasattr(
            _C, "rmsnorm_forward"
        ), "RMSNorm CUDA extension is unavailable. Please rebuild with rmsnorm.cu."

        if mask is None:
            mask = torch.ones((x.shape[0],), device=x.device, dtype=torch.bool)
        else:
            assert mask.is_cuda, "mask must be CUDA tensor"
            assert mask.is_contiguous(), "mask must be contiguous"
            assert mask.dtype == torch.bool, "mask must be bool"
            assert mask.dim() == 1, "mask must be [T]"
            assert mask.shape[0] == x.shape[0], "mask length mismatch"

        y, rstd = _C.rmsnorm_forward(x, weight, float(eps), zero_centered, vectorized)

        ctx.save_for_backward(x, weight, rstd, mask)
        ctx.eps = eps
        ctx.zero_centered = zero_centered
        ctx.vectorized = vectorized

        return y

    @staticmethod
    def backward(ctx, grad_out):
        """
        Backward:
          dx = CUDA row-wise deterministic kernel
          dw = FP32 row contributions followed by an ascending-row left fold
        """
        x, weight, rstd, mask = ctx.saved_tensors
        dy = grad_out.contiguous()

        dx = _C.rmsnorm_backward_dx(dy, x, weight, rstd, ctx.zero_centered, ctx.vectorized)

        # dW is identical for plain and zero_centered: d(w_eff)/dw == 1.
        # The fused kernel computes the same ascending-row FP32 left fold of
        # ((dy * x) * rstd) * mask directly from the low-precision inputs.
        if (
            torch.version.hip is None
            and _EXT_AVAILABLE
            and hasattr(_C, "rmsnorm_backward_dw_fused")
        ):
            dw = _C.rmsnorm_backward_dw_fused(dy, x, rstd, mask).to(weight.dtype)
            dw_kernel = "rl_engine._C.rmsnorm_backward_dw_fused"
        else:
            # The shape-independent FP32 left fold preserves the C2 Batch/Chunk
            # reduction order while the CUDA reducer executes it in one launch.
            rows = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
            # Multiplication is part of the pre-existing mask contract, including
            # IEEE propagation for non-finite inactive contributions.
            rows = rows * mask.to(dtype=rows.dtype).unsqueeze(-1)
            dw = reduce_rows_fp32(rows).to(weight.dtype)
            dw_kernel = (
                "rl_engine.ops.autograd.vjp_fp32.rmsnorm_dweight_rows_fp32"
                "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            )
        if ctx.vectorized:
            impl = (
                "cuda_rmsnorm_zero_centered_vec_dx_declared_fp32_rowfold_dw"
                if ctx.zero_centered
                else "cuda_rmsnorm_vec_dx_declared_fp32_rowfold_dw"
            )
            dx_kernel = "rl_engine._C.rmsnorm_backward_dx"
        else:
            impl = (
                "cuda_rmsnorm_zero_centered_dx_declared_fp32_rowfold_dw"
                if ctx.zero_centered
                else "cuda_rmsnorm_dx_declared_fp32_rowfold_dw"
            )
            dx_kernel = "rl_engine._C.rmsnorm_backward_dx"
        record_backward(
            "rms_norm",
            kernel_id=dx_kernel + "+" + dw_kernel,
            impl=impl,
            family="cuda",
        )

        return dx, dw, None, None, None, None


def rmsnorm_cuda(x, weight, eps=1e-6, mask=None, zero_centered=False, vectorized=False):
    """
    use:
        y = rmsnorm_cuda(x, weight)
        y = rmsnorm_cuda(x, weight, mask=mask)
        y = rmsnorm_cuda(x, weight, zero_centered=True)
        y = rmsnorm_cuda(x, weight, vectorized=True)
    """
    return RMSNormCuda.apply(x, weight, mask, eps, zero_centered, vectorized)


class RMSNormCudaOp:
    """CUDA RMSNorm wrapper compatible with the shared operator harness."""

    backward_impl = "cuda_rmsnorm_dx_declared_fp32_rowfold_dw"

    def __init__(self, zero_centered: bool = False):
        self.zero_centered = zero_centered
        if zero_centered:
            self.backward_impl = "cuda_rmsnorm_zero_centered_dx_declared_fp32_rowfold_dw"

    def __call__(self, x, weight, *, eps=1e-6):
        return self.forward(x, weight, eps=eps)

    def forward(self, x, weight, *, eps=1e-6):
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        y_2d = rmsnorm_cuda(x_2d, weight.contiguous(), eps=eps, zero_centered=self.zero_centered)
        return y_2d.view_as(x)

    def parameter_vjp_contributions_fp32(self, *, x, weight, grad_output, eps=1e-6):
        del weight
        x32 = x.float()
        rstd = torch.rsqrt(x32.square().mean(dim=-1) + float(eps))
        rows = grad_output.float() * x32 * rstd.unsqueeze(-1)
        return {"weight": rows}
