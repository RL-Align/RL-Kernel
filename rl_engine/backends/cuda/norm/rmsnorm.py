import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32

_RMSNORM_API_VERSION = 2


def _require_cuda_rmsnorm() -> None:
    """Raise when the compiled RMSNorm bindings are missing or stale."""
    if not _EXT_AVAILABLE or _C is None:
        raise RuntimeError("CUDA RMSNorm requires the compiled rl_engine._C extension.")
    names = ("rmsnorm_forward", "rmsnorm_backward_dx")
    missing = [name for name in names if not hasattr(_C, name)]
    if missing:
        raise RuntimeError(
            f"CUDA RMSNorm symbols ({', '.join(missing)}) are not compiled into _C. "
            "Rebuild the extension with csrc/cuda/norm/rmsnorm.cu."
        )
    api_version = getattr(_C, "rmsnorm_api_version", None)
    if api_version != _RMSNORM_API_VERSION:
        raise RuntimeError(
            f"CUDA RMSNorm requires rl_engine._C RMSNorm API version {_RMSNORM_API_VERSION} "
            f"(loaded {api_version!r}). Rebuild the extension with csrc/cuda/norm/rmsnorm.cu "
            "for weight_offset support."
        )


class RMSNormCuda(torch.autograd.Function):
    """
    PyTorch autograd wrapper for CUDA RMSNorm.
    """

    @staticmethod
    def forward(ctx, x, weight, mask=None, eps=1e-6, zero_centered=False, vectorized=False):
        """
        Forward:
          y = x * rsqrt(mean(x^2) + eps) * w_eff

        w_eff = weight (plain), or weight + 1.0 with the FP32 cast point
        frozen before the multiply (zero_centered maps to weight_offset=1.0).

        Input:
          x:      [T, H], fp16/bf16/fp32 CUDA tensor
          weight: [H],    x dtype or float32 CUDA tensor (weight_offset is
            added to the FP32-widened weight; y and dx follow x's dtype)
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
        _require_cuda_rmsnorm()

        if mask is None:
            mask = torch.ones((x.shape[0],), device=x.device, dtype=torch.bool)
        else:
            assert mask.is_cuda, "mask must be CUDA tensor"
            assert mask.is_contiguous(), "mask must be contiguous"
            assert mask.dtype == torch.bool, "mask must be bool"
            assert mask.dim() == 1, "mask must be [T]"
            assert mask.shape[0] == x.shape[0], "mask length mismatch"

        weight_offset = 1.0 if zero_centered else 0.0
        if vectorized:
            assert _EXT_AVAILABLE and hasattr(
                _C, "rmsnorm_forward_staged"
            ), "RMSNorm staged CUDA extension is unavailable. Please rebuild with rmsnorm.cu."
            y, rstd = _C.rmsnorm_forward_staged(x, weight, float(eps), weight_offset)
        else:
            y, rstd = _C.rmsnorm_forward(x, weight, float(eps), weight_offset)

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

        weight_offset = 1.0 if ctx.zero_centered else 0.0
        if ctx.vectorized:
            assert _EXT_AVAILABLE and hasattr(
                _C, "rmsnorm_backward_dx_staged"
            ), "RMSNorm staged CUDA extension is unavailable. Please rebuild with rmsnorm.cu."
            dx = _C.rmsnorm_backward_dx_staged(dy, x, weight, rstd, weight_offset)
        else:
            dx = _C.rmsnorm_backward_dx(dy, x, weight, rstd, weight_offset)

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
                "cuda_rmsnorm_zero_centered_staged_dx_declared_fp32_rowfold_dw"
                if ctx.zero_centered
                else "cuda_rmsnorm_staged_dx_declared_fp32_rowfold_dw"
            )
            dx_kernel = "rl_engine._C.rmsnorm_backward_dx_staged"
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

    The default path uses the strict scalar bindings in every case. The staged
    128-bit path stages each row with 128-bit shared-memory copies but keeps the
    scalar reduction order and association, so its rstd / y / dx are bitwise
    identical to the scalar path. ``vectorized=True`` selects the explicit
    ``rmsnorm_forward_staged`` / ``rmsnorm_backward_dx_staged`` bindings and fails
    closed unless alignment, H % VEC == 0 and shared memory preconditions hold.
    """
    return RMSNormCuda.apply(x, weight, mask, eps, zero_centered, vectorized)


class RMSNormCudaOp:
    """CUDA RMSNorm wrapper compatible with the shared operator harness."""

    backward_impl = "cuda_rmsnorm_dx_declared_fp32_rowfold_dw"

    def __init__(self, zero_centered: bool = False):
        _require_cuda_rmsnorm()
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
