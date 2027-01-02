# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from typing import Optional

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.utils.logger import logger

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


def _is_sm90_or_newer(device: torch.device) -> bool:
    try:
        return torch.cuda.get_device_capability(device)[0] in (9, 12)
    except Exception:
        return False


def _is_blackwell(device: torch.device) -> bool:
    try:
        return torch.cuda.get_device_capability(device)[0] == 12
    except Exception:
        return False


def _probe_lm_head_kernel_runnable() -> None:
    """One-time launch probe at construction.

    The extension can expose ``lm_head_sm90_forward`` yet contain only another
    arch's cubin (e.g. an ``sm_90`` build loaded on ``sm_120``). The registry only
    checks symbol presence and its fallback does not observe launch failures, so
    surface an incompatible image here: raising makes the registry fall back to
    the native op instead of failing on the first real forward.
    """
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        hidden = torch.zeros((1, 1), dtype=torch.bfloat16, device=device)
        weight = torch.zeros((1, 1), dtype=torch.bfloat16, device=device)
        _C.lm_head_sm90_forward(hidden, weight, None)
    except RuntimeError as exc:
        message = str(exc).lower()
        if "no kernel image" in message or "invalid device function" in message:
            raise RuntimeError(
                f"lm_head_sm90 kernel is not runnable on this device ({device}): {exc}"
            ) from exc
        raise


class _SM90LMHeadFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        output_fp32: bool,
    ):
        bias_to_save = (
            bias if bias is not None else torch.empty(0, device=hidden.device, dtype=hidden.dtype)
        )
        ctx.save_for_backward(hidden, weight, bias_to_save)
        ctx.has_bias = bias is not None
        ctx.output_fp32 = bool(output_fp32)
        weight_c = weight.contiguous()
        if output_fp32:
            return _C.lm_head_sm90_forward_fp32(hidden, weight_c, bias)
        return _C.lm_head_sm90_forward(hidden, weight_c, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, bias = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, weight.size(0)).contiguous()
        hidden_2d = hidden.reshape(-1, hidden.size(-1)).contiguous()
        weight_c = weight.contiguous()

        grad_hidden = grad_weight = grad_bias = None
        if ctx.output_fp32:
            # FP32-output forward still receives BF16 operands, but its backward
            # must accumulate in FP32: casting the upstream gradient to BF16
            # before the reduction loses small terms (e.g. [1 + 2**-9, -1] -> 0
            # instead of 2**-9). Accumulate in FP32 instead of the BF16
            # deterministic GEMM for this path.
            g = grad_2d.float()
            w = weight_c.float()
            h = hidden_2d.float()
            if ctx.needs_input_grad[0]:
                grad_hidden = (g @ w).reshape_as(hidden).to(hidden.dtype)
            if ctx.needs_input_grad[1]:
                grad_weight = (g.t().contiguous() @ h).to(weight.dtype)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_bias = g.sum(dim=0).to(bias.dtype)
            record_backward(
                "lm_head",
                kernel_id="rl_engine.backends.cuda.embedding.lm_head.fp32_accumulate",
                impl="fp32_matmul",
                family="cuda",
            )
            return grad_hidden, grad_weight, grad_bias, None

        if not _EXT_AVAILABLE or not hasattr(_C, "det_gemm_fwd"):
            raise RuntimeError(
                "SM90 LM-head backward requires _C.det_gemm_fwd; "
                "torch.matmul / cuBLAS fallback is forbidden"
            )
        if grad_2d.dtype != torch.bfloat16:
            grad_2d = grad_2d.to(torch.bfloat16)
        if hidden_2d.dtype != torch.bfloat16:
            hidden_2d = hidden_2d.to(torch.bfloat16)
        if weight_c.dtype != torch.bfloat16:
            weight_c = weight_c.to(torch.bfloat16)
        if ctx.needs_input_grad[0]:
            grad_hidden = _C.det_gemm_fwd(grad_2d, weight_c).reshape_as(hidden).to(hidden.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = _C.det_gemm_fwd(grad_2d.t().contiguous(), hidden_2d).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            rows = grad_output.reshape(-1, weight.size(0)).float()
            acc = torch.zeros((rows.shape[1],), device=rows.device, dtype=torch.float32)
            for index in range(rows.shape[0]):
                acc = acc + rows[index]
            grad_bias = acc.to(bias.dtype)
        record_backward(
            "lm_head",
            kernel_id="rl_engine._C.det_gemm_fwd",
            impl="cuda_det_gemm",
            family="cuda",
        )
        return grad_hidden, grad_weight, grad_bias, None


class SM90LMHeadOp:
    """Single-card SM90 batch-invariant CUDA LM-head op.

    The CUDA forward launches one CTA per output logit and performs the full K
    reduction in that CTA. There is no Split-K and no cuBLAS algorithm selection
    in the forward path, so a row's logits do not depend on batch layout.
    Backward uses the declared CUDA deterministic GEMM (no torch.matmul).

    On Blackwell (SM120), the deterministic backward path is BF16-only: it casts
    operands to BF16 before the deterministic GEMM, which would overflow FP16
    values near the FP16 maximum and silently round an FP32 weight. Any non-BF16
    hidden or weight (FP16/FP32 inputs, or a mixed BF16/FP32 pair) therefore
    delegates to the native LM-head reference on every supported arch (the
    BF16-only backward is not arch-specific); a BF16/BF16 pair keeps the CUDA path.
    Rank-1 ``[H]`` inputs are supported by reshaping through a temporary batch of
    one on all supported devices.
    """

    op_class = "reduction"
    is_batch_invariant = True
    backward_impl = "cuda_det_gemm"

    def __init__(self) -> None:
        if not _EXT_AVAILABLE or not hasattr(_C, "lm_head_sm90_forward"):
            raise RuntimeError(
                "lm_head_sm90_forward is not compiled into the extension. "
                "Rebuild the CUDA extension for the target arch "
                "(e.g. TORCH_CUDA_ARCH_LIST=12.0 on SM120)."
            )
        _probe_lm_head_kernel_runnable()
        logger.info("Successfully linked to precompiled _C.lm_head_sm90_forward kernel.")

    @staticmethod
    def _native_non_hopper(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        output_fp32: bool,
    ) -> torch.Tensor:
        from rl_engine.reference.embedding.lm_head import NativeLMHeadOp

        native = NativeLMHeadOp()
        if output_fp32:
            return native.forward_fp32(hidden, weight, bias=bias)
        return native.forward(hidden, weight, bias=bias)

    def _apply(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        output_fp32: bool,
    ) -> torch.Tensor:
        rank1 = hidden.dim() == 1
        hidden_2d = hidden.unsqueeze(0) if rank1 else hidden
        if not self._can_use_sm90(hidden_2d, weight, bias):
            raise RuntimeError(
                "SM90LMHeadOp requires SM90/SM120 CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        out = _SM90LMHeadFunction.apply(hidden_2d, weight, bias, output_fp32)
        return out.squeeze(0) if rank1 else out

    def __call__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(hidden, weight, bias=bias)

    def forward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden.is_cuda and (hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16):
            return self._native_non_hopper(hidden, weight, bias, False)
        return self._apply(hidden, weight, bias, False)

    def forward_fp32(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden.is_cuda and (hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16):
            return self._native_non_hopper(hidden, weight, bias, True)
        return self._apply(hidden, weight, bias, True)

    def parameter_vjp_contributions_fp32(self, *, hidden, weight, grad_output, bias=None):
        del weight, bias
        rows_h = hidden.reshape(-1, hidden.size(-1)).float()
        rows_g = grad_output.reshape(-1, grad_output.size(-1)).float()
        return {"weight": rows_g[:, :, None] * rows_h[:, None, :]}

    @staticmethod
    def _can_use_sm90(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> bool:
        bias_ok = bias is None or (
            bias.is_cuda
            and bias.device == hidden.device
            and bias.dim() == 1
            and bias.dtype in _SUPPORTED_DTYPES
        )
        return (
            hidden.is_cuda
            and weight.is_cuda
            and hidden.device == weight.device
            and _is_sm90_or_newer(hidden.device)
            and hidden.dim() >= 2
            and weight.dim() == 2
            and hidden.size(-1) == weight.size(1)
            and hidden.dtype in _SUPPORTED_DTYPES
            and weight.dtype in _SUPPORTED_DTYPES
            and bias_ok
        )
