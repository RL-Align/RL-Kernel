# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend NPU batch-invariant deterministic GEMM (WS1 #146, #563 Task 4).

Exposes two separately registered strict Ascend entries so callers never
conflate BF16 mid-split-tree arithmetic with FP32-accumulation arithmetic:

1. ``DetGemmAscendOp`` (``rlkernel.ascend.det_gemm.bf16_tree.v1``):
   32-element leaves accumulated in FP32 and rounded to BF16 (RNE), merged
   pairwise via a mid-split binary tree (``TREE_DEPTH=20``, up to
   ``R=33,554,432``). Optional 1D bias is added in FP32 after the tree root
   and before the single final cast. Native forward uses
   ``_C_npu.det_gemm_ascend_fwd*``; matmul backward uses FP32-accumulation
   rowwise VJP (``_C_npu.det_gemm_rowwise_ascend_fwd_fp32``), and native-weight
   linear backward uses ``det_gemm_ascend_fwd`` + ``det_gemm_ascend_db_transposed``
   plus deterministic FP32 ``dbias`` reduction.

2. ``DetGemmAscendFP32AccumOp`` (``rlkernel.ascend.det_gemm.fp32_accum.v1``):
   Fixed 4096-element ascending-tile FP32-accumulation GEMM routed through
   ``_C_npu.det_gemm_rowwise_ascend_fwd_fp32`` (supporting BF16, FP16, and FP32
   inputs, optional 1D bias in FP32, native ``[N, K]`` weights, and explicit
   output dtype casting).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

ASCEND_DET_GEMM_BF16_BACKEND_ID = "rlkernel.ascend.det_gemm.bf16_tree.v1"
ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID = "rlkernel.ascend.det_gemm.fp32_accum.v1"

ASCEND_DET_GEMM_TREE_LEAF = 32
ASCEND_DET_GEMM_TREE_DEPTH = 20
ASCEND_DET_GEMM_MAX_REDUCTION_LEN = ASCEND_DET_GEMM_TREE_LEAF << ASCEND_DET_GEMM_TREE_DEPTH
ASCEND_DET_GEMM_ROWWISE_TILE = 64

# Production is strictly fail-closed on "npu". CPU unit tests may monkeypatch
# this module attribute alongside a fake _C_npu implementation.
_EXPECTED_DEVICE_TYPE = "npu"

_BF16_ALLOWED_BIAS_DTYPES = (torch.bfloat16, torch.float32)
_FP32_ACCUM_ALLOWED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_REQUIRED = (
    "det_gemm_ascend_fwd",
    "det_gemm_ascend_fwd_rhs_transposed",
    "det_gemm_ascend_fwd_fp32",
    "det_gemm_ascend_da",
    "det_gemm_ascend_db",
    "det_gemm_ascend_db_transposed",
)

ASCEND_DET_GEMM_BF16_CAPABILITY: dict[str, Any] = {
    "backend_id": ASCEND_DET_GEMM_BF16_BACKEND_ID,
    "op_family": "det_gemm",
    "platform": "npu",
    "family": "ascend",
    "input_dtypes": ("bfloat16",),
    "output_dtypes": ("bfloat16", "float32"),
    "bias_dtypes": ("bfloat16", "float32"),
    "accumulation_dtype": "float32_leaf_bf16_node",
    "k_chunk_size": ASCEND_DET_GEMM_TREE_LEAF,
    "max_reduction_len": ASCEND_DET_GEMM_MAX_REDUCTION_LEN,
    "reduction_order": "ascending_32_leaf_midsplit_tree",
    "split_k": False,
    "batch_invariant": True,
    "tp_half_k_bitwise": True,
    "supports_bias": True,
    "supports_empty_inputs": True,
    "supports_nd_inputs": True,
    "supports_backward": True,
    "rhs_layouts": ("KN", "NK"),
    "workspace_bytes": 0,
    "ub_static_bytes": 120320,
    "native_path": "csrc/ascend/gemm/det_gemm_ascend.asc:det_gemm_ascend_fwd",
    "backward_native_path": (
        "csrc/ascend/gemm/det_gemm_rowwise_ascend.asc:det_gemm_rowwise_ascend_fwd_fp32 (matmul) / "
        "csrc/ascend/gemm/det_gemm_ascend.asc:det_gemm_ascend_fwd+"
        "det_gemm_ascend_db_transposed (linear)"
    ),
    "reference_path": "rl_engine.reference.gemm.det_gemm.DetGemmTreeReferenceOp",
    "fallback_allowed": False,
}

ASCEND_DET_GEMM_FP32_ACCUM_CAPABILITY: dict[str, Any] = {
    "backend_id": ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID,
    "op_family": "det_gemm_fp32_accum",
    "platform": "npu",
    "family": "ascend",
    "input_dtypes": ("bfloat16", "float16", "float32"),
    "output_dtypes": ("bfloat16", "float16", "float32"),
    "bias_dtypes": ("bfloat16", "float16", "float32"),
    "accumulation_dtype": "float32",
    "k_chunk_size": ASCEND_DET_GEMM_ROWWISE_TILE,
    "max_reduction_len": None,
    "reduction_order": "ascending_cube_k64_fp32_or_vec_k32_fp32",
    "split_k": False,
    "batch_invariant": True,
    "tp_half_k_bitwise": False,
    "supports_bias": True,
    "supports_empty_inputs": True,
    "supports_nd_inputs": True,
    "supports_backward": True,
    "rhs_layouts": ("KN", "NK"),
    "workspace_bytes": 0,
    "native_path": "csrc/ascend/gemm/det_gemm_rowwise_ascend.asc:det_gemm_rowwise_ascend_fwd_fp32",
    "backward_native_path": (
        "csrc/ascend/gemm/det_gemm_rowwise_ascend.asc:det_gemm_rowwise_ascend_fwd_fp32"
    ),
    "reference_path": "rl_engine.reference.gemm.det_gemm.DetGemmRowwiseFP32ReferenceOp",
    "fallback_allowed": False,
}


def _ensure_bf16_tree_ext() -> None:
    if not _NPU_EXT_AVAILABLE or _C_npu is None:
        raise RuntimeError(
            "strict RL-Kernel Ascend GEMM requires the compiled _C_npu "
            "extension; rebuild with KERNEL_ALIGN_FORCE_ASCEND=1 on an "
            "Ascend NPU host: 'pip install -e .'"
        )
    missing = [name for name in _REQUIRED if not hasattr(_C_npu, name)]
    if missing:
        raise RuntimeError(f"missing {', '.join(missing)} in _C_npu; rebuild the extension")


def _ensure_rowwise_fp32_ext() -> None:
    if not _NPU_EXT_AVAILABLE or _C_npu is None:
        raise RuntimeError(
            "strict RL-Kernel Ascend FP32-accumulation GEMM requires the compiled _C_npu "
            "extension; rebuild with KERNEL_ALIGN_FORCE_ASCEND=1 on an "
            "Ascend NPU host: 'pip install -e .'"
        )
    if not hasattr(_C_npu, "det_gemm_rowwise_ascend_fwd_fp32"):
        raise RuntimeError(
            "FP32 rowwise deterministic GEMM requires a rebuilt Ascend extension; "
            "rebuild with KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host"
        )


def _validate_device(tensor: torch.Tensor, name: str) -> None:
    if tensor.device.type != _EXPECTED_DEVICE_TYPE:
        raise ValueError(
            f"{name} must be on {_EXPECTED_DEVICE_TYPE!r}, got {tensor.device.type!r}"
        )


def _validate_and_flatten(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    rhs_transposed: bool,
    allowed_input_dtypes: tuple[torch.dtype, ...],
    allowed_bias_dtypes: tuple[torch.dtype, ...],
    output_dtype: torch.dtype | None = None,
    allowed_output_dtypes: tuple[torch.dtype, ...] | None = None,
    max_reduction_len: int | None = None,
    op_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, ...], int, int, int]:
    _validate_device(a, f"{op_name} input a")
    _validate_device(b, f"{op_name} input b")
    if a.device != b.device:
        raise ValueError(f"{op_name}: inputs must be on the same device ({a.device} vs {b.device})")
    if a.dtype not in allowed_input_dtypes or b.dtype not in allowed_input_dtypes:
        raise TypeError(
            f"{op_name}: unsupported input dtypes ({a.dtype}, {b.dtype}); "
            f"expected one of {allowed_input_dtypes}"
        )
    if a.ndim < 2 or b.ndim != 2:
        raise ValueError(
            f"{op_name}: expected a with shape [..., K] and 2D rhs, "
            f"got {tuple(a.shape)} and {tuple(b.shape)}"
        )

    lead_shape = tuple(a.shape[:-1])
    m = math.prod(lead_shape)
    k = int(a.shape[-1])
    n = int(b.shape[0] if rhs_transposed else b.shape[1])
    rhs_k = int(b.shape[1] if rhs_transposed else b.shape[0])
    if rhs_k != k:
        raise ValueError(f"{op_name}: reduction dim mismatch (a has K={k}, rhs has K={rhs_k})")
    if max_reduction_len is not None and k > max_reduction_len:
        raise ValueError(
            f"{op_name}: reduction dim K={k} exceeds max supported {max_reduction_len}"
        )

    bias_c: torch.Tensor | None = None
    if bias is not None:
        _validate_device(bias, f"{op_name} bias")
        if bias.device != a.device:
            raise ValueError(
                f"{op_name}: bias must be on the same device as inputs ({bias.device} vs {a.device})"
            )
        if bias.ndim != 1 or int(bias.numel()) != n:
            raise ValueError(
                f"{op_name}: bias must be 1D with length {n}, got shape {tuple(bias.shape)}"
            )
        if bias.dtype not in allowed_bias_dtypes:
            raise TypeError(
                f"{op_name}: unsupported bias dtype {bias.dtype}; "
                f"expected one of {allowed_bias_dtypes}"
            )
        bias_c = bias.contiguous()

    if output_dtype is not None and allowed_output_dtypes is not None:
        if output_dtype not in allowed_output_dtypes:
            raise TypeError(
                f"{op_name}: unsupported output_dtype {output_dtype}; "
                f"expected one of {allowed_output_dtypes}"
            )

    a2 = a.reshape(m, k).contiguous()
    b2 = b.contiguous()
    return a2, b2, bias_c, lead_shape, m, k, n


def _call_bf16_fwd(
    a2: torch.Tensor,
    b2: torch.Tensor,
    *,
    rhs_transposed: bool,
    output_fp32: bool,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if rhs_transposed:
        fn = _C_npu.det_gemm_ascend_fwd_rhs_transposed
    elif output_fp32:
        fn = _C_npu.det_gemm_ascend_fwd_fp32
    else:
        fn = _C_npu.det_gemm_ascend_fwd
    if bias is None:
        return fn(a2, b2)
    return fn(a2, b2, bias)


def _rowwise_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    rhs_transposed: bool = False,
) -> torch.Tensor:
    _ensure_rowwise_fp32_ext()
    if a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16):
        # Preserve native BF16/FP16 so the C++ dispatcher routes to the Cube
        # Mmad FP32-accumulation kernel instead of upcasting to Vector FP32.
        a_in = a.contiguous()
        b_in = b.contiguous()
    else:
        a_in = a.float().contiguous()
        b_in = b.float().contiguous()
    if bias is None and not rhs_transposed:
        return _C_npu.det_gemm_rowwise_ascend_fwd_fp32(a_in, b_in)
    bias_f32 = None if bias is None else bias.float().contiguous()
    return _C_npu.det_gemm_rowwise_ascend_fwd_fp32(a_in, b_in, bias_f32, rhs_transposed)


def _reduce_bias_grad_fp32(grad_2d: torch.Tensor, bias_dtype: torch.dtype) -> torch.Tensor:
    m, n = grad_2d.shape
    if n == 0:
        return torch.empty((0,), device=grad_2d.device, dtype=bias_dtype)
    if m == 0:
        return torch.zeros((n,), device=grad_2d.device, dtype=bias_dtype)
    if grad_2d.dtype in (torch.bfloat16, torch.float16):
        # 1.0 is exact in BF16 and FP16, enabling the Cube FP32-accum path.
        ones = torch.ones((1, m), device=grad_2d.device, dtype=grad_2d.dtype)
        return _rowwise_fp32(ones, grad_2d).squeeze(0).to(bias_dtype)
    ones = torch.ones((1, m), device=grad_2d.device, dtype=torch.float32)
    return _rowwise_fp32(ones, grad_2d.float()).squeeze(0).to(bias_dtype)


class _DetGemmAscendFn(Function):
    @staticmethod
    def forward(ctx, a, b, output_fp32=False, bias=None):
        a2, b2, bias_c, lead_shape, m, k, n = _validate_and_flatten(
            a,
            b,
            bias=bias,
            rhs_transposed=False,
            allowed_input_dtypes=(torch.bfloat16,),
            allowed_bias_dtypes=_BF16_ALLOWED_BIAS_DTYPES,
            max_reduction_len=ASCEND_DET_GEMM_MAX_REDUCTION_LEN,
            op_name="DetGemmAscendOp",
        )
        ctx.save_for_backward(a2, b2, bias_c)
        ctx.lead_shape = lead_shape
        ctx.has_bias = bias_c is not None
        out_dtype = torch.float32 if output_fp32 else torch.bfloat16
        if m == 0 or n == 0:
            out = torch.empty((m, n), device=a2.device, dtype=out_dtype)
        elif k == 0:
            if bias_c is not None:
                out = bias_c.float().unsqueeze(0).expand(m, n).to(out_dtype).contiguous()
            else:
                out = torch.zeros((m, n), device=a2.device, dtype=out_dtype)
        else:
            out = _call_bf16_fwd(
                a2, b2, rhs_transposed=False, output_fp32=bool(output_fp32), bias=bias_c
            )
        return out.reshape(*lead_shape, n)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        # FP32-accumulation rowwise backward (the canonical row-fold VJP).
        # The BF16 mid-split tree grads round at every node, which the
        # gradient-accuracy judgment compares against unrounded FP32
        # reference grads (a structural 2.0-4.0 residual at near-cancellation
        # outputs); the rowwise kernels reduce each output row in one fixed
        # per-row order with FP32 accumulation, so the gradients are both
        # batch-invariant and ULP-close to the FP32 reference.
        a2, b2, bias_c = ctx.saved_tensors
        m, k = a2.shape
        n = b2.shape[1]
        grad_raw = grad_out.reshape(m, n).contiguous()
        use_native_cube = (
            grad_raw.dtype == a2.dtype == b2.dtype
            and grad_raw.dtype in (torch.bfloat16, torch.float16)
        )
        grad_in = grad_raw if use_native_cube else grad_raw.float()
        da = None
        if ctx.needs_input_grad[0]:
            if m == 0 or k == 0:
                da = torch.empty((m, k), device=a2.device, dtype=a2.dtype).reshape(
                    *ctx.lead_shape, k
                )
            elif n == 0:
                da = torch.zeros((m, k), device=a2.device, dtype=a2.dtype).reshape(
                    *ctx.lead_shape, k
                )
            else:
                b_in = b2 if use_native_cube else b2.float()
                da = (
                    _rowwise_fp32(grad_in, b_in, rhs_transposed=True)
                    .to(a2.dtype)
                    .reshape(*ctx.lead_shape, k)
                )
        db = None
        if ctx.needs_input_grad[1]:
            if k == 0 or n == 0:
                db = torch.empty((k, n), device=b2.device, dtype=b2.dtype)
            elif m == 0:
                db = torch.zeros((k, n), device=b2.device, dtype=b2.dtype)
            else:
                a_in = a2 if use_native_cube else a2.float()
                db = _rowwise_fp32(a_in.t().contiguous(), grad_in).to(b2.dtype)
        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            dbias = _reduce_bias_grad_fp32(grad_in, bias_c.dtype)
        record_backward(
            "det_gemm",
            kernel_id="rl_engine._C_npu.det_gemm_rowwise_ascend_fwd_fp32",
            impl="ascend_rowwise_fp32_accum_det_gemm",
            family="ascend",
        )
        return da, db, None, dbias


class _DetLinearAscendFn(Function):
    @staticmethod
    def forward(ctx, a, weight, bias=None):
        a2, weight_c, bias_c, lead_shape, m, k, n = _validate_and_flatten(
            a,
            weight,
            bias=bias,
            rhs_transposed=True,
            allowed_input_dtypes=(torch.bfloat16,),
            allowed_bias_dtypes=_BF16_ALLOWED_BIAS_DTYPES,
            max_reduction_len=ASCEND_DET_GEMM_MAX_REDUCTION_LEN,
            op_name="DetGemmAscendOp.linear",
        )
        ctx.save_for_backward(a2, weight_c, bias_c)
        ctx.lead_shape = lead_shape
        ctx.has_bias = bias_c is not None
        if m == 0 or n == 0:
            out = torch.empty((m, n), device=a2.device, dtype=torch.bfloat16)
        elif k == 0:
            if bias_c is not None:
                out = bias_c.float().unsqueeze(0).expand(m, n).to(torch.bfloat16).contiguous()
            else:
                out = torch.zeros((m, n), device=a2.device, dtype=torch.bfloat16)
        else:
            out = _call_bf16_fwd(
                a2, weight_c, rhs_transposed=True, output_fp32=False, bias=bias_c
            )
        return out.reshape(*lead_shape, n)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        a2, weight_c, bias_c = ctx.saved_tensors
        m, k = a2.shape
        n = weight_c.shape[0]
        grad_2d = grad_out.reshape(m, n).contiguous()
        grad_bf16 = grad_2d if grad_2d.dtype == torch.bfloat16 else grad_2d.to(torch.bfloat16)
        # weight is physical [N,K]: reading it as logical [K'=N, N'=K] yields
        # dA = dC @ weight, the same trick the CUDA linear backward uses.
        da = None
        if ctx.needs_input_grad[0]:
            if m == 0 or k == 0:
                da = torch.empty((m, k), device=a2.device, dtype=a2.dtype).reshape(
                    *ctx.lead_shape, k
                )
            elif n == 0:
                da = torch.zeros((m, k), device=a2.device, dtype=a2.dtype).reshape(
                    *ctx.lead_shape, k
                )
            else:
                da = _C_npu.det_gemm_ascend_fwd(grad_bf16, weight_c).reshape(*ctx.lead_shape, k)
        dweight = None
        if ctx.needs_input_grad[1]:
            if n == 0 or k == 0:
                dweight = torch.empty((n, k), device=weight_c.device, dtype=weight_c.dtype)
            elif m == 0:
                dweight = torch.zeros((n, k), device=weight_c.device, dtype=weight_c.dtype)
            else:
                dweight = _C_npu.det_gemm_ascend_db_transposed(a2, grad_bf16)
        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            dbias = _reduce_bias_grad_fp32(grad_2d.float(), bias_c.dtype)
        record_backward(
            "det_gemm",
            kernel_id=(
                "rl_engine._C_npu.det_gemm_ascend_fwd+"
                "rl_engine._C_npu.det_gemm_ascend_db_transposed"
            ),
            impl="ascend_det_gemm_linear",
            family="ascend",
        )
        return da, dweight, dbias


class _DetGemmAscendAccumFn(Function):
    @staticmethod
    def forward(
        ctx,
        a,
        b,
        bias=None,
        rhs_transposed=False,
        output_dtype=torch.float32,
    ):
        a2, b2, bias_c, lead_shape, m, k, n = _validate_and_flatten(
            a,
            b,
            bias=bias,
            rhs_transposed=bool(rhs_transposed),
            allowed_input_dtypes=_FP32_ACCUM_ALLOWED_DTYPES,
            allowed_bias_dtypes=_FP32_ACCUM_ALLOWED_DTYPES,
            output_dtype=output_dtype,
            allowed_output_dtypes=_FP32_ACCUM_ALLOWED_DTYPES,
            op_name="DetGemmAscendFP32AccumOp",
        )
        ctx.save_for_backward(a2, b2, bias_c)
        ctx.lead_shape = lead_shape
        ctx.rhs_transposed = bool(rhs_transposed)
        ctx.has_bias = bias_c is not None
        if m == 0 or n == 0:
            out_f32 = torch.empty((m, n), device=a2.device, dtype=torch.float32)
        elif k == 0:
            if bias_c is not None:
                out_f32 = bias_c.float().unsqueeze(0).expand(m, n).contiguous()
            else:
                out_f32 = torch.zeros((m, n), device=a2.device, dtype=torch.float32)
        else:
            out_f32 = _rowwise_fp32(
                a2, b2, bias=bias_c, rhs_transposed=bool(rhs_transposed)
            )
        out = out_f32 if output_dtype == torch.float32 else out_f32.to(output_dtype)
        return out.reshape(*lead_shape, n)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        a2, b2, bias_c = ctx.saved_tensors
        m, k = a2.shape
        n = b2.shape[0] if ctx.rhs_transposed else b2.shape[1]
        grad_raw = grad_out.reshape(m, n).contiguous()
        use_native_cube = (
            grad_raw.dtype == a2.dtype == b2.dtype
            and grad_raw.dtype in (torch.bfloat16, torch.float16)
        )
        grad_in = grad_raw if use_native_cube else grad_raw.float()
        a_in = a2 if use_native_cube else a2.float()
        b_in = b2 if use_native_cube else b2.float()
        da = None
        if ctx.needs_input_grad[0]:
            if m == 0 or k == 0:
                da = torch.empty((m, k), device=a2.device, dtype=a2.dtype).reshape(
                    *ctx.lead_shape, k
                )
            elif n == 0:
                da = torch.zeros((m, k), device=a2.device, dtype=a2.dtype).reshape(
                    *ctx.lead_shape, k
                )
            else:
                da = (
                    _rowwise_fp32(
                        grad_in,
                        b_in,
                        rhs_transposed=not ctx.rhs_transposed,
                    )
                    .to(a2.dtype)
                    .reshape(*ctx.lead_shape, k)
                )
        db = None
        if ctx.needs_input_grad[1]:
            if ctx.rhs_transposed:
                if n == 0 or k == 0:
                    db = torch.empty((n, k), device=b2.device, dtype=b2.dtype)
                elif m == 0:
                    db = torch.zeros((n, k), device=b2.device, dtype=b2.dtype)
                else:
                    db = _rowwise_fp32(
                        grad_in.t().contiguous(),
                        a_in,
                        rhs_transposed=False,
                    ).to(b2.dtype)
            else:
                if k == 0 or n == 0:
                    db = torch.empty((k, n), device=b2.device, dtype=b2.dtype)
                elif m == 0:
                    db = torch.zeros((k, n), device=b2.device, dtype=b2.dtype)
                else:
                    db = _rowwise_fp32(
                        a_in.t().contiguous(),
                        grad_in,
                        rhs_transposed=False,
                    ).to(b2.dtype)
        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            dbias = _reduce_bias_grad_fp32(grad_in, bias_c.dtype)
        record_backward(
            "det_gemm",
            kernel_id="rl_engine._C_npu.det_gemm_rowwise_ascend_fwd_fp32",
            impl="ascend_rowwise_fp32_accum_det_gemm",
            family="ascend",
        )
        return da, db, dbias, None, None


class DetGemmAscendOp:
    """Batch-invariant deterministic BF16 mid-split-tree GEMM on Ascend NPU.

    a:[...,K] bf16, b:[K,N] bf16 -> [...,N] bf16 (or fp32 via forward_fp32).
    Strict backend: out-of-domain inputs are rejected up front and no
    non-strict fallback exists (the same refusal contract as CUDA DetGemmOp).
    """

    backend_id = ASCEND_DET_GEMM_BF16_BACKEND_ID

    def __init__(self) -> None:
        _ensure_bf16_tree_ext()
        self.has_hardware_op = True
        logger.info("Successfully linked to precompiled _C_npu.det_gemm_ascend kernels.")

    def capability_metadata(self) -> dict[str, Any]:
        return dict(ASCEND_DET_GEMM_BF16_CAPABILITY)

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _DetGemmAscendFn.apply(a, b, False, bias)

    def forward_fp32(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _DetGemmAscendFn.apply(a, b, True, bias)

    def forward_accum_fp32(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """FP32-accumulation rowwise GEMM, the twin of the CUDA op's entry.

        The canonical row-fold VJP drives its matmuls through this path. It
        does not round intermediate nodes to BF16, so gradients keep the FP32
        accumulation the contract requires; determinism comes from the fixed
        per-row reduction order of the underlying kernel rather than from the
        BF16 mid-split tree used by the BF16 forward.
        """
        out_dt = torch.float32 if output_dtype is None else output_dtype
        return _DetGemmAscendAccumFn.apply(a, b, bias, False, out_dt)

    def linear(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply a native [N,K] linear weight without materializing weight.T."""
        return _DetLinearAscendFn.apply(a, weight, bias)

    def parameter_vjp_contributions_fp32(
        self,
        *,
        a: torch.Tensor,
        b: torch.Tensor,
        grad_output: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Canonical row-fold parameter contribution (the CUDA twin).

        dW[k,n] = sum_tokens a[t,k] * dC[t,n]: each token's FP32 outer
        product is returned per row, and the C4 harness accumulates the
        per-row contributions in FP32 across call spans, so chunked /
        padded / permuted layouts sum the same row contributions in the
        same order and produce a bitwise-identical weight gradient.
        """
        del b
        lead_shape = tuple(a.shape[:-1])
        m = math.prod(lead_shape)
        rows_a = a.reshape(m, a.shape[-1]).float()
        rows_g = grad_output.reshape(m, grad_output.shape[-1]).float()
        out = {"b": rows_a[:, :, None] * rows_g[:, None, :]}
        if bias is not None:
            out["bias"] = rows_g
        return out


class DetGemmAscendFP32AccumOp:
    """Separately registered FP32-accumulation deterministic GEMM on Ascend NPU.

    Uses fixed 4096-element ascending-tile FP32 accumulation via
    ``_C_npu.det_gemm_rowwise_ascend_fwd_fp32`` with optional FP32 bias and
    explicit output dtype casting. Strict fail-closed: no non-strict fallback.
    """

    backend_id = ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID

    def __init__(self) -> None:
        _ensure_rowwise_fp32_ext()
        self.has_hardware_op = True
        logger.info(
            "Successfully linked to precompiled _C_npu.det_gemm_rowwise_ascend_fwd_fp32 kernel."
        )

    def capability_metadata(self) -> dict[str, Any]:
        return dict(ASCEND_DET_GEMM_FP32_ACCUM_CAPABILITY)

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_dt = torch.float32 if output_dtype is None else output_dtype
        return _DetGemmAscendAccumFn.apply(a, b, bias, False, out_dt)

    def forward_fp32(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _DetGemmAscendAccumFn.apply(a, b, bias, False, torch.float32)

    def forward_accum_fp32(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_dt = torch.float32 if output_dtype is None else output_dtype
        return _DetGemmAscendAccumFn.apply(a, b, bias, False, out_dt)

    def linear(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Apply a native [N,K] linear weight with FP32 accumulation."""
        out_dt = torch.float32 if output_dtype is None else output_dtype
        return _DetGemmAscendAccumFn.apply(a, weight, bias, True, out_dt)

    def parameter_vjp_contributions_fp32(
        self,
        *,
        a: torch.Tensor,
        b: torch.Tensor,
        grad_output: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del b
        lead_shape = tuple(a.shape[:-1])
        m = math.prod(lead_shape)
        rows_a = a.reshape(m, a.shape[-1]).float()
        rows_g = grad_output.reshape(m, grad_output.shape[-1]).float()
        out = {"b": rows_a[:, :, None] * rows_g[:, None, :]}
        if bias is not None:
            out["bias"] = rows_g
        return out


DetGemmOp = DetGemmAscendOp


def det_gemm_backend() -> str:
    return "ascend_bf16_tree"


def det_gemm_backend_id() -> str:
    return ASCEND_DET_GEMM_BF16_BACKEND_ID


def det_gemm_fp32_accum_backend_id() -> str:
    return ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID


def det_gemm_fallback_reason() -> str | None:
    return None


def deterministic_gemm_ascend(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Functional entry. a:[...,K] bf16, b:[K,N] bf16 -> [...,N] bf16."""
    _ensure_bf16_tree_ext()
    return _DetGemmAscendFn.apply(a, b, False, bias)


deterministic_gemm = deterministic_gemm_ascend


def deterministic_gemm_ascend_fp32_accum(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Functional entry for FP32-accumulation deterministic GEMM on Ascend NPU."""
    _ensure_rowwise_fp32_ext()
    out_dt = torch.float32 if output_dtype is None else output_dtype
    return _DetGemmAscendAccumFn.apply(a, b, bias, False, out_dt)


def det_gemm_linear(
    a: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    native_op: Callable[..., torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a native [N,K] linear weight through the strict Ascend BF16 tree GEMM."""
    if out is not None:
        raise RuntimeError("direct-output deterministic GEMM is not supported on Ascend")
    _ensure_bf16_tree_ext()
    if native_op is not None:
        if bias is not None:
            return native_op(a, weight, bias=bias)
        return native_op(a, weight)
    return _DetLinearAscendFn.apply(a, weight, bias)


def det_gemm_linear_fp32_accum(
    a: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply a native [N,K] linear weight through the strict Ascend FP32-accum GEMM."""
    _ensure_rowwise_fp32_ext()
    out_dt = torch.float32 if output_dtype is None else output_dtype
    return _DetGemmAscendAccumFn.apply(a, weight, bias, True, out_dt)


def det_gemm_linear_input_gradient(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    *,
    native_op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute ``dX = dY @ weight`` through the strict Ascend BF16 tree GEMM."""
    _ensure_bf16_tree_ext()
    if native_op is not None:
        return native_op(grad_output, weight)
    return _C_npu.det_gemm_ascend_fwd(grad_output, weight)


def det_gemm_linear_weight_gradient(
    a: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    native_op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute ``dWeight = dY.T @ X`` through the strict Ascend BF16 tree GEMM."""
    _ensure_bf16_tree_ext()
    if native_op is not None:
        return native_op(a, grad_output)
    return _C_npu.det_gemm_ascend_db_transposed(a, grad_output)


__all__ = [
    "ASCEND_DET_GEMM_BF16_BACKEND_ID",
    "ASCEND_DET_GEMM_BF16_CAPABILITY",
    "ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID",
    "ASCEND_DET_GEMM_FP32_ACCUM_CAPABILITY",
    "ASCEND_DET_GEMM_MAX_REDUCTION_LEN",
    "ASCEND_DET_GEMM_ROWWISE_TILE",
    "ASCEND_DET_GEMM_TREE_DEPTH",
    "ASCEND_DET_GEMM_TREE_LEAF",
    "DetGemmAscendFP32AccumOp",
    "DetGemmAscendOp",
    "DetGemmOp",
    "det_gemm_backend",
    "det_gemm_backend_id",
    "det_gemm_fallback_reason",
    "det_gemm_fp32_accum_backend_id",
    "det_gemm_linear",
    "det_gemm_linear_fp32_accum",
    "det_gemm_linear_input_gradient",
    "det_gemm_linear_weight_gradient",
    "deterministic_gemm",
    "deterministic_gemm_ascend",
    "deterministic_gemm_ascend_fp32_accum",
]
