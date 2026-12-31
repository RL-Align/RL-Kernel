# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated DeltaNet decay/beta gates and Q/K L2 normalization (RFC #642 Task 22).

The arithmetic is the ``vllm_decode_v1`` profile of ``docs/contracts/gdn.md``
as a CUDA/Triton kernel executes it:

```text
x        = f32(a) + f32(dt_bias)
softplus = x <= 20 ? log(1 + exp(x)) : x
g        = -exp(f32(A_log)) * softplus
beta     = sigmoid(f32(b))                 # not rounded back to the input dtype
q_hat    = q / sqrt(sum(q * q) + 1e-6)     # division by sqrt, not rsqrt multiply
```

``exp``/``log``/``sigmoid``/``sqrt`` are Triton's ``tl.exp``/``tl.log``/
``tl.sigmoid``/``tl.sqrt`` under the default (non fast-math) build, and ``sum``
is ``tl.sum`` over one ``K``-wide register tile. The same ``@triton.jit``
helpers are inlined into the recurrent kernel, so the standalone gate kernel and
the recurrence see the same expressions. Bit equality between the two is
checked by the tests; it is a property of one compiled Triton/driver stack,
not a cross-device claim.

Parameter handling: the Qwen3.6 checkpoint stores ``A_log`` and ``dt_bias`` in
BF16 while the GDN contract computes in FP32. Widening BF16 to FP32 is exact,
so the kernel accepts FP32 or BF16 parameters and upcasts at load. What must
match between training and rollout is the *stored* parameter value: an FP32
master ``A_log`` that is rounded to BF16 on transfer gives different gates.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

SOFTPLUS_THRESHOLD = 20.0
L2NORM_EPS = 1e-6
_PARAM_DTYPES = (torch.float32, torch.bfloat16)
_LOGIT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@triton.jit
def gdn_gate_values(a_val, b_val, A_log_val, dt_bias_val, SOFTPLUS_THRESHOLD: tl.constexpr):
    """FP32 ``(g, beta)`` from FP32 operands; shared by every GDN kernel here."""
    x = a_val + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g = -tl.exp(A_log_val) * softplus_x
    beta = tl.sigmoid(b_val)
    return g, beta


@triton.jit
def gdn_l2_normalize(x, EPS: tl.constexpr):
    """``x / sqrt(sum(x*x) + eps)`` over one register vector, in FP32."""
    return x / tl.sqrt(tl.sum(x * x) + EPS)


# ``train_fp32_v1``: the expressions of the QW4-18 training forward.


@triton.jit
def gdn_gate_values_log1p(a_val, b_val, A_log_val, dt_bias_val, SOFTPLUS_THRESHOLD: tl.constexpr):
    """``gdn_gate_values`` with ``log1p``, which keeps the softplus of small ``exp(x)``."""
    x = a_val + dt_bias_val
    ex = tl.exp(tl.where(x <= SOFTPLUS_THRESHOLD, x, 0.0))
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, libdevice.log1p(ex), x)
    g = -tl.exp(A_log_val) * softplus_x
    beta = tl.sigmoid(b_val)
    return g, beta


@triton.jit
def sum_groups32(x):
    """Sum a vector in groups of 32, then the group sums; the length is a multiple of 32."""
    return tl.sum(tl.sum(tl.reshape(x, (x.shape[0] // 32, 32)), 1), 0)


@triton.jit
def sum_rows_groups32(x):
    """``sum_groups32`` over the last axis of a matrix."""
    return tl.sum(tl.sum(tl.reshape(x, (x.shape[0], x.shape[1] // 32, 32)), 2), 1)


@triton.jit
def gdn_l2_normalize_groups32(x, EPS: tl.constexpr):
    """``gdn_l2_normalize`` with the grouped sum."""
    return x / tl.sqrt(sum_groups32(x * x) + EPS)


@triton.jit
def _gdn_gates_kernel(
    a,
    b,
    A_log,
    dt_bias,
    g,
    beta,
    stride_a_tok,
    stride_a_head,
    stride_b_tok,
    stride_b_head,
    HV: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
):
    """One token row per program; every head is independent."""
    i_t = tl.program_id(0).to(tl.int64)
    o_h = tl.arange(0, BLOCK_HV)
    mask = o_h < HV
    a_val = tl.load(a + i_t * stride_a_tok + o_h * stride_a_head, mask=mask, other=0).to(tl.float32)
    b_val = tl.load(b + i_t * stride_b_tok + o_h * stride_b_head, mask=mask, other=0).to(tl.float32)
    A_log_val = tl.load(A_log + o_h, mask=mask, other=0).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + o_h, mask=mask, other=0).to(tl.float32)
    g_val, beta_val = gdn_gate_values(a_val, b_val, A_log_val, dt_bias_val, SOFTPLUS_THRESHOLD)
    tl.store(g + i_t * HV + o_h, g_val, mask=mask)
    tl.store(beta + i_t * HV + o_h, beta_val, mask=mask)


@triton.jit
def _gdn_l2norm_kernel(
    x,
    y,
    stride_x_row,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    i_r = tl.program_id(0).to(tl.int64)
    o_d = tl.arange(0, BLOCK_D)
    mask = o_d < D
    val = tl.load(x + i_r * stride_x_row + o_d, mask=mask, other=0).to(tl.float32)
    tl.store(y + i_r * D + o_d, gdn_l2_normalize(val, EPS), mask=mask)


def check_gate_inputs(a, b, A_log, dt_bias):
    """Validate gate operands; shared with the recurrent entry point."""
    if a.ndim != 2 or b.shape != a.shape:
        raise ValueError("a and b must both be [T, HV]")
    if a.dtype not in _LOGIT_DTYPES or b.dtype != a.dtype:
        raise ValueError("a and b must share an FP32/BF16/FP16 dtype")
    hv = a.shape[1]
    for name, param in (("A_log", A_log), ("dt_bias", dt_bias)):
        if param.shape != (hv,) or param.dtype not in _PARAM_DTYPES:
            raise ValueError(f"{name} must be FP32 or BF16 [HV]")
        if not param.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    for name, tensor in (("a", a), ("b", b), ("A_log", A_log), ("dt_bias", dt_bias)):
        if tensor.device.type != "cuda" or tensor.device != a.device:
            raise ValueError(f"{name} must be a CUDA tensor on the a/b device")


def gdn_gates(
    a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``(g, beta)``, each ``[T, HV]``. Inputs are not modified.

    Forward only: the gates of the canonical recurrence are recomputed inside
    the recurrent kernel; this entry exposes the same values for inspection,
    reference comparison and engines that consume precomputed gates.
    """
    check_gate_inputs(a, b, A_log, dt_bias)
    tokens, hv = a.shape
    g = torch.empty((tokens, hv), device=a.device, dtype=torch.float32)
    beta = torch.empty_like(g)
    if tokens and hv:
        _gdn_gates_kernel[(tokens,)](
            a,
            b,
            A_log,
            dt_bias,
            g,
            beta,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            HV=hv,
            BLOCK_HV=triton.next_power_of_2(hv),
            SOFTPLUS_THRESHOLD=SOFTPLUS_THRESHOLD,
        )
    return g, beta


def gdn_qk_l2norm(x: torch.Tensor) -> torch.Tensor:
    """FP32 L2 normalization of the last axis of ``[..., D]`` (the in-kernel Q/K norm)."""
    if x.device.type != "cuda" or x.dtype not in _LOGIT_DTYPES or x.ndim < 1:
        raise ValueError("x must be a CUDA FP32/BF16/FP16 tensor")
    width = x.shape[-1]
    rows = x.reshape(-1, width) if width else x.reshape(0, 0)
    if rows.numel() and rows.stride(-1) != 1:
        rows = rows.contiguous()
    out = torch.empty(rows.shape, device=x.device, dtype=torch.float32)
    if rows.numel():
        _gdn_l2norm_kernel[(rows.shape[0],)](
            rows,
            out,
            rows.stride(0),
            D=width,
            BLOCK_D=triton.next_power_of_2(width),
            EPS=L2NORM_EPS,
            # Same warp count as the recurrent kernel: the tl.sum lane layout,
            # and therefore its reduction tree, follows num_warps.
            num_warps=1,
        )
    return out.reshape(x.shape)
