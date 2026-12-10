# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row-invariant FP32 router projections (#872 task 25, D13).

``fixed_shape_cublaslt_router_logits`` is the strict MoE router (``strict_router_logits``); the
Triton kernel below stays as a measured alternative.

The strict MoE router needs each token's FP32 logits to be the same bits whatever batch it
is in: rollout and training batch the same tokens differently. ``torch.mm`` in FP32 is not:
cuBLAS / cuBLASLt pick a kernel per problem size (``gemmSN`` for a few rows, SIMT SGEMM tiles
of growing size for more), and each kernel sums K in its own order. On H100 this broke the
strict layer's row-invariance test; on B200 every router shape differs for every batch size.

This kernel fixes the order instead: one program per ``64 x 64`` output tile, K walked in
32-wide chunks in ascending order, each chunk an FP32 ``tl.dot`` (IEEE precision) added to the
running sum with Kahan compensation. The tile, the chunking and the order do not depend on the
number of rows, so every row gets the same bits in any batch. The compensation keeps the error
at about one rounding (B200: RMS relative error 5.5e-8 against FP64, against 1e-7 for cuBLASLt
and 1.4e-5 for the same tiling without compensation).

Its bits may depend on the Triton version (``tl.dot``'s inner order is the compiler's): on B200,
Triton 3.7.1 and 3.8.0 give different logits, each row-invariant (on H100, 3.6.0 and 3.8.0 gave
equal ones).

The strict router, ``fixed_shape_cublaslt_router_logits``, keeps cuBLASLt but always calls it on
the same problem size: rows are copied into zero-padded chunks of ``chunk`` rows, so every call
runs the same kernel and a row's arithmetic no longer depends on the batch. Its bits follow the
cuBLAS build instead of the Triton build (B200: equal across torch 2.13 and 2.14, both CUDA 13),
its error is that kernel's (RMS 4-9e-7). H100 (router run, 5 shapes x 18 batch sizes): row-invariant
in the vLLM env (torch 2.10, CUDA 12.9) and the Miles image (torch 2.14, CUDA 13.0), equal bits in
both, one ``sm80_xmma`` FP32 kernel per router shape; 1.5-5.5x a plain ``mm`` at 8,192 rows.
It rests on two observed, not documented, cuBLAS properties: one kernel per problem size, and
per-row results that do not depend on the row's position in the tile.

Both are forward only; the router's backward stays an FP32 ``torch.mm`` (run-to-run
deterministic, gradients need no row invariance).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs
    _TRITON = False

ROUTER_PROJECTION_TRITON_ID = "rlkernel.router_projection.triton_kahan_fp32.v1"
ROUTER_PROJECTION_CHUNKED_ID = "rlkernel.router_projection.cublaslt_fixed_chunk_fp32.v1"
DEFAULT_CHUNK_ROWS = 1024
_BLOCK_M, _BLOCK_N, _BLOCK_K = 64, 64, 32

if _TRITON:

    @triton.jit(do_not_specialize=["M"])
    def _router_logits_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        carry = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for chunk in range(0, tl.cdiv(K, BLOCK_K)):
            ks = chunk * BLOCK_K + offs_k
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + ks[None, :] * stride_xk,
                mask=(offs_m[:, None] < M) & (ks[None, :] < K),
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_ptr + ks[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=(ks[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            ).to(tl.float32)
            part = tl.dot(x, w, input_precision="ieee")
            # Kahan: fixed order, about one rounding of error over the whole K
            y = part - carry
            t = total + y
            carry = (t - total) - y
            total = t
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            total,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


def router_projection_unsupported_reason(device: torch.device | None = None) -> str | None:
    if not _TRITON:
        return "Triton is not installed"
    device = device or torch.device("cuda")
    if device.type != "cuda" or not torch.cuda.is_available():
        return "the row-invariant router projection needs a CUDA device"
    return None


def row_invariant_router_logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP32 ``hidden @ weight.T`` (``[T, H] x [E, H] -> [T, E]``); a row's bits do not
    depend on the batch."""

    reason = router_projection_unsupported_reason(hidden.device)
    if reason is not None:
        raise RuntimeError(reason)
    if hidden.dim() != 2 or weight.dim() != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError(
            f"router projection needs [T, H] x [E, H], got {tuple(hidden.shape)} "
            f"and {tuple(weight.shape)}"
        )
    tokens, size = hidden.shape
    experts = weight.shape[0]
    out = torch.empty(tokens, experts, device=hidden.device, dtype=torch.float32)
    if tokens == 0:
        return out
    grid = (triton.cdiv(tokens, _BLOCK_M), triton.cdiv(experts, _BLOCK_N))
    _router_logits_kernel[grid](
        hidden,
        weight,
        out,
        tokens,
        experts,
        size,
        hidden.stride(0),
        hidden.stride(1),
        weight.stride(0),
        weight.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
    )
    return out


def fixed_shape_cublaslt_router_logits(
    hidden: torch.Tensor, weight: torch.Tensor, chunk: int = DEFAULT_CHUNK_ROWS
) -> torch.Tensor:
    """FP32 ``hidden @ weight.T`` with every cuBLASLt call on ``[chunk, H] x [H, E]``.

    Needs the D13 process env (``CUBLAS_WORKSPACE_CONFIG=:16:8``, ``CUBLASLT_WORKSPACE_SIZE=1``)
    and TF32 off, like the strict router today.
    """

    if hidden.dim() != 2 or weight.dim() != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError(
            f"router projection needs [T, H] x [E, H], got {tuple(hidden.shape)} "
            f"and {tuple(weight.shape)}"
        )
    if torch.backends.cuda.preferred_blas_library() != torch._C._BlasBackend.Cublaslt:
        torch.backends.cuda.preferred_blas_library("cublaslt")
    if chunk != DEFAULT_CHUNK_ROWS and torch.cuda.is_current_stream_capturing():
        # A captured graph replays the shapes it recorded; the strict router's evidence is for
        # DEFAULT_CHUNK_ROWS only, so refuse to record any other chunk shape.
        raise RuntimeError(
            f"fixed-chunk router: capture with chunk={chunk}, "
            f"validated only for {DEFAULT_CHUNK_ROWS}"
        )
    tokens, size = hidden.shape
    chunks = -(-tokens // chunk)
    padded = hidden.new_zeros((max(chunks, 1) * chunk, size), dtype=torch.float32)
    padded[:tokens] = hidden
    weight_t = weight.float().t()
    out = torch.empty(padded.shape[0], weight.shape[0], device=hidden.device, dtype=torch.float32)
    for i in range(max(chunks, 1)):
        rows = slice(i * chunk, (i + 1) * chunk)
        torch.mm(padded[rows], weight_t, out=out[rows])
    return out[:tokens]
