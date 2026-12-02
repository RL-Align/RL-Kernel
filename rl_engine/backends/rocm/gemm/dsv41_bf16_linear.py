# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 BF16 dense linear on Triton (the ROCm counterpart of the CUDA release's D12).

The CUDA release runs every MXFP8 dense weight as an exact BF16 weight on DeepGEMM
``bf16_gemm_nt`` / ``bf16_gemm_nn`` (``rl_engine/kernels/ops/cuda/matmul/bf16_linear.py``
on ``main``), with the activation rounded to MXFP8 first. DeepGEMM does not exist on
ROCm; this module provides the same surface on one Triton GEMM:

* :func:`gemm` - ``C = A @ B^T`` (or ``A @ B`` through strides), FP32 accumulate, FP32 or
  BF16 out. Numeric profile ``dsv41-triton-bf16-gemm-v1``: the tile (BM, BN, BK, warps,
  stages) is pinned per architecture and never chosen from M; there is no split-K and no
  atomics, and every output element is reduced over the whole K inside one program in
  ascending BK order. A row's bytes therefore depend only on that row
  (``gemm(x)[t] == gemm(x[t:t+1])``): batch-invariant. Not byte-equal to DeepGEMM.
* :func:`mxfp8_fake_quant` - byte-equal to the golden
  ``rl_engine.reference.gemm.dsv41_mxfp8.mxfp8_fake_quant`` (exact ops).
* :class:`Bf16Linear` - ``forward`` / ``backward_dx``, the API of the CUDA class, so the
  DSv4.1 model code takes either.

The kernels are plain Triton (no ``tl.float8e4b8`` MFMA, no vendor intrinsics), so they
compile on CUDA too; the CUDA build is how the kernels are checked off a ROCm host.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch import Tensor

PROFILE = "dsv41-triton-bf16-gemm-v1"
MX_BLOCK = 32

# Pinned per architecture (see the module docstring). Changing a value changes bytes:
# treat it as a new numeric profile, never as a tuning knob.
_TILES: dict[str, dict[str, int]] = {
    "default": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
    "gfx942": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
    "gfx950": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
}


@functools.lru_cache(maxsize=None)
def _arch(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    gcn = getattr(props, "gcnArchName", "")
    return gcn.split(":")[0] if gcn else f"sm{props.major}{props.minor}"


def tiles(device: torch.device) -> dict[str, int]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    return dict(_TILES.get(_arch(index), _TILES["default"]))


@triton.jit(do_not_specialize=["M"])
def _gemm_kernel(
    A,
    B,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    OUT_FP32: tl.constexpr,
):
    """``C[m, n] = sum_k A[m, k] * B[n * stride_bn + k * stride_bk]``; A rows contiguous."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(
            A + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk,
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    out = acc if OUT_FP32 else acc.to(tl.bfloat16)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], out, mask=m_mask[:, None] & n_mask[None, :])


def _check_operands(a: Tensor, b: Tensor) -> None:
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError(f"the DSv4.1 GEMM takes BF16 operands, got {a.dtype} / {b.dtype}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("the DSv4.1 GEMM takes 2-D operands")
    if a.device != b.device or a.device.type != "cuda":
        raise ValueError("the DSv4.1 GEMM needs both operands on one GPU")


def gemm(
    a: Tensor, b: Tensor, *, transpose_b: bool = True, out_dtype: torch.dtype = torch.float32
) -> Tensor:
    """``a @ b.T`` (``transpose_b``, ``b`` ``[N, K]``) or ``a @ b`` (``b`` ``[K, N]``).

    BF16 operands, FP32 accumulation, ``out_dtype`` FP32 or BF16 (one rounding).
    """
    _check_operands(a, b)
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out_dtype must be FP32 or BF16, got {out_dtype}")
    a = a.contiguous()
    b = b.contiguous()
    m, k = a.shape
    if transpose_b:
        n, kb = b.shape
        stride_bn, stride_bk = kb, 1
    else:
        kb, n = b.shape
        stride_bn, stride_bk = 1, n
    if kb != k:
        raise ValueError(f"K mismatch: a has {k}, b has {kb}")
    out = torch.empty(m, n, dtype=out_dtype, device=a.device)
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    cfg = tiles(a.device)
    grid = (triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]))
    with torch.cuda.device(a.device):
        _gemm_kernel[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            k,
            stride_bn,
            stride_bk,
            BM=cfg["BM"],
            BN=cfg["BN"],
            BK=cfg["BK"],
            OUT_FP32=out_dtype == torch.float32,
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
    return out


# --------------------------------------------------------------------------- MXFP8 rounding
@triton.jit(do_not_specialize=["rows"])
def _fake_quant_kernel(X, Y, rows, K: tl.constexpr, NB: tl.constexpr):
    """Per 32-value block: ``BF16(e4m3(clamp(x / s)) * s)``, ``s`` the ceil power of two."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1) * NB + tl.arange(0, NB)
    j = tl.arange(0, 32)
    cols = blk[:, None] * 32 + j[None, :]
    mask = (blk < K // 32)[:, None]
    x = tl.load(X + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    s = amax * (1.0 / 448.0)
    e = ((s.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23) & 0xFF
    scale = (e << 23).to(tl.float32, bitcast=True)
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(x * inv[:, None], -448.0), 448.0)
    q = q.to(tl.float8e4nv).to(tl.float32)
    y = (q * scale[:, None]).to(tl.bfloat16)
    tl.store(Y + row * K + cols, y, mask=mask)


def mxfp8_fake_quant(x: Tensor) -> Tensor:
    """BF16 ``x`` ``[..., K]`` rounded to MXFP8 per 32 values and back (DeepSeek ``act_quant``),
    byte-equal to :func:`rl_engine.reference.gemm.dsv41_mxfp8.mxfp8_fake_quant`."""
    if x.dtype != torch.bfloat16:
        raise TypeError(f"mxfp8_fake_quant takes BF16, got {x.dtype}")
    if x.shape[-1] % MX_BLOCK:
        raise ValueError(f"last dim {x.shape[-1]} is not a multiple of {MX_BLOCK}")
    shape = x.shape
    flat = x.contiguous().reshape(-1, shape[-1])
    out = torch.empty_like(flat)
    rows, k = flat.shape
    if rows and k:
        nb = 16
        with torch.cuda.device(x.device):
            _fake_quant_kernel[(rows, triton.cdiv(k // MX_BLOCK, nb))](
                flat, out, rows, k, NB=nb, num_warps=4, enable_fp_fusion=False
            )
    return out.reshape(shape)


def mxfp8_dequant(q: Tensor, scale: Tensor) -> Tensor:
    """Exact BF16 ``W`` from checkpoint E4M3 ``[N, K]`` + E8M0 ``[ceil(N/32), ceil(K/32)]``;
    rejects the E8M0 NaN code (fail-closed)."""
    from rl_engine.reference.gemm.dsv41_mxfp8 import mxfp8_dequant as _dequant

    if bool((scale.view(torch.uint8) == 255).any()):
        raise ValueError("E8M0 NaN scale in an MXFP8 weight")
    return _dequant(q, scale)


class Bf16Linear:
    """Bias-free ``y = x @ W.T`` with ``W`` BF16 ``[N, K]``; ``backward_dx`` is ``dy @ W``.

    ``act_quant=True`` rounds ``x`` to MXFP8 first (:func:`mxfp8_fake_quant`), as the
    release does for every input of an MXFP8 weight; its gradient passes straight through.
    """

    profile = PROFILE

    def __init__(self, weight: Tensor, act_quant: bool = False) -> None:
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise TypeError(f"weight must be BF16 [N, K], got {weight.dtype} {tuple(weight.shape)}")
        if weight.device.type != "cuda":
            raise ValueError("Bf16Linear weights must live on a GPU")
        self.act_quant = bool(act_quant)
        self.weight = weight.contiguous()

    @classmethod
    def from_mxfp8(cls, q: Tensor, scale: Tensor, act_quant: bool = True) -> "Bf16Linear":
        """Checkpoint E4M3 ``[N, K]`` + E8M0 ``[N/32, K/32]`` tensors, dequantized exactly."""
        return cls(mxfp8_dequant(q, scale), act_quant)

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    def _rows(self, x: Tensor, width: int, name: str) -> Tensor:
        if x.ndim != 2 or x.shape[1] != width:
            raise ValueError(f"{name} must be [M, {width}], got {tuple(x.shape)}")
        if x.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be BF16, got {x.dtype}")
        return x.contiguous()

    def forward(self, x: Tensor, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
        """``x`` BF16 ``[M, K]`` -> ``y`` ``[M, N]`` in ``out_dtype`` (FP32 accumulate)."""
        x = self._rows(x, self.in_features, "x")
        if self.act_quant:
            x = mxfp8_fake_quant(x)
        return gemm(x, self.weight, transpose_b=True, out_dtype=out_dtype)

    __call__ = forward

    def backward_dx(self, dy: Tensor) -> Tensor:
        """``dy`` BF16 ``[M, N]`` -> ``dX`` BF16 ``[M, K]`` (``dy @ W``)."""
        dy = self._rows(dy, self.out_features, "dy")
        return gemm(dy, self.weight, transpose_b=False, out_dtype=torch.bfloat16)
