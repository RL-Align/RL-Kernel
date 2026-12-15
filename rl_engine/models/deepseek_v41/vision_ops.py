# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic CUDA/Triton ops for the frozen DSv4.1-1214 vision tower (#1125 Task 24).

Promoted from ROCm M5 (``#912`` ``dsv41_vision_ops.py``, profile ``dsv41-triton-vision-v1``)
onto NVIDIA CUDA SM90 (profile ``dsv41-cuda-vision-v1``) with high-throughput SM90 Tensor Core
batch-invariant GEMM backends and fused Triton glue kernels:

* :func:`linear` — ``bf16(bf16(x @ W.T + b) + residual)`` with FP32 accumulation, fixed
  K-reduction order, zero split-K, and zero batch-size-dependent dispatch:
  - ``"deepgemm"`` (default on SM90 when ``deep_gemm`` is installed and ``K % 64 == 0`` and
    ``N % 64 == 0``): ``deep_gemm.bf16_gemm_nt`` into FP32 + fused Triton bias/residual
    epilogue (same verified SM90 BI GEMM used by ``#867`` ``Bf16Linear``).
  - ``"cublaslt_nosplitk"`` (when ``CUBLAS_WORKSPACE_CONFIG=:16:8`` and
    ``CUBLASLT_WORKSPACE_SIZE=1`` on SM90): cuBLASLt no-split-K BF16 Tensor Core GEMM.
  - ``"triton"`` (universal fallback on all CUDA GPUs): fixed-tile Triton BF16 Tensor Core
    GEMM (``BM=64, BN=64, BK=32``, FP32 accumulator, zero split-K) with fused bias + residual
    epilogue in a single kernel launch.
* :func:`rmsnorm` — ``bf16(w * (x * (1 / sqrt(mean(x^2) + eps))))``, FP32 weight, ``eps=1e-6``,
  correctly rounded sqrt/divide, ``enable_fp_fusion=False``.
* :func:`vision_cos_sin`, :func:`rope_split_qkv` — official 2D RoPE on Q/K with strided V view.
* :func:`varlen_attention` — per-image bidirectional Flash-style Triton attention over packed
  varlen images (``cu_seqlens``), fixed ``BM=64, BN=64``, ascending K-tile loop, FP32 online
  softmax and accumulator, BF16 PV dot. Output for any image is 100% independent of pack size
  and pack ordering (``A0 / C0 / C1 / C2 == 0`` differing cells).
* :func:`silu_mul`, :func:`gelu` — official two-rounding SwiGLU and exact-erf GELU.
* :func:`aligner_downsample` — fused Triton 3x3 stride-3 spatial downsample + zero-pad,
  bit-for-bit identical to ``F.pad + F.unfold`` with zero temporary allocations.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice
from torch import Tensor

PROFILE = "dsv41-cuda-vision-v1"

ATTN_BM = 64
ATTN_BN = 64
ATTN_WARPS = 4

_DEEPGEMM_MOD: object | None = None
_DEEPGEMM_CHECKED = False


def _get_deepgemm():
    global _DEEPGEMM_CHECKED, _DEEPGEMM_MOD
    if not _DEEPGEMM_CHECKED:
        _DEEPGEMM_CHECKED = True
        try:
            import deep_gemm

            _DEEPGEMM_MOD = deep_gemm
        except ImportError:
            _DEEPGEMM_MOD = None
    return _DEEPGEMM_MOD


def _is_sm90(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9


def resolve_gemm_backend(requested: str = "auto", device: torch.device | None = None) -> str:
    """Resolve ``"auto" | "deepgemm" | "triton" | "cublaslt_nosplitk"`` fail-closed."""
    req = requested.strip().lower()
    if req not in ("auto", "deepgemm", "triton", "cublaslt_nosplitk"):
        raise ValueError(
            f"unsupported vision gemm_backend {requested!r}; "
            "expected 'auto', 'deepgemm', 'triton', or 'cublaslt_nosplitk'"
        )
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if req == "auto":
        if _is_sm90(dev) and _get_deepgemm() is not None:
            return "deepgemm"
        return "triton"
    if req == "deepgemm":
        if not _is_sm90(dev) or _get_deepgemm() is None:
            raise RuntimeError("gemm_backend='deepgemm' requires SM90 GPU and installed deep_gemm")
        return "deepgemm"
    if req == "cublaslt_nosplitk":
        if (
            not _is_sm90(dev)
            or os.getenv("CUBLAS_WORKSPACE_CONFIG", "").strip() != ":16:8"
            or os.getenv("CUBLASLT_WORKSPACE_SIZE", "").strip() != "1"
        ):
            raise RuntimeError(
                "gemm_backend='cublaslt_nosplitk' requires SM90 with "
                "CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1"
            )
        return "cublaslt_nosplitk"
    return "triton"


def _check_gpu_bf16(name: str, t: Tensor) -> None:
    if t.dtype != torch.bfloat16 or t.device.type != "cuda":
        raise TypeError(f"{name} must be a BF16 GPU tensor, got {t.dtype} on {t.device}")


# --------------------------------------------------------------------------- RMSNorm
@triton.jit(do_not_specialize=["rows"])
def _rmsnorm_kernel(X, W, Y, rows, eps, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BD)
    m = c < D
    x = tl.load(X + row * D + c, mask=m, other=0.0).to(tl.float32)
    mean = tl.div_rn(tl.sum(x * x, axis=0), D * 1.0)
    r = tl.div_rn(1.0, tl.sqrt_rn(mean + eps))
    w = tl.load(W + c, mask=m, other=0.0)
    tl.store(Y + row * D + c, (w * (x * r)).to(tl.bfloat16), mask=m)


def rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """``x`` BF16 ``[R, D]``, ``weight`` FP32 ``[D]`` -> BF16 ``[R, D]``."""
    _check_gpu_bf16("x", x)
    if x.ndim != 2 or weight.dtype != torch.float32 or weight.shape != (x.shape[1],):
        raise ValueError("rmsnorm takes x [R, D] BF16 and an FP32 weight [D]")
    x = x.contiguous()
    rows, d = x.shape
    out = torch.empty_like(x)
    if rows:
        with torch.cuda.device(x.device):
            _rmsnorm_kernel[(rows,)](
                x,
                weight.contiguous(),
                out,
                rows,
                float(eps),
                D=d,
                BD=triton.next_power_of_2(d),
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out


# --------------------------------------------------------------------------- 2D RoPE
@lru_cache(16)
def _cos_sin_cpu(n_h: int, n_w: int, dim: int, theta: float) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float, device) -> tuple[Tensor, Tensor]:
    """FP32 ``cos, sin`` ``[n_h * n_w, 1, 2 * (dim // 2)]`` of the official 2D RoPE."""
    cos, sin = _cos_sin_cpu(int(n_h), int(n_w), int(dim), float(theta))
    return cos.to(device), sin.to(device)


@triton.jit
def _rot_store(QKV, COS_V, SIN_V, OUT, t, which, hh, j, hm, H: tl.constexpr, D: tl.constexpr):
    half: tl.constexpr = D // 2
    base = t * (3 * H * D) + which * (H * D) + hh * D + j
    x1 = tl.load(QKV + base, mask=hm, other=0.0).to(tl.float32)
    x2 = tl.load(QKV + base + half, mask=hm, other=0.0).to(tl.float32)
    o = t * (H * D) + hh * D + j
    tl.store(OUT + o, (x1 * COS_V - x2 * SIN_V).to(tl.bfloat16), mask=hm)
    tl.store(OUT + o + half, (x2 * COS_V + x1 * SIN_V).to(tl.bfloat16), mask=hm)


@triton.jit(do_not_specialize=["n"])
def _rope_kernel(QKV, COS, SIN, QO, KO, n, H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    half: tl.constexpr = D // 2
    hh = tl.arange(0, BH)[:, None]
    j = tl.arange(0, half)[None, :]
    hm = (hh < H) & (j < half)
    cos = tl.load(COS + t * half + j)
    sin = tl.load(SIN + t * half + j)
    _rot_store(QKV, cos, sin, QO, t, 0, hh, j, hm, H, D)
    _rot_store(QKV, cos, sin, KO, t, 1, hh, j, hm, H, D)


def rope_split_qkv(
    qkv: Tensor, cos: Tensor, sin: Tensor, n_heads: int
) -> tuple[Tensor, Tensor, Tensor]:
    """``qkv`` BF16 ``[n, 3 * H * D]`` -> rotated ``q, k`` BF16 ``[n, H, D]`` + strided ``v``."""
    _check_gpu_bf16("qkv", qkv)
    n = qkv.shape[0]
    if qkv.ndim != 2 or qkv.shape[1] % (3 * n_heads):
        raise ValueError("qkv must be [n, 3 * H * D]")
    d = qkv.shape[1] // (3 * n_heads)
    half = d // 2
    if d % 2 or half & (half - 1):
        raise ValueError(f"head_dim/2 must be a power of two, got head_dim {d}")
    if cos.shape != (n, 1, half) or sin.shape != cos.shape or cos.dtype != torch.float32:
        raise ValueError(f"cos/sin must be FP32 [{n}, 1, {half}]")
    qkv = qkv.contiguous()
    q = torch.empty(n, n_heads, d, dtype=torch.bfloat16, device=qkv.device)
    k = torch.empty_like(q)
    if n:
        with torch.cuda.device(qkv.device):
            _rope_kernel[(n,)](
                qkv,
                cos.contiguous(),
                sin.contiguous(),
                q,
                k,
                n,
                H=n_heads,
                D=d,
                BH=triton.next_power_of_2(n_heads),
                num_warps=4,
                enable_fp_fusion=False,
            )
    v = qkv.view(n, 3, n_heads, d)[:, 2]
    return q, k, v


# --------------------------------------------------------------------------- Varlen Attention
@triton.jit(do_not_specialize=["max_seqlen"])
def _attn_kernel(
    Q,
    K,
    V,
    OUT,
    CU,
    stride_q,
    stride_k,
    stride_v,
    max_seqlen,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    img = tl.program_id(2)
    start = tl.load(CU + img).to(tl.int64)
    n = tl.load(CU + img + 1).to(tl.int64) - start
    if pid_m * BM < n:
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        q = tl.load(
            Q + (start + offs_m)[:, None] * stride_q + h * D + offs_d[None, :],
            mask=(offs_m < n)[:, None],
            other=0.0,
        )
        m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BM,), dtype=tl.float32)
        acc = tl.zeros((BM, D), dtype=tl.float32)
        for k0 in range(0, n, BN):
            offs_n = k0 + tl.arange(0, BN)
            kmask = offs_n < n
            k = tl.load(
                K + (start + offs_n)[None, :] * stride_k + h * D + offs_d[:, None],
                mask=kmask[None, :],
                other=0.0,
            )
            s = tl.dot(q, k) * scale
            s = tl.where(kmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                V + (start + offs_n)[:, None] * stride_v + h * D + offs_d[None, :],
                mask=kmask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
        o = tl.div_rn(acc, l_i[:, None]).to(tl.bfloat16)
        tl.store(
            OUT + (start + offs_m)[:, None] * (H * D) + h * D + offs_d[None, :],
            o,
            mask=(offs_m < n)[:, None],
        )


def varlen_attention(
    q: Tensor, k: Tensor, v: Tensor, cu_seqlens: Tensor, max_seqlen: int
) -> Tensor:
    """Bidirectional attention inside each image of a packed batch (batch-invariant)."""
    for name, t in (("q", q), ("k", k), ("v", v)):
        _check_gpu_bf16(name, t)
        if t.ndim != 3 or t.shape != q.shape or t.stride(1) != q.shape[2] or t.stride(2) != 1:
            raise ValueError(f"{name} must be [n, H, D] with contiguous heads, like q")
    n, heads, d = q.shape
    if cu_seqlens.dtype != torch.int32 or cu_seqlens.device != q.device:
        raise ValueError("cu_seqlens must be int32 on the GPU")
    n_images = cu_seqlens.numel() - 1
    out = torch.empty(n, heads * d, dtype=torch.bfloat16, device=q.device)
    if n == 0 or n_images <= 0:
        return out
    stages = 3 if _is_sm90(q.device) else 2
    with torch.cuda.device(q.device):
        _attn_kernel[(triton.cdiv(max_seqlen, ATTN_BM), heads, n_images)](
            q,
            k,
            v,
            out,
            cu_seqlens,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            max_seqlen,
            1.0 / math.sqrt(d),
            H=heads,
            D=d,
            BM=ATTN_BM,
            BN=ATTN_BN,
            num_warps=ATTN_WARPS,
            num_stages=stages,
            enable_fp_fusion=False,
        )
    return out


# --------------------------------------------------------------------------- Activations
_BF = 1024


@triton.jit(do_not_specialize=["rows"])
def _silu_mul_kernel(Z, H, rows, F: tl.constexpr, BF: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1) * BF + tl.arange(0, BF)
    mask = f < F
    gate = tl.load(Z + t * (2 * F) + f, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(Z + t * (2 * F) + F + f, mask=mask, other=0.0).to(tl.float32)
    act = tl.div_rn(gate, libdevice.exp(-gate) + 1.0).to(tl.bfloat16).to(tl.float32)
    tl.store(H + t * F + f, (act * up).to(tl.bfloat16), mask=mask)


def silu_mul(z: Tensor) -> Tensor:
    """``z`` BF16 ``[R, 2F]`` = ``[gate | up]`` -> ``silu(gate) * up`` BF16 ``[R, F]``."""
    _check_gpu_bf16("z", z)
    if z.ndim != 2 or z.shape[1] % 2:
        raise ValueError("z must be [R, 2F]")
    z = z.contiguous()
    rows, f = z.shape[0], z.shape[1] // 2
    out = torch.empty(rows, f, dtype=torch.bfloat16, device=z.device)
    if rows and f:
        with torch.cuda.device(z.device):
            _silu_mul_kernel[(rows, triton.cdiv(f, _BF))](
                z, out, rows, F=f, BF=_BF, num_warps=4, enable_fp_fusion=False
            )
    return out


@triton.jit
def _gelu_kernel(X, Y, numel, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < numel
    x = tl.load(X + i, mask=mask, other=0.0).to(tl.float32)
    y = x * 0.5 * (1.0 + libdevice.erf(x * 0.7071067811865476))
    tl.store(Y + i, y.to(tl.bfloat16), mask=mask)


def gelu(x: Tensor) -> Tensor:
    """Exact (erf) GELU, BF16 in/out, FP32 math."""
    _check_gpu_bf16("x", x)
    x = x.contiguous()
    out = torch.empty_like(x)
    numel = x.numel()
    if numel:
        with torch.cuda.device(x.device):
            _gelu_kernel[(triton.cdiv(numel, 4096),)](
                x, out, numel, BLOCK=4096, num_warps=8, enable_fp_fusion=False
            )
    return out


# --------------------------------------------------------------------------- Fused Aligner 3x3
@triton.jit
def _aligner_downsample_kernel(
    X,
    Y,
    n_h,
    n_w,
    out_w,
    D: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
):
    """Fused R x R stride-R downsample + bottom/right zero-pad matching F.pad + F.unfold.

    Output row ``r_idx = oh * out_w + ow`` holds ``[C, R, R]`` flattened in C-major order:
    channel ``c`` followed by ``(dr, dc)`` in row-major order, matching ``F.unfold`` on
    ``[1, D, padded_h, padded_w]`` transposed to ``[out_h * out_w, D * R * R]``.
    """
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1)
    oh = row // out_w
    ow = row % out_w
    cs = c_blk * BD + tl.arange(0, BD)
    cm = cs < D
    rr: tl.constexpr = R * R
    out_base = row * (D * rr)
    for dr in tl.static_range(R):
        ih = oh * R + dr
        for dc in tl.static_range(R):
            iw = ow * R + dc
            in_bounds = (ih < n_h) & (iw < n_w) & cm
            val = tl.load(X + (ih * n_w + iw) * D + cs, mask=in_bounds, other=0.0)
            tl.store(Y + out_base + cs * rr + (dr * R + dc), val, mask=cm)


def aligner_downsample(x: Tensor, n_h: int, n_w: int, ratio: int = 3) -> Tensor:
    """Fused Triton 3x3 stride-3 downsample + zero-pad: ``[n_h*n_w, D] -> [out_h*out_w, D*r^2]``.

    100% bit-for-bit identical to ``F.pad + F.unfold`` with zero intermediate copies.
    """
    _check_gpu_bf16("x", x)
    x = x.contiguous()
    d = x.shape[1]
    out_h = -(-n_h // ratio)
    out_w = -(-n_w // ratio)
    out_rows = out_h * out_w
    out = torch.empty((out_rows, d * ratio * ratio), dtype=torch.bfloat16, device=x.device)
    if out_rows and d:
        bd = 256
        with torch.cuda.device(x.device):
            _aligner_downsample_kernel[(out_rows, triton.cdiv(d, bd))](
                x,
                out,
                int(n_h),
                int(n_w),
                int(out_w),
                D=d,
                R=ratio,
                BD=bd,
                num_warps=4,
            )
    return out


# --------------------------------------------------------------------------- Patch Pad Helper
@triton.jit
def _pad_cols_kernel(X, Y, rows, K_IN: tl.constexpr, K_OUT: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BK)
    m_in = c < K_IN
    m_out = c < K_OUT
    v = tl.load(X + r * K_IN + c, mask=m_in, other=0.0)
    tl.store(Y + r * K_OUT + c, v, mask=m_out)


def pad_cols_bf16(x: Tensor, k_out: int) -> Tensor:
    """Zero-pad trailing columns ``[M, K_in] -> [M, k_out]`` in BF16 (exact for GEMM padding)."""
    _check_gpu_bf16("x", x)
    x = x.contiguous()
    rows, k_in = x.shape
    if k_in == k_out:
        return x
    if k_out < k_in:
        raise ValueError(f"k_out {k_out} < k_in {k_in}")
    out = torch.empty((rows, k_out), dtype=torch.bfloat16, device=x.device)
    if rows:
        with torch.cuda.device(x.device):
            _pad_cols_kernel[(rows,)](
                x,
                out,
                rows,
                K_IN=k_in,
                K_OUT=k_out,
                BK=triton.next_power_of_2(k_out),
                num_warps=4,
            )
    return out


# --------------------------------------------------------------------------- BI Linear / GEMM
@triton.jit(do_not_specialize=["M"])
def _triton_bi_linear_kernel(
    A,
    B,
    BIAS,
    RES,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    """Fixed-tile, zero-split-K batch-invariant BF16 GEMM + fused bias/residual epilogue.

    Computes ``C = bf16(bf16(A @ B.T + bias) + res)`` where ``A`` is ``[M, K]`` and ``B`` is
    ``[N, K]``. Every row accumulates K in identical ``BK`` chunks, independent of ``M``.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + offs_k
        k_mask = ks < K
        a = tl.load(
            A + offs_m[:, None].to(tl.int64) * K + ks[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            B + offs_n[:, None].to(tl.int64) * K + ks[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)

    if HAS_BIAS:
        bias = tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    y = acc.to(tl.bfloat16)
    if HAS_RES:
        res = tl.load(
            RES + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        y = (y.to(tl.float32) + res).to(tl.bfloat16)
    tl.store(
        C + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        y,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["rows"])
def _epilogue_kernel(
    ACC,
    B,
    RES,
    Y,
    rows,
    N: tl.constexpr,
    BN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = c < N
    y = tl.load(ACC + t * N + c, mask=mask, other=0.0)
    if HAS_BIAS:
        y = y + tl.load(B + c, mask=mask, other=0.0).to(tl.float32)
    y = y.to(tl.bfloat16)
    if HAS_RES:
        r = tl.load(RES + t * N + c, mask=mask, other=0.0).to(tl.float32)
        y = (y.to(tl.float32) + r).to(tl.bfloat16)
    tl.store(Y + t * N + c, y, mask=mask)


def linear(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    *,
    backend: str = "auto",
) -> Tensor:
    """``bf16(bf16(x @ W.T + b) + residual)`` with batch-invariant FP32 accumulation."""
    _check_gpu_bf16("x", x)
    _check_gpu_bf16("weight", weight)
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError(
            f"linear expects x [M, K] and weight [N, K], "
            f"got {tuple(x.shape)} / {tuple(weight.shape)}"
        )
    m, k = x.shape
    n = weight.shape[0]
    if bias is not None:
        _check_gpu_bf16("bias", bias)
        if bias.shape != (n,):
            raise ValueError(f"bias must be [{n}], got {tuple(bias.shape)}")
    if residual is not None:
        _check_gpu_bf16("residual", residual)
        if residual.shape != (m, n):
            raise ValueError(f"residual must be [{m}, {n}], got {tuple(residual.shape)}")
        residual = residual.contiguous()

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0 or n == 0:
        return out

    x = x.contiguous()
    weight = weight.contiguous()
    be = resolve_gemm_backend(backend, x.device)

    if be == "deepgemm" and k % 64 == 0 and n % 64 == 0:
        dg = _get_deepgemm()
        assert dg is not None
        if bias is None and residual is None:
            dg.bf16_gemm_nt(x, weight, out)
            return out
        acc = torch.empty((m, n), dtype=torch.float32, device=x.device)
        dg.bf16_gemm_nt(x, weight, acc)
        with torch.cuda.device(x.device):
            _epilogue_kernel[(m, triton.cdiv(n, 1024))](
                acc,
                bias.contiguous() if bias is not None else acc,
                residual if residual is not None else acc,
                out,
                m,
                N=n,
                BN=1024,
                HAS_BIAS=bias is not None,
                HAS_RES=residual is not None,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out

    if be == "cublaslt_nosplitk":
        from rl_engine.backends.cuda.gemm.det_gemm import _configure_cublaslt_nosplitk

        _configure_cublaslt_nosplitk(x)
        acc = torch.mm(x, weight.t()).float()
        if bias is not None:
            acc = acc + bias.float()
        y = acc.to(torch.bfloat16)
        if residual is not None:
            y = (y.float() + residual.float()).to(torch.bfloat16)
        return y

    # Universal fixed-tile, zero-split-K Triton BF16 Tensor Core GEMM (+ fused epilogue)
    bm, bn, bk = (128, 128, 32) if _is_sm90(x.device) else (64, 64, 32)
    warps = 8 if _is_sm90(x.device) else 4
    stages = 3 if _is_sm90(x.device) else 2
    with torch.cuda.device(x.device):
        _triton_bi_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x,
            weight,
            bias.contiguous() if bias is not None else x,
            residual if residual is not None else x,
            out,
            m,
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=bk,
            HAS_BIAS=bias is not None,
            HAS_RES=residual is not None,
            num_warps=warps,
            num_stages=stages,
        )
    return out
