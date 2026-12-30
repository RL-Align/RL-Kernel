# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton port of the Gated DeltaNet gates and Q/K L2 norm (RFC #954 row 19).

Same contract as ``rl_engine.backends.cuda.linear_attn.gates_l2norm`` (FP32 everywhere,
``softplus20`` with ``log1p(exp(x))``, ``beta = 1 / (1 + exp(-b))``, L2 with ``+ 1e-6`` inside
the square root and a division). The L2 norm folds in the declared order with explicit
round-to-nearest operations, so ``q`` / ``k`` follow the specification bit for bit; ``tl.exp`` /
``libdevice.log1p`` may differ from CUDA in the last bit, so ``g`` / ``beta`` are held to the FP32
golden and to their own row invariance. ``head_dim`` must be a power of two here.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - Triton is optional
    _TRITON_AVAILABLE = False

from rl_engine.backends.cuda.linear_attn.gates_l2norm import validate_gates_l2norm_arguments

GATES_L2NORM_BACKEND_ID = "rlkernel.gdn_gates_l2norm.triton.v1"

if _TRITON_AVAILABLE:

    @triton.jit
    def _l2norm_kernel(
        QKV,
        Q_OUT,
        K_OUT,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROW_STRIDE,
        SCALE,
        NORMALIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        t = row // (2 * HEADS)
        r = row % (2 * HEADS)
        is_k = r >= HEADS
        h = tl.where(is_k, r - HEADS, r)
        offs = tl.arange(0, HEAD_DIM)
        base = t * ROW_STRIDE + tl.where(is_k, HEADS * HEAD_DIM, 0) + h * HEAD_DIM
        x = tl.load(QKV + base + offs).to(tl.float32)
        if NORMALIZE:
            # lane j left-folds x[j]^2, x[j + 32]^2, ...; the xor butterfly 16, 8, 4, 2, 1 then
            # adds the halves of the 32 partial sums (every 2-element sum is one addition)
            lanes = tl.arange(0, 32)
            part = tl.load(QKV + base + lanes).to(tl.float32)
            acc = libdevice.mul_rn(part, part)
            for j in tl.static_range(1, HEAD_DIM // 32):
                part = tl.load(QKV + base + 32 * j + lanes).to(tl.float32)
                acc = libdevice.add_rn(acc, libdevice.mul_rn(part, part))
            s16 = tl.sum(tl.reshape(acc, [2, 16]), axis=0)
            s8 = tl.sum(tl.reshape(s16, [2, 8]), axis=0)
            s4 = tl.sum(tl.reshape(s8, [2, 4]), axis=0)
            s2 = tl.sum(tl.reshape(s4, [2, 2]), axis=0)
            total = tl.sum(s2, axis=0)
            x = tl.math.div_rn(x, tl.sqrt_rn(libdevice.add_rn(total, 1e-6)))
        out = (t * HEADS + h) * HEAD_DIM + offs
        if is_k:
            tl.store(K_OUT + out, x)
        else:
            tl.store(Q_OUT + out, x * SCALE)

    @triton.jit
    def _gates_kernel(A, B, A_LOG, DT_BIAS, G, BETA, N, HV: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        h = offs % HV
        x = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
            DT_BIAS + h, mask=mask, other=0.0
        ).to(tl.float32)
        # not tl.minimum: it would turn a NaN into 20 and hide it
        softplus = tl.where(x > 20.0, x, libdevice.log1p(tl.exp(tl.where(x > 20.0, 0.0, x))))
        neg_decay = -tl.exp(tl.load(A_LOG + h, mask=mask, other=0.0).to(tl.float32))
        tl.store(G + offs, neg_decay * softplus, mask=mask)
        bv = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(BETA + offs, tl.math.div_rn(1.0, 1.0 + tl.exp(-bv)), mask=mask)


def gdn_gates_l2norm_triton(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_k_heads: int,
    head_dim: int,
    scale: float,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FP32 ``(q [T, H, K], k [T, H, K], g [T, HV], beta [T, HV])``."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not mixed_qkv.is_cuda:
        raise ValueError("mixed_qkv must be a CUDA tensor")
    validate_gates_l2norm_arguments(mixed_qkv, a, b, A_log, dt_bias, num_k_heads, head_dim)
    if head_dim & (head_dim - 1):
        raise ValueError("the Triton port needs a power-of-two head_dim")
    tokens = mixed_qkv.shape[0]
    hv = a.shape[1]
    f32 = {"dtype": torch.float32, "device": mixed_qkv.device}
    q = torch.empty(tokens, num_k_heads, head_dim, **f32)
    k = torch.empty(tokens, num_k_heads, head_dim, **f32)
    g = torch.empty(tokens, hv, **f32)
    beta = torch.empty(tokens, hv, **f32)
    with torch.get_device_module(mixed_qkv.device).device(mixed_qkv.device):  # not the caller's GPU
        if tokens:
            _l2norm_kernel[(tokens * 2 * num_k_heads,)](
                mixed_qkv,
                q,
                k,
                num_k_heads,
                head_dim,
                mixed_qkv.shape[1],
                float(scale),
                use_qk_l2norm,
            )
            # the kernel reads A_log / dt_bias as plain [HV] vectors
            _gates_kernel[(triton.cdiv(tokens * hv, 256),)](
                a, b, A_log.contiguous(), dt_bias.contiguous(), g, beta, tokens * hv, hv, BLOCK=256
            )
    return q, k, g, beta
