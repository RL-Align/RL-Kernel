# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Canonical fixed-order Gated DeltaNet recurrence on CUDA (RFC #642 Task 23).

One Triton program owns one ``(sequence, value head, 32-wide V tile)`` and walks
that sequence's tokens in increasing order. The ``[32, K]`` FP32 state tile
stays in registers between tokens, so a token's arithmetic depends only on the
state it receives and its own inputs: not on the batch it is packed with, on
other sequences' lengths, or on where a temporal chunk boundary falls. Prefill
(many tokens) and decode (one token per call) therefore execute the same per-
token expression sequence. With FP32 state, splitting a sequence across calls
reproduces an unsplit call bit for bit; with BF16 state the store rounds after
every token, as ``docs/contracts/gdn.md`` requires, so the same holds.

Per token, in this order (all FP32; ``vllm_decode_v1``):

```text
q, k = l2norm(q), l2norm(k)          # optional, see gdn_gates.gdn_l2_normalize
q    = q * scale
g, beta = gates(a, b, A_log, dt_bias)
h    = h * exp(g)
v    = v - sum_K(h * k)
v    = v * beta
h    = h + outer(v, k)
o    = sum_K(h * q)                  # read before the state store rounds
```

The expression order, tile shape (BK = next_pow2(K), BV = 32), one warp and
three stages copy vLLM 0.30.0's ``fused_recurrent_gated_delta_rule_packed_decode``
kernel, whose decode output the RFC #428 work compared against. Triton's default
FP contraction (FMA) is kept, as in that kernel. The reduction tree of
``tl.sum`` is fixed by these constexprs for one Triton/driver build; changing
the tile shape, warp count or compiler is a new qualification.

``train_fp32_v1`` runs the same steps with the arithmetic of the QW4-18 training
forward (RFC #923), so a rollout can equal training bit for bit: ``log1p``
softplus, sums over K in groups of 32, no FP contraction, and ``scale`` as a
compile-time constant. The last one matters: with some ptxas versions a runtime
``scale`` moves the last bit of the FP32 output.

This is a forward operator. Gradients and the efficient chunked prefill are
RFC #642 Tasks 25 and 24; both must be compared against this recurrence.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.linear_attn.gdn_gates import (
    L2NORM_EPS,
    SOFTPLUS_THRESHOLD,
    gdn_gate_values,
    gdn_gate_values_log1p,
    gdn_l2_normalize,
    gdn_l2_normalize_groups32,
    sum_rows_groups32,
)

BLOCK_V = 32
NUM_WARPS = 1
NUM_STAGES = 3


@triton.jit
def _gated_delta_rule_recurrent_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    state_in,
    state_out,
    out,
    cu_seqlens,
    indices,
    scale,
    stride_qkv_tok,
    stride_a_tok,
    stride_b_tok,
    stride_state_block,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    ROUND_STATE: tl.constexpr,
    ROUND_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    EPS: tl.constexpr,
    TRAIN: tl.constexpr,
    TRAIN_SCALE: tl.constexpr,
):
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    slot = tl.load(indices + i_n).to(tl.int64)
    tile = slot * stride_state_block + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state_in + tile, mask=mask_h, other=0).to(tl.float32)

    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    q_off = i_h * K + o_k
    k_off = H * K + i_h * K + o_k
    v_off = 2 * H * K + i_hv * V + o_v

    for t in range(bos, eos):
        row = mixed_qkv + t * stride_qkv_tok
        b_q = tl.load(row + q_off, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(row + k_off, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(row + v_off, mask=mask_v, other=0).to(tl.float32)
        if USE_QK_L2NORM:
            if TRAIN:
                b_q = gdn_l2_normalize_groups32(b_q, EPS)
                b_k = gdn_l2_normalize_groups32(b_k, EPS)
            else:
                b_q = gdn_l2_normalize(b_q, EPS)
                b_k = gdn_l2_normalize(b_k, EPS)
        if TRAIN:
            b_q = b_q * TRAIN_SCALE
        else:
            b_q = b_q * scale

        a_val = tl.load(a + t * stride_a_tok + i_hv).to(tl.float32)
        b_val = tl.load(b + t * stride_b_tok + i_hv).to(tl.float32)
        if TRAIN:
            g_val, beta_val = gdn_gate_values_log1p(
                a_val, b_val, A_log_val, dt_bias_val, SOFTPLUS_THRESHOLD
            )
        else:
            g_val, beta_val = gdn_gate_values(
                a_val, b_val, A_log_val, dt_bias_val, SOFTPLUS_THRESHOLD
            )
        if ROUND_BETA:
            # Survey-only variant: SGLang 0.5.21's packed decode rounds beta to b's dtype.
            beta_val = beta_val.to(b.dtype.element_ty).to(tl.float32)

        b_h *= tl.exp(g_val)
        if TRAIN:
            b_v -= sum_rows_groups32(b_h * b_k[None, :])
        else:
            b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= beta_val
        b_h += b_v[:, None] * b_k[None, :]
        if TRAIN:
            b_o = sum_rows_groups32(b_h * b_q[None, :])
        else:
            b_o = tl.sum(b_h * b_q[None, :], 1)
        p_o = out + (t * HV + i_hv) * V + o_v
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        if ROUND_STATE:
            # Low-precision state storage rounds after every token.
            b_h = b_h.to(state_out.dtype.element_ty).to(tl.float32)

    tl.store(state_out + tile, b_h.to(state_out.dtype.element_ty), mask=mask_h)


def _profile_options(profile: str, k_dim: int, scale: float) -> dict:
    """K tile and arithmetic constexprs of one ``GDNContract`` profile."""
    train = profile == "train_fp32_v1"
    block_k = triton.next_power_of_2(k_dim)
    return dict(
        BK=max(32, block_k) if train else block_k,
        TRAIN=train,
        TRAIN_SCALE=float(scale) if train else 1.0,
        enable_fp_fusion=not train,
    )


def launch_gated_delta_rule_recurrent(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens_device: torch.Tensor,
    *,
    num_k_heads: int,
    scale: float,
    use_qk_l2norm: bool,
    round_beta: bool = False,
    profile: str = "vllm_decode_v1",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch on validated inputs; returns ``(out [T, HV, V], new state bank)``.

    ``state`` is read only. The returned bank is a fresh copy whose slots named
    by ``indices`` hold each sequence's final state; other slots are unchanged.
    """
    tokens = mixed_qkv.shape[0]
    _, hv, v_dim, k_dim = state.shape
    sequences = indices.shape[0]
    out = torch.empty((tokens, hv, v_dim), device=mixed_qkv.device, dtype=mixed_qkv.dtype)
    state = state.contiguous()
    new_state = state.clone()
    if sequences == 0 or hv == 0:
        return out, new_state
    block_v = min(triton.next_power_of_2(v_dim), BLOCK_V)
    # sequences * HV can pass 65,535, CUDA's limit on every grid axis but x.
    grid = (sequences * hv, triton.cdiv(v_dim, block_v))
    _gated_delta_rule_recurrent_kernel[grid](
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        new_state,
        out,
        cu_seqlens_device,
        indices,
        float(scale),
        mixed_qkv.stride(0),
        a.stride(0),
        b.stride(0),
        state.stride(0),
        H=num_k_heads,
        HV=hv,
        K=k_dim,
        V=v_dim,
        BV=block_v,
        USE_QK_L2NORM=bool(use_qk_l2norm),
        ROUND_STATE=state.dtype != torch.float32,
        ROUND_BETA=bool(round_beta),
        SOFTPLUS_THRESHOLD=SOFTPLUS_THRESHOLD,
        EPS=L2NORM_EPS,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
        **_profile_options(profile, k_dim, scale),
    )
    return out, new_state


_DECODE_OFFSETS: dict[torch.device, list[torch.Tensor]] = {}


def _decode_offsets(sequences: int, device: torch.device) -> torch.Tensor:
    """``arange(sequences + 1)`` int64 on ``device``, from a cache grown in powers of two.

    A captured CUDA graph keeps only the raw pointer, so an outgrown buffer is
    never freed. Sizes at least double: all of them together stay below twice
    the largest.
    """
    buffers = _DECODE_OFFSETS.setdefault(device, [])
    if not buffers or buffers[-1].numel() <= sequences:
        size = triton.next_power_of_2(sequences + 1)
        buffers.append(torch.arange(max(size, 1024), dtype=torch.int64, device=device))
    return buffers[-1][: sequences + 1]


def launch_gated_delta_rule_decode_(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    *,
    num_k_heads: int,
    scale: float,
    use_qk_l2norm: bool,
    profile: str = "vllm_decode_v1",
) -> torch.Tensor:
    """One token per sequence, ``state`` updated in place; fills and returns ``out``.

    This launches the canonical kernel itself, with the same constexprs, tile
    shape and warps, and ``cu_seqlens = arange(B + 1)`` from a per-device
    cache, so decode runs the very binary the recurrence runs. A separate
    one-token specialization was measured not to be safe: on B200 (Triton 3.8)
    it kept the outputs but changed ~1 % of the FP32 state bits, as vLLM
    0.33's packed decode does, because the compiler schedules the state update
    and the K reductions differently. In place is safe: slots are distinct, so
    no program reads a tile another program writes. No host sync and no
    allocation once the cache covers ``B``, so the launch can be captured in a
    CUDA graph.
    """
    sequences = mixed_qkv.shape[0]
    _, hv, v_dim, k_dim = state.shape
    if sequences == 0 or hv == 0:
        return out
    # Unit stride, as in the recurrence; no copy when it already is.
    indices = indices.contiguous()
    block_v = min(triton.next_power_of_2(v_dim), BLOCK_V)
    # The kernel's axis order; sequences * HV can pass CUDA's y/z limit.
    grid = (sequences * hv, triton.cdiv(v_dim, block_v))
    _gated_delta_rule_recurrent_kernel[grid](
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        state,
        out,
        _decode_offsets(sequences, mixed_qkv.device),
        indices,
        float(scale),
        mixed_qkv.stride(0),
        a.stride(0),
        b.stride(0),
        state.stride(0),
        H=num_k_heads,
        HV=hv,
        K=k_dim,
        V=v_dim,
        BV=block_v,
        USE_QK_L2NORM=bool(use_qk_l2norm),
        ROUND_STATE=state.dtype != torch.float32,
        ROUND_BETA=False,
        SOFTPLUS_THRESHOLD=SOFTPLUS_THRESHOLD,
        EPS=L2NORM_EPS,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
        **_profile_options(profile, k_dim, scale),
    )
    return out
