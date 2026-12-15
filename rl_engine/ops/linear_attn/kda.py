# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Kimi Delta Attention (KDA) operator: training forward/backward and decode.

Two implementations of the same token-serial recurrence (see
``rl_engine.contracts.operators.kda``):

* ``impl="cuda"`` -- ``csrc/cuda/linear_attn/kda_recurrent.cu``, profile
  ``kda-recurrent-cuda-v1``; every rounding and the reduction tree are fixed
  in source, results do not depend on the V tiling;
* ``impl="triton"`` -- ``rl_engine.backends.shared.triton.linear_attn``, profile
  ``kda-recurrent-triton-v1``; portable, launch constants pinned.

Within one implementation, :func:`kda_recurrent` (prefill / training) and
:func:`kda_decode_` (in-place state-pool decode) produce identical bits for
the same tokens, however the sequence is split into calls. Train and rollout
must select the same implementation; the two are not claimed to agree
bitwise with each other.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.kda import KDA_STATE_DTYPE, KDAContract
from rl_engine.reference.linear_attn.kda import kda_gate_reference, kda_l2norm_reference

__all__ = [
    "KDA_IMPLS",
    "kda_decode_",
    "kda_profile",
    "kda_recurrent",
]

KDA_IMPLS = ("cuda", "triton")
_DEFAULT_CKPT = 64
#: V rows per CUDA backward block (kBwdBlockRows in kda_recurrent.cu).
_CUDA_BWD_BLOCK_ROWS = 64


def kda_profile(impl: str) -> str:
    """Numeric profile id of an implementation (recorded in provenance)."""
    if impl == "cuda":
        return "kda-recurrent-cuda-v1"
    if impl == "triton":
        return "kda-recurrent-triton-v1"
    raise ValueError(f"impl must be one of {KDA_IMPLS}; no silent fallback")


def _gate_mode_id(contract: KDAContract) -> int:
    return 0 if contract.gate_mode == "lower_bound_sigmoid" else 1


def _ckpt_offsets(boundaries: tuple[int, ...], interval: int, device) -> tuple[torch.Tensor, int]:
    counts = [
        (end - start + interval - 1) // interval
        for start, end in zip(boundaries, boundaries[1:], strict=False)
    ]
    offsets, total = [], 0
    for c in counts:
        offsets.append(total)
        total += c
    return torch.tensor(offsets, dtype=torch.int64, device=device), total


def _launch_fwd(impl, q, k, v, g, beta, A_log, dt_bias, cu_dev, contract, out_dtype,
                h0, h0_idx, ht, ht_idx, ckpt, ckpt_off, interval):  # fmt: skip
    if impl == "cuda":
        from rl_engine.backends.cuda.linear_attn.kda import backend

        o = torch.empty(v.shape, dtype=out_dtype, device=v.device)
        backend().kda_recurrent_fwd(
            q, k, v, g, beta, A_log, dt_bias, cu_dev, o, h0, h0_idx, ht, ht_idx, ckpt, ckpt_off,
            _gate_mode_id(contract), float(contract.lower_bound or 0.0), contract.resolved_scale,
            contract.l2norm_eps, contract.use_qk_l2norm, interval,
        )  # fmt: skip
        return o
    from rl_engine.backends.shared.triton.linear_attn.kda_recurrent import kda_recurrent_fwd_triton

    return kda_recurrent_fwd_triton(
        q, k, v, g, beta, A_log, dt_bias, cu_dev, contract=contract, out_dtype=out_dtype,
        h0=h0, h0_idx=h0_idx, ht=ht, ht_idx=ht_idx, ckpt=ckpt, ckpt_offsets=ckpt_off,
        ckpt_interval=interval,
    )  # fmt: skip


def _launch_bwd(impl, q, k, v, g, beta, A_log, dt_bias, cu_dev, do, ckpt, ckpt_off, contract,
                interval, dht, need_dh0):  # fmt: skip
    if impl == "triton":
        from rl_engine.backends.shared.triton.linear_attn.kda_recurrent import (
            kda_recurrent_bwd_triton,
        )

        return kda_recurrent_bwd_triton(
            q, k, v, g, beta, A_log, dt_bias, do, cu_dev, ckpt, ckpt_off, contract=contract,
            ckpt_interval=interval, dht=dht, need_dh0=need_dh0,
        )  # fmt: skip
    from rl_engine.backends.cuda.linear_attn.kda import backend

    T, _, K = q.shape
    HV, V = v.shape[1:]
    N = cu_dev.numel() - 1
    f32, dev = torch.float32, q.device
    nvb = V // _CUDA_BWD_BLOCK_ROWS  # V blocks, each writing its own partial slice
    dqs = torch.empty((nvb, T, HV, K), dtype=f32, device=dev)
    dkn = torch.empty_like(dqs)
    dgk = torch.empty_like(dqs)
    dbeta = torch.empty((nvb, T, HV), dtype=f32, device=dev)
    dv = torch.empty((T, HV, V), dtype=f32, device=dev)
    dh0 = torch.empty((N, HV, V, K), dtype=f32, device=dev) if need_dh0 else None
    scratch = torch.empty((N * HV, interval, V, K), dtype=f32, device=dev)
    backend().kda_recurrent_bwd(
        q, k, v, g, beta, A_log, dt_bias, cu_dev, do.contiguous(), ckpt, ckpt_off,
        None if dht is None else dht.contiguous(), scratch, dqs, dkn, dgk, dbeta, dv, dh0,
        _gate_mode_id(contract), float(contract.lower_bound or 0.0), contract.resolved_scale,
        contract.l2norm_eps, contract.use_qk_l2norm, interval,
    )  # fmt: skip
    return _sum_blocks(dqs), _sum_blocks(dkn), _sum_blocks(dgk), _sum_blocks(dbeta), dv, dh0


def _sum_blocks(parts: torch.Tensor) -> torch.Tensor:
    """Sum the leading V-block axis in ascending order (never with atomics)."""
    acc = parts[0].clone()
    for i in range(1, parts.shape[0]):
        acc += parts[i]
    return acc


def _sum_groups(x: torch.Tensor, heads: int) -> torch.Tensor:
    """``[T, HV, K] -> [T, H, K]`` summing the GVA group in ascending order."""
    T, HV, K = x.shape
    group = HV // heads
    if group == 1:
        return x
    x = x.view(T, heads, group, K)
    acc = x[:, :, 0].clone()
    for j in range(1, group):
        acc += x[:, :, j]
    return acc


_UNIT_CU: dict = {}


def _unit_cu_seqlens(T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached ``arange(T + 1)`` on host and device: one token per sequence (decode)."""
    key = (T, str(device))
    if key not in _UNIT_CU:
        host = torch.arange(T + 1, dtype=torch.int64)
        _UNIT_CU[key] = (host, host.to(device=device, dtype=torch.int32))
    return _UNIT_CU[key]


class _KDARecurrentFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, A_log, dt_bias, initial_state, cu_dev, boundaries,
                contract, impl, interval, out_dtype, output_final_state):  # fmt: skip
        N = len(boundaries) - 1
        dev = q.device
        needs_grad = any(ctx.needs_input_grad[:8])
        ckpt = ckpt_off = None
        if needs_grad:
            ckpt_off, total = _ckpt_offsets(boundaries, interval, dev)
            ckpt = torch.empty(
                (max(total, 1), contract.num_v_heads, contract.head_v_dim, contract.head_k_dim),
                dtype=torch.float32,
                device=dev,
            )
        seq_idx = torch.arange(N, dtype=torch.int64, device=dev)
        ht = None
        if output_final_state:
            ht = torch.empty(
                (N, contract.num_v_heads, contract.head_v_dim, contract.head_k_dim),
                dtype=torch.float32,
                device=dev,
            )
        o = _launch_fwd(
            impl, q, k, v, g, beta, A_log, dt_bias, cu_dev, contract, out_dtype,
            initial_state, None if initial_state is None else seq_idx,
            ht, None if ht is None else seq_idx, ckpt, ckpt_off, interval,
        )  # fmt: skip
        ctx.save_for_backward(q, k, v, g, beta, A_log, dt_bias, cu_dev, ckpt, ckpt_off)
        ctx.meta = (contract, impl, interval, initial_state is not None)
        if ht is None:
            return o
        return o, ht

    @staticmethod
    def backward(ctx, do, *rest):
        q, k, v, g, beta, A_log, dt_bias, cu_dev, ckpt, ckpt_off = ctx.saved_tensors
        contract, impl, interval, has_h0 = ctx.meta
        dht = rest[0] if rest else None
        do = do.to(v.dtype)
        need_dh0 = has_h0 and ctx.needs_input_grad[7]
        dqs, dkn, dgk, dbeta_s, dv, dh0 = _launch_bwd(
            impl, q, k, v, g, beta, A_log, dt_bias, cu_dev, do, ckpt, ckpt_off, contract,
            interval, dht, need_dh0,
        )  # fmt: skip
        H = contract.num_heads
        dqs, dkn = _sum_groups(dqs, H), _sum_groups(dkn, H)
        # Chain rule through the fused FP32 preprocessing (deterministic PyTorch ops).
        with torch.enable_grad():
            qf = q.detach().float().requires_grad_()
            kf = k.detach().float().requires_grad_()
            gf = g.detach().float().requires_grad_()
            bf = beta.detach().float().requires_grad_()
            a_log = A_log.detach().requires_grad_()
            bias = dt_bias.detach().requires_grad_()
            qn, kn = qf, kf
            if contract.use_qk_l2norm:
                qn = kda_l2norm_reference(qf, contract.l2norm_eps)
                kn = kda_l2norm_reference(kf, contract.l2norm_eps)
            qs = qn * contract.resolved_scale
            gk = kda_gate_reference(gf, a_log, bias, contract)
            bs = torch.sigmoid(bf)
            grads = torch.autograd.grad(
                (qs, kn, gk, bs),
                (qf, kf, gf, bf, a_log, bias),
                grad_outputs=(dqs, dkn, dgk, dbeta_s),
            )
        dq, dk, dg, dbeta, dA, dbias = grads
        return (
            dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype), dbeta.to(beta.dtype),
            dA, dbias, dh0, None, None, None, None, None, None, None,
        )  # fmt: skip


def _prepare(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, contract, initial_state, impl,
             cu_dev=None):  # fmt: skip
    if impl not in KDA_IMPLS:
        raise ValueError(f"impl must be one of {KDA_IMPLS}; no silent fallback")
    if not q.is_cuda:
        raise ValueError("strict KDA kernels run on CUDA devices; use the reference on CPU")
    if q.dtype == torch.float64:
        raise ValueError("strict KDA kernels take FP32/BF16/FP16 inputs; FP64 is reference-only")
    boundaries = contract.validate(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, initial_state)
    if cu_dev is None:
        cu_dev = torch.tensor(boundaries, dtype=torch.int32, device=q.device)
    tensors = tuple(x.contiguous() for x in (q, k, v, g, beta, A_log, dt_bias))
    return tensors, boundaries, cu_dev


def kda_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    contract: KDAContract,
    impl: str = "cuda",
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    out_dtype: torch.dtype | None = None,
    ckpt_interval: int = _DEFAULT_CKPT,
):
    """Strict packed KDA forward with autograd.

    Shapes as in :meth:`KDAContract.validate`; ``g``/``beta`` are the raw
    projections (the gate, L2 norm and sigmoid are fused). Returns ``o``
    ``[T, HV, V]`` or ``(o, final_state)`` when ``output_final_state``.
    ``ckpt_interval`` only trades memory for recompute: gradients are
    bitwise independent of it.
    """
    (q, k, v, g, beta, A_log, dt_bias), boundaries, cu_dev = _prepare(
        q, k, v, g, beta, A_log, dt_bias, cu_seqlens, contract, initial_state, impl
    )
    if not isinstance(ckpt_interval, int) or ckpt_interval <= 0:
        raise ValueError("ckpt_interval must be a positive integer")
    out_dtype = v.dtype if out_dtype is None else out_dtype
    return _KDARecurrentFn.apply(
        q, k, v, g, beta, A_log, dt_bias,
        None if initial_state is None else initial_state.contiguous(),
        cu_dev, boundaries, contract, impl,
        ckpt_interval, out_dtype, output_final_state,
    )  # fmt: skip


@torch.no_grad()
def kda_decode_(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    contract: KDAContract,
    impl: str = "cuda",
    cu_seqlens: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    check_indices: bool = True,
) -> torch.Tensor:
    """Rollout step: advance the FP32 states in ``state_pool`` in place.

    ``state_pool`` is ``[slots, HV, V, K]`` FP32; ``state_indices`` (int64,
    one per sequence) names each sequence's slot, which is read and then
    overwritten. Without ``cu_seqlens`` every sequence contributes exactly one
    token (``T == N``); with it, a sequence may append several tokens (chunked
    prefill continuation) through the same kernel.

    ``check_indices=False`` skips the slot range/uniqueness check, which needs a
    device-to-host sync; the caller (e.g. a rollout engine that already owns the
    slot allocator) then guarantees it. Shapes and dtypes are always checked.
    """
    T = q.shape[0]
    cu_dev = None
    if cu_seqlens is None:
        cu_seqlens, cu_dev = _unit_cu_seqlens(T, q.device)
    (q, k, v, g, beta, A_log, dt_bias), boundaries, cu_dev = _prepare(
        q, k, v, g, beta, A_log, dt_bias, cu_seqlens, contract, None, impl, cu_dev
    )
    N = len(boundaries) - 1
    expected = (contract.num_v_heads, contract.head_v_dim, contract.head_k_dim)
    if (
        state_pool.ndim != 4
        or tuple(state_pool.shape[1:]) != expected
        or state_pool.dtype != KDA_STATE_DTYPE
        or state_pool.device != q.device
        or not state_pool.is_contiguous()
    ):
        raise ValueError(f"state_pool must be contiguous FP32 [slots, {expected}] on {q.device}")
    if (
        state_indices.shape != (N,)
        or state_indices.dtype != torch.int64
        or state_indices.device != q.device
    ):
        raise ValueError("state_indices must be int64 [N] on the input device")
    if check_indices:
        active = state_indices[state_indices >= 0]
        if bool((active >= state_pool.shape[0]).any()) or active.unique().numel() != active.numel():
            raise ValueError("active state indices must be unique and in range")
    out_dtype = v.dtype if out_dtype is None else out_dtype
    return _launch_fwd(
        impl, q, k, v, g, beta, A_log, dt_bias, cu_dev, contract, out_dtype,
        state_pool, state_indices, state_pool, state_indices, None, None, _DEFAULT_CKPT,
    )  # fmt: skip
