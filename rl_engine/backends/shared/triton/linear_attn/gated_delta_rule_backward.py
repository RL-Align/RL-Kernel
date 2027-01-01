# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Gated DeltaNet backward on CUDA (RFC #642 Task 25).

This is the vector-Jacobian product of the canonical recurrence in
``gated_delta_rule.py`` (``vllm_decode_v1``), including the gradients of the
initial and final recurrent state. It uses no atomics: every output element is
written by exactly one program, and every sum over programs is a fixed-order
loop in a second kernel.

Per token the forward is (all FP32; ``q_s = l2norm(q) * scale``, ``k = l2norm(k)``)::

    hd = h * exp(g)            u = v - sum_K(hd * k)       w = u * beta
    h' = hd + outer(w, k)      o = sum_K(h' * q_s)   (``o`` read before the state store rounds)

and the backward walks the tokens in reverse with ``dh`` (the gradient of the
state after token ``t``) held in registers::

    dh   += outer(do, q_s)         dq_s  = sum_V(do * h')
    dw    = sum_K(dh * k)          dk    = sum_V(w * dh)
    du    = dw * beta              dbeta = sum_V(dw * u)       dv = du
    dk   -= sum_V(du * hd)         dhd   = dh - outer(du, k)
    dg    = sum_VK(dhd * hd)       dh    = dhd * exp(g)         (gradient of the previous state)

Checkpoint replay (design, bitwise guarantees and memory: ``docs/operators/gdn.md``): the
backward needs the state entering every token. :class:`ForwardStates` gets them from the
forward's own compiled kernel, first one per ``checkpoint_interval`` tokens, then all states of
as many chunks as fit the budget. A BF16 state bank rounds after every token in the forward; the
backward treats that rounding as the identity (straight-through), as the contract requires.

Reduction schedule (all fixed by constexprs, never by the batch):

* a program owns one ``(sequence, value head, 32-row V tile)``; sums over the K
  axis and over the V tile happen inside it (``tl.sum``, ``NUM_WARPS`` warps);
* ``dq``/``dk`` need a sum over the V tiles of a head and over the ``HV / H``
  value heads that share a key head: each program writes a partial row, and
  ``_qk_reduce_kernel`` adds them in the fixed order (value head of the group,
  then V tile) before the L2-norm backward;
* ``dg``/``dbeta`` are sums over V tiles, added in tile order by the gate
  kernel; ``dA_log``/``dt_bias`` are sums over tokens: one program per head
  walks the whole packed token axis in blocks of ``GATE_BLOCK_T``.

Input gradients (``dmixed_qkv``, ``da``, ``db``, ``dstate``) of a token depend
only on that sequence's tokens and the incoming gradients, not on how many
sequences are packed or where the call is split. The parameter gradients
(``dA_log``, ``ddt_bias``) are sums over every token of the call, so splitting a
call re-associates them (equal to FP32 round-off, not bit for bit).

Scratch memory (during the backward only): ``2 * (V/32) * T * HV * K * 4`` bytes of Q/K
partials, one state per chunk, one FP32 state gradient per sequence, and at most
``REPLAY_BUDGET_BYTES`` of states inside the chunks (or one chunk, if that is larger). Larger
batches run in groups of chunks, from the ends of the sequences to their starts; the bits do not
depend on the grouping. Between forward and backward only the inputs are held.
"""

from __future__ import annotations

from itertools import accumulate

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.linear_attn.gated_delta_rule import (
    BLOCK_V,
    NUM_STAGES,
    NUM_WARPS,
    launch_gated_delta_rule_recurrent,
    run_recurrent_kernel,
)
from rl_engine.backends.shared.triton.linear_attn.gdn_gates import (
    L2NORM_EPS,
    SOFTPLUS_THRESHOLD,
    gdn_gate_values,
    gdn_l2_normalize,
)

GATE_BLOCK_T = 128
#: Upper bound on the states held at once; more chunks than fit run in groups.
REPLAY_BUDGET_BYTES = 2 << 30
#: ``n**3`` overflows FP32 near ``n = 7e12``; above this the norm is never cubed.
_CUBE_SAFE_NORM = 1e12


def replay_chunks_per_launch(interval: int, bytes_per_state: int) -> int:
    """Chunks of ``interval`` tokens whose states fit the budget; at least 1."""
    return max(1, REPLAY_BUDGET_BYTES // max(1, bytes_per_state * interval))


def chunk_layout(boundaries: tuple[int, ...], interval: int) -> list[tuple[int, int, int]]:
    """``(sequence, first token, end)`` of every chunk, in packed token order."""
    return [
        (seq, t, min(t + interval, hi))
        for seq, (lo, hi) in enumerate(zip(boundaries, boundaries[1:], strict=False))
        for t in range(lo, hi, interval)
    ]


class ForwardStates:
    """The states inside a sequence, produced by the forward's own compiled kernel.

    A second kernel with the same statements is not enough: the compiler may fuse a
    multiply-add in one kernel and not in the other, which moves the last bit. Here the
    canonical kernel itself runs on token ranges. Its lengths are run-time values, so this is
    the code the forward ran, and the states are the forward's for every Triton version,
    dtype and geometry.
    """

    def __init__(self, mixed_qkv, a, b, A_log, dt_bias, indices, state, **launch):
        self.tokens, self.A_log, self.dt_bias = (mixed_qkv, a, b), A_log, dt_bias
        self.index_dtype, self.state, self.launch = indices.dtype, state, launch

    def bank(self, states: int) -> torch.Tensor:
        """Room for ``states`` states and the one after the last."""
        return torch.empty(
            (states + 1, *self.state.shape[1:]), device=self.state.device, dtype=self.state.dtype
        )

    def advance(self, bank: torch.Tensor, rounds: list[list[tuple[int, int, int]]]) -> None:
        """Run each round's ``(slot, lo, hi)`` at once: ``bank[slot + 1]`` = ``bank[slot]`` after
        tokens ``[lo, hi)``.

        The kernel wants its sequences packed, so the tokens are gathered in launch order first.
        """
        rounds = [r for r in rounds if r]
        if not rounds:
            return
        device = bank.device
        rows: list[int] = []
        cus: list[int] = []
        slots: list[int] = []
        launches: list[tuple[int, int, int]] = []
        for spans in rounds:
            launches.append((len(cus), len(slots), len(spans)))
            cus.append(len(rows))
            for slot, lo, hi in spans:
                rows.extend(range(lo, hi))
                cus.append(len(rows))
                slots.append(slot)
            # Triton specializes on pointer alignment: every launch starts at 16 bytes.
            cus.extend([0] * (-len(cus) % 4))
            slots.extend([0] * (-len(slots) % 4))
        gather = torch.tensor(rows).to(device)
        cu_seqlens = torch.tensor(cus, dtype=torch.int64).to(device)
        indices = torch.tensor(slots, dtype=self.index_dtype).to(device)
        qkv, a, b = (t.index_select(0, gather) for t in self.tokens)
        _, hv, v_dim, _ = self.state.shape
        out = torch.empty((len(rows), hv, v_dim), device=device, dtype=qkv.dtype)  # not used
        target = bank[1:]
        aligned = target.data_ptr() % 16 == 0
        if not aligned:
            target = torch.empty_like(bank)
        for cu, first, n in launches:
            slot = indices[first : first + n]
            run_recurrent_kernel(
                qkv,
                a,
                b,
                self.A_log,
                self.dt_bias,
                bank,
                target,
                out,
                cu_seqlens[cu : cu + n + 1],
                slot,
                **self.launch,
            )
            if not aligned:
                bank[slot.long() + 1] = target[slot.long()]


def launch_state_checkpoints(
    states: ForwardStates,
    indices: torch.Tensor,
    boundaries: tuple[int, ...],
    interval: int,
) -> torch.Tensor:
    """The state entering each chunk of :func:`chunk_layout`, in that order."""
    chunks = chunk_layout(boundaries, interval)
    ckpt = states.bank(len(chunks))
    first = [i for i, (seq, lo, _) in enumerate(chunks) if lo == boundaries[seq]]
    sequences = torch.tensor([chunks[i][0] for i in first], device=ckpt.device)
    ckpt[torch.tensor(first, device=ckpt.device)] = states.state[indices[sequences].long()]
    # Round ``c`` runs chunk ``c`` of every sequence that has a chunk after it.
    rounds: list[list[tuple[int, int, int]]] = []
    for i, (seq, lo, hi) in enumerate(chunks[:-1]):
        if chunks[i + 1][0] == seq:
            c = (lo - boundaries[seq]) // interval
            rounds.extend([] for _ in range(c + 1 - len(rounds)))
            rounds[c].append((i, lo, hi))
    states.advance(ckpt, rounds)
    return ckpt


@triton.jit
def _l2norm_vjp(grad, val, n, CUBE_SAFE_NORM: tl.constexpr):
    """Gradient through ``val / n`` with ``n = sqrt(sum(val * val) + eps)``."""
    if n > CUBE_SAFE_NORM:
        unit = val / n
        out = (grad - unit * tl.sum(grad * unit)) / n
    else:
        out = grad / n - val * (tl.sum(grad * val) / (n * n * n))
    return out


@triton.jit
def _gated_delta_rule_backward_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    dout,
    dh_bank,
    pre,
    windows,
    dqkv,
    dq_part,
    dk_part,
    dg_part,
    dbeta_part,
    scale,
    tokens,
    stride_qkv_tok,
    stride_a_tok,
    stride_b_tok,
    stride_dqkv_tok,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    EPS: tl.constexpr,
):
    # (sequence, head) on grid x: CUDA caps y at 65,535 (2,048 sequences x 32 heads).
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    # This launch's part of the sequence: its tokens [lo, hi) and where ``pre`` holds state lo.
    seq = tl.load(windows + 4 * i_n)
    lo = tl.load(windows + 4 * i_n + 1)
    hi = tl.load(windows + 4 * i_n + 2)
    slot = tl.load(windows + 4 * i_n + 3)
    tile = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    p_dh = dh_bank + seq * HV * V * K + tile

    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    q_off = i_h * K + o_k
    k_off = H * K + i_h * K + o_k
    v_off = 2 * H * K + i_hv * V + o_v

    dh = tl.load(p_dh, mask=mask_h, other=0)
    for j in range(0, hi - lo):
        t = hi - 1 - j
        h_prev = tl.load(pre + (slot + t - lo) * HV * V * K + tile, mask=mask_h, other=0)
        h_prev = h_prev.to(tl.float32)
        row = mixed_qkv + t * stride_qkv_tok
        b_q = tl.load(row + q_off, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(row + k_off, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(row + v_off, mask=mask_v, other=0).to(tl.float32)
        if USE_QK_L2NORM:
            b_q = gdn_l2_normalize(b_q, EPS)
            b_k = gdn_l2_normalize(b_k, EPS)
        b_q = b_q * scale
        a_val = tl.load(a + t * stride_a_tok + i_hv).to(tl.float32)
        b_val = tl.load(b + t * stride_b_tok + i_hv).to(tl.float32)
        g_val, beta_val = gdn_gate_values(a_val, b_val, A_log_val, dt_bias_val, SOFTPLUS_THRESHOLD)
        decay = tl.exp(g_val)
        hd = h_prev * decay
        u = b_v - tl.sum(hd * b_k[None, :], 1)
        w = u * beta_val
        h_new = hd + w[:, None] * b_k[None, :]

        do = tl.load(dout + (t * HV + i_hv) * V + o_v, mask=mask_v, other=0).to(tl.float32)
        dh += do[:, None] * b_q[None, :]
        dq_s = tl.sum(do[:, None] * h_new, 0)
        dw = tl.sum(dh * b_k[None, :], 1)
        dk = tl.sum(w[:, None] * dh, 0)
        du = dw * beta_val
        dbeta = tl.sum(dw * u, 0)
        dk -= tl.sum(du[:, None] * hd, 0)
        dhd = dh - du[:, None] * b_k[None, :]
        dg = tl.sum(tl.sum(dhd * hd, 1), 0)
        dh = dhd * decay

        part = ((i_v * tokens + t) * HV + i_hv) * K + o_k
        tl.store(dq_part + part, dq_s, mask=mask_k)
        tl.store(dk_part + part, dk, mask=mask_k)
        gate = (i_v * tokens + t) * HV + i_hv
        tl.store(dg_part + gate, dg)
        tl.store(dbeta_part + gate, dbeta)
        p_dv = dqkv + t * stride_dqkv_tok + v_off
        tl.store(p_dv, du.to(p_dv.dtype.element_ty), mask=mask_v)

    tl.store(p_dh, dh, mask=mask_h)


@triton.jit
def _qk_reduce_kernel(
    mixed_qkv,
    dq_part,
    dk_part,
    dqkv,
    scale,
    tokens,
    stride_qkv_tok,
    stride_dqkv_tok,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    NV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    EPS: tl.constexpr,
    CUBE_SAFE_NORM: tl.constexpr,
):
    """Fixed-order sum of the Q/K partials, then the L2-norm (and scale) backward."""
    i_t, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    G: tl.constexpr = HV // H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    row = mixed_qkv + i_t * stride_qkv_tok

    acc_q = tl.zeros((BK,), dtype=tl.float32)
    acc_k = tl.zeros((BK,), dtype=tl.float32)
    for g in range(0, G):
        for vt in range(0, NV):
            part = ((vt * tokens + i_t) * HV + i_h * G + g) * K + o_k
            acc_q += tl.load(dq_part + part, mask=mask_k, other=0)
            acc_k += tl.load(dk_part + part, mask=mask_k, other=0)

    d_q = acc_q * scale
    d_k = acc_k
    if USE_QK_L2NORM:
        q = tl.load(row + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        k = tl.load(row + H * K + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        n_q = tl.sqrt(tl.sum(q * q) + EPS)
        n_k = tl.sqrt(tl.sum(k * k) + EPS)
        d_q = _l2norm_vjp(d_q, q, n_q, CUBE_SAFE_NORM)
        d_k = _l2norm_vjp(d_k, k, n_k, CUBE_SAFE_NORM)
    p_q = dqkv + i_t * stride_dqkv_tok + i_h * K + o_k
    p_k = dqkv + i_t * stride_dqkv_tok + H * K + i_h * K + o_k
    tl.store(p_q, d_q.to(p_q.dtype.element_ty), mask=mask_k)
    tl.store(p_k, d_k.to(p_k.dtype.element_ty), mask=mask_k)


@triton.jit
def _gates_backward_kernel(
    a,
    b,
    A_log,
    dt_bias,
    dg,
    dbeta,
    da,
    db,
    dA_log,
    ddt_bias,
    tokens,
    stride_a_tok,
    stride_a_head,
    stride_b_tok,
    stride_b_head,
    stride_da_tok,
    stride_db_tok,
    HV: tl.constexpr,
    NPART: tl.constexpr,
    BT: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
):
    """One program per value head; tokens in blocks of ``BT`` in increasing order.

    ``dg``/``dbeta`` hold ``NPART`` partial planes ``[NPART, T, HV]`` that are added
    in plane order (the V-tile partials of the scan; ``NPART == 1`` for the
    standalone gate operator).
    """
    i_hv = tl.program_id(0)
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    exp_a = tl.exp(A_log_val)
    acc_A = 0.0
    acc_dt = 0.0
    for t0 in range(0, tokens, BT):
        o_t = t0 + tl.arange(0, BT)
        mask = o_t < tokens
        a_val = tl.load(a + o_t * stride_a_tok + i_hv * stride_a_head, mask=mask, other=0).to(
            tl.float32
        )
        b_val = tl.load(b + o_t * stride_b_tok + i_hv * stride_b_head, mask=mask, other=0).to(
            tl.float32
        )
        d_g = tl.zeros((BT,), dtype=tl.float32)
        d_beta = tl.zeros((BT,), dtype=tl.float32)
        for p in range(0, NPART):
            d_g += tl.load(dg + (p * tokens + o_t) * HV + i_hv, mask=mask, other=0)
            d_beta += tl.load(dbeta + (p * tokens + o_t) * HV + i_hv, mask=mask, other=0)
        x = a_val + dt_bias_val
        below = x <= SOFTPLUS_THRESHOLD
        softplus_x = tl.where(below, tl.log(1.0 + tl.exp(x)), x)
        slope = tl.where(below, tl.sigmoid(x), 1.0)
        g_val = -exp_a * softplus_x
        beta_val = tl.sigmoid(b_val)
        d_x = d_g * (-exp_a) * slope
        d_b = d_beta * beta_val * (1.0 - beta_val)
        p_da = da + o_t * stride_da_tok + i_hv
        p_db = db + o_t * stride_db_tok + i_hv
        tl.store(p_da, d_x.to(p_da.dtype.element_ty), mask=mask)
        tl.store(p_db, d_b.to(p_db.dtype.element_ty), mask=mask)
        acc_A += tl.sum(tl.where(mask, d_g * g_val, 0.0))
        acc_dt += tl.sum(tl.where(mask, d_x, 0.0))
    tl.store(dA_log + i_hv, acc_A)
    tl.store(ddt_bias + i_hv, acc_dt)


@triton.jit
def _l2norm_backward_kernel(
    x,
    dy,
    dx,
    stride_x_row,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    CUBE_SAFE_NORM: tl.constexpr,
):
    i_r = tl.program_id(0).to(tl.int64)
    o_d = tl.arange(0, BLOCK_D)
    mask = o_d < D
    val = tl.load(x + i_r * stride_x_row + o_d, mask=mask, other=0).to(tl.float32)
    grad = tl.load(dy + i_r * D + o_d, mask=mask, other=0).to(tl.float32)
    n = tl.sqrt(tl.sum(val * val) + EPS)
    out = _l2norm_vjp(grad, val, n, CUBE_SAFE_NORM)
    p = dx + i_r * D + o_d
    tl.store(p, out.to(p.dtype.element_ty), mask=mask)


def gates_backward(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    dg: torch.Tensor,
    dbeta: torch.Tensor,
    *,
    parts: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(da, db, dA_log, ddt_bias)`` from gate-output gradients ``[parts, T, HV]``.

    ``da``/``db`` take ``a``/``b``'s dtype; the parameter gradients are FP32.
    """
    tokens, hv = a.shape
    # Dense outputs: the inputs may be views with gaps, which the gradients do not copy.
    da = torch.empty((tokens, hv), device=a.device, dtype=a.dtype)
    db = torch.empty((tokens, hv), device=b.device, dtype=b.dtype)
    dA_log = torch.zeros(hv, device=a.device, dtype=torch.float32)
    ddt_bias = torch.zeros_like(dA_log)
    if hv:
        _gates_backward_kernel[(hv,)](
            a,
            b,
            A_log,
            dt_bias,
            dg,
            dbeta,
            da,
            db,
            dA_log,
            ddt_bias,
            tokens,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            da.stride(0),
            db.stride(0),
            HV=hv,
            NPART=parts,
            BT=GATE_BLOCK_T,
            SOFTPLUS_THRESHOLD=SOFTPLUS_THRESHOLD,
            num_warps=4,
        )
    return da, db, dA_log, ddt_bias


def l2norm_backward(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Gradient of ``gdn_qk_l2norm`` for ``x [..., D]``; returned in ``x``'s dtype."""
    width = x.shape[-1]
    rows = x.reshape(-1, width) if width else x.reshape(0, 0)
    if rows.numel() and rows.stride(-1) != 1:
        rows = rows.contiguous()
    dyr = dy.reshape(rows.shape).contiguous()
    dx = torch.empty(rows.shape, device=x.device, dtype=x.dtype)
    if rows.numel():
        _l2norm_backward_kernel[(rows.shape[0],)](
            rows,
            dyr,
            dx,
            rows.stride(0),
            D=width,
            BLOCK_D=triton.next_power_of_2(width),
            EPS=L2NORM_EPS,
            CUBE_SAFE_NORM=_CUBE_SAFE_NORM,
            num_warps=1,
        )
    return dx.reshape(x.shape)


def launch_gated_delta_rule_backward(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    dout: torch.Tensor,
    dstate_new: torch.Tensor,
    states: ForwardStates,
    indices: torch.Tensor,
    boundaries: tuple[int, ...],
    *,
    num_k_heads: int,
    scale: float,
    use_qk_l2norm: bool,
    checkpoint_interval: int,
) -> tuple[torch.Tensor, ...]:
    """``(dmixed_qkv, da, db, dA_log, ddt_bias, dstate_bank)`` on validated inputs.

    ``dstate_new`` is the gradient of the returned state bank; slots named by
    ``indices`` are replaced by the gradient of each sequence's initial state,
    every other slot passes through (the forward copied them unchanged).
    """
    tokens, width = mixed_qkv.shape
    hv, v_dim, k_dim = dstate_new.shape[1:]
    sequences = indices.shape[0]
    device = mixed_qkv.device
    dqkv = torch.zeros((tokens, width), device=device, dtype=mixed_qkv.dtype)
    dstate = dstate_new.to(states.state.dtype, copy=True).contiguous()
    block_k = triton.next_power_of_2(k_dim)
    block_v = min(triton.next_power_of_2(v_dim), BLOCK_V)
    n_v = triton.cdiv(v_dim, block_v)
    dg_part = torch.zeros((n_v, tokens, hv), device=device, dtype=torch.float32)
    dbeta_part = torch.zeros_like(dg_part)
    if sequences and hv and tokens:
        dq_part = torch.empty((n_v, tokens, hv, k_dim), device=device, dtype=torch.float32)
        dk_part = torch.empty_like(dq_part)
        longest = max(hi - lo for lo, hi in zip(boundaries, boundaries[1:], strict=False))
        interval = min(checkpoint_interval, longest)
        chunks = chunk_layout(boundaries, interval)
        ckpt = launch_state_checkpoints(states, indices, boundaries, interval)
        # The state gradient walks from group to group in FP32.
        dh_bank = dstate_new.index_select(0, indices.long()).float().contiguous()
        bytes_per_state = hv * v_dim * k_dim * dstate.element_size()
        per_group = replay_chunks_per_launch(interval, bytes_per_state)
        pre = states.bank(min(tokens, per_group * interval))
        # Last chunks of all sequences first, then the ones before them, and so on.
        ends = {seq: i for i, (seq, _, _) in enumerate(chunks)}
        order = sorted(range(len(chunks)), key=lambda i: (ends[chunks[i][0]] - i, i))
        for begin in range(0, len(chunks), per_group):
            picked = sorted(order[begin : begin + per_group])
            group = [chunks[i] for i in picked]
            # ``pre`` holds the group's tokens in order; ``slots[c]`` is where chunk c starts.
            slots = [0, *accumulate(hi - lo for _, lo, hi in group)][:-1]
            pre[torch.tensor(slots, device=device)] = ckpt[torch.tensor(picked, device=device)]
            rounds = [
                [
                    (slot + j, lo + j, lo + j + 1)
                    for slot, (_, lo, hi) in zip(slots, group, strict=True)
                    if lo + j + 1 < hi
                ]
                for j in range(interval - 1)
            ]
            states.advance(pre, rounds)
            # Neighbouring chunks of a sequence join into one window: sequence, lo, hi, slot.
            windows: list[list[int]] = []
            for slot, (seq, lo, hi) in zip(slots, group, strict=True):
                if windows and windows[-1][0] == seq:
                    windows[-1][2] = hi
                else:
                    windows.append([seq, lo, hi, slot])
            _gated_delta_rule_backward_kernel[(len(windows) * hv, n_v)](
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                dout,
                dh_bank,
                pre,
                torch.tensor(windows, dtype=torch.int64).to(device),
                dqkv,
                dq_part,
                dk_part,
                dg_part,
                dbeta_part,
                float(scale),
                tokens,
                mixed_qkv.stride(0),
                a.stride(0),
                b.stride(0),
                dqkv.stride(0),
                H=num_k_heads,
                HV=hv,
                K=k_dim,
                V=v_dim,
                BK=block_k,
                BV=block_v,
                USE_QK_L2NORM=bool(use_qk_l2norm),
                SOFTPLUS_THRESHOLD=SOFTPLUS_THRESHOLD,
                EPS=L2NORM_EPS,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
            )
        ran = torch.tensor(sorted(ends), device=device)  # the sequences that have tokens
        dstate[indices.long()[ran]] = dh_bank[ran].to(dstate.dtype)
        _qk_reduce_kernel[(tokens, num_k_heads)](
            mixed_qkv,
            dq_part,
            dk_part,
            dqkv,
            float(scale),
            tokens,
            mixed_qkv.stride(0),
            dqkv.stride(0),
            H=num_k_heads,
            HV=hv,
            K=k_dim,
            BK=block_k,
            NV=n_v,
            USE_QK_L2NORM=bool(use_qk_l2norm),
            EPS=L2NORM_EPS,
            CUBE_SAFE_NORM=_CUBE_SAFE_NORM,
            num_warps=1,
        )
    da, db, dA_log, ddt_bias = gates_backward(a, b, A_log, dt_bias, dg_part, dbeta_part, parts=n_v)
    return dqkv, da, db, dA_log, ddt_bias, dstate


class GatedDeltaRuleFunction(torch.autograd.Function):
    """Autograd over the canonical recurrence.

    The forward is the unmodified canonical kernel (the same compiled code as the
    inference path). Replay checkpoints are generated at the start of the backward, so
    nothing but the inputs is held between forward and backward.
    """

    @staticmethod
    def forward(
        ctx,
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        cu_seqlens_device,
        boundaries,
        num_k_heads,
        scale,
        use_qk_l2norm,
        checkpoint_interval,
    ):
        out, new_state = launch_gated_delta_rule_recurrent(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            indices,
            cu_seqlens_device,
            num_k_heads=num_k_heads,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
        )
        ctx.save_for_backward(mixed_qkv, a, b, A_log, dt_bias, state, indices)
        ctx.cfg = (boundaries, num_k_heads, scale, use_qk_l2norm, checkpoint_interval)
        return out, new_state

    @staticmethod
    def backward(ctx, dout, dstate_new):
        mixed_qkv, a, b, A_log, dt_bias, state, indices = ctx.saved_tensors
        boundaries, num_k_heads, scale, use_qk_l2norm, interval = ctx.cfg
        states = ForwardStates(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            indices,
            state,
            num_k_heads=num_k_heads,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
        )
        dqkv, da, db, dA_log, ddt_bias, dstate = launch_gated_delta_rule_backward(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            dout.contiguous(),
            dstate_new,
            states,
            indices,
            boundaries,
            num_k_heads=num_k_heads,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            checkpoint_interval=interval,
        )
        return (dqkv, da, db, dA_log, ddt_bias, dstate) + (None,) * 7


class GDNGatesFunction(torch.autograd.Function):
    """Differentiable ``(g, beta)`` gates; the backward is :func:`gates_backward`."""

    @staticmethod
    def forward(ctx, a, b, A_log, dt_bias):
        from rl_engine.backends.shared.triton.linear_attn.gdn_gates import (
            gdn_gates as launch_gdn_gates,
        )

        ctx.save_for_backward(a, b, A_log, dt_bias)
        return launch_gdn_gates(a, b, A_log, dt_bias)

    @staticmethod
    def backward(ctx, dg, dbeta):
        a, b, A_log, dt_bias = ctx.saved_tensors
        da, db, dA_log, ddt_bias = gates_backward(
            a,
            b,
            A_log,
            dt_bias,
            dg.contiguous().unsqueeze(0),
            dbeta.contiguous().unsqueeze(0),
        )
        return da, db, dA_log.to(A_log.dtype), ddt_bias.to(dt_bias.dtype)


class GDNL2NormFunction(torch.autograd.Function):
    """Differentiable FP32 Q/K L2 norm; the gradient is returned in ``x``'s dtype."""

    @staticmethod
    def forward(ctx, x):
        from rl_engine.backends.shared.triton.linear_attn.gdn_gates import (
            gdn_qk_l2norm as launch_gdn_qk_l2norm,
        )

        ctx.save_for_backward(x)
        return launch_gdn_qk_l2norm(x)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return l2norm_backward(x, dy)
