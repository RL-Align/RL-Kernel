# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row-independent Triton kernels for the Inkling 2 Mini MoE path (INK-56).

Every kernel uses one pinned tile configuration: no autotune, no split-K and
no configuration chosen from the row count.  The value of a routed row only
depends on that row's input and the expert weights; it does not depend on how
many rows share the expert, where the row sits inside a tile, or how large
the batch is.  EP8 training (rows spread over eight ranks) and EP1 inference
(all rows on one GPU) therefore agree bit for bit.

Weight gradients reduce over the rows of one expert in a fixed order: one
program owns one ``[BLOCK_N, BLOCK_K]`` output tile and walks that expert's
rows from first to last in ``BLOCK_R`` chunks.  No atomics, so two runs on the
same inputs give identical bits.

Kernels (TMA tensor descriptors, tcgen05/wgmma via ``tl.dot``; SM90+).
Tuned and verified on SM100 (B200).  On SM90 the same tiles run with 8 warps,
without warp specialisation, and the token gather is an ``index_select``.

* ``grouped_gemm``: ``Y[r] = X[src(r)] @ B[e(r)]`` for ``B = W^T`` (``"nk"``
  weights, the forward) or ``B = W`` (``"kn"``, the input gradient).
  Persistent and warp specialised.  A float32 ``X`` against BF16 weights is
  split into hi/mid/lo BF16 pieces (exact products, close to FP32 accuracy).
* ``softcap_swiglu`` / ``softcap_swiglu_backward``: the Inkling activation
  ``4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)`` in FP32 on the BF16 gate/up.
* ``grouped_wgrad``: ``dW[e] = dY[rows(e)]^T @ X[src(rows(e))]`` in fixed
  row order.
* ``combine_slot_rows``: ``dX[t] = sum_s dX_routed[src2dst[t, s]]`` as a left
  fold over the fixed top-k slot order (the backward of the routed gather).
"""

from __future__ import annotations

import functools
import threading
from typing import NamedTuple

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    from triton.tools.tensor_descriptor import TensorDescriptor

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only installs
    _TRITON_AVAILABLE = False

# Pinned tile configuration.  On B200 with Triton 3.7 the BF16 MMA accumulates
# K in a fixed sequential order, so other tile sizes give the same bits
# (see tests/models/inkling2/test_moe_triton.py); the values are still pinned
# so the contract does not depend on that hardware property.
BLOCK_M = 128
BLOCK_N = 256
# The hi/mid/lo split (FP32 left operand, backward only) needs three
# accumulating MMAs per step and does not fit BLOCK_N=256 in tensor memory.
# FP32 output (the router forward, N = 128) does not fit BLOCK_N=256 in SM90
# shared memory.  Both use BLOCK_N=128, chosen by dtype, never by row count.
SPLIT_BLOCK_N = 128
MIN_BLOCK_N = 32  # narrow outputs: next power of two >= N, at least this
BLOCK_K = 64
GROUP_M = 8
GEMM_NUM_WARPS = 4
# SM90 keeps the MMA accumulator in registers: with 4 warps the 128x256 tile
# spills (ptxas, sm_90a), with 8 warps it does not.  Same tiles, same K order.
SM90_NUM_WARPS = 8
GEMM_NUM_STAGES = 4
SPLIT_NUM_STAGES = 2  # three A pieces per stage (shared memory)
WGRAD_BLOCK_N = 128
WGRAD_BLOCK_K = 256
# Dense weight gradient (the router, E = 1): rows are cut into chunks of at
# least DENSE_CHUNK_ROWS (multiple of WGRAD_BLOCK_R), at most DENSE_MAX_CHUNKS
# chunks, reduced per chunk in parallel and then summed in chunk order.  Only
# as many chunks as needed to reach DENSE_TARGET_PROGRAMS programs (a constant,
# not the SM count, so the order does not depend on the GPU model): a wide
# output such as the LM head already has enough tiles and is not chunked.
DENSE_CHUNK_ROWS = 1024
DENSE_MAX_CHUNKS = 64
DENSE_TARGET_PROGRAMS = 1024
WGRAD_BLOCK_R = 32
WGRAD_NUM_WARPS = 4
WGRAD_NUM_STAGES = 4
ELEMWISE_BLOCK = 1024

ARITHMETIC_CONTRACT = (
    "inkling2-moe-triton-v2:"
    "bf16-mma-fp32-acc-sequential-k,no-splitk,no-autotune,"
    f"gemm-bm{BLOCK_M}-bn{BLOCK_N}-bk{BLOCK_K};"
    "gate_up=round-bf16,act-fp32(aten-op-order);"
    f"wgrad=fixed-row-order-br{WGRAD_BLOCK_R},"
    f"dense-chunks>={DENSE_CHUNK_ROWS}rows-to-{DENSE_TARGET_PROGRAMS}programs-in-order;"
    "fp32-out-or-split=bn128;narrow-n=bn-next-pow2>=32;split=presplit-hi-mid-lo,lo-mid-hi-order;"
    "sm90=warps8,gather-via-index_select"
)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for the Inkling 2 MoE kernels")


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _arch_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


@functools.lru_cache(maxsize=None)
def _device_info(device_index: int) -> tuple[bool, int, int]:
    """(SM100 path, SM count, GEMM warps) of one device; looked up once."""
    sm100 = _arch_major(device_index) >= 10
    return sm100, _num_sms(device_index), GEMM_NUM_WARPS if sm100 else SM90_NUM_WARPS


def _is_sm100(device: torch.device) -> bool:
    # TMA gather (``tile::gather4``) and Triton's automatic warp specialisation
    # need SM100.  On SM90 the gather becomes ``index_select`` + a plain TMA
    # load: every output row still does the same arithmetic on the same row.
    return _arch_major(device.index or 0) >= 10


def _num_warps(device: torch.device, sm100_warps: int) -> int:
    return sm100_warps if _is_sm100(device) else SM90_NUM_WARPS


def _tma_rows(t: torch.Tensor) -> bool:
    # A 2-D operand TMA can read: unit last stride, 16-byte aligned rows and
    # base.  The width may be less than the row stride (a view of a padded
    # buffer); the descriptor zero-fills past the width.
    return (
        t.ndim == 2
        and t.stride(1) == 1
        and (t.stride(0) * t.element_size()) % 16 == 0
        and t.data_ptr() % 16 == 0
    )


_BOUND = threading.local()


def _bind_cuda_context(device: torch.device) -> None:
    # The TMA descriptors are encoded with the driver API at launch, which
    # needs a current context.  An autograd worker thread has none until a
    # runtime call or a first module load binds the primary context (seen:
    # "Failed to create tensor map descriptor: invalid device context" when
    # the backward kernels were already loaded by another thread).  A stream
    # query binds it without waiting for the GPU; once per thread and device
    # is enough.  It is not allowed while a CUDA graph is being captured; the
    # capturing thread has a context anyway.
    index = device.index or 0
    bound = getattr(_BOUND, "devices", None)
    if bound is None:
        bound = _BOUND.devices = set()
    if index in bound or torch.cuda.is_current_stream_capturing():
        return
    torch.cuda.current_stream(device).query()
    bound.add(index)


if _TRITON_AVAILABLE:

    @triton.jit
    def _tile_ids(tile, num_blocks, N, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
        # Grouped launch order for L2 reuse.  It changes only which program
        # owns which tile, never the arithmetic inside a tile.
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = tile // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size = tl.minimum(num_blocks - first_m, GROUP_M)
        pid_m = first_m + (tile % num_pid_in_group) % group_size
        pid_n = (tile % num_pid_in_group) // group_size
        return pid_m, pid_n

    @triton.jit
    def _split3_rowblock_kernel(
        X,
        Out,
        Xr,
        Rep,
        rows,
        cols,
        k_cols,
        stride_x,
        stride_o,
        stride_xr,
        stride_rep,
        BLOCK_R: tl.constexpr,
        BLOCK: tl.constexpr,
        K_BLOCK: tl.constexpr,
    ):
        # Row-block layout for the weight gradient: original rows r0..r0+BR of
        # dY become three consecutive BR-row blocks [lo; mid; hi] of ``Out`` and
        # the matching X rows are repeated three times in ``Rep``.  The plain
        # BF16 weight-gradient loop then accumulates lo, mid, hi per BR rows,
        # the same order as three MMAs on in-register pieces.  Rows past the
        # end are zero.
        row = tl.program_id(0)
        block = row // BLOCK_R
        lane = row % BLOCK_R
        base = block.to(tl.int64) * 3 * BLOCK_R + lane
        valid = row < rows
        for c0 in range(0, cols, BLOCK):
            offs = c0 + tl.arange(0, BLOCK)
            mask = offs < cols
            a = tl.load(X + row.to(tl.int64) * stride_x + offs, mask=mask & valid, other=0.0)
            hi = a.to(tl.bfloat16)
            rem = a - hi.to(tl.float32)
            mid = rem.to(tl.bfloat16)
            lo = (rem - mid.to(tl.float32)).to(tl.bfloat16)
            tl.store(Out + base * stride_o + offs, lo, mask=mask)
            tl.store(Out + (base + BLOCK_R) * stride_o + offs, mid, mask=mask)
            tl.store(Out + (base + 2 * BLOCK_R) * stride_o + offs, hi, mask=mask)
        for c0 in range(0, k_cols, K_BLOCK):
            offs = c0 + tl.arange(0, K_BLOCK)
            mask = offs < k_cols
            v = tl.load(Xr + row.to(tl.int64) * stride_xr + offs, mask=mask & valid, other=0.0)
            for j in tl.static_range(3):
                tl.store(Rep + (base + j * BLOCK_R) * stride_rep + offs, v, mask=mask)

    @triton.jit
    def _split3_kernel(X, Hi, Mid, Lo, cols, stride_x, stride_p, BLOCK: tl.constexpr):
        # FP32 -> hi + mid + lo BF16 pieces (round to nearest each time).  Each
        # BF16*BF16 product is exact in FP32, so three MMAs on the pieces keep
        # close to FP32 accuracy (TorchTitan HiMidLoLinear "hi_mid_lo").
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < cols
        a = tl.load(X + row * stride_x + offs, mask=mask, other=0.0)
        hi = a.to(tl.bfloat16)
        rem = a - hi.to(tl.float32)
        mid = rem.to(tl.bfloat16)
        lo = (rem - mid.to(tl.float32)).to(tl.bfloat16)
        tl.store(Hi + row * stride_p + offs, hi, mask=mask)
        tl.store(Mid + row * stride_p + offs, mid, mask=mask)
        tl.store(Lo + row * stride_p + offs, lo, mask=mask)

    @triton.jit
    def _grouped_gemm_kernel(
        XD,
        XD_MID,
        XD_LO,
        RowIdx,
        WD,
        Y,
        Sched,
        num_blocks,
        num_rows,
        N,
        K,
        stride_yr,
        DENSE: tl.constexpr,
        HAS_ROW_IDX: tl.constexpr,
        B_NK: tl.constexpr,
        SPLIT_A: tl.constexpr,
        WARP_SPEC: tl.constexpr,
        NUM_SMS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # Persistent over the valid (row block, column block) tiles.
        if DENSE:
            total_blocks = tl.cdiv(num_rows, BLOCK_M)
        else:
            total_blocks = tl.load(Sched + 3 * num_blocks)
        num_tiles = total_blocks * tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        for tile in tl.range(
            tl.program_id(0), num_tiles, NUM_SMS, flatten=True, warp_specialize=WARP_SPEC
        ):
            pid_m, pid_n = _tile_ids(tile, total_blocks, N, BLOCK_N, GROUP_M)
            if DENSE:
                expert = 0
                row_start = pid_m * BLOCK_M
                row_end = tl.minimum(row_start + BLOCK_M, num_rows)
            else:
                expert = tl.load(Sched + pid_m)
                row_start = tl.load(Sched + num_blocks + pid_m)
                row_end = tl.load(Sched + 2 * num_blocks + pid_m)
            rows = row_start + tl.arange(0, BLOCK_M)
            row_mask = rows < row_end
            if HAS_ROW_IDX:
                # Padding lanes re-read the block's first row; never stored.
                src_rows = tl.load(RowIdx + tl.where(row_mask, rows, row_start))
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for ki in range(k_tiles):
                k0 = ki * BLOCK_K
                if HAS_ROW_IDX:
                    a = XD.gather(src_rows, k0)
                else:
                    # Rows past the block belong to another expert or lie past
                    # the end (zero filled); their outputs are never stored.
                    a = XD.load([row_start, k0])
                # 3-D weight descriptors: out-of-range N/K reads are zero
                # filled per expert, never taken from the next expert.
                if B_NK:
                    b = WD.load([expert, pid_n * BLOCK_N, k0]).reshape(BLOCK_N, BLOCK_K).T
                else:
                    b = WD.load([expert, k0, pid_n * BLOCK_N]).reshape(BLOCK_K, BLOCK_N)
                if SPLIT_A:
                    # XD holds the hi piece; accumulate lo, mid, hi in order.
                    acc = tl.dot(XD_LO.load([row_start, k0]), b, acc)
                    acc = tl.dot(XD_MID.load([row_start, k0]), b, acc)
                acc = tl.dot(a, b, acc)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            y_ptrs = Y + rows.to(tl.int64)[:, None] * stride_yr + offs_n[None, :]
            tl.store(
                y_ptrs,
                acc.to(Y.dtype.element_ty),
                mask=row_mask[:, None] & (offs_n < N)[None, :],
            )

    @triton.jit
    def _softcap_swiglu(g, u, inv_gate_cap, gate_cap, inv_up_cap, up_cap):
        # Same operation sequence as the PyTorch reference
        #   cap * tanh(x / cap), sigmoid(g)
        # where ATen evaluates ``x / python_scalar`` as ``x * float32(1 / cap)``
        # and ``sigmoid(g)`` as ``1 / (1 + exp(-g))`` with IEEE division.
        capped_gate = gate_cap * libdevice.tanh(g * inv_gate_cap)
        sig = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
        capped_up = up_cap * libdevice.tanh(u * inv_up_cap)
        return capped_gate * sig * capped_up

    @triton.jit
    def _softcap_swiglu_kernel(
        Pre,
        H,
        R,
        F,
        stride_pr,
        stride_hr,
        gate_col_step,
        up_col_offset,
        inv_gate_cap,
        gate_cap,
        inv_up_cap,
        up_cap,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < tl.to_tensor(R).to(tl.int64) * F  # int64: passes 2**31 at 233017 tokens
        row = offs // F
        col = offs % F
        gate_col = col * gate_col_step
        g = tl.load(Pre + row * stride_pr + gate_col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Pre + row * stride_pr + up_col_offset + gate_col, mask=mask, other=0.0)
        h = _softcap_swiglu(g, u.to(tl.float32), inv_gate_cap, gate_cap, inv_up_cap, up_cap)
        tl.store(H + row * stride_hr + col, h.to(H.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcap_swiglu_backward_kernel(
        DH,
        Pre,
        DPre,
        R,
        F,
        stride_dhr,
        stride_pr,
        gate_col_step,
        up_col_offset,
        inv_gate_cap,
        gate_cap,
        inv_up_cap,
        up_cap,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < tl.to_tensor(R).to(tl.int64) * F  # int64: passes 2**31 at 233017 tokens
        row = offs // F
        col = offs % F
        gate_col = col * gate_col_step
        up_col = up_col_offset + gate_col
        dh = tl.load(DH + row * stride_dhr + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(Pre + row * stride_pr + gate_col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Pre + row * stride_pr + up_col, mask=mask, other=0.0).to(tl.float32)
        tg = libdevice.tanh(g * inv_gate_cap)
        tu = libdevice.tanh(u * inv_up_cap)
        capped_gate = gate_cap * tg
        capped_up = up_cap * tu
        sig = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
        # d/dx [cap * tanh(x / cap)] = 1 - tanh^2 ; d/dg sigmoid = s (1 - s)
        dg = dh * capped_up * ((1.0 - tg * tg) * sig + capped_gate * sig * (1.0 - sig))
        du = dh * capped_gate * sig * (1.0 - tu * tu)
        tl.store(DPre + row * stride_pr + gate_col, dg.to(DPre.dtype.element_ty), mask=mask)
        tl.store(DPre + row * stride_pr + up_col, du.to(DPre.dtype.element_ty), mask=mask)

    @triton.jit
    def _grouped_wgrad_kernel(
        DYD,
        XD,
        RowIdx,
        DW,
        Offsets,
        num_rows,
        chunk_rows,
        N,
        K,
        stride_dwe,
        stride_dwn,
        DENSE: tl.constexpr,
        HAS_ROW_IDX: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        expert = tl.program_id(1)
        num_pid_k = tl.cdiv(K, BLOCK_K)
        pid_n = tl.program_id(0) // num_pid_k
        pid_k = tl.program_id(0) % num_pid_k
        if DENSE:
            # One fixed chunk of rows per program; the chunks are summed in
            # order afterwards (``_sum_chunks_kernel``).
            row_start = expert * chunk_rows
            row_end = tl.minimum(row_start + chunk_rows, num_rows)
        else:
            row_start = tl.load(Offsets + expert)
            row_end = tl.load(Offsets + expert + 1)
        n0 = pid_n * BLOCK_N
        k0 = pid_k * BLOCK_K
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        # Fixed order: the expert's full BLOCK_R chunks first to last, then the
        # partial tail chunk (rows past the expert are zeroed in dY).
        full_chunks = (row_end - row_start) // BLOCK_R
        for i in range(full_chunks):
            r0 = row_start + i * BLOCK_R
            dy = DYD.load([r0, n0])
            if HAS_ROW_IDX:
                x = XD.gather(tl.load(RowIdx + r0 + tl.arange(0, BLOCK_R)), k0)
            else:
                x = XD.load([r0, k0])
            acc = tl.dot(dy.T, x, acc)
        tail = row_start + full_chunks * BLOCK_R
        if tail < row_end:
            rows = tail + tl.arange(0, BLOCK_R)
            r_mask = rows < row_end
            dy = DYD.load([tail, n0])
            dy = tl.where(r_mask[:, None], dy, 0.0)
            if HAS_ROW_IDX:
                x = XD.gather(tl.load(RowIdx + tl.where(r_mask, rows, tail)), k0)
            else:
                x = XD.load([tail, k0])
            acc = tl.dot(dy.T, x, acc)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k = k0 + tl.arange(0, BLOCK_K)
        dw_ptrs = (
            DW
            + expert.to(tl.int64) * stride_dwe
            + offs_n.to(tl.int64)[:, None] * stride_dwn
            + offs_k[None, :]
        )
        tl.store(
            dw_ptrs,
            acc.to(DW.dtype.element_ty),
            mask=(offs_n < N)[:, None] & (offs_k < K)[None, :],
        )

    @triton.jit
    def _sum_chunks_kernel(Partials, Out, num_chunks, numel, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for chunk in range(num_chunks):  # fixed left fold over the row chunks
            acc = acc + tl.load(Partials + chunk * numel + offs, mask=mask, other=0.0)
        tl.store(Out + offs, acc.to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _block_schedule_kernel(
        Offsets,
        Sched,
        num_experts,
        max_blocks,
        BLOCK_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        # Program e < E writes expert e's row blocks; program E writes the
        # valid block count and pads the tail.
        expert = tl.program_id(0)
        idx = tl.arange(0, BLOCK_E)
        lo = tl.load(Offsets + idx, mask=idx < num_experts, other=0)
        hi = tl.load(Offsets + idx + 1, mask=idx < num_experts, other=0)
        blocks = (hi - lo + BLOCK_M - 1) // BLOCK_M
        block_end = tl.cumsum(blocks, 0)
        total = tl.sum(blocks, 0)
        if expert < num_experts:
            mine = idx == expert
            count = tl.sum(tl.where(mine, blocks, 0), 0)
            first = tl.sum(tl.where(mine, block_end - blocks, 0), 0)
            start = tl.load(Offsets + expert)
            stop = tl.load(Offsets + expert + 1)
            for b in range(0, count):
                row_start = start + b * BLOCK_M
                tl.store(Sched + first + b, expert)
                tl.store(Sched + max_blocks + first + b, row_start)
                tl.store(Sched + 2 * max_blocks + first + b, tl.minimum(row_start + BLOCK_M, stop))
        else:
            tl.store(Sched + 3 * max_blocks, total)
            for b0 in range(total, max_blocks, BLOCK_E):
                pos = b0 + idx
                pmask = pos < max_blocks
                zero = tl.zeros((BLOCK_E,), dtype=tl.int32)
                tl.store(Sched + pos, zero, mask=pmask)
                tl.store(Sched + max_blocks + pos, zero, mask=pmask)
                tl.store(Sched + 2 * max_blocks + pos, zero, mask=pmask)

    @triton.jit
    def _combine_slot_rows_kernel(
        Src,
        Src2Dst,
        Out,
        D,
        stride_sr,
        stride_or,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for slot in tl.static_range(TOP_K):
            row = tl.load(Src2Dst + token * TOP_K + slot).to(tl.int64)
            acc = acc + tl.load(Src + row * stride_sr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out + token * stride_or + offs, acc.to(Out.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Host-side launch helpers.  None of them synchronises with the device, so
# they can be captured in a CUDA graph once the shapes are fixed.
# ---------------------------------------------------------------------------


def block_schedule(expert_offsets: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Row-block schedule for ``expert_offsets`` ``[E + 1]`` (int32).

    Returns int32 ``[3 * max_blocks + 1]``: ``expert``, ``row_start`` and
    ``row_end`` of each ``BLOCK_M`` row block (valid blocks first, padding
    after), then the number of valid blocks.  ``max_blocks =
    ceil(num_rows / BLOCK_M) + E`` is a host-side upper bound.
    """
    _require_triton()
    num_experts = expert_offsets.numel() - 1
    max_blocks = triton.cdiv(num_rows, BLOCK_M) + num_experts
    sched = torch.empty(3 * max_blocks + 1, device=expert_offsets.device, dtype=torch.int32)
    _block_schedule_kernel[(num_experts + 1,)](
        expert_offsets,
        sched,
        num_experts,
        max_blocks,
        BLOCK_M=BLOCK_M,
        BLOCK_E=max(16, triton.next_power_of_2(num_experts)),
    )
    return sched


def _block_n(n_size: int, narrow_dtype: bool) -> int:
    """Output tile width: a property of the weight (N) and dtype, never of the rows.

    BLOCK_N (or SPLIT_BLOCK_N for FP32 output / the hi/mid/lo split), shrunk to
    the smallest power of two >= N, at least MIN_BLOCK_N, for narrow layers
    (the sink projection, N = 24, would otherwise waste 90% of a 256 tile).
    """
    block_n = SPLIT_BLOCK_N if narrow_dtype else BLOCK_N
    return max(MIN_BLOCK_N, min(block_n, triton.next_power_of_2(n_size)))


def _gemm_stages(block_n: int, sm100: bool = True, fp32_out: bool = False) -> int:
    # Narrower B tiles leave shared memory for a deeper TMA pipeline (stages
    # never change the arithmetic, only how far loads run ahead).  FP32 output
    # with an unaligned row stride, and SM90 at 128, need a larger epilogue
    # buffer (262 KB at 6 stages), so they keep 4.
    if block_n >= BLOCK_N or fp32_out:
        return GEMM_NUM_STAGES
    if block_n >= 128:
        return 6 if sm100 else GEMM_NUM_STAGES
    return 8


class GemmTile(NamedTuple):
    """Tile of a dense SM100 GEMM; there it changes speed, not bits."""

    rows: int
    cols: int
    k: int
    stages: int


def _schedule_blocks(schedule: torch.Tensor) -> int:
    return (schedule.numel() - 1) // 3


def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    schedule: torch.Tensor | None,
    num_rows: int,
    *,
    weight_layout: str = "nk",
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    tile: GemmTile | None = None,
    _trusted: bool = False,
) -> torch.Tensor:
    """Grouped GEMM over expert row blocks.

    ``weight_layout="nk"``: ``weight`` is ``[E, N, K]`` and
    ``Y[r] = X[src(r)] @ weight[e(r)]^T`` (the forward projection).
    ``weight_layout="kn"``: ``weight`` is ``[E, K, N]`` and
    ``Y[r] = X[src(r)] @ weight[e(r)]`` (the input gradient).
    ``src(r) = row_index[r]`` when given (fused gather), else ``r``.
    ``schedule=None`` means one dense group (expert 0) over all rows.
    A float32 ``x`` against BF16/FP16 weights uses the hi/mid/lo split.
    ``tile`` replaces the pinned tile of a dense SM100 GEMM (same bits there).
    """
    _require_triton()
    if not _trusted and (weight.ndim != 3 or not weight.is_contiguous() or not _tma_rows(x)):
        raise ValueError("grouped_gemm needs a TMA-ready 2-D x and a contiguous 3-D weight")
    split = x.dtype == torch.float32 and weight.dtype != torch.float32
    out_dtype = out_dtype or weight.dtype
    if weight_layout == "nk":
        _, n_size, k_size = weight.shape
    elif weight_layout == "kn":
        _, k_size, n_size = weight.shape
    else:
        raise ValueError(f"unknown weight_layout {weight_layout!r}")
    block_n = _block_n(n_size, split or out_dtype == torch.float32)
    block_m, block_k = BLOCK_M, BLOCK_K
    if tile is not None:
        if schedule is not None or split or not _is_sm100(x.device):
            raise ValueError("a custom tile needs a dense SM100 GEMM without the split")
        block_m, block_n, block_k = tile.rows, tile.cols, tile.k
    w_block = [1, block_n, block_k] if weight_layout == "nk" else [1, block_k, block_n]
    if x.shape[1] != k_size:
        raise ValueError("x width does not match the weight reduction dimension")
    if not split and x.dtype != weight.dtype:
        raise TypeError("grouped_gemm operands must share dtype (or FP32 x with BF16 W)")
    device = x.device
    out = torch.empty((num_rows, n_size), device=device, dtype=out_dtype)
    if num_rows == 0:
        return out
    dense = schedule is None
    sm100, num_sms, warps = _device_info(device.index or 0)
    if row_index is not None and not sm100:
        x = x.index_select(0, row_index)
        row_index = None
    if split and row_index is not None:
        raise ValueError("the hi/mid/lo split path takes rows in order (no gather)")
    pieces = split3(x) if split else (x,)
    _bind_cuda_context(device)
    if row_index is not None:
        x_descs = [TensorDescriptor.from_tensor(x, [1, BLOCK_K])]
    else:
        x_descs = [TensorDescriptor.from_tensor(p, [block_m, block_k]) for p in pieces]
    x_descs += [x_descs[0]] * (3 - len(x_descs))
    w_desc = TensorDescriptor.from_tensor(weight, w_block)
    _grouped_gemm_kernel[(num_sms,)](
        *x_descs,
        row_index if row_index is not None else out,
        w_desc,
        out,
        out if schedule is None else schedule,
        0 if schedule is None else _schedule_blocks(schedule),
        num_rows,
        n_size,
        k_size,
        out.stride(0),
        DENSE=dense,
        HAS_ROW_IDX=row_index is not None,
        B_NK=weight_layout == "nk",
        SPLIT_A=split,
        WARP_SPEC=sm100,
        NUM_SMS=num_sms,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=GROUP_M,
        num_warps=warps,
        num_stages=(
            tile.stages
            if tile is not None
            else (
                SPLIT_NUM_STAGES
                if split
                else _gemm_stages(block_n, sm100, out_dtype == torch.float32)
            )
        ),
    )
    return out


def _split3_rowblocks(dy: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``dY`` FP32 ``[T, N]`` -> BF16 ``[3 * T_pad, N]`` row blocks; ``X`` repeated alike."""
    rows, cols = dy.shape
    k_cols = x.shape[1]
    blocks = triton.cdiv(rows, WGRAD_BLOCK_R)
    stride_o = -(-cols // 8) * 8
    stride_rep = -(-k_cols // 8) * 8
    out = torch.empty(
        (3 * blocks * WGRAD_BLOCK_R, stride_o), device=dy.device, dtype=torch.bfloat16
    )
    rep = torch.empty((3 * blocks * WGRAD_BLOCK_R, stride_rep), device=x.device, dtype=x.dtype)
    _split3_rowblock_kernel[(blocks * WGRAD_BLOCK_R,)](
        dy, out, x, rep, rows, cols, k_cols, dy.stride(0), stride_o, x.stride(0), stride_rep,
        BLOCK_R=WGRAD_BLOCK_R, BLOCK=1024, K_BLOCK=1024, num_warps=4,
    )  # fmt: skip
    return out[:, :cols], rep[:, :k_cols]


def split3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 ``[R, C]`` -> BF16 ``(hi, mid, lo)`` with ``hi + mid + lo`` ~= ``x``.

    The pieces are views of buffers with 16-byte aligned rows (TMA-ready).
    """
    rows, cols = x.shape
    stride = -(-cols // 8) * 8
    buffer = torch.empty((3, rows, stride), device=x.device, dtype=torch.bfloat16)
    pieces = (buffer[0, :, :cols], buffer[1, :, :cols], buffer[2, :, :cols])
    if rows and cols:
        block = min(1024, triton.next_power_of_2(cols))
        _split3_kernel[(rows, triton.cdiv(cols, block))](
            x, *pieces, cols, x.stride(0), stride, BLOCK=block, num_warps=4
        )
    return pieces


def _cap_args(gate_cap: float, up_cap: float) -> tuple[float, float, float, float]:
    # ATen evaluates ``x / python_scalar`` as ``x * float32(1 / scalar)``.
    one = torch.tensor(1.0, dtype=torch.float32)
    inv_gate = one / torch.tensor(gate_cap, dtype=torch.float32)
    inv_up = one / torch.tensor(up_cap, dtype=torch.float32)
    return float(inv_gate), float(gate_cap), float(inv_up), float(up_cap)


def softcap_swiglu(
    pre: torch.Tensor,
    *,
    intermediate: int,
    gate_col_step: int,
    up_col_offset: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """``[R, 2F]`` BF16 gate/up -> ``[R, F]`` hidden.

    Gate column ``f * gate_col_step``; up column ``up_col_offset + f * gate_col_step``.
    """
    _require_triton()
    rows = pre.shape[0]
    hidden = torch.empty((rows, intermediate), device=pre.device, dtype=pre.dtype)
    if rows == 0:
        return hidden
    inv_g, cap_g, inv_u, cap_u = _cap_args(gate_cap, up_cap)
    _softcap_swiglu_kernel[(triton.cdiv(rows * intermediate, ELEMWISE_BLOCK),)](
        pre,
        hidden,
        rows,
        intermediate,
        pre.stride(0),
        hidden.stride(0),
        gate_col_step,
        up_col_offset,
        inv_g,
        cap_g,
        inv_u,
        cap_u,
        BLOCK=ELEMWISE_BLOCK,
        num_warps=4,
    )
    return hidden


def softcap_swiglu_backward(
    d_hidden: torch.Tensor,
    pre: torch.Tensor,
    *,
    intermediate: int,
    gate_col_step: int,
    up_col_offset: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Return ``d_pre [R, 2F]`` (same column order as ``pre``)."""
    _require_triton()
    rows = d_hidden.shape[0]
    d_pre = torch.empty_like(pre)
    if rows == 0:
        return d_pre
    inv_g, cap_g, inv_u, cap_u = _cap_args(gate_cap, up_cap)
    _softcap_swiglu_backward_kernel[(triton.cdiv(rows * intermediate, ELEMWISE_BLOCK),)](
        d_hidden,
        pre,
        d_pre,
        rows,
        intermediate,
        d_hidden.stride(0),
        pre.stride(0),
        gate_col_step,
        up_col_offset,
        inv_g,
        cap_g,
        inv_u,
        cap_u,
        BLOCK=ELEMWISE_BLOCK,
        num_warps=4,
    )
    return d_pre


def grouped_wgrad(
    dy: torch.Tensor,
    x: torch.Tensor,
    expert_offsets: torch.Tensor | None,
    *,
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``dW[e] = dY[rows(e)]^T @ X[src(rows(e))]`` -> ``[E, N, K]`` in fixed row order.

    ``expert_offsets=None`` means one dense group over all rows (``E = 1``):
    the rows are cut into fixed chunks (see ``DENSE_CHUNK_ROWS``), each chunk
    is reduced in row order, and the FP32 chunk results are summed in chunk
    order.  The order depends only on the row count, so it is reproducible.
    A float32 ``dy`` against BF16/FP16 ``x`` uses the hi/mid/lo split.
    """
    _require_triton()
    if not _tma_rows(dy) or not _tma_rows(x):
        raise ValueError("grouped_wgrad needs TMA-ready 2-D operands")
    dense = expert_offsets is None
    num_experts = 1 if expert_offsets is None else expert_offsets.numel() - 1
    num_rows = dy.shape[0]
    n_size = dy.shape[1]
    k_size = x.shape[1]
    dw = torch.empty((num_experts, n_size, k_size), device=dy.device, dtype=out_dtype)
    if num_experts == 0:
        return dw
    if num_rows == 0:
        return dw.zero_()
    split = dy.dtype == torch.float32 and x.dtype != torch.float32
    if split and not dense:
        raise ValueError("the hi/mid/lo weight gradient is only supported for one dense group")
    if row_index is not None and not _is_sm100(x.device):
        x = x.index_select(0, row_index)
        row_index = None
    block_k = WGRAD_BLOCK_K
    chunk_rows = num_rows
    num_programs_e = num_experts
    target = dw
    if dense:
        tiles = triton.cdiv(n_size, WGRAD_BLOCK_N) * triton.cdiv(k_size, block_k)
        chunks = min(
            triton.cdiv(num_rows, DENSE_CHUNK_ROWS),
            DENSE_MAX_CHUNKS,
            triton.cdiv(DENSE_TARGET_PROGRAMS, tiles),
        )
        chunk_rows = triton.cdiv(triton.cdiv(num_rows, chunks), WGRAD_BLOCK_R) * WGRAD_BLOCK_R
        num_programs_e = triton.cdiv(num_rows, chunk_rows)
        if num_programs_e > 1:
            target = torch.empty(
                (num_programs_e, n_size, k_size), device=dy.device, dtype=torch.float32
            )
    kernel_rows = num_rows
    if split:
        dy, x = _split3_rowblocks(dy, x)
        kernel_rows = dy.shape[0]
        chunk_rows *= 3  # same chunk boundaries in original rows
    _bind_cuda_context(dy.device)
    dy_desc = TensorDescriptor.from_tensor(dy, [WGRAD_BLOCK_R, WGRAD_BLOCK_N])
    if row_index is not None:
        x_desc = TensorDescriptor.from_tensor(x, [1, block_k])
    else:
        x_desc = TensorDescriptor.from_tensor(x, [WGRAD_BLOCK_R, block_k])
    grid = (
        triton.cdiv(n_size, WGRAD_BLOCK_N) * triton.cdiv(k_size, block_k),
        num_programs_e,
    )
    _grouped_wgrad_kernel[grid](
        dy_desc,
        x_desc,
        row_index if row_index is not None else target,
        target,
        target if dense else expert_offsets,
        kernel_rows,
        chunk_rows,
        n_size,
        k_size,
        target.stride(0),
        target.stride(1),
        DENSE=dense,
        HAS_ROW_IDX=row_index is not None,
        BLOCK_N=WGRAD_BLOCK_N,
        BLOCK_K=block_k,
        BLOCK_R=WGRAD_BLOCK_R,
        num_warps=_num_warps(dy.device, WGRAD_NUM_WARPS),
        num_stages=WGRAD_NUM_STAGES,
    )
    if target is not dw:
        numel = n_size * k_size
        _sum_chunks_kernel[(triton.cdiv(numel, ELEMWISE_BLOCK),)](
            target, dw, num_programs_e, numel, BLOCK=ELEMWISE_BLOCK, num_warps=4
        )
    return dw


def combine_slot_rows(
    routed: torch.Tensor, source_to_routed: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """``out[t] = sum_{s=0..K-1} routed[source_to_routed[t, s]]``, FP32 left fold."""
    _require_triton()
    tokens, top_k = source_to_routed.shape
    width = routed.shape[1]
    out = torch.empty((tokens, width), device=routed.device, dtype=out_dtype)
    if tokens == 0:
        return out
    block_d = min(1024, triton.next_power_of_2(width))
    _combine_slot_rows_kernel[(tokens, triton.cdiv(width, block_d))](
        routed,
        source_to_routed,
        out,
        width,
        routed.stride(0),
        out.stride(0),
        TOP_K=top_k,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out
