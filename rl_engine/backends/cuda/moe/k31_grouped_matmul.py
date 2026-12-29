# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed-order BF16 grouped projections over bounded MXFP4 decode scratch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.mxfp4_weight import MXFP4ContractError

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None  # type: ignore[assignment]


# The reduction tile and program shape are independent of expert population,
# microbatch size and EP layout. No autotuning or split-K.
BLOCK_M, BLOCK_N, BLOCK_K = 128, 256, 64
WINDOW = 16
WARPS, STAGES = 8, 3


if triton is not None:

    @triton.jit
    def _assign_tiles(
        Offsets,
        Active,
        Tiles,
        capacity,
        E: tl.constexpr,
        BLOCK: tl.constexpr,
        BM: tl.constexpr,
    ):
        # At most 896 experts. Two integer scans give disjoint output
        # ranges for the active IDs and for each expert's row tiles.
        expert = tl.arange(0, BLOCK)
        begin = tl.load(Offsets + expert, expert < E, other=0)
        end = tl.load(Offsets + expert + 1, expert < E, other=0)
        length = end - begin
        live = (length > 0).to(tl.int32)
        slot = tl.cumsum(live, axis=0) - 1
        tl.store(Active + slot, expert, live != 0)
        count = (length // BM) + ((length % BM) != 0).to(tl.int32)
        first = tl.cumsum(count, axis=0) - count
        for part in range(tl.max(count, axis=0)):
            tile = first + part
            tl.store(Tiles + tile, slot, part < count)
            tl.store(Tiles + capacity + tile, begin + part * BM, part < count)
            tl.store(Tiles + 2 * capacity + tile, end, part < count)

    @triton.jit
    def _grouped_dot(
        X,
        W,
        Y,
        Tiles,
        capacity,
        first,
        count,
        N: tl.constexpr,
        K: tl.constexpr,
        DX: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        slot = tl.load(Tiles + tile) - first
        if (slot < 0) | (slot >= count):
            return
        start = tl.load(Tiles + capacity + tile).to(tl.int64)
        end = tl.load(Tiles + 2 * capacity + tile)
        row = start + tl.arange(0, BM)
        col = (pid % (N // BN)) * BN + tl.arange(0, BN)
        inner = tl.arange(0, BK)
        lhs = X + row[:, None] * K + inner[None, :]
        bank = W + slot.to(tl.int64) * (N * K)
        if DX:
            rhs = bank + inner[:, None] * N + col[None, :]
        else:
            rhs = bank + col[:, None] * K + inner[None, :]

        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(K // BK):
            a = tl.load(lhs, row[:, None] < end, other=0)
            b = tl.load(rhs)
            if DX:
                acc = tl.dot(a, b, acc)
                rhs += BK * N
            else:
                acc = tl.dot(a, tl.trans(b), acc)
                rhs += BK
            lhs += BK
        tl.store(Y + row[:, None] * N + col[None, :], acc, row[:, None] < end)

    @triton.jit
    def _expand_mxfp8(Codes, Scales, Out, size, BLOCK: tl.constexpr):
        # The E4M3 bytes come from the shared block-32 activation quantizer.
        # E8M0 zero denotes 2^-127, a subnormal, not an FP32 zero exponent.
        group = tl.program_id(0).to(tl.int64) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
        index = group[:, None] * 32 + tl.arange(0, 32)[None, :]
        code = tl.load(Codes + index, index < size, other=0)
        exp = tl.load(Scales + group, group < size // 32, other=127).to(tl.int32)
        scale = tl.where(exp == 0, 0x00400000, exp << 23).to(tl.float32, bitcast=True)
        v = code.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        tl.store(Out + index, v * scale[:, None], index < size)


def quantized_input(x: Tensor) -> Tensor:
    if not x.numel():
        return x
    codes, scales, flag = _C.mxfp8_act_quant_forward(x, True)
    torch._assert_async(flag.eq(0).all(), "non-finite K31 MXFP8 input")
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _expand_mxfp8[(triton.cdiv(x.numel(), 1024),)](codes, scales, out, x.numel(), 1024)
    return out


def tile_capacity(rows: int, experts: int) -> int:
    """Sum ceil(m_i / BM) is bounded by the row count and ceil(M / BM) + E - 1."""
    return min(rows, (rows + BLOCK_M - 1) // BLOCK_M + experts - 1)


@dataclass(frozen=True)
class GroupedRows:
    active: Tensor
    tiles: Tensor

    @classmethod
    def from_offsets(cls, offsets: Tensor, rows: int) -> GroupedRows:
        """Materialize a device snapshot from validated offsets, reusable by both VJPs."""
        if triton is None:
            raise MXFP4ContractError("K31 grouped GEMM requires Triton")
        experts = len(offsets) - 1
        capacity = tile_capacity(rows, experts)
        # Sentinel E skips the decode. A negative slot skips the GEMM.
        active = offsets.new_full((min(rows, experts),), experts)
        tiles = offsets.new_full((3, capacity), -1)
        if rows:
            with torch.cuda.device(offsets.device):
                _assign_tiles[(1,)](
                    offsets.resolve_neg().contiguous(),
                    active,
                    tiles,
                    capacity,
                    experts,
                    triton.next_power_of_2(experts),
                    BLOCK_M,
                )
        return cls(active, tiles)


def grouped_dot(
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    plan: GroupedRows,
    *,
    dx: bool = False,
    fp32: bool = False,
) -> Tensor:
    """Decode only the selected experts and reuse the same scratch across windows."""
    if triton is None:
        raise MXFP4ContractError("K31 grouped GEMM requires Triton")
    _, n, half_k = codes.shape
    k = 2 * half_k
    if dx:
        n, k = k, n
    if x.shape[1] != k or n % BLOCK_N or k % BLOCK_K:
        raise MXFP4ContractError("invalid K31 grouped GEMM shape")
    y = x.new_empty((len(x), n), dtype=torch.float32 if fp32 else torch.bfloat16)
    if not len(x):
        return y
    width = min(WINDOW, len(plan.active))
    scratch = x.new_empty((width, codes.shape[1], 2 * half_k))
    capacity = plan.tiles.shape[1]
    grid = (capacity * (n // BLOCK_N),)
    with torch.cuda.device(x.device):
        for first in range(0, len(plan.active), width):
            selected = plan.active[first : first + width]
            _C.k31_mxfp4_dequant_selected(codes, scales, selected, scratch[: len(selected)])
            _grouped_dot[grid](
                x,
                scratch,
                y,
                plan.tiles,
                capacity,
                first,
                len(selected),
                n,
                k,
                dx,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                num_warps=WARPS,
                num_stages=STAGES,
            )
    return y
