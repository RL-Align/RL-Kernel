# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Raw-bit BF16 PLE gather. Called only after host-side bounds validation."""

import triton
import triton.language as tl


@triton.jit
def _lookup(
    table,
    indices,
    output,
    count,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    INDEX_ROW: tl.constexpr,
    INDEX_COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < count
    head_row = offset // DIM
    token = head_row // HEADS
    head = head_row % HEADS
    row = tl.load(indices + token * INDEX_ROW + head * INDEX_COL, mask=valid, other=0).to(tl.int64)
    bits = tl.load(table + row * TABLE_ROW + (offset % DIM) * TABLE_COL, mask=valid, other=0)
    tl.store(output + offset, bits, mask=valid)


def launch(table, indices, output):
    count = output.numel()
    if count:
        _lookup[(triton.cdiv(count, 256),)](
            triton.reinterpret(table, tl.uint16),
            indices,
            triton.reinterpret(output, tl.uint16),
            count,
            indices.shape[1],
            table.shape[1],
            *table.stride(),
            *indices.stride(),
            BLOCK=256,
        )


@triton.jit
def _mapped_lookup(PTRS, IDS, OUT, INVALID, ROWS, SPAN, DIM: tl.constexpr, BLOCK: tl.constexpr):
    # One program per head. Clamp before even loading the pointer directory.
    i = tl.program_id(0).to(tl.int64)
    row = tl.load(IDS + i).to(tl.int64)
    valid = (row >= 0) & (row < ROWS)
    safe = tl.where(valid, row, 0)
    addr = tl.load(PTRS + safe // SPAN).to(tl.pointer_type(tl.uint16))
    col = tl.arange(0, BLOCK)
    bits = tl.load(addr + (safe % SPAN) * DIM + col, mask=valid & (col < DIM), other=0)
    tl.store(OUT + i * DIM + col, bits, mask=col < DIM)
    tl.store(INVALID + i, ~valid)


def launch_mapped(ptrs, ids, output, invalid, rows, span, width):
    _mapped_lookup[(ids.numel(),)](
        ptrs,
        ids,
        triton.reinterpret(output, tl.uint16),
        invalid,
        rows,
        span,
        width,
        triton.next_power_of_2(width),
    )
