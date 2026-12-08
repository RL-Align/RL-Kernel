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
