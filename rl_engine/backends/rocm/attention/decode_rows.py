# SPDX-License-Identifier: Apache-2.0
"""The KV rows and index lists of a decode step's sparse attention, with fixed shapes.

Every request owns ``width`` rows of the workspace: its window rows, then its compressed entries.
No value is read on the host, so a graph can hold this launch and its check.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_row(CACHE, page_stride, slot, OUT, PAGE: tl.constexpr, FNUZ: tl.constexpr):
    """``dequantize_and_gather_k_cache`` of vLLM for one slot: 448 FP8 values in 7 blocks with a
    scale each, and 64 BF16 values. The scales of a page follow its data."""
    page = CACHE + (slot // PAGE).to(tl.int64) * page_stride
    data = page + (slot % PAGE) * 576
    scales = page + PAGE * 576 + (slot % PAGE) * 8
    for block in tl.static_range(7):
        cols = block * 64 + tl.arange(0, 64)
        codes = tl.load(data + cols)
        if FNUZ:
            values = codes.to(tl.float8e4b8, bitcast=True).to(tl.float32)
        else:
            values = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.exp2(tl.load(scales + block).to(tl.float32) - 127.0)
        tl.store(OUT + cols, (values * scale).to(tl.bfloat16))
    rope = tl.arange(0, 64)
    tl.store(OUT + 448 + rope, tl.load((data + 448).to(tl.pointer_type(tl.bfloat16)) + rope))


@triton.jit
def _is_in(PAGES, columns, page):
    """Whether a request's row of the block table has ``page``."""
    start, found = 0, False
    while (start < columns) & ~found:
        at = start + tl.arange(0, 64)
        pages = tl.load(PAGES + at, mask=at < columns, other=-1)
        found = tl.max((pages == page).to(tl.int32), axis=0) > 0
        start += 64
    return found


@triton.jit
def _rows_kernel(
    WINDOW,
    WINDOW_SLOTS,
    WINDOW_PTR,
    ENTRIES,
    ENTRY_SLOTS,
    ENTRY_PTR,
    TABLE,
    KV,
    INDICES,
    VALID,
    window_stride,
    entry_stride,
    table_stride,
    columns,
    WINDOW_PAGE: tl.constexpr,
    ENTRY_PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    FNUZ: tl.constexpr,
):
    at, request = tl.program_id(0), tl.program_id(1)
    row = request.to(tl.int64) * WIDTH + at
    first = tl.load(WINDOW_PTR + request)
    window = tl.load(WINDOW_PTR + request + 1) - first
    count = window
    if ENTRIES is not None:
        begin = tl.load(ENTRY_PTR + request)
        count += tl.load(ENTRY_PTR + request + 1) - begin
    index = -1
    if count > WIDTH:
        tl.store(VALID, False)
    elif at < window:
        slot = tl.load(WINDOW_SLOTS + first + at)
        _copy_row(WINDOW, window_stride, slot, KV + row * 512, WINDOW_PAGE, FNUZ)
        index = row.to(tl.int32)
    elif ENTRIES is not None:
        if at < count:
            slot = tl.load(ENTRY_SLOTS + begin + at - window)
            page = slot // ENTRY_PAGE  # rounds towards 0
            if (slot >= 0) & _is_in(TABLE + request * table_stride, columns, page):
                _copy_row(ENTRIES, entry_stride, slot, KV + row * 512, ENTRY_PAGE, False)
                index = row.to(tl.int32)
            else:
                tl.store(VALID, False)
    tl.store(INDICES + row, index)


def decode_rows(
    width, window, window_slots, window_ptr, entries, entry_slots, entry_ptr, table, fnuz
):
    """``(KV BF16 [requests * width, 512], indices int32 [requests, width])``.

    ``window`` and ``entries`` are vLLM's paged caches; request ``r`` attends the slots
    ``slots[ptr[r] : ptr[r + 1]]`` of each. The entries must lie in the pages ``table[r]``. In a
    layer without compressed entries, ``entries`` and ``table`` are None. ``fnuz``: the format of
    the window's FP8 codes; the entries are always OCP."""
    requests = len(window_ptr) - 1
    for cache in (window, entries):
        if cache is not None and (cache.ndim != 3 or cache.dtype != torch.uint8):
            raise ValueError("original paged FP8-DS-MLA cache is required")
    kv = torch.empty((requests * width, 512), dtype=torch.bfloat16, device=window.device)
    indices = torch.empty((requests, width), dtype=torch.int32, device=window.device)
    valid = torch.ones((), dtype=torch.bool, device=window.device)
    stride, page = (0, 1) if entries is None else (entries.stride(0), entries.shape[1])
    table_stride, columns = (0, 0) if table is None else (table.stride(0), table.shape[1])
    _rows_kernel[(width, requests)](
        window, window_slots, window_ptr, entries, entry_slots, entry_ptr, table, kv, indices,
        valid, window.stride(0), stride, table_stride, columns, WINDOW_PAGE=window.shape[1],
        ENTRY_PAGE=page, WIDTH=width, FNUZ=fnuz, num_warps=1,
    )  # fmt: skip
    torch._assert_async(valid, "a request has too many slots or one outside its block table")
    return kv, indices
