# SPDX-License-Identifier: Apache-2.0
"""Static expert transport. Move opaque bytes directly between slots and contiguous fields."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_field(src, dst, N: tl.constexpr, BLOCK: tl.constexpr, PACK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    if PACK:
        tl.store(dst + col, tl.load(src + col, col < N, 0), col < N)
    else:
        tl.store(src + col, tl.load(dst + col, col < N, 0), col < N)


@triton.jit
def _transfer(
    C,
    S,
    P,
    U,
    Token,
    Slots,
    Buffer,
    CAP: tl.constexpr,
    STRIDE: tl.constexpr,
    HEADER: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    PACK: tl.constexpr,
    GATHER: tl.constexpr,
    BH: tl.constexpr,
    BR: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    # A slot can fit in int32 even when its byte offset exceeds 2 GiB.
    slot = tl.load(Slots + i).to(tl.int64)
    base = Buffer + (slot // CAP) * STRIDE + HEADER + (slot % CAP) * (H + H // 32 + 4 + R)
    _copy_field(C + i * H, base, H, BH, PACK)
    _copy_field(S + i * (H // 32), base + H, H // 32, BH // 32, PACK)
    _copy_field(P + i * 4, base + H + H // 32, 4, 4, PACK)
    if R > 0:
        row = tl.load(Token + i).to(tl.int64) if GATHER else i
        _copy_field(U + row * R, base + H + H // 32 + 4, R, BR, PACK)


def transfer(fields, slots, packet, capacity, header, *, pack, token=None):
    if not slots.numel():
        return
    if capacity <= 0:
        raise ValueError("nonempty packed EP transfer requires positive capacity")
    codes, scales, weights, *hidden = fields
    h = codes.shape[1]
    r = 2 * hidden[0].shape[1] if hidden else 0
    if codes.dtype != torch.uint8 or scales.dtype != torch.uint8 or h % 32:
        raise ValueError("invalid MXFP8 row format")
    if token is not None and (not pack or not r):
        raise ValueError("invalid packed EP gather")
    for t, size in zip(fields, (h, h // 32, 4, r)[: len(fields)], strict=True):
        n = t.shape[0] if token is not None and t is hidden[0] else slots.numel()
        if not t.is_contiguous() or t.nbytes != n * size or t.device != packet.device:
            raise ValueError("invalid packed EP field layout")
    with torch.cuda.device(packet.device):
        _transfer[(slots.numel(),)](
            codes,
            scales,
            weights.view(torch.uint8),
            hidden[0].view(torch.uint8) if hidden else codes,
            token if token is not None else slots,
            slots,
            packet,
            capacity,
            packet.shape[1],
            header,
            h,
            r,
            pack,
            token is not None,
            triton.next_power_of_2(h),
            triton.next_power_of_2(max(1, r)),
        )


@triton.jit
def _decode_slots(Offsets, Slots, LOCAL: tl.constexpr, CAP: tl.constexpr):
    # One row per program. The plan is sorted, so repeated boundaries skip empty peers.
    row = tl.program_id(0)
    peer = tl.arange(0, 8)
    ends = tl.load(Offsets + (peer + 1) * LOCAL)
    dst = tl.sum((ends <= row).to(tl.int32), 0)
    start = tl.load(Offsets + dst * LOCAL)
    tl.store(Slots + row, dst * CAP + row - start)


@triton.jit
def _decode_permutation(Counts, Offsets, Perm, STRIDE: tl.constexpr, CAP: tl.constexpr):
    # EP8 / 256 experts. Each program owns a distinct source-major arrival row.
    row = tl.program_id(0)
    src = row // CAP
    j = row % CAP
    peers = tl.arange(0, 8)
    experts = tl.arange(0, 32)
    counts = tl.load(Counts + peers[:, None] * STRIDE + experts[None, :])
    by_source = tl.sum(counts, 1)
    by_expert = tl.sum(counts, 0)
    ends = tl.cumsum(by_expert, 0)
    if row == 0:
        tl.store(Offsets, 0)
        tl.store(Offsets + 1 + experts, ends)
    mine = tl.load(Counts + src * STRIDE + experts)
    e = tl.sum((tl.cumsum(mine, 0) <= j).to(tl.int32), 0)
    # Valid rows keep expert, source and original intra-source order. Holes are
    # appended in arrival order, exactly as in the tensor implementation.
    if e < 32:
        first = tl.sum(tl.where(experts < e, by_expert - mine, 0), 0)
        prior = tl.load(Counts + peers * STRIDE + e, peers < src, 0)
        pos = first + tl.sum(prior, 0) + j
    else:
        pos = row + tl.sum(tl.where(peers > src, by_source, 0), 0)
    tl.store(Perm + pos, row)


def decode_slots(offsets, rows, capacity):
    if rows and capacity <= 0:
        raise ValueError("nonempty packed EP decode requires positive capacity")
    slots = offsets.new_empty(rows, dtype=torch.int64)
    if rows:
        with torch.cuda.device(offsets.device):
            _decode_slots[(rows,)](offsets, slots, 32, capacity, num_warps=1)
    return slots


def decode_permutation(counts, capacity):
    if capacity == 0:
        # An empty grid has no program 0 to initialize the expert offsets.
        return counts.new_zeros(33), counts.new_empty(0, dtype=torch.int64)
    offsets = counts.new_empty(33)
    perm = counts.new_empty(8 * capacity, dtype=torch.int64)
    with torch.cuda.device(counts.device):
        _decode_permutation[(perm.numel(),)](
            counts, offsets, perm, counts.stride(0), capacity, num_warps=1
        )
    return offsets, perm
