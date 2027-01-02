# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 W4A8 linear, dense and grouped (RFC #1015 row 21).

* CPU: the storage format (planar K128, group order, wrap), the row quantizer against a scalar
  transcription of the contract, TP padding, the LoRA order and every refusal.
* CUDA: kernel == reference bytes over shapes, dtypes and routings; a row alone, in a batch, in
  another order or with other experts loaded gives the same bytes.

The comparison with the released kernels is in ``benchmarks/vidu_s3/row21_w4a8_gate.py``.
"""

from __future__ import annotations

import math
import struct

import pytest
import torch

from rl_engine.reference.vidu_s3 import w4a8 as ref

BF = torch.bfloat16


def _bits(t: torch.Tensor) -> torch.Tensor:
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()]
    return t.contiguous().view(width)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _weight(n: int, k: int, *, experts: int | None = None, seed: int = 0, top: int = 17, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    kp = ref.padded_width(k)
    lead = () if experts is None else (experts,)
    codes = torch.randint(0, 16, (*lead, n, kp), generator=g, dtype=torch.uint8)
    scale = torch.randint(1, top + 1, (*lead, n, kp // 16), generator=g, dtype=torch.uint8)
    channel = torch.rand(*lead, n, generator=g) * 1e-3 + 1e-6
    inv = torch.rand(*lead, kp, generator=g) * 2 + 0.05
    w = ref.W4A8Weight(ref.pack_nibbles(codes), scale, channel, inv)
    return ref.W4A8Weight(*(t.to(dev) for t in w))


def _x(m: int, k: int, *, seed: int = 1, dtype=BF, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, k, generator=g).to(dtype).to(dev)


def _lora(n: int, k: int, r: int, *, experts: int | None = None, seed: int = 3, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    lead = () if experts is None else (experts,)
    a = (torch.randn(*lead, r, k, generator=g) * k**-0.5).to(BF)
    b = (torch.randn(*lead, n, r, generator=g) * 0.1).to(BF)
    return ref.LowRank(a.to(dev), b.to(dev), 0.75)


# ----------------------------------------------------------------------------- format (CPU)


def test_nibble_layout_is_planar_in_blocks_of_128():
    codes = torch.zeros(1, 256, dtype=torch.uint8)
    codes[0, 3], codes[0, 67], codes[0, 128 + 5] = 0b1010, 0b0111, 0b0001
    packed = ref.pack_nibbles(codes)
    assert packed.shape == (1, 128)
    assert packed[0, 3].item() == 0b0111_1010  # column 3 low, column 67 high
    assert packed[0, 64 + 5].item() == 1
    assert packed.count_nonzero().item() == 2
    g = torch.Generator().manual_seed(0)
    random = torch.randint(0, 16, (3, 5, 384), generator=g, dtype=torch.uint8)
    assert torch.equal(ref.unpack_nibbles(ref.pack_nibbles(random)), random)


def test_effective_weight_values_negative_zero_and_wrap():
    codes = torch.zeros(1, 128, dtype=torch.uint8)
    codes[0, :4] = torch.tensor([7, 15, 8, 1], dtype=torch.uint8)
    codes[0, 16:18] = torch.tensor([7, 15], dtype=torch.uint8)
    scale = torch.ones(1, 8, dtype=torch.uint8)
    scale[0, 0], scale[0, 1] = 17, 37  # 7 * 37 = 259 = 3 modulo 256
    w = ref.W4A8Weight(ref.pack_nibbles(codes), scale, torch.ones(1), torch.ones(128))
    eff = ref.effective_weight(w)
    assert eff[0, :4].tolist() == [119, -119, 0, 17]
    assert eff[0, 16:18].tolist() == [3, -3]
    assert ref.effective_weight(w, wrap=False)[0, 16].item() == 259


def _f32(v: float) -> float:
    return struct.unpack("f", struct.pack("f", v))[0]


def test_quantizer_and_epilogue_match_a_scalar_transcription():
    n, k = 3, 130
    w = _weight(n, k, seed=4)
    x = _x(4, k, seed=5)
    x[2] = 0  # the scale floor
    x[3] *= 1e-12
    eff = ref.effective_weight(w)
    out = ref.w4a8_linear(x, w, dtype=torch.float32)
    q, s = ref.quantize_rows(x, w.inv_smooth)
    for m in range(4):
        v = [_f32(a * b) for a, b in zip(x[m].float().tolist(), w.inv_smooth.tolist())]
        scale = _f32(max(max(map(abs, v)), _f32(1e-8)) * _f32(1 / 127))
        assert s[m].item() == scale
        # fp64 division then fp32 rounding is the IEEE fp32 quotient; round() ties to even.
        want = [max(-127, min(127, round(_f32(a / scale)))) for a in v]
        assert q[m, :k].tolist() == want and not q[m, k:].any()
        for j in range(n):
            acc = sum(a * b for a, b in zip(want, eff[j].tolist()))
            assert out[m, j].item() == _f32(_f32(_f32(acc) * scale) * w.channel_scale[j].item())


def test_stored_padding_bytes_never_matter():
    w = _weight(5, 200, seed=6)
    x = _x(7, 200)
    codes = ref.unpack_nibbles(w.weight)
    codes[:, 200:] = 15 - codes[:, 200:]
    inv = w.inv_smooth.clone()
    inv[200:] = 1e6
    other = w._replace(weight=ref.pack_nibbles(codes), inv_smooth=inv)
    assert _same(ref.w4a8_linear(x, w), ref.w4a8_linear(x, other))


def test_accumulator_limit_is_the_int32_limit():
    assert 127 * 128 * ref.MAX_PADDED_K < 2**31 <= 127 * 128 * (ref.MAX_PADDED_K + 128)
    w = _weight(1, 128)
    with pytest.raises(ValueError, match="overflow"):
        ref.check_weight(w, ref.MAX_PADDED_K + 1)


@pytest.mark.parametrize(
    "width, tp, local", [(16320, 4, 4096), (1920, 4, 512), (24576, 4, 6144), (1920, 1, 1920)]
)
def test_tp_width_pads_to_size_times_128(width, tp, local):
    assert ref.tp_local_width(width, tp) == local
    assert tp * local >= width and tp * local - width < tp * 128
    assert local % 128 == 0


def _column_shards(w: ref.W4A8Weight, local: int, tp: int) -> list[ref.W4A8Weight]:
    """fc1 shards: output rows padded with zero codes at the end of the whole width."""
    pad = tp * local - len(w.weight)
    full = ref.W4A8Weight(
        torch.cat([w.weight, w.weight.new_zeros(pad, w.weight.shape[1])]),
        torch.cat([w.group_scale, w.group_scale.new_ones(pad, w.group_scale.shape[1])]),
        torch.cat([w.channel_scale, w.channel_scale.new_full((pad,), 1e-14)]),
        w.inv_smooth,
    )
    cut = [slice(i * local, (i + 1) * local) for i in range(tp)]
    return [
        ref.W4A8Weight(full.weight[c], full.group_scale[c], full.channel_scale[c], full.inv_smooth)
        for c in cut
    ]


def test_column_shards_reproduce_the_whole_matrix_and_padding_is_zero():
    n, k, tp = 900, 256, 4
    w, x = _weight(n, k, seed=8), _x(6, k)
    local = ref.tp_local_width(n, tp)
    whole = ref.w4a8_linear(x, w)
    parts = torch.cat([ref.w4a8_linear(x, s) for s in _column_shards(w, local, tp)], dim=1)
    assert parts.shape[1] == 1024
    assert _same(parts[:, :n], whole)
    assert not parts[:, n:].any()


def test_low_rank_order_zero_b_and_single_rounding():
    n, k = 6, 200
    w, x = _weight(n, k), _x(5, k)
    lo = _lora(n, k, 3)
    # lane sums and pairwise fold, written out for one element
    p = [(x[1].float() * lo.a[r].float()).tolist() for r in range(3)]
    acc = 0.0
    for r in range(3):
        lanes = [0.0] * 64
        for c, v in enumerate(p[r]):
            lanes[c % 64] = _f32(lanes[c % 64] + v)
        while len(lanes) > 1:
            lanes = [_f32(a + b) for a, b in zip(lanes[0::2], lanes[1::2])]
        acc = _f32(acc + _f32(lanes[0] * lo.b[2, r].float().item()))
    assert ref.low_rank(x, lo)[1, 2].item() == acc
    zero = lo._replace(b=torch.zeros_like(lo.b))
    assert _same(ref.w4a8_linear(x, w, lora=zero), ref.w4a8_linear(x, w))
    base = ref.w4a8_linear(x, w, dtype=torch.float32)
    want = (base + ref.low_rank(x, lo) * 0.75).to(BF)
    assert _same(ref.w4a8_linear(x, w, lora=lo), want)


def test_reference_refuses_malformed_weights():
    w, x = _weight(4, 200), _x(2, 200)
    bad = [
        w._replace(weight=w.weight[:, :-64]),
        w._replace(weight=w.weight.to(torch.int8)),
        w._replace(group_scale=w.group_scale[:, 1:]),
        w._replace(channel_scale=w.channel_scale.double()),
        w._replace(inv_smooth=w.inv_smooth[:200]),
    ]
    for b in bad:
        with pytest.raises(ValueError):
            ref.w4a8_linear(x, b)
    with pytest.raises(ValueError):
        ref.w4a8_linear(x.double(), w)
    with pytest.raises(ValueError):
        ref.w4a8_linear(_x(2, 300), w)
    with pytest.raises(ValueError):
        ref.w4a8_linear(x, w, lora=_lora(4, 199, 2))


# ----------------------------------------------------------------------------- kernel (CUDA)


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "vidu_w4a8_gemm")


cuda = pytest.mark.skipif(not _ready(), reason="needs a CUDA build of rl_engine._C")


def _ops():
    from rl_engine.kernels.ops.cuda.moe import vidu_w4a8

    return vidu_w4a8


def _routing(tokens: int, experts: int, top_k: int, *, used: int | None = None, seed: int = 7):
    """``(row_index, expert_ids, expert_offsets)`` sorted by expert, token order inside one."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.randperm(experts, generator=g)[: used or experts]
    ids = pool[torch.rand(tokens, len(pool), generator=g).argsort(-1)[:, :top_k]]
    order = ids.flatten().argsort(stable=True)
    counts = torch.bincount(ids.flatten(), minlength=experts)
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    out = (order // top_k, ids.flatten()[order], offsets)
    return tuple(t.to(torch.int32).cuda() for t in out)


@cuda
@pytest.mark.parametrize("dtype", [BF, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "m, n, k, top",
    [
        (1, 1, 1, 17), (3, 64, 128, 17), (127, 65, 129, 255), (129, 130, 1000, 255),
        (300, 512, 4096, 17), (33, 48, 9000, 17),
    ],
)  # fmt: skip
def test_dense_kernel_equals_reference(m, n, k, top, dtype):
    ops = _ops()
    w, x = _weight(n, k, top=top, dev="cuda"), _x(m, k, dtype=dtype, dev="cuda")
    q, s = ops.quantize_rows(x, w.inv_smooth)
    q_ref, s_ref = ref.quantize_rows(x, w.inv_smooth)
    assert torch.equal(q, q_ref) and _same(s, s_ref)
    want = ref.w4a8_linear(x, w)
    assert _same(ops.w4a8_linear(x, w), want)
    assert _same(ops.w4a8_linear_prequantized(q, s, w, dtype=dtype), want)
    for r in (1, 17):
        lo = _lora(n, k, r, dev="cuda")
        assert _same(ops.w4a8_linear(x, w, lora=lo), ref.w4a8_linear(x, w, lora=lo))


@cuda
def test_accumulator_beyond_fp32_precision():
    # |acc| reaches 127 * 119 * 24576 = 3.7e8 > 2^24: the int -> fp32 cast has to round.
    k = 24576
    codes = torch.full((3, k), 7, dtype=torch.uint8)
    codes[1] = 15
    codes[2, ::2] = 3
    scale = torch.full((3, k // 16), 17, dtype=torch.uint8)
    w = ref.W4A8Weight(ref.pack_nibbles(codes), scale, torch.rand(3), torch.ones(k))
    w = ref.W4A8Weight(*(t.cuda() for t in w))
    x = torch.ones(130, k, device="cuda") - torch.rand(130, k, device="cuda") * 0.02
    acc = ref.int_matmul(ref.quantize_rows(x, w.inv_smooth)[0], ref.effective_weight(w))
    assert acc.abs().max().item() > 2**24
    assert _same(_ops().w4a8_linear(x, w), ref.w4a8_linear(x, w))


@cuda
def test_strided_input_and_empty_batch():
    ops = _ops()
    w = _weight(70, 300, dev="cuda")
    wide = _x(40, 333, dev="cuda")
    assert _same(ops.w4a8_linear(wide[:, 7:307], w), ref.w4a8_linear(wide[:, 7:307], w))
    assert _same(ops.w4a8_linear(wide[::3, :300], w), ref.w4a8_linear(wide[::3, :300], w))
    empty = wide[:0, :300]
    assert ops.w4a8_linear(empty, w, lora=_lora(70, 300, 2, dev="cuda")).shape == (0, 70)
    offsets = torch.zeros(5, dtype=torch.int32, device="cuda")
    gw = _weight(70, 300, experts=4, dev="cuda")
    assert ops.grouped_w4a8_linear(empty, gw, offsets).shape == (0, 70)


@cuda
def test_dense_rows_do_not_depend_on_the_batch():
    ops = _ops()
    w, x = _weight(200, 1000, dev="cuda"), _x(517, 1000, dev="cuda")
    lo = _lora(200, 1000, 4, dev="cuda")
    perm = torch.randperm(517, device="cuda")
    for lora in (None, lo):
        full = ops.w4a8_linear(x, w, lora=lora)
        assert _same(ops.w4a8_linear(x[perm], w, lora=lora), full[perm])
        for i in (0, 130, 516):
            assert _same(ops.w4a8_linear(x[i : i + 1], w, lora=lora), full[i : i + 1])
        assert _same(ops.w4a8_linear(x[5:300], w, lora=lora), full[5:300])


@cuda
@pytest.mark.parametrize(
    "tokens, experts, top_k, used",
    [(1, 16, 2, None), (90, 16, 4, 5), (700, 8, 3, None), (257, 1, 1, 1)],
)
def test_grouped_kernel_equals_reference(tokens, experts, top_k, used):
    ops = _ops()
    n, k = 130, 520
    w, x = _weight(n, k, experts=experts, dev="cuda"), _x(tokens, k, dev="cuda")
    index, ids, offsets = _routing(tokens, experts, top_k, used=used)
    for lora in (None, _lora(n, k, 5, experts=experts, dev="cuda")):
        want = ref.grouped_w4a8_linear(x, w, ids, row_index=index, lora=lora)
        got = ops.grouped_w4a8_linear(x, w, offsets, row_index=index, lora=lora)
        assert _same(got, want)
        rows = x[index.long()]
        assert _same(ops.grouped_w4a8_linear(rows, w, offsets, lora=lora), want)
        plan = ops.plan_rows(offsets, len(ids))  # one plan serves fc1 and fc2
        assert _same(ops.grouped_w4a8_linear(rows, w, plan, lora=lora), want)


@cuda
def test_grouped_rows_do_not_depend_on_other_experts():
    ops = _ops()
    n, k, experts = 96, 400, 12
    w, x = _weight(n, k, experts=experts, dev="cuda"), _x(300, k, dev="cuda")
    index, ids, offsets = _routing(300, experts, 4)
    full = ops.grouped_w4a8_linear(x, w, offsets, row_index=index)
    for e in range(experts):
        at = slice(int(offsets[e]), int(offsets[e + 1]))
        one = ref.W4A8Weight(*(t[e] for t in w))
        assert _same(ops.w4a8_linear(x[index[at].long()], one), full[at])  # dense form, alone
        only = torch.zeros_like(offsets)
        only[e + 1 :] = at.stop - at.start  # every other expert is empty
        assert _same(ops.grouped_w4a8_linear(x, w, only, row_index=index[at]), full[at])


@cuda
def test_kernel_refuses_what_it_does_not_support():
    ops = _ops()
    w, x = _weight(8, 200, dev="cuda"), _x(3, 200, dev="cuda")
    gw = _weight(8, 200, experts=4, dev="cuda")
    offsets = torch.tensor([0, 1, 1, 2, 3], dtype=torch.int32, device="cuda")
    q, s = ops.quantize_rows(x, w.inv_smooth)
    refused = [
        lambda: ops.w4a8_linear(x.cpu(), w),
        lambda: ops.w4a8_linear(x.double(), w),
        lambda: ops.w4a8_linear(x, w, dtype=torch.float64),
        lambda: ops.w4a8_linear(x[None], w),
        lambda: ops.w4a8_linear(_x(200, 3, dev="cuda").t(), w),
        lambda: ops.w4a8_linear(x[:, :128], w),
        lambda: ops.w4a8_linear(x, w._replace(channel_scale=w.channel_scale.cpu())),
        lambda: ops.w4a8_linear(x, w._replace(weight=w.weight.repeat(2, 1)[::2])),
        lambda: ops.w4a8_linear(x, w, lora=_lora(8, 200, 2, experts=4, dev="cuda")),
        lambda: ops.w4a8_linear(x, w, lora=ref.LowRank(x.float()[:2], x.float()[:, :2], 1.0)),
        lambda: ops.w4a8_linear_prequantized(q[:, :100], s, w, dtype=BF),
        lambda: ops.w4a8_linear_prequantized(q, s[:2], w, dtype=BF),
        lambda: ops.quantize_rows(x, w.inv_smooth[:200]),
        lambda: ops.grouped_w4a8_linear(x, w, offsets),
        lambda: ops.grouped_w4a8_linear(x, gw, ops.plan_rows(offsets, 2)),
        lambda: ops.plan_rows(offsets.long(), 3),
        lambda: ops.grouped_w4a8_linear(x, gw, offsets.long()),
        lambda: ops.grouped_w4a8_linear(x, gw, offsets[:-1]),
        lambda: ops.grouped_w4a8_linear(x, gw, offsets, row_index=torch.arange(3, device="cuda")),
    ]
    for i, call in enumerate(refused):
        with pytest.raises(ValueError):
            call()
            pytest.fail(f"case {i} was accepted")


@cuda
def test_quantizer_ties_and_extreme_rows():
    ops = _ops()
    g = torch.Generator().manual_seed(11)
    ties = torch.randint(-254, 255, (512, 1024), generator=g).float() / 2
    ties[:, 0] = 127
    ties *= torch.exp2(torch.randint(-30, 60, (512, 1), generator=g).float())
    rows = torch.cat([ties, torch.randn(8, 1024) * 1e-42, torch.randn(8, 1024) * 5e37]).cuda()
    inv = torch.ones(1024, device="cuda")
    (q, s), (q_ref, s_ref) = ops.quantize_rows(rows, inv), ref.quantize_rows(rows, inv)
    assert torch.equal(q, q_ref) and _same(s, s_ref)
    assert math.isfinite(s.max().item())


@cuda
@pytest.mark.parametrize("bad", [-1, 3])
@pytest.mark.parametrize("with_lora", [False, True])
def test_row_index_outside_the_activation_is_refused(bad, with_lora):
    ops = _ops()
    x, gw = _x(3, 200, dev="cuda"), _weight(8, 200, experts=4, dev="cuda")
    offsets = torch.tensor([0, 1, 1, 2, 3], dtype=torch.int32, device="cuda")
    index = torch.tensor([0, bad, 2], dtype=torch.int32, device="cuda")
    lora = _lora(8, 200, 2, experts=4, dev="cuda") if with_lora else None
    with pytest.raises(ValueError, match="outside the 3 rows"):
        ops.grouped_w4a8_linear(x, gw, offsets, row_index=index, lora=lora)
    ok = index.clamp(0, 2)
    want = ops.grouped_w4a8_linear(x, gw, offsets, row_index=ok, lora=lora)
    assert _same(
        ops.grouped_w4a8_linear(x, gw, offsets, row_index=ok, lora=lora, check_range=False), want
    )


@cuda
@pytest.mark.parametrize("bad", [[0, 2, 9], [0, 2, 5], [1, 2, 6], [0, 7, 6]])
def test_offsets_that_do_not_cover_the_rows_are_refused(bad):
    ops = _ops()
    x, w = _x(6, 256, dev="cuda"), _weight(64, 256, experts=2, dev="cuda")
    offsets = torch.tensor(bad, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="must ascend from 0 to 6"):
        ops.grouped_w4a8_linear(x, w, offsets)
    with pytest.raises(ValueError, match="must ascend from 0 to 6"):
        ops.plan_rows(offsets, 6)


@cuda
def test_offsets_whose_int32_differences_wrap_are_refused():
    ops = _ops()
    x, w = _x(1, 256, dev="cuda"), _weight(64, 256, experts=3, dev="cuda")
    offsets = torch.tensor([0, 2**31 - 1, -2, 1], dtype=torch.int32, device="cuda")
    assert (offsets.diff() >= 0).all()  # the wrapped differences look ascending
    with pytest.raises(ValueError, match="must ascend from 0 to 1"):
        ops.grouped_w4a8_linear(x, w, offsets)
    with pytest.raises(ValueError, match="must ascend from 0 to 1"):
        ops.plan_rows(offsets, 1)


@cuda
def test_inputs_that_want_a_gradient_are_refused():
    ops = _ops()
    x, w = _x(6, 256, dev="cuda"), _weight(64, 256, dev="cuda")
    q, scale = ops.quantize_rows(x, w.inv_smooth)
    lora = _lora(64, 256, 4, dev="cuda")
    wants = [
        t.clone().requires_grad_(True) for t in (x, w.inv_smooth, scale, lora.a, w.channel_scale)
    ]
    xg, smooth, sg, ag, channel = wants
    grouped = _weight(64, 256, experts=2, dev="cuda")
    offsets = torch.tensor([0, 2, 6], dtype=torch.int32, device="cuda")
    calls = [
        lambda: ops.quantize_rows(xg, w.inv_smooth),
        lambda: ops.quantize_rows(x, smooth),
        lambda: ops.w4a8_linear_prequantized(q, sg, w, dtype=BF),
        lambda: ops.w4a8_linear_prequantized(q, scale, w._replace(channel_scale=channel), dtype=BF),
        lambda: ops.w4a8_linear(xg, w),
        lambda: ops.w4a8_linear(x, w, lora=lora._replace(a=ag)),
        lambda: ops.grouped_w4a8_linear(xg, grouped, offsets),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="forward-only"):
            call()
        with torch.no_grad():
            call()
