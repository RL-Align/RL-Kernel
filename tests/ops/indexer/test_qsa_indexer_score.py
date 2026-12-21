# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4 strict golden, cross-call compression, and metadata contract."""

from types import SimpleNamespace

import pytest
import torch

from rl_engine.kernels.ops.cuda.indexer import qsa_indexer as cuda
from rl_engine.kernels.ops.pytorch.indexer import (
    QsaCompressState,
    QsaIndexerScoreOp,
    assert_fp32_bits_equal,
    pairwise_binary_tree_128,
    qsa_compress_keys_mean4,
    qsa_compress_keys_mean4_step,
    qsa_indexer_score_packed,
    qsa_indexer_score_paged,
    qsa_visible_blocks,
    validate_qsa_packed_metadata,
    validate_qsa_paged_metadata,
)

# Each request has nine tokens. The last case keeps a live tail across an empty step.
CHUNK_STEPS = [(3, 1, 0, 4, 1), (1, 1, 1, 1, 0, 4, 1), (7, 1, 1, 0)]


def ints(values, device="cpu"):
    return torch.tensor(values, dtype=torch.int32, device=device)


def empty_state(raw, pos, seqs):
    return QsaCompressState(
        raw.new_zeros(seqs, 3, 1, 128),
        ints([0] * seqs, raw.device),
        pos.new_zeros(seqs, *pos.shape[1:]),
    )


def check_chunks(device, steps, axes, full, step):
    # Two requests close groups across calls and start a new one on a boundary.
    raw = torch.randn(2, 9, 1, 128, generator=torch.Generator().manual_seed(22)).to(
        device=device, dtype=torch.bfloat16
    )
    raw[0, :4, 0, 0] = raw.new_tensor([2**24, 1, -(2**24), 1])
    # Smallest BF16 subnormal, and half-way subnormal rounding.
    raw[:, :4, 0, 1] = torch.ones(4, dtype=torch.int16, device=device).view(torch.bfloat16)
    pos = torch.arange(18, device=device).reshape(2, 9) + 100
    if axes == 3:
        pos = torch.stack((pos // 4, pos % 2, 10 - pos), dim=-1)
    cu = ints([0, 9, 18], device)
    args = raw.flatten(0, 1), cu, pos.flatten(0, 1)
    pooled, blocks, first = qsa_compress_keys_mean4(*args)
    actual, offsets, coords = full(*args)
    assert torch.equal(pooled.view(torch.int16), actual.view(torch.int16))
    assert pooled[0, 0, 0].item() == 0.25
    assert pooled[0, 0, 1].view(torch.int16).item() == 1
    assert blocks.tolist() == offsets.tolist() == [0, 2, 4]
    assert torch.equal(first, coords)
    assert torch.equal(first, pos[:, :8:4].flatten(0, 1))
    state = empty_state(raw, args[2], 2)
    seen = 0
    for length in steps:
        sl = slice(seen, seen + length)
        chunk, bcu, positions, state = step(
            raw[:, sl].flatten(0, 1),
            ints([0, length, 2 * length], device),
            pos[:, sl].flatten(0, 1),
            state,
        )
        emitted = (seen + length) // 4 - seen // 4
        assert bcu.tolist() == [0, emitted, 2 * emitted]
        for s in range(2):
            offset = s * 2 + seen // 4
            blocks_here = slice(s * emitted, (s + 1) * emitted)
            assert torch.equal(
                chunk[blocks_here].view(torch.int16),
                pooled[offset : offset + emitted].view(torch.int16),
            )
            assert torch.equal(positions[blocks_here], first[offset : offset + emitted])
        seen += length
        tail = seen % 4
        assert state.tail_len.tolist() == [tail, tail]
        if tail:
            assert torch.equal(
                state.tail_keys[:, :tail].view(torch.int16),
                raw[:, seen - tail : seen].view(torch.int16),
            )
            assert torch.equal(state.tail_first_pos, pos[:, seen - tail])
    assert seen == raw.shape[1]


@pytest.mark.parametrize("axes", [1, 3])
@pytest.mark.parametrize("steps", CHUNK_STEPS)
def test_chunk_state(axes, steps):
    check_chunks("cpu", steps, axes, qsa_compress_keys_mean4, qsa_compress_keys_mean4_step)


def check_lazy_offsets(device, full, step):
    raw = torch.arange(9, device=device).bfloat16()[:, None, None].expand(-1, 1, 128)
    pos = torch.arange(9, device=device)
    cu = torch._neg_view(ints([0, -4, -9], device))
    expected = qsa_compress_keys_mean4(raw, cu.resolve_neg())
    actual = full(raw, cu)
    for got, ref in zip(actual, expected, strict=True):
        assert torch.equal(got, ref)
    chunk, blocks, first, state = step(raw, cu, pos, empty_state(raw, pos, 2))
    assert torch.equal(chunk, expected[0])
    assert blocks.tolist() == [0, 1, 2]
    assert first.tolist() == [0, 4]
    assert state.tail_len.tolist() == [0, 1]
    assert state.tail_first_pos[1].item() == 8
    assert torch.equal(state.tail_keys[1, 0], raw[8])


@pytest.mark.parametrize("inference", [False, True])
def test_compression_lazy_offsets(inference):
    with torch.inference_mode(inference):
        check_lazy_offsets("cpu", qsa_compress_keys_mean4, qsa_compress_keys_mean4_step)


def test_default_positions_and_empty_requests():
    raw = torch.ones(16, 1, 128, dtype=torch.bfloat16)
    pooled, cu, first = qsa_compress_keys_mean4(raw, ints([0, 8, 8, 15, 16]))
    assert cu.tolist() == [0, 2, 2, 3, 3]
    assert first.tolist() == [0, 4, 0]
    assert torch.equal(pooled, raw[:3])
    for offsets in ([0], [0, 0]):
        pooled, cu, first = qsa_compress_keys_mean4(raw[:0], ints(offsets))
        assert cu.tolist() == offsets and len(pooled) == len(first) == 0


def test_visible_and_selection_boundary():
    assert qsa_visible_blocks(ints([-1, 0, 1, 2, 3, 4, 7, 2051])).tolist() == [
        0,
        0,
        0,
        0,
        1,
        1,
        2,
        513,
    ]
    with pytest.raises(ValueError):
        qsa_visible_blocks(ints([4]), compress_ratio=2)
    limit = torch.iinfo(torch.int32).max
    assert qsa_visible_blocks(ints([limit])).item() == 2**29
    assert qsa_visible_blocks(torch.tensor([4 * limit + 2])).item() == limit
    with pytest.raises(ValueError, match="int32"):
        qsa_visible_blocks(torch.tensor([4 * limit + 3, torch.iinfo(torch.int64).max]))


def test_tree_cancellation():
    q = torch.ones(128)
    k = torch.zeros_like(q)
    k[:4] = torch.tensor([2**24, 1, -(2**24), -1])
    assert_fp32_bits_equal(pairwise_binary_tree_128(q, k), torch.tensor(0.0))


def test_bit_comparison():
    for a, b in ((0.0, -0.0), (0.0, float("nan"))):
        with pytest.raises(AssertionError):
            assert_fp32_bits_equal(torch.tensor([a]), torch.tensor([b]))
    bad = ints([0x7FC00001]).view(torch.float32)
    good = ints([0x7FC00000]).view(torch.float32)
    for actual, expected in [(bad, good), (good, bad), (bad, bad)]:
        with pytest.raises(AssertionError, match="noncanonical"):
            assert_fp32_bits_equal(actual, expected)


@pytest.mark.parametrize("backend", ["no_cuda", "rocm", "missing_symbol"])
def test_construction_fails_closed(monkeypatch, backend):
    monkeypatch.setattr(cuda.torch.cuda, "is_available", lambda: backend != "no_cuda")
    monkeypatch.setattr(cuda, "torch_hip", "6.4" if backend == "rocm" else None)
    monkeypatch.setattr(cuda.importlib, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(RuntimeError):
        cuda.QsaIndexerScoreCudaOp()
    with pytest.raises(RuntimeError):
        cuda.qsa_indexer_score_provenance("cuda", "bf16")


@pytest.mark.parametrize(
    "unavailable", ["qsa_score_packed", "qsa_score_paged", "qsa_compress_mean4"]
)
def test_noncallable_cuda_binding(monkeypatch, unavailable):
    monkeypatch.setattr(cuda.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "torch_hip", None)
    ext = SimpleNamespace(qsa_score_packed=int, qsa_score_paged=int, qsa_compress_mean4=int)
    setattr(ext, unavailable, None)
    monkeypatch.setattr(cuda.importlib, "import_module", lambda name: ext)
    with pytest.raises(RuntimeError, match=unavailable):
        cuda.QsaIndexerScoreCudaOp()
    with pytest.raises(RuntimeError, match=unavailable):
        cuda.qsa_indexer_score_provenance("cuda", "fp8")


@pytest.mark.parametrize("profile,dtype", [("fp8", torch.float8_e4m3fn), ("bf16", torch.bfloat16)])
def test_cpu_golden(profile, dtype):
    q = torch.ones(3, 4, 128).to(dtype)
    k = torch.ones(2, 128).to(dtype)
    k[1] = -1
    vis = ints([0, 1, 2])
    logits = QsaIndexerScoreOp()(q, k, ints([0, 3]), ints([0, 2]), vis, profile=profile)
    exp = torch.tensor([[-torch.inf, -torch.inf], [512.0, -torch.inf], [512.0, 0.0]])
    assert_fp32_bits_equal(logits, exp)
    paged = qsa_indexer_score_paged(
        q,
        k.reshape(1, 2, 1, 128),
        ints([[0, -1]]),
        ints([2]),
        ints([0, 0, 0]),
        vis,
        profile=profile,
    )
    assert_fp32_bits_equal(paged, exp)
    p = QsaIndexerScoreOp().provenance(profile)
    assert p["profile"] == profile and p["fallback"] is False
    assert p["evidence_kind"] == "backend_capability"


def test_cpu_fp8_neg_operands():
    dtype = torch.float8_e4m3fn
    q = torch.ones(1, 4, 128).to(dtype)
    keys = torch.tensor([1.0, -1.0, 0.0, -0.0, torch.nan])[:, None].repeat(1, 128)
    keys = torch._neg_view(keys.to(dtype))
    cache = keys.reshape(1, 5, 1, 128)
    vis = ints([5])
    for query, first_scores in ((q, [0.0, 512.0]), (torch._neg_view(q), [512.0, 0.0])):
        expected = torch.tensor([[*first_scores, 0.0, 0.0, torch.nan]])
        packed = qsa_indexer_score_packed(
            query, keys, ints([0, 1]), ints([0, 5]), vis, profile="fp8"
        )
        paged = qsa_indexer_score_paged(
            query, cache, ints([[0]]), ints([5]), ints([0]), vis, profile="fp8"
        )
        assert_fp32_bits_equal(packed, expected)
        assert_fp32_bits_equal(paged, expected)
        direct_dots = pairwise_binary_tree_128(query[:, None, :, :], keys[None, :, None, :])
        expected_dots = torch.tensor(
            [[-128.0, 128.0, -0.0, 0.0, torch.nan]]
            if not query.is_neg()
            else [[128.0, -128.0, 0.0, -0.0, torch.nan]]
        )[:, :, None].expand(-1, -1, 4)
        nan = expected_dots.isnan()
        assert torch.equal(direct_dots.isnan(), nan)
        assert torch.equal(
            direct_dots.view(torch.int32)[~nan], expected_dots.view(torch.int32)[~nan]
        )


def test_fp8_neg_query_without_page_slots():
    q = torch._neg_view(torch.ones(1, 4, 128).to(torch.float8_e4m3fn))
    cache = torch.empty(1, 16, 1, 128, dtype=q.dtype)
    args = q, cache, ints([[]]), ints([0]), ints([0]), ints([0])
    for width in (None, 2):
        out = qsa_indexer_score_paged(*args, logits_width=width, profile="fp8")
        assert_fp32_bits_equal(out, torch.full((1, width or 0), -torch.inf))


@pytest.mark.parametrize("profile,dtype", [("fp8", torch.float8_e4m3fn), ("bf16", torch.bfloat16)])
def test_paged_strided_elements(profile, dtype):
    gen = torch.Generator().manual_seed(22)
    q = torch.randn(2, 4, 128, generator=gen).to(dtype)
    backing = torch.randn(3, 16, 1, 256, generator=gen).to(dtype)
    cache = backing[..., ::2]
    assert cache.stride(-1) == 2
    metadata = ints([[2, 0], [1, -1]]), ints([19, 4]), ints([0, 1]), ints([19, 3])
    expected = qsa_indexer_score_paged(q, cache.contiguous(), *metadata, profile=profile)
    assert_fp32_bits_equal(qsa_indexer_score_paged(q, cache, *metadata, profile=profile), expected)


def packed_args():
    return [
        torch.ones(2, 4, 128, dtype=torch.bfloat16),
        torch.ones(3, 1, 128, dtype=torch.bfloat16),
        ints([0, 1, 2]),
        ints([0, 1, 3]),
        ints([1, 2]),
    ]


@pytest.mark.parametrize("flag", [None, 0, 1, "", torch.tensor(False)])
def test_validate_requires_a_bool(flag):
    q, k, qc, kc, vis = packed_args()
    with pytest.raises(ValueError, match="validate"):
        qsa_indexer_score_packed(q, k, qc, kc, vis, validate=flag, logits_width=2)
    with pytest.raises(ValueError, match="validate"):
        qsa_indexer_score_paged(
            q, k[None], ints([[0]]), ints([3]), ints([0, 0]), vis, validate=flag, logits_width=2
        )


@pytest.mark.parametrize("validate", [True, False])
def test_zero_requests_and_empty_rows(validate):
    q, k, _, _, vis = packed_args()
    empty = vis[:0]
    opts = dict(validate=validate, logits_width=2)
    for query, keys in [(q, k[:0]), (q[:0], k)]:
        with pytest.raises(ValueError):
            qsa_indexer_score_packed(
                query, keys, ints([0]), ints([0]), vis[: len(query)] * 0, **opts
            )
    pages = empty.reshape(0, 1)
    with pytest.raises(ValueError):
        qsa_indexer_score_paged(q, k[None], pages, empty, vis * 0, vis * 0, **opts)
    # A reserved cache is fine with no requests. Likewise a request can have no queries.
    out = qsa_indexer_score_paged(q[:0], k[None], pages, empty, empty, empty, **opts)
    assert out.shape == (0, 2)
    out = qsa_indexer_score_packed(q[:0], k, ints([0, 0]), ints([0, 3]), empty, **opts)
    assert out.shape == (0, 2)


def test_large_metadata_bounds_do_not_wrap():
    # Validate only. No large allocation or scoring launch is necessary.
    q, k, qc, kc, vis = packed_args()
    width = 2**31
    assert validate_qsa_packed_metadata(q, k, qc, kc, vis, logits_width=width) == width
    for pages, page_size in [(1, 2**30), (2**31, 2)]:
        cache = k[:1, None].expand(pages, page_size, 1, 128)
        args = q, cache, ints([[0, -1]]), ints([2]), ints([0, 0]), vis
        assert validate_qsa_paged_metadata(*args) == 2
    # At slot 8192 the product of slot and page size would wrap to INT64_MIN.
    cache = k[:1, None].expand(1, 2**50, 1, 128)
    table = ints([[0] + [-1] * 8192])
    assert validate_qsa_paged_metadata(q, cache, table, ints([2]), ints([0, 0]), vis) == 2


def test_step_uses_first_coordinate_and_counts_new_blocks_only():
    raw = torch.arange(8, dtype=torch.bfloat16)[:, None, None].expand(-1, 1, 128)
    axes = torch.tensor(
        [
            [10, 10, 10, 11, 12, 13, 14, 15],
            [21, 22, 23, 24, 25, 26, 27, 28],
            [31, 31, 31, 32, 33, 34, 35, 36],
        ]
    )
    pos = axes.T
    state = empty_state(raw, pos, 1)
    committed = []
    outputs = []
    for begin, end, count in [(0, 3, 0), (3, 4, 1), (4, 7, 0), (7, 8, 1)]:
        pooled, cu, first, state = qsa_compress_keys_mean4_step(
            raw[begin:end], ints([0, end - begin]), pos[begin:end], state
        )
        assert cu.tolist() == [0, count] and len(pooled) == count
        committed.append(pooled)
        outputs.extend(first.tolist())
    assert outputs == [[10, 21, 31], [12, 25, 33]]
    keys = torch.cat(committed)
    whole, offsets, _ = qsa_compress_keys_mean4(raw, ints([0, 8]), pos)
    assert torch.equal(keys.view(torch.int16), whole.view(torch.int16))
    visible = qsa_visible_blocks(ints([7]))
    assert visible.item() == 2 and state.tail_len.item() == 0
    q = raw.new_ones(1, 4, 128)
    packed = qsa_indexer_score_packed(q, keys, ints([0, 1]), offsets, visible)
    cache = raw.new_zeros(1, 16, 1, 128)
    cache[0, :2] = keys
    paged = qsa_indexer_score_paged(q, cache, ints([[0]]), offsets.diff(), ints([0]), visible)
    assert_fp32_bits_equal(paged, packed)
    with pytest.raises(ValueError):
        qsa_indexer_score_paged(q, cache, ints([[0]]), cu.diff(), ints([0]), visible)


@pytest.mark.parametrize(
    "slot,value",
    [
        (2, [-1, 1, 2]),
        (2, [1, 1, 2]),
        (2, [0, 3, 2]),
        (2, [0, 1, 3]),
        (3, [1, 1, 3]),
        (3, [0, 4, 3]),
        (3, [0, 1, 2]),
        (4, [-1, 2]),
        (4, [2, 2]),
    ],
)
def test_packed_bounds(slot, value):
    args = packed_args()
    args[slot] = ints(value)
    with pytest.raises(ValueError):
        qsa_indexer_score_packed(*args)


@pytest.mark.parametrize("validate", [True, False])
def test_structure_checks_are_unconditional(validate):
    args = packed_args()
    for i, bad in [
        (0, args[0][:, 0]),
        (0, args[0][:, :3]),
        (0, args[0][:, :, :64]),
        (0, args[0].half()),
        (1, args[1].float()),
        (1, args[1].to(torch.float8_e4m3fn)),
        (1, args[1].expand(-1, 2, -1)),
        (1, args[1][..., :64]),
        (2, args[2].long()),
        (2, args[2][None]),
        (3, args[3][1:]),
        (4, args[4][:1]),
        (4, args[4].to("meta")),
    ]:
        with pytest.raises(ValueError):
            qsa_indexer_score_packed(
                *args[:i], bad, *args[i + 1 :], logits_width=3, validate=validate
            )
    for kwargs in (dict(profile="fp8"), dict(profile="int8"), dict(logits_width=-1)):
        with pytest.raises(ValueError):
            qsa_indexer_score_packed(*args, validate=validate, **{"logits_width": 3, **kwargs})
    with pytest.raises(ValueError):
        qsa_indexer_score_packed(*args, validate=False)
    with pytest.raises(ValueError):
        qsa_indexer_score_packed(*args, logits_width=1)

    q = args[0][:1]
    k = q.new_empty(1, 16, 1, 128)
    paged = [q, k, ints([[0, -1]]), ints([1]), ints([0]), ints([1])]
    for i, bad in [
        (1, k[:, :0]),
        (1, k.squeeze(2)),
        (2, ints([0])),
        (2, ints([[0]]).long()),
        (3, ints([1, 1])),
        (4, ints([[0]])),
        (5, ints([1]).long()),
    ]:
        with pytest.raises(ValueError):
            qsa_indexer_score_paged(
                *paged[:i], bad, *paged[i + 1 :], logits_width=2, validate=validate
            )


@pytest.mark.parametrize(
    "slot,value",
    [(2, [[1]]), (2, [[-1]]), (3, [-1]), (3, [17]), (4, [-1]), (4, [1]), (5, [-1]), (5, [2])],
)
def test_paged_logical_and_physical_bounds(slot, value):
    args = [
        torch.zeros(1, 4, 128, dtype=torch.bfloat16),
        torch.zeros(1, 16, 1, 128, dtype=torch.bfloat16),
        ints([[0]]),
        ints([1]),
        ints([0]),
        ints([1]),
    ]
    args[slot] = ints(value)
    with pytest.raises(ValueError):
        qsa_indexer_score_paged(*args)


def test_bad_chunk_state():
    raw = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
    pos = torch.arange(2)
    cu = ints([0, 2])
    for name, invalid in (
        ("tail_len", ints([4])),
        ("tail_len", ints([-1])),
        ("tail_keys", raw),
        ("tail_first_pos", pos),
    ):
        state = empty_state(raw, pos, 1)
        setattr(state, name, invalid)
        with pytest.raises(ValueError):
            qsa_compress_keys_mean4_step(raw, cu, pos, state)
    with pytest.raises(ValueError):
        qsa_compress_keys_mean4_step(raw, cu, None, empty_state(raw, pos, 1))
