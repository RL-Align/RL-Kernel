# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Native QSA scorer, compression, selection and graph replay on NVIDIA CUDA."""

import pytest
import torch

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.kernels.ops.cuda.indexer import (
    QsaIndexerScoreCudaOp,
    qsa_compress_keys_mean4_cuda,
    qsa_compress_keys_mean4_step_cuda,
    qsa_indexer_score_packed_cuda,
    qsa_indexer_score_paged_cuda,
    validate_qsa_packed_metadata,
    validate_qsa_paged_metadata,
)
from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda
from rl_engine.kernels.ops.pytorch.indexer import (
    assert_fp32_bits_equal,
    qsa_indexer_score_packed,
    qsa_indexer_score_paged,
    qsa_visible_blocks,
)
from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row
from rl_engine.ops.attention.qsa_block_select import qsa_select_blocks

from .test_qsa_indexer_score import CHUNK_STEPS, check_chunks, check_lazy_offsets, empty_state, ints

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
PROFILES = [("bf16", torch.bfloat16), ("fp8", torch.float8_e4m3fn)]


def meta(values):
    return ints(values, "cuda")


def inputs(t, b, dtype):
    gen = torch.Generator(device="cuda").manual_seed(22)
    q = (torch.randn(t, 4, 128, generator=gen, device="cuda") * 1.5).to(dtype)
    k = (torch.randn(b, 1, 128, generator=gen, device="cuda") * 1.5).to(dtype)
    return q, k, meta([0, t]), meta([0, b]), meta([b] * t)


def test_all_fp8_bytes():
    import rl_engine._C as ext

    bits = torch.arange(256, device="cuda", dtype=torch.uint8)
    expected = bits.view(torch.float8_e4m3fn).float()
    actual = ext._qsa_decode_bytes(bits)
    nan = expected.isnan()
    assert torch.equal(actual.isnan(), nan)
    assert nan.nonzero().flatten().tolist() == [127, 255]
    assert_fp32_bits_equal(actual[~nan], expected[~nan])


@pytest.mark.parametrize("t", [1, 3, 4, 5, 16, 128, 1024])
@pytest.mark.parametrize("b", [0, 1, 17, 512, 1024, 4096])
@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_packed_parity(t, b, profile, dtype):
    q, k, qc, kc, vis = inputs(t, b, dtype)
    vis[1::2] = torch.arange(t // 2, device=q.device, dtype=vis.dtype) % (b + 1)
    args = q, k, qc, kc, vis
    actual = qsa_indexer_score_packed_cuda(*args, profile=profile)
    expected = qsa_indexer_score_packed(*args, profile=profile)
    assert_fp32_bits_equal(actual, expected)


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_fp64_accuracy(profile, dtype):
    q, k, qc, kc, vis = inputs(16, 513, dtype)
    vis[::2] = 27
    actual = qsa_indexer_score_packed_cuda(q, k, qc, kc, vis, profile=profile)
    exact = torch.einsum("thd,bd->tbh", q.float().double(), k[:, 0].float().double())
    exact = exact.relu().sum(-1)
    live = torch.arange(len(k), device="cuda") < vis[:, None]
    torch.testing.assert_close(actual[live].double(), exact[live], atol=1e-4, rtol=1e-4)
    assert_fp32_bits_equal(actual[~live], torch.full_like(actual[~live], -torch.inf))


@pytest.mark.parametrize("steps", CHUNK_STEPS)
@pytest.mark.parametrize("axes", [1, 3])
def test_cuda_chunk_compression(steps, axes):
    check_chunks(
        "cuda", steps, axes, qsa_compress_keys_mean4_cuda, qsa_compress_keys_mean4_step_cuda
    )


@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_layouts_batch_reorder_and_width(page_size, profile, dtype):
    n = page_size + 3
    q, keys, _, _, _ = inputs(8, n + 2, dtype)
    # Three queries from request A and five from B split a four-warp tile.
    qc, kc = meta([0, 3, 3, 8]), meta([0, n, n, n + 2])
    seq = meta([0] * 3 + [2] * 5)
    vis = meta([n, 0, n - 1, 1, 2, 0, 2, 1])
    table = meta([[2, -1, 1], [0, -1, -1]]).T
    assert not table.is_contiguous()
    cache = keys.new_zeros(3, page_size, 1, 128)
    cache[2] = keys[:page_size]
    cache[0, :3] = keys[page_size:n]
    cache[1, :2] = keys[n:]
    counts = kc.diff()
    width = n + 4
    packed = qsa_indexer_score_packed_cuda(
        q, keys, qc, kc, vis, logits_width=width, profile=profile
    )
    expected = qsa_indexer_score_packed(q, keys, qc, kc, vis, logits_width=width, profile=profile)
    assert_fp32_bits_equal(packed, expected)
    perm = meta([3, 1, 5, 2, 6, 7, 0, 4]).long()
    # Byte views allow advanced indexing on E4M3FN tensors on older PyTorch.
    shuffled = q.view(torch.uint8)[perm].view(dtype)
    args = shuffled, cache, table, counts, seq[perm], vis[perm]
    got = qsa_indexer_score_paged_cuda(*args, logits_width=width, profile=profile)
    assert_fp32_bits_equal(got, packed[perm])
    assert_fp32_bits_equal(qsa_indexer_score_paged(*args, logits_width=width, profile=profile), got)
    for rows, blocks in [(slice(0, 3), slice(0, n)), (slice(3, 8), slice(n, n + 2))]:
        subq, subk = q[rows], keys[blocks]
        sub = qsa_indexer_score_packed_cuda(
            subq, subk, meta([0, len(subq)]), meta([0, len(subk)]), vis[rows], profile=profile
        )
        assert_fp32_bits_equal(sub, packed[rows, : len(subk)])
        assert torch.isneginf(packed[rows, len(subk) :]).all()
    reverse = qsa_indexer_score_packed_cuda(
        torch.cat((q[3:], q[:3])),
        torch.cat((keys[n:], keys[:n])),
        meta([0, 5, 8]),
        meta([0, 2, n + 2]),
        torch.cat((vis[3:], vis[:3])),
        profile=profile,
    )
    assert_fp32_bits_equal(reverse, torch.cat((packed[3:, :n], packed[:3, :n])))


@pytest.mark.parametrize("profile,dtype", PROFILES)
@pytest.mark.parametrize("elem_stride", [1, 2])
def test_paged_strided_decode(profile, dtype, elem_stride, record_property):
    q, keys, _, _, vis = inputs(1, 32, dtype)
    if elem_stride == 1:
        # Pad each page and each block and misalign some vector loads.
        cache = keys.new_zeros(8192, 17, 1, 129)[:, :16, :, 1:]
    else:
        cache = keys.new_zeros(8192, 16, 1, 256)[..., ::2]
    assert cache.shape == (8192, 16, 1, 128) and not cache.is_contiguous()
    assert cache.stride(-1) == elem_stride
    cache[-1].copy_(keys[:16])
    cache[3].copy_(keys[16:])
    metadata = meta([[8191, 3]]), meta([32]), meta([0]), vis
    kwargs = dict(profile=profile, logits_width=32, validate=False)
    # The golden needs FP32 reduction temporaries only for the scored tile.
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    expected = qsa_indexer_score_paged(q, cache, *metadata, profile=profile)
    golden_extra = torch.cuda.max_memory_allocated() - baseline
    record_property("golden_peak_extra_bytes", golden_extra)
    assert golden_extra <= 1024 * 1024
    contiguous = qsa_indexer_score_paged_cuda(q, cache.contiguous(), *metadata, **kwargs)
    assert_fp32_bits_equal(contiguous, expected)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = qsa_indexer_score_paged_cuda(q, cache, *metadata, **kwargs)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - baseline
    record_property("peak_extra_bytes", extra)
    assert extra < 64 * 1024
    assert_fp32_bits_equal(result, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = qsa_indexer_score_paged_cuda(q, cache, *metadata, **kwargs)
    graph.replay()
    assert_fp32_bits_equal(captured, expected)
    cache[-1].copy_(keys[16:])
    graph.replay()
    assert_fp32_bits_equal(captured, qsa_indexer_score_paged(q, cache, *metadata, profile=profile))


def conjugate_imag_cache(pages):
    shape = (pages, 16, 1, 128)
    if hasattr(torch, "bcomplex32"):
        z = torch.empty(shape, device="cuda", dtype=torch.bcomplex32)
        cache = z.conj().imag
    else:
        # Same interleaved storage and negative bit on older PyTorch releases.
        pairs = torch.empty((*shape, 2), device="cuda", dtype=torch.bfloat16)
        cache = torch._neg_view(pairs[..., 1])
    assert cache.dtype == torch.bfloat16 and cache.is_neg() and cache.stride(-1) == 2
    return cache


def test_paged_neg_decode_and_graph(record_property):
    cache = conjugate_imag_cache(8192)
    page = cache[-1:]
    page.fill_(-1)
    q = torch.ones((1, 4, 128), device="cuda", dtype=cache.dtype)
    metadata = meta([[8191]]), meta([1]), meta([0]), meta([1])
    # Only the last physical page is live. Resolve just that page for the reference.
    small_metadata = meta([[0]]), *metadata[1:]
    expected = qsa_indexer_score_paged(q, page, *small_metadata)
    assert_fp32_bits_equal(expected, torch.zeros_like(expected))
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    golden = qsa_indexer_score_paged(q, cache, *metadata)
    assert torch.cuda.max_memory_allocated() - baseline < 1024 * 1024
    assert_fp32_bits_equal(golden, expected)
    assert_fp32_bits_equal(
        qsa_indexer_score_paged_cuda(q, page.resolve_neg(), *small_metadata), expected
    )
    assert_fp32_bits_equal(qsa_indexer_score_paged_cuda(q, cache, *metadata), expected)

    kwargs = dict(logits_width=1, validate=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = qsa_indexer_score_paged_cuda(q, cache, *metadata, **kwargs)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - baseline
    record_property("peak_extra_bytes", extra)
    assert extra < 64 * 1024
    assert_fp32_bits_equal(actual, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = qsa_indexer_score_paged_cuda(q, cache, *metadata, **kwargs)
    graph.replay()
    assert_fp32_bits_equal(captured, expected)
    page.fill_(1)
    graph.replay()
    assert_fp32_bits_equal(captured, torch.full_like(expected, 512.0))


@pytest.mark.parametrize("elem_stride", [1, 2])
def test_paged_neg_tiled_edge_bits(elem_stride):
    q, keys, _, _, vis = inputs(6, 16, torch.bfloat16)
    keys[0].fill_(0.0)
    keys[1].fill_(-0.0)
    keys[2, 0, 5] = torch.nan
    if elem_stride == 1:
        cache = torch._neg_view(keys.reshape(1, 16, 1, 128))
    else:
        cache = conjugate_imag_cache(1)
        torch._neg_view(cache).copy_(keys.reshape_as(cache))
    assert cache.is_neg() and cache.stride(-1) == elem_stride
    metadata = meta([[0]]), meta([16]), torch.zeros_like(vis), vis
    expected = qsa_indexer_score_paged(q, cache, *metadata)
    actual = qsa_indexer_score_paged_cuda(q, cache, *metadata)
    assert_fp32_bits_equal(actual, expected)
    assert_fp32_bits_equal(actual, qsa_indexer_score_paged_cuda(q, cache.resolve_neg(), *metadata))


@pytest.mark.parametrize("elem_stride", [1, 2])
def test_paged_fp8_neg_operands(elem_stride):
    q, keys, _, _, vis = inputs(6, 16, torch.float8_e4m3fn)
    bits = keys.view(torch.uint8)
    bits[0].fill_(0x00)
    bits[1].fill_(0x80)
    bits[2, 0, 5] = 0x7F
    bits[3, 0, 5] = 0xFF
    cache = keys.new_empty(1, 16, 1, 128 * elem_stride)[..., ::elem_stride]
    cache.copy_(keys.reshape_as(cache))
    cache = torch._neg_view(cache)
    assert cache.is_neg() and cache.stride(-1) == elem_stride
    metadata = meta([[0]]), meta([16]), torch.zeros_like(vis), vis
    for query in (q, torch._neg_view(q)):
        args = query, cache, *metadata
        actual = qsa_indexer_score_paged_cuda(*args, profile="fp8")
        expected = qsa_indexer_score_paged(*args, profile="fp8")
        assert_fp32_bits_equal(actual, expected)


@pytest.mark.parametrize("profile,dtype", PROFILES)
@pytest.mark.parametrize("stride", [1, 2])
def test_packed_neg_operands(profile, dtype, stride):
    q, k, _, _, _ = inputs(3 * stride, 8 * stride, dtype)
    q, k = q[::stride], k[::stride]
    qc, kc, vis = meta([0, 3]), meta([0, 8]), meta([8] * 3)
    vis = torch._neg_view(-vis)
    for query, keys in [(torch._neg_view(q), k), (q, torch._neg_view(k))]:
        args = query, keys, qc, kc, vis
        actual = qsa_indexer_score_packed_cuda(*args, profile=profile)
        expected = qsa_indexer_score_packed(*args, profile=profile)
        assert_fp32_bits_equal(actual, expected)


@pytest.mark.parametrize("inference", [False, True])
def test_cuda_compression_lazy_offsets(inference):
    with torch.inference_mode(inference):
        check_lazy_offsets("cuda", qsa_compress_keys_mean4_cuda, qsa_compress_keys_mean4_step_cuda)


def test_compress_contiguous_neg_operands():
    raw = torch.ones((4, 1, 128), device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(4, device="cuda")
    state = empty_state(raw, pos, 1)
    state.tail_keys = torch._neg_view(torch.full_like(state.tail_keys, 5))
    state.tail_len = torch._neg_view(meta([-1]))
    state.tail_first_pos = torch._neg_view(pos.new_tensor([7]))
    pooled, cu, first, tail = qsa_compress_keys_mean4_step_cuda(
        torch._neg_view(raw), meta([0, 4]), torch._neg_view(pos), state
    )
    assert cu.tolist() == [0, 1] and first.tolist() == [-7]
    assert (pooled == -2).all()
    assert tail.tail_len.tolist() == [1] and tail.tail_first_pos.tolist() == [-3]
    assert (tail.tail_keys[0, 0] == -1).all()


@pytest.mark.parametrize("profile,dtype", PROFILES)
@pytest.mark.parametrize("elem_stride", [0, 1, 2])
def test_graph_snapshots(profile, dtype, elem_stride):
    q, k, _, _, _ = inputs(7, 48, dtype)
    if elem_stride == 0:
        cache = k[..., :1].reshape(3, 16, 1, 1).expand(-1, -1, -1, 128)
    else:
        cache = k.new_empty(3, 17, 1, 128 * elem_stride + 1)[:, :16, :, 1::elem_stride]
        cache.copy_(k.reshape(3, 16, 1, 128))
    assert cache.stride(-1) == elem_stride
    pages, counts, seq, vis = (
        meta([[2], [0]]),
        meta([8, 12]),
        meta([0, 1, 0, 1, 1, 0, 1]),
        meta([8] * 7),
    )
    args = q, cache, pages, counts, seq, vis
    op = QsaIndexerScoreCudaOp()
    assert op.provenance(profile)["actual_backend"] == "cuda"
    width = validate_qsa_paged_metadata(*args, profile=profile)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op.paged(*args, logits_width=width, validate=False, profile=profile)
    for p, v in [(pages.clone(), vis.clone()), (meta([[1], [2]]), meta([0, 10, 4, 8, 11, 1, 2]))]:
        snapshot = q, cache, p, counts, seq, v
        validate_qsa_paged_metadata(*snapshot, logits_width=width, profile=profile)
        expected = op.paged(*snapshot, logits_width=width, profile=profile)
        assert_fp32_bits_equal(expected, qsa_indexer_score_paged(*snapshot, profile=profile))
        pages.copy_(p)
        vis.copy_(v)
        graph.replay()
        assert_fp32_bits_equal(result, expected)
    with pytest.raises(ValueError):
        validate_qsa_paged_metadata(
            q,
            cache,
            pages,
            counts,
            seq,
            vis.new_full(vis.shape, 13),
            logits_width=width,
            profile=profile,
        )


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_packed_graph_snapshots(profile, dtype):
    q, k, _, _, _ = inputs(7, 19, dtype)
    initial = meta([0, 3, 7]), meta([0, 9, 19]), meta([7, 8, 9, 10, 1, 3, 5])
    updated = meta([0, 0, 7]), meta([0, 8, 19]), meta([11, 0, 9, 10, 7, 2, 1])
    static = tuple(x.clone() for x in initial)
    opts = dict(logits_width=11, profile=profile)
    validate_qsa_packed_metadata(q, k, *static, **opts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = qsa_indexer_score_packed_cuda(q, k, *static, validate=False, **opts)
    for snapshot in (initial, updated):
        validate_qsa_packed_metadata(q, k, *snapshot, **opts)
        expected = qsa_indexer_score_packed(q, k, *snapshot, **opts)
        assert_fp32_bits_equal(qsa_indexer_score_packed_cuda(q, k, *snapshot, **opts), expected)
        for dst, src in zip(static, snapshot, strict=True):
            dst.copy_(src)
        graph.replay()
        assert_fp32_bits_equal(result, expected)
    with pytest.raises(ValueError):
        validate_qsa_packed_metadata(q, k, updated[0], initial[1], updated[2], **opts)


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_top512_smoke(profile, dtype):
    q, k, qc, kc, _ = inputs(3, 513, dtype)
    q.zero_()
    vis = qsa_visible_blocks(meta([0, 11, 2051]))
    logits = qsa_indexer_score_packed_cuda(q, k, qc, kc, vis, profile=profile)
    starts = torch.zeros_like(vis)
    ids = stable_topk_per_row_cuda(logits, starts, vis, top_k=512)
    assert torch.equal(ids, stable_topk_per_row(logits, starts, vis, 512))
    assert ids[0].tolist() == [-1] * 512
    assert ids[1].tolist() == [2, 1, 0] + [-1] * 509
    assert ids[2].tolist() == list(range(512, 0, -1))


@pytest.mark.parametrize("profile,dtype", PROFILES)
@pytest.mark.parametrize("width", [2, 4])
def test_qw4_23_request_local_scores(profile, dtype, width):
    # Even with extra padding, the second request starts at column zero.
    contract = QSABlockSelectContract(block_topk=512, compress_ratio=4)
    q = torch.ones(2, 4, 128, device="cuda").to(dtype)
    keys = meta([1, 2, 3, 1])[:, None].expand(4, 128).contiguous().to(dtype)
    pos = meta([7, 7])
    vis = qsa_visible_blocks(pos)
    opts = dict(profile=profile, logits_width=width)
    packed = qsa_indexer_score_packed_cuda(q, keys, meta([0, 1, 2]), meta([0, 2, 4]), vis, **opts)
    paged = qsa_indexer_score_paged_cuda(
        q, keys.reshape(2, 2, 1, 128), meta([[0], [1]]), meta([2, 2]), meta([0, 1]), vis, **opts
    )
    assert_fp32_bits_equal(packed, paged)
    selected = qsa_select_blocks(packed, pos, contract=contract, max_position=7)
    assert selected[:, :2].tolist() == [[1, 0], [0, 1]]
    assert (selected[:, 2:] == -1).all()
    assert torch.equal(selected, qsa_select_blocks(paged, pos, contract=contract, impl="golden"))


def test_selection_diagnostics():
    from benchmarks.benchmark_qsa_indexer_score import selection_metrics

    # One empty row, one change in order only, and one change in membership.
    ends = torch._neg_view(meta([0, -3, -513]))
    strict = torch.arange(513, device="cuda", dtype=torch.float32).repeat(3, 1)
    strict[0] = -torch.inf
    strict[1, 3:] = -torch.inf
    other = strict.clone()
    other[0] = torch.nan
    other[1, 3:] = torch.nan
    other[1, :2] = strict[1, :2].flip(0)
    other[2, 0] = 2.0
    assert selection_metrics(strict, other, ends) == (1, 2, 2.0)
    assert selection_metrics(strict, other, torch.zeros_like(ends)) == (0, 0, 0.0)


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_edge_bits(profile, dtype):
    q = torch.ones(6, 4, 128, device="cuda")
    k = torch.ones(5, 128, device="cuda")
    q[0] = -0.0
    q[1] = -1.0
    k[1, 0] = torch.nan
    if profile == "bf16":
        k[2, 0] = torch.inf
        k[3, 0] = -torch.inf
        k[4, :2] = torch.finfo(dtype).max
        q[2, :, :2] = 2  # finite BF16 product overflows
        q[3, :, 0] = 2
        q[3, :, 1] = -2  # opposite signs overflow at neighboring leaves
        q[4, :, 2:] = 0
        q[4, :, :2] = 2**-126
        k[0, :2] = 2**-7  # subnormal FP32 products
    else:
        k[2, :2] = 448
        k[3, :2] = -448
        k[4, :2] = 2**-9
    args = q.to(dtype), k.to(dtype), meta([0, 6]), meta([0, 5]), meta([5] * 6)
    got = qsa_indexer_score_packed_cuda(*args, profile=profile)
    assert_fp32_bits_equal(got, qsa_indexer_score_packed(*args, profile=profile))
    assert got[0, 0].view(torch.int32) == got[1, 0].view(torch.int32) == 0
    assert got[:, 1].isnan().all()
    if profile == "bf16":
        assert got[2, 4].isposinf() and got[3, 4].isnan()
        assert got[4, 0] > 0


def test_fp8_neg_query_without_page_slots():
    q, k, _, _, _ = inputs(1, 16, torch.float8_e4m3fn)
    args = torch._neg_view(q), k[None], meta([[]]), meta([0]), meta([0]), meta([0])
    for width in (None, 2):
        opts = dict(logits_width=width, profile="fp8")
        expected = torch.full((1, width or 0), -torch.inf, device="cuda")
        assert_fp32_bits_equal(qsa_indexer_score_paged_cuda(*args, **opts), expected)
        assert_fp32_bits_equal(qsa_indexer_score_paged(*args, **opts), expected)


def test_zero_request_structure_before_launch():
    import rl_engine._C as ext

    # A zero-width output cannot launch a scoring kernel, even without the guard.
    q, k, _, _, vis = inputs(6, 1, torch.bfloat16)
    vis.zero_()
    packed = q, k[:0], meta([0]), meta([0]), vis
    paged = q, k[None], meta([[0]])[:0], vis[:0], vis, vis
    for public, native, args in [
        (qsa_indexer_score_packed_cuda, ext.qsa_score_packed, packed),
        (qsa_indexer_score_paged_cuda, ext.qsa_score_paged, paged),
    ]:
        with pytest.raises(ValueError, match="request"):
            public(*args, logits_width=0, validate=False)
        with pytest.raises(ValueError, match="request"):
            native(*args, 0)


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_empty_and_strided(profile, dtype):
    q, k, qc, kc, vis = inputs(8, 13, dtype)
    for width in (0, 19):
        out = qsa_indexer_score_packed_cuda(
            q[:0],
            k[:0],
            meta([0]),
            meta([0]),
            vis[:0],
            logits_width=width,
            validate=False,
            profile=profile,
        )
        assert out.shape == (0, width)
    args = q[::2], k[::2], meta([0, 4]), meta([0, 7]), meta([0, 2, 3, 7])
    assert_fp32_bits_equal(
        qsa_indexer_score_packed_cuda(*args, profile=profile),
        qsa_indexer_score_packed(*args, profile=profile),
    )
    with pytest.raises(ValueError):
        qsa_indexer_score_packed_cuda(
            q, k, qc, kc.cpu(), vis, logits_width=13, validate=False, profile=profile
        )


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_chunked_packed_and_paged_pipeline(profile, dtype):
    # Advance request A by three tokens and B by one. Swap their state slots
    # before the next chunk completes two groups in B and one in A.
    q, _, _, _, _ = inputs(2, 0, dtype)
    raw = torch.randn(12, 1, 128, generator=torch.Generator().manual_seed(79)).bfloat16().cuda()
    pos = torch.arange(36, device="cuda").reshape(12, 3) // 2

    full, full_cu, first = qsa_compress_keys_mean4_cuda(raw, meta([0, 4, 12]), pos)
    start = torch.cat((raw[:3], raw[4:5]))
    start_pos = torch.cat((pos[:3], pos[4:5]))
    pool, cu, _, state = qsa_compress_keys_mean4_step_cuda(
        start, meta([0, 3, 4]), start_pos, empty_state(raw, pos, 2)
    )
    assert len(pool) == 0 and cu.tolist() == [0, 0, 0]
    state = type(state)(
        state.tail_keys.flip([0]), state.tail_len.flip([0]), state.tail_first_pos.flip([0])
    )
    finish = torch.cat((raw[5:], raw[3:4]))
    finish_pos = torch.cat((pos[5:], pos[3:4]))
    pool, cu, chunk_first, state = qsa_compress_keys_mean4_step_cuda(
        finish, meta([0, 7, 8]), finish_pos, state
    )
    perm = torch.tensor([1, 2, 0], device="cuda")
    assert torch.equal(pool.view(torch.int16), full[perm].view(torch.int16))
    assert torch.equal(chunk_first, first[perm])
    assert cu.tolist() == [0, 2, 3] and state.tail_len.tolist() == [0, 0]

    vis = meta([1, 2])
    qcu = meta([0, 1, 2])
    expected = qsa_indexer_score_packed(q, full.to(dtype), qcu, full_cu, vis, profile=profile)
    chunk = qsa_indexer_score_packed_cuda(
        q.view(torch.uint8).flip([0]).view(dtype),
        pool.to(dtype),
        qcu,
        cu,
        vis.flip([0]),
        profile=profile,
    )
    assert_fp32_bits_equal(chunk.flip([0]), expected)
    pages = pool.new_zeros(2, 16, 1, 128)
    pages[0, :2] = pool[:2]
    pages[1, :1] = pool[2:]
    paged = qsa_indexer_score_paged_cuda(
        q, pages.to(dtype), meta([[1], [0]]), vis, meta([0, 1]), vis, profile=profile
    )
    assert_fp32_bits_equal(paged, expected)


@pytest.mark.parametrize("profile,dtype", PROFILES)
def test_unaligned_storage_offset(profile, dtype):
    q, k, qc, kc, vis = inputs(8, 17, dtype)

    def unaligned(x):
        backing = x.new_empty(x.numel() + 1)
        result = backing[1:].view_as(x)
        return result.copy_(x)

    args = unaligned(q), unaligned(k), qc, kc, vis
    assert_fp32_bits_equal(
        qsa_indexer_score_packed_cuda(*args, profile=profile),
        qsa_indexer_score_packed(*args, profile=profile),
    )
