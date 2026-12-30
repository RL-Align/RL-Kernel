# SPDX-License-Identifier: Apache-2.0
"""INK-56 batch-invariant Inkling 2 attention: accuracy, mode/batch invariance, backward."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

HQ, HKV, D, E = 24, 8, 128, 1024
GROUP = HQ // HKV


def _strict():
    from rl_engine.models.inkling2 import strict_attention

    return strict_attention


def _inputs(lengths, seed, device="cuda", extent=E, qk_scale=0.8):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = sum(lengths)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(device)

    # q/k roughly at the Miles L2-clip scale (|q| <= 22.6), v RMS-normalized.
    q = rnd(total, HQ, D, scale=qk_scale).bfloat16()
    k = rnd(total, HKV, D, scale=qk_scale).bfloat16()
    v = rnd(total, HKV, D).bfloat16()
    rel = rnd(total, HQ, extent, scale=0.5).bfloat16()
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)), dtype=torch.int32, device=device)
    return q, k, v, rel, cu


def _reference(q, k, v, rel, cu, window, scale=None):
    """Dense fp32 reference of Miles ``relative_attention`` (differentiable)."""
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    extent = rel.shape[-1]
    outs, lses = [], []
    bounds = cu.tolist()
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = b - a
        if n == 0:
            continue
        qd = q[a:b].float()
        kd = k[a:b].float().repeat_interleave(GROUP, 1)
        vd = v[a:b].float().repeat_interleave(GROUP, 1)
        pos = torch.arange(n, device=q.device)
        dist = pos[:, None] - pos[None, :]
        keep = dist >= 0
        if window is not None:
            keep = keep & (dist <= window)
        idx = dist.clamp(0, extent - 1)
        bias = rel[a:b].float().permute(1, 0, 2).gather(-1, idx.expand(HQ, n, n))
        scores = torch.einsum("qhd,khd->hqk", qd, kd) * scale
        scores = scores + torch.where(keep & (dist < extent), bias, torch.zeros_like(bias))
        scores = scores.masked_fill(~keep, float("-inf"))
        lse = torch.logsumexp(scores, -1)
        out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, -1), vd)
        outs.append(out)
        lses.append(lse.transpose(0, 1))
    return torch.cat(outs), torch.cat(lses)


LAYOUTS = [
    pytest.param([1500, 700, 64, 1, 130], 1023, 0.8, id="local-1023-packed"),
    pytest.param([1300, 65, 1, 640], None, 0.8, id="full-packed"),
    pytest.param([300, 129, 77], 100, 0.8, id="local-100"),
    # |q| = |k| = 22.6 (the Miles L2-clip threshold): peaked softmax.
    pytest.param([1200, 300], 1023, 2.0, id="local-1023-peaked"),
    # window wider than the bias extent: masked / plain / masked tile segments
    pytest.param([2000, 90], 1500, 0.8, id="window-1500-beyond-extent"),
]


@pytest.mark.parametrize("lengths,window,qk_scale", LAYOUTS)
def test_forward_matches_dense_reference(lengths, window, qk_scale):
    sa = _strict()
    q, k, v, rel, cu = _inputs(lengths, seed=1, qk_scale=qk_scale)
    out, lse = sa.strict_relative_attention(
        q, k, v, rel, cu, is_local=window is not None, sliding_window=(window or 0) + 1
    )
    ref_out, ref_lse = _reference(q, k, v, rel, cu, window)
    assert out.dtype == torch.float32 and lse.dtype == torch.float32
    assert out.shape == (q.shape[0], HQ, D) and lse.shape == (q.shape[0], HQ)
    torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(out, ref_out, atol=1.5e-2, rtol=1e-2)


def _paged_cache(k, v, cu, page_size, seed):
    """Scatter each document's K/V into randomly permuted pages of a cache."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bounds = cu.tolist()
    lens = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    pages = [(n + page_size - 1) // page_size for n in lens]
    total_pages = sum(pages) + 3
    perm = torch.randperm(total_pages, generator=gen).tolist()
    k_cache = torch.full(
        (total_pages * page_size, HKV, D), float("nan"), dtype=k.dtype, device=k.device
    )
    v_cache = torch.full_like(k_cache, float("nan"))
    table = torch.zeros((len(lens), max(pages)), dtype=torch.int32)
    used = 0
    for i, (a, n) in enumerate(zip(bounds[:-1], lens)):
        for p in range(pages[i]):
            page = perm[used]
            used += 1
            table[i, p] = page
            lo, hi = p * page_size, min(n, (p + 1) * page_size)
            k_cache[page * page_size : page * page_size + hi - lo] = k[a + lo : a + hi]
            v_cache[page * page_size : page * page_size + hi - lo] = v[a + lo : a + hi]
    return k_cache, v_cache, table.to(k.device)


@pytest.mark.parametrize("pack", [False, True, None], ids=["unpacked", "gqa-packed", "auto"])
@pytest.mark.parametrize("window", [1023, None])
def test_training_chunked_prefill_and_paged_decode_are_bitwise_identical(window, pack):
    """Every non-training call also runs with the query heads of a KV head packed into one
    tile (``pack_gqa``); the rows still match the unpacked training call bit for bit."""
    sa = _strict()
    lengths = [1400, 333, 64, 1]
    q, k, v, rel, cu = _inputs(lengths, seed=2)
    is_local = window is not None
    ref_out, ref_lse = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
    n_variants = _n_compiled_variants()
    bounds = cu.tolist()

    # (b) chunked prefill: each document split into chunks of one size, every chunk one
    # sequence of a single batched launch (in shuffled order), K/V = the whole document
    # buffer (contiguous); only positions up to the chunk end may be read.
    gen = torch.Generator().manual_seed(4)
    for chunk in (1, 37, 64, 200, 513):
        pieces = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            for s in range(0, b - a, chunk):
                pieces.append((a, s, min(chunk, b - a - s)))
        pieces = [pieces[i] for i in torch.randperm(len(pieces), generator=gen).tolist()]
        cu_q, starts, kv_starts, rows = [0], [], [], []
        for a, s, n in pieces:
            cu_q.append(cu_q[-1] + n)
            starts.append(s)
            kv_starts.append(a)
            rows.append(torch.arange(a + s, a + s + n))
        rows = torch.cat(rows).cuda()
        dev = dict(dtype=torch.int32, device="cuda")
        out, lse = sa.strict_relative_attention_chunk(
            q[rows],
            k,
            v,
            rel[rows],
            torch.tensor(cu_q, **dev),
            torch.tensor(starts, **dev),
            torch.tensor(kv_starts, **dev),
            is_local=is_local,
            pack_gqa=pack,
        )
        assert torch.equal(out, ref_out[rows]), f"chunk={chunk}"
        assert torch.equal(lse, ref_lse[rows]), f"chunk={chunk}"

    assert _n_compiled_variants() == n_variants  # (b) reused the kernel of (a)

    # (c) paged decode: every token of every document as its own decode query (batch of
    # all of them), K/V read from randomly permuted 128-token pages (unused slots NaN).
    k_cache, v_cache, table = _paged_cache(k, v, cu, 128, seed=3)
    seq_of_row = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).cuda()
    pos = torch.cat([torch.arange(n) for n in lengths]).cuda()
    n_tok = q.shape[0]
    cu_q = torch.arange(n_tok + 1, dtype=torch.int32, device="cuda")
    out, lse = sa.strict_relative_attention_paged(
        q,
        k_cache,
        v_cache,
        rel,
        cu_q,
        pos.int(),
        table[seq_of_row],
        is_local=is_local,
        pack_gqa=pack,
    )
    assert torch.equal(out, ref_out)
    assert torch.equal(lse, ref_lse)

    # paged prefill (whole documents through the page table) also matches.
    out, lse = sa.strict_relative_attention_paged(
        q,
        k_cache,
        v_cache,
        rel,
        cu,
        torch.zeros(len(lengths), dtype=torch.int32, device="cuda"),
        table,
        is_local=is_local,
        pack_gqa=pack,
    )
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)
    # Decode never reads past the query: a cache that is NaN after it gives the same bits.
    probes = [0, 1, 63, 64, 127, 1000, 1023, 1024, 1087, 1399]
    rows = torch.tensor(probes, device="cuda")
    k_nan = k[:1400].repeat(len(probes), 1, 1)
    v_nan = v[:1400].repeat(len(probes), 1, 1)
    for i, p in enumerate(probes):
        k_nan[i * 1400 + p + 1 : (i + 1) * 1400] = float("nan")
        v_nan[i * 1400 + p + 1 : (i + 1) * 1400] = float("nan")
    dev = dict(dtype=torch.int32, device="cuda")
    out, lse = sa.strict_relative_attention_chunk(
        q[rows],
        k_nan,
        v_nan,
        rel[rows],
        torch.arange(len(probes) + 1, **dev),
        rows.int(),
        torch.arange(len(probes), **dev) * 1400,
        is_local=is_local,
        pack_gqa=pack,
    )
    assert torch.equal(out, ref_out[rows]) and torch.equal(lse, ref_lse[rows])
    # contiguous (a)/(b) share one compiled kernel, paged (c) adds at most one more
    assert _n_compiled_variants() <= n_variants + 1


def _n_compiled_variants():
    """Number of compiled forward kernels (one per K/V layout and window)."""
    from rl_engine.backends.shared.triton.attention import inkling2_attention as kern

    caches = getattr(kern._ink2_attn_fwd_kernel, "device_caches", None) or {}
    return sum(len(cache[0]) for cache in caches.values())


@pytest.mark.parametrize("batch", [1, 8, 32])
def test_rows_do_not_depend_on_batch_or_packing(batch):
    sa = _strict()
    gen = torch.Generator().manual_seed(batch)
    probe = [1100]
    others = torch.randint(1, 900, (batch - 1,), generator=gen).tolist()
    q1, k1, v1, rel1, cu1 = _inputs(probe, seed=7)
    for is_local in (True, False):
        alone = sa.strict_relative_attention(q1, k1, v1, rel1, cu1, is_local=is_local)
        for slot in sorted({0, (batch - 1) // 2, batch - 1}):
            lengths = others[:slot] + probe + others[slot:]
            q, k, v, rel, cu = _inputs(lengths, seed=11 + slot)
            a = int(cu[slot])
            sl = slice(a, a + probe[0])
            q[sl], k[sl], v[sl], rel[sl] = q1, k1, v1, rel1
            out, lse = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
            assert torch.equal(out[sl], alone[0]) and torch.equal(lse[sl], alone[1])


@pytest.mark.parametrize("lengths,window,qk_scale", LAYOUTS)
def test_backward_deterministic_and_close_to_reference(lengths, window, qk_scale):
    sa = _strict()
    q, k, v, rel, cu = _inputs(lengths, seed=5, qk_scale=qk_scale)
    is_local = window is not None
    sw = (window or 0) + 1
    gen = torch.Generator().manual_seed(6)
    g_out = torch.randn(q.shape, generator=gen).cuda()
    g_lse = torch.randn(q.shape[:2], generator=gen).cuda()

    def run():
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
        out, lse = sa.strict_relative_attention(*leaves, cu, is_local=is_local, sliding_window=sw)
        torch.autograd.backward((out, lse), (g_out, g_lse))
        return [t.grad for t in leaves]

    first, second = run(), run()
    for a, b in zip(first, second):
        assert torch.equal(a, b)
    leaves = [t.detach().float().requires_grad_(True) for t in (q, k, v, rel)]
    ref_out, ref_lse = _reference(*leaves, cu, window)
    torch.autograd.backward((ref_out, ref_lse), (g_out, g_lse))
    for name, got, ref in zip("q k v rel".split(), first, leaves):
        ref = ref.grad
        err = (got.float() - ref).norm() / ref.norm().clamp_min(1e-12)
        assert err < 1e-2, f"d{name} relative error {err:.3e}"


def test_backward_rows_do_not_depend_on_packing():
    """Gradients of one document are the same alone or packed with others."""
    sa = _strict()
    q1, k1, v1, rel1, cu1 = _inputs([900], seed=21)
    gen = torch.Generator().manual_seed(22)
    g_out1 = torch.randn(q1.shape, generator=gen).cuda()
    g_lse1 = torch.randn(q1.shape[:2], generator=gen).cuda()

    def grads(q, k, v, rel, cu, g_out, g_lse):
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
        out, lse = sa.strict_relative_attention(*leaves, cu, is_local=True)
        torch.autograd.backward((out, lse), (g_out, g_lse))
        return [t.grad for t in leaves]

    alone = grads(q1, k1, v1, rel1, cu1, g_out1, g_lse1)
    q, k, v, rel, cu = _inputs([333, 900, 70], seed=23)
    sl = slice(333, 1233)
    q[sl], k[sl], v[sl], rel[sl] = q1, k1, v1, rel1
    g_out = torch.randn(q.shape, generator=gen).cuda()
    g_lse = torch.randn(q.shape[:2], generator=gen).cuda()
    g_out[sl], g_lse[sl] = g_out1, g_lse1
    packed = grads(q, k, v, rel, cu, g_out, g_lse)
    for a, b in zip(alone, packed):
        assert torch.equal(a, b[sl])


def test_bf16_output_and_positions_helper():
    sa = _strict()
    pos = torch.tensor([0, 1, 2, 0, 1, 0], device="cuda")
    assert sa.cu_seqlens_from_positions(pos).tolist() == [0, 3, 5, 6]
    q, k, v, rel, cu = _inputs([200, 70], seed=9)
    out32, lse32 = sa.strict_relative_attention(q, k, v, rel, cu, is_local=True)
    out16, lse16 = sa.strict_relative_attention(
        q, k, v, rel, cu, is_local=True, out_dtype=torch.bfloat16
    )
    assert out16.dtype == torch.bfloat16
    assert torch.equal(out16, out32.bfloat16()) and torch.equal(lse16, lse32)


@pytest.mark.parametrize("q_heads,kv_heads", [(4, 4), (8, 4), (16, 2)])
def test_gqa_packing_other_group_sizes(q_heads, kv_heads):
    """Packed decode equals the unpacked training call for group sizes 1, 2 and 8."""
    sa = _strict()
    gen = torch.Generator().manual_seed(q_heads * 10 + kv_heads)
    lengths = [700, 130, 1]
    total = sum(lengths)
    q = (torch.randn(total, q_heads, D, generator=gen) * 0.8).bfloat16().cuda()
    k = (torch.randn(total, kv_heads, D, generator=gen) * 0.8).bfloat16().cuda()
    v = torch.randn(total, kv_heads, D, generator=gen).bfloat16().cuda()
    rel = (torch.randn(total, q_heads, E, generator=gen) * 0.5).bfloat16().cuda()
    cu = torch.tensor([0, 700, 830, 831], dtype=torch.int32, device="cuda")
    pos = torch.cat([torch.arange(n) for n in lengths]).int().cuda()
    kv_starts = torch.repeat_interleave(cu[:-1].cpu(), torch.tensor(lengths)).int().cuda()
    cu_q = torch.arange(total + 1, dtype=torch.int32, device="cuda")
    for is_local in (True, False):
        ref = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
        for pack in (False, True):
            out = sa.strict_relative_attention_chunk(
                q, k, v, rel, cu_q, pos, kv_starts, is_local=is_local, pack_gqa=pack
            )
            assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])


@pytest.mark.parametrize("qk_scale", [0.8, 2.0])
@pytest.mark.parametrize("window", [1023, None, 100, 1500])
def test_decode_row_tile_gives_the_training_bits(window, qk_scale):
    """16-row decode tiles against the 64-row tile and the training call, over every position
    of the documents in batches of 64 queries, for the FP32 context and the LSE."""
    from rl_engine.backends.shared.triton.attention import inkling2_attention as kern

    if torch.cuda.get_device_capability()[0] != 10 or not kern.triton.__version__.startswith(
        kern.DECODE_TILE_TRITON
    ):
        pytest.skip("the decode tile is used on SM100 with the Triton release it was read from")
    lengths = [2300, 900, 65, 1]
    q, k, v, rel, cu = _inputs(lengths, seed=51, qk_scale=qk_scale)
    meta = kern.varlen_attention_meta(cu, q.shape[0], GROUP)
    kw = dict(window=window, scale=D**-0.5, out_dtype=torch.float32)
    ref, ref_lse = kern.inkling2_attention_varlen(q, k, v, rel, None, meta=meta, **kw)
    k_cache, v_cache, table = _paged_cache(k, v, cu, 128, seed=52)
    seq = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).cuda()
    pos = torch.cat([torch.arange(n) for n in lengths]).int().cuda()
    order = torch.randperm(q.shape[0], generator=torch.Generator().manual_seed(53)).cuda()
    for start in range(0, len(order), 64):
        rows = order[start : start + 64]
        cu_q = torch.arange(len(rows) + 1, dtype=torch.int32, device="cuda")
        for tile in (None, 64):
            pmeta = kern.paged_attention_meta(
                cu_q, pos[rows], table[seq[rows]], 128, len(rows), GROUP, row_tile=tile
            )
            assert pmeta.row_tile == (tile or kern.DECODE_ROW_TILE)
            out, lse = kern.inkling2_attention_paged(
                q[rows], k_cache, v_cache, rel[rows], None, None, None,
                page_size=128, meta=pmeta, **kw,
            )  # fmt: skip
            assert torch.equal(out, ref[rows]) and torch.equal(lse, ref_lse[rows]), (start, tile)


def test_decode_row_tile_is_only_for_decode_batches():
    from rl_engine.backends.shared.triton.attention import inkling2_attention as kern

    dev = dict(dtype=torch.int32, device="cuda")

    def tile(tokens_per_seq, seqs, pack=None):
        cu = torch.arange(seqs + 1, **dev) * tokens_per_seq
        table = torch.zeros((seqs, 8), **dev)
        start = torch.zeros(seqs, **dev)
        n = tokens_per_seq * seqs
        return kern.paged_attention_meta(cu, start, table, 128, n, GROUP, pack).row_tile

    assert tile(1, 64, pack=False) == 64  # unpacked
    assert tile(5, 64) == 64  # more than one small tile of positions per sequence
    assert tile(1, 513) == 64  # above DECODE_MAX_TOKENS


@pytest.mark.parametrize("block_m", [4, 16, 64])
def test_block_grid_covers_every_block(block_m):
    """The launch grid holds every block, and one program per sequence for one query each."""
    from rl_engine.backends.shared.triton.attention import inkling2_attention as kern

    gen = torch.Generator().manual_seed(61)
    for lens in ([1], [1] * 16, [0, 2, 0, 5], [70, 1, 0, 33], [64], [2] * 9):
        q_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
        for _ in range(8):
            starts = torch.randint(0, 200, (len(lens),), generator=gen).int().cuda()
            blk_seq, cu_blk, grid = kern._block_table(starts, q_lens, sum(lens), block_m)
            assert int(cu_blk[-1]) <= grid <= sum(lens) and blk_seq.numel() == grid
            assert torch.equal(
                torch.bincount(blk_seq.long(), minlength=len(lens) + 1)[: len(lens)],
                (cu_blk[1:] - cu_blk[:-1]).long(),
            )


def test_cuda_graph_capture_and_replay():
    """Paged decode (packed / unpacked), chunked prefill and training forward + backward are
    capturable in a CUDA graph (no host sync) and replay bitwise like eager calls."""
    sa = _strict()
    lengths = [700, 300, 129]
    q, k, v, rel, cu = _inputs(lengths, seed=31)
    k_cache, v_cache, table = _paged_cache(k, v, cu, 128, seed=32)
    n = len(lengths)
    dev = dict(dtype=torch.int32, device="cuda")
    last = (cu[1:] - 1).long()
    s_q, s_rel = q[last].clone(), rel[last].clone()
    s_pos = (cu[1:] - cu[:-1] - 1).to(torch.int32)
    s_cu = torch.arange(n + 1, **dev)
    calls = {
        "decode-packed": lambda: sa.strict_relative_attention_paged(
            s_q, k_cache, v_cache, s_rel, s_cu, s_pos, table, is_local=True, pack_gqa=True
        ),
        "decode-unpacked": lambda: sa.strict_relative_attention_paged(
            s_q, k_cache, v_cache, s_rel, s_cu, s_pos, table, is_local=False, pack_gqa=False
        ),
        "chunk": lambda: sa.strict_relative_attention_chunk(
            s_q, k, v, s_rel, s_cu, s_pos, cu[:-1].clone(), is_local=True
        ),
    }
    stream = torch.cuda.Stream()
    for name, fn in calls.items():
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()  # warm-up / compile outside the graph
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g, lse_g = fn()
        for step in range(3):  # new inputs in the same buffers, as a decode loop does
            s_q.copy_(q[last - step])
            s_rel.copy_(rel[last - step])
            s_pos.copy_((cu[1:] - cu[:-1] - 1 - step).to(torch.int32))
            graph.replay()
            out_e, lse_e = fn()
            assert torch.equal(out_g, out_e) and torch.equal(lse_g, lse_e), (name, step)

    # training forward + backward in one graph
    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
    g_out = torch.randn(q.shape, device="cuda")
    g_lse = torch.randn(q.shape[:2], device="cuda")

    def train_step():
        for t in leaves:
            t.grad = None
        out, lse = sa.strict_relative_attention(*leaves, cu, is_local=True)
        torch.autograd.backward((out, lse), (g_out, g_lse))
        return out

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        train_step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = train_step()
    graph.replay()
    grads_g = [t.grad.clone() for t in leaves]
    out_e = train_step()
    assert torch.equal(out_g, out_e)
    for a, b in zip(grads_g, leaves):
        assert torch.equal(a, b.grad)


def test_reused_meta_gives_the_same_bits():
    """One AttentionMeta per batch / decode step, reused by every layer, changes no bit."""
    sa = _strict()
    lengths = [900, 130, 1]
    q, k, v, rel, cu = _inputs(lengths, seed=41)
    meta = sa.varlen_attention_meta(cu, q.shape[0])
    k_cache, v_cache, table = _paged_cache(k, v, cu, 128, seed=42)
    last = (cu[1:] - 1).long()
    pos = (cu[1:] - cu[:-1] - 1).to(torch.int32)
    cu_q = torch.arange(len(lengths) + 1, dtype=torch.int32, device="cuda")
    pmeta = sa.paged_attention_meta(cu_q, pos, table, 128, len(lengths))
    for is_local in (True, False):
        ref = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local)
        got = sa.strict_relative_attention(q, k, v, rel, cu, is_local=is_local, meta=meta)
        assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])
        dec = sa.strict_relative_attention_paged(
            q[last], k_cache, v_cache, rel[last], None, None, None, is_local=is_local, meta=pmeta
        )
        assert torch.equal(dec[0], ref[0][last]) and torch.equal(dec[1], ref[1][last])


@pytest.mark.parametrize("lengths,window,qk_scale", LAYOUTS)
def test_drel_fully_written_without_zero_init(lengths, window, qk_scale, monkeypatch):
    """The backward allocates d_rel uninitialised; poisoning that allocation with NaN must
    not change the gradient (every element is written by the dq kernel)."""
    sa = _strict()
    q, k, v, rel, cu = _inputs(lengths, seed=51, qk_scale=qk_scale)
    is_local = window is not None
    sw = (window or 0) + 1

    def rel_grad():
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
        out, lse = sa.strict_relative_attention(*leaves, cu, is_local=is_local, sliding_window=sw)
        torch.autograd.backward((out, lse), (torch.ones_like(out), torch.ones_like(lse)))
        return leaves[3].grad

    clean = rel_grad()
    empty_like = torch.empty_like

    def nan_empty_like(t, *args, **kwargs):
        out = empty_like(t, *args, **kwargs)
        if out.is_floating_point():
            out.fill_(float("nan"))
        return out

    monkeypatch.setattr(torch, "empty_like", nan_empty_like)
    assert torch.equal(rel_grad(), clean)


def _gate_inputs(tokens, seed):
    gen = torch.Generator().manual_seed(seed)
    gate = (torch.randn(tokens, HQ * D, generator=gen) * 2).bfloat16().cuda()
    sinks = (torch.randn(tokens, HQ, generator=gen) * 2 + 3).bfloat16().cuda()
    return gate, sinks


def _sink_gate_reference(ctx, lse, sinks, gate):
    """Miles / apply_attention_sink_gate: (ctx * sigmoid(gate)) * sigmoid(lse - sink)."""
    g = torch.sigmoid(gate.float()).reshape_as(ctx)
    return (ctx.float() * g) * torch.sigmoid(lse - sinks.float()).unsqueeze(-1)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("window", [1023, None])
def test_gated_epilogue_is_bitwise_the_strict_formula(window, out_dtype):
    sa = _strict()
    lengths = [1100, 333, 1]
    q, k, v, rel, cu = _inputs(lengths, seed=61)
    gate, sinks = _gate_inputs(q.shape[0], seed=62)
    is_local = window is not None
    ctx, lse = sa.strict_relative_attention(
        q, k, v, rel, cu, is_local=is_local, out_dtype=out_dtype
    )
    expect = _sink_gate_reference(ctx, lse, sinks, gate).bfloat16()
    y, lse_g = sa.strict_relative_attention(
        q, k, v, rel, cu, is_local=is_local, out_dtype=out_dtype, gate=gate, sinks=sinks
    )
    assert y.dtype == torch.bfloat16 and y.shape == ctx.shape
    assert torch.equal(lse_g, lse)
    assert torch.equal(y, expect)
    # the same bits from a paged decode of every token, GQA-packed, and from chunks
    k_cache, v_cache, table = _paged_cache(k, v, cu, 128, seed=63)
    seq_of_row = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).cuda()
    pos = torch.cat([torch.arange(n) for n in lengths]).int().cuda()
    cu_q = torch.arange(q.shape[0] + 1, dtype=torch.int32, device="cuda")
    for pack in (False, True):
        y_d, _ = sa.strict_relative_attention_paged(
            q,
            k_cache,
            v_cache,
            rel,
            cu_q,
            pos,
            table[seq_of_row],
            is_local=is_local,
            out_dtype=out_dtype,
            pack_gqa=pack,
            gate=gate,
            sinks=sinks,
        )
        assert torch.equal(y_d, y)
    kv_starts = torch.repeat_interleave(cu[:-1].cpu(), torch.tensor(lengths)).int().cuda()
    y_c, _ = sa.strict_relative_attention_chunk(
        q,
        k,
        v,
        rel,
        cu_q,
        pos,
        kv_starts,
        is_local=is_local,
        out_dtype=out_dtype,
        gate=gate,
        sinks=sinks,
    )
    assert torch.equal(y_c, y)


@pytest.mark.parametrize("lengths,window,qk_scale", LAYOUTS)
def test_gated_backward_deterministic_and_close_to_reference(lengths, window, qk_scale):
    sa = _strict()
    q, k, v, rel, cu = _inputs(lengths, seed=71, qk_scale=qk_scale)
    gate, sinks = _gate_inputs(q.shape[0], seed=72)
    is_local = window is not None
    sw = (window or 0) + 1
    g_y = torch.randn(q.shape, generator=torch.Generator().manual_seed(73)).bfloat16().cuda()

    def run():
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel, gate, sinks)]
        y, _ = sa.strict_relative_attention(
            *leaves[:4], cu, is_local=is_local, sliding_window=sw, gate=leaves[4], sinks=leaves[5]
        )
        y.backward(g_y)
        return [t.grad for t in leaves]

    first, second = run(), run()
    for a, b in zip(first, second):
        assert torch.equal(a, b)
    leaves = [t.detach().float().requires_grad_(True) for t in (q, k, v, rel, gate, sinks)]
    ctx, lse = _reference(*leaves[:4], cu, window)
    y_ref = _sink_gate_reference(ctx, lse, leaves[5], leaves[4])
    y_ref.backward(g_y.float())
    for name, got, ref in zip("q k v rel gate sinks".split(), first, leaves):
        err = (got.float() - ref.grad).norm() / ref.grad.norm().clamp_min(1e-12)
        assert err < 1e-2, f"d{name} relative error {err:.3e}"


def _rel_inputs(tokens, seed, extent=E):
    gen = torch.Generator().manual_seed(seed)
    r = (torch.randn(tokens, HQ, 16, generator=gen) * 2).bfloat16().cuda()
    proj = (torch.randn(16, extent, generator=gen) * 0.3).cuda()  # fp32 parameter, like Miles
    return r, proj


@pytest.mark.parametrize("window", [1023, None, 100])
def test_fused_relative_projection_is_bitwise_the_projected_rel(window):
    from rl_engine.models.inkling2.relative_bias import project_relative_logits

    sa = _strict()
    lengths = [1300, 333, 1]
    q, k, v, _, cu = _inputs(lengths, seed=81)
    r, proj = _rel_inputs(q.shape[0], seed=82)
    rel = project_relative_logits(r, proj)
    is_local = window is not None
    sw = (window or 0) + 1
    gate, sinks = _gate_inputs(q.shape[0], seed=83)
    for g, sk in ((None, None), (gate, sinks)):
        ref = sa.strict_relative_attention(
            q, k, v, rel, cu, is_local=is_local, sliding_window=sw, gate=g, sinks=sk
        )
        got = sa.strict_relative_attention(
            q,
            k,
            v,
            None,
            cu,
            is_local=is_local,
            sliding_window=sw,
            gate=g,
            sinks=sk,
            rel_r=r,
            rel_proj=proj,
        )
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
        k_cache, v_cache, table = _paged_cache(k, v, cu, 128, seed=84)
        seq_of_row = torch.repeat_interleave(
            torch.arange(len(lengths)), torch.tensor(lengths)
        ).cuda()
        pos = torch.cat([torch.arange(n) for n in lengths]).int().cuda()
        cu_q = torch.arange(q.shape[0] + 1, dtype=torch.int32, device="cuda")
        dec = sa.strict_relative_attention_paged(
            q,
            k_cache,
            v_cache,
            None,
            cu_q,
            pos,
            table[seq_of_row],
            is_local=is_local,
            sliding_window=sw,
            gate=g,
            sinks=sk,
            rel_r=r,
            rel_proj=proj,
        )
        assert torch.equal(dec[0], ref[0]) and torch.equal(dec[1], ref[1])


@pytest.mark.parametrize("lengths,window,qk_scale", LAYOUTS)
def test_fused_relative_projection_backward(lengths, window, qk_scale):
    from rl_engine.models.inkling2.relative_bias import project_relative_logits

    sa = _strict()
    q, k, v, _, cu = _inputs(lengths, seed=91, qk_scale=qk_scale)
    r, proj = _rel_inputs(q.shape[0], seed=92)
    is_local = window is not None
    sw = (window or 0) + 1
    gen = torch.Generator().manual_seed(93)
    g_out = torch.randn(q.shape, generator=gen).cuda()
    g_lse = torch.randn(q.shape[:2], generator=gen).cuda()

    def run():
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, r, proj)]
        out, lse = sa.strict_relative_attention(
            *leaves[:3],
            None,
            cu,
            is_local=is_local,
            sliding_window=sw,
            rel_r=leaves[3],
            rel_proj=leaves[4],
        )
        torch.autograd.backward((out, lse), (g_out, g_lse))
        return [t.grad for t in leaves]

    first, second = run(), run()
    for a, b in zip(first, second):
        assert torch.equal(a, b)
    assert first[3].dtype == r.dtype and first[4].dtype == proj.dtype
    leaves = [t.detach().float().requires_grad_(True) for t in (q, k, v, r, proj)]
    rel = project_relative_logits(leaves[3], leaves[4])
    ref_out, ref_lse = _reference(*leaves[:3], rel, cu, window)
    torch.autograd.backward((ref_out, ref_lse), (g_out, g_lse))
    for name, got, ref in zip("q k v r proj".split(), first, leaves):
        err = (got.float() - ref.grad).norm() / ref.grad.norm().clamp_min(1e-12)
        assert err < 1e-2, f"d{name} relative error {err:.3e}"
