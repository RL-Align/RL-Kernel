# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 strict DSA sparse attention forward (RFC #924 item 17).

Two orthogonal properties, both asserted bit for bit (raw bits of the FP32 outputs):

* correctness: the gather golden equals the explicit one-hot masked reference (which never
  indexes with the top-k ids), and the CUDA kernel equals the golden evaluated on the GPU;
  an FP64 dense masked softmax bounds the semantics at tolerance;
* invariance: a row's bits do not depend on the batch, its position, the order of the ids,
  the padding width, the key-table capacity, unselected key rows or (paged cache) where the
  blocks live, and prefill equals token-by-token decode.

CPU tests run the PyTorch golden; the ``cuda`` class needs a GPU and builds the kernel
(``rl_engine._C`` or a JIT build of ``csrc/cuda/attention/k31_dsa_sparse_fwd.cu``).
"""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.ops.attention.k31_dsa_sparse_fwd import (
    dsa_sparse_attention_fwd,
    dsa_sparse_attention_fwd_paged,
    latent_kv,
    paged_latent_view,
    sparse_attention_workspace,
)
from rl_engine.reference.attention.dsa_sparse_attention import (
    canonicalize_ids,
    dsa_sparse_attention_dense_fp64,
    dsa_sparse_attention_golden,
    dsa_sparse_attention_masked_reference,
    pair_tree_sum,
    slot_tree_width,
    tree_sum,
)

#: K3.1 MLA geometry: 128 NoPE + 64 RoPE query/key dims, 128 value dims, 512 latent rank.
QK_NOPE, QK_ROPE, V_HEAD, KV_LORA = 128, 64, 128, 512
SCALE = (QK_NOPE + QK_ROPE) ** -0.5
TOPK = 2048


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _tables(s_kv, hkv, dq, dv, dtype, seed, device="cpu"):
    g = _gen(seed)
    k = torch.randn(s_kv, hkv, dq, generator=g).to(dtype).to(device)
    v = torch.randn(s_kv, hkv, dv, generator=g).to(dtype).to(device)
    return k, v


def _queries(t_len, heads, dq, dtype, seed, device="cpu"):
    return torch.randn(t_len, heads, dq, generator=_gen(seed)).to(dtype).to(device)


def _random_ids(t_len, s_kv, k_sel, seed, n_valid=None):
    """Distinct ids per row in random (non-sorted) slot order, ``-1`` padding after n_valid."""
    g = _gen(seed)
    rows = []
    for t in range(t_len):
        n = k_sel if n_valid is None else n_valid[t]
        ids = torch.full((k_sel,), -1, dtype=torch.int32)
        ids[:n] = torch.randperm(s_kv, generator=g)[:n].to(torch.int32)
        rows.append(ids)
    return torch.stack(rows)


def _stable_topk_ids(scores: torch.Tensor, ends: torch.Tensor, k_sel: int) -> torch.Tensor:
    """Stand-in for the item 16 selection: score descending, ties by ascending id, keys in
    ``[0, end)``, ``-1`` padded."""
    t_len, s_kv = scores.shape
    out = torch.full((t_len, k_sel), -1, dtype=torch.int32)
    for t in range(t_len):
        e = int(ends[t])
        order = torch.sort(scores[t, :e], descending=True, stable=True).indices[:k_sel]
        out[t, : order.numel()] = order.to(torch.int32)
    return out


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Raw-bit comparison: unlike ``torch.equal`` alone, ``-0.0`` and ``+0.0`` differ."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    raw = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.contiguous().view(raw), b.contiguous().view(raw))


def _assert_same(a, b):
    (o1, l1), (o2, l2) = a, b
    assert _bits_equal(o1, o2), f"o differs: max |diff| {(o1 - o2).abs().max().item()}"
    assert _bits_equal(l1, l2), f"lse differs: max |diff| {(l1 - l2).abs().max().item()}"


def _golden(q, k, v, idx, scale=SCALE):
    return dsa_sparse_attention_golden(q, k, v, idx, scale=scale)


# --------------------------------------------------------------------------- CPU (golden)

LAYOUTS = [
    pytest.param(4, QK_NOPE + QK_ROPE, V_HEAD, id="nonabsorbed"),
    pytest.param(1, KV_LORA + QK_ROPE, KV_LORA, id="absorbed-latent"),
]


class TestGoldenVsMaskedReference:
    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_bitwise_equal_on_reduced_fixture(self, hkv, dq, dv, dtype):
        heads, s_kv, k_sel, t_len = 4, 192, 48, 6
        q = _queries(t_len, heads, dq, dtype, 1)
        k, v = _tables(s_kv, hkv, dq, dv, dtype, 2)
        idx = _random_ids(t_len, s_kv, k_sel, 3, n_valid=[48, 30, 1, 47, 17, 0])
        out = _golden(q, k, v, idx)
        _assert_same(out, dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))

    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_zero_slots_give_the_empty_row(self, hkv, dq, dv):
        q = _queries(3, 4, dq, torch.bfloat16, 1)
        k, v = _tables(16, hkv, dq, dv, torch.bfloat16, 2)
        idx = torch.empty((3, 0), dtype=torch.int32)
        out = _golden(q, k, v, idx)
        assert out[0].shape == (3, 4, dv) and not out[0].any()
        assert out[1].shape == (3, 4) and torch.isneginf(out[1]).all()
        _assert_same(out, dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))

    def test_bit_comparison_separates_signed_zeros(self):
        assert not _bits_equal(torch.tensor([0.0]), torch.tensor([-0.0]))

    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_close_to_fp64_dense_masked_softmax(self, hkv, dq, dv):
        heads, s_kv, k_sel, t_len = 4, 160, 40, 5
        q = _queries(t_len, heads, dq, torch.bfloat16, 4)
        k, v = _tables(s_kv, hkv, dq, dv, torch.bfloat16, 5)
        idx = _random_ids(t_len, s_kv, k_sel, 6, n_valid=[40, 33, 2, 40, 9])
        o, lse = _golden(q, k, v, idx)
        od, ld = dsa_sparse_attention_dense_fp64(q, k, v, idx, scale=SCALE)
        torch.testing.assert_close(o.double(), od, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(lse.double(), ld, rtol=1e-6, atol=2e-6)

    def test_empty_row_is_zero_and_minus_inf(self):
        q = _queries(2, 2, 64, torch.bfloat16, 7)
        k, v = _tables(16, 2, 64, 32, torch.bfloat16, 8)
        idx = torch.full((2, 8), -1, dtype=torch.int32)
        idx[1, :3] = torch.tensor([4, 0, 9])
        o, lse = _golden(q, k, v, idx)
        assert torch.equal(o[0], torch.zeros_like(o[0]))
        assert torch.isneginf(lse[0]).all()
        assert torch.isfinite(o[1]).all() and torch.isfinite(lse[1]).all()

    def test_tree_sum_is_fold_halves(self):
        x = torch.tensor([1.0, 2.0**-24, 2.0**-24, -1.0, 3.0], dtype=torch.float32)
        # pad to 8: ((x0+x4)+(x2+0)) + ((x1+0)+(x3+0))
        a = (x[0] + x[4]) + x[2]
        b = x[1] + x[3]
        assert tree_sum(x, 0).item() == (a + b).item()

    def test_slot_tree_is_adjacent_pair_over_the_row_width(self):
        assert slot_tree_width(torch.tensor([0, 1, 32, 33, 128, 129, 2048])).tolist() == [
            32,
            32,
            32,
            64,
            128,
            256,
            2048,
        ]
        g = _gen(9)
        for n in (1, 5, 32, 33, 100, 2048):
            x = torch.randn(2, n, 3, generator=g)
            width = slot_tree_width(torch.tensor([n, n]))
            w = int(width[0])
            pad = torch.cat([x, x.new_zeros(2, w - n, 3)], 1)
            # adjacent-pair tree == fold-halves tree over the bit-reversed slot order
            bits = w.bit_length() - 1
            rev = [int(f"{j:0{bits}b}"[::-1], 2) for j in range(w)]
            assert torch.equal(pair_tree_sum(x, 1, width), tree_sum(pad[:, rev], 1))
            by_hand = pad
            while by_hand.shape[1] > 1:
                by_hand = by_hand[:, 0::2] + by_hand[:, 1::2]
            assert torch.equal(pair_tree_sum(x, 1, width), by_hand[:, 0])

    def test_signed_zero_follows_the_tree_width(self):
        # every product is -0 in dim 0: a tree with only valid leaves keeps -0, a tree with
        # +0 padding leaves turns it into +0. L = max(32, next_pow2(n)) decides which.
        q = _queries(1, 1, 8, torch.float32, 90)
        k, v = _tables(64, 1, 8, 2, torch.float32, 91)
        v[:, :, 0] = -0.0
        for n, negative in ((32, True), (33, False), (64, True), (5, False)):
            idx = torch.arange(n, dtype=torch.int32).unsqueeze(0)
            o, _ = _golden(q, k, v, idx)
            assert torch.signbit(o[0, 0, 0]).item() is negative
            _assert_same((o, _), dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))

    def test_canonical_order(self):
        idx = torch.tensor([[5, -1, 2, 9, 2, 40], [-1, -1, -1, -1, -1, -1]])
        canon, n = canonicalize_ids(idx, 10)
        assert canon.tolist() == [[2, 2, 5, 9, -1, -1], [-1] * 6] and n.tolist() == [4, 0]


class TestGoldenInvariance:
    def _fixture(self, seed=10, t_len=8, heads=4, hkv=4, dq=192, dv=128, s_kv=256, k_sel=64):
        q = _queries(t_len, heads, dq, torch.bfloat16, seed)
        k, v = _tables(s_kv, hkv, dq, dv, torch.bfloat16, seed + 1)
        idx = _random_ids(t_len, s_kv, k_sel, seed + 2)
        return q, k, v, idx

    def test_batch_and_row_position_invariance(self):
        q, k, v, idx = self._fixture()
        full = _golden(q, k, v, idx)
        for t in range(q.shape[0]):
            single = _golden(q[t : t + 1], k, v, idx[t : t + 1])
            _assert_same((full[0][t : t + 1], full[1][t : t + 1]), single)
        perm = torch.randperm(q.shape[0], generator=_gen(11))
        shuffled = _golden(q[perm], k, v, idx[perm])
        _assert_same((full[0][perm], full[1][perm]), shuffled)

    @pytest.mark.parametrize("chunk", [1, 3, 64])
    def test_chunking_changes_no_bit(self, chunk):
        q, k, v, idx = self._fixture()
        _assert_same(
            _golden(q, k, v, idx),
            dsa_sparse_attention_golden(q, k, v, idx, scale=SCALE, chunk=chunk),
        )

    def test_padding_width_and_holes(self):
        q, k, v, _ = self._fixture()
        ids = _random_ids(q.shape[0], k.shape[0], 40, 12)
        narrow = _golden(q, k, v, ids)
        for width in (41, 64, 100, TOPK):
            wide = torch.full((q.shape[0], width), -1, dtype=torch.int32)
            wide[:, :40] = ids
            _assert_same(narrow, _golden(q, k, v, wide))
        # holes: padding interleaved anywhere in the slot axis changes no bit
        holes = torch.full((q.shape[0], 64), -1, dtype=torch.int32)
        holes[:, ::2][:, :32] = ids[:, :32]
        compact = ids[:, :32]
        out = _golden(q, k, v, holes)
        _assert_same(out, dsa_sparse_attention_masked_reference(q, k, v, holes, scale=SCALE))
        _assert_same(out, _golden(q, k, v, compact))

    def test_key_table_capacity_and_unselected_rows(self):
        q, k, v, idx = self._fixture()
        base = _golden(q, k, v, idx)
        cap = k.shape[0] + 77
        k2 = torch.full((cap, *k.shape[1:]), float("nan"), dtype=k.dtype)
        v2 = torch.full((cap, *v.shape[1:]), float("nan"), dtype=v.dtype)
        used = torch.unique(idx[idx >= 0].long())
        k2[used], v2[used] = k[used], v[used]
        _assert_same(base, _golden(q, k2, v2, idx))

    def test_id_order_changes_no_bit(self):
        q, k, v, idx = self._fixture(k_sel=64)
        idx[1, 40:] = -1
        base = _golden(q, k, v, idx)
        for seed in (13, 14):
            perm = torch.randperm(idx.shape[1], generator=_gen(seed))
            _assert_same(base, _golden(q, k, v, idx[:, perm]))
        _assert_same(base, _golden(q, k, v, idx.sort(-1, descending=True).values))
        _assert_same(base, dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))


class TestTiesAndPadding:
    def test_tied_scores_pick_by_content(self):
        """Two ids with identical K/V rows (an indexer tie) and the same canonical rank:
        either id gives the same bits."""
        q = _queries(3, 4, 192, torch.bfloat16, 20)
        k, v = _tables(64, 4, 192, 128, torch.bfloat16, 21)
        k[40], v[40] = k[7], v[7]
        g = _gen(22)
        idx = torch.full((3, 16), -1, dtype=torch.int32)
        for t in range(3):  # other ids avoid 7..40, so 7 and 40 rank the same
            idx[t, :12] = (41 + torch.randperm(23, generator=g)[:12]).to(torch.int32)
            idx[t, 12:14] = torch.tensor([1, 4], dtype=torch.int32)
        idx[:, 5] = 7
        alt = idx.clone()
        alt[:, 5] = 40
        _assert_same(_golden(q, k, v, idx), _golden(q, k, v, alt))

    def test_all_scores_tied(self):
        """q = 0 makes every score 0: p = 1 per valid slot, o = tree mean of the V rows."""
        q = torch.zeros(2, 2, 64, dtype=torch.bfloat16)
        k, v = _tables(32, 2, 64, 16, torch.bfloat16, 23)
        idx = _random_ids(2, 32, 12, 24, n_valid=[12, 5])
        o, lse = _golden(q, k, v, idx)
        for t, n in enumerate((12, 5)):
            ids = idx[t, :n].long().sort().values
            num = pair_tree_sum(v[ids].float().unsqueeze(0), 1, slot_tree_width(torch.tensor([n])))
            assert _bits_equal(o[t], num[0] / float(n))
            assert _bits_equal(lse[t], torch.full((2,), math.log(n), dtype=torch.float32))

    def test_stable_topk_ties_with_padding(self):
        """Tied indexer scores, causal ends shorter than K: -1 padding, ties by ascending id."""
        t_len, s_kv = 4, 64
        scores = torch.randint(0, 3, (t_len, s_kv), generator=_gen(25)).float()
        ends = torch.tensor([5, 20, 64, 1])
        idx = _stable_topk_ids(scores, ends, 32)
        assert (idx[0, 5:] == -1).all() and (idx[3, 1:] == -1).all()
        q = _queries(t_len, 4, 192, torch.bfloat16, 26)
        k, v = _tables(s_kv, 4, 192, 128, torch.bfloat16, 27)
        _assert_same(
            _golden(q, k, v, idx), dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE)
        )


class TestLongContextSelection:
    def test_more_than_2048_valid_keys(self):
        """One sequence with 4096 valid history keys; top-2048 from it reaches ids >= 2048."""
        s_kv, t_len, heads = 4096, 2, 2
        q = _queries(t_len, heads, 192, torch.bfloat16, 30)
        k, v = _tables(s_kv, heads, 192, 128, torch.bfloat16, 31)
        scores = torch.randn(t_len, s_kv, generator=_gen(32))
        idx = _stable_topk_ids(scores, torch.tensor([s_kv, 3000]), TOPK)
        assert (idx >= 0).all() and int(idx.max()) >= 2048 and idx.shape[1] == TOPK
        out = _golden(q, k, v, idx)
        _assert_same(out, dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))
        od, ld = dsa_sparse_attention_dense_fp64(q, k, v, idx, scale=SCALE)
        torch.testing.assert_close(out[0].double(), od, rtol=1e-5, atol=2e-6)


def _causal_case(seq, heads, hkv, dq, dv, k_sel, seed):
    q = _queries(seq, heads, dq, torch.bfloat16, seed)
    k, v = _tables(seq, hkv, dq, dv, torch.bfloat16, seed + 1)
    scores = torch.randn(seq, seq, generator=_gen(seed + 2))
    idx = _stable_topk_ids(scores, torch.arange(1, seq + 1), k_sel)
    return q, k, v, idx


def _decode_loop(fwd, q, k, v, idx, capacity):
    """Token-by-token decode over a growing cache buffer of fixed capacity (NaN beyond)."""
    kc = torch.full((capacity, *k.shape[1:]), float("nan"), dtype=k.dtype, device=k.device)
    vc = torch.full((capacity, *v.shape[1:]), float("nan"), dtype=v.dtype, device=v.device)
    outs, lses = [], []
    for t in range(q.shape[0]):
        kc[t], vc[t] = k[t], v[t]
        o, lse = fwd(q[t : t + 1], kc, vc, idx[t : t + 1])
        outs.append(o)
        lses.append(lse)
    return torch.cat(outs), torch.cat(lses)


class TestPrefillDecode:
    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_prefill_equals_decode(self, hkv, dq, dv):
        q, k, v, idx = _causal_case(24, 4, hkv, dq, dv, 16, 40)
        prefill = _golden(q, k, v, idx)
        decode = _decode_loop(_golden, q, k, v, idx, capacity=40)
        _assert_same(prefill, decode)


class TestLatentAndValidation:
    def test_latent_views_equal_copies(self):
        latent = torch.randn(64, KV_LORA + QK_ROPE, generator=_gen(50)).bfloat16()
        k, v = latent_kv(latent)
        assert k.shape == (64, 1, 576) and v.shape == (64, 1, 512)
        assert v.data_ptr() == latent.data_ptr() and v.stride(0) == 576
        q = _queries(3, 8, 576, torch.bfloat16, 51)
        idx = _random_ids(3, 64, 16, 52)
        _assert_same(_golden(q, k, v, idx), _golden(q, k.contiguous(), v.contiguous(), idx))
        with torch.no_grad():
            _assert_same(
                dsa_sparse_attention_fwd(q, k, v, idx, scale=SCALE, impl="golden"),
                _golden(q, k, v, idx),
            )

    def test_fail_closed(self):
        q = _queries(2, 2, 64, torch.bfloat16, 53)
        k, v = _tables(16, 2, 64, 32, torch.bfloat16, 54)
        idx = _random_ids(2, 16, 4, 55)
        run = dict(scale=SCALE, impl="golden")
        with pytest.raises(ValueError, match="outside"):
            dsa_sparse_attention_fwd(q, k, v, torch.full_like(idx, 16), **run)
        with pytest.raises(ValueError, match="outside"):
            dsa_sparse_attention_fwd(q, k, v, torch.full_like(idx, -2), **run)
        dup = idx.clone()
        dup[1, 1] = dup[1, 0]
        with pytest.raises(ValueError, match="repeats"):
            dsa_sparse_attention_fwd(q, k, v, dup, **run)
        pad = torch.full_like(idx, -1)
        pad[:, 0] = idx[:, 0]
        _assert_same(  # repeated -1 padding stays legal
            dsa_sparse_attention_fwd(q, k, v, pad, **run), _golden(q, k, v, pad)
        )
        with pytest.raises(ValueError, match="integer"):
            dsa_sparse_attention_fwd(q, k, v, idx.float(), **run)
        with pytest.raises(ValueError, match="unknown impl"):
            dsa_sparse_attention_fwd(q, k, v, idx, scale=SCALE, impl="triton")
        with pytest.raises(ValueError, match="share"):
            dsa_sparse_attention_fwd(q, k.float(), v, idx, **run)
        with pytest.raises(ValueError, match="multiple"):
            dsa_sparse_attention_fwd(q[:, :1].expand(2, 3, 64), k, v, idx, **run)
        qg = q.float().requires_grad_()
        with pytest.raises(RuntimeError, match="forward-only"):
            dsa_sparse_attention_fwd(qg, k.float(), v.float(), idx, **run)
        if not torch.cuda.is_available():
            with pytest.raises(ValueError, match="CUDA"):
                dsa_sparse_attention_fwd(q, k, v, idx, scale=SCALE)


def _paged_case(seed, lens=(80, 50, 33), block_size=16, heads=8, k_sel=40, t_len=6, device="cpu"):
    """Per-request latent tables, a paged cache with shuffled blocks, a block table."""
    g = _gen(seed)
    d = KV_LORA + QK_ROPE
    lat = [torch.randn(n, d, generator=g).bfloat16() for n in lens]
    nblk = [(n + block_size - 1) // block_size for n in lens]
    nb = sum(nblk) + 3  # spare blocks stay NaN: the kernel must never read them
    cache = torch.full((nb, block_size, d), float("nan")).bfloat16()
    perm = torch.randperm(nb, generator=g)
    bt = torch.full((len(lens), max(nblk) + 1), -1, dtype=torch.int32)
    c = 0
    for r, n in enumerate(lens):
        for b in range(nblk[r]):
            pb = int(perm[c])
            c += 1
            bt[r, b] = pb
            rows = lat[r][b * block_size : (b + 1) * block_size]
            cache[pb, : rows.shape[0]] = rows
    req = torch.randint(0, len(lens), (t_len,), generator=g, dtype=torch.int32)
    idx = torch.full((t_len, k_sel), -1, dtype=torch.int32)
    for t in range(t_len):
        n_r = lens[int(req[t])]
        n = [k_sel, 7, 0, 1, k_sel - 3, 33][t % 6]
        idx[t, : min(n, n_r)] = torch.randperm(n_r, generator=g)[: min(n, n_r)].to(torch.int32)
    q = _queries(t_len, heads, d, torch.bfloat16, seed + 1)
    to = (lambda x: x.to(device)) if device != "cpu" else (lambda x: x)
    return to(q), to(cache), to(idx), to(bt), to(req), [to(x) for x in lat]


class TestPagedGolden:
    def test_paged_equals_packed(self):
        q, cache, idx, bt, req, lat = _paged_case(95)
        out = dsa_sparse_attention_fwd_paged(q, cache, idx, bt, req, scale=SCALE, impl="golden")
        for t in range(q.shape[0]):
            k, v = latent_kv(lat[int(req[t])])
            one = dsa_sparse_attention_fwd(
                q[t : t + 1], k, v, idx[t : t + 1], scale=SCALE, impl="golden"
            )
            _assert_same((out[0][t : t + 1], out[1][t : t + 1]), one)

    def test_flat_view_is_zero_copy(self):
        cache = torch.zeros(5, 16, 656, dtype=torch.bfloat16)[..., :576]
        flat, bs = paged_latent_view(cache)
        assert bs == 16 and flat.shape == (80, 576) and flat.data_ptr() == cache.data_ptr()
        flat4, _ = paged_latent_view(cache.unsqueeze(2))
        assert flat4.data_ptr() == cache.data_ptr()
        with pytest.raises(ValueError, match="evenly spaced"):
            paged_latent_view(cache[::2])

    def test_paged_fail_closed(self):
        q, cache, idx, bt, req, _ = _paged_case(96)
        run = dict(scale=SCALE, impl="golden")
        bad = idx.clone()
        bad[0, 0] = 10_000  # past the block table
        with pytest.raises(ValueError, match="no physical row"):
            dsa_sparse_attention_fwd_paged(q, cache, bad, bt, req, **run)
        with pytest.raises(ValueError, match="token_req"):
            dsa_sparse_attention_fwd_paged(q, cache, idx, bt, req + 5, **run)
        dup = idx.clone()
        dup[0, 1] = dup[0, 0]
        with pytest.raises(ValueError, match="repeats"):
            dsa_sparse_attention_fwd_paged(q, cache, dup, bt, req, **run)


# --------------------------------------------------------------------------- CUDA kernel

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="needs a CUDA GPU"
)


def _cuda(q, k, v, idx, scale=SCALE):
    return dsa_sparse_attention_fwd(q, k, v, idx, scale=scale, impl="cuda")


def _cuda_golden(q, k, v, idx, scale=SCALE):
    return dsa_sparse_attention_golden(q, k, v, idx, scale=scale, chunk=2)


@requires_cuda
class TestCudaKernel:
    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_bitwise_vs_golden_and_masked_reference(self, hkv, dq, dv, dtype):
        heads, s_kv, k_sel, t_len = 4, 300, 96, 6
        q = _queries(t_len, heads, dq, dtype, 60, "cuda")
        k, v = _tables(s_kv, hkv, dq, dv, dtype, 61, "cuda")
        idx = _random_ids(t_len, s_kv, k_sel, 62, n_valid=[96, 50, 1, 95, 7, 0]).cuda()
        out = _cuda(q, k, v, idx)
        _assert_same(out, _cuda_golden(q, k, v, idx))
        _assert_same(out, dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))

    @pytest.mark.parametrize(
        "dq,dv,k_sel", [(16, 8, 5), (72, 40, 100), (128, 512, 33), (1000, 64, 8)]
    )
    def test_odd_shapes(self, dq, dv, k_sel):
        q = _queries(3, 2, dq, torch.bfloat16, 63, "cuda")
        k, v = _tables(128, 2, dq, dv, torch.bfloat16, 64, "cuda")
        idx = _random_ids(3, 128, k_sel, 65).cuda()
        _assert_same(_cuda(q, k, v, idx, 0.1), _cuda_golden(q, k, v, idx, 0.1))

    def test_k31_shape_top2048_over_4096_valid_keys(self):
        s_kv, t_len, heads = 4096, 4, 8
        q = _queries(t_len, heads, 192, torch.bfloat16, 66, "cuda")
        k, v = _tables(s_kv, heads, 192, 128, torch.bfloat16, 67, "cuda")
        scores = torch.randn(t_len, s_kv, generator=_gen(68))
        idx = _stable_topk_ids(scores, torch.tensor([4096, 4096, 3000, 2049]), TOPK).cuda()
        assert int(idx.max()) >= 2048
        out = _cuda(q, k, v, idx)
        _assert_same(out, _cuda_golden(q, k, v, idx))
        _assert_same(out, dsa_sparse_attention_masked_reference(q, k, v, idx, scale=SCALE))

    @pytest.mark.parametrize(
        "heads,hkv,dq,dv,k_sel",
        [(6, 2, 72, 40, 100), (32, 1, 576, 520, 64), (2, 1, 16, 8, 33), (16, 4, 192, 128, 300)],
    )
    def test_head_shared_layouts(self, heads, hkv, dq, dv, k_sel):
        # H / Hkv >= 2 takes the head-shared path: partial head blocks, dims past one chunk
        q = _queries(4, heads, dq, torch.bfloat16, 80, "cuda")
        k, v = _tables(400, hkv, dq, dv, torch.bfloat16, 81, "cuda")
        idx = _random_ids(4, 400, k_sel, 82, n_valid=[k_sel, 0, 1, k_sel // 2]).cuda()
        out = _cuda(q, k, v, idx, 0.07)
        _assert_same(out, _cuda_golden(q, k, v, idx, 0.07))
        # same bits as the per-row path (one head at a time, Hkv == H)
        group = heads // hkv
        for h in range(heads):
            hk = h // group
            o1, l1 = _cuda(q[:, h : h + 1], k[:, hk : hk + 1], v[:, hk : hk + 1], idx, 0.07)
            _assert_same(
                (out[0][:, h : h + 1].contiguous(), out[1][:, h : h + 1].contiguous()), (o1, l1)
            )

    def test_head_shared_token_chunks(self):
        # T * H * Kpad * 4 bytes > 256 MiB: the p scratch is processed in token chunks
        s_kv, t_len, heads = 8192, 600, 16
        latent = torch.randn(s_kv, KV_LORA + QK_ROPE, generator=_gen(83)).bfloat16().cuda()
        k, v = latent_kv(latent)
        q = _queries(t_len, heads, 576, torch.bfloat16, 84, "cuda")
        idx = _random_ids(t_len, s_kv, s_kv, 85).cuda()
        o, lse = _cuda(q, k, v, idx)
        for t in (0, 1, 511, 512, 513, 599):
            one = _cuda(q[t : t + 1], k, v, idx[t : t + 1])
            _assert_same((o[t : t + 1], lse[t : t + 1]), one)
        _assert_same((o[511:513], lse[511:513]), _cuda_golden(q[511:513], k, v, idx[511:513]))

    def test_absorbed_latent_views(self):
        latent = torch.randn(4096, KV_LORA + QK_ROPE, generator=_gen(69)).bfloat16().cuda()
        k, v = latent_kv(latent)
        q = _queries(3, 16, 576, torch.bfloat16, 70, "cuda")
        idx = _stable_topk_ids(
            torch.randn(3, 4096, generator=_gen(71)), torch.tensor([4096] * 3), TOPK
        ).cuda()
        out = _cuda(q, k, v, idx)
        _assert_same(out, _cuda_golden(q, k, v, idx))
        _assert_same(out, _cuda(q, k.contiguous(), v.contiguous(), idx))

    def test_batch_row_and_capacity_invariance(self):
        heads, s_kv, k_sel, t_len = 8, 512, 256, 12
        q = _queries(t_len, heads, 192, torch.bfloat16, 72, "cuda")
        k, v = _tables(s_kv, heads, 192, 128, torch.bfloat16, 73, "cuda")
        idx = _random_ids(t_len, s_kv, k_sel, 74, n_valid=[256, 3, 200] * 4).cuda()
        full = _cuda(q, k, v, idx)
        for t in range(t_len):
            _assert_same(
                (full[0][t : t + 1], full[1][t : t + 1]), _cuda(q[t : t + 1], k, v, idx[t : t + 1])
            )
        perm = torch.randperm(t_len, generator=_gen(75)).cuda()
        _assert_same((full[0][perm], full[1][perm]), _cuda(q[perm], k, v, idx[perm]))
        big = torch.cat([q, q, q])
        bo, bl = _cuda(big, k, v, torch.cat([idx, idx, idx]))
        _assert_same(full, (bo[t_len : 2 * t_len], bl[t_len : 2 * t_len]))
        # poisoned unselected rows and a larger table: the kernel reads only selected rows
        cap = s_kv + 123
        k2 = torch.full((cap, heads, 192), float("nan"), dtype=k.dtype, device="cuda")
        v2 = torch.full((cap, heads, 128), float("nan"), dtype=v.dtype, device="cuda")
        used = torch.unique(idx[idx >= 0].long())
        k2[used], v2[used] = k[used], v[used]
        _assert_same(full, _cuda(q, k2, v2, idx))
        # padding width
        wide = torch.full((t_len, TOPK), -1, dtype=torch.int32, device="cuda")
        wide[:, :k_sel] = idx
        _assert_same(full, _cuda(q, k, v, wide))
        # strided query rows
        qs = torch.cat([q, q], dim=-1)[..., :192]
        _assert_same(full, _cuda(qs, k, v, idx))
        # run to run
        _assert_same(full, _cuda(q, k, v, idx))

    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_prefill_equals_decode(self, hkv, dq, dv):
        q, k, v, idx = _causal_case(48, 8, hkv, dq, dv, 32, 76)
        q, k, v, idx = q.cuda(), k.cuda(), v.cuda(), idx.cuda()
        prefill = _cuda(q, k, v, idx)
        _assert_same(prefill, _decode_loop(_cuda, q, k, v, idx, capacity=64))
        _assert_same(prefill, _cuda_golden(q, k, v, idx))

    def test_ties_and_empty_rows(self):
        q = torch.zeros(3, 4, 192, dtype=torch.bfloat16, device="cuda")
        q[2] = _queries(1, 4, 192, torch.bfloat16, 77, "cuda")[0]
        k, v = _tables(64, 4, 192, 128, torch.bfloat16, 78, "cuda")
        k[40], v[40] = k[7], v[7]
        idx = _random_ids(3, 64, 32, 79, n_valid=[32, 0, 20]).cuda()
        # row 2: id 7 (or its twin 40) plus ids outside 7..40, so both rank the same
        idx[2, :20] = torch.tensor([7, 1, 2] + list(range(41, 58)), dtype=torch.int32)
        alt = idx.clone()
        alt[2, 0] = 40
        o, lse = _cuda(q, k, v, idx)
        _assert_same((o, lse), _cuda_golden(q, k, v, idx))
        assert torch.equal(o[1], torch.zeros_like(o[1])) and torch.isneginf(lse[1]).all()
        _assert_same((o[2:], lse[2:]), _cuda(q[2:], k, v, alt[2:]))

    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_id_order_and_padding_change_no_bit(self, hkv, dq, dv):
        heads, s_kv, t_len = 8, 3000, 5
        q = _queries(t_len, heads, dq, torch.bfloat16, 100, "cuda")
        k, v = _tables(s_kv, hkv, dq, dv, torch.bfloat16, 101, "cuda")
        idx = _random_ids(t_len, s_kv, 300, 102, n_valid=[300, 129, 1, 0, 64]).cuda()
        base = _cuda(q, k, v, idx)
        _assert_same(base, _cuda_golden(q, k, v, idx))
        for seed in (103, 104):
            perm = torch.randperm(300, generator=_gen(seed)).cuda()
            _assert_same(base, _cuda(q, k, v, idx[:, perm]))
        wide = torch.full((t_len, TOPK), -1, dtype=torch.int32, device="cuda")
        wide[:, 1000:1300] = idx
        _assert_same(base, _cuda(q, k, v, wide))

    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_short_context_valid_lengths(self, hkv, dq, dv):
        # K = 2048 slots, n valid: only max(32, next_pow2(n)) slots are folded
        lens = [1, 2, 31, 32, 33, 100, 128, 129, 511, 1000, 2047, 2048]
        heads, s_kv = 16 if hkv == 1 else 4, 4096
        q = _queries(len(lens), heads, dq, torch.bfloat16, 105, "cuda")
        k, v = _tables(s_kv, hkv if hkv == 1 else heads, dq, dv, torch.bfloat16, 106, "cuda")
        idx = _random_ids(len(lens), s_kv, TOPK, 107, n_valid=lens).cuda()
        out = _cuda(q, k, v, idx)
        _assert_same(out, _cuda_golden(q, k, v, idx))
        for t, n in enumerate(lens):
            compact = _cuda(q[t : t + 1], k, v, idx[t : t + 1, :n].contiguous())
            _assert_same((out[0][t : t + 1], out[1][t : t + 1]), compact)

    def test_paged_equals_packed(self):
        q, cache, idx, bt, req, lat = _paged_case(
            110, lens=(300, 129, 2100), k_sel=TOPK, heads=16, device="cuda"
        )
        out = dsa_sparse_attention_fwd_paged(q, cache, idx, bt, req, scale=SCALE)
        _assert_same(
            out, dsa_sparse_attention_fwd_paged(q, cache, idx, bt, req, scale=SCALE, impl="golden")
        )
        for t in range(q.shape[0]):
            k, v = latent_kv(lat[int(req[t])])
            _assert_same(
                (out[0][t : t + 1], out[1][t : t + 1]), _cuda(q[t : t + 1], k, v, idx[t : t + 1])
            )

    @pytest.mark.parametrize("hkv,dq,dv", LAYOUTS)
    def test_cuda_graph_capture_and_mutated_replay(self, hkv, dq, dv):
        heads, s_kv, t_len = 16 if hkv == 1 else 4, 4096, 8
        hkv_ = hkv if hkv == 1 else heads
        k, v = _tables(s_kv, hkv_, dq, dv, torch.bfloat16, 120, "cuda")
        q = _queries(t_len, heads, dq, torch.bfloat16, 121, "cuda")
        idx = _random_ids(t_len, s_kv, TOPK, 122, n_valid=[2048, 5, 0, 129, 33, 1, 700, 64]).cuda()
        ws = sparse_attention_workspace(t_len, heads, hkv_, TOPK, dv, q.device)
        o = torch.empty(t_len, heads, dv, dtype=torch.float32, device="cuda")
        lse = torch.empty(t_len, heads, dtype=torch.float32, device="cuda")
        run = dict(scale=SCALE, check_indices=False, workspace=ws, out=(o, lse))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            dsa_sparse_attention_fwd(q, k, v, idx, **run)  # warm-up (JIT build, attributes)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsa_sparse_attention_fwd(q, k, v, idx, **run)
        for seed, lens in ((123, [7, 2048, 1, 0, 300, 31, 32, 1000]), (124, [0] * 4 + [2048] * 4)):
            q.copy_(_queries(t_len, heads, dq, torch.bfloat16, seed, "cuda"))
            idx.copy_(_random_ids(t_len, s_kv, TOPK, seed, n_valid=lens).cuda())
            graph.replay()
            torch.cuda.synchronize()
            _assert_same((o.clone(), lse.clone()), _cuda(q, k, v, idx))
            _assert_same((o.clone(), lse.clone()), _cuda_golden(q, k, v, idx))
