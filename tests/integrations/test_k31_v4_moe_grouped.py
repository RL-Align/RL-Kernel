# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The rollout's grouped strict experts equal the per-expert strict experts, bitwise.

``full_seams._experts_partials`` runs every (token, slot) of a layer in a few grouped
det-GEMMs (groups = (adapter, expert), padded to 128-row tiles). Reference: one
``sm.expert_mlp_partial`` per (token, slot) on that expert's dequantized weights and LoRA.

On the CPU the det-GEMM is the K-tree fake (``test_k31_v4_lora_seams``) and the grouped GEMM
its per-group loop; on the GPU both are the real kernels (``det_gemm_fwd_rhs_transposed`` vs
``det_gemm_grouped_rhs_transposed``), which ``test_grouped_kernel_equals_per_group`` also pins
shape by shape (SM90 tiles and the naive fallback).
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

from .test_k31_v4_lora_seams import _situ, _tree_linear

LAT, INTER, E, TOPK, R = 64, 128, 6, 2, 32
SCALES = (2.0, 4.0)


def _rand(g, *shape, s=0.5, device="cpu"):
    return (torch.randn(*shape, generator=g) * s).to(torch.bfloat16).to(device)


def _case(device: str, t: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)

    def u8(*shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, generator=g, dtype=torch.uint8).to(device)

    raw = (u8(E, 2 * INTER, LAT // 2), u8(E, 2 * INTER, LAT // 32, lo=122, hi=129),
           u8(E, LAT, INTER // 2), u8(E, LAT, INTER // 32, lo=122, hi=129))  # fmt: skip
    # two adapter slots (0 and 2), slot 1 is a rank-0 base slot; shared-outer A of gate/up
    gu_a = _rand(g, 3, 1, 2 * R, LAT, device=device)
    gu_b = torch.stack([_rand(g, E, 2 * INTER, R, s=0.2) * s for s in (SCALES[0], 1, SCALES[1])])
    d_a = _rand(g, 3, E, R, INTER, device=device)
    x = _rand(g, t, LAT, s=1.0, device=device)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(t)])
    ids[0, 1] = -1  # a padded slot: no expert
    ids[1, 0] = E  # another rank's expert
    experts = types.SimpleNamespace(
        gate_up_lora_a_weights=gu_a, gate_up_lora_b_weights=gu_b.to(device),
        down_lora_a_weights=d_a,
    )  # fmt: skip
    tok = torch.arange(t)
    adapters = [(0, SCALES[0], tok[tok % 3 == 0].to(device)),
                (2, SCALES[1], tok[tok % 3 == 1].to(device))]  # fmt: skip
    return x, ids.to(device), raw, experts, adapters


def _reference(x, ids, raw, experts, adapters):
    w13, s13, w2, s2 = raw
    t, k = ids.shape
    out = x.new_zeros((t, k, LAT))
    inner = x.new_zeros((t, k, R))
    which = {}
    for i, (slot, scale, rows) in enumerate(adapters):
        for r in rows.tolist():
            which[r] = (slot, scale)
    for tok in range(t):
        for j in range(k):
            e = int(ids[tok, j])
            if not 0 <= e < E:
                continue
            w13e = sm.dequant_mxfp4(w13[e], s13[e], LAT)
            w2e = sm.dequant_mxfp4(w2[e], s2[e], INTER)
            lora = None
            if tok in which:
                slot, scale = which[tok]
                gb = experts.gate_up_lora_b_weights[slot, e] / scale
                lora = sm.ExpertLoRA(
                    a13=experts.gate_up_lora_a_weights[slot, 0],
                    b1=gb[:INTER], b3=gb[INTER:], a2=experts.down_lora_a_weights[slot, e],
                    scale=scale,
                )  # fmt: skip
            o, a2x = sm.expert_mlp_partial(
                x[tok : tok + 1], w13e[:INTER], w13e[INTER:], w2e,
                sm.SITU_BETA, sm.SITU_LINEAR_BETA, lora,
            )  # fmt: skip
            out[tok, j] = o[0]
            if a2x is not None:
                inner[tok, j] = a2x[0]
    return out, inner


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.fixture
def full_seams(monkeypatch):
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    monkeypatch.setattr(fs, "GROUP_CHUNK", 2)  # several chunks, adapter runs split across them
    return fs


def test_expert_parallel_ranks_sum_to_the_unsplit_experts(full_seams, monkeypatch):
    """EP (row 53: 896 experts over 32 ranks): routed ids are global, each rank runs only its own
    experts, and the ranks' partials sum to the unsplit result bit for bit."""
    monkeypatch.setattr(sm, "det_tree_linear", _tree_linear)
    monkeypatch.setattr(sm, "situ", _situ)
    x, ids, raw, experts, adapters = _case("cpu", 40)
    want_out, want_inner = _reference(x, ids, raw, experts, adapters)
    ep, n = 3, E // 3
    monkeypatch.setattr(full_seams, "LAYOUT", {**full_seams.LAYOUT, "expert_pairs": 0})
    outs, inners = [], []
    for r in range(ep):
        own = slice(r * n, (r + 1) * n)
        layer = types.SimpleNamespace(moe_ep_size=ep, moe_ep_rank=r, moe_tp_size=1, num_experts=E)
        rank = types.SimpleNamespace(
            base_layer=layer,
            gate_up_lora_a_weights=experts.gate_up_lora_a_weights,
            gate_up_lora_b_weights=experts.gate_up_lora_b_weights[:, own],
            down_lora_a_weights=experts.down_lora_a_weights[:, own],
        )
        local = full_seams._local_expert_ids(rank, ids, n)
        out, inner, _ = full_seams._experts_partials(
            x, local, tuple(b[own] for b in raw), rank, adapters
        )
        outs.append(out)
        inners.append(inner)
    assert full_seams.LAYOUT["expert_pairs"] == int(((ids >= 0) & (ids < E)).sum())
    assert (full_seams.LAYOUT["ep_rank"], full_seams.LAYOUT["ep_size"]) == (ep - 1, ep)
    assert all(o.abs().sum() > 0 for o in outs)
    assert ((torch.stack(outs) != 0).any(-1).sum(0) <= 1).all()  # one owner per (token, slot)
    assert torch.equal(torch.stack(outs).sum(0), want_out)
    assert torch.equal(torch.stack(inners).sum(0), want_inner)

    single = types.SimpleNamespace(moe_ep_size=1)
    assert full_seams._local_expert_ids(single, ids, E) is ids
    layer.moe_tp_size = 2
    with pytest.raises(RuntimeError, match="K-sliced"):
        full_seams._local_expert_ids(rank, ids, n)
    layer.moe_tp_size, layer.num_experts = 1, E + 1
    with pytest.raises(RuntimeError, match="EP ranks"):
        full_seams._local_expert_ids(rank, ids, n)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_partials_equal_per_expert(full_seams, monkeypatch, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("no GPU")
        from rl_engine.backends.extension import _C

        if not hasattr(_C, "det_gemm_grouped_rhs_transposed"):
            pytest.fail("rl_engine._C lacks det_gemm_grouped_rhs_transposed: rebuild it")
    else:
        monkeypatch.setattr(sm, "det_tree_linear", _tree_linear)
        monkeypatch.setattr(sm, "situ", _situ)
    t = 140  # with top-2 over 6 experts some groups pass 128 rows (two tiles)
    x, ids, raw, experts, adapters = _case(device, t)
    out, inner, r = full_seams._experts_partials(x, ids, raw, experts, adapters)
    want_out, want_inner = _reference(x, ids, raw, experts, adapters)
    assert r == R
    assert torch.equal(_bits(out), _bits(want_out))
    assert torch.equal(_bits(inner), _bits(want_inner))
    assert out.abs().sum() > 0 and inner.abs().sum() > 0


KERNEL_SHAPES = [
    # uniform K trees: 1 leaf, short, 7 x 2^n (28-wide), several warps per column, 512 leaves
    (768, 3584), (3584, 384), (384, 32), (64, 3584), (32, 384), (48, 96), (33, 7168), (70, 14336),
    (5, 64),
    # no uniform tree (odd split): the scalar kernel
    (40, 3104),
]  # fmt: skip


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from rl_engine.backends.extension import _C

    return _C


@pytest.mark.parametrize("padded", [True, False], ids=["padded", "unpadded"])
@pytest.mark.parametrize("n,k", KERNEL_SHAPES)
def test_grouped_kernel_equals_per_group(n, k, padded):
    _C = _gpu()
    tile = 128 if padded else _C.det_gemm_group_row_tile()
    g = torch.Generator(device="cuda").manual_seed(n + k)
    sizes = [1, 130, 5, 128]
    rows_of = [(c + tile - 1) // tile * tile for c in sizes]
    w = (torch.randn(len(sizes), n, k, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    x = torch.zeros(sum(rows_of), k, device="cuda", dtype=torch.bfloat16)
    rg = torch.repeat_interleave(
        torch.arange(len(sizes), dtype=torch.int32), torch.tensor(rows_of)
    ).cuda()
    rows, r0 = [], 0
    for c, p in zip(sizes, rows_of):
        x[r0 : r0 + c] = torch.randn(c, k, generator=g, device="cuda").to(torch.bfloat16)
        rows.append((r0, c))
        r0 += p
    got = _C.det_gemm_grouped_rhs_transposed(x, w, rg)
    for i, (r0, c) in enumerate(rows):
        want = _C.det_gemm_fwd_rhs_transposed(x[r0 : r0 + c].contiguous(), w[i])
        assert torch.equal(_bits(got[r0 : r0 + c]), _bits(want)), (n, k, i)


@pytest.mark.parametrize("m", [1, 17, 300])
@pytest.mark.parametrize("n,k", KERNEL_SHAPES)
def test_parallel_tree_equals_the_scalar_kernel(n, k, m):
    """Off SM90 the forward spreads the K tree over threads: the bits of the scalar kernel, on
    wide-range inputs (rounding at every node matters) and on signed zeros."""
    _C = _gpu()
    if _C.det_gemm_group_row_tile() != 1:
        pytest.skip("SM90 runs its own tile kernel")
    g = torch.Generator(device="cuda").manual_seed(n * k + m)

    def r(*shape):
        mag = torch.exp2(torch.randint(-12, 12, shape, generator=g, device="cuda").float())
        return (torch.randn(*shape, generator=g, device="cuda") * mag).to(torch.bfloat16)

    x, w = r(m, k), r(n, k)
    x[0] = -0.0
    got = _C.det_gemm_fwd_rhs_transposed(x, w)
    assert torch.equal(_bits(got), _bits(_C.det_gemm_naive_rhs_transposed(x, w)))
    # sabotage: the same sum with two leaves swapped is a different tree
    if k >= 384 and m > 1:
        perm = torch.arange(k, device="cuda").roll(16)
        moved = _C.det_gemm_fwd_rhs_transposed(x[:, perm].contiguous(), w[:, perm].contiguous())
        assert not torch.equal(_bits(moved), _bits(got))


def test_dequant_kernel_equals_the_lookup_table():
    """All 256 bytes under every finite E8M0 scale, contiguous and from Miles' [packed | scale]
    rows, and experts read in any order with repeats."""
    _gpu()
    e, cols = 5, 32 * 8
    g = torch.Generator().manual_seed(1)
    packed = torch.randint(0, 256, (e, 255, cols // 2), generator=g, dtype=torch.uint8)
    packed[0] = torch.arange(cols // 2, dtype=torch.uint8)
    packed[1] = torch.arange(cols // 2, dtype=torch.uint8) + 128
    scale = torch.arange(255, dtype=torch.uint8).view(1, 255, 1).expand(e, 255, cols // 32)
    idx = torch.tensor([3, 0, 0, 4, 1])
    want = torch.stack(
        [sm.dequant_mxfp4_reference(packed[i], scale[i], cols) for i in idx.tolist()]
    )
    got = sm.dequant_mxfp4_experts(packed.cuda(), scale.contiguous().cuda(), idx.cuda(), cols)
    into = torch.full_like(got, float("nan"))
    again = sm.dequant_mxfp4_experts(
        packed.cuda(), scale.contiguous().cuda(), idx.cuda(), cols, into
    )
    assert again.data_ptr() == into.data_ptr() and torch.equal(into, got)
    assert torch.equal(_bits(got.cpu()), _bits(want))
    joint = torch.cat([packed[2], scale[2]], dim=1).cuda()
    half = cols // 2
    got = sm.dequant_mxfp4(joint[:, :half], joint[:, half:], cols)
    assert torch.equal(
        _bits(got.cpu()), _bits(sm.dequant_mxfp4_reference(packed[2], scale[2], cols))
    )


@pytest.mark.parametrize("k", [32, 384, 3584, 7168, 14336])
@pytest.mark.parametrize("widths", [(128, 16), (128, 12), (32, 32), (64, 1), (12, 84), (576, 72)])
def test_a_column_does_not_depend_on_its_neighbours(widths, k):
    """The same weight rows alone or concatenated with others give the same bits. SGLang fuses the
    KDA ``f_a`` and ``b`` projections (128 + 12 + 4 zero columns); the tile build computed them
    with the
    scalar kernel and the trainer's lone ``f_a`` with the tile kernel, and every token differed."""
    _gpu()
    g = torch.Generator(device="cuda").manual_seed(sum(widths) + k)
    x = (torch.randn(37, k, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    parts = [
        (torch.randn(n, k, generator=g, device="cuda") * 0.3).to(torch.bfloat16) for n in widths
    ]
    joint = sm.det_tree_linear(x, torch.cat(parts))
    alone = torch.cat([sm.det_tree_linear(x, w) for w in parts], dim=-1)
    assert joint.shape == alone.shape == (37, sum(widths))
    assert torch.equal(_bits(joint), _bits(alone))
    if k <= 7168:
        tile = sm.group_row_tile()
        xg = torch.zeros(-(-37 // tile) * tile, k, device="cuda", dtype=torch.bfloat16)
        xg[:37] = x
        rg = torch.zeros(xg.shape[0], device="cuda", dtype=torch.int32)
        grouped = sm.det_grouped_linear(xg, torch.cat(parts)[None], rg)[:37]
        assert torch.equal(_bits(grouped), _bits(alone))


def test_columns_are_padded_only_for_the_tile_kernel(monkeypatch):
    w = types.SimpleNamespace(shape=(140, 32), is_cuda=True)
    monkeypatch.setattr(sm, "group_row_tile", lambda: 1)
    assert sm.pad_columns(w) is w
    monkeypatch.setattr(sm, "group_row_tile", lambda: 128)
    monkeypatch.setattr(torch.nn.functional, "pad", lambda t, p: p)
    assert sm.pad_columns(w) == (0, 0, 0, 52)
    w.shape = (128, 32)
    assert sm.pad_columns(w) is w


@pytest.mark.parametrize(
    "cc,tile,refused",
    [((10, 0), 1, True), ((9, 0), 1, True), ((9, 0), 128, False), ((8, 0), 1, False)],
)
def test_v4_refuses_an_extension_without_the_tile_kernel(monkeypatch, cc, tile, refused):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: cc)
    monkeypatch.setattr(sm, "group_row_tile", lambda: tile)
    sm.gemm_kernel.cache_clear()
    sm.require_tile_gemm.cache_clear()
    try:
        if refused:
            with pytest.raises(RuntimeError, match="KERNEL_ALIGN_DET_GEMM_SM90=1"):
                sm.require_tile_gemm()
        else:
            sm.require_tile_gemm()
            assert ("mma-tile-128x64x32" in sm.gemm_kernel()) == (tile == 128)
    finally:
        sm.gemm_kernel.cache_clear()
        sm.require_tile_gemm.cache_clear()
