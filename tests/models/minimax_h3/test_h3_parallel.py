# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #420 WS2 rows: TP attention/FFN, Ulysses CP, metadata co-shard, arbitrary length, packed IO.

Single-process tests pin the canonical 8-unit reduction (summing per-rank partials in tree
order reproduces the TP=1 result for TP 2/4/8) and the sharding helpers. Multi-process tests
(2-4 GPUs) run the whole block 0 under TP / CP / SP grids and require every rank's rows to be
bitwise equal to the single-GPU canonical block, forward and backward.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.distributed.algorithms.hierarchical import tree_add
from rl_engine.validation.distributed.h3_ws2 import run_world
from rl_engine.validation.models import h3_tp

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def gpus(n):
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")


def _triton():
    pytest.importorskip("triton")


class TestSharding:
    @pytest.mark.parametrize("tp", [1, 2, 4, 8])
    def test_row_and_column_shards_tile_once(self, tp):
        w = torch.arange(56 * 128 * 16, dtype=torch.float32).view(56 * 128, 16)
        assert torch.equal(torch.cat([par.shard_rows(w, tp, r) for r in range(tp)]), w)
        w2 = torch.arange(8 * 64 * 4, dtype=torch.float32).view(4, 8 * 64)
        assert torch.equal(torch.cat([par.shard_cols(w2, tp, r) for r in range(tp)], 1), w2)

    @pytest.mark.parametrize("tp", [3, 5, 6, 16])
    def test_illegal_tp_is_rejected(self, tp):
        with pytest.raises(ValueError):
            par.shard_rows(torch.zeros(56 * 128, 4), tp, 0)

    def test_shards_are_whole_heads(self):
        for tp in (1, 2, 4, 8):
            assert (par.HEADS // tp) * par.HEAD_DIM == par.INNER // tp

    def test_gate_up_shards_keep_both_halves(self):
        w = torch.arange(2 * 64 * 3, dtype=torch.float32).view(128, 3)
        s = par.shard_gate_up(w, 4, 1)
        hidden, gate = s.chunk(2)
        assert torch.equal(hidden, w[:64][16:32]) and torch.equal(gate, w[64:][16:32])

    @pytest.mark.parametrize("length", [1, 2, 3, 7, 261, 264, 925])
    @pytest.mark.parametrize("cp", [1, 2, 3, 4])
    def test_seq_shards_tile_any_length(self, length, cp):
        spans = [
            (par.SeqShard(length, cp, r).lo, par.SeqShard(length, cp, r).hi) for r in range(cp)
        ]
        assert spans[0][0] == 0 and spans[-1][1] == length
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        sizes = [hi - lo for lo, hi in spans]
        assert max(sizes) - min(sizes) <= 1

    def test_coshard_slices_every_per_row_tensor_alike(self):
        n = 11
        idx, tags, rows = torch.arange(n), torch.arange(n) * 3, torch.arange(n * 2).view(n, 2)
        for r in range(3):
            s = par.SeqShard(n, 3, r)
            a, b, c = par.coshard(s, idx, tags, rows)
            assert torch.equal(a * 3, b) and torch.equal(c[:, 0] // 2, a)

    def test_coshard_rejects_wrong_length(self):
        with pytest.raises(ValueError, match="rows"):
            par.coshard(par.SeqShard(5, 2, 0), torch.zeros(4))


@needs_gpu
class TestCanonicalReduction:
    """Per-rank partials added in tree order are bitwise the TP=1 result (no collective needed)."""

    @pytest.mark.parametrize("k", [7168, 14336])
    @pytest.mark.parametrize("tp", [2, 4, 8])
    def test_row_parallel_partials_fold_to_tp1(self, k, tp):
        _triton()
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(33, k, generator=gen).bfloat16().cuda()
        w = (torch.randn(5376, k, generator=gen) / k**0.5).bfloat16().cuda()
        full = par._units_partial(x, w, 1)
        parts = [
            par._units_partial(par.shard_heads(x, tp, r, 1), par.shard_cols(w, tp, r), tp)
            for r in range(tp)
        ]
        assert torch.equal(tree_add(parts), full)
        assert torch.equal(par.row_parallel_linear(x, w), full.bfloat16())

    def test_row_parallel_close_to_fp64(self):
        _triton()
        gen = torch.Generator().manual_seed(2)
        x = torch.randn(64, 7168, generator=gen).bfloat16().cuda()
        w = (torch.randn(5376, 7168, generator=gen) / 7168**0.5).bfloat16().cuda()
        got = par.row_parallel_linear(x, w).double()
        ref = x.double() @ w.double().t()
        provider = torch.nn.functional.linear(x, w).double()
        err = (got - ref).norm() / ref.norm()
        assert err <= 1.25 * (provider - ref).norm() / ref.norm() + 1e-3

    def test_each_row_is_independent_of_the_others(self):
        _triton()
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(70, 7168, generator=gen).bfloat16().cuda()
        w = (torch.randn(5376, 7168, generator=gen) / 7168**0.5).bfloat16().cuda()
        whole = par.row_parallel_linear(x, w)
        for rows in (slice(0, 1), slice(5, 6), slice(30, 31), slice(0, 33)):
            assert torch.equal(par.row_parallel_linear(x[rows].contiguous(), w), whole[rows])

    @pytest.mark.parametrize("tp", [2, 4, 8])
    def test_column_parallel_backward_folds_to_tp1(self, tp):
        _triton()
        gen = torch.Generator().manual_seed(4)
        k, n = 5376, 7168
        ws = [(torch.randn(n, k, generator=gen) / k**0.5).bfloat16().cuda() for _ in range(3)]
        grads = [torch.randn(40, n, generator=gen).bfloat16().cuda() for _ in range(3)]

        def unit_partials(weights, gs, local):
            units = []
            for j in range(local):
                acc = None
                for grad, w in zip(gs, weights):
                    width = grad.shape[1] // local
                    piece = par.g.gemm(
                        grad[:, j * width : (j + 1) * width],
                        w[j * width : (j + 1) * width],
                        out_dtype=torch.float32,
                    )
                    acc = piece if acc is None else acc + piece
                units.append(acc)
            return tree_add(units)

        full = unit_partials(ws, grads, 8)
        ranks = [
            unit_partials(
                [par.shard_rows(w, tp, r) for w in ws],
                [par.shard_heads(g_, tp, r, 1) for g_ in grads],
                8 // tp,
            )
            for r in range(tp)
        ]
        assert torch.equal(tree_add(ranks), full)

    def test_column_parallel_forward_is_the_unsharded_columns(self):
        _triton()
        gen = torch.Generator().manual_seed(5)
        x = torch.randn(40, 5376, generator=gen).bfloat16().cuda()
        w = (torch.randn(7168, 5376, generator=gen) / 5376**0.5).bfloat16().cuda()
        (full,) = par.column_parallel_linear(x, [w])
        for tp in (2, 4, 8):
            for r in range(tp):
                (part,) = par.column_parallel_linear(x, [par.shard_rows(w, tp, r)])
                assert torch.equal(part, par.shard_heads(full, tp, r, 1))


@needs_gpu
def _eager_unit_sum(units):
    sums = []
    for unit in units:
        acc = unit[0]
        for piece in unit[1:]:
            acc = acc + piece
        sums.append(acc)
    return tree_add(sums)


def _fp32_values(shape, generator, device):
    """FP32 values over a wide exponent range (so sums and casts round), with special values."""

    exponent = torch.randint(-30, 30, shape, generator=generator, device=device).float()
    t = torch.randn(shape, generator=generator, device=device) * torch.exp2(exponent)
    flat = t.view(-1)
    if flat.numel() >= 64:
        special = torch.tensor(
            [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e-45, 3.4028235e38]
            + [-3.4028235e38, 1.1754942e-38, 1.0039062, 1.0117188, 3.3895314e38, 65504.0],
            device=device,
        )
        at = torch.randint(0, flat.numel(), (special.numel(),), generator=generator, device=device)
        flat[at] = special
    return t


def _same_bits(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype == torch.float32:  # an FP32 NaN's payload is not part of the contract
        return torch.equal(a.isnan(), b.isnan()) and torch.equal(
            a.nan_to_num(nan=0.0).view(torch.int32), b.nan_to_num(nan=0.0).view(torch.int32)
        )
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


class TestFusedFP32:
    """``unit_sum`` / ``scaled_add_cast`` are the eager expressions bit for bit, on the kernel and
    on the fallback."""

    @needs_gpu
    @pytest.mark.parametrize("shape", [(1,), (3,), (5, 7), (257, 129), (1031, 64)])
    @pytest.mark.parametrize("groups", [1, 2, 4, 8])
    @pytest.mark.parametrize("width", [1, 2, 3, 4])
    def test_unit_sum_is_the_eager_sum_bitwise(self, shape, groups, width):
        gen = torch.Generator(device="cuda").manual_seed(groups * 10 + width)
        units = [[_fp32_values(shape, gen, "cuda") for _ in range(width)] for _ in range(groups)]
        got = par.unit_sum(units)
        if groups * width == 1:
            assert got is units[0][0]
        else:
            assert _same_bits(got, _eager_unit_sum(units))

    @needs_gpu
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("scale", [2.0, 1.0, 0.3, -1.7, 1e-3])
    @pytest.mark.parametrize("offset", [0, 1])  # 1: not 16-byte aligned, the scalar path
    def test_scaled_add_cast_is_the_eager_expression_bitwise(self, dtype, scale, offset):
        gen = torch.Generator(device="cuda").manual_seed(7)
        n = 257 * 129
        base = _fp32_values((n + 1,), gen, "cuda")[offset : offset + n]
        low = _fp32_values((n + 1,), gen, "cuda")[offset : offset + n]
        eager = (base + low).to(dtype) if scale == 1.0 else (base + scale * low).to(dtype)
        assert _same_bits(par.scaled_add_cast(base, low, scale, dtype), eager)

    @needs_gpu
    @pytest.mark.parametrize(
        "rows,columns,blocks,block_rows,first,stride",
        [
            (10, 8, 4, 3, 0, 3),  # an even split's first chunk
            (10, 8, 4, 2, 1, 3),  # a later chunk: rows 1-2 of every share, row 10+ is padding
            (13, 5, 4, 4, 0, 4),  # 5 columns: the scalar path; rows 13-15 are padding
            (37, 64, 2, 19, 0, 19),  # one chunk of a 2-rank split
            (6, 4, 4, 0, 0, 2),  # empty blocks
        ],
    )
    @pytest.mark.parametrize("groups,width", [(1, 1), (2, 1), (4, 1), (2, 3), (8, 2)])
    def test_unit_sum_blocks_are_the_rows_of_the_sum(
        self, rows, columns, blocks, block_rows, first, stride, groups, width
    ):
        from rl_engine.backends.extension import _C

        if not hasattr(_C, "h3_fp32_unit_sum_blocks"):
            pytest.skip("extension without h3_fp32_unit_sum_blocks")
        gen = torch.Generator(device="cuda").manual_seed(rows * 7 + groups + width)
        units = [
            [_fp32_values((rows, columns), gen, "cuda") for _ in range(width)]
            for _ in range(groups)
        ]
        flat = [p for unit in units for p in unit]
        total = _eager_unit_sum(units) if len(flat) > 1 else flat[0]
        padded = torch.cat([total, total.new_zeros((blocks * stride + first, columns))])
        want = torch.cat(
            [padded[b * stride + first : b * stride + first + block_rows] for b in range(blocks)]
        )
        got = torch.full((blocks * block_rows, columns), 7.0, device="cuda")
        _C.h3_fp32_unit_sum_blocks(flat, groups, got, blocks, block_rows, first, stride, rows)
        assert _same_bits(got, want)

    def test_the_fallback_is_the_eager_expression(self):
        gen = torch.Generator().manual_seed(3)
        units = [[_fp32_values((33, 5), gen, "cpu") for _ in range(3)] for _ in range(4)]
        assert _same_bits(par.unit_sum(units), _eager_unit_sum(units))
        base, low = units[0][0], units[0][1]
        got = par.scaled_add_cast(base, low, 2.0, torch.bfloat16)
        assert _same_bits(got, (base + 2.0 * low).to(torch.bfloat16))
        # FP64 pieces (a reference run) and other part counts stay on the eager path
        double = [[t.double() for t in unit] for unit in units]
        got, want = par.unit_sum(double), _eager_unit_sum(double)
        assert got.dtype == torch.float64 and torch.equal(got.nan_to_num(), want.nan_to_num())

    def test_unit_sum_refuses_ragged_or_non_power_of_two_units(self):
        t = torch.zeros(4)
        with pytest.raises(ValueError):
            par.unit_sum([[t, t], [t]])
        with pytest.raises(ValueError):
            par.unit_sum([[t], [t], [t]])
        with pytest.raises(ValueError):
            par.unit_sum([])


class TestPackedIO:
    @pytest.mark.parametrize("length", [1, 5, 261])
    def test_scatter_then_gather_is_identity_single_rank(self, length):
        t = torch.randn(length, 7).cuda()
        shard = par.SeqShard(length, 1, 0)
        assert torch.equal(par.gather_packed(par.scatter_packed(t, shard), shard), t)


# --- Multi-process grids --------------------------------------------------------------------


def _reference(weights, seq_len=0, backward=False):
    return h3_tp.block_case(weights, h3_tp.Grid(1, 1, 0, 0), seq_len=seq_len, backward=backward)


def _assemble(ranks, tp, cp, key="out"):
    """Global rows from the ranks; replicated ranks must agree bitwise."""

    pieces: dict[tuple[int, int], torch.Tensor] = {}
    for r in ranks:
        span = tuple(int(v) for v in r["rows"])
        if span in pieces:
            assert torch.equal(pieces[span], r[key]), f"ranks disagree on rows {span}"
        pieces[span] = r[key]
    return torch.cat([pieces[s] for s in sorted(pieces)], dim=1), sorted(pieces)


GRIDS = [
    pytest.param(2, 1, False, 0, id="tp2", marks=gpus(2)),
    pytest.param(4, 1, False, 0, id="tp4", marks=gpus(4)),
    pytest.param(1, 2, False, 0, id="cp2", marks=gpus(2)),
    pytest.param(2, 2, False, 0, id="tp2_cp2", marks=gpus(4)),
    pytest.param(2, 1, True, 0, id="tp2_sp", marks=gpus(2)),
    pytest.param(4, 1, True, 0, id="tp4_sp", marks=gpus(4)),
    pytest.param(2, 2, True, 0, id="tp2_cp2_sp", marks=gpus(4)),
    pytest.param(1, 2, False, 261, id="cp2_len261", marks=gpus(2)),
    pytest.param(2, 2, False, 261, id="tp2_cp2_len261", marks=gpus(4)),
    pytest.param(4, 1, False, 263, id="tp4_len263", marks=gpus(4)),
]


@needs_gpu
@pytest.mark.parametrize(("tp", "cp", "sp", "length"), GRIDS)
def test_parallel_block_equals_single_gpu_bitwise(tp, cp, sp, length, h3_block_weights_cuda):
    """Each TP / CP / SP layout of the block equals the single-GPU block bitwise, dW included."""
    # the fixture skips without extracted weights; every rank loads the same pinned files
    _triton()
    ranks = run_world(
        tp * cp,
        h3_tp.block_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        cp=cp,
        sp=sp,
        seq_len=length,
        backward=True,
    )
    ref = _reference(h3_block_weights_cuda, length, backward=True)
    out, spans = _assemble(ranks, tp, cp)
    assert out.shape == ref["out"].shape, (spans, out.shape)
    assert torch.equal(out.cpu(), ref["out"].cpu()), "forward differs from the single-GPU block"
    dx, _ = _assemble(ranks, tp, cp, "dx")
    assert torch.equal(dx.cpu(), ref["dx"].cpu()), "input gradient differs"
    # weight gradients are shards of the unsharded gradient; with CP every CP rank of a TP column
    # computes the same shard (the sweep over all rows), so the columns agree with each other
    ordered = sorted(ranks, key=lambda r: r["rank"])
    for name, axis in (
        ("attn.to_out.0.weight", 1),
        ("ff.net.2.weight", 1),
        ("attn.to_q.weight", 0),
        ("attn.to_k.weight", 0),
        ("attn.to_v.weight", 0),
        ("ff.hidden", 0),
        ("ff.gate", 0),
    ):
        full = ref["dw." + name].cpu()
        shards = [r["dw." + name].cpu() for r in ordered[:tp]]
        assert torch.equal(torch.cat(shards, dim=axis), full), f"dW {name} differs"
        for r in ordered:  # global rank r is (cp_rank, tp_rank) = divmod(r, tp)
            assert torch.equal(
                r["dw." + name].cpu(), shards[int(r["rank"]) % tp]
            ), f"dW {name} differs between CP ranks"


@needs_gpu
@pytest.mark.parametrize("tp", [pytest.param(2, marks=gpus(2)), pytest.param(4, marks=gpus(4))])
def test_tp_adaln_gives_every_rank_the_single_gpu_temb_gradient(tp, h3_block_weights_cuda):
    """With ``tp > 1`` the block's AdaLN table is ``tp_adaln_3mod`` on the rank's rows; a trained
    time embedder's input gradient is still the single-GPU one, bitwise, on every rank."""

    _triton()
    ranks = run_world(
        tp,
        h3_tp.block_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        cp=1,
        backward=True,
        temb_grad=True,
    )
    ref = h3_tp.block_case(
        h3_block_weights_cuda, h3_tp.Grid(1, 1, 0, 0), backward=True, temb_grad=True
    )
    out, _ = _assemble(ranks, tp, 1)
    assert torch.equal(out.cpu(), ref["out"].cpu())
    for r in ranks:
        assert torch.equal(r["dtemb"].cpu(), ref["dtemb"].cpu()), f"rank {int(r['rank'])} d_temb"


@needs_gpu
@gpus(2)
def test_ulysses_matches_unsharded_attention_for_ragged_lengths():
    _triton()
    for length in (1, 2, 7, 130):
        ranks = run_world(2, _ulysses_target, {"dummy": torch.zeros(1)}, length=length)
        gathered = torch.cat([r["out"] for r in ranks], dim=1)
        assert torch.equal(gathered.cpu(), ranks[0]["ref"].cpu()), f"length {length}"


def _ulysses_target(collective, dummy, *, length):
    import torch.distributed as dist

    from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp

    del collective, dummy
    rank = dist.get_rank()
    gen = torch.Generator().manual_seed(7)
    q, k, v = (torch.randn(1, length, 8, 128, generator=gen).bfloat16().cuda() for _ in range(3))
    op = DeterministicAttentionOp()

    def attend(q_, k_, v_):
        t = lambda x: x.transpose(1, 2).contiguous()  # noqa: E731
        return op(t(q_), t(k_), t(v_), causal=False).transpose(1, 2).contiguous()

    shard = par.SeqShard(length, 2, rank)
    local = [par.scatter_packed(t, shard, dim=1) for t in (q, k, v)]
    out = par.ulysses_attention(*local, attend, shard, dist.group.WORLD)
    return {"out": out, "ref": attend(q, k, v)}


# --- Reductions of a unit sum through the staging payload ----------------------------------

# (rows, columns, groups, width): uneven and even row counts, 4-wide and 2-wide rows (the scalar
# path), the units of TP8 / TP4 / TP2 forwards and of a Q/K/V column dX
_UNIT_CASES = [
    (4099, 512, 2, 1),
    (4096, 512, 1, 1),
    (4097, 130, 4, 1),
    (2050, 256, 2, 3),
    (100, 512, 2, 1),  # below the reserve size: one plain chunk
]


def _scatter_units_target(collective, dummy, *, capacity):
    import torch.distributed as dist

    from rl_engine.backends.cuda.model_specific.minimax_h3.ws2_comm import sp_scatter
    from rl_engine.distributed.algorithms.collectives import DeterministicCollective

    del dummy
    small = DeterministicCollective(device=torch.cuda.current_device(), max_size_bytes=capacity)
    world, rank = dist.get_world_size(), dist.get_rank()
    out: dict[str, object] = {"rank": rank}
    for coll_name, coll in (("big", collective), ("small", small)):
        reserved = []
        reserve = coll.reserve_staging

        def counted(*args, _reserve=reserve, _seen=reserved, **kwargs):
            _seen.append(1)
            return _reserve(*args, **kwargs)

        coll.reserve_staging = counted
        for i, (rows, columns, groups, width) in enumerate(_UNIT_CASES):
            gen = torch.Generator(device="cuda").manual_seed(1000 * i + rank)
            units = [
                [_fp32_values((rows, columns), gen, "cuda") for _ in range(width)]
                for _ in range(groups)
            ]
            key = f"{coll_name}.{i}"
            out[f"{key}.staged"] = par.scatter_units(coll, units)
            out[f"{key}.plain"] = sp_scatter(coll, par.unit_sum(units))
            if rows % world == 0:
                out[f"{key}.ar_staged"] = par.all_reduce_units(coll, units)
                out[f"{key}.ar_plain"] = par.all_reduce(coll, par.unit_sum(units))
        out[f"{coll_name}.reserved"] = len(reserved)
        coll.reserve_staging = reserve
    torch.cuda.synchronize()
    small.close()
    return out


@needs_gpu
@pytest.mark.parametrize("world", [pytest.param(2, marks=gpus(2)), pytest.param(4, marks=gpus(4))])
def test_unit_sums_reduced_through_the_staging_payload_are_the_plain_ones_bitwise(world):
    """``scatter_units`` / ``all_reduce_units`` against ``sp_scatter`` / ``all_reduce`` of the
    materialized ``unit_sum``, on every rank: one chunk (256 MiB capacity) and many (1 MiB)."""

    from rl_engine.backends.extension import _C

    if not hasattr(_C, "deterministic_collective_reduce_scatter_reserved"):
        pytest.skip("extension without reserved staging")
    ranks = run_world(world, _scatter_units_target, {"dummy": torch.zeros(1)}, capacity=1 << 20)
    for r in ranks:
        for coll_name in ("big", "small"):
            for i, (rows, *_rest) in enumerate(_UNIT_CASES):
                key = f"{coll_name}.{i}"
                assert _same_bits(r[f"{key}.staged"], r[f"{key}.plain"]), (int(r["rank"]), key)
                if rows % world == 0:
                    assert _same_bits(r[f"{key}.ar_staged"], r[f"{key}.ar_plain"]), key
        # the large cases went through the payload: one chunk each at 256 MiB, several at 1 MiB
        assert r["big.reserved"] >= len(_UNIT_CASES) - 1
        assert r["small.reserved"] > r["big.reserved"]


# --- Hierarchical (cross-node design) collective, exercised inside one node ----------------


def _hier_target(collective, dummy, *, local_size, dtype):
    import torch.distributed as dist

    from rl_engine.distributed.algorithms.hierarchical import HierarchicalCollective

    del dummy
    h = HierarchicalCollective(
        local_size, device=torch.cuda.current_device(), max_size_bytes=64 << 20
    )
    gen = torch.Generator().manual_seed(100 + dist.get_rank())
    x = (
        (torch.randn(257, 129, generator=gen) * 10 ** torch.randint(-3, 4, (257, 1), generator=gen))
        .to(dtype)
        .cuda()
    )
    flat = collective.all_reduce(x.clone())
    mine = h.all_reduce(x)
    rs = h.reduce_scatter(x[:256].contiguous())
    ag = h.all_gather(x[:2].contiguous())
    return {"flat": flat, "hier": mine, "rs": rs, "ag": ag, "x": x}


@needs_gpu
@gpus(4)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("local_size", [1, 2])
def test_hierarchical_equals_single_node_fixed_tree(local_size, dtype):
    ranks = run_world(
        4, _hier_target, {"dummy": torch.zeros(1)}, local_size=local_size, dtype=dtype
    )
    for r in ranks:
        assert torch.equal(r["flat"], r["hier"]), f"rank {r['rank']}: hierarchical != fixed tree"
    assert torch.equal(ranks[0]["rs"], ranks[0]["hier"][:64])
    assert torch.equal(ranks[3]["rs"], ranks[3]["hier"][192:256])
    assert torch.equal(ranks[1]["ag"], torch.cat([r["x"][:2] for r in ranks]))


def _fake_dist(rank: int, world: int, calls: list):
    """Just enough of ``torch.distributed`` for one rank to build a ``HierarchicalCollective``."""

    from types import SimpleNamespace

    everything = tuple(range(world))

    def new_group(ranks):
        calls.append(tuple(ranks))
        return tuple(ranks)

    return SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=everything),
        get_world_size=lambda group=None: len(everything if group is None else group),
        get_rank=lambda group=None: (everything if group is None else group).index(rank),
        get_process_group_ranks=lambda group: list(group),
        new_group=new_group,
        ProcessGroup=tuple,
    )


@pytest.mark.parametrize(("tp", "cp", "local_size"), [(2, 2, 1), (4, 2, 2), (8, 2, 4), (8, 1, 4)])
def test_hierarchical_subgroups_are_created_in_one_global_order(monkeypatch, tp, cp, local_size):
    """``dist.new_group`` is entered by every rank with the same lists in the same order, also
    when several TP groups (CP > 1) each build a hierarchical collective."""

    from types import SimpleNamespace

    import rl_engine.distributed.algorithms.hierarchical as hier

    world = tp * cp
    tp_ranks = [list(range(c * tp, (c + 1) * tp)) for c in range(cp)]
    monkeypatch.setattr(hier, "DeterministicCollective", lambda g, d, **_: SimpleNamespace(g=g))
    sequences = []
    for rank in range(world):
        calls: list = []
        monkeypatch.setattr(hier, "dist", _fake_dist(rank, world, calls))
        mine = tuple(tp_ranks[rank // tp])
        h = hier.HierarchicalCollective(local_size, mine, group_ranks=tp_ranks)
        sequences.append(calls)
        assert rank in h._local.g and rank in h._cross  # its own subgroups, of its own TP group
        assert set(h._local.g) | set(h._cross) <= set(mine)
        assert len(h._local.g) == local_size and len(h._cross) == tp // local_size
    assert all(seq == sequences[0] for seq in sequences)
    if cp > 1:  # a TP subgroup alone would make the ranks disagree; it is refused instead
        monkeypatch.setattr(hier, "dist", _fake_dist(0, world, []))
        with pytest.raises(ValueError, match="group_ranks"):
            hier.HierarchicalCollective(local_size, tuple(tp_ranks[0]))


@pytest.mark.parametrize("rank", [0, 1])
def test_compute_paths_refuse_a_sequence_shorter_than_cp_on_every_rank(rank):
    """``seq_len < cp`` is fine for data movement but not for the compute paths: every rank
    (also the one that holds a row) refuses before any GEMM or collective."""

    shard = par.SeqShard(1, 2, rank)
    with pytest.raises(ValueError, match="at least one row per rank"):
        par.seq_sharded_linear(torch.ones(shard.hi - shard.lo, 4), torch.ones(3, 4), shard)
    grid = h3_tp.Grid(1, 2, 0, rank)
    with pytest.raises(ValueError, match="at least one row per rank"):
        h3_tp.run_tp_block({}, torch.ones(1, 1, 8), None, torch.zeros(1), (None, None), None, grid)
    par.require_rows_on_every_rank(par.SeqShard(2, 2, rank))  # one row each: accepted


@pytest.mark.parametrize("rank", [0, 1])
def test_chained_model_entry_refuses_a_sequence_shorter_than_cp_on_every_rank(rank):
    """``run_tp_block_rows`` is where the full model enters a block, not ``run_tp_block``."""

    shard = par.SeqShard(1, 2, rank)
    grid = h3_tp.Grid(1, 2, 0, rank)
    rows = shard.sizes[rank]
    with pytest.raises(ValueError, match="at least one row per rank"):
        h3_tp.run_tp_block_rows(
            {},
            torch.ones(1, rows, 8),
            torch.zeros(rows, dtype=torch.long),
            torch.ones(rows, 4),
            torch.ones(rows, 4),
            torch.zeros(1, 8),
            None,
            grid,
            sp=False,
            shard=shard,
        )


def _ops_calls(fn) -> dict[str, int]:
    """How often ``fn`` calls each ``ops.<name>(...)`` (from its syntax tree)."""

    import ast
    import inspect
    import textwrap

    calls: dict[str, int] = {}
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):
        f = node.func if isinstance(node, ast.Call) else None
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "ops":
            calls[f.attr] = calls.get(f.attr, 0) + 1
    return calls


def _references(source: str) -> set[str]:
    """Every name the code in ``source`` refers to: names, attributes and imported names (not
    comments or strings)."""

    import ast
    import textwrap

    refs: set[str] = set()
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.Name):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            refs.update(alias.name.rsplit(".", 1)[-1] for alias in node.names)
    return refs


def test_grid_block_runs_the_qk_norm_and_rope_rows_it_reports():
    """The grid's ``kernels`` report lists ``CandidateOps``' ``qk_norm`` and ``rope``; the block
    runs both for Q and K, and no longer the Diffusers rotation.

    A wiring check: the rope row's forward is bitwise ``provider_apply_rotary`` (its parity and
    backward are pinned in ``tests/ops/rope/test_h3_mm_rope.py``), so a block forward cannot
    tell the two bindings apart."""

    import inspect

    calls = _ops_calls(h3_tp.run_tp_block_rows)
    assert calls.get("qk_norm") == 2  # Q and K
    assert calls.get("rope") == 2  # Q and K
    assert "provider_apply_rotary" not in _references(inspect.getsource(h3_tp))


def test_the_rotation_reference_check_sees_code_not_comments():
    """The check above fails on the pre-row binding and ignores a comment or string naming it."""

    before = (
        "from rl_engine.validation.models import h3_provider as prov\n"
        "q, k = prov.provider_apply_rotary(q, cos, sin), prov.provider_apply_rotary(k, cos, sin)\n"
    )
    assert "provider_apply_rotary" in _references(before)
    assert "provider_apply_rotary" in _references(
        "from rl_engine.validation.models.h3_provider import provider_apply_rotary\n"
    )
    after = (
        "# bitwise provider_apply_rotary\n"
        "q = ops.rope(q, cos, sin)\n"
        "note = 'provider_apply_rotary'\n"
    )
    assert "provider_apply_rotary" not in _references(after)


class _ProjectionOps:
    """``ops`` stand-in: records the WS1 projection call."""

    def __init__(self):
        self.calls = []

    def projection(self, temb, weight, bias):
        self.calls.append((temb, weight, bias))
        return ("ws1",)


def test_adaln_table_runs_the_ws1_row_on_one_tp_rank():
    ops = _ProjectionOps()
    temb, weight, bias = torch.zeros(1, 4), torch.zeros(18 * 64, 4), torch.zeros(18 * 64)
    assert h3_tp.adaln_table(temb, weight, bias, ops, h3_tp.Grid(1, 2, 0, 1)) == ("ws1",)
    assert ops.calls == [(temb, weight, bias)]


@pytest.mark.parametrize("tp", [2, 4])
def test_adaln_table_runs_tp_adaln_on_the_rank_rows(monkeypatch, tp):
    """``tp > 1``: ``tp_adaln_3mod`` on the TP collective, sized by the whole table."""

    from rl_engine.backends.cuda.model_specific.minimax_h3 import tp_adaln_projection as tpa

    made = []

    class FakeOp:
        def __init__(self, collective, n_total):
            made.append((collective, n_total))

        def __call__(self, temb, weight, bias):
            return ("tp", weight.shape[0])

    monkeypatch.setattr(tpa, "H3TPAdaLNProjectionCudaOp", FakeOp)
    coll = object()
    grid = h3_tp.Grid(tp, 1, tp - 1, 0, tp_collective=coll)
    weight, bias = torch.zeros(18 * 64 * 4 // tp, 4), torch.zeros(18 * 64 * 4 // tp)
    ops = _ProjectionOps()
    assert h3_tp.adaln_table(torch.zeros(1, 4), weight, bias, ops, grid) == ("tp", weight.shape[0])
    assert made == [(coll, 18 * 64 * 4)] and not ops.calls


def test_adaln_table_refuses_a_trainable_projection_under_tp():
    """``tp_adaln_3mod`` on the grid computes no weight gradient: refused, not dropped."""

    grid = h3_tp.Grid(2, 1, 0, 0)
    weight = torch.zeros(18 * 64, 4, requires_grad=True)
    with pytest.raises(ValueError, match="frozen"):
        h3_tp.adaln_table(torch.zeros(1, 4), weight, torch.zeros(18 * 64), None, grid)
    with torch.no_grad(), pytest.raises(Exception) as info:  # no gradient: not refused for that
        h3_tp.adaln_table(torch.zeros(1, 4), weight, torch.zeros(18 * 64), None, grid)
    assert "frozen" not in str(info.value)


class _CappedCollective:
    """Dimension-0 collectives of ``world`` ranks that all hold this rank's tensor, with a
    capacity: every call's input is recorded and refused above it."""

    def __init__(self, world, max_size_bytes=None):
        self.world_size, self.calls = world, []
        if max_size_bytes is not None:
            self.max_size_bytes = max_size_bytes

    def _take(self, t):
        size = t.numel() * t.element_size()
        assert t.is_contiguous()
        assert size <= getattr(self, "max_size_bytes", size), "above the collective's capacity"
        self.calls.append(size)

    def all_gather(self, t):
        self._take(t)
        return torch.cat([t + r for r in range(self.world_size)])

    def all_reduce(self, t):
        self._take(t)
        return t * self.world_size

    def reduce_scatter(self, t):
        self._take(t)
        return (t * self.world_size)[: t.shape[0] // self.world_size]


class TestCollectiveCapacity:
    """A tensor above the collective's capacity goes through it in column slices: the same
    result, every call within the capacity."""

    @pytest.mark.parametrize("op", ["all_gather", "reduce_scatter", "all_reduce"])
    @pytest.mark.parametrize("shape", [(8, 37), (8, 5, 37), (4, 1)])
    def test_an_oversized_tensor_is_split_by_columns(self, op, shape):
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        t = torch.randn(shape)
        whole, capped = _CappedCollective(4), _CappedCollective(4, max_size_bytes=t.numel() + 12)
        call = {"all_gather": ws2_comm.all_gather, "reduce_scatter": ws2_comm.reduce_scatter}.get(
            op, par.all_reduce
        )
        got = call(capped, t)
        assert torch.equal(got, getattr(whole, op)(t))
        if shape[-1] > 1:
            assert len(capped.calls) > 1 and sum(capped.calls) == t.numel() * 4
        assert call(_CappedCollective(4, max_size_bytes=1 << 20), t).shape == got.shape

    def test_within_the_capacity_is_one_call_and_one_column_too_many_is_refused(self):
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        t = torch.randn(8, 16)
        fits = _CappedCollective(2, max_size_bytes=t.numel() * 4)
        ws2_comm.all_gather(fits, t)
        assert fits.calls == [t.numel() * 4]
        with pytest.raises(ValueError, match="one column"):
            ws2_comm.all_gather(_CappedCollective(2, max_size_bytes=8), t)

    def test_gather_rows_splits_a_shard_above_the_capacity(self):
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        shard = torch.randn(4096, 64)  # 1 MiB: above the padding range
        capped = _CappedCollective(2, max_size_bytes=shard.numel() * 4 // 3)
        got = ws2_comm.gather_rows(capped, shard)
        assert torch.equal(got, _CappedCollective(2).all_gather(shard))
        assert len(capped.calls) == 4


class _World:
    """``world`` ranks on threads: rank ``r``'s collective sees every rank's input of the same
    call. ``reduce_scatter`` and ``all_reduce`` add the ranks' tensors in rank order."""

    def __init__(self, world):
        import threading

        self.world, self.inputs, self.barrier = world, [None] * world, threading.Barrier(world)

    def collective(self, rank, max_size_bytes=None):
        world = self

        class _Rank(_CappedCollective):
            def __init__(self):
                super().__init__(world.world, max_size_bytes)
                self.rank = rank

            def _exchange(self, t):
                self._take(t)
                world.barrier.wait()
                world.inputs[rank] = t.clone()
                world.barrier.wait()
                got = list(world.inputs)
                world.barrier.wait()
                return got

            def all_gather(self, t):
                return torch.cat(self._exchange(t))

            def reduce_scatter(self, t):
                parts = self._exchange(t)
                total = parts[0].clone()
                for p in parts[1:]:
                    total = total + p
                n = t.shape[0] // world.world
                return total[rank * n : (rank + 1) * n].contiguous()

        return _Rank()

    def run(self, fn):
        import threading

        out, errors = [None] * self.world, []

        def body(r):
            try:
                out[r] = fn(r)
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.world)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            raise errors[0]
        return out


class TestUnevenSequenceParallel:
    """``ws2_comm.sp_span`` / ``sp_gather`` / ``sp_scatter``: rows that do not split evenly."""

    @pytest.mark.parametrize(("rows", "world"), [(8, 4), (9, 4), (11, 4), (263, 4), (7, 2), (5, 8)])
    def test_spans_tile_the_rows_in_rank_order(self, rows, world):
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        spans = [ws2_comm.sp_span(rows, world, r) for r in range(world)]
        assert spans[0][0] == 0 and spans[-1][1] == rows
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        share = -(-rows // world)
        assert all(hi - lo <= share for lo, hi in spans)
        assert ws2_comm.sp_fits(rows, world) == all(hi > lo for lo, hi in spans)
        if rows % world == 0:
            assert spans == [(r * share, (r + 1) * share) for r in range(world)]

    @pytest.mark.parametrize("rows", [8, 9, 11, 13])
    @pytest.mark.parametrize("cap", [None, 64], ids=["one_call", "column_slices"])
    def test_gather_returns_every_row_exactly(self, rows, cap):
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        world, full = 4, torch.randn(rows, 6)
        w = _World(world)

        def rank_fn(r):
            lo, hi = ws2_comm.sp_span(rows, world, r)
            coll = w.collective(r, cap)
            got = ws2_comm.sp_gather(coll, full[lo:hi].contiguous(), rows)
            assert all(size <= (cap or size) for size in coll.calls)
            return got

        for got in w.run(rank_fn):
            assert torch.equal(got, full)

    @pytest.mark.parametrize("rows", [8, 9, 11, 13])
    @pytest.mark.parametrize("cap", [None, 64], ids=["one_call", "column_slices"])
    def test_scatter_gives_each_rank_its_rows_of_the_sum(self, rows, cap):
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        world = 4
        parts = [torch.randn(rows, 6) for _ in range(world)]
        total = parts[0].clone()
        for p in parts[1:]:
            total = total + p
        w = _World(world)

        def rank_fn(r):
            coll = w.collective(r, cap)
            return ws2_comm.sp_scatter(coll, parts[r])

        for r, got in enumerate(w.run(rank_fn)):
            lo, hi = ws2_comm.sp_span(rows, world, r)
            assert torch.equal(got, total[lo:hi])

    def test_an_even_split_calls_the_collective_unpadded(self):
        """Rows that split evenly reach the collective as they are (today's calls)."""
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ws2_comm

        w = _World(2)
        t = torch.randn(8, 3)

        def rank_fn(r):
            coll = w.collective(r)
            ws2_comm.sp_scatter(coll, t)
            ws2_comm.sp_gather(coll, t[:4].contiguous(), 8)
            return coll.calls

        for calls in w.run(rank_fn):
            assert calls == [t.numel() * 4, t[:4].numel() * 4]
