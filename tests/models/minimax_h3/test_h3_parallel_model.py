# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The pieces of the full-model WS2 harness: row spans, exact slice / gather, first drift, chaining.

``h3_parallel_model.parallel_model_execution`` itself needs the 33B checkpoint and is exercised by
``tools/validation/models/h3_parallel_full_model.py``. Here the same slicing, gathering and block
body are chained over a few blocks with block 0's real weights, on real NCCL ranks, and compared
with the canonical single-GPU chain bit for bit, forward and backward.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.validation.distributed.h3_ws2 import run_world
from rl_engine.validation.models import h3_parallel_model as pm

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def gpus(n):
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")


def _world(world, target, inputs, **kwargs):
    return run_world(world, target, inputs, deterministic_collective=False, **kwargs)


class TestSpans:
    @pytest.mark.parametrize(("tp", "cp", "length"), [(1, 1, 5), (2, 3, 40), (4, 2, 261)])
    def test_spans_tile_the_sequence_without_sp(self, tp, cp, length):
        """Without SP the rank spans tile ``[0, length)`` and there is one per rank."""
        spans = pm.rank_spans(tp, cp, length, sp=False)
        covered = sorted({s for s in spans})
        assert covered[0][0] == 0 and covered[-1][1] == length
        assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))
        assert len(spans) == tp * cp

    def test_sp_spans_are_disjoint_shares(self):
        """With SP every rank holds a disjoint share of the rows."""
        spans = pm.rank_spans(4, 2, 40, sp=True)
        assert sorted(spans) == [(i * 5, i * 5 + 5) for i in range(8)]

    def test_sp_needs_divisible_rows(self):
        """SP refuses a CP shard whose rows are not divisible by ``tp``."""
        with pytest.raises(ValueError, match="divisible"):
            pm.rank_spans(4, 2, 12, sp=True)

    @pytest.mark.parametrize(
        ("tp", "cp", "length", "applies"),
        [
            (4, 1, 4296, True),
            (4, 1, 4297, False),
            (4, 2, 40, True),
            (4, 2, 12, False),
            (1, 1, 8, False),
            (2, 3, 42, True),
            (2, 3, 41, False),
        ],
    )
    def test_auto_sp_applies_exactly_when_the_spans_allow_it(self, tp, cp, length, applies):
        """``sp="auto"`` (the rollout's) uses SP exactly when ``rank_spans`` accepts it."""
        assert pm.sp_divides(tp, cp, length) is applies
        if applies:
            pm.rank_spans(tp, cp, length, sp=True)
        elif tp > 1:
            with pytest.raises(ValueError, match="divisible"):
                pm.rank_spans(tp, cp, length, sp=True)


class TestShardLeaf:
    """A weight shard becomes a leaf without a copy when it is contiguous (``h3_tp.shard_leaf``)."""

    @pytest.mark.parametrize("tp, tp_rank", [(1, 0), (2, 1), (4, 3)])
    def test_a_contiguous_row_shard_is_a_view_of_the_weight(self, tp, tp_rank):
        """A row shard shares the weight's storage, is a gradient leaf, and is recorded."""
        from rl_engine.validation.models import h3_tp

        weight = torch.randn(16, 8).bfloat16().requires_grad_()
        shard = par.shard_rows(weight, tp, tp_rank)
        leaves: dict[str, torch.Tensor] = {}
        leaf = h3_tp.shard_leaf("w", shard, leaves)
        assert leaf.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        assert leaf.data_ptr() == shard.data_ptr() and torch.equal(leaf, shard)
        assert leaf.is_leaf and leaf.requires_grad and leaves == {"w": leaf}
        leaf.float().sum().backward()
        assert weight.grad is None  # the gradient goes to the leaf, not to the weight

    def test_a_non_contiguous_shard_is_copied(self):
        """A slice that is not contiguous gives a contiguous copy as the leaf."""
        from rl_engine.validation.models import h3_tp

        weight = torch.randn(8, 16).bfloat16()
        shard = weight[:, 8:]  # a non-contiguous slice (``shard_cols`` copies before this)
        leaf = h3_tp.shard_leaf("w", shard, {})
        assert not shard.is_contiguous() and leaf.is_contiguous() and torch.equal(leaf, shard)
        assert leaf.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()

    def test_without_leaves_nothing_requires_grad(self):
        """Without a ``leaves`` dict (no gradients wanted) the shard is a plain detached view."""
        from rl_engine.validation.models import h3_tp

        weight = torch.randn(16, 8).requires_grad_()
        leaf = h3_tp.shard_leaf("w", weight, None)
        assert not leaf.requires_grad and leaf.data_ptr() == weight.data_ptr()


class TestDigestOnGrad:
    """A weight-shard gradient is reduced to its digest as it is accumulated, then freed."""

    @pytest.mark.parametrize("tp_rank", [0, 1])
    def test_the_hook_digests_the_shard_and_frees_the_gradient(self, tp_rank):
        """The hook stores the digest of this rank's shard of the gradient and frees ``grad``."""
        name = next(iter(pm.SHARDED_WEIGHTS))
        state = pm.ParallelState(None, False)  # type: ignore[arg-type]
        state.digest_leaf = lambda n, grad: pm.exact_digest(pm.shard_of(grad, n, 2, tp_rank))
        leaf = torch.randn(8, 8).bfloat16().requires_grad_()
        pm._digest_on_grad(state, f"3.{name}", name, leaf)
        grad = torch.randn(8, 8).bfloat16()
        (leaf * grad).sum().backward()
        assert leaf.grad is None
        expected = pm.exact_digest(pm.shard_of(grad, name, 2, tp_rank))
        assert state.digests == {f"3.{name}": expected}

    def test_a_recomputed_leaf_replaces_the_digest_of_the_same_key(self):
        """A recomputed leaf (checkpointing) overwrites the digest stored under the same key."""
        state = pm.ParallelState(None, False)  # type: ignore[arg-type]
        state.digest_leaf = lambda n, grad: pm.exact_digest(grad)
        for scale in (1.0, 2.0):
            leaf = torch.ones(4, 4).bfloat16().requires_grad_()
            pm._digest_on_grad(state, "0.w", "w", leaf)
            (leaf * scale).sum().backward()
        assert state.digests == {"0.w": pm.exact_digest(torch.full((4, 4), 2.0).bfloat16())}


class TestFirstDrift:
    def _case(self):
        """Four zero snapshots, two rank spans and per-row modality tags."""
        ref = {f"block.{i}": torch.zeros(1, 8, 4) for i in range(4)}
        spans = [(0, 4), (4, 8)]
        tags = torch.tensor([1, 1, 0, 0, 0, 0, 2, 2])
        return ref, spans, tags

    def test_no_drift(self):
        """Identical snapshots report no drift."""
        ref, spans, tags = self._case()
        assert pm.first_drift(ref, {k: v.clone() for k, v in ref.items()}, spans, tags) is None

    def test_names_block_row_owner_and_modality(self):
        """The first drift names its block, first row, owning rank and modality."""
        ref, spans, tags = self._case()
        seen = {k: v.clone() for k, v in ref.items()}
        seen["block.2"][0, 6, 1] = 1.0  # and everything after it differs too
        seen["block.3"][0, 5:, :] = 2.0
        report = pm.first_drift(ref, seen, spans, tags)
        assert report == {
            "node": "block.2",
            "first_row": 6,
            "rows_differing": 1,
            "owner_ranks": [1],
            "modality": "audio",
        }

    def test_a_length_mismatch_is_refused(self):
        """Tags or snapshots of another packed length than the spans are refused, not misread."""
        ref, spans, tags = self._case()
        seen = {k: v.clone() for k, v in ref.items()}
        with pytest.raises(ValueError, match="7 token tags for a packed length of 8"):
            pm.first_drift(ref, seen, spans, tags[:7])
        longer = {k: torch.zeros(1, 9, 4) for k in ref}
        with pytest.raises(ValueError, match="block.0 has 9 rows; the spans cover 8"):
            pm.first_drift(longer, {k: v.clone() for k, v in longer.items()}, spans, None)

    def test_replicated_rows_name_every_holder(self):
        """A row held by several ranks names every holder."""
        ref, _, tags = self._case()
        seen = {k: v.clone() for k, v in ref.items()}
        seen["block.0"][0, 1, 0] = 1.0
        assert pm.first_drift(ref, seen, [(0, 4), (0, 4), (4, 8)], tags)["owner_ranks"] == [0, 1]

    def test_order_decides_which_node_is_first(self):
        """The node order passed in decides which drift is reported first."""
        ref, spans, tags = self._case()
        seen = {k: v.clone() for k, v in ref.items()}
        seen["block.1"][0, 0, 0] = 1.0
        seen["block.3"][0, 7, 0] = 1.0
        order = ["block.3", "block.1"]  # backward order
        assert pm.first_drift(ref, seen, spans, tags, order)["node"] == "block.3"

    def test_a_node_missing_from_either_run_is_refused(self):
        """Runs holding different nodes, or an order naming a node neither holds, are refused,
        never reported as no drift."""
        ref, spans, tags = self._case()
        seen = {k: v.clone() for k, v in ref.items()}
        seen["block.9"] = torch.ones(1, 8, 4)  # only the observed run has it
        with pytest.raises(ValueError, match=r"different nodes: \['block.9'\]"):
            pm.first_drift(ref, seen, spans, tags)
        del seen["block.9"], seen["block.0"]
        with pytest.raises(ValueError, match=r"different nodes: \['block.0'\]"):
            pm.first_drift(ref, seen, spans, tags, ["block.1"])
        seen = {k: v.clone() for k, v in ref.items()}
        with pytest.raises(ValueError, match=r"neither run holds: \['block.7'\]"):
            pm.first_drift(ref, seen, spans, tags, ["block.1", "block.7"])
        # an order may name a subset (the runner orders the forward and the backward nodes apart)
        assert pm.first_drift(ref, seen, spans, tags, ["block.1"]) is None


class TestInjection:
    """The negative control must perturb a copy of the row that reaches the assembled output."""

    def test_without_sp_only_the_last_tp_holder_may_inject(self):
        """TP2 x CP1 without SP: both ranks hold every row, the assembly keeps rank 1's copy."""
        spans = pm.rank_spans(2, 1, 10, False)
        pm.check_injection(spans, 0, 1)
        with pytest.raises(ValueError, match=r"keeps the copy of rank 1 \(holders \[0, 1\]\)"):
            pm.check_injection(spans, 0, 0)

    def test_with_sp_the_one_holder_injects_and_no_other_rank(self):
        """TP2 x CP1 with SP: row 7 is rank 1's alone, so rank 0 cannot perturb it."""
        spans = pm.rank_spans(2, 1, 10, True)
        pm.check_injection(spans, 7, 1)
        with pytest.raises(ValueError, match="rank 0 cannot perturb row 7"):
            pm.check_injection(spans, 7, 0)
        with pytest.raises(ValueError, match="not in the packed sequence"):
            pm.check_injection(spans, 10, 1)

    def test_the_recorded_controls_are_accepted(self):
        """The two H100 controls on TP4 x CP2 (40 rows): ``17:5:3`` without SP, ``17:16:3`` with."""
        pm.check_injection(pm.rank_spans(4, 2, 40, False), 5, 3)
        pm.check_injection(pm.rank_spans(4, 2, 40, True), 16, 3)


def test_ulysses_refuses_a_head_split_the_h3_kernels_cannot_run():
    """TP1 x CP7 gives 8 heads per rank: refused when the grid is made, the ring still allowed."""
    from rl_engine.validation.models import h3_tp

    with pytest.raises(ValueError, match="splits 56 heads over cp=7.*use cp_mode='ring'"):
        h3_tp.make_grid(1, 7, attention="h3_full", cp_mode="ulysses")
    with pytest.raises(ValueError, match="cannot split 14 heads over cp=3"):
        h3_tp.check_ulysses_heads(4, 3, attention="interim", cp_mode="ulysses")
    for tp, cp in ((1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (4, 2), (8, 1)):
        h3_tp.check_ulysses_heads(tp, cp, attention="h3_full", cp_mode="ulysses")
    h3_tp.check_ulysses_heads(1, 7, attention="h3_full", cp_mode="ring")


class TestDigestChunks:
    def test_chunks_give_the_values_of_one_pass(self):
        """Any chunk size gives the closed-form checksums of the whole tensor."""
        gen = torch.Generator().manual_seed(2)
        x = torch.randn(301, 7, generator=gen).bfloat16()
        words = x.view(torch.int16).reshape(-1).to(torch.int64)
        weights = torch.arange(words.numel(), dtype=torch.int64) % 2147483629 + 1
        expected = [int(words.sum()), int((words * weights).sum())]
        for chunk in (1, 7, 300, words.numel(), 1 << 24):
            assert pm.exact_digest(x, chunk=chunk) == expected

    def test_an_odd_byte_count_is_padded(self):
        """A tensor with an odd number of bytes is read with one zero byte appended."""
        x = torch.arange(5, dtype=torch.uint8)
        padded = torch.cat([x, x.new_zeros(1)])
        assert pm.exact_digest(x, chunk=2) == pm.exact_digest(padded)


@needs_gpu
class TestDigest:
    def test_equal_tensors_agree_and_one_flipped_bit_disagrees(self):
        """Equal tensors give equal digests; one flipped bit changes the digest."""
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(300, 7, generator=gen).bfloat16().cuda()
        assert pm.exact_digest(x) == pm.exact_digest(x.clone())
        y = x.clone().view(torch.int16)
        y[123, 3] ^= 1
        assert pm.exact_digest(x) != pm.exact_digest(y.view(torch.bfloat16))

    def test_a_swap_of_two_values_is_seen(self):
        """Swapping two values changes the digest."""
        x = torch.arange(64, dtype=torch.float32).bfloat16().cuda()
        y = x.clone()
        y[[3, 40]] = y[[40, 3]]
        assert pm.exact_digest(x) != pm.exact_digest(y)


def _slice_gather_target(collective, dummy, *, tp, cp, sp, length):
    import torch.distributed as dist

    del collective, dummy
    rank = dist.get_rank()
    spans = pm.rank_spans(tp, cp, length, sp)
    gen = torch.Generator().manual_seed(4)
    full = torch.randn(1, length, 6, generator=gen).bfloat16().cuda().requires_grad_(True)
    rows = pm._RowsSlice.apply(full, spans, rank)
    back = pm._RowsGather.apply(rows, spans, rank, length)
    weight = torch.randn(1, length, 6, generator=torch.Generator().manual_seed(5)).bfloat16().cuda()
    (back.float() * weight.float()).sum().backward()
    lo, hi = spans[rank]
    return {
        "forward": torch.tensor(int(torch.equal(back, full.detach()))),
        "slice": torch.tensor(int(torch.equal(rows, full.detach()[:, lo:hi]))),
        # every rank's slice receives its rows' share, gathered back: the identity
        "grad": torch.tensor(int(torch.equal(full.grad, weight))),
    }


@needs_gpu
@pytest.mark.parametrize(
    ("tp", "cp", "sp", "length"),
    [
        pytest.param(2, 1, False, 12, marks=gpus(2)),
        pytest.param(2, 1, True, 12, marks=gpus(2)),
        pytest.param(1, 3, False, 13, marks=gpus(3)),
        pytest.param(2, 2, True, 40, marks=gpus(4)),
        pytest.param(2, 2, False, 261, marks=gpus(4)),
    ],
)
def test_slice_then_gather_is_the_identity_with_an_identity_adjoint(tp, cp, sp, length):
    """Slicing to rank rows and gathering back is the identity, forward and backward."""
    ranks = _world(
        tp * cp, _slice_gather_target, {"dummy": torch.zeros(1)}, tp=tp, cp=cp, sp=sp, length=length
    )
    for r in ranks:
        assert all(int(v) == 1 for k, v in r.items() if k != "rank"), r


def _chain_target(collective, dummy, *, tp, cp, sp, cp_mode, depth, through=False):
    """``depth`` copies of block 0 chained through slice / gather, canonical grid vs this grid.

    ``through``: this grid slices once before the first block and gathers once after the last
    (``parallel_model_execution(rows_through=True)``); the canonical chain keeps both per block."""

    import torch.distributed as dist

    from rl_engine.validation.models import h3_block as hb
    from rl_engine.validation.models import h3_tp
    from rl_engine.validation.models.h3_weights import load_h3_block_weights

    del collective, dummy
    rank = dist.get_rank()
    weights = load_h3_block_weights("cuda")
    ctx = hb.make_block_context(weights, layout="tiny", seed=0)
    length = int(ctx["seq_len"])
    ops = hb.CandidateOps()
    grad = torch.randn(1, length, hb.HIDDEN, generator=torch.Generator().manual_seed(8))
    grad = grad.bfloat16().cuda()

    def run(grid, with_sp, world_rank, rows_through=False):
        """Chain the blocks on ``grid``; return the output, input gradient and leaf gradients."""
        spans = pm.rank_spans(grid.tp, grid.cp, length, with_sp)
        hidden = ctx["hidden"].clone().requires_grad_(True)
        x, leaves_all = hidden, []
        shard = grid.seq_shard(length)
        lo, hi = spans[world_rank]
        if rows_through:
            x = pm._RowsSlice.apply(x, spans, world_rank)
        for _ in range(depth):
            h_res = x if rows_through else pm._RowsSlice.apply(x, spans, world_rank)
            cos, sin = par.coshard(shard, ctx["rope"][0], ctx["rope"][1], dim=0)
            idx = par.coshard(shard, ctx["index"], dim=0)[0]
            leaves: dict[str, torch.Tensor] = {}
            out = h3_tp.run_tp_block_rows(
                weights,
                h_res,
                idx[lo - shard.lo : hi - shard.lo],
                cos,
                sin,
                ctx["temb"],
                ops,
                grid,
                sp=with_sp,
                shard=shard,
                leaves=leaves,
            )
            x = out if rows_through else pm._RowsGather.apply(out, spans, world_rank, length)
            leaves_all.append(leaves)
        if rows_through:
            x = pm._RowsGather.apply(x, spans, world_rank, length)
        x.backward(grad)
        return x.detach(), hidden.grad, [{n: lf.grad for n, lf in lv.items()} for lv in leaves_all]

    grid = h3_tp.make_grid(tp, cp, attention="h3_full", cp_mode=cp_mode)
    ref_out, ref_dx, ref_leaves = run(h3_tp.Grid(1, 1, 0, 0, attention="h3_full"), False, 0)
    out, dx, leaves = run(grid, sp, rank, through)
    flags = {
        "forward": int(torch.equal(out, ref_out)),
        "input_grad": int(torch.equal(dx, ref_dx)),
    }
    # weight shards of the TP-sharded projections: slices of the unsharded gradient, also with CP
    ok = True
    for d in range(depth):
        for name in pm.SHARDED_WEIGHTS:
            want = pm.shard_of(ref_leaves[d][name], name, tp, grid.tp_rank)
            ok &= bool(torch.equal(leaves[d][name], want))
    flags["weight_shards"] = int(ok)
    return {k: torch.tensor(v) for k, v in flags.items()}


@needs_gpu
@pytest.mark.parametrize(
    ("tp", "cp", "sp", "mode"),
    [
        pytest.param(2, 1, False, "ring", marks=gpus(2)),
        pytest.param(2, 1, True, "ring", marks=gpus(2)),
        pytest.param(1, 3, False, "ring", marks=gpus(3)),
        pytest.param(2, 2, False, "ring", marks=gpus(4)),
        pytest.param(2, 2, True, "ring", marks=gpus(4)),
        pytest.param(2, 2, True, "ulysses", marks=gpus(4)),
        pytest.param(4, 2, True, "ring", marks=gpus(8)),
    ],
)
def test_chained_blocks_equal_the_canonical_chain_bitwise(tp, cp, sp, mode, h3_block_weights_cuda):
    """Chained blocks on a grid equal the canonical chain bitwise, weight gradients included.

    ``h3_block_weights_cuda`` skips the case before any worker starts when the pinned block
    weights are missing; each worker loads its own copy.
    """
    del h3_block_weights_cuda
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.attention import h3_full_attention as fa

    try:
        fa._extension()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    ranks = _world(
        tp * cp,
        _chain_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        cp=cp,
        sp=sp,
        cp_mode=mode,
        depth=3,
    )
    for r in ranks:
        bad = [k for k, v in r.items() if k != "rank" and int(v) != 1]
        assert not bad, f"rank {int(r['rank'])}: {bad}"


@needs_gpu
@pytest.mark.parametrize(
    ("tp", "cp", "sp", "mode"),
    [
        pytest.param(2, 1, False, "ring", marks=gpus(2)),
        pytest.param(2, 1, True, "ring", marks=gpus(2)),
        pytest.param(1, 3, False, "ring", marks=gpus(3)),
        pytest.param(2, 2, False, "ulysses", marks=gpus(4)),
        pytest.param(2, 2, True, "ulysses", marks=gpus(4)),
        pytest.param(4, 2, True, "ring", marks=gpus(8)),
    ],
)
def test_rows_kept_between_blocks_equal_the_canonical_chain_bitwise(
    tp, cp, sp, mode, h3_block_weights_cuda
):
    """One slice before the first block and one gather after the last give the bytes of the
    canonical chain, which slices and gathers around every block: output, input gradient and
    weight-shard gradients."""
    del h3_block_weights_cuda
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.attention import h3_full_attention as fa

    try:
        fa._extension()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    ranks = _world(
        tp * cp,
        _chain_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        cp=cp,
        sp=sp,
        cp_mode=mode,
        depth=3,
        through=True,
    )
    for r in ranks:
        bad = [k for k, v in r.items() if k != "rank" and int(v) != 1]
        assert not bad, f"rank {int(r['rank'])}: {bad}"


class TestRowsThrough:
    """The wiring of ``rows_through``: who slices, who gathers, and when it is off."""

    class _Carrier:
        def __init__(self):
            self.events = []

        def enter_rows(self, hidden):
            self.events.append(("enter", hidden.shape[1]))
            return hidden[:, 1:3]

        def leave_rows(self, rows, length):
            self.events.append(("leave", rows.shape[1], length))
            return torch.cat([rows.new_zeros(1, 1, 2), rows, rows.new_zeros(1, length - 3, 2)], 1)

    class _Model:
        gradient_checkpointing = False

    def test_run_blocks_brackets_the_loop_with_the_carrier(self):
        from rl_engine.validation.models import h3_packed_forward as hpf

        model, carrier, seen = self._Model(), self._Carrier(), []

        def block(hidden, *_):
            seen.append(hidden.shape[1])
            return hidden + 1

        setattr(model, hpf.ROWS_ATTR, carrier)
        hidden = torch.zeros(1, 5, 2)
        out = hpf.run_blocks(model, [block, block, block], hidden, None, None, None)
        assert seen == [2, 2, 2]  # every block ran on the carrier's rows
        assert carrier.events == [("enter", 5), ("leave", 2, 5)]
        assert out.shape == hidden.shape and torch.equal(out[:, 1:3], torch.full((1, 2, 2), 3.0))

    def test_run_blocks_without_a_carrier_is_the_plain_loop(self):
        from rl_engine.validation.models import h3_packed_forward as hpf

        out = hpf.run_blocks(
            self._Model(), [lambda h, *_: h + 1] * 2, torch.zeros(1, 5, 2), 0, 0, 0
        )
        assert torch.equal(out, torch.full((1, 5, 2), 2.0))

    def test_a_negative_control_keeps_the_gather_around_every_block(self):
        from rl_engine.validation.models import h3_tp

        state = pm.ParallelState(h3_tp.Grid(1, 1, 0, 0), False)
        assert not state.through()  # the default: every block gathers
        state.rows_through = True
        assert state.through()
        state.inject = (3, 0, 0)
        hidden = torch.zeros(1, 5, 2)
        assert not state.through()
        assert state.enter_rows(hidden) is hidden and state.leave_rows(hidden, 5) is hidden

    def test_the_canonical_grid_enters_and_leaves_with_every_row(self):
        from rl_engine.validation.models import h3_tp

        state = pm.ParallelState(h3_tp.Grid(1, 1, 0, 0), "auto")
        state.rows_through = True
        hidden = torch.arange(10.0).reshape(1, 5, 2)
        rows = state.enter_rows(hidden)
        assert torch.equal(rows, hidden) and torch.equal(state.leave_rows(rows, 5), hidden)
        assert state.spans(5) == (False, [(0, 5)])


class TestIndexCheckedOncePerPass:
    def test_the_same_index_is_checked_once_and_a_new_one_again(self, monkeypatch):
        from rl_engine.validation.models import h3_tp

        state = pm.ParallelState(h3_tp.Grid(1, 1, 0, 0), False)
        index = torch.tensor([0, 4, 8, 3])
        calls = []
        real_any = torch.Tensor.any
        monkeypatch.setattr(torch.Tensor, "any", lambda t, *a, **k: calls.append(1) or real_any(t))
        assert state.index_in_range(index, 9) and state.index_in_range(index, 9)
        assert len(calls) == 1  # the second block of the pass does not sync again
        assert state.index_in_range(index.clone(), 9) and len(calls) == 2  # another pass
        assert state.index_in_range(index, 12) and len(calls) == 3  # another table

    @pytest.mark.parametrize("bad", [-1, 9])
    def test_a_row_outside_the_table_is_refused_like_the_operators_do(self, bad):
        from rl_engine.validation.models import h3_tp

        state = pm.ParallelState(h3_tp.Grid(1, 1, 0, 0), False)
        index = torch.tensor([0, bad, 8])
        for _ in range(2):  # a refused index is not remembered as checked
            with pytest.raises(IndexError, match=r"\[0, 9\)"):
                state.index_in_range(index, 9)


class TestUnevenSpans:
    """``rank_spans(uneven=True)`` and ``sp="auto"`` for rows that do not split evenly."""

    def test_uneven_spans_tile_each_cp_ranks_rows(self):
        spans = pm.rank_spans(4, 1, 10, True, uneven=True)
        assert spans == [(0, 3), (3, 6), (6, 9), (9, 10)]
        spans = pm.rank_spans(2, 2, 21, True, uneven=True)
        assert sorted(spans) == sorted(set(spans)) and len(spans) == 4
        assert min(lo for lo, _ in spans) == 0 and max(hi for _, hi in spans) == 21

    def test_a_rank_without_rows_is_refused(self):
        with pytest.raises(ValueError, match="divisible"):
            pm.rank_spans(4, 1, 5, True, uneven=True)  # shares 2, 2, 1, 0

    def test_even_rows_keep_the_even_spans(self):
        assert pm.rank_spans(4, 2, 40, True, uneven=True) == pm.rank_spans(4, 2, 40, True)

    def _state(self, tp, cp):
        from types import SimpleNamespace

        return pm.ParallelState(SimpleNamespace(tp=tp, cp=cp), "auto")

    def test_auto_takes_uneven_sp_only_without_gradients(self):
        state = self._state(4, 1)
        with torch.no_grad():
            sp, spans = state.spans(4297)
        assert sp and spans[-1] == (3225, 4297)
        with torch.enable_grad():
            sp, spans = state.spans(4297)
        assert not sp and spans == [(0, 4297)] * 4

    def test_auto_keeps_even_sp_with_gradients(self):
        with torch.enable_grad():
            sp, spans = self._state(4, 1).spans(4296)
        assert sp and spans == pm.rank_spans(4, 1, 4296, True)

    def test_auto_without_a_row_for_every_rank_runs_without_sp(self):
        with torch.no_grad():
            sp, _ = self._state(4, 1).spans(5)
        assert not sp
