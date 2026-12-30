# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``ws2_image_pdd_cp``: the image transformer on TP / CP grids, the head on held rows.

Every rank builds the same seeded two-block weights (the released table's names, shapes and
dtypes), runs the transformer on the canonical ``Grid(1, 1, 0, 0)`` and then on the grid, and
compares the velocity and every block bit for bit, for one step and for the six-step loop (T2I
and an edit layout with references of different geometry). The single-process cases check the
canonical grid, the refusals and that the strict transformer's stages are its forward.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.minimax_h3_image import fingerprint as fp
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_block
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_trajectory as ht
from rl_engine.validation.models import h3_tp

BLOCKS = 2
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def gpus(n):
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")


def _h3_attention_or_skip():
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.attention import h3_full_attention as fa

    try:
        fa._extension()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def _weights():
    config = {**fp.transformer_config(), "num_layers": BLOCKS}
    g = torch.Generator("cuda").manual_seed(0)
    dtypes = {"F32": torch.float32, "BF16": torch.bfloat16}
    out = {}
    for name, (dtype, shape) in fp.expected_tensor_table(config).items():
        if "norm" in name and name.endswith(".weight") and len(shape) == 1:
            value = torch.ones(shape, device="cuda")
        else:
            value = torch.randn(shape, device="cuda", generator=g) * 0.02
        out[name] = value.to(dtypes[dtype])
    return out


def _strict(weights):
    heads = ph.from_diffusers(weights, sealed=False)
    return hs.StrictImageTransformer(
        weights, heads, num_layers=BLOCKS, ops=h3_block.CandidateOps(), require_attention_row=True
    )


# ``ws2_image_arbitrary_geometry`` edge layouts: (text rows, reference latent grids, target grid).
EDGE_LAYOUTS = {
    # 128 rows: on CP4 (32 each) ranks 0-2 hold text only, rank 3 text and the target; on
    # TP2 x CP2 with SP every rank holds 32 rows
    "text_only_ranks": (122, [], (4, 6)),
    # 27 rows: on CP3 (9, 9, 9) both shard boundaries fall inside reference 0 (rows 5..19)
    "split_reference": (5, [(6, 10), (4, 4)], (2, 6)),
    # 4 rows: one row per rank on CP4 or TP2 x CP2
    "one_row_per_rank": (1, [], (2, 6)),
    # 5 references of different geometry, 69 rows (odd), boundaries inside several of them
    "five_references": (18, [(2, 2), (6, 4), (4, 10), (2, 14), (8, 6)], (6, 10)),
}


def _layout(task):
    """T2I: 120 rows; edit: 150 rows (two references of different geometry, a prefix of 30);
    or one of ``EDGE_LAYOUTS``."""
    if task in EDGE_LAYOUTS:
        num_text, refs, target = EDGE_LAYOUTS[task]
        return pl.build_layout(torch.ones(num_text, dtype=torch.long), refs, target)
    tags = torch.ones(40, dtype=torch.long)
    refs = []
    if task == "edit":
        tags[3:9] = 0
        refs = [(8, 12), (6, 4)]
    return pl.build_layout(tags, refs, (16, 20))


def _inputs(task, step=2, seed=1):
    layout = _layout(task)
    unique, indices = ps.row_timestep_plan(layout)[step]
    g = torch.Generator().manual_seed(seed)
    return hs.StepInputs(
        torch.randn(1, layout.image_indices.numel(), 96, generator=g),
        torch.randn(1, layout.num_text_tokens, 5120, generator=g),
        layout,
        unique,
        indices,
        step,
    )


def _start(task):
    inputs = _inputs(task, step=0)
    return ht.TrajectoryStart(inputs.image_rows, inputs.prompt_embeds, inputs.layout)


def _sampler():
    return vs.ImageVelocitySampler(device="cuda")


# --- one process -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def strict():
    _h3_attention_or_skip()
    weights = _weights()
    yield _strict(weights)
    weights.clear()
    torch.cuda.empty_cache()


@CUDA
@pytest.mark.parametrize("task", ["t2i", "edit"])
def test_the_stages_are_the_strict_forward(strict, task):
    """``stream`` + blocks + ``head_rows`` + gather is the forward, node for node."""
    inputs = _inputs(task)
    trace = hs.StepTrace(keep_tensors=True)
    velocity = strict(inputs, trace=trace)
    s = strict.stream(inputs)
    assert torch.equal(s.hidden.cpu(), trace.tensors["packed"])
    assert torch.equal(s.selection().indices, inputs.layout.image_indices)
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    again = hs.StepTrace(keep_tensors=True)
    assert torch.equal(canonical(inputs, trace=again), canonical(inputs))
    assert velocity.shape == again.tensors["velocity"].shape


@CUDA
@pytest.mark.parametrize("task", ["t2i", "edit"])
def test_the_canonical_grid_is_close_to_ws1_and_deterministic(strict, task):
    """Not bitwise WS1 (O / down are the 8-unit tree), but close, and repeatable."""
    inputs = _inputs(task)
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    a, b = canonical(inputs), canonical(inputs)
    assert torch.equal(a, b)
    ws1 = strict(inputs)
    rel = float((a - ws1).norm() / ws1.norm())
    assert rel < 1e-2


@CUDA
def test_a_batch_is_refused(strict):
    from rl_engine.validation.models.h3_image_step import stack

    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    with pytest.raises(hp.TopologyError, match="batch: got a batch of 2"):
        canonical(stack([_inputs("t2i"), _inputs("t2i", seed=2)]))


@CUDA
def test_a_multi_rank_grid_needs_a_process_group(strict):
    with pytest.raises(hp.TopologyError, match="process group"):
        hp.ParallelImageTransformer(strict, h3_tp.Grid(2, 1, 0, 0, attention="h3_full"))


@CUDA
def test_the_bindings_name_the_grid(strict):
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    assert canonical.bindings["velocity"]["rfc_row"] == "image_transformer_output_gather"
    assert "run_tp_block_rows" in canonical.bindings["block.o_proj"]["grid"]


def _with_timesteps(inputs, unique):
    return hs.StepInputs(
        inputs.image_rows,
        inputs.prompt_embeds,
        inputs.layout,
        unique,
        inputs.timestep_indices,
        inputs.step,
    )


@CUDA
def test_the_adaln_memo_changes_no_byte(strict):
    """A hit hands the blocks the tables a miss computed: the bytes of blocks that compute them."""
    plain = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    plain.adaln_memo.tables = lambda inputs, temb: None  # every block computes its own table
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    calls = [(task, step) for task in ("t2i", "edit") for step in (0, 3, 0)]
    for task, step in calls:
        inputs = _inputs(task, step=step)
        assert torch.equal(model(inputs), plain(inputs)), (task, step)
    memo = model.readback()["adaln_memo"]
    assert memo["bypassed"] == 0 and memo["hits"] >= 2
    assert memo["hits"] + memo["misses"] == len(calls) and memo["entries"] == memo["misses"]
    assert plain.adaln_memo.readback()["entries"] == 0


@CUDA
@pytest.mark.parametrize(
    "name", ["transformer_blocks.1.adaln_proj.linear.bias", "time_embedder.linear_2.bias"]
)
def test_the_adaln_memo_misses_after_a_weight_update(strict, name):
    weights = dict(strict.weights)
    weights[name] = weights[name].clone()
    mine = _strict(weights)
    model = hp.ParallelImageTransformer(mine, hp.canonical_grid())
    inputs = _inputs("t2i")
    before = model(inputs)
    assert torch.equal(model(inputs), before)
    with torch.no_grad():
        weights[name].add_(0.25)  # in place: the tensor's version moves
    after = model(inputs)
    assert not torch.equal(after, before)
    assert torch.equal(after, hp.ParallelImageTransformer(mine, hp.canonical_grid())(inputs))
    assert model.adaln_memo.readback() == {"entries": 1, "hits": 1, "misses": 2, "bypassed": 0}


def test_the_adaln_index_is_checked_once_per_table_size():
    index = torch.tensor([0, 2, 1])
    checked = hp._index_checked_once(index)
    assert checked(3) is True
    index[1] = 7  # out of range now: a check that ran again would raise
    assert checked(3) is True
    with pytest.raises(IndexError, match=r"index must lie in \[0, 5\)"):
        checked(5)  # another table size is checked again
    with pytest.raises(IndexError, match=r"index must lie in \[0, 2\)"):
        hp._index_checked_once(torch.tensor([0, 2]))(2)


@CUDA
def test_the_once_per_pass_index_check_changes_no_byte(strict, monkeypatch):
    """Blocks that each range-check the index (``index_checked=None``) give the same bytes."""
    inputs = _inputs("edit")
    once = hp.ParallelImageTransformer(strict, hp.canonical_grid())(inputs)
    monkeypatch.setattr(hp, "_index_checked_once", lambda index: None)
    every_block = hp.ParallelImageTransformer(strict, hp.canonical_grid())(inputs)
    assert torch.equal(once, every_block)


@CUDA
def test_the_adaln_memo_is_bounded_and_keeps_out_of_gradients_and_tp(strict):
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    inputs = _inputs("t2i")

    # distinct timestep sets inside [0, 1]: the step's own values, scaled down a little
    def shifted(i):
        return _with_timesteps(inputs, inputs.unique_timesteps * (1.0 - 0.01 * (i + 1)))

    for i in range(hp.ADALN_MEMO_ENTRIES + 3):
        model(shifted(i))
    memo = model.adaln_memo.readback()
    assert memo["entries"] == hp.ADALN_MEMO_ENTRIES and memo["misses"] == memo["entries"] + 3
    # the oldest sets were dropped, the newest are held
    model(shifted(hp.ADALN_MEMO_ENTRIES + 2))
    assert model.adaln_memo.readback()["hits"] == 1
    model(inputs)
    assert model.adaln_memo.readback()["misses"] == memo["misses"] + 1

    temb = strict.stream(inputs).temb
    fresh = hp._AdaLNMemo(strict, hp.canonical_grid())
    assert fresh.tables(inputs, temb.detach().clone().requires_grad_()) is None  # a gradient
    with torch.no_grad():
        assert len(fresh.tables(inputs, temb)) == BLOCKS
    tp2 = hp._AdaLNMemo(strict, h3_tp.Grid(2, 1, 0, 0, attention="h3_full"))
    assert tp2.tables(inputs, temb) is None  # the tp>1 table is a collective
    assert fresh.readback()["bypassed"] == 1 and tp2.readback()["bypassed"] == 1


# --- grids on NCCL ranks -----------------------------------------------------------------------


def _grid_target(collective, dummy, *, tp, cp, sp, mode, task, steps):
    """Canonical run then the grid run on this rank; flags of the comparisons."""
    import torch.distributed as dist

    del collective, dummy
    strict = _strict(_weights())
    grid = h3_tp.make_grid(tp, cp, attention="h3_full", cp_mode=mode)
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    observed = hp.ParallelImageTransformer(strict, grid, sp=sp)
    inputs = _inputs(task)
    ref, obs = hs.StepTrace(keep_tensors=True), hs.StepTrace(keep_tensors=True)
    want, got = canonical(inputs, trace=ref), observed(inputs, trace=obs)
    length = inputs.layout.sequence_length
    flags = {
        "velocity": int(torch.equal(want, got)),
        "no_block_drift": int(hp.block_first_drift(ref, obs, grid, length, sp) is None),
        "rank": dist.get_rank(),
    }
    if steps:
        start = _start(task)
        a = ht.run_loop(canonical, start, sampler=_sampler)
        b = ht.run_loop(observed, start, sampler=_sampler)
        flags["records_equal"] = int(ht.first_record_drift(a.records[0], b.records[0]) is None)
        flags["final_rows_equal"] = int(torch.equal(a.final_rows, b.final_rows))
        flags["calls"] = len(b.calls)
    return {k: torch.tensor(v) for k, v in flags.items()}


GRIDS = [
    pytest.param(2, 1, False, "ring", "edit", marks=gpus(2), id="tp2-edit"),
    pytest.param(1, 2, False, "ulysses", "edit", marks=gpus(2), id="cp2-ulysses-edit"),
    pytest.param(1, 2, False, "ring", "t2i", marks=gpus(2), id="cp2-ring-t2i"),
    pytest.param(1, 3, False, "ring", "edit", marks=gpus(3), id="cp3-ring-edit"),
    pytest.param(2, 2, False, "ring", "edit", marks=gpus(4), id="tp2-cp2-ring-edit"),
    pytest.param(2, 2, True, "ulysses", "t2i", marks=gpus(4), id="tp2-cp2-sp-ulysses-t2i"),
    pytest.param(4, 1, False, "ulysses", "edit", marks=gpus(4), id="tp4-edit"),
    pytest.param(4, 2, False, "ring", "edit", marks=gpus(8), id="tp4-cp2-ring-edit"),
    # ws2_image_arbitrary_geometry: shard boundaries in awkward places, CP sizes that are not
    # powers of two
    pytest.param(1, 4, False, "ring", "text_only_ranks", marks=gpus(4), id="cp4-ring-text-only"),
    pytest.param(1, 3, False, "ring", "split_reference", marks=gpus(3), id="cp3-ring-split-ref"),
    pytest.param(
        2, 3, False, "ring", "split_reference", marks=gpus(6), id="tp2-cp3-ring-split-ref"
    ),
    pytest.param(1, 4, False, "ulysses", "one_row_per_rank", marks=gpus(4), id="cp4-u-one-row"),
    pytest.param(2, 2, False, "ring", "one_row_per_rank", marks=gpus(4), id="tp2-cp2-one-row"),
    pytest.param(1, 5, False, "ring", "five_references", marks=gpus(5), id="cp5-ring-five-refs"),
    pytest.param(1, 7, False, "ring", "five_references", marks=gpus(7), id="cp7-ring-five-refs"),
    pytest.param(2, 2, True, "ring", "text_only_ranks", marks=gpus(4), id="tp2-cp2-sp-text-only"),
]


@pytest.mark.parametrize(("tp", "cp", "sp", "mode", "task"), GRIDS)
def test_a_grid_equals_the_canonical_grid_bitwise(tp, cp, sp, mode, task):
    from rl_engine.validation.distributed.h3_ws2 import run_world

    _h3_attention_or_skip()
    ranks = run_world(
        tp * cp,
        _grid_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        cp=cp,
        sp=sp,
        mode=mode,
        task=task,
        steps=True,
        deterministic_collective=False,
        timeout=1800,
    )
    for r in ranks:
        assert int(r["velocity"]) == 1, f"rank {int(r['rank'])}: velocity differs"
        assert int(r["no_block_drift"]) == 1
        assert int(r["records_equal"]) == 1 and int(r["final_rows_equal"]) == 1
        assert int(r["calls"]) == 6


def _sp_refusal_target(collective, dummy):
    del collective, dummy
    strict = _strict(_weights())
    grid = h3_tp.make_grid(2, 2, attention="h3_full", cp_mode="ulysses")
    observed = hp.ParallelImageTransformer(strict, grid, sp=True)
    try:
        observed(_inputs("edit"))  # 150 rows: 75 per CP rank, not divisible by tp=2
    except ValueError as exc:
        return {"refused": torch.tensor(int("sp_split" in str(exc)))}
    return {"refused": torch.tensor(0)}


@gpus(4)
def test_an_sp_split_the_rows_do_not_allow_is_refused_on_every_rank():
    from rl_engine.validation.distributed.h3_ws2 import run_world

    _h3_attention_or_skip()
    ranks = run_world(
        4, _sp_refusal_target, {"dummy": torch.zeros(1)}, deterministic_collective=False
    )
    assert all(int(r["refused"]) == 1 for r in ranks)


def test_block_first_drift_names_the_block_row_and_owners():
    """A perturbed row of block 1 is reported there, with the ranks that hold it."""
    grid = h3_tp.Grid(2, 2, 0, 0, attention="h3_full")
    length = 12
    ref, obs = hs.StepTrace(keep_tensors=True), hs.StepTrace(keep_tensors=True)
    g = torch.Generator().manual_seed(0)
    for name in ("block.0", "block.1", "pdd_proj_out"):
        t = torch.randn(1, length, 4, generator=g)
        ref.add(name, t)
        obs.add(
            name,
            t.clone() if name != "block.1" else t.clone().index_fill_(1, torch.tensor([7]), 0.5),
        )
    v = torch.randn(1, 5, 96, generator=g)
    ref.add("velocity", v)
    obs.add("velocity", v.clone())
    report = hp.block_first_drift(ref, obs, grid, length, sp=False)
    assert report["node"] == "block.1" and report["first_row"] == 7
    assert report["owner_ranks"] == [2, 3]  # CP rank 1 holds rows 6..11 on both TP ranks
    assert hp.block_first_drift(ref, ref, grid, length, sp=False) is None


def test_the_collective_holds_the_largest_tp_reduction():
    """Pure TP reduces a whole CP shard: a released edit request (17,203 rows) needs 353 MiB."""
    assert hp.reduction_bytes(1, 17203) == 17203 * 5376 * 4
    assert hp.reduction_bytes(2, 17203) == 8602 * 5376 * 4  # the first CP rank holds the extra row
    assert hp.collective_bytes(1, [4383, 17203]) == 353 << 20
    assert hp.collective_bytes(2, [4383, 17203]) == hp.DEFAULT_COLLECTIVE_BYTES
    assert hp.collective_bytes(4, []) == hp.DEFAULT_COLLECTIVE_BYTES


def _small_collective_target(collective, dummy):
    del collective, dummy
    strict = _strict(_weights())
    grid = h3_tp.make_grid(2, 1, attention="h3_full", cp_mode="ring", max_size_bytes=1 << 20)
    observed = hp.ParallelImageTransformer(strict, grid)
    try:
        observed(_inputs("edit"))  # 150 rows x 5376 x FP32 = 3.1 MiB per reduction
    except hp.TopologyError as exc:
        return {"refused": torch.tensor(int("collective_capacity" in str(exc)))}
    return {"refused": torch.tensor(0)}


@gpus(2)
def test_a_request_larger_than_the_collective_is_refused_before_block_0():
    from rl_engine.validation.distributed.h3_ws2 import run_world

    _h3_attention_or_skip()
    ranks = run_world(
        2, _small_collective_target, {"dummy": torch.zeros(1)}, deterministic_collective=False
    )
    assert all(int(r["refused"]) == 1 for r in ranks)


def _hierarchical_small_target(collective, dummy):
    del collective, dummy
    from rl_engine.distributed.algorithms.hierarchical import HierarchicalCollective

    strict = _strict(_weights())
    grid = h3_tp.make_grid(
        4, 1, local_size=2, attention="h3_full", cp_mode="ring", max_size_bytes=1 << 20
    )
    hierarchical = isinstance(grid.tp_collective, HierarchicalCollective)
    observed = hp.ParallelImageTransformer(strict, grid)
    try:
        observed(_inputs("edit"))
    except hp.TopologyError as exc:
        refused = "collective_capacity" in str(exc)
    else:
        refused = False
    return {"refused": torch.tensor(int(refused and hierarchical))}


@gpus(4)
def test_the_cross_node_collective_bounds_the_request_too():
    """TP4 over two simulated nodes of 2 (``HierarchicalCollective``): its in-node buffer counts."""
    from rl_engine.validation.distributed.h3_ws2 import run_world

    _h3_attention_or_skip()
    ranks = run_world(
        4, _hierarchical_small_target, {"dummy": torch.zeros(1)}, deterministic_collective=False
    )
    assert all(int(r["refused"]) == 1 for r in ranks)
