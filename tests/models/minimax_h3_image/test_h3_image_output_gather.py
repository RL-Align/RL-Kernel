# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``image_transformer_output_gather``: head on held rows, sequence-wide gather, split.

The CPU cases check the selection and the single-rank gather against ``index_select``; a 3-rank
gloo world on the CPU gathers ragged shards of T2I and edit layouts; the CUDA cases run the PDD
head on slices of the packed rows (the CP layout) and on NCCL ranks, bitwise against the
single-GPU head and ``index_select``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.models.minimax_h3_image import fingerprint as fp
from rl_engine.models.minimax_h3_image import output_gather as og
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def gpus(n):
    return pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"needs {n} GPUs")


def _tags(num_text):
    return torch.full((num_text,), pl.TEXT_TAG, dtype=torch.long)


# Small T2I and edit layouts: 7 text rows, references of different geometry, a target.
LAYOUTS = {
    "t2i": (7, [], (4, 6)),
    "edit": (7, [(4, 4), (2, 6)], (4, 6)),
}


def _layout(name):
    num_text, refs, target = LAYOUTS[name]
    return pl.build_layout(_tags(num_text), refs, target)


def _selection(layout):
    return og.ImageSelection.packed(
        layout.num_text_tokens, layout.sequence_length, layout.num_reference_rows
    )


def _head_out(batch, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, length, og.HEAD_WIDTH, generator=g)


# --- selection --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_packed_selection_is_the_layouts_image_rows(name):
    """In the strict packed order ``[text, refs, target]`` the image rows are the layout's own."""
    layout = _layout(name)
    selection = _selection(layout)
    assert torch.equal(selection.indices, layout.image_indices)
    assert selection.num_reference_rows == layout.num_reference_rows
    art = selection.artifact()
    assert art["sequence_length"] == layout.sequence_length
    assert art["num_image_rows"] == layout.image_indices.numel()


@pytest.mark.parametrize(
    "indices, length, refs, match",
    [
        (torch.tensor([[1, 2]]), 4, 0, "1-D int64"),
        (torch.tensor([1, 2], dtype=torch.int32), 4, 0, "1-D int64"),
        (torch.tensor([1, 4]), 4, 0, r"lie in \[0, 4\)"),
        (torch.tensor([-1, 2]), 4, 0, r"lie in \[0, 4\)"),
        (torch.tensor([1, 1]), 4, 0, "unique"),
        (torch.tensor([1, 2]), 4, 3, "3 reference rows for 2"),
        (torch.empty(0, dtype=torch.long), 4, 0, "at least one image row"),
    ],
)
def test_bad_selections_are_refused(indices, length, refs, match):
    with pytest.raises(og.OutputGatherError, match=match):
        og.ImageSelection(indices, length, refs)


# --- one rank ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_one_rank_gather_is_index_select_and_split_keeps_the_prefix(name):
    layout = _layout(name)
    selection = _selection(layout)
    out = _head_out(2, layout.sequence_length)
    velocity = og.gather(out, selection, og.RowOwnership.single(layout.sequence_length))
    assert torch.equal(velocity, out.index_select(1, layout.image_indices))
    reference, generated = og.split(velocity, selection)
    r = layout.num_reference_rows
    assert torch.equal(reference, velocity[:, :r])
    assert torch.equal(generated, velocity[:, r:])
    assert reference.shape[1] + generated.shape[1] == selection.num_rows


def test_a_local_selection_is_refused_before_any_collective(monkeypatch):
    """I22: indices of a rank's local slice are not sequence-wide image rows."""
    layout = _layout("edit")
    shard = par.SeqShard(layout.sequence_length, 2, 1)

    def no_collective(*args, **kwargs):
        raise AssertionError("no collective may run")

    monkeypatch.setattr(par.dist, "all_gather", no_collective)
    local_len = shard.hi - shard.lo
    local = og.ImageSelection(torch.arange(local_len // 2, local_len), local_len, 0)
    with pytest.raises(og.OutputGatherError, match="sequence-wide, not local"):
        og.gather(_head_out(1, local_len), local, og.RowOwnership(shard))


def test_the_held_rows_and_the_head_output_are_checked():
    layout = _layout("t2i")
    selection = _selection(layout)
    n = layout.sequence_length
    held = og.RowOwnership.single(n)
    with pytest.raises(og.OutputGatherError, match=f"holds {n} rows, the head output has {n - 1}"):
        og.gather(_head_out(1, n - 1), selection, held)
    with pytest.raises(og.OutputGatherError, match="FP32"):
        og.gather(_head_out(1, n).bfloat16(), selection, held)
    with pytest.raises(og.OutputGatherError, match="head output"):
        og.gather(torch.zeros(1, n, 95), selection, held)
    with pytest.raises(og.OutputGatherError, match="gathered rows"):
        og.split(torch.zeros(1, 5, 96), selection)


def test_the_gather_backward_gives_the_selected_rows_their_gradient():
    layout = _layout("edit")
    selection = _selection(layout)
    out = _head_out(1, layout.sequence_length).requires_grad_(True)
    velocity = og.gather(out, selection, og.RowOwnership.single(layout.sequence_length))
    weight = torch.randn(velocity.shape, generator=torch.Generator().manual_seed(4))
    (velocity * weight).sum().backward()
    expected = torch.zeros_like(out)
    expected[:, layout.image_indices] = weight
    assert torch.equal(out.grad, expected)


# --- ranks on the CPU (gloo) ------------------------------------------------------------------


def _gloo_rank(rank, world, init, out_dir, name):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    try:
        layout = _layout(name)
        length = layout.sequence_length
        shard = par.SeqShard(length, world, rank)
        full = _head_out(2, length, seed=7)
        local = full[:, shard.lo : shard.hi].clone().requires_grad_(True)
        velocity = og.gather(local, _selection(layout), og.RowOwnership(shard))
        weight = torch.randn(velocity.shape, generator=torch.Generator().manual_seed(9))
        (velocity * weight).sum().backward()
        torch.save(
            {"velocity": velocity.detach(), "grad": local.grad, "lo": shard.lo, "hi": shard.hi},
            Path(out_dir) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_three_gloo_ranks_gather_ragged_shards_bitwise(name):
    import torch.multiprocessing as mp

    world = 3
    layout = _layout(name)
    assert layout.sequence_length % world  # ragged shards
    with tempfile.TemporaryDirectory() as tmp:
        init = (Path(tmp) / "init").as_uri()
        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(target=_gloo_rank, args=(r, world, init, tmp, name)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
            assert p.exitcode == 0
        ranks = [torch.load(Path(tmp) / f"rank{r}.pt") for r in range(world)]
    full = _head_out(2, layout.sequence_length, seed=7)
    expected = full.index_select(1, layout.image_indices)
    weight = torch.randn(expected.shape, generator=torch.Generator().manual_seed(9))
    grad = torch.zeros_like(full)
    grad[:, layout.image_indices] = weight
    for r in ranks:
        assert torch.equal(r["velocity"], expected)
        assert torch.equal(r["grad"], grad[:, r["lo"] : r["hi"]])


# --- the head on held rows (CUDA) -------------------------------------------------------------


def _heads(seed=0):
    g = torch.Generator().manual_seed(seed)
    tensors = {
        fp.PDD_WEIGHT: torch.randn(ph.WEIGHT_SHAPE, generator=g) * 0.02,
        fp.PDD_BIAS: torch.randn(ph.BIAS_SHAPE, generator=g) * 0.02,
    }
    return ph.from_fused(tensors, sealed=False)


def _hidden(batch, length, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, length, ph.WEIGHT_SHAPE[-1], generator=g)


@CUDA
@pytest.mark.parametrize("cp", [2, 3, 5])
@pytest.mark.parametrize("step", [0, 5])
def test_the_head_on_held_rows_is_the_full_heads_rows(cp, step):
    """Each CP slice of the rows gives the full call's rows bit for bit, under any shard sizes."""
    device = torch.device("cuda")
    bank = _heads().to(device)
    projection = ph.head_projection(device)
    length = 263
    hidden = _hidden(2, length).to(device)
    full_rows = og.RowOwnership.single(length)
    full = og.run_head(bank.bind(step, projection), hidden, full_rows)
    pieces = []
    for rank in range(cp):
        held = og.RowOwnership(par.SeqShard(length, cp, rank))
        pieces.append(og.run_head(bank.bind(step, projection), hidden[:, held.lo : held.hi], held))
    assert torch.equal(torch.cat(pieces, dim=1), full)


@CUDA
def test_run_head_refuses_rows_it_does_not_hold():
    device = torch.device("cuda")
    bound = _heads().to(device).bind(0, ph.head_projection(device))
    held = og.RowOwnership(par.SeqShard(10, 2, 1))
    with pytest.raises(og.OutputGatherError, match=r"\[B, 5, C\]"):
        og.run_head(bound, _hidden(1, 6).to(device), held)


# --- NCCL ranks -------------------------------------------------------------------------------


def _nccl_target(collective, hidden, *, name, step):
    """Each rank: head on its rows, then the gather; returns the velocity on every rank."""
    import torch.distributed as dist

    del collective
    cp, rank = dist.get_world_size(), dist.get_rank()
    layout = _layout(name)
    shard = par.SeqShard(layout.sequence_length, cp, rank)
    held = og.RowOwnership(shard)
    device = hidden.device
    bound = _heads().to(device).bind(step, ph.head_projection(device))
    ph.check_ranks(bound.selection)
    local = og.run_head(bound, hidden[:, shard.lo : shard.hi].contiguous(), held)
    return {"velocity": og.gather(local, _selection(layout), held)}


@gpus(2)
@pytest.mark.parametrize("cp", [2, 3, 4])
@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_nccl_ranks_equal_the_single_gpu_velocity(cp, name):
    from rl_engine.validation.distributed.h3_ws2 import run_world

    if torch.cuda.device_count() < cp:
        pytest.skip(f"needs {cp} GPUs")
    layout = _layout(name)
    hidden = _hidden(1, layout.sequence_length)
    device = torch.device("cuda")
    bound = _heads().to(device).bind(3, ph.head_projection(device))
    held = og.RowOwnership.single(layout.sequence_length)
    expected = og.gather(og.run_head(bound, hidden.to(device), held), _selection(layout), held)
    ranks = run_world(
        cp,
        _nccl_target,
        {"hidden": hidden},
        deterministic_collective=False,
        name=name,
        step=3,
    )
    for r in ranks:
        assert torch.equal(r["velocity"], expected.cpu())
