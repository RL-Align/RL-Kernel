# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``h3_image_lora_gradient_gate``: LoRA and selected full-parameter gradients through
the image PDD heads, on one GPU and on H3 TP / CP grids (``h3-image-grad-v1``).

The CUDA tests run a two-block transformer with seeded weights of the released shapes
(``test_h3_image_parallel``'s fixtures): every gradient of a grid equals the same step on
``Grid(1, 1)`` bit for bit, and the single-GPU step is repeatable, unchanged by checkpointing,
finite and nonzero where it must be, leaves the base frozen and gives the rollout's velocity.
The same holds within ``lora_gemm="fast"`` (``h3-parallel-lora-fast-v1``), whose bytes are its
own: a grid is compared with ``Grid(1, 1)`` of the same ``lora_gemm``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_lora, h3_tp
from tests.models.minimax_h3_image import test_h3_image_parallel as base

HEADS = tuple(f"pdd_proj_out.{i}.{p}" for i in range(ph.NUM_HEADS) for p in ("weight", "bias"))
SPEC = gate.TrainSpec(
    trainable=(
        "image_rows",
        "prompt_embeds",
        "proj_in.weight",
        "proj_in.bias",
        "context_embedder.weight",
        *HEADS,
    ),
    train_blocks=frozenset({0, base.BLOCKS - 1}),
)
LORA_ONLY = gate.TrainSpec()
NAMES = ["proj_in.weight", "time_embedder.linear_1.weight", "norm_out.linear.weight"]
# ``fast`` against ``ieee`` on the two-block fixture (measured: see the B200 run of this file)
FAST_VELOCITY_REL_L2 = 1e-2
FAST_GRADIENT_REL_L2 = 5e-2


# --- CPU ---------------------------------------------------------------------------------------


def test_the_spec_rules():
    names = ["proj_in.weight", "context_embedder.weight", "pdd_proj_out.0.weight"]
    ok = gate.TrainSpec(trainable=("proj_in.weight", "image_rows"), train_blocks=frozenset({1}))
    assert gate.check_spec(ok, names, 2) == []
    bad = gate.TrainSpec(
        trainable=(
            "time_embedder.linear_1.weight",
            "norm_out.linear.weight",
            "transformer_blocks.0.norm1.weight",
            "transformer_blocks.0.adaln_proj.linear.weight",
            "missing.weight",
        ),
        train_blocks=frozenset({2}),
        lora_rank=0,
    )
    codes = [r.code for r in gate.check_spec(bad, names, 2)]
    assert codes == [
        "temb_path",
        "temb_path",
        "block_parameter",
        "block_parameter",
        "unknown_parameter",
        "block_index",
        "lora_rank",
    ]
    assert set(codes) <= set(gate.REFUSAL_CODES)
    empty = gate.TrainSpec(lora=False)
    assert [r.code for r in gate.check_spec(empty, names, 2)] == ["nothing_trains"]


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_the_lora_cut_is_the_parallel_lora_shard(tp):
    """A gradient is cut like the tensor it belongs to (``parallel_lora.shard_lora``)."""
    lora = h3_lora.make_block_lora(3, rank=8, b_zero=False)
    full = {}  # as the single-GPU run holds them: tp=1 shards (ff.net.0.proj's B in two halves)
    for target in pl.TARGETS:
        for part, tensor in pl.shard_lora(
            target, lora[target]["A"], lora[target]["B"], 1, 0
        ).items():
            full[f"block.3.lora.{target}.{part}"] = tensor
    for rank in range(tp):
        for target in pl.TARGETS:
            want = pl.shard_lora(target, lora[target]["A"], lora[target]["B"], tp, rank)
            for part, tensor in want.items():
                got = gate.cut(
                    f"block.3.lora.{target}.{part}", full[f"block.3.lora.{target}.{part}"], tp, rank
                )
                assert torch.equal(got, tensor), (target, part, tp, rank)


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_the_base_cut_is_the_weight_shard(tp):
    w = torch.randn(16 * 8, 7168)
    for rank in range(tp):
        assert torch.equal(
            gate.cut("block.0.attn.to_q.weight", w, tp, rank), par.shard_rows(w, tp, rank)
        )
        assert torch.equal(gate.cut("block.0.ff.hidden", w, tp, rank), par.shard_rows(w, tp, rank))
        assert torch.equal(
            gate.cut("block.0.ff.net.2.weight", w, tp, rank), par.shard_cols(w, tp, rank)
        )
        assert torch.equal(
            gate.cut("block.0.attn.to_out.0.weight", w, tp, rank), par.shard_cols(w, tp, rank)
        )
    assert gate.cut("proj_in.weight", w, tp, 1) is w  # replicated


def test_rank_digests_find_their_cut():
    lora = h3_lora.make_block_lora(0, rank=8)
    a, b = lora["attn.to_out.0"]["A"], lora["attn.to_q"]["B"]
    grads = {"block.0.lora.attn.to_out.0.A": a, "block.0.lora.attn.to_q.B": b, "image_rows": b}
    table = gate.cut_digests(grads)
    for tp in (1, 2, 4, 8):
        for r in range(tp):
            mine = {n: gate.cut(n, g, tp, r) for n, g in grads.items()}
            for key, value in gate.rank_digests(mine, tp, r).items():
                assert table[key] == value, key


def test_the_upstream_is_zero_on_the_reference_rows():
    inputs = base._inputs("edit")
    up = gate.generated_upstream(inputs, 3)
    r = inputs.layout.num_reference_rows
    assert r > 0 and not up[:, :r].any() and up[:, r:].all()
    assert torch.equal(up, gate.generated_upstream(inputs, 3))


def test_only_the_steps_head_is_expected():
    assert gate.expected_names(SPEC, 4) == {
        "image_rows",
        "prompt_embeds",
        "proj_in.weight",
        "proj_in.bias",
        "context_embedder.weight",
        "pdd_proj_out.4.weight",
        "pdd_proj_out.4.bias",
    }


def test_the_canonical_grid_takes_the_lora_gemm():
    assert hp.canonical_grid().lora_gemm == "ieee"
    grid = hp.canonical_grid("fa4", "fast")
    assert (grid.tp, grid.cp, grid.attention, grid.lora_gemm) == (1, 1, "fa4", "fast")
    with pytest.raises(ValueError, match="unknown LoRA gemm"):
        hp.canonical_grid(lora_gemm="tf32")


# --- one GPU -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def strict():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    base._h3_attention_or_skip()
    weights = base._weights()
    yield base._strict(weights)
    weights.clear()
    torch.cuda.empty_cache()


def _step(strict, spec, task="edit", step=2, *, checkpoint=None, lora=None, lora_gemm="ieee"):
    if checkpoint is not None:
        spec = gate.TrainSpec(**{**spec.__dict__, "checkpoint_blocks": checkpoint})
    inputs = base._inputs(task, step=step)
    lora = gate.make_lora(spec, base.BLOCKS) if lora is None else lora
    up = gate.generated_upstream(inputs, 7)
    grid = hp.canonical_grid(lora_gemm=lora_gemm)
    return gate.train_step(strict, grid, inputs, spec, up, lora=lora)


def _same(a, b):
    return (
        torch.equal(a["velocity"], b["velocity"])
        and a["grads"].keys() == b["grads"].keys()
        and all(torch.equal(a["grads"][n], b["grads"][n]) for n in a["grads"])
    )


def test_a_step_is_repeatable_and_checkpointing_changes_nothing(strict):
    a = _step(strict, SPEC, checkpoint=True)
    assert _same(a, _step(strict, SPEC, checkpoint=True))
    assert _same(a, _step(strict, SPEC, checkpoint=False))  # I-C9


def test_every_requested_gradient_is_finite_and_nonzero(strict):
    for step in (0, 5):
        run = _step(strict, SPEC, step=step)
        grads = run["grads"]
        names = {n for n in grads if not n.startswith("block.")}
        assert names == gate.expected_names(SPEC, step)  # only head ``step`` gets a gradient
        blocks = {n.split(".")[1] for n in grads if n.startswith("block.")}
        assert blocks == {str(b) for b in range(base.BLOCKS)}
        for b in SPEC.train_blocks:
            assert all(f"block.{b}.{s}" in grads for s in gate.BLOCK_SHARDS)
        lora = [n for n in grads if ".lora." in n]
        assert len(lora) == base.BLOCKS * sum(len(h3_lora.leaf_names(t)) for t in pl.TARGETS)
        checks = gate.finite_and_nonzero(grads)
        assert all(c["finite"] and c["nonzero"] for c in checks.values()), [
            n for n, c in checks.items() if not (c["finite"] and c["nonzero"])
        ]
        assert run["head"]["head"] == step


def test_the_recipe_init_trains_b_only(strict):
    """B = 0 (the recipe's init): dA is exactly zero, dB is not."""
    spec = gate.TrainSpec(lora_b_zero=True)
    grads = _step(strict, spec)["grads"]
    for name, g in grads.items():
        assert torch.isfinite(g).all()
        if name.endswith(".A"):
            assert not g.any(), name
        else:
            assert g.any(), name


def test_a_fresh_recipe_adapter_leaves_the_rollout_unchanged(strict):
    """B = 0 adds exact zeros in FP32 before the one rounding: the base rollout's bytes."""
    inputs = base._inputs("edit", step=1)
    spec = gate.TrainSpec(lora_b_zero=True)
    run = gate.train_step(
        strict,
        hp.canonical_grid(),
        inputs,
        spec,
        gate.generated_upstream(inputs, 2),
        lora=gate.make_lora(spec, base.BLOCKS),
    )
    with torch.no_grad():
        rollout = hp.ParallelImageTransformer(strict, hp.canonical_grid())(inputs)
    assert torch.equal(rollout, run["velocity"])


def test_the_base_stays_frozen(strict):
    before = {n: gate.digest(t) for n, t in strict.weights.items()}
    run = _step(strict, LORA_ONLY)
    assert run["base_frozen"]
    assert all(".lora." in n for n in run["grads"])  # no base shard, no boundary, no head
    assert {n: gate.digest(t) for n, t in strict.weights.items()} == before


def test_training_and_rollout_share_the_velocity_and_the_artifacts(strict):
    """The training forward has the rollout's bytes and artifacts (head, timesteps, layout)."""
    for task in ("t2i", "edit"):
        inputs = base._inputs(task, step=3)
        up = gate.generated_upstream(inputs, 1)
        canonical = hp.canonical_grid()
        # full parameters, no LoRA: against the plain rollout forward (rows held, head on them)
        full = gate.TrainSpec(trainable=SPEC.trainable, train_blocks=SPEC.train_blocks, lora=False)
        run = gate.train_step(strict, canonical, inputs, full, up)
        trace = base.hs.StepTrace()
        with torch.no_grad():
            rollout = hp.ParallelImageTransformer(strict, canonical)(inputs, trace=trace)
        assert torch.equal(rollout, run["velocity"])
        assert gate.structure(inputs, run["head"]) == gate.structure(inputs, trace.head)
        # with the LoRA: against the rollout of the same LoRA (no_grad)
        lora = gate.make_lora(SPEC, base.BLOCKS)
        run = gate.train_step(strict, canonical, inputs, SPEC, up, lora=lora)
        training = hp.GridTraining(lora=gate.shard_lora(lora, SPEC, 1, 0))
        with torch.no_grad():
            served = hp.ParallelImageTransformer(strict, canonical)(inputs, training=training)
        assert torch.equal(served, run["velocity"])
        assert not torch.equal(served, rollout)  # the LoRA (B random) moves the velocity


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def test_the_fast_lora_gemm_has_its_own_repeatable_bytes(strict):
    """``lora_gemm="fast"``: repeatable, unchanged by checkpointing, close to ``ieee``, not it."""
    fast = _step(strict, SPEC, checkpoint=True, lora_gemm="fast")
    assert _same(fast, _step(strict, SPEC, checkpoint=True, lora_gemm="fast"))
    assert _same(fast, _step(strict, SPEC, checkpoint=False, lora_gemm="fast"))
    checks = gate.finite_and_nonzero(fast["grads"])
    assert all(c["finite"] and c["nonzero"] for c in checks.values())
    assert fast["base_frozen"]
    ieee = _step(strict, SPEC, checkpoint=True)
    assert fast["grads"].keys() == ieee["grads"].keys()
    lora = [n for n in fast["grads"] if ".lora." in n]
    assert any(not torch.equal(fast["grads"][n], ieee["grads"][n]) for n in lora)
    # the products are exact either way; the adds inside a tile are ordered differently, and a
    # BF16 rounding of the block output can fall the other way
    assert _rel_l2(fast["velocity"], ieee["velocity"]) < FAST_VELOCITY_REL_L2
    worst = max(_rel_l2(fast["grads"][n], ieee["grads"][n]) for n in lora)
    assert worst < FAST_GRADIENT_REL_L2, worst


def test_fast_training_and_rollout_share_the_velocity(strict):
    """Within ``fast``: the training velocity is the ``no_grad`` rollout of the same LoRA, and
    the recipe's fresh adapter (B = 0) still gives the base rollout's bytes."""
    inputs = base._inputs("edit", step=3)
    up = gate.generated_upstream(inputs, 1)
    fast = hp.canonical_grid(lora_gemm="fast")
    lora = gate.make_lora(SPEC, base.BLOCKS)
    run = gate.train_step(strict, fast, inputs, SPEC, up, lora=lora)
    training = hp.GridTraining(lora=gate.shard_lora(lora, SPEC, 1, 0))
    with torch.no_grad():
        served = hp.ParallelImageTransformer(strict, fast)(inputs, training=training)
        rollout = hp.ParallelImageTransformer(strict, hp.canonical_grid())(inputs)
        plain = hp.ParallelImageTransformer(strict, fast)(inputs)
    assert torch.equal(served, run["velocity"])
    assert torch.equal(plain, rollout)  # no LoRA: lora_gemm changes nothing
    spec = gate.TrainSpec(lora_b_zero=True)
    fresh = gate.train_step(strict, fast, inputs, spec, up, lora=gate.make_lora(spec, base.BLOCKS))
    assert torch.equal(fresh["velocity"], rollout)


def test_a_refused_spec_runs_nothing(strict):
    spec = gate.TrainSpec(trainable=("time_embedder.linear_1.weight",))
    with pytest.raises(gate.GradientSpecError, match="temb_path"):
        _step(strict, spec)


# --- grids on NCCL ranks -----------------------------------------------------------------------


def _gate_target(collective, dummy, *, tp, cp, sp, mode, task, step, lora_gemm="ieee"):
    import torch.distributed as dist

    del collective, dummy
    strict = base._strict(base._weights())
    inputs = base._inputs(task, step=step)
    up = gate.generated_upstream(inputs, 11)
    lora = gate.make_lora(SPEC, base.BLOCKS)
    canonical = hp.canonical_grid(lora_gemm=lora_gemm)
    ref = gate.train_step(strict, canonical, inputs, SPEC, up, lora=lora)
    table = gate.cut_digests(ref["grads"], tps=(tp,))
    grid = h3_tp.make_grid(tp, cp, attention="h3_full", cp_mode=mode, lora_gemm=lora_gemm)
    got = gate.train_step(strict, grid, inputs, SPEC, up, sp=sp, lora=lora)
    mine = gate.rank_digests(got["grads"], tp, grid.tp_rank)
    differ = [k for k, v in mine.items() if table.get(k) != v]
    expected = {
        k
        for k in table
        if (k.split(".", 2)[2].startswith("block.") and k.startswith(f"tp{tp}.{grid.tp_rank}."))
        or (not k.split(".", 2)[2].startswith("block.") and k.startswith(f"tp{tp}.0."))
    }
    return {
        "rank": torch.tensor(dist.get_rank()),
        "velocity": torch.tensor(int(torch.equal(ref["velocity"], got["velocity"]))),
        "differ": torch.tensor(len(differ)),
        "same_keys": torch.tensor(int(set(mine) == expected)),
        "count": torch.tensor(len(mine)),
        "frozen": torch.tensor(int(got["base_frozen"])),
    }


GRIDS = [
    pytest.param(2, 1, False, "ring", "edit", 2, marks=base.gpus(2), id="tp2-edit"),
    pytest.param(1, 2, False, "ring", "edit", 0, marks=base.gpus(2), id="cp2-ring-edit"),
    pytest.param(1, 2, False, "ulysses", "t2i", 5, marks=base.gpus(2), id="cp2-ulysses-t2i"),
    pytest.param(1, 3, False, "ring", "split_reference", 1, marks=base.gpus(3), id="cp3-split-ref"),
    pytest.param(2, 2, False, "ring", "edit", 4, marks=base.gpus(4), id="tp2-cp2-ring-edit"),
    pytest.param(2, 2, True, "ulysses", "t2i", 3, marks=base.gpus(4), id="tp2-cp2-sp-t2i"),
    pytest.param(4, 1, False, "ulysses", "edit", 5, marks=base.gpus(4), id="tp4-edit"),
    pytest.param(4, 2, False, "ring", "edit", 2, marks=base.gpus(8), id="tp4-cp2-ring-edit"),
]


FAST_GRIDS = [
    pytest.param(2, 1, False, "ring", "edit", 2, marks=base.gpus(2), id="tp2-edit"),
    pytest.param(1, 2, False, "ulysses", "t2i", 5, marks=base.gpus(2), id="cp2-ulysses-t2i"),
    pytest.param(2, 2, True, "ulysses", "t2i", 3, marks=base.gpus(4), id="tp2-cp2-sp-t2i"),
    pytest.param(4, 1, False, "ulysses", "edit", 5, marks=base.gpus(4), id="tp4-edit"),
]


def _check_grid(tp, cp, sp, mode, task, step, lora_gemm):
    from rl_engine.validation.distributed.h3_ws2 import run_world

    base._h3_attention_or_skip()
    ranks = run_world(
        tp * cp,
        _gate_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        cp=cp,
        sp=sp,
        mode=mode,
        task=task,
        step=step,
        lora_gemm=lora_gemm,
        deterministic_collective=False,
        timeout=1800,
    )
    for r in ranks:
        who = f"rank {int(r['rank'])}"
        assert int(r["velocity"]) == 1, f"{who}: velocity differs"
        assert int(r["same_keys"]) == 1, f"{who}: gradient set differs"
        assert int(r["differ"]) == 0, f"{who}: {int(r['differ'])} of {int(r['count'])} differ"
        assert int(r["frozen"]) == 1


@pytest.mark.parametrize(("tp", "cp", "sp", "mode", "task", "step"), GRIDS)
def test_every_gradient_on_a_grid_equals_one_gpu_bitwise(tp, cp, sp, mode, task, step):
    _check_grid(tp, cp, sp, mode, task, step, "ieee")


@pytest.mark.parametrize(("tp", "cp", "sp", "mode", "task", "step"), FAST_GRIDS)
def test_every_fast_gradient_on_a_grid_equals_one_gpu_fast_bitwise(tp, cp, sp, mode, task, step):
    _check_grid(tp, cp, sp, mode, task, step, "fast")
