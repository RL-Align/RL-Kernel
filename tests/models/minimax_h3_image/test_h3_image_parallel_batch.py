# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``ParallelImageTransformer.forward_batch``: several requests of one layout and one step through
the blocks in one pass (``h3_tp.run_tp_block_rows(batch=B)``).

Every request's velocity must equal its own ``forward`` call bit for bit: on ``Grid(1, 1)`` with
``h3_full`` and with FA4 attention, with and without a LoRA (``ieee`` and ``fast``), and on TP2 /
TP4 grids against the canonical grid. With gradients, the velocities still match; the LoRA
gradients sum every request's rows in one reduction, so they are compared with the per-request
sum by a relative bound, and a batched step is repeatable bit for bit. The fixtures are
``test_h3_image_parallel``'s (two seeded blocks of the released shapes).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_tp
from tests.models.minimax_h3_image import test_h3_image_parallel as base

CUDA = base.CUDA
LORA_INIT = gate.TrainSpec()  # LoRA on every block, B nonzero (lora_b_std) so it changes the bytes
# per-request sum vs one reduction over the batch's rows (FP32 accumulation, BF16 operands)
GRAD_REL_L2 = 1e-2


def _requests(task, count, step=2):
    return [base._inputs(task, step=step, seed=10 + i) for i in range(count)]


def _shared_layout(requests):
    """The same layout object for every request, as a binding's layout cache hands them over."""
    layout = requests[0].layout
    return [
        hs.StepInputs(
            r.image_rows, r.prompt_embeds, layout, r.unique_timesteps, r.timestep_indices, r.step
        )
        for r in requests
    ]


def _fa4_or_skip():
    from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttentionUnavailable
    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention as fa4

    try:
        fa4.core()
    except StrictFlashAttentionUnavailable as exc:
        pytest.skip(str(exc))


def _training(lora_spec, tp=1, tp_rank=0, sink=None):
    if lora_spec is None:
        return None
    lora = gate.make_lora(lora_spec, base.BLOCKS)
    return hp.GridTraining(lora=gate.shard_lora(lora, lora_spec, tp, tp_rank), grad_sink=sink)


@pytest.fixture(scope="module")
def strict():
    base._h3_attention_or_skip()
    weights = base._weights()
    yield base._strict(weights)
    weights.clear()
    torch.cuda.empty_cache()


# --- one GPU -----------------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("task", ["t2i", "edit"])
@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize(
    ("attention", "lora_gemm", "lora"),
    [
        ("h3_full", "ieee", None),
        ("h3_full", "ieee", "lora"),
        ("h3_full", "fast", "lora"),
        ("fa4", "ieee", "lora"),
    ],
)
def test_a_batch_gives_each_request_its_own_bytes(strict, task, count, attention, lora_gemm, lora):
    if attention == "fa4":
        _fa4_or_skip()
    grid = hp.canonical_grid(attention=attention, lora_gemm=lora_gemm)
    model = hp.ParallelImageTransformer(strict, grid)
    requests = _shared_layout(_requests(task, count))
    training = _training(LORA_INIT if lora else None)
    with torch.no_grad():
        want = [model(r, training=training) for r in requests]
        got = model.forward_batch(requests, training=training)
    assert len(got) == count
    for i, (a, b) in enumerate(zip(want, got, strict=True)):
        assert torch.equal(a, b), f"request {i} differs"


@CUDA
def test_equal_layouts_that_are_not_one_object_are_accepted(strict):
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    requests = _requests("edit", 2)  # each builds its own layout
    assert requests[0].layout is not requests[1].layout
    with torch.no_grad():
        got = model.forward_batch(requests)
        assert torch.equal(got[1], model(requests[1]))


@CUDA
def test_one_request_is_the_forward(strict):
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    (request,) = _requests("t2i", 1)
    with torch.no_grad():
        assert torch.equal(model.forward_batch([request])[0], model(request))


@CUDA
def test_requests_of_other_layouts_steps_or_grids_are_refused(strict):
    model = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    t2i, edit = _requests("t2i", 1)[0], _requests("edit", 1)[0]
    with pytest.raises(ValueError, match="one layout"):
        model.forward_batch([t2i, edit])
    other_step = base._inputs("t2i", step=3, seed=5)
    with pytest.raises(ValueError, match="one step"):
        model.forward_batch([t2i, other_step])
    with pytest.raises(ValueError, match="at least one"):
        model.forward_batch([])
    # a CP grid cannot be built without a process group; the refusal comes before any use of it
    model.grid = h3_tp.Grid(1, 2, 0, 0, None, None, "h3_full", "ulysses")
    with pytest.raises(hp.TopologyError, match="TP grids only"):
        model.forward_batch([t2i, t2i])


def _lora_step(strict, requests, batched):
    """Velocities and LoRA gradients (FP32, summed over requests) of one backward."""
    grads: dict[str, torch.Tensor] = {}

    def sink(block, name, grad):
        key = f"block.{block}.{name}"
        grads[key] = grads[key] + grad.float() if key in grads else grad.detach().float().clone()

    model = hp.ParallelImageTransformer(strict, hp.canonical_grid())
    training = _training(LORA_INIT, sink=sink)
    training.checkpoint_blocks = True
    ups = [gate.generated_upstream(r, 7 + i) for i, r in enumerate(requests)]
    if batched:
        velocities = model.forward_batch(requests, training=training)
        sum(
            (v * u.to(v)).sum() for v, u in zip(velocities, ups, strict=True)
        ).backward()  # one backward, as a trainer sums the per-request losses
    else:
        velocities = []
        for r, u in zip(requests, ups, strict=True):
            v = model(r, training=training)
            (v * u.to(v)).sum().backward()
            velocities.append(v)
    return [v.detach() for v in velocities], grads


@CUDA
def test_a_batched_training_step_matches_the_requests(strict):
    requests = _shared_layout(_requests("edit", 3))
    want_v, want_g = _lora_step(strict, requests, batched=False)
    got_v, got_g = _lora_step(strict, requests, batched=True)
    for a, b in zip(want_v, got_v, strict=True):
        assert torch.equal(a, b)
    assert got_g.keys() == want_g.keys() and got_g
    for name in want_g:
        a, b = want_g[name], got_g[name]
        assert torch.isfinite(b).all(), name
        rel = float((a - b).norm() / a.norm().clamp_min(1e-30))
        assert rel < GRAD_REL_L2, f"{name}: rel L2 {rel:.3g}"
    again_v, again_g = _lora_step(strict, requests, batched=True)
    assert all(torch.equal(a, b) for a, b in zip(got_v, again_v, strict=True))
    assert all(torch.equal(got_g[n], again_g[n]) for n in got_g)


# --- TP grids ----------------------------------------------------------------------------------


def _batch_target(collective, dummy, *, tp, attention, task, count):
    import torch.distributed as dist

    del collective, dummy
    strict = base._strict(base._weights())
    lora = gate.make_lora(LORA_INIT, base.BLOCKS)
    canonical = hp.ParallelImageTransformer(strict, hp.canonical_grid(attention=attention))
    grid = h3_tp.make_grid(tp, 1, attention=attention, cp_mode="ulysses")
    observed = hp.ParallelImageTransformer(strict, grid)
    requests = _shared_layout(_requests(task, count))
    one = hp.GridTraining(lora=gate.shard_lora(lora, LORA_INIT, 1, 0))
    mine = hp.GridTraining(lora=gate.shard_lora(lora, LORA_INIT, tp, grid.tp_rank))
    with torch.no_grad():
        want = [canonical(r, training=one) for r in requests]
        got = observed.forward_batch(requests, training=mine)
    same = all(torch.equal(a, b) for a, b in zip(want, got, strict=True))
    return {"rank": torch.tensor(dist.get_rank()), "same": torch.tensor(int(same))}


@pytest.mark.parametrize(
    ("tp", "attention", "task", "count"),
    [
        pytest.param(2, "h3_full", "edit", 3, marks=base.gpus(2), id="tp2-h3full-edit"),
        pytest.param(4, "h3_full", "t2i", 4, marks=base.gpus(4), id="tp4-h3full-t2i"),
        pytest.param(4, "fa4", "edit", 4, marks=base.gpus(4), id="tp4-fa4-edit"),
    ],
)
def test_a_batch_on_a_tp_grid_equals_the_canonical_requests(tp, attention, task, count):
    from rl_engine.validation.distributed.h3_ws2 import run_world

    base._h3_attention_or_skip()
    if attention == "fa4":
        _fa4_or_skip()
    ranks = run_world(
        tp,
        _batch_target,
        {"dummy": torch.zeros(1)},
        tp=tp,
        attention=attention,
        task=task,
        count=count,
        timeout=1800,
    )
    for r in ranks:
        assert int(r["same"]) == 1, f"rank {int(r['rank'])}: a request differs"


def _small_collective_target(collective, dummy):
    del collective, dummy
    strict = base._strict(base._weights())
    # one edit request (150 rows x 5376 x FP32 = 3.1 MiB per reduction) fits, three do not
    grid = h3_tp.make_grid(2, 1, attention="h3_full", cp_mode="ring", max_size_bytes=8 << 20)
    observed = hp.ParallelImageTransformer(strict, grid)
    requests = _shared_layout(_requests("edit", 3))
    with torch.no_grad():
        one = observed.forward_batch(requests[:1])
        try:
            observed.forward_batch(requests)
        except hp.TopologyError as exc:
            refused = int("collective_capacity" in str(exc))
        else:
            refused = 0
    return {"refused": torch.tensor(refused), "one": torch.tensor(int(one[0].isfinite().all()))}


@base.gpus(2)
def test_a_batch_larger_than_the_collective_is_refused_on_every_rank():
    from rl_engine.validation.distributed.h3_ws2 import run_world

    base._h3_attention_or_skip()
    ranks = run_world(2, _small_collective_target, {"dummy": torch.zeros(1)})
    assert all(int(r["refused"]) == 1 and int(r["one"]) == 1 for r in ranks)
