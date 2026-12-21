# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``h3-image-grad-v1`` against an independent gradient: the strict transformer's ``Grid(1, 1)``
gradients (BF16 kernels, FP32 reductions) against FP64 eager autograd of the Diffusers
transformer with the same weights, LoRA and cotangent (``h3_image_grad_reference``).

The gate's grids are compared with ``Grid(1, 1)`` bit for bit, so a wrong VJP in the shared path
would pass there. Here every gradient must be within a normalized error of the FP64 one
(``||g - g_ref|| / ||g_ref||``, per tensor and per family); the FP64 reference itself matches a
central difference of the loss; and two planted VJP faults (the LoRA scale dropped, the fused
FFN's hidden and gate halves swapped) fail the bound. Two-block transformer with seeded weights
of the released shapes (``test_h3_image_parallel``'s fixtures).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.models import h3_image_grad_reference as ref
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_parallel as hp
from tests.models.minimax_h3_image import test_h3_image_parallel as base
from tests.models.minimax_h3_image.test_h3_image_lora_gate import SPEC

# BF16 operands with FP32 accumulation over two blocks: 1.0-2.2 % per tensor on B200
TENSOR_BOUND = 5e-2
FAMILY_BOUND = 4e-2
FAMILIES = (
    "lora_A",
    "lora_B",
    "block_shards",
    "boundary",
    "pdd_head",
    "image_rows",
    "prompt_embeds",
)


def _family(name: str) -> str:
    if name.startswith("block."):
        leaf = name.split(".", 2)[2]
        if leaf.startswith("lora."):
            return "lora_A" if leaf.endswith(".A") else "lora_B"
        return "block_shards"
    if name.startswith("pdd_proj_out."):
        return "pdd_head"
    if name in gate.INPUTS:
        return name
    return "boundary"


@pytest.fixture(scope="module")
def models():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    base._h3_attention_or_skip()
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3_image")
    from diffusers import MiniMaxH3ImageTransformer2DModel

    weights = base._weights()
    strict = base._strict(weights)
    with torch.device("meta"):
        model = MiniMaxH3ImageTransformer2DModel(num_layers=base.BLOCKS)
    wide = {name: t.double() for name, t in weights.items()}
    missing, unexpected = model.load_state_dict(wide, strict=True, assign=True)
    assert not missing and not unexpected
    model.rope = type(model.rope)(rope_freq_dim=16, rope_theta=10000.0).cuda()
    yield strict, model.eval()
    weights.clear()
    torch.cuda.empty_cache()


def _case(task, step):
    inputs = base._inputs(task, step=step)
    return inputs, gate.make_lora(SPEC, base.BLOCKS), gate.generated_upstream(inputs, 7)


@pytest.mark.parametrize(("task", "step"), [("t2i", 0), ("t2i", 5), ("edit", 2)])
def test_one_gpu_gradients_are_within_the_bound_of_fp64_autograd(models, task, step):
    strict, model = models
    inputs, lora, up = _case(task, step)
    ours = gate.train_step(strict, hp.canonical_grid(), inputs, SPEC, up, lora=lora)
    theirs = ref.reference_step(model, inputs, SPEC, up, lora=lora)
    # every gradient the spec asks for, on both sides: one missing from both would compare equal
    wanted = gate.allowed_names(SPEC, step, base.BLOCKS)
    assert ours["grads"].keys() == wanted
    assert theirs["grads"].keys() == wanted
    velocity = ours["velocity"].double()
    v_ref = theirs["velocity"].to(velocity)
    assert float((velocity - v_ref).norm() / v_ref.norm()) < FAMILY_BOUND
    per_tensor = ref.errors(ours["grads"], theirs["grads"])
    worst = max(per_tensor, key=per_tensor.get)
    assert per_tensor[worst] < TENSOR_BOUND, (worst, per_tensor[worst])
    families = ref.group_errors(ours["grads"], theirs["grads"], _family)
    assert set(families) == set(FAMILIES)
    for name, row in families.items():
        assert row["error"] < FAMILY_BOUND, (name, row)


def test_the_fp64_reference_is_its_own_central_difference(models):
    _, model = models
    inputs, lora, up = _case("edit", 2)
    theirs = ref.reference_step(model, inputs, SPEC, up, lora=lora)
    check = ref.directional_check(model, inputs, SPEC, up, theirs["grads"], lora=lora)
    assert check["relative_error"] < 1e-6, check
    # the parameters of the reference model are back where they were
    again = ref.reference_step(model, inputs, SPEC, up, lora=lora)
    assert torch.equal(again["velocity"], theirs["velocity"])


def test_a_family_that_is_zero_on_both_sides_is_no_error():
    zero, one = {"a": torch.zeros(3)}, {"a": torch.ones(3)}
    assert ref.group_errors(zero, zero, str)["a"]["error"] == 0.0
    assert ref.group_errors(one, zero, str)["a"]["error"] == float("inf")
    assert ref.group_errors(zero, one, str)["a"]["error"] == 1.0


def test_the_recipe_init_agrees_with_fp64_autograd(models):
    strict, model = models
    spec = gate.TrainSpec(**{**SPEC.__dict__, "lora_b_zero": True})
    inputs = base._inputs("t2i", step=2)
    lora, up = gate.make_lora(spec, base.BLOCKS), gate.generated_upstream(inputs, 7)
    ours = gate.train_step(strict, hp.canonical_grid(), inputs, spec, up, lora=lora)["grads"]
    theirs = ref.reference_step(model, inputs, spec, up, lora=lora)["grads"]
    families = ref.group_errors(ours, theirs, _family)
    assert families["lora_A"]["reference_norm"] == families["lora_A"]["norm"] == 0.0
    assert all(row["error"] < FAMILY_BOUND for row in families.values()), families


def test_the_reference_leaves_the_model_as_it_was(models):
    _, model = models
    inputs, lora, up = _case("t2i", 2)
    params = list(model.parameters())
    before = [p.requires_grad for p in params]
    head = model.get_parameter("pdd_proj_out.2.bias")  # trains in this step
    mark = torch.ones_like(head)
    try:
        for i, p in enumerate(params):
            p.requires_grad_(i % 2 == 0)
        head.grad = mark
        ref.reference_step(model, inputs, SPEC, up, lora=lora)
        assert [p.requires_grad for p in params] == [i % 2 == 0 for i in range(len(params))]
        assert head.grad is mark and torch.equal(mark, torch.ones_like(mark))
        assert all(p.grad is None for p in params if p is not head)
    finally:
        head.grad = None
        for p, flag in zip(params, before):
            p.requires_grad_(flag)


def test_the_bound_catches_a_wrong_vjp(models):
    strict, model = models
    inputs, lora, up = _case("t2i", 2)
    ours = gate.train_step(strict, hp.canonical_grid(), inputs, SPEC, up, lora=lora)["grads"]
    theirs = ref.reference_step(model, inputs, SPEC, up, lora=lora)["grads"]
    # the LoRA's scale (alpha / r = 2) left out of the backward
    unscaled = {n: g / 2 if ".lora." in n else g for n, g in ours.items()}
    families = ref.group_errors(unscaled, theirs, _family)
    assert families["lora_A"]["error"] > FAMILY_BOUND
    assert families["lora_B"]["error"] > FAMILY_BOUND
    # the fused FFN's [hidden, gate] halves swapped in the LoRA B gradient
    swapped = dict(ours)
    for b in range(base.BLOCKS):
        h, g = f"block.{b}.lora.ff.net.0.proj.B.hidden", f"block.{b}.lora.ff.net.0.proj.B.gate"
        swapped[h], swapped[g] = ours[g], ours[h]
    per_tensor = ref.errors(swapped, theirs)
    assert all(per_tensor[f"block.{b}.lora.ff.net.0.proj.B.gate"] > TENSOR_BOUND for b in range(2))
