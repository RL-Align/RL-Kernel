# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``h3_image_training_adapter`` (RFC #738): the training provider of a six-step rollout.

CPU: a toy transformer with the strict transformer's call interface (``StepInputs`` -> velocity,
a head bank), run by the real ``run_loop``. CUDA: the same toy behind the real ``run_chain`` (the
tiny image VAE), and the strict transformer with full-width synthetic weights cut to two blocks
(as in ``test_h3_image_step``). The released
weights are covered by ``tools/validation/models/h3_image_training_adapter.py``. Pins:

* the provider hands out the rollout's own step inputs, head, sigma pair and conditioning for
  every step, and they reproduce the rollout velocity bit for bit (chain, loop, batch row);
* the training forward (checkpointed ``training_step``) is the rollout velocity, only the step's
  head gets gradients;
* a mismatched step, layout, timestep table, conditioning, prompt, image rows, head or sigma is
  refused with its field, and the refused input really changes the velocity or the rows;
* a provider survives ``torch.save`` and refuses a state with a changed byte.
"""

from __future__ import annotations

import dataclasses
import io
import math
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_training as htr
from rl_engine.validation.models import h3_image_trajectory as ht

sys.path.insert(0, str(Path(__file__).parent))

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
TEXT_ROWS = 9


class _Toy:
    """Deterministic CPU stand-in: every input the strict step reads changes the velocity."""

    def __init__(self, heads: ph.PDDHeads) -> None:
        self.heads = heads
        self.device = torch.device("cpu")
        self.calls: list[int] = []

    def __call__(self, inputs: hs.StepInputs, *, trace=None) -> torch.Tensor:
        self.calls.append(inputs.step)
        head = self.heads.select(inputs.step)
        layout = inputs.layout
        rows = inputs.image_rows.float().cpu()  # on the CPU wherever the rollout keeps its rows
        times = inputs.unique_timesteps.cpu()[inputs.timestep_indices.cpu()][layout.image_indices]
        pos = layout.position_ids[layout.image_indices].float().sum(-1)
        text = inputs.prompt_embeds.float().cpu()[:, :, : ph.HEAD_WIDTH].mean(1, keepdim=True)
        # elementwise only, so each output row is a function of its own input row on any host: a
        # BLAS GEMM's per-row result can depend on the number of rows and the CPU's kernel path
        w = head.weight[:2, : ph.HEAD_WIDTH]
        mix = rows * w[0] + rows.roll(1, -1) * w[1]
        out = torch.tanh(rows) + mix + text + head.bias + (times + 1e-3 * pos)[None, :, None]
        return out.to(inputs.image_rows.device)


def _heads(seed: int = 0) -> ph.PDDHeads:
    g = torch.Generator().manual_seed(seed)
    weights = [torch.randn(ph.HEAD_WIDTH, ph.HIDDEN, generator=g) * 0.01 for _ in range(6)]
    biases = [torch.randn(ph.HEAD_WIDTH, generator=g) * 0.01 for _ in range(6)]
    return ph.PDDHeads(weights, biases, sealed=False)


def _layout(task: str, target=(4, 6)) -> pl.PackedLayout:
    tags = torch.ones(TEXT_ROWS, dtype=torch.long)
    refs: list[tuple[int, int]] = []
    if task == "edit":
        tags[1:4] = 0
        refs = [(4, 4), (2, 6)]
    return pl.build_layout(tags, refs, target)


def _start(task: str, seed: int = 1, target=(4, 6)) -> ht.TrajectoryStart:
    layout = _layout(task, target)
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(1, layout.image_indices.numel(), 96, generator=g)
    embeds = torch.randn(1, TEXT_ROWS, 5120, generator=g)
    return ht.TrajectoryStart(rows, embeds, layout)


def _sampler() -> vs.ImageVelocitySampler:
    return vs.ImageVelocitySampler(device="cpu")


def _loop(toy, start):
    return ht.run_loop(toy, start, sampler=_sampler, keep_inputs=True)


def _provider(task: str, toy=None, seed: int = 1):
    toy = toy if toy is not None else _Toy(_heads())
    start = _start(task, seed)
    loop = _loop(toy, start)
    return htr.ImageTrainingProvider.from_loop(start, loop, toy.heads), start, loop, toy


def _with(inputs: hs.StepInputs, **changes) -> hs.StepInputs:
    names = ("image_rows", "prompt_embeds", "layout", "unique_timesteps", "timestep_indices")
    return hs.StepInputs(**{**{n: getattr(inputs, n) for n in names + ("step",)}, **changes})


def _ulp(t: torch.Tensor, index) -> torch.Tensor:
    out = t.clone()
    out[index] = torch.nextafter(out[index], torch.full_like(out[index], math.inf))
    return out


# --- what the provider hands out ------------------------------------------------------------


@pytest.mark.parametrize("task", ["t2i", "edit"])
def test_every_step_is_the_rollouts_and_replays_bitwise(task):
    provider, start, loop, toy = _provider(task)
    schedule = ps.released_schedule()
    r = start.layout.num_reference_rows
    assert len(provider) == 6 and provider.task == task
    for k, ctx in enumerate(provider):
        assert ctx.step == k and ctx.inputs.layout is start.layout
        assert torch.equal(ctx.inputs.image_rows, loop.step_inputs[k])
        assert ctx.inputs.prompt_embeds.data_ptr() == provider[0].inputs.prompt_embeds.data_ptr()
        assert ctx.head["head"] == k and ctx.head["weight_sha256"] == toy.heads.digests[k][0]
        assert torch.equal(ctx.sigma, schedule.sigmas[k : k + 2])
        assert ctx.record == loop.records[0][k]
        if r:
            assert ctx.conditioning_sha256 == tj.tensor_digest(start.image_rows[:, :r])
            assert torch.equal(ctx.inputs.image_rows[:, :r], start.image_rows[:, :r])
        else:
            assert ctx.conditioning_sha256 == ""
    replay = provider.replay(toy)
    assert [s["bitwise"] and s["generated_bitwise"] for s in replay] == [True] * 6
    assert provider.artifact() == provider.artifact()
    assert provider.provenance["source"] == "h3_image_trajectory.run_loop"


@pytest.mark.parametrize("position", [0, 1])
def test_a_batch_row_replays_alone(position):
    toy = _Toy(_heads())
    ours, theirs = _start("edit", 1), _start("edit", 2)
    pair = [ours, theirs] if position == 0 else [theirs, ours]
    loop = _loop(toy, ht.stack(pair))
    provider = htr.ImageTrainingProvider.from_loop(
        ht.stack(pair), loop, toy.heads, request=position
    )
    alone = htr.ImageTrainingProvider.from_loop(ours, _loop(toy, ours), toy.heads)
    assert all(s["bitwise"] for s in provider.replay(toy))
    assert [s.artifact()["inputs"] for s in provider] == [s.artifact()["inputs"] for s in alone]


def test_a_broken_rollout_is_refused_at_construction():
    toy = _Toy(_heads())
    start = _start("edit")
    loop = _loop(toy, start)
    r = start.layout.num_reference_rows
    loop.step_inputs[3] = _ulp(loop.step_inputs[3], (0, r + 2, 7))
    with pytest.raises(htr.RolloutMismatch) as exc:
        htr.ImageTrainingProvider.from_loop(start, loop, toy.heads)
    assert (exc.value.field, exc.value.step) == ("image_rows", 3)
    loop = _loop(toy, start)
    loop.step_inputs[4] = _ulp(loop.step_inputs[4], (0, 1, 0))
    with pytest.raises(htr.RolloutMismatch) as exc:
        htr.ImageTrainingProvider.from_loop(start, loop, toy.heads)
    assert (exc.value.field, exc.value.step) == ("conditioning", 4)


def test_a_bank_on_another_grid_cannot_describe_the_rollout():
    toy = _Toy(_heads())
    start = _start("t2i")
    loop = _loop(toy, start)
    grid = ps.config_sigmas()
    grid[2] *= 1.001  # survives the FP32 round trip (an ulp may not)
    other = ps.build_schedule(grid)
    bank = ph.PDDHeads(toy.heads.weights, toy.heads.biases, sealed=False, schedule=other)
    with pytest.raises(htr.RolloutMismatch) as exc:
        htr.ImageTrainingProvider.from_loop(start, loop, bank, schedule=ps.released_schedule())
    assert exc.value.field == "sigma"


# --- refusals ---------------------------------------------------------------------------------


def _changed(provider, field, k):
    ctx = provider[k]
    inputs, layout = ctx.inputs, ctx.inputs.layout
    r = layout.num_reference_rows
    if field == "step":
        return provider[k + 1].inputs
    if field == "layout":  # the two references in the other order: same row counts
        tags = layout.token_tags[layout.text_indices]
        other = pl.build_layout(tags, layout.reference_grids[::-1], layout.target_grid)
        return _with(inputs, layout=other)
    if field == "timestep_table":  # references at the generated timestep (one shared value)
        shared = dataclasses.replace(layout, num_reference_rows=0)
        unique, indices = ps.row_timestep_table(shared, ps.released_schedule().timesteps[k])
        return _with(inputs, unique_timesteps=unique, timestep_indices=indices)
    if field == "conditioning":
        rows = inputs.image_rows.clone()
        rows[0, 1] += 0.5
        return _with(inputs, image_rows=rows)
    if field == "prompt_embeds":
        return _with(inputs, prompt_embeds=inputs.prompt_embeds + 1)
    if field == "image_rows":
        return _with(inputs, image_rows=_ulp(inputs.image_rows, (0, r + 1, 5)))
    raise AssertionError(field)


@pytest.mark.parametrize(
    "field",
    ["step", "layout", "timestep_table", "conditioning", "prompt_embeds", "image_rows"],
)
def test_mismatched_inputs_are_refused_with_their_field(field):
    provider, _, _, toy = _provider("edit")
    k = 2
    bad = _changed(provider, field, k)
    for call in (
        lambda: provider.check(k, inputs=bad),
        lambda: provider.forward(toy, k, inputs=bad),
    ):
        with pytest.raises(htr.RolloutMismatch) as exc:
            call()
        assert (exc.value.field, exc.value.step) == (field, k)
    # the refused input is a real change: the toy's velocity or the rows differ
    rec = provider[k].record
    bypass = toy(bad)
    r = provider.layout.num_reference_rows
    changed_rows = tj.tensor_digest(bad.image_rows[:, r:]) != provider[k].digests["image_rows"]
    assert tj.tensor_digest(bypass) != rec["velocity_sha256"] or changed_rows


def test_a_permuted_layout_is_another_artifact():
    """A fully consistent permutation gives the same velocity (I-C3) but is not the rollout's."""

    provider, _, _, toy = _provider("edit")
    layout = provider.layout
    order = torch.randperm(layout.sequence_length, generator=torch.Generator().manual_seed(4))
    moved = hs.permute_inputs(provider[2].inputs, order)
    assert tj.tensor_digest(toy(moved)) == provider[2].record["velocity_sha256"]
    with pytest.raises(htr.RolloutMismatch) as exc:
        provider.check(2, inputs=moved)
    assert exc.value.field == "layout"


def test_a_swapped_head_is_refused_and_named():
    provider, _, _, toy = _provider("edit")
    bank = toy.heads
    order = [0, 1, 3, 2, 4, 5]
    swapped = _Toy(
        ph.PDDHeads([bank.weights[i] for i in order], [bank.biases[i] for i in order], sealed=False)
    )
    with pytest.raises(htr.RolloutMismatch, match="trainer's head 3") as exc:
        provider.forward(swapped, 2)
    assert (exc.value.field, exc.value.step) == ("head", 2)
    assert provider.replay(swapped, steps=[0, 1])[0]["bitwise"]
    # after an optimizer step the weights differ by design: structure is still checked
    moved = swapped.heads
    velocity = provider.forward(swapped, 2, same_weights=False)
    assert tj.tensor_digest(velocity) != provider[2].record["velocity_sha256"]
    assert moved.select(2).artifact()["sigma"] == provider[2].head["sigma"]


def test_a_schedule_off_the_rollout_is_refused():
    provider, _, _, _ = _provider("t2i")
    grid = ps.config_sigmas()
    grid[3] *= 1.001  # steps 2 (sigma_3 is its end) and 3 (its start and timestep) move
    other = ps.build_schedule(grid)
    for step in (0, 1, 4, 5):
        provider.check(step, schedule=other)
    for step in (2, 3):
        with pytest.raises(htr.RolloutMismatch) as exc:
            provider.check(step, schedule=other)
        assert (exc.value.field, exc.value.step) == ("sigma", step)
    bank = ph.PDDHeads(_heads().weights, _heads().biases, sealed=False, schedule=other)
    with pytest.raises(htr.RolloutMismatch) as exc:
        provider.check(3, heads=bank, same_weights=False)
    assert exc.value.field == "sigma"


def test_steps_off_the_grid_are_refused():
    provider, _, _, _ = _provider("t2i")
    for step in (-1, 6, 2.0, True):
        with pytest.raises(ps.OffGridTimestep):
            provider[step]


# --- a grid run's data ------------------------------------------------------------------------


def test_state_round_trip_and_tampering():
    provider, _, _, toy = _provider("edit")
    buffer = io.BytesIO()
    torch.save(provider.state_dict(), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    again = htr.ImageTrainingProvider.from_state_dict(state)
    assert again.artifact() == provider.artifact()
    assert all(s["bitwise"] for s in again.replay(toy))

    r = provider.layout.num_reference_rows
    for key, index, field in (
        ("3.image_rows", (0, r + 4, 1), "image_rows"),
        ("prompt_embeds", (0, 0, 0), "prompt_embeds"),
        ("layout.position_ids", (2, 1), "layout"),
    ):
        bad = {"tensors": dict(state["tensors"]), "meta": state["meta"]}
        bad["tensors"][key] = _ulp(bad["tensors"][key], index)
        with pytest.raises(htr.RolloutMismatch) as exc:
            htr.ImageTrainingProvider.from_state_dict(bad)
        assert exc.value.field == field
    meta = {**state["meta"], "provenance": {**state["meta"]["provenance"], "label": "other"}}
    with pytest.raises(htr.RolloutMismatch):
        htr.ImageTrainingProvider.from_state_dict({"tensors": state["tensors"], "meta": meta})


# --- the chain ----------------------------------------------------------------------------------


def _chain_text(request, rows=TEXT_ROWS):
    from rl_engine.models.minimax_h3_image import full_chain as fc

    tags = torch.ones(rows + 3 * len(request.references), dtype=torch.long)
    start = 1
    for _ in request.references:
        tags[start : start + 3] = 0
        start += 4
    g = torch.Generator().manual_seed(3)
    embeds = torch.randn(1, len(tags), 5120, generator=g)
    return fc.TextConditions("fixed", request.prompt, list(range(len(tags))), embeds, tags)


def _image(height, width, seed):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


@CUDA
@pytest.mark.parametrize("task", ["t2i", "edit"])
def test_from_chain_equals_from_loop(task):
    """On CUDA: the tiny VAE takes minutes per chain on the CPU (the loop tests cover the CPU)."""

    pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image")
    import test_h3_image_vae as vae_tests

    from rl_engine.models.minimax_h3_image import full_chain as fc
    from rl_engine.models.minimax_h3_image import image_vae as iv

    refs = (_image(96, 64, 1), _image(48, 80, 2)) if task == "edit" else ()
    request = fc.ImageRequest("x", 64, 96, seed=5, min_generation_area=1024, references=refs)
    text = _chain_text(request)
    toy = _Toy(_heads())
    device = "cuda"
    run = fc.run_chain(
        request,
        text,
        vae_contract=iv.ImageVAEContract(vae_tests._tiny_vae(device), require_release=False),
        denoiser=hs.StrictImageDenoiser(toy),
        device=device,
        sampler=_sampler(),
        keep_tensors=True,
    )
    provider = htr.ImageTrainingProvider.from_chain(run, text, toy.heads)
    assert provider.provenance["artifact_sha256"] == run.artifact["artifact_sha256"]
    assert all(s["bitwise"] for s in provider.replay(toy))
    start = ht.chain_start(run, text)
    looped = htr.ImageTrainingProvider.from_loop(start, _loop(toy, start), toy.heads)
    keys = ht.RECORD_KEYS
    for a, b in zip(provider, looped):
        assert a.artifact()["inputs"] == b.artifact()["inputs"] and a.head == b.head
        assert {k: a.record[k] for k in keys} == {k: b.record[k] for k in keys}
    assert (provider.task, provider.conditioning_sha256 != "") == (task, task == "edit")
    with pytest.raises(htr.RolloutMismatch) as exc:  # the text of another request
        htr.ImageTrainingProvider.from_chain(
            run, dataclasses.replace(text, prompt_embeds=text.prompt_embeds + 1), toy.heads
        )
    assert exc.value.field == "prompt_embeds"


# --- the strict transformer (CUDA) ----------------------------------------------------------


@pytest.fixture(scope="module")
def strict():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import test_h3_image_step as step_tests

    from rl_engine.validation.models import h3_block

    weights = step_tests._synthetic_weights()
    heads = ph.from_diffusers(weights, sealed=False)
    yield hs.StrictImageTransformer(weights, heads, num_layers=2, ops=h3_block.CandidateOps())
    weights.clear()
    torch.cuda.empty_cache()


def _cuda_sampler():
    return vs.ImageVelocitySampler(device="cuda")


@CUDA
@pytest.mark.parametrize("task", ["t2i", "edit"])
def test_strict_training_forward_is_the_rollout(strict, task):
    tags = torch.ones(40, dtype=torch.long)
    refs = []
    if task == "edit":
        tags[3:9] = 0
        refs = [(8, 12), (6, 4)]
    layout = pl.build_layout(tags, refs, (16, 20))
    g = torch.Generator().manual_seed(1)
    start = ht.TrajectoryStart(
        torch.randn(1, layout.image_indices.numel(), 96, generator=g),
        torch.randn(1, 40, 5120, generator=g),
        layout,
    )
    loop = ht.run_loop(strict, start, sampler=_cuda_sampler, keep_inputs=True)
    provider = htr.ImageTrainingProvider.from_loop(start, loop, strict.heads)
    assert all(s["bitwise"] for s in provider.replay(strict))
    trainable = ["image_rows", "proj_in.weight"]
    trainable += [f"pdd_proj_out.{i}.{p}" for i in range(6) for p in ("weight", "bias")]
    upstream = torch.randn(1, layout.image_indices.numel(), 96, generator=g)
    for k in (0, 5):
        out = provider.training_step(strict, k, trainable, upstream, checkpoint_blocks=True)
        assert out["forward_matches_rollout"] and out["head"]["head"] == k
        assert out["context"]["head"]["weight_sha256"] == strict.heads.digests[k][0]
        grads = out["grads"]
        for i in range(6):
            got = grads[f"pdd_proj_out.{i}.weight"]
            assert (got is not None) == (i == k)
        assert all(
            bool(torch.isfinite(g).all()) and bool((g != 0).any())
            for n, g in grads.items()
            if g is not None
        )
    with pytest.raises(htr.RolloutMismatch) as exc:
        provider.training_step(
            strict, 3, trainable, upstream, checkpoint_blocks=True, inputs=provider[4].inputs
        )
    assert exc.value.field == "step"
