# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``h3_image_runtime_adapter_diffusers`` (RFC #738): the strict path inside the pinned pipeline.

CPU, tiny random models (the ``phase_b_image_full_chain`` test models), a stand-in for the strict
transformer: the binding (signature kept, nothing of the released forward runs, restored on
exit), the modes (``off`` / ``auto`` leave the pipeline alone, ``strict`` refuses and ``audit``
reports a missing CUDA device), the scheduler checks (form, grid, loop position, timestep), the
reference-row checks and the VAE readback.

CUDA, full-width two-block model with synthetic weights: the pinned modular pipeline with the
adapter bound (P/R) equals the RL-Kernel strict chain of ``ws1_full_h3_image_*`` (R/R) at every
stage and every node, for T2I and a two-reference edit; ``audit`` with everything available is
the same run; ``off`` is the pinned pipeline. Released weights:
``tools/validation/models/h3_image_runtime_adapter.py``.
"""

from __future__ import annotations

import copy
import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import runtime as rt
from rl_engine.reference.flow.velocity_step import NativeH3ImageVelocityStepOp
from rl_engine.validation.models import h3_full_model as hfm

pytest.importorskip("diffusers.modular_pipelines.minimax_h3_image.before_denoise")
sys.path.insert(0, str(Path(__file__).parent))

import test_h3_image_full_chain as chain_tests  # noqa: E402

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Shadow:
    """CPU stand-in for the strict transformer: a private copy of the tiny model."""

    backend_id = "test:shadow"
    bindings: dict = {}

    def __init__(self, model) -> None:
        self.model = copy.deepcopy(model)

    def __call__(self, inputs, trace=None):
        # the adapter hands over the layout on the CPU, as the strict transformer takes it
        device = next(self.model.parameters()).device
        layout = inputs.layout
        velocity = self.model(
            hidden_states=inputs.image_rows.to(device),
            encoder_hidden_states=inputs.prompt_embeds.to(device),
            timestep=inputs.unique_timesteps.to(device),
            timestep_indices=inputs.timestep_indices.to(device),
            token_tags=layout.token_tags.to(device),
            position_ids=layout.position_ids.to(device),
            image_indices=layout.image_indices.to(device),
            text_indices=layout.text_indices.to(device),
            pdd_step_index=inputs.step,
            return_dict=False,
        )[0]
        for name in ("time_proj", "packed"):
            trace.add(name, velocity)
        trace.add("velocity", velocity)
        trace.head = {"head": inputs.step, "step": inputs.step}
        return velocity


def _pipe(scheduler=None, device="cpu"):
    transformer, vae = chain_tests._models(device)
    pipe = fc.diffusers_pipeline(
        vae=vae, transformer=transformer, scheduler=scheduler or chain_tests._scheduler()
    )
    return pipe, transformer


def _plain(request, device="cpu"):
    pipe, _ = _pipe(device=device)
    return fc.run_diffusers(request, chain_tests._text(request, device), pipe)


def _bound(request, mode="strict", device="cpu", **kwargs):
    pipe, transformer = _pipe(device=device)
    kwargs.setdefault("strict_transformer", _Shadow(transformer))
    kwargs.setdefault("velocity_op", NativeH3ImageVelocityStepOp())
    adapter = rt.H3ImageDiffusersAdapter(pipe, mode, release=False, **kwargs)
    with adapter.active():
        run = fc.run_diffusers(request, chain_tests._text(request, device), pipe)
    return run, adapter.report(), pipe


def _no_instance_patches(pipe) -> bool:
    """No adapter wrapper is left (``run_diffusers`` itself leaves ``scheduler.step`` set)."""

    targets = (
        (pipe.transformer, ("forward",)),
        (pipe.scheduler, ("step", "set_timesteps")),
        (pipe.vae, ("encode", "decode")),
    )
    return not any(
        hasattr(vars(obj).get(name), "__wrapped__") for obj, names in targets for name in names
    )


# --- reference rows from the timestep table ----------------------------------------------------


def test_reference_rows_come_from_the_timestep_table() -> None:
    tags = torch.ones(5, dtype=torch.long)
    for refs, expected in (([], 0), ([(2, 4)], 2), ([(2, 4), (4, 2)], 4)):
        layout = pl.build_layout(tags, refs, (4, 6))
        for _, indices in ps.row_timestep_plan(layout):
            assert rt.reference_rows_from_table(indices, layout.image_indices) == expected
    image = torch.arange(5, 11)
    table = torch.zeros(11, dtype=torch.long)
    table[image] = torch.tensor([1, 0, 1, 0, 0, 0])
    with pytest.raises(rt.AdapterError, match="references"):
        rt.reference_rows_from_table(table, image)


# --- modes -------------------------------------------------------------------------------------


@pytest.mark.parametrize("references", [(), ((32, 48),), ((32, 48), (64, 32))])
def test_grid_layout_is_the_released_layout_read_back_from_the_call(references) -> None:
    tags = torch.tensor([pl.TEXT_TAG, pl.IMAGE_TAG, pl.TEXT_TAG, pl.TEXT_TAG])
    released = pl.build_layout(tags, list(references), (48, 64))
    r = released.num_reference_rows
    call = (
        released.position_ids.clone(),
        released.token_tags,
        released.image_indices,
        released.text_indices,
    )
    rebuilt = rt._grid_layout(*call, r)
    pl.validate(rebuilt)
    assert rebuilt.position_ids is not released.position_ids
    for name in ("position_ids", "token_tags", "source_kind", "reference_index", "patch_coord"):
        assert torch.equal(getattr(rebuilt, name), getattr(released, name)), name
    assert rebuilt.reference_grids == released.reference_grids
    assert rebuilt.target_grid == released.target_grid == (48, 64)
    # what the loop's partial layout leaves empty
    assert rt._layout(*call, r).source_kind.numel() == 0

    moved = call[0].clone()
    moved[-1, 2] += 0.25  # one patch off its grid
    with pytest.raises(rt.AdapterError, match="patch grid|released layout"):
        rt._grid_layout(moved, *call[1:], r)
    with pytest.raises(rt.AdapterError, match="reference rows|released layout"):
        rt._grid_layout(*call, r + 1)
    with pytest.raises(rt.AdapterError, match="in order"):
        rt._grid_layout(call[0], call[1], call[2].flip(0), call[3], r)
    # the call's table is kept, and a grid validates it as FP64: an exact FP32 copy is refused
    assert rebuilt.position_ids.dtype == torch.float64
    with pytest.raises(rt.AdapterError, match="FP64"):
        rt._grid_layout(call[0].float(), *call[1:], r)


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_off_and_auto_leave_the_pinned_pipeline_alone(mode) -> None:
    run, report, pipe = _bound(chain_tests.T2I, mode)
    assert run.artifact == _plain(chain_tests.T2I).artifact
    assert not report["bound"] and report["case_id"] == report["arm"] == "P/P"
    assert report["transformer"]["calls"] == [] and report["fell_back"] is None
    assert _no_instance_patches(pipe)


def test_strict_without_cuda_refuses_to_fall_back() -> None:
    pipe, _ = _pipe()
    adapter = rt.H3ImageDiffusersAdapter(pipe, "strict", release=False)
    with pytest.raises(hfm.CandidateBindingError, match="CUDA"):
        with adapter.active():
            pass
    assert _no_instance_patches(pipe)


def test_audit_without_cuda_runs_the_pinned_pipeline_and_says_so() -> None:
    pipe, _ = _pipe()
    adapter = rt.H3ImageDiffusersAdapter(pipe, "audit", release=False)
    with adapter.active():
        run = fc.run_diffusers(chain_tests.T2I, chain_tests._text(chain_tests.T2I, "cpu"), pipe)
    report = adapter.report()
    assert run.artifact == _plain(chain_tests.T2I).artifact
    assert not report["bound"] and "CUDA" in report["fell_back"]
    assert report["case_id"] == "P/P" and not rt.readback_ok(report)


def test_mode_comes_from_the_environment(monkeypatch) -> None:
    pipe, _ = _pipe()
    monkeypatch.setenv("RL_KERNEL_MODE", "off")
    assert rt.H3ImageDiffusersAdapter(pipe).report()["mode"] == "off"
    monkeypatch.delenv("RL_KERNEL_MODE")
    assert rt.H3ImageDiffusersAdapter(pipe).report()["mode"] == "strict"


# --- a bound run -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("request_", "device"),
    [
        (chain_tests.T2I, "cpu"),
        # references are resized to >= 1024 px: the tiled tiny VAE is too slow on the CPU
        pytest.param(chain_tests.EDIT1, "cuda", marks=CUDA),
        pytest.param(chain_tests.EDIT2, "cuda", marks=CUDA),
    ],
    ids=["t2i", "edit", "edit2"],
)
def test_bound_pipeline_runs_only_the_bound_components(request_, device) -> None:
    run, report, pipe = _bound(request_, device=device)
    plain = _plain(request_, device)
    # the stand-in computes what the released forward computes, the reference op what the
    # released velocity step computes: the trajectory is the pinned pipeline's, bit for bit
    assert fc.compare(run.artifact, plain.artifact)["gate"]
    assert run.artifact["trajectory"] == plain.artifact["trajectory"]
    assert report["bound"] and report["case_id"] == "R/R" and report["arm"] == "P/R"
    assert rt.readback_ok(report)
    assert report["transformer"]["provider_module_calls"] == 0
    assert report["transformer"]["backend"] == "test:shadow"
    layout = run.artifact["trajectory"]["inputs"]["layout"]
    calls = report["transformer"]["calls"]
    assert [c["num_reference_rows"] for c in calls] == [layout["num_reference_rows"]] * 6
    assert [c["sequence_length"] for c in calls] == [layout["sequence_length"]] * 6
    assert all(c["nodes"] == ["time_proj", "packed", "velocity"] for c in calls)
    records = run.artifact["trajectory"]["step_records"]
    assert [c["velocity_sha256"] for c in calls] == [r["velocity_sha256"] for r in records]
    sealed = ps.released_schedule()
    updates = report["scheduler"]["updates"]
    assert [u["sigma"] for u in updates] == [float(s).hex() for s in sealed.sigmas[:6]]
    assert {u["backend"] for u in updates} == {"NativeH3ImageVelocityStepOp"}
    assert len(report["scheduler"]["schedules"]) == 1
    kinds = [c["kind"] for c in report["vae"]["calls"]]
    assert kinds == ["encode"] * len(request_.references) + ["decode", "decode"]
    assert all(c["autocast"] == "disabled" for c in report["vae"]["calls"])
    assert all(c["tiling"]["mode"].startswith("tiled-") for c in report["vae"]["calls"])
    json.dumps(report)
    assert _no_instance_patches(pipe)


def test_bound_forward_keeps_the_released_signature() -> None:
    pipe, transformer = _pipe()
    released = inspect.signature(transformer.forward)
    adapter = rt.H3ImageDiffusersAdapter(
        pipe,
        "strict",
        release=False,
        strict_transformer=_Shadow(transformer),
        velocity_op=NativeH3ImageVelocityStepOp(),
    )
    with adapter.active():
        assert inspect.signature(transformer.forward) == released
        assert transformer.forward is not type(transformer).forward
    assert inspect.signature(transformer.forward) == released


# --- what the strict scheduler refuses ---------------------------------------------------------


def _strict_adapter(scheduler=None):
    pipe, transformer = _pipe(scheduler)
    adapter = rt.H3ImageDiffusersAdapter(
        pipe,
        "strict",
        release=False,
        strict_transformer=_Shadow(transformer),
        velocity_op=NativeH3ImageVelocityStepOp(),
    )
    return pipe, adapter


@pytest.mark.parametrize("mode", ["strict", "audit"])
def test_blend_scheduler_is_not_a_fallback(mode) -> None:
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    pipe, _ = _pipe(MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="blend"))
    adapter = rt.H3ImageDiffusersAdapter(
        pipe,
        mode,
        release=False,
        strict_transformer=_Shadow(pipe.transformer),
        velocity_op=NativeH3ImageVelocityStepOp(),
    )
    with pytest.raises(rt.ScheduleMismatch, match="velocity"):
        with adapter.active():
            pass


def test_another_sigma_grid_is_refused() -> None:
    pipe, adapter = _strict_adapter()
    with adapter.active():
        with pytest.raises(rt.ScheduleMismatch, match="sealed"):
            pipe.scheduler.set_timesteps(
                sigmas=torch.tensor([1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.0])
            )


def test_scheduler_step_needs_the_loop_position_and_the_grid_timestep() -> None:
    pipe, adapter = _strict_adapter()
    rows = torch.zeros(6, 96)
    sealed = ps.released_schedule()
    with adapter.active():
        with pytest.raises(rt.AdapterError, match="set_timesteps"):
            pipe.scheduler.step(rows, sealed.timesteps[0], rows, return_dict=False)
        pipe.scheduler.set_timesteps(sigmas=sealed.sigmas)
        with pytest.raises(rt.ScheduleMismatch, match="step 0"):
            pipe.scheduler.step(rows, sealed.timesteps[1], rows, return_dict=False)
        out = pipe.scheduler.step(rows, sealed.timesteps[0], rows)
        assert torch.equal(out.prev_sample, rows) and pipe.scheduler.step_index == 1
        for i in range(1, 6):
            pipe.scheduler.step(rows, sealed.timesteps[i], rows, return_dict=False)
        with pytest.raises(ps.OffGridTimestep):
            pipe.scheduler.step(rows, sealed.timesteps[5], rows, return_dict=False)


# --- what the strict transformer refuses -------------------------------------------------------


def _call_kwargs(step=0, refs=((2, 4),)):
    tags = torch.ones(7, dtype=torch.long)
    layout = pl.build_layout(tags, list(refs), (4, 6))
    unique, indices = ps.row_timestep_plan(layout)[step]
    g = torch.Generator().manual_seed(step)
    return dict(
        hidden_states=torch.randn(1, layout.image_indices.numel(), 96, generator=g),
        encoder_hidden_states=torch.randn(1, 7, 8, generator=g),
        timestep=unique,
        timestep_indices=indices,
        token_tags=layout.token_tags,
        position_ids=layout.position_ids,
        image_indices=layout.image_indices,
        text_indices=layout.text_indices,
        pdd_step_index=step,
        return_dict=False,
    )


def test_changed_reference_rows_are_refused() -> None:
    pipe, adapter = _strict_adapter()
    first, second = _call_kwargs(0), _call_kwargs(1)
    with adapter.active():
        pipe.transformer(**first)
        second["hidden_states"][:, :2] = first["hidden_states"][:, :2]
        pipe.transformer(**second)  # same reference rows, new generated rows
        second["hidden_states"][0, 1, 5] += 1.0
        with pytest.raises(rt.AdapterError, match="reference rows changed before step 1"):
            pipe.transformer(**second)


def test_inputs_that_ask_for_gradients_and_tensor_steps_are_refused() -> None:
    pipe, adapter = _strict_adapter()
    with adapter.active():
        kwargs = _call_kwargs()
        kwargs["hidden_states"].requires_grad_()
        with pytest.raises(rt.AdapterError, match="inference-only"):
            pipe.transformer(**kwargs)
        kwargs = {**_call_kwargs(), "pdd_step_index": torch.tensor(0)}
        with pytest.raises(rt.AdapterError, match="Python int"):
            pipe.transformer(**kwargs)


def test_a_bare_transformer_can_be_bound() -> None:
    _, transformer = _pipe()
    adapter = rt.H3ImageDiffusersAdapter(
        transformer, "strict", release=False, strict_transformer=_Shadow(transformer)
    )
    kwargs = _call_kwargs(3, refs=())
    with adapter.active():
        ours = transformer(**{**kwargs, "return_dict": True}).sample
    assert torch.equal(ours, transformer(**kwargs)[0])
    report = adapter.report()
    assert report["scheduler"] is None and report["vae"] is None
    assert [c["step"] for c in report["transformer"]["calls"]] == [3]
    assert report["transformer"]["provider_module_calls"] == 0


# --- CUDA: the bound pipeline is the strict chain ----------------------------------------------


@pytest.fixture(scope="module")
def full_width():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")
    import test_h3_image_step as step_tests
    from diffusers import MiniMaxH3ImageTransformer2DModel

    from rl_engine.models.minimax_h3_image import pdd_head as ph
    from rl_engine.validation.models import h3_block
    from rl_engine.validation.models import h3_image_step as hs

    weights = step_tests._synthetic_weights()
    with torch.device("meta"):
        model = MiniMaxH3ImageTransformer2DModel(num_layers=step_tests.BLOCKS)
    model.load_state_dict(weights, strict=True, assign=True)
    model.rope = type(model.rope)(rope_freq_dim=16, rope_theta=10000.0).cuda()
    ops = h3_block.CandidateOps()
    strict = hs.StrictImageTransformer(
        weights, ph.from_diffusers(weights, sealed=False), num_layers=step_tests.BLOCKS, ops=ops
    )
    yield model.eval(), strict, ops
    weights.clear()
    torch.cuda.empty_cache()


def _full_text(request: fc.ImageRequest, vision_rows: int = 3) -> fc.TextConditions:
    rows = 7 + vision_rows * len(request.references)
    tags = torch.ones(rows, dtype=torch.long)
    start = 1
    for _ in request.references:
        tags[start : start + vision_rows] = 0
        start += vision_rows + 1
    g = torch.Generator().manual_seed(3)
    embeds = torch.randn(1, rows, 5120, generator=g).to("cuda")
    return fc.TextConditions("fixed", request.prompt, list(range(rows)), embeds, tags)


class _Tracing:
    """The #870 strict denoiser, keeping each call's node digests."""

    backend_id = "rl-kernel:StrictImageTransformer"

    def __init__(self, strict) -> None:
        self.strict, self.traces = strict, []

    def __call__(self, image_rows, prompt_embeds, layout, unique, indices, step):
        from rl_engine.validation.models import h3_image_step as hs

        inputs = hs.StepInputs(image_rows[None], prompt_embeds, layout, unique, indices, step)
        trace = hs.StepTrace()
        with torch.no_grad():
            out = self.strict(inputs, trace=trace)
        self.traces.append(trace)
        return out


def _triton_sampler():
    from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp
    from rl_engine.models.minimax_h3_image import velocity_step as vs

    return vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda")


def _cuda_pipe(model):
    _, vae = chain_tests._models("cuda")
    return fc.diffusers_pipeline(vae=vae, transformer=model, scheduler=chain_tests._scheduler())


@CUDA
@pytest.mark.parametrize(
    "request_", [chain_tests.T2I, chain_tests.EDIT2], ids=["t2i", "edit-2refs"]
)
def test_bound_pipeline_equals_the_strict_chain(full_width, request_) -> None:
    from rl_engine.models.minimax_h3_image import image_vae as iv

    model, strict, ops = full_width
    text = _full_text(request_)
    _, vae = chain_tests._models("cuda")
    tracing = _Tracing(strict)
    ours = fc.run_chain(
        request_,
        text,
        vae_contract=iv.ImageVAEContract(vae, require_release=False),
        denoiser=tracing,
        device="cuda",
        sampler=_triton_sampler(),
    )
    pipe = _cuda_pipe(model)
    adapter = rt.H3ImageDiffusersAdapter(
        pipe, "strict", release=False, require_attention_row=False, ops=ops, node_digests=True
    )
    with adapter.active():
        bound = fc.run_diffusers(request_, text, pipe)
    report = adapter.report()
    compared = fc.compare(ours.artifact, bound.artifact)
    assert compared["gate"] and compared["secondary_equal"], compared["first_drift"]
    assert compared["trajectory_first_drift"] is None
    assert torch.equal(ours.output, bound.output)
    assert rt.readback_ok(report) and report["transformer"]["provider_module_calls"] == 0
    calls = report["transformer"]["calls"]
    assert [c["node_sha256"] for c in calls] == [t.digests for t in tracing.traces]
    assert [c["nodes"] for c in calls] == [t.order for t in tracing.traces]
    assert report["transformer"]["bindings"] == strict.bindings
    assert {u["backend"] for u in report["scheduler"]["updates"]} == {"H3ImageVelocityStepTritonOp"}
    assert _no_instance_patches(pipe)


@CUDA
def test_audit_with_everything_available_is_the_strict_run(full_width) -> None:
    model, _, ops = full_width
    text = _full_text(chain_tests.T2I)
    runs = {}
    for mode in ("strict", "audit", "off"):
        pipe = _cuda_pipe(model)
        adapter = rt.H3ImageDiffusersAdapter(
            pipe, mode, release=False, require_attention_row=False, ops=ops
        )
        with adapter.active():
            runs[mode] = (fc.run_diffusers(chain_tests.T2I, text, pipe), adapter.report())
    plain = fc.run_diffusers(chain_tests.T2I, text, _cuda_pipe(model))
    assert runs["audit"][0].artifact == runs["strict"][0].artifact
    assert runs["audit"][1]["bound"] and runs["audit"][1]["fell_back"] is None
    assert runs["off"][0].artifact == plain.artifact
    assert runs["off"][0].artifact["trajectory"] != runs["strict"][0].artifact["trajectory"]
