# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``h3_image_runtime_adapter_sglang`` on the CPU.

SGLang's own image stage helpers run unmodified: ``_image_branch_inputs`` packs the branch and
``minimax_h3_image_denoise_loop`` runs the six steps and SGLang's Euler update. The stack's
transformer is replaced by a deterministic stand-in (it reads every input the strict transformer
reads), so the bound loop's step records can be compared with ``h3_image_trajectory.run_loop``
on the same start rows. The released transformer runs on CUDA only (B200 evidence tool).
"""

from __future__ import annotations

import importlib

import pytest
import torch

pytest.importorskip("sglang.multimodal_gen")

from rl_engine.integrations.engines.rollout.sglang import h3_image as si  # noqa: E402
from rl_engine.models.minimax_h3_image import packed_layout as pl  # noqa: E402
from rl_engine.models.minimax_h3_image import pdd_schedule as ps  # noqa: E402
from rl_engine.models.minimax_h3_image import velocity_step as vs  # noqa: E402
from rl_engine.validation.models import h3_image_step as hs  # noqa: E402
from rl_engine.validation.models import h3_image_trajectory as ht  # noqa: E402

try:  # SGLang's stage package imports its DiT, whose norm kernels need a CUDA build
    denoising = importlib.import_module(si.STAGE_MODULE)
    loop_module = importlib.import_module(si.LOOP_MODULE)
except ImportError as exc:  # pragma: no cover - depends on the SGLang install
    pytest.skip(f"SGLang's H3 image stage does not import here: {exc}", allow_module_level=True)

TEXT = 7
WIDTH = 16  # stand-in text width (the strict check of 5120 is a strict-mode check)


class FakeDenoiser:
    """Deterministic in every input the strict transformer reads (rows, text, table, step)."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, inputs: hs.StepInputs) -> torch.Tensor:
        self.calls.append(inputs.step)
        layout = inputs.layout
        t = inputs.unique_timesteps[inputs.timestep_indices[layout.image_indices]].float()
        text = inputs.prompt_embeds.float().mean(dim=(1, 2), keepdim=True)
        rows = inputs.image_rows
        return torch.sin(rows * (1.5 + 0.1 * inputs.step)) * 0.25 + text + t[None, :, None]


@pytest.fixture(autouse=True)
def _tested_commit(monkeypatch):
    monkeypatch.setattr(si, "sglang_commit", lambda: si.TESTED_SGLANG_COMMITS[0])


def _request(refs, target=(4, 6), seed=0):
    g = torch.Generator().manual_seed(seed)
    tags = torch.ones(TEXT, dtype=torch.long)
    tags[2:4] = 0  # vision rows inside the text: image tag
    embedding = {
        "text_len": TEXT,
        "hidden_states": torch.randn(TEXT, WIDTH, generator=g).to(torch.bfloat16),
        "text_token_tags": tags,
    }
    blocks = [{"kind": "image", "latent_h": h, "latent_w": w} for h, w in refs]
    n_ref = sum(h * w // 4 for h, w in refs)
    n_target = target[0] * target[1] // 4
    anchors = torch.randn(n_ref, 96, generator=g)
    noise = torch.randn(n_target, 96, generator=g)
    return embedding, blocks, anchors, noise


def _run(binding, refs, target=(4, 6), seed=0, sigmas=None, **extra):
    embedding, blocks, anchors, noise = _request(refs, target, seed)
    positive = denoising._image_branch_inputs(embedding, blocks, *target)
    sig = sigmas if sigmas is not None else ps.config_sigmas()
    engine_calls = []

    def engine_forward(model, kwargs, step):
        engine_calls.append(step)
        rows = kwargs["x"][0].index_select(0, kwargs["img_pos_info"]["position_ids"])
        return torch.cos(rows), rows.new_empty((0, 32))

    out = loop_module.minimax_h3_image_denoise_loop(
        model=_EngineModel(),
        model_forward=engine_forward,
        positive=positive,
        initial_video_rows=torch.cat((anchors, noise)),
        keyframe_cond_rows=anchors if len(anchors) else None,
        sigmas=sig,
        device=torch.device("cpu"),
        **extra,
    )
    return out, engine_calls, (embedding, blocks, anchors, noise)


class _EngineModel:
    adaln_cache = None

    def __init__(self) -> None:
        self.plans = 0

    def prepare_adaln_plans(self, plans):
        self.plans += 1
        return None


def _install(mode="strict", denoiser=None, **kw):
    binding = si.H3ImageSGLangBinding(
        denoiser=(
            denoiser if denoiser is not None else (FakeDenoiser() if mode == "strict" else None)
        ),
        sampler=lambda: vs.ImageVelocitySampler(device="cpu"),
        mode=mode,
        keep_tensors=True,
        **kw,
    )
    return binding, si.install_h3_image_sglang(binding)


def _relax_text_width(monkeypatch):
    monkeypatch.setattr(si, "TEXT_WIDTH", WIDTH)


@pytest.mark.parametrize("refs", [[], [(4, 4)], [(2, 6), (4, 2)]], ids=["t2i", "edit1", "edit2"])
def test_strict_loop_equals_run_loop(monkeypatch, refs):
    _relax_text_width(monkeypatch)
    binding, handle = _install()
    try:
        out, engine_calls, (embedding, blocks, anchors, noise) = _run(binding, refs)
    finally:
        handle.remove()
    assert engine_calls == []  # SGLang's DiT never ran
    (req,) = binding.requests
    assert req.calls == list(range(6)) and req.done
    assert all(req.scheduler_equal) and len(req.scheduler_equal) == 6
    readback = req.readback()
    assert readback["six_calls_in_order"] and readback["heads"] == list(range(6))
    if refs:
        assert readback["reference_rows_fixed"] is True
    # replay: the stack's own loop from the same start rows and text
    start = ht.TrajectoryStart(
        req.tensors["start_rows"][None], embedding["hidden_states"][None], req.layout
    )
    replay = ht.run_loop(
        FakeDenoiser(), start, sampler=lambda: vs.ImageVelocitySampler(device="cpu")
    )
    assert ht.first_record_drift(req.records, replay.records[0]) is None
    assert vs._same_bits(out, replay.final_rows[0])
    assert vs._same_bits(req.tensors["final_rows"], out)


def test_layout_is_the_stack_layout(monkeypatch):
    _relax_text_width(monkeypatch)
    binding, handle = _install()
    try:
        _run(binding, [(2, 6), (4, 2)], target=(6, 4))
    finally:
        handle.remove()
    (req,) = binding.requests
    tags = req.tensors["text_token_tags"]
    expect = pl.build_layout(tags, [(2, 6), (4, 2)], (6, 4))
    assert pl.layout_digest(req.layout) == pl.layout_digest(expect)
    assert req.engine["padded_sequence_length"] > req.layout.sequence_length
    assert not req.engine.get("problems")


def test_observe_keeps_the_engine_and_records(monkeypatch):
    binding, handle = _install(mode="observe")
    try:
        out, engine_calls, _ = _run(binding, [(4, 4)])
    finally:
        handle.remove()
    assert engine_calls == list(range(6))
    (req,) = binding.requests
    assert req.readback()["case_id"] == "P/P"
    assert all(req.scheduler_equal)  # SGLang's update is the stack's update
    assert len(req.records) == 6


def test_remove_restores(monkeypatch):
    before = (getattr(loop_module, si.LOOP), getattr(denoising, si.BRANCH))
    _, handle = _install()
    assert getattr(loop_module, si.LOOP) is not before[0]
    handle.remove()
    assert (getattr(loop_module, si.LOOP), getattr(denoising, si.BRANCH)) == before


def test_refuses_another_sigma_grid(monkeypatch):
    _relax_text_width(monkeypatch)
    binding, handle = _install()
    sig = ps.config_sigmas()
    sig[3] = 0.7
    try:
        with pytest.raises(si.BindingRefused, match="sigma grid"):
            _run(binding, [], sigmas=sig)
    finally:
        handle.remove()


def test_observe_reads_back_another_update(monkeypatch):
    """A grid other than the sealed one: SGLang's update is not the stack's, step by step."""

    binding, handle = _install(mode="observe")
    sig = ps.config_sigmas()
    sig[3] = 0.7
    try:
        _run(binding, [], sigmas=sig)
    finally:
        handle.remove()
    (req,) = binding.requests
    assert req.engine["refusals"]
    assert req.scheduler_equal[:2] == [True, True] and not all(req.scheduler_equal)


def test_refuses_warmup_prewarm(monkeypatch):
    _relax_text_width(monkeypatch)
    binding, handle = _install()
    try:
        with pytest.raises(si.BindingRefused, match="prewarm"):
            _run(binding, [], adaln_sigmas=ps.config_sigmas())
    finally:
        handle.remove()


def test_refuses_refined_prompt_states():
    binding, handle = _install()  # TEXT_WIDTH stays 5120: the stand-in text is 16 wide
    try:
        with pytest.raises(si.BindingRefused, match="wide"):
            _run(binding, [])
    finally:
        handle.remove()


def test_refuses_a_layout_drift(monkeypatch):
    _relax_text_width(monkeypatch)
    binding, handle = _install()
    original = binding.branch_inputs

    def flipped(orig, embedding, ref_blocks, h, w):
        out = original(orig, embedding, ref_blocks, h, w)
        out.token_tags[TEXT] = 1  # first reference row tagged as text (I20)
        return out

    binding.branch_inputs = flipped  # type: ignore[method-assign]
    try:
        with pytest.raises(si.BindingRefused, match="token tags"):
            _run(binding, [(4, 4)])
    finally:
        handle.remove()


def test_refuses_a_loop_without_the_branch():
    binding, handle = _install()
    embedding, blocks, anchors, noise = _request([])
    positive = denoising._image_branch_inputs(embedding, blocks, 4, 6)
    binding._geometry = None
    try:
        with pytest.raises(si.BindingRefused, match="without _image_branch_inputs"):
            loop_module.minimax_h3_image_denoise_loop(
                model=_EngineModel(),
                positive=positive,
                initial_video_rows=noise,
                keyframe_cond_rows=None,
                sigmas=ps.config_sigmas(),
                device=torch.device("cpu"),
            )
    finally:
        handle.remove()


def test_version_gate(monkeypatch):
    monkeypatch.setattr(si, "sglang_commit", lambda: "0123456789ab")
    binding = si.H3ImageSGLangBinding(denoiser=FakeDenoiser(), sampler=vs.ImageVelocitySampler)
    with pytest.raises(si.BindingRefused, match="validated only on SGLang main"):
        si.install_h3_image_sglang(binding)
    monkeypatch.setattr(si, "sglang_commit", lambda: None)
    with pytest.raises(si.BindingRefused, match="not installed"):
        si.install_h3_image_sglang(binding)


@pytest.mark.parametrize(
    "args, needle",
    [
        ({"num_gpus": 2}, "2 GPUs"),
        ({"tp_size": 2}, "2 GPUs"),
        ({"ulysses_degree": 2}, "2 GPUs"),
        ({"enable_torch_compile": True}, "enable_torch_compile"),
        ({"enable_breakable_cuda_graph": True}, "enable_breakable_cuda_graph"),
        ({"cache_dit_config": {"x": 1}}, "cache_dit"),
        ({"quantization": "fp8"}, "quantization"),
        ({"lora_path": "x"}, "LoRA"),
        ({"warmup_mode": "server"}, "warmup"),
    ],
)
def test_server_args_refusals(args, needle):
    base = {"num_gpus": 1, "warmup_mode": "off"}
    reasons = si.server_args_refusals({**base, **args})
    assert any(needle in r for r in reasons), reasons
    assert si.server_args_refusals(base) == []
    binding = si.H3ImageSGLangBinding(denoiser=FakeDenoiser(), sampler=vs.ImageVelocitySampler)
    with pytest.raises(si.BindingRefused, match="cannot bind"):
        si.install_h3_image_sglang(binding, server_args={**base, **args})


def test_sampling_refusals():
    from types import SimpleNamespace

    assert si.sampling_refusals(SimpleNamespace(enable_spectrum=True))
    assert si.sampling_refusals(SimpleNamespace(sampling_params=SimpleNamespace(enable_teacache=1)))
    assert si.sampling_refusals(SimpleNamespace(is_warmup=True))
    assert si.sampling_refusals(SimpleNamespace(sampling_params=None)) == []


def test_model_refusals():
    class MiniMaxH3DiTModel(torch.nn.Module):
        pass

    model = MiniMaxH3DiTModel()
    model.final_layer = torch.nn.Module()
    model.final_layer._pdd_heads = None
    assert any("no fused PDD heads" in r for r in si.model_refusals(model))
    model.final_layer._pdd_heads = {
        "video_out.weight": torch.zeros(6, 48, 5376),
        "video_out.bias": torch.zeros(6, 48),
    }
    assert any("sharded" in r for r in si.model_refusals(model))
    assert any("not SGLang" in r for r in si.model_refusals(torch.nn.Linear(1, 1)))


def test_release_engine_dit():
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.LayerNorm(3))
    freed = si.release_engine_dit(model)
    assert freed == (4 * 3 + 3 + 3 + 3) * 4
    assert all(p.numel() == 0 and p.dtype == torch.float32 for p in model.parameters())
    model.to("cpu", torch.float32)  # SGLang's residency still moves the module


def test_strict_needs_a_denoiser():
    with pytest.raises(ValueError, match="denoiser"):
        si.H3ImageSGLangBinding(denoiser=None, sampler=vs.ImageVelocitySampler, mode="strict")
    with pytest.raises(ValueError, match="mode"):
        si.H3ImageSGLangBinding(denoiser=None, sampler=vs.ImageVelocitySampler, mode="audit")


def test_refuses_a_rollout_transition(monkeypatch):
    """The ``rollout=`` argument of sgl-project/sglang#51113 draws noise: refused, not run."""

    _relax_text_width(monkeypatch)
    binding, handle = _install()
    try:
        with pytest.raises(si.BindingRefused, match="rollout transition"):
            _run(binding, [], rollout=object())
    finally:
        handle.remove()


class _Heads:
    def __init__(self, sha: str) -> None:
        self.sha = sha

    def artifact(self):
        return {"heads": [{"weight_sha256": self.sha, "bias_sha256": self.sha}]}


def test_lazy_denoiser_and_head_check(monkeypatch):
    """The denoiser is built at the first loop; heads other than SGLang's are refused."""

    _relax_text_width(monkeypatch)
    built = []

    def factory():
        built.append(1)
        d = FakeDenoiser()
        d.heads = _Heads("ours")
        return d

    binding = si.H3ImageSGLangBinding(
        denoiser=None,
        denoiser_factory=factory,
        sampler=lambda: vs.ImageVelocitySampler(device="cpu"),
        engine_heads_sha256=si.heads_sha256(_Heads("ours")),
    )
    handle = si.install_h3_image_sglang(binding)
    try:
        assert built == []
        _run(binding, [])
        _run(binding, [], seed=1)
    finally:
        handle.remove()
    assert built == [1] and len(binding.requests) == 2
    binding = si.H3ImageSGLangBinding(
        denoiser=None,
        denoiser_factory=factory,
        sampler=lambda: vs.ImageVelocitySampler(device="cpu"),
        engine_heads_sha256=si.heads_sha256(_Heads("theirs")),
    )
    handle = si.install_h3_image_sglang(binding)
    try:
        with pytest.raises(si.BindingRefused, match="heads"):
            _run(binding, [])
    finally:
        handle.remove()


def _dit(with_heads: bool):
    class MiniMaxH3DiTModel(torch.nn.Module):
        pass

    model = MiniMaxH3DiTModel()
    model.final_layer = torch.nn.Module()
    model.final_layer._pdd_heads = None
    if with_heads:
        g = torch.Generator().manual_seed(3)
        model.final_layer._pdd_heads = {
            "video_out.weight": torch.randn(6, 96, 5376, generator=g),
            "video_out.bias": torch.randn(6, 96, generator=g),
        }
    return model


def test_heads_checked_at_the_first_loop(monkeypatch):
    """In a worker the pipeline attaches the fused heads after the DiT loads (deferred check)."""

    _relax_text_width(monkeypatch)
    model = _dit(with_heads=False)
    binding = si.H3ImageSGLangBinding(
        denoiser=FakeDenoiser(), sampler=lambda: vs.ImageVelocitySampler(device="cpu")
    )
    with pytest.raises(si.BindingRefused, match="no fused PDD heads"):
        si.install_h3_image_sglang(binding, model=model)
    handle = si.install_h3_image_sglang(binding, model=model, check_heads=False)
    try:
        with pytest.raises(si.BindingRefused, match="no fused PDD heads"):
            _run(binding, [])
        model.final_layer._pdd_heads = _dit(with_heads=True).final_layer._pdd_heads
        binding._current = None
        _run(binding, [])
    finally:
        handle.remove()
    expected = si.heads_sha256(si.engine_heads(model))
    assert binding.engine_heads_sha256 == expected
    assert handle.report()["engine_heads_sha256"] == expected


def test_strict_runs_outside_inference_mode(monkeypatch):
    """SGLang's stage runs under inference mode; the stack's denoiser is built and run outside."""

    _relax_text_width(monkeypatch)
    seen = []

    class Checked(FakeDenoiser):
        def __init__(self):
            super().__init__()
            seen.append(("build", torch.is_inference_mode_enabled()))
            self.weight = torch.ones(3)

        def __call__(self, inputs):
            seen.append(("call", torch.is_inference_mode_enabled()))
            assert not inputs.image_rows.is_inference() and not self.weight.is_inference()
            return super().__call__(inputs)

    binding = si.H3ImageSGLangBinding(
        denoiser=None,
        denoiser_factory=Checked,
        sampler=lambda: vs.ImageVelocitySampler(device="cpu"),
    )
    handle = si.install_h3_image_sglang(binding)
    try:
        with torch.inference_mode():
            _run(binding, [(4, 4)])
    finally:
        handle.remove()
    assert seen[0] == ("build", False) and all(not on for _, on in seen)
    assert binding.requests[0].done


def test_head_digest_is_bytes_only():
    """A sealed and an unsealed bank of the same bytes have one digest; other bytes do not."""

    from rl_engine.models.minimax_h3_image import pdd_head as ph

    heads = _dit(with_heads=True).final_layer._pdd_heads
    a = ph.from_fused(heads, sealed=False)
    b = ph.from_fused({k: v.clone() for k, v in heads.items()}, sealed=False)
    assert si.heads_sha256(a) == si.heads_sha256(b)
    other = {k: v.clone() for k, v in heads.items()}
    other["video_out.bias"][5, 0] += 1
    assert si.heads_sha256(ph.from_fused(other, sealed=False)) != si.heads_sha256(a)
    assert len(si.released_heads_sha256()) == 64
