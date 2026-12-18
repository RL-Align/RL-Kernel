# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``h3_image_runtime_adapter_vllm`` (RFC #738): the strict image loop bound into vLLM-Omni.

A fake ``MiniMaxH3ImagePipeline`` reproduces the engine's loop as vLLM-Omni 6039984e lays it
out: packed rows ``[text | references | target | padding]``, row timesteps with the references
at 0.999 and text / padding at the step's timestep, ``transformer(pdd_step=step, **kwargs)`` and
the module-level ``_euler_target_step``. The transformer is a fixed CPU function of its inputs,
so every check is about the binding: the bound loop's step records equal
``h3_image_trajectory.run_loop`` from the same start, and what the stack would not reproduce is
refused. A vLLM-Omni-gated test packs the same request with the engine's own packer and loop.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_trajectory as ht

REF_GRIDS = [(4, 4), (2, 6)]
TARGET = (4, 6)
TEXT = 7
HIDDEN = 16
COND_T = 0.999
AUDIO_WIDTH = 32  # MINIMAX_H3_AUDIO_ROW_WIDTH


def _heads(seed: int = 0) -> ph.PDDHeads:
    g = torch.Generator().manual_seed(seed)
    w = [torch.randn(ph.HEAD_WIDTH, ph.HIDDEN, generator=g) * 1e-3 for _ in range(6)]
    b = [torch.randn(ph.HEAD_WIDTH, generator=g) * 1e-3 for _ in range(6)]
    return ph.PDDHeads(w, b, sealed=False)


class FakeStrict:
    """A deterministic function of the step inputs (rows, text, timesteps, positions, step)."""

    device = torch.device("cpu")
    bindings = {"velocity": {"rfc_row": "image_transformer_output_gather"}}

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, inputs):
        self.calls.append(inputs.step)
        layout = inputs.layout
        rows = inputs.image_rows
        t = inputs.unique_timesteps[inputs.timestep_indices[layout.image_indices]]
        pos = layout.position_ids[layout.image_indices].float().sum(-1)
        text = inputs.prompt_embeds.float().mean(dim=(1, 2))
        v = torch.tanh(0.5 * rows + t[None, :, None] + 0.01 * pos[None, :, None])
        return (v + text[:, None, None] + 0.1 * inputs.step).float()


def _layout(text_tags: torch.Tensor, grids=REF_GRIDS, target=TARGET) -> pl.PackedLayout:
    return pl.build_layout(text_tags, grids, target)


def _text_tags() -> torch.Tensor:
    return torch.tensor([1, 1, 0, 0, 0, 1, 1])


def _run_sigmas() -> list[float]:
    """``minimax_h3_image_run_sigmas`` of the released grid (FP32 round trip)."""

    grid = ps.config_sigmas()
    t = torch.tensor([1.0 - s for s in grid[:-1]], dtype=torch.float32)
    return torch.cat((1.0 - t, torch.zeros(1))).tolist()


def _engine_euler(rows, velocity, n_cond, delta):
    target = rows[n_cond:]
    target.copy_(target + delta * velocity[n_cond:].float())


class MiniMaxH3DiTModel(torch.nn.Module):
    """Stands in for the engine DiT: its forward, its fused heads and a RoPE buffer."""

    def __init__(self, heads: ph.PDDHeads) -> None:
        super().__init__()
        self.final_layer = types.SimpleNamespace(fused_pdd_heads=heads.fused_state_dict())
        self.rope = torch.nn.Module()
        self.rope.register_buffer("freqs", torch.ones(3))
        self.proj = torch.nn.Linear(4, 4)
        self.engine_calls = 0

    def forward(self, *, pdd_step=None, **kwargs):
        self.engine_calls += 1
        x = kwargs["x"][0].index_select(0, kwargs["img_pos_info"]["position_ids"])
        return torch.tanh(x) * 0.25, x.new_zeros((0, AUDIO_WIDTH))


def _make_module():
    module = types.ModuleType("fake_vllm_image_pipeline")
    module._euler_target_step = _engine_euler

    class MiniMaxH3ImagePipeline:
        num_steps = 6

        def __init__(self, heads: ph.PDDHeads, *, perturb=None) -> None:
            self.transformer = MiniMaxH3DiTModel(heads)
            self.perturb = perturb or {}

        def kwargs(self, layout, rows, embeds, step, seq_len):
            used = layout.sequence_length
            x = torch.zeros(1, seq_len, 96)
            x[0, layout.image_indices] = rows
            t = 1.0 - _run_sigmas()[step]
            timesteps = torch.full((seq_len,), float(t), dtype=torch.float32)
            timesteps[layout.image_indices[: layout.num_reference_rows]] = COND_T
            unique, inverse = torch.unique(timesteps, sorted=True, return_inverse=True)
            tags = torch.full((seq_len,), io.PAD_TAG, dtype=torch.long)
            tags[:used] = layout.token_tags
            positions = torch.zeros(1, seq_len, 3, dtype=torch.float64)
            positions[0, :used] = layout.position_ids
            update = torch.arange(layout.image_indices.numel()) >= layout.num_reference_rows
            cu = torch.tensor([0, used, seq_len] if seq_len > used else [0, used])
            out = {
                "x": x,
                "audio_x": torch.zeros(1, seq_len, AUDIO_WIDTH),
                "img_position_ids": positions,
                "unique_timesteps": unique,
                "inverse_indices": inverse,
                "update_mask": update,
                "token_tags": tags,
                "skip_mask_out_condition": True,
                "prompt_embeds": embeds,
                "img_pos_info": {"position_ids": layout.image_indices},
                "audio_pos_info": {"position_ids": torch.zeros(0, dtype=torch.long)},
                "text_pos_info": {"position_ids": layout.text_indices},
                "img_pos_for_infer_output_info": {"position_ids": layout.image_indices},
                "packed_seq_params": {"cu_seqlens_q": cu, "max_seqlen_q": used, "num_requests": 1},
                "refiner_packed_seq_params": {"cu_seqlens_q": torch.tensor([0, TEXT, TEXT])},
            }
            for key, fn in self.perturb.items():
                if key in out:
                    out[key] = fn(out[key], step)
            return out

        def _denoise(
            self, *, hidden, text_tags, grids, anchors, target_noise, latent_h, latent_w, num_steps
        ):
            layout = _layout(text_tags, grids, (latent_h, latent_w))
            n_cond = int(anchors.shape[0])
            rows = torch.cat((anchors, target_noise), dim=0)
            sig = torch.tensor(_run_sigmas(), dtype=torch.float32)
            deltas = sig[:-1] - sig[1:]
            seq_len = ((layout.sequence_length + 15) // 16) * 16 + 16
            for step in range(num_steps):
                kw = self.kwargs(layout, rows, hidden, step, seq_len)
                velocity, _ = self.transformer(pdd_step=self.perturb.get("pdd_step", step), **kw)
                module._euler_target_step(rows, velocity, n_cond, deltas[step])
            return rows[n_cond:]

    MiniMaxH3ImagePipeline.__module__ = module.__name__
    module.MiniMaxH3ImagePipeline = MiniMaxH3ImagePipeline
    return module


@pytest.fixture
def engine():
    module = _make_module()
    sys.modules[module.__name__] = module
    yield module
    sys.modules.pop(module.__name__, None)


def _request(seed: int = 0, grids=REF_GRIDS) -> dict:
    g = torch.Generator().manual_seed(seed)
    n_ref = sum(h * w // 4 for h, w in grids)
    return {
        "hidden": torch.randn(TEXT, HIDDEN, generator=g).to(torch.bfloat16),
        "text_tags": _text_tags(),
        "grids": list(grids),
        "anchors": torch.randn(n_ref, 96, generator=g),
        "target_noise": torch.randn(TARGET[0] * TARGET[1] // 4, 96, generator=g),
        "latent_h": TARGET[0],
        "latent_w": TARGET[1],
        "num_steps": 6,
    }


def _sampler() -> vs.ImageVelocitySampler:
    return vs.ImageVelocitySampler(device="cpu")


def _bind(engine, *, mode="strict", perturb=None, keep_steps=True):
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads, perturb=perturb)
    strict = FakeStrict()
    binding = io.H3ImageOmniBinding(
        strict, heads, _sampler, mode=mode, keep_tensors=True, keep_steps=keep_steps
    )
    handle = io.install_h3_image_omni(pipeline, binding)
    return pipeline, strict, binding, handle


@pytest.mark.parametrize("grids", [REF_GRIDS, []], ids=["edit", "t2i"])
def test_bound_loop_equals_run_loop(engine, grids):
    pipeline, strict, binding, handle = _bind(engine)
    req = _request(grids=grids)
    out = pipeline._denoise(**req)
    record = binding.requests[0]
    assert record.calls == list(range(6)) and strict.calls == list(range(6))
    assert pipeline.transformer.engine_calls == 0  # the engine DiT never ran
    assert record.mismatches == []
    layout = io.request_layout(req["text_tags"], grids, *TARGET)
    start = ht.TrajectoryStart(record.start_rows[None], record.prompt_embeds[None], layout)
    loop = ht.run_loop(FakeStrict(), start, sampler=_sampler)
    assert ht.first_record_drift(loop.records[0], record.records) is None
    assert torch.equal(loop.final_rows[0], record.final_rows)
    r = layout.num_reference_rows
    assert torch.equal(out, record.final_rows[r:])
    assert record.reference_rows_fixed is (True if grids else None)
    rb = binding.readback()["requests"][0]
    assert rb["six_in_order"] and [h["head"] for h in rb["heads"]] == list(range(6))
    assert rb["layout"]["num_reference_rows"] == r
    handle.remove()
    assert "forward" not in pipeline.transformer.__dict__
    assert "_denoise" not in pipeline.__dict__
    assert engine._euler_target_step is _engine_euler


def test_observe_records_engine_dit(engine):
    pipeline, strict, binding, handle = _bind(engine, mode="observe")
    pipeline._denoise(**_request())
    assert strict.calls == [] and pipeline.transformer.engine_calls == 6
    record = binding.requests[0]
    assert record.calls == list(range(6)) and record.reference_rows_fixed is True
    # the strict rollout of the same request differs only where the model differs
    handle.remove()
    p2, _, b2, h2 = _bind(engine)
    p2._denoise(**_request())
    theirs, ours = record.records, b2.requests[0].records
    assert [{k: s[k] for k in ht.SCHEDULE_KEYS} for s in theirs] == [
        {k: s[k] for k in ht.SCHEDULE_KEYS} for s in ours
    ]
    assert ht.first_record_drift(theirs, ours)["field"] == "velocity_sha256"
    h2.remove()


def test_batch_and_repeat_invariance(engine):
    pipeline, _, binding, handle = _bind(engine)
    pipeline._denoise(**_request(0))
    pipeline._denoise(**_request(1))
    pipeline._denoise(**_request(0))
    a, b, c = binding.requests
    assert ht.first_record_drift(a.records, c.records) is None
    assert ht.first_record_drift(a.records, b.records) is not None
    handle.remove()


def _flip_text_tag(tags, step):
    tags = tags.clone()
    tags[0] = 1 - tags[0]
    return tags


def _shift_position(pos, step):
    pos = pos.clone()
    pos[0, TEXT + 3, 1] += 1e-9
    return pos


def _shift_reference_timestep(unique, step):
    return torch.where(unique == torch.tensor(COND_T), torch.tensor(0.998), unique)


@pytest.mark.parametrize(
    "key,fn,field",
    [
        ("token_tags", _flip_text_tag, "token_tags"),
        ("img_position_ids", _shift_position, "position_ids"),
        ("unique_timesteps", _shift_reference_timestep, "row_timesteps"),
    ],
)
def test_engine_rows_must_be_the_stack_layout(engine, key, fn, field):
    pipeline, _, _, handle = _bind(engine, perturb={key: fn})
    with pytest.raises(io.BindingRefused, match=field):
        pipeline._denoise(**_request())
    handle.remove()
    # observe mode records the same mismatch and keeps going
    pipeline, _, binding, handle = _bind(engine, mode="observe", perturb={key: fn})
    pipeline._denoise(**_request())
    assert {m["field"] for m in binding.requests[0].mismatches} == {field}
    handle.remove()


def test_pdd_step_is_the_loop_position(engine):
    pipeline, _, _, handle = _bind(engine, perturb={"pdd_step": 0})
    with pytest.raises(io.BindingRefused, match="PDD head 0"):
        pipeline._denoise(**_request())
    handle.remove()


def test_refusals(engine):
    pipeline, _, binding, handle = _bind(engine)
    layout = _layout(_text_tags())
    rows = torch.zeros(layout.image_indices.numel(), 96)
    kw = pipeline.kwargs(layout, rows, torch.zeros(TEXT, HIDDEN), 0, layout.sequence_length)
    with pytest.raises(io.BindingRefused, match="outside the image loop"):
        pipeline.transformer(pdd_step=0, **kw)
    binding._current = io.RequestRecord(
        layout, ps.row_timestep_plan(layout), _sampler(), 6, _text_tags()
    )
    for key, value, match in (
        ("packed_seq_params", {**kw["packed_seq_params"], "num_requests": 2}, "one image request"),
        ("audio_pos_info", {"position_ids": torch.tensor([3])}, "audio"),
        ("reference_kv_state", object(), "reference-KV"),
    ):
        with pytest.raises(io.BindingRefused, match=match):
            pipeline.transformer(pdd_step=0, **{**kw, key: value})
    with pytest.raises(TypeError, match="unknown"):
        pipeline.transformer(pdd_step=0, **{**kw, "cache_dit": 1})
    with pytest.raises(io.BindingRefused, match="an int"):
        pipeline.transformer(pdd_step=torch.tensor(0), **kw)
    binding._current = None
    with pytest.raises(io.BindingRefused, match="all 6 PDD steps"):
        pipeline._denoise(**{**_request(), "num_steps": 3})
    handle.remove()


def test_sigma_interval_is_the_grid(engine):
    pipeline, _, _, handle = _bind(engine)

    original = pipeline._denoise

    def denoise(**kw):
        engine_step = engine._euler_target_step

        def step(rows, velocity, n_cond, delta):
            engine_step(rows, velocity, n_cond, delta + 1e-7)

        engine._euler_target_step = step
        try:
            return original(**kw)
        finally:
            engine._euler_target_step = engine_step

    with pytest.raises(io.BindingRefused, match="sigma interval"):
        denoise(**_request())
    handle.remove()


def test_reference_rows_are_never_written(engine):
    pipeline, _, binding, handle = _bind(engine, mode="observe")

    def all_rows(rows, velocity, n_cond, delta):
        rows.copy_(rows + delta * velocity.float())

    binding.engine_step = all_rows
    pipeline._denoise(**_request())
    assert binding.requests[0].reference_rows_fixed is False
    handle.remove()


def test_install_refusals(engine):
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    binding = io.H3ImageOmniBinding(FakeStrict(), heads, _sampler)
    pipeline.transformer.forward = lambda **kw: None
    with pytest.raises(RuntimeError, match="already replaced"):
        io.install_h3_image_omni(pipeline, binding)
    other = types.SimpleNamespace(transformer=None)
    assert io.check_engine_pipeline(other)
    config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=2, ulysses_degree=2, ring_degree=1, data_parallel_size=1
        ),
        cache_backend="tea_cache",
        quantization_config=None,
        lora_path=None,
    )
    reasons = io.check_engine_config(config, world=2)
    assert any("!= grid world 2" in r for r in reasons) and any("cache" in r for r in reasons)
    assert io.check_engine_config(config, world=4)[0].startswith("cache")


def test_release_keeps_the_rope(engine):
    pipeline, _, _, handle = _bind(engine)
    freed = io.release_engine_dit(pipeline.transformer)
    assert freed == ENGINE_DIT_BYTES
    assert pipeline.transformer.proj.weight.is_meta
    assert not pipeline.transformer.rope.freqs.is_meta
    handle.remove()


ENGINE_DIT_BYTES = 4 * 4 * 4 + 4 * 4  # the fake DiT's proj (the RoPE buffer is kept)


def test_release_first_then_bind(engine):
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    released = io.release_engine_dit_first(pipeline)
    assert released.nbytes == ENGINE_DIT_BYTES
    assert pipeline.transformer.proj.weight.is_meta
    assert not pipeline.transformer.rope.freqs.is_meta
    gone = MiniMaxH3DiTModel(heads)
    gone.final_layer.fused_pdd_heads = {
        k: v.to("meta") for k, v in gone.final_layer.fused_pdd_heads.items()
    }
    with pytest.raises(io.BindingRefused, match="were released"):
        io.engine_heads(gone, sealed=False)  # a released bank is never read as the engine's
    binding = io.H3ImageOmniBinding(FakeStrict(), heads, _sampler, keep_tensors=True)
    handle = io.install_h3_image_omni(pipeline, binding, released=released)
    assert handle.released == ENGINE_DIT_BYTES
    assert handle.engine_heads_sha256 == heads.artifact()["sha256"]
    assert handle.report()["engine_heads_equal"] is True
    req = _request()
    pipeline._denoise(**req)
    record = binding.requests[0]
    assert pipeline.transformer.engine_calls == 0 and record.mismatches == []
    layout = io.request_layout(req["text_tags"], req["grids"], *TARGET)
    start = ht.TrajectoryStart(record.start_rows[None], record.prompt_embeds[None], layout)
    loop = ht.run_loop(FakeStrict(), start, sampler=_sampler)
    assert ht.first_record_drift(loop.records[0], record.records) is None
    assert torch.equal(loop.final_rows[0], record.final_rows)
    with pytest.raises(RuntimeError, match="restart the engine"):
        handle.remove()


def test_release_first_refusals(engine):
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    other = engine.MiniMaxH3ImagePipeline(heads)
    released = io.release_engine_dit_first(pipeline)
    strict = io.H3ImageOmniBinding(FakeStrict(), heads, _sampler)
    observe = io.H3ImageOmniBinding(None, heads, _sampler, mode="observe")
    for binding, kw, why in (
        (observe, {}, "only the strict loop"),
        (strict, {"release_weights": True}, "already released"),
    ):
        with pytest.raises(RuntimeError, match=why):
            io.install_h3_image_omni(pipeline, binding, released=released, **kw)
    with pytest.raises(RuntimeError, match="not this pipeline"):
        io.install_h3_image_omni(other, strict, released=released)
    for p in (pipeline, other):  # nothing was bound
        assert "forward" not in p.transformer.__dict__ and "_denoise" not in p.__dict__
    assert engine._euler_target_step is _engine_euler
    assert not other.transformer.proj.weight.is_meta
    with pytest.raises(RuntimeError, match="cannot release"):
        io.release_engine_dit_first(types.SimpleNamespace(transformer=None))


def _cpu_worker(monkeypatch):
    """The worker names ``cuda:<current device>`` for the strict load; the fake load ignores it."""

    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return wk


@pytest.mark.parametrize("release", [True, False], ids=["release", "keep"])
def test_worker_releases_the_engine_dit_before_the_strict_load(
    engine, monkeypatch, tmp_path, release
):
    wk = _cpu_worker(monkeypatch)
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    seen = []

    def load_strict(transformer_dir, device):
        seen.append(pipeline.transformer.proj.weight.is_meta)
        return FakeStrict(), heads

    monkeypatch.setattr(wk, "load_strict", load_strict)
    monkeypatch.setattr(wk, "weights_digest", lambda strict: "w")
    monkeypatch.setattr(wk, "triton_sampler", _sampler)
    ext = wk.H3ImageOmniWorkerExtension()
    ext.model_runner = types.SimpleNamespace(pipeline=pipeline)
    (info,) = ext.rlk_h3_image_install(str(tmp_path), release_weights=release)
    assert seen == [release]  # the engine DiT is already freed when the strict weights load
    assert info["engine_heads_sha256"] == heads.artifact()["sha256"]
    assert pipeline.transformer.proj.weight.is_meta is release
    assert ext._handle().released == (ENGINE_DIT_BYTES if release else 0)
    pipeline._denoise(**_request())
    assert pipeline.transformer.engine_calls == 0
    assert ext._handle().binding.requests[0].calls == list(range(6))


def test_worker_refuses_before_releasing(engine, monkeypatch, tmp_path):
    wk = _cpu_worker(monkeypatch)
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    ext = wk.H3ImageOmniWorkerExtension()
    ext.model_runner = types.SimpleNamespace(pipeline=pipeline)
    with pytest.raises(RuntimeError, match="not a directory"):
        ext.rlk_h3_image_install(str(tmp_path / "missing"), release_weights=True)
    assert not pipeline.transformer.proj.weight.is_meta  # refused before anything was freed

    def broken(transformer_dir, device):
        raise OSError("unreadable shard")

    monkeypatch.setattr(wk, "load_strict", broken)
    with pytest.raises(RuntimeError, match="restart the engine"):
        ext.rlk_h3_image_install(str(tmp_path), release_weights=True)
    assert ext._rlk_h3_image is None


def test_engine_heads_readback(engine):
    heads = _heads(3)
    model = MiniMaxH3DiTModel(heads)
    read = io.engine_heads(model, sealed=False)
    assert read.digests == heads.digests
    with pytest.raises(ph.HeadArtifactError):
        io.engine_heads(model)  # synthetic heads are not the released ones


# --- against the pinned engine --------------------------------------------------------------------


def test_engine_packer_matches_the_stack_layout():
    """vLLM-Omni's own packer and timestep fill give the stack's rows (when it is installed)."""

    pytest.importorskip("vllm_omni")
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as pim
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_ROW_WIDTH,
        MiniMaxH3DenoiseBranch,
    )
    from vllm_omni.diffusion.models.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    text_tags = _text_tags()
    layout = _layout(text_tags)
    blocks = [{"kind": "image", "latent_h": h, "latent_w": w} for h, w in REF_GRIDS]
    used = TEXT + TARGET[0] * TARGET[1] // 4 + sum(h * w // 4 for h, w in REF_GRIDS)
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=TEXT,
        latent_t=1,
        latent_h=TARGET[0],
        latent_w=TARGET[1],
        audio_t=0,
        ref_blocks=blocks,
        seq_len=pim._image_packed_seq_len(used),
    )
    tags = packed["token_tags"].clone()
    tags[packed["text_pos"].view(-1)] = text_tags
    branch = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(TEXT, HIDDEN),
        token_tags=tags,
        device=torch.device("cpu"),
    )
    sigmas = pim.minimax_h3_image_run_sigmas(pim.minimax_h3_image_pdd_grid(_pdd_config()))
    plan = ps.row_timestep_plan(layout)
    rows = torch.zeros(layout.image_indices.numel(), 96)
    for step in range(6):
        kw = branch.forward_kwargs(
            video_rows=rows,
            audio_rows=torch.zeros(0, MINIMAX_H3_AUDIO_ROW_WIDTH),
            t_video=1.0 - sigmas[step],
            t_audio=1.0 - sigmas[step],
            imgvid_cond_timestep=COND_T,
            audio_ref_cond_timestep=1.0,
        )
        assert io.layout_mismatches(io.engine_rows(kw), layout, plan[step]) == []


def _pdd_config() -> dict:
    grid = ps.config_sigmas()
    return {"sigmas": grid, "num_inference_steps": len(grid) - 1}


@pytest.mark.parametrize(
    "kw,why",
    [
        ({"attention": "sdpa"}, "attention 'sdpa' is not one of"),
        ({"attention": "fa4", "cp": 1, "cp_mode": "ring"}, None),
    ],
    ids=["unknown", "fa4-one-gpu"],
)
def test_worker_checks_the_attention_before_releasing(engine, monkeypatch, tmp_path, kw, why):
    """An attention the actor grid cannot run is refused; FA4 resolves before any release."""

    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention

    wk = _cpu_worker(monkeypatch)
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    ext = wk.H3ImageOmniWorkerExtension()
    ext.model_runner = types.SimpleNamespace(pipeline=pipeline)

    def unavailable():
        raise RuntimeError("FA4 unavailable here")

    monkeypatch.setattr(fa4_attention, "core", unavailable)
    with pytest.raises(RuntimeError, match=why or "FA4 unavailable here"):
        ext.rlk_h3_image_install(str(tmp_path), release_weights=True, **kw)
    assert not pipeline.transformer.proj.weight.is_meta  # refused before anything was freed
    assert ext._rlk_h3_image is None


@pytest.mark.parametrize(
    "attention,cp_mode", [("fa4", "ulysses"), ("h3_full", "ring")], ids=["fa4", "h3_full"]
)
def test_worker_grid_on_one_cp_rank(engine, monkeypatch, tmp_path, attention, cp_mode):
    """DiT TP 2 without CP (the recipe's rollout): FA4's grid gets ``cp_mode="ulysses"``, since
    ``make_grid`` refuses FA4 with the ring and one CP rank exchanges nothing; ``h3_full`` keeps the
    default."""

    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention
    from rl_engine.validation.models import h3_image_parallel as hp
    from rl_engine.validation.models import h3_tp

    wk = _cpu_worker(monkeypatch)
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    grids = []

    def make_grid(tp, cp, **kw):
        grids.append((tp, cp, kw["attention"], kw["cp_mode"]))
        return "grid"

    def gather(replies, mine, group=None):
        replies[:] = [mine] * len(replies)

    monkeypatch.setattr(wk, "_world", lambda: (None, 0, 2))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(fa4_attention, "core", lambda: None)
    monkeypatch.setattr(h3_tp, "make_grid", make_grid)
    monkeypatch.setattr(hp, "ParallelImageTransformer", lambda strict, grid, sp: strict)
    monkeypatch.setattr(wk, "load_strict", lambda transformer_dir, device: (FakeStrict(), heads))
    monkeypatch.setattr(wk, "weights_digest", lambda strict: "w")
    monkeypatch.setattr(wk, "triton_sampler", _sampler)
    ext = wk.H3ImageOmniWorkerExtension()
    ext.model_runner = types.SimpleNamespace(pipeline=pipeline)
    ext.rlk_h3_image_install(str(tmp_path), attention=attention)
    assert grids == [(2, 1, attention, cp_mode)]


def test_worker_refuses_fa4_with_the_ring(engine, monkeypatch, tmp_path):
    wk = _cpu_worker(monkeypatch)
    heads = _heads()
    pipeline = engine.MiniMaxH3ImagePipeline(heads)
    ext = wk.H3ImageOmniWorkerExtension()
    ext.model_runner = types.SimpleNamespace(pipeline=pipeline)
    with pytest.raises(RuntimeError, match="'fa4' runs with cp_mode 'ulysses'"):
        ext.rlk_h3_image_install(
            str(tmp_path), attention="fa4", cp=2, cp_mode="ring", release_weights=True
        )
    assert not pipeline.transformer.proj.weight.is_meta
