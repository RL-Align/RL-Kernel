# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``final_e2e_h3_image_cuda`` (RFC #738): the e2e contract, arms, bundle, timing and gate.

CPU only. A toy transformer with the strict call interface runs the real ``run_loop`` on tiny
T2I and edit layouts; its records stand in for the arms of three runtimes. The released-weight
runs are ``tools/validation/models/h3_image_final_e2e.py``. Pins:

* the contract is sealed and the tool's fixtures are its fixtures;
* the R bundle round-trips, verifies every tensor and refuses a changed byte or seal;
* an injection is refused for another request (tags, grids) or a lossy cast;
* the vLLM-Omni hooks replace the engine's text states and start rows only for an armed R
  request, time every bucket and leave the adapter's points inside;
* the SGLang loop injection replaces text states, start rows and anchors, and refuses another
  geometry; the plugin's dist-info is discoverable as an entry point;
* the pinned scheduler as a sampler is the stack's update bit for bit, on the stack's grid;
* the gate passes a consistent run and fails, naming the place, on each of: a missing bucket,
  a non-finite metric, five calls, a failed arm, mismatched inputs, an R/R that differs across
  runtimes, a P/R without its replay, a repeat that differs; the seal refuses any change;
* the strict transformer for ``h3_full`` is the bare one and for ``fa4`` the ``Grid(1, 1)``
  wrapper with its heads and name; the SGLang worker builds it from its environment switch and
  reports it; the tool takes ``--attention`` on the four strict stages, a replay runs its arm's
  attention and refuses another; the gate wants one attention over strict arms and replays,
  and reads a record from before the field as ``h3_full``.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import importlib.metadata
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch

from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_e2e as e2e
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_training as htr
from rl_engine.validation.models import h3_image_trajectory as ht

ROOT = Path(__file__).resolve().parents[3]
TEXT_ROWS = 9


class _Toy:
    def __init__(self, heads: ph.PDDHeads, scale: float = 1.0) -> None:
        self.heads = heads
        self.scale = scale
        self.device = torch.device("cpu")

    def __call__(self, inputs: hs.StepInputs, *, trace=None) -> torch.Tensor:
        head = self.heads.select(inputs.step)
        rows = inputs.image_rows.float()
        text = inputs.prompt_embeds.float()[:, :, : ph.HEAD_WIDTH].mean(1, keepdim=True)
        mix = rows @ head.weight[:, : ph.HEAD_WIDTH].t()
        return self.scale * (torch.tanh(rows) + mix + text + head.bias)


def _heads() -> ph.PDDHeads:
    g = torch.Generator().manual_seed(0)
    w = [torch.randn(ph.HEAD_WIDTH, ph.HIDDEN, generator=g) * 0.01 for _ in range(6)]
    b = [torch.randn(ph.HEAD_WIDTH, generator=g) * 0.01 for _ in range(6)]
    return ph.PDDHeads(w, b, sealed=False)


def _start(task: str, seed: int = 1) -> ht.TrajectoryStart:
    tags = torch.ones(TEXT_ROWS, dtype=torch.long)
    refs: list[tuple[int, int]] = []
    if task == "edit":
        tags[1:4] = 0
        refs = [(4, 4), (2, 6)]
    layout = pl.build_layout(tags, refs, (4, 6))
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(1, layout.image_indices.numel(), 96, generator=g)
    embeds = torch.randn(1, TEXT_ROWS, 5120, generator=g).to(torch.bfloat16)
    return ht.TrajectoryStart(rows, embeds, layout)


def _loop(task: str, seed: int = 1, scale: float = 1.0):
    toy = _Toy(_heads(), scale)
    start = _start(task, seed)
    loop = ht.run_loop(
        toy, start, sampler=lambda: vs.ImageVelocitySampler(device="cpu"), keep_inputs=True
    )
    return toy, start, loop


def _released_heads() -> list[dict]:
    return [
        {"head": i, "weight_sha256": w, "bias_sha256": b}
        for i, (w, b) in enumerate(ph.released_digests())
    ]


def _timing(**over) -> dict:
    timer = e2e.BucketTimer(cuda=False)
    for b in e2e.BUCKETS:
        if b == "transformer":
            for _ in range(6):
                timer.add(b, 0.5)
        else:
            timer.add(b, 0.1)
    split = e2e.timing_split(timer, request_total=5.0)
    split["buckets"].update(over)
    return split


def _arm(runtime, arm, fixture, task, repeat=0, seed=1, scale=1.0, bundle_digests=None):
    toy, start, loop = _loop(task, seed, scale)
    r = start.layout.num_reference_rows
    digests = e2e.start_digests(
        start.image_rows, start.prompt_embeds, start.layout.token_tags[start.layout.text_indices]
    )
    if bundle_digests is not None and arm in e2e.R_ARMS:
        digests = dict(bundle_digests)
    return e2e.arm_record(
        runtime=runtime,
        arm=arm,
        fixture=fixture,
        repeat=repeat,
        inputs={
            **digests,
            "num_reference_rows": r,
            "conditioned_reference_rows_sha256": (
                tj.tensor_digest(start.image_rows[:, :r]) if r else ""
            ),
        },
        step_records=loop.records[0],
        calls=loop.calls,
        heads=_released_heads(),
        final_rows_sha256=tj.tensor_digest(loop.final_rows[0]),
        decoded={"sha256": f"decoded-{seed}-{scale}", "size": [8, 8], "source": "toy"},
        timing=_timing(),
        provenance={"environment": {"runtime": runtime}},
    )


def _bundle_meta(task: str) -> dict:
    _, start, _ = _loop(task)
    d = e2e.start_digests(
        start.image_rows, start.prompt_embeds, start.layout.token_tags[start.layout.text_indices]
    )
    _, _, loop = _loop(task)
    return {
        "digests": d,
        "num_reference_rows": start.layout.num_reference_rows,
        "chain_final_latent_sha256": loop.records[0][-1]["latent_sha256"],
    }


def _run(changes=None):
    """Every arm of every runtime on a T2I and an edit fixture, consistent by construction.

    P and R inputs are the same tensors here (as on Diffusers, where the pinned preprocessing is
    byte-equal to the stack's); ``changes`` perturbs one arm.
    """

    changes = changes or {}
    fixtures = {"t2i": "t2i", "edit": "edit"}
    arms, bundles, replays = [], {}, {}
    for name, task in fixtures.items():
        bundles[name] = _bundle_meta(task)
        for rt in e2e.RUNTIMES:
            for arm in e2e.ARMS:
                for rep in (0, 1):
                    key = (rt, name, arm, rep)
                    kw = changes.get(key, {})
                    arms.append(
                        _arm(
                            rt, arm, name, task, rep, bundle_digests=bundles[name]["digests"], **kw
                        )
                    )
            if rt != "diffusers":
                for arm in e2e.STRICT_ARMS:
                    replays[f"{rt}/{name}/{arm}"] = {"equal": True}
    return arms, bundles, replays


# --- contract --------------------------------------------------------------------------------


def test_contract_is_sealed_and_names_the_fixtures():
    contract = e2e.load_contract(ROOT / e2e.CONTRACT)
    assert e2e.contract_fixtures(contract) == ["t2i_upscaled", "edit_two_refs"]
    assert contract["timing_buckets"] == list(e2e.BUCKETS)
    assert set(contract["arms"]) == set(e2e.ARMS)
    assert set(contract["runtimes"]) == set(e2e.RUNTIMES)


def test_contract_refuses_a_change(tmp_path):
    contract = json.loads((ROOT / e2e.CONTRACT).read_text())
    contract["fixtures"][0]["seed"] = 43
    path = tmp_path / "c.json"
    path.write_text(json.dumps(contract))
    with pytest.raises(e2e.E2EError, match="changed"):
        e2e.load_contract(path)


def test_arm_tag():
    assert [e2e.arm_tag(a) for a in e2e.ARMS] == ["P-P", "R-P", "P-R", "R-R"]
    with pytest.raises(e2e.E2EError):
        e2e.arm_tag("R/X")


# --- timing ----------------------------------------------------------------------------------


def test_timing_split_buckets_steady_and_net():
    timer = e2e.BucketTimer(cuda=False)
    timer.add("transformer", 3.0)
    for _ in range(5):
        timer.add("transformer", 1.0)
    timer.add("communication", 0.5)
    timer.note("communication", "profiler")
    split = e2e.timing_split(timer, request_total=9.0)
    assert split["buckets"]["transformer"] == 8.0
    assert split["transformer_steady"] == 1.0
    assert split["transformer_net"] == 7.5
    assert split["buckets"]["vae_decode"] is None
    assert e2e.missing_buckets(split) == [
        "text_encode",
        "vae_encode",
        "scheduler",
        "vae_decode",
        "output_resize",
    ]
    assert split["notes"] == {"communication": "profiler"}


def test_bucket_timer_times_calls_and_spans():
    timer = e2e.BucketTimer(cuda=False)
    assert timer("x", lambda a, b=0: a + b, 1, b=2) == 3
    with timer.span("y"):
        pass
    assert timer.summary()["x"]["calls"] == 1 and timer.summary()["y"]["calls"] == 1


def test_collective_seconds_counts_collective_kernels_only():
    class _Ev:
        def __init__(self, key, us):
            self.key, self.self_device_time_total = key, us

    class _Prof:
        def key_averages(self):
            return [
                _Ev("ncclDevKernel_AllGather_RING_LL(ncclDevComm*)", 2000.0),
                _Ev("void cross_device_reduce_1stage<float>", 500.0),
                _Ev("ampere_sgemm_128x64_nn", 9000.0),
            ]

    total, names = e2e.collective_seconds(_Prof())
    assert total == pytest.approx(0.0025)
    assert len(names) == 2 and not any("sgemm" in n for n in names)


def test_patched_restores_instance_attribute_or_none():
    class A:
        def f(self):
            return 1

    a = A()
    with e2e.patched(a, "f", lambda fn: lambda: fn() + 1):
        assert a.f() == 2
    assert "f" not in a.__dict__ and a.f() == 1
    a.f = lambda: 5
    with e2e.patched(a, "f", lambda fn: lambda: fn() * 2):
        assert a.f() == 10
    assert a.f() == 5
    mod = types.ModuleType("m")
    mod.g = lambda: 1
    with e2e.patched(mod, "g", lambda fn: lambda: 7):
        assert mod.g() == 7
    assert mod.g() == 1


def test_timed_callable_times_and_forwards_attributes():
    class D:
        heads = "bank"

        def __call__(self, x):
            return x + 1

    timer = e2e.BucketTimer(cuda=False)
    t = e2e.TimedCallable(D(), lambda: timer, "transformer")
    assert t(1) == 2 and t.heads == "bank"
    assert timer.summary()["transformer"]["calls"] == 1
    off = e2e.TimedCallable(D(), lambda: None, "transformer")
    assert off(1) == 2


# --- the R bundle ----------------------------------------------------------------------------


def _bundle(task: str) -> tuple[e2e.RBundle, ht.TrajectoryStart]:
    toy, start, loop = _loop(task)
    provider = htr.ImageTrainingProvider.from_loop(start, loop, toy.heads)
    chain = {
        "task": task,
        "artifact_sha256": "a" * 64,
        "inputs_sha256": "b" * 64,
        "final_latent_sha256": loop.records[0][-1]["latent_sha256"],
    }
    tags = start.layout.token_tags[start.layout.text_indices]
    return e2e.bundle_from_provider(provider, tags, fixture=f"{task}_fx", chain=chain), start


@pytest.mark.parametrize("task", ["t2i", "edit"])
def test_bundle_is_the_rollout_start_and_round_trips(tmp_path, task):
    bundle, start = _bundle(task)
    assert torch.equal(bundle.start_rows, start.image_rows[0])
    assert torch.equal(bundle.prompt_embeds, start.prompt_embeds[0])
    assert bundle.num_reference_rows == start.layout.num_reference_rows
    e2e.save_bundle(bundle, tmp_path)
    again = e2e.load_bundle(tmp_path, bundle.fixture)
    assert again.meta == bundle.meta
    assert all(torch.equal(again.tensors[k], bundle.tensors[k]) for k in e2e.START_KEYS)
    assert e2e.wait_for_bundle(tmp_path, bundle.fixture, timeout=1).meta == bundle.meta


def test_bundle_refuses_a_changed_byte_or_seal(tmp_path):
    from safetensors.torch import load_file, save_file

    bundle, _ = _bundle("edit")
    e2e.save_bundle(bundle, tmp_path)
    tensors = load_file(str(tmp_path / f"{bundle.fixture}.safetensors"))
    tensors["start_rows"][0, 0] = torch.nextafter(tensors["start_rows"][0, 0], torch.tensor(9.0))
    save_file(tensors, str(tmp_path / f"{bundle.fixture}.safetensors"))
    with pytest.raises(e2e.E2EError, match="start_rows"):
        e2e.load_bundle(tmp_path, bundle.fixture)
    e2e.save_bundle(bundle, tmp_path)
    meta = json.loads((tmp_path / f"{bundle.fixture}.json").read_text())
    meta["target_grid"] = [4, 8]
    (tmp_path / f"{bundle.fixture}.json").write_text(json.dumps(meta))
    with pytest.raises(e2e.E2EError, match="seal"):
        e2e.load_bundle(tmp_path, bundle.fixture)


def test_wait_for_bundle_times_out(tmp_path):
    with pytest.raises(e2e.E2EError, match="no R bundle"):
        e2e.wait_for_bundle(tmp_path, "nothing", timeout=0)


def test_exact_cast_and_injection_checks():
    x = torch.randn(3, 4).to(torch.bfloat16)
    assert e2e.exact_cast(x.float(), x, "s").dtype == torch.bfloat16
    with pytest.raises(e2e.E2EError, match="exactly"):
        e2e.exact_cast(torch.randn(3, 4), x, "s")
    with pytest.raises(e2e.E2EError, match="bundle"):
        e2e.exact_cast(torch.randn(3, 5), x, "s")
    bundle, start = _bundle("edit")
    tags = start.layout.token_tags[start.layout.text_indices]
    e2e.check_injection(
        bundle, text_tags=tags, reference_grids=[(4, 4), (2, 6)], target_grid=(4, 6)
    )
    flipped = tags.clone()
    flipped[2] = 1 - flipped[2]
    with pytest.raises(e2e.E2EError, match="text token tags"):
        e2e.check_injection(
            bundle, text_tags=flipped, reference_grids=[(4, 4), (2, 6)], target_grid=(4, 6)
        )
    with pytest.raises(e2e.E2EError, match="reference grids"):
        e2e.check_injection(
            bundle, text_tags=tags, reference_grids=[(2, 6), (4, 4)], target_grid=(4, 6)
        )


# --- vLLM-Omni hooks -------------------------------------------------------------------------


def _fake_vllm_pipeline(bundle: e2e.RBundle):
    """The call structure of vLLM-Omni's MiniMaxH3ImagePipeline.forward, on CPU tensors."""

    mod = types.ModuleType("fake_vllm_omni_h3_image")
    seen: dict = {}

    def _euler_target_step(rows, velocity, n_cond, delta):
        rows[n_cond:] += delta * velocity[n_cond:]

    mod._euler_target_step = _euler_target_step
    mod.minimax_h3_quantize_image = lambda px: (px * 255).clamp(0, 255).to(torch.uint8)
    mod.minimax_h3_resize_image_output = lambda px, w, h: px
    sys.modules[mod.__name__] = mod
    r = bundle.num_reference_rows
    grids = [tuple(g) for g in bundle.meta["reference_grids"]]
    lh, lw = bundle.meta["target_grid"]

    class Transformer:
        def forward(self, *, pdd_step, x):
            return x * 0 + 0.01 * (pdd_step + 1), None

        def __call__(self, **kw):
            return self.forward(**kw)

    class Vae:
        def decode_latent(self, latent, **kw):
            return latent.mean() * torch.ones(1, 3, 4, 4)

    class Pipeline:
        def __init__(self):
            self.transformer = Transformer()
            self.vae = Vae()

        def _encode_text(self, prompt, refs):
            return bundle.prompt_embeds.float().to(torch.bfloat16) * 0 + 1, bundle.text_token_tags

        def _encode_references(self, refs, grids, generator):
            return [torch.zeros(1, 96)]

        def _denoise(
            self, *, hidden, text_tags, grids, anchors, target_noise, latent_h, latent_w, num_steps
        ):
            seen.update(hidden=hidden, anchors=anchors, target=target_noise)
            rows = torch.cat([anchors, target_noise])
            for step in range(num_steps):
                v, _ = self.transformer(pdd_step=step, x=rows)
                mod._euler_target_step(rows, v, anchors.shape[0], torch.tensor(0.1))
            return rows[anchors.shape[0] :]

        def forward(self, request):
            self._encode_references([], grids, None)
            hidden, tags = self._encode_text("p", [])
            target = self._denoise(
                hidden=hidden,
                text_tags=tags,
                grids=grids,
                anchors=torch.full((r, 96), 7.0),
                target_noise=torch.full((lh * lw // 4, 96), 3.0),
                latent_h=lh,
                latent_w=lw,
                num_steps=6,
            )
            px = self.vae.decode_latent(target)
            return mod.minimax_h3_resize_image_output(mod.minimax_h3_quantize_image(px), 4, 4)

        def __call__(self, request):
            return self.forward(request)

    Pipeline.__module__ = mod.__name__
    return Pipeline(), seen


def test_vllm_hooks_inject_only_armed_r_requests_and_time_every_bucket(tmp_path, monkeypatch):
    from rl_engine.validation.models import h3_image_e2e_vllm as ev

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    bundle, _ = _bundle("edit")
    e2e.save_bundle(bundle, tmp_path)
    pipeline, seen = _fake_vllm_pipeline(bundle)
    state = ev.E2EOmniState(str(tmp_path), profile_comm=False, world=1)
    ev.install_e2e(pipeline, state)
    state.armed = {"fixture": bundle.fixture, "inject": False, "label": "P"}
    pipeline(None)
    assert float(seen["anchors"][0, 0]) == 7.0 and float(seen["target"][0, 0]) == 3.0
    state.armed = {"fixture": bundle.fixture, "inject": True, "label": "R"}
    pipeline(None)
    r = bundle.num_reference_rows
    assert torch.equal(seen["anchors"], bundle.start_rows[:r])
    assert torch.equal(seen["target"], bundle.start_rows[r:])
    assert torch.equal(seen["hidden"], bundle.prompt_embeds)
    first, second = state.requests
    assert first["injection"] is None and second["injection"]["bundle_sha256"]
    for rec in (first, second):
        assert e2e.missing_buckets(rec["timing"]) == []
        assert rec["timing"]["transformer_calls"] == 6
        assert rec["timing"]["detail"]["scheduler"]["calls"] == 6
    assert second["label"] == "R" and state.armed["inject"] is False


def test_vllm_hooks_turn_the_text_encoders_cudnn_sdpa_off(tmp_path):
    from rl_engine.validation.models import h3_image_e2e_vllm as ev

    bundle, _ = _bundle("edit")
    pipeline, _ = _fake_vllm_pipeline(bundle)
    state = ev.E2EOmniState(str(tmp_path), profile_comm=False, world=1)
    assert ev.text_encoder_cudnn_sdp(pipeline) is None  # nothing to switch without an encoder
    assert ev.install_e2e(pipeline, state)

    class Encoder:
        def __init__(self):
            self.cudnn_sdp = True  # what MiniMaxH3ImagePipeline sets by default

    pipeline, _ = _fake_vllm_pipeline(bundle)
    pipeline.text_encoder = Encoder()
    assert ev.text_encoder_cudnn_sdp(pipeline) is True
    restore = ev.install_e2e(pipeline, ev.E2EOmniState(str(tmp_path), False, 1))
    assert ev.text_encoder_cudnn_sdp(pipeline) is False
    (entry,) = [e for e in restore if e[0] is pipeline.text_encoder]
    assert entry[1:] == ("cudnn_sdp", True)  # restored to the engine's own value


def test_vllm_injection_refuses_another_request(tmp_path, monkeypatch):
    from rl_engine.validation.models import h3_image_e2e_vllm as ev

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    bundle, _ = _bundle("edit")
    other, _ = _bundle("t2i")
    e2e.save_bundle(other, tmp_path)
    pipeline, _ = _fake_vllm_pipeline(bundle)
    state = ev.E2EOmniState(str(tmp_path), profile_comm=False, world=1)
    ev.install_e2e(pipeline, state)
    state.armed = {"fixture": other.fixture, "inject": True, "label": "R"}
    with pytest.raises(e2e.E2EError, match="not the bundle's"):
        pipeline(None)
    assert state.current is None and not state.requests


# --- SGLang hooks ----------------------------------------------------------------------------


@dataclasses.dataclass
class _Positive:
    packed: dict
    text_embeddings: torch.Tensor
    token_tags: torch.Tensor


@dataclasses.dataclass
class _Geometry:
    text_len: int
    reference_grids: tuple
    target_grid: tuple


def _sglang_kwargs(bundle: e2e.RBundle):
    r = bundle.num_reference_rows
    tags = bundle.text_token_tags
    n_text = tags.numel()
    n_image = bundle.start_rows.shape[0]
    padded = torch.zeros(n_text + n_image + 7, dtype=torch.long)
    padded[:n_text] = tags
    positive = _Positive(
        packed={"text_pos": {"position_ids": torch.arange(n_text)}},
        text_embeddings=torch.zeros_like(bundle.prompt_embeds),
        token_tags=padded,
    )
    return {
        "positive": positive,
        "initial_video_rows": torch.full_like(bundle.start_rows, 5.0),
        "keyframe_cond_rows": torch.full((r, 96), 6.0) if r else torch.empty(0, 96),
        "model_forward": None,
    }


def test_sglang_loop_injection(tmp_path):
    pytest.importorskip("rl_engine.integrations.engines.rollout.sglang.h3_image")
    from rl_engine.validation.models import h3_image_e2e_sglang as es

    bundle, _ = _bundle("edit")
    e2e.save_bundle(bundle, tmp_path)
    s = es.E2ESGLangState(tmp_path / "e2e", tmp_path)
    s.current = {"fixture": bundle.fixture, "inject": True, "label": "R"}
    geometry = _Geometry(9, ((4, 4), (2, 6)), (4, 6))
    kw = _sglang_kwargs(bundle)
    out = es.inject_loop_kwargs(s, kw, geometry)
    r = bundle.num_reference_rows
    assert torch.equal(out["initial_video_rows"], bundle.start_rows)
    assert torch.equal(out["keyframe_cond_rows"], bundle.start_rows[:r])
    assert torch.equal(out["positive"].text_embeddings, bundle.prompt_embeds)
    assert out["positive"].packed is kw["positive"].packed
    assert float(kw["initial_video_rows"][0, 0]) == 5.0  # the caller's kwargs are not changed
    assert s.current["injection"]["bundle_sha256"] == bundle.meta["bundle_sha256"]
    with pytest.raises(e2e.E2EError, match="target grid"):
        es.inject_loop_kwargs(s, _sglang_kwargs(bundle), _Geometry(9, ((4, 4), (2, 6)), (6, 4)))
    with pytest.raises(e2e.E2EError, match="geometry"):
        es.inject_loop_kwargs(s, _sglang_kwargs(bundle), None)


def test_sglang_request_record_and_entry_point(tmp_path, monkeypatch):
    from rl_engine.validation.models import h3_image_e2e_sglang as es

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    s = es.E2ESGLangState(tmp_path, None)
    (tmp_path / "next.json").write_text(json.dumps({"fixture": "f", "inject": False, "label": "L"}))
    s.begin()
    assert s.timer is not None
    s.timer.cuda = False
    for b in (
        "text_encode",
        "vae_encode",
        "transformer",
        "scheduler",
        "vae_decode",
        "output_resize",
    ):
        s.timer.add(b, 0.1)
    s.end()
    rec = json.loads((tmp_path / "e2e-request0.json").read_text())
    assert rec["label"] == "L" and e2e.missing_buckets(rec["timing"]) == []
    assert "derived" in rec["timing"]["notes"]["scheduler"]
    dist = es.write_dist_info(tmp_path / "dist")
    found = [
        ep
        for d in importlib.metadata.distributions(path=[str(dist.parent)])
        for ep in d.entry_points
        if ep.group == "sglang.multimodal_gen.plugins"
    ]
    assert [ep.value for ep in found] == [
        "rl_engine.validation.models.h3_image_e2e_sglang:register"
    ]
    monkeypatch.delenv(es.ENV_DIR, raising=False)
    assert es.register() is None  # inactive without the e2e directory


# --- the pinned scheduler --------------------------------------------------------------------


class _FakeScheduler:
    config = types.SimpleNamespace(euler_update_form="velocity")

    def set_timesteps(self, sigmas, device=None):
        self.sigmas = sigmas
        self.timesteps = 1.0 - sigmas[:-1]
        self.seen: list = []

    def step(self, v, t, rows, return_dict=False):
        self.seen.append(float(t))
        i = len(self.seen) - 1
        return (rows + (self.sigmas[i] - self.sigmas[i + 1]) * v,)


def _sample_sigmas() -> list[float]:
    return [float(s) for s in vs.ImageVelocitySampler(device="cpu").schedule.sigmas]


def test_pinned_sampler_steps_in_loop_order_on_the_stack_grid():
    sched = _FakeScheduler()
    sampler = e2e.pinned_sampler(sched, _sample_sigmas(), "cpu")
    rows = torch.randn(10, 96)
    for i in range(6):
        sampler.step(i, torch.randn(10, 96), rows, 3, pdd_head=i)
    assert sched.seen == [float(t) for t in sched.timesteps]
    assert e2e.pinned_grid_equal(sampler)
    assert sampler.op.backend_id == "diffusers:_FakeScheduler(euler_update_form=velocity)"


def test_pinned_diffusers_scheduler_equals_the_stack_update():
    diffusers = pytest.importorskip("diffusers")
    cls = getattr(diffusers, "MiniMaxH3Scheduler", None)
    if cls is None:
        pytest.skip("this Diffusers has no MiniMaxH3Scheduler")
    sched = cls(euler_update_form="velocity", shift_provided_sigmas=False)
    pinned = e2e.pinned_sampler(sched, _sample_sigmas(), "cpu")
    ours = vs.ImageVelocitySampler(device="cpu")
    g = torch.Generator().manual_seed(3)
    a = torch.randn(40, 96, generator=g)
    b = a.clone()
    for i in range(6):
        v = torch.randn(40, 96, generator=g)
        pinned.step(i, v, a, 8, pdd_head=i)
        ours.step(i, v, b, 8, pdd_head=i)
        assert vs._same_bits(a, b), f"step {i}"
    assert e2e.pinned_grid_equal(pinned)


# --- arm records, gate, seal -----------------------------------------------------------------


def test_step_tensors_from_rows_rehash_to_the_records():
    _, start, loop = _loop("edit")
    r = start.layout.num_reference_rows
    rows = start.image_rows[0].clone()
    toy = _Toy(_heads())
    sampler = vs.ImageVelocitySampler(device="cpu")
    plan = __import__(
        "rl_engine.models.minimax_h3_image.pdd_schedule", fromlist=["x"]
    ).row_timestep_plan(start.layout)
    velocities, after = [], []
    for i in range(6):
        u, ix = plan[i]
        v = toy(hs.StepInputs(rows[None], start.prompt_embeds, start.layout, u, ix, i))
        sampler.step(i, v[0], rows, r, pdd_head=i)
        velocities.append(v[0].clone())
        after.append(rows.clone())
    tensors = e2e.step_tensors_from_rows(velocities, after, r)
    assert e2e.rehash_records(loop.records[0], tensors) == []
    tensors["trajectory.3.latent"] = tensors["trajectory.3.latent"] + 1
    assert e2e.rehash_records(loop.records[0], tensors) == ["step 3: latent"]


def test_check_arm_passes_a_complete_arm_and_names_each_failure():
    good = _arm("vllm_omni", "P/R", "edit", "edit")
    checks = e2e.check_arm(good)
    assert checks["ok"] and checks["reference_rows_fixed"]
    bad = copy.deepcopy(good)
    bad["timing"]["buckets"]["vae_decode"] = None
    assert not e2e.check_arm(bad)["timing_complete"]
    bad = copy.deepcopy(good)
    bad["timing"]["buckets"]["scheduler"] = math.nan
    assert not e2e.check_arm(bad)["finite"]
    bad = copy.deepcopy(good)
    bad["calls"] = bad["calls"][:5]
    assert not e2e.check_arm(bad)["six_calls"]
    bad = copy.deepcopy(good)
    bad["heads"][2]["weight_sha256"] = "0" * 64
    assert not e2e.check_arm(bad)["heads_released"]
    bad = copy.deepcopy(good)
    bad["step_records"][4]["reference_rows_sha256"] = "x"
    assert not e2e.check_arm(bad)["reference_rows_fixed"]
    failed = e2e.failed_arm(runtime="sglang", arm="R/R", fixture="t2i", repeat=0, error="boom")
    fc = e2e.check_arm(failed)
    assert not fc["ok"] and not fc["no_error"]


def test_gate_passes_a_consistent_run():
    arms, bundles, replays = _run()
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert report["ok"], json.dumps(report, indent=1)[:2000]
    f = report["fixtures"]["edit"]
    assert all(f["matched_inputs"].values()) and len(f["matched_inputs"]) == 9
    assert all(v["equal"] for v in f["rr_across_runtimes"].values())
    assert set(f["strict_repeats"]) == {f"{rt} {a}" for rt in e2e.RUNTIMES for a in e2e.STRICT_ARMS}
    assert set(f["observe_repeats"]) == {f"{rt} {a}" for rt in e2e.RUNTIMES for a in ("P/P", "R/P")}
    assert "vllm_omni R/R = diffusers R/R" in f["rr_across_runtimes"]


def test_gate_observe_repeats_are_reported_not_gated():
    arms, bundles, replays = _run({("sglang", "t2i", "P/P", 1): {"scale": 1.0001}})
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert report["ok"]
    assert not report["fixtures"]["t2i"]["observe_repeats"]["sglang P/P"]["equal"]


def test_gate_rr_in_another_torch_build_is_gated_directly():
    """R/R is gated against the stack runtime's R/R in every runtime, whatever its torch build;
    a replay in the runtime's own build is gated too, but does not replace the direct check."""

    builds = {"diffusers": "2.13", "sglang": "2.13", "vllm_omni": "2.14"}
    arms, bundles, replays = _run()
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays, builds=builds)
    f = report["fixtures"]["t2i"]
    assert report["ok"], json.dumps(f, indent=1)[:2000]
    direct = f["rr_across_runtimes"]["vllm_omni R/R = diffusers R/R"]
    assert direct["equal"] and direct["builds"] == ["2.14", "2.13"]
    assert f["rr_across_runtimes"]["vllm_omni R/R = stack loop in 2.14"]["equal"]
    # both repeats of the vLLM-Omni R/R arm drift; its own replay still matches
    fixed = [
        a
        for a in arms
        if not (a["runtime"] == "vllm_omni" and a["fixture"] == "t2i" and a["arm"] == "R/R")
    ]
    pert = _arm(
        "vllm_omni", "R/R", "t2i", "t2i", scale=1.0001, bundle_digests=bundles["t2i"]["digests"]
    )
    fixed += [pert, {**copy.deepcopy(pert), "repeat": 1}]
    report = e2e.gate(fixed, bundles, fixtures=["t2i", "edit"], replays=replays, builds=builds)
    assert not report["ok"]
    assert not report["fixtures"]["t2i"]["rr_across_runtimes"]["vllm_omni R/R = diffusers R/R"][
        "equal"
    ]
    # a failed replay in the runtime's own build also fails the gate
    replays["vllm_omni/t2i/R/R"] = {"equal": False}
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays, builds=builds)
    assert not report["ok"]


@pytest.mark.parametrize(
    "change, where",
    [
        ({("sglang", "edit", "R/R", 0): {"scale": 1.0001}}, "rr_across_runtimes"),
        ({("vllm_omni", "t2i", "P/R", 1): {"scale": 1.0001}}, "strict_repeats"),
        ({("diffusers", "edit", "P/R", 0): {"scale": 1.0001}}, "pr_replay"),
        ({("vllm_omni", "edit", "P/P", 0): {"seed": 2}}, "matched_inputs"),
    ],
)
def test_gate_names_what_broke(change, where):
    arms, bundles, replays = _run(change)
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert not report["ok"]
    name = next(iter(change))[1]
    section = report["fixtures"][name][where]
    assert not all((v if isinstance(v, bool) else v["equal"]) for v in section.values())


def test_gate_fails_without_a_replay_or_an_arm_and_keeps_failed_arms():
    arms, bundles, replays = _run()
    replays.pop("sglang/edit/P/R")
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert not report["ok"] and report["fixtures"]["edit"]["pr_replay"]["sglang"]["missing"]
    arms, bundles, replays = _run()
    arms = [a for a in arms if not (a["runtime"] == "vllm_omni" and a["arm"] == "R/P")]
    arms.append(
        e2e.failed_arm(
            runtime="vllm_omni", arm="R/P", fixture="t2i", repeat=0, error="RuntimeError: x"
        )
    )
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert not report["ok"]
    assert "vllm_omni R/P" in report["fixtures"]["edit"]["missing_arms"]
    assert not report["arms"]["vllm_omni/t2i/R/P/0"]["no_error"]


def test_topology_arms_are_checked_and_replayed():
    arms, bundles, replays = _run()
    tp4 = {**_arm("vllm_omni", "P/R", "t2i", "t2i"), "topology_arm": "vllm_omni_tp4"}
    replays["vllm_omni_tp4/t2i/P/R"] = {"equal": True}
    kw = dict(fixtures=["t2i", "edit"], replays=replays)
    report = e2e.gate(arms, bundles, topology_arms=[tp4], **kw)
    assert report["ok"] and report["topology_replays"]["vllm_omni_tp4/t2i/P/R"]["equal"]
    replays["vllm_omni_tp4/t2i/P/R"] = {"equal": False}
    assert not e2e.gate(arms, bundles, topology_arms=[tp4], **kw)["ok"]
    replays["vllm_omni_tp4/t2i/P/R"] = {"equal": True}
    tp4["timing"]["buckets"]["communication"] = None
    report = e2e.gate(arms, bundles, topology_arms=[tp4], **kw)
    assert not report["ok"]
    assert not report["topology_arms"]["vllm_omni_tp4/vllm_omni/t2i/P/R/0"]["ok"]


def _tp4_run(changes=None):
    """The ``vllm-omni-tp4`` layout: Diffusers and SGLang matched on one GPU, vLLM-Omni's four
    arms only as the TP4 topology directory, Diffusers' strict arms replayed in torch 2.14."""

    arms, bundles, replays = _run(changes)
    topo = [{**a, "topology_arm": "vllm_omni_tp4"} for a in arms if a["runtime"] == "vllm_omni"]
    arms = [a for a in arms if a["runtime"] != "vllm_omni"]
    for key in [k for k in replays if k.startswith("vllm_omni/")]:
        replays[key.replace("vllm_omni/", "vllm_omni_tp4/", 1)] = replays.pop(key)
    for name in ("t2i", "edit"):
        for arm in e2e.STRICT_ARMS:
            replays[f"diffusers/{name}/{arm}"] = {"equal": True, "torch": "2.14"}
    builds = {"diffusers": "2.13", "sglang": "2.13", "vllm_omni_tp4": "2.14"}
    kw = dict(
        fixtures=["t2i", "edit"],
        replays=replays,
        topology_arms=topo,
        builds=builds,
        profile="vllm-omni-tp4",
    )
    return arms, bundles, kw


def test_gate_profile_vllm_omni_tp4_passes_and_gates_tp4_as_a_runtime():
    arms, bundles, kw = _tp4_run()
    report = e2e.gate(arms, bundles, **kw)
    assert report["ok"], json.dumps(report["fixtures"]["edit"], indent=1)[:2000]
    assert report["profile"] == "vllm-omni-tp4"
    f = report["fixtures"]["edit"]
    assert f["missing_arms"] == [] and len(f["matched_inputs"]) == 6
    cross = f["rr_across_runtimes"]
    other = cross["diffusers R/R = stack loop in the other torch build"]
    assert other["equal"] and other["builds"] == ["2.14", "2.13"]
    assert "vllm_omni R/R = diffusers R/R" not in cross
    t = report["topology_fixtures"]["vllm_omni_tp4/edit"]
    assert t["ok"] and len(t["matched_inputs"]) == 3
    assert set(t["strict_repeats"]) == {"vllm_omni_tp4 P/R", "vllm_omni_tp4 R/R"}
    assert set(report["topology_replays"]) == {
        f"vllm_omni_tp4/{n}/{a}" for n in ("t2i", "edit") for a in e2e.STRICT_ARMS
    }


@pytest.mark.parametrize(
    "break_it",
    ["no_stack_replay", "same_build", "tp4_arm_missing", "tp4_repeat", "tp4_inputs"],
)
def test_gate_profile_vllm_omni_tp4_names_what_broke(break_it):
    changes = {}
    if break_it == "tp4_repeat":
        changes = {("vllm_omni", "t2i", "R/R", 1): {"scale": 1.0001}}
    if break_it == "tp4_inputs":
        changes = {("vllm_omni", "t2i", "P/P", 0): {"seed": 2}}
    arms, bundles, kw = _tp4_run(changes)
    if break_it == "no_stack_replay":
        kw["replays"].pop("diffusers/t2i/R/R")
    if break_it == "same_build":
        kw["replays"]["diffusers/t2i/R/R"]["torch"] = "2.13"
    if break_it == "tp4_arm_missing":
        kw["topology_arms"] = [
            a for a in kw["topology_arms"] if not (a["fixture"] == "t2i" and a["arm"] == "R/P")
        ]
    report = e2e.gate(arms, bundles, **kw)
    assert not report["ok"]
    assert (
        report["fixtures"]["edit"]["ok"] and report["topology_fixtures"]["vllm_omni_tp4/edit"]["ok"]
    )
    if break_it in ("no_stack_replay", "same_build"):
        key = "diffusers R/R = stack loop in the other torch build"
        assert not report["fixtures"]["t2i"]["rr_across_runtimes"][key]["equal"]
    else:
        assert not report["topology_fixtures"]["vllm_omni_tp4/t2i"]["ok"]


def test_gate_default_profile_report_is_unchanged_and_unknown_profile_refused():
    arms, bundles, replays = _run()
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    explicit = e2e.gate(
        arms, bundles, fixtures=["t2i", "edit"], replays=replays, profile=e2e.DEFAULT_PROFILE
    )
    assert report == explicit
    assert "profile" not in report and "topology_fixtures" not in report
    with pytest.raises(e2e.E2EError, match="unknown gate profile"):
        e2e.gate(arms, bundles, fixtures=["t2i"], profile="h200")


# --- attention -------------------------------------------------------------------------------


class _Strict(_Toy):
    """The toy with what ``ParallelImageTransformer`` reads off a strict transformer."""

    bindings = {
        "block.attention": {"rfc_row": "h3_full_attention", "status": "row", "backend": "toy"}
    }


FA4_BUILD = {"contract": "h3-fa4-deterministic-v1", "api_source": "toy", "package_version": "0"}


def test_strict_transformer_for_is_bare_for_h3_full_and_the_grid_wrapper_for_fa4(monkeypatch):
    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention
    from rl_engine.validation.models import h3_image_parallel as hp

    strict = _Strict(_heads())
    assert hp.strict_transformer_for(strict) is strict
    assert hp.strict_transformer_for(strict, "h3_full") is strict
    assert hp.attention_record(strict) == {"attention": "h3_full"}
    wrapped = hp.strict_transformer_for(strict, "fa4")
    assert isinstance(wrapped, hp.ParallelImageTransformer)
    assert wrapped.strict is strict and wrapped.grid == hp.canonical_grid("fa4")
    # what the runtimes read off the strict transformer
    assert wrapped.heads is strict.heads and wrapped.device == strict.device
    assert wrapped.backend_id == "rl-kernel:ParallelImageTransformer(tp=1, cp=1, attention=fa4)"
    assert "attention fa4" in wrapped.bindings["block.attention"]["grid"]
    assert wrapped.bindings["velocity"]["status"] == "row"
    monkeypatch.setattr(fa4_attention, "readback", lambda: dict(FA4_BUILD))
    assert hp.attention_record(wrapped) == {"attention": "fa4", "attention_readback": FA4_BUILD}
    with pytest.raises(ValueError, match="unknown attention 'sdpa'"):
        hp.strict_transformer_for(strict, "sdpa")


@pytest.mark.parametrize("attention", ["h3_full", "fa4"])
def test_sglang_worker_builds_the_attention_of_its_environment(tmp_path, monkeypatch, attention):
    """``RL_KERNEL_SGLANG_H3_IMAGE_ATTENTION`` picks the worker's strict transformer; FA4 is
    resolved before SGLang's DiT is released, and the worker's report says what ran."""

    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention
    from rl_engine.integrations.engines.rollout.sglang import h3_image as si
    from rl_engine.integrations.engines.rollout.sglang import plugin
    from rl_engine.validation.models import h3_image_parallel as hp

    class MiniMaxH3DiTModel:
        pass

    strict = _Strict(_heads())
    order: list[str] = []
    monkeypatch.setenv(plugin.IMAGE_ATTENTION, attention)
    monkeypatch.setattr(si, "version_refusal", lambda: None)
    monkeypatch.setattr(si, "server_args_refusals", lambda server_args: [])
    monkeypatch.setattr(
        si, "install_h3_image_sglang", lambda binding, **kw: si.H3ImageSGLangHandle(binding)
    )
    monkeypatch.setattr(si, "release_engine_dit", lambda model: order.append("release") or 7)
    monkeypatch.setattr(si, "strict_denoiser", lambda root: strict)
    monkeypatch.setattr(fa4_attention, "core", lambda: order.append("fa4"))
    monkeypatch.setattr(fa4_attention, "readback", lambda: dict(FA4_BUILD))
    handle = plugin.install_image_in_worker(
        MiniMaxH3DiTModel(), types.SimpleNamespace(model_path="m"), capture_dir=str(tmp_path)
    )
    report = tmp_path / "image-rank0.json"
    assert "attention" not in json.loads(report.read_text())  # nothing is loaded yet
    denoiser = handle.binding.denoiser_factory()
    handle.binding.on_request(types.SimpleNamespace(readback=lambda: {}, tensors={}))
    said = json.loads(report.read_text())
    if attention == "h3_full":
        assert denoiser is strict and order == ["release"]
        assert said["attention"] == "h3_full" and "attention_readback" not in said
    else:
        assert isinstance(denoiser, hp.ParallelImageTransformer) and denoiser.strict is strict
        assert denoiser.grid == hp.canonical_grid("fa4") and denoiser.heads is strict.heads
        assert order == ["fa4", "release"]
        assert said["attention"] == "fa4" and said["attention_readback"] == FA4_BUILD
    assert said["released_engine_dit_bytes"] == 7


def test_sglang_attention_switch_defaults_to_h3_full_and_refuses_another(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang import plugin

    monkeypatch.delenv(plugin.IMAGE_ATTENTION, raising=False)
    assert plugin.image_attention() == "h3_full"
    monkeypatch.setenv(plugin.IMAGE_ATTENTION, " FA4 ")
    assert plugin.image_attention() == "fa4"
    monkeypatch.setenv(plugin.IMAGE_ATTENTION, "sdpa")
    with pytest.raises(ValueError, match=plugin.IMAGE_ATTENTION):
        plugin.image_attention()


@functools.lru_cache(maxsize=1)
def _run_once():
    return _run()


def _declare(arms, replays, attention):
    for a in arms:
        if a["arm"] in e2e.STRICT_ARMS:
            a["attention"] = attention
    for rep in replays.values():
        rep["attention"] = attention


def _declared_run(attention=None):
    """A copy of the consistent run; with ``attention``, every strict arm and replay declares
    it (without, no record has the field, as before it existed)."""

    arms, bundles, replays = copy.deepcopy(_run_once())
    if attention is not None:
        _declare(arms, replays, attention)
    return arms, bundles, replays


def test_arm_record_names_the_attention_of_a_strict_arm_only():
    assert "attention" not in _arm("sglang", "P/P", "t2i", "t2i")
    base = _arm("sglang", "P/R", "t2i", "t2i")
    rec = e2e.arm_record(
        **{k: base[k] for k in ("runtime", "arm", "fixture", "repeat", "inputs", "calls")},
        step_records=base["step_records"],
        heads=base["heads"],
        final_rows_sha256=base["final_rows_sha256"],
        decoded=base["decoded"],
        timing=base["timing"],
        provenance=base["provenance"],
        attention="fa4",
        attention_readback=FA4_BUILD,
    )
    assert rec["attention"] == "fa4" and rec["attention_readback"] == FA4_BUILD
    assert {k: v for k, v in rec.items() if not k.startswith("attention")} == base
    assert e2e.check_arm(rec)["ok"]


def test_gate_reads_records_without_the_field_as_h3_full():
    arms, bundles, replays = _declared_run()
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    entry = report["attention"]
    assert report["ok"] and entry["ok"] and entry["attention"] == "h3_full"
    # 3 runtimes x 2 fixtures x 2 strict arms x 2 repeats, and the 8 replays; no observe arm
    assert len(entry["records"]["h3_full"]) == 32 and entry["undeclared"] == []
    assert "sglang/edit/P/R/r1" in entry["records"]["h3_full"]
    assert "replay sglang/edit/P/R" in entry["records"]["h3_full"]
    assert not any("P/P" in k or "R/P" in k for k in entry["records"]["h3_full"])
    # the same run with the field written is the same entry
    _declare(arms, replays, "h3_full")
    again = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert again["attention"] == entry


def test_gate_passes_one_attention_and_counts_topology_arms():
    arms, bundles, replays = _declared_run()
    tp4 = {**_arm("vllm_omni", "P/R", "t2i", "t2i"), "topology_arm": "vllm_omni_tp4"}
    replays["vllm_omni_tp4/t2i/P/R"] = {"equal": True}
    _declare([*arms, tp4], replays, "fa4")
    kw = dict(fixtures=["t2i", "edit"], replays=replays, topology_arms=[tp4])
    report = e2e.gate(arms, bundles, **kw)
    entry = report["attention"]
    assert report["ok"] and entry["ok"] and entry["attention"] == "fa4"
    assert list(entry["records"]) == ["fa4"] and len(entry["records"]["fa4"]) == 34
    assert "vllm_omni_tp4/t2i/P/R/r0" in entry["records"]["fa4"]
    tp4["attention"] = "h3_full"
    report = e2e.gate(arms, bundles, **kw)
    assert not report["ok"] and not report["attention"]["ok"]
    assert report["attention"]["records"]["h3_full"] == ["vllm_omni_tp4/t2i/P/R/r0"]


@pytest.mark.parametrize(
    "what", ["arm", "legacy_arm", "replay", "legacy_replay", "undeclared", "unknown"]
)
def test_gate_fails_a_run_of_mixed_attention(what):
    arms, bundles, replays = _declared_run("fa4")
    arm = next(a for a in arms if _key_of(a) == ("sglang", "edit", "R/R", 1))
    if what == "arm":
        arm["attention"] = "h3_full"
    if what == "legacy_arm":
        del arm["attention"]
    if what == "replay":
        replays["sglang/edit/P/R"]["attention"] = "h3_full"
    if what == "legacy_replay":
        del replays["sglang/edit/P/R"]["attention"]
    if what == "undeclared":
        arm["attention"] = None
    if what == "unknown":  # a name outside ATTENTIONS counts as none, even if all agreed
        arm["attention"] = "sdpa"
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    entry = report["attention"]
    assert not report["ok"] and not entry["ok"] and entry["attention"] is None
    # nothing else broke: every fixture and arm check still passes
    assert all(f["ok"] for f in report["fixtures"].values())
    assert all(c["ok"] for c in report["arms"].values())
    where = "replay sglang/edit/P/R" if "replay" in what else "sglang/edit/R/R/r1"
    if what in ("undeclared", "unknown"):
        assert entry["undeclared"] == [where] and list(entry["records"]) == ["fa4"]
    else:
        assert entry["records"]["h3_full"] == [where] and len(entry["records"]["fa4"]) == 31


def test_gate_attention_skips_arms_and_replays_that_did_not_run():
    arms, bundles, replays = _declared_run("fa4")
    arms = [a for a in arms if _key_of(a) != ("sglang", "t2i", "P/R", 0)]
    arms.append(e2e.failed_arm(runtime="sglang", arm="P/R", fixture="t2i", repeat=0, error="x"))
    replays["sglang/t2i/P/R"] = {"equal": False, "error": "arm failed or has no start"}
    report = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)
    assert not report["ok"] and report["attention"]["ok"]
    assert len(report["attention"]["records"]["fa4"]) == 30


def _key_of(rec) -> tuple:
    return (rec["runtime"], rec["fixture"], rec["arm"], rec["repeat"])


def _final_e2e_tool():
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "tools/validation/models/h3_image_final_e2e.py"
    spec = importlib.util.spec_from_file_location("h3_image_final_e2e_tool_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arm_files_keep_each_repeat_and_every_arm_repeats(tmp_path):
    tool = _final_e2e_tool()
    files = {tool._arm_paths(tmp_path, "t2i", "P/R", rep) for rep in (0, 1)}
    assert len(files) == 2 and len({p for f in files for p in f}) == 6
    j0 = tool._arm_paths(tmp_path, "t2i", "P/R", 0)[0]
    assert j0.name == "t2i.P-R.r0.json"
    assert tool._plan_arms("observe", None, 2) == [("P/P", 0), ("R/P", 0), ("P/P", 1), ("R/P", 1)]
    assert tool._plan_arms("strict", "P/R", 2) == [("P/R", 0), ("P/R", 1)]
    assert tool._plan_arms("strict", "R/R", 2, 1) == [("R/R", 1)]
    with pytest.raises(SystemExit, match="repeat-index"):
        tool._plan_arms("strict", "R/R", 2, 2)


REPLAY_ARGV = ["--root", "r", "--dirs", "sglang", "--loader", "stack", "--tag", "t"]


def test_tool_takes_attention_on_the_four_strict_stages(monkeypatch, tmp_path):
    tool = _final_e2e_tool()
    seen: dict[str, str | None] = {}
    out = ["--out", str(tmp_path)]
    stages = {
        "diffusers": ["--root", "r", "--text-encoder-root", "t", "--bundles", "b", *out],
        "vllm": ["--root", "r", "--bundles", "b", "--mode", "strict", *out],
        "sglang": ["--model-path", "m", "--root", "r", "--bundles", "b", "--mode", "strict", *out],
        "replay": [*REPLAY_ARGV, *out],
    }
    for stage in stages:
        monkeypatch.setattr(
            tool, f"cmd_{stage}", lambda args, s=stage: seen.update({s: args.attention}) or 0
        )
    for stage, argv in stages.items():
        assert tool.main([stage, *argv]) == 0
    # a replay runs its arm's attention unless it is told which one to expect
    assert seen == {"diffusers": "h3_full", "vllm": "h3_full", "sglang": "h3_full", "replay": None}
    for stage, argv in stages.items():
        assert tool.main([stage, *argv, "--attention", "fa4"]) == 0
    assert set(seen.values()) == {"fa4"}
    with pytest.raises(SystemExit):
        tool.main(["diffusers", *stages["diffusers"], "--attention", "sdpa"])
    with pytest.raises(SystemExit):  # the CPU stages have no strict transformer
        tool.main(["merge", *out, "--attention", "fa4"])


def test_replay_runs_the_arms_attention_and_refuses_another(tmp_path, capsys):
    tool = _final_e2e_tool()
    fa4 = {**_arm("sglang", "P/R", "t2i", "t2i"), "attention": "fa4"}
    legacy = _arm("sglang", "R/R", "t2i", "t2i")
    failed = e2e.failed_arm(runtime="sglang", arm="P/R", fixture="edit", repeat=0, error="x")
    for record in (fa4, legacy, failed):
        tool._save_arm(tmp_path / "sglang", record, None, None)
    names = ["t2i", "edit"]
    found = tool._replay_attentions(tmp_path, ["sglang", "vllm_omni"], names, None)
    assert found == {"sglang/t2i/P/R": "fa4", "sglang/t2i/R/R": "h3_full"}
    assert tool._replay_attentions(tmp_path, ["sglang"], ["edit"], "fa4") == {}
    with pytest.raises(SystemExit, match="sglang/t2i/P/R ran attention fa4: refusing"):
        tool._replay_attentions(tmp_path, ["sglang"], names, "h3_full")
    with pytest.raises(SystemExit, match="sglang/t2i/R/R ran attention h3_full: refusing"):
        tool._replay_attentions(tmp_path, ["sglang"], names, "fa4")
    # the stage refuses before it touches a GPU or loads the transformer
    argv = ["replay", *REPLAY_ARGV, "--out", str(tmp_path), "--fixtures", "t2i"]
    with pytest.raises(SystemExit, match="refusing to replay it with --attention h3_full"):
        tool.main([*argv, "--attention", "h3_full"])
    assert not (tmp_path / "replay-t.json").exists()
    tool._save_arm(tmp_path / "sglang", {**legacy, "attention": "sdpa"}, None, None)
    with pytest.raises(SystemExit, match="records attention 'sdpa'"):
        tool._replay_attentions(tmp_path, ["sglang"], names, None)


def test_engine_arms_record_the_attention_their_worker_read_back():
    tool = _final_e2e_tool()
    bare = {"grid": "single GPU", "contract": "c"}  # the one-GPU strict transformer's readback
    grid = {"tp": 4, "attention": "fa4", "attention_readback": FA4_BUILD}
    assert tool._reported_attention(bare) == {"attention": "h3_full"}
    assert tool._reported_attention(None) == {"attention": "h3_full"}
    assert tool._reported_attention({"attention": "h3_full", "attention_readback": None}) == {
        "attention": "h3_full"
    }
    assert tool._strict_attention(grid, "fa4") == {
        "attention": "fa4",
        "attention_readback": FA4_BUILD,
    }
    with pytest.raises(RuntimeError, match="ran attention 'h3_full', not --attention fa4"):
        tool._strict_attention(bare, "fa4")
    name = "RL-Kernel StrictImageTransformer"
    assert tool._strict_name(name, "h3_full") == name
    assert tool._strict_name(name, "fa4") == f"{name} on Grid(1, 1), attention fa4"


def test_verify_recomputes_the_gate_of_a_run_sealed_before_the_attention_entry(tmp_path):
    tool = _final_e2e_tool()
    contract = e2e.load_contract(ROOT / e2e.CONTRACT)
    gate = e2e.gate([], {}, fixtures=e2e.contract_fixtures(contract))
    assert gate["attention"] == {"ok": True, "attention": None, "records": {}, "undeclared": []}
    body = {
        "schema": e2e.SCHEMA,
        "contract": contract,
        "arms": [],
        "topology_arms": [],
        "bundles": {},
        "builds": {},
        "replay": {"replays": {}},
    }
    for sub, sealed in (
        ("new", gate),
        ("old", {k: v for k, v in gate.items() if k != "attention"}),
    ):
        (tmp_path / sub).mkdir()
        run = e2e.seal({**body, "gate": sealed})
        (tmp_path / sub / "final.json").write_text(json.dumps(run))
        tool.cmd_verify(types.SimpleNamespace(out=tmp_path / sub))
        assert json.loads((tmp_path / sub / "verify.json").read_text())["gate_recomputed_equal"]


def test_builds_are_one_per_runtime():
    tool = _final_e2e_tool()
    env = lambda t: {"environment": {"torch": t}}  # noqa: E731
    builds = tool._builds(
        {
            "diffusers/process": env("2.13"),
            "vllm_omni/process-observe": env("2.14"),
            "vllm_omni/process-strict": env("2.14"),
            "vllm_omni_tp4/process-strict": env("2.14"),
        }
    )
    assert builds == {"diffusers": "2.13", "vllm_omni": "2.14", "vllm_omni_tp4": "2.14"}
    with pytest.raises(SystemExit, match="more than one"):
        tool._builds({"sglang/process-observe": env("2.13"), "sglang/process-strict": env("2.14")})


def test_seal_refuses_any_change():
    run = e2e.seal({"schema": e2e.SCHEMA, "gate": {"ok": True}, "arms": []})
    e2e.verify_seal(run)
    bad = copy.deepcopy(run)
    bad["gate"]["ok"] = False
    with pytest.raises(e2e.E2EError, match="seal"):
        e2e.verify_seal(bad)
    with pytest.raises(e2e.E2EError):
        e2e.seal({"schema": "other"})


def test_distances_and_non_finite():
    _, _, loop = _loop("edit")
    tensors = {f"trajectory.{i}.velocity": torch.randn(1, 8, 96) for i in range(6)} | {
        f"trajectory.{i}.latent": torch.randn(1, 4, 96) for i in range(6)
    }
    tensors["output_uint8"] = torch.zeros(1, 3, 4, 4, dtype=torch.uint8)
    d = e2e.distances(tensors, tensors, 4)
    assert d["output_psnr_db"] == "bitwise" and d["output_mse"] == 0.0
    assert all(s["latent_bitwise"] and s["latent"] == 0.0 for s in d["per_step"])
    assert e2e.non_finite({"a": [1.0, {"b": math.inf}], "c": "x"}) == [".a[1].b"]


def test_diffusers_process_holds_the_vae_release_flags():
    # the #883 strict adapter pins these flags around the VAE calls; P/P runs unbound, so the
    # process must hold the same ones or the two P arms encode the references differently
    from rl_engine.models.minimax_h3_image import image_vae as iv

    tool = _final_e2e_tool()
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = (cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32)
    try:
        cudnn.deterministic, cudnn.benchmark = False, True
        cudnn.allow_tf32, matmul.allow_tf32 = False, True
        flags = tool._vae_release_flags()
        assert flags == dataclasses.asdict(iv.RELEASE_POLICY)
        assert cudnn.deterministic and not cudnn.benchmark
        assert cudnn.allow_tf32 and not matmul.allow_tf32
    finally:
        cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32 = saved


def test_gate_refuses_a_run_that_agrees_on_an_unknown_attention():
    arms, bundles, replays = _declared_run("sdpa")
    entry = e2e.gate(arms, bundles, fixtures=["t2i", "edit"], replays=replays)["attention"]
    assert not entry["ok"] and entry["records"] == {} and len(entry["undeclared"]) == 32
