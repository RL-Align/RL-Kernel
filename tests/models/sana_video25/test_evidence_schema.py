# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the SANA-Video 2.5 versioned evidence schema (RFC #1177 row 02)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from typing import Any, Callable

import pytest
import torch

from rl_engine.models.sana_video25.evidence import (
    STREAMS,
    AdapterProvenance,
    ArtifactRef,
    Comparison,
    ComparisonMetrics,
    EvidenceError,
    EvidenceManifest,
    EvidenceReport,
    NoiseDraw,
    Schedule,
    SourceRevision,
    StepGuidance,
    StepLedger,
    StepRecord,
    StreamGuidance,
    StreamPair,
    TensorRecord,
    TensorStore,
    ThresholdRef,
    canonical_bytes,
    compute_profile_digest,
    load_evidence,
    parse_evidence,
    tensor_digest,
    verify_tensors,
)
from rl_engine.reference.sana_video25 import base_schedule_rng

pytestmark = pytest.mark.unit

NUM_STEPS = base_schedule_rng.STEPS
VIDEO_SHAPE = (1, 4, 2, 3, 5)
AUDIO_SHAPE = (1, 6, 4)
CPU_PROFILE = {
    "profile_id": "synthetic-cpu-v1",
    "device": {"kind": "cpu", "name": "synthetic", "count": 1},
    "software": {"torch": "synthetic", "rl_kernel_revision": "synthetic"},
}
CPU_PROFILE["profile_digest"] = compute_profile_digest(CPU_PROFILE)
BASE_WEIGHTS = ArtifactRef(
    id="synthetic-stub-denoiser",
    revision="none",
    size=0,
    sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
)

# Frozen rlk.tensor.v1 vectors: change them only together with a new schema version.
GOLDEN_SHA256 = {
    "arange_f32_2x3": "281e8ddc07ed826c2c73799f90ecbf2e562a07b4739ee6cef2ca87a19334e6b2",
    "arange_bf16_3x2": "55128bf9149574ca820189a309cf19f145d6d31abe8e7754ae4657e27d45ccb7",
    "signed_zeros_f32": "87cf4cf421061e9fe3a615817023aa6a153863926a89af2bab9b975430a8eb72",
    "bool_mask": "1677f55c9905e7bdb74d4bf5888aca1bdfa273d81150444476056923f2bbfdf7",
    "int64_ids": "14604d0b691f8d3f9f2155f68ef38f07492cd2a829911a35f329a004d69c31b9",
    "complex128_rope": "fb96a7f071343db3a9f00204068aa8481d4239586a0cf136872b41c9889511a3",
    "empty_bf16": "28c8c4625bc65b0103d128ed725b7031d764c447761341810235e731ed718515",
    "scalar_f64": "d78e023d5611066b6d0d146bb3728888f2d9a6e4183da162695938c9dab5515c",
}


def _golden_tensors() -> dict[str, torch.Tensor]:
    return {
        "arange_f32_2x3": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "arange_bf16_3x2": torch.arange(6, dtype=torch.float32).reshape(3, 2).to(torch.bfloat16),
        "signed_zeros_f32": torch.tensor([0.0, -0.0], dtype=torch.float32),
        "bool_mask": torch.tensor([[True, False, True]]),
        "int64_ids": torch.tensor([1, -2, 3], dtype=torch.int64),
        "complex128_rope": torch.polar(
            torch.ones(3, dtype=torch.float64), torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        ),
        "empty_bf16": torch.empty(0, 4, dtype=torch.bfloat16),
        "scalar_f64": torch.tensor(1.5, dtype=torch.float64),
    }


def _make_schedule() -> Schedule:
    clock = torch.linspace(1, 0, NUM_STEPS + 1, dtype=torch.float32)
    video = base_schedule_rng.shift_sigma(clock, base_schedule_rng.VIDEO_SHIFT).tolist()
    audio = base_schedule_rng.shift_sigma(clock, base_schedule_rng.AUDIO_SHIFT).tolist()
    return Schedule(
        num_steps=NUM_STEPS,
        video_sigmas=tuple(video),
        audio_sigmas=tuple(audio),
        guidance=tuple(
            StreamGuidance(
                video=3.0 if video[i] > 0.85 else 6.0 if video[i] >= 0.5 else 1.0,
                audio=7.0 if audio[i] >= 0.3 else 1.0,
            )
            for i in range(NUM_STEPS)
        ),
        video_cfg_rescale=0.0,
        eta=1.0,
    )


def _make_manifest(
    store: TensorStore, latents: dict[str, torch.Tensor], text: torch.Tensor, seed: int
) -> EvidenceManifest:
    return EvidenceManifest.create(
        case_id=f"synthetic-seed{seed}",
        split="synthetic",
        profile=CPU_PROFILE,
        reference=SourceRevision("NVlabs/Sana", "21146e6d9b154bb9e5821d8c8f4f22afec7746d6"),
        candidate=SourceRevision("RL-Align/RL-Kernel", "synthetic"),
        artifacts={"base_weights": BASE_WEIGHTS},
        adapter=AdapterProvenance.base("base_weights"),
        inputs={
            "video_latent_init": store.put(latents["video"]),
            "audio_latent_init": store.put(latents["audio"]),
            "text_features": store.put(text),
            "text_mask": store.put(torch.tensor([[True, True, False]])),
            "null_text_features": store.put(torch.zeros_like(text)),
            "null_text_mask": store.put(torch.tensor([[True, False, False]])),
        },
        schedule=_make_schedule(),
        fps=24,
        prompt_id="synthetic-prompt",
        tool="tests/models/sana_video25",
        tool_version="1",
    )


def _make_step(
    store: TensorStore,
    schedule: Schedule,
    step: int,
    latents: dict[str, torch.Tensor],
    noise_gen: torch.Generator,
) -> tuple[StepRecord, dict[str, torch.Tensor]]:
    """One stub-denoiser update at eta 1: CFG on active streams, video-then-audio re-noise."""
    scales = schedule.guidance[step]
    active = scales != StreamGuidance(1.0, 1.0)
    sigmas = {"video": schedule.video_sigmas, "audio": schedule.audio_sigmas}
    cond = {k: (0.5 * v.float()).to(torch.bfloat16) for k, v in latents.items()}
    null = {k: (0.25 * v.float()).to(torch.bfloat16) for k, v in latents.items()}
    guided, after, draws = {}, {}, []
    for stream in STREAMS:
        velocity = cond[stream].float()
        if (scale := getattr(scales, stream)) != 1:
            velocity = null[stream].float() + scale * (velocity - null[stream].float())
        guided[stream] = velocity.to(torch.bfloat16)
        sigma, next_sigma = sigmas[stream][step : step + 2]
        latent = latents[stream].float() - sigma * guided[stream].float()
        if step < NUM_STEPS - 1:
            noise = torch.randn(latents[stream].shape, generator=noise_gen).to(torch.bfloat16)
            draws.append(NoiseDraw(stream=stream, noise=store.put(noise)))
            latent = (1 - next_sigma) * latent + next_sigma * noise.float()
        after[stream] = latent.to(torch.bfloat16)

    def pair(tensors: dict[str, torch.Tensor]) -> StreamPair:
        return StreamPair(video=store.put(tensors["video"]), audio=store.put(tensors["audio"]))

    record = StepRecord(
        step=step,
        sigma_video=sigmas["video"][step : step + 2],
        sigma_audio=sigmas["audio"][step : step + 2],
        guidance=StepGuidance(video=scales.video, audio=scales.audio, null_call_executed=active),
        cond_velocity=pair(cond),
        null_velocity=pair(null) if active else None,
        guided_velocity=pair(guided),
        latent_before=pair(latents),
        latent_after=pair(after),
        renoise_draws=tuple(draws),
    )
    return record, after


def _replay_comparison(record: StepRecord, stream: str) -> Comparison:
    latent = getattr(record.latent_after, stream)
    return Comparison(
        boundary="next_latent",
        stream=stream,
        tensor=f"latent_after.{stream}",
        step=record.step,
        lhs_role="native_replay",
        rhs_role="native_free_run",
        lhs=latent,
        rhs=latent,
        metrics=ComparisonMetrics.identical(latent.numel),
        verdict="pass",
    )


def _make_synthetic_report(store: TensorStore, seed: int = 0) -> EvidenceReport:
    """A passing trajectory_replay report over a stub denoiser; tensors land in ``store``."""
    gen = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator().manual_seed(seed + 7919)
    latents = {
        "video": torch.randn(VIDEO_SHAPE, generator=gen).to(torch.bfloat16),
        "audio": torch.randn(AUDIO_SHAPE, generator=gen).to(torch.bfloat16),
    }
    text = torch.randn(1, 3, 8, generator=gen).to(torch.bfloat16)
    manifest = _make_manifest(store, latents, text, seed)
    steps = []
    for step in range(NUM_STEPS):
        record, latents = _make_step(store, manifest.schedule, step, latents, noise_gen)
        steps.append(record)
    return EvidenceReport.create(
        report_kind="trajectory_replay",
        manifest=manifest,
        ledger=StepLedger.create(manifest=manifest, steps=steps),
        comparisons=[_replay_comparison(record, s) for record in steps for s in STREAMS],
        notes="synthetic stub-denoiser case; not model evidence",
    )


@pytest.fixture(scope="module")
def _synthetic(tmp_path_factory) -> tuple[Any, EvidenceReport]:
    root = tmp_path_factory.mktemp("sana_evidence") / "tensors"
    return root, _make_synthetic_report(TensorStore(root))


@pytest.fixture
def report(_synthetic) -> EvidenceReport:
    return _synthetic[1]


@pytest.fixture
def store(_synthetic, tmp_path) -> TensorStore:
    """A private copy of the tensor store, safe to corrupt."""
    shutil.copytree(_synthetic[0], tmp_path / "tensors")
    return TensorStore(tmp_path / "tensors")


def _assert_rejected(report: EvidenceReport, edit: Callable[[dict], Any], match: str) -> None:
    """Apply ``edit`` to a JSON copy of ``report`` and expect ``parse_evidence`` to reject it."""
    raw = json.loads(report.to_json())
    edit(raw)
    with pytest.raises(EvidenceError, match=match):
        parse_evidence(raw)


def _swap(items: list, i: int, j: int) -> None:
    items[i], items[j] = items[j], items[i]


def _manifest(raw: dict) -> dict:
    return raw["manifest"]


def _profile(raw: dict) -> dict:
    return raw["manifest"]["profile"]


def _inputs(raw: dict) -> dict:
    return raw["manifest"]["inputs"]


def _steps(raw: dict) -> list:
    return raw["ledger"]["steps"]


def _comparisons(raw: dict) -> list:
    return raw["comparisons"]


def _reseal_manifest(raw: dict) -> None:
    """Recompute the manifest digest, as a producer that edited the manifest would."""
    manifest = EvidenceManifest.from_dict(_manifest(raw), validate=False)
    _manifest(raw)["manifest_digest"] = manifest.compute_digest()


def _reseal_ledger(raw: dict) -> None:
    """Recompute the step digest chain, so only the semantic check can fire."""
    ledger = StepLedger.from_dict(raw["ledger"], validate=False)
    previous = ledger.chain_seed()
    for record, entry in zip(ledger.steps, _steps(raw), strict=True):
        previous = entry["step_digest"] = record.compute_chained_digest(previous)


def test_golden_digest_vectors_are_stable() -> None:
    actual = {name: tensor_digest(t) for name, t in _golden_tensors().items()}
    assert actual == GOLDEN_SHA256


def test_digest_binds_dtype_shape_and_exact_bits() -> None:
    values = torch.arange(1008, dtype=torch.float32)
    a, b = values.reshape(16, 63), values.reshape(63, 16)
    assert canonical_bytes(a) == canonical_bytes(b)
    assert tensor_digest(a) != tensor_digest(b)
    assert tensor_digest(values) != tensor_digest(values.view(torch.int32))
    assert tensor_digest(torch.tensor([0.0])) != tensor_digest(torch.tensor([-0.0]))
    nan_a = torch.tensor([0x7FC00000], dtype=torch.int32).view(torch.float32)
    nan_b = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    assert tensor_digest(nan_a) != tensor_digest(nan_b)

    # Memory layout does not matter; the logical tensor does.
    view = torch.randn(4, 6, generator=torch.Generator().manual_seed(1)).t()[1:5:2]
    assert not view.is_contiguous()
    assert tensor_digest(view) == tensor_digest(view.contiguous())
    assert tensor_digest(torch.tensor(0.5).expand(1)) == tensor_digest(torch.tensor([0.5]))
    mask = torch.tensor([255, 0], dtype=torch.uint8).view(torch.bool)  # a copy can store 1
    for device in ("cpu", "cuda")[: 1 + torch.cuda.is_available()]:
        assert canonical_bytes(mask.to(device).expand(2, 2)) == b"\xff\0\xff\0"

    special = torch.tensor([1.0, float("nan"), float("inf"), -float("inf")])
    record = TensorRecord.from_tensor(special)
    assert (record.nan_count, record.posinf_count, record.neginf_count) == (1, 1, 1)
    assert TensorRecord.from_dict(record.to_dict()) == record
    with pytest.raises(EvidenceError, match="not admitted"):
        tensor_digest(torch.zeros(2, dtype=torch.uint16))


def test_tensor_store_round_trips_and_detects_corruption(tmp_path) -> None:
    store = TensorStore(tmp_path)
    for tensor in _golden_tensors().values():
        loaded = store.load(store.put(tensor))
        assert loaded.dtype == tensor.dtype and loaded.shape == tensor.shape
        assert canonical_bytes(loaded) == canonical_bytes(tensor)

    record = store.put(torch.arange(8, dtype=torch.float32))
    path = store.path_for(record.sha256)
    payload = bytearray(path.read_bytes())
    payload[5] ^= 0x01
    path.write_bytes(bytes(payload))
    assert store.verify(record).startswith("recomputed sha256")
    path.write_bytes(bytes(payload[:-4]))
    assert store.verify(record).startswith("size")
    path.unlink()
    assert store.verify(record) == "missing"
    with pytest.raises(EvidenceError, match="no stored bytes"):
        store.load(record)


def test_lora_adapter_provenance(report) -> None:
    manifest = report.manifest
    artifacts = {**manifest.artifacts, "lora": replace(BASE_WEIGHTS, id="lora-r32")}
    for mode in ("unmerged", "merged"):
        adapter = AdapterProvenance.lora(
            base_artifact="base_weights",
            adapter_artifact="lora",
            rank=32,
            alpha=32.0,
            merge_mode=mode,
        )
        lora = replace(manifest, artifacts=artifacts, adapter=adapter)
        lora = replace(lora, manifest_digest=lora.compute_digest())
        assert parse_evidence(json.loads(lora.to_json())).adapter == adapter

    with pytest.raises(EvidenceError, match="rank must be an integer >= 1"):
        replace(adapter, rank=0)
    with pytest.raises(EvidenceError, match="a LoRA run is 'unmerged' or 'merged'"):
        replace(adapter, merge_mode="none")
    with pytest.raises(EvidenceError, match=r"adapter\.adapter_artifact 'lora' is not an entry"):
        replace(manifest, adapter=adapter)


def test_negative_missing_profile_fields_rejected(report) -> None:
    _assert_rejected(
        report,
        lambda raw: _profile(raw).pop("profile_digest"),
        r"profile\.profile_digest is missing",
    )
    _assert_rejected(
        report,
        lambda raw: _profile(raw)["software"].update(torch=""),
        r"profile\.software\.torch is missing",
    )
    # A CUDA profile must also name the device capability.
    _assert_rejected(
        report,
        lambda raw: _profile(raw)["device"].update(kind="cuda"),
        r"profile\.device\.capability is missing",
    )
    # Per-run records do not change the profile identity; an edited profile does.
    runtime = {"runtime": {"device_uuid": "GPU-0", "signable": True}}
    assert compute_profile_digest({**CPU_PROFILE, **runtime}) == CPU_PROFILE["profile_digest"]
    _assert_rejected(
        report,
        lambda raw: _profile(raw)["software"].update(torch="2.9.0"),
        r"profile\.profile_digest: corrupted",
    )


def test_negative_manifest_identity_rejected(report) -> None:
    _assert_rejected(
        report,
        lambda raw: _manifest(raw).update(prompt_id="other"),
        r"manifest\.manifest_digest: corrupted",
    )
    # A resealed manifest no longer matches the ledger that names it.
    _assert_rejected(
        report,
        lambda raw: (_manifest(raw).update(prompt_id="other"), _reseal_manifest(raw)),
        r"ledger\.manifest_digest: ledger names",
    )
    _assert_rejected(
        report,
        lambda raw: _swap(_manifest(raw)["schedule"]["video_sigmas"], 5, 6),
        r"manifest\.schedule: video_sigmas must be non-increasing",
    )
    _assert_rejected(
        report,
        lambda raw: _manifest(raw).update(schedule=None),
        r"manifest: schedule must be a Schedule",
    )
    for name in ("video_cfg_rescale", "eta"):
        _assert_rejected(
            report,
            lambda raw, name=name: _manifest(raw)["schedule"].update({name: None}),
            rf"manifest\.schedule: {name} must be a finite number",
        )
    _assert_rejected(
        report,
        lambda raw: _manifest(raw).update(text_msak=1),
        r"manifest has unknown field\(s\): text_msak",
    )
    _assert_rejected(
        report,
        lambda raw: _manifest(raw)["adapter"].update(merge_mode="merged"),
        r"manifest\.adapter: a base run has merge_mode 'none'",
    )


def test_negative_ledger_sampler_order_rejected(report) -> None:
    _assert_rejected(
        report,
        lambda raw: _steps(raw)[0]["renoise_draws"].reverse(),
        r"ledger\.steps\[0\]: renoise_draws: draw order \['audio', 'video'\]",
    )
    _assert_rejected(
        report,
        lambda raw: _steps(raw)[0].update(renoise_draws=[]),
        r"ledger\.steps\[0\]\.renoise_draws: a nonterminal update needs 2 draws, found 0",
    )
    _assert_rejected(
        report,
        lambda raw: _steps(raw)[-1].update(renoise_draws=_steps(raw)[-2]["renoise_draws"]),
        r"ledger\.steps\[29\]\.renoise_draws: the last update must not draw noise",
    )
    _assert_rejected(
        report,
        lambda raw: _steps(raw)[-1]["guidance"].update(null_call_executed=True),
        r"null_call_executed is True but guidance active=False",
    )
    _assert_rejected(
        report,
        lambda raw: _steps(raw)[-1]["guidance"].update(audio=0.0),
        r"null_call_executed is False but guidance active=True",
    )
    _assert_rejected(
        report,
        lambda raw: _steps(raw)[-1]["guidance"].update(video=True),
        r"steps\[29\]\.guidance: video must be a finite number",
    )

    # Swapping two tensor roles keeps every record valid but breaks the digest chain.
    def swap_velocities(raw: dict) -> None:
        record = _steps(raw)[3]
        record["cond_velocity"], record["guided_velocity"] = (
            record["guided_velocity"],
            record["cond_velocity"],
        )

    _assert_rejected(report, swap_velocities, r"ledger\.steps\[3\]\.step_digest: corrupted")


def test_negative_missing_steps_rejected(report) -> None:
    _assert_rejected(
        report, lambda raw: _steps(raw).pop(17), r"ledger\.steps: missing step\(s\) \[17\] of 30"
    )
    # A huge declared count lists only the first missing steps.
    _assert_rejected(
        report,
        lambda raw: raw["ledger"].update(num_steps=10**8),
        r"missing step\(s\) \[30, 31, 32, 33, 34, 35\]\.\.\. of 100000000",
    )
    _assert_rejected(
        report,
        lambda raw: _swap(_steps(raw), 4, 5),
        r"ledger\.steps\[5\]\.step: step 4 follows step 5",
    )


def test_negative_ledger_disagrees_with_manifest(report) -> None:
    _assert_rejected(
        report,
        lambda raw: raw["ledger"].update(case_id="other"),
        r"ledger\.case_id: 'other' != manifest 'synthetic-seed0'",
    )
    # A resealed ledger still has to follow the manifest sigma table.
    _assert_rejected(
        report,
        lambda raw: (_steps(raw)[3]["sigma_video"].__setitem__(1, 0.0), _reseal_ledger(raw)),
        r"ledger\.steps\[3\]\.sigma_video: does not match the manifest sigma table",
    )
    # RFC ablation A06: another guidance scale for one stream at one step.
    for stream in STREAMS:
        _assert_rejected(
            report,
            lambda raw, stream=stream: (
                _steps(raw)[3]["guidance"].update({stream: 5.0}),
                _reseal_ledger(raw),
            ),
            rf"ledger\.steps\[3\]\.guidance\.{stream}: does not match the manifest",
        )


def test_negative_ledger_tensor_flow_rejected(report) -> None:
    # Each edit is resealed, so only the tensor-flow check can fire.
    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[10].update(latent_before=_steps(raw)[8]["latent_after"]),
            _reseal_ledger(raw),
        ),
        r"ledger\.steps\[10\]\.latent_before\.video: is not latent_after of step 9",
    )
    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[0].update(latent_before=_steps(raw)[0]["latent_after"]),
            _reseal_ledger(raw),
        ),
        r"ledger\.steps\[0\]\.latent_before\.video: is not manifest inputs\.video_latent_init",
    )
    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[3]["cond_velocity"].update(
                video=_steps(raw)[3]["cond_velocity"]["audio"],
                audio=_steps(raw)[3]["cond_velocity"]["video"],
            ),
            _reseal_ledger(raw),
        ),
        r"ledger\.steps\[3\]\.cond_velocity\.video: shape \[1, 6, 4\] != video latent shape",
    )

    def swap_noise(raw: dict) -> None:
        draws = _steps(raw)[3]["renoise_draws"]
        draws[0]["noise"], draws[1]["noise"] = draws[1]["noise"], draws[0]["noise"]
        _reseal_ledger(raw)

    _assert_rejected(
        report,
        swap_noise,
        r"ledger\.steps\[3\]\.renoise_draws\[0\]\.noise: shape \[1, 6, 4\] != video latent",
    )
    for name in report.manifest.inputs:
        _assert_rejected(
            report, lambda raw, name=name: _inputs(raw).pop(name), rf"inputs\.{name} is missing"
        )
    _assert_rejected(
        report,
        lambda raw: _inputs(raw)["text_mask"].update(shape=[1, 4]),
        r"inputs\.text_mask: shape \[1, 4\] != text_features shape without its last dim \[1, 3\]",
    )
    _assert_rejected(
        report,
        lambda raw: _inputs(raw)["text_features"].update(dtype="int64"),
        r"inputs\.text_features must be floating, got 'int64'",
    )
    _assert_rejected(
        report,
        lambda raw: _inputs(raw)["null_text_features"].update(dtype="float64"),
        r"inputs\.null_text_features: float64 .* != text_features ",
    )
    _assert_rejected(
        report,
        lambda raw: _inputs(raw)["null_text_mask"].update(shape=[1, 2]),
        r"inputs\.null_text_mask: bool \[1, 2\] != text_mask bool \[1, 3\]",
    )


def test_null_text(report) -> None:
    """A manifest needs the null text as soon as one step guides one stream, and only then."""
    manifest = report.manifest
    inputs = {name: manifest.inputs[name] for name in manifest.inputs if "null" not in name}
    unguided = (StreamGuidance(1.0, 1.0),) * NUM_STEPS
    replace(manifest, inputs=inputs, schedule=replace(manifest.schedule, guidance=unguided))
    for last in (StreamGuidance(1.0, 0.0), StreamGuidance(0.0, 1.0)):
        schedule = replace(manifest.schedule, guidance=(*unguided[1:], last))
        with pytest.raises(EvidenceError, match=r"inputs\.null_text_features is missing"):
            replace(manifest, inputs=inputs, schedule=schedule)


def _record(shape: tuple[int, ...], dtype: torch.dtype) -> dict:
    return TensorRecord.from_tensor(torch.zeros(shape, dtype=dtype)).to_dict()


def test_ledger_tensor_kinds_keep_one_dtype(report) -> None:
    # An FP32 velocity next to BF16 latents is valid when every step records it so.
    raw = json.loads(report.to_json())
    for entry in _steps(raw):
        entry["guided_velocity"] = {
            "video": _record(VIDEO_SHAPE, torch.float32),
            "audio": _record(AUDIO_SHAPE, torch.float32),
        }
    _reseal_ledger(raw)
    assert parse_evidence(raw).verdict == "pass"

    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[7]["guided_velocity"].update(video=_record(VIDEO_SHAPE, torch.float32)),
            _reseal_ledger(raw),
        ),
        r"ledger\.steps\[7\]\.guided_velocity\.video: dtype float32 != bfloat16 of "
        r"ledger\.steps\[0\]\.guided_velocity\.video",
    )
    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[29]["latent_after"].update(audio=_record(AUDIO_SHAPE, torch.float32)),
            _reseal_ledger(raw),
        ),
        r"ledger\.steps\[29\]\.latent_after\.audio: dtype float32 != bfloat16 of "
        r"ledger\.steps\[0\]\.latent_before\.video",
    )
    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[3]["renoise_draws"][1].update(noise=_record(AUDIO_SHAPE, torch.int32)),
            _reseal_ledger(raw),
        ),
        r"ledger\.steps\[3\]\.renoise_draws\[1\]\.noise: dtype int32 is not floating",
    )


def test_negative_report_verdicts_rejected(report) -> None:
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[41].update(verdict="fail"),
        r"report\.verdict: pass while comparison\(s\) \[41\] did not pass",
    )
    _assert_rejected(
        report,
        lambda raw: raw.update(first_failure=0),
        r"report\.first_failure: expected None, got 0",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[0].update(lhs_role="bf16_candidate"),
        r"comparisons\[0\]: \(bf16_candidate, native_free_run\) not allowed",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[2]["metrics"].update(bitwise_equal=False),
        r"comparisons\[2\]: metrics\.bitwise_equal claims different bytes",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[0]["metrics"].update(numel=1, finite_lhs=1, finite_rhs=1),
        r"comparisons\[0\]: metrics\.numel 1 != lhs numel 120",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[0]["lhs"].update(nan_count=1),
        r"comparisons\[0\]: lhs: records non-finite values",
    )


def test_accuracy_pass_needs_threshold_ref(report) -> None:
    raw = json.loads(report.to_json())
    raw["report_kind"] = "forward_accuracy"
    for entry in raw["comparisons"]:
        entry.update(
            lhs_role="bf16_candidate",
            rhs_role="fp32_reference",
            threshold={
                "threshold_id": "sana25.next_latent",
                "registry_version": 1,
                "kind": "ws1_tier",
            },
        )
    assert parse_evidence(raw).report_kind == "forward_accuracy"

    # The threshold kind, not the report kind, decides whether a count is needed.
    raw["comparisons"][3]["metrics"]["violations"] = None
    for kind in ("forward_accuracy", "gradient_accuracy"):
        raw["report_kind"] = kind
        with pytest.raises(EvidenceError, match="needs measured violations"):
            parse_evidence(raw)
    raw["report_kind"] = "forward_accuracy"
    raw["comparisons"][3]["threshold"] = dict(raw["comparisons"][3]["threshold"], kind="measured")
    assert parse_evidence(raw).verdict == "pass"
    raw["comparisons"][3]["threshold"] = dict(raw["comparisons"][3]["threshold"], kind="ws1_tier")
    raw["comparisons"][3]["threshold"] = None
    with pytest.raises(
        EvidenceError, match=r"comparisons\[3\]\.threshold: forward_accuracy needs a threshold"
    ):
        parse_evidence(raw)

    # A threshold reference alone is not a measurement.
    raw["comparisons"][3]["threshold"] = raw["comparisons"][2]["threshold"]
    raw["comparisons"][3]["metrics"].update(max_abs=None, rel_l2=None, cosine=None, violations=None)
    with pytest.raises(
        EvidenceError,
        match=r"comparisons\[3\]\.metrics: forward_accuracy needs measured "
        r"max_abs, rel_l2, cosine, violations to pass",
    ):
        parse_evidence(raw)
    raw["comparisons"][3]["metrics"].update(max_abs=0.0, rel_l2=0.0, cosine=1.0, violations=2)
    with pytest.raises(EvidenceError, match=r"comparisons\[3\]: verdict: 2 element\(s\) violate"):
        parse_evidence(raw)


def test_accuracy_pass_follows_the_limit_kind(report) -> None:
    """A rule 2 limit has no element count, and cosine is needed only where defined (§3)."""
    raw = json.loads(report.to_json())
    raw["report_kind"] = "official_drift"
    for entry in raw["comparisons"]:
        entry.update(
            lhs_role="native_candidate",
            rhs_role="official_reference",
            threshold={
                "threshold_id": "sana25.video.self_attn.out",
                "registry_version": 2,
                "kind": "measured",
            },
        )
    metrics = raw["comparisons"][3]["metrics"]
    # Rule 2: rel L2 and max abs / ref RMS, no element-wise violation count.
    metrics.update(max_abs=0.3, rel_l2=0.01, cosine=0.9999, violations=None)
    assert parse_evidence(raw).verdict == "pass"
    missing_cosine = r"comparisons\[3\]\.metrics: official_drift needs measured cosine to pass"
    # Equal but nonzero sides: max_abs is 0, yet cosine is 1 and must be recorded.
    metrics.update(max_abs=0.0, rel_l2=0.0, cosine=None)
    with pytest.raises(EvidenceError, match=missing_cosine):
        parse_evidence(raw)
    # Cosine is defined wherever both sides hold a nonzero element.
    metrics.update(max_abs=0.3, rel_l2=0.01, cosine=None)
    with pytest.raises(EvidenceError, match=missing_cosine):
        parse_evidence(raw)
    # Both sides all zero: cosine is 0/0, undefined; rule 6 still passes them.
    side = raw["comparisons"][3]["rhs"]
    zeros = TensorRecord.from_tensor(
        torch.zeros(side["shape"], dtype=getattr(torch, side["dtype"]))
    ).to_dict()
    raw["comparisons"][3].update(lhs=dict(zeros), rhs=dict(zeros))
    metrics.update(max_abs=0.0, rel_l2=0.0, cosine=None)
    assert parse_evidence(raw).verdict == "pass"


def test_signed_zero_claim_is_verified(tmp_path) -> None:
    store = TensorStore(tmp_path)
    zeros = store.put(torch.tensor([0.0, -0.0]))
    assert TensorRecord.from_dict(zeros.to_dict()).all_zero
    assert store.verify(zeros) is None
    nonzero = store.put(torch.tensor([1.0, -0.0]))
    assert store.verify(replace(nonzero, all_zero=True)) is not None
    huge = TensorRecord(dtype="bfloat16", shape=(2**40,), sha256="0" * 64)
    assert not huge.all_zero


def test_tier_threshold_needs_a_count_in_any_report_kind(report) -> None:
    """official_drift may use a WS1 tier, e.g. the FP32 reduction tier of rule 2."""
    raw = json.loads(report.to_json())
    raw["report_kind"] = "official_drift"
    for entry in raw["comparisons"]:
        entry.update(
            lhs_role="native_candidate",
            rhs_role="official_reference",
            threshold={"threshold_id": "x", "registry_version": 2, "kind": "ws1_tier"},
        )
    raw["comparisons"][3]["metrics"]["violations"] = None
    with pytest.raises(EvidenceError, match="official_drift needs measured violations"):
        parse_evidence(raw)


def test_threshold_ref_names_a_known_kind() -> None:
    with pytest.raises(EvidenceError, match="kind"):
        ThresholdRef("x", 1, "rule2")
    with pytest.raises(EvidenceError, match="kind"):
        ThresholdRef.from_dict({"threshold_id": "x", "registry_version": 1}, context="t")


def test_all_zero_claim_reports_a_bad_count_first() -> None:
    with pytest.raises(EvidenceError, match="nan_count"):
        TensorRecord(dtype="bfloat16", shape=(2,), sha256="0" * 64, nan_count="0", all_zero=True)


def test_negative_empty_comparison_rejected(report) -> None:
    empty = TensorRecord.from_tensor(torch.empty(0, dtype=torch.bfloat16)).to_dict()

    def compare_empty(raw: dict) -> None:
        _comparisons(raw)[0].update(lhs=empty, rhs=empty)
        _comparisons(raw)[0]["metrics"].update(numel=0, finite_lhs=0, finite_rhs=0)

    _assert_rejected(
        report, compare_empty, r"comparisons\[0\]\.metrics: numel must be an integer >= 1"
    )


def test_negative_replay_must_follow_ledger(report) -> None:
    def rhs_from_other_step(raw: dict) -> None:
        other = _steps(raw)[1]["latent_after"]["video"]
        _comparisons(raw)[0].update(lhs=other, rhs=other)

    _assert_rejected(
        report,
        rhs_from_other_step,
        r"comparisons\[0\]\.rhs: is not the ledger latent_after\.video of step 0",
    )
    _assert_rejected(
        report,
        lambda raw: raw.update(ledger=None),
        r"ledger: trajectory_replay needs the step ledger",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw).pop(7),
        r"comparisons: no latent_after comparison for \(step, stream\) \[\(3, 'audio'\)\]",
    )
    # A NaN anywhere in the ledger step fails the replay at that step.
    _assert_rejected(
        report,
        lambda raw: (
            _steps(raw)[5]["guided_velocity"]["video"].update(nan_count=1),
            _reseal_ledger(raw),
        ),
        r"comparisons\[10\]\.verdict: ledger\.steps\[5\]\.guided_velocity\.video records "
        r"non-finite values",
    )


def _velocity_comparison(raw: dict, step: int, field: str, stream: str) -> dict:
    entry = json.loads(json.dumps(_comparisons(raw)[2 * step]))
    tensor = _steps(raw)[step][field][stream]
    entry.update(stream=stream, tensor=f"{field}.{stream}", lhs=tensor, rhs=tensor)
    numel = 1
    for dim in tensor["shape"]:
        numel *= dim
    entry["metrics"].update(numel=numel, finite_lhs=numel, finite_rhs=numel)
    return entry


def test_replay_compares_named_ledger_fields(report) -> None:
    raw = json.loads(report.to_json())
    extra = [
        _velocity_comparison(raw, 0, field, stream)
        for field in ("cond_velocity", "null_velocity", "guided_velocity")
        for stream in STREAMS
    ]
    _comparisons(raw)[2:2] = extra
    assert parse_evidence(raw).verdict == "pass"

    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[0].update(tensor="cond_velocity.video"),
        r"comparisons\[0\]\.rhs: is not the ledger cond_velocity\.video of step 0",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[0].update(tensor="next_latent"),
        r"comparisons\[0\]\.tensor: 'next_latent' is not '<field>\.video'",
    )
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[0].update(tensor="latent_after.audio"),
        r"comparisons\[0\]\.tensor: 'latent_after\.audio' is not '<field>\.video'",
    )
    # The last update runs no null call, so it has no null velocity to compare.
    _assert_rejected(
        report,
        lambda raw: _comparisons(raw)[-1].update(tensor="null_velocity.audio"),
        r"comparisons\[59\]\.tensor: step 29 has no null_velocity",
    )


def test_negative_unordered_comparisons_rejected(report) -> None:
    def fail_steps_reversed(raw: dict) -> None:
        for index in (2 * 3, 2 * 20):
            _comparisons(raw)[index].update(verdict="fail")
        _comparisons(raw).reverse()
        raw.update(verdict="fail", first_failure=2 * (29 - 20) + 1)

    _assert_rejected(
        report,
        fail_steps_reversed,
        r"comparisons\[2\]\.step: step 28 follows step 29; comparisons must be ordered by step",
    )


def test_operator_scope_report_without_ledger(tmp_path) -> None:
    store = TensorStore(tmp_path)
    reference = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    lhs, rhs = store.put(reference + 1e-3), store.put(reference)
    manifest = EvidenceManifest.create(
        case_id="operator-linear-attention",
        split="calibration",
        profile=CPU_PROFILE,
        reference=SourceRevision("NVlabs/Sana", "21146e6d9b154bb9e5821d8c8f4f22afec7746d6"),
        candidate=SourceRevision("RL-Align/RL-Kernel", "synthetic"),
        artifacts={"base_weights": BASE_WEIGHTS},
        adapter=AdapterProvenance.base("base_weights"),
        inputs={"x": rhs},
        tool="tests/models/sana_video25",
        tool_version="1",
        evidence_scope="operator",
    )
    comparison = Comparison(
        boundary="linear_attention.out",
        stream="shared",
        tensor="out",
        step=None,
        lhs_role="bf16_candidate",
        rhs_role="fp32_reference",
        lhs=lhs,
        rhs=rhs,
        metrics=ComparisonMetrics(
            numel=6,
            max_abs=1e-3,
            rel_l2=1e-4,
            cosine=1.0,
            finite_lhs=6,
            finite_rhs=6,
            bitwise_equal=False,
            violations=0,
        ),
        verdict="pass",
        threshold=ThresholdRef("sana25.linear_attention.out", 1, "ws1_tier"),
    )
    report = EvidenceReport.create(
        report_kind="forward_accuracy", manifest=manifest, comparisons=[comparison]
    )
    assert (report.verdict, report.first_failure) == ("pass", None)
    assert parse_evidence(json.loads(report.to_json())).to_json() == report.to_json()
    verify_tensors(report, store)


def test_negative_unknown_schema_versions_rejected(tmp_path, report) -> None:
    _assert_rejected(
        report,
        lambda raw: raw.update(schema_version="sana_video25.evidence.v99"),
        r"^schema_version: unsupported schema version 'sana_video25\.evidence\.v99'",
    )
    _assert_rejected(
        report,
        lambda raw: raw["manifest"].update(schema_version="sana_video25.evidence.v0"),
        r"^manifest\.schema_version: unsupported schema version",
    )
    _assert_rejected(
        report,
        lambda raw: raw["ledger"].update(schema_version="sana_video25.evidence.v0"),
        r"^ledger\.schema_version: unsupported schema version",
    )
    path = tmp_path / "doc.json"
    path.write_text('{"schema_version": "sana_video25.evidence.v99", "kind": "report"}')
    with pytest.raises(EvidenceError, match="unsupported schema version"):
        load_evidence(path)


def test_negative_malformed_json_files_rejected(tmp_path) -> None:
    cases = {
        '{"schema_version": "sana_video25.evidence.v1", "kind": "manifest", "split": NaN}': (
            "invalid evidence JSON"
        ),
        '{"schema_version": "sana_video25.evidence.v1", "kind": "manifest", "kind": "x"}': (
            "invalid evidence JSON"
        ),
        '{"schema_version": "sana_video25.evidence.v1", "kind": "trace"}': "kind must be one of",
    }
    path = tmp_path / "doc.json"
    for text, match in cases.items():
        path.write_text(text)
        with pytest.raises(EvidenceError, match=match):
            load_evidence(path)
    path.write_bytes(b'{"kind": "\xff"}')
    with pytest.raises(EvidenceError, match="not UTF-8 text"):
        load_evidence(path)


def test_synthetic_report_round_trips_and_validates(tmp_path, report, store) -> None:
    verify_tensors(report, store)
    path = tmp_path / "report.json"
    path.write_text(report.to_json(), encoding="utf-8")
    loaded = load_evidence(path)
    assert isinstance(loaded, EvidenceReport)
    assert loaded.to_json() == report.to_json()

    # The manifest and the ledger are also standalone documents.
    for document in (report.manifest, report.ledger):
        assert parse_evidence(json.loads(document.to_json())).to_json() == document.to_json()

    # The released rescale, which the stub denoiser of the report does not apply.
    schedule = replace(report.manifest.schedule, video_cfg_rescale=0.7)
    assert Schedule.from_dict(schedule.to_dict()) == schedule

    # The same seed rebuilds byte-identical evidence.
    again = _make_synthetic_report(TensorStore(tmp_path / "again"))
    assert again.to_json() == report.to_json()

    ledger = report.ledger
    assert ledger.manifest_digest == report.manifest.compute_digest()
    draws = [draw.stream for record in ledger.steps for draw in record.renoise_draws]
    assert len(ledger.steps) == NUM_STEPS and len(draws) == 2 * (NUM_STEPS - 1)
    assert draws[:2] == ["video", "audio"] and ledger.steps[-1].renoise_draws == ()
    assert len(report.comparisons) == 2 * NUM_STEPS


def test_negative_corrupt_tensors_rejected(report, store) -> None:
    # One flipped bit in a stored tensor.
    audio = report.ledger.steps[7].latent_after.audio
    path = store.path_for(audio.sha256)
    payload = path.read_bytes()
    path.write_bytes(bytes([payload[0] ^ 0x80]) + payload[1:])
    with pytest.raises(EvidenceError, match=r"recorded [0-9a-f]{64}, recomputed sha256"):
        verify_tensors(report, store)
    path.write_bytes(payload)

    # The digest does not cover the non-finite counts; the store check recomputes them.
    inputs = dict(report.manifest.inputs)
    video = inputs["video_latent_init"]
    forged = replace(
        report.manifest, inputs={**inputs, "video_latent_init": replace(video, nan_count=1)}
    )
    with pytest.raises(EvidenceError, match=r"video_latent_init\.nan_count: records 1, stored"):
        verify_tensors(forged, store)

    # Same sha256 and byte count under another shape must not reuse a cached result.
    forged = replace(
        report.manifest, inputs={**inputs, "zz_same_sha": replace(video, shape=(4, 2, 3, 5, 1))}
    )
    with pytest.raises(EvidenceError, match=r"zz_same_sha: recorded [0-9a-f]{64}, recomputed"):
        verify_tensors(forged, store)

    store.path_for(inputs["text_mask"].sha256).unlink()
    with pytest.raises(EvidenceError, match=r"manifest\.inputs\.text_mask: no stored bytes"):
        verify_tensors(report, store)


@pytest.mark.parametrize("field", ["max_abs", "rel_l2"])
def test_negative_error_metrics_rejected(field) -> None:
    with pytest.raises(EvidenceError, match="nonnegative"):
        replace(ComparisonMetrics.identical(1), **{field: -0.01})
