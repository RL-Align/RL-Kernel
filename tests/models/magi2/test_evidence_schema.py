# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview versioned evidence schema and comparison (RFC #1114 row 04)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.models.magi2.evidence import (
    DEFAULT_MODEL_ID,
    SCHEMA_VERSION,
    BaseTrajectory,
    EvidenceError,
    EvidenceManifest,
    EvidenceTrace,
    StepRecord,
    StreamTrajectory,
    TensorRecord,
    TensorSummary,
    TraceMismatchError,
    assert_traces_equal,
    compare_traces,
    tensor_digest,
)


def _make_manifest(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    profile: str = "magi2-cuda-strict-v1",
    code_revision: str = "073c84f2102ec3c9287623113a103c14402770ad",
    adapter_version: str = "base-v0",
    runtime_device: str = "NVIDIA H20",
) -> EvidenceManifest:
    return EvidenceManifest.create(
        model_id=model_id,
        profile=profile,
        code_revision=code_revision,
        weights_revision="2dea51b64db47ee5b4402d36fd90829a0c58913b",
        adapter_version=adapter_version,
        runtime={
            "backend": "cuda",
            "device": runtime_device,
            "topology": "CP8/EP8",
            "dtype": "bfloat16",
            "deterministic_flags": {"strict_mode": True},
        },
        scheduler_config={
            "solver": "flow_unipc",
            "order": 2,
            "solver_type": "bh2",
            "shift": 7.0,
            "num_inference_steps": 100,
        },
    )


def _make_synthetic_trace(
    *,
    num_steps: int = 4,
    seed: int = 42,
    manifest: EvidenceManifest | None = None,
    perturb_step: int | None = None,
    perturb_key: str | None = None,
) -> EvidenceTrace:
    gen = torch.Generator().manual_seed(seed)
    steps: list[StepRecord] = []
    for step_idx in range(num_steps):
        vid = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.bfloat16)
        aud = torch.randn((1, 8, 16), generator=gen, dtype=torch.float32)
        pred_vid = torch.randn((1, 4, 2, 4, 4), generator=gen, dtype=torch.float32)
        pred_aud = torch.randn((1, 8, 16), generator=gen, dtype=torch.float32)

        if perturb_step == step_idx:
            if perturb_key == "video_latent":
                vid = vid + 0.125
            elif perturb_key == "guided_audio_velocity":
                pred_aud = pred_aud + 1e-3

        tensors = {
            "video_latent": TensorRecord.from_tensor(
                vid,
                key="video_latent",
                modality="video",
                layer=0,
                operator="denoise_step_in",
            ),
            "audio_latent": TensorRecord.from_tensor(
                aud,
                key="audio_latent",
                modality="audio",
                layer=0,
                operator="denoise_step_in",
            ),
            "guided_video_velocity": TensorRecord.from_tensor(
                pred_vid,
                key="guided_video_velocity",
                modality="video",
                layer=39,
                operator="cfg_velocity",
            ),
            "guided_audio_velocity": TensorRecord.from_tensor(
                pred_aud,
                key="guided_audio_velocity",
                modality="audio",
                layer=39,
                operator="cfg_velocity",
            ),
        }
        steps.append(
            StepRecord(
                step=step_idx,
                timestep=999 - step_idx * 10,
                tensors=tensors,
                scheduler_state={
                    "video": {"cursor": step_idx, "order": 1 if step_idx == 0 else 2},
                    "audio": {"cursor": step_idx, "order": 1 if step_idx == 0 else 2},
                },
            )
        )
    return EvidenceTrace.create(
        manifest=manifest if manifest is not None else _make_manifest(),
        steps=steps,
    )


def test_passing_trace_round_trips_json_and_manifest_jsonl() -> None:
    trace = _make_synthetic_trace(num_steps=5)
    assert trace.manifest.schema_version == SCHEMA_VERSION

    # Full single-JSON round-trip.
    as_json = trace.to_json()
    reloaded = EvidenceTrace.from_json(as_json)
    assert reloaded == trace
    assert_traces_equal(trace, reloaded, require_same_runtime=True)

    # Split manifest.json + trajectory.jsonl round-trip.
    manifest_text = trace.to_manifest_json()
    jsonl_text = trace.to_trajectory_jsonl()
    assert len(jsonl_text.strip().splitlines()) == 5
    reloaded_split = EvidenceTrace.from_manifest_and_jsonl(manifest_text, jsonl_text)
    assert reloaded_split == trace
    assert_traces_equal(trace, reloaded_split, require_same_runtime=True)


def test_negative_changed_tensor_hash_reports_first_step_and_key() -> None:
    expected = _make_synthetic_trace(num_steps=4, seed=42)
    actual = _make_synthetic_trace(
        num_steps=4,
        seed=42,
        perturb_step=2,
        perturb_key="guided_audio_velocity",
    )

    report = compare_traces(expected, actual)
    assert report.matched is False
    assert report.kind == "tensor_digest_mismatch"
    assert report.step == 2
    assert report.tensor_key == "guided_audio_velocity"
    assert report.modality == "audio"
    assert report.layer == 39
    assert report.operator == "cfg_velocity"
    assert report.expected != report.actual

    with pytest.raises(TraceMismatchError) as exc_info:
        assert_traces_equal(expected, actual)
    assert exc_info.value.report == report


def test_negative_wrong_model_and_profile_identity_detected() -> None:
    expected = _make_synthetic_trace(num_steps=3)

    wrong_model = _make_synthetic_trace(
        num_steps=3,
        manifest=_make_manifest(model_id="magi2-480b-flagship"),
    )
    rep_model = compare_traces(expected, wrong_model)
    assert not rep_model.matched
    assert rep_model.kind == "identity_mismatch"
    assert "model_id" in rep_model.message

    wrong_profile = _make_synthetic_trace(
        num_steps=3,
        manifest=_make_manifest(profile="magi2-rocm-strict-v1"),
    )
    rep_profile = compare_traces(expected, wrong_profile)
    assert not rep_profile.matched
    assert rep_profile.kind == "identity_mismatch"
    assert "profile" in rep_profile.message

    stale_adapter = _make_synthetic_trace(
        num_steps=3,
        manifest=_make_manifest(adapter_version="lora-step-1"),
    )
    rep_adapter = compare_traces(expected, stale_adapter)
    assert not rep_adapter.matched
    assert rep_adapter.kind == "identity_mismatch"
    assert "adapter_version" in rep_adapter.message

    wrong_code = _make_synthetic_trace(
        num_steps=3,
        manifest=_make_manifest(code_revision="deadbeef" * 5),
    )
    rep_code = compare_traces(expected, wrong_code)
    assert not rep_code.matched
    assert rep_code.kind == "identity_mismatch"
    assert "code_revision" in rep_code.message


def test_negative_missing_and_duplicate_steps_detected() -> None:
    trace = _make_synthetic_trace(num_steps=4)

    # Missing step 2 in JSON deserialization fails validation immediately.
    raw_missing = trace.to_dict()
    raw_missing["steps"] = [
        raw_missing["steps"][0],
        raw_missing["steps"][1],
        raw_missing["steps"][3],
    ]
    with pytest.raises(EvidenceError, match="incomplete or truncated trace"):
        EvidenceTrace.from_dict(raw_missing, validate=True)

    # Even if loaded unvalidated, validate=False structural comparison reports step=2.
    unvalidated_missing = EvidenceTrace.from_dict(raw_missing, validate=False)
    rep_missing = compare_traces(trace, unvalidated_missing, validate=False)
    assert not rep_missing.matched
    assert rep_missing.kind == "step_sequence_mismatch"
    assert rep_missing.step == 2

    # Duplicate step 1 fails validation immediately.
    raw_dup = trace.to_dict()
    raw_dup["steps"] = [
        raw_dup["steps"][0],
        raw_dup["steps"][1],
        raw_dup["steps"][1],
        raw_dup["steps"][2],
    ]
    with pytest.raises(EvidenceError, match="duplicate step index"):
        EvidenceTrace.from_dict(raw_dup, validate=True)

    # Even if loaded unvalidated, validate=False comparison catches duplicate step=1.
    unvalidated_dup = EvidenceTrace.from_dict(raw_dup, validate=False)
    rep_dup = compare_traces(trace, unvalidated_dup, validate=False)
    assert not rep_dup.matched
    assert rep_dup.kind == "step_sequence_mismatch"
    assert rep_dup.step == 1

    # Shorter sealed trace (3 steps vs 4 steps) reports step=3.
    shorter = EvidenceTrace.create(manifest=_make_manifest(), steps=trace.steps[:3])
    rep_trunc = compare_traces(trace, shorter)
    assert not rep_trunc.matched
    assert rep_trunc.kind == "step_sequence_mismatch"
    assert rep_trunc.step == 3

    # Truncating trailing lines of trajectory.jsonl is rejected by manifest.expected_steps.
    manifest_text = trace.to_manifest_json()
    truncated_jsonl = "\n".join(trace.to_trajectory_jsonl().splitlines()[:2]) + "\n"
    with pytest.raises(EvidenceError, match="incomplete or truncated trace"):
        EvidenceTrace.from_manifest_and_jsonl(manifest_text, truncated_jsonl, validate=True)

    # Even two identically truncated split traces fail default comparison validation.
    unval_a = EvidenceTrace.from_manifest_and_jsonl(manifest_text, truncated_jsonl, validate=False)
    unval_b = EvidenceTrace.from_manifest_and_jsonl(manifest_text, truncated_jsonl, validate=False)
    with pytest.raises(EvidenceError, match="incomplete or truncated trace"):
        compare_traces(unval_a, unval_b)


def test_negative_nonfinite_summaries_and_tensors_rejected() -> None:
    # Tensor containing NaN or Inf rejected when constructing TensorRecord.
    nan_tensor = torch.tensor([1.0, float("nan"), 2.0], dtype=torch.float32)
    with pytest.raises(EvidenceError, match="non-finite"):
        TensorRecord.from_tensor(nan_tensor, key="video_latent", modality="video")

    inf_tensor = torch.tensor([1.0, float("inf")], dtype=torch.bfloat16)
    with pytest.raises(EvidenceError, match="non-finite"):
        TensorRecord.from_tensor(inf_tensor, key="video_latent", modality="video")

    # Direct TensorSummary with nonfinite_count > 0 or NaN/Inf field rejected.
    with pytest.raises(EvidenceError, match="non-finite summary"):
        TensorSummary(min_val=0.0, max_val=1.0, mean_val=0.5, l2_norm=1.0, nonfinite_count=1)
    with pytest.raises(EvidenceError, match="must be finite"):
        TensorSummary(min_val=0.0, max_val=float("inf"), mean_val=0.5, l2_norm=1.0)
    with pytest.raises(EvidenceError, match="must be finite"):
        TensorSummary(min_val=float("nan"), max_val=1.0, mean_val=0.5, l2_norm=1.0)

    # Tampered JSON summary with nonfinite_count=2 rejected during deserialization.
    trace = _make_synthetic_trace(num_steps=2)
    raw = trace.to_dict()
    raw["steps"][1]["tensors"][0]["summary"]["nonfinite_count"] = 2
    with pytest.raises(EvidenceError, match="non-finite summary"):
        EvidenceTrace.from_dict(raw)


def test_negative_corrupted_digest_chain_and_tampered_manifest_rejected() -> None:
    trace = _make_synthetic_trace(num_steps=3)

    # Tampering with a single tensor hash without resealing breaks step_digest chain.
    raw = trace.to_dict()
    raw["steps"][1]["tensors"][0]["sha256"] = "a" * 64
    with pytest.raises(EvidenceError, match="corrupted step_digest"):
        EvidenceTrace.from_dict(raw)

    # Tampering with manifest breaks manifest_digest.
    raw_m = trace.to_dict()
    raw_m["manifest"]["profile"] = "tampered-profile"
    with pytest.raises(EvidenceError, match="corrupted manifest_digest"):
        EvidenceTrace.from_dict(raw_m)

    # Unsupported schema version rejected.
    raw_v = trace.to_dict()
    raw_v["manifest"]["schema_version"] = "magi2-preview-evidence-v999"
    with pytest.raises(EvidenceError, match="unsupported schema_version"):
        EvidenceTrace.from_dict(raw_v)

    # Invalid JSON rejected with EvidenceError.
    with pytest.raises(EvidenceError, match="invalid trace JSON"):
        EvidenceTrace.from_json("{not valid json")
    with pytest.raises(EvidenceError, match="invalid trajectory JSONL"):
        EvidenceTrace.from_manifest_and_jsonl(trace.to_manifest_json(), "{bad line\n")

    # Swapping manifest.json from trace A with trajectory.jsonl from trace B must fail
    # because the step chain is seeded with manifest.manifest_digest.
    trace_b = _make_synthetic_trace(
        num_steps=3,
        manifest=_make_manifest(profile="magi2-other-profile-v1"),
    )
    with pytest.raises(EvidenceError, match="corrupted step_digest"):
        EvidenceTrace.from_manifest_and_jsonl(
            trace.to_manifest_json(),
            trace_b.to_trajectory_jsonl(),
        )


def test_default_validation_rejects_tampered_zeroed_and_empty_traces() -> None:
    trace = _make_synthetic_trace(num_steps=2)

    # Tampered summary on an unvalidated trace is rejected by default (validate=True).
    raw = trace.to_dict()
    raw["steps"][0]["tensors"][0]["summary"]["mean_val"] += 1.0
    tampered = EvidenceTrace.from_dict(raw, validate=False)
    with pytest.raises(EvidenceError, match="corrupted step_digest"):
        assert_traces_equal(trace, tampered)

    # Zeroed digests on actual trace are rejected by default.
    zero_digest = "0" * 64
    zeroed_steps = tuple(replace(s, step_digest=zero_digest) for s in trace.steps)
    zeroed = EvidenceTrace(manifest=trace.manifest, steps=zeroed_steps, trace_digest=zero_digest)
    with pytest.raises(EvidenceError, match="corrupted step_digest"):
        assert_traces_equal(trace, zeroed)

    # Two empty traces are rejected by default instead of comparing as matched.
    empty = EvidenceTrace(manifest=trace.manifest, steps=(), trace_digest=zero_digest)
    with pytest.raises(EvidenceError, match="at least one step"):
        compare_traces(empty, empty)


def test_byte_identical_tensors_ignore_summary_mean_thread_drift() -> None:
    # Reproduce CPU thread-count mean_val sensitivity (same bytes/sha256, slightly
    # different float reduction order) and verify compare_traces reports a match.
    x = torch.randn(4096, 1024, generator=torch.Generator().manual_seed(0))
    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rec_a = TensorRecord.from_tensor(x, key="x", modality="video", layer=0, operator="block")
        torch.set_num_threads(4)
        rec_b = TensorRecord.from_tensor(x, key="x", modality="video", layer=0, operator="block")
    finally:
        torch.set_num_threads(orig_threads)

    assert rec_a.sha256 == rec_b.sha256
    # Also force a guaranteed 1-ULP mean_val difference so the test exercises summary
    # immunity even on single-core CI runners where set_num_threads(4) is capped at 1.
    rec_b_diff_mean = replace(
        rec_b,
        summary=replace(rec_b.summary, mean_val=rec_a.summary.mean_val + 1e-15),
    )
    trace_a = EvidenceTrace.create(
        manifest=_make_manifest(),
        steps=[StepRecord(step=0, timestep=999, tensors=[rec_a])],
    )
    trace_b = EvidenceTrace.create(
        manifest=_make_manifest(),
        steps=[StepRecord(step=0, timestep=999, tensors=[rec_b_diff_mean])],
    )
    assert_traces_equal(trace_a, trace_b)


def test_first_mismatch_follows_execution_order_not_alphabetical() -> None:
    # block.2.out executes before block.10.out; alphabetically "block.10.out" < "block.2.out".
    t2 = torch.ones((2, 4), dtype=torch.float32)
    t10 = torch.full((2, 4), 2.0, dtype=torch.float32)

    exp_step = StepRecord(
        step=0,
        timestep=999,
        tensors=[
            TensorRecord.from_tensor(t2, key="block.2.out", modality="video", layer=2),
            TensorRecord.from_tensor(t10, key="block.10.out", modality="video", layer=10),
        ],
    )
    act_step = StepRecord(
        step=0,
        timestep=999,
        tensors=[
            TensorRecord.from_tensor(t2 + 1.0, key="block.2.out", modality="video", layer=2),
            TensorRecord.from_tensor(t10 + 1.0, key="block.10.out", modality="video", layer=10),
        ],
    )
    exp_trace = EvidenceTrace.create(manifest=_make_manifest(), steps=[exp_step])
    act_trace = EvidenceTrace.create(manifest=_make_manifest(), steps=[act_step])

    # Execution order must survive both single-JSON and split manifest+JSONL round-trips.
    exp_reloaded = EvidenceTrace.from_manifest_and_jsonl(
        exp_trace.to_manifest_json(), exp_trace.to_trajectory_jsonl()
    )
    act_reloaded = EvidenceTrace.from_json(act_trace.to_json())
    assert list(exp_reloaded.steps[0].tensors.keys()) == ["block.2.out", "block.10.out"]

    rep = compare_traces(exp_reloaded, act_reloaded)
    assert not rep.matched
    assert rep.kind == "tensor_digest_mismatch"
    assert rep.step == 0
    assert rep.tensor_key == "block.2.out"
    assert rep.layer == 2


def test_missing_or_extra_tensor_key_reports_step_and_key() -> None:
    trace = _make_synthetic_trace(num_steps=2)
    step1_tensors = dict(trace.steps[1].tensors)
    del step1_tensors["audio_latent"]
    modified_step1 = replace(trace.steps[1], tensors=step1_tensors)
    missing_key_trace = EvidenceTrace.create(
        manifest=trace.manifest,
        steps=(trace.steps[0], modified_step1),
    )

    rep = compare_traces(trace, missing_key_trace)
    assert not rep.matched
    assert rep.kind == "missing_tensor_key"
    assert rep.step == 1
    assert rep.tensor_key == "audio_latent"
    assert rep.modality == "audio"

    # Reverse direction reports extra_tensor_key.
    rep_rev = compare_traces(missing_key_trace, trace)
    assert not rep_rev.matched
    assert rep_rev.kind == "extra_tensor_key"
    assert rep_rev.step == 1
    assert rep_rev.tensor_key == "audio_latent"


def test_attribution_drift_non_contiguous_roundtrip_overflow_and_complex_rejection() -> None:
    trace = _make_synthetic_trace(num_steps=3)

    # Layer/operator attribution drift is caught as tensor_metadata_mismatch.
    t_step1 = dict(trace.steps[1].tensors)
    t_step1["video_latent"] = replace(t_step1["video_latent"], layer=7)
    drifted = EvidenceTrace.create(
        manifest=trace.manifest,
        steps=(trace.steps[0], replace(trace.steps[1], tensors=t_step1), trace.steps[2]),
    )
    rep = compare_traces(trace, drifted)
    assert not rep.matched
    assert rep.kind == "tensor_metadata_mismatch"
    assert rep.step == 1
    assert rep.tensor_key == "video_latent"
    assert "layer" in rep.message

    # Non-contiguous trace round-trips symmetrically when require_contiguous_steps=False.
    sparse_steps = (trace.steps[0], replace(trace.steps[2], step=2))
    sparse = EvidenceTrace.create(
        manifest=_make_manifest(),
        steps=sparse_steps,
        require_contiguous_steps=False,
    )
    reloaded = EvidenceTrace.from_json(sparse.to_json(), require_contiguous_steps=False)
    assert reloaded == sparse
    reloaded_jsonl = EvidenceTrace.from_manifest_and_jsonl(
        sparse.to_manifest_json(),
        sparse.to_trajectory_jsonl(),
        require_contiguous_steps=False,
    )
    assert reloaded_jsonl == sparse
    assert_traces_equal(sparse, reloaded_jsonl, require_contiguous_steps=False)

    # Huge 400-digit integer JSON literal raises EvidenceError (not OverflowError).
    raw = trace.to_dict()
    raw["steps"][0]["tensors"][0]["summary"]["max_val"] = int("9" * 400)
    with pytest.raises(EvidenceError, match="must be finite"):
        EvidenceTrace.from_dict(raw)

    # Complex tensor is rejected by TensorSummary.from_tensor (consistent with SUPPORTED_DTYPES).
    with pytest.raises(EvidenceError, match="unsupported tensor dtype"):
        TensorSummary.from_tensor(torch.complex(torch.ones(4), torch.ones(4)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tensor_digest_is_device_invariant_between_cpu_and_cuda() -> None:
    gen = torch.Generator().manual_seed(7)
    t_bf16 = torch.randn((2, 8, 16), generator=gen, dtype=torch.bfloat16)
    t_fp32 = torch.randn((2, 8, 16), generator=gen, dtype=torch.float32)

    assert tensor_digest(t_bf16) == tensor_digest(t_bf16.cuda())
    assert tensor_digest(t_fp32) == tensor_digest(t_fp32.cuda())
    # Distinct shapes with identical flattened bytes produce distinct digests.
    assert tensor_digest(t_fp32) != tensor_digest(t_fp32.reshape(16, 16))
    # Verify JSON is strictly valid without NaN tokens.
    rec = TensorRecord.from_tensor(t_bf16.cuda(), key="video_latent", modality="video")
    parsed = json.loads(json.dumps(rec.to_dict(), allow_nan=False))
    assert parsed["sha256"] == rec.sha256


def _generated_request():
    rng = torch.Generator().manual_seed(165402)

    def stream(shape, shift):
        grid = torch.linspace(1.0, 0.0, 11)
        grid = shift * grid / (1 + (shift - 1) * grid)
        return StreamTrajectory(
            torch.randn(11, *shape, generator=rng),
            torch.randn(10, *shape, generator=rng),
            grid[:-1] * 1000,
            grid[:-1] - grid[1:],
            seed=165402 + shift,
        )

    return BaseTrajectory(
        {},
        stream((48, 2, 3, 4), 7),
        stream((7, 64), 3),
        EvidenceManifest.create(
            model_id="magi2-482b",
            profile="synthetic",
            code_revision="9fb295044974",
            weights_revision="generated",
            adapter_version="v0",
            runtime={"quality": "exact", "sp_size": 8, "ep_size": 1},
            scheduler_config={"steps": 10, "video_shift": 7, "audio_shift": 3},
            expected_steps=10,
        ),
    )


def test_base_requires_both_streams_and_engine_record():
    sample = _generated_request()
    with pytest.raises(EvidenceError, match="magi2_packed_sequence"):
        sample.seal()
    bad = replace(sample.audio, step_sizes=sample.audio.step_sizes.bfloat16())
    with pytest.raises(EvidenceError, match="FP32"):
        replace(sample, audio=bad).seal()
    short = replace(sample.video, latents=sample.video.latents[:-1])
    with pytest.raises(EvidenceError, match="video latents"):
        replace(sample, video=short).seal()


@pytest.fixture
def engine_request(monkeypatch):
    """Stop pinned SGLang (9fb295044974) at the capture hook, before the DiT."""
    import os
    from types import SimpleNamespace

    sample = _generated_request()
    path = os.environ.get("MAGI2_SYNTHETIC_PACK")
    if path:
        packed = torch.load(path, map_location="cpu", weights_only=True)["magi2_packed_sequence"]
    else:
        prefix = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2."
        from importlib import import_module

        pytest.importorskip(
            "sglang", reason="packing integration needs SGLang or MAGI2_SYNTHETIC_PACK"
        )
        stage = import_module(prefix + "base_denoising")
        rollout = import_module(prefix + "base_rollout")

        class Captured(Exception):
            pass

        def receive(**kwargs):
            raise Captured(kwargs["pos_cond_kwargs"]["magi2_packed_sequence"])

        monkeypatch.setattr(rollout, "init_rollout_env_if_enabled", receive)
        monkeypatch.setattr(stage, "prepare_magi2_rollout", lambda *a, **kw: None)
        rng = torch.Generator().manual_seed(165402)
        batch = SimpleNamespace(
            latents=sample.video.latents[0],
            audio_latents=sample.audio.latents[0],
            prompt_embeds=[torch.randn(5, 5120, generator=rng)],
            fps=24,
            rollout=True,
            rollout_return_denoising_env=True,
            extra={"magi2_conditions": {"ref_images": [torch.randn(48, 1, 2, 3, generator=rng)]}},
        )
        with pytest.raises(Captured) as captured:
            stage.Magi2BaseDenoisingStage._denoise_once(
                SimpleNamespace(transformer=SimpleNamespace(size=8)),
                batch,
                SimpleNamespace(pipeline_config=None),
                transformer=None,
            )
        packed = captured.value.args[0]
    return _split_request(sample, packed)


def _split_request(sample, packed):
    # The response builder removes one batch dimension from a single request.
    ranks = {"coords": 3, "static_rows": 3, "text": 3, "modality": 2, "time_ids": 2}
    for key, rank in ranks.items():
        assert packed[key].ndim == rank and packed[key].shape[0] == 1, key
    env = {k: t[0] if isinstance(t, torch.Tensor) else t for k, t in packed.items()}
    return replace(sample, pos_cond_kwargs={"magi2_packed_sequence": env})


@pytest.fixture
def packed_request():
    # Unit data only. Replay the shapes and tags observed at the pinned hook
    # with zero payloads so schema coverage never requires an engine install.
    return _split_request(
        _generated_request(),
        {
            "coords": torch.zeros(1, 48, 10),
            "static_rows": torch.zeros(1, 17, 64),
            "text": torch.zeros(1, 11, 5120),
            "modality": torch.tensor([[0] * 24 + [1] * 7 + [2] * 5 + [0] * 6 + [2] * 6]),
            "time_ids": torch.tensor([[0] * 24 + [1] * 7 + [2] * 17]),
            "valid": 42,
        },
    )


@pytest.mark.parametrize("shape", [(48, 10), (2, 48, 10)])
def test_bad_capture_batch(packed_request, shape):
    packed = packed_request.pos_cond_kwargs["magi2_packed_sequence"]
    with pytest.raises(AssertionError, match="coords"):
        _split_request(packed_request, {**packed, "coords": torch.zeros(shape)})


def test_sglang_packing_integration(engine_request, packed_request):
    captured = engine_request.pos_cond_kwargs["magi2_packed_sequence"]
    expected = packed_request.pos_cond_kwargs["magi2_packed_sequence"]
    for key in ("modality", "time_ids"):
        assert torch.equal(captured[key], expected[key])
    _check_trace(engine_request)


def test_base_trace(packed_request):
    _check_trace(packed_request)


def _check_trace(packed_request):
    record = packed_request
    trace = record.seal()
    restored = EvidenceTrace.from_dict(json.loads(json.dumps(trace.to_dict())))
    assert_traces_equal(trace, restored)
    assert record.compare(record).matched
    assert trace.steps[0].scheduler_state["valid"] == 42
    assert trace.steps[0].tensors["shared.static_rows"].shape == (17, 64)
    assert trace.steps[0].tensors["video.timestep"].dtype == "float32"
    assert "audio.final_latent" in trace.steps[-1].tensors
    assert not record.compare(replace(record, audio=replace(record.audio, seed=1))).matched


@pytest.mark.parametrize("stream,step,token", [("video", 2, 13), ("audio", 4, 5)])
def test_base_first_error(packed_request, stream, step, token):
    current = getattr(packed_request, stream)
    changed = current.velocities.clone()
    row = changed[step]
    if stream == "video":
        row = row.flatten(1).T
    row[token, 1] += 1
    changed[-1].add_(1)
    other = replace(packed_request, **{stream: replace(current, velocities=changed)})
    report = packed_request.compare(other)
    assert (report.step, report.modality, report.global_row) == (step, stream, token)
    assert report.tensor_key == f"{stream}.velocity"


def test_base_record_boundaries(packed_request):
    record = packed_request
    packed = record.pos_cond_kwargs["magi2_packed_sequence"]

    def change(**fields):
        return replace(record, pos_cond_kwargs={"magi2_packed_sequence": {**packed, **fields}})

    with pytest.raises(EvidenceError, match="packed length"):
        change(valid=49).seal()
    with pytest.raises(EvidenceError, match="static rows"):
        change(static_rows=packed["static_rows"][:-1]).seal()
    # Reference images keep video modality with clean (2) time ids.
    assert (packed["modality"][36:42] == 0).all()
    assert (packed["time_ids"][36:42] == 2).all()
    tags = packed["modality"].clone()
    tags[36] = 2
    with pytest.raises(EvidenceError, match="packed text"):
        change(modality=tags).seal()
    tags[36] = 0
    tags[42] = 0
    with pytest.raises(EvidenceError, match="padding"):
        change(modality=tags).seal()
    times = packed["time_ids"].clone()
    times[36] = 0
    with pytest.raises(EvidenceError, match="time ids"):
        change(time_ids=times).seal()
    coords = packed["coords"].clone()
    coords[7, 1] += 1
    assert record.compare(change(coords=coords)).global_row == 7
    final = record.audio.latents.clone()
    final[-1, 3, 7] += 1
    report = record.compare(replace(record, audio=replace(record.audio, latents=final)))
    assert (report.step, report.tensor_key, report.global_row) == (9, "audio.final_latent", 3)


@pytest.mark.parametrize("field", ["latent", "timestep", "step_size"])
def test_audio_input_before_both_velocities(packed_request, field):
    video = packed_request.video
    audio = packed_request.audio
    inputs = getattr(audio, field + "s").clone()
    if field == "latent":
        inputs[0, 3, 0] += 1
    else:
        inputs[0] += 1
    other = replace(
        packed_request,
        video=replace(video, velocities=video.velocities + 1),
        audio=replace(audio, velocities=audio.velocities + 1, **{field + "s": inputs}),
    )
    report = packed_request.compare(other)
    assert (report.step, report.modality, report.tensor_key) == (0, "audio", f"audio.{field}")
    if field == "latent":
        assert report.global_row == 3
