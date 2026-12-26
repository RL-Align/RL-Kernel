# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU round-trip and corruption tests for the Kandinsky evidence trace schema."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.models.kandinsky.evidence import (
    TRACE_SCHEMA_VERSION,
    AdapterProvenance,
    BranchTrace,
    EvidenceError,
    EvidenceTrace,
    StepTrace,
    StreamSchedulerState,
    TensorRecord,
    tensor_digest,
)


def _record(
    name: str,
    role: str,
    shape: tuple[int, ...],
    layout: str,
    *,
    value: float = 0.0,
    dtype: torch.dtype = torch.float32,
    mask: dict | None = None,
) -> TensorRecord:
    tensor = (
        torch.arange(
            int(torch.tensor(shape).prod().item()),
            dtype=dtype,
        ).reshape(shape)
        if value == 0.0
        else torch.full(shape, value, dtype=dtype)
    )
    return TensorRecord.from_tensor(
        tensor,
        name=name,
        role=role,
        layout=layout,
        mask=mask,
    )


def _step(index: int, branch_names: tuple[str, ...] = ("positive", "negative")) -> StepTrace:
    video_shape = (1, 16, 2, 4, 4)
    audio_shape = (1, 40, 6)
    branches = {}
    for branch_name in branch_names:
        sign = 1.0 if branch_name == "positive" else -1.0
        branches[branch_name] = BranchTrace(
            name=branch_name,
            video_velocity=_record(
                f"step{index}.{branch_name}.video_velocity",
                "video_velocity",
                video_shape,
                "BCTHW",
                value=sign,
            ),
            audio_velocity=_record(
                f"step{index}.{branch_name}.audio_velocity",
                "audio_velocity",
                audio_shape,
                "BCL",
                value=sign,
            ),
        )
    return StepTrace(
        step=index,
        video_scheduler=StreamSchedulerState(
            stream="video",
            cursor=index,
            timestep=1000.0 - 20.0 * index,
            sigma=1.0 - 0.02 * index,
        ),
        audio_scheduler=StreamSchedulerState(
            stream="audio",
            cursor=index,
            timestep=999.0 - 20.0 * index,
            sigma=1.0 - 0.02 * index,
        ),
        video_latent=_record(
            f"step{index}.video_latent",
            "video_latent",
            video_shape,
            "BCTHW",
            mask={"kind": "clean_tail", "shape": [1, 31], "token_type": 1},
        ),
        audio_latent=_record(
            f"step{index}.audio_latent",
            "audio_latent",
            audio_shape,
            "BCL",
        ),
        branches=branches,
        guided_video_velocity=_record(
            f"step{index}.guided_video_velocity",
            "guided_video_velocity",
            video_shape,
            "BCTHW",
        ),
        guided_audio_velocity=_record(
            f"step{index}.guided_audio_velocity",
            "guided_audio_velocity",
            audio_shape,
            "BCL",
        ),
        next_video_latent=_record(
            f"step{index}.next_video_latent",
            "next_video_latent",
            video_shape,
            "BCTHW",
        ),
        next_audio_latent=_record(
            f"step{index}.next_audio_latent",
            "next_audio_latent",
            audio_shape,
            "BCL",
        ),
    )


def _trace() -> EvidenceTrace:
    inputs = (
        _record(
            "initial_video_latent",
            "video_latent",
            (1, 16, 2, 4, 4),
            "BCTHW",
            mask={"kind": "conditioning", "dtype": "bool", "shape": [1, 4]},
        ),
        _record("initial_audio_latent", "audio_latent", (1, 40, 6), "BCL"),
    )
    adapter = AdapterProvenance.lora(
        base_digest="a" * 64,
        adapter_digest="b" * 64,
        rank=32,
        alpha=32.0,
        scale=1.0,
        merge_mode="unmerged",
        target_modules=("to_query", "to_key", "to_value", "out_layer"),
    )
    return EvidenceTrace.create(
        run_id="run-17",
        profile="kandinsky-6.0-lite-5s",
        checkpoint_digest="c" * 64,
        component_digests={"transformer": "1" * 64, "vae": "2" * 64},
        code_revision="e143b40f",
        device="cuda:0",
        driver="580.00",
        dtype="bfloat16",
        attention_route="sdpa",
        deterministic_flags={"cudnn_benchmark": False, "tf32": False},
        scheduler_config={
            "shift": 5.0,
            "num_train_timesteps": 1000,
            "time_shift_type": "exponential",
        },
        initial_rng_state={"seed": 17, "video_generator": "seeded", "audio_generator": "seeded"},
        inputs=inputs,
        adapter=adapter,
        steps=(_step(0), _step(1)),
    )


def test_synthetic_trace_round_trip():
    trace = _trace()
    assert trace.schema_version == TRACE_SCHEMA_VERSION
    assert len(trace.steps) == 2
    assert len(trace.digest) == 64

    serialized = trace.to_json()
    loaded = EvidenceTrace.from_json_text(serialized)
    assert loaded.digest == trace.digest
    assert loaded.to_dict() == trace.to_dict()
    assert loaded.adapter == trace.adapter
    assert loaded.steps[0].branches["positive"].video_velocity.digest == (
        trace.steps[0].branches["positive"].video_velocity.digest
    )
    assert loaded.steps[1].video_scheduler.cursor == 1
    assert loaded.steps[1].audio_scheduler.cursor == 1
    loaded.validate()

    payload = json.loads(serialized)
    assert payload["schema_version"] == TRACE_SCHEMA_VERSION
    assert set(payload["steps"][0]["branches"]) == {"positive", "negative"}
    assert payload["steps"][0]["video_latent"]["mask"]["kind"] == "clean_tail"
    assert payload["adapter"]["merge_mode"] == "unmerged"


def _payload() -> dict:
    return json.loads(_trace().to_json())


def _create_evidence(**overrides):
    trace = _trace()
    kwargs = {
        "run_id": trace.run_id,
        "profile": trace.profile,
        "checkpoint_digest": trace.checkpoint_digest,
        "component_digests": dict(trace.component_digests),
        "code_revision": trace.code_revision,
        "device": trace.device,
        "driver": trace.driver,
        "dtype": trace.dtype,
        "attention_route": trace.attention_route,
        "deterministic_flags": dict(trace.deterministic_flags),
        "scheduler_config": dict(trace.scheduler_config),
        "initial_rng_state": dict(trace.initial_rng_state),
        "inputs": trace.inputs,
        "adapter": trace.adapter,
        "steps": trace.steps,
    }
    kwargs.update(overrides)
    return EvidenceTrace.create(**kwargs)


def test_rejects_missing_fields():
    mutations = [
        lambda data: data.pop("adapter"),
        lambda data: data.pop("steps"),
        lambda data: data.pop("digest"),
        lambda data: data["steps"][0].pop("video_scheduler"),
        lambda data: data["steps"][0].pop("video_latent"),
        lambda data: data["steps"][0]["video_latent"].pop("digest"),
        lambda data: data["steps"][0]["video_latent"].pop("nonfinite_count"),
        lambda data: data["steps"][0]["branches"]["positive"].pop("audio_velocity"),
        lambda data: data["inputs"][0].pop("mask"),
        lambda data: data["adapter"].pop("base_digest"),
    ]
    for mutate in mutations:
        data = _payload()
        mutate(data)
        with pytest.raises(EvidenceError, match="missing field"):
            EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][0]["branches"].pop("negative")
    with pytest.raises(EvidenceError, match="same branch set"):
        EvidenceTrace.from_dict(data)


def test_rejects_unknown_fields():
    data = _payload()
    data["unexpected"] = True
    with pytest.raises(EvidenceError, match="unknown field"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][0]["extra"] = 1
    with pytest.raises(EvidenceError, match="unknown field"):
        EvidenceTrace.from_dict(data)


def test_rejects_reordered_steps():
    data = _payload()
    data["steps"][0], data["steps"][1] = data["steps"][1], data["steps"][0]
    with pytest.raises(EvidenceError, match="ordered"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][1]["step"] = 7
    with pytest.raises(EvidenceError, match="ordered"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][0], data["steps"][1] = data["steps"][1], data["steps"][0]
    data["steps"][0]["step"] = 0
    data["steps"][1]["step"] = 1
    with pytest.raises(EvidenceError, match="scheduler cursors must match step indices"):
        EvidenceTrace.from_dict(data)


def test_rejects_corrupted_digests():
    data = _payload()
    data["digest"] = "f" * 64
    with pytest.raises(EvidenceError, match="corrupted trace digest"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][1]["digest"] = "f" * 64
    with pytest.raises(EvidenceError, match="corrupted digest for step 1"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][0]["video_latent"]["digest"] = "e" * 64
    with pytest.raises(EvidenceError, match="corrupted digest for step 0"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["inputs"][0]["digest"] = "d" * 64
    with pytest.raises(EvidenceError, match="corrupted trace digest"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][0]["video_latent"]["mask"]["kind"] = "tampered"
    with pytest.raises(EvidenceError, match="corrupted digest for step 0"):
        EvidenceTrace.from_dict(data)


def test_rejects_reordered_scheduler_cursors():
    step0 = replace(
        _step(0),
        video_scheduler=StreamSchedulerState("video", 1, 1000.0, 1.0),
        audio_scheduler=StreamSchedulerState("audio", 1, 999.0, 1.0),
    )
    step1 = replace(
        _step(1),
        video_scheduler=StreamSchedulerState("video", 0, 980.0, 0.98),
        audio_scheduler=StreamSchedulerState("audio", 0, 979.0, 0.98),
    )
    with pytest.raises(EvidenceError, match="scheduler cursors must match step indices"):
        _create_evidence(steps=(step0, step1))


def test_rejects_swapped_tensor_roles():
    step = _step(0)
    branch = step.branches["positive"]
    with pytest.raises(EvidenceError, match="role must be"):
        BranchTrace(
            name="positive",
            video_velocity=branch.audio_velocity,
            audio_velocity=branch.video_velocity,
        )
    with pytest.raises(EvidenceError, match="role must be"):
        replace(
            step,
            video_latent=step.audio_latent,
            audio_latent=step.video_latent,
        )


@pytest.mark.parametrize(
    "field,empty",
    [
        ("inputs", ()),
        ("deterministic_flags", {}),
        ("scheduler_config", {}),
        ("initial_rng_state", {}),
    ],
)
def test_rejects_empty_evidence(field: str, empty):
    with pytest.raises(EvidenceError, match="must not be empty"):
        _create_evidence(**{field: empty})


def test_single_branch_trace_is_supported():
    trace = _create_evidence(steps=(_step(0, ("positive",)), _step(1, ("positive",))))
    assert set(trace.steps[0].branches) == {"positive"}
    loaded = EvidenceTrace.from_json_text(trace.to_json())
    assert set(loaded.steps[0].branches) == {"positive"}
    assert loaded.to_dict() == trace.to_dict()


def test_rejects_inconsistent_branch_sets():
    with pytest.raises(EvidenceError, match="same branch set"):
        _create_evidence(steps=(_step(0, ("positive",)), _step(1)))


def test_tensor_record_rejects_nonfinite_values():
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(EvidenceError, match="non-finite"):
            TensorRecord.from_tensor(
                torch.tensor([value]),
                name="x",
                role="video_velocity",
                layout="B",
            )
    record = TensorRecord.from_tensor(torch.ones(2), name="x", role="video_velocity", layout="B")
    assert record.nonfinite_count == 0
    corrupted = record.to_dict()
    corrupted["nonfinite_count"] = 1
    with pytest.raises(EvidenceError, match="non-finite"):
        TensorRecord.from_dict(corrupted)


def test_invalid_schema_version_and_trace_metadata():
    data = _payload()
    data["schema_version"] = "kandinsky6-trace-v2"
    with pytest.raises(EvidenceError, match="schema_version"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["checkpoint_digest"] = "not-a-digest"
    with pytest.raises(EvidenceError, match="checkpoint_digest"):
        EvidenceTrace.from_dict(data)

    data = _payload()
    data["steps"][0]["branches"]["positive"]["name"] = "negative"
    with pytest.raises(EvidenceError, match="does not match"):
        EvidenceTrace.from_dict(data)


def test_trace_schema_is_profile_agnostic():
    trace = _create_evidence(profile="kandinsky-6.0-pro-5s")
    assert trace.profile == "kandinsky-6.0-pro-5s"
    loaded = EvidenceTrace.from_json_text(trace.to_json())
    assert loaded.profile == "kandinsky-6.0-pro-5s"
    assert loaded.digest == trace.digest
    assert loaded.to_dict() == trace.to_dict()


def test_tensor_digest_sensitivity_and_bf16():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    digest = tensor_digest(base, layout="BC")
    assert tensor_digest(base.clone(), layout="BC") == digest
    assert tensor_digest(base + 1.0, layout="BC") != digest
    assert tensor_digest(base, layout="CB") != digest
    assert tensor_digest(base.reshape(4, 3), layout="BC") != digest

    bf16 = torch.ones((2, 3), dtype=torch.bfloat16)
    record = TensorRecord.from_tensor(bf16, name="latent", role="video_latent", layout="BC")
    assert record.dtype == "bfloat16"
    assert record.shape == (2, 3)
    loaded = TensorRecord.from_dict(record.to_dict())
    assert loaded == record

    with pytest.raises(EvidenceError, match="keys must be strings"):
        TensorRecord.from_tensor(
            bf16,
            name="latent",
            role="video_latent",
            layout="BC",
            mask={1: "not-a-string-key"},
        )


def test_tensor_digest_handles_expanded_and_sliced_single_element():
    timestep = torch.tensor([1000.0])
    expanded = torch.tensor(1000.0).expand(1)
    assert expanded.stride(-1) == 0
    assert tensor_digest(expanded, layout="B") == tensor_digest(timestep, layout="B")
    expanded_two = timestep.expand(2)
    assert expanded_two.stride(-1) == 0
    assert tensor_digest(expanded_two, layout="B") == tensor_digest(
        torch.tensor([1000.0, 1000.0]), layout="B"
    )

    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sliced = base[:1, 0]
    assert sliced.stride(-1) == 4
    assert tensor_digest(sliced, layout="B") == tensor_digest(torch.tensor([0.0]), layout="B")
    record = TensorRecord.from_tensor(sliced, name="timestep", role="timestep", layout="B")
    assert record.shape == (1,)
    assert record.digest == tensor_digest(sliced, layout="B")
    expanded_record = TensorRecord.from_tensor(
        expanded, name="timestep", role="timestep", layout="B"
    )
    assert expanded_record.shape == (1,)
    assert expanded_record.digest == tensor_digest(timestep, layout="B")


def test_adapter_provenance_validation_and_round_trip():
    base = AdapterProvenance.base("a" * 64)
    assert AdapterProvenance.from_dict(base.to_dict()) == base

    lora = AdapterProvenance.lora(
        base_digest="a" * 64,
        adapter_digest="b" * 64,
        rank=32,
        alpha=32.0,
        scale=1.0,
        merge_mode="fused",
        target_modules=("to_query", "out_layer"),
    )
    assert AdapterProvenance.from_dict(lora.to_dict()) == lora

    with pytest.raises(EvidenceError, match="base adapter"):
        AdapterProvenance(
            kind="base",
            base_digest="a" * 64,
            adapter_digest="b" * 64,
            rank=32,
            alpha=32.0,
            scale=1.0,
            merge_mode="base",
            target_modules=(),
        )
    with pytest.raises(EvidenceError, match="merge_mode"):
        AdapterProvenance.lora(
            base_digest="a" * 64,
            adapter_digest="b" * 64,
            rank=32,
            alpha=32.0,
            scale=1.0,
            merge_mode="base",
            target_modules=("to_query",),
        )
    with pytest.raises(EvidenceError, match="rank"):
        AdapterProvenance.lora(
            base_digest="a" * 64,
            adapter_digest="b" * 64,
            rank=0,
            alpha=32.0,
            scale=1.0,
            merge_mode="fused",
            target_modules=("to_query",),
        )
    with pytest.raises(EvidenceError, match="target_modules"):
        AdapterProvenance.lora(
            base_digest="a" * 64,
            adapter_digest="b" * 64,
            rank=32,
            alpha=32.0,
            scale=1.0,
            merge_mode="fused",
            target_modules="to_query",
        )

    normalized = AdapterProvenance.lora(
        base_digest="a" * 64,
        adapter_digest="b" * 64,
        rank=32,
        alpha=32,
        scale=1,
        merge_mode="fused",
        target_modules=("to_query",),
    )
    assert isinstance(normalized.alpha, float)
    assert isinstance(normalized.scale, float)


def test_scheduler_state_normalizes_numeric_fields():
    state = StreamSchedulerState("video", 0, 1000, 1)
    assert isinstance(state.timestep, float)
    assert isinstance(state.sigma, float)


def test_rejects_nested_mapping_non_string_keys():
    with pytest.raises(EvidenceError, match="keys must be strings"):
        _create_evidence(scheduler_config={"per_step": {2: "a"}})
    with pytest.raises(EvidenceError, match="keys must be strings"):
        _create_evidence(initial_rng_state={"nested": [{"2": "a", 10: "b"}]})


def test_enum_fields_reject_unhashable_values():
    with pytest.raises(EvidenceError, match="unsupported tensor dtype"):
        TensorRecord(
            name="x",
            role="r",
            dtype=[],
            shape=(1,),
            layout="B",
            digest="a" * 64,
            device="cpu",
        )
    with pytest.raises(EvidenceError, match="invalid scheduler stream"):
        StreamSchedulerState([], 0, 1.0, 1.0)
    with pytest.raises(EvidenceError, match="invalid adapter kind"):
        AdapterProvenance([], "a" * 64, None, None, None, None, "base", ())
    with pytest.raises(EvidenceError, match="invalid adapter merge_mode"):
        AdapterProvenance("base", "a" * 64, None, None, None, None, [], ())
    with pytest.raises(EvidenceError, match="unsupported run dtype"):
        _create_evidence(dtype=[])


def test_numeric_overflow_raises_evidence_error():
    with pytest.raises(EvidenceError, match="scheduler timestep"):
        StreamSchedulerState("video", 0, 10**400, 1.0)
    with pytest.raises(EvidenceError, match="adapter alpha"):
        AdapterProvenance.lora(
            base_digest="a" * 64,
            adapter_digest="b" * 64,
            rank=32,
            alpha=10**400,
            scale=1.0,
            merge_mode="fused",
            target_modules=("to_query",),
        )


def test_constructors_detach_mutable_inputs():
    mask = {"kind": "clean_tail", "nested": {"values": [1, 2]}}
    record = TensorRecord.from_tensor(
        torch.zeros(1),
        name="latent",
        role="video_latent",
        layout="B",
        mask=mask,
    )
    mask["nested"]["values"].append(3)
    assert record.mask["kind"] == "clean_tail"
    assert list(record.mask["nested"]["values"]) == [1, 2]
    with pytest.raises(TypeError):
        record.mask["nested"]["values"] = (9,)
    serialized = record.to_dict()
    serialized["mask"]["nested"]["values"].append(9)
    assert list(record.to_dict()["mask"]["nested"]["values"]) == [1, 2]

    original = _step(0)
    branches = dict(original.branches)
    step = replace(original, branches=branches)
    branches.clear()
    assert set(step.branches) == {"positive", "negative"}
    serialized_step = step.to_dict()
    serialized_step["branches"]["positive"]["video_velocity"]["digest"] = "f" * 64
    assert step.branches["positive"].video_velocity.digest != "f" * 64

    nested_config = {"per_step": {"2": "a"}}
    trace = _create_evidence(scheduler_config=nested_config)
    nested_config["per_step"]["2"] = "mutated"
    assert trace.scheduler_config["per_step"]["2"] == "a"
    with pytest.raises(TypeError):
        trace.scheduler_config["per_step"]["2"] = "mutated"
    trace_dict = trace.to_dict()
    trace_dict["scheduler_config"]["per_step"]["2"] = "mutated"
    assert trace.scheduler_config["per_step"]["2"] == "a"
    trace.validate()


def test_stream_scheduler_state_rejects_swapped_streams():
    with pytest.raises(EvidenceError, match="video_scheduler"):
        StepTrace(
            step=0,
            video_scheduler=StreamSchedulerState("audio", 0, 1.0, 1.0),
            audio_scheduler=StreamSchedulerState("audio", 0, 1.0, 1.0),
            video_latent=_record("v", "video_latent", (1, 2), "BC"),
            audio_latent=_record("a", "audio_latent", (1, 2), "BC"),
            branches={
                name: BranchTrace(
                    name=name,
                    video_velocity=_record("vv", "video_velocity", (1, 2), "BC"),
                    audio_velocity=_record("av", "audio_velocity", (1, 2), "BC"),
                )
                for name in ("positive", "negative")
            },
            guided_video_velocity=_record("gv", "guided_video_velocity", (1, 2), "BC"),
            guided_audio_velocity=_record("ga", "guided_audio_velocity", (1, 2), "BC"),
            next_video_latent=_record("nv", "next_video_latent", (1, 2), "BC"),
            next_audio_latent=_record("na", "next_audio_latent", (1, 2), "BC"),
        )
