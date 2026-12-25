# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 evidence schema (RFC #1208 row 02).

Every tensor here is synthetic, so a passing report is not model evidence. The negative controls
edit one thing in a valid JSON document and check the full path of the reported record.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import re
import struct
from dataclasses import replace

import pytest
import torch

from rl_engine.models.ltx.evidence import (
    REQUIRED_RUNTIME,
    SCHEMA_VERSION,
    AdapterIdentity,
    ComparisonMetrics,
    ComponentIdentity,
    EvidenceError,
    EvidenceManifest,
    EvidenceReport,
    EvidenceTrace,
    PassRecord,
    ProfileIds,
    StepRecord,
    StreamTensors,
    TensorRecord,
    TrajectoryPlan,
    VerdictRecord,
    check_step,
    step_digest,
    verify_tensors,
)
from rl_engine.models.ltx.guidance import (
    ONE_STAGE_AUDIO_GUIDANCE,
    ONE_STAGE_VIDEO_GUIDANCE,
    GuidanceParams,
    Perturbation,
)
from rl_engine.models.ltx.schedule import ONE_STAGE_SIGMAS

STREAMS = ("video", "audio")
LATENT_SHAPES = {"video": (1, 4, 3), "audio": (1, 3, 2)}
BASE_SHA, ADAPTER_SHA, OTHER_SHA = ("a" * 64, "b" * 64, "c" * 64)
TRANSFORMER = ComponentIdentity("Lightricks/LTX-2.5", "69ecadd4", BASE_SHA)
TEXT_ENCODER = ComponentIdentity("Lightricks/LTX-2.5", "69ecadd4", OTHER_SHA)
OPTIONAL_MASKS = ("context_mask", "attention_mask", "keyframes_mask")

# The one-stage passes, written out here instead of taken from row 05's planner.
VIDEO_STG = Perturbation("video_self_attn_value_passthrough", (28,))
AUDIO_STG = Perturbation("audio_self_attn_value_passthrough", (28,))
MODALITY_SKIPS = (Perturbation("skip_a2v_cross_attn"), Perturbation("skip_v2a_cross_attn"))
PASSES = (
    ("cond", False, ()),
    ("uncond", True, ()),
    ("ptb", False, (VIDEO_STG, AUDIO_STG)),
    ("mod", False, MODALITY_SKIPS),
)
ONE_CALL_PER_PASS = ((("cond", 0),), (("uncond", 0),), (("ptb", 0),), (("mod", 0),))
SHORT_SIGMAS = (1.0, 0.5, 0.0)


def _sha(value):
    """Hash canonical JSON without using the module under test."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _generator():
    return torch.Generator("cpu").manual_seed(17)


def _input_tensors(generator):
    """Return ``(name, stream, layout, tensor)`` for every input that both streams need."""
    inputs = []
    for stream, shape in LATENT_SHAPES.items():
        batch, tokens, _ = shape

        def draw(*size, dtype=torch.bfloat16):
            return torch.randn(size, generator=generator, dtype=torch.float32).to(dtype)

        axes = 3 if stream == "video" else 1
        inputs += [
            ("initial_noise", stream, "BTC", draw(*shape)),
            ("initial_latent", stream, "BTC", draw(*shape)),
            ("clean_latent", stream, "BTC", torch.zeros(shape, dtype=torch.bfloat16)),
            ("denoise_mask", stream, "BTC", torch.ones(batch, tokens, 1)),
            ("positions", stream, "BATE", draw(batch, axes, tokens, 2, dtype=torch.float32)),
            ("context_positive", stream, "BTC", draw(batch, 5, 4)),
            ("context_negative", stream, "BTC", draw(batch, 5, 4)),
        ]
    return inputs


RUN_IDS = itertools.count(1)


def _manifest(producer="native", inputs=None, sigmas=ONE_STAGE_SIGMAS, **changes):
    if inputs is None:
        inputs = tuple(
            TensorRecord.capture(tensor, name=name, layout=layout, stream=stream)
            for name, stream, layout, tensor in _input_tensors(_generator())
        )
    fields = dict(
        schema_version=SCHEMA_VERSION,
        case_id="synthetic-t2av",
        fixture_version="synthetic-v1",
        split="calibration",
        seed=17,
        run_id=f"{producer}-run",
        producer=producer,
        entry_point="rollout",
        state_source="own",
        code_repo="https://github.com/example/code",
        code_revision="c3a7efb18256cba2d76cc32f5b47811d7c9ad642",
        profiles=ProfileIds(f"{producer}-cpu-synthetic", "ltx-2.5-22b-dev", "synthetic-lora"),
        license_id="LTX-2.x-Community-2026-08-11",
        components={"transformer": TRANSFORMER, "text_encoder": TEXT_ENCODER},
        adapter=AdapterIdentity(ADAPTER_SHA, BASE_SHA, "unmerged", 16, 16.0, strength=1.0),
        runtime={
            "device_kind": "cpu",
            "device_name": "synthetic",
            "torch_version": "2.13.0",
            "compute_dtype": "bfloat16",
            "attention_route": "math",
            "max_batch_size": 1,
            "tf32": False,
            "deterministic": True,
        },
        inputs=inputs,
        absent_inputs=tuple(f"{stream}.{name}" for stream in STREAMS for name in OPTIONAL_MASKS),
        plan=TrajectoryPlan(
            height=1024,
            width=1536,
            num_frames=25,
            fps=24.0,
            sigmas=sigmas,
            video_guidance=ONE_STAGE_VIDEO_GUIDANCE,
            audio_guidance=ONE_STAGE_AUDIO_GUIDANCE,
            force_uncond_pass=False,
        ),
    )
    return EvidenceManifest(**{**fields, **changes})


@functools.lru_cache(maxsize=None)
def _manifest_json():
    return _manifest().to_json()


def _walk_to(document, path):
    """Return the container and the key that ``path`` names in a decoded JSON document."""
    keys = [
        int(i) if i else name for name, i in re.findall(r"([^.\[\]]+(?=[.\[]|$))|\[(\d+)\]", path)
    ]
    for key in keys[:-1]:
        document = document[key]
    return document, keys[-1]


def _get(document, path):
    container, key = _walk_to(document, path)
    return container[key]


def _set(document, path, value):
    container, key = _walk_to(document, path)
    container[key] = value


def _rejects(record_type, document, path, reason=""):
    with pytest.raises(EvidenceError) as caught:
        record_type.from_json(json.dumps(document))
    assert caught.value.path == path, caught.value
    assert reason in str(caught.value) and str(caught.value).startswith(path)


def _input_index(document, stream, name):
    keys = [(record["stream"], record["name"]) for record in document["inputs"]]
    return keys.index((stream, name))


# Tensor identity


def test_capture_hashes_a_documented_header_and_the_raw_bytes():
    tensor = torch.tensor([[1.0, -2.0], [0.0, -0.0]], dtype=torch.bfloat16)
    record = TensorRecord.capture(tensor, name="probe", layout="TC", stream="audio")
    payload = b'["TC","bfloat16",[2,2]]' + struct.pack("<4H", 0x3F80, 0xC000, 0x0000, 0x8000)
    assert record == TensorRecord(
        "probe", "audio", "TC", "bfloat16", (2, 2), hashlib.sha256(payload).hexdigest(), 0, 2
    )
    assert record.numel == 4


def test_tensor_identity_binds_layout_dtype_shape_and_bits():
    def digest(tensor, layout="TC"):
        return TensorRecord.capture(tensor, name="probe", layout=layout).sha256

    base = torch.zeros(2, 3, dtype=torch.float16)
    negative_zero = base.clone()
    negative_zero[1, 2] = -0.0
    variants = [
        digest(base),
        digest(base, "CT"),
        digest(base.reshape(3, 2)),
        digest(base.to(torch.bfloat16)),
        digest(negative_zero),
    ]
    assert len(set(variants)) == len(variants)

    strided = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2].t()
    assert not strided.is_contiguous()
    assert digest(strided) == digest(strided.contiguous().clone())

    record = TensorRecord.capture(base, name="probe", layout="TC")
    assert record.same_tensor(TensorRecord.capture(base, name="other", layout="TC", stream="video"))
    assert not record.same_tensor(TensorRecord.capture(base, name="probe", layout="CT"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_capture_accepts_one_element_with_any_stride(dtype):
    """PyTorch calls these views contiguous, but refuses to view their bytes. The pinned pipeline
    makes the first one: ``sigma.expand(batch)`` at batch size 1."""
    sigma, grid = torch.tensor(0.5, dtype=dtype), torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=dtype)
    for view, stride in (
        (sigma.expand(1), (0,)),
        (sigma.expand(1, 1, 1), (0, 0, 0)),
        (grid[1:2:2], (2,)),
    ):
        assert view.stride() == stride and view.is_contiguous()
        layout = "BTC"[: view.ndim]
        dense = torch.full(view.shape, 0.5, dtype=dtype)
        expected = TensorRecord.capture(dense, name="sigma", layout=layout)
        assert TensorRecord.capture(view, name="sigma", layout=layout) == expected


def test_scalar_has_an_empty_layout():
    """A loss or a CPS score is a 0-d tensor."""
    record = TensorRecord.capture(torch.tensor(1.0), name="loss", layout="")
    digest = hashlib.sha256(b'["","float32",[]]' + struct.pack("<f", 1.0)).hexdigest()
    assert record == TensorRecord("loss", None, "", "float32", (), digest, 0, 1)
    assert TensorRecord.from_json(record.to_json()) == record and record.numel == 1
    assert not record.same_tensor(TensorRecord.capture(torch.ones(1), name="loss", layout="B"))


@pytest.mark.parametrize(
    "tensor, layout, path",
    [
        (torch.zeros(2, 3), "BTC", "layout"),
        (torch.zeros(2, 3), "TT", "layout"),
        (torch.zeros(2, 3), "T3", "layout"),
        (torch.zeros(2, 0), "TC", "shape"),
        (torch.zeros(2), "", "layout"),
        (torch.tensor(0.0), "T", "layout"),
        (torch.zeros(2, 3, dtype=torch.complex64), "TC", "dtype"),
    ],
)
def test_capture_rejects_a_label_or_tensor_it_cannot_identify(tensor, layout, path):
    with pytest.raises(EvidenceError) as caught:
        TensorRecord.capture(tensor, name="probe", layout=layout)
    assert caught.value.path == path


def test_capture_counts_nonfinite_values_but_a_manifest_rejects_them():
    values = torch.tensor([[1.0, 0.0, -0.0, float("nan"), float("inf"), -float("inf")]])
    record = TensorRecord.capture(values, name="probe", layout="TC")
    assert (record.nonfinite_count, record.nonzero_count) == (3, 4)
    document = {**json.loads(record.to_json()), "nonzero_count": 2}
    _rejects(TensorRecord, document, "nonfinite_count", "outside [0, 2]")

    for i in range(14):
        document = json.loads(_manifest_json())
        document["inputs"][i]["nonfinite_count"] = 1
        _rejects(EvidenceManifest, document, f"inputs[{i}].nonfinite_count")


# Manifest


def test_manifest_records_every_input_of_the_run():
    """The maintainer's list for row 02, checked in the JSON itself."""
    document = json.loads(_manifest_json())
    names = "initial_noise context_positive context_negative clean_latent denoise_mask".split()
    recorded = {(record["name"], record["stream"]) for record in document["inputs"]}
    assert {(name, stream) for name in names for stream in STREAMS} <= recorded
    assert document["seed"] == 17
    assert {"video.context_mask", "audio.context_mask"} <= set(document["absent_inputs"])
    assert document["plan"]["sigmas"] == list(ONE_STAGE_SIGMAS)
    shared = {"stg_scale": 1.0, "modality_scale": 3.0, "rescale_scale": 0.7}
    shared |= {"stg_blocks": [28], "skip_step": 0}
    assert document["plan"]["video_guidance"] == {"cfg_scale": 3.0, **shared}
    assert document["plan"]["audio_guidance"] == {"cfg_scale": 7.0, **shared}
    assert document["fixture_version"] == "synthetic-v1"

    manifest = EvidenceManifest.from_json(_manifest_json())
    assert manifest == _manifest() and manifest.to_json() == _manifest_json()
    assert manifest.sha256 == _sha(document)
    assert manifest.plan.num_steps == 30
    assert manifest.input("context_negative", "audio").stream == "audio"
    with pytest.raises(EvidenceError, match="video.context_mask"):
        manifest.input("context_mask", "video")


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize(
    "name",
    [
        "initial_noise",
        "initial_latent",
        "clean_latent",
        "denoise_mask",
        "positions",
        "context_positive",
        "context_negative",
    ],
)
def test_manifest_requires_every_input(stream, name):
    document = json.loads(_manifest_json())
    del document["inputs"][_input_index(document, stream, name)]
    _rejects(EvidenceManifest, document, "inputs", f"{stream}.{name}")
    # Declaring a required input absent does not excuse it.
    document["absent_inputs"].append(f"{stream}.{name}")
    _rejects(EvidenceManifest, document, "inputs", f"{stream}.{name}")


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("name", OPTIONAL_MASKS)
def test_optional_mask_is_recorded_or_explicitly_absent(stream, name):
    document = json.loads(_manifest_json())
    document["absent_inputs"].remove(f"{stream}.{name}")
    _rejects(EvidenceManifest, document, "absent_inputs", f"{stream}.{name}")

    mask = TensorRecord.capture(torch.ones(1, 5), name=name, layout="BT", stream=stream)
    document["inputs"].append(json.loads(mask.to_json()))
    assert EvidenceManifest.from_json(json.dumps(document)).input(name, stream) == mask
    document["absent_inputs"].append(f"{stream}.{name}")
    _rejects(EvidenceManifest, document, "absent_inputs[5]", "also recorded")


def test_negative_context_may_be_absent_only_without_an_uncond_pass():
    document = json.loads(_manifest_json())
    for stream in STREAMS:
        del document["inputs"][_input_index(document, stream, "context_negative")]
        document["absent_inputs"].append(f"{stream}.context_negative")
        document["plan"][f"{stream}_guidance"]["cfg_scale"] = 1.0
    EvidenceManifest.from_json(json.dumps(document))
    document["plan"]["force_uncond_pass"] = True
    _rejects(EvidenceManifest, document, "inputs", "video.context_negative")


@pytest.mark.parametrize("name", ["initial_noise", "initial_latent", "clean_latent"])
def test_inputs_swapped_between_streams_are_rejected(name):
    document = json.loads(_manifest_json())
    video, audio = (document["inputs"][_input_index(document, s, name)] for s in STREAMS)
    video["stream"], audio["stream"] = "audio", "video"
    with pytest.raises(EvidenceError, match="shape"):
        EvidenceManifest.from_json(json.dumps(document))
    audio["stream"] = "audio"  # one swapped tag leaves a duplicate and a hole
    video_index = [record["name"] for record in document["inputs"]].index(name)
    _rejects(EvidenceManifest, document, f"inputs[{video_index + 7}]", "duplicate")


@pytest.mark.parametrize(
    "path, value, reason",
    [
        ("schema_version", "ltx-2.5-evidence-v99", "ltx-2.5-evidence-v1"),
        ("fixture_version", "", "nonempty"),
        ("producer", "vendor", "official"),
        ("entry_point", "eval", "training"),
        ("run_id", " ", "nonempty"),
        ("state_source", "official", "reference"),
        ("seed", True, "int"),
        ("license_id", "", "nonempty"),
        ("components.transformer.sha256", "a" * 63, "SHA-256"),
        ("components.transformer.revision", None, "str"),
        ("components.transformer.repo", "", "nonempty"),
        ("components.transformer", BASE_SHA, "object"),
        ("components", {}, "transformer"),
        ("runtime.compute_dtype", "bf16", "not supported"),
        ("runtime.max_batch_size", 0, "positive"),
        ("runtime.max_batch_size", "1", "positive"),
        ("runtime.tf32", None, "str, int, float, bool"),
        ("plan.fps", 24, "float"),
        ("plan.height", 0, "positive"),
        ("plan.video_guidance.cfg_scale", "3", "float"),
        ("plan.sigmas", [1.0], "two"),
        ("inputs[3].dtype", "bfloat16", "float32"),  # the denoise mask
        ("inputs[3].shape", [1, 4, 3], "expected (1, 4, 1)"),
        ("inputs[0].nonfinite_count", -1, "outside [0, 12]"),
        ("inputs[0].nonzero_count", 13, "outside [0, 12]"),
        ("inputs[0].nonzero_count", -1, "outside [0, 12]"),
        ("absent_inputs[1]", "video.context_mask", "duplicate"),
    ],
)
def test_manifest_rejects_a_wrong_value(path, value, reason):
    document = json.loads(_manifest_json())
    _set(document, path, value)
    _rejects(EvidenceManifest, document, path, reason)


def test_both_streams_have_one_batch_size():
    document = json.loads(_manifest_json())
    for record in document["inputs"][7:]:
        record["shape"][0] = 2
    _rejects(EvidenceManifest, document, "inputs[8].shape", "batch size")


def test_manifest_rejects_missing_and_unknown_keys():
    for key in json.loads(_manifest_json()):
        document = json.loads(_manifest_json())
        del document[key]
        _rejects(EvidenceManifest, document, key, "missing")
    for key in REQUIRED_RUNTIME:
        document = json.loads(_manifest_json())
        del document["runtime"][key]
        _rejects(EvidenceManifest, document, f"runtime.{key}", "missing")
    document = json.loads(_manifest_json())
    document["plan"]["shift"] = 1.0
    _rejects(EvidenceManifest, document, "plan.shift", "unknown")
    document = json.loads(_manifest_json())
    document["plan"]["audio_guidance"]["stg_blocks"] = []
    _rejects(EvidenceManifest, document, "plan.audio_guidance", "STG block")  # row 05's own rule
    document["plan"]["audio_guidance"]["stg_blocks"] = [48]
    _rejects(EvidenceManifest, document, "plan.audio_guidance", "STG block 48 is not an integer in")


@pytest.mark.parametrize(
    "index, value, reason",
    [
        (5, 0.9713582396507263 + 1e-12, "float32"),  # an FP64 grid that was never rounded
        (5, ONE_STAGE_SIGMAS[4], "decrease"),
        (5, 1e300, "float32"),
        (30, -0.5, "negative"),
    ],
)
def test_sigmas_are_a_decreasing_fp32_grid(index, value, reason):
    document = json.loads(_manifest_json())
    document["plan"]["sigmas"][index] = value
    _rejects(EvidenceManifest, document, f"plan.sigmas[{index}]", reason)


@pytest.mark.parametrize(
    "path, value, reported",
    [
        ("adapter", None, "profiles.adapter"),
        ("profiles.adapter", None, "profiles.adapter"),
        ("adapter.base_sha256", OTHER_SHA, "adapter.base_sha256"),
        ("adapter.merge_mode", "merged", "adapter.merge_mode"),
        ("adapter.rank", 0, "adapter.rank"),
        ("adapter.strength", None, "adapter.strength"),
        ("profiles.base", None, "profiles.base"),
        ("profiles.execution", " ", "profiles.execution"),
    ],
)
def test_adapter_provenance(path, value, reported):
    document = json.loads(_manifest_json())
    _set(document, path, value)
    _rejects(EvidenceManifest, document, reported)


def test_base_only_run_has_no_adapter():
    manifest = _manifest(adapter=None, profiles=ProfileIds("native", "ltx-2.5-22b-dev", None))
    assert EvidenceManifest.from_json(manifest.to_json()) == manifest


def test_runtime_and_inputs_accept_extra_entries():
    """Rows 06 and 07 add facts without a schema change, and the digest covers them."""
    document = json.loads(_manifest_json())
    document["runtime"] |= {"driver": "580.105.08", "route.linear": "aten::mm"}
    tokens = TensorRecord.capture(torch.arange(5)[None], name="token_ids", layout="BT")
    document["inputs"].append(json.loads(tokens.to_json()))
    manifest = EvidenceManifest.from_json(json.dumps(document))
    assert manifest.runtime["route.linear"] == "aten::mm"
    assert manifest.input("token_ids", None) == tokens
    assert manifest.sha256 != _manifest().sha256


def test_constructors_check_types_and_records_do_not_change():
    guidance = GuidanceParams(cfg_scale=3)
    plan = _manifest().plan
    for change, path in [
        ({"absent_inputs": ["video.context_mask"]}, "absent_inputs"),
        ({"components": [("transformer", TRANSFORMER)]}, "components"),
        ({"components": {"transformer": BASE_SHA}}, "components.transformer"),
        ({"profiles": ("native", "base", None)}, "profiles"),
        ({"plan": (plan,)}, "plan"),
    ]:
        with pytest.raises(EvidenceError) as caught:
            _manifest(**change)
        assert caught.value.path == path
    with pytest.raises(EvidenceError) as caught:
        TrajectoryPlan(8, 8, 1, 24.0, (1.0, 0.0), guidance, guidance, False)
    assert caught.value.path == "video_guidance.cfg_scale"
    with pytest.raises(TypeError):
        _manifest().runtime["tf32"] = True


@pytest.mark.parametrize(
    "text, reason",
    [
        ("", "invalid JSON"),
        ("{", "invalid JSON"),
        ("[]", "object"),
        ("null", "object"),
        ('{"seed": NaN}', "non-finite"),
        ("[" * 100_000, "invalid JSON"),
        (_manifest_json().replace('"seed": 17', '"seed": 17, "seed": 17'), "duplicate JSON key"),
    ],
    ids=str.split("empty open array null nan nested duplicate"),
)
def test_malformed_json_is_an_evidence_error(text, reason):
    with pytest.raises(EvidenceError, match=reason):
        EvidenceManifest.from_json(text)


# Trajectory


def _run(
    change=None, model_calls=ONE_CALL_PER_PASS, disabled=None, states=None, **manifest_changes
):
    """Build a synthetic trace and its tensors, keyed by paths that are written out here.

    ``change(path, tensor)`` may replace a tensor before it is recorded. ``disabled`` maps a step
    to the streams that skip it. ``states`` holds the tensors of another run, whose latents then
    start every step.
    """
    generator = _generator()
    tensors = {}

    def record(path, name, stream, layout, tensor):
        tensors[path] = tensor if change is None else change(path, tensor)
        return TensorRecord.capture(tensors[path], name=name, layout=layout, stream=stream)

    def latents(path, name, streams=STREAMS, reused=None):
        """Record a new tensor per stream, or the one at the path that ``reused`` gives."""
        records = []
        for stream in STREAMS:
            tensor = torch.randn(LATENT_SHAPES[stream], generator=generator).to(torch.bfloat16)
            if reused and stream in reused:
                tensor = tensors[reused[stream]]
            if states is not None and name == "latent":
                tensor = states[f"{path}.{stream}"]
            present = stream in streams
            records.append(
                record(f"{path}.{stream}", name, stream, "BTC", tensor) if present else None
            )
        return StreamTensors(*records)

    inputs = tuple(
        record(f"manifest.inputs[{i}]", name, stream, layout, tensor)
        for i, (name, stream, layout, tensor) in enumerate(_input_tensors(generator))
    )
    manifest_changes = {"run_id": f"run-{next(RUN_IDS)}", **manifest_changes}
    manifest = _manifest(inputs=inputs, **manifest_changes)
    captures = (record("captures[0]", "text_hidden", None, "BTC", torch.ones(1, 5, 4)),)
    steps = []
    sigmas = manifest.plan.sigmas
    for i in range(len(sigmas) - 1):
        root, active = f"steps[{i}]", [s for s in STREAMS if s not in (disabled or {}).get(i, ())]
        source = {s: f"steps[{i - 1}].next_latent.{s}" for s in STREAMS}
        if i == 0:
            source = {"video": "manifest.inputs[1]", "audio": "manifest.inputs[8]"}
        latent = latents(f"{root}.latent", "latent", reused=source)
        passes = []
        for j, (pass_id, negative, perturbations) in enumerate(PASSES if active else ()):
            path = f"{root}.passes[{j}]"
            hidden = ()
            if pass_id == "ptb":
                block = torch.randn(1, 4, 8, generator=generator)
                hidden = (record(f"{path}.captures[0]", "block_28", "video", "BTC", block),)
            velocity = latents(f"{path}.velocity", "velocity", active)
            clean = latents(f"{path}.clean", "clean", active)
            passes.append(PassRecord(pass_id, negative, perturbations, velocity, clean, hidden))
        skipped = {s: f"steps[{i - 1}].guided.{s}" for s in STREAMS if s not in active}
        guided = latents(f"{root}.guided", "guided", reused=skipped)
        blended = latents(f"{root}.blended", "blended")
        next_latent = latents(f"{root}.next_latent", "next_latent")
        steps.append(
            StepRecord(
                index=i,
                sigma=sigmas[i],
                sigma_next=sigmas[i + 1],
                profiles=manifest.profiles,
                video_enabled="video" in active,
                audio_enabled="audio" in active,
                model_calls=model_calls if active else (),
                latent=latent,
                passes=tuple(passes),
                guided=guided,
                blended=blended,
                next_latent=next_latent,
            )
        )
    return EvidenceTrace.seal(manifest, tuple(steps), captures), tensors


@functools.lru_cache(maxsize=None)
def _full_run():
    trace, tensors = _run()
    return trace, tensors, trace.to_json()


def _full_document():
    return json.loads(_full_run()[2])


def _reseal(document):
    """Recompute the digest chain, as a faulty producer would, without the module under test."""
    digest = _sha(document["manifest"])
    document["step_digests"] = []
    for step in document["steps"]:
        digest = _sha({"previous": digest, "step": step})
        document["step_digests"].append(digest)
    covered = ("manifest", "captures", "step_digests")
    document["sha256"] = _sha({name: document[name] for name in covered})


def _rejects_resealed(document, path, reason=""):
    _reseal(document)
    _rejects(EvidenceTrace, document, path, reason)


def test_trace_round_trips():
    trace, tensors, text = _full_run()
    decoded = EvidenceTrace.from_json(text)
    assert decoded == trace and decoded.to_json() == text
    assert [path for path, _ in trace.tensors()] == list(tensors)
    document = json.loads(text)
    for path, tensor in tensors.items():
        stored = _get(document, path)
        assert stored["shape"] == list(tensor.shape) and len(stored["layout"]) == tensor.ndim
        assert f"torch.{stored['dtype']}" == str(tensor.dtype)
        if path.startswith("steps") and "captures" not in path:
            assert [stored["name"], stored["stream"]] == path.split(".")[-2:]
            assert stored["layout"] == "BTC"

    assert [step["index"] for step in document["steps"]] == list(range(30))
    for step in document["steps"]:
        assert [p["pass_id"] for p in step["passes"]] == ["cond", "uncond", "ptb", "mod"]
        assert [p["negative_context"] for p in step["passes"]] == [False, True, False, False]
        assert step["profiles"]["adapter"] == "synthetic-lora"
    sealed = _full_document()
    _reseal(sealed)
    assert sealed["step_digests"] == list(trace.step_digests)
    assert sealed["sha256"] == trace.sha256


def test_microbatch_split_is_recorded_and_checked():
    """One pass per call at ``max_batch_size=1`` gives four model calls per step."""
    calls = [[["cond", 0]], [["uncond", 0]], [["ptb", 0]], [["mod", 0]]]
    document = _full_document()
    assert document["manifest"]["runtime"]["max_batch_size"] == 1
    assert all(step["model_calls"] == calls for step in document["steps"])

    batched = [[["cond", 0], ["uncond", 0], ["ptb", 0], ["mod", 0]]]
    document["steps"][3]["model_calls"] = batched
    _rejects_resealed(document, "steps[3].model_calls")

    runtime = {**_manifest().runtime, "max_batch_size": 4}
    one_call = (tuple((name, 0) for name, _, _ in PASSES),)
    trace, _ = _run(model_calls=one_call, runtime=runtime)
    assert json.loads(trace.to_json())["steps"][3]["model_calls"] == batched
    with pytest.raises(EvidenceError, match="model_calls"):
        _run(runtime=runtime)


def _swap(document, first, second):
    a, b = _get(document, first), _get(document, second)
    _set(document, first, b)
    _set(document, second, a)


@pytest.mark.parametrize(
    "where", ["latent", "passes[1].velocity", "passes[1].clean", "guided", "blended", "next_latent"]
)
def test_swapped_video_and_audio_records_are_rejected(where):
    document = _full_document()
    root = f"steps[3].{where}"
    _swap(document, f"{root}.video", f"{root}.audio")
    _rejects_resealed(document, f"{root}.video.stream", "expected 'video'")
    # Relabelling the swapped records does not help: the shapes still belong to the other stream.
    for stream in STREAMS:
        _set(document, f"{root}.{stream}.stream", stream)
    _reseal(document)
    with pytest.raises(EvidenceError, match=re.escape(f"{root}.video")):
        EvidenceTrace.from_json(json.dumps(document))


@pytest.mark.parametrize(
    "first, second",
    [
        ("passes[1].velocity", "passes[1].clean"),
        ("guided", "blended"),
        ("blended", "next_latent"),
    ],
)
def test_swapped_boundaries_are_rejected(first, second):
    document = _full_document()
    _swap(document, f"steps[3].{first}", f"steps[3].{second}")
    _rejects_resealed(document, f"steps[3].{first}.video.name")


def test_missing_duplicate_or_reordered_steps():
    def edited(edit):
        document = _full_document()
        edit(document["steps"])
        # The order check itself must fail, with the old chain and with a recomputed one.
        for reseal in (lambda _: None, _reseal):
            reseal(document)
            yield document

    def repeat(steps):
        steps.insert(6, steps[5])

    def swap(steps):
        steps[4], steps[5] = steps[5], steps[4]

    for edit, path, reason in [
        (lambda steps: steps.pop(17), "steps[17].index", "is 18, expected 17"),
        (lambda steps: steps.pop(0), "steps[0].index", "is 1, expected 0"),
        (lambda steps: steps.pop(), "steps[29]", "missing"),
        (lambda steps: steps.clear(), "steps[0]", "missing"),
        (lambda steps: steps.append(steps[29]), "steps[30]", "30 steps"),
        (repeat, "steps[6].index", "is 5, expected 6"),
        (swap, "steps[4].index", "is 5, expected 4"),
    ]:
        for document in edited(edit):
            _rejects(EvidenceTrace, document, path, reason)


@pytest.mark.parametrize(
    "path, value",
    [
        ("sigma", ONE_STAGE_SIGMAS[4]),
        ("sigma_next", ONE_STAGE_SIGMAS[5]),
        ("profiles.adapter", "older-lora"),
        ("profiles.base", "ltx-2.3-22b"),
        ("profiles.execution", "other-profile"),
        ("video_enabled", False),
        ("audio_enabled", False),
    ],
)
def test_step_must_match_the_manifest(path, value):
    document = _full_document()
    _set(document, f"steps[7].{path}", value)
    _rejects_resealed(document, f"steps[7].{path}")


def test_reordered_branches():
    def reject(edit, path, reason=""):
        document = _full_document()
        edit(document["steps"][3]["passes"])
        _rejects_resealed(document, f"steps[3].{path}", reason)

    def swap(passes):
        passes[1], passes[2] = passes[2], passes[1]

    def change(index, key, value):
        return lambda passes: _set(passes[index], key, value)

    reject(swap, "passes[1].pass_id", "is 'ptb', expected 'uncond'")
    reject(lambda passes: passes.pop(), "passes[3]", "missing")
    reject(lambda passes: passes.pop(0), "passes[0].pass_id")
    reject(lambda passes: passes.append(passes[0]), "passes[4]", "unexpected")
    reject(change(1, "negative_context", False), "passes[1].negative_context")
    reject(change(0, "negative_context", True), "passes[0].negative_context")
    reject(change(2, "perturbations[0].blocks", [27]), "passes[2].perturbations")
    reject(change(2, "perturbations[0].blocks", None), "passes[2].perturbations")
    reject(lambda passes: passes[2]["perturbations"].reverse(), "passes[2].perturbations")
    reject(lambda passes: passes[3]["perturbations"].pop(), "passes[3].perturbations")


def test_steps_must_connect():
    for i, source in ((10, "steps[9].next_latent"), (0, "the initial_latent input")):
        for stream in STREAMS:
            document = _full_document()
            _set(document, f"steps[{i}].latent.{stream}.sha256", OTHER_SHA)
            _rejects_resealed(document, f"steps[{i}].latent.{stream}", source)


def test_step_tensors_must_be_present_and_finite():
    for where in ("latent", "passes[2].velocity", "passes[2].clean", "guided", "next_latent"):
        document = _full_document()
        _set(document, f"steps[3].{where}.audio", None)
        _rejects_resealed(document, f"steps[3].{where}.audio", "missing")

    def nan_at(target):
        return lambda path, tensor: tensor * float("nan") if path == target else tensor

    # Built in Python, the path starts at the record whose constructor failed.
    for where, path in [
        ("passes[0].velocity.video", "velocity.video"),
        ("passes[2].captures[0]", "captures[0]"),
        ("guided.audio", "guided.audio"),
    ]:
        with pytest.raises(EvidenceError) as caught:
            _run(change=nan_at(f"steps[1].{where}"), sigmas=SHORT_SIGMAS)
        assert caught.value.path == f"{path}.nonfinite_count"
    # A trace-level capture may be nonfinite, so that a failed run can still be recorded.
    trace, _ = _run(change=nan_at("captures[0]"), sigmas=SHORT_SIGMAS)
    assert trace.captures[0].nonfinite_count == 20


def test_skipped_stream_reuses_its_previous_prediction():
    plan = TrajectoryPlan(
        height=8,
        width=8,
        num_frames=1,
        fps=24.0,
        sigmas=ONE_STAGE_SIGMAS[:7],
        video_guidance=GuidanceParams(3.0, 1.0, 3.0, 0.7, (28,), skip_step=1),
        audio_guidance=GuidanceParams(7.0, 1.0, 3.0, 0.7, (28,), skip_step=2),
        force_uncond_pass=False,
    )
    disabled = {1: STREAMS, 2: ("audio",), 3: ("video",), 4: ("audio",), 5: STREAMS}
    trace, tensors = _run(disabled=disabled, plan=plan)
    assert [len(step.model_calls) for step in trace.steps] == [4, 0, 4, 4, 4, 0]
    assert trace.steps[2].passes[0].velocity.audio is None
    assert EvidenceTrace.from_json(trace.to_json()) == trace

    edited = json.loads(trace.to_json())
    edited["steps"][3]["guided"]["video"]["sha256"] = OTHER_SHA
    _rejects_resealed(edited, "steps[3].guided.video", "steps[2].guided")
    edited = json.loads(trace.to_json())
    velocity = edited["steps"][2]["passes"][0]["velocity"]
    velocity["audio"] = edited["steps"][0]["passes"][0]["velocity"]["audio"]
    _rejects_resealed(edited, "steps[2].passes[0].velocity.audio", "disabled")

    # A run that is fed another run's states still reuses its own prediction, not that run's.
    def differ(path, tensor):
        return tensor + 1 if path == "steps[2].guided.video" else tensor

    fed, _ = _run(
        disabled=disabled, change=differ, states=tensors, plan=plan, state_source="reference"
    )
    edited = json.loads(fed.to_json())
    edited["steps"][3]["guided"]["video"]["sha256"] = trace.steps[3].guided.video.sha256
    _rejects_resealed(edited, "steps[3].guided.video", "steps[2].guided")


@pytest.mark.parametrize(
    "path, value, reported",
    [
        ("steps[7].passes[1].velocity.video.sha256", OTHER_SHA, "steps[7]"),
        ("steps[7].next_latent.audio.sha256", OTHER_SHA, "steps[7]"),
        ("steps[7].passes[2].captures[0].name", "block_29", "steps[7]"),
        ("step_digests[7]", OTHER_SHA, "steps[7]"),
        ("manifest.seed", 18, "steps[0]"),  # the steps of one run under another manifest
        ("manifest.components.text_encoder.sha256", ADAPTER_SHA, "steps[0]"),
    ],
)
def test_edited_record_breaks_the_chain(path, value, reported):
    document = _full_document()
    _set(document, path, value)
    _rejects(EvidenceTrace, document, reported, "digest")


def test_every_step_has_one_digest():
    for change in (lambda digests: digests.pop(), lambda digests: digests.append(OTHER_SHA)):
        document = _full_document()
        change(document["step_digests"])
        with pytest.raises(EvidenceError, match="step_digests"):
            EvidenceTrace.from_json(json.dumps(document))


def test_corrupt_bytes_name_the_first_tensor():
    trace, tensors, _ = _full_run()
    verify_tensors(trace, tensors)

    def flip_one_bit(path):
        damaged = tensors[path].clone()
        damaged.view(-1).view(torch.uint8)[3] ^= 1
        return {path: damaged}

    at_12, at_7 = "steps[12].latent.audio", "steps[7].passes[2].clean.video"
    earlier = "manifest.inputs[5]"
    for damage, path in [
        ({**flip_one_bit(at_12), **flip_one_bit(at_7)}, at_7),
        (flip_one_bit(at_12), at_12),
        ({**flip_one_bit(earlier), **flip_one_bit(at_7)}, earlier),
        ({at_7: tensors[at_7].float()}, at_7),
        ({at_7: tensors[at_7][0]}, at_7),
        ({at_7: tensors[at_7].transpose(1, 2)}, at_7),
    ]:
        with pytest.raises(EvidenceError) as caught:
            verify_tensors(trace, {**tensors, **damage})
        assert caught.value.path.startswith(path)
    with pytest.raises(EvidenceError, match=re.escape(at_7)):
        verify_tensors(trace, {path: t for path, t in tensors.items() if path not in (at_7, at_12)})
    with pytest.raises(EvidenceError, match=re.escape("steps[30].latent.video")):
        verify_tensors(trace, {**tensors, "steps[30].latent.video": torch.ones(1)})


FAULTS = {
    "wrong type": ("sigma", "0.5"),
    "missing value": ("guided", None),
    "wrong order": ("index", 20),
    "wrong branch": ("passes[1].pass_id", "ptb"),
    "broken chain": ("next_latent.video.sha256", OTHER_SHA),
    "bad digest": ("blended.audio.sha256", "xyz"),
}


@pytest.mark.parametrize("late", FAULTS)
@pytest.mark.parametrize("early", FAULTS)
def test_first_of_two_faults_is_reported(early, late):
    document = _full_document()
    for step, fault in ((7, early), (12, late)):
        path, value = FAULTS[fault]
        _set(document, f"steps[{step}].{path}", value)
    with pytest.raises(EvidenceError) as caught:
        EvidenceTrace.from_json(json.dumps(document))
    assert caught.value.path.startswith("steps[7]")


def test_check_step_and_step_digest_serve_an_incremental_reader():
    trace, _, _ = _full_run()
    previous, digest = None, trace.manifest.sha256
    for i, step in enumerate(trace.steps):
        check_step(step, trace.manifest, previous, i, f"ledger[{i}]")
        previous, digest = step, step_digest(step, digest)
        assert digest == trace.step_digests[i]
    with pytest.raises(EvidenceError) as caught:
        check_step(trace.steps[4], trace.manifest, trace.steps[2], 3, "ledger[3]")
    assert caught.value.path == "ledger[3].index"


def test_operator_evidence_has_captures_and_no_steps():
    capture = TensorRecord.capture(torch.ones(2, 3), name="rms_norm", layout="TC")
    manifest = _manifest(inputs=(), absent_inputs=(), plan=None)
    trace = EvidenceTrace.seal(manifest, captures=(capture,))
    assert EvidenceTrace.from_json(trace.to_json()) == trace
    with pytest.raises(EvidenceError, match=re.escape("captures[1]")):
        EvidenceTrace.seal(manifest, captures=(capture, capture))
    with pytest.raises(EvidenceError, match=re.escape("steps[0]")):
        EvidenceTrace.seal(manifest, steps=_full_run()[0].steps[:1])
    for path, value in [("manifest.seed", 18), ("captures[0].sha256", OTHER_SHA)]:
        document = json.loads(trace.to_json())
        _set(document, path, value)
        _rejects(EvidenceTrace, document, "sha256", "digest")


def test_edited_capture_of_a_rollout_breaks_its_digest():
    document = _full_document()
    _set(document, "captures[0].sha256", OTHER_SHA)
    _rejects(EvidenceTrace, document, "sha256", "digest")


def test_pass_captures_are_unique():
    document = _full_document()
    captures = _get(document, "steps[3].passes[2].captures")
    captures.append(captures[0])
    _rejects_resealed(document, "steps[3].passes[2].captures[1]", "duplicate")


def _nodes(document, path=""):
    if path:
        yield path
    if isinstance(document, dict):
        for key, value in document.items():
            yield from _nodes(value, f"{path}.{key}" if path else key)
    elif isinstance(document, list):
        for i, value in enumerate(document):
            yield from _nodes(value, f"{path}[{i}]")


# Verdicts and report


def _metrics(candidate, reference, violations=0):
    difference = (candidate.double() - reference.double()).abs()
    mismatches = (candidate != reference).nonzero().tolist()
    norm = reference.double().norm().item()
    return ComparisonMetrics(
        numel=candidate.numel(),
        nonfinite_candidate=0,
        nonfinite_reference=0,
        mismatched_elements=len(mismatches),
        first_mismatch=tuple(mismatches[0]) if mismatches else None,
        violations=violations,
        max_abs=difference.max().item(),
        max_abs_over_rms=difference.max().item() / (norm / reference.numel() ** 0.5),
        rel_l2=difference.norm().item() / max(norm, 1e-12),
        epsilon=1e-12,
    )


def _nudge(path, tensor):
    """Change one element of every velocity, as an official run would differ from a native one."""
    if ".velocity." in path:
        tensor = tensor.clone()
        tensor.view(-1)[1] += 1.0
    return tensor


def _report(modes, failing=(), change=_nudge, sigmas=SHORT_SIGMAS, **reference_changes):
    """Compare a native trace with an official one."""
    reference_changes = {"producer": "official", **reference_changes}
    reference_run = _run(change=change, sigmas=sigmas, **reference_changes)
    return _compare(_run(sigmas=sigmas), reference_run, modes, failing)


def _compare(candidate_run, reference_run, modes, failing=(), fp32_run=None):
    """Give each tensor named in ``modes`` a verdict. ``failing`` paths exceed their limit.

    With ``fp32_run`` they pass if they are as close to that run as the reference is.
    """
    (candidate, tensors), (reference, reference_tensors) = candidate_run, reference_run
    verdicts = []
    for (path, a), (_, b) in zip(candidate.tensors(), reference.tensors(), strict=False):
        mode, failed = modes.get(a.name, modes.get(f"{a.stream}.{a.name}")), path in failing
        if mode is None:
            continue
        metrics = _metrics(tensors[path], reference_tensors[path], violations=int(failed))
        if mode == "bitwise":
            failed = metrics.mismatched_elements > 0
        fp32 = (None, None, None)
        if failed and fp32_run is not None:
            fp32 = (
                fp32_run[0].records[path],
                _metrics(tensors[path], fp32_run[1][path]),
                _metrics(reference_tensors[path], fp32_run[1][path]),
            )
            failed = not fp32[1].as_close_as(fp32[2])
        verdicts.append(
            VerdictRecord(
                path=path,
                mode=mode,
                comparator="synthetic-comparator-v1",
                limit_id="synthetic-limit-v1" if mode == "bounded" else None,
                candidate=a,
                reference=b,
                metrics=metrics,
                fp32=fp32[0],
                candidate_vs_fp32=fp32[1],
                reference_vs_fp32=fp32[2],
                status="reported" if mode == "report_only" else "fail" if failed else "pass",
            )
        )
    return EvidenceReport.seal(
        modes, candidate, reference, tuple(verdicts), None if fp32_run is None else fp32_run[0]
    )


MIXED = {"velocity": "bounded", "guided": "report_only"}


@functools.lru_cache(maxsize=None)
def _short_report_json():
    return _report(MIXED).to_json()


def _rejects_report(document, path, reason=""):
    del document["sha256"]
    document["sha256"] = _sha(document)
    _rejects(EvidenceReport, document, path, reason)


def test_report_round_trips():
    report = _report(MIXED, sigmas=ONE_STAGE_SIGMAS)
    text = report.to_json()
    decoded = EvidenceReport.from_json(text)
    assert decoded == report and decoded.to_json() == text
    assert (report.status, report.first_failure) == ("pass", None)

    document = json.loads(text)
    assert document["schema_version"] == "ltx-2.5-evidence-v1"
    for side, producer in (("candidate", "native"), ("reference", "official")):
        trace = document[side]
        assert trace["manifest"]["producer"] == producer and len(trace["steps"]) == 30
        for step in trace["steps"]:
            assert [p["pass_id"] for p in step["passes"]] == ["cond", "uncond", "ptb", "mod"]
            for step_pass in step["passes"]:
                for stream in STREAMS:
                    record = step_pass["velocity"][stream]
                    assert record["shape"] == list(LATENT_SHAPES[stream])
                    assert (record["dtype"], record["layout"]) == ("bfloat16", "BTC")
    assert len(document["verdicts"]) == 30 * (4 * 2 + 2)
    digest = document.pop("sha256")
    assert digest == _sha(document)


@pytest.mark.parametrize("version", ["ltx-2.5-evidence-v99", None])
def test_unknown_schema_is_rejected_first(version):
    document = json.loads(_short_report_json())
    document["candidate"]["steps"][0]["index"] = 5
    document["new_field"] = 1
    document["schema_version"] = version
    _rejects(EvidenceReport, document, "schema_version", "ltx-2.5-evidence-v1")
    del document["schema_version"]
    _rejects(EvidenceReport, document, "schema_version", "missing")


def test_report_names_a_fault_inside_a_trace():
    document = json.loads(_short_report_json())
    _set(document, "candidate.steps[1].passes[1].pass_id", "ptb")
    _reseal(document["candidate"])
    _rejects_report(document, "candidate.steps[1].passes[1].pass_id")


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"metrics": None}, "no metrics"),
        ({"reference.dtype": "float16"}, "cannot grade"),
        ({"candidate.dtype": "int32", "reference.dtype": "int64"}, "cannot grade"),
        ({"limit_id": None}, "no limit_id"),
        ({"metrics.violations": 1}, "1 violation"),
        ({"metrics.rel_l2": None}, "incomplete"),
        ({"status": "fail"}, "expected 'pass'"),
        ({"status": "reported"}, "expected 'pass'"),
        ({"mode": "bitwise"}, "digests differ"),
        ({"mode": "report_only"}, "expected 'reported'"),
    ],
)
def test_verdict_status_must_follow_from_its_record(changes, reason):
    document = json.loads(_short_report_json())
    for path, value in changes.items():
        _set(document, f"verdicts[0].{path}", value)
    _rejects_report(document, "verdicts[0].status", reason)


@pytest.mark.parametrize(
    "path, value, reported",
    [
        ("metrics.numel", 11, "metrics.numel"),
        ("metrics.nonfinite_candidate", 1, "metrics.nonfinite_candidate"),
        ("metrics.nonfinite_reference", 1, "metrics.nonfinite_reference"),
        ("metrics.mismatched_elements", 13, "metrics.mismatched_elements"),
        ("metrics.mismatched_elements", 0, "metrics.first_mismatch"),
        ("metrics.first_mismatch", None, "metrics.first_mismatch"),
        ("metrics.first_mismatch", [0, 4, 0], "metrics.first_mismatch"),
        ("metrics.max_abs", -1.0, "metrics.max_abs"),
        ("metrics.epsilon", 0.0, "metrics.epsilon"),
        ("reference.stream", "audio", "reference.stream"),
        ("reference.name", "clean", "reference.name"),
        ("reference.shape", [1, 3, 4], "metrics.shape"),
        ("reference.layout", "BCT", "metrics.layout"),
        ("candidate.sha256", OTHER_SHA, "candidate"),
        ("reference.sha256", OTHER_SHA, "reference"),
    ],
)
def test_verdict_must_describe_the_tensors_of_both_traces(path, value, reported):
    document = json.loads(_short_report_json())
    _set(document, f"verdicts[0].{path}", value)
    _rejects_report(document, f"verdicts[0].{reported}")


def test_metrics_must_agree_with_the_digests():
    # The guided tensors are equal in both runs.
    document = json.loads(_short_report_json())
    i = [verdict["path"] for verdict in document["verdicts"]].index("steps[0].guided.video")
    metrics = document["verdicts"][i]["metrics"]
    for distance in ("max_abs", "max_abs_over_rms", "rel_l2"):
        metrics[distance] = 0.5
        _rejects_report(document, f"verdicts[{i}].metrics.{distance}", "digests")
        metrics[distance] = 0.0
    metrics.update(mismatched_elements=1, first_mismatch=[0, 0, 0])
    _rejects_report(document, f"verdicts[{i}].metrics.mismatched_elements", "digests")


def test_nonfinite_capture_is_recorded_as_a_failure():
    def broken(path, tensor):
        return tensor * float("nan") if path == "captures[0]" else tensor

    candidate, _ = _run(change=broken, sigmas=SHORT_SIGMAS)
    reference, _ = _run(sigmas=SHORT_SIGMAS, producer="official")
    metrics = ComparisonMetrics(20, 20, 0, 20, (0, 0, 0), 0, None, None, None, 1e-12)

    def verdict(mode, reference, metrics, status):
        records = (candidate.captures[0], reference.captures[0])
        return VerdictRecord(
            "captures[0]", mode, "c-v1", "l-v1", *records, metrics, None, None, None, status
        )

    failed = verdict("bounded", reference, metrics, "fail")
    report = EvidenceReport.seal({"text_hidden": "bounded"}, candidate, reference, (failed,))
    assert (report.status, report.first_failure) == ("fail", "captures[0]")
    with pytest.raises(EvidenceError, match="nonfinite"):
        verdict("bounded", reference, metrics, "pass")
    # Equal bits do not help: two all-NaN runs agree on nothing useful.
    verdict("bitwise", candidate, None, "fail")
    with pytest.raises(EvidenceError, match="nonfinite"):
        verdict("bitwise", candidate, None, "pass")


def test_tensor_over_its_limit_passes_only_if_as_close_to_fp32_as_the_official_run():
    """RFC section 3, rule 2."""
    base = json.loads(_report(MIXED).verdicts[0].to_json())
    base["metrics"]["violations"] = 1
    base["fp32"] = {**base["reference"], "dtype": "float32", "sha256": OTHER_SHA}
    near = {**base["metrics"], "violations": 0, "rel_l2": 0.5, "max_abs": 0.5}

    def load(native=near, official=near, **changes):
        metrics = {"candidate_vs_fp32": native, "reference_vs_fp32": official}
        return VerdictRecord.from_json(json.dumps({**base, **metrics, **changes}))

    def rejects(path, *args, **changes):
        with pytest.raises(EvidenceError) as caught:
            load(*args, **changes)
        assert caught.value.path == path

    assert load().status == load({**near, "rel_l2": 0.4}).status == "pass"
    rejects("status", {**near, "rel_l2": 0.6})
    rejects("status", {**near, "max_abs": 0.6})
    rejects("status", {**near, "max_abs": None})
    # An official run that is 100% or more away from FP32 excuses nothing.
    far = {**near, "rel_l2": 1.0}
    rejects("status", far, far)
    rejects("status", near, far)
    assert load(near, {**near, "rel_l2": 0.99}).status == "pass"
    # A broken FP32 run excuses nothing, even if the distances look fine.
    broken = {**near, "nonfinite_reference": 1}
    rejects("status", broken, broken, fp32={**base["fp32"], "nonfinite_count": 1})
    # Both distances are to one identified FP32 tensor.
    rejects("reference_vs_fp32", near, None)
    rejects("candidate_vs_fp32", None)
    rejects("candidate_vs_fp32", fp32=None)
    rejects("candidate_vs_fp32.nonfinite_reference", {**near, "nonfinite_reference": 1})
    for field, value in [
        ("dtype", "bfloat16"),
        ("name", "clean"),
        ("stream", "audio"),
        ("shape", [1, 3, 4]),
        ("layout", "BCT"),
    ]:
        rejects(f"fp32.{field}", fp32={**base["fp32"], field: value})
    # A tensor that already is FP32 can be the FP32 tensor itself.
    exact = {**near, "mismatched_elements": 0, "first_mismatch": None}
    exact.update(max_abs=0.0, max_abs_over_rms=0.0, rel_l2=0.0)
    same = {**base["reference"], "dtype": "float32"}
    rejects("status", near, exact, reference=same, fp32=same)
    rejects("reference_vs_fp32.mismatched_elements", near, near, reference=same, fp32=same)


@pytest.mark.parametrize("violations", [0, 1])
@pytest.mark.parametrize("has_fp32", [False, True])
def test_all_zero_reference_accepts_only_zeros(violations, has_fp32):
    """RFC section 3, rule 6. Neither the limit nor a closer FP32 distance excuses a value."""

    def verdict(value, status):
        tensors = [torch.zeros(1, 2, 2, dtype=torch.bfloat16) for _ in range(2)]
        tensors[0][0, 1, 1] = value
        tensors.append(torch.full((1, 2, 2), 1e-3))
        candidate, reference, fp32 = (
            TensorRecord.capture(tensor, name="probe", layout="BTC") for tensor in tensors
        )
        difference = tensors[0].double().abs()
        bits_differ = not candidate.same_tensor(reference)
        first, distance = (0, 1, 1) if bits_differ else None, difference.max().item()
        metrics = ComparisonMetrics(
            4, 0, 0, int(bits_differ), first, violations, distance, distance, distance, 1e-12
        )
        # The candidate is closer to FP32 than the all-zero reference is. That never excuses it,
        # because the reference is 100% away.
        near, far = (
            ComparisonMetrics(4, 0, 0, 4, (0, 0, 0), 0, d, d, d, 1e-12) for d in (0.5, 1.0)
        )
        extra = (fp32, near, far) if has_fp32 else (None, None, None)
        return VerdictRecord(
            "captures[0]", "bounded", "c-v1", "l-v1", candidate, reference, metrics, *extra, status
        )

    verdict(1e-3, "fail")
    with pytest.raises(EvidenceError, match="reference is all zeros"):
        verdict(1e-3, "pass")
    # -0.0 is a zero with other bits, so the usual rules apply to it.
    for zero in (0.0, -0.0):
        verdict(zero, "fail" if violations else "pass")


def test_verdicts_follow_execution_order():
    late, early = "steps[1].passes[0].velocity.audio", "steps[0].passes[3].velocity.video"
    report = _report(MIXED, failing=(late, early))
    assert (report.status, report.first_failure) == ("fail", early)

    document = json.loads(report.to_json())
    document["first_failure"] = late
    _rejects_report(document, "first_failure", early)
    document = json.loads(report.to_json())
    document["status"] = "pass"
    _rejects_report(document, "status")

    def edited(edit):
        document = json.loads(report.to_json())
        edit(document["verdicts"])
        return document

    def swap(verdicts):
        verdicts[2], verdicts[3] = verdicts[3], verdicts[2]

    paths = [verdict.path for verdict in report.verdicts]
    _rejects_report(edited(swap), "verdicts[2].path", paths[2])
    _rejects_report(edited(lambda v: v.pop(4)), "verdicts[4].path", paths[4])
    _rejects_report(edited(lambda v: v.pop()), "verdicts[19]", paths[-1])
    _rejects_report(edited(lambda v: v.append(v[0])), "verdicts[20]", "unexpected")


def test_failure_cannot_be_relabelled():
    """The mode belongs to the tensor name, so one verdict cannot leave the grading."""
    failing = "steps[0].passes[3].velocity.video"
    document = json.loads(_report(MIXED, failing=(failing,)).to_json())
    i = [verdict["path"] for verdict in document["verdicts"]].index(failing)
    document["verdicts"][i].update(mode="report_only", status="reported")
    document.update(status="pass", first_failure=None)
    _rejects_report(document, f"verdicts[{i}].mode", "expected 'bounded'")


def test_one_stream_can_be_report_only():
    """RFC section 3, rule 6: a stream without a valid limit is reported instead."""
    modes = {"video.velocity": "bounded", "audio.velocity": "report_only"}
    report = _report(modes)
    assert EvidenceReport.from_json(report.to_json()) == report
    assert {(v.candidate.stream, v.status) for v in report.verdicts} == {
        ("video", "pass"),
        ("audio", "reported"),
    }
    with pytest.raises(EvidenceError) as caught:
        _report({"velocity": "bounded", "audio.velocity": "report_only"})
    assert caught.value.path == "compared.audio.velocity"


def test_every_compared_name_must_exist_in_both_traces():
    for name in ("text_hiden", "video.text_hidden"):
        document = json.loads(_short_report_json())
        document["compared"][name] = "bounded"
        _rejects_report(document, f"compared.{name}", "no tensor")
    document = json.loads(_short_report_json())
    document["compared"]["guided"] = "exact"
    _rejects_report(document, "compared.guided", "bitwise")

    # The reference stopped one step earlier, and only its shorter plan is declared.
    longer, _ = _run(sigmas=SHORT_SIGMAS)
    shorter, _ = _run(sigmas=(1.0, 0.0), producer="official")
    guided = [(path, record) for path, record in shorter.tensors() if record.name == "guided"]
    verdicts = tuple(
        VerdictRecord(p, "report_only", "c-v1", None, r, r, None, None, None, None, "reported")
        for p, r in guided
    )
    for traces in ((longer, shorter), (shorter, longer)):
        with pytest.raises(EvidenceError, match=re.escape("steps[1].guided.video")) as caught:
            EvidenceReport.seal({"guided": "report_only"}, *traces, verdicts)
        assert caught.value.path == "verdicts[2]"


def test_bitwise_verdict_needs_one_execution_profile():
    profiles = ProfileIds("native-cpu-synthetic", "ltx-2.5-22b-dev", "synthetic-lora")
    same = dict(change=None, profiles=profiles)
    bitwise = {"next_latent": "bitwise"}
    assert _report(bitwise, **same).status == "pass"
    failed = _report({"velocity": "bitwise"}, profiles=profiles)
    assert failed.first_failure == "steps[0].passes[0].velocity.video"
    with pytest.raises(EvidenceError, match="compared.next_latent: .*'profiles' differs"):
        _report(bitwise, change=None)
    for tf32 in (True, 0):  # 0 == False in Python, but it is another record
        with pytest.raises(EvidenceError, match="compared.next_latent: .*'runtime' differs"):
            _report(bitwise, **same, runtime={**_manifest().runtime, "tf32": tf32})


@pytest.mark.parametrize(
    "name, changes",
    [
        ("case_id", {"case_id": "synthetic-t2v"}),
        ("split", {"split": "held_out"}),
        ("seed", {"seed": 18}),
        ("fixture_version", {"fixture_version": "synthetic-v2"}),
        ("components", {"components": {"transformer": TRANSFORMER}}),
        ("adapter", {"adapter": AdapterIdentity(ADAPTER_SHA, BASE_SHA, "fused", 16, 16.0, 1.0)}),
        ("adapter", {"adapter": AdapterIdentity(ADAPTER_SHA, BASE_SHA, "unmerged", 16, 16.0, 0.5)}),
        ("plan", {"plan": replace(_manifest().plan, sigmas=(1.0, 0.25, 0.0))}),
        ("inputs", {"change": lambda p, t: t + 1 if p == "manifest.inputs[5]" else t}),
    ],
)
def test_graded_runs_need_the_same_provenance(name, changes):
    """Fused against unmerged, for example, can only be reported."""
    with pytest.raises(EvidenceError, match=f"compared.velocity: .*'{name}' differs"):
        _report(MIXED, **changes)
    report = _report({"velocity": "report_only", "guided": "report_only"}, **changes)
    assert (report.status, report.first_failure) == ("reported", None)


def _drift(path, tensor):
    """Change one element of everything a step computes, and nothing that it is fed."""
    if path.startswith("steps") and ".latent." not in path:
        tensor = tensor.clone()
        tensor.view(-1)[1] += 1.0
    return tensor


GRADED = {"velocity": "bounded", "next_latent": "bounded"}
ORACLE = {"score": "bounded"}


@functools.lru_cache(maxsize=None)
def _teacher_forced_json():
    official = _run(producer="official")
    native = _run(change=_drift, states=official[1], state_source="reference")
    return _compare(native, official, GRADED).to_json()


def test_teacher_forced_report_is_graded_at_every_step():
    """RFC section 3, rule 4: each step starts from the official run's recorded state."""
    text = _teacher_forced_json()
    report = EvidenceReport.from_json(text)
    assert report.to_json() == text
    assert (report.status, len(report.verdicts)) == ("pass", 30 * (4 * 2 + 2))
    steps = json.loads(text)["candidate"]["steps"]
    official = json.loads(text)["reference"]["steps"]
    assert [step["latent"] for step in steps] == [step["latent"] for step in official]
    for i in range(29):  # the native update is not what the next step starts from
        for stream in STREAMS:
            update, state = steps[i]["next_latent"][stream], steps[i + 1]["latent"][stream]
            assert update["sha256"] != state["sha256"]


@pytest.mark.parametrize(
    "path, value, reported",
    [
        # The same trace labelled as a free run no longer connects.
        ("candidate.manifest.state_source", "own", "candidate.steps[1].latent.video"),
        ("candidate.steps[7].latent.video.sha256", OTHER_SHA, "candidate.steps[7].latent.video"),
        ("candidate.steps[7].latent.audio.sha256", OTHER_SHA, "candidate.steps[7].latent.audio"),
        ("candidate.steps[0].latent.audio.sha256", OTHER_SHA, "candidate.steps[0].latent.audio"),
        (
            "candidate.steps[7].latent.video.dtype",
            "float16",
            "candidate.steps[7].latent.video.dtype",
        ),
    ],
)
def test_teacher_forced_states_must_be_the_reference_states(path, value, reported):
    document = json.loads(_teacher_forced_json())
    _set(document, path, value)
    _reseal(document["candidate"])
    _reseal(document["reference"])
    _rejects_report(document, reported)


def test_teacher_forced_trace_still_starts_from_its_initial_latent():
    document = json.loads(_teacher_forced_json())["candidate"]
    _set(document, "steps[0].latent.audio.sha256", OTHER_SHA)
    _rejects_resealed(document, "steps[0].latent.audio", "the initial_latent input")


def test_teacher_forced_states_are_checked_in_every_mode():
    official = _run(producer="official", sigmas=SHORT_SIGMAS)
    states = {**official[1], "steps[1].latent.audio": torch.zeros(1, 3, 2, dtype=torch.bfloat16)}
    native = _run(states=states, state_source="reference", sigmas=SHORT_SIGMAS)
    with pytest.raises(EvidenceError) as caught:
        _compare(native, official, {"guided": "report_only"})
    assert caught.value.path == "candidate.steps[1].latent.audio"
    # The reference recorded fewer steps than the candidate was fed.
    shorter = _run(producer="official", sigmas=(1.0, 0.0))
    native = _run(states=official[1], state_source="reference", sigmas=SHORT_SIGMAS)
    with pytest.raises(EvidenceError) as caught:
        _compare(native, shorter, {"guided": "report_only"})
    assert caught.value.path == "candidate.steps[1].latent.video"


def _fp32_run(states, compute_dtype="float32", **changes):
    """The official code in FP32, fed the BF16 states that ``states`` recorded."""

    def widen(path, tensor):
        fed = not path.startswith("steps") or ".latent." in path
        return tensor if fed else tensor.float() + 1e-3

    runtime = {**_manifest().runtime, "compute_dtype": compute_dtype}
    return _run(
        change=widen,
        states=states,
        state_source="reference",
        producer="official",
        runtime=runtime,
        **changes,
    )


def test_bf16_run_is_compared_with_an_fp32_run_of_the_same_states():
    """RFC section 3, rule 2: row 19 takes the limits from this difference."""
    released = _run(producer="official")
    fp32 = _fp32_run(released[1])
    assert EvidenceTrace.from_json(fp32[0].to_json()) == fp32[0]
    assert fp32[0].steps[7].latent.video.dtype == "bfloat16"
    assert fp32[0].steps[7].guided.video.dtype == "float32"
    modes = {"velocity": "report_only", "next_latent": "report_only"}
    for pair in ((released, fp32), (fp32, released)):
        report = _compare(*pair, modes)
        assert report.status == "reported" and report.verdicts[0].metrics.mismatched_elements == 12
        assert EvidenceReport.from_json(report.to_json()) == report
    assert _compare(released, fp32, GRADED).status == "pass"
    # A candidate that computed in a wider dtype than its reference was cast by mistake.
    with pytest.raises(EvidenceError, match="cannot grade") as caught:
        _compare(fp32, released, GRADED)
    assert caught.value.path == "status"
    with pytest.raises(EvidenceError, match="digests differ"):
        zeros = (torch.zeros(2, dtype=dtype) for dtype in (torch.bfloat16, torch.float32))
        pair = [TensorRecord.capture(tensor, name="zeros", layout="T") for tensor in zeros]
        VerdictRecord("p", "bitwise", "c-v1", None, *pair, None, None, None, None, "pass")


@functools.lru_cache(maxsize=None)
def _excused_json():
    """Every native velocity is over its limit, and every one is as close to the FP32 run."""
    official = _run(producer="official", sigmas=SHORT_SIGMAS)
    native = _run(states=official[1], state_source="reference", sigmas=SHORT_SIGMAS)
    fp32 = _fp32_run(official[1], sigmas=SHORT_SIGMAS)
    over = [path for path in native[1] if ".velocity." in path]
    report = _compare(native, official, {"velocity": "bounded"}, over, fp32)
    verify_tensors(report.fp32, fp32[1])
    return report.to_json()


def test_fp32_exception_uses_a_recorded_fp32_run():
    """RFC section 3, rule 2."""
    report = EvidenceReport.from_json(_excused_json())
    assert report.to_json() == _excused_json() and report.status == "pass"
    assert {verdict.metrics.violations for verdict in report.verdicts} == {1}
    for verdict in report.verdicts:
        assert verdict.fp32 == report.fp32.records[verdict.path]


def test_fp32_tensor_must_be_the_one_at_the_same_path():
    """Any other tensor could excuse a failure, for example the candidate's own in FP32."""
    document = json.loads(_excused_json())
    verdicts = document["verdicts"]
    paths = [verdict["path"] for verdict in verdicts]
    late = paths.index("steps[1].passes[0].velocity.video")
    records = {
        "widened candidate": {**verdicts[0]["candidate"], "dtype": "float32"},
        "next step": verdicts[late]["fp32"],
    }
    for record in records.values():
        edited = json.loads(_excused_json())
        edited["verdicts"][0]["fp32"] = record
        _rejects_report(edited, "verdicts[0].fp32", "in the FP32 trace")
    document["fp32"] = None
    _rejects_report(document, "verdicts[0].fp32", "in the FP32 trace")


@pytest.mark.parametrize(
    "path, value, reported",
    [
        ("producer", "native", "producer"),  # it would share the candidate's mistakes
        ("runtime.compute_dtype", "bfloat16", "runtime.compute_dtype"),
        ("runtime.tf32", True, "runtime.tf32"),
        ("runtime.tf32", 0, "runtime.tf32"),
        ("case_id", "synthetic-t2v", ""),
        ("components.transformer.revision", "other", ""),
        ("inputs[5].sha256", OTHER_SHA, ""),
    ],
)
def test_fp32_run_must_be_the_reference_code_on_the_same_case(path, value, reported):
    document = json.loads(_excused_json())
    _set(document, f"fp32.manifest.{path}", value)
    if path == "runtime.compute_dtype":  # a valid trace, whose outputs have that dtype
        states = _run(producer="official", sigmas=SHORT_SIGMAS)
        fed = _run(
            states=states[1], state_source="reference", producer="official", sigmas=SHORT_SIGMAS
        )
        document["fp32"] = json.loads(fed[0].to_json())
    _reseal(document["fp32"])
    _rejects_report(document, f"fp32.manifest{'.' if reported else ''}{reported}")


def test_fp32_run_must_start_each_step_from_the_reference_state():
    official = _run(producer="official", sigmas=SHORT_SIGMAS)
    native = _run(states=official[1], state_source="reference", sigmas=SHORT_SIGMAS)
    states = {**official[1], "steps[1].latent.audio": torch.zeros(1, 3, 2, dtype=torch.bfloat16)}
    fp32 = _fp32_run(states, sigmas=SHORT_SIGMAS)
    compare = functools.partial(_compare, native, official, {"velocity": "bounded"}, fp32_run=fp32)
    assert compare(failing=["steps[0].passes[0].velocity.video"]).status == "pass"
    with pytest.raises(EvidenceError, match=re.escape("steps[1].latent.audio")) as caught:
        compare(failing=["steps[1].passes[0].velocity.video"])
    assert caught.value.path == "verdicts[8].fp32"


def test_compared_runs_must_be_two_executions():
    """A replay is a run of its own, and not a copy of the rollout."""
    rollout = _run(sigmas=SHORT_SIGMAS)
    replay = _run(sigmas=SHORT_SIGMAS, entry_point="replay")
    report = _compare(replay, rollout, {"next_latent": "bitwise"})
    manifests = (report.candidate.manifest, report.reference.manifest)
    assert report.status == "pass"
    assert [manifest.entry_point for manifest in manifests] == ["replay", "rollout"]
    for mode in ("bitwise", "bounded", "report_only"):
        with pytest.raises(EvidenceError, match="is the candidate") as caught:
            _compare(rollout, rollout, {"next_latent": mode})
        assert caught.value.path == "reference.manifest.run_id"
    for side in ("candidate", "reference"):
        document = json.loads(_excused_json())
        document["fp32"]["manifest"]["run_id"] = document[side]["manifest"]["run_id"]
        _reseal(document["fp32"])
        _rejects_report(document, "fp32.manifest.run_id", f"is the {side}")


def test_step_outputs_have_the_dtype_that_the_run_declares():
    states = _run(producer="official", sigmas=SHORT_SIGMAS)[1]
    with pytest.raises(EvidenceError) as caught:
        _fp32_run(states, compute_dtype="bfloat16", sigmas=SHORT_SIGMAS)
    assert caught.value.path == "steps[0].passes[0].clean.video.dtype"
    # A free run feeds its own output, so its outputs keep the latent's dtype, whatever it
    # computes in.
    runtime = {**_manifest().runtime, "compute_dtype": "float32"}
    _run(runtime=runtime, sigmas=SHORT_SIGMAS)
    document = _full_document()
    _set(document, "steps[29].next_latent.audio.dtype", "float32")
    _rejects_resealed(document, "steps[29].next_latent.audio.dtype")
    # So does the clean prediction. Only the velocity has the dtype that the model returns.
    document = _full_document()
    _set(document, "steps[3].passes[1].velocity.audio.dtype", "float32")
    _reseal(document)
    EvidenceTrace.from_json(json.dumps(document))
    _set(document, "steps[3].passes[1].clean.audio.dtype", "float32")
    _rejects_resealed(document, "steps[3].passes[1].clean.audio.dtype")


@pytest.mark.parametrize("candidate, reference", [("bfloat16", "float32"), ("float32", "float64")])
@pytest.mark.parametrize("shape, layout", [((2, 3), "TC"), ((), "")])
@pytest.mark.parametrize("value", [1 / 3, 0.5])
def test_operator_is_graded_against_a_wider_oracle(candidate, reference, shape, layout, value):
    """RFC section 3, rule 1: the reference is not rounded back to the candidate's dtype."""
    manifests = [
        _manifest(inputs=(), absent_inputs=(), plan=None, entry_point="operator", run_id=run_id)
        for run_id in ("operator", "oracle")
    ]
    exact = torch.full(shape, value, dtype=torch.float64)
    a, b = (exact.to(getattr(torch, dtype)) for dtype in (candidate, reference))
    traces = [
        EvidenceTrace.seal(
            manifest, captures=(TensorRecord.capture(t, name="score", layout=layout),)
        )
        for manifest, t in zip(manifests, (a, b), strict=True)
    ]
    report = _compare((traces[0], {"captures[0]": a}), (traces[1], {"captures[0]": b}), ORACLE)
    assert report.status == "pass"
    # Equal values in two dtypes have different digests, and that is no contradiction.
    assert (report.verdicts[0].metrics.mismatched_elements == 0) == (value == 0.5)
    assert EvidenceReport.from_json(report.to_json()) == report


@pytest.mark.parametrize("name, index", [("velocity", 8), ("next_latent", 2), ("block_28", 1)])
@pytest.mark.parametrize("stream", STREAMS)
def test_free_run_cannot_be_graded_after_it_diverges(name, index, stream):
    """Both streams feed the shared model call, so either one makes the step incomparable."""

    def diverge(path, tensor):
        return _drift(path, tensor) if path.endswith(f"next_latent.{stream}") else tensor

    official = _run(producer="official", sigmas=SHORT_SIGMAS)
    native = _run(change=diverge, sigmas=SHORT_SIGMAS)
    with pytest.raises(EvidenceError, match=re.escape(f"steps[1].latent.{stream}")) as caught:
        _compare(native, official, {name: "bounded"})
    assert caught.value.path == f"verdicts[{index}].mode"  # the first verdict on step 1
    assert _compare(native, official, {name: "report_only"}).status == "reported"
    # A tensor captured outside of the steps does not depend on their state.
    assert _compare(native, official, {"text_hidden": "bounded"}).status == "pass"


def test_bitwise_verdict_accepts_any_state():
    rollout = _run(sigmas=SHORT_SIGMAS)
    replay = _run(states=rollout[1], state_source="reference", sigmas=SHORT_SIGMAS)
    assert _compare(replay, rollout, {"next_latent": "bitwise"}).status == "pass"
    # A repeat that diverges is a recorded failure, not an invalid report.
    diverged = _run(change=_drift, sigmas=SHORT_SIGMAS)
    report = _compare(diverged, rollout, {"next_latent": "bitwise"})
    assert (report.status, report.first_failure) == ("fail", "steps[0].next_latent.video")


def test_two_teacher_forced_runs_can_be_compared_bitwise():
    """Row 20 repeats the native forward on the same recorded states."""
    states = _run(producer="official", sigmas=SHORT_SIGMAS)[1]
    forced = functools.partial(_run, state_source="reference", sigmas=SHORT_SIGMAS)
    first, repeat = (forced(change=_drift, states=states) for _ in range(2))
    assert _compare(repeat, first, {"next_latent": "bitwise"}).status == "pass"
    # Runs that were fed different states are not repeats of each other.
    other = {**states, "steps[1].latent.audio": torch.zeros(1, 3, 2, dtype=torch.bfloat16)}
    with pytest.raises(EvidenceError) as caught:
        _compare(forced(change=_drift, states=other), first, {"next_latent": "bitwise"})
    assert caught.value.path == "candidate.steps[1].latent.audio"


def test_edited_report_breaks_its_digest():
    document = json.loads(_short_report_json())
    document["verdicts"][0]["comparator"] = "other"
    _rejects(EvidenceReport, document, "sha256", "digest")


def test_any_wrong_json_value_fails_cleanly():
    """Only ``EvidenceError`` may escape, and no edit may pass its digest."""
    capture = TensorRecord.capture(torch.ones(2, 3), name="rms_norm", layout="TC")
    traces = [
        EvidenceTrace.seal(
            _manifest(producer, inputs=(), absent_inputs=(), plan=None), captures=(capture,)
        )
        for producer in ("native", "official")
    ]
    metrics = _metrics(torch.ones(2, 3), torch.ones(2, 3))
    verdict = VerdictRecord(
        "captures[0]", "bounded", "c-v1", "l-v1", *[capture] * 2, metrics, *[None] * 3, "pass"
    )
    operator_report = EvidenceReport.seal({"rms_norm": "bounded"}, *traces, (verdict,))
    trace, _ = _run(sigmas=(1.0, 0.0))
    for evidence in (operator_report, trace):
        document = json.loads(evidence.to_json())
        for path in list(_nodes(document)):
            if path.startswith(("steps[0].passes[1]", "steps[0].passes[3]")):
                continue  # the same record types as passes 0 and 2
            old = _get(document, path)
            for wrong in (None, True, -1, 0, 1.5, "", "x", [], {}):
                if type(old) is type(wrong) and old == wrong:
                    continue
                _set(document, path, wrong)
                with pytest.raises(EvidenceError):
                    type(evidence).from_json(json.dumps(document))
            _set(document, path, old)
