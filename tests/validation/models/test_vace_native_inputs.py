# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""File format, loader and comparisons of the recorded Wan VACE inputs, on synthetic data."""

import copy
import hashlib
import json
from dataclasses import fields

import pytest
import torch
from safetensors.torch import load_file

from rl_engine.models.wan import load_checkpoint_profile, require_fixture
from rl_engine.models.wan.condition_record import VaceTrajectory, sample_digest, tensor_digest
from rl_engine.validation.models import vace_native_inputs as native

FIXTURES = ("vace-recipe", "vace-noref", "vace-long")
VAE_SHA256 = "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"
WIDTH, TOKENS = 12, 24


@pytest.fixture(autouse=True, scope="module")
def small_model():
    """The real fixtures and checkpoint, with a latent of 4 x 4 x 6 and one head of width 12."""

    def fixture(*names):
        result = copy.deepcopy(require_fixture(*names))
        result["latent"] |= {"frames": 4, "height": 4, "width": 6}
        result["text_tokens"] = 5
        return result

    def profile(name):
        result = copy.deepcopy(load_checkpoint_profile(name))
        result["config"] |= {"num_attention_heads": 1, "attention_head_dim": WIDTH, "ffn_dim": 8}
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native, "require_fixture", fixture)
        patch.setattr(native, "load_checkpoint_profile", profile)
        yield


def normal(seed, *shape, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(dtype)


def make_trajectory(fixture_id, **changes):
    fixture = require_fixture(fixture_id, "wan2.1-vace-1.3b")
    sampler, references = fixture["sampler"], len(fixture["reference_images"])
    steps = sampler["run_steps"]
    table = torch.tensor(sampler["sigmas"], dtype=torch.float32)
    timesteps = torch.tensor([sampler["timesteps"][:steps]], dtype=torch.int64)
    condition = normal(1, 1, 96, 4, 4, 6, dtype=torch.bfloat16)
    condition[:, 16:, :references] = 0
    condition[:, 32:, references:] = 1
    prompt, negative = (normal(seed, 1, 5, 7, dtype=torch.bfloat16) for seed in (2, 3))
    latents = normal(4, 1, steps + 1, 16, 4, 4, 6)
    digests = tensor_digest(condition)
    arguments = {
        "profile_id": "identity-grpo",
        "adapter_version": "fixed-1",
        "cfg_branches": ("negative", "positive"),
        "cfg_scale": sampler["cfg_scale"],
        "prompt_embeds": prompt,
        "negative_prompt_embeds": negative,
        "all_latents": latents,
        "all_timesteps": timesteps,
        "model_timesteps": timesteps.float(),
        "sigma": table[None, :steps],
        "sigma_next": table[None, 1 : steps + 1],
        "velocity": normal(5, *latents[:, 1:].shape, dtype=torch.bfloat16),
        "noise": normal(6, *latents[:, 1:].shape),
        "all_log_probs": normal(7, 1, steps),
        "run_id": "record-1",
        "checkpoint_id": "wan2.1-vace-1.3b",
        "control_blocks": tuple(range(0, 30, 2)),
        "hint_scales": torch.ones(15),
        "condition_kind": "reference_images" if references else "default",
        "reference_frames": references,
        "condition_latents": condition,
        "condition_digests": digests,
        "sample_digests": sample_digest(digests, prompt, negative, latents[:, 0]),
        "encoder": "AutoencoderKLWan",
        "encoder_version": "diffusers 0.35.0",
        "encoder_sha256": VAE_SHA256,
        "encoder_dtype": "float32",
        "encoding_batch_size": 1,
        "noise_formula": "identity_grpo",
        "sigma_table": table,
        "log_prob_frames": tuple(range(4)),
        "hint_digests": tensor_digest(normal(8, steps * 2 * 15, 5)).reshape(1, steps, 2, 15, 32),
        "mean_digests": tensor_digest(normal(9, steps, 5)).reshape(1, steps, 32),
    }
    return VaceTrajectory(**arguments | changes)


def make_tensors(layout, file):
    """Random values. A BF16 result is the FP32 result rounded, as a precise program would give."""
    result = {}
    for number, (name, (shape, dtype)) in enumerate(sorted(layout.files[file].items())):
        if dtype == torch.uint8:
            value = tensor_digest(normal(number, len(torch.empty(shape[:-1]).flatten()), 5))
            result[name] = value.reshape(shape)
        else:
            result[name] = normal(number, *shape, dtype=dtype or torch.bfloat16)
    if file.endswith("-inputs.safetensors"):
        control, main = layout.blocks
        hidden = result[f"{main}.output_grad.hidden_states"]
        result[f"{control}.output_grad.hint"] = hidden.clone()
    return result


def make_run(key, layout, condition, adapter, number=1):
    arm = key.removesuffix("/blocks")
    fp32 = arm.startswith("diffusers_fp32")
    limits, half = arm in native.LIMIT_ARMS, arm.startswith(("diffusers_bf16", "omni"))
    program = "recipe" if arm == "record" else arm.split("_")[0]
    dtype = "float" if fp32 else "c10::BFloat16"
    kernel = {"backend": "flash", "query_dtype": dtype, "calls": 90, "compiled_regions": 0}
    return {
        "run_id": "record-1" if arm == "record" else f"{key}-{number}",
        "process_id": f"host-{number}",
        "source": "pipeline" if arm == "record" else "direct",
        "profile_id": "cuda-sm120-torch2.14.0-flash",
        "program": native.PROGRAMS[program],
        "sources": {"version": "0.43.0", "clean": True, "files": {}},
        "identity": {"gpu": "a card", "sm": [12, 0], "driver": "1", "cuda": "13.0"},
        "flags": {"deterministic": True},
        "weight_dtype": "torch.bfloat16" if half else "torch.float32",
        "weight_values": "bf16" if limits or half else "fp32",
        "weights_sha256": ("a" if limits or half else "b") * 64,
        "adapter_sha256": adapter if arm == "record" or arm.endswith("_adapter") else "none",
        "autocast": "none" if limits or half else "bfloat16",
        "kernels": {"forward": kernel, "backward": kernel if key.endswith("/blocks") else None},
        "condition_sha256": condition,
    }


def make_encoding(fixture_id):
    fixture = require_fixture(fixture_id, "wan2.1-vace-1.3b")
    prompts = {
        f"{name}_sha256": hashlib.sha256(fixture[name].encode()).hexdigest()
        for name in ("prompt", "negative_prompt")
    }
    return {"run_id": "encode-1", "reference_image_sha256": fixture["reference_images"], **prompts}


def fill_case(case, fixture_id):
    """Everything but the manifest. Returns the arguments of ``write_manifest``."""
    layout = native.CaseLayout(fixture_id)
    condition = native.write_trajectory(case, make_trajectory(fixture_id), layout)
    optional = {f"velocity/{arm}.safetensors" for arm in native.OPTIONAL_ARMS}
    for file in layout.files.keys() - optional - {native.TRAJECTORY}:
        native.write_tensors(case, file, make_tensors(layout, file), condition, layout)
    (case / native.ADAPTER_CONFIG).write_text("{}")
    (case / native.METRICS).write_text("{}")
    adapter = native.adapter_sha256(load_file(case / native.ADAPTER))
    runs = {key: make_run(key, layout, condition, adapter) for key in layout.runs()}
    return {"layout": layout, "runs": runs, "encoding": make_encoding(fixture_id)}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """The folder of the set and the arguments that made each manifest."""
    root, arguments = tmp_path_factory.mktemp("set"), {}
    for fixture_id in FIXTURES:
        case = root / native.CaseLayout(fixture_id).case_id
        arguments[fixture_id] = fill_case(case, fixture_id)
        native.write_manifest(case, **arguments[fixture_id])
    return root, arguments


def test_layout_has_the_names_of_the_plan():
    layouts = [native.CaseLayout(name) for name in FIXTURES]
    assert [x.case_id for x in layouts] == ["recipe-seed42", "noref-seed42", "long-seed135301"]
    assert [x.blocks for x in layouts] == [("vace_blocks.7", "blocks.14")] * 3
    assert [x.token_shape for x in layouts] == [(1, TOKENS, WIDTH)] * 3
    with pytest.raises(ValueError, match="unknown fixture"):
        native.CaseLayout("t2v")


def test_adapter_covers_both_chains():
    names = native.CaseLayout("vace-recipe").adapter_tensors()
    assert len(names) == 2 * (30 + 15) * 8
    first, last = (
        f"base_model.model.{x}.lora_A.weight"
        for x in ("blocks.0.attn1.to_q", "vace_blocks.14.attn2.to_out.0")
    )
    assert names[first] == names[last] == (32, WIDTH)
    assert names[first.replace("lora_A", "lora_B")] == (WIDTH, 32)


def test_trajectory_keeps_all_fields(recorded):
    root, _ = recorded
    layout = native.CaseLayout("vace-recipe")
    found = native.read_trajectory(root / layout.case_id, layout)
    for field in fields(VaceTrajectory):
        value, expected = (getattr(x, field.name) for x in (found, make_trajectory("vace-recipe")))
        if isinstance(expected, torch.Tensor):
            assert value.dtype == expected.dtype and torch.equal(value, expected), field.name
        else:
            assert value == expected and type(value) is type(expected), field.name


def test_manifest_describes_every_file(recorded):
    root, _ = recorded
    case = root / "recipe-seed42"
    manifest = json.loads((case / "manifest.json").read_bytes())
    files = {x.relative_to(case).as_posix(): x for x in case.rglob("*") if x.is_file()}
    assert manifest["files"].keys() == files.keys() - {"manifest.json"}
    for name, entry in manifest["files"].items():
        raw = files[name].read_bytes()
        assert entry == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        if name.endswith(".safetensors"):
            tensors = load_file(files[name])
            assert manifest["tensors"][name].keys() == tensors.keys()
            for key, value in tensors.items():
                assert manifest["tensors"][name][key]["shape"] == list(value.shape)


def test_weights_record_tells_fp32_values_from_widened_ones():
    half = {"a": normal(0, 4, 4, dtype=torch.bfloat16), "b": normal(1, 4, dtype=torch.bfloat16)}
    wide = {name: value.float() for name, value in half.items()}
    real = wide | {"b": normal(1, 4)}
    a, b, c = (native.weights_record(x) for x in (half, wide, real))
    assert a["weights_sha256"] == b["weights_sha256"] != c["weights_sha256"]
    assert [x["weight_values"] for x in (a, b, c)] == ["bf16", "bf16", "fp32"]
    assert [x["weight_dtype"] for x in (a, b)] == ["torch.bfloat16", "torch.float32"]
    with pytest.raises(ValueError, match="dtypes"):
        native.weights_record(wide | {"b": half["b"]})
