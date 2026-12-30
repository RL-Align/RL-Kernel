# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""File format, loader and comparisons of the recorded Wan VACE inputs, on synthetic data."""

import copy
import hashlib
import json
import shutil
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rl_engine.models.wan import load_checkpoint_profile, require_fixture
from rl_engine.models.wan.condition_record import VaceTrajectory, sample_digest, tensor_digest
from rl_engine.validation.common.native_limits import grade, limits_from_errors, pair_errors
from rl_engine.validation.models import vace_native_inputs as native
from rl_engine.validation.models.vace_native_kernels import KERNEL_ERRORS

FIXTURES = ("vace-recipe", "vace-noref", "vace-long")
VAE_SHA256 = "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"
WIDTH, TOKENS = 12, 24
JOINED = json.loads(KERNEL_ERRORS.read_bytes())
COMMITTED_LIMITS = Path(__file__).parents[3] / "docs/validation/vace-native-limits.json"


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
    folder, name = file.split("/")
    first = 1000 * int(name[:2]) if folder == "blocks" else 0  # other values at each step
    for number, (name, (shape, dtype)) in enumerate(sorted(layout.files[file].items()), first):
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


@lru_cache
def block_input_digests(fixture_id):
    layout, result = native.CaseLayout(fixture_id), {}
    for step in layout.block_steps:
        tensors = make_tensors(layout, f"blocks/{step:02d}-inputs.safetensors")
        result[f"step-{step:02d}"] = {k: native.tensor_sha256(v) for k, v in tensors.items()}
    return result


def make_block_inputs(layout):
    """The digests of the captured block inputs, by step and tensor name."""
    return copy.deepcopy(block_input_digests(layout.fixture_id))


def make_run(key, layout, condition, adapter, number=1):
    if key == "capture":  # BF16 without adapter, a process of its own, all captured calls
        run = make_run("diffusers_bf16", layout, condition, adapter, number)
        kernel = run["kernels"]["forward"]
        run |= {"run_id": f"{layout.case_id}-capture", "process_id": "host-capture"}
        run["block_inputs"] = make_block_inputs(layout)
        run["kernels"] = {
            f"step-{step:02d}": {
                "forward": {"negative": dict(kernel), "positive": dict(kernel)},
                "backward": dict(kernel),
            }
            for step in layout.block_steps
        }
        return run
    arm = key.removesuffix("/blocks")
    fp32 = arm.startswith("diffusers_fp32")
    limits, half = arm in native.LIMIT_ARMS, arm.startswith(("diffusers_bf16", "omni"))
    program = "recipe" if arm == "record" else arm.split("_")[0]
    dtype = "float" if fp32 else "c10::BFloat16"
    backend = "efficient" if fp32 else "flash"
    kernel = {"backend": backend, "query_dtype": dtype, "calls": 90, "compiled_regions": 0}
    recipe = program == "recipe"  # an environment of its own, with an older Diffusers
    source = "identity-grpo" if recipe else "diffusers==0.43.0"
    versions = {"torch": "2.14.0", "diffusers": "0.35.0" if recipe else "0.43.0"}
    versions |= {"vllm-omni": "0.24.0"} if arm == "omni" else {}
    identity = {"gpu": "a card", "sm": [12, 0], "driver": "1", "cuda": "13.0"}
    inputs = {"block_inputs": make_block_inputs(layout)} if key.endswith("/blocks") else {}
    return inputs | {
        "run_id": "record-1" if arm == "record" else f"{layout.case_id}-{key}-{number}",
        "process_id": f"host-{number}",
        "source": "pipeline" if arm == "record" else "direct",
        "profile_id": "cuda-sm120-torch2.14.0-flash",
        "program": native.PROGRAMS[program],
        "sources": {source: {"version": "1", "clean": True, "files": {}}},
        "identity": identity | {"versions": versions},
        "flags": {"matmul_allow_tf32": not limits, "cudnn_allow_tf32": not limits},
        "weight_dtype": "torch.bfloat16" if half else "torch.float32",
        "weight_values": "bf16" if limits or half else "fp32",
        "weights_sha256": ("a" if limits or half else "b") * 64,
        "adapter_sha256": adapter if arm == "record" or arm.endswith("_adapter") else "none",
        "autocast": "none" if limits or half else "bfloat16",
        "kernels": {
            "forward": kernel,
            "backward": dict(kernel) if key.endswith("/blocks") else None,
        },
        "condition_sha256": condition,
    }


def make_encoding(fixture_id):
    fixture = require_fixture(fixture_id, "wan2.1-vace-1.3b")
    prompts = {
        f"{name}_sha256": hashlib.sha256(fixture[name].encode()).hexdigest()
        for name in ("prompt", "negative_prompt")
    }
    return {"run_id": "encode-1", "reference_image_sha256": fixture["reference_images"], **prompts}


def expected_error(native_result, fp32):
    """The two measures of #1352 section 3, written out."""
    native_result, fp32 = native_result.double(), fp32.double()
    difference = native_result - fp32
    rms = fp32.square().mean().sqrt()
    return [
        float((difference.square().sum() / fp32.square().sum()).sqrt()),
        float(difference.abs().max() / rms),
    ]


def make_errors(layout, read):
    """The errors of one process, from the files that ``read`` returns."""
    result = {}
    for kind, suffix in (("base", ""), ("adapter", "_adapter")):
        bf16, fp32 = (f"diffusers_{x}{suffix}.safetensors" for x in ("bf16", "fp32"))

        def pairs(folder, bf16=bf16, fp32=fp32):
            a, b = read(folder + bf16), read(folder + fp32)
            return {name: (a[name], b[name]) for name in a}

        velocity, errors = pairs("velocity/"), {}
        for step in range(layout.fixture["sampler"]["run_steps"]):
            for branch in ("negative", "positive"):
                a, b = velocity[branch]
                errors[f"step-{step:02d}/{branch}"] = {"velocity": expected_error(a[step], b[step])}
        hints = {name: expected_error(*pair) for name, pair in pairs("hints/").items()}
        errors[f"step-{layout.hint_step:02d}/positive"] |= hints
        for position, names in layout.errors[kind].items():  # hints that no file holds
            if "/pass-" not in position:
                absent = names - errors[position].keys()
                errors[position] |= {name: [0.001, 0.01] for name in absent}
        for step in layout.block_steps:
            block = {k: expected_error(*pair) for k, pair in pairs(f"blocks/{step:02d}-").items()}
            errors |= {f"step-{step:02d}/pass-{n}": block for n in (1, 2)}
        result[kind] = errors
    return result


def make_metrics(layout, condition, adapter, errors, processes=2):
    keys = [key for key in layout.runs() if key.removesuffix("/blocks") in native.LIMIT_ARMS]
    return {
        "schema": "wan-vace-native-metrics.v1",
        "condition_sha256": condition,
        "processes": {
            f"host-{n}": {
                "runs": {key: make_run(key, layout, condition, adapter, n) for key in keys},
                "errors": copy.deepcopy(errors),
            }
            for n in range(1, processes + 1)
        },
        "report": {"log_prob": 0.0},
    }


def write_metrics(case, layout, condition, adapter, processes=2):
    errors = make_errors(layout, lambda file: load_file(case / file))
    metrics = make_metrics(layout, condition, adapter, errors, processes)
    (case / native.METRICS).write_text(json.dumps(metrics))


def fill_case(case, fixture_id):
    """Everything but the manifest. Returns the arguments of ``write_manifest``."""
    layout = native.CaseLayout(fixture_id)
    condition = native.write_trajectory(case, make_trajectory(fixture_id), layout)
    optional = {f"velocity/{arm}.safetensors" for arm in native.OPTIONAL_ARMS}
    for file in layout.files.keys() - optional - {native.TRAJECTORY}:
        native.write_tensors(case, file, make_tensors(layout, file), condition, layout)
    (case / native.ADAPTER_CONFIG).write_text("{}")
    adapter = native.adapter_sha256(load_file(case / native.ADAPTER))
    write_metrics(case, layout, condition, adapter)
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


def test_a_larger_checkpoint_needs_only_a_fixture(cases, tmp_path, monkeypatch):
    """Sizes of VACE 14B: 40 blocks, and 8 hints that go into every fifth block."""
    small = native.require_fixture

    def fixture(name, checkpoint_id):
        if name != "vace-large":
            return small(name, checkpoint_id)
        return small("vace-noref", "wan2.1-vace-1.3b") | {"checkpoint_id": checkpoint_id}

    monkeypatch.setattr(native, "require_fixture", fixture)
    for table, value in (("CHECKPOINTS", "wan2.1-vace-14b"), ("HINT_STEPS", 0)):
        monkeypatch.setitem(getattr(native, table), "vace-large", value)
    monkeypatch.setitem(native.BLOCK_STEPS, "vace-large", (0,))
    layout = native.CaseLayout("vace-large")
    assert layout.blocks == ("vace_blocks.4", "blocks.20")
    assert layout.hint_names == [f"hint.{i}" for i in range(8)]
    assert len(layout.adapter_tensors()) == 2 * (40 + 8) * 8
    names = layout.files["blocks/00-diffusers_bf16.safetensors"]
    assert {x.split(".weight_grad")[0] for x in names if "weight_grad" in x} == {*layout.blocks}

    errors = {
        kind: {k: {name: [0.01, 0.1] for name in names} for k, names in positions.items()}
        for kind, positions in layout.errors.items()
    }
    raw = json.dumps(make_metrics(layout, "c" * 64, "f" * 64, errors)).encode()
    (tmp_path / native.METRICS).write_bytes(raw)
    files = {native.METRICS: {"sha256": hashlib.sha256(raw).hexdigest()}}
    manifest = {"condition_sha256": "c" * 64, "adapter_sha256": "f" * 64, "files": files}
    case = native.NativeInputs(tmp_path, layout, manifest, None)
    limits = native.build_limits([case])
    assert limits["checkpoint_id"] == "wan2.1-vace-14b"
    assert limits["base"].keys() == {"velocity", *layout.hint_names, *names}
    for wrong in ([case, case], [case, *cases], [*cases, case]):
        with pytest.raises(ValueError, match="one case of each fixture"):
            native.build_limits(wrong)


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


def open_case(root, fixture_id="vace-recipe"):
    return native.load_native_inputs(root, fixture_id, unpublished=True)


@pytest.fixture(scope="module")
def cases(recorded):
    return [open_case(recorded[0], name) for name in FIXTURES]


@pytest.fixture(scope="module")
def limits(cases, tmp_path_factory):
    path = tmp_path_factory.mktemp("limits") / "limits.json"
    path.write_text(json.dumps(native.build_limits(cases)))
    return native.load_limits(path)


def copy_case(recorded, tmp_path, fixture_id="vace-noref"):
    """A writable copy of a case without its manifest, and the arguments to write one."""
    name = native.CaseLayout(fixture_id).case_id
    case = tmp_path / name
    shutil.copytree(recorded[0] / name, case)
    (case / native.MANIFEST).unlink()
    return case, copy.deepcopy(recorded[1][fixture_id])


def edit(path, change):
    """Change the content of a JSON file in place."""
    value = json.loads(path.read_bytes())
    change(value)
    path.write_text(json.dumps(value))


def rewrite(path, **changes):
    """Change tensors of a file and keep its header."""
    with safe_open(path, "pt") as file:
        header = file.metadata()
    save_file(load_file(path) | changes, path, metadata=header)


def put(record, path, value):
    """Set one entry of nested dicts, or remove it with ``DELETE``."""
    for key in path[:-1]:
        record = record[key]
    if value is DELETE:
        del record[path[-1]]
    else:
        record[path[-1]] = value


DELETE = object()


@pytest.mark.parametrize("fixture_id", FIXTURES)
def test_recorded_files_load(recorded, fixture_id):
    case = open_case(recorded[0], fixture_id)
    case.verify()
    steps = {"vace-recipe": 25, "vace-noref": 1, "vace-long": 10}[fixture_id]
    velocity = case.tensors("velocity/diffusers_bf16.safetensors")["positive"]
    assert len(velocity) == case.trajectory.all_timesteps.shape[1] == steps
    last = case.velocity("diffusers_bf16", steps - 1, "positive")
    assert torch.equal(last.tensors["velocity"], velocity[-1:])
    for step, branch in ((steps, "positive"), (-1, "positive"), (0, "both")):
        with pytest.raises(ValueError, match="no step|unknown branch"):
            case.velocity("diffusers_bf16", step, branch)


def test_a_changed_tensor_with_the_old_digest_is_refused(recorded, tmp_path):
    root = tmp_path / "set"
    shutil.copytree(recorded[0] / "noref-seed42", root / "noref-seed42")
    path = root / "noref-seed42/hints/diffusers_bf16.safetensors"
    rewrite(path, **{"hint.3": load_file(path)["hint.3"] * 2})
    case = open_case(root, "vace-noref")
    assert case.hints("diffusers_fp32").tensors
    with pytest.raises(ValueError, match="hint.3 was changed"):
        case.hints("diffusers_bf16")
    with pytest.raises(ValueError, match="was changed"):
        case.verify()


def test_the_trajectory_of_another_fixture_is_refused(tmp_path):
    layout = native.CaseLayout("vace-recipe")
    for changes in (
        {"cfg_scale": 5.0},
        {"hint_scales": torch.full((15,), 0.5)},
        {"hint_digests": None},
        {"mean_digests": None},
        {
            "checkpoint_id": "wan2.1-vace-14b",
            "control_blocks": tuple(range(0, 40, 5)),
            "hint_scales": torch.ones(8),
            "hint_digests": None,
        },
    ):
        with pytest.raises(ValueError, match="does not belong|missing"):
            native.write_trajectory(tmp_path, make_trajectory("vace-recipe", **changes), layout)
    for other in ("vace-noref", "vace-long"):
        with pytest.raises(ValueError, match="does not belong to vace-recipe"):
            native.write_trajectory(tmp_path, make_trajectory(other), layout)
    table = make_trajectory("vace-long").sigma_table
    record = make_trajectory("vace-noref")
    shifted = {"sigma_table": table, "sigma": table[None, :1], "sigma_next": table[None, 1:2]}
    with pytest.raises(ValueError, match="sigma"):
        native.write_trajectory(
            tmp_path, replace(record, **shifted), native.CaseLayout("vace-noref")
        )
    assert not list(tmp_path.iterdir())


def test_a_field_of_the_trajectory_cannot_be_dropped(recorded, tmp_path):
    case, arguments = copy_case(recorded, tmp_path)
    layout, path = arguments["layout"], case / native.TRAJECTORY
    good = path.read_bytes()
    tensors = load_file(path)
    with safe_open(path, "pt") as file:
        header = file.metadata()
    settings = json.loads(header["settings"])
    del settings["encoder_version"]
    save_file(tensors, path, metadata=header | {"settings": json.dumps(settings)})
    with pytest.raises(ValueError, match="encoder_version"):
        native.read_trajectory(case, layout)
    path.write_bytes(good)
    save_file(tensors, path, metadata=header | {"condition_sha256": "0" * 64})
    with pytest.raises(ValueError, match="another condition"):
        native.read_trajectory(case, layout)
    save_file(
        tensors | {"prompt_embeds": tensors["negative_prompt_embeds"].clone()},
        path,
        metadata=header,
    )
    with pytest.raises(ValueError, match="sample_digests"):
        native.read_trajectory(case, layout)


@pytest.mark.parametrize(
    ("file", "name", "change", "message"),
    [
        (
            "adapter/adapter_model.safetensors",
            "base_model.model.vace_blocks.0.attn1.to_q.lora_B.weight",
            torch.zeros_like,
            "factor is zero",
        ),
        (
            "adapter/adapter_model.safetensors",
            "base_model.model.vace_blocks.0.attn1.to_q.lora_B.weight",
            None,
            "missing",
        ),
        (
            "adapter/adapter_model.safetensors",
            "base_model.model.blocks.0.attn1.to_q.lora_A.weight",
            torch.Tensor.float,
            "expected",
        ),
        (
            "blocks/09-diffusers_bf16.safetensors",
            "vace_blocks.7.weight_grad.attn2.to_v.bias",
            None,
            "missing",
        ),
        (
            "blocks/09-diffusers_fp32.safetensors",
            "blocks.14.input_grad.temb",
            torch.Tensor.bfloat16,
            "expected",
        ),
        (
            "blocks/09-diffusers_fp32.safetensors",
            "blocks.14.input_grad.temb",
            lambda x: x[:, :1],
            "expected",
        ),
        (
            "blocks/09-diffusers_fp32.safetensors",
            "blocks.14.input_grad.temb",
            lambda x: x * torch.nan,
            "finite",
        ),
        (
            "blocks/09-inputs.safetensors",
            "vace_blocks.7.output_grad.hint",
            lambda x: x + 1,
            "take the hint",
        ),
        ("velocity/diffusers_fp32.safetensors", "negative", torch.Tensor.bfloat16, "expected"),
        ("hints/diffusers_bf16.safetensors", "hint.14", None, "missing"),
    ],
)
def test_block_capture_is_complete(tmp_path, file, name, change, message):
    """Each file takes only the full set of finite tensors. The hint must reach the main block."""
    layout = native.CaseLayout("vace-recipe")
    tensors = make_tensors(layout, file)
    value = tensors.pop(name)
    if change is not None:
        tensors[name] = change(value)
    with pytest.raises(ValueError, match=message):
        native.write_tensors(tmp_path, file, tensors, "c" * 64, layout)
    assert not list(tmp_path.iterdir())


def test_a_block_has_all_its_weights():
    """The names of Diffusers for one block: 8 projections with bias, 4 norms, the MLP, norm2."""
    files = native.CaseLayout("vace-recipe").files
    assert [int(x[7:9]) for x in sorted(files) if x.endswith("-inputs.safetensors")] == [
        0,
        5,
        9,
        14,
        18,
        23,
    ]
    names = files["blocks/00-diffusers_bf16.safetensors"]
    counts = {
        b: sum(x.startswith(f"{b}.weight_grad.") for x in names)
        for b in ("vace_blocks.7", "blocks.14")
    }
    assert counts == {"vace_blocks.7": 27 + 2, "blocks.14": 27}  # the control block has proj_out
    lora = [x for x in files["blocks/00-diffusers_bf16_adapter.safetensors"] if "weight_grad" in x]
    assert len(lora) == 2 * 8 * 2 and all("lora_" in x for x in lora)


def test_existing_files_are_kept(recorded, tmp_path):
    case, arguments = copy_case(recorded, tmp_path)
    layout, file = arguments["layout"], "hints/diffusers_bf16.safetensors"
    with pytest.raises(ValueError, match="exists"):
        native.write_tensors(case, file, make_tensors(layout, file), "c" * 64, layout)
    native.write_manifest(case, **arguments)
    with pytest.raises(ValueError, match="exists"):
        native.write_manifest(case, **arguments)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda case: (case / "notes.txt").write_text("x"), "notes.txt"),
        (
            lambda case: (case / "hints/diffusers_fp32.safetensors").unlink(),
            "missing or unexpected",
        ),
        (lambda case: (case / "adapter/adapter_config.json").unlink(), "missing or unexpected"),
        (
            lambda case: rewrite(
                case / "hints/diffusers_bf16.safetensors",
                **{"hint.2": normal(0, 1, TOKENS, WIDTH, dtype=torch.bfloat16)},
            ),
            "do not fit the tensors",
        ),
    ],
)
def test_an_incomplete_case_gets_no_manifest(recorded, tmp_path, change, message):
    case, arguments = copy_case(recorded, tmp_path)
    change(case)
    with pytest.raises(ValueError, match=message):
        native.write_manifest(case, **arguments)
    assert not (case / native.MANIFEST).exists()


def test_one_condition_per_fixture(recorded, tmp_path):
    """A second encoding of the same fixture cannot supply a file or a run."""
    case, arguments = copy_case(recorded, tmp_path)
    layout, file = arguments["layout"], "hints/diffusers_bf16.safetensors"
    runs = copy.deepcopy(arguments["runs"])
    runs["recipe_adapter"]["condition_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="recipe_adapter: condition_sha256"):
        native.write_manifest(case, **arguments | {"runs": runs})
    good = (case / file).read_bytes()
    (case / file).unlink()
    native.write_tensors(case, file, make_tensors(layout, file), "d" * 64, layout)
    with pytest.raises(ValueError, match="another condition"):
        native.write_manifest(case, **arguments)
    (case / file).write_bytes(good)
    for name, value in (
        ("run_id", "unknown"),
        ("prompt_sha256", arguments["encoding"]["negative_prompt_sha256"]),
        ("reference_image_sha256", ["e" * 64]),
        ("source_video", "a.mp4"),
    ):
        with pytest.raises(ValueError, match="encoding"):
            wrong = arguments["encoding"] | {name: value}
            native.write_manifest(case, **arguments | {"encoding": wrong})
    native.write_manifest(case, **arguments)


def test_the_order_of_the_reference_images_is_checked():
    layout, encoding = native.CaseLayout("vace-recipe"), make_encoding("vace-recipe")
    native.check_encoding(encoding, layout)
    encoding["reference_image_sha256"] = encoding["reference_image_sha256"][::-1]
    with pytest.raises(ValueError, match="reference_image_sha256"):
        native.check_encoding(encoding, layout)


def refuse_run(key, path, value, message, extra=()):
    layout = native.CaseLayout("vace-recipe")
    runs = {x: make_run(x, layout, "c" * 64, "f" * 64) for x in {*layout.runs(), *extra}}
    native.check_runs(copy.deepcopy(runs), layout, "c" * 64)
    runs = copy.deepcopy(runs)
    put(runs, (key, *path), value)
    with pytest.raises(ValueError, match=message):
        native.check_runs(runs, layout, "c" * 64)


def test_fp32_arm_uses_bf16_values():
    """FP32 values of the file, or another BF16 checkpoint, in the arm that gives the limits."""
    refuse_run("diffusers_fp32", ["weight_values"], "fp32", "weight_values")
    refuse_run("diffusers_fp32", ["weights_sha256"], "b" * 64, "weights_sha256 differs")
    refuse_run("diffusers_fp32", ["weight_dtype"], "torch.bfloat16", "weight_dtype")
    refuse_run("diffusers_fp32", ["kernels", "forward", "query_dtype"], "c10::BFloat16", "query")


def test_autocast_arm_needs_fp32_weights():
    for arm in ("diffusers_autocast_adapter", "recipe_adapter", "record"):
        refuse_run(arm, ["weight_dtype"], "torch.bfloat16", "weight_dtype")
        refuse_run(arm, ["weight_values"], "bf16", "weight_values")
        refuse_run(arm, ["autocast"], "none", "autocast")
        refuse_run(arm, ["kernels", "forward", "query_dtype"], "float", "query")


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["run_id"], DELETE, "missing fields"),
        (["run_id"], "unknown", "run_id is unknown"),
        (["run_id"], "recipe-seed42-diffusers_bf16-1", "same run_id"),
        (["profile_id"], "", "profile_id is unknown"),
        (["source"], "pipeline", "source"),
        (["program"], "identity-grpo", "program"),
        (["sources"], {}, "sources is empty"),
        (["identity"], {"gpu": "unknown"}, "card is unknown"),
        (["identity", "driver"], "2", "identity differs"),
        (["adapter_sha256"], "none", "adapter_sha256"),
        (["kernels", "forward", "backend"], "auto", "unknown forward kernel"),
        (["kernels", "forward", "calls"], 0, "unknown forward kernel"),
        (["kernels", "backward"], None, "wrong backward kernel"),
        (["kernels", "backward", "backend"], "unknown", "unknown backward kernel"),
        (["kernels", "backward", "query_dtype"], "float", "the backward query"),
        (["kernels", "backward"], DELETE, "both directions"),
    ],
)
def test_run_records_are_complete(path, value, message):
    refuse_run("diffusers_bf16_adapter/blocks", path, value, message)


TF32 = ("matmul_allow_tf32", "cudnn_allow_tf32")


@pytest.mark.parametrize("flag", TF32)
@pytest.mark.parametrize("key", ["diffusers_bf16", "diffusers_fp32_adapter/blocks", "capture"])
def test_a_limit_arm_with_tf32_is_refused(key, flag):
    """FP32 multiplications with 10 bits are no FP32 reference. A missing flag is not off."""
    for value in (True, None, DELETE):
        refuse_run(key, ["flags", flag], value, f"{key}: {flag} is not off")


@pytest.mark.parametrize("key", ["record", "recipe_adapter", "diffusers_autocast_adapter", "omni"])
@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["identity", "gpu"], "another card", "identity|gpu"),
        (["identity", "driver"], "2", "identity|driver"),
        (["identity", "versions", "torch"], "2.13.0", "identity|torch version"),
        (["identity", "cuda"], "12.0", "identity|cuda"),
        (["kernels", "forward", "backend"], "math", "backend"),
    ],
)
def test_all_arms_ran_like_the_limit_arms(key, path, value, message):
    refuse_run(key, path, value, f"({message}) differs", extra=("omni",))


@pytest.mark.parametrize("key", ["record", "recipe_adapter", "diffusers_fp32", "omni", "capture"])
def test_the_sources_are_clean_and_the_same(key):
    layout = native.CaseLayout("vace-recipe")
    source = next(iter(make_run(key, layout, "c" * 64, "f" * 64)["sources"]))
    for value in (False, None, DELETE):
        refuse_run(key, ["sources", source, "clean"], value, "is not clean", extra=("omni",))
    refuse_run(key, ["sources", source, "version"], "2", "differs", extra=("omni",))


def test_fp32_weights_are_those_of_the_record():
    """And never the digest of the BF16 weights, in all of them or in one."""
    for key in ("record", "recipe_adapter", "diffusers_autocast_adapter"):
        for digest in ("9" * 64, "a" * 64):
            refuse_run(key, ["weights_sha256"], digest, "weights_sha256")
    layout = native.CaseLayout("vace-noref")
    runs = {x: make_run(x, layout, "c" * 64, "f" * 64) for x in layout.runs()}
    for run in runs.values():
        run["weights_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="the FP32 weights have the digest of the BF16 weights"):
        native.check_runs(runs, layout, "c" * 64)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["run_id"], DELETE, "missing fields"),
        (["run_id"], "recipe-seed42-diffusers_bf16-1", "same run_id"),
        (["weights_sha256"], "b" * 64, "weights_sha256 differs"),
        (["weight_dtype"], "torch.float32", "weight_dtype"),
        (["adapter_sha256"], "f" * 64, "adapter_sha256"),
        (["autocast"], "bfloat16", "autocast"),
        (["program"], "identity-grpo", "program"),
        (["identity", "gpu"], "another card", "identity differs"),
        (["kernels"], DELETE, "missing fields"),
        (["kernels"], {}, "kernels needs .*step-00"),
        (["kernels", "step-09"], DELETE, "kernels"),
        (["kernels", "step-09", "forward"], DELETE, "kernels"),
        (["kernels", "step-09", "forward", "negative"], DELETE, "kernels"),
        (["kernels", "step-09", "backward"], DELETE, "kernels"),
        (["kernels", "step-09", "forward", "negative"], None, "forward kernel"),
        (["kernels", "step-09", "forward", "negative", "calls"], 0, "forward kernel"),
        (["kernels", "step-09", "forward", "negative", "backend"], "math", "backend differs"),
        (["kernels", "step-09", "backward"], None, "wrong backward kernel"),
        (["kernels", "step-09", "backward", "backend"], "math", "backend differs"),
        (["kernels", "step-09", "backward", "query_dtype"], "float", "backward query"),
        (["block_inputs"], DELETE, "block_inputs"),
        (["block_inputs", "step-09"], DELETE, "block_inputs"),
    ],
)
def test_the_capture_is_a_run_with_all_its_kernels(path, value, message):
    refuse_run("capture", path, value, message)


def test_only_a_case_with_blocks_has_a_capture():
    with_capture = [x for x in FIXTURES if "capture" in native.CaseLayout(x).runs()]
    assert with_capture == ["vace-recipe"]


@pytest.mark.parametrize("key", ["diffusers_fp32/blocks", "diffusers_bf16_adapter/blocks"])
def test_all_replays_take_the_captured_inputs(key):
    """The FP32 arm too: its digests are those of the BF16 values that it widened."""
    name = "blocks.14.input.encoder_hidden_states"
    refuse_run(key, ["block_inputs", "step-05", name], "9" * 64, "block_inputs differs")
    refuse_run(key, ["block_inputs", "step-05"], DELETE, "block_inputs needs")
    refuse_run(key, ["block_inputs"], DELETE, "block_inputs")


def test_replay_digests_undo_the_widening():
    name = "blocks.14.input.temb"
    table = {"blocks.14.input.rotary_emb.0": normal(1, 1, 4, 1, 2)}
    half = {name: normal(0, 1, 6, 4, dtype=torch.bfloat16)}
    digests = native.replay_digests(half | table)
    wide = {name: half[name].float()}
    assert native.replay_digests(wide | table) == digests
    assert digests == {k: native.tensor_sha256(v) for k, v in (half | table).items()}
    assert native.replay_digests({name: wide[name] * 4} | table) != digests
    with pytest.raises(ValueError, match="BF16 cannot hold"):
        native.replay_digests({name: wide[name] * (1 + 2**-12)} | table)


def test_missing_and_unknown_arms_are_refused():
    layout = native.CaseLayout("vace-noref")
    runs = {x: make_run(x, layout, "c" * 64, "f" * 64) for x in layout.runs()}
    extra = {"omni": make_run("omni", layout, "c" * 64, "f" * 64)}
    native.check_runs(runs | extra, layout, "c" * 64)
    for wrong in (
        {k: v for k, v in runs.items() if k != "recipe_adapter"},
        runs | {"diffusers_bf16/blocks": runs["diffusers_bf16"]},
        runs | {"sglang": runs["diffusers_bf16"]},
    ):
        with pytest.raises(ValueError, match="missing or unexpected runs"):
            native.check_runs(wrong, layout, "c" * 64)


def test_same_run_is_not_a_repeat(cases, limits):
    """Neither in the metrics nor in a comparison."""
    case = cases[1]
    metrics = case.metrics()
    first, second = metrics["processes"].values()
    second["runs"]["diffusers_bf16"]["run_id"] = first["runs"]["diffusers_bf16"]["run_id"]
    with pytest.raises(ValueError, match="same run is not a repeat"):
        native.check_metrics(metrics, case.layout, case.manifest["condition_sha256"])
    metrics = case.metrics()
    del metrics["processes"]["host-2"]
    with pytest.raises(ValueError, match="two processes"):
        native.check_metrics(metrics, case.layout, case.manifest["condition_sha256"])
    bf16, fp32 = references(case)
    with pytest.raises(ValueError, match="same run is used twice"):
        native.compare_velocity(bf16, bf16, fp32, limits)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["schema"], "v0", "schema"),
        (["condition_sha256"], "d" * 64, "another condition"),
        (["processes", "host-2", "runs", "diffusers_fp32"], DELETE, "needs"),
        (
            ["processes", "host-2", "runs", "diffusers_fp32", "process_id"],
            "host-1",
            "not of process",
        ),
        (["processes", "host-2", "runs", "diffusers_fp32", "weights_sha256"], "b" * 64, "differs"),
        (["processes", "host-2", "runs", "diffusers_fp32", "identity", "gpu"], "other", "differs"),
        (["processes", "host-2", "runs", "diffusers_fp32", "flags", TF32[1]], True, "not off"),
        (
            ["processes", "host-2", "runs", "diffusers_bf16", "kernels", "forward", "backend"],
            "math",
            "backend differs",
        ),
        (
            ["processes", "host-2", "runs", "diffusers_fp32/blocks", "block_inputs", "step-05"],
            {},
            "block_inputs differs",
        ),
        (
            ["processes", "host-2", "runs", "diffusers_fp32/blocks", "block_inputs"],
            DELETE,
            "block_inputs is missing",
        ),
        (["processes", "host-2", "errors", "base", "step-03/negative", "hint.9"], DELETE, "base"),
        (["processes", "host-2", "errors", "adapter"], DELETE, "positions in adapter"),
        (["processes", "host-2", "errors", "base", "step-05/pass-2"], DELETE, "step-05/pass-2"),
        (["processes", "host-2", "errors", "base", "step-24/negative"], DELETE, "step-24/negative"),
        (
            ["processes", "host-2", "errors", "base", "step-14/positive", "hint.9"],
            DELETE,
            "tensors in base",
        ),
        (
            ["processes", "host-2", "errors", "base", "step-03/positive", "velocity"],
            [0.1],
            "valid error",
        ),
        (
            ["processes", "host-2", "errors", "base", "step-03/positive", "velocity"],
            [float("nan"), 1],
            "valid error",
        ),
        (
            ["processes", "host-2", "errors", "base", "step-03/positive", "velocity"],
            [-0.1, 1],
            "valid error",
        ),
    ],
)
def test_incomplete_metrics_are_refused(cases, path, value, message):
    case = cases[0]
    metrics = case.metrics()
    put(metrics, path, value)
    with pytest.raises(ValueError, match=message):
        native.check_metrics(metrics, case.layout, case.manifest["condition_sha256"])


def test_limits_match_report(cases, limits, tmp_path):
    """The limits are twice the largest error over all inputs, and no hand can change one."""
    values = [
        case.metrics()["processes"][process]["errors"]["adapter"][position]["velocity"]
        for case in cases
        for process in ("host-1", "host-2")
        for position in case.layout.errors["adapter"]
        if "pass" not in position
    ]
    largest = [max(x[i] for x in values) for i in (0, 1)]
    entry = limits["adapter"]["velocity"]
    assert entry["largest"] == largest and entry["limit"] == [2 * x for x in largest]
    assert entry["inputs"] == 2 * (25 + 1 + 10) and entry["spread"] == [0, 0]
    assert limits["base"]["blocks.14.input_grad.temb"]["inputs"] == 6
    native.check_limits(limits, cases)

    path = tmp_path / "limits.json"
    for field, value in (("limit", [0.9, 9.0]), ("largest", [1e-9, 1e-9]), ("limit", None)):
        wrong = copy.deepcopy(limits)
        wrong["base"]["velocity"][field] = value
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="not twice the largest error"):
            native.load_limits(path)
    # Both numbers changed together: only the recorded metrics can tell.
    wrong["base"]["velocity"] |= {"largest": [0.25, 1.0], "limit": [0.5, 2.0]}
    path.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="give other limits"):
        native.check_limits(native.load_limits(path), cases)
    with pytest.raises(ValueError, match="one case of each fixture"):
        native.build_limits(cases[:2])


@pytest.fixture(params=["synthetic", "committed"])
def limits_file(request, tmp_path):
    """A writable copy of a limits file, the committed one or one of the synthetic cases."""
    path = tmp_path / "limits.json"
    if request.param == "committed":
        path.write_bytes(COMMITTED_LIMITS.read_bytes())
    else:
        path.write_bytes(native._json(native.build_limits(request.getfixturevalue("cases"))))
    return path


def check_limits_file(path):
    """What ``check_limits`` expects of the file, as far as the layout of the cases gives it."""
    limits = native.load_limits(path)
    assert path.read_bytes() == native._json(limits), "not the output of build_limits"
    fields = {"schema", "checkpoint_id", "identity", "weights_sha256", "adapter_sha256", "kernels"}
    joined = "cards" in limits
    cards = {"cards", "kernel_errors_sha256"} if joined else set()
    assert limits.keys() == fields | {"cases", "base", "adapter"} | cards
    assert limits["checkpoint_id"] == "wan2.1-vace-1.3b"
    backends = {"bf16": "flash", "fp32": "efficient"}
    calls = {f"{x}/{way}": b for x, b in backends.items() for way in ("forward", "backward")}
    assert limits["kernels"] == calls
    layouts = {layout.case_id: layout for layout in map(native.CaseLayout, FIXTURES)}
    assert limits["cases"].keys() == layouts.keys()
    digests = [limits["weights_sha256"], limits["adapter_sha256"]]
    for case in limits["cases"].values():
        assert case.keys() == {"condition_sha256", "metrics_sha256", "processes"}
        assert case["processes"] >= 2
        digests += [case["condition_sha256"], case["metrics_sha256"]]
    assert all(len(x) == 64 and int(x, 16) >= 0 for x in digests)
    for kind in ("base", "adapter"):
        places = {}  # the inputs with an error of this name; two passes are one input
        for case_id, layout in layouts.items():
            for position, names in layout.errors[kind].items():
                for name in names:
                    places.setdefault(name, set()).add(f"{case_id}/{position.split('/pass-')[0]}")
        assert limits[kind].keys() == places.keys(), f"{kind}: other tensors"
        for name, entry in limits[kind].items():
            maximum = {"maximum"} if joined else set()
            assert entry.keys() == {"largest", "at", "spread", "inputs", "limit"} | maximum
            assert entry["inputs"] == len(places[name]) and {*entry["at"]} <= places[name], name
            for i, largest in enumerate(entry["largest"]):
                assert 0 <= entry["spread"][i] <= largest, name
                valid = entry["largest"][0] < 0.5
                assert entry["limit"][i] == 2 * largest if valid else entry["limit"] is None, name


def test_the_limits_file_has_every_limit(limits_file):
    check_limits_file(limits_file)


@pytest.mark.parametrize("kind", ["base", "adapter"])
@pytest.mark.parametrize("name", ["velocity", "hint.14", "blocks.14.input_grad.temb"])
def test_a_limit_edited_by_hand_is_refused(limits_file, kind, name):
    raw = limits_file.read_bytes()
    relative, maximum = json.loads(raw)[kind][name]["limit"]
    for field, value in (
        ("limit", [relative * 1.01, maximum]),
        ("limit", [relative, maximum * 1.01]),
        ("limit", None),
        ("largest", [relative / 2, maximum]),
        ("largest", [0.5, maximum / 2]),
    ):
        limits_file.write_bytes(raw)
        edit(limits_file, lambda limits: put(limits, [kind, name, field], value))
        with pytest.raises(ValueError, match=f"{kind} {name}: .* is not twice the largest error"):
            native.load_limits(limits_file)


@pytest.mark.parametrize(
    "path, value",
    [
        (["base", "hint.3"], DELETE),
        (["adapter", "hint.15"], {"largest": [0.1, 0.1], "limit": [0.2, 0.2]}),
        (["base", "velocity", "inputs"], 71),
        (["base", "velocity", "at", 1], "recipe-seed42/step-25/positive"),
        (["adapter", "velocity", "spread", 0], 1.0),
        (["kernels", "fp32/forward"], "math"),
        (["cases", "long-seed135301"], DELETE),
        (["cases", "noref-seed42", "processes"], 1),
        (["cases", "noref-seed42", "metrics_sha256"], "none"),
    ],
)
def test_other_edits_of_the_limits_file_are_found(limits_file, path, value):
    limits = json.loads(limits_file.read_bytes())
    put(limits, path, value)
    limits_file.write_bytes(native._json(limits))
    with pytest.raises((AssertionError, ValueError)):
        check_limits_file(limits_file)


# Largest BF16-FP32 errors (relative L2, max/RMS) of the recorded set and their inputs. A script
# without rl_engine computed them from the stored tensors. Only for names whose errors are the same
# in all processes and whose tensors the files hold for all inputs. The recorded kernel is flash.
STORED_ERRORS = {
    ("base", "velocity"): (
        (0.0476812, "long-seed135301/step-00/negative"),
        (0.984938, "recipe-seed42/step-23/positive"),
    ),
    ("base", "blocks.14.output.hidden_states"): (
        (0.00394522, "recipe-seed42/step-18"),
        (0.982955, "recipe-seed42/step-05"),
    ),
    ("base", "vace_blocks.7.output.control_hidden_states"): (
        (0.00308412, "recipe-seed42/step-23"),
        (0.337383, "recipe-seed42/step-23"),
    ),
    ("base", "vace_blocks.7.output.hint"): (
        (0.00466465, "recipe-seed42/step-23"),
        (0.0657411, "recipe-seed42/step-23"),
    ),
    ("adapter", "velocity"): (
        (0.0466731, "long-seed135301/step-00/negative"),
        (1.04527, "recipe-seed42/step-24/negative"),
    ),
    ("adapter", "blocks.14.output.hidden_states"): (
        (0.00400208, "recipe-seed42/step-18"),
        (0.938259, "recipe-seed42/step-09"),
    ),
    ("adapter", "vace_blocks.7.output.control_hidden_states"): (
        (0.00315739, "recipe-seed42/step-23"),
        (0.347067, "recipe-seed42/step-00"),
    ),
    ("adapter", "vace_blocks.7.output.hint"): (
        (0.00474906, "recipe-seed42/step-23"),
        (0.0690744, "recipe-seed42/step-18"),
    ),
}


def check_stored_errors(limits):
    for (kind, name), expected in STORED_ERRORS.items():
        entry = limits[kind][name]
        flash = JOINED["cards"][limits["identity"]["gpu"]][kind][name]["flash"]
        found = [entry["largest"][0], entry["at"][0]], flash
        for (error, place), (value, at) in zip(expected, found, strict=True):
            assert at == place, f"{kind} {name}"
            assert value == pytest.approx(error, rel=1e-5), f"{kind} {name}"
        assert entry["largest"][1] >= flash[0], f"{kind} {name}"
        assert entry["limit"] == [2 * x for x in entry["largest"]], f"{kind} {name}"


def test_the_committed_limits_are_twice_the_errors_of_the_stored_tensors():
    check_stored_errors(native.load_limits(COMMITTED_LIMITS))


@pytest.mark.parametrize("kind, name", STORED_ERRORS)
@pytest.mark.parametrize("measure", [0, 1])
def test_a_limit_and_its_error_edited_together_are_found(tmp_path, kind, name, measure):
    """``load_limits`` accepts such a relative L2, because the limit still is twice the error."""
    limits = json.loads(COMMITTED_LIMITS.read_bytes())
    for field in ("largest", "limit"):
        limits[kind][name][field][measure] *= 1.01
    path = tmp_path / "limits.json"
    path.write_bytes(native._json(limits))
    error = (AssertionError, ValueError)[measure]
    with pytest.raises(error, match=f"{kind} {name}"):
        check_stored_errors(native.load_limits(path))


def test_limits_take_the_largest_process_and_mark_invalid_ones(cases):
    """The largest error of the second process counts, and 0.5 gives no limit."""
    changed = []
    for case in cases:
        metrics = case.metrics()
        errors = metrics["processes"]["host-2"]["errors"]
        if case is cases[2]:
            errors["base"]["step-07/negative"]["velocity"] = [0.25, 3.0]
            errors["base"]["step-05/positive"]["hint.4"] = [0.5, 0.5]
        changed.append(SimpleNamespace(**vars(case), metrics=lambda metrics=metrics: metrics))
    limits = native.build_limits(changed)
    entry = limits["base"]["velocity"]
    assert entry["limit"] == [0.5, 6.0] and entry["at"] == ["long-seed135301/step-07/negative"] * 2
    assert entry["spread"][0] > 0.2
    assert (
        limits["base"]["hint.4"]["limit"] is None and limits["base"]["hint.4"]["largest"][0] == 0.5
    )
    assert limits["adapter"]["velocity"]["largest"][0] < 0.01


def test_limits_cover_the_hints_of_every_step(cases):
    """The files hold the hints of one step and branch, the limits come from all."""
    hints = {f"hint.{i}" for i in range(15)}
    for case, steps in zip(cases, (25, 1, 10), strict=True):
        for kind in ("base", "adapter"):
            found = case.layout.errors[kind]
            for step in range(steps):
                for branch in ("negative", "positive"):
                    assert found[f"step-{step:02d}/{branch}"] == {"velocity"} | hints

    def larger(metrics, _):
        metrics["processes"]["host-2"]["errors"]["base"]["step-03/negative"]["hint.9"] = [0.2, 3.0]

    entry = native.build_limits([with_changes(cases[0], larger), *cases[1:]])["base"]["hint.9"]
    assert entry["limit"] == [0.4, 6.0]
    assert entry["at"] == ["recipe-seed42/step-03/negative"] * 2
    assert entry["inputs"] == 2 * (25 + 1 + 10)


def references(case, step=0, branch="positive", adapter=""):
    return [case.velocity(f"diffusers_{x}{adapter}", step, branch) for x in ("bf16", "fp32")]


def own_run(result, **changes):
    """The record of a later row: other code on the same card, a run of its own."""
    run = copy.deepcopy(dict(result.run))
    return run | {"run_id": "row-06", "process_id": "row-06", "program": "rl-kernel"} | changes


def test_later_row_reads(recorded, limits):
    """A later row uses only the public loader and gets a verdict for each kind of tensor."""
    root, _ = recorded
    for fixture_id, step, adapter in (("vace-recipe", 7, "_adapter"), ("vace-long", 9, "")):
        case = open_case(root, fixture_id)
        factors = case.adapter if adapter else None
        inputs = case.step(step, "negative")
        bf16, fp32 = references(case, step, "negative", adapter)
        result = native.NativeResult(
            "velocity",
            {"velocity": bf16.tensors["velocity"] * 1.001},
            native.velocity_inputs(**inputs, adapter=factors),
            own_run(bf16),
        )
        assert native.compare_velocity(result, bf16, fp32, limits).verdict == "pass"
        wrong = replace(result, tensors={"velocity": bf16.tensors["velocity"] * 1.1})
        assert native.compare_velocity(wrong, bf16, fp32, limits).verdict == "fail"
        zero = replace(result, tensors={"velocity": bf16.tensors["velocity"] * 0})
        assert native.compare_velocity(zero, bf16, fp32, limits).verdict == "fail"

    case = open_case(root)
    bf16, fp32 = (case.gradients(f"diffusers_{x}", 9, "vace_blocks.7") for x in ("bf16", "fp32"))
    tensors = case.block(9, "vace_blocks.7")
    inputs = native.block_inputs("vace_blocks.7", tensors, None)
    result = native.NativeResult("gradients", dict(bf16.tensors), inputs, own_run(bf16))
    found = native.compare_gradients(result, bf16, fp32, limits)
    assert found.verdict == "pass" and len(found.grades) == 2 + 3 + 29
    # One gradient that is over its limit is enough.
    name = "vace_blocks.7.weight_grad.attn2.to_v.bias"
    wrong = replace(result, tensors=dict(bf16.tensors) | {name: -bf16.tensors[name]})
    found = native.compare_gradients(wrong, bf16, fp32, limits)
    assert found.verdict == "fail"
    assert [k for k, v in found.grades.items() if v.verdict != "pass"] == [name]
    # Without a valid limit there is a difference but no pass.
    open_limit = copy.deepcopy(limits)
    open_limit["base"][name] |= {"largest": [0.6, 1.0], "limit": None}
    assert native.compare_gradients(result, bf16, fp32, open_limit).verdict == "no limit"
    assert native.compare_gradients(wrong, bf16, fp32, open_limit).verdict == "no limit"


def test_swapped_hints_exceed_limit(cases, limits):
    for case in cases:
        bf16, fp32 = (case.hints(f"diffusers_{x}_adapter") for x in ("bf16", "fp32"))
        result = replace(bf16, run=own_run(bf16))
        assert native.compare_hints(result, bf16, fp32, limits).verdict == "pass"
        swapped = dict(bf16.tensors)
        swapped["hint.3"], swapped["hint.4"] = swapped["hint.4"], swapped["hint.3"]
        found = native.compare_hints(replace(result, tensors=swapped), bf16, fp32, limits)
        assert found.verdict == "fail"
        assert [k for k, v in found.grades.items() if v.verdict == "fail"] == ["hint.3", "hint.4"]
        with pytest.raises(ValueError, match="other tensors"):
            del swapped["hint.3"]
            native.compare_hints(replace(result, tensors=swapped), bf16, fp32, limits)


def test_pipeline_velocity_is_rejected(cases, limits):
    bf16, fp32 = references(cases[1])
    result = replace(bf16, run=own_run(bf16, source="pipeline"))
    with pytest.raises(ValueError, match="actual: source is 'pipeline'"):
        native.compare_velocity(result, bf16, fp32, limits)


def changed(tensor):
    """One changed value. BF16 has values that a small step does not change."""
    tensor = tensor.clone()
    tensor.view(-1)[-1] = -tensor.view(-1)[-1] - 1
    return tensor


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("condition_latents", changed),
        ("latents", changed),
        ("prompt_embeds", changed),
        ("prompt_embeds", torch.Tensor.float),
        ("timestep", lambda x: x + 1),
        ("hint_scales", lambda x: x * 0.5),
        ("hint_scales", lambda x: x[:-1]),
        ("adapter", None),
    ],
)
def test_different_condition_is_rejected(cases, limits, name, change):
    case = cases[0]
    bf16, fp32 = references(case, 4)
    arguments = case.step(4, "positive") | {"adapter": None}
    same = native.velocity_inputs(**arguments)
    result = replace(bf16, inputs=same, run=own_run(bf16))
    assert native.compare_velocity(result, bf16, fp32, limits).verdict == "pass"
    arguments[name] = case.adapter if name == "adapter" else change(arguments[name])
    other = native.velocity_inputs(**arguments)
    missing = {k: v for k, v in same.items() if k != name}
    for inputs in (other, missing):
        with pytest.raises(ValueError, match=f"actual has other inputs: \\['{name}'\\]"):
            native.compare_velocity(replace(result, inputs=inputs), bf16, fp32, limits)
    results = [replace(x, inputs=missing) for x in (result, bf16, fp32)]
    with pytest.raises(ValueError, match="native has no digest"):
        native.compare_velocity(*results, limits)


def test_another_step_or_branch_is_rejected(cases, limits):
    case = cases[0]
    bf16, fp32 = references(case, 4)
    for step, branch in ((5, "positive"), (4, "negative")):
        other, other_fp32 = references(case, step, branch)
        other = replace(other, run=own_run(other))
        with pytest.raises(ValueError, match="actual has other inputs"):
            native.compare_velocity(other, bf16, fp32, limits)
        with pytest.raises(ValueError, match="fp32 has other inputs"):
            native.compare_velocity(replace(bf16, run=own_run(bf16)), bf16, other_fp32, limits)
    bf16, fp32 = (case.gradients(f"diffusers_{x}", 9, "blocks.14") for x in ("bf16", "fp32"))
    other = case.gradients("diffusers_bf16", 14, "blocks.14")
    with pytest.raises(ValueError, match="actual has other inputs"):
        native.compare_gradients(replace(other, run=own_run(other)), bf16, fp32, limits)


def test_inexact_inputs_are_refused(cases):
    arguments = cases[0].step(4, "positive") | {"adapter": None}
    for name, dtype in (("latents", torch.bfloat16), ("condition_latents", torch.float32)):
        with pytest.raises(ValueError, match=name):
            native.velocity_inputs(**arguments | {name: arguments[name].to(dtype)})
    with pytest.raises(ValueError, match="timestep must be exact"):
        timestep = torch.tensor([arguments["timestep"]]).bfloat16()
        native.velocity_inputs(**arguments | {"timestep": timestep})
    timestep = torch.tensor([arguments["timestep"]])
    assert native.velocity_inputs(**arguments | {"timestep": timestep}) == native.velocity_inputs(
        **arguments
    )


@pytest.mark.parametrize(
    ("which", "path", "value", "message"),
    [
        ("actual", ["condition_sha256"], DELETE, "missing fields"),
        ("actual", ["condition_sha256"], "d" * 64, "condition_sha256"),
        ("actual", ["weights_sha256"], "b" * 64, "weights_sha256"),
        ("actual", ["adapter_sha256"], "f" * 64, "adapter_sha256"),
        ("actual", ["weight_dtype"], "torch.float32", "weight_dtype"),
        ("actual", ["autocast"], "bfloat16", "autocast"),
        ("actual", ["kernels", "forward", "backend"], "auto", "unknown forward kernel"),
        ("actual", ["kernels", "forward", "query_dtype"], "float", "forward query"),
        ("actual", ["identity", "gpu"], "another card", "another gpu"),
        ("actual", ["identity", "sm"], [9, 0], "another sm"),
        ("native", ["kernels", "forward", "backend"], "efficient", "another forward kernel"),
        ("native", ["identity", "driver"], "2", "another driver"),
        ("native", ["weight_dtype"], "torch.float32", "weight_dtype"),
        ("fp32", ["weight_values"], "fp32", "weight_values"),
        ("fp32", ["weight_dtype"], "torch.bfloat16", "weight_dtype"),
        ("fp32", ["source"], "pipeline", "source"),
        ("native", ["program"], "rl-kernel", "native: program"),
        ("native", ["program"], "vllm-omni", "native: program"),
        ("fp32", ["program"], "rl-kernel", "fp32: program"),
        ("fp32", ["program"], "vllm-omni", "fp32: program"),
        ("native", ["flags", TF32[0]], True, "native: matmul_allow_tf32 is not off"),
        ("fp32", ["flags", TF32[0]], True, "fp32: matmul_allow_tf32 is not off"),
        ("fp32", ["flags", TF32[1]], DELETE, "fp32: cudnn_allow_tf32 is not off"),
    ],
)
def test_results_that_may_not_be_compared(cases, limits, which, path, value, message):
    bf16, fp32 = references(cases[0], 4)
    results = {"actual": replace(bf16, run=own_run(bf16)), "native": bf16, "fp32": fp32}
    native.compare_velocity(*results.values(), limits)
    run = copy.deepcopy(dict(results[which].run))
    put(run, path, value)
    results[which] = replace(results[which], run=run)
    with pytest.raises(ValueError, match=message):
        native.compare_velocity(*results.values(), limits)


def test_a_wrong_result_is_not_its_own_reference(cases, limits):
    """The run record of the result, with other ids, does not make it a Diffusers reference."""
    bf16, fp32 = references(cases[0], 4)
    tensors = {name: value * 1.3 for name, value in bf16.tensors.items()}
    wrong = replace(bf16, tensors=tensors, run=own_run(bf16) | {"program": "rl-kernel"})
    assert native.compare_velocity(wrong, bf16, fp32, limits).verdict == "fail"
    copied = replace(wrong, run=dict(wrong.run) | {"run_id": "own-2"})
    with pytest.raises(ValueError, match="native: program is 'rl-kernel'"):
        native.compare_velocity(wrong, copied, fp32, limits)
    wide = replace(fp32, tensors={name: value.float() for name, value in tensors.items()})
    wide = replace(wide, run=dict(fp32.run) | {"program": "rl-kernel"})
    with pytest.raises(ValueError, match="fp32: program is 'rl-kernel'"):
        native.compare_velocity(wrong, bf16, wide, limits)


def test_the_engine_is_a_result_and_no_reference(cases, limits):
    bf16, fp32 = references(cases[0], 4)
    run = make_run("omni", cases[0].layout, bf16.run["condition_sha256"], "f" * 64)
    run["flags"] = dict(bf16.run["flags"])
    omni = replace(bf16, run=run)
    assert native.compare_velocity(omni, bf16, fp32, limits).verdict == "pass"
    actual = replace(bf16, run=own_run(bf16))
    with pytest.raises(ValueError, match="native: program is 'vllm-omni'"):
        native.compare_velocity(actual, omni, fp32, limits)


def test_references_and_limits_must_fit(cases, limits):
    case = cases[0]
    bf16, fp32 = references(case, 4)
    result = replace(bf16, run=own_run(bf16))
    with pytest.raises(ValueError, match="native: weight_dtype"):
        native.compare_velocity(result, fp32, bf16, limits)
    with pytest.raises(ValueError, match="not hints"):
        native.compare_hints(result, bf16, fp32, limits)
    for change, message in (
        (lambda x: x["cases"].pop("recipe-seed42"), "do not cover this condition"),
        (lambda x: x["base"].pop("velocity"), "do not have"),
    ):
        wrong = copy.deepcopy(limits)
        change(wrong)
        with pytest.raises(ValueError, match=message):
            native.compare_velocity(result, bf16, fp32, wrong)
    bf16, fp32 = references(case, 4, adapter="_adapter")
    result = replace(bf16, run=own_run(bf16))
    with pytest.raises(ValueError, match="another adapter"):
        native.compare_velocity(result, bf16, fp32, limits | {"adapter_sha256": "e" * 64})


def test_pins_name_the_manifest_and_the_revision(recorded, tmp_path):
    """A download names its revision; a changed manifest or another revision is refused."""
    revision, folder = "1" * 40, "issue-1353/row03"
    root = tmp_path / "download" / folder
    shutil.copytree(recorded[0], root)
    pins = tmp_path / "pins.json"
    pins.write_bytes(native.make_pins(root, repo_id="a/b", revision=revision, path=folder))
    native.load_native_inputs(root, "vace-noref", pins=pins)

    notes = tmp_path / "download/.cache/huggingface/download" / folder / "noref-seed42"
    notes.mkdir(parents=True)
    (notes / "manifest.json.metadata").write_text(f"{revision}\netag\n0\n")
    native.load_native_inputs(root, "vace-noref", pins=pins).verify()
    with pytest.raises(ValueError, match="was downloaded"):
        native.load_native_inputs(root, "vace-noref", unpublished=True)
    (notes / "manifest.json.metadata").write_text(f"{'2' * 40}\netag\n0\n")
    with pytest.raises(ValueError, match="revision"):
        native.load_native_inputs(root, "vace-noref", pins=pins)

    cache = tmp_path / "datasets--a--b"
    (cache / "blobs").mkdir(parents=True)
    for name, accepted in ((revision, True), ("2" * 40, False)):
        shutil.copytree(recorded[0], cache / "snapshots" / name / folder)
        arguments = (cache / "snapshots" / name / folder, "vace-noref")
        if accepted:
            native.load_native_inputs(*arguments, pins=pins)
        else:
            with pytest.raises(ValueError, match="revision"):
                native.load_native_inputs(*arguments, pins=pins)

    edit(root / "recipe-seed42/manifest.json", lambda x: x["encoding"].update(run_id="other"))
    with pytest.raises(ValueError, match="another manifest"):
        native.load_native_inputs(root, "vace-recipe", pins=pins)
    with pytest.raises(ValueError, match="full commit"):
        native.make_pins(root, repo_id="a/b", revision="main", path=folder)
    with pytest.raises(ValueError, match="relative to the dataset"):
        native.make_pins(root, repo_id="a/b", revision=revision, path=f"/{folder}")


def test_the_committed_pins_do_not_accept_a_local_set(recorded):
    with pytest.raises(ValueError, match="not published|another manifest"):
        native.load_native_inputs(recorded[0], "vace-noref")


def test_unknown_files_and_names_are_refused(cases, tmp_path):
    case, layout = cases[1], cases[1].layout
    tensor = {"x": torch.ones(1)}
    for file, message in (
        ("velocity/other.safetensors", "unknown file"),
        (native.TRAJECTORY, "write_trajectory writes"),
    ):
        with pytest.raises(ValueError, match=message):
            native.write_tensors(tmp_path, file, tensor, "c" * 64, layout)
    with pytest.raises(ValueError, match="has no file"):
        case.velocity("omni", 0, "positive")
    with pytest.raises(ValueError, match="has no tensor"):
        cases[0].block(0, "blocks.15")
    block = cases[0].block(0, "blocks.14")
    for tensors in ({}, block | {"blocks.13.input.temb": torch.ones(1)}):
        with pytest.raises(ValueError, match="are not inputs of blocks.14"):
            native.block_inputs("blocks.14", tensors, None)
    assert set(native.block_inputs("blocks.14", block, None)) == {"block", "adapter", *block}


def test_exact_bf16_refuses_a_lossy_cast():
    exact = {"a": torch.tensor([1.0, 1.0078125])}  # 1 + 2**-7 is the next BF16 value after 1
    assert torch.equal(native.exact_bf16(exact)["a"].float(), exact["a"])
    with pytest.raises(ValueError, match="b has values that BF16 cannot hold"):
        native.exact_bf16(exact | {"b": torch.tensor([1.00390625])})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda runs: runs["record"].update(run_id="record-2"), "record: another run_id"),
        (
            lambda runs: [
                x.update(adapter_sha256="e" * 64)
                for x in runs.values()
                if x["adapter_sha256"] != "none"
            ],
            "another adapter in",
        ),
        (
            lambda runs: [x.update(process_id="host-9") for x in runs.values()],
            "no process in the metrics",
        ),
        (
            lambda runs: runs["diffusers_fp32"].update(run_id="another run"),
            "diffusers_fp32: the metrics have another run record",
        ),
        (
            lambda runs: runs["record"]["identity"].update(gpu="another card"),
            "(gpu|identity) differs",
        ),
    ],
)
def test_the_runs_belong_to_the_stored_files(recorded, tmp_path, change, message):
    case, arguments = copy_case(recorded, tmp_path)
    change(arguments["runs"])
    with pytest.raises(ValueError, match=message):
        native.write_manifest(case, **arguments)
    assert not (case / native.MANIFEST).exists()


def test_changed_block_inputs_get_no_manifest(recorded, tmp_path):
    """The replays recorded what they took, so a file that was changed later does not fit."""
    case, arguments = copy_case(recorded, tmp_path, "vace-recipe")
    path, name = case / "blocks/05-inputs.safetensors", "blocks.14.input.encoder_hidden_states"
    rewrite(path, **{name: load_file(path)[name] * 5})
    with pytest.raises(ValueError, match="step 05 has other inputs than the replays"):
        native.write_manifest(case, **arguments)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("schema", "v0", "another manifest schema"),
        ("fixture_sha256", "e" * 64, "not a case of vace-noref"),
        ("fixture_id", "vace-recipe", "not a case of vace-noref"),
        ("checkpoint_id", "wan2.1-vace-14b", "not a case of vace-noref"),
        ("checkpoint_id", None, "not a case of vace-noref"),
        ("condition_sha256", "e" * 64, "the manifest has another condition"),
    ],
)
def test_the_manifest_of_another_case_is_refused(recorded, tmp_path, name, value, message):
    shutil.copytree(recorded[0] / "noref-seed42", tmp_path / "noref-seed42")
    edit(tmp_path / "noref-seed42/manifest.json", lambda x: x.update({name: value}))
    with pytest.raises(ValueError, match=message):
        open_case(tmp_path, "vace-noref")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda x: x.update(adapter_sha256="e" * 64), "another \\['adapter_sha256'\\]"),
        (
            lambda x: [
                run.update(adapter_sha256="e" * 64)
                for run in [x, *x["runs"].values()]
                if run["adapter_sha256"] != "none"
            ],
            "another adapter in",
        ),
        (lambda x: x["runs"]["record"].update(run_id="other"), "record: another run_id"),
        (lambda x: x["tensors"].pop("velocity/recipe_adapter.safetensors"), "another .'tensors'"),
        (lambda x: x.update(note="x"), "another .'note'"),
    ],
)
def test_verify_makes_the_manifest_again(recorded, tmp_path, change, message):
    """A set without pins has no other protection against an edited manifest."""
    shutil.copytree(recorded[0] / "noref-seed42", tmp_path / "noref-seed42")
    edit(tmp_path / "noref-seed42/manifest.json", change)
    case = open_case(tmp_path, "vace-noref")
    with pytest.raises(ValueError, match=message):
        case.verify()


def test_every_file_is_checked(recorded, tmp_path):
    """Also those without tensors, and a file that does not belong to the case."""
    root = tmp_path / "set"
    shutil.copytree(recorded[0] / "noref-seed42", root / "noref-seed42")
    case = open_case(root, "vace-noref")
    case.verify()
    (case.case / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="missing or unexpected files: \\['notes.txt'\\]"):
        case.verify()
    (case.case / "notes.txt").unlink()
    file = case.case / "hints/diffusers_fp32.safetensors"
    file.rename(root / file.name)
    with pytest.raises(ValueError, match="missing or unexpected files: .*hints/diffusers_fp32"):
        case.verify()
    (root / file.name).rename(file)
    config = case.case / native.ADAPTER_CONFIG
    raw = config.read_bytes()
    config.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="adapter_config.json was changed"):
        case.verify()
    config.write_bytes(raw)
    edit(case.case / native.METRICS, lambda x: x["report"].update(log_prob=1.0))
    with pytest.raises(ValueError, match="metrics.json was changed"):
        case.metrics()


def with_changes(case, change):
    """The case with other metrics and manifest, as if they had been recorded that way."""
    metrics, manifest = case.metrics(), copy.deepcopy(case.manifest)
    change(metrics, manifest)
    return SimpleNamespace(**vars(case) | {"manifest": manifest}, metrics=lambda: metrics)


def in_runs(change, keys=lambda key: True):
    def apply(metrics, manifest):
        for process in metrics["processes"].values():
            for key, run in process["runs"].items():
                if keys(key):
                    change(run)

    return apply


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            in_runs(
                lambda run: run.update(
                    run_id=run["run_id"].replace("noref-seed42", "recipe-seed42")
                )
            ),
            "the same run is in two cases",
        ),
        (
            in_runs(lambda run: run["identity"].update(gpu="another card")),
            "identity differs between the cases",
        ),
        (
            in_runs(lambda run: run.update(weights_sha256="b" * 64)),
            "weights_sha256 differs between the cases",
        ),
        (lambda metrics, manifest: manifest.update(adapter_sha256="e" * 64), "different adapters"),
        (
            in_runs(
                lambda run: run["kernels"]["forward"].update(backend="math"),
                lambda key: "fp32" in key,
            ),
            "fp32/forward kernel differs",
        ),
    ],
)
def test_the_cases_of_the_limits_belong_together(cases, change, message):
    native.build_limits([cases[0], with_changes(cases[1], lambda *_: None), cases[2]])
    with pytest.raises(ValueError, match=message):
        native.build_limits([cases[0], with_changes(cases[1], change), cases[2]])


def test_limits_of_another_schema_are_refused(limits, tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps(limits | {"schema": "v0"}))
    with pytest.raises(ValueError, match="another limits schema"):
        native.load_limits(tmp_path / "limits.json")


def test_the_precision_of_the_tensors_is_checked(cases, limits):
    """The references need their own dtype. A result may be widened to FP32, but not be FP64."""
    bf16, fp32 = references(cases[0], 4)
    result = replace(bf16, run=own_run(bf16))

    def cast(value, dtype):
        return replace(value, tensors={k: v.to(dtype) for k, v in value.tensors.items()})

    widened = cast(result, torch.float32)
    assert native.compare_velocity(widened, bf16, fp32, limits).verdict == "pass"
    for wrong in (
        (cast(result, torch.float64), bf16, fp32),
        (result, cast(bf16, torch.float32), fp32),
        (result, bf16, cast(fp32, torch.bfloat16)),
    ):
        with pytest.raises(ValueError, match="velocity is torch"):
            native.compare_velocity(*wrong, limits)


def test_the_run_records_name_the_condition_of_the_inputs(cases, limits):
    """All records of a second condition that the limits cover, with the inputs of the first."""
    bf16, fp32 = references(cases[0], 4)
    other = cases[2].manifest["condition_sha256"]
    results = [
        replace(x, run=dict(x.run) | {"run_id": str(n), "condition_sha256": other})
        for n, x in enumerate((bf16, bf16, fp32))
    ]
    with pytest.raises(ValueError, match="name another condition than the inputs"):
        native.compare_velocity(*results, limits)


def test_a_result_with_nan_fails(cases, limits):
    bf16, fp32 = references(cases[0], 4)
    tensor = bf16.tensors["velocity"].clone()
    tensor[0, 0, 0, 0, 0] = torch.nan
    result = replace(bf16, tensors={"velocity": tensor}, run=own_run(bf16))
    assert native.compare_velocity(result, bf16, fp32, limits).verdict == "fail"


@pytest.fixture(scope="module")
def tiny(cases):
    """Results of a random Diffusers model on two recorded steps, and the limits they give."""
    diffusers = pytest.importorskip("diffusers")
    case = cases[0]
    torch.manual_seed(0)
    model = diffusers.WanVACETransformer3DModel(
        num_attention_heads=1,
        attention_head_dim=WIDTH,
        ffn_dim=8,
        text_dim=case.trajectory.prompt_embeds.shape[-1],
        num_layers=30,
        vace_layers=list(case.trajectory.control_blocks),
        vace_in_channels=96,
    )
    for block in model.vace_blocks:  # these start at zero, so no hint would reach the main chain
        torch.nn.init.normal_(block.proj_out.weight, std=0.5)
    fp32 = {k: v.bfloat16().float() for k, v in model.state_dict().items()}
    models = {"bf16": copy.deepcopy(model).bfloat16(), "fp32": model}
    model.load_state_dict(fp32)

    def call(name, step, branch="positive", scales=1.0, order=range(15), **changes):
        inputs = case.step(step, branch) | changes
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[name]
        model, hints = models[name], []

        def hook(module, args, output):
            hints.append(output[0])
            return output

        hooks = [x.register_forward_hook(hook) for x in model.vace_blocks]
        model.zero_grad()
        scale = torch.as_tensor(scales, dtype=dtype).expand(15)
        velocity = model(
            hidden_states=inputs["latents"].bfloat16().to(dtype),
            timestep=torch.tensor([inputs["timestep"]]),
            encoder_hidden_states=inputs["prompt_embeds"].to(dtype),
            control_hidden_states=inputs["condition_latents"].to(dtype),
            control_hidden_states_scale=scale,
            return_dict=False,
        )[0]
        velocity.backward(normal(1, *velocity.shape, dtype=torch.bfloat16).to(dtype))
        for x in hooks:
            x.remove()
        gradients = {k: v.grad.clone() for k, v in model.blocks[14].named_parameters()}
        found = {f"hint.{i}": hints[k].detach() for i, k in enumerate(order)}
        return {"velocity": {"velocity": velocity.detach()}, "hints": found, "grad": gradients}

    places = [(step, branch) for step in (3, 4) for branch in ("negative", "positive")]
    results = {(x, *place): call(x, *place) for x in models for place in places}
    errors = [
        pair_errors(
            {k: v for kind in results[("bf16", *place)].values() for k, v in kind.items()},
            {k: v for kind in results[("fp32", *place)].values() for k, v in kind.items()},
        )
        for place in places
    ]
    return SimpleNamespace(case=case, call=call, results=results, errors=errors)


def test_wrong_operators_exceed_the_limits(tiny, limits):
    """Mistakes of a later row in a real model, against the limits of the same model."""
    case, step = tiny.case, 3
    valid, invalid = limits_from_errors(tiny.errors)
    entries = {k: {"limit": valid.get(k)} for k in tiny.errors[0]}
    limits = limits | {"base": limits["base"] | entries}

    def compare(kind, result):
        loaded = [
            (
                case.velocity(f"diffusers_{x}", step, "positive")
                if kind == "velocity"
                else case.hints(f"diffusers_{x}")
            )
            for x in ("bf16", "fp32")
        ]
        bf16, fp32 = (
            replace(x, tensors=tiny.results[name, step, "positive"][kind])
            for x, name in zip(loaded, ("bf16", "fp32"), strict=True)
        )
        actual = replace(bf16, tensors=result[kind], run=own_run(bf16))
        function = {"velocity": native.compare_velocity, "hints": native.compare_hints}[kind]
        return function(actual, bf16, fp32, limits)

    right = tiny.call("bf16", step)
    assert compare("velocity", right).verdict == compare("hints", right).verdict == "pass"
    recorded = case.step(step, "positive")
    other = case.step(4, "positive")
    order = [*range(16, 32), *range(16), *range(32, 96)]
    wrong = {
        "half the hint scale": {"scales": 0.5},
        "no hints": {"scales": 0.0},
        "one hint less": {"scales": [1.0] * 14 + [0.0]},
        "timestep of the next step": {"timestep": other["timestep"]},
        "latents of the next step": {"latents": other["latents"]},
        "negative text": {"prompt_embeds": case.step(step, "negative")["prompt_embeds"]},
        "condition halves swapped": {"condition_latents": recorded["condition_latents"][:, order]},
    }
    found = {}
    for name, changes in wrong.items():
        found[name] = compare("velocity", tiny.call("bf16", step, **changes)).grades["velocity"]
    assert {k for k, v in found.items() if v.verdict != "fail"} == set()

    swapped = compare("hints", tiny.call("bf16", step, order=[0, 1, 2, 4, 3, *range(5, 15)]))
    assert {k for k, v in swapped.grades.items() if v.verdict == "fail"} == {"hint.3", "hint.4"}

    native_result, fp32 = (tiny.results[x, step, "positive"]["grad"] for x in ("bf16", "fp32"))
    grades = {
        name: {
            k: grade(v, native_result[k], fp32[k], valid.get(k)).verdict for k, v in value.items()
        }
        for name, value in (
            ("same", right["grad"]),
            ("next step", tiny.results["bf16", 4, "positive"]["grad"]),
        )
    }
    assert "fail" not in grades["same"].values() and "pass" in grades["same"].values()
    assert "pass" not in grades["next step"].values() and "fail" in grades["next step"].values()
