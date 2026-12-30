# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import base64
import copy
import functools
import hashlib
import importlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_engine.models.wan.fixtures import fixture_fingerprint, reference_images, require_fixture
from tools.validation.models import vace_native_common as common
from tools.validation.models import vace_native_pipelines as native

CPU, CUDA = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
FLASH = "aten::_scaled_dot_product_flash_attention"
BF16 = "c10::BFloat16"


def event(name, dtype=None, device=CPU):
    return SimpleNamespace(name=name, input_dtypes=[dtype], device_type=device)


def trace(calls=8, name=FLASH, dtype=BF16, regions=0):
    """Autocast leaves an FP32 call of the public function around each kernel call."""
    public = event("aten::scaled_dot_product_attention", "float")
    kernel = event("void pytorch_flash::flash_fwd_kernel<...>", device=CUDA)
    region = event("Torch-Compiled Region: 0/0")
    return [public, event(name, dtype), kernel] * calls + [region] * regions


def condition(seed=0, height=4, width=4):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, 96, 11, height, width, generator=generator).bfloat16()


# The two conditions of a synthetic job. Tests change a clone.
job_condition = functools.lru_cache(functools.partial(condition, height=30, width=52))


def raw_sha256(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def set_condition(runs, conditions, arm, r, value):
    """Another condition with its true digest, as a run would store it."""
    conditions[arm, r] = value
    next(x for x in runs if (x["arm"], x["round"]) == (arm, r))["condition_sha256"] = raw_sha256(
        value
    )


# Names in the checkpoint, and those that ``_keep_in_fp32_modules`` of Diffusers 0.43.0 selects.
# The engine fuses q, k and v of the self-attention: 4 parameters fewer in each of 45 blocks.
DTYPES = {
    "recipe": {"torch.float32": 1264},
    "diffusers": {"torch.bfloat16": 1124, "torch.float32": 140},
    "omni": {"torch.bfloat16": 1084},
    "omni-compiled": {"torch.bfloat16": 1084},
}
PROGRAMS = {
    "recipe": {"identity-grpo": "revision", "diffusers==0.35.0": "version"},
    "diffusers": {"diffusers==0.43.0": "version"},
    "omni": {"vllm_omni": "version", "diffusers==0.43.0": "version"},
    "omni-compiled": {"vllm_omni": "revision", "diffusers==0.43.0": "version"},
}


def sources_of(arm):
    pins = common.SOURCES
    return {
        name: {kind: pins[name][kind], "clean": True, "files": pins[name]["files"]}
        for name, kind in PROGRAMS[arm].items()
    }


@functools.lru_cache
def job_digest(value):
    return raw_sha256(value)


def make_job():
    fixture = require_fixture("vace-recipe", "wan2.1-vace-1.3b")
    runs, conditions = [], {}
    for r in range(3):
        for i in range(4):
            arm = native.ARMS[(i + r) % 4]
            value = job_condition(0 if arm == "recipe" else 1)
            conditions[arm, r] = value
            compiled = 90 if arm == "omni-compiled" else 0
            runs.append(
                {
                    "schema_version": "vace-native-pipelines-v1",
                    "run_id": f"{arm}-{r}",
                    "job": "job",
                    "arm": arm,
                    "round": r,
                    "started_at": f"2026-12-27T14:{4 * r + i:02d}:00+00:00",
                    "command": f"run --arm {arm}",
                    "inputs": {
                        "fixture": "vace-recipe",
                        "fixture_sha256": fixture_fingerprint(fixture),
                        "reference_image_sha256": list(fixture["reference_images"]),
                        "initial_latents_sha256": "a" * 64,
                        "checkpoint": "wan2.1-vace-1.3b",
                        "checkpoint_revision": "b" * 40,
                        "runner_sha256": native.runner_sha256(),
                    },
                    "sources": sources_of(arm),
                    "environment": {
                        "gpu": "card",
                        "gpu_count": 1,
                        "sm": [12, 0],
                        "driver": "1",
                        "cuda": "13.0",
                        "versions": {
                            "torch": "2.14.0",
                            "diffusers": arm,
                            "transformers": "1",
                            "accelerate": "1",
                        },
                        "revisions": {},
                    },
                    "settings": {
                        "unset_variables": list(common.UNSET_VARIABLES),
                        "matmul_allow_tf32": arm == "recipe",
                        "cudnn_allow_tf32": True,
                        "transformer_dtypes": dict(DTYPES[arm]),
                        "vae_dtype": "torch.float32",
                        "text_encoder_dtype": "torch.bfloat16",
                        "modules_on_card_bytes": {"transformer": 3, "text_encoder": 2, "vae": 1},
                        "condition_dtype": "torch.bfloat16",
                        "hint_scale_dtype": "float",
                        "hint_scale": 1.0,
                        "timestep_dtype": "torch.int64",
                        "timesteps": list(range(25, 0, -1)),
                    },
                    "attention": common.check_attention(
                        trace(180, regions=compiled), 180, regions=compiled
                    ),
                    # With the warm-up: the median of all 25 is 13, of the last 20 it is 15.5.
                    "pair_ms": [float(t + (r if arm == "omni" else 0)) for t in range(1, 26)],
                    "load_average": [1.0, 2.0 + r],
                    "memory": dict.fromkeys(native.MEMORY_FIELDS, 1024 + r),
                    "condition_sha256": job_digest(value),
                }
            )
    return runs, conditions


def run_git(root, *command):
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    return subprocess.check_output(["git", "-C", str(root), *identity, *command], text=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_modified_checkout_is_refused(tmp_path, monkeypatch):
    git = functools.partial(run_git, tmp_path)
    source = tmp_path / "pipeline.py"
    source.write_text("a = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "pin")
    pin = {"revision": git("rev-parse", "HEAD").strip(), "files": {"pipeline.py": digest(source)}}
    monkeypatch.setitem(common.SOURCES, "program", pin)
    assert common.check_source("program", tmp_path)["revision"] == pin["revision"]

    source.write_text("a = 2\n")
    with pytest.raises(ValueError, match="changed files"):
        common.check_source("program", tmp_path)
    git("commit", "-qam", "change")
    with pytest.raises(ValueError, match=f"revision [0-9a-f]{{40}}, pinned {pin['revision']}"):
        common.check_source("program", tmp_path)
    pin["revision"] = git("rev-parse", "HEAD").strip()
    with pytest.raises(ValueError, match="pipeline.py differs"):
        common.check_source("program", tmp_path)
    pin["files"]["pipeline.py"] = digest(source)
    common.check_source("program", tmp_path)
    (tmp_path / "shadow.py").touch()
    with pytest.raises(ValueError, match="changed files"):
        common.check_source("program", tmp_path)


def test_import_leaves_the_checkout_clean(tmp_path, monkeypatch):
    """Two runs use one checkout: the first import must not make the second check fail."""
    git = functools.partial(run_git, tmp_path)
    package = tmp_path / "vacecheckout"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "sampler.py").write_text("a = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "pin")
    pin = {"revision": git("rev-parse", "HEAD").strip(), "files": {}}
    monkeypatch.setitem(common.SOURCES, "program", pin)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.setattr(sys, "pycache_prefix", None)

    common.check_source("program", tmp_path)
    (sampler,) = common.import_checked(tmp_path, ["vacecheckout.sampler"])
    assert sampler.a == 1 and sys.dont_write_bytecode is False
    common.check_source("program", tmp_path)
    with pytest.raises(ModuleNotFoundError):
        common.import_checked(tmp_path, ["vacecheckout.missing"])
    assert sys.dont_write_bytecode is False
    with pytest.raises(ValueError, match="not in the checked source"):
        common.import_checked(tmp_path, ["json"])

    # A plain import does write there, and that stays refused.
    for name in ("vacecheckout.sampler", "vacecheckout"):
        del sys.modules[name]
    importlib.import_module("vacecheckout.sampler")
    with pytest.raises(ValueError, match="changed files.*__pycache__"):
        common.check_source("program", tmp_path)


def test_modified_package_is_refused(tmp_path, monkeypatch):
    package, info = tmp_path / "vacepkg", tmp_path / "vacepkg-1.0.dist-info"
    package.mkdir()
    info.mkdir()
    pinned, other = package / "__init__.py", package / "other.py"
    pinned.write_text("a = 1\n")
    other.write_text("b = 1\n")
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: vacepkg\nVersion: 1.0\n")
    lines = []
    for path in (pinned, other):
        value = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode()
        lines.append(f"vacepkg/{path.name},sha256={value.rstrip('=')},6\n")
    (info / "RECORD").write_text("".join(lines))
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    pin = {"version": "1.0", "files": {"vacepkg/__init__.py": digest(pinned)}}
    monkeypatch.setitem(common.SOURCES, "vacepkg==1.0", pin)
    assert common.check_source("vacepkg==1.0")["version"] == "1.0"

    other.write_text("b = 2\n")
    with pytest.raises(ValueError, match="other.py"):
        common.check_source("vacepkg==1.0")
    other.write_text("b = 1\n")
    pin["version"] = "1.1"
    with pytest.raises(ValueError, match="version 1.0, pinned 1.1"):
        common.check_source("vacepkg==1.0")
    pin.update(version="1.0", files={"vacepkg/__init__.py": "0" * 64})
    with pytest.raises(ValueError, match="differs from the pinned file"):
        common.check_source("vacepkg==1.0")


@pytest.mark.parametrize("name", common.UNSET_VARIABLES)
def test_variables_that_change_kernels_are_refused(monkeypatch, name):
    for variable in common.UNSET_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    assert set(common.check_environment()) == set(common.UNSET_VARIABLES)
    monkeypatch.setenv(name, "")
    with pytest.raises(ValueError, match=name):
        common.check_environment()


def test_attention_check_reads_the_kernel_and_its_dtype():
    found = common.check_attention(trace(), 8)
    assert found == {"backend": "flash", "query_dtype": BF16, "calls": 8, "compiled_regions": 0}
    assert common.check_attention(trace(regions=4), 8, regions=4)["compiled_regions"] == 4
    # Inductor names a kernel after the operators around it, here the user of the attention output.
    fused = "triton_red_fused__scaled_dot_product_flash_attention__to_copy_mean_4"
    events = trace(regions=4) + [event(fused, device=CUDA)]
    assert common.check_attention(events, 8, regions=4)["calls"] == 8
    efficient = "aten::_scaled_dot_product_efficient_attention"
    fp32 = trace(name=efficient, dtype="float")
    assert common.check_attention(fp32, 8, backend="efficient", dtype="float")["calls"] == 8


@pytest.mark.parametrize(
    "events",
    [
        [event("aten::matmul", BF16)] * 8,
        trace(name="aten::_scaled_dot_product_cudnn_attention"),
        # The recipe's FP32 weights without autocast.
        trace(name="aten::_scaled_dot_product_efficient_attention", dtype="float"),
        trace(dtype="float"),
        trace(dtype=None),
        trace(7),
        trace(9),
        trace(7) + [event("aten::_scaled_dot_product_attention_math", BF16)],
        trace(8) + [event("aten::_scaled_dot_product_attention_math", BF16)],
        trace() + [event("void flash::flash_fwd_kernel<...>", device=CUDA)],
        trace() + [event("flash_attn_triton_kernel", device=CUDA)],
        trace(regions=4),
    ],
)
def test_unexpected_attention_is_refused(events):
    with pytest.raises(RuntimeError):
        common.check_attention(events, 8)


EFFICIENT = "aten::_scaled_dot_product_efficient_attention"
CUDNN = "aten::_scaled_dot_product_cudnn_attention"
CUDNN_KERNELS = (
    "cudnn_generated_fort_native_sdpa_sm120_flash_fprop_f16_knob_1_"
    "64x64x128_4x1x1_cga1x1x1_kernel0_0",
    "cudnn_generated_fort_native_sdpa_sm80_flash_bprop_wmma_f16_knob_2_"
    "64x64x128_1x4x1_cga1x1x1_kernel0_0",
)


def cudnn_trace(*kernels):
    return [event(CUDNN, BF16)] * 8 + [event(name, device=CUDA) for name in kernels]


def test_the_own_kernels_of_cudnn_are_not_foreign():
    found = common.check_attention(cudnn_trace(*CUDNN_KERNELS), 8, backend="cudnn")
    assert (found["backend"], found["calls"]) == ("cudnn", 8)


@pytest.mark.parametrize(
    "name",
    [
        "void pytorch_flash::flash_fwd_kernel<...>",
        "void flash::flash_fwd_kernel<...>",
        "fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<...>)",
        "my_cudnn_generated_fort_native_sdpa_flash",
    ],
)
def test_another_attention_kernel_is_refused_under_cudnn(name):
    with pytest.raises(RuntimeError, match="attention outside"):
        common.check_attention(cudnn_trace(*CUDNN_KERNELS, name), 8, backend="cudnn")


def test_a_flash_call_is_refused_under_cudnn():
    for events in (trace(), cudnn_trace(*CUDNN_KERNELS) + [event(FLASH, BF16)]):
        with pytest.raises(RuntimeError, match="expected 8 cudnn calls"):
            common.check_attention(events, 8, backend="cudnn")


@pytest.mark.parametrize("backend, name", [("flash", FLASH), ("efficient", EFFICIENT)])
def test_the_kernels_of_cudnn_are_refused_under_another_backend(backend, name):
    for kernel in CUDNN_KERNELS:
        with pytest.raises(RuntimeError, match="attention outside"):
            events = trace(name=name) + [event(kernel, device=CUDA)]
            common.check_attention(events, 8, backend=backend)


def test_an_eager_trace_is_not_a_compiled_run():
    for regions in (0, 3):
        with pytest.raises(RuntimeError, match="compiled regions"):
            common.check_attention(trace(regions=regions), 8, regions=4)


def test_report_joins_a_complete_job(tmp_path):
    runs, conditions = make_job()
    native.write_report(native.build_report(runs, conditions), tmp_path / "report.json")
    report = json.loads((tmp_path / "report.json").read_text())
    timing = report["timing"]
    assert timing["order"][1] == ["diffusers", "omni", "omni-compiled", "recipe"]
    assert timing["median_ms"] == {
        "recipe": 15.5,
        "diffusers": 15.5,
        "omni": 16.5,
        "omni-compiled": 15.5,
    }
    assert timing["round_median_ms"]["omni"] == [15.5, 16.5, 17.5]
    assert timing["ratio_to_diffusers_by_round"]["omni"] == [1.0, 16.5 / 15.5, 17.5 / 15.5]
    assert timing["load_average"]["omni"] == [[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]
    assert report["torch"] == "2.14.0" and report["profile_id"] == "cuda-sm120-torch2.14.0"
    assert set(report["arms"]["omni"]["memory"].values()) == {1026}
    assert report["condition_repeat"]["omni"]["max_abs"] == 0
    assert report["condition_difference"]["omni_vs_recipe"]["kept"]["max_abs"] > 0


def refused(match, change):
    runs, conditions = make_job()
    change(runs)
    with pytest.raises(ValueError, match=match):
        native.build_report(runs, conditions)


def test_the_pipelines_get_the_fixture_images():
    image = pytest.importorskip("PIL.Image")
    fixture = require_fixture("vace-recipe", "wan2.1-vace-1.3b")
    images = [image.fromarray(array) for array in reference_images(fixture)]
    assert [native.image_sha256(i) for i in images] == fixture["reference_images"]
    with pytest.raises(ValueError, match="RGB"):
        native.image_sha256(images[0].convert("L"))
    with pytest.raises(ValueError, match="RGB"):
        native.image_sha256(np.zeros((2, 2, 3), dtype=np.float32))


def test_arms_must_share_images():
    other = require_fixture("vace-long", "wan2.1-vace-1.3b")["reference_images"]

    def set_images(value, runs):
        for run in runs:
            run["inputs"]["reference_image_sha256"] = value(run)

    images = make_job()[0][0]["inputs"]["reference_image_sha256"]
    refused("image", lambda runs: set_images(lambda r: images[::-1], runs))
    refused("image", lambda runs: set_images(lambda r: list(other), runs))
    refused(
        "image",
        lambda runs: set_images(lambda r: images[::-1] if r["arm"] == "omni" else images, runs),
    )


@pytest.mark.parametrize(
    "path, value, match",
    [
        (("inputs", "initial_latents_sha256"), "c" * 64, "inputs"),
        (("inputs", "checkpoint_revision"), "c" * 40, "inputs"),
        (("inputs", "fixture_sha256"), "c" * 64, "fixture_sha256"),
        (("inputs", "runner_sha256"), "c" * 64, "runner_sha256"),
        (("inputs", "initial_latents_sha256"), "", "initial_latents_sha256: empty"),
        (("environment", "gpu"), "another card", "machine"),
        (("environment", "versions", "torch"), "2.13.0", "torch"),
        (("environment", "versions", "diffusers"), "0.1", "environment changed"),
        (("settings", "matmul_allow_tf32"), False, "settings changed"),
        (("environment", "gpu_count"), 2, "machine"),
        (("job",), "another job", "job"),
        (("command",), "", "command"),
        (("run_id",), "omni-1", "counted twice"),
        (("condition_sha256",), "c" * 64, "condition digest"),
        (("pair_ms",), [1.0] * 24, "step times"),
        (("pair_ms",), [1.0] * 24 + [float("nan")], "step times"),
        (("pair_ms",), [1.0] * 24 + [0.0], "step times"),
        (("load_average",), [1.0], "load average"),
        (("memory", "denoise_peak_reserved_bytes"), 0, "memory"),
        (("arm",), "another", "unknown arm"),
    ],
)
def test_one_changed_run_is_refused(path, value, match):
    def change(runs):
        target = next(r for r in runs if (r["arm"], r["round"]) == ("recipe", 2))
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    refused(match, change)


def test_an_engine_checkout_must_be_the_same_in_all_rounds():
    installed = sources_of("omni")
    refused("sources changed", lambda runs: runs[3].update(sources=copy.deepcopy(installed)))


@pytest.mark.parametrize(
    "arm, path, value, match",
    [
        ("omni", ("sources",), {"x": {"clean": False}}, "sources"),
        ("omni", ("sources",), {}, "sources"),
        ("omni", ("sources", "vllm_omni", "clean"), False, "sources"),
        ("omni", ("sources", "vllm_omni", "version"), "0.0.0", "sources"),
        ("omni", ("sources", "vllm_omni", "velocity"), 0.0, "sources"),
        ("recipe", ("sources", "identity-grpo", "files"), {}, "sources"),
        ("diffusers", ("sources",), sources_of("recipe"), "sources"),
        ("omni", ("attention", "backend"), "cudnn", "unexpected attention"),
        ("omni", ("attention", "query_dtype"), "float", "unexpected attention"),
        ("omni", ("attention", "calls"), 1, "unexpected attention"),
        ("omni", ("attention", "calls"), 90, "unexpected attention"),
        ("omni", ("attention", "compiled_regions"), 90, "0 compiled regions, got 90"),
        ("omni-compiled", ("attention", "compiled_regions"), 0, "90 compiled regions, got 0"),
        ("omni-compiled", ("attention", "compiled_regions"), 45, "90 compiled regions, got 45"),
        ("recipe", ("settings", "transformer_dtypes"), DTYPES["omni"], "weights"),
        ("diffusers", ("settings", "transformer_dtypes"), {"torch.bfloat16": 1264}, "weights"),
        (
            "omni",
            ("settings", "transformer_dtypes"),
            {"torch.bfloat16": 1083, "torch.float32": 1},
            "weights",
        ),
        ("omni", ("environment", "versions", "torch"), "2.13.0", "torch 2.13.0"),
    ],
)
def test_a_wrong_program_is_refused_in_all_rounds(arm, path, value, match):
    """The same wrong value in each round of an arm: nothing changes between rounds."""

    def change(target):
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = copy.deepcopy(value)

    def all_rounds(runs):
        for run in runs:
            if run["arm"] == arm:
                run["sources"] = copy.deepcopy(run["sources"])
                change(run)

    refused(f"{arm} round 0.*{match}", all_rounds)

    if path[0] != "environment":
        report = native.build_report(*make_job())
        report["arms"][arm] = copy.deepcopy(report["arms"][arm])
        change(report["arms"][arm])
        with pytest.raises(ValueError, match=match):
            native.check_report(report)


def test_runs_that_overlap_are_refused():
    def start(seconds, runs):
        for i, run in enumerate(runs):
            run["started_at"] = f"2026-12-27T14:00:{i * seconds:09.6f}+00:00"

    # The steps of a run take 0.325 s, those of the last omni run 0.375 s.
    runs, conditions = make_job()
    start(0.4, runs)
    native.build_report(runs, conditions)
    refused("overlap", lambda runs: start(0.3, runs))
    refused("overlap", lambda runs: start(0.001, runs))


@pytest.mark.parametrize("r", range(3))
@pytest.mark.parametrize("arm", ["recipe", "omni"])
def test_every_condition_is_checked(arm, r):
    good = job_condition(1)
    broken = []
    for value in (float("nan"), float("inf")):
        broken.append(good.clone())
        broken[-1][0, 95, 10, 29, 51] = value
    for value, match in (
        *((value, "not finite") for value in broken),
        (good[:, :, :1], "shape"),
        (good[:, :95], "shape"),
        (good[0], "shape"),
    ):
        runs, conditions = make_job()
        set_condition(runs, conditions, arm, r, value)
        with pytest.raises(ValueError, match=f"{arm} round {r}: .*{match}"):
            native.build_report(runs, conditions)


def test_the_condition_of_round_0_is_compared():
    runs, conditions = make_job()
    expected = native.condition_difference(job_condition(0), job_condition(1), 2)
    for r in (1, 2):
        set_condition(runs, conditions, "omni", r, job_condition(0).clone())
        set_condition(runs, conditions, "recipe", r, job_condition(1).clone())
    found = native.build_report(runs, conditions)["condition_difference"]
    assert found["omni_vs_recipe"] == found["diffusers_vs_recipe"] == expected
    assert expected["mask"]["max_abs"] > 0


def test_timing_needs_all_rounds():
    refused("in this order", lambda runs: runs.pop())
    refused("in this order", lambda runs: runs.append(copy.deepcopy(runs[0])))

    def same_order(runs):
        for run in runs:
            slot = 4 * run["round"] + native.ARMS.index(run["arm"])
            run["started_at"] = f"2026-12-27T14:{slot:02d}:00+00:00"

    refused("in this order", same_order)


@pytest.mark.parametrize("field", sorted(native.MEMORY_FIELDS))
def test_memory_phases_are_separate(field):
    refused(field, lambda runs: runs[3]["memory"].pop(field))


@pytest.mark.parametrize("field", ["command", "attention", "sources", "condition_sha256"])
def test_run_schema(field):
    refused(field, lambda runs: runs[0].pop(field))


@pytest.mark.parametrize("field", sorted(native.INPUT_FIELDS))
def test_every_input_is_named(field):
    refused(field, lambda runs: runs[0]["inputs"].pop(field))


def levels(value, place=()):
    """The place of every mapping in a report."""
    if isinstance(value, dict):
        yield place
        for key, item in value.items():
            yield from levels(item, (*place, key))


def at(value, place):
    for key in place:
        value = value[key]
    return value


def test_report_has_no_velocity(tmp_path):
    refused("velocity", lambda runs: runs[0].update(velocity=[0.0]))
    for place in ("settings", "attention", "environment", "memory"):
        refused("velocity", lambda runs: runs[0][place].update(velocity={"max_abs": 0.0}))
    clean = native.build_report(*make_job())
    places = list(levels(clean))
    assert ("condition_difference", "omni_vs_recipe", "kept") in places and len(places) > 60
    for place in places:
        for name in ("velocity", "hint", "log_prob"):
            report = copy.deepcopy(clean)
            at(report, place)[name] = {"max_abs": 0.0}
            with pytest.raises(ValueError, match=f"{name}|sources|weights"):
                native.write_report(report, tmp_path / "report.json")
    # A result can also hide in a list or in place of a number.
    for place in (("timing", "pair_ms", "omni"), ("arms", "omni", "run_ids")):
        report = copy.deepcopy(clean)
        at(report, place)[0] = {"velocity": 0.0}
        with pytest.raises(ValueError, match="velocity"):
            native.write_report(report, tmp_path / "report.json")
    assert not (tmp_path / "report.json").exists()


def test_no_level_of_the_report_may_be_incomplete():
    clean = native.build_report(*make_job())
    native.check_report(clean)
    for place in levels(clean):
        for name in at(clean, place):
            report = copy.deepcopy(clean)
            del at(report, place)[name]
            with pytest.raises(ValueError):
                native.check_report(report)
            for empty in (None, "", [], {}):
                report = copy.deepcopy(clean)
                at(report, place)[name] = empty
                with pytest.raises(ValueError):
                    native.check_report(report)


@pytest.mark.parametrize("field", sorted(native.REPORT_FIELDS))
def test_report_schema(field):
    report = native.build_report(*make_job())
    del report[field]
    with pytest.raises(ValueError, match=field):
        native.check_report(report)


def test_report_needs_its_commands_and_verdict():
    report = native.build_report(*make_job())
    report["arms"]["omni"]["commands"][1] = ""
    with pytest.raises(ValueError, match="command"):
        native.check_report(report)
    report = native.build_report(*make_job())
    report["verdict"]["valid"] = False
    with pytest.raises(ValueError, match="verdict"):
        native.check_report(report)


def test_repeat_shows_a_condition_that_changed():
    runs, conditions = make_job()
    changed = conditions["omni", 2].clone()
    changed[0, 0, 0, 0, 0] = 4.0
    expected = abs(4.0 - conditions["omni", 0][0, 0, 0, 0, 0].item())
    set_condition(runs, conditions, "omni", 2, changed)
    repeat = native.build_report(runs, conditions)["condition_repeat"]
    assert repeat["omni"]["max_abs"] == expected and len(set(repeat["omni"]["sha256"])) == 2
    assert repeat["recipe"]["max_abs"] == 0


def test_condition_difference_parts():
    reference = condition().float()
    kept, changed, mask = reference[:, :16], reference[:, 16:32], reference[:, 32:]
    same = native.condition_difference(reference, reference.clone(), 2)
    assert all(part["max_abs"] == part["unequal_values"] == 0 for part in same.values())

    swapped = native.condition_difference(reference, torch.cat([changed, kept, mask], 1), 2)
    assert swapped["kept"]["relative_l2"] > 1 and swapped["changed"]["relative_l2"] > 1
    assert swapped["mask"]["max_abs"] == 0

    actual = reference.clone()
    actual[0, 3, 1, 2, 2] += 8.0
    found = native.condition_difference(reference, actual, 2)
    norm = kept.double().norm().item()
    # Independent of the tool: one BF16 value changed.
    step = (actual[0, 3, 1, 2, 2].bfloat16().double() - reference[0, 3, 1, 2, 2].double()).item()
    assert found["kept"] == {
        "max_abs": step,
        "relative_l2": pytest.approx(step / norm),
        "unequal_values": 1,
        "values": kept.numel(),
    }
    assert found["kept_reference_frame_1"]["max_abs"] == step
    for name in ("changed", "mask", "kept_reference_frame_0"):
        assert found[name]["max_abs"] == 0

    # Both sides get one cast to BF16, so an FP32 value that rounds to the reference is equal.
    rounded = native.condition_difference(reference, reference * (1 + 2**-12), 2)
    assert rounded["kept"]["max_abs"] == 0


@pytest.mark.parametrize(
    "channel, part", [(15, "kept"), (16, "changed"), (31, "changed"), (32, "mask"), (95, "mask")]
)
def test_each_channel_belongs_to_one_part(channel, part):
    actual = condition().clone()
    actual[0, channel, 5] += 8.0
    found = native.condition_difference(condition(), actual, 2)
    assert [name for name, value in found.items() if value["unequal_values"]] == [part]


def test_condition_difference_refuses_what_it_cannot_compare():
    reference = condition()
    broken = reference.clone()
    broken[0, 40, 0, 0, 0] = float("nan")
    zero = reference.clone()
    zero[:, 16:32] = 0
    for left, right, match in (
        (reference, reference[:, :, :9], "shape"),
        (reference[:, :95], reference[:, :95], "shape"),
        (reference, broken, "finite"),
        (broken, reference, "finite"),
        (zero, reference, "zero reference"),
    ):
        with pytest.raises(ValueError, match=match):
            native.condition_difference(left, right, 2)


@pytest.fixture
def clock(monkeypatch):
    """A fake device: ``clock.log`` keeps the order of what the meter asks for."""
    state = SimpleNamespace(now=0.0, peak=0, log=[])

    def reset():
        state.log.append("reset")
        state.peak = 1

    monkeypatch.setattr(native, "perf_counter", lambda: state.now)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: state.log.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: state.peak)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 2 * state.peak)
    return state


def drive(clock, steps, *, same_text=False, drop_last=False, shift=0):
    class Transformer(torch.nn.Module):
        def forward(self, **kwargs):
            clock.log.append("call")
            clock.now += 0.004
            clock.peak = max(clock.peak, 7)
            return (kwargs["hidden_states"],)

    transformer, given = Transformer(), torch.ones(1, 96, 1, 1, 1)
    meter = native.Meter(transformer, "control_hidden_states")
    clock.peak = 50
    texts = torch.zeros(1), torch.zeros(1) if same_text else torch.ones(1)
    calls = [(t + shift * i, text) for t in steps for i, text in enumerate(texts)]
    for t, text in calls[:-1] if drop_last else calls:
        clock.now += 0.5
        clock.now -= 0.5 if text is texts[1] else 0
        transformer(
            hidden_states=given,
            timestep=torch.tensor([t]),
            encoder_hidden_states=text,
            control_hidden_states=given,
            control_hidden_states_scale=1.0,
        )
    return transformer, meter


def test_meter_times_whole_pairs_and_separates_the_phases(clock):
    transformer, meter = drive(clock, [999, 985, 971])
    assert meter.close() == [999, 985, 971]
    # The time between two pairs, 500 ms here, is not in a step.
    assert meter.pair_ms == pytest.approx([8.0] * 3)
    assert clock.log == ["reset", "reset"] + ["sync", "call", "call", "sync"] * 3
    assert meter.memory == {
        "encode_peak_allocated_bytes": 50,
        "encode_peak_reserved_bytes": 100,
        "denoise_peak_allocated_bytes": 7,
        "denoise_peak_reserved_bytes": 14,
    }
    assert torch.equal(meter.received["control_hidden_states"], torch.ones(1, 96, 1, 1, 1))
    transformer(hidden_states=torch.ones(1))
    assert len(meter.pair_ms) == 3


@pytest.mark.parametrize("wrong", [{"same_text": True}, {"drop_last": True}, {"shift": 1}])
def test_meter_refuses_calls_that_are_not_pairs(clock, wrong):
    _, meter = drive(clock, [999, 985], **wrong)
    with pytest.raises(RuntimeError, match="CFG pair"):
        meter.close()
