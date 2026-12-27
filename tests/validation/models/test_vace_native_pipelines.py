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


def condition(seed=0):
    values = torch.randn(1, 96, 11, 4, 4, generator=torch.Generator().manual_seed(seed))
    return values.bfloat16()


def make_job():
    fixture = require_fixture("vace-recipe", "wan2.1-vace-1.3b")
    runs, conditions = [], {}
    for r in range(3):
        for i in range(4):
            arm = native.ARMS[(i + r) % 4]
            value = condition(0 if arm == "recipe" else 1)
            conditions[arm, r] = value
            compiled = 4 if arm == "omni-compiled" else 0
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
                    "sources": {arm: {"clean": True}},
                    "environment": {
                        "gpu": "card",
                        "sm": [12, 0],
                        "driver": "1",
                        "cuda": "13.0",
                        "versions": {"torch": "2.14.0", "diffusers": arm},
                    },
                    "settings": {
                        "transformer_dtypes": {
                            "torch.float32" if arm == "recipe" else "torch.bfloat16": 9
                        }
                    },
                    "attention": common.check_attention(
                        trace(regions=compiled), 8, regions=compiled
                    ),
                    # With the warm-up: the median of all 25 is 13, of the last 20 it is 15.5.
                    "pair_ms": [float(t + (r if arm == "omni" else 0)) for t in range(1, 26)],
                    "load_average": [1.0, 2.0 + r],
                    "memory": dict.fromkeys(native.MEMORY_FIELDS, 1024 + r),
                    "condition_sha256": hashlib.sha256(
                        value.view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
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


def refused(match, change, conditions=None):
    runs, stored = make_job()
    change(runs)
    with pytest.raises(ValueError, match=match):
        native.build_report(runs, conditions or stored)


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
        (("inputs", "initial_latents_sha256"), "", "empty input"),
        (("environment", "gpu"), "another card", "machine"),
        (("environment", "versions", "torch"), "2.13.0", "torch"),
        (("environment", "versions", "diffusers"), "0.1", "environment changed"),
        (("settings", "matmul_allow_tf32"), True, "settings changed"),
        (("sources", "recipe"), {"clean": False}, "sources changed"),
        (("job",), "another job", "job"),
        (("command",), "", "command"),
        (("run_id",), "omni-1", "counted twice"),
        (("condition_sha256",), "c" * 64, "condition digest"),
        (("attention", "backend"), "cudnn", "attention"),
        (("attention", "query_dtype"), "float", "attention"),
        (("attention", "compiled_regions"), 4, "compiled regions"),
        (("settings", "transformer_dtypes"), {"torch.bfloat16": 9}, "weights"),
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


def test_report_has_no_velocity(tmp_path):
    refused("velocity", lambda runs: runs[0].update(velocity=[0.0]))
    clean = native.build_report(*make_job())
    for place in ((), ("arms", "omni"), ("timing",), ("condition_difference",), ("inputs",)):
        report = copy.deepcopy(clean)
        target = report
        for key in place:
            target = target[key]
        target["velocity"] = {"max_abs": 0.0}
        with pytest.raises(ValueError, match="velocity"):
            native.write_report(report, tmp_path / "report.json")
    assert not (tmp_path / "report.json").exists()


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
    conditions["omni", 2] = changed
    raw = changed.view(torch.uint8).numpy().tobytes()
    for run in runs:
        if (run["arm"], run["round"]) == ("omni", 2):
            run["condition_sha256"] = hashlib.sha256(raw).hexdigest()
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
