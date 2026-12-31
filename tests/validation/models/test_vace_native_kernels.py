# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import argparse
import copy
import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.validation.models import vace_native_inputs as contract
from rl_engine.validation.models import vace_native_kernels as kernels
from tests.validation.models.test_vace_native_inputs import (  # noqa: F401
    COMMITTED_LIMITS,
    DELETE,
    cases,
    own_run,
    put,
    recorded,
    references,
    small_model,
)
from tools.validation.models import vace_native_kernels as tool

OWN, GATE = "a card", "gate card"
GATE_IDENTITY = {"gpu": GATE, "sm": [10, 0], "cuda": "13.0", "versions": {"torch": "2.14.0"}}
BLOCK = "blocks.14.input_grad.temb"


class FakeArm:
    """All values are 1 + step (+ 100 for the positive branch), times 1 + error."""

    def __init__(self, error, calls):
        self.error, self.calls = error, calls

    def __call__(self, trajectory, step, branch):
        self.calls.append((self.error, step, branch))
        value = (1.0 + step + 100 * (branch == "positive")) * (1 + self.error)
        return torch.full((1, 4), value), [torch.full((2, 4), value + i) for i in range(15)]


def test_every_kernel_is_measured_against_one_reference():
    layout, calls = contract.CaseLayout("vace-noref"), []
    natives = {"flash": FakeArm(0.25, calls), "cudnn": FakeArm(0.5, calls)}
    found = tool.measure_calls(layout, None, natives, FakeArm(0.0, calls))
    assert found.keys() == natives.keys()
    for kernel, error in (("flash", 0.25), ("cudnn", 0.5)):
        assert found[kernel].keys() == layout.errors["base"].keys()
        for position, base in (("step-00/negative", 1), ("step-00/positive", 101)):
            errors = found[kernel][position]
            assert errors.keys() == layout.errors["base"][position]
            assert errors["velocity"] == pytest.approx([error, error])
            assert errors["hint.3"] == pytest.approx([error * base / (base + 3)] * 2)
    # The reference runs once for all kernels.
    assert sorted(calls) == sorted((e, 0, b) for e in (0.0, 0.25, 0.5) for b in contract.BRANCHES)


def test_a_process_has_the_format_of_the_metrics(monkeypatch, tmp_path):
    """Every kernel gives the runs and errors that ``check_metrics`` wants of one process."""
    layout = contract.CaseLayout("vace-recipe")
    used = []

    def measure_blocks(root, layout, condition, arms, store, *, kernel):
        used.append((arms[0].name, arms[0].kernel, arms[1].name, store, kernel))
        errors = layout.errors["adapter" if arms[0].adapted else "base"]
        return {
            "errors": {k: {n: (0.1, 0.2) for n in v} for k, v in errors.items() if "pass" in k},
            "kernels": {arm.name: {"forward": arm.name, "backward": arm.name} for arm in arms},
            "block_inputs": {arm.name: {"step-00": arm.name} for arm in arms},
        }

    def measure_calls(layout, trajectory, natives, fp32):
        assert {kernel: arm.kernel for kernel, arm in natives.items()} == {
            kernel: kernel for kernel in contract.NATIVE_KERNELS
        }
        errors = layout.errors["adapter" if fp32.adapted else "base"]
        calls = {k: {n: (0.1, 0.2) for n in v} for k, v in errors.items() if "pass" not in k}
        return {kernel: calls for kernel in natives}

    monkeypatch.setattr(tool.recorder, "measure_blocks", measure_blocks)
    monkeypatch.setattr(tool, "measure_calls", measure_calls)
    monkeypatch.setattr(tool.recorder.Arm, "forward_kernel", lambda arm, _: arm.kernel or "own")
    monkeypatch.setattr(
        tool.recorder, "run_record", lambda key, condition, **fields: {"key": key, **fields}
    )
    models = {x: (None, None, {"weight_dtype": x}) for x in ("bf16", "fp32")}
    results = tool.measure_case(tmp_path, layout, None, "c", models, "digest", sources="s")
    assert results.keys() == set(contract.NATIVE_KERNELS)
    for kernel, result in results.items():
        expected = {k for k in layout.runs() if k.removesuffix("/blocks") in contract.LIMIT_ARMS}
        assert result["runs"].keys() == expected
        for key, run in result["runs"].items():
            assert (run["key"], run["sources"]) == (key, "s")
            assert run["adapter_sha256"] == ("digest" if "_adapter" in key else "none")
            assert run["weight_dtype"] == key.split("_")[1].split("/")[0]
        assert result["runs"]["diffusers_bf16"]["kernels"]["forward"] == kernel
        assert result["runs"]["diffusers_fp32"]["kernels"]["forward"] == "own"
        found = {k: {p: set(n) for p, n in v.items()} for k, v in result["errors"].items()}
        assert found == layout.errors
    assert used == [
        (f"diffusers_bf16{x}", kernel, f"diffusers_fp32{x}", False, kernel)
        for x in ("", "_adapter")
        for kernel in contract.NATIVE_KERNELS
    ]


def test_another_card_can_measure_without_the_blocks(monkeypatch, tmp_path):
    """The replay of the blocks needs a file that is not published."""
    calls = {"step-09/positive": {"velocity": (0.1, 0.2)}}
    monkeypatch.setattr(tool, "measure_calls", lambda *args: dict.fromkeys(args[2], calls))
    monkeypatch.setattr(tool.recorder, "measure_blocks", lambda *_, **__: pytest.fail("replayed"))
    monkeypatch.setattr(tool.recorder.Arm, "forward_kernel", lambda arm, _: arm.kernel)
    monkeypatch.setattr(tool.recorder, "run_record", lambda key, condition, **fields: fields)
    models = {x: (None, None, {}) for x in ("bf16", "fp32")}
    layout = contract.CaseLayout("vace-recipe")
    results = tool.measure_case(tmp_path, layout, None, "c", models, "digest", blocks=False)
    assert results.keys() == set(contract.NATIVE_KERNELS)
    for result in results.values():
        assert result["runs"].keys() == set(contract.LIMIT_ARMS)
        assert result["errors"] == {"base": calls, "adapter": calls}
        assert all("blocks" not in run for run in result["runs"].values())


@pytest.mark.parametrize(
    ("name", "kernel", "expected"),
    [(f"diffusers_bf16{x}", k, k) for x in ("", "_adapter") for k in contract.NATIVE_KERNELS]
    + [("diffusers_bf16", None, "flash"), ("diffusers_fp32", None, "efficient")],
)
def test_the_profile_of_an_arm_must_have_its_kernel(monkeypatch, name, kernel, expected):
    monkeypatch.setattr(tool.recorder, "profiled_call", lambda _: nullcontext(["event"]))
    monkeypatch.setattr(tool.recorder.Arm, "__call__", lambda *_: None)
    monkeypatch.setattr(
        tool.recorder.common, "check_attention", lambda events, calls, **found: (events, found)
    )
    events, found = tool.recorder.Arm(name, None, None, kernel=kernel).forward_kernel(None)
    dtype = "float" if name == "diffusers_fp32" else "c10::BFloat16"
    assert (events, found) == (["event"], {"backend": expected, "dtype": dtype})


@pytest.mark.parametrize("fault", [None, "attention", "run"])
def test_measure_writes_nothing_after_a_failed_check(monkeypatch, tmp_path, fault):
    """FP32 attention is checked before the model is loaded, and each run before the file."""
    done = []

    def check(name):
        def call(*args, **_):
            done.append((name, *args[:1]) if name == "run" else name)
            if name == fault:
                raise ValueError(f"bad {name}")

        return call

    case = SimpleNamespace(
        manifest={"adapter_sha256": "digest", "condition_sha256": "c"},
        case=tmp_path,
        layout=None,
        trajectory=None,
    )
    model = SimpleNamespace(named_parameters=dict, cuda=lambda: None)
    for name, value in {
        "check_start": check("start"),
        "check_fp32_attention": check("attention"),
        "load_diffusers": lambda *_: done.append("load") or ([model, model], {}),
        "attach_adapter": lambda *_: model,
        "write_result": check("write"),
    }.items():
        monkeypatch.setattr(tool.recorder, name, value)
    monkeypatch.setattr(tool, "environment", lambda **_: {})
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(contract, "load_native_inputs", lambda *_: case)
    monkeypatch.setattr(contract, "weights_record", lambda _: {})
    monkeypatch.setattr(contract, "check_run", check("run"))
    runs = {kernel: {"runs": {f"{kernel}-run": {}}} for kernel in contract.NATIVE_KERNELS}
    monkeypatch.setattr(tool, "measure_case", lambda *_, **__: runs)
    args = argparse.Namespace(
        out=tmp_path, model=None, set=None, fixtures=["vace-noref"], without_blocks=True
    )
    with pytest.raises(ValueError, match=f"bad {fault}") if fault else nullcontext():
        tool.measure(args)
    checked = [("run", f"{kernel}-run") for kernel in runs]
    everything = ["start", "attention", "load", *checked, "write"]
    assert done == {None: everything, "attention": everything[:2], "run": everything[:4]}[fault]


@pytest.fixture
def errors(cases, tmp_path, monkeypatch):  # noqa: F811
    """Kernel errors of the synthetic cases, all below the recorded flash error but two."""
    with monkeypatch.context() as patch:
        patch.setattr(contract, "join_limits", dict)
        plain = contract.build_limits(cases)
    source = {"file": "errors.json", "sha256": "0" * 64}
    cards = {
        OWN: {"identity": plain["identity"], "sources": [dict(source)]},
        GATE: {"identity": GATE_IDENTITY, "sources": [dict(source)]},
    }
    for kind in ("base", "adapter"):
        for card in cards.values():
            card[kind] = {}
        for name, entry in plain[kind].items():
            value, place = entry["largest"][1], entry["at"][1]
            row = {"flash": [value, place], "efficient": [0.0, place], "cudnn": [0.0, place]}
            cards[OWN][kind][name] = row
            cards[GATE][kind][name] = copy.deepcopy(row)
    cards[OWN]["base"]["velocity"]["efficient"] = [30.0, "long-seed135301/step-03/negative"]
    cards[GATE]["base"][BLOCK]["cudnn"] = [20.0, "recipe-seed42/step-14"]
    value = {
        "schema": kernels.SCHEMA,
        "cases": {name: case["metrics_sha256"] for name, case in plain["cases"].items()},
        "cards": cards,
    }
    monkeypatch.setattr(kernels, "CARDS", (GATE, OWN))
    monkeypatch.setattr(kernels, "KERNEL_ERRORS", tmp_path / "kernels.json")
    save(value)
    return copy.deepcopy(value)


def save(value):
    kernels.KERNEL_ERRORS.write_bytes(kernels.kernel_errors_json(value))


def test_the_limits_take_the_largest_error_of_all_cards_and_kernels(
    cases,  # noqa: F811
    errors,
    tmp_path,
):
    plain = errors["cards"][OWN]
    limits = contract.build_limits(cases)
    digest = hashlib.sha256(kernels.KERNEL_ERRORS.read_bytes()).hexdigest()
    assert limits["kernel_errors_sha256"] == digest
    assert limits["cards"] == {OWN: plain["identity"], GATE: GATE_IDENTITY}
    expected = {
        ("base", "velocity"): (30.0, "long-seed135301/step-03/negative", OWN, "efficient"),
        ("base", BLOCK): (20.0, "recipe-seed42/step-14", GATE, "cudnn"),
    }
    for kind in ("base", "adapter"):
        for name, entry in limits[kind].items():
            value, place = plain[kind][name]["flash"]
            value, place, *source = expected.get((kind, name), (value, place, None, "flash"))
            assert (entry["largest"][1], entry["at"][1]) == (value, place)
            assert entry["limit"] == [2 * entry["largest"][0], 2 * value]
            assert entry["maximum"]["kernel"] == source[1]
            assert source[0] in (None, entry["maximum"]["gpu"])
    path = tmp_path / "limits.json"
    path.write_bytes(contract._json(limits))
    assert contract.load_limits(path) == limits
    contract.check_limits(contract.load_limits(path), cases)


def test_the_join_keeps_everything_but_the_error_over_rms(cases, errors, monkeypatch):  # noqa: F811
    joined = contract.build_limits(cases)
    save({**errors, "cases": {}})
    plain = contract.build_limits(cases)
    assert joined.keys() - plain.keys() == {"cards", "kernel_errors_sha256"}
    for key in plain.keys() - {"base", "adapter"}:
        assert joined[key] == plain[key]
    for kind in ("base", "adapter"):
        assert joined[kind].keys() == plain[kind].keys()
        for name, entry in plain[kind].items():
            other = joined[kind][name]
            assert (other["spread"], other["inputs"]) == (entry["spread"], entry["inputs"])
            for field in ("largest", "at", "limit"):
                assert other[field][0] == entry[field][0]


@pytest.mark.parametrize(
    "path, value, message",
    [
        (["schema"], "v0", "another schema"),
        (["cards", GATE], DELETE, "need the cards"),
        (["cards", "third card"], {}, "need the cards"),
        (["cards", GATE, "identity", "gpu"], OWN, "identity is of another card"),
        (["cards", OWN, "identity", "driver"], "2", "another identity"),
        (["cards", GATE, "sources"], [], "without SHA-256"),
        (["cards", GATE, "sources", 0, "sha256"], "unknown", "without SHA-256"),
        (["cards", GATE, "base", BLOCK, "cudnn"], DELETE, "needs the kernels"),
        (["cards", GATE, "base", BLOCK, "math"], [0.1, "x"], "needs the kernels"),
        (["cards", GATE, "base", BLOCK], None, "needs the kernels"),
        (["cards", GATE, "base", BLOCK], DELETE, "missing or unknown tensors in base"),
        (["cards", GATE, "base", "velocity"], None, "base velocity needs the kernels"),
        (["cards", GATE, "adapter", "hint.14"], DELETE, "missing or unknown tensors in adapter"),
        (["cards", OWN, "base", BLOCK, "flash", 0], 0.0, "is below the recorded error"),
        (["cards", GATE, "base", BLOCK, "flash", 0], float("inf"), "invalid error"),
        (["cards", GATE, "base", BLOCK, "flash", 0], float("nan"), "invalid error"),
        (["cards", GATE, "base", BLOCK, "flash", 0], -1.0, "invalid error"),
    ],
)
def test_incomplete_kernel_errors_give_no_limits(cases, errors, path, value, message):  # noqa: F811
    put(errors, path, value)
    save(errors)
    with pytest.raises(ValueError, match=message):
        contract.build_limits(cases)


@pytest.mark.parametrize(
    "path, value, message",
    [
        (["base", BLOCK, "maximum", "gpu"], OWN, f"base {BLOCK}"),
        (["base", BLOCK, "maximum", "kernel"], "flash", f"base {BLOCK}"),
        (["base", BLOCK, "maximum"], DELETE, f"base {BLOCK}"),
        (["base", BLOCK, "at", 1], "recipe-seed42/step-18", f"base {BLOCK}"),
        (["base", "velocity", "maximum", "no_data"], [GATE], "base velocity"),
        (["base", "velocity"], DELETE, "missing or unknown tensors in base"),
        (["cards", GATE], DELETE, "cards"),
        (["cards", GATE, "sm"], [12, 0], "cards"),
        (["cards"], DELETE, "cards"),
        (["kernel_errors_sha256"], "0" * 64, "kernel_errors_sha256"),
        (["cases", "noref-seed42", "metrics_sha256"], "0" * 64, "belong to other cases"),
    ],
)
def test_limits_that_do_not_follow_are_refused(
    cases,  # noqa: F811
    errors,
    tmp_path,
    path,
    value,
    message,
):
    limits = contract.build_limits(cases)
    put(limits, path, value)
    file = tmp_path / "limits.json"
    file.write_bytes(contract._json(limits))
    with pytest.raises(ValueError, match=message):
        contract.load_limits(file)
    with pytest.raises(ValueError, match="give other limits"):
        contract.check_limits(limits, cases)


@pytest.mark.parametrize("factor", [0.5, 1.01])
def test_an_error_over_rms_edited_with_its_limit_is_refused(
    cases,  # noqa: F811
    errors,
    tmp_path,
    factor,
):
    limits = contract.build_limits(cases)
    for field in ("largest", "limit"):
        limits["base"][BLOCK][field][1] *= factor
    file = tmp_path / "limits.json"
    file.write_bytes(contract._json(limits))
    with pytest.raises(ValueError, match=f"base {BLOCK}"):
        contract.load_limits(file)


def test_a_changed_source_is_refused(cases, errors, tmp_path):  # noqa: F811
    file = tmp_path / "limits.json"
    file.write_bytes(contract._json(contract.build_limits(cases)))
    errors["cards"][GATE]["sources"][0]["sha256"] = "1" * 64
    save(errors)
    with pytest.raises(ValueError, match="kernel_errors_sha256"):
        contract.load_limits(file)
    with pytest.raises(ValueError, match="kernel_errors_sha256"):
        contract.check_limits(json.loads(file.read_bytes()), cases)


def on_card(result, gpu, kernel=None, **identity):
    """The same result as if another card or kernel had made it."""
    run = copy.deepcopy(dict(result.run))
    if gpu != OWN:
        run["identity"] |= {"gpu": gpu, "sm": [10, 0], "driver": "unknown"}
    run["identity"] |= identity
    for call in run["kernels"].values():
        if call and kernel:
            call["backend"] = kernel
    return replace(result, run=run)


def block_results(case, name="blocks.14"):
    bf16, fp32 = (case.gradients(f"diffusers_{x}", 9, name) for x in ("bf16", "fp32"))
    return replace(bf16, run=own_run(bf16)), bf16, fp32


@pytest.mark.parametrize("gpu", [OWN, GATE])
@pytest.mark.parametrize("kernel", kernels.NATIVE_KERNELS)
def test_each_card_and_kernel_can_be_the_reference(cases, errors, gpu, kernel):  # noqa: F811
    limits = contract.build_limits(cases)
    actual, bf16, fp32 = block_results(cases[0])
    results = on_card(actual, gpu), on_card(bf16, gpu, kernel), on_card(fp32, gpu)
    assert contract.compare_gradients(*results, limits).verdict == "pass"
    wrong = {name: value * 3 for name, value in actual.tensors.items()}
    results = replace(results[0], tensors=wrong), *results[1:]
    assert contract.compare_gradients(*results, limits).verdict == "fail"


def test_other_cards_and_kernels_stay_refused(cases, errors):  # noqa: F811
    limits = contract.build_limits(cases)
    actual, bf16, fp32 = block_results(cases[0])
    own = actual, bf16, fp32
    gate = [on_card(x, GATE) for x in own]
    half = copy.deepcopy(dict(bf16.run))
    half["kernels"]["backward"]["backend"] = "efficient"
    versions = {"torch": "2.13.0", "diffusers": "0.43.0"}
    more = bf16.run["identity"]["versions"] | {"another package": "1"}
    for results, message in (
        ([on_card(x, "third card") for x in own], "another gpu"),
        ([gate[0], *own[1:]], "actual: .* another gpu"),
        ([own[0], *gate[1:]], "actual: .* another gpu"),
        ([*gate[:2], own[2]], "fp32: .* another gpu"),
        ([on_card(x, GATE, sm=[12, 0]) for x in own], "another sm"),
        ([on_card(x, GATE, cuda="12.8") for x in own], "another cuda"),
        ([on_card(x, GATE, versions=versions) for x in own], "another versions"),
        ([on_card(x, GATE, versions={"torch": "2.14.1+cu130"}) for x in own], "another versions"),
        ([on_card(x, GATE, versions=None) for x in own], "another versions"),
        ([own[0], replace(bf16, run={}), fp32], "native: missing fields"),
        ([own[0], on_card(bf16, OWN, driver="2"), fp32], "another driver"),
        ([own[0], on_card(bf16, OWN, versions=more), fp32], "another versions"),
        ([own[0], on_card(bf16, OWN, "math"), fp32], "another backward kernel"),
        ([*own[:2], on_card(fp32, OWN, "flash")], "fp32: .* another backward kernel"),
        ([own[0], replace(bf16, run=half), fp32], "forward and backward have different kernels"),
    ):
        with pytest.raises(ValueError, match=message):
            contract.compare_gradients(*results, limits)


def test_the_wheel_of_the_other_card_can_name_its_cuda_build(cases, errors):  # noqa: F811
    limits = contract.build_limits(cases)
    versions = {"torch": "2.14.0+cu130", "diffusers": "0.43.0"}
    results = [on_card(x, GATE, versions=versions) for x in block_results(cases[0])]
    assert contract.compare_gradients(*results, limits).verdict == "pass"


@pytest.mark.parametrize("gpu", [OWN, GATE])
@pytest.mark.parametrize("kernel", kernels.NATIVE_KERNELS)
@pytest.mark.parametrize("kind", ["velocity", "hints"])
def test_velocity_and_hints_of_each_card_are_compared(
    cases,  # noqa: F811
    errors,  # noqa: F811
    kind,
    kernel,
    gpu,
):
    limits = contract.build_limits(cases)
    compare = getattr(contract, f"compare_{kind}")
    read, place = getattr(cases[0], kind), (4, "positive") if kind == "velocity" else ()
    bf16, fp32 = (read(f"diffusers_{x}", *place) for x in ("bf16", "fp32"))
    results = [
        on_card(replace(bf16, run=own_run(bf16)), gpu),
        on_card(bf16, gpu, kernel),
        on_card(fp32, gpu),
    ]
    assert compare(*results, limits).verdict == "pass"
    wrong = {name: value * 3 for name, value in bf16.tensors.items()}
    results[0] = replace(results[0], tensors=wrong)
    assert compare(*results, limits).verdict == "fail"


FACTORS = {"flash": 0.5, "efficient": 2.0, "cudnn": 3.0}


@pytest.fixture
def join_arguments(cases, tmp_path, monkeypatch):  # noqa: F811
    """Two processes of each case and kernel, and the files as of the B200.

    The errors are the recorded ones times ``FACTORS``, and 10 % more in the second process.
    """
    by_fixture = {case.layout.fixture_id: case for case in cases}
    monkeypatch.setattr(contract, "load_native_inputs", lambda root, name: by_fixture[name])
    monkeypatch.setattr(kernels, "CARDS", ("NVIDIA B200", OWN))
    for case in cases:
        metrics = case.metrics()["processes"]
        for number, (process, result) in enumerate(metrics.items()):
            parts = {}
            for kernel, factor in FACTORS.items():
                part = parts[kernel] = copy.deepcopy(result)
                for key, run in part["runs"].items():
                    for call in run["kernels"].values():
                        if call and "bf16" in key:
                            call["backend"] = kernel
                for errors in part["errors"].values():
                    for pairs in errors.values():
                        for name, (relative, value) in pairs.items():
                            pairs[name] = [relative, value * factor * (1 + number / 10)]
            folder = tmp_path / "runs" / str(number)
            folder.mkdir(parents=True, exist_ok=True)
            file = folder / f"{case.layout.case_id}.kernels.json"
            file.write_text(json.dumps({"process_id": process, "kernels": parts}))
    recipe = by_fixture["vace-recipe"]
    recorded_errors = recipe.metrics()["processes"]["host-1"]["errors"]
    blocks = {
        "manifest_sha256": contract.file_sha256(recipe.case / contract.MANIFEST),
        "errors": {
            kernel: {
                kind: {
                    f"{step:02d}": {
                        name: [9.0, 7 * factor * value]
                        for name, (_, value) in errors[f"step-{step:02d}/pass-1"].items()
                    }
                    for step in recipe.layout.block_steps
                }
                for kind, errors in recorded_errors.items()
            }
            for kernel, factor in FACTORS.items()
        },
    }
    arguments = argparse.Namespace(
        set=tmp_path,
        runs=tmp_path / "runs",
        out=tmp_path / "merged.json",
        errors=tmp_path / "merged.json",
        b200=tmp_path / "b200",
    )
    arguments.b200.mkdir()
    write_b200(arguments, B200_BLOCKS, blocks, monkeypatch)
    for name in contract.CHECKPOINTS:
        layout = by_fixture[name].layout
        source = tmp_path / "runs" / "0" / f"{layout.case_id}.kernels.json"
        parts = json.loads(source.read_bytes())["kernels"]
        for part in parts.values():
            part["runs"] = {key: part["runs"][key] for key in contract.LIMIT_ARMS}
            for run in part["runs"].values():
                versions = run["identity"]["versions"] | tool.B200_IDENTITY["versions"]
                run["identity"] |= tool.B200_IDENTITY | {"versions": versions, "driver": "3"}
            for positions in part["errors"].values():
                for position in [x for x in positions if "/pass-" in x]:
                    del positions[position]
                for pairs in positions.values():
                    for pair in pairs.values():
                        pair[1] *= 7
        value = {
            "condition_sha256": by_fixture[name].manifest["condition_sha256"],
            "kernels": parts,
        }
        write_b200(arguments, source.name, value, monkeypatch)
    return arguments


B200_BLOCKS = "native-errors.json"


def write_b200(arguments, name, value, monkeypatch):
    """Write one file as of the B200 and pin it."""
    path = arguments.b200 / name
    path.write_text(json.dumps(value))
    digest = {"sha256": contract.file_sha256(path)}
    sources = [x | digest if x["file"].endswith(name) else x for x in tool.B200_SOURCES]
    assert sources != tool.B200_SOURCES
    monkeypatch.setattr(tool, "B200_SOURCES", sources)


def test_the_join_has_the_largest_error_of_each_card_and_kernel(
    cases,  # noqa: F811
    join_arguments,
    monkeypatch,
):
    tool.merge(join_arguments)
    file = join_arguments.set / "kernels.json"
    tool.join(argparse.Namespace(**vars(join_arguments) | {"out": file}))
    monkeypatch.setattr(kernels, "KERNEL_ERRORS", file)
    cards = json.loads(file.read_bytes())["cards"]
    sources = {x["file"]: x["sha256"] for x in cards[OWN]["sources"]}
    merged = hashlib.sha256(join_arguments.errors.read_bytes()).hexdigest()
    assert sources.pop("merged.json") == merged and len(sources) == 3
    assert cards["NVIDIA B200"]["sources"] == tool.B200_SOURCES
    for kind in ("base", "adapter"):
        places = {}  # the recorded errors are the same in both processes and passes
        for case in cases:
            for position, pairs in case.metrics()["processes"]["host-1"]["errors"][kind].items():
                for name, (_, value) in pairs.items():
                    place = f"{case.layout.case_id}/{position.split('/pass-')[0]}"
                    places.setdefault(name, {})[place] = value
        for name, values in places.items():
            largest = max(values.values())
            rows = {gpu: card[kind][name] for gpu, card in cards.items()}
            # The published flash error counts too, and is larger than the new one.
            for kernel, factor in {"flash": 1, "efficient": 2.2, "cudnn": 3.3}.items():
                value, place = rows[OWN][kernel]
                assert value == pytest.approx(factor * largest) and values[place] == largest
            for kernel, factor in FACTORS.items():
                value, place = rows["NVIDIA B200"][kernel]
                assert value == pytest.approx(7 * factor * largest) and values[place] == largest
    limits = contract.build_limits(cases)
    for name in (BLOCK, "velocity"):
        assert limits["base"][name]["maximum"] == {"gpu": "NVIDIA B200", "kernel": "cudnn"}


@pytest.mark.parametrize(
    "path, value, message",
    [
        (["process_id"], "host-2", "a process is there twice"),
        (["kernels", "cudnn"], "flash", "cudnn diffusers_bf16.*: ran with {'flash'}"),
        (["kernels", "flash"], "efficient", "flash diffusers_bf16.*: ran with {'efficient'}"),
        (["identity", "driver"], "2", "identity"),
        (["weights_sha256"], "c" * 64, "weights_sha256"),
    ],
)
def test_runs_of_another_kernel_or_card_are_not_merged(join_arguments, path, value, message):
    for file in join_arguments.runs.glob("*/noref-seed42.kernels.json"):
        result = json.loads(file.read_bytes())
        if path[0] == "kernels":
            result["kernels"][path[1]] = result["kernels"][value]
        elif path[0] == "process_id":
            result["process_id"] = value
        else:
            for part in result["kernels"].values():
                for run in part["runs"].values():
                    put(run, path, value)
        file.write_text(json.dumps(result))
    with pytest.raises(ValueError, match=message):
        tool.merge(join_arguments)
    assert not join_arguments.out.exists()


def test_one_process_is_not_enough(join_arguments):
    next(join_arguments.runs.glob("1/long-seed135301.kernels.json")).unlink()
    with pytest.raises(ValueError, match="two processes"):
        tool.merge(join_arguments)


NOREF = "noref-seed42.kernels.json"


@pytest.mark.parametrize("file", [x["file"] for x in tool.B200_SOURCES[1:]])
def test_each_file_of_the_b200_reaches_the_join(join_arguments, monkeypatch, file):
    tool.merge(join_arguments)
    value = json.loads((join_arguments.b200 / file).read_bytes())
    value["kernels"]["cudnn"]["errors"]["base"]["step-00/negative"]["velocity"][1] = 1e3
    write_b200(join_arguments, file, value, monkeypatch)
    out = join_arguments.set / "kernels.json"
    tool.join(argparse.Namespace(**vars(join_arguments) | {"out": out}))
    card = json.loads(out.read_bytes())["cards"]["NVIDIA B200"]
    assert card["base"]["velocity"]["cudnn"][0] == 1e3


CUDNN = ["kernels", "cudnn"]


@pytest.mark.parametrize(
    "file, path, value, message",
    [
        (B200_BLOCKS, ["manifest_sha256"], "0" * 64, "belong to another case"),
        (B200_BLOCKS, ["errors", "cudnn"], DELETE, "needs the kernels"),
        (B200_BLOCKS, ["errors", "cudnn", "base"], {}, "needs the kernels"),
        (NOREF, ["condition_sha256"], "0" * 64, "belong to another case than noref-seed42"),
        (NOREF, CUDNN, DELETE, "noref-seed42 needs the kernels"),
        (NOREF, [*CUDNN, "errors", "base", "step-00/negative"], DELETE, "missing or unknown"),
        (
            NOREF,
            [*CUDNN, "errors", "adapter", "step-00/positive", "hint.3"],
            DELETE,
            "noref-seed42 cudnn adapter: missing or unknown errors",
        ),
        (
            NOREF,
            [*CUDNN, "runs", "diffusers_bf16", "kernels", "forward", "backend"],
            "flash",
            "cudnn diffusers_bf16: ran with {'flash'}",
        ),
        (
            NOREF,
            [*CUDNN, "runs", "diffusers_fp32", "kernels", "forward", "backend"],
            "cudnn",
            "cudnn diffusers_fp32: ran with {'cudnn'}",
        ),
        (
            NOREF,
            [*CUDNN, "runs", "diffusers_bf16_adapter", "adapter_sha256"],
            "0" * 64,
            "another adapter_sha256",
        ),
        (
            NOREF,
            [*CUDNN, "runs", "diffusers_fp32", "weights_sha256"],
            "0" * 64,
            "another weights_sha256",
        ),
        (NOREF, [*CUDNN, "runs", "diffusers_bf16", "identity", "gpu"], OWN, "than the B200"),
        (
            NOREF,
            [*CUDNN, "runs", "diffusers_bf16", "identity", "versions", "torch"],
            "2.13.0",
            "than the B200",
        ),
    ],
)
def test_other_b200_errors_are_refused(join_arguments, monkeypatch, file, path, value, message):
    tool.merge(join_arguments)
    arguments = argparse.Namespace(**vars(join_arguments) | {"out": join_arguments.set / "x.json"})
    wrong = json.loads((arguments.b200 / file).read_bytes())
    put(wrong, path, value)
    (arguments.b200 / file).write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="not the pinned file"):
        tool.join(arguments)
    write_b200(arguments, file, wrong, monkeypatch)
    with pytest.raises(ValueError, match=message):
        tool.join(arguments)
    assert not arguments.out.exists()


def test_a_merged_file_with_another_kernel_is_not_joined(join_arguments):
    tool.merge(join_arguments)
    merged = json.loads(join_arguments.errors.read_bytes())
    kinds = merged["cases"]["noref-seed42"]
    kinds["cudnn"] = kinds["flash"]
    join_arguments.errors.write_text(json.dumps(merged))
    out = join_arguments.set / "x.json"
    with pytest.raises(ValueError, match="cudnn diffusers_bf16.*: ran with {'flash'}"):
        tool.join(argparse.Namespace(**vars(join_arguments) | {"out": out}))
    assert not out.exists()


def test_the_committed_limits_name_the_card_and_kernel_of_each_tensor():
    limits = contract.load_limits(COMMITTED_LIMITS)
    errors = json.loads(kernels.KERNEL_ERRORS.read_bytes())["cards"]
    assert limits["cards"] == {gpu: errors[gpu]["identity"] for gpu in kernels.CARDS}
    assert errors["NVIDIA B200"]["sources"] == tool.B200_SOURCES
    assert errors["NVIDIA B200"]["identity"] == tool.B200_IDENTITY
    for kind in ("base", "adapter"):
        for name, entry in limits[kind].items():
            maximum = entry["maximum"]
            row = errors[maximum["gpu"]][kind][name][maximum["kernel"]]
            assert row == [entry["limit"][1] / 2, entry["at"][1]], name
