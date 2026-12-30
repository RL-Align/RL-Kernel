# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Errors of native BF16 with each attention kernel of torch, on the recorded inputs of Wan VACE.

``measure`` runs the kernels, ``merge`` collects its processes in one file, and ``join`` writes
``rl_engine/validation/models/vace_native_kernels.json`` from that file, the published cases and the
errors that Andzy324 measured on the B200.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from rl_engine.validation.common.native_limits import Errors, pair_errors
from rl_engine.validation.models import vace_native_inputs as contract
from rl_engine.validation.models import vace_native_kernels as joined
from rl_engine.validation.models.native_reference import environment
from tools.validation.models import vace_native_inputs as recorder

B200_SOURCE = {
    "repository": "Andzy324/RL-Kernel",
    "revision": "f29f55d2df6e7583adb6175ca84c1633c90326f9",
    "file": "evidence/vace/native-errors.json",
    "sha256": "dd650dd615d5e622219f4b3a6805fe0756fda6c82fc5313a65e6ee894c32db6a",
}
# The file withholds the card. Issue #1353 names it, with torch 2.14.0+cu130 and Diffusers 0.43.0.
B200_IDENTITY = {
    "gpu": "NVIDIA B200",
    "sm": [10, 0],
    "cuda": "13.0",
    "versions": {"torch": "2.14.0", "diffusers": "0.43.0"},
}


def measure_calls(
    layout: contract.CaseLayout,
    trajectory: Any,
    natives: Mapping[str, recorder.Arm],
    fp32: recorder.Arm,
) -> dict[str, dict[str, Errors]]:
    """Errors of velocity and hints for each kernel, by step and branch."""
    result: dict[str, dict[str, Errors]] = {kernel: {} for kernel in natives}

    def call(arm: recorder.Arm, step: int, branch: str) -> dict[str, torch.Tensor]:
        velocity, hints = arm(trajectory, step, branch)
        return {"velocity": velocity, **dict(zip(layout.hint_names, hints, strict=True))}

    for step in layout.steps:
        for branch in contract.BRANCHES:
            reference = call(fp32, step, branch)
            for kernel, arm in natives.items():
                errors = pair_errors(call(arm, step, branch), reference)
                result[kernel][f"step-{step:02d}/{branch}"] = errors
    return result


def measure_case(
    root: Path,
    layout: contract.CaseLayout,
    trajectory: Any,
    condition: str,
    models: Mapping[str, tuple[Any, Any, Mapping[str, str]]],
    adapter_sha256: str,
    *,
    blocks: bool = True,
    **fields: Any,
) -> dict[str, dict[str, Any]]:
    """For each kernel, the ``runs`` and ``errors`` of one process as in ``metrics.json``.

    ``models`` holds transformer, adapter model and ``weights_record`` of ``bf16`` and ``fp32``.
    Without ``blocks`` there are velocity and hints only.
    """
    result: dict[str, dict[str, Any]] = {
        kernel: {"runs": {}, "errors": {}} for kernel in contract.NATIVE_KERNELS
    }

    def record(arm: recorder.Arm, key: str, **own: Any) -> dict[str, Any]:
        return recorder.run_record(
            key,
            condition,
            flags=arm.flags,
            autocast=arm.autocast[0] if arm.autocast else None,
            adapter_sha256=adapter_sha256 if arm.adapted else "none",
            **models[key.split("_")[1].split("/")[0]][2],
            **own,
            **fields,
        )

    for kind, suffix in (("base", ""), ("adapter", "_adapter")):

        def make(precision: str, kernel: str | None = None, suffix: str = suffix) -> recorder.Arm:
            transformer, adapter, _ = models[precision]
            name = f"diffusers_{precision}{suffix}"
            return recorder.Arm(name, transformer, adapter, kernel=kernel)

        fp32, natives = make("fp32"), {kernel: make("bf16", kernel) for kernel in result}
        kernels = {"forward": fp32.forward_kernel(trajectory), "backward": None}
        reference = {fp32.name: record(fp32, fp32.name, kernels=kernels)}
        for kernel, arm in natives.items():
            kernels = {"forward": arm.forward_kernel(trajectory), "backward": None}
            run = record(arm, arm.name, kernels=kernels)
            result[kernel]["runs"] |= {arm.name: run, **reference}
        for kernel, errors in measure_calls(layout, trajectory, natives, fp32).items():
            result[kernel]["errors"][kind] = errors
        for kernel, arm in natives.items() if blocks and layout.block_steps else ():
            arms = arm, fp32
            replay = recorder.measure_blocks(root, layout, condition, arms, False, kernel=kernel)
            result[kernel]["errors"][kind] |= replay["errors"]
            for own in arms:
                key = f"{own.name}/blocks"
                result[kernel]["runs"][key] = record(
                    own,
                    key,
                    kernels=replay["kernels"][own.name],
                    block_inputs=replay["block_inputs"][own.name],
                )
    return result


def measure(args: argparse.Namespace) -> None:
    """Measure every kernel in one process; ``join`` needs two processes of each fixture.

    The blocks need the file and the card of ``capture``. ``--without-blocks`` needs neither, and
    ``merge`` does not take its result for ``recipe``.
    """
    recorder.check_start(args.out)
    recorder.check_fp32_attention()
    identity = environment(packages=recorder.PACKAGES, sources=())
    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    transformers, sources = recorder.load_diffusers(args.model, list(dtypes.values()))
    cases = {name: contract.load_native_inputs(args.set, name) for name in args.fixtures}
    adapters = {case.manifest["adapter_sha256"] for case in cases.values()}
    if len(adapters) != 1:
        raise ValueError("the cases have different adapters")
    folder = cases[args.fixtures[0]].case / "adapter"
    models = {}
    for precision, transformer in zip(dtypes, transformers, strict=True):
        weights = contract.weights_record(dict(transformer.named_parameters()))
        adapter = recorder.attach_adapter(transformer, folder).cuda()
        models[precision] = transformer, adapter, weights
    for case in cases.values():
        started, condition = perf_counter(), case.manifest["condition_sha256"]
        torch.cuda.reset_peak_memory_stats()
        kernels = measure_case(
            args.set,
            case.layout,
            case.trajectory,
            condition,
            models,
            *adapters,
            blocks=not args.without_blocks,
            identity=identity,
            sources=sources,
        )
        for result in kernels.values():
            for key, run in result["runs"].items():
                contract.check_run(key, run, condition)
        recorder.write_result(
            args.out,
            case.layout,
            "kernels",
            started,
            stored=False,
            condition_sha256=condition,
            kernels=kernels,
        )


def check_kernel_runs(metrics: Mapping[str, Any], case: contract.NativeInputs, kernel: str) -> None:
    """The runs are repeats with ``kernel``, on the card and with the weights of the case."""
    contract.check_metrics(metrics, case.layout, case.manifest["condition_sha256"])
    published = next(iter(case.metrics()["processes"].values()))["runs"]
    for process in metrics["processes"].values():
        for key, run in process["runs"].items():
            for name in ("identity", "weights_sha256", "adapter_sha256"):
                if run[name] != published[key][name]:
                    raise ValueError(f"{case.layout.case_id} {kernel} {key}: another {name}")
            expected = kernel if key.startswith("diffusers_bf16") else "efficient"
            found = {call["backend"] for call in run["kernels"].values() if call}
            if found != {expected}:
                raise ValueError(f"{case.layout.case_id} {kernel} {key}: ran with {found}")


def merge(args: argparse.Namespace) -> None:
    """Collect all processes of ``measure``, for each case and kernel as in ``metrics.json``."""
    result: dict[str, dict[str, Any]] = {}
    for fixture in contract.CHECKPOINTS:
        case = contract.load_native_inputs(args.set, fixture)
        name = case.layout.case_id
        parts = [
            json.loads(x.read_bytes()) for x in sorted(args.runs.glob(f"*/{name}.kernels.json"))
        ]
        result[name] = {}
        for kernel in contract.NATIVE_KERNELS:
            result[name][kernel] = metrics = {
                "schema": contract.METRICS_SCHEMA,
                "condition_sha256": case.manifest["condition_sha256"],
                "processes": {part["process_id"]: part["kernels"][kernel] for part in parts},
                "report": {},
            }
            if len(metrics["processes"]) != len(parts):
                raise ValueError(f"{name}: a process is there twice")
            check_kernel_runs(metrics, case, kernel)
    with args.out.open("x") as file:
        file.write(json.dumps({"cases": result}, indent=1, sort_keys=True) + "\n")


def largest_errors(
    runs: Iterable[tuple[str, str, Mapping[str, Mapping[str, Mapping[str, Any]]]]],
) -> dict[str, dict[str, Any]]:
    """The largest error over RMS of each tensor and kernel, and its input.

    ``runs`` has the case, the kernel and the ``errors`` of each process.
    """
    result: dict[str, dict[str, Any]] = {"base": {}, "adapter": {}}
    for case_id, kernel, errors in runs:
        for kind, positions in errors.items():
            for position, pairs in positions.items():
                place = f"{case_id}/{position.split('/pass-')[0]}"
                for name, (_, value) in pairs.items():
                    row = result[kind].setdefault(name, {})
                    if kernel not in row or value > row[kernel][0]:
                        row[kernel] = [value, place]
    return result


def b200_errors(path: Path, recipe: contract.NativeInputs) -> dict[str, dict[str, Any]]:
    """The errors of the B200, with ``None`` for each tensor that it has no data for."""
    if contract.file_sha256(path) != B200_SOURCE["sha256"]:
        raise ValueError(f"{path} is not the pinned file of the B200")
    source = json.loads(path.read_bytes())
    if source["manifest_sha256"] != contract.file_sha256(recipe.case / contract.MANIFEST):
        raise ValueError("the errors of the B200 belong to another case")
    found = largest_errors(
        (
            recipe.layout.case_id,
            kernel,
            {kind: {f"step-{step}": x for step, x in kinds[kind].items()} for kind in kinds},
        )
        for kernel, kinds in source["errors"].items()
    )
    expected = {k: set().union(*v.values()) for k, v in recipe.layout.errors.items()}
    return {
        kind: {name: found[kind].get(name) for name in names | found[kind].keys()}
        for kind, names in expected.items()
    }


def join(args: argparse.Namespace) -> None:
    """Write the largest errors of both cards; ``build_limits`` takes the limits from them."""
    cases = {name: contract.load_native_inputs(args.set, name) for name in contract.CHECKPOINTS}
    source = json.loads(args.errors.read_bytes())["cases"]
    published, runs = {}, []
    for case in cases.values():
        name, metrics = case.layout.case_id, case.metrics()
        published[name] = case.manifest["files"][contract.METRICS]["sha256"]
        runs += [(name, "flash", process["errors"]) for process in metrics["processes"].values()]
        identity = next(iter(metrics["processes"].values()))["runs"]["diffusers_bf16"]["identity"]
        for kernel in contract.NATIVE_KERNELS:
            check_kernel_runs(source[name][kernel], case, kernel)
            processes = source[name][kernel]["processes"].values()
            runs += [(name, kernel, process["errors"]) for process in processes]
    sources = [{"file": f"{name}/metrics.json", "sha256": x} for name, x in published.items()]
    sources += [{"file": args.errors.name, "sha256": contract.file_sha256(args.errors)}]
    errors = {
        "schema": joined.SCHEMA,
        "cases": published,
        "cards": {
            identity["gpu"]: {"identity": identity, "sources": sources, **largest_errors(runs)},
            B200_IDENTITY["gpu"]: {
                "identity": B200_IDENTITY,
                "sources": [B200_SOURCE],
                **b200_errors(args.b200, cases["vace-recipe"]),
            },
        },
    }
    joined.check_kernel_errors(errors)
    args.out.write_bytes(joined.kernel_errors_json(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for function, names in (
        (measure, ("--model", "--set", "--out")),
        (merge, ("--set", "--runs", "--out")),
        (join, ("--set", "--errors", "--b200", "--out")),
    ):
        command = commands.add_parser(function.__name__, help=function.__doc__)
        command.set_defaults(function=function)
        for name in names:
            command.add_argument(name, type=Path, required=True)
        if function is measure:
            fixtures = recorder.FIXTURES
            command.add_argument("--fixtures", nargs="+", choices=fixtures, default=fixtures)
            text = "velocity and hints only, for the published set or another card"
            command.add_argument("--without-blocks", action="store_true", help=text)
    args = parser.parse_args()
    with torch.no_grad():
        args.function(args)


if __name__ == "__main__":
    main()
