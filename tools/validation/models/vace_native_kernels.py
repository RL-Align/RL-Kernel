# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Errors of native BF16 with each attention kernel of torch, on the recorded inputs of Wan VACE."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from rl_engine.validation.common.native_limits import Errors, pair_errors
from rl_engine.validation.models import vace_native_inputs as contract
from rl_engine.validation.models.native_reference import environment
from tools.validation.models import vace_native_inputs as recorder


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
    **fields: Any,
) -> dict[str, dict[str, Any]]:
    """For each kernel, the ``runs`` and ``errors`` of one process as in ``metrics.json``.

    ``models`` holds transformer, adapter model and ``weights_record`` of ``bf16`` and ``fp32``.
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
        for kernel, arm in natives.items() if layout.block_steps else ():
            arms = arm, fp32
            blocks = recorder.measure_blocks(root, layout, condition, arms, False, kernel=kernel)
            result[kernel]["errors"][kind] |= blocks["errors"]
            for own in arms:
                key = f"{own.name}/blocks"
                result[kernel]["runs"][key] = record(
                    own,
                    key,
                    kernels=blocks["kernels"][own.name],
                    block_inputs=blocks["block_inputs"][own.name],
                )
    return result


def measure(args: argparse.Namespace) -> None:
    """Measure every kernel in one process; ``join`` needs two processes of each fixture."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("measure", help=measure.__doc__)
    command.set_defaults(function=measure)
    for name in ("--model", "--set", "--out"):
        command.add_argument(name, type=Path, required=True)
    fixtures = recorder.FIXTURES
    command.add_argument("--fixtures", nargs="+", choices=fixtures, default=fixtures)
    args = parser.parse_args()
    with torch.no_grad():
        args.function(args)


if __name__ == "__main__":
    main()
