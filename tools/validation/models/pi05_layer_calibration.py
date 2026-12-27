# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RLinf for one layer of each tower, the velocity and the value, RFC #1538 row 04 (b).

``record`` turns the rollouts of ``pi05_native_runs.py`` into inputs. ``run`` computes them in the
precision of RLinf and in FP32 and writes the limits. ``time`` times each layer.
"""

import argparse
import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

import torch
from rlinf.models.embodiment.openpi.tasks import rl
from safetensors.torch import load_file, save_file

from rl_engine.models.pi05.checkpoint_identity import verify_snapshot
from rl_engine.validation.common.native_limits import calibrate
from tools.validation.models.pi05_native_runs import (
    ROUNDS,
    STEPS,
    environment,
    load_rlinf,
    measure_calls,
    on_gpu,
    score,
    tap_rlinf,
)

VISION_LAYER, LANGUAGE_LAYER = 13, 9
TOWERS = "vision", "prefix", "expert"
INPUTS = 6
# With one row the FP32 layers of RLinf do not use TF32, which they do in training.
INPUT_ROWS = 2
Tensors = dict[str, torch.Tensor]


def input_rows(index: int) -> range:
    return range(INPUT_ROWS * index, INPUT_ROWS * (index + 1))


def score_input(model: rl.Pi0RL, index: int, step: int, chains: torch.Tensor) -> Tensors:
    """The training forward for one input. ``chains`` has only its own samples."""
    return score(model, input_rows(index), step, chains.repeat(index + 1, 1, 1, 1))


def record_input(model: rl.Pi0RL, index: int, step: int, chains: torch.Tensor) -> Tensors:
    """What the three layers get, and the gradient of the loss at the output of the expert."""
    recorded = {"index": torch.tensor(index), "step": torch.tensor(step), "chains": chains}

    def on_vision(module: torch.nn.Module, args: tuple) -> None:
        recorded["vision.hidden"] = args[0]

    def on_language(module: torch.nn.Module, args: tuple, output: tuple) -> None:
        hidden, cache, positions, mask, conditions, *_ = args
        tower = TOWERS[1:].index("prefix" if cache is None else "expert")
        name = TOWERS[1 + tower]
        recorded[f"{name}.hidden"] = hidden[tower]
        recorded[f"{name}.positions"], recorded[f"{name}.mask"] = positions, mask
        if cache is not None:
            recorded["expert.keys"], recorded["expert.values"] = cache
            recorded["expert.condition"] = conditions[tower]
            outputs.append(output[0][tower])

    outputs: list[torch.Tensor] = []
    hooks = (
        model.img.encoder.layers[VISION_LAYER].register_forward_pre_hook(on_vision),
        model.llm.layers[LANGUAGE_LAYER].register_forward_hook(on_language),
    )
    log_probs = score_input(model, index, step, chains)["log_probs"]
    for hook in hooks:
        hook.remove()
    recorded["expert.grad"] = torch.autograd.grad(log_probs.mean(), outputs)[0]
    return {name: x.detach().cpu().contiguous() for name, x in recorded.items()}


def run_layer(model: rl.Pi0RL, tower: str, inputs: Tensors) -> Tensors:
    """The layer in the precision of the model, and all gradients of the expert.

    The recipe trains only the expert. The input hook of ``tap_rlinf`` does not see the output of
    the vision layer, so it is returned here.
    """
    prefix = f"{tower}."
    dtype = model.embed_dtype
    given = {name.removeprefix(prefix): x for name, x in inputs.items() if name.startswith(prefix)}
    hidden = given["hidden"].to(dtype)
    if tower == "vision":
        with torch.no_grad():
            output = model.img.encoder.layers[VISION_LAYER](hidden)
        return {"vision_residual.2": output}
    layer, call = model.llm.layers[LANGUAGE_LAYER], (given["positions"], given["mask"])
    if tower == "prefix":
        with torch.no_grad():
            layer([hidden, None], None, *call, [None, None])
        return {}
    leaves = {
        "hidden": hidden,
        "keys": given["keys"].to(dtype),
        "values": given["values"].to(dtype),
        "condition": given["condition"],
    }
    leaves = {name: x.detach().requires_grad_() for name, x in leaves.items()}
    cache = leaves["keys"], leaves["values"]
    (_, output), _ = layer([None, leaves["hidden"]], cache, *call, [None, leaves["condition"]])
    leaves |= {name: x for name, x in layer.named_parameters() if x.requires_grad}
    grads = torch.autograd.grad(output, list(leaves.values()), given["grad"].to(dtype))
    return {f"expert.grad.{name}": grad for name, grad in zip(leaves, grads)}


def run_input(model: rl.Pi0RL, inputs: Tensors) -> Tensors:
    """Every boundary in the order of the calls, the gradients, the velocity and the value."""
    found: Tensors = {}
    calls: Counter = Counter()

    def store(operator: str, value: torch.Tensor) -> torch.Tensor:
        found[f"{operator}.{calls[operator]}"] = value.detach().clone()
        calls[operator] += 1
        return value

    moved = {name: x.cuda() for name, x in inputs.items()}
    with tap_rlinf(model, store):
        for tower in TOWERS:
            found |= run_layer(model, tower, moved)
    with torch.no_grad():
        scores = score_input(model, int(inputs["index"]), int(inputs["step"]), moved["chains"])
    found |= {name: scores[name] for name in ("velocity", "values")}
    return {name: x.cpu().contiguous() for name, x in found.items()}


def record_inputs(model: rl.Pi0RL, folder: Path) -> None:
    """Samples with different images and instructions, and each step twice."""
    rollouts = load_file(folder / "rollouts.safetensors")
    with on_gpu(model):
        for index in range(INPUTS):
            step = STEPS[index % len(STEPS)]
            rows = input_rows(index)
            chains = rollouts[f"rlinf.{step}.chains"][rows.start : rows.stop].cuda()
            inputs = record_input(model, index, step, chains)
            save_file(inputs, folder / f"{index}-inputs.safetensors")


def run_inputs(model: rl.Pi0RL, folder: Path) -> None:
    """The same weight values in both precisions. FP32 runs without TF32."""
    paths = [folder / f"{index}-inputs.safetensors" for index in range(INPUTS)]

    def run_precision(name: str) -> list[Path]:
        written = []
        with on_gpu(model):
            for path in paths:
                written.append(path.with_name(path.name.replace("inputs", name)))
                save_file(run_input(model, load_file(path)), written[-1])
        return written

    native = run_precision("native")
    model.float()
    model.embed_dtype = model.llm.embed_dtype = model.img.dtype_mm = torch.float32
    torch.set_float32_matmul_precision("highest")
    fp32 = run_precision("fp32")
    limits, invalid = calibrate((load_file(x), load_file(y)) for x, y in zip(native, fp32))
    report: dict[str, Any] = {**environment(), "invalid": invalid, "limits": limits}
    (folder / "limits.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*.safetensors"))
    }
    (folder / "digests.json").write_text(json.dumps(digests, indent=1) + "\n")


def time_layers(model: rl.Pi0RL, folder: Path) -> None:
    """The forward of each layer for one input, and the backward of the expert."""
    inputs = load_file(folder / "0-inputs.safetensors", device="cuda")
    with on_gpu(model):
        elapsed = {
            tower: [
                value
                for _ in range(ROUNDS)
                for value in measure_calls(partial(run_layer, model, tower, inputs))
            ]
            for tower in TOWERS
        }
    print(environment() | {f"{tower}_ms": median(x) for tower, x in elapsed.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"record": record_inputs, "run": run_inputs, "time": time_layers}
    parser.add_argument("command", choices=commands)
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("rlinf", type=Path, help="checkout of RLinf 926e01daf04e")
    parser.add_argument("folder", type=Path, help="directory of the recorded files")
    args = parser.parse_args()
    verify_snapshot(args.root)
    commands[args.command](load_rlinf(args.root, args.rlinf, invariant=False), args.folder)


if __name__ == "__main__":
    main()
