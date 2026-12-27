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
from unittest.mock import patch

import torch
from omegaconf import DictConfig
from rlinf.models.embodiment.openpi.tasks import rl
from safetensors.torch import load_file, save_file

from rl_engine.models.pi05.checkpoint_identity import verify_snapshot
from rl_engine.validation.common.native_limits import calibrate
from rl_engine.validation.operators.accelerator import disable_tf32
from tools.validation.models.pi05_native_runs import (
    ROUNDS,
    STEPS,
    environment,
    load_algorithm,
    load_rlinf,
    measure_calls,
    score,
    score_loss,
    stage_model,
    tap_rlinf,
)

VISION_LAYER, LANGUAGE_LAYER = 13, 9
TOWERS = "vision", "prefix", "expert"
INPUTS = 6
# With one row the FP32 layers of RLinf do not use TF32, which they do in training.
INPUT_ROWS = 2
Tensors = dict[str, torch.Tensor]


def input_rows(index: int) -> range:
    """Every case once in the first five inputs, then other pairs."""
    start = INPUT_ROWS * index % 9
    return range(start, start + INPUT_ROWS)


def record_input(model: rl.Pi0RL, index: int, algorithm: DictConfig, rollouts: Tensors) -> Tensors:
    """What the three layers get, and the gradient of the loss at the output of the expert."""
    rows, step = input_rows(index), STEPS[index % len(STEPS)]
    recorded = {
        "index": torch.tensor(index),
        "step": torch.tensor(step),
        "chains": rollouts[f"rlinf.{step}.chains"][rows.start : rows.stop],
    }

    def on_vision(module: torch.nn.Module, args: tuple) -> None:
        # The first camera, because the last one is masked.
        recorded.setdefault("vision.hidden", args[0])

    def on_language(module: torch.nn.Module, args: tuple, output: tuple) -> None:
        hidden, cache, positions, mask, conditions, *_ = args
        expert_index = 0 if cache is None else 1
        tower = ("prefix", "expert")[expert_index]
        recorded[f"{tower}.hidden"] = hidden[expert_index]
        recorded[f"{tower}.positions"], recorded[f"{tower}.mask"] = positions, mask
        if cache is not None:
            recorded["expert.keys"], recorded["expert.values"] = cache
            recorded["expert.condition"] = conditions[expert_index]
            outputs.append(output[0][expert_index])

    outputs: list[torch.Tensor] = []
    hooks = (
        model.img.encoder.layers[VISION_LAYER].register_forward_pre_hook(on_vision),
        model.llm.layers[LANGUAGE_LAYER].register_forward_hook(on_language),
    )
    loss = score_loss(model, rows, step, algorithm, rollouts, "rlinf")
    for hook in hooks:
        hook.remove()
    recorded["expert.grad"] = torch.autograd.grad(loss, outputs)[0]
    return {name: x.detach().cpu().contiguous() for name, x in recorded.items()}


def run_block(model: rl.Pi0RL, tower: str, inputs: Tensors) -> Tensors:
    """The layer in the precision of the model, and all gradients of the expert.

    Of the three towers the recipe trains only the expert.
    """
    prefix = f"{tower}."
    dtype = model.embed_dtype
    given = {name.removeprefix(prefix): x for name, x in inputs.items() if name.startswith(prefix)}
    hidden = given["hidden"].to(dtype)
    if tower == "vision":
        with torch.no_grad():
            output = model.img.encoder.layers[VISION_LAYER](hidden)
        return {"vision_output": output}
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


def attention_parts(attention: torch.nn.MultiheadAttention, x: torch.Tensor) -> Tensors:
    """What PyTorch's fused kernel computes before the output projection, with equal bits."""
    linear, attend = torch.nn.functional.linear, torch.nn.functional.scaled_dot_product_attention
    query, key, value = linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, -1)
    parts = {"vision_q_proj.0": query, "vision_k_proj.0": key, "vision_v_proj.0": value}
    heads = [y.unflatten(2, (attention.num_heads, -1)).transpose(1, 2) for y in parts.values()]
    return parts | {"vision_attention.0": attend(*heads).transpose(1, 2).flatten(2)}


def run_input(model: rl.Pi0RL, inputs: Tensors) -> Tensors:
    """Every boundary in the order of the calls, the gradients, the velocity and the value."""
    found: Tensors = {}
    calls: Counter = Counter()

    def store(operator: str, value: torch.Tensor) -> torch.Tensor:
        found[f"{operator}.{calls[operator]}"] = value.detach().cpu()
        calls[operator] += 1
        return value

    with tap_rlinf(model, store), patch.object(torch.backends.mha, "_is_fastpath_enabled", True):
        for tower in TOWERS:
            found |= run_block(model, tower, inputs)
    rows, step = input_rows(int(inputs["index"])), int(inputs["step"])
    with torch.no_grad():
        attention = model.img.encoder.layers[VISION_LAYER].attn
        found |= attention_parts(attention, found["vision_norm.0"].cuda())
        scores = score(model, rows, step, inputs["chains"])
    found |= {name: scores[name] for name in ("velocity", "values")}
    return {name: x.cpu().contiguous() for name, x in found.items()}


def record_inputs(model: rl.Pi0RL, args: argparse.Namespace) -> None:
    """Samples with different images and instructions, and each step twice."""
    rollouts = load_file(args.folder / "rollouts.safetensors")
    algorithm = load_algorithm(args.rlinf)
    with stage_model(model):
        for index in range(INPUTS):
            inputs = record_input(model, index, algorithm, rollouts)
            save_file(inputs, args.folder / f"{index}-inputs.safetensors")


def run_inputs(model: rl.Pi0RL, args: argparse.Namespace) -> None:
    """The same weight values in both precisions. FP32 runs without TF32."""
    folder = args.folder
    paths = [folder / f"{index}-inputs.safetensors" for index in range(INPUTS)]

    def run_precision(name: str) -> list[Path]:
        written = []
        with stage_model(model):
            for path in paths:
                written.append(path.with_name(path.name.replace("inputs", name)))
                save_file(run_input(model, load_file(path, device="cuda")), written[-1])
        return written

    native = run_precision("native")
    model.float()
    model.embed_dtype = model.llm.embed_dtype = model.img.dtype_mm = torch.float32
    disable_tf32("cuda")
    fp32 = run_precision("fp32")
    limits, invalid = calibrate((load_file(x), load_file(y)) for x, y in zip(native, fp32))
    # As strings, because JSON has no infinity.
    report: dict[str, Any] = {**environment(), "limits": limits}
    report["invalid"] = {name: [str(x) for x in errors] for name, errors in invalid.items()}
    (folder / "limits.json").write_text(json.dumps(report, indent=1) + "\n")
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*.safetensors"))
    }
    (folder / "digests.json").write_text(json.dumps(digests, indent=1) + "\n")


def time_blocks(model: rl.Pi0RL, args: argparse.Namespace) -> None:
    """The forward of each layer for one input, and the backward of the expert."""
    inputs = load_file(args.folder / "0-inputs.safetensors", device="cuda")
    with stage_model(model):
        elapsed = {
            tower: [
                value
                for _ in range(ROUNDS)
                for value in measure_calls(partial(run_block, model, tower, inputs))
            ]
            for tower in TOWERS
        }
    print(environment() | {f"{tower}_ms": median(x) for tower, x in elapsed.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"record": record_inputs, "run": run_inputs, "time": time_blocks}
    parser.add_argument("command", choices=commands)
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("rlinf", type=Path, help="checkout of RLinf 926e01daf04e")
    parser.add_argument("folder", type=Path, help="directory of the recorded files")
    args = parser.parse_args()
    verify_snapshot(args.root)
    commands[args.command](load_rlinf(args.root, args.rlinf, invariant=False), args)


if __name__ == "__main__":
    main()
