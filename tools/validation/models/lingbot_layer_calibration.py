# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RLinf for one layer of each tower, the velocity and the value, RFC #1539 row 04 (b).

``record`` turns the rollouts of ``lingbot_native_runs.py`` into inputs. ``run`` computes them in
the precision of RLinf and in FP32 and writes the limits. ``time`` times each layer.
"""

import argparse
import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any
from unittest.mock import patch

import torch
from lingbotvla.ops import fused_moe
from rlinf.models.embodiment.lingbotvlav2 import lingbotvlav2_action_model as rlinf_model
from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_action_model import LingbotVLAV2ActionModel
from safetensors.torch import load_file, save_file

from rl_engine.models.lingbot_vla2.checkpoint_identity import (
    verify_qwen_snapshot,
    verify_snapshot,
    verify_support_files,
)
from rl_engine.validation.common.native_limits import calibrate
from tools.validation.models.lingbot_native_runs import (
    ROUNDS,
    ROUTES,
    environment,
    load_config,
    load_model,
    make_batch,
    make_micro_batch,
    measure_calls,
    replay,
    score_loss,
    tap_operators,
)

VISION_LAYER, LANGUAGE_LAYER = 12, 18
TOWERS = "vision", "prefix", "expert"
# One sample each, with other images and noise. The four instructions come twice.
INPUTS = 8
Tensors = dict[str, torch.Tensor]


def tower_blocks(model: LingbotVLAV2ActionModel) -> dict[str, Any]:
    towers: Any = model.vla_model.model.qwenvl_with_expert
    return {
        "vision": towers.qwenvl.model.visual.blocks[VISION_LAYER],
        "prefix": towers.qwenvl.model.language_model.layers[LANGUAGE_LAYER],
        "expert": towers.qwen_expert.model.layers[LANGUAGE_LAYER],
    }


def record_input(
    model: LingbotVLAV2ActionModel, index: int, batch: Tensors, rollout: Tensors, algorithm: Any
) -> Tensors:
    """What the three layers get, and the gradient of the loss at the output of the expert layer."""
    layers = tower_blocks(model)
    towers: Any = model.vla_model.model.qwenvl_with_expert
    recorded: Tensors = {}
    outputs: list[torch.Tensor] = []
    forward = towers.forward

    def on_vision(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        recorded["vision.hidden"] = args[0]
        recorded["vision.offsets"] = kwargs["cu_seqlens"]
        recorded["vision.length"] = torch.tensor(kwargs["max_seqlen"])
        recorded["vision.cos"], recorded["vision.sin"] = kwargs["position_embeddings"]

    def on_language(
        tower: str, module: torch.nn.Module, args: tuple, kwargs: dict, output: Any
    ) -> None:
        if kwargs.get("output_atten"):
            recorded[f"{tower}.hidden"] = args[0]
            if tower == "expert":
                outputs.append(output[0])

    def store_call(**kwargs: Any) -> Any:
        tower = "prefix" if kwargs["past_key_values"] is None else "expert"
        recorded[f"{tower}.mask"] = kwargs["attention_mask"]
        recorded[f"{tower}.positions"] = kwargs["position_ids"]
        if tower == "expert":
            cache = kwargs["past_key_values"][LANGUAGE_LAYER]
            recorded["expert.keys"], recorded["expert.values"] = cache.values()
            recorded["expert.condition"] = kwargs["ada_cond"]
        return forward(**kwargs)

    with (
        patch.object(towers, "forward", store_call),
        layers["vision"].register_forward_pre_hook(on_vision, with_kwargs=True),
        layers["prefix"].register_forward_hook(partial(on_language, "prefix"), with_kwargs=True),
        layers["expert"].register_forward_hook(partial(on_language, "expert"), with_kwargs=True),
    ):
        micro_batch = make_micro_batch(model, batch, rollout, slice(index, index + 1))
        loss = score_loss(model, micro_batch, algorithm)
    recorded["expert.grad"] = torch.autograd.grad(loss, outputs)[0]
    recorded |= {f"model.{name}": x for name, x in micro_batch["forward_inputs"].items()}
    return {name: x.detach().cpu().contiguous() for name, x in recorded.items()}


def run_language(
    model: LingbotVLAV2ActionModel, layer: torch.nn.Module, given: Tensors
) -> torch.Tensor:
    """One pass of the loop over the layers in ``QwenvlWithExpertV2Model.forward``."""
    towers: Any = model.vla_model.model.qwenvl_with_expert
    hidden = given["hidden"]
    condition = {"ada_cond": given["condition"]} if "condition" in given else {}
    query, key, value = (x.float() for x in layer(hidden, compute_kqv=True, **condition))
    query, key = towers.apply_mrope(query, key, given["positions"])
    if "keys" in given:
        key = torch.cat([given["keys"], key], 1)
        value = torch.cat([given["values"], value], 1)
    attention = towers.attention_interface(query, key, value, given["mask"])
    output = layer(hidden, attention, 0, hidden.shape[1], output_atten=True, **condition)
    return output[0] if isinstance(output, tuple) else output


def run_block(model: LingbotVLAV2ActionModel, tower: str, inputs: Tensors) -> Tensors:
    """The output in the precision of the model, and all gradients of the expert layer.

    Of the three towers the recipe trains only the expert, without its routers.
    """
    layer = tower_blocks(model)[tower]
    dtype = next(layer.parameters()).dtype
    prefix = f"{tower}."
    given = {name.removeprefix(prefix): x for name, x in inputs.items() if name.startswith(prefix)}
    converted = "hidden", "cos", "sin", "condition", "grad"
    given |= {name: given[name].to(dtype) for name in converted if name in given}
    if tower == "vision":
        with torch.no_grad():
            output = layer(
                given["hidden"],
                cu_seqlens=given["offsets"],
                position_embeddings=(given["cos"], given["sin"]),
                max_seqlen=int(given["length"]),
            )
        return {"vision.output": output}
    if tower == "prefix":
        with torch.no_grad():
            return {"prefix.output": run_language(model, layer, given)}
    leaves = {name: given[name].detach().requires_grad_() for name in ("hidden", "condition")}
    output = run_language(model, layer, given | leaves)
    leaves |= {name: x for name, x in layer.named_parameters() if x.requires_grad}
    grads = torch.autograd.grad(output, list(leaves.values()), given["grad"])
    return {"expert.output": output} | {
        f"expert.grad.{name}": grad for name, grad in zip(leaves, grads)
    }


def expert_output(
    *,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor,
    fc1_2_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    **_: Any,
) -> torch.Tensor:
    """``fused_moe_forward`` without its casts to BF16.

    As there, every expert computes its rows in one product, and the four routes of a token are
    added last, forward and backward.
    """
    linear = torch.nn.functional.linear
    routed = torch.stack([hidden_states] * 4, 1).flatten(0, 1)
    weights = routing_weights.reshape(-1, 1)
    experts = selected_experts.flatten()
    rows, parts = [], []
    for expert in experts.unique().tolist():
        rows.append((experts == expert).nonzero()[:, 0])
        inputs = routed[rows[-1]]
        gate = torch.nn.functional.silu(linear(inputs, fc1_1_weight[expert]))
        product = gate * linear(inputs, fc1_2_weight[expert]) * weights[rows[-1]]
        parts.append(linear(product, fc2_weight[expert]))
    outputs = torch.cat(parts)[torch.cat(rows).argsort()].unflatten(0, (-1, 4))
    first, second, third, fourth = outputs.unbind(1)
    return first + second + third + fourth


@contextmanager
def run_in_fp32(choices: Iterable[torch.Tensor]) -> Iterator[None]:
    """The places where RLinf names BF16, and routers that take the experts of the BF16 run."""
    remaining = iter(choices)

    def choose(scores: torch.Tensor, count: int, dim: int) -> tuple[None, torch.Tensor]:
        return None, next(remaining).to(scores.device)

    with (
        patch.object(rlinf_model, "_COMPUTE_DTYPE", torch.float32),
        patch.object(fused_moe, "fused_moe_forward", expert_output),
        patch.object(torch, "topk", choose),
    ):
        yield


def run_input(model: LingbotVLAV2ActionModel, inputs: Tensors) -> Tensors:
    """Every boundary, the gradients, the velocity, the value and the expert choices."""
    found: Tensors = {}

    def store(operator: str, value: torch.Tensor) -> torch.Tensor:
        name = re.sub(
            r"^.*(blocks|layers)\.\d+|^.*(?=\.(m?rope|rotary_emb|attention$))", tower, operator
        )
        # A copy, because RLinf adds the residual in place.
        found[name] = value.detach().cpu()
        return value

    def store_input(name: str, module: torch.nn.Module, args: tuple) -> None:
        store(name, args[0])

    with tap_operators(model, store):
        for tower, layer in tower_blocks(model).items():
            # The second norm reads the sum of the input and the attention.
            if tower == "vision":
                readers = {"attention_sum": layer.norm2}
            else:
                readers = {
                    "attention_sum": layer.post_attention_layernorm,
                    "rounded_attention": layer.self_attn.o_proj,
                }
            with ExitStack() as hooks:
                for name, module in readers.items():
                    hook = partial(store_input, f"{tower}.{name}")
                    hooks.enter_context(module.register_forward_pre_hook(hook))
                found |= run_block(model, tower, inputs)
    prefix = "model."
    batch = {name.removeprefix(prefix): x for name, x in inputs.items() if name.startswith(prefix)}
    velocity_fn = model._velocity

    def round_latent(latent: torch.Tensor, *args: Any) -> torch.Tensor:
        # RLinf rounds the latent to BF16, so FP32 gets the rounded values too.
        return velocity_fn(latent.bfloat16(), *args)

    with patch.object(model, "_velocity", round_latent):
        scores = replay(model, batch, batch, 1)
    found |= {name: scores[name] for name in ("velocity", "values")}
    found |= {name: scores[name][0] for name in ROUTES}
    return {name: x.cpu().contiguous() for name, x in found.items()}


def load_inputs(folder: Path, index: int) -> Tensors:
    """On the GPU, but the length of a sequence stays where Python reads it without waiting."""
    inputs = load_file(folder / f"{index}-inputs.safetensors")
    return {name: x if name == "vision.length" else x.cuda() for name, x in inputs.items()}


def record_inputs(model: LingbotVLAV2ActionModel, folder: Path, algorithm: Any) -> None:
    prefix = "1."
    records = load_file(folder / "rollouts.safetensors").items()
    rollout = {name.removeprefix(prefix): x for name, x in records if name.startswith(prefix)}
    batch = make_batch(model)
    for index in range(INPUTS):
        inputs = record_input(model, index, batch, rollout, algorithm)
        save_file(inputs, folder / f"{index}-inputs.safetensors")


def run_inputs(model: LingbotVLAV2ActionModel, folder: Path) -> None:
    """The same weight values in both precisions, and in FP32 the experts that BF16 chose.

    FP32 runs without TF32. RLinf casts to BF16 for FlashAttention, so there the vision attention
    is PyTorch's.
    """
    results: list[list[Tensors]] = [[], []]
    native = environment()
    for index in range(INPUTS):
        results[0].append(run_input(model, load_inputs(folder, index)))
    model.float()
    towers: Any = model.vla_model.model.qwenvl_with_expert
    towers.qwenvl.model.visual.config._attn_implementation = "sdpa"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    for index, found in enumerate(results[0]):
        with run_in_fp32(
            [found["expert.mlp.experts.selected_experts"], *found["selected_experts"]]
        ):
            results[1].append(run_input(model, load_inputs(folder, index)))
    for name, runs in zip(("bfloat16", "float32"), results):
        for index, found in enumerate(runs):
            save_file(found, folder / f"{index}-{name}.safetensors")
    limits, invalid = calibrate(zip(*results))
    report = {
        "bfloat16": native,
        "float32": environment(),
        "vision_layer": VISION_LAYER,
        "language_layer": LANGUAGE_LAYER,
        "limits": limits,
        "invalid": invalid,
    }
    (folder / "limits.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*.safetensors"))
    }
    (folder / "digests.json").write_text(json.dumps(digests, indent=1) + "\n")


def time_blocks(model: LingbotVLAV2ActionModel, folder: Path) -> None:
    """The forward of each layer for one input, and the backward of the expert."""
    inputs = load_inputs(folder, 0)
    elapsed = {
        tower: [
            value
            for _ in range(ROUNDS)
            for value in measure_calls(partial(run_block, model, tower, inputs))["ms"]
        ]
        for tower in TOWERS
    }
    print(json.dumps(environment() | {f"{x}_ms": median(times) for x, times in elapsed.items()}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record", "run", "time"))
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("qwen", type=Path, help="tokenizer and configuration of Qwen3-VL-4B")
    parser.add_argument("lingbot", type=Path, help="checkout of RLinf/lingbot-vla-v2 c1a56c5968d3")
    parser.add_argument("rlinf", type=Path, help="checkout of RLinf 926e01daf04e")
    parser.add_argument("folder", type=Path, help="directory of the recorded files")
    args = parser.parse_args()
    verify_snapshot(args.root)
    verify_qwen_snapshot(args.qwen)
    verify_support_files(args.lingbot)
    recipe = load_config(args.root, args.qwen, args.lingbot, args.rlinf)
    model = load_model(recipe.actor.model, torch.bfloat16)
    model.cuda()
    if args.command == "record":
        record_inputs(model, args.folder, recipe.algorithm)
    elif args.command == "run":
        run_inputs(model, args.folder)
    else:
        time_blocks(model, args.folder)


if __name__ == "__main__":
    main()
