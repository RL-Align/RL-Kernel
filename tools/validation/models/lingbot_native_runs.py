# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RLinf on ``lingbot-ppo`` with five chunk sizes, RFC #1539 row 04 (a).

Run it on one free GPU:
``python -m tools.validation.models.lingbot_native_runs ROOT QWEN LINGBOT RLINF FOLDER``.
"""

import argparse
import json
import platform
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 as flow_model
import lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla as vision_model
import torch
from omegaconf import DictConfig, OmegaConf
from rlinf.algorithms.registry import policy_loss
from rlinf.algorithms.utils import build_policy_loss_kwargs
from rlinf.hybrid_engines.fsdp import MixedPrecisionPolicy
from rlinf.hybrid_engines.fsdp.optim import build_adamw
from rlinf.hybrid_engines.fsdp.utils import (
    apply_fsdp2_to_model,
    clip_grad_by_total_norm_,
    get_grad_norm,
)
from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_action_model import LingbotVLAV2ActionModel
from rlinf.models.embodiment.lingbotvlav2.utils import sample_with_one_sde_step
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import OffloadPolicy

from rl_engine.models.lingbot_vla2.checkpoint_identity import (
    FIXTURES,
    RELEASE,
    make_value_head,
    verify_qwen_snapshot,
    verify_snapshot,
    verify_support_files,
)
from rl_engine.validation.common.batch_invariance import bits_equal
from rl_engine.validation.operators.accelerator import describe

PACKAGES = ("torch", "transformers", "flash-attn", "triton")
CHUNK_SIZES = (1, 2, 4, 8, 16)
SAMPLES = 16
WARMUP_CALLS, TIMED_CALLS, ROUNDS = 5, 20, 3
CONFIG_DIR = "examples/embodiment/config"
ROUTES = "selected_experts", "routing_weights"
Batch = dict[str, torch.Tensor]
Record = dict[str, torch.Tensor]


def load_config(root: Path, qwen: Path, lingbot: Path, rlinf: Path) -> DictConfig:
    recipe = OmegaConf.load(rlinf / CONFIG_DIR / "robotwin_click_bell_ppo_lingbotvlav2.yaml")
    recipe.actor.model = OmegaConf.merge(
        OmegaConf.load(rlinf / CONFIG_DIR / "model/lingbotvlav2.yaml"), recipe.actor.model
    )
    recipe.actor.model.merge_with(
        {
            "model_path": str(root / RELEASE["subdir"]),
            "tokenizer_path": str(qwen),
            "lingbotvlav2": {
                "training_config_path": str(root / "lingbotvla_cli.yaml"),
                "robot_config_path": str(lingbot / "configs/robot_configs/robotwin.yaml"),
                "stats_path": str(lingbot / "assets/norm_stats/robotwin.json"),
            },
        }
    )
    return recipe


def load_model(config: DictConfig, dtype: torch.dtype) -> LingbotVLAV2ActionModel:
    """RLinf's policy with the value head of row 01."""
    model = LingbotVLAV2ActionModel(config, dtype)
    weights = {name.removeprefix("value_head."): x for name, x in make_value_head().items()}
    model.value_head.load_state_dict(weights)
    # Decoding the robot commands is not part of a prediction.
    model.transform.unapply = lambda item: {"action": item["actions"][:, : config.action_dim]}
    return model.eval()


def shard_trainer(model: LingbotVLAV2ActionModel, config: DictConfig) -> LingbotVLAV2ActionModel:
    """RLinf's FSDP2 wrapper on one GPU: FP32 weights that compute in BF16."""
    precision = config.mixed_precision
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=precision.cast_forward_inputs,
    )
    mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("fsdp",))
    model.gradient_checkpointing_enable()
    return apply_fsdp2_to_model(
        model.cuda(), config, mesh, policy, OffloadPolicy(), config.reshard_after_forward
    )


def make_batch(model: LingbotVLAV2ActionModel) -> Batch:
    """RLinf's inputs for 16 samples. The first four are those of row 01, the other twelve
    repeat their prompts with images from the next seeds."""
    spec = FIXTURES["robotwin"]
    cases = [spec["cases"][index % len(spec["cases"])] for index in range(SAMPLES)]
    images = [
        torch.randint(
            256, (256, 256, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)
        )
        for seed in range(3 * SAMPLES)
    ]
    frames = torch.stack(images).unflatten(0, (SAMPLES, 3))
    batch = model.prepare_observations(
        {
            "states": torch.tensor([spec["robot_state_raw"]] * SAMPLES),
            "main_images": frames[:, 0],
            "wrist_images": frames[:, 1:],
            "task_descriptions": [case["prompt"] for case in cases],
        }
    )
    for name, pinned in (("lang_tokens", "token_ids"), ("lang_masks", "token_mask")):
        if batch[name].tolist() != [case[pinned] for case in cases]:
            raise ValueError(f"{name}: RLinf's transform does not give the tokens of row 01")
    return batch


def make_noise() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initial noise, noise of the stochastic step and its index, from the seeds of each sample."""
    first = FIXTURES["robotwin"]["cases"][0]
    shape = 2, *FIXTURES["robotwin"]["latent_shape"]
    noise, steps = [], []
    for index in range(SAMPLES):
        rng = torch.Generator().manual_seed(first["noise_seed"] + index)
        noise.append(torch.randn(shape, generator=rng))
        rng = torch.Generator().manual_seed(first["sde_step_seed"] + index)
        steps.append(torch.randint(FIXTURES["lingbot-ppo"]["num_steps"], (), generator=rng))
    initial, stochastic = torch.stack(noise, 1).cuda()
    return initial, stochastic, torch.stack(steps).cuda()


@contextmanager
def fix_draws(noise: tuple[torch.Tensor, ...], rows: slice) -> Iterator[None]:
    """RLinf draws a whole chunk at once. Here a sample keeps its noise in every chunk size."""
    initial, stochastic, steps = (x[rows] for x in noise)
    with (
        patch.object(torch, "randn", lambda *args, **kwargs: initial),
        patch.object(torch, "randn_like", lambda _: stochastic),
        patch.object(torch, "randint", lambda *args, **kwargs: steps),
    ):
        yield


@contextmanager
def watch_model(model: LingbotVLAV2ActionModel) -> Iterator[dict[str, list]]:
    """Every velocity, and the experts and weights that every router chose."""
    seen: dict[str, list] = {"velocity": [], "selected_experts": [], "routing_weights": []}

    def on_route(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        for name in ROUTES:
            seen[name].append(kwargs[name])

    flow = model.vla_model.model
    with ExitStack() as hooks:
        hooks.enter_context(
            flow.action_out_proj.register_forward_hook(
                lambda module, args, output: seen["velocity"].append(output)
            )
        )
        for layer in flow.qwenvl_with_expert.qwen_expert.model.layers:
            hooks.enter_context(
                layer.mlp.experts.register_forward_pre_hook(on_route, with_kwargs=True)
            )
        yield seen


def stack_routes(seen: dict[str, list], chunk_size: int) -> Record:
    """Velocity calls, layers, samples, tokens, four experts."""
    calls = len(seen["velocity"])
    return {
        name: torch.stack(seen[name]).unflatten(0, (calls, -1)).unflatten(2, (chunk_size, -1))
        for name in ROUTES
    }


def roll_out(model: LingbotVLAV2ActionModel, batch: Batch, noise: tuple, chunk_size: int) -> Record:
    """RLinf's rollout, with the velocity and the routes of the stochastic step."""
    model.forward_micro_batch_size = chunk_size
    parts = []
    with torch.no_grad():
        for index, chunk in enumerate(model._micro_batches(batch)):
            rows = slice(index * chunk_size, (index + 1) * chunk_size)
            with fix_draws(noise, rows), watch_model(model) as seen:
                _, result = model._sample_actions(chunk, "train")
            steps = result["forward_inputs"]["sde_steps"]
            samples = torch.arange(chunk_size)
            routes = stack_routes(seen, chunk_size)
            parts.append(
                {
                    "sde_states": result["forward_inputs"]["sde_states"],
                    "sde_steps": steps,
                    "log_probs": result["prev_logprobs"],
                    "values": result["prev_values"],
                    "velocity": torch.stack(seen["velocity"])[steps, samples],
                    # Samples, layers, tokens, four experts.
                    **{name: x[steps, :, samples] for name, x in routes.items()},
                }
            )
    return {name: torch.cat([part[name] for part in parts]).cpu() for name in parts[0]}


def replay(model: LingbotVLAV2ActionModel, batch: Batch, record: Record, chunk_size: int) -> Record:
    """RLinf's training forward of a recorded rollout, with the routes."""
    model.forward_micro_batch_size = chunk_size
    transitions = {name: record[name] for name in ("sde_states", "sde_steps")}
    with torch.no_grad(), watch_model(model) as seen:
        result = model(forward_inputs=batch | transitions)
    routes = stack_routes(seen, chunk_size)
    return {
        "log_probs": result["logprobs"].cpu(),
        "values": result["values"].cpu(),
        "velocity": torch.cat(seen["velocity"]).cpu(),
        **{name: x.transpose(1, 2).flatten(0, 1).cpu() for name, x in routes.items()},
    }


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return ((actual - reference).norm() / reference.norm()).item()


def gaps(rollout: Record, scores: Record) -> dict[str, Any]:
    """Both gap metrics of RLinf, the other differences, and which tensors have equal bits."""
    log_ratio = scores["log_probs"] - rollout["log_probs"]
    pairs = zip(rollout["velocity"], scores["velocity"])
    return {
        "logprob_gap": log_ratio.abs().mean().item(),
        "joint_logprob_gap_max": log_ratio.sum(1).abs().max().item(),
        "different_velocities": sum(not bits_equal(*pair) for pair in pairs),
        "velocity_relative_l2": relative_l2(scores["velocity"], rollout["velocity"]),
        "value_gap_max": (scores["values"] - rollout["values"]).abs().max().item(),
        "routes": route_changes(rollout, scores),
        "equal_bits": {name: bits_equal(x, rollout[name]) for name, x in scores.items()},
    }


def route_changes(rollout: Record, scores: Record) -> dict[str, Any]:
    """Tokens with another set of four experts, with the same set in another order, and with the
    same order and other weights."""
    choices, reference = scores["selected_experts"], rollout["selected_experts"]
    changed = (choices.sort(-1).values != reference.sort(-1).values).any(-1)
    moved = (choices != reference).any(-1)
    weighted = (scores["routing_weights"] != rollout["routing_weights"]).any(-1)
    return {
        "tokens": changed.numel(),
        "changed": int(changed.sum()),
        "reordered": int((moved & ~changed).sum()),
        "reweighted": int((weighted & ~moved).sum()),
        "changed_by_layer": changed.sum((0, 2)).tolist(),
    }


def compare_repeat(first: Record, second: Record) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "equal_bits": bits_equal(x, second[name]),
            "largest_difference": (x - second[name]).abs().max().item(),
        }
        for name, x in first.items()
    }


@contextmanager
def tap_operators(model: LingbotVLAV2ActionModel, tap: Callable[[str, Any], Any]) -> Iterator[None]:
    """Pass the output of every operator through ``tap``, under its path.

    Embeddings are lookups and stay out. The product of the gated units and the routes are taken
    where the next operator reads them, the attention there and in FP32 before.
    """
    towers: Any = model.vla_model.model.qwenvl_with_expert

    def tap_output(name: str, module: torch.nn.Module, args: tuple, output: Any) -> Any:
        if isinstance(output, tuple):  # the cosine and sine of the text towers
            return tuple(tap(f"{name}.{part}", x) for part, x in zip(("cos", "sin"), output))
        return tap(name, output)

    def tap_input(name: str, module: torch.nn.Module, args: tuple) -> tuple:
        return tap(name, args[0]), *args[1:]

    def tap_routes(name: str, module: torch.nn.Module, args: tuple, kwargs: dict) -> tuple:
        return args, kwargs | {key: tap(f"{name}.{key}", kwargs[key]) for key in ROUTES}

    def tap_experts(name: str, module: torch.nn.Module, args: tuple, output: tuple) -> tuple:
        parts = zip(("expert_sum", "router_logits"), output)
        return tuple(tap(f"{name}.{part}", x) for part, x in parts)

    def name_tower(queries: torch.Tensor) -> str:
        # The expert has one state token and 50 action tokens.
        return "qwen_expert" if queries.shape[1] == 51 else "qwenvl"

    rotate, attend = towers.apply_mrope, towers.attention_interface
    interpolate = towers.qwenvl.model.visual.fast_pos_embed_interpolate
    embed_time = flow_model.create_sinusoidal_pos_embedding
    rotate_vision = vision_model.apply_rotary_pos_emb_vision

    def tap_mrope(*args: Any) -> tuple[torch.Tensor, ...]:
        parts = zip(("query", "key"), rotate(*args))
        return tuple(tap(f"{name_tower(args[0])}.mrope.{part}", x) for part, x in parts)

    def tap_rope(*args: Any) -> tuple[torch.Tensor, ...]:
        parts = zip(("query", "key"), rotate_vision(*args))
        return tuple(tap(f"qwenvl.model.visual.rope.{part}", x) for part, x in parts)

    def tap_attention(*args: Any) -> torch.Tensor:
        return tap(f"{name_tower(args[0])}.attention", attend(*args))

    def tap_positions(*args: Any) -> torch.Tensor:
        return tap("qwenvl.model.visual.positions", interpolate(*args))

    def tap_time(*args: Any, **kwargs: Any) -> torch.Tensor:
        return tap("time_features", embed_time(*args, **kwargs))

    with (
        patch.object(towers, "apply_mrope", tap_mrope),
        patch.object(vision_model, "apply_rotary_pos_emb_vision", tap_rope),
        patch.object(towers, "attention_interface", tap_attention),
        patch.object(towers.qwenvl.model.visual, "fast_pos_embed_interpolate", tap_positions),
        patch.object(flow_model, "create_sinusoidal_pos_embedding", tap_time),
        ExitStack() as hooks,
    ):
        for path, module in model.named_modules():
            name = path.removeprefix("vla_model.model.").removeprefix("qwenvl_with_expert.")
            parent = name.rpartition(".")[0]
            taken = None
            if path.endswith(("self_attn.o_proj", "attn.proj")):
                taken = f"{parent}.attention"
            elif path.endswith(("mlp.down_proj", "shared_expert.down_proj")):
                taken = f"{parent}.gated_product"
            elif path == "value_head":
                taken = "value_pooling"
            if taken:
                hooks.enter_context(module.register_forward_pre_hook(partial(tap_input, taken)))
            if path.endswith("mlp.experts"):
                hooks.enter_context(
                    module.register_forward_pre_hook(partial(tap_routes, name), with_kwargs=True)
                )
                experts = model.get_submodule(path.removesuffix(".experts"))
                hooks.enter_context(experts.register_forward_hook(partial(tap_experts, parent)))
            leaf = not list(module.children()) and not isinstance(module, torch.nn.Embedding)
            if leaf or "Norm" in type(module).__name__:
                hooks.enter_context(module.register_forward_hook(partial(tap_output, name)))
        yield


def compare_operators(
    model: LingbotVLAV2ActionModel, batch: Batch, record: Record
) -> dict[int, dict[str, Any]]:
    """Every operator of the training forward in each chunk size, on the inputs of chunk size 1.

    After an operator the next one goes on from the output of chunk size 1. An operator that
    differs therefore depends on the chunk size itself. The logits of a router come after its
    experts.
    """
    transitions = {name: record[name] for name in ("sde_states", "sde_steps")}
    inputs = batch | transitions
    recorded: list[list[tuple[str, torch.Tensor]]] = []

    def store(operator: str, value: torch.Tensor) -> torch.Tensor:
        recorded[-1].append((operator, value.cpu()))
        return value

    model.forward_micro_batch_size = 1
    for index in range(SAMPLES):
        recorded.append([])
        rows = {name: x[index : index + 1] for name, x in inputs.items()}
        with torch.no_grad(), tap_operators(model, store):
            model(forward_inputs=rows)
    names = [name for name, _ in recorded[0]]

    def measure_chunks(chunk_size: int) -> dict[str, Any]:
        found: dict[str, list] = defaultdict(lambda: [0, 0, 0.0])
        first = None

        def make_tap(start: int) -> Callable:
            calls = iter(range(len(names)))

            def compare(operator: str, value: torch.Tensor) -> torch.Tensor:
                nonlocal first
                call = next(calls)
                if names[call] != operator:
                    raise RuntimeError(f"call {call} is {operator}, not {names[call]}")
                parts = [recorded[start + row][call][1] for row in range(chunk_size)]
                # The queries of the depth streams are computed once for the whole chunk.
                shared = value.numel() == parts[0].numel()
                expected = (parts[0] if shared else torch.cat(parts)).cuda().view_as(value)
                entry = found[re.sub(r"\.\d+(?=\.|$)", "", operator)]
                entry[0] += 1
                if not bits_equal(value, expected):
                    entry[1] += 1
                    if value.is_floating_point():
                        entry[2] = max(entry[2], relative_l2(value, expected))
                    first = first or operator
                return expected

            return compare

        model.forward_micro_batch_size = chunk_size
        for start in range(0, SAMPLES, chunk_size):
            rows = {name: x[start : start + chunk_size] for name, x in inputs.items()}
            with torch.no_grad(), tap_operators(model, make_tap(start)):
                model(forward_inputs=rows)
        operators = {
            name: {"calls": calls, "different": different, "relative_l2": error}
            for name, (calls, different, error) in found.items()
        }
        return {"first": first, "operators": operators}

    return {chunk_size: measure_chunks(chunk_size) for chunk_size in CHUNK_SIZES}


def make_micro_batch(
    model: LingbotVLAV2ActionModel, batch: Batch, record: Record, rows: slice
) -> dict[str, Any]:
    """A micro-batch of RLinf's trainer on the GPU. The advantages are 1 and -1 in turn."""
    inputs = batch | {name: record[name] for name in ("sde_states", "sde_steps")}
    values = record["values"][rows].cuda()
    advantages = (1.0 - 2.0 * (torch.arange(len(values), device="cuda") % 2))[:, None]
    return {
        "forward_inputs": model._device_inputs({name: x[rows] for name, x in inputs.items()}),
        "prev_logprobs": record["log_probs"][rows].cuda(),
        "prev_values": values,
        "advantages": advantages,
        "returns": values + advantages,
    }


def score_loss(
    model: LingbotVLAV2ActionModel, micro_batch: dict[str, Any], algorithm: DictConfig
) -> torch.Tensor:
    """RLinf's loss for one micro-batch in one chunk."""
    model.forward_micro_batch_size = len(micro_batch["advantages"])
    result = model(forward_inputs=micro_batch["forward_inputs"])
    settings = ("reward_type", "logprob_type", "value_clip", "huber_delta")
    kwargs = build_policy_loss_kwargs(
        task_type="embodied",
        algorithm_cfg=algorithm,
        logprobs=result["logprobs"],
        old_logprobs=micro_batch["prev_logprobs"],
        advantages=micro_batch["advantages"],
        loss_mask=None,
        single_action_dim=FIXTURES["robotwin"]["action_dim"],
        fast_path_zero_loss_mask=False,
        critic_warmup=False,
        values=result["values"],
        prev_values=micro_batch["prev_values"],
        returns=micro_batch["returns"],
        **{key: algorithm[key] for key in settings},
    )
    return policy_loss(**kwargs)[0]


def repeat_gradients(model: torch.nn.Module, train_step: Callable[[], None]) -> dict[str, float]:
    """How many gradients differ between two equal training steps, and the largest error."""
    gradients = []
    for _ in range(2):
        train_step()
        found: list[Any] = [x.grad for x in model.parameters() if x.grad is not None]
        gradients.append([x.to_local().cpu() for x in found])
        model.zero_grad()
    changed = [pair for pair in zip(*gradients) if not bits_equal(*pair)]
    return {
        "tensors": len(gradients[0]),
        "different": len(changed),
        "relative_l2": max((relative_l2(y, x) for x, y in changed), default=0.0),
    }


def make_optimizer_step(model: torch.nn.Module, config: DictConfig) -> Callable[[], None]:
    """Clipping and AdamW of the recipe. The learning rate is zero, so that the weights stay."""
    trained = [(name, x) for name, x in model.named_parameters() if x.requires_grad]
    betas = config.adam_beta1, config.adam_beta2
    groups = [
        {
            "params": [x for name, x in trained if ("value_head" in name) == critic],
            "lr": 0.0,
            "betas": betas,
        }
        for critic in (False, True)
    ]
    optimizer = build_adamw(groups, eps=config.adam_eps, weight_decay=config.weight_decay)

    def optimizer_step() -> None:
        norm = get_grad_norm(model.parameters(), dp_group=None, norm_type=2.0)
        clip_grad_by_total_norm_(
            model.parameters(), max_grad_norm=config.clip_grad, total_norm=norm
        )
        optimizer.step()

    return optimizer_step


def predict(model: LingbotVLAV2ActionModel, inputs: Batch, noise: tuple) -> object:
    """RLinf's rollout of one chunk without the transfers and the decoding of the actions."""
    initial, _, steps = noise
    context = model._prefix(inputs)
    _, states, log_probs = sample_with_one_sde_step(
        initial,
        lambda latent, time: model._velocity(latent, time, inputs, context),
        model._times(initial.device),
        model.noise_level,
        steps,
    )
    return states, model._decoded_coordinates(log_probs, inputs), model._values(context[-1])


def measure_calls(
    run: Callable[[], object], prepare: Callable[[], object] = lambda: None
) -> dict[str, Any]:
    """Milliseconds after the warm-up calls, which the peak memory leaves out too."""
    elapsed = []
    for call in range(WARMUP_CALLS + TIMED_CALLS):
        prepare()
        if call == WARMUP_CALLS:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        run()
        torch.cuda.synchronize()
        elapsed.append(1000 * (perf_counter() - start))
    return {"ms": elapsed[WARMUP_CALLS:], "peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def time_chunk_sizes(measure: Callable[[int], dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Three rounds over all chunk sizes in turn.

    The peak memory includes the weights and, only for the optimizer step, the optimizer's state.
    """
    rounds = [
        {chunk_size: measure(chunk_size) for chunk_size in CHUNK_SIZES} for _ in range(ROUNDS)
    ]
    return {
        chunk_size: {
            "median_ms": median([x for part in rounds for x in part[chunk_size]["ms"]]),
            "round_medians_ms": [median(part[chunk_size]["ms"]) for part in rounds],
            "peak_gib": max(part[chunk_size]["peak_gib"] for part in rounds),
        }
        for chunk_size in CHUNK_SIZES
    }


def environment() -> dict[str, str | None]:
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"]
    device = describe(torch.device("cuda"))
    return {
        "gpu": device.name,
        "architecture": device.arch_key,
        "driver": subprocess.check_output(query, text=True).strip(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "convolution_tf32": str(torch.backends.cudnn.allow_tf32),
        **{name: version(name) for name in PACKAGES},
    }


def run_rollout_side(
    model: LingbotVLAV2ActionModel, batch: Batch, noise: tuple
) -> tuple[dict[str, Any], dict[int, Record]]:
    """Everything that needs only the BF16 policy."""
    pairs = {
        chunk_size: [roll_out(model, batch, noise, chunk_size) for _ in range(2)]
        for chunk_size in CHUNK_SIZES
    }
    rollouts = {chunk_size: pair[0] for chunk_size, pair in pairs.items()}
    report: dict[str, Any] = {
        "rollout_repeat": {chunk_size: compare_repeat(*pair) for chunk_size, pair in pairs.items()},
        "operators": compare_operators(model, batch, rollouts[1]),
    }

    def measure_prediction(chunk_size: int) -> dict[str, Any]:
        model.forward_micro_batch_size = chunk_size
        chunks = list(model._micro_batches(model._device_inputs(batch)))
        draws = list(zip(*(x.split(chunk_size) for x in noise)))

        @torch.no_grad()
        def predict_chunks() -> None:
            for inputs, part in zip(chunks, draws):
                predict(model, inputs, part)

        return measure_calls(predict_chunks)

    report["prediction_16_samples"] = time_chunk_sizes(measure_prediction)
    return report, rollouts


def run_trainer_side(
    model: LingbotVLAV2ActionModel,
    batch: Batch,
    rollouts: Mapping[int, Record],
    recipe: DictConfig,
) -> dict[str, Any]:
    """Scores, gradients and times of the FP32 weights under FSDP2."""
    report: dict[str, Any] = {"gaps": {}, "score_repeat": {}, "gradient_repeat": {}}
    model.train()
    for rollout_size, record in rollouts.items():
        report["gaps"][rollout_size] = {}
        for chunk_size in CHUNK_SIZES:
            first, second = (replay(model, batch, record, chunk_size) for _ in range(2))
            report["gaps"][rollout_size][chunk_size] = gaps(record, first)
            pair = f"{rollout_size}, {chunk_size}"
            report["score_repeat"][pair] = compare_repeat(first, second)

    def make_train_step(chunk_size: int) -> Callable[[], None]:
        micro_batch = make_micro_batch(model, batch, rollouts[chunk_size], slice(chunk_size))
        return lambda: score_loss(model, micro_batch, recipe.algorithm).backward()

    for chunk_size in CHUNK_SIZES:
        report["gradient_repeat"][chunk_size] = repeat_gradients(model, make_train_step(chunk_size))
    report["training_step"] = time_chunk_sizes(
        lambda chunk_size: measure_calls(make_train_step(chunk_size), model.zero_grad)
    )
    model.zero_grad()
    make_train_step(1)()
    trained: list[Any] = [x for x in model.parameters() if x.grad is not None]
    gradients = [x.grad.to_local().cpu() for x in trained]

    def restore_gradients() -> None:
        # Clipping changes them in place.
        for x, gradient in zip(trained, gradients):
            x.grad.to_local().copy_(gradient)

    timed = measure_calls(make_optimizer_step(model, recipe.actor.optim), restore_gradients)
    report["optimizer_step"] = {"median_ms": median(timed["ms"]), "peak_gib": timed["peak_gib"]}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("qwen", type=Path, help="tokenizer and configuration of Qwen3-VL-4B")
    parser.add_argument("lingbot", type=Path, help="checkout of RLinf/lingbot-vla-v2 c1a56c5968d3")
    parser.add_argument("rlinf", type=Path, help="checkout of RLinf 926e01daf04e")
    parser.add_argument("folder", type=Path, help="new directory for the results")
    args = parser.parse_args()
    verify_snapshot(args.root)
    verify_qwen_snapshot(args.qwen)
    verify_support_files(args.lingbot)
    args.folder.mkdir(parents=True)
    recipe = load_config(args.root, args.qwen, args.lingbot, args.rlinf)
    policy = load_model(recipe.actor.model, torch.bfloat16)
    batch, noise = make_batch(policy), make_noise()
    report, rollouts = run_rollout_side(policy.cuda(), batch, noise)
    report["environment"] = environment()
    records = {
        f"{chunk_size}.{key}": x for chunk_size, part in rollouts.items() for key, x in part.items()
    }
    records["times"] = policy._times(torch.device("cuda")).cpu()
    save_file(records, args.folder / "rollouts.safetensors")
    result = args.folder / "native_runs.json"
    result.write_text(json.dumps(report, indent=1) + "\n")
    del policy
    torch.cuda.empty_cache()
    defaults = OmegaConf.load(args.rlinf / CONFIG_DIR / "hybrid_engines/fsdp.yaml")
    settings = OmegaConf.merge(defaults, recipe.actor.fsdp_config)
    torch.distributed.init_process_group(store=torch.distributed.HashStore(), rank=0, world_size=1)
    trainer = shard_trainer(load_model(recipe.actor.model, torch.float32), settings)
    report |= run_trainer_side(trainer, batch, rollouts, recipe)
    result.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
