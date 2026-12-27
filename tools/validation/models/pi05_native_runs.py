# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unmodified RLinf and vLLM-Omni on ``pi05-spatial``, RFC #1538 row 04 (a).

Run it on one free GPU: ``python -m tools.validation.models.pi05_native_runs ROOT RLINF FOLDER``.
"""

import argparse
import json
import platform
import subprocess
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import rlinf.models.embodiment.openpi as rlinf
import rlinf.models.embodiment.openpi.pi0 as rlinf_model
import torch
import vllm_omni.diffusion.models.pi.common.backbone as engine_prefix
import vllm_omni.diffusion.models.pi.common.flow_matching as engine_flow
import vllm_omni.diffusion.models.pi.pi05.modeling_pi05 as engine_model
from omegaconf import DictConfig, OmegaConf
from rlinf.algorithms.registry import policy_loss
from rlinf.algorithms.utils import build_policy_loss_kwargs
from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.model import Observation
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.tasks import rl
from safetensors.torch import load_file, save_file
from vllm_omni.diffusion.models.pi.common.inference_dtype import apply_pi_inference_dtype
from vllm_omni.diffusion.models.pi.pi05.config import Pi05Config

from rl_engine.models.pi05.checkpoint_identity import (
    SPATIAL,
    make_spatial_inputs,
    make_value_head,
    verify_snapshot,
)
from rl_engine.validation.common.batch_invariance import bits_equal
from rl_engine.validation.operators.accelerator import describe

PACKAGES = ("torch", "vllm", "vllm-omni", "transformers", "triton")
STEPS = range(SPATIAL["num_steps"])
SAMPLES, ROLLOUT_BATCH, TRAIN_BATCH = 128, 64, 128
PREDICTION_BATCHES = 1, ROLLOUT_BATCH
WARMUP_CALLS, TIMED_CALLS, ROUNDS = 5, 20, 3
RECIPE = "examples/embodiment/config"
PROJECTIONS = ("time_mlp_in", "time_mlp_out", "action_in_proj", "action_out_proj")
Tap = Callable[[str, torch.Tensor], torch.Tensor]
FIXTURE = make_spatial_inputs()


def load_rlinf(root: Path, source: Path, invariant: bool) -> rl.Pi0RL:
    """The model of the recipe with its own loader, and the value head of row 01."""
    config = OmegaConf.merge(
        OmegaConf.load(source / RECIPE / "model/pi0_5.yaml"),
        OmegaConf.load(source / RECIPE / "libero_spatial_ppo_openpi_pi05.yaml").actor.model,
        {"model_path": str(root)},
        {"openpi": {"batch_invariant_ops": invariant, "action_horizon": SPATIAL["action_horizon"]}},
    )
    # The inputs are ready for the model, so the tokenizer and the statistics are not needed.
    with patch.object(rlinf, "_install_transforms"):
        model = rlinf.get_model(config).eval()
    model.decode_actions = lambda actions, *args, **kwargs: actions
    model.load_state_dict(make_value_head(), strict=False)
    return model


def load_algorithm(source: Path) -> DictConfig:
    return OmegaConf.merge(
        OmegaConf.load(source / RECIPE / "algorithm/ppo.yaml"),
        OmegaConf.load(source / RECIPE / "libero_spatial_ppo_openpi_pi05.yaml").algorithm,
    )


def load_engine(root: Path, dtype: torch.dtype) -> engine_model.Pi05ForActionPrediction:
    """The class of the engine, loaded as its pipeline does, which needs a ``config.json``."""
    horizon = SPATIAL["action_horizon"]
    config = Pi05Config.from_model_config({"chunk_size": horizon, "n_action_steps": horizon})
    model = engine_model.Pi05ForActionPrediction(config)
    apply_pi_inference_dtype(model, dtype)
    model.load_weights(load_file(root / "model.safetensors").items())
    return model.eval()


@contextmanager
def stage_model(model: torch.nn.Module) -> Iterator[None]:
    """One model at a time is on the GPU, with fresh compiled functions.

    RLinf's compiled rotation falls back to eager after eight kinds of inputs, with other bits.
    """
    torch.compiler.reset()
    model.cuda()
    try:
        yield
    finally:
        model.cpu()
        torch.cuda.empty_cache()


@lru_cache(maxsize=1)
def make_observation(rows: range) -> Observation:
    """These samples of a batch that repeats the ten cases. The timed calls reuse them."""
    cases = torch.tensor(rows) % len(SPATIAL["cases"])

    def take(value: Any) -> Any:
        if isinstance(value, dict):
            return {name: take(x) for name, x in value.items()}
        return value[cases].cuda()

    # The recipe leaves the state out of the prompt.
    state = torch.zeros(len(rows), 32, device="cuda")
    return Observation.from_dict(take(FIXTURE) | {"state": state})


def make_generator(step: int, start: int) -> torch.Generator:
    """The noise of the rollout batch that begins at sample ``start``."""
    return torch.Generator("cuda").manual_seed(SAMPLES * step + start)


@lru_cache(maxsize=1)
def make_noise(step: int, start: int) -> torch.Tensor:
    """The initial noise and the noise of each step, as RLinf draws them for this batch."""
    generator = make_generator(step, start)
    shape = ROLLOUT_BATCH, SPATIAL["action_horizon"], 32
    draws = [torch.randn(shape, generator=generator, device="cuda") for _ in range(len(STEPS) + 1)]
    return torch.stack(draws)


def sample_rlinf(model: rl.Pi0RL, rows: range, step: int) -> dict[str, torch.Tensor]:
    """The rollout of RLinf with ``step`` as the stochastic one."""
    velocities: list[torch.Tensor] = []
    hook = model.action_out_proj.register_forward_hook(lambda *args: velocities.append(args[-1]))
    generator = make_generator(step, rows.start)
    with patch.object(rl.random, "randint", lambda low, high: step):
        result = model._predict_train(
            make_observation(rows), noise=None, rng=generator, compute_values=True
        )[1]
    hook.remove()
    return {
        "chains": result["forward_inputs"]["chains"],
        "log_probs": result["prev_logprobs"],
        "values": result["prev_values"][:, 0],
        "velocity": velocities[step],
    }


def sample_engine(
    model: engine_model.Pi05ForActionPrediction, rows: range, step: int
) -> dict[str, torch.Tensor]:
    """The loop of the engine, in which RLinf's step takes the place of the Euler step."""
    observation, offset = make_observation(rows), rows.start % ROLLOUT_BATCH
    noise = make_noise(step, rows.start - offset)[:, offset : offset + len(rows)]
    chains = [noise[0]]
    result: dict[str, torch.Tensor] = {}

    def advance(sample: torch.Tensor, velocity: torch.Tensor, dt: float) -> torch.Tensor:
        index = len(chains) - 1
        mean, std = rl_sampler.sample_mean_var(
            sample,
            velocity,
            torch.full((len(sample),), index, device=sample.device),
            noise_method="flow_sde" if index == step else "flow_ode",
            noise_level=SPATIAL["noise_level"],
            num_steps=len(STEPS),
        )
        chains.append(mean + noise[index + 1] * std)
        if index == step:
            log_probs = rl_sampler.gaussian_logprob(chains[-1], mean, std)
            executed = log_probs[:, : SPATIAL["action_chunk"], : SPATIAL["action_env_dim"]]
            result.update(log_probs=executed, velocity=velocity)
        return chains[-1]

    # RLinf allows TF32 when it builds a model, the engine does not.
    torch.set_float32_matmul_precision("highest")
    with patch.object(engine_flow, "euler_step", advance):
        model.sample_actions(
            [x.permute(0, 3, 1, 2) for x in observation.images.values()],
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            noise=noise[0],
            num_steps=len(STEPS),
        )
    torch.set_float32_matmul_precision("high")
    return result | {"chains": torch.stack(chains, 1)}


def score(model: rl.Pi0RL, rows: range, step: int, chains: torch.Tensor) -> dict[str, torch.Tensor]:
    """The training forward of RLinf on the recorded chains of these samples."""
    observation = make_observation(rows)
    velocities: list[torch.Tensor] = []
    hook = model.action_out_proj.register_forward_hook(lambda *args: velocities.append(args[-1]))
    inputs = {
        "chains": chains,
        "denoise_inds": torch.full((len(chains), len(STEPS)), step, device="cuda"),
        "obs_state": observation.state,
        "tokenized_prompt": observation.tokenized_prompt,
        "tokenized_prompt_mask": observation.tokenized_prompt_mask,
        **{f"obs_image__{name}": x for name, x in observation.images.items()},
        **{f"obs_image_mask__{name}": x for name, x in observation.image_masks.items()},
    }
    result = model.default_forward(inputs)
    hook.remove()
    return {
        "log_probs": result["logprobs"],
        "values": result["values"],
        "velocity": velocities[0],
    }


@contextmanager
def tap_modules(
    model: torch.nn.Module, outputs: dict[str, str], inputs: dict[str, str], tap: Tap
) -> Iterator[None]:
    """Pass the output or the first input of the modules at these paths through ``tap``.

    Only the time network has a SiLU, which is a function in both models.
    """
    silu = torch.nn.functional.silu

    def make_output_hook(name: str) -> Callable:
        def hook(module: torch.nn.Module, args: tuple, output: Any) -> Any:
            if isinstance(output, tuple):
                value, gate = output
                return tap(name, value), None if gate is None else tap("expert_gate", gate)
            return tap(name, output)

        return hook

    def make_input_hook(name: str) -> Callable:
        def hook(module: torch.nn.Module, args: tuple) -> None:
            # In place, because the residual stream goes on with the same tensor.
            args[0].copy_(tap(name, args[0]))

        return hook

    tap_silu = patch.object(torch.nn.functional, "silu", lambda x: tap("time_silu", silu(x)))
    with tap_silu, ExitStack() as hooks:
        for path, name in outputs.items():
            module = model.get_submodule(path)
            hooks.enter_context(module.register_forward_hook(make_output_hook(name)))
        for path, name in inputs.items():
            module = model.get_submodule(path)
            hooks.enter_context(module.register_forward_pre_hook(make_input_hook(name)))
        yield


def tap_features(
    tap: Tap, features: Callable, time: torch.Tensor, *args: Any, **kwargs: Any
) -> Any:
    return tap("time_features", features(tap("time", time), *args, **kwargs))


def tower_name(tokens: int) -> str:
    return "expert" if tokens == SPATIAL["action_horizon"] else "prefix"


@contextmanager
def tap_rlinf(model: rl.Pi0RL, tap: Tap) -> Iterator[None]:
    outputs = {
        "img.stem": "patch_projection",
        "img.encoder.norm": "vision_norm",
        "img.head": "projector",
        "llm.embedder": "text_embedding",
        **{name: name for name in PROJECTIONS},
    }
    value_layers = (f"value_head.mlp.{index}" for index in range(len(model.value_head.mlp)))
    outputs |= {name: name for name in value_layers}
    inputs = {
        "img.encoder.norm": "vision_residual",
        "llm.layers.0.pre_attention_norms.0": "prefix_input",
        "llm.layers.0.pre_attention_norms.1": "expert_input",
        "value_head": "value_pooling",
    }
    for index in range(len(model.img.encoder.layers)):
        layer = f"img.encoder.layers.{index}"
        inputs[layer] = "vision_residual" if index else "patch_embedding"
        inputs[f"{layer}.norm2"] = "vision_residual"
        outputs |= {
            f"{layer}.norm1": "vision_norm",
            f"{layer}.dropout1": "vision_o_proj",
            f"{layer}.norm2": "vision_norm",
            f"{layer}.mlp.fc1": "vision_fc1",
            f"{layer}.mlp.dropout": "vision_gelu",
            f"{layer}.mlp.fc2": "vision_fc2",
        }
    norms = ["llm.final_norms"]
    for index in range(len(model.llm.layers)):
        layer = f"llm.layers.{index}"
        norms += [f"{layer}.pre_attention_norms", f"{layer}.pre_ffw_norms"]
        for expert_index, tower in enumerate(("prefix", "expert")):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                outputs[f"{layer}.attn.{name}.{expert_index}"] = f"{tower}_{name}"
            inputs[f"{layer}.attn.o_proj.{expert_index}"] = f"{tower}_attention"
            outputs[f"{layer}.mlps.{expert_index}"] = f"{tower}_down_proj"
    for norm in norms:
        outputs |= {f"{norm}.0": "prefix_norm", f"{norm}.1": "expert_norm"}
        outputs[f"{norm}.1.ada_modulation"] = "expert_modulation"

    def wrap_rope(rotate: Callable) -> Callable:
        def tap_rope(x: torch.Tensor, *, positions: torch.Tensor) -> torch.Tensor:
            part = "query" if x.shape[2] > 1 else "key"
            return tap(f"{tower_name(x.shape[1])}_{part}", rotate(x, positions=positions))

        return tap_rope

    gated_gelu, gated_residual = gemma.gelu_glu, gemma._gated_residual
    attend = torch.nn.functional.scaled_dot_product_attention

    def tap_heads(name: str, x: torch.Tensor) -> torch.Tensor:
        # The engine has the heads joined.
        joined = tap(name, x.transpose(1, 2).flatten(2))
        return joined.unflatten(2, (x.shape[1], x.shape[3])).transpose(1, 2)

    def tap_attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if query.shape[1] != model.img.num_heads:
            return attend(query, key, value, *args, **kwargs)
        query = tap_heads("vision_q_proj", query)
        key = tap_heads("vision_k_proj", key)
        value = tap_heads("vision_v_proj", value)
        return tap_heads("vision_attention", attend(query, key, value, *args, **kwargs))

    def tap_gelu(gate: torch.Tensor, value: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        tower = tower_name(gate.shape[1])
        gate, value = tap(f"{tower}_gate_proj", gate), tap(f"{tower}_up_proj", value)
        return tap(f"{tower}_gated_gelu", gated_gelu(gate, value, **kwargs))

    def tap_residual(x: Any, y: Any, gate: Any, **kwargs: Any) -> Any:
        if x is None:
            return None
        return tap(f"{tower_name(x.shape[1])}_residual", gated_residual(x, y, gate, **kwargs))

    with (
        tap_modules(model, outputs, inputs, tap),
        patch.object(gemma, "_apply_rope", wrap_rope(gemma._apply_rope)),
        patch.object(gemma, "_apply_rope_eager", wrap_rope(gemma._apply_rope_eager)),
        patch.object(gemma, "gelu_glu", tap_gelu),
        patch.object(gemma, "_gated_residual", tap_residual),
        patch.object(
            rlinf_model, "posemb_sincos", partial(tap_features, tap, rlinf_model.posemb_sincos)
        ),
        patch.object(torch.nn.functional, "scaled_dot_product_attention", tap_attention),
    ):
        yield


@contextmanager
def tap_engine(model: engine_model.Pi05ForActionPrediction, tap: Tap) -> Iterator[None]:
    root = "paligemma_with_expert"
    vision, prefix = (f"{root}.paligemma.model.{x}" for x in ("vision_tower", "language_model"))
    outputs = {
        f"{vision}.embeddings.patch_embedding": "patch_projection",
        f"{vision}.post_layernorm": "vision_norm",
        f"{root}.paligemma.model.multi_modal_projector": "projector",
        **{name: name for name in PROJECTIONS},
    }
    inputs = {f"{vision}.post_layernorm": "vision_residual", f"{prefix}.norm": "prefix_residual"}
    for index in range(len(model.get_submodule(f"{vision}.encoder.layers"))):
        layer = f"{vision}.encoder.layers.{index}"
        inputs[layer] = "vision_residual" if index else "patch_embedding"
        inputs[f"{layer}.layer_norm2"] = "vision_residual"
        outputs |= {
            f"{layer}.layer_norm1": "vision_norm",
            f"{layer}.self_attn.out_proj": "vision_o_proj",
            f"{layer}.layer_norm2": "vision_norm",
            f"{layer}.mlp.fc1": "vision_fc1",
            f"{layer}.mlp.activation_fn": "vision_gelu",
            f"{layer}.mlp.fc2": "vision_fc2",
            **{f"{layer}.self_attn.{x}_proj": f"vision_{x}_proj" for x in "qkv"},
        }
        inputs[f"{layer}.self_attn.out_proj"] = "vision_attention"
    for tower, path in (("prefix", prefix), ("expert", f"{root}.gemma_expert.model")):
        norms = [f"{path}.norm"]
        for index in range(len(model.get_submodule(f"{path}.layers"))):
            layer = f"{path}.layers.{index}"
            norms += [f"{layer}.input_layernorm", f"{layer}.post_attention_layernorm"]
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                outputs[f"{layer}.{name}"] = f"{tower}_{name.removeprefix('self_attn.')}"
            inputs[f"{layer}.self_attn.o_proj"] = f"{tower}_attention"
            outputs[f"{layer}.self_attn.o_proj"] = f"{tower}_o_proj"
            inputs[f"{layer}.mlp.down_proj"] = f"{tower}_gated_gelu"
            for name in ("gate_proj", "up_proj", "down_proj"):
                outputs[f"{layer}.mlp.{name}"] = f"{tower}_{name}"
            if tower == "prefix":
                inputs[f"{layer}.input_layernorm"] = "prefix_residual"
                inputs[f"{layer}.post_attention_layernorm"] = "prefix_residual"
        inputs[f"{path}.layers.0.input_layernorm"] = f"{tower}_input"
        for norm in norms:
            outputs[norm] = f"{tower}_norm"
            if tower == "expert":
                outputs[f"{norm}.dense"] = "expert_modulation"

    rotate, gated_residual = engine_model.apply_rotary_pos_emb, engine_model._gated_residual
    embed_text = engine_prefix.embed_language_tokens
    time_features = engine_flow.create_sinusoidal_pos_embedding

    def tap_rope(*args: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        # RLinf has the heads after the tokens.
        query, key = (x.transpose(1, 2) for x in rotate(*args, **kwargs))
        tower = tower_name(query.shape[1])
        rotated = tap(f"{tower}_query", query), tap(f"{tower}_key", key)
        return tuple(x.transpose(1, 2) for x in rotated)

    with (
        tap_modules(model, outputs, inputs, tap),
        patch.object(engine_prefix, "apply_rotary_pos_emb", tap_rope),
        patch.object(engine_model, "apply_rotary_pos_emb", tap_rope),
        patch.object(
            engine_model, "_gated_residual", lambda *x: tap("expert_residual", gated_residual(*x))
        ),
        patch.object(
            engine_prefix,
            "embed_language_tokens",
            lambda *x: tap("text_embedding", embed_text(*x)),
        ),
        patch.object(
            engine_flow,
            "create_sinusoidal_pos_embedding",
            partial(tap_features, tap, time_features),
        ),
    ):
        yield


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return ((actual - reference).norm() / reference.norm()).item()


def compare_operators(models: Mapping[str, Any], step: int) -> dict[str, dict[str, list]]:
    """Every operator of the other arms on the inputs that it has in RLinf, for one prediction.

    ``only_rounding`` counts the different outputs that are equal in the dtype of RLinf's. An
    operator of the denoising loop has one entry for each step.
    """
    recorded: dict[str, list[torch.Tensor]] = defaultdict(list)

    def store(operator: str, value: torch.Tensor) -> torch.Tensor:
        recorded[operator].append(value.cpu())
        return value

    def run_tapped(name: str, tap: Tap) -> None:
        sample, taps = ARMS[name][:2]
        with stage_model(models[name]), taps(models[name], tap):
            sample(models[name], range(1), step)

    def measure_operator_errors(name: str) -> dict[str, list]:
        values = {operator: deque(found) for operator, found in recorded.items()}
        errors: dict[str, list] = defaultdict(list)

        def compare(operator: str, actual: torch.Tensor) -> torch.Tensor:
            """Returns the recorded value, so that the next operator starts from it."""
            expected = values[operator].popleft().cuda()
            same = expected.to(actual.dtype)
            different = not bits_equal(actual, same)
            only_rounding = different and bits_equal(actual.to(expected.dtype), expected)
            error = relative_l2(actual, expected) if different else 0.0
            errors[operator].append((different, only_rounding, error))
            return same

        run_tapped(name, compare)
        # The engine has no value head.
        if left := [x for x, queue in values.items() if queue and not x.startswith("value")]:
            raise RuntimeError(f"{name} did not run {left}")
        result: dict[str, list] = {}
        for operator, found in errors.items():
            looped = operator.startswith(("expert", "time", "action"))
            size = len(found) // (len(STEPS) if looped else 1)
            result[operator] = []
            for start in range(0, len(found), size):
                different, only_rounding, relative = zip(*found[start : start + size])
                entry = {"calls": size, "different": sum(different)}
                entry |= {"only_rounding": sum(only_rounding), "relative_l2": max(relative)}
                result[operator].append(entry)
        return result

    # Without PyTorch's fused vision attention, which has the same bits for one image.
    with patch.object(torch.backends.mha, "_is_fastpath_enabled", False):
        run_tapped("rlinf", store)
    return {name: measure_operator_errors(name) for name in ARMS if name != "rlinf"}


def run_batches(
    run: Callable[[range], dict[str, torch.Tensor]], size: int
) -> dict[str, torch.Tensor]:
    """``run`` on all samples in batches of this size."""
    batches = [range(start, start + size) for start in range(0, SAMPLES, size)]
    parts = [{name: x.cpu() for name, x in run(rows).items()} for rows in batches]
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def gaps(rollout: dict[str, torch.Tensor], scores: dict[str, torch.Tensor]) -> dict[str, float]:
    """Both gap metrics of RLinf, and the differences of velocity and value."""
    log_ratio = scores["log_probs"] - rollout["log_probs"]
    pairs = zip(rollout["velocity"], scores["velocity"])
    result = {
        "different_velocities": sum(not bits_equal(*pair) for pair in pairs),
        "velocity_relative_l2": relative_l2(rollout["velocity"], scores["velocity"]),
        "logprob_gap": log_ratio.abs().mean().item(),
        "joint_logprob_gap_max": log_ratio.sum((1, 2)).abs().max().item(),
    }
    if "values" in rollout:
        value_gap = rollout["values"] - scores["values"]
        result["value_gap_max"] = value_gap.abs().max().item()
    return result


def compare_arm(
    models: Mapping[str, Any], name: str, rollouts: dict[str, torch.Tensor]
) -> dict[str, dict]:
    """One arm for each choice of the stochastic step. Adds its record to ``rollouts``."""
    model, sample, scorer = models[name], ARMS[name][0], models[ARMS[name][2]]
    size = 1 if sample is sample_engine else ROLLOUT_BATCH
    result = {}

    def repeat(run: Callable, size: int) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """The first of two equal runs, and the largest difference of each tensor."""
        first, second = (run_batches(run, size) for _ in range(2))
        return first, {key: (x - second[key]).abs().max().item() for key, x in first.items()}

    def score_rows(step: int, rows: range) -> dict[str, torch.Tensor]:
        chains = sampled[step][0]["chains"]
        return score(scorer, rows, step, chains[rows.start : rows.stop].cuda())

    with stage_model(model):
        sampled = [repeat(partial(sample, model, step=step), size) for step in STEPS]
    with stage_model(scorer):
        scored = [repeat(partial(score_rows, step), TRAIN_BATCH) for step in STEPS]
    for step, (rollout, rollout_repeat), (scores, scoring_repeat) in zip(STEPS, sampled, scored):
        rollouts.update({f"{name}.{step}.{key}": x for key, x in rollout.items()})
        reference = {key: rollouts[f"rlinf.{step}.{key}"] for key in ("log_probs", "velocity")}
        difference = rollout["log_probs"] - reference["log_probs"]
        result[f"step_{step}"] = gaps(rollout, scores) | {
            "against_rlinf": {
                "logprob_difference_max": difference.abs().max().item(),
                "velocity_relative_l2": relative_l2(rollout["velocity"], reference["velocity"]),
            },
            "rollout_repeat_difference_max": rollout_repeat,
            "scoring_repeat_difference_max": scoring_repeat,
        }
    return result


def score_loss(
    model: rl.Pi0RL,
    rows: range,
    step: int,
    algorithm: DictConfig,
    rollouts: Mapping[str, torch.Tensor],
    name: str,
) -> torch.Tensor:
    """RLinf's loss for the rollout of this arm. The advantages are 1 and -1 in turn."""
    chains, log_probs, values = (
        rollouts[f"{name}.{step}.{key}"][rows.start : rows.stop].cuda()
        for key in ("chains", "log_probs", "values")
    )
    advantages = 1.0 - 2.0 * (torch.arange(len(rows), device="cuda") % 2)
    scores = score(model, rows, step, chains)
    settings = ("reward_type", "logprob_type", "value_clip", "huber_delta")
    inputs = build_policy_loss_kwargs(
        task_type="embodied",
        algorithm_cfg=algorithm,
        logprobs=scores["log_probs"],
        old_logprobs=log_probs,
        advantages=advantages,
        loss_mask=None,
        values=scores["values"],
        prev_values=values,
        returns=values + advantages,
        **{key: algorithm[key] for key in settings},
    )
    return policy_loss(**inputs)[0]


def make_train_step(
    model: rl.Pi0RL, algorithm: DictConfig, rollouts: Mapping[str, torch.Tensor], name: str
) -> Callable[[], None]:
    """Forward and backward of one micro-batch at step 1."""
    keys = [f"{name}.1.{key}" for key in ("chains", "log_probs", "values")]
    record = {key: rollouts[key].cuda() for key in keys}

    def train_step() -> None:
        score_loss(model, range(TRAIN_BATCH), 1, algorithm, record, name).backward()

    return train_step


def repeat_gradients(model: rl.Pi0RL, train_step: Callable[[], None]) -> dict[str, float]:
    """The gradients that differ between two equal training steps."""
    gradients = []
    for _ in range(2):
        train_step()
        gradients.append([x.grad.cpu() for x in model.parameters() if x.grad is not None])
        model.zero_grad()
    changed = [pair for pair in zip(*gradients) if not bits_equal(*pair)]
    return {
        "tensors": len(gradients[0]),
        "different": len(changed),
        "relative_l2": max((relative_l2(y, x) for x, y in changed), default=0.0),
    }


def make_optimizer(model: rl.Pi0RL) -> torch.optim.Optimizer:
    """The one of the recipe. The learning rate is zero, so that the weights stay."""
    trained = [(name, x) for name, x in model.named_parameters() if x.requires_grad]
    groups = [
        {"params": [x for name, x in trained if name.startswith("value_head") == critic]}
        for critic in (False, True)
    ]
    return torch.optim.AdamW(groups, lr=0.0, betas=(0.9, 0.95), weight_decay=0.01, fused=True)


def measure_calls(
    run: Callable[[], object], prepare: Callable[[], object] = lambda: None
) -> list[float]:
    """Milliseconds of ``run`` after the warm-up calls, which the peak memory leaves out too."""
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
    return elapsed[WARMUP_CALLS:]


def time_arms(
    models: Mapping[str, Any], train_steps: Mapping[str, Callable[[], None]]
) -> dict[str, dict[str, float]]:
    """Alternating rounds: a prediction of three steps, a training step and the optimizer step.

    The peak memory includes the weights.
    """
    elapsed: dict[str, list[float]] = defaultdict(list)
    memory: dict[str, float] = defaultdict(float)

    def measure(name: str, *calls: Callable[[], object]) -> None:
        torch.compiler.reset()
        elapsed[name] += measure_calls(*calls)
        memory[name] = max(memory[name], torch.cuda.max_memory_allocated() / 2**30)

    for _ in range(ROUNDS):
        for name, (sample, *_) in ARMS.items():
            model = models[name]
            with stage_model(model):
                with torch.no_grad():
                    for size in PREDICTION_BATCHES:
                        run = partial(sample, model, range(size), 1)
                        measure(f"{name}.prediction_{size}", run)
                if name in train_steps:
                    optimizer = make_optimizer(model)
                    measure(f"{name}.train", train_steps[name], model.zero_grad)
                    measure(f"{name}.optimizer", optimizer.step)
                    model.zero_grad()
                    del optimizer
    return {
        name: {"median_ms": median(times), "peak_gib": memory[name]}
        for name, times in elapsed.items()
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
        **{name: version(name) for name in PACKAGES},
    }


# Rollout, taps and the arm whose model scores the rollout.
ARMS: dict[str, tuple[Callable, Callable, str]] = {
    "rlinf": (sample_rlinf, tap_rlinf, "rlinf"),
    "rlinf_invariant": (sample_rlinf, tap_rlinf, "rlinf_invariant"),
    "engine_fp32": (sample_engine, tap_engine, "rlinf"),
    "engine_bf16": (sample_engine, tap_engine, "rlinf"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("rlinf", type=Path, help="checkout of RLinf 926e01daf04e")
    parser.add_argument("folder", type=Path, help="new directory for the results")
    args = parser.parse_args()
    verify_snapshot(args.root)
    args.folder.mkdir(parents=True)
    models = {
        "rlinf": load_rlinf(args.root, args.rlinf, invariant=False),
        "rlinf_invariant": load_rlinf(args.root, args.rlinf, invariant=True),
        "engine_fp32": load_engine(args.root, torch.float32),
        "engine_bf16": load_engine(args.root, torch.bfloat16),
    }
    report: dict[str, Any] = {"environment": environment()}
    rollouts: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        report["arms"] = {name: compare_arm(models, name, rollouts) for name in ARMS}
        report["operators"] = compare_operators(models, 1)
    save_file(rollouts, args.folder / "rollouts.safetensors")
    algorithm = load_algorithm(args.rlinf)
    train_steps = {
        name: make_train_step(models[name], algorithm, rollouts, name)
        for name in ("rlinf", "rlinf_invariant")
    }
    report["gradient_repeat"] = {}
    for name, train_step in train_steps.items():
        with stage_model(models[name]):
            report["gradient_repeat"][name] = repeat_gradients(models[name], train_step)
    report["timing"] = time_arms(models, train_steps)
    (args.folder / "native_runs.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
