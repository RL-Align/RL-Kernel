# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unmodified vLLM-Omni against Diffusers on ``edge-t2i``, RFC #1476 row 04 (a).

Run it on one free GPU: ``python -m tools.validation.models.cosmos3_native_runs ROOT FOLDER``.
"""

import argparse
import json
import platform
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import version
from itertools import cycle
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import diffusers.models.transformers.transformer_cosmos3 as native
import torch
import vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 as engine
import vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge as edge_engine
from safetensors.torch import save_file
from verl_omni.pipelines.cosmos3_flow_grpo.diffusers_training_adapter import _extract_vision_sample
from verl_omni.pipelines.cosmos3_flow_grpo.vllm_omni_rollout_adapter import _select_sde_steps
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.lora.request import LoRARequest

from rl_engine.models.cosmos3.checkpoint_identity import EDGE_T2I, verify_snapshot
from rl_engine.models.cosmos3.native_limits import check_kernels, measure_errors, observe_kernels
from rl_engine.validation.common.batch_invariance import bits_equal
from tools.validation.models.cosmos3_layer_calibration import (
    ADAPTER,
    LORA_TARGETS,
    TIMED_STEPS,
    WARMUP_STEPS,
    add_adapter,
    gpu_names,
    kernel_names,
    load_trainer,
    make_factors,
    make_scheduler,
    measure_steps,
    rotated_tensors,
    step_log_prob,
    trainer_velocity,
)

PIPELINE = "verl_omni.pipelines.cosmos3_flow_grpo.vllm_omni_rollout_adapter.Cosmos3FlowGRPOPipeline"
PACKAGES = ("torch", "vllm", "vllm-omni", "verl-omni", "diffusers", "transformers", "peft")
PROMPTS = range(len(EDGE_T2I["cases"]))
NO_CACHES = {"cond_cache": (None, None), "uncond_cache": (None, None)}


def load_engine(root: Path) -> tuple[DiffusionWorker, OmniDiffusionConfig]:
    config = OmniDiffusionConfig.from_kwargs(
        model=str(root),
        model_class_name="Cosmos3OmniDiffusersPipeline",
        dtype="bfloat16",
        enforce_eager=True,
        model_config={"guardrails": False},
        diffusion_attention_backend="TORCH_SDPA",
    )
    config.enrich_config()
    worker = DiffusionWorker(0, 0, config, skip_load_model=True, set_proc_title=False)
    worker.load_model(load_format="custom_pipeline", custom_pipeline_name=PIPELINE)
    worker.init_lora_manager()
    return worker, config


def rollout_inputs(prompt: int) -> dict[str, Any]:
    ids = [
        torch.tensor([tokens], device="cuda")
        for tokens in (EDGE_T2I["cases"][prompt]["token_ids"], EDGE_T2I["negative_token_ids"])
    ]
    return {
        "cond_ids": ids[0],
        "cond_mask": torch.ones_like(ids[0]),
        "uncond_ids": ids[1],
        "uncond_mask": torch.ones_like(ids[1]),
        "guidance_scale": EDGE_T2I["guidance_scale"],
        "guidance_interval": tuple(EDGE_T2I["guidance_interval"]),
        "shared_kwargs": {"video_shape": tuple(EDGE_T2I["latent_shape"][1:]), "fps": 24.0},
    }


def sample_rollout(pipe: Any, prompt: int) -> tuple[list, list, dict[str, Any]]:
    """The loop of VeRL-Omni: latents, velocities, and what it hands to the trainer."""
    generator = torch.Generator("cuda").manual_seed(EDGE_T2I["cases"][prompt]["seed"])
    latents, velocities = [], []
    predict = pipe._predict_guided_velocity

    def record(**kwargs: Any) -> tuple:
        output = predict(**kwargs)
        latents.append(kwargs["full_latents"])
        velocities.append(output[0])
        return output

    pipe._predict_guided_velocity = record
    scheduler, timesteps = make_scheduler()
    window = ("sde_window_size", "sde_window_range", "sde_contiguous")
    # The prompts stand for four global steps of the recipe, and each step adds one to the seed.
    seed = EDGE_T2I["sde_window_seed"] + prompt
    sde_steps = _select_sde_steps(
        len(timesteps), **{name: EDGE_T2I[name] for name in window}, seed=seed
    )
    pipe.diffuse(
        torch.randn(1, *EDGE_T2I["latent_shape"], generator=generator, device="cuda"),
        timesteps,
        **rollout_inputs(prompt),
        scheduler=scheduler,
        generator=generator,
        noise_level=EDGE_T2I["noise_level"],
        sde_type=EDGE_T2I["sde_type"],
        selected_steps=set(sde_steps),
        record_logprobs=True,
    )
    del pipe._predict_guided_velocity
    return latents, velocities, {"sde_steps": sde_steps, **pipe._flow_grpo_trajectory}


def compare_rollouts(pipe: Any, trainer: Any) -> tuple[dict, dict[str, torch.Tensor]]:
    """Every step of every prompt, with a second run of both sides."""
    timesteps = make_scheduler()[1]
    rows, recorded = [], {}
    attention: dict[str, str] = {}
    for prompt in PROMPTS:
        rollouts, replays = [], []

        def replay() -> None:
            for timestep, latent in zip(timesteps, rollouts[0][0]):
                replays.append(
                    [trainer_velocity(trainer, latent, timestep, prompt) for _ in range(2)]
                )

        observed = {
            "rollout": observe_kernels(
                lambda: rollouts.extend(sample_rollout(pipe, prompt) for _ in range(2))
            ),
            "trainer": observe_kernels(replay),
        }
        attention = attention or kernel_names(observed)
        check_kernels(attention, observed)
        (latents, velocities, trajectory), (_, repeated, _) = rollouts
        for step, (latent, velocity) in enumerate(zip(latents, velocities)):
            replayed, again = replays[step]
            row = {
                "prompt": prompt,
                "timestep": round(timesteps[step].item(), 1),
                "relative_l2": measure_errors(velocity, replayed)[0],
                "changed": (velocity != replayed).double().mean().item(),
                "equal": bits_equal(velocity, replayed),
                "repeat_equal": bits_equal(velocity, repeated[step])
                and bits_equal(replayed, again),
            }
            if step in trajectory["sde_steps"]:
                index = trajectory["sde_steps"].index(step)
                next_sample = trajectory["all_next_latents"][:, index]
                recorded[f"latent.{prompt}.{step}"] = trajectory["trajectory_latents"][:, index]
                recorded[f"next.{prompt}.{step}"] = next_sample
                recorded[f"timestep.{prompt}.{step}"] = trajectory["trajectory_timesteps"][0, index]
                rollout = trajectory["trajectory_log_probs"][:, index]
                replay_log_prob = step_log_prob(
                    replayed, latent, next_sample.cuda(), timesteps[step]
                ).cpu()
                row["log_prob_difference"] = (rollout - replay_log_prob).abs().item()
                row["log_prob_equal"] = bits_equal(rollout, replay_log_prob)
            rows.append(row)
    return {"attention": attention, "steps": rows}, recorded


def tensor_summary(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, float]:
    errors = [measure_errors(*pair)[0] for pair in pairs if not bits_equal(*pair)]
    return {"tensors": len(pairs), "different": len(errors), "relative_l2": max(errors, default=0)}


def repeat_gradients(
    trainer: Any, latent: torch.Tensor, next_sample: torch.Tensor, attention: dict[str, str]
) -> dict:
    """The LoRA gradients of one trained step, computed twice."""
    factors = [value for name, value in trainer.named_parameters() if ".lora_" in name]
    timestep = make_scheduler()[1][3]

    found = []

    def differentiate() -> None:
        velocity = trainer_velocity(trainer, latent, timestep, 0)
        log_prob = step_log_prob(velocity, latent, next_sample, timestep)
        found.append(torch.autograd.grad(log_prob.sum(), factors))

    for _ in range(2):
        check_kernels(attention, {"trainer": observe_kernels(differentiate)})
    return tensor_summary(list(zip(*found)))


def operator_modules(pipe: Any, trainer: Any) -> Iterator[tuple[str, Any, Any]]:
    """Modules with a weight on both sides. A module with LoRA counts as one operator."""
    for name, module in trainer.named_modules():
        engine_name = pipe._remap_ckpt_key(f"{name}.weight")
        inside = ".base_layer" in name or ".lora_" in name
        # The velocity does not use the last norm of the text, and the engine does not run it.
        if hasattr(module, "weight") and engine_name and not inside and name != "norm":
            yield name, pipe.get_submodule(engine_name.removesuffix(".weight")), module


def compare_operators(
    pipe: Any, trainer: Any, latent: torch.Tensor, attention: dict[str, str]
) -> dict[str, dict]:
    """Each operator of the engine on the values of the trainer, over all layers."""
    timestep = make_scheduler()[1][3]
    # The values of the trainer in the order of its calls, and the pairs of both sides.
    values, pairs = defaultdict(list), defaultdict(list)

    def make_recorder(name: str) -> Callable:
        def hook(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
            values[f"{name}.input"].append(args[0])
            values[f"{name}.output"].append(output)

        return hook

    def compare(name: str, ours: torch.Tensor) -> torch.Tensor:
        """Returns the value of the trainer, so that the next operator starts from it."""
        theirs = values[name].pop(0)
        # The engine embeds the timestep once, the trainer once for each token.
        theirs = theirs.reshape(-1, *ours.shape[1:])[: len(ours)].reshape(ours.shape)
        pairs[name.split(".", 2)[-1] if name.startswith("layers.") else name].append((ours, theirs))
        return theirs

    def make_input_hook(name: str) -> Callable:
        return lambda module, args: (compare(f"{name}.input", args[0]), *args[1:])

    def make_output_hook(name: str) -> Callable:
        return lambda module, args, output: compare(f"{name}.output", output)

    dispatch, rotated = native.dispatch_attention_fn, []

    def record_attention(query: torch.Tensor, key: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        rotated.extend((query, key))
        if len(rotated) == 4:
            for name, value in rotated_tensors(*rotated).items():
                values[name].append(value)
            rotated.clear()
        return dispatch(query, key, *args, **kwargs)

    hooks, norms = [], {}
    for name, engine_module, module in operator_modules(pipe, trainer):
        hooks.append(module.register_forward_hook(make_recorder(name)))
        hooks.append(engine_module.register_forward_pre_hook(make_input_hook(name)))
        hooks.append(engine_module.register_forward_hook(make_output_hook(name)))
        if name.endswith(("norm_added_q", "norm_added_k", "k_norm_und_for_gen")):
            norms[id(engine_module.weight)] = name
    tables = []
    hooks.append(
        trainer.rotary_emb.register_forward_hook(
            lambda module, args, output: values["rotary_table"].append(torch.stack(output))
        )
    )
    hooks.append(
        pipe.transformer.language_model.rotary_emb.register_forward_hook(
            lambda module, args, output: tables.append(torch.stack(output))
        )
    )
    rms_norm, rotate = torch.nn.functional.rms_norm, engine._apply_rotary_pos_emb

    def compare_norm(value: torch.Tensor, shape: tuple, weight: torch.Tensor, eps: float) -> Any:
        name = norms.get(id(weight))
        if name is None:
            return rms_norm(value, shape, weight, eps)
        value = compare(f"{name}.input", value)
        return compare(f"{name}.output", rms_norm(value, shape, weight, eps))

    # The text layers rotate Q and K, then Q again with the key for the image.
    text_names = cycle([("query_und", "key_und"), (None, "key_und_for_gen")])

    def compare_text(*args: torch.Tensor) -> tuple:
        names = next(text_names)
        return tuple(compare(n, value) if n else value for n, value in zip(names, rotate(*args)))

    def compare_image(*args: torch.Tensor) -> tuple:
        return tuple(map(compare, ("query_gen", "key_gen"), rotate(*args)))

    predict = pipe._predict_noise_via_pp_driver

    def compare_prediction(**kwargs: Any) -> torch.Tensor:
        return compare("prediction", predict(**kwargs))

    def record_prediction(module: torch.nn.Module, args: tuple, output: Any) -> None:
        # Both sides combine the branches in FP32.
        values["prediction"].append(_extract_vision_sample(output).float())

    hooks.append(trainer.register_forward_hook(record_prediction))

    def run_trainer() -> None:
        values["velocity"].append(trainer_velocity(trainer, latent, timestep, 0))

    def run_engine() -> None:
        inputs = rollout_inputs(0) | {"full_latents": latent, "timestep": timestep}
        compare("velocity", pipe._predict_guided_velocity(**inputs, **NO_CACHES)[0])

    with patch.object(native, "dispatch_attention_fn", record_attention):
        observed = {"trainer": observe_kernels(run_trainer)}
    with (
        patch.object(torch.nn.functional, "rms_norm", compare_norm),
        patch.object(edge_engine, "_apply_rotary_pos_emb", compare_text),
        patch.object(engine, "_apply_rotary_pos_emb", compare_image),
        patch.object(pipe, "_predict_noise_via_pp_driver", compare_prediction),
    ):
        observed["rollout"] = observe_kernels(run_engine)
    check_kernels(attention, observed)
    for hook in hooks:
        hook.remove()
    # The engine has one table for the text and one for the image.
    for text, image in zip(tables[::2], tables[1::2]):
        compare("rotary_table", torch.cat((text, image), dim=2))
    unused = [name for name, left in values.items() if left]
    if unused:
        raise RuntimeError(f"the engine did not run {unused}")
    return {name: tensor_summary(found) for name, found in pairs.items()}


@contextmanager
def align_engine(pipe: Any, trainer: Any) -> Iterator[None]:
    """The rounding points of Diffusers on native kernels, as Miles #109 does for Cosmos3-Nano."""
    embedder = pipe.transformer.time_embedder
    embed = embedder.forward
    tokens = EDGE_T2I["latent_shape"][-1] * EDGE_T2I["latent_shape"][-2] // 4
    embedder.forward = lambda timestep: embed(timestep.expand(tokens))[:1]
    changed = [embedder]
    for _, engine_module, module in operator_modules(pipe, trainer):
        if hasattr(module, "lora_A"):
            # PEFT multiplies FP32 factors and rounds after the sum.
            engine_module.forward = module.forward
            changed.append(engine_module)
    try:
        yield
    finally:
        for module in changed:
            del module.forward


def time_steps(
    pipe: Any,
    trainer: Any,
    latent: torch.Tensor,
    next_sample: torch.Tensor,
    attention: dict[str, str],
) -> dict:
    """Three alternating rounds with LoRA on. A step has both guidance branches."""
    timestep = make_scheduler()[1][3]
    inputs = rollout_inputs(0) | {"full_latents": latent, "timestep": timestep}
    factors = [value for name, value in trainer.named_parameters() if ".lora_" in name]
    optimizer = torch.optim.AdamW(factors, lr=0.0)

    def run_rollout(caches: dict) -> Any:
        with torch.no_grad():
            return pipe._predict_guided_velocity(**inputs, **caches)

    def run_training() -> None:
        velocity = trainer_velocity(trainer, latent, timestep, 0)
        step_log_prob(velocity, latent, next_sample, timestep).sum().backward()

    elapsed, memory = defaultdict(list), defaultdict(float)

    def measure(name: str, run: Callable[[], object], side: str | None = None) -> None:
        if side:
            check_kernels(attention, {side: observe_kernels(run)})
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        elapsed[name] += measure_steps(run)
        peak = torch.cuda.max_memory_allocated() - baseline
        memory[name] = max(memory[name], peak / 2**30)

    trainer.enable_gradient_checkpointing()
    caches = dict(zip(NO_CACHES, run_rollout(NO_CACHES)[1:]))
    for _ in range(3):
        measure("rollout", lambda: run_rollout(caches), "rollout")
        with align_engine(pipe, trainer):
            measure("rollout_aligned", lambda: run_rollout(caches), "rollout")
        measure("rollout_cache_fill", lambda: run_rollout(NO_CACHES), "rollout")
        measure("train", run_training, "trainer")
        measure("optimizer", optimizer.step)
    trainer.disable_gradient_checkpointing()
    return {
        name: {"median_ms": median(values), "peak_gib_above_start": memory[name]}
        for name, values in elapsed.items()
    }


def load_adapter(worker: DiffusionWorker, factors: dict[str, torch.Tensor]) -> None:
    config = {"r": 64, "lora_alpha": 64, "target_modules": LORA_TARGETS, "peft_type": "LORA"}
    factors, config = worker.model_runner.pipeline.map_lora_update_to_engine(factors, config)
    with TemporaryDirectory() as folder:
        save_file(factors, Path(folder) / "adapter_model.safetensors")
        (Path(folder) / "adapter_config.json").write_text(json.dumps(config))
        worker.lora_manager.set_active_adapter(LoRARequest("fixed", 1, folder), 1.0)


def environment() -> dict[str, str]:
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"]
    return {
        **gpu_names(),
        "gpu_count": "1",
        "driver": subprocess.check_output(query, text=True).strip(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        **{name: version(name) for name in PACKAGES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="snapshot of the pinned Edge release")
    parser.add_argument("folder", type=Path, help="new directory for the results")
    args = parser.parse_args()
    verify_snapshot(args.root)
    args.folder.mkdir(parents=True)
    worker, config = load_engine(args.root)
    pipe, trainer = worker.model_runner.pipeline, load_trainer(args.root)
    report: dict[str, Any] = {"environment": environment()}
    protocol = {"warmup": WARMUP_STEPS, "timed": TIMED_STEPS, "rounds": 3, "compile": "eager"}
    with set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=config):
        with torch.no_grad():
            report["base"], recorded = compare_rollouts(pipe, trainer)
            save_file(recorded, args.folder / "rollouts.safetensors")
            latent, next_sample = (recorded[f"{name}.0.3"].cuda() for name in ("latent", "next"))
            report["operators_base"] = compare_operators(
                pipe, trainer, latent, report["base"]["attention"]
            )
            factors = make_factors(trainer)
            save_file(factors, args.folder / ADAPTER)
            add_adapter(trainer, factors)
            load_adapter(worker, factors)
            report["lora"] = compare_rollouts(pipe, trainer)[0]
            report["operators_lora"] = compare_operators(
                pipe, trainer, latent, report["lora"]["attention"]
            )
            with align_engine(pipe, trainer):
                report["lora_aligned"] = compare_rollouts(pipe, trainer)[0]
        report["lora_gradient_repeat"] = repeat_gradients(
            trainer, latent, next_sample, report["lora"]["attention"]
        )
        steps = time_steps(pipe, trainer, latent, next_sample, report["lora"]["attention"])
        report["timing"] = protocol | {"steps": steps}
    (args.folder / "native_runs.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
