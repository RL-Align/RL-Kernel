# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-GPU native Wan references for RFC #1352, row 03(a)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from contextlib import nullcontext
from cProfile import Profile
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.wan import fixture_fingerprint, require_fixture, verify_snapshot
from rl_engine.moe.contract import tensor_bytes, tensor_sha256
from rl_engine.validation.models import wan_reference as wan_ref
from rl_engine.validation.models.native_reference import (
    differences,
    environment,
    measure_steps,
    sdpa_backends,
)
from rl_engine.validation.models.wan_reference import (
    SamplingPlan,
    encode,
    initial_conditions,
    load_models,
    load_trainer,
    model_inputs,
    omni_context,
    predict,
    predict_branches,
    prepare,
    rollout_inputs,
)


def execution(events, blocks, *, compiled, rollout, native_calls=0):
    """Inductor calls the lowered SDPA op directly. Never count both levels."""
    counts = Counter(e.name for e in events)
    regions = sum(n for name, n in counts.items() if name.startswith("Torch-Compiled Region"))
    backends = sdpa_backends(events)
    calls = counts["aten::scaled_dot_product_attention"] or sum(backends.values())
    covered = regions >= blocks if compiled else regions == 0
    if calls != 2 * blocks or not covered:
        raise RuntimeError(f"unexpected execution: {calls} SDPA calls, {regions} compiled regions")
    info: dict[str, Any] = dict(sdpa_calls=calls, sdpa_backends=backends, compiled_regions=regions)
    if rollout:
        kernels = [e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
        launches = sum(bool(re.fullmatch(r"rotary_kernel(?:_\d+)?", k)) for k in kernels)
        if not kernels or (launches, native_calls) not in ((2 * blocks, 0), (0, 2 * blocks)):
            raise RuntimeError(
                f"unverified rotary path: {launches} launches, {native_calls} native calls"
            )
        info.update(
            rotary_path="forward_native" if native_calls else "vllm_flash_attn",
            rotary_calls=launches,
            native_rotary_calls=native_calls,
        )
    return info


def trace_forward(model, inputs, *, rollout, compiled=False):
    # Observe the fallback without wrapping the model or changing the compiled graph.
    observer = Profile(subcalls=False, builtins=False) if rollout else nullcontext()
    with torch.profiler.profile() as trace, observer as calls:
        output = model(**inputs)
    native_calls = 0
    if calls is not None:
        native = model.blocks[0].attn1.rotary_embedding.forward_native.__code__
        native_calls = sum(e.callcount for e in calls.getstats() if e.code is native)
    return output, execution(
        trace.events(),
        len(model.blocks),
        compiled=compiled,
        rollout=rollout,
        native_calls=native_calls,
    )


def capture_once(model, inputs, taps, hooks, *, rollout, rng):
    """A single deterministic DiT call must produce one record per requested boundary."""
    device = inputs["hidden_states"].device
    generators = [torch.default_generator, rng]
    if device.type == "cuda":
        generators.append(torch.cuda.default_generators[device.index])
    # Replay the same RNG stream and leave it as a single uninstrumented call would.
    initial = {g: g.get_state() for g in generators}
    expected = model(**inputs)[0].clone()
    after = {g: g.get_state() for g in generators}
    try:
        for g, state in initial.items():
            g.set_state(state)
        with hooks:
            for name, module in taps.items():
                hooks.register_module_tap(
                    name, module, capture_inputs=name in ("self", "cross", "ffn", "output")
                )
            output, info = trace_forward(model, inputs, rollout=rollout)
        if any(not torch.equal(g.get_state(), state) for g, state in after.items()):
            raise RuntimeError("capture changed RNG state")
    finally:
        for g, state in after.items():
            g.set_state(state)
    actual = output[0]
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or tensor_bytes(actual) != tensor_bytes(expected)
    ):
        raise RuntimeError("capture changed the model output")

    tensors = {}
    for name in taps:
        calls = hooks.get_captured_payloads(name)
        if len(calls) != 1:
            raise RuntimeError(f"expected one call to {name}, got {len(calls)}")
        tensors[name] = calls[0]["tensors"]
    return tensors, info


def capture(model, inputs, *, rollout, rng):
    """Observe native self-attention inputs after all wrapping and dtype casts."""
    from magi_reference_capture import CaptureConfig, ReferenceCaptureHarness

    block = model.blocks[len(model.blocks) // 2]
    taps = {
        "patch": model.patch_embedding,
        "time": model.condition_embedder.time_proj,
        "text": model.condition_embedder.text_embedder,
        "self": block.attn1,
        "norm_q": block.attn1.norm_q,
        "norm_k": block.attn1.norm_k,
        "cross": block.attn2,
        "ffn": block.ffn,
        "block": block,
        "output": model.proj_out,
    }
    if rollout:
        taps["qkv"] = block.attn1.to_qkv
    else:
        taps.update({s: getattr(block.attn1, f"to_{s}") for s in "qkv"})
    hooks = ReferenceCaptureHarness(CaptureConfig(save_artifacts=False))
    tensors, info = capture_once(model, inputs, taps, hooks, rollout=rollout, rng=rng)
    values = {k: v["output"] for k, v in tensors.items() if k != "qkv"}
    for name in ("self", "cross", "ffn", "output"):
        values[f"{name}_input"] = tensors[name]["input.0"]
    if rollout:
        fused = tensors["qkv"]["output.0"]
        values.update(zip("qkv", fused.chunk(3, dim=-1), strict=True))
    slot = 1 if rollout else 3
    tables = {name: tensors["self"][f"input.{slot}.{i}"] for i, name in enumerate(("cos", "sin"))}
    return values, tables, info


@torch.no_grad()
def run_pair(trainer, engine, prompts, setup):
    wan_ref.model_inputs = model_inputs
    wan_ref.predict = predict
    return wan_ref.run_pair(trainer, engine, prompts, setup)


@torch.no_grad()
def compile_delta(engine, prompts, setup, eager):
    """Isolate compilation by rescoring the same eager transitions on both paths."""
    cfg = setup.config
    errors = []
    for step in setup.window:
        row = eager[step]
        x, t = row["latent"], row["timestep"]
        inputs = rollout_inputs(x.bfloat16(), t, prompts)
        with torch.inference_mode():
            compiled = predict(engine, inputs, cfg.pipeline.true_cfg_scale, step=step)
        scores = []
        for velocity in (row["velocity"], compiled):
            _, logp, _, _ = setup.scheduler.sample_previous_step(
                sample=x,
                timestep=t.reshape(1),
                model_output=velocity,
                prev_sample=row["next_latent"],
                noise_level=cfg.algo.noise_level,
                sde_type=cfg.algo.sde_type,
            )
            scores.append(logp)
        errors.append((scores[0] - scores[1]).abs().max().item())
    return {
        "steps": list(setup.window),
        "max_abs_logp_by_step": errors,
        "max_abs_logp": max(errors),
    }


def validate_trajectory(rows, setup):
    expected = setup.config.pipeline.num_inference_steps
    if len(rows) != expected:
        raise ValueError(f"expected {expected} steps, got {len(rows)}")
    if not torch.equal(torch.stack([r["timestep"] for r in rows]), setup.scheduler.timesteps):
        raise ValueError("trajectory timesteps differ from the scheduler")
    for step, row in enumerate(rows):
        for key in ("logp", "actor_logp"):
            if step in setup.window:
                if row.get(key) is None or row[key].shape != row["latent"].shape[:1]:
                    raise ValueError(
                        f"step {step}: expected one {key} per sample in the SDE window"
                    )
            elif key in row:
                raise ValueError(f"step {step}: unexpected {key} outside the SDE window")


def summarize(rows, repeat, setup):
    validate_trajectory(rows, setup)
    validate_trajectory(repeat, setup)
    from check_diffusion_consistency import compare_log_probs

    per_step = []
    for step, row in enumerate(rows):
        names = ("velocity", "mean", "logp") if step in setup.window else ("velocity", "mean")
        errors = differences({k: row["actor_" + k] for k in names}, {k: row[k] for k in names})
        per_step.append(
            dict(
                rollout_t=row["timestep"].item(),
                trainer_t=row["actor_timestep"].item(),
                max_abs=errors,
            )
        )
    actor, rollout = (
        torch.stack([rows[i][k] for i in setup.window], dim=1).cpu() for k in ("actor_logp", "logp")
    )
    return {
        "steps": per_step,
        "log_prob": compare_log_probs(actor, rollout, atol=0, rtol=0),
        "step_sha256": [
            {k: tensor_sha256(v) for k, v in row.items() if k != "latent"} for row in rows
        ],
        "repeat_max_abs": [differences(a, b) for a, b in zip(rows, repeat, strict=True)],
    }


@torch.no_grad()
def probe(trainer, engine, prompts, setup, rows, step, output):
    from safetensors.torch import save_file

    row = rows[step]
    actor, rollout = model_inputs(trainer, setup.config, row["latent"], row["timestep"], prompts)
    left, left_rope, left_path = capture(trainer, actor[0], rollout=False, rng=setup.rng)
    with torch.inference_mode():
        right, right_rope, right_path = capture(engine, rollout[0], rollout=True, rng=setup.rng)
    tables = {
        f"{side}_{k}": v
        for side, rope in (("trainer", left_rope), ("rollout", right_rope))
        for k, v in rope.items()
    }
    save_file(tables, output / "rope.safetensors")
    return {
        "step": step,
        "block": len(trainer.blocks) // 2,
        "branch": "positive",
        "trainer": left_path,
        "rollout": right_path,
        "tables": {k: [str(v.dtype), list(v.shape)] for k, v in tables.items()},
        "max_abs": differences(left, right),
    }


def compare_modes(trainer, engine, prompts, setup, output, dynamic):
    """Keep the two trajectories alive only for the fixed-action comparison."""
    from vllm_omni.diffusion.compile import regionally_compile
    from vllm_omni.diffusion.forward_context import set_forward_context_denoise_step_idx

    def evaluate(mode):
        rows = run_pair(trainer, engine, prompts, setup)
        summary = summarize(rows, run_pair(trainer, engine, prompts, setup), setup)
        print(mode, summary["log_prob"], flush=True)
        return rows, summary

    step = max(setup.window.start, 1)
    eager, base = evaluate("eager")
    set_forward_context_denoise_step_idx(step)
    operators = probe(trainer, engine, prompts, setup, eager, step, output)

    regionally_compile(engine, dynamic=dynamic)
    rows, compiled = evaluate("compiled")
    set_forward_context_denoise_step_idx(step)
    with torch.inference_mode():
        row = rows[step]
        inputs = rollout_inputs(row["latent"].bfloat16(), row["timestep"], prompts)
        _, compiled["execution"] = trace_forward(engine, inputs[0], rollout=True, compiled=True)
    return {
        "eager": base,
        "compiled": compiled,
        "operators": operators,
        "fixed_action_compile_delta": compile_delta(engine, prompts, setup, eager),
    }, rows[setup.window.start]


def training_model(trainer, rank):
    from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision
    from verl.utils.fsdp_utils import get_fsdp_wrap_policy
    from verl_omni.workers.engine.lora_adapter_mixin import apply_lora_dtype

    trainer.requires_grad_(rank == 0)
    if rank:
        from peft import LoraConfig

        targets = ["to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"]
        trainer.add_adapter(
            LoraConfig(
                r=rank, lora_alpha=rank, target_modules=targets, init_lora_weights="gaussian"
            )
        )
        # FSDP casts FP32 master factors for computation, not the activations to FP32.
        apply_lora_dtype(trainer, torch.float32)
    trainer.train()
    trainer.enable_gradient_checkpointing()
    return FullyShardedDataParallel(
        trainer,
        device_id=torch.cuda.current_device(),
        auto_wrap_policy=get_fsdp_wrap_policy(
            trainer, {"min_num_params": 10000}, is_lora=bool(rank)
        ),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32
        ),
    )


def benchmark(trainer, engine, prompts, setup, row, rank):
    from verl_omni.pipelines.wan22_dance_grpo import Wan22DanceGRPO
    from verl_omni.trainer.diffusion.diffusion_algos import FlowGRPOLoss

    cfg = setup.config
    x, t = row["latent"], row["timestep"]
    actor, rollout = model_inputs(trainer, cfg, x, t, prompts)
    fixed = {
        "all_latents": torch.stack((x, row["next_latent"]), dim=1),
        "all_timesteps": t.reshape(1, 1),
    }
    trainer = training_model(trainer, rank)
    old = row["actor_logp"]
    advantages = torch.ones_like(old)
    scheduler = copy.copy(setup.scheduler)
    scheduler.set_begin_index(setup.window.start)
    rng = torch.Generator(device=x.device).set_state(row["window_rng"])

    @torch.inference_mode()
    def denoise():
        v = predict(engine, rollout, cfg.pipeline.true_cfg_scale, step=setup.window.start)
        # Preserve the sequential scheduler path and repeat the same random draw.
        copy.copy(scheduler).step(
            v,
            t,
            x,
            generator=rng.clone_state(),
            return_dict=False,
            noise_level=cfg.algo.noise_level,
            sde_type=cfg.algo.sde_type,
        )

    def train():
        logp, *_ = Wan22DanceGRPO.forward_and_sample_previous_step(
            trainer, setup.scheduler, cfg, *actor, fixed, 0
        )
        loss, _ = FlowGRPOLoss.compute_loss(
            old_log_prob=old,
            log_prob=logp,
            advantages=advantages,
            config=cfg,
        )
        loss.backward()
        trainer.zero_grad(set_to_none=True)

    return measure_steps({"denoise": denoise, "train": train})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=["wan13-short", "wan13-long", "wan5-recipe"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    is_small = args.fixture.startswith("wan13")
    checkpoint = "wan2.1-t2v-1.3b" if is_small else "wan2.2-ti2v-5b"
    fixture = require_fixture(args.fixture, checkpoint)
    root = args.root / checkpoint
    profile = verify_snapshot(root, checkpoint)
    output = args.out / args.fixture
    output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(fixture["seeds"]["data"])
    report = {
        "fixture": args.fixture,
        "fixture_sha256": fixture_fingerprint(fixture),
        "weights_sha256": profile["bf16_sha256"],
        "revision": profile["revision"],
        "topology": "single GPU, TP=PP=SP=1",
        **environment(
            packages=("torch", "diffusers", "transformers", "vllm", "triton", "peft"),
            sources=("vllm_omni", "verl_omni"),
        ),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with omni_context(root) as config:
        prompts, setup, seeds = prepare(root, fixture, output)
        trainer, engine = load_models(root, profile)
        dynamic = config.diffusion_compile_dynamic
        scores, row = compare_modes(trainer, engine, prompts, setup, output, dynamic)
        rank = 16 if is_small else 0
        report.update(
            scores,
            rng=seeds,
            sde_window=[setup.window.start, setup.window.stop],
            noise_level=setup.config.algo.noise_level,
            timing_config=dict(
                step=setup.window.start,
                rollout="compiled",
                compile_dynamic=dynamic,
                trainer="eager",
                gradient_checkpointing=True,
                fsdp="FSDP1",
                param_dtype="bfloat16",
                lora_master_dtype="float32" if rank else None,
                loss="dance_grpo",
                advantage=1.0,
                lora_rank=rank,
            ),
            timing=benchmark(trainer, engine, prompts, setup, row, rank),
        )
    report["artifacts"] = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("inputs.safetensors", "rope.safetensors")
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.fixture, report["timing"]["median_ms"], flush=True)


__all__ = [
    "SamplingPlan",
    "benchmark",
    "capture",
    "capture_once",
    "compare_modes",
    "compile_delta",
    "encode",
    "execution",
    "initial_conditions",
    "load_models",
    "load_trainer",
    "main",
    "model_inputs",
    "omni_context",
    "predict",
    "predict_branches",
    "prepare",
    "probe",
    "rollout_inputs",
    "run_pair",
    "summarize",
    "trace_forward",
    "training_model",
    "validate_trajectory",
]

if __name__ == "__main__":
    main()
