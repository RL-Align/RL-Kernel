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
from contextlib import contextmanager, nullcontext
from cProfile import Profile
from pathlib import Path
from typing import Any, NamedTuple

import torch

from rl_engine.models.wan import fixture_fingerprint, require_fixture, verify_snapshot
from rl_engine.models.wan.bf16_digest import weights_digest
from rl_engine.moe.contract import tensor_bytes, tensor_sha256
from rl_engine.validation.models.native_reference import differences, environment, measure_steps


class SamplingPlan(NamedTuple):
    config: Any
    scheduler: Any
    rng: torch.Generator
    initial: torch.Tensor
    window: range


@contextmanager
def omni_context(root):
    from vllm.config import set_current_vllm_config
    from vllm.utils.network_utils import get_open_port
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig, parse_attention_config
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config

    config = OmniDiffusionConfig(
        model=str(root),
        model_class_name="WanPipeline",
        diffusion_attention_config=parse_attention_config(attention_backend="TORCH_SDPA"),
    )
    vllm = create_diffusion_vllm_config(torch.device("cuda:0"), config)
    with (
        set_current_vllm_config(vllm),
        set_current_diffusion_config(config),
        set_forward_context(vllm_config=vllm, omni_diffusion_config=config),
    ):
        parallel_state.init_distributed_environment(1, 0, f"tcp://127.0.0.1:{get_open_port()}", 0)
        try:
            parallel_state.initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=1)
            yield config
        finally:
            parallel_state.destroy_distributed_env()


def load_models(root, profile):
    from diffusers import WanTransformer3DModel
    from verl_omni.workers.engine.fsdp.diffusers_impl import _cast_loaded_diffusers_module
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel as OmniWan,
    )

    trainer = WanTransformer3DModel.from_pretrained(
        str(root), subfolder="transformer", torch_dtype=torch.bfloat16
    )
    _cast_loaded_diffusers_module(trainer, torch.bfloat16, preserve_fp32_modules=False)
    weights = trainer.state_dict()
    if weights_digest(weights) != profile["bf16_sha256"]:
        raise ValueError("Wan BF16 weights differ from row 01")
    trainer.set_attention_backend("native")
    config = {
        k: v for k, v in profile["config"].items() if not k.startswith("_") and k != "qk_norm"
    }
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        engine = OmniWan(**config)
    loaded = engine.load_weights(weights.items())
    missing = set(dict(engine.named_parameters())) - loaded
    if missing:
        raise ValueError(f"unloaded vLLM-Omni weights: {sorted(missing)}")
    return trainer.cuda().eval(), engine.eval()


@torch.no_grad()
def encode(root, fixture):
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    encoder = (
        UMT5EncoderModel.from_pretrained(root / "text_encoder", dtype=torch.bfloat16).cuda().eval()
    )
    length = fixture["text_tokens"]

    # Match the public user-only chat template. Pad features only after T5.
    def branch(text):
        ids = tokenizer(
            text + "</s>",
            add_special_tokens=False,
            max_length=length,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        hidden = encoder(ids.cuda()).last_hidden_state
        return ids, torch.nn.functional.pad(hidden, (0, 0, 0, length - ids.shape[1]))

    ids, positive = branch(fixture["prompt"])
    _, negative = branch(fixture["negative_prompt"])
    return ids, (positive, negative)


def execution(events, blocks, *, compiled, rollout, native_calls=0):
    """Inductor calls the lowered SDPA op directly. Never count both levels."""
    counts = Counter(e.name for e in events)
    regions = sum(n for name, n in counts.items() if name.startswith("Torch-Compiled Region"))
    backends = {
        k: n
        for k, n in counts.items()
        if k.startswith("aten::_scaled_dot_product_") and "attention" in k
    }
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


def initial_conditions(fixture, latent_seed, sampling_seed, device):
    """Match init_same_noise=True. Sampling never consumes the latent generator."""
    spec = fixture["sampler"]
    latent_rng = torch.Generator(device=device).manual_seed(latent_seed)
    rng = torch.Generator(device=device).manual_seed(sampling_seed)
    shape = [fixture["latent"][k] for k in ("channels", "frames", "height", "width")]
    x = torch.randn((1, *shape), device=device, generator=latent_rng)
    if "sde_window_size" in spec:
        width = spec["sde_window_size"]
        lo, hi = spec["sde_window_range"]
        first = int(torch.randint(lo, hi - width + 1, (1,), generator=rng, device=device))
        window = range(first, first + width)
    else:
        window = range(spec["num_inference_steps"] - 1)
    return rng, x, window


def prepare(root, fixture, output):
    """Record the inputs for the first sample of V1 training step one."""
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from verl_omni.agent_loop.utils import derive_rollout_seed
    from verl_omni.pipelines.wan22_dance_grpo import Wan22DanceGRPO
    from verl_omni.pipelines.wan22_dance_grpo.common import seed_from_prompt_ids

    ids, prompts = encode(root, fixture)
    seeds = dict(fixture["seeds"], global_step=1, rollout_index=0, init_same_noise=True)
    seeds["latent"] = seed_from_prompt_ids(ids, global_steps=seeds["global_step"])
    seeds["sampling"] = derive_rollout_seed(seeds["rollout"], rollout_index=seeds["rollout_index"])
    spec = fixture["sampler"]
    cfg = OmegaConf.create(
        {
            "local_path": str(root),
            "pipeline": {**spec, "true_cfg_scale": spec["cfg_scale"]},
            "algo": {
                "noise_level": spec.get("noise_level", 1.2),
                "sde_type": spec.get("sde_type", "dance_sde"),
            },
            "diffusion_loss": {"clip_ratio": 0.0001, "adv_clip_max": 5.0},
        }
    )
    scheduler = Wan22DanceGRPO.build_scheduler(cfg)
    rng, x, window = initial_conditions(fixture, seeds["latent"], seeds["sampling"], "cuda")
    save_file(
        {
            "positive": prompts[0],
            "negative": prompts[1],
            "initial": x,
            "prompt_ids": ids,
            "sampling_rng": rng.get_state(),
            "timesteps": scheduler.timesteps,
            "sigmas": scheduler.sigmas,
        },
        output / "inputs.safetensors",
    )
    return prompts, SamplingPlan(cfg, scheduler, rng, x, window), seeds


def model_inputs(trainer, cfg, x, t, prompts):
    from verl_omni.pipelines.wan22_dance_grpo import Wan22DanceGRPO

    x = x.bfloat16()
    actor = Wan22DanceGRPO.prepare_model_inputs(
        module=trainer,
        model_config=cfg,
        latents=x[:, None],
        timesteps=t.reshape(1, 1),
        prompt_embeds=prompts[0],
        negative_prompt_embeds=prompts[1],
        prompt_embeds_mask=None,
        negative_prompt_embeds_mask=None,
        micro_batch=None,
        step=0,
    )
    # Only the trainer adapter truncates fractional timesteps.
    return actor, rollout_inputs(x, t, prompts)


def rollout_inputs(x, t, prompts):
    return tuple(
        dict(hidden_states=x, timestep=t.reshape(1), encoder_hidden_states=p, return_dict=False)
        for p in prompts
    )


def predict(model, inputs, scale, *, step=None):
    from verl_omni.pipelines.wan22_dance_grpo.common import apply_cfg

    if step is not None:
        from vllm_omni.diffusion.forward_context import set_forward_context_denoise_step_idx

        set_forward_context_denoise_step_idx(step)
    positive, negative = (model(**branch)[0] for branch in inputs)
    return apply_cfg(positive, negative, scale).float()


@torch.no_grad()
def run_pair(trainer, engine, prompts, setup):
    cfg, x = setup.config, setup.initial
    scheduler = copy.copy(setup.scheduler)
    generator = setup.rng.clone_state()
    scheduler.set_begin_index(0)
    rows = []
    for i, t in enumerate(scheduler.timesteps):
        actor, rollout = model_inputs(trainer, cfg, x, t, prompts)
        with torch.inference_mode():
            engine_v = predict(engine, rollout, cfg.pipeline.true_cfg_scale, step=i)
        trainer_v = predict(trainer, actor, cfg.pipeline.true_cfg_scale)
        active = i in setup.window
        kwargs = dict(
            noise_level=cfg.algo.noise_level if active else 0.0,
            sde_type=cfg.algo.sde_type,
            return_logprobs=active,
        )
        row = dict(
            latent=x,
            timestep=t,
            actor_timestep=actor[0]["timestep"],
            velocity=engine_v,
            actor_velocity=trainer_v,
        )
        if i == setup.window.start:
            row["window_rng"] = generator.get_state()
        action, logp, mean, _ = scheduler.step(
            engine_v, t, x, generator=generator, return_dict=False, **kwargs
        )
        # Score exactly the action that was sampled. Never resample on the trainer.
        _, actor_logp, actor_mean, _ = scheduler.sample_previous_step(
            model_output=trainer_v, sample=x, timestep=t.reshape(1), prev_sample=action, **kwargs
        )
        row.update(next_latent=action, mean=mean, actor_mean=actor_mean)
        if active:
            row.update(logp=logp, actor_logp=actor_logp)
        rows.append(row)
        x = action
    return rows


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


if __name__ == "__main__":
    main()
