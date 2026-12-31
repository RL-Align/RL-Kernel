# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared Wan model loading, rollout inputs and DanceGRPO step transitions."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any, NamedTuple

import torch

from rl_engine.models.wan.bf16_digest import weights_digest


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


def load_trainer(root, profile):
    """Use the same BF16 parameters and FP32 RoPE buffers for recording and replay."""
    from diffusers import WanTransformer3DModel
    from verl_omni.workers.engine.fsdp.diffusers_impl import _cast_loaded_diffusers_module

    trainer = WanTransformer3DModel.from_pretrained(
        str(root), subfolder="transformer", torch_dtype=torch.bfloat16
    )
    _cast_loaded_diffusers_module(trainer, torch.bfloat16, preserve_fp32_modules=False)
    if weights_digest(trainer.state_dict()) != profile["bf16_sha256"]:
        raise ValueError("Wan BF16 weights differ from row 01")
    trainer.set_attention_backend("native")
    return trainer.eval()


def load_models(root, profile):
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel as OmniWan,
    )

    trainer = load_trainer(root, profile)
    config = {
        k: v for k, v in profile["config"].items() if not k.startswith("_") and k != "qk_norm"
    }
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        engine = OmniWan(**config)
    loaded = engine.load_weights(trainer.state_dict().items())
    missing = set(dict(engine.named_parameters())) - loaded
    if missing:
        raise ValueError(f"unloaded vLLM-Omni weights: {sorted(missing)}")
    return trainer.cuda(), engine.eval()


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


def prepare(root, fixture, output=None):
    """Prepare the first V1 sample and optionally persist its initial conditions."""
    from omegaconf import OmegaConf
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
    if output is not None:
        from safetensors.torch import save_file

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


def predict_branches(model, inputs, scale):
    from verl_omni.pipelines.wan22_dance_grpo.common import apply_cfg

    positive, negative = (model(**branch)[0] for branch in inputs)
    return dict(positive=positive, negative=negative, cfg=apply_cfg(positive, negative, scale))


def predict(model, inputs, scale, *, step=None):
    if step is not None:
        from vllm_omni.diffusion.forward_context import set_forward_context_denoise_step_idx

        set_forward_context_denoise_step_idx(step)
    return predict_branches(model, inputs, scale)["cfg"].float()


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
