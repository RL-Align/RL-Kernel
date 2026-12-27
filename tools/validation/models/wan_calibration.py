# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan native calibration for RFC #1352, row 03(b).

Run record, replay, then limits per Phase A fixture. Only record needs both engines.
Use time to benchmark a recorded block in isolation. See also the record/replay
split in Cosmos3 #1529 (abinzzz, 3823101a).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.wan import (
    expected_transformer_schema,
    fixture_fingerprint,
    load_checkpoint_profile,
    require_fixture,
    verify_snapshot,
)
from rl_engine.models.wan.bf16_digest import weights_digest
from rl_engine.models.wan.checkpoint_identity import INDEX_PATH, sha256_hex
from rl_engine.moe.contract import tensor_sha256
from rl_engine.reference.norm.wan_adaln_gate import wan_block_modulation_reference_fp32
from rl_engine.validation.common.artifacts import (
    check_tensors,
    load_shard,
    save_shard,
    sha256_file,
    write_json,
)
from rl_engine.validation.common.native_limits import (
    METRICS,
    compare_shards,
    freeze_limits,
    measure_errors,
    verify_holdout,
)
from rl_engine.validation.models import wan_reference as native
from rl_engine.validation.models.native_reference import (
    check_sdpa_backends,
    measure_steps,
    profile_sdpa,
    provenance,
)
from rl_engine.validation.operators.wan_attention_fa4 import strict_fp32_context

BLOCK = 15
INPUTS = ("hidden_states", "encoder_hidden_states", "time_proj")
VELOCITIES = ("positive", "negative", "cfg")
PRECISIONS = {"bf16": torch.bfloat16, "fp32": torch.float32}
CUDA_SDPA = {
    torch.bfloat16: SDPBackend.FLASH_ATTENTION,
    torch.float32: SDPBackend.EFFICIENT_ATTENTION,
}
CPU_SDPA = {
    "aten::_scaled_dot_product_attention_math",
    "aten::_scaled_dot_product_flash_attention_for_cpu",
}
CUBLAS_WORKSPACE = ":4096:8"
FIXTURES = ("wan13-short", "wan13-long", "wan5-recipe")
# Seeds 42–57 were used in the 5B diagnostic sweep.
HOLDOUT_SEEDS = range(58, 122)
FP32_TAPS = {"norm1", "norm2", "norm3", "modulation"}
# Observe functional operations at the input of the next module.
TAP_INPUTS = {
    "attn1.to_q": "attn1.input",
    "attn2.to_q": "attn2.input",
    "attn1.to_out.0": "attn1.sdpa",
    "attn2.to_out.0": "attn2.sdpa",
    "norm2": "attn1.residual",
    "norm3": "attn2.residual",
    "ffn.net.0": "ffn.input",
}
LORA = dict(r=16, lora_alpha=24, lora_dropout=0.0)


def _invalidate(folder):
    for name in ("limits.json", "digests.json", "diagnostics.json"):
        (folder / name).unlink(missing_ok=True)


def _provenance(*sources):
    files = {"runner_sha256": __file__, "native_runner_sha256": native.__file__}
    return provenance(*sources, files=files)


def _input_id(data):
    # A different sampled action or upstream gradient is not a new model input.
    if "all_latents" in data:
        x = data["all_latents"][:, 0].bfloat16()
        keys = ("all_timesteps", "prompt_embeds", "negative_prompt_embeds")
        return weights_digest({"all_latents": x, **{k: data[k] for k in keys}})
    return weights_digest({k: data[k] for k in INPUTS})


def _execution_config(device):
    """The numerical contract is independent of the runner's source digest."""
    kind = torch.device(device).type
    return {
        "device": kind,
        "deterministic_algorithms": True,
        "cublas_workspace_config": CUBLAS_WORKSPACE if kind == "cuda" else None,
        "sdpa": {
            label: CUDA_SDPA[dtype].name if kind == "cuda" else "native"
            for label, dtype in PRECISIONS.items()
        },
    }


def _require_execution(device, *records):
    expected = _execution_config(device)
    if any(record.get("execution") != expected for record in records):
        raise ValueError("missing or incompatible Wan execution settings")
    return expected


@contextmanager
def _precision(device):
    cuda = torch.device(device).type == "cuda"
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    # Changing the environment cannot reconfigure an existing cuBLAS handle.
    if cuda and torch.cuda.is_initialized() and workspace != CUBLAS_WORKSPACE:
        raise RuntimeError("start calibration in a fresh process before CUDA initialization")

    # Select highest before changing CUDA TF32 flags, including on BF16-capable CPUs.
    previous = torch.get_float32_matmul_precision()
    try:
        if cuda:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
        from diffusers.models.attention_dispatch import attention_backend

        torch.set_float32_matmul_precision("highest")
        with strict_fp32_context(device), attention_backend("native"):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)
        if cuda:
            if workspace is None:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            else:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace


@contextmanager
def _execution(device, dtype):
    """Pin DiT attention independently of import order, including checkpoint recomputation."""
    cuda = torch.device(device).type == "cuda"
    if cuda and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE:
        raise RuntimeError(f"CUDA calibration requires CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE}")
    backend = sdpa_kernel(CUDA_SDPA[dtype]) if cuda else nullcontext()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with backend:
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _branches(data, dtype):
    if any(data[k].dtype != torch.float32 for k in ("all_latents", "all_timesteps")):
        raise ValueError("expected FP32 latents and untruncated scheduler timesteps")
    prompts = data["prompt_embeds"], data["negative_prompt_embeds"]
    if any(p.dtype != torch.bfloat16 for p in prompts):
        raise ValueError("expected BF16 text features")
    # Both paths start from the same BF16 model input, even on the FP32 replay.
    x = data["all_latents"][:, 0].bfloat16().to(dtype)
    return native.rollout_inputs(x, data["all_timesteps"], (p.to(dtype) for p in prompts))


def _objective(model, setup, data):
    from verl_omni.pipelines.wan22_dance_grpo import Wan22DanceGRPO
    from verl_omni.trainer.diffusion.diffusion_algos import FlowGRPOLoss

    logp, *_ = Wan22DanceGRPO.forward_and_sample_previous_step(
        model, setup.scheduler, setup.config, *_branches(data, torch.bfloat16), data, 0
    )
    loss, _ = FlowGRPOLoss.compute_loss(
        old_log_prob=logp.detach(),
        log_prob=logp,
        advantages=torch.ones_like(logp),
        config=setup.config,
    )
    return loss


def capture(block, objective):
    """Start autograd at the positive branch output of a frozen DiT, before CFG."""
    inputs = {}

    def tap(module, args, output):
        if inputs:
            return
        hidden, text, time, (cos, sin) = args
        inputs.update(
            hidden_states=hidden, encoder_hidden_states=text, time_proj=time, cos=cos, sin=sin
        )
        inputs["output"] = output.detach().requires_grad_()
        return inputs["output"]

    with block.register_forward_hook(tap):
        loss = objective()
    output = inputs.pop("output")
    (dy,) = torch.autograd.grad(loss, output)
    inputs.update(dy=dy, dy_fp32=dy.float())
    return inputs, tensor_sha256(output)


def _sampling_plan(fixture, *, pilot=False):
    """Prompt, rollout seed, steps and role. Keep the original p0–p3 trajectory IDs."""
    first = fixture["prompt"]
    boat = "A sailboat turning around a lighthouse, wide shot."
    owl = "An owl flying through a sunlit forest, slow motion."
    violin = "A street musician playing violin in the rain."
    if fixture["fixture_id"] != "wan5-recipe":
        seed = fixture["seeds"]["rollout"]
        plan = (
            (first, seed, (1, 5), "calibration"),
            (boat, seed + 1, (2, 6), "calibration"),
            (owl, seed + 2, (3, 7), "calibration"),
            (violin, seed + 3, (4,), "holdout"),
        )
    else:
        # The native H100 SDE windows starting at 0/1/2/3 get 3/1/1/3 trajectories.
        plan = (
            (first, 42, (3, 4), "calibration"),
            (boat, 43, (3, 4), "calibration"),
            (owl, 44, (1, 2), "calibration"),
            (violin, 45, (0,), "regression"),
            (first, 51, (0, 1), "calibration"),
            (boat, 54, (0, 1), "calibration"),
            (owl, 55, (0, 1), "calibration"),
            (first, 46, (2, 3), "calibration"),
            (owl, 47, (3, 4), "calibration"),
            ("A yellow tram climbing a cobbled street at dawn.", None, (0, 1), "holdout"),
            ("Two kayaks crossing a glacial lake, aerial view.", None, (3, 4), "holdout"),
        )
    if pilot:
        prompt, seed, steps, role = plan[0]
        return ((prompt, seed, steps[:1], role),)
    return plan


def _holdout_seeds(fixture, device):
    """Choose the first unused seeds by native window alone, before any model runs."""
    from verl_omni.agent_loop.utils import derive_rollout_seed

    chosen = {}
    for seed in HOLDOUT_SEEDS:
        # The window and latent have independent generators. Do not reuse the probe RNG.
        _, _, window = native.initial_conditions(fixture, 0, derive_rollout_seed(seed, 0), device)
        chosen.setdefault(window.start, seed)
        if 0 in chosen and 3 in chosen:
            return chosen
    raise ValueError("could not draw both 5B holdout windows")


def _sampling_metadata(sample, timestep):
    # Bind the scheduler's FP32 value and the actual seeds to the input shard.
    if timestep.dtype != torch.float32 or timestep.shape != (1, 1):
        raise ValueError("expected a single FP32 scheduler timestep")
    return dict(
        step=sample["step"],
        window=sample["window"],
        seeds=sample["seeds"],
        timestep=timestep.item(),
    )


def _check_sampling(folder, samples):
    # Read only the header and timestep, even for the last trajectory.
    for sample in samples:
        path = folder / sample["name"] / "model_input.safetensors"
        with safe_open(path, framework="pt") as shard:
            saved = (shard.metadata() or {}).get("sampling")
            expected = _sampling_metadata(sample, shard.get_tensor("all_timesteps"))
            if not saved or json.loads(saved) != expected:
                raise ValueError(f"{sample['name']}: sampling metadata mismatch")


def _transitions(root, folder, fixture, trainer, engine, pilot):
    """Keep overlapping steps distinct by indexing trajectories, not prompts."""
    plan = _sampling_plan(fixture, pilot=pilot)
    wan5 = fixture["fixture_id"] == "wan5-recipe"
    holdouts = _holdout_seeds(fixture, trainer.device) if wan5 and not pilot else {}
    samples, plans = [], {}
    for i, (prompt, seed, steps, role) in enumerate(plan):
        if seed is None:
            seed = holdouts[steps[0]]
        shift = seed - fixture["seeds"]["rollout"]
        seeds = {k: v + shift for k, v in fixture["seeds"].items()}
        text, setup, rng = native.prepare(root, dict(fixture, prompt=prompt, seeds=seeds))
        if wan5 and tuple(setup.window) != (steps[0], steps[0] + 1):
            raise ValueError(f"unexpected SDE window for seed {seed}: {setup.window}")
        with _execution(trainer.device, torch.bfloat16):
            rows = native.run_pair(trainer, engine, text, setup)
        for step in steps:
            row = rows[step]
            name = f"p{i}-s{step}"
            plans[name] = setup
            path = folder / name
            path.mkdir()
            data = dict(
                all_latents=torch.stack((row["latent"], row["next_latent"]), dim=1),
                all_timesteps=row["timestep"].reshape(1, 1),
                prompt_embeds=text[0],
                negative_prompt_embeds=text[1],
            )
            sample = dict(name=name, prompt=prompt, step=step, seeds=rng, role=role)
            metadata = None
            if wan5:
                sample["window"] = list(setup.window)
                record = _sampling_metadata(sample, data["all_timesteps"])
                metadata = {"sampling": json.dumps(record, sort_keys=True)}
            sample["model_id"] = _input_id(data)
            sample["model_input"] = save_shard(
                path / "model_input.safetensors", data, metadata=metadata
            )
            samples.append(sample)
    return samples, plans


def record(root, folder, fixture, pilot):
    profile = verify_snapshot(root, fixture["checkpoint_id"])
    info = _provenance("verl_omni", "vllm_omni")
    with native.omni_context(root):
        trainer, engine = native.load_models(root, profile)
        info["execution"] = _execution_config(trainer.device)
        trainer.requires_grad_(False)
        samples, plans = _transitions(root, folder, fixture, trainer, engine, pilot)
        del engine
    trainer.enable_gradient_checkpointing()
    for sample in samples:
        path = folder / sample["name"]
        data = load_shard(
            path / "model_input.safetensors", sample["model_input"], str(trainer.device)
        )
        objective = partial(_objective, trainer, plans[sample["name"]], data)
        with _execution(trainer.device, torch.bfloat16):
            inputs, sample["output"] = capture(trainer.blocks[BLOCK], objective)
        tables = {k: inputs.pop(k) for k in ("cos", "sin")}
        if sample is samples[0]:
            rope = save_shard(folder / "rope.safetensors", tables)
            rope_values = weights_digest(tables)
        elif weights_digest(tables) != rope_values:
            raise ValueError("RoPE changed within the fixture")
        sample["block_id"] = _input_id(inputs)
        sample["block_input"] = save_shard(path / "block_input.safetensors", inputs)
    calibration_samples(samples, fixture, pilot=pilot)
    info.update(fixture=fixture_fingerprint(fixture), weights=profile["bf16_sha256"], pilot=pilot)
    write_json(folder / "samples.json", dict(info, block=BLOCK, rope=rope, samples=samples))


def _allowed_sdpa(device, dtype):
    if torch.device(device).type == "cuda":
        return {"aten::_scaled_dot_product_" + CUDA_SDPA[dtype].name.lower()}
    return CPU_SDPA


def _check_sdpa(kernels, blocks, device, dtype):
    check_sdpa_backends(
        kernels, expected_calls=2 * blocks, allowed_backends=_allowed_sdpa(device, dtype)
    )


def _profile(forward, blocks, operand):
    return profile_sdpa(
        forward,
        expected_calls=2 * blocks,
        allowed_backends=_allowed_sdpa(operand.device.type, operand.dtype),
    )


def _block_inputs(data, dtype):
    for name in (*INPUTS, "dy"):
        if data[name].dtype != torch.bfloat16:
            raise ValueError(f"{name} must be BF16")
    if any(data[k].dtype != torch.float32 for k in ("cos", "sin", "dy_fp32")):
        raise ValueError("expected FP32 RoPE and upstream gradient copy")
    if not torch.equal(data["dy"].float(), data["dy_fp32"]):
        raise ValueError("BF16 and FP32 must share the same dY")
    x = {k: data[k].detach().to(dtype).requires_grad_() for k in INPUTS}
    return x, (data["cos"], data["sin"]), data["dy"].to(dtype)


def replay_block(block, data, expected):
    """Tap native operators without replacing the forward or its backward graph."""
    import diffusers.models.transformers.transformer_wan as wan

    dtype = block.scale_shift_table.dtype
    x, rope, dy = _block_inputs(data, dtype)
    taps = {
        "modulation": wan_block_modulation_reference_fp32(
            block.scale_shift_table.detach(), x["time_proj"].detach()
        )
    }
    dispatch = wan.dispatch_attention_fn

    def attention(query, key, value, **kwargs):
        if "rope_q" not in taps:
            taps.update(rope_q=query.detach(), rope_k=key.detach())
        return dispatch(query, key, value, **kwargs)

    def save(name, module, args, output):
        taps[name] = output.detach()
        if name in TAP_INPUTS:
            # Diffusers widens both residuals on entry to the following LayerNorm.
            taps[TAP_INPUTS[name]] = args[0].detach().to(dtype)

    with ExitStack() as hooks:
        for name, module in block.named_modules():
            if hasattr(module, "weight") or name == "ffn.net.0":
                hooks.enter_context(module.register_forward_hook(partial(save, name)))
        hooks.enter_context(patch.object(wan, "dispatch_attention_fn", attention))
        output, kernels = _profile(lambda: block(*x.values(), rope), 1, dy)
    if dtype == torch.bfloat16 and tensor_sha256(output) != expected:
        raise ValueError("BF16 replay differs from the recorded block output")
    leaves = x | dict(block.named_parameters())
    grads = torch.autograd.grad(output, tuple(leaves.values()), dy)
    taps["output"] = output.detach()
    taps.update({f"grad.{k}": g for k, g in zip(leaves, grads, strict=True)})
    return taps, kernels


def _parameters(config):
    prefix = f"blocks.{BLOCK}."
    return {
        name.removeprefix(prefix): spec.shape
        for name, spec in expected_transformer_schema(config).items()
        if name.startswith(prefix)
    }


def _load_block(root, profile):
    """Read only shards containing the middle block. Never allocate a second DiT."""
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    config = profile["config"]

    def checked(path):
        if sha256_file(root / path) != profile["files"][path]["sha256"]:
            raise ValueError(f"checkpoint digest mismatch: {path}")
        return root / path

    mapping = json.loads(checked(INDEX_PATH).read_text())["weight_map"]
    heads = config["num_attention_heads"]
    with torch.device("meta"):
        block = WanTransformerBlock(
            heads * config["attention_head_dim"],
            config["ffn_dim"],
            heads,
            cross_attn_norm=config["cross_attn_norm"],
            eps=config["eps"],
        )
    weights = {}
    with ExitStack() as stack:
        shards = {}
        for name in _parameters(config):
            key = f"blocks.{BLOCK}.{name}"
            filename = mapping[key]
            if filename not in shards:
                path = checked("transformer/" + filename)
                shards[filename] = stack.enter_context(safe_open(path, framework="pt"))
            weights[name] = shards[filename].get_tensor(key).bfloat16()
    block.load_state_dict(weights, assign=True)
    return block.eval()


def _projections(config):
    """All ten linear projections per block, with their original (out, in) shapes."""
    return {
        name.removesuffix(".weight"): spec.shape
        for name, spec in expected_transformer_schema(config).items()
        if name.startswith("blocks.") and name.endswith(".weight") and len(spec.shape) == 2
    }


def _add_adapter(model, path):
    """Keep the FP32 factors for publication. Both arms use their BF16 values."""
    from peft import LoraConfig

    model.add_adapter(LoraConfig(**LORA, target_modules=list(_projections(model.config))))
    generator = torch.Generator().manual_seed(1352)
    factors = {}
    for name, param in model.named_parameters():
        if ".lora_" in name:
            scale = 1 / 16 if ".lora_A." in name else 0.001
            factor = torch.randn(param.shape, generator=generator) * scale
            factors[name] = factor
            param.data = factor.to(param.device, torch.bfloat16)
    model.eval().requires_grad_(False)
    return save_shard(path, factors)


def _check_active_adapter(model):
    from peft.tuners.lora import LoraLayer

    for name in _projections(model.config):
        layer = model.get_submodule(name)
        if (
            not isinstance(layer, LoraLayer)
            or layer.disable_adapters
            or layer.merged
            or "default" not in layer.active_adapters
        ):
            raise ValueError(f"{name}: expected active, unmerged LoRA")


def _inputs(folder, sample, kind, *, check_id=True):
    key = f"{kind}_input"
    path = folder / sample["name"] / f"{key}.safetensors"
    data = load_shard(path, sample[key])
    if check_id and _input_id(data) != sample[f"{kind}_id"]:
        raise ValueError(f"{sample['name']}: {kind} input identity mismatch")
    return data


def _specs(config, fixture, dtype=torch.bfloat16):
    """Derive (shape, dtype) contracts from the pinned model and patch grid."""
    heads, dim = config["num_attention_heads"], config["attention_head_dim"]
    video = (1, fixture["tokens"], heads * dim)
    text = (1, fixture["text_tokens"], heads * dim)
    time = (1, 6, heads * dim)
    ffn = (*video[:2], config["ffn_dim"])
    params = _parameters(config)
    names = {k.removesuffix(".weight") for k in params if k.endswith(".weight")}
    shapes = dict.fromkeys(names | FP32_TAPS | set(TAP_INPUTS.values()) | {"output"}, video)
    shapes.update({f"grad.{k}": shape for k, shape in params.items()})
    shapes.update(
        {f"grad.{k}": shape for k, shape in zip(INPUTS, (video, text, time), strict=True)}
    )
    for name in ("attn2.to_k", "attn2.to_v", "attn2.norm_k"):
        shapes[name] = text
    shapes["ffn.net.0"] = shapes["ffn.net.0.proj"] = ffn
    shapes["modulation"] = time
    shapes["rope_q"] = shapes["rope_k"] = (*video[:2], heads, dim)
    block = {k: (shape, torch.float32 if k in FP32_TAPS else dtype) for k, shape in shapes.items()}
    x = fixture["latent"]
    velocity = (1, config["out_channels"], x["frames"], x["height"], x["width"])
    return block, dict.fromkeys(VELOCITIES, (velocity, dtype))


def _check_rope(model, data, rope):
    tables = model.rope(data["all_latents"][:, 0])
    for key, table in zip(("cos", "sin"), tables, strict=True):
        if table.dtype != torch.float32 or not torch.equal(table, rope[key]):
            raise ValueError("model RoPE differs from the recorded FP32 tables")


def _run_sample(module, kind, data, rope, sample, dtype, scale, check_rope):
    with _execution(next(module.parameters()).device, dtype):
        if kind == "block":
            return replay_block(module, data | rope, sample["output"])
        if check_rope:
            _check_rope(module, data, rope)
        branches = _branches(data, dtype)
        with torch.no_grad():
            return _profile(
                partial(native.predict_branches, module, branches, scale),
                2 * len(module.blocks),
                module.patch_embedding.weight,
            )


def _replay_arm(module, arm, folder, samples, rope, specs_by_dtype, *, scale=None):
    """Stream calibration shards to disk and compare each check with its own BF16 tensors."""
    device = next(module.parameters()).device
    kind = "block" if arm == "block" else "model"
    runs, held = {}, {}
    if any(p.dtype != torch.bfloat16 for p in module.parameters()):
        raise ValueError("replay must start with BF16 weights")
    for label, dtype in PRECISIONS.items():
        if dtype == torch.float32:
            module.float()
        if arm == "lora":
            _check_active_adapter(module)
        specs = specs_by_dtype[dtype]
        check_id = dtype == torch.bfloat16 and arm != "lora"
        for sample in samples:
            name = sample["name"]
            data = _inputs(folder, sample, kind, check_id=check_id)
            data = {k: v.to(device) for k, v in data.items()}
            tensors, kernels = _run_sample(
                module, kind, data, rope, sample, dtype, scale, sample is samples[0]
            )
            check_tensors(tensors, specs)
            run = runs.setdefault(name, {})
            if sample["role"] != "calibration":
                pair = held.setdefault(name, {})
                for k, tensor in tensors.items():
                    value = tensor.cpu()
                    if dtype == torch.float32:
                        run.setdefault("errors", {})[k] = measure_errors(
                            pair[k], value, allow_zero_reference=False
                        )
                    pair[k] = value
                digest = weights_digest(pair)
                if dtype == torch.float32:
                    run["errors"] = _named_errors(run["errors"])
                    pair.clear()
            else:
                digest = save_shard(folder / name / f"{arm}.{label}.safetensors", tensors)
            run[label] = dict(input=sample[f"{kind}_input"], sdpa=kernels, sha256=digest)
            del tensors, data
    return runs


def replay(root, folder, fixture, manifest, device="cuda"):
    execution = _require_execution(device, manifest)
    samples = manifest["samples"]
    calibration_samples(samples, fixture, pilot=manifest["pilot"])
    if fixture["fixture_id"] == "wan5-recipe":
        _check_sampling(folder, samples)

    # Nothing from an earlier run may certify partially overwritten shards.
    _invalidate(folder)
    (folder / "replay.json").unlink(missing_ok=True)
    profile = load_checkpoint_profile(fixture["checkpoint_id"])
    info = _provenance("verl_omni")
    info["execution"] = execution
    info["samples"] = sha256_file(folder / "samples.json")
    info["device"] = torch.cuda.get_device_name(device) if execution["device"] == "cuda" else "cpu"
    specs_by_arm = _arm_specs(profile["config"], fixture)
    rope = load_shard(folder / "rope.safetensors", manifest["rope"], device)
    block = _load_block(root, profile).to(device)
    results = {"block": _replay_arm(block, "block", folder, samples, rope, specs_by_arm["block"])}
    del block

    model = native.load_trainer(root, profile).requires_grad_(False).to(device)
    scale = fixture["sampler"]["cfg_scale"]
    results["base"] = _replay_arm(
        model, "base", folder, samples, rope, specs_by_arm["base"], scale=scale
    )
    adapter = None
    if fixture["fixture_id"].startswith("wan13"):
        # Restore BF16 parameters after the base FP32 pass without narrowing RoPE buffers.
        for param in model.parameters():
            param.data = param.bfloat16()
        adapter = dict(**LORA, sha256=_add_adapter(model, folder / "adapter.safetensors"))
        results["lora"] = _replay_arm(
            model, "lora", folder, samples, rope, specs_by_arm["base"], scale=scale
        )
    write_json(folder / "replay.json", dict(info, adapter=adapter, results=results))


def _arm_specs(config, fixture):
    pairs = {dtype: _specs(config, fixture, dtype) for dtype in PRECISIONS.values()}
    return {
        "block": {dtype: pairs[dtype][0] for dtype in PRECISIONS.values()},
        "base": {dtype: pairs[dtype][1] for dtype in PRECISIONS.values()},
    }


def _named_errors(row):
    return {name: dict(zip(METRICS, pair, strict=True)) for name, pair in row.items()}


def calibration_samples(samples, fixture, *, pilot=False):
    """Match every trajectory to the recording plan, independently of manifest order."""
    for key in ("name", "block_id", "model_id"):
        if len({s[key] for s in samples}) != len(samples):
            raise ValueError(f"duplicate sample {key}")

    remaining = {s["name"]: s for s in samples}
    rollouts, streams = set(), set()
    selected, checks = [], []
    for i, (prompt, seed, steps, role) in enumerate(_sampling_plan(fixture, pilot=pilot)):
        rows = [remaining.pop(f"p{i}-s{step}", None) for step in steps]
        if None in rows:
            raise ValueError(f"missing samples for trajectory p{i}")
        seeds = rows[0]["seeds"]
        rollout = seeds["rollout"]
        allowed = HOLDOUT_SEEDS if seed is None else (seed,)
        if rollout not in allowed or rollout in rollouts:
            raise ValueError(f"unexpected rollout seed for p{i}")
        if seeds["sampling"] in streams:
            raise ValueError("each trajectory must have its own sampling seed")
        rollouts.add(rollout)
        streams.add(seeds["sampling"])
        window = [steps[0], steps[0] + 1]
        for step, sample in zip(steps, rows, strict=True):
            observed = sample["prompt"], sample["step"], sample.get("role"), sample["seeds"]
            if observed != (prompt, step, role, seeds):
                raise ValueError(f"trajectory p{i} differs from the sampling plan")
            if fixture["fixture_id"] == "wan5-recipe" and sample.get("window") != window:
                raise ValueError(f"unexpected SDE window for p{i}")
        group = selected if role == "calibration" else checks
        group.extend(rows)
    if remaining:
        raise ValueError(f"unexpected samples: {sorted(remaining)}")
    return selected, checks


def _check_adapter(folder, config, run):
    adapter = run["adapter"]
    if not run["versions"].get("peft") or not LORA.items() <= adapter.items():
        raise ValueError("missing PEFT version or incorrect LoRA settings")
    factors = load_shard(folder / "adapter.safetensors", adapter["sha256"])
    for name, (out_dim, in_dim) in _projections(config).items():
        for side, shape in (("A", (LORA["r"], in_dim)), ("B", (out_dim, LORA["r"]))):
            key = f"{name}.lora_{side}.default.weight"
            factor = factors.pop(key, None)
            if factor is None or factor.shape != shape or factor.dtype != torch.float32:
                raise ValueError(f"missing or invalid LoRA factor: {key}")
            effective = factor.bfloat16()
            if not torch.isfinite(effective).all() or not effective.any():
                raise ValueError(f"non-finite or zero LoRA factor: {key}")
    if factors:
        raise ValueError("unexpected LoRA factors")


def _check_lora_effect(folder, samples):
    """Compare actual predictions. A saved adapter alone does not prove it ran."""
    for label in PRECISIONS:
        for sample in samples:
            path = folder / sample["name"]
            base, lora = (
                load_file(path / f"{arm}.{label}.safetensors") for arm in ("base", "lora")
            )
            if any(not torch.equal(base[k], lora[k]) for k in VELOCITIES):
                break
        else:
            raise ValueError(f"LoRA did not change any {label} velocity")


def _arm_limits(folder, arm, run, specs_by_dtype, blocks, samples):
    records = run["results"][arm]
    key = "block_input" if arm == "block" else "model_input"
    rows, files = {}, {}
    for sample in samples:
        name = sample["name"]
        calibration = sample["role"] == "calibration"
        for label, dtype in PRECISIONS.items():
            result = records[name][label]
            if result["input"] != sample[key]:
                raise ValueError(f"{name}: unpaired input")
            _check_sdpa(result["sdpa"], blocks, run["execution"]["device"], dtype)
            # Calibration files are verified against their actual bytes in compare_shards.
            if not calibration and not re.fullmatch("[0-9a-f]{64}", result.get("sha256", "")):
                raise ValueError(f"{name}: missing {arm}.{label} digest")
        if not calibration:
            continue
        path = folder / name
        rows[name] = compare_shards(
            path / f"{arm}.bf16.safetensors",
            records[name]["bf16"].get("sha256"),
            specs_by_dtype[torch.bfloat16],
            path / f"{arm}.fp32.safetensors",
            records[name]["fp32"].get("sha256"),
            specs_by_dtype[torch.float32],
            allow_zero_reference=False,
        )
        for label in PRECISIONS:
            files[f"{name}/{arm}.{label}.safetensors"] = records[name][label]["sha256"]
    measured = {name: _named_errors(row) for name, row in rows.items()}
    return dict(limits=freeze_limits(rows), samples=measured), files


def limits(folder, manifest, profile, fixture):
    """Recompute on CPU. Publish limits last, bound to the exact inputs and replay."""
    _invalidate(folder)
    replay_bytes = (folder / "replay.json").read_bytes()
    run = json.loads(replay_bytes)
    device = "cpu" if run["device"] == "cpu" else "cuda"
    execution = _require_execution(device, manifest, run)
    samples, checks = calibration_samples(manifest["samples"], fixture)
    if fixture["fixture_id"] == "wan5-recipe":
        _check_sampling(folder, manifest["samples"])
    if run["samples"] != sha256_file(folder / "samples.json"):
        raise ValueError("replay was recorded against different inputs")

    digests = {"rope.safetensors": manifest["rope"]}
    if sha256_file(folder / "rope.safetensors") != manifest["rope"]:
        raise ValueError("shard digest mismatch: rope.safetensors")
    for sample in manifest["samples"]:
        for kind in ("block", "model"):
            key = f"{kind}_input"
            rel = f"{sample['name']}/{key}.safetensors"
            if sha256_file(folder / rel) != sample[key]:
                raise ValueError(f"shard digest mismatch: {rel}")
            digests[rel] = sample[key]

    config = profile["config"]
    arms = _arm_specs(config, fixture)
    if profile["checkpoint_id"] == "wan2.1-t2v-1.3b":
        _check_adapter(folder, config, run)
        arms["lora"] = arms["base"]
        digests["adapter.safetensors"] = run["adapter"]["sha256"]
    report, exceeded = {}, {}
    for arm, specs_by_dtype in arms.items():
        blocks = 1 if arm == "block" else 2 * config["num_layers"]
        report[arm], files = _arm_limits(
            folder, arm, run, specs_by_dtype, blocks, manifest["samples"]
        )
        digests.update(files)
        for sample in checks:
            name = sample["name"]
            observed = run["results"][arm][name]["errors"]
            pairs = {k: (v["relative_l2"], v["max_abs_over_rms"]) for k, v in observed.items()}
            failures = verify_holdout(report[arm]["limits"], pairs)
            if failures:
                exceeded[f"{arm} {sample['role']} {name}"] = failures

    replay_sha = sha256_hex(replay_bytes)
    write_json(folder / "diagnostics.json", dict(replay_sha256=replay_sha, exceeded=exceeded))
    if exceeded:
        raise ValueError(f"checks exceeded frozen limits: {exceeded}")
    if "lora" in arms:
        _check_lora_effect(folder, samples)
    write_json(folder / "digests.json", digests)
    write_json(
        folder / "limits.json",
        dict(
            execution=execution,
            runner_sha256=sha256_file(Path(__file__)),
            replay_sha256=replay_sha,
            digests_sha256=sha256_file(folder / "digests.json"),
            checks={s["name"]: s["role"] for s in checks},
            results=report,
        ),
    )


def benchmark(root, folder, profile, manifest, sample, device="cuda"):
    execution = _require_execution(device, manifest)
    block = _load_block(root, profile).to(device)
    item = next(s for s in manifest["samples"] if s["name"] == sample)
    data = _inputs(folder, item, "block")
    data.update(load_shard(folder / "rope.safetensors", manifest["rope"]))
    data = {k: v.to(device) for k, v in data.items()}
    x, rope, dy = _block_inputs(data, torch.bfloat16)
    leaves = (*x.values(), *block.parameters())

    def forward():
        return block(*x.values(), rope)

    def train():
        torch.autograd.grad(forward(), leaves, dy)

    inference = torch.no_grad()(forward)
    with _execution(dy.device, dy.dtype):
        output, kernels = _profile(inference, 1, dy)
        if tensor_sha256(output) != item["output"]:
            raise ValueError("timed block differs from capture")
        del output
        timing = measure_steps({"forward": inference, "forward_backward": train})
    return dict(timing, sdpa=kernels, sample=sample, execution=execution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "replay", "limits", "time"))
    parser.add_argument("fixture", choices=FIXTURES)
    parser.add_argument("--root", type=Path, help="row 01 snapshots (not needed for limits)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="record one sample for a dry run")
    parser.add_argument("--sample", help="record name for time, defaulting to the first sample")
    args = parser.parse_args()
    checkpoint = "wan2.1-t2v-1.3b" if args.fixture.startswith("wan13") else "wan2.2-ti2v-5b"
    fixture = require_fixture(args.fixture, checkpoint)
    profile = load_checkpoint_profile(checkpoint)
    folder = args.out / args.fixture
    if args.mode != "limits" and args.root is None:
        parser.error("--root is required for this mode")
    if args.mode == "record":
        with _precision("cuda"):
            folder.mkdir(parents=True)
            torch.manual_seed(fixture["seeds"]["data"])
            record(args.root / checkpoint, folder, fixture, args.pilot)
        return

    manifest = json.loads((folder / "samples.json").read_text())
    if (manifest["fixture"], manifest["weights"], manifest["block"]) != (
        fixture_fingerprint(fixture),
        profile["bf16_sha256"],
        BLOCK,
    ):
        raise ValueError("fixture, weights or block differ from the recording")
    if args.mode == "limits":
        limits(folder, manifest, profile, fixture)
        return
    with _precision("cuda"):
        if args.mode == "replay":
            replay(args.root / checkpoint, folder, fixture, manifest)
        else:
            sample = args.sample or manifest["samples"][0]["name"]
            timing = benchmark(args.root / checkpoint, folder, profile, manifest, sample)
            write_json(folder / sample / "timing.json", timing)
            print(timing["median_ms"])


if __name__ == "__main__":
    main()
