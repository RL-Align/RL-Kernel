# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in H100 runtime driver for MAGI-2 Preview row 03 official fixtures.

Run with a pinned external SandAI checkout (revision ``073c84f``) and the pinned
Preview + text-encoder weights available locally.  This module intentionally does
not import SandAI code at import time; all imports happen inside the runtime
functions so the pure schema/limit logic can be tested on CPU.

Storage layout
--------------
- Seeds 17 (calibration) and 42 (held out) are the two published requests: their
  raw row-02 capture artifacts, parameter-gradient artifacts, and shared output
  gradients are kept under ``--output-dir``.
- Seeds 18 and 19 are limit-only calibration noise seeds.  Their forward tensors
  are captured to a temporary directory, compared against the FP32 run to update
  the six-input per-tensor limits, and then deleted.
- Forward tensors are stored once (packed, as captured by the row 02 harness);
  branch tensor records reference slices or gather indices instead of duplicating
  multi-GB tensors.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch

from rl_engine.models.magi2.official_fixtures import (
    CALIBRATION_SEEDS,
    CFG_BRANCHES,
    CONSTANT_OUTPUT_GRADIENT_TENSORS,
    EXPECTED_WEIGHT_SLICE_KEYS,
    HELD_OUT_SEED,
    MOE_LAYER,
    PRECISIONS,
    REDUCED_LAYERS,
    REDUCED_MM_LAYERS,
    REDUCED_MOE_LAYERS,
    REDUCED_NUM_LAYERS,
    REQUIRED_FORWARD_TENSORS,
    STRUCTURAL_FORWARD_TENSORS,
    FixtureRequest,
    FixtureSample,
    OfficialFixtureManifest,
    RouteAgreementRecord,
    TensorRef,
    build_weight_slice_records,
    calibration_input_id,
    compute_drift,
    compute_limit_stats,
    make_tensor_limit,
    role_for_seed,
    sample_id,
    write_weight_slices,
)
from rl_engine.models.magi2.reference_capture import CaptureConfig, ReferenceCaptureHarness

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, "
    "style, works, paintings, images, static, overall gray, worst "
    "quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn "
    "faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in "
    "the background, walking backwards, low quality, worst quality, "
    "poor quality, noise, background noise, hiss, hum, buzz, "
    "crackle, static, compression artifacts, MP3 artifacts, digital "
    "clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed "
    "out, harsh, shrill, piercing, grating, tinny, thin sound, "
    "boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, "
    "jarring transition, sudden silence, looping artifact, music, "
    "instrumental, sirens, alarms, crowd noise, unrelated sound "
    "effects, chaotic, disorganized, messy, cheap sound, "
    "emotionless, flat delivery, deadpan, lifeless, apathetic, "
    "robotic, mechanical, monotone, flat intonation, undynamic, "
    "boring, reading from a script, AI voice, synthetic, "
    "text-to-speech, TTS, insincere, fake emotion, exaggerated, "
    "overly dramatic, melodramatic, cheesy, cringey, hesitant, "
    "unconfident, tired, weak voice, stuttering, stammering, "
    "mumbling, slurred speech, mispronounced, bad articulation, "
    "lisp, vocal fry, creaky voice, mouth clicks, lip smacks, wet "
    "mouth sounds, heavy breathing, audible inhales, plosives, "
    "p-pops, coughing, clearing throat, sneezing, speaking too "
    "fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple "
    "speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts"
)

DEFAULT_PROMPTS: Mapping[int, str] = {
    17: (
        "A red fox walks through a snow-covered forest at sunrise, "
        "with soft wind and distant birds."
    ),
    18: (
        "A red fox walks through a snow-covered forest at sunrise, "
        "with soft wind and distant birds."
    ),
    19: (
        "A red fox walks through a snow-covered forest at sunrise, "
        "with soft wind and distant birds."
    ),
    42: "A calm mountain lake at dusk, light ripples on the water and a gentle breeze.",
}

# canonical name -> (tap name, subtensor key, order)
_TAP_MAP: dict[str, tuple[str, str, str]] = {
    "pre_adapter.input": ("pre_adapter", "input.0", "orig"),
    "pre_adapter.output": ("pre_adapter", "output.0", "orig"),
    "post_adapter.input": ("post_adapter", "input.0", "orig"),
    "post_adapter.output": ("post_adapter", "output", "orig"),
}
for _layer in REDUCED_LAYERS:
    _TAP_MAP[f"layers.{_layer}.input"] = (f"layers.{_layer}", "input.0", "perm")
    _TAP_MAP[f"layers.{_layer}.output"] = (f"layers.{_layer}", "output", "perm")
    _TAP_MAP[f"layers.{_layer}.mlp.input"] = (f"layers.{_layer}.mlp", "input.0", "perm")
    _TAP_MAP[f"layers.{_layer}.mlp.output"] = (f"layers.{_layer}.mlp", "output", "perm")
_TAP_MAP["layers.2.mlp.moe_mlp.input"] = ("layers.2.mlp.moe_mlp", "input.0", "perm")
_TAP_MAP["layers.2.mlp.moe_mlp.output"] = ("layers.2.mlp.moe_mlp", "output", "perm")
_TAP_MAP["layers.2.mlp.moe_mlp._route.expert_weights"] = (
    "layers.2.mlp.moe_mlp._route",
    "return.0",
    "perm_axis1",
)
_TAP_MAP["layers.2.mlp.moe_mlp._route.expert_ids"] = (
    "layers.2.mlp.moe_mlp._route",
    "return.1",
    "perm_axis1",
)
assert set(_TAP_MAP) == set(REQUIRED_FORWARD_TENSORS), set(_TAP_MAP) ^ set(REQUIRED_FORWARD_TENSORS)

_ROUTE_IDS_TENSOR = "layers.2.mlp.moe_mlp._route.expert_ids"
_ROUTE_WEIGHTS_TENSOR = "layers.2.mlp.moe_mlp._route.expert_weights"

# Canonical forward tensors that are byte-identical copies of the previous
# layer output (TransformerBlock assigns ``x = layer(x, ...)`` without copying).
# Store/read those only once so published fixtures do not duplicate multi-GB
# hidden-state tensors.
_CANONICAL_ARTIFACT_SOURCE: dict[str, tuple[str, str]] = {
    canonical: (tap, subkey) for canonical, (tap, subkey, _) in _TAP_MAP.items()
}
_CANONICAL_ARTIFACT_SOURCE["layers.1.input"] = ("layers.0", "output")
_CANONICAL_ARTIFACT_SOURCE["layers.2.input"] = ("layers.1", "output")

_RAW_COMPACT_KEEP: dict[str, tuple[str, ...]] = {
    "pre_adapter": ("input.0", "output.0"),
    "post_adapter": ("input.0", "output"),
    "layers.0": ("input.0", "output"),
    "layers.1": ("output",),
    "layers.2": ("output",),
    "layers.0.mlp": ("input.0", "output"),
    "layers.1.mlp": ("input.0", "output"),
    "layers.2.mlp": ("input.0", "output"),
    "layers.2.mlp.moe_mlp": ("input.0", "output"),
    "layers.2.mlp.moe_mlp._route": ("return.0", "return.1"),
}


class RunnerError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RunnerError(message)


def _safe_tap_name(tap_name: str) -> str:
    return tap_name.replace("/", "_").replace("\\", "_").replace("..", "_")


def _sha_short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _add_checkout(checkout: Path) -> None:
    checkout_str = str(checkout.resolve())
    if checkout_str not in sys.path:
        sys.path.insert(0, checkout_str)


def _install_pinned_fa3_compat() -> None:
    """Adapt MagiAttention's FA3 extension calls to the pinned FA3 b613 API.

    MagiAttention's pinned ``fa3_interface_with_sink`` passes separate
    ``window_size_left``/``window_size_right`` arguments, while the pinned
    flash-attention hopper interface (b613) takes a single ``window_size``
    tuple.  The underlying kernels and sink correction are unchanged; this
    wrapper only translates the API shape and is a no-op on builds whose
    interface already accepts the split arguments.
    """
    import functools
    import inspect

    import flash_attn_interface as fa

    fwd = getattr(fa, "_flash_attn_forward", None)
    bwd = getattr(fa, "_flash_attn_backward", None)
    if fwd is None or bwd is None:
        return

    if "window_size_left" not in inspect.signature(fwd).parameters:

        @functools.wraps(fwd)
        def compat_fwd(*args: Any, **kwargs: Any) -> Any:
            if "window_size_left" in kwargs or "window_size_right" in kwargs:
                left = kwargs.pop("window_size_left", -1)
                right = kwargs.pop("window_size_right", -1)
                kwargs.setdefault("window_size", (left, right))
            return fwd(*args, **kwargs)

        fa._flash_attn_forward = compat_fwd

    if "window_size_left" not in inspect.signature(bwd).parameters:

        @functools.wraps(bwd)
        def compat_bwd(*args: Any, **kwargs: Any) -> Any:
            if len(args) >= 22:
                args = args[:17] + ((args[17], args[18]),) + args[19:]
            return bwd(*args, **kwargs)

        fa._flash_attn_backward = compat_bwd


def _init_distributed(device: torch.device) -> None:
    import torch.distributed as dist

    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            init_method="tcp://127.0.0.1:29611",
            rank=0,
            world_size=1,
        )
    from inference.infra.distributed import initialize_model_parallel
    from inference.infra.distributed.psm import psm

    if not psm.is_initialized():
        initialize_model_parallel(cp_size=1, distributed_timeout_minutes=30)


def _load_config(checkout: Path, weights_root: Path) -> Any:
    from inference.common.magi2_config import load_config

    config = load_config(str(checkout / "configs/magi2_preview.json"))
    config.engine_config.cp_size = 1
    config.engine_config.ep_size = 1
    config.engine_config.dp_size = 1
    config.engine_config.cp_strategy = "none"
    config.engine_config.load = str(weights_root / "preview")
    config.arch_config.num_layers = REDUCED_NUM_LAYERS
    config.arch_config.mm_layers = list(REDUCED_MM_LAYERS)
    config.arch_config.moe_config.moe_layers = list(REDUCED_MOE_LAYERS)
    return config


def _read_stored_tensor(weights_root: Path, key: str) -> torch.Tensor:
    from inference.infra.checkpoint.magi2_checkpointing import read_safetensors_weight_map
    from safetensors import safe_open

    weight_map = read_safetensors_weight_map(str(weights_root / "preview"))
    with safe_open(weight_map[key], framework="pt") as handle:
        return handle.get_tensor(key).detach().to("cpu").contiguous()


def _build_reduced_model(
    weights_root: Path, config: Any
) -> tuple[Any, dict[str, torch.Tensor], dict[str, str]]:
    from inference.infra.checkpoint.load_checkpoint import load_magi2_model_state_dict
    from inference.infra.checkpoint.magi2_checkpointing import read_safetensors_weight_map
    from inference.model.magi2_preview import Transformer

    model = Transformer(config.arch_config, ep_size=1)
    state_dict = dict(load_magi2_model_state_dict(model, config.engine_config))
    expected = set(EXPECTED_WEIGHT_SLICE_KEYS)
    actual = set(state_dict)
    _require(
        actual == expected,
        f"reduced model state keys mismatch: missing={sorted(expected - actual)} "
        f"extra={sorted(actual - expected)}",
    )
    model.load_state_dict(state_dict, strict=True)
    weight_map = read_safetensors_weight_map(str(weights_root / "preview"))
    shards = {key: Path(weight_map[key]).name for key in state_dict}
    return model, state_dict, shards


def _export_weight_slices(
    weights_root: Path,
    output_dir: Path,
    state_dict: Mapping[str, torch.Tensor],
    shards: Mapping[str, str],
) -> dict[str, Any]:
    bias_key = f"block.layers.{MOE_LAYER}.mlp.moe_mlp.router.expert_bias"
    records = build_weight_slice_records(
        state_dict,
        shards=shards,
        stored_tensors={bias_key: _read_stored_tensor(weights_root, bias_key)},
    )
    rel_slice = write_weight_slices(state_dict, output_dir=output_dir)
    return {key: replace(record, artifact=rel_slice) for key, record in records.items()}


# ---------------------------------------------------------------------------
# Text encoder and request sealing
# ---------------------------------------------------------------------------


def _encode_text_stage(
    weights_root: Path,
    output_dir: Path,
    device: torch.device,
    prompts: Mapping[int, str],
    negative_prompt: str,
) -> None:
    out_dir = output_dir / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / f"seed{seed}.pt").is_file() for seed in prompts):
        return
    from inference.model.qwen35 import Qwen35TextEncoder

    encoder = Qwen35TextEncoder(
        str(weights_root / "text_encoder"),
        device=str(device),
        precision=torch.bfloat16,
        skip_layer=2,
    )
    unique_prompts: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        negative = encoder.encode(negative_prompt).detach().to("cpu").contiguous()
        for prompt in sorted(set(prompts.values())):
            if prompt not in unique_prompts:
                unique_prompts[prompt] = encoder.encode(prompt).detach().to("cpu").contiguous()
    for seed, prompt in sorted(prompts.items()):
        torch.save(
            {
                "tensors": {
                    "positive_text": unique_prompts[prompt],
                    "negative_text": negative,
                }
            },
            out_dir / f"seed{seed}.pt",
        )
    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_lengths(config_eval: Any, seconds: float) -> tuple[int, int]:
    fps = float(config_eval.fps)
    video_frame_length = int(round(seconds * fps * 2))
    video_latent_length = (video_frame_length - 1) // config_eval.vae_stride[0] + 1
    audio_latent_length = int(
        round(seconds * float(config_eval.data_proxy_config.audio_latent_fps))
    )
    return video_latent_length, audio_latent_length


def _build_request(
    seed: int,
    config: Any,
    output_dir: Path,
    device: torch.device,
    width: int,
    height: int,
    seconds: float,
    steps: int,
    prompt: str,
    negative_prompt: str,
) -> tuple[dict[str, Any], FixtureRequest]:
    from inference.pipeline.preview_data_proxy import CFGConfig, Magi2DataProxy
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler, Magi2PreviewSampler

    eval_cfg = config.evaluation_config
    text_path = output_dir / "text" / f"seed{seed}.pt"
    _require(text_path.is_file(), f"missing text embeddings: {text_path}")
    payload = torch.load(text_path, map_location="cpu", weights_only=True)
    pos_text = payload["tensors"]["positive_text"].to(device)
    neg_text = payload["tensors"]["negative_text"].to(device)

    latent_h = height // eval_cfg.vae_stride[1]
    latent_w = width // eval_cfg.vae_stride[2]
    video_len, audio_len = _resolve_lengths(eval_cfg, seconds)

    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(steps, device=device, shift=float(eval_cfg.shift))
    timestep = scheduler.timesteps[0].detach().clone()
    timestep_value = float(timestep.reshape(-1)[0].item())

    # Same RNG order as official Magi2InferenceEngine.evaluate(): video noise,
    # then audio noise.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    video_noise = torch.randn(
        1, eval_cfg.z_dim, video_len, latent_h, latent_w, dtype=torch.float32, device=device
    )
    audio_noise = torch.randn(1, audio_len, 64, dtype=torch.float32, device=device)

    cfg_config = CFGConfig(
        use_cfg_trick=eval_cfg.use_cfg_trick,
        cfg_trick_start_frame=eval_cfg.cfg_trick_start_frame,
        cfg_trick_value=eval_cfg.cfg_trick_value,
        use_dynamic_cfg=eval_cfg.use_dynamic_cfg,
        dynamic_cfg_start_t=eval_cfg.dynamic_cfg_start_t,
        dynamic_cfg_cutoff_value=eval_cfg.dynamic_cfg_cutoff_value,
        video_txt_guidance_scale=eval_cfg.video_txt_guidance_scale,
        audio_txt_guidance_scale=eval_cfg.audio_txt_guidance_scale,
        use_ref_for_uncond=eval_cfg.use_ref_for_uncond,
        use_skimmed_cfg_linear=eval_cfg.use_skimmed_cfg_linear,
        skimmed_cfg_scale=eval_cfg.skimmed_cfg_scale,
        cfg_rescale=eval_cfg.cfg_rescale,
    )
    proxy = Magi2DataProxy(eval_cfg.data_proxy_config)
    sampler = Magi2PreviewSampler(None, proxy, str(device), torch.bfloat16)
    model_input = sampler.prepare_model_input(
        latent=video_noise,
        audio_latent=audio_noise,
        txt_feat=pos_text,
        null_txt_feat=neg_text,
        ref_audio_feat=torch.zeros(1, 0, 64, dtype=torch.float32, device=device),
        ref_video_feat=None,
        ref_image_feat=None,
        ref_image_feat_len=None,
        ref_image_special_token_embedding=None,
        t=timestep,
        cfg_config=cfg_config,
    )
    token_seq, coords_mapping, modality_mapping, varlen_handler, time_token_sequence = (
        proxy.process_input(model_input)
    )
    cu_seqlens = varlen_handler.cu_seqlens_q.detach().to("cpu").contiguous()

    artifact_rel = f"requests/seed{seed}.pt"
    artifact_path = output_dir / artifact_rel
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    sealed = {
        "positive_text": pos_text.detach().to("cpu").contiguous(),
        "negative_text": neg_text.detach().to("cpu").contiguous(),
        "video_noise": video_noise.detach().to("cpu").contiguous(),
        "audio_noise": audio_noise.detach().to("cpu").contiguous(),
        "token_sequence": token_seq.detach().to("cpu").contiguous(),
        "coords_mapping": coords_mapping.detach().to("cpu").contiguous(),
        "modality_mapping": modality_mapping.detach().to("cpu").contiguous(),
        "time_token_sequence": time_token_sequence.detach().to("cpu").contiguous(),
        "cu_seqlens": cu_seqlens,
    }
    torch.save({"tensors": sealed}, artifact_path)
    refs = {
        name: TensorRef.from_tensor(
            name=name,
            artifact=artifact_rel,
            subtensor=name,
            tensor=tensor,
            modality="text" if "text" in name else "shared",
        )
        for name, tensor in sealed.items()
    }
    request = FixtureRequest(
        seed=seed,
        role=role_for_seed(seed),
        prompt=prompt,
        negative_prompt=negative_prompt,
        timestep=timestep_value,
        sealed_tensors=refs,
        packed_metadata={
            "video_latent_shape": list(video_noise.shape),
            "audio_latent_shape": list(audio_noise.shape),
            "latent_h": latent_h,
            "latent_w": latent_w,
            "width": width,
            "height": height,
            "seconds": seconds,
            "num_inference_steps": steps,
            "shift": float(eval_cfg.shift),
            "branches": list(CFG_BRANCHES),
        },
    )
    runtime_inputs = {
        "x": token_seq,
        "coords_mapping": coords_mapping,
        "modality_mapping": modality_mapping,
        "varlen_handler": varlen_handler,
        "time_token_sequence": time_token_sequence,
        "timestep": timestep_value,
        "cu_seqlens": cu_seqlens,
    }
    return runtime_inputs, request


# ---------------------------------------------------------------------------
# Forward capture and branch extraction
# ---------------------------------------------------------------------------


def _register_taps(harness: ReferenceCaptureHarness, model: Any) -> None:
    harness.register_module_tap("pre_adapter", model.pre_adapter, max_calls=1)
    harness.register_module_tap("post_adapter", model.post_adapter, max_calls=1)
    for layer_idx in REDUCED_LAYERS:
        layer = model.block.layers[layer_idx]
        harness.register_module_tap(f"layers.{layer_idx}", layer, max_calls=1)
        harness.register_module_tap(f"layers.{layer_idx}.mlp", layer.mlp, max_calls=1)
    core = model.block.layers[2].mlp.moe_mlp
    harness.register_module_tap("layers.2.mlp.moe_mlp", core, max_calls=1)
    harness.register_method_tap("layers.2.mlp.moe_mlp._route", core, "_route", max_calls=1)


def _tap_artifact_path(rank_dir: Path, tap: str) -> Path:
    return rank_dir / "taps" / _safe_tap_name(tap) / "call_0000.pt"


def _load_tap_payload(rank_dir: Path, tap: str, *, mmap: bool = False) -> dict[str, torch.Tensor]:
    path = _tap_artifact_path(rank_dir, tap)
    _require(path.is_file(), f"missing raw tap artifact: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    tensors = payload.get("tensors")
    _require(isinstance(tensors, Mapping), f"invalid raw tap payload: {path}")
    return dict(tensors)


def _compact_raw_rank(rank_dir: Path) -> None:
    """Drop duplicated/unused raw tap tensors in place without extra disk peak."""
    for tap, keep in _RAW_COMPACT_KEEP.items():
        path = _tap_artifact_path(rank_dir, tap)
        if not path.is_file():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=True)
        tensors = payload.get("tensors")
        _require(isinstance(tensors, Mapping), f"invalid raw tap payload: {path}")
        missing = [key for key in keep if key not in tensors]
        _require(not missing, f"raw tap {tap!r} missing tensors {missing}")
        if set(tensors) == set(keep):
            del payload
            continue
        compact = {"tensors": {key: tensors[key] for key in keep}}
        del payload
        path.unlink()
        torch.save(compact, path)


def _load_canonical_packed(
    rank_dir: Path,
    canonical: str,
    cache: dict[str, dict[str, torch.Tensor]],
) -> torch.Tensor:
    tap, subkey = _CANONICAL_ARTIFACT_SOURCE[canonical]
    if tap not in cache:
        cache[tap] = _load_tap_payload(rank_dir, tap)
    tensors = cache[tap]
    _require(subkey in tensors, f"raw tap {tap!r} missing {subkey!r} for {canonical!r}")
    return tensors[subkey].detach().to("cpu").contiguous()


def _load_raw_tap_payloads(rank_dir: Path) -> dict[str, dict[str, torch.Tensor]]:
    return {tap: _load_tap_payload(rank_dir, tap) for tap in {t for t, _, _ in _TAP_MAP.values()}}


def _branch_positions(
    modality_mapping: torch.Tensor, cu_seqlens: torch.Tensor, branch_idx: int
) -> tuple[int, int, torch.Tensor]:
    from inference.model.magi2_preview import Modality, ModalityDispatcher

    mapped = modality_mapping.clone()
    mapped[mapped == Modality.TIME] = Modality.TEXT
    dispatcher = ModalityDispatcher(mapped, 3)
    cu = cu_seqlens.to(torch.int64).cpu()
    _require(cu.numel() == len(CFG_BRANCHES) + 1, "expected one cu_seqlens boundary per CFG branch")
    start, end = int(cu[branch_idx].item()), int(cu[branch_idx + 1].item())
    positions = dispatcher.inv_permute_mapping[start:end].detach().to(torch.int64).cpu()
    return start, end, positions


def _extract_branch_tensor(
    canonical: str,
    packed_tensor: torch.Tensor,
    modality_mapping: torch.Tensor,
    cu_seqlens: torch.Tensor,
    branch_idx: int,
) -> torch.Tensor:
    _, _, order = _TAP_MAP[canonical]
    tensor = packed_tensor.detach().to("cpu").contiguous()
    start, end, positions = _branch_positions(modality_mapping, cu_seqlens, branch_idx)
    if order == "orig":
        return tensor[start:end].contiguous()
    if order == "perm":
        return tensor.index_select(0, positions).contiguous()
    if order == "perm_axis1":
        return tensor.index_select(1, positions).contiguous()
    raise RunnerError(f"unknown tap order {order!r}")


def _extract_branch_forward_tensors(
    packed: Mapping[str, torch.Tensor],
    modality_mapping: torch.Tensor,
    cu_seqlens: torch.Tensor,
    branch_idx: int,
) -> dict[str, torch.Tensor]:
    return {
        canonical: _extract_branch_tensor(
            canonical, packed[canonical], modality_mapping, cu_seqlens, branch_idx
        )
        for canonical in _TAP_MAP
    }


_HEAVY_INPUT_KEYS = ("x", "coords_mapping", "time_token_sequence")


def _model_inputs(inputs: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out = dict(inputs)
    for key in _HEAVY_INPUT_KEYS:
        value = out.get(key)
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
    return out


def _run_forward_capture(model: Any, inputs: Mapping[str, Any], raw_dir: Path) -> Path:
    cfg = CaptureConfig(output_dir=raw_dir, enabled=True, strict=True)
    device = next(model.parameters()).device
    model_inputs = _model_inputs(inputs, device)
    with ReferenceCaptureHarness(cfg) as harness:
        _register_taps(harness, model)
        with torch.no_grad():
            _ = model(
                model_inputs["x"],
                model_inputs["coords_mapping"],
                model_inputs["modality_mapping"],
                model_inputs["varlen_handler"],
                model_inputs["time_token_sequence"],
            )
        report = harness.report if harness.report is not None else harness.finalize()
    del model_inputs
    _require(
        report.status == "complete",
        f"capture incomplete in {raw_dir}: status={report.status} missing={report.missing_taps}",
    )
    return raw_dir / f"rank_{harness.rank:04d}"


def _build_forward_sample(
    output_dir: Path,
    precision: str,
    seed: int,
    raw_rank_dir: Path,
    inputs: Mapping[str, Any],
) -> list[FixtureSample]:
    """Build branch TensorRefs without loading enough raw tensors to OOM."""
    rank_rel = raw_rank_dir.relative_to(output_dir).as_posix()
    positions_by_branch: dict[str, tuple[int, int, torch.Tensor]] = {}
    for branch_idx, branch in enumerate(CFG_BRANCHES):
        start, end, positions = _branch_positions(
            inputs["modality_mapping"], inputs["cu_seqlens"], branch_idx
        )
        positions_by_branch[branch] = (start, end, positions)
        index_rel = f"requests/seed{seed}/{branch}_gather_indices.pt"
        index_path = output_dir / index_rel
        index_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"tensors": {"indices": positions}}, index_path)
    refs_by_branch: dict[str, dict[str, TensorRef]] = {branch: {} for branch in CFG_BRANCHES}
    cache: dict[str, dict[str, torch.Tensor]] = {}
    for canonical in sorted(_TAP_MAP):
        source_tap, subkey = _CANONICAL_ARTIFACT_SOURCE[canonical]
        _, _, order = _TAP_MAP[canonical]
        artifact_rel = f"{rank_rel}/taps/{_safe_tap_name(source_tap)}/call_0000.pt"
        if source_tap not in cache:
            cache[source_tap] = _load_tap_payload(raw_rank_dir, source_tap)
        if True:
            for branch_idx, branch in enumerate(CFG_BRANCHES):
                start, end, positions = positions_by_branch[branch]
                tensor = cache[source_tap][subkey].detach().to("cpu").contiguous()
                if order == "orig":
                    branch_tensor = tensor[start:end].contiguous()
                    ref = TensorRef.from_tensor(
                        name=canonical,
                        artifact=artifact_rel,
                        subtensor=subkey,
                        tensor=branch_tensor,
                        slice_axis=0,
                        slice_start=start,
                        slice_end=end,
                    )
                elif order == "perm":
                    branch_tensor = tensor.index_select(0, positions).contiguous()
                    ref = TensorRef.from_tensor(
                        name=canonical,
                        artifact=artifact_rel,
                        subtensor=subkey,
                        tensor=branch_tensor,
                        gather_axis=0,
                        gather_indices_artifact=(f"requests/seed{seed}/{branch}_gather_indices.pt"),
                    )
                elif order == "perm_axis1":
                    branch_tensor = tensor.index_select(1, positions).contiguous()
                    ref = TensorRef.from_tensor(
                        name=canonical,
                        artifact=artifact_rel,
                        subtensor=subkey,
                        tensor=branch_tensor,
                        gather_axis=1,
                        gather_indices_artifact=(f"requests/seed{seed}/{branch}_gather_indices.pt"),
                    )
                else:
                    raise RunnerError(f"unknown tap order {order!r}")
                del branch_tensor
                refs_by_branch[branch][canonical] = ref
        cache.clear()
    return [
        FixtureSample(
            sample_id=sample_id(seed, branch, precision),
            seed=seed,
            role=role_for_seed(seed),
            branch=branch,
            precision=precision,
            capture_index=f"{rank_rel}/capture_index.json",
            tensors=refs_by_branch[branch],
        )
        for branch in CFG_BRANCHES
    ]


def _canonicals_by_source_tap() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for canonical, (tap, _) in _CANONICAL_ARTIFACT_SOURCE.items():
        groups.setdefault(tap, []).append(canonical)
    return {tap: sorted(values) for tap, values in sorted(groups.items())}


_OUTPUT_GRAD_SPECS = (
    ("pre_adapter", "pre_adapter.output_grad", "pre_adapter.output"),
    ("post_adapter", "post_adapter.output_grad", "post_adapter.output"),
    ("layers.0", "layers.0.output_grad", "layers.0.output"),
    ("layers.1", "layers.1.output_grad", "layers.1.output"),
)


def _build_gradient_sample_from_file(
    output_dir: Path,
    precision: str,
    seed: int,
    branch: str,
    grad_rel: str,
    forward_sample: FixtureSample,
    grad_cache: _OutputGradCache,
) -> FixtureSample:
    path = output_dir / grad_rel
    _require(path.is_file(), f"missing existing gradient artifact: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    tensors = payload.get("tensors")
    _require(isinstance(tensors, Mapping), f"invalid gradient artifact: {path}")
    refs: dict[str, TensorRef] = {}
    for name in sorted(tensors):
        refs[name] = TensorRef.from_tensor(
            name=name,
            artifact=grad_rel,
            subtensor=name,
            tensor=tensors[name],
        )
    del payload
    for module_key, name, forward_name in _OUTPUT_GRAD_SPECS:
        shape = tuple(forward_sample.tensors[forward_name].record.shape)
        refs[name] = grad_cache.ref_from_existing(module_key, name, shape)
    return FixtureSample(
        sample_id=sample_id(seed, branch, precision) + ":grad",
        seed=seed,
        role=role_for_seed(seed),
        branch=branch,
        precision=precision,
        capture_index=grad_rel,
        tensors=refs,
    )


def _drift_between_raw_dirs(
    run1_rank_dir: Path,
    run2_rank_dir: Path,
    inputs: Mapping[str, Any],
    prefix: str,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for source_tap, canonicals in _canonicals_by_source_tap().items():
        p1 = _load_tap_payload(run1_rank_dir, source_tap, mmap=True)
        p2 = _load_tap_payload(run2_rank_dir, source_tap, mmap=True)
        for canonical in canonicals:
            subkey = _CANONICAL_ARTIFACT_SOURCE[canonical][1]
            for branch_idx, branch in enumerate(CFG_BRANCHES):
                t1 = _extract_branch_tensor(
                    canonical,
                    p1[subkey],
                    inputs["modality_mapping"],
                    inputs["cu_seqlens"],
                    branch_idx,
                )
                t2 = _extract_branch_tensor(
                    canonical,
                    p2[subkey],
                    inputs["modality_mapping"],
                    inputs["cu_seqlens"],
                    branch_idx,
                )
                key = f"{prefix}/{branch}/{canonical}"
                records[key] = compute_drift({key: t1}, {key: t2})[key]
                del t1, t2
        del p1, p2
        gc.collect()
    return records


def _route_match_mask(released_ids: torch.Tensor, fp32_ids: torch.Tensor) -> torch.Tensor:
    """Return a per-token/head mask that is true iff all top-k expert IDs match."""
    _require(
        released_ids.shape == fp32_ids.shape,
        f"route expert ID shape mismatch: {tuple(released_ids.shape)} vs "
        f"{tuple(fp32_ids.shape)}",
    )
    _require(
        released_ids.ndim >= 2,
        "route expert IDs must have a trailing top-k dimension",
    )
    return (released_ids == fp32_ids).all(dim=-1)


def _route_selected_weights(
    weights: torch.Tensor,
    match_mask: torch.Tensor,
) -> torch.Tensor:
    _require(
        weights.shape[:-1] == match_mask.shape,
        f"route expert weights shape {tuple(weights.shape)} incompatible with "
        f"match mask {tuple(match_mask.shape)}",
    )
    expanded = match_mask.unsqueeze(-1).expand_as(weights)
    return weights[expanded].reshape(-1)


def _accumulate_raw_pair_stats(
    released_rank_dir: Path,
    fp32_rank_dir: Path,
    inputs: Mapping[str, Any],
    seed: int,
    stats: dict[str, dict[str, Any]],
    route_agreement: dict[str, RouteAgreementRecord],
) -> None:
    for source_tap, canonicals in _canonicals_by_source_tap().items():
        p1 = _load_tap_payload(released_rank_dir, source_tap, mmap=True)
        p2 = _load_tap_payload(fp32_rank_dir, source_tap, mmap=True)
        for canonical in canonicals:
            subkey = _CANONICAL_ARTIFACT_SOURCE[canonical][1]
            for branch_idx, branch in enumerate(CFG_BRANCHES):
                input_id = calibration_input_id(seed, branch)
                if canonical == _ROUTE_IDS_TENSOR:
                    ids1 = _extract_branch_tensor(
                        canonical,
                        p1[subkey],
                        inputs["modality_mapping"],
                        inputs["cu_seqlens"],
                        branch_idx,
                    )
                    ids2 = _extract_branch_tensor(
                        canonical,
                        p2[subkey],
                        inputs["modality_mapping"],
                        inputs["cu_seqlens"],
                        branch_idx,
                    )
                    mask = _route_match_mask(ids1, ids2)
                    total = int(mask.numel())
                    matched = int(mask.sum().item())
                    _require(
                        input_id not in route_agreement,
                        f"duplicate route agreement for {input_id}",
                    )
                    route_agreement[input_id] = RouteAgreementRecord(
                        input_id=input_id,
                        exact_match_count=matched,
                        total_count=total,
                        agreement_fraction=matched / total,
                    )
                    del ids1, ids2, mask
                    continue
                t1 = _extract_branch_tensor(
                    canonical,
                    p1[subkey],
                    inputs["modality_mapping"],
                    inputs["cu_seqlens"],
                    branch_idx,
                )
                t2 = _extract_branch_tensor(
                    canonical,
                    p2[subkey],
                    inputs["modality_mapping"],
                    inputs["cu_seqlens"],
                    branch_idx,
                )
                if canonical == _ROUTE_WEIGHTS_TENSOR:
                    ids_key = _CANONICAL_ARTIFACT_SOURCE[_ROUTE_IDS_TENSOR][1]
                    ids1 = _extract_branch_tensor(
                        _ROUTE_IDS_TENSOR,
                        p1[ids_key],
                        inputs["modality_mapping"],
                        inputs["cu_seqlens"],
                        branch_idx,
                    )
                    ids2 = _extract_branch_tensor(
                        _ROUTE_IDS_TENSOR,
                        p2[ids_key],
                        inputs["modality_mapping"],
                        inputs["cu_seqlens"],
                        branch_idx,
                    )
                    mask = _route_match_mask(ids1, ids2)
                    selected1 = _route_selected_weights(t1, mask)
                    selected2 = _route_selected_weights(t2, mask)
                    _require(
                        selected1.numel() > 0,
                        f"no matching routes to compare expert weights for {input_id}",
                    )
                    _, rel_l2, max_abs = compute_limit_stats(
                        canonical, [(input_id, selected1, selected2)]
                    )
                    del ids1, ids2, mask, selected1, selected2
                else:
                    _, rel_l2, max_abs = compute_limit_stats(canonical, [(input_id, t1, t2)])
                entry = stats.setdefault(
                    canonical, {"inputs": set(), "max_rel_l2": 0.0, "max_abs": 0.0}
                )
                entry["inputs"].add(input_id)
                entry["max_rel_l2"] = max(entry["max_rel_l2"], rel_l2)
                entry["max_abs"] = max(entry["max_abs"], max_abs)
                del t1, t2
        del p1, p2
        gc.collect()


# ---------------------------------------------------------------------------
# FP32 shims
# ---------------------------------------------------------------------------


def _sink_attention_forward_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    chunk: int = 256,
) -> torch.Tensor:
    """Chunked packed-sequence attention over [S, H, D] with per-head sinks."""
    S, H, D = q.shape
    scale = D**-0.5
    qh = q.transpose(0, 1)  # [H, S, D]
    kh = k.transpose(0, 1)
    vh = v.transpose(0, 1)
    out = torch.empty_like(q)
    for qs in range(0, S, chunk):
        qe = min(qs + chunk, S)
        qc = qh[:, qs:qe, :]
        scores = torch.matmul(qc, kh.transpose(1, 2)) * scale
        if sink is not None:
            sink_col = sink.view(H, 1, 1).expand(H, qe - qs, 1)
            scores = torch.cat([scores, sink_col], dim=2)
        probs = torch.softmax(scores, dim=-1)
        if sink is not None:
            probs = probs[..., :S]
        out[qs:qe] = torch.matmul(probs, vh).transpose(0, 1)
    return out


class _SinkAttentionFunction(torch.autograd.Function):
    """Exact FP32 attention with sinks using O(S * chunk) memory in backward."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink: torch.Tensor | None):
        ctx.save_for_backward(q, k, v, sink if sink is not None else torch.empty(0))
        ctx.has_sink = sink is not None
        ctx.scale = q.shape[-1] ** -0.5
        ctx.orig_dtype = q.dtype
        orig_dtype = q.dtype
        qf, kf, vf = q.float(), k.float(), v.float()
        sf = sink.float() if sink is not None else None
        out = _sink_attention_forward_chunked(qf, kf, vf, sf, chunk=256)
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, sink_saved = ctx.saved_tensors
        sink = sink_saved if ctx.has_sink else None
        q, k, v = q.float(), k.float(), v.float()
        grad_out = grad_out.float()
        sink = sink.float() if sink is not None else None
        S, H, D = q.shape
        scale = ctx.scale
        qh = q.transpose(0, 1)
        kh = k.transpose(0, 1)
        vh = v.transpose(0, 1)
        doh = grad_out.transpose(0, 1)
        # All math is float32; cast gradients back to input dtypes at return.
        dq = torch.zeros_like(q)
        dkh = torch.zeros_like(kh)
        dvh = torch.zeros_like(vh)
        dsink = torch.zeros_like(sink) if sink is not None else None
        chunk = 128
        for qs in range(0, S, chunk):
            qe = min(qs + chunk, S)
            qc = qh[:, qs:qe, :]
            scores = torch.matmul(qc, kh.transpose(1, 2)) * scale
            if sink is not None:
                sink_col = sink.view(H, 1, 1).expand(H, qe - qs, 1)
                logits = torch.cat([scores, sink_col], dim=2)
            else:
                logits = scores
            probs = torch.softmax(logits, dim=-1)
            p = probs[..., :S] if sink is not None else probs
            dO = doh[:, qs:qe, :]
            out_c = torch.matmul(p, vh)
            dsum = (dO * out_c).sum(dim=-1, keepdim=True)
            dP = torch.matmul(dO, vh.transpose(1, 2))
            dS = p * (dP - dsum)
            dq[qs:qe] = (torch.matmul(dS, kh) * scale).transpose(0, 1)
            dkh.add_(torch.matmul(dS.transpose(1, 2), qc) * scale)
            dvh.add_(torch.matmul(p.transpose(1, 2), dO))
            if dsink is not None:
                ps = probs[..., S]
                dsink.add_((-ps * dsum.squeeze(-1)).sum(dim=1))
        # Cast back to the original dtypes of the saved tensors.
        return (
            dq.to(ctx.orig_dtype),
            dkh.transpose(0, 1).contiguous().to(ctx.orig_dtype),
            dvh.transpose(0, 1).contiguous().to(ctx.orig_dtype),
            dsink,
        )


def _torch_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen_handler: Any,
    cp_split_sizes: torch.Tensor,
    attn_softcap: float,
    attn_sinks: torch.Tensor | None,
) -> torch.Tensor:
    from inference.infra.distributed.psm import psm

    _require(psm.get_world_size("cp") == 1, "FP32 attention shim expects CP1/EP1")
    q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    _require(q.shape[1] == k.shape[1], "FP32 attention shim expects MHA (equal q/k heads)")
    _require(attn_softcap <= 0, "FP32 attention shim only supports released softcap=-1")
    cu = varlen_handler.cu_seqlens_q.detach().to(torch.int64).cpu()
    sink = None
    if attn_sinks is not None and attn_sinks.numel() > 0:
        sink = attn_sinks.reshape(-1, q.shape[1])
        _require(sink.shape[0] == 1, "expected one sink token per head")
        sink = sink[0].to(dtype=q.dtype, device=q.device)
    outputs: list[torch.Tensor] = []
    if not torch.is_grad_enabled():
        for i in range(cu.numel() - 1):
            s, e = int(cu[i].item()), int(cu[i + 1].item())
            if e <= s:
                continue
            outputs.append(_sink_attention_forward_chunked(q[s:e], k[s:e], v[s:e], sink, chunk=256))
        return torch.cat(outputs, dim=0)
    for i in range(cu.numel() - 1):
        s, e = int(cu[i].item()), int(cu[i + 1].item())
        if e <= s:
            continue
        outputs.append(_SinkAttentionFunction.apply(q[s:e], k[s:e], v[s:e], sink))
    return torch.cat(outputs, dim=0)


def _fp32_attention_forward(
    self: Any,
    hidden_states: torch.Tensor,
    rope: torch.Tensor,
    varlen_handler: Any,
    modality_dispatcher: Any,
    cp_split_sizes: torch.Tensor,
) -> torch.Tensor:
    from inference.model.magi2_preview import apply_rotary_emb_torch

    x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
    g = self.linear_g(x, modality_dispatcher=modality_dispatcher)
    qkv = self.linear_qkv(x, modality_dispatcher=modality_dispatcher)
    q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)
    q = q.view(hidden_states.size(0), self.num_heads_q, self.head_dim).clone()
    k = k.view(hidden_states.size(0), self.num_heads_kv, self.head_dim).clone()
    v = v.view(hidden_states.size(0), self.num_heads_kv, self.head_dim)
    g = g.view(hidden_states.size(0), self.num_heads_q, 1).clone()
    q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
    k = self.k_norm(k, modality_dispatcher=modality_dispatcher)
    q = modality_dispatcher._inv_permute(q).unsqueeze(0)
    k = modality_dispatcher._inv_permute(k).unsqueeze(0)
    v = modality_dispatcher._inv_permute(v).unsqueeze(0)
    sin_emb, cos_emb = rope.tensor_split(2, -1)
    q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
    k = apply_rotary_emb_torch(k, cos_emb, sin_emb)
    out = _torch_attention_with_sink(
        q, k, v, varlen_handler, cp_split_sizes, self.config.attn_softcap, self.sinks
    )
    out = modality_dispatcher._permute(out)
    out = out * torch.sigmoid(g)
    out = out.reshape(-1, self.q_size).to(hidden_states.dtype)
    return self.linear_proj(out, modality_dispatcher=modality_dispatcher)


def _fp32_block_forward(
    self: Any,
    x: torch.Tensor,
    rope: torch.Tensor,
    varlen_handler: Any,
    modality_dispatcher: Any,
    cp_split_sizes: torch.Tensor,
) -> torch.Tensor:
    x = modality_dispatcher._permute(x)
    for layer in self.layers:
        x = layer(x, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
    return modality_dispatcher._inv_permute(x)


def _torch_mh_moe_forward(
    self: Any, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor
) -> torch.Tensor:
    from inference.flash_mh_moe import flash_mh_moe_global_sort

    gather_ids, probs, expert_offsets = flash_mh_moe_global_sort(
        topk_probs=topk_probs, topk_indices=topk_indices, num_experts=self.num_experts
    )
    H = x_heads.shape[1]
    E = self.num_experts
    y = torch.zeros_like(x_heads, dtype=torch.float32)
    gather_ids_cpu = gather_ids.detach().to(torch.int64)
    offsets_cpu = expert_offsets.detach().to(torch.int64).cpu()
    for global_expert in range(H * E):
        start = int(offsets_cpu[global_expert].item())
        end = int(offsets_cpu[global_expert + 1].item())
        if end <= start:
            continue
        head = global_expert // E
        token_ids = gather_ids_cpu[start:end]
        x_e = x_heads[token_ids, head, :]
        gate = torch.matmul(x_e.float(), self.W_gate[global_expert].float())
        up = torch.matmul(x_e.float(), self.W_up[global_expert].float())
        gate = gate.clamp(min=None, max=7.0)
        up = up.clamp(min=-7.0, max=7.0)
        hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        out_e = torch.matmul(hidden.to(x_heads.dtype), self.W_down[global_expert])
        out_e = out_e.float() * probs[start:end].unsqueeze(-1).float()
        y[:, head, :] = y[:, head, :].index_add(0, token_ids, out_e)
    return y.reshape(-1, self.num_heads * self.d_head).to(x_heads.dtype)


def _released_attention_grad_forward(
    self: Any,
    hidden_states: torch.Tensor,
    rope: torch.Tensor,
    varlen_handler: Any,
    modality_dispatcher: Any,
    cp_split_sizes: torch.Tensor,
) -> torch.Tensor:
    """Official Attention.forward with the FA3 custom-op boundary bypassed.

    The released forward uses the ``magi2_fa3_with_sink_cp`` custom op, which
    has no autograd registration in this runtime.  For gradient capture we keep
    the official Attention math and dtype casts, and call the official
    ``_flash_attn_with_sink_impl`` directly so FA3's autograd path
    (``fa3_varlen_func_with_sink``) is used.
    """
    import inference.model.magi2_preview as mod
    from inference.model.magi2_preview import apply_rotary_emb_torch

    x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
    g = self.linear_g(x, modality_dispatcher=modality_dispatcher)
    qkv = self.linear_qkv(x, modality_dispatcher=modality_dispatcher)
    q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)
    q = q.view(hidden_states.size(0), self.num_heads_q, self.head_dim).clone()
    k = k.view(hidden_states.size(0), self.num_heads_kv, self.head_dim).clone()
    v = v.view(hidden_states.size(0), self.num_heads_kv, self.head_dim)
    g = g.view(hidden_states.size(0), self.num_heads_q, 1).clone()
    q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
    k = self.k_norm(k, modality_dispatcher=modality_dispatcher)
    q = modality_dispatcher._inv_permute(q).unsqueeze(0)
    k = modality_dispatcher._inv_permute(k).unsqueeze(0)
    v = modality_dispatcher._inv_permute(v).unsqueeze(0)
    sin_emb, cos_emb = rope.tensor_split(2, -1)
    q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
    k = apply_rotary_emb_torch(k, cos_emb, sin_emb)

    cu_q = varlen_handler.cu_seqlens_q
    cu_k = varlen_handler.cu_seqlens_k
    if cu_q is not None:
        max_seqlen_q = (cu_q[1:] - cu_q[:-1]).max().item()
        max_seqlen_k = (cu_k[1:] - cu_k[:-1]).max().item()
    else:
        max_seqlen_q = q.shape[0]
        max_seqlen_k = k.shape[0]
    out = mod._flash_attn_with_sink_impl(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        cp_split_sizes=cp_split_sizes.tolist(),
        attn_softcap=self.config.attn_softcap,
        attn_sinks=self.sinks,
    )
    out = modality_dispatcher._permute(out)
    out = out * torch.sigmoid(g)
    out = out.reshape(-1, self.q_size).to(torch.bfloat16)
    return self.linear_proj(out, modality_dispatcher=modality_dispatcher)


@contextlib.contextmanager
def _released_attention_grad_shim() -> Iterator[None]:
    import inference.model.magi2_preview as mod

    orig = mod.Attention.forward
    try:
        mod.Attention.forward = _released_attention_grad_forward
        yield
    finally:
        mod.Attention.forward = orig


@contextlib.contextmanager
def _attention_autograd_shim() -> Iterator[None]:
    import inference.model.magi2_preview as mod

    orig = mod.Attention.forward
    try:
        mod.Attention.forward = _fp32_attention_forward
        yield
    finally:
        mod.Attention.forward = orig


@contextlib.contextmanager
def _attention_grad_shim(precision: str) -> Iterator[None]:
    if precision == "released_bf16":
        with _released_attention_grad_shim():
            yield
    else:
        with _attention_autograd_shim():
            yield


@contextlib.contextmanager
def _fp32_shims(model: Any) -> Iterator[None]:
    import inference.model.magi2_preview as mod

    orig_attn = mod.Attention.forward
    orig_block = mod.TransformerBlock.forward
    orig_moe = mod.CoreMultiHeadMoE._flash_forward
    saved: list[tuple[Any, str]] = []
    try:
        mod.Attention.forward = _fp32_attention_forward
        mod.TransformerBlock.forward = _fp32_block_forward
        mod.CoreMultiHeadMoE._flash_forward = _torch_mh_moe_forward
        for sub in model.modules():
            if isinstance(sub, mod.MultiModalityRMSNorm):
                saved.append((sub, sub.backend))
                sub.backend = "torch"
        for layer in model.block.layers:
            handler = getattr(layer, "mhc_handler", None)
            if handler is not None:
                saved.append((handler, handler.backend))
                handler.backend = "torch"
        yield
    finally:
        mod.Attention.forward = orig_attn
        mod.TransformerBlock.forward = orig_block
        mod.CoreMultiHeadMoE._flash_forward = orig_moe
        for obj, old in saved:
            obj.backend = old


# ---------------------------------------------------------------------------
# Gradient capture
# ---------------------------------------------------------------------------


class _OutputGradCache:
    """One fixed FP32 output gradient per (module, shape), shared by all runs."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.cache: dict[tuple[str, tuple[int, ...]], TensorRef] = {}

    def get(
        self,
        module_key: str,
        name: str,
        shape: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, TensorRef]:
        shape_t = tuple(int(d) for d in shape)
        cache_key = (module_key, shape_t)
        if cache_key not in self.cache:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(_grad_seed(module_key, shape_t))
            base = torch.randn(shape_t, generator=gen, dtype=torch.float32)
            rms = float(torch.sqrt(torch.mean(base * base)).item())
            if rms > 0:
                base = base / rms
            rel = f"grads/output_grads/{module_key}/" f"shape_{_sha_short(str(shape_t))}.pt"
            path = self.output_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                torch.save({"tensors": {name: base.contiguous()}}, path)
            ref = TensorRef.from_tensor(
                name=name,
                artifact=rel,
                subtensor=name,
                tensor=base.contiguous(),
                modality="shared",
            )
            self.cache[cache_key] = ref
            del base
        ref = self.cache[cache_key]
        _require(ref.name == name, f"output grad cache name mismatch {ref.name} != {name}")
        path = self.output_dir / ref.artifact
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        tensor = payload["tensors"][ref.subtensor]
        return tensor.to(device=device, dtype=dtype), ref

    def ref_from_existing(self, module_key: str, name: str, shape: Sequence[int]) -> TensorRef:
        shape_t = tuple(int(d) for d in shape)
        cache_key = (module_key, shape_t)
        if cache_key not in self.cache:
            rel = f"grads/output_grads/{module_key}/shape_{_sha_short(str(shape_t))}.pt"
            path = self.output_dir / rel
            _require(path.is_file(), f"missing existing output gradient artifact: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            tensor = payload["tensors"][name]
            ref = TensorRef.from_tensor(
                name=name,
                artifact=rel,
                subtensor=name,
                tensor=tensor,
                modality="shared",
            )
            del tensor, payload
            self.cache[cache_key] = ref
        ref = self.cache[cache_key]
        _require(ref.name == name, f"output grad cache name mismatch {ref.name} != {name}")
        return ref


def _grad_seed(*parts: Any) -> int:
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


class _ReplayCapture:
    def __init__(self) -> None:
        self.pre_args: tuple[Any, ...] | None = None
        self.post_args: tuple[Any, ...] | None = None
        self.layer_args: dict[int, tuple[Any, ...]] = {}
        self._handles: list[Any] = []

    def attach(self, model: Any) -> None:
        def clone_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
            # Replay slices are moved back to GPU one module/branch at a time;
            # keeping the snapshots on CPU avoids multi-GB GPU duplicates.
            return tuple(
                a.detach().to("cpu").clone() if isinstance(a, torch.Tensor) else a for a in args
            )

        def pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            self.pre_args = clone_args(args)

        def post_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            self.post_args = clone_args(args)

        self._handles.append(
            model.pre_adapter.register_forward_pre_hook(pre_hook, with_kwargs=True)
        )
        self._handles.append(
            model.post_adapter.register_forward_pre_hook(post_hook, with_kwargs=True)
        )
        for layer_idx in (0, 1):
            layer = model.block.layers[layer_idx]

            def make_hook(idx: int):
                def hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    self.layer_args[idx] = clone_args(args)

                return hook

            self._handles.append(
                layer.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True)
            )

    def detach(self) -> None:
        while self._handles:
            self._handles.pop().remove()


class _LoadedReplayInputs:
    """Replay inputs loaded from the released gradient run for FP32 replay."""

    def __init__(
        self,
        pre_args: tuple[Any, ...],
        post_args: tuple[Any, ...],
        layer_args: dict[int, tuple[Any, ...]],
    ) -> None:
        self.pre_args = pre_args
        self.post_args = post_args
        self.layer_args = layer_args

    def detach(self) -> None:
        return None


def _widen_recorded_tensor(tensor: torch.Tensor) -> torch.Tensor:
    value = tensor.detach().to("cpu").contiguous()
    if value.is_floating_point():
        return value.float()
    return value


def _save_recorded_replay_inputs(replay: _ReplayCapture, path: Path) -> None:
    _require(replay.pre_args is not None, "released replay pre_args missing")
    _require(replay.post_args is not None, "released replay post_args missing")
    _require(0 in replay.layer_args and 1 in replay.layer_args, "layer replay args missing")
    payload = {
        "pre_x": replay.pre_args[0].detach().to("cpu").contiguous(),
        "pre_coords": replay.pre_args[1].detach().to("cpu").contiguous(),
        "post_x": replay.post_args[0].detach().to("cpu").contiguous(),
        "layer0_hidden": replay.layer_args[0][0].detach().to("cpu").contiguous(),
        "layer0_rope": replay.layer_args[0][1].detach().to("cpu").contiguous(),
        "layer1_hidden": replay.layer_args[1][0].detach().to("cpu").contiguous(),
        "layer1_rope": replay.layer_args[1][1].detach().to("cpu").contiguous(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tensors": payload}, path)


def _load_recorded_replay_inputs(path: Path) -> _LoadedReplayInputs:
    _require(path.is_file(), f"missing released replay inputs: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    tensors = payload.get("tensors")
    _require(isinstance(tensors, Mapping), f"invalid released replay inputs: {path}")
    required = (
        "pre_x",
        "pre_coords",
        "post_x",
        "layer0_hidden",
        "layer0_rope",
        "layer1_hidden",
        "layer1_rope",
    )
    _require(all(key in tensors for key in required), f"released replay inputs incomplete: {path}")
    return _LoadedReplayInputs(
        pre_args=(
            _widen_recorded_tensor(tensors["pre_x"]),
            _widen_recorded_tensor(tensors["pre_coords"]),
        ),
        post_args=(_widen_recorded_tensor(tensors["post_x"]),),
        layer_args={
            0: (
                _widen_recorded_tensor(tensors["layer0_hidden"]),
                _widen_recorded_tensor(tensors["layer0_rope"]),
                None,
                None,
                None,
            ),
            1: (
                _widen_recorded_tensor(tensors["layer1_hidden"]),
                _widen_recorded_tensor(tensors["layer1_rope"]),
                None,
                None,
                None,
            ),
        },
    )


def _compute_adapter_grads(
    model: Any,
    replay: _ReplayCapture,
    inputs: Mapping[str, Any],
    seed: int,
    branch_idx: int,
    device: torch.device,
    grad_cache: _OutputGradCache,
) -> tuple[dict[str, torch.Tensor], dict[str, TensorRef]]:
    from inference.model.magi2_preview import Modality

    _require(replay.pre_args is not None and replay.post_args is not None, "replay args missing")
    cu = inputs["cu_seqlens"].to(torch.int64).cpu()
    start, end = int(cu[branch_idx].item()), int(cu[branch_idx + 1].item())
    mapped = inputs["modality_mapping"].clone()
    mapped[mapped == Modality.TIME] = Modality.TEXT
    branch_map = mapped[start:end].contiguous()

    param_grads: dict[str, torch.Tensor] = {}
    output_refs: dict[str, TensorRef] = {}

    # pre_adapter
    pre = model.pre_adapter
    x_in = replay.pre_args[0][start:end].detach().clone().to(device)
    coords_in = replay.pre_args[1][start:end].detach().clone().to(device)
    video_idx = (branch_map == Modality.VIDEO).nonzero().flatten().to(device)
    audio_idx = (branch_map == Modality.AUDIO).nonzero().flatten().to(device)
    text_idx = (branch_map == Modality.TEXT).nonzero().flatten().to(device)
    time_idx = torch.empty(0, dtype=torch.long, device=device)
    with torch.enable_grad():
        out_x, _ = pre(x_in, coords_in, video_idx, audio_idx, text_idx, time_idx)
        name = "pre_adapter.output_grad"
        grad_out, ref = grad_cache.get("pre_adapter", name, out_x.shape, out_x.dtype, device)
        output_refs[name] = ref
        params = dict(pre.named_parameters())
        names = [n for n, p in params.items() if p.requires_grad]
        grads = torch.autograd.grad(
            out_x, [params[n] for n in names], grad_outputs=grad_out, allow_unused=True
        )
        for n, grad in zip(names, grads):
            _require(grad is not None, f"pre_adapter parameter {n!r} has no gradient")
            param_grads[f"pre_adapter.{n}.grad"] = grad.detach().to("cpu")

    # post_adapter
    post = model.post_adapter
    post_in = replay.post_args[0][start:end].detach().clone().to(device)
    video_idx = (branch_map == Modality.VIDEO).nonzero().flatten().to(device)
    audio_idx = (branch_map == Modality.AUDIO).nonzero().flatten().to(device)
    with torch.enable_grad():
        out = post(post_in, video_idx, audio_idx)
        name = "post_adapter.output_grad"
        grad_out, ref = grad_cache.get("post_adapter", name, out.shape, out.dtype, device)
        output_refs[name] = ref
        params = dict(post.named_parameters())
        names = [n for n, p in params.items() if p.requires_grad]
        grads = torch.autograd.grad(
            out, [params[n] for n in names], grad_outputs=grad_out, allow_unused=True
        )
        for n, grad in zip(names, grads):
            _require(grad is not None, f"post_adapter parameter {n!r} has no gradient")
            param_grads[f"post_adapter.{n}.grad"] = grad.detach().to("cpu")
    return param_grads, output_refs


def _compute_dense_layer_grads(
    model: Any,
    replay: Any,
    inputs: Mapping[str, Any],
    seed: int,
    branch_idx: int,
    device: torch.device,
    grad_cache: _OutputGradCache,
    *,
    precision: str,
) -> tuple[dict[str, torch.Tensor], dict[str, TensorRef]]:
    from inference.model.magi2_preview import Modality, ModalityDispatcher, VarlenHandler

    cu = inputs["cu_seqlens"].to(torch.int64).cpu()
    start, end = int(cu[branch_idx].item()), int(cu[branch_idx + 1].item())
    mapped = inputs["modality_mapping"].clone()
    mapped[mapped == Modality.TIME] = Modality.TEXT
    dispatcher_full = ModalityDispatcher(mapped, 3)
    positions = dispatcher_full.inv_permute_mapping[start:end].to(torch.int64).cpu()
    branch_map = mapped[start:end].contiguous()
    branch_dispatcher = ModalityDispatcher(branch_map, 3)
    branch_varlen = VarlenHandler(
        cu_seqlens_q=torch.tensor([0, end - start], dtype=torch.int32, device=device),
        cu_seqlens_k=torch.tensor([0, end - start], dtype=torch.int32, device=device),
        max_seqlen_q=end - start,
        max_seqlen_k=end - start,
    )
    cp_split_sizes = torch.tensor([end - start], dtype=torch.long, device=device)
    param_grads: dict[str, torch.Tensor] = {}
    output_refs: dict[str, TensorRef] = {}
    for layer_idx in (0, 1):
        layer = model.block.layers[layer_idx]
        hidden_full, rope_full, _varlen, _disp, _cp = replay.layer_args[layer_idx]
        rope_branch = rope_full[start:end].detach().to(device)
        x_orig = hidden_full.index_select(0, positions).detach().to(device)
        x_perm = branch_dispatcher._permute(x_orig)
        with torch.enable_grad(), _attention_grad_shim(precision):
            layer_input = x_perm.detach().clone().requires_grad_(True)
            out = layer(layer_input, rope_branch, branch_varlen, branch_dispatcher, cp_split_sizes)
            module_key = f"layers.{layer_idx}"
            name = f"{module_key}.output_grad"
            grad_out, ref = grad_cache.get(module_key, name, out.shape, out.dtype, device)
            output_refs[name] = ref
            params = dict(layer.named_parameters())
            names = [n for n, p in params.items() if p.requires_grad]
            grads = torch.autograd.grad(
                out, [params[n] for n in names], grad_outputs=grad_out, allow_unused=True
            )
            for n, grad in zip(names, grads):
                _require(grad is not None, f"layers.{layer_idx} parameter {n!r} has no gradient")
                param_grads[f"{module_key}.{n}.grad"] = grad.detach().to("cpu")
            del layer_input, out, grad_out, grads, params, names
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return param_grads, output_refs


def _replay_forward_for_grads(
    model: Any, inputs: Mapping[str, Any], device: torch.device
) -> _ReplayCapture:
    replay = _ReplayCapture()
    replay.attach(model)
    model_inputs = _model_inputs(inputs, device)
    try:
        with torch.no_grad():
            _ = model(
                model_inputs["x"],
                model_inputs["coords_mapping"],
                model_inputs["modality_mapping"],
                model_inputs["varlen_handler"],
                model_inputs["time_token_sequence"],
            )
    finally:
        del model_inputs
        # Hooks must not fire again while replaying pre/post adapters and layers.
        replay.detach()
    return replay


# ---------------------------------------------------------------------------
# Capture phases
# ---------------------------------------------------------------------------


def _stat_update(
    stats: dict[str, dict[str, Any]], key: str, input_id: str, rel_l2: float, max_abs: float
) -> None:
    entry = stats.setdefault(key, {"inputs": set(), "max_rel_l2": 0.0, "max_abs": 0.0})
    entry["inputs"].add(input_id)
    entry["max_rel_l2"] = max(entry["max_rel_l2"], rel_l2)
    entry["max_abs"] = max(entry["max_abs"], max_abs)


def _capture_precision(
    *,
    precision: str,
    model: Any,
    output_dir: Path,
    inputs_by_seed: Mapping[int, dict[str, Any]],
    published_seeds: set[int],
    calibration_seeds: set[int],
    tmp_root: Path,
    grad_cache: _OutputGradCache,
    forward_stats: dict[str, dict[str, Any]],
    grad_stats: dict[str, dict[str, Any]],
    released_limit_dirs: dict[int, Path],
    released_grad_paths: dict[tuple[int, str], Path],
    route_agreement: dict[str, RouteAgreementRecord],
) -> tuple[list[FixtureSample], list[FixtureSample], dict[str, Any]]:
    forward_samples: list[FixtureSample] = []
    gradient_samples: list[FixtureSample] = []
    drift: dict[str, Any] = {}
    device = next(model.parameters()).device

    for seed in inputs_by_seed:
        inputs = inputs_by_seed[seed]
        published = seed in published_seeds
        # ---- forward run 1 (published) or temp (limit-only) ----
        if published:
            run1_dir = output_dir / "raw" / precision / "run1" / f"seed{seed}"
        else:
            run1_dir = tmp_root / precision / f"seed{seed}" / "run1"
        run1_rank = _run_forward_capture(model, inputs, run1_dir)
        _compact_raw_rank(run1_rank)
        if published:
            forward_samples.extend(
                _build_forward_sample(output_dir, precision, seed, run1_rank, inputs)
            )
        # ---- forward run 2 (drift): published requests only ----
        if published:
            run2_dir = tmp_root / f"drift_{precision}" / f"seed{seed}" / "run2"
            run2_rank = _run_forward_capture(model, inputs, run2_dir)
            drift.update(
                _drift_between_raw_dirs(
                    run1_rank,
                    run2_rank,
                    inputs,
                    prefix=f"seed{seed}",
                )
            )
            shutil.rmtree(run2_dir, ignore_errors=True)

        # ---- published/limit forward stats ----
        if not published:
            if precision == "released_bf16":
                released_limit_dirs[seed] = run1_rank
            else:
                released_rank = released_limit_dirs.pop(seed)
                _accumulate_raw_pair_stats(
                    released_rank,
                    run1_rank,
                    inputs,
                    seed,
                    forward_stats,
                    route_agreement,
                )
                shutil.rmtree(released_rank.parent.parent, ignore_errors=True)
                shutil.rmtree(run1_rank.parent.parent, ignore_errors=True)
        elif seed in calibration_seeds:
            if precision == "released_bf16":
                released_limit_dirs[seed] = run1_rank
            else:
                released_rank = released_limit_dirs.pop(seed)
                _accumulate_raw_pair_stats(
                    released_rank,
                    run1_rank,
                    inputs,
                    seed,
                    forward_stats,
                    route_agreement,
                )
                # keep published output raw artifacts on disk

        # ---- gradients ----
        recorded_inputs_path = tmp_root / "released_grad_inputs" / f"seed{seed}.pt"
        if precision == "released_bf16":
            replay = _replay_forward_for_grads(model, inputs, device)
            _save_recorded_replay_inputs(replay, recorded_inputs_path)
        else:
            # RFC row 03 rule 3: both runs start from the released recorded
            # block input, widened to FP32 for the reference run.
            replay = _load_recorded_replay_inputs(recorded_inputs_path)
        try:
            for branch_idx, branch in enumerate(CFG_BRANCHES):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                p1, o1 = _compute_adapter_grads(
                    model, replay, inputs, seed, branch_idx, device, grad_cache
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                p2, o2 = _compute_dense_layer_grads(
                    model,
                    replay,
                    inputs,
                    seed,
                    branch_idx,
                    device,
                    grad_cache,
                    precision=precision,
                )
                param_grads = {**p1, **p2}
                output_refs = {**o1, **o2}
                if published:
                    rel = f"grads/{precision}/seed{seed}/{branch}.pt"
                    path = output_dir / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"tensors": param_grads}, path)
                    refs = {
                        name: TensorRef.from_tensor(
                            name=name, artifact=rel, subtensor=name, tensor=tensor
                        )
                        for name, tensor in param_grads.items()
                    }
                    refs.update(output_refs)
                    gradient_samples.append(
                        FixtureSample(
                            sample_id=sample_id(seed, branch, precision) + ":grad",
                            seed=seed,
                            role=role_for_seed(seed),
                            branch=branch,
                            precision=precision,
                            capture_index=f"grads/{precision}/seed{seed}/{branch}.pt",
                            tensors=refs,
                        )
                    )
                    # Re-run the published gradient pass for independent drift.
                    p1_repeat, _ = _compute_adapter_grads(
                        model, replay, inputs, seed, branch_idx, device, grad_cache
                    )
                    p2_repeat, _ = _compute_dense_layer_grads(
                        model,
                        replay,
                        inputs,
                        seed,
                        branch_idx,
                        device,
                        grad_cache,
                        precision=precision,
                    )
                    repeat_grads = {**p1_repeat, **p2_repeat}
                    _require(
                        set(repeat_grads) == set(param_grads),
                        f"gradient drift tensor set mismatch for seed {seed} {branch}",
                    )
                    for name, record in compute_drift(param_grads, repeat_grads).items():
                        drift_key = f"grad/seed{seed}/{branch}/{name}"
                        drift[drift_key] = replace(record, tensor_key=drift_key)
                    del p1_repeat, p2_repeat, repeat_grads
                else:
                    if precision == "released_bf16":
                        rel = tmp_root / "grads_released" / f"seed{seed}" / f"{branch}.pt"
                        rel.parent.mkdir(parents=True, exist_ok=True)
                        torch.save({"tensors": param_grads}, rel)
                        released_grad_paths[(seed, branch)] = rel
                    else:
                        rel = released_grad_paths.pop((seed, branch))
                        payload = torch.load(rel, map_location="cpu", weights_only=True)
                        released_grads = payload["tensors"]
                        input_id = calibration_input_id(seed, branch)
                        _require(
                            set(released_grads) == set(param_grads),
                            f"gradient tensor name mismatch for seed {seed} {branch}",
                        )
                        for name in sorted(param_grads):
                            _, rel_l2, max_abs = compute_limit_stats(
                                name,
                                [(input_id, released_grads[name], param_grads[name])],
                            )
                            _stat_update(grad_stats, name, input_id, rel_l2, max_abs)
                        rel.unlink(missing_ok=True)
                # accumulate published calibration seed17 gradient stats
                if published and seed in calibration_seeds:
                    if precision == "released_bf16":
                        rel_path = output_dir / f"grads/released_bf16/seed{seed}/{branch}.pt"
                        released_grad_paths[(seed, branch)] = rel_path
                    else:
                        rel_path = released_grad_paths.pop((seed, branch))
                        payload = torch.load(rel_path, map_location="cpu", weights_only=True)
                        released_grads = payload["tensors"]
                        input_id = calibration_input_id(seed, branch)
                        _require(
                            set(released_grads) == set(param_grads),
                            f"released/FP32 gradient names mismatch for seed {seed} {branch}",
                        )
                        for name in sorted(param_grads):
                            _, rel_l2, max_abs = compute_limit_stats(
                                name,
                                [(input_id, released_grads[name], param_grads[name])],
                            )
                            _stat_update(grad_stats, name, input_id, rel_l2, max_abs)
                del param_grads, output_refs
        finally:
            replay.detach()
            del replay
            if precision == "fp32":
                recorded_inputs_path.unlink(missing_ok=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return forward_samples, gradient_samples, drift


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _limits_from_stats(
    stats: Mapping[str, Mapping[str, Any]],
    calibration_inputs: Sequence[str],
    expected_tensor_names: Sequence[str],
) -> dict[str, Any]:
    expected_names = set(expected_tensor_names)
    expected_inputs = set(calibration_inputs)
    _require(
        len(calibration_inputs) == 6 and len(expected_inputs) == 6,
        "row 03 requires exactly six calibration inputs",
    )
    _require(
        set(stats) == expected_names,
        f"calibration stats tensor mismatch: "
        f"missing={sorted(expected_names - set(stats))} "
        f"extra={sorted(set(stats) - expected_names)}",
    )
    limits: dict[str, Any] = {}
    for name in sorted(expected_names):
        entry = stats[name]
        _require(
            set(entry["inputs"]) == expected_inputs,
            f"tensor {name!r} needs measurements on exactly the six calibration inputs, "
            f"got {sorted(entry['inputs'])}",
        )
        limits[name] = make_tensor_limit(
            name,
            calibration_inputs,
            float(entry["max_rel_l2"]),
            float(entry["max_abs"]),
        )
    return limits


def _limits_summary(
    manifest: OfficialFixtureManifest,
    forward_stats: Mapping[str, Mapping[str, Any]],
    grad_stats: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    def records(
        limits: Mapping[str, Any], stats: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, limit in sorted(limits.items()):
            entry = stats[name]
            out[name] = {
                **limit.to_dict(),
                "measured_max_rel_l2": float(entry["max_rel_l2"]),
                "measured_max_abs_over_ref_rms": float(entry["max_abs"]),
            }
        return out

    return {
        "schema_version": manifest.schema_version,
        "rfc_row": manifest.rfc_row,
        "row_name": manifest.row_name,
        "manifest_digest": manifest.manifest_digest,
        "calibration_inputs": [
            calibration_input_id(seed, branch)
            for seed in CALIBRATION_SEEDS
            for branch in CFG_BRANCHES
        ],
        "forward_limits": records(manifest.limits, forward_stats),
        "gradient_limits": records(manifest.gradient_limits, grad_stats),
        "constant_output_gradients": list(manifest.constant_output_gradients),
        "route_agreement": {
            key: record.to_dict() for key, record in sorted(manifest.route_agreement.items())
        },
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_origin(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    origin = getattr(module, "__file__", None)
    return str(Path(origin).resolve()) if origin else None


def _package_or_module_version(dist_name: str, module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        module = None
    if module is not None:
        module_version = getattr(module, "__version__", None)
        if module_version is not None:
            return str(module_version)
    version = _package_version(dist_name)
    if version is not None:
        origin = _module_origin(module_name) if module is not None else None
        return f"{version} ({origin})" if origin else version
    origin = _module_origin(module_name) if module is not None else None
    return f"unpackaged:{origin}" if origin else None


def _callable_ref(obj: Any) -> str:
    if obj is None:
        return "unavailable"
    module = getattr(obj, "__module__", None) or getattr(type(obj), "__module__", "unknown")
    qualname = getattr(obj, "__qualname__", None) or getattr(type(obj), "__qualname__", repr(obj))
    try:
        origin = inspect.getsourcefile(obj)
    except Exception:
        origin = None
    return f"{module}.{qualname} ({origin})" if origin else f"{module}.{qualname}"


def _cuda_driver_version() -> str | None:
    try:
        raw = torch._C._cuda_getDriverVersion()
    except Exception:
        raw = None
    if isinstance(raw, int) and raw > 0:
        return f"{raw // 1000}.{(raw % 1000) // 10}"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[0] if lines else None


def _probe_runtime_kernels(model: Any | None = None) -> dict[str, str]:
    import inference.model.magi2_preview as mod

    try:
        import inference.flash_mh_moe as moe_mod
    except Exception:
        moe_mod = None

    kernels = {
        "released_attention_forward": (
            f"official {_callable_ref(getattr(mod, 'flash_attn_with_sink', None))} "
            f"-> {_callable_ref(getattr(mod, '_flash_attn_with_sink_impl', None))}"
        ),
        "released_attention_gradient": (
            f"official {_callable_ref(_released_attention_grad_forward)} "
            f"-> {_callable_ref(getattr(mod, '_flash_attn_with_sink_impl', None))} "
            f"-> {_callable_ref(getattr(mod, '_fa3_varlen_func_with_sink_inference', None))}"
        ),
        "released_moe": (
            f"official {_callable_ref(getattr(mod.CoreMultiHeadMoE, '_flash_forward', None))} "
            f"-> {_callable_ref(getattr(moe_mod, 'flash_mh_moe_global_sort', None))}"
        ),
        "fp32_reference_attention": (
            f"{_callable_ref(_fp32_attention_forward)} "
            f"-> {_callable_ref(_torch_attention_with_sink)} "
            f"-> {_callable_ref(_SinkAttentionFunction)}"
        ),
        "fp32_reference_moe": _callable_ref(_torch_mh_moe_forward),
    }

    if model is not None:
        mhc_layers = {}
        norm_backends = set()
        for index, layer in enumerate(model.block.layers):
            handler = getattr(layer, "mhc_handler", None)
            if handler is not None:
                mhc_layers[f"layer_{index}"] = (
                    f"{type(handler).__module__}.{type(handler).__qualname__}:"
                    f"backend={getattr(handler, 'backend', None)}"
                )
        for submodule in model.modules():
            if isinstance(submodule, mod.MultiModalityRMSNorm):
                norm_backends.add(
                    f"{type(submodule).__module__}.{type(submodule).__qualname__}:"
                    f"backend={getattr(submodule, 'backend', None)}"
                )
        kernels["released_mhc"] = (
            "model mhc_handler readback: "
            + json.dumps(mhc_layers, sort_keys=True)
            + "; gradient path uses the official PyTorch branch when grad is enabled"
        )
        kernels["fp32_reference_mhc_norm"] = (
            "FP32 capture shim sets MultiModalityRMSNorm and mhc_handler backends "
            "to 'torch'; restored model RMSNorm readback: " + json.dumps(sorted(norm_backends))
        )
    else:
        kernels["released_mhc"] = (
            f"MAGI2_MHC_BACKEND={os.environ.get('MAGI2_MHC_BACKEND')!r} "
            "(model instance unavailable for backend readback)"
        )
        kernels["fp32_reference_mhc_norm"] = "MultiModalityRMSNorm PyTorch backend"

    try:
        import flash_attn_interface as fa
    except Exception:
        fa = None
    if fa is not None:
        fwd = getattr(fa, "_flash_attn_forward", None)
        bwd = getattr(fa, "_flash_attn_backward", None)
        kernels["pinned_fa3_api_adapter"] = (
            f"flash_attn_interface={_module_origin('flash_attn_interface')}; "
            f"forward={_callable_ref(fwd)} "
            f"wrapped={getattr(fwd, '__wrapped__', None) is not None}; "
            f"backward={_callable_ref(bwd)} "
            f"wrapped={getattr(bwd, '__wrapped__', None) is not None}"
        )
    else:
        kernels["pinned_fa3_api_adapter"] = "flash_attn_interface unavailable"

    kernels["unsupported_deterministic"] = (
        f"MAGI2_DETERMINISTIC={os.environ.get('MAGI2_DETERMINISTIC')!r}; "
        f"MAGI_ATTENTION_DETERMINISTIC_MODE="
        f"{os.environ.get('MAGI_ATTENTION_DETERMINISTIC_MODE')!r}; "
        "official FA3/Triton deterministic mode is the supported setting; "
        "the FP32 reference is PyTorch and not claimed bit-identical to BF16"
    )
    return kernels


def _collect_runtime(device: torch.device, model: Any | None = None) -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(device) if cuda_available else "cpu"
    tf32 = {
        "cuda_matmul_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
    }
    versions = {
        "torch": torch.__version__,
        "triton": _package_version("triton"),
        "flash_attn": _package_or_module_version("flash-attn", "flash_attn"),
        "flash_attn_3": _package_or_module_version("flash-attn-3", "flash_attn_3"),
        "magi_attention": _package_or_module_version("magi-attention", "magi_attention"),
        "magi_attention_extensions": _package_or_module_version(
            "magi-attention-extensions", "magi_attn_extensions"
        ),
        "magi_compiler": _package_version("magi-compiler"),
        "cuda_runtime": torch.version.cuda,
        "cuda_driver": _cuda_driver_version(),
        "modules": {
            name: _module_origin(name)
            for name in (
                "flash_attn_interface",
                "magi_attention",
                "magi_attn_extensions",
            )
        },
    }
    return {
        "device": device_name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cp_size": 1,
        "ep_size": 1,
        "topology": "CP1/EP1",
        "env": {
            key: os.environ.get(key)
            for key in (
                "MAGI2_MHC_BACKEND",
                "MAGI2_ROUTER_BIAS_SOURCE",
                "MAGI2_DETERMINISTIC",
                "MAGI_ATTENTION_DETERMINISTIC_MODE",
            )
        },
        "versions": versions,
        "tf32": tf32,
        "kernels": _probe_runtime_kernels(model),
        "published_seeds": list(CALIBRATION_SEEDS[:1]) + [HELD_OUT_SEED],
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "held_out_seed": HELD_OUT_SEED,
    }


def run(args: argparse.Namespace) -> None:
    checkout = Path(args.sandai_checkout).resolve()
    weights_root = Path(args.weights_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "verify":
        manifest_path = output_dir / "manifest.json"
        manifest = OfficialFixtureManifest.from_json(manifest_path.read_text())
        manifest.validate(artifact_root=output_dir, verify_artifacts=True)
        print(f"manifest verified: {manifest_path}")
        return

    _add_checkout(checkout)
    if args.stage in ("all",):
        _install_pinned_fa3_compat()
    device = torch.device(
        args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    _init_distributed(device)
    os.environ["MAGI2_CKPT_ROOT"] = str(weights_root)
    os.environ.setdefault("MAGI2_MHC_BACKEND", "triton")
    os.environ.setdefault("MAGI2_ROUTER_BIAS_SOURCE", "ema")

    config = _load_config(checkout, weights_root)
    prompts = {seed: DEFAULT_PROMPTS[seed] for seed in args.seeds}
    negative_prompt = os.environ.get("NEGATIVE_PROMPT", DEFAULT_NEGATIVE_PROMPT)
    if args.stage in ("all", "text"):
        _encode_text_stage(weights_root, output_dir, device, prompts, negative_prompt)
        if args.stage == "text":
            return

    inputs_by_seed: dict[int, dict[str, Any]] = {}
    fixture_requests: list[FixtureRequest] = []
    for seed in args.seeds:
        inputs, request = _build_request(
            seed,
            config,
            output_dir,
            device,
            width=args.width,
            height=args.height,
            seconds=args.seconds,
            steps=args.steps,
            prompt=prompts[seed],
            negative_prompt=negative_prompt,
        )
        for key in _HEAVY_INPUT_KEYS:
            value = inputs.get(key)
            if isinstance(value, torch.Tensor):
                inputs[key] = value.detach().to("cpu")
        inputs_by_seed[seed] = inputs
        fixture_requests.append(request)

    published_seeds = {int(s) for s in args.published_seeds.split(",")}
    calibration_seeds = set(CALIBRATION_SEEDS)
    tmp_root = Path(args.tmp_dir).resolve()
    shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    grad_cache = _OutputGradCache(output_dir)
    forward_stats: dict[str, dict[str, Any]] = {}
    grad_stats: dict[str, dict[str, Any]] = {}
    released_limit_dirs: dict[int, Path] = {}
    released_grad_paths: dict[tuple[int, str], Path] = {}
    all_forward_samples: list[FixtureSample] = []
    all_gradient_samples: list[FixtureSample] = []
    drift_by_precision: dict[str, Any] = {}
    weight_records: dict[str, Any] = {}
    route_agreement: dict[str, RouteAgreementRecord] = {}
    runtime_record: dict[str, Any] | None = None

    for precision in PRECISIONS:
        model, state_dict, shards = _build_reduced_model(weights_root, config)
        model = model.to(device).eval()
        if precision == "fp32":
            model.float().eval()
        else:
            weight_records = _export_weight_slices(weights_root, output_dir, state_dict, shards)
        del state_dict, shards
        gc.collect()
        shim = _fp32_shims(model) if precision == "fp32" else contextlib.nullcontext()
        with shim:
            samples, grad_samples, drift = _capture_precision(
                precision=precision,
                model=model,
                output_dir=output_dir,
                inputs_by_seed=inputs_by_seed,
                published_seeds=published_seeds,
                calibration_seeds=calibration_seeds,
                tmp_root=tmp_root,
                grad_cache=grad_cache,
                forward_stats=forward_stats,
                grad_stats=grad_stats,
                released_limit_dirs=released_limit_dirs,
                released_grad_paths=released_grad_paths,
                route_agreement=route_agreement,
            )
        all_forward_samples.extend(samples)
        all_gradient_samples.extend(grad_samples)
        drift_by_precision[precision] = drift
        runtime_record = _collect_runtime(device, model)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    calibration_inputs = tuple(
        calibration_input_id(seed, branch) for seed in CALIBRATION_SEEDS for branch in CFG_BRANCHES
    )
    # Output gradients are shared constants across precisions -> zero difference.
    output_grad_names = set(CONSTANT_OUTPUT_GRADIENT_TENSORS)
    forward_names = set(REQUIRED_FORWARD_TENSORS)
    for sample in all_forward_samples:
        forward_names.update(sample.tensors)
    forward_names -= set(STRUCTURAL_FORWARD_TENSORS)
    grad_names = set(output_grad_names)
    for sample in all_gradient_samples:
        grad_names.update(sample.tensors)
    grad_names -= output_grad_names
    limits = _limits_from_stats(
        forward_stats,
        calibration_inputs,
        expected_tensor_names=sorted(forward_names),
    )
    gradient_limits = _limits_from_stats(
        grad_stats,
        calibration_inputs,
        expected_tensor_names=sorted(grad_names),
    )
    if runtime_record is None:
        runtime_record = _collect_runtime(device)
    manifest = OfficialFixtureManifest.create(
        architecture={
            "num_layers": REDUCED_NUM_LAYERS,
            "mm_layers": list(REDUCED_MM_LAYERS),
            "moe_layers": list(REDUCED_MOE_LAYERS),
            "hidden_size": config.arch_config.hidden_size,
            "head_dim": config.arch_config.head_dim,
            "num_query_groups": config.arch_config.num_query_groups,
            "params_dtype": str(config.arch_config.params_dtype),
        },
        runtime={
            **runtime_record,
            "published_seeds": sorted(published_seeds),
            "calibration_seeds": list(CALIBRATION_SEEDS),
            "held_out_seed": HELD_OUT_SEED,
            "limit_only_seeds": sorted(set(args.seeds) - published_seeds),
            "timestep": {str(k): v["timestep"] for k, v in inputs_by_seed.items()},
        },
        requests=fixture_requests,
        samples=all_forward_samples,
        gradient_samples=all_gradient_samples,
        limits=limits,
        gradient_limits=gradient_limits,
        weight_slices=weight_records,
        drift=drift_by_precision,
        constant_output_gradients=CONSTANT_OUTPUT_GRADIENT_TENSORS,
        route_agreement=route_agreement,
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(manifest.to_json())
    manifest.validate(artifact_root=output_dir, verify_artifacts=True)
    limits_summary_path = output_dir / "limits.json"
    limits_summary_path.write_text(
        json.dumps(
            _limits_summary(manifest, forward_stats, grad_stats),
            sort_keys=True,
            indent=2,
        )
    )
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"manifest written and verified: {manifest_path}")
    print(f"limits summary written: {limits_summary_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture RFC #1114 row 03 MAGI-2 Preview official fixtures"
    )
    parser.add_argument("--sandai-checkout", required=True, type=Path)
    parser.add_argument("--weights-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tmp-dir", default="/tmp/magi2-row03-limits", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--seeds",
        type=lambda s: tuple(int(x) for x in s.split(",")),
        default=(*CALIBRATION_SEEDS, HELD_OUT_SEED),
    )
    parser.add_argument("--published-seeds", default="17,42")
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--stage", choices=("all", "text", "verify"), default="all")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.seeds = tuple(args.seeds)
    if HELD_OUT_SEED not in args.seeds or not all(s in args.seeds for s in CALIBRATION_SEEDS):
        raise RunnerError("row 03 requires seeds 17, 18, 19 and 42")
    published = {int(s) for s in args.published_seeds.split(",")}
    if published != {17, HELD_OUT_SEED}:
        raise RunnerError("row 03 publishes exactly seeds 17 (calibration) and 42 (held out)")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
