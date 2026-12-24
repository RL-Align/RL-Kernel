# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict loading of the SANA-Video 2.5 weights under their release names (RFC #1177 row 08)."""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import load_file

from rl_engine.models.sana_video25.checkpoint_identity import BASE_WEIGHTS, verify_files

VIDEO, AUDIO, TEXT = 4096, 1408, 15360  # feature widths


def base_shapes() -> dict[str, tuple[int, ...]]:
    """Name and shape of every tensor in the base graph."""
    shapes: dict[str, tuple[int, ...]] = {}

    def add_linear(name: str, out: int, width: int) -> None:
        shapes[f"{name}.weight"], shapes[f"{name}.bias"] = (out, width), (out,)

    def add_audio_attention(name: str, query: int, context: int) -> None:
        shapes[f"{name}.q.weight"] = (AUDIO, query)
        shapes[f"{name}.k.weight"] = shapes[f"{name}.v.weight"] = (AUDIO, context)
        shapes[f"{name}.out.weight"] = (query, AUDIO)
        shapes[f"{name}.q_norm.weight"] = shapes[f"{name}.k_norm.weight"] = (64,)
        add_linear(f"{name}.head_gate", 22, query)

    shapes["video.x_embedder.proj.weight"] = (VIDEO, 128, 1, 1, 1)
    shapes["video.x_embedder.proj.bias"] = (VIDEO,)
    add_linear("video.t_embedder.mlp.0", VIDEO, 256)
    add_linear("video.t_embedder.mlp.2", VIDEO, VIDEO)
    add_linear("video.t_block.1", 6 * VIDEO, VIDEO)
    shapes["video.text_conditioning_projection.projection.weight"] = (VIDEO, TEXT)
    add_linear("video.y_embedder.y_proj.fc1", VIDEO, VIDEO)
    add_linear("video.y_embedder.y_proj.fc2", VIDEO, VIDEO)
    shapes["video.attention_y_norm.weight"] = (VIDEO,)
    for name in ("attn_proj", "mlp_proj", "final_proj"):
        shapes[f"video.attn_res.{name}.weight"] = (1, VIDEO)
    shapes["video.final_layer.scale_shift_table"] = (2, VIDEO)
    add_linear("video.final_layer.linear", 128, VIDEO)

    add_linear("audio.x_embedder", AUDIO, 64)
    for name in ("audio.t_embedder", "audio.video_t_embedder"):
        add_linear(f"{name}.0", AUDIO, 128)
        add_linear(f"{name}.2", AUDIO, AUDIO)
    add_linear("audio.t_block", 9 * AUDIO, AUDIO)
    shapes["audio.y_norm.weight"] = (TEXT,)
    shapes["audio.y_proj.weight"] = (AUDIO, TEXT)
    add_linear("audio.av_audio_affine", 4 * AUDIO, AUDIO)
    add_linear("audio.av_audio_gate", AUDIO, AUDIO)
    add_linear("audio.av_video_affine", 4 * VIDEO, AUDIO)
    add_linear("audio.av_video_gate", VIDEO, AUDIO)
    add_linear("audio.proj_out", 64, AUDIO)

    for i in range(40):
        video, audio = f"video.blocks.{i}", f"audio.blocks.{i}"
        shapes[f"{video}.scale_shift_table"] = (6, VIDEO)
        shapes[f"{video}.attn.qkv.weight"] = (3 * VIDEO, VIDEO)
        if i % 4 != 3:  # linear attention, every fourth block is softmax attention
            add_linear(f"{video}.attn.beta_proj", 32, VIDEO)
            shapes[f"{video}.attn.o_norm.weight"] = (128,)
        for name in ("attn.proj", "attn.output_gate", "cross_attn.q_linear", "cross_attn.proj"):
            add_linear(f"{video}.{name}", VIDEO, VIDEO)
        add_linear(f"{video}.cross_attn.kv_linear", 2 * VIDEO, VIDEO)
        for name in ("attn.q_norm", "attn.k_norm", "cross_attn.q_norm", "cross_attn.k_norm"):
            shapes[f"{video}.{name}.weight"] = (VIDEO,)
        add_linear(f"{video}.mlp.up_proj", 4 * VIDEO, VIDEO)
        add_linear(f"{video}.mlp.gate_proj", 4 * VIDEO, VIDEO)
        add_linear(f"{video}.mlp.down_proj", VIDEO, 4 * VIDEO)

        shapes[f"{audio}.scale_shift_table"] = (9, AUDIO)
        add_audio_attention(f"{audio}.attn", AUDIO, AUDIO)
        add_audio_attention(f"{audio}.cross_attn", AUDIO, AUDIO)
        add_audio_attention(f"{audio}.av_cross_attn.to_audio", AUDIO, VIDEO)
        add_audio_attention(f"{audio}.av_cross_attn.to_video", VIDEO, AUDIO)
        shapes[f"{audio}.av_cross_attn.audio_table"] = (5, AUDIO)
        shapes[f"{audio}.av_cross_attn.video_table"] = (5, VIDEO)
        shapes[f"{audio}.mlp.fc1.weight"] = (4 * AUDIO, AUDIO)
        shapes[f"{audio}.mlp.fc2.weight"] = (AUDIO, 4 * AUDIO)
    return shapes


def load_weights(
    path: Path, shapes: Mapping[str, tuple[int, ...]], dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """Load a safetensors file, or the shards of an index, with exactly ``shapes`` in ``dtype``.

    The CPU tensors are memory-mapped, so the files must not change while they are in use.
    """
    if path.suffix == ".json":
        shards = set(json.loads(path.read_bytes())["weight_map"].values())
    else:
        shards = {path.name}
    tensors = [pair for shard in shards for pair in load_file(path.parent / shard).items()]
    found = Counter((name, tensor.dtype, tuple(tensor.shape)) for name, tensor in tensors)
    expected = Counter((name, dtype, shape) for name, shape in shapes.items())
    if found != expected:
        missing, unexpected = list(expected - found), list(found - expected)
        raise ValueError(f"{path.name}: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return dict(tensors)


def load_base_weights(root: Path) -> dict[str, torch.Tensor]:
    """Load the base weights of a local snapshot after checking their pinned size and SHA-256."""
    verify_files(root, [BASE_WEIGHTS])
    return load_weights(root / BASE_WEIGHTS, base_shapes())
