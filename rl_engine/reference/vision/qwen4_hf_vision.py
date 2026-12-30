# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""HF-faithful Qwen4 MoE vision tower golden (pre-merger).

Pinned against Hugging Face ``transformers`` ``Qwen4MoeVisionModel`` as of the
Qwen4-35B-A3B release (modeling path used by ``transformers`` main /
``5.26.0.dev0`` referenced by the released ``config.json``).

Differences vs ``rl_engine.models.qwen4.vision_vit.Qwen4VisionViT``:
- Attention follows the HF packed path: QKV over the full packed sequence,
  then per-``cu_seqlens`` softmax attention (eager).
- Softmax attention is a local eager implementation (not ``NativeAttentionOp``),
  so ``test_hf_golden_*`` / official-HF gates cross-check the **attention path**.

Shared (intentionally not duplicated here): patch-embed, MLP, axial RoPE helpers
from ``vision_vit``, plus geometry from ``vision_geometry``. Defects in those
shared blocks would appear on both sides of the local golden and must be
caught by official ``transformers`` parity / dedicated unit tests — not by
this module alone. Merger golden (``qwen4_hf_merger``) stays fully local.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from rl_engine.models.qwen4.spec import Qwen4VisionSpec, VISION_PROFILE
from rl_engine.models.qwen4.vision_geometry import (
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_position_ids,
)
from rl_engine.models.qwen4.vision_vit import (
    Qwen4VisionMLP,
    Qwen4VisionPatchEmbed,
    Qwen4VisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
    expected_token_count,
)


def _eager_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    scaling: float,
) -> Tensor:
    """HF ``eager_attention_forward`` for non-causal MHA (``[B,H,S,D]``).

    Dtype sequence matches Transformers: QK^T / P@V stay in the model dtype;
    only softmax runs in fp32 and is cast back before the value matmul.
    """
    scores = torch.matmul(query, key.transpose(-1, -2)) * scaling
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=query.dtype)
    out = torch.matmul(probs, value)
    return out.transpose(1, 2).contiguous()


class Qwen4HfVisionAttention(nn.Module):
    def __init__(self, spec: Qwen4VisionSpec) -> None:
        super().__init__()
        self.num_heads = spec.num_heads
        self.head_dim = spec.head_dim
        self.scaling = self.head_dim**-0.5
        self.qkv = nn.Linear(spec.hidden_size, spec.hidden_size * 3, bias=True)
        self.proj = nn.Linear(spec.hidden_size, spec.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
    ) -> Tensor:
        seq_len = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_len, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        splits = [torch.split(tensor, lengths, dim=2) for tensor in (q, k, v)]
        outs = [
            _eager_attention(qs, ks, vs, scaling=self.scaling)
            for qs, ks, vs in zip(*splits, strict=True)
        ]
        attn_out = torch.cat(outs, dim=1).reshape(seq_len, -1)
        return self.proj(attn_out)


class Qwen4HfVisionBlock(nn.Module):
    def __init__(self, spec: Qwen4VisionSpec) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(spec.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(spec.hidden_size, eps=1e-6)
        self.attn = Qwen4HfVisionAttention(spec)
        # HF-eager gold stays on F.linear; production ViT defaults to det-GEMM.
        self.mlp = Qwen4VisionMLP(spec, linear_backend="pytorch")

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
    ) -> Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen4HfVisionViT(nn.Module):
    """HF-faithful pre-merger vision tower used as the QW4-57 golden."""

    UPSTREAM = (
        "huggingface/transformers Qwen4MoeVisionModel "
        "(config transformers_version=5.26.0.dev0; "
        f"weights {VISION_PROFILE['model_type']})"
    )

    def __init__(self, spec: Qwen4VisionSpec | None = None, *, depth: int | None = None) -> None:
        super().__init__()
        self.spec = spec if spec is not None else Qwen4VisionSpec.from_profile()
        if depth is not None:
            self.spec = Qwen4VisionSpec(
                depth=depth,
                hidden_size=self.spec.hidden_size,
                out_hidden_size=self.spec.out_hidden_size,
                intermediate_size=self.spec.intermediate_size,
                num_heads=self.spec.num_heads,
                in_channels=self.spec.in_channels,
                patch_size=self.spec.patch_size,
                temporal_patch_size=self.spec.temporal_patch_size,
                spatial_merge_size=self.spec.spatial_merge_size,
                num_position_embeddings=self.spec.num_position_embeddings,
                hidden_act=self.spec.hidden_act,
                rope_theta=self.spec.rope_theta,
                rope_type=self.spec.rope_type,
                interpolation_mode=self.spec.interpolation_mode,
                interpolation_align_corners=self.spec.interpolation_align_corners,
            )
        self.patch_embed = Qwen4VisionPatchEmbed(self.spec, linear_backend="pytorch")
        self.pos_embed = nn.Embedding(self.spec.num_position_embeddings, self.spec.hidden_size)
        self.rotary_emb = Qwen4VisionRotaryEmbedding(self.spec)
        self.blocks = nn.ModuleList([Qwen4HfVisionBlock(self.spec) for _ in range(self.spec.depth)])

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tensor:
        expected = expected_token_count(grid_thw)
        if pixel_values.ndim != 2 or int(pixel_values.shape[0]) != expected:
            raise ValueError(
                f"pixel_values has shape {tuple(pixel_values.shape)} but "
                f"grid_thw expects {expected} tokens"
            )
        interp_indices, interp_weights = vision_interpolation_indices_and_weights(
            grid_thw,
            self.spec.num_grid_per_side,
            mode=self.spec.interpolation_mode,
            align_corners=self.spec.interpolation_align_corners,
            spatial_merge_size=self.spec.spatial_merge_size,
        )
        hidden = self.patch_embed(pixel_values)
        emb = self.pos_embed(interp_indices)
        weights = interp_weights.to(device=emb.device, dtype=emb.dtype)
        pos = (emb * weights[:, :, None]).sum(1)
        if int(hidden.shape[0]) != int(pos.shape[0]):
            raise ValueError(
                f"refusing to add positional embeddings: hidden has "
                f"{int(hidden.shape[0])} tokens but positions have {int(pos.shape[0])}"
            )
        hidden = hidden + pos

        cu_seqlens = vision_cu_seqlens(grid_thw)
        position_ids = vision_position_ids(grid_thw, self.spec.spatial_merge_size)
        position_embeddings = self.rotary_emb(position_ids)
        for block in self.blocks:
            hidden = block(
                hidden,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
        return hidden
