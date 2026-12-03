# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden of the DeepSeek-V4.1-Flash-1017 vision tower: ViT, aligner and span merge.

Adapted from DeepSeek's DeepSeek-V4.1-Flash-1017 inference code (inference/vision.py,
inference/image_processor.py) at revision 08c8657f02291e11b6f6b63e0e16014f8e748518,
Copyright (c) DeepSeek, MIT License.

Source: ``https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-1017`` (``inference/vision.py``
plus ``Transformer.encode_image`` / ``merge_image_embeddings`` in ``inference/model.py``), kept op
for op as plain PyTorch. The CUDA release on ``main`` has no vision tower, so this is the only
reference. Only changes: the module takes an explicit :class:`VisionArgs`, and the ViT, the
aligner and the three delimiter embeddings sit in one module so that its ``state_dict`` keys are
exactly the checkpoint names (``vision.*``, ``aligner.*``, ``image_start``, ...).

Dtypes as in the official model: Linear weights and activations BF16, RMSNorm weight an FP32
parameter (the BF16 checkpoint weight upcasts exactly).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

# Token types of an image span (same values as the official image_processor).
TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class VisionArgs:
    """The fields of the official ``ModelArgs`` that the vision tower reads (released config)."""

    dim: int = 5120
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_n_layers: int = 32
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3


@lru_cache(8)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class PatchEmbed(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(3 * args.vision_patch_size**2, args.vision_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


class Attention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.n_heads = args.vision_n_heads
        self.head_dim = args.vision_dim // args.vision_n_heads
        self.wqkv = nn.Linear(args.vision_dim, 3 * args.vision_dim)
        self.wo = nn.Linear(args.vision_dim, args.vision_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        q, k, v = (t.view(n, self.n_heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return self.wo(o.transpose(0, 1).reshape(n, -1))


class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.norm1 = RMSNorm(args.vision_dim)
        self.attn = Attention(args)
        self.norm2 = RMSNorm(args.vision_dim)
        self.mlp = MLP(args)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """DeepSeek ViT: full bidirectional attention over one image with 2D RoPE."""

    def __init__(self, args):
        super().__init__()
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args)
        self.blocks = nn.ModuleList([Block(args) for _ in range(args.vision_n_layers)])
        self.norm = RMSNorm(args.vision_dim)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        cos, sin = cos.to(x.device), sin.to(x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim)
        self.w2 = nn.Linear(args.dim, args.dim)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))


class VisionGolden(nn.Module):
    """``vision`` + ``aligner`` + delimiter embeddings of the official ``Transformer``."""

    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.vision = ViT(args)
        self.aligner = Aligner(args)
        self.image_start = nn.Parameter(torch.zeros(args.dim))
        self.image_end = nn.Parameter(torch.zeros(args.dim))
        self.image_newline = nn.Parameter(torch.zeros(args.dim))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.to(torch.bfloat16)
        for p in (self.image_start, self.image_end, self.image_newline):
            p.data = p.data.to(torch.bfloat16)
        self.requires_grad_(False)

    @torch.inference_mode()
    def encode_image(self, patches: torch.Tensor, n_vit_h: int, n_vit_w: int) -> torch.Tensor:
        return self.aligner(self.vision(patches, n_vit_h, n_vit_w), n_vit_h, n_vit_w)

    def merge_image_embeddings(self, images, h: torch.Tensor):
        """In place. ``images`` is a flat list of objects with ``sample_index, start, patches,
        n_vit_h, n_vit_w, types`` (the official one is a list per sample)."""
        for img in images:
            types = img.types.to(h.device)
            span = h[img.sample_index, img.start : img.start + types.numel()]
            span[types == IMAGE_START] = self.image_start.to(h.dtype)
            span[types == IMAGE_END] = self.image_end.to(h.dtype)
            span[types == IMAGE_NEW_LINE] = self.image_newline.to(h.dtype)
            embeds = self.encode_image(img.patches.to(h.device), img.n_vit_h, img.n_vit_w)
            span[types == IMAGE] = embeds.to(h.dtype)


def random_state(
    args: VisionArgs, device: str | torch.device = "cpu", seed: int = 0
) -> dict[str, torch.Tensor]:
    """Random BF16 tensors under the checkpoint names (``vision.*``, ``aligner.*``,
    ``image_start``, ...), scaled ~1/sqrt(fan_in) so activations stay O(1)."""
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}

    def put(name, *shape, scale=1.0, shift=0.0):
        t = torch.randn(*shape, generator=g) * scale + shift
        out[name] = t.to(torch.bfloat16).to(device)

    def linear(name, n_out, n_in, bias):
        put(name + ".weight", n_out, n_in, scale=n_in**-0.5)
        if bias:
            put(name + ".bias", n_out, scale=0.1)

    d, p = args.vision_dim, args.vision_patch_size
    linear("vision.patch_embed.proj", d, 3 * p * p, True)
    for i in range(args.vision_n_layers):
        b = f"vision.blocks.{i}"
        put(b + ".norm1.weight", d, scale=0.1, shift=1.0)
        linear(b + ".attn.wqkv", 3 * d, d, True)
        linear(b + ".attn.wo", d, d, True)
        put(b + ".norm2.weight", d, scale=0.1, shift=1.0)
        linear(b + ".mlp.w1", 2 * args.vision_inter_dim, d, False)
        linear(b + ".mlp.w2", d, args.vision_inter_dim, False)
    put("vision.norm.weight", d, scale=0.1, shift=1.0)
    r2 = args.vision_downsample_ratio**2
    linear("aligner.w1", args.dim, d * r2, True)
    linear("aligner.w2", args.dim, args.dim, True)
    for name in ("image_start", "image_end", "image_newline"):
        put(name, args.dim)
    return out


def build_golden(
    args: VisionArgs, state: dict[str, torch.Tensor], device: str | torch.device = "cpu"
) -> VisionGolden:
    """:class:`VisionGolden` holding ``state`` (checkpoint-named BF16 tensors)."""
    model = VisionGolden(args)
    model.load_state_dict(
        {k: v.float() if k.endswith("norm.weight") or ".norm" in k else v for k, v in state.items()}
    )
    return model.to(device)
