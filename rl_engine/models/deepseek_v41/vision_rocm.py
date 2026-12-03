# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Frozen DSv4.1 vision tower (ViT + aligner) on Triton, forward only (ROCm path).

``Dsv41VisionTower`` turns images (BF16 patches ``[n_h * n_w, 3, 14, 14]``) into the LLM input
embeddings ``[ceil(n_h/3) * ceil(n_w/3), 5120]`` with the ops of
``rl_engine.backends.rocm.vision.dsv41_vision_ops`` (profile ``dsv41-triton-vision-v1``).
Several images go through the ViT in one varlen pass (attention never crosses an image); the
result for an image is byte-identical whichever other images share the call. All weights are BF16
checkpoint tensors (no scales), RMSNorm weights are upcast to FP32 exactly. No gradients.
The golden is ``rl_engine.reference.vision.dsv41_vision``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.rocm.vision import dsv41_vision_ops as ops

from .image_processor_rocm import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, ImageInput


@dataclass(frozen=True)
class VisionDims:
    """Released ``vision_config`` plus the LLM width."""

    dim: int = 1024
    n_heads: int = 16
    inter_dim: int = 2816
    n_layers: int = 32
    patch_size: int = 14
    rope_theta: float = 10000.0
    downsample_ratio: int = 3
    llm_dim: int = 5120
    eps: float = 1e-6


@dataclass
class _Block:
    norm1: Tensor
    wqkv: Tensor
    bqkv: Tensor
    wo: Tensor
    bo: Tensor
    norm2: Tensor
    w1: Tensor
    w2: Tensor


def _block_keys(i: int) -> list[str]:
    b = f"vision.blocks.{i}"
    return [
        b + s
        for s in (
            ".norm1.weight",
            ".attn.wqkv.weight",
            ".attn.wqkv.bias",
            ".attn.wo.weight",
            ".attn.wo.bias",
            ".norm2.weight",
            ".mlp.w1.weight",
            ".mlp.w2.weight",
        )
    ]


def tensor_names(n_layers: int) -> list[str]:
    """Checkpoint names the tower reads for ``n_layers`` ViT layers."""
    names = ["vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias"]
    for i in range(n_layers):
        names += _block_keys(i)
    names += ["vision.norm.weight"]
    names += ["aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias"]
    names += ["image_start", "image_end", "image_newline"]
    return names


class Dsv41VisionTower:
    """Frozen ViT + aligner + delimiter embeddings. Build with :meth:`from_checkpoint` or
    :meth:`from_tensors`."""

    profile = ops.PROFILE

    def __init__(self, tensors: Mapping[str, Tensor], dims: VisionDims, n_layers: int) -> None:
        d = dims
        if d.dim % d.n_heads:
            raise ValueError("vision dim must be divisible by the head count")
        self.dims = d
        self.n_layers = n_layers
        r2 = d.downsample_ratio**2
        shapes = {
            "vision.patch_embed.proj.weight": (d.dim, 3 * d.patch_size**2),
            "vision.patch_embed.proj.bias": (d.dim,),
            "vision.norm.weight": (d.dim,),
            "aligner.w1.weight": (d.llm_dim, d.dim * r2),
            "aligner.w1.bias": (d.llm_dim,),
            "aligner.w2.weight": (d.llm_dim, d.llm_dim),
            "aligner.w2.bias": (d.llm_dim,),
            "image_start": (d.llm_dim,),
            "image_end": (d.llm_dim,),
            "image_newline": (d.llm_dim,),
        }
        for i in range(n_layers):
            b = f"vision.blocks.{i}"
            shapes.update(
                {
                    b + ".norm1.weight": (d.dim,),
                    b + ".attn.wqkv.weight": (3 * d.dim, d.dim),
                    b + ".attn.wqkv.bias": (3 * d.dim,),
                    b + ".attn.wo.weight": (d.dim, d.dim),
                    b + ".attn.wo.bias": (d.dim,),
                    b + ".norm2.weight": (d.dim,),
                    b + ".mlp.w1.weight": (2 * d.inter_dim, d.dim),
                    b + ".mlp.w2.weight": (d.dim, d.inter_dim),
                }
            )
        for name, shape in shapes.items():
            if name not in tensors:
                raise ValueError(f"missing vision tensor {name!r}")
            t = tensors[name]
            if tuple(t.shape) != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")
            if t.dtype != torch.bfloat16:
                raise TypeError(f"{name}: expected BF16, got {t.dtype}")
            if t.device.type != "cuda":
                raise ValueError(f"{name}: vision weights must live on a GPU")

        def g(name):
            return tensors[name].detach().contiguous()

        def norm(name):  # official FP32 RMSNorm parameter; the BF16 value upcasts exactly
            return g(name).float()

        self.patch_w, self.patch_b = g("vision.patch_embed.proj.weight"), g(
            "vision.patch_embed.proj.bias"
        )
        self.blocks = []
        for i in range(n_layers):
            b = f"vision.blocks.{i}"
            self.blocks.append(
                _Block(
                    norm(b + ".norm1.weight"),
                    g(b + ".attn.wqkv.weight"),
                    g(b + ".attn.wqkv.bias"),
                    g(b + ".attn.wo.weight"),
                    g(b + ".attn.wo.bias"),
                    norm(b + ".norm2.weight"),
                    g(b + ".mlp.w1.weight"),
                    g(b + ".mlp.w2.weight"),
                )
            )
        self.norm_w = norm("vision.norm.weight")
        self.al_w1, self.al_b1 = g("aligner.w1.weight"), g("aligner.w1.bias")
        self.al_w2, self.al_b2 = g("aligner.w2.weight"), g("aligner.w2.bias")
        self.image_start = g("image_start")
        self.image_end = g("image_end")
        self.image_newline = g("image_newline")
        self.device = self.patch_w.device

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Tensor],
        dims: VisionDims | None = None,
        n_layers: int | None = None,
    ) -> "Dsv41VisionTower":
        """``tensors`` keyed by checkpoint name; ``n_layers`` ViT layers (default all)."""
        dims = dims or VisionDims()
        return cls(tensors, dims, dims.n_layers if n_layers is None else n_layers)

    @classmethod
    def from_checkpoint(
        cls, checkpoint, device, n_layers: int | None = None, dims: VisionDims | None = None
    ) -> "Dsv41VisionTower":
        """Load through ``checkpoint.tensor(name, device=device)``; ``n_layers`` < 32 keeps only
        the first ViT layers (toys and tests)."""
        dims = dims or VisionDims()
        n = dims.n_layers if n_layers is None else n_layers
        if not 0 <= n <= dims.n_layers:
            raise ValueError(f"n_layers must be in [0, {dims.n_layers}], got {n}")
        tensors = {name: checkpoint.tensor(name, device=device) for name in tensor_names(n)}
        return cls(tensors, dims, n)

    # ------------------------------------------------------------------ forward
    def _check_images(self, images: Sequence[tuple[Tensor, int, int]]) -> None:
        p = self.dims.patch_size
        for i, (patches, n_h, n_w) in enumerate(images):
            if n_h < 1 or n_w < 1:
                raise ValueError(f"image {i}: grid {n_h}x{n_w} must be positive")
            if patches.dtype != torch.bfloat16:
                raise TypeError(f"image {i}: patches must be BF16, got {patches.dtype}")
            if tuple(patches.shape) != (n_h * n_w, 3, p, p):
                raise ValueError(
                    f"image {i}: patches {tuple(patches.shape)} do not match "
                    f"[{n_h * n_w}, 3, {p}, {p}] for a {n_h}x{n_w} grid"
                )
            if patches.device != self.device:
                raise ValueError(f"image {i}: patches must be on {self.device}")

    @torch.inference_mode()
    def vit(self, images: Sequence[tuple[Tensor, int, int]]) -> list[Tensor]:
        """``[(patches, n_h, n_w)]`` -> per-image ViT features BF16 ``[n_h * n_w, dim]``."""
        self._check_images(images)
        if not images:
            return []
        d = self.dims
        lens = [n_h * n_w for _, n_h, n_w in images]
        x = ops.linear(torch.cat([p.flatten(1) for p, _, _ in images]), self.patch_w, self.patch_b)
        head_dim = d.dim // d.n_heads
        cs = [
            ops.vision_cos_sin(n_h, n_w, head_dim // 2, d.rope_theta, self.device)
            for _, n_h, n_w in images
        ]
        cos = torch.cat([c for c, _ in cs])
        sin = torch.cat([s for _, s in cs])
        cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
        cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
        cu = cu.to(self.device)
        max_len = max(lens)
        for blk in self.blocks:
            qkv = ops.linear(ops.rmsnorm(x, blk.norm1, d.eps), blk.wqkv, blk.bqkv)
            q, k, v = ops.rope_split_qkv(qkv, cos, sin, d.n_heads)
            o = ops.varlen_attention(q, k, v, cu, max_len)
            x = ops.linear(o, blk.wo, blk.bo, residual=x)
            h = ops.silu_mul(ops.linear(ops.rmsnorm(x, blk.norm2, d.eps), blk.w1))
            x = ops.linear(h, blk.w2, residual=x)
        x = ops.rmsnorm(x, self.norm_w, d.eps)
        return list(x.split(lens))

    def _downsample(self, x: Tensor, n_h: int, n_w: int) -> Tensor:
        """Official aligner gather: view as a grid, zero-pad right/bottom to a multiple of the
        ratio, ``F.unfold`` 3x3 stride 3, rows in reading order."""
        r = self.dims.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        return F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1).contiguous()

    @torch.inference_mode()
    def encode_images(self, images: Sequence[tuple[Tensor, int, int]]) -> list[Tensor]:
        """``[(patches [n_h * n_w, 3, 14, 14] BF16, n_vit_h, n_vit_w)]`` -> per image the aligner
        output BF16 ``[ceil(n_h/3) * ceil(n_w/3), llm_dim]``; one varlen ViT pass for all."""
        feats = self.vit(images)
        if not feats:
            return []
        rows = [
            self._downsample(f, n_h, n_w) for f, (_, n_h, n_w) in zip(feats, images, strict=True)
        ]
        counts = [r.shape[0] for r in rows]
        y = ops.linear(torch.cat(rows), self.al_w1, self.al_b1)
        y = ops.linear(ops.gelu(y), self.al_w2, self.al_b2)
        return list(y.split(counts))

    # ------------------------------------------------------------------ merge
    @torch.inference_mode()
    def merge_image_embeddings(self, h: Tensor, images: Sequence[ImageInput]) -> Tensor:
        """Write the image spans of ``h`` ``[b, s, llm_dim]`` BF16 **in place** and return ``h``.

        For each ``ImageInput`` the IMAGE slots of ``types`` (reading order) take the aligner
        rows and IMAGE_START / IMAGE_END / IMAGE_NEW_LINE the delimiter embeddings. Fails closed
        (``ValueError``, ``h`` untouched) on a bad sample index, a span outside ``h``,
        overlapping spans, an invalid type, or a number of IMAGE slots that differs from the
        aligner rows of the image."""
        d = self.dims
        if h.ndim != 3 or h.shape[2] != d.llm_dim or h.dtype != torch.bfloat16:
            raise ValueError(f"h must be BF16 [b, s, {d.llm_dim}], got {h.dtype} {tuple(h.shape)}")
        if h.device != self.device:
            raise ValueError(f"h must be on {self.device}")
        b, s, _ = h.shape
        r = d.downsample_ratio
        used: dict[int, list[tuple[int, int]]] = {}
        plans = []
        for i, img in enumerate(images):
            types = img.types
            n = int(types.numel())
            if not 0 <= img.sample_index < b:
                raise ValueError(f"image {i}: sample_index {img.sample_index} outside [0, {b})")
            if img.start < 0 or img.start + n > s:
                raise ValueError(f"image {i}: span [{img.start}, {img.start + n}) outside [0, {s})")
            if types.ndim != 1 or bool(((types < IMAGE_START) | (types > IMAGE_END)).any()):
                raise ValueError(f"image {i}: types must be a 1-D tensor of values 0..3")
            for lo, hi in used.setdefault(img.sample_index, []):
                if img.start < hi and lo < img.start + n:
                    raise ValueError(f"image {i}: span overlaps another image of its sample")
            used[img.sample_index].append((img.start, img.start + n))
            n_slots = int((types == IMAGE).sum())
            n_rows = -(-img.n_vit_h // r) * -(-img.n_vit_w // r)
            if n_slots != n_rows:
                raise ValueError(
                    f"image {i}: {n_slots} IMAGE slots but the aligner produces {n_rows} rows"
                )
            plans.append(types.to(h.device))
        if not images:
            return h
        embeds = self.encode_images([(im.patches, im.n_vit_h, im.n_vit_w) for im in images])
        delim = {
            IMAGE_START: self.image_start,
            IMAGE_END: self.image_end,
            IMAGE_NEW_LINE: self.image_newline,
        }
        for img, types, rows in zip(images, plans, embeds, strict=True):
            for kind, vec in delim.items():
                pos = img.start + torch.nonzero(types == kind).squeeze(1)
                h[img.sample_index, pos] = vec
            pos = img.start + torch.nonzero(types == IMAGE).squeeze(1)
            h[img.sample_index, pos] = rows
        return h
