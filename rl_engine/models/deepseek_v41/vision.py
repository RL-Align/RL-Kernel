# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Frozen DSv4.1-1214 deterministic CUDA ViT + 3x aligner vision tower (#1125 Task 24).

Promoted from ROCm M5 (``#912`` ``vision_rocm.py``) onto CUDA SM90 using
:mod:`rl_engine.models.deepseek_v41.vision_ops` (profile ``dsv41-cuda-vision-v1``) and Task 02's
index-driven 34-shard loader (:func:`rl_engine.models.deepseek_v41.loader.load_vision_tensors`).

Several images pass through the 32-layer ViT in one packed varlen pass without cross-image
attention; every image's output is 100% bit-identical whether run alone, packed with other
images, or in reversed pack order (``#230`` ``A0 / C0 / C1 / C2 == 0`` differing cells).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.models.deepseek_v41 import vision_ops as ops
from rl_engine.models.deepseek_v41.image_processor import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    ImageInput,
)
from rl_engine.models.deepseek_v41.loader import load_vision_tensors, vision_checkpoint_spec

__all__ = ["Dsv41VisionTower", "VisionDims", "tensor_names"]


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


def tensor_names(n_layers: int = 32) -> list[str]:
    """Checkpoint tensor names the vision tower loads for ``n_layers`` ViT blocks."""
    return list(vision_checkpoint_spec(n_layers=n_layers))


class Dsv41VisionTower:
    """Frozen 32-layer ViT + 3x aligner + image delimiters on deterministic CUDA/Triton ops."""

    profile = ops.PROFILE

    def __init__(
        self,
        tensors: Mapping[str, Tensor],
        dims: VisionDims,
        n_layers: int,
        *,
        gemm_backend: str = "auto",
    ) -> None:
        d = dims
        if d.dim % d.n_heads:
            raise ValueError("vision dim must be divisible by the head count")
        self.dims = d
        self.n_layers = n_layers
        spec = vision_checkpoint_spec(
            n_layers=n_layers,
            dim=d.dim,
            inter_dim=d.inter_dim,
            patch_size=d.patch_size,
            downsample_ratio=d.downsample_ratio,
            llm_dim=d.llm_dim,
        )
        for name, (shape, dtype) in spec.items():
            if name not in tensors:
                raise ValueError(f"missing vision tensor {name!r}")
            t = tensors[name]
            if tuple(t.shape) != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")
            if t.dtype != dtype:
                raise TypeError(f"{name}: expected BF16, got {t.dtype}")
            if t.device.type != "cuda":
                raise ValueError(f"{name}: vision weights must live on a CUDA GPU")

        def g(name: str) -> Tensor:
            return tensors[name].detach().contiguous()

        def norm(name: str) -> Tensor:
            return g(name).float()

        self.device = g("vision.patch_embed.proj.weight").device
        self.gemm_backend = ops.resolve_gemm_backend(gemm_backend, self.device)

        patch_w = g("vision.patch_embed.proj.weight")
        # Pad K=588 -> 640 with exact zeros once at init so SM90 DeepGEMM (K % 64 == 0) accelerates
        # patch_embed without changing any finite arithmetic!
        k_in = patch_w.shape[1]
        k_pad = -(-k_in // 64) * 64
        if k_pad != k_in:
            pw_pad = torch.zeros(
                (patch_w.shape[0], k_pad), dtype=torch.bfloat16, device=self.device
            )
            pw_pad[:, :k_in] = patch_w
            self.patch_w = pw_pad
            self._patch_k_pad = k_pad
        else:
            self.patch_w = patch_w
            self._patch_k_pad = k_in
        self.patch_b = g("vision.patch_embed.proj.bias")

        self.blocks: list[_Block] = []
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

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Tensor],
        dims: VisionDims | None = None,
        n_layers: int | None = None,
        *,
        gemm_backend: str = "auto",
    ) -> "Dsv41VisionTower":
        dims = dims or VisionDims()
        return cls(
            tensors,
            dims,
            dims.n_layers if n_layers is None else n_layers,
            gemm_backend=gemm_backend,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint,
        device: str | torch.device = "cuda",
        n_layers: int | None = None,
        dims: VisionDims | None = None,
        *,
        gemm_backend: str = "auto",
        verify_revision: str | None = None,
    ) -> "Dsv41VisionTower":
        """Load strictly via ``model.safetensors.index.json`` with per-shard unmapping (Task 02)."""
        dims = dims or VisionDims()
        n = dims.n_layers if n_layers is None else n_layers
        tensors = load_vision_tensors(
            checkpoint,
            n_layers=n,
            dim=dims.dim,
            inter_dim=dims.inter_dim,
            patch_size=dims.patch_size,
            downsample_ratio=dims.downsample_ratio,
            llm_dim=dims.llm_dim,
            device=device,
            unmap_per_shard=True,
            verify_revision=verify_revision,
        )
        return cls(tensors, dims, n, gemm_backend=gemm_backend)

    # ------------------------------------------------------------------ Forward
    def _check_images(self, images: Sequence[tuple[Tensor, int, int]]) -> None:
        p = self.dims.patch_size
        for i, (patches, n_h, n_w) in enumerate(images):
            if n_h < 1 or n_w < 1:
                raise ValueError(f"image {i}: grid {n_h}x{n_w} must be positive")
            if patches.dtype != torch.bfloat16:
                raise TypeError(f"image {i}: patches must be BF16, got {patches.dtype}")
            if tuple(patches.shape) != (n_h * n_w, 3, p, p):
                raise ValueError(
                    f"image {i}: patches {tuple(patches.shape)} != "
                    f"[{n_h * n_w}, 3, {p}, {p}] for {n_h}x{n_w} grid"
                )
            if patches.device != self.device:
                raise ValueError(f"image {i}: patches must be on {self.device}")

    def _run_vit(
        self, images: Sequence[tuple[Tensor, int, int]], *, record_stages: bool = False
    ) -> tuple[list[Tensor], list[dict[str, Tensor]] | None]:
        self._check_images(images)
        if not images:
            return [], ([] if record_stages else None)
        d = self.dims
        be = self.gemm_backend
        lens = [n_h * n_w for _, n_h, n_w in images]
        flat = torch.cat([p.flatten(1) for p, _, _ in images])
        if flat.shape[1] != self._patch_k_pad:
            flat = ops.pad_cols_bf16(flat, self._patch_k_pad)
        x = ops.linear(flat, self.patch_w, self.patch_b, backend=be)

        stages: list[dict[str, Tensor]] | None = [{} for _ in images] if record_stages else None
        if stages is not None:
            for sdict, part in zip(stages, x.split(lens), strict=True):
                sdict["patch_embed"] = part.clone()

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

        for idx, blk in enumerate(self.blocks):
            qkv = ops.linear(ops.rmsnorm(x, blk.norm1, d.eps), blk.wqkv, blk.bqkv, backend=be)
            q, k, v = ops.rope_split_qkv(qkv, cos, sin, d.n_heads)
            o = ops.varlen_attention(q, k, v, cu, max_len)
            x = ops.linear(o, blk.wo, blk.bo, residual=x, backend=be)
            h = ops.silu_mul(ops.linear(ops.rmsnorm(x, blk.norm2, d.eps), blk.w1, backend=be))
            x = ops.linear(h, blk.w2, residual=x, backend=be)
            if stages is not None:
                for sdict, part in zip(stages, x.split(lens), strict=True):
                    sdict[f"block_{idx:02d}"] = part.clone()

        x = ops.rmsnorm(x, self.norm_w, d.eps)
        feats = list(x.split(lens))
        if stages is not None:
            for sdict, part in zip(stages, feats, strict=True):
                sdict["vision_norm"] = part.clone()
        return feats, stages

    @torch.inference_mode()
    def vit(self, images: Sequence[tuple[Tensor, int, int]]) -> list[Tensor]:
        """``[(patches, n_h, n_w)]`` -> per-image ViT features BF16 ``[n_h * n_w, dim]``."""
        feats, _ = self._run_vit(images, record_stages=False)
        return feats

    @torch.inference_mode()
    def encode_images(self, images: Sequence[tuple[Tensor, int, int]]) -> list[Tensor]:
        """``[(patches, n_h, n_w)]`` -> per-image aligner output BF16 ``[n_llm, llm_dim]``."""
        out, _ = self.encode_images_traced(images, record_stages=False)
        return out

    @torch.inference_mode()
    def encode_images_traced(
        self, images: Sequence[tuple[Tensor, int, int]], *, record_stages: bool = True
    ) -> tuple[list[Tensor], list[dict[str, Tensor]] | None]:
        """Encode images and optionally return per-stage tensors for ``#230`` trace checks."""
        feats, stages = self._run_vit(images, record_stages=record_stages)
        if not feats:
            return [], stages
        be = self.gemm_backend
        r = self.dims.downsample_ratio
        rows = [
            ops.aligner_downsample(f, n_h, n_w, ratio=r)
            for f, (_, n_h, n_w) in zip(feats, images, strict=True)
        ]
        counts = [row.shape[0] for row in rows]
        y = ops.linear(torch.cat(rows), self.al_w1, self.al_b1, backend=be)
        y = ops.linear(ops.gelu(y), self.al_w2, self.al_b2, backend=be)
        outs = list(y.split(counts))
        if stages is not None:
            for sdict, part in zip(stages, outs, strict=True):
                sdict["aligner"] = part.clone()
        return outs, stages

    # ------------------------------------------------------------------ Merge
    @torch.inference_mode()
    def merge_image_embeddings(self, h: Tensor, images: Sequence[ImageInput]) -> Tensor:
        """Write image spans into ``h`` (BF16 ``[T, llm_dim]`` or ``[B, S, llm_dim]``) in place.

        Fails closed (``ValueError``, ``h`` untouched) on out-of-range offsets, overlapping
        spans, invalid token types, or slot count mismatch.
        """
        d = self.dims
        is_2d = h.ndim == 2
        if is_2d:
            if h.shape[1] != d.llm_dim or h.dtype != torch.bfloat16:
                raise ValueError(f"h must be BF16 [T, {d.llm_dim}], got {h.dtype} {tuple(h.shape)}")
            h3 = h.unsqueeze(0)
        elif h.ndim == 3:
            if h.shape[2] != d.llm_dim or h.dtype != torch.bfloat16:
                raise ValueError(
                    f"h must be BF16 [B, S, {d.llm_dim}], got {h.dtype} {tuple(h.shape)}"
                )
            h3 = h
        else:
            raise ValueError(f"h must be 2D or 3D BF16, got {tuple(h.shape)}")
        if h.device != self.device:
            raise ValueError(f"h must be on {self.device}")

        b, s, _ = h3.shape
        r = d.downsample_ratio
        used: dict[int, list[tuple[int, int]]] = {}
        plans: list[Tensor] = []
        for i, img in enumerate(images):
            s_idx = 0 if is_2d else img.sample_index
            types = img.types
            n = int(types.numel())
            if not 0 <= s_idx < b:
                raise ValueError(f"image {i}: sample_index {s_idx} outside [0, {b})")
            if img.start < 0 or img.start + n > s:
                raise ValueError(f"image {i}: span [{img.start}, {img.start + n}) outside [0, {s})")
            if types.ndim != 1 or bool(((types < IMAGE_START) | (types > IMAGE_END)).any()):
                raise ValueError(f"image {i}: types must be 1D values in 0..3")
            for lo, hi in used.setdefault(s_idx, []):
                if img.start < hi and lo < img.start + n:
                    raise ValueError(f"image {i}: span overlaps another image")
            used[s_idx].append((img.start, img.start + n))
            n_slots = int((types == IMAGE).sum())
            n_rows = -(-img.n_vit_h // r) * -(-img.n_vit_w // r)
            if n_slots != n_rows:
                raise ValueError(
                    f"image {i}: {n_slots} IMAGE slots but aligner produces {n_rows} rows"
                )
            plans.append(types.to(self.device))
        if not images:
            return h
        embeds = self.encode_images(
            [(im.patches.to(self.device), im.n_vit_h, im.n_vit_w) for im in images]
        )
        delim = {
            IMAGE_START: self.image_start,
            IMAGE_END: self.image_end,
            IMAGE_NEW_LINE: self.image_newline,
        }
        for img, types, rows in zip(images, plans, embeds, strict=True):
            s_idx = 0 if is_2d else img.sample_index
            for kind, vec in delim.items():
                pos = img.start + torch.nonzero(types == kind, as_tuple=False).squeeze(1)
                if pos.numel():
                    h3[s_idx, pos] = vec
            pos = img.start + torch.nonzero(types == IMAGE, as_tuple=False).squeeze(1)
            if pos.numel():
                h3[s_idx, pos] = rows
        return h
