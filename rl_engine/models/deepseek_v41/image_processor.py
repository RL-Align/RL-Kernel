# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1-1214 image preprocessing wired to ``_Prompt`` / ``tokenize_prompt`` (#1125 24).

Adapted from DeepSeek's DeepSeek-V4.1-Flash-1214 ``inference/image_processor.py`` at HF revision
``8108c1f477ea07125394e8be834696f6f9b13cfe`` (Copyright (c) DeepSeek, MIT License) and
promoted from ROCm M5 (``#912`` ``image_processor_rocm.py``) onto CUDA.

An image becomes a ``n_vit_h x n_vit_w`` patch grid for the 32-layer ViT and a
``n_llm_h x n_llm_w`` token grid after the 3x3 aligner downsample, laid out as:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every position carries ``image_token_id`` (``129264`` in the release) in ``input_ids``;
``token_types`` distinguishes delimiter slots from aligner ``IMAGE`` slots.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from rl_engine.models.deepseek_v41.prompt_encoding import (
    _Prompt,
    prepare_vl_prompt_tokens,
)

__all__ = [
    "IMAGE",
    "IMAGE_END",
    "IMAGE_NEW_LINE",
    "IMAGE_START",
    "TEXT",
    "ImageArgs",
    "ImageInput",
    "build_vl_inputs",
    "image_token_types",
    "llm_grid",
    "load_image",
    "num_image_tokens",
    "plan_image_grid",
    "prepare_vl_inputs",
    "safe_resize",
    "solve_resize_ratio",
]

TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class ImageArgs:
    """Preprocessing fields matching DeepSeek-V4.1-Flash-1214 ``vision_config``."""

    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_min_pixels: int = 295936
    vision_max_n_token: int = 1024
    vision_max_wh_ratio: float | None = None
    image_token_id: int = 129264
    vision_enabled: bool = True


@dataclass
class ImageInput:
    """Preprocessed image patches and span metadata for :class:`Dsv41VisionTower`."""

    sample_index: int
    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(
    best_height: int, best_width: int, patch_size: int, downsample_ratio: int
) -> tuple[int, int]:
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(
    height: int | float,
    width: int | float,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
    """Largest aspect-preserving pixel size whose token grid fits in ``max_n_token``."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def safe_resize(
    height: int | float,
    width: int | float,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    """Shrink pixel size until the image costs at most ``max_n_token`` LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(
            height, width, patch_size, downsample_ratio, max_n_token
        )
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
            raise AssertionError("safe_resize exceeded max_n_token")
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, args: ImageArgs) -> tuple[int, int, int, int]:
    """Pure resize plan ``(n_llm_h, n_llm_w, best_height, best_width)``."""
    p = args.vision_patch_size
    w_eff: int | float = width
    h_eff: int | float = height
    if args.vision_max_wh_ratio is not None and w_eff > h_eff * args.vision_max_wh_ratio:
        w_eff = h_eff * args.vision_max_wh_ratio
    if 0 < w_eff * h_eff < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (w_eff * h_eff)) ** 0.5
        w_eff = int(w_eff * ratio)
        h_eff = int(h_eff * ratio)
    best_width = math.ceil(w_eff / p) * p
    best_height = math.ceil(h_eff / p) * p
    return safe_resize(
        h_eff,
        w_eff,
        best_height,
        best_width,
        p,
        args.vision_downsample_ratio,
        args.vision_max_n_token,
    )


def _open_image(source: Any):
    from PIL import Image

    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(source))) as img:
            return img.convert("RGB")
    if isinstance(source, dict):
        data = source.get("data")
        if isinstance(data, bytes):
            return _open_image(data)
        if isinstance(data, str):
            return _open_image(base64.b64decode(data))
        src = source.get("source")
        if isinstance(src, dict) and src.get("data") is not None:
            return _open_image(base64.b64decode(src["data"]))
        url = source.get("url")
        if isinstance(url, str) and url:
            if url.startswith("data:"):
                header, _, payload = url.partition(",")
                if ";base64" not in header:
                    raise ValueError(f"Unsupported data URL encoding: {header}")
                return _open_image(base64.b64decode(payload))
            with Image.open(url) as img:
                return img.convert("RGB")
        raise ValueError(f"Cannot load image from dict keys {list(source.keys())}")
    if isinstance(source, str) or hasattr(source, "__fspath__"):
        with Image.open(source) as img:
            return img.convert("RGB")
    raise TypeError(f"cannot load an image from {type(source).__name__}")


def load_image(source: Any, args: ImageArgs) -> tuple[torch.Tensor, int, int, int, int]:
    """Load and transform one image (PIL, bytes, path, or dict record) into BF16 ViT patches."""
    import numpy as np
    from PIL import ImageOps

    p = args.vision_patch_size
    image = _open_image(source)
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, args)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    ratio = args.vision_max_wh_ratio
    if ratio is not None and image.width >= ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        x.reshape(3, n_vit_h, p, n_vit_w, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, p, p)
    )
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    """Default layout: aligner grid in reading order, one ``IMAGE_NEW_LINE`` per row."""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def build_vl_inputs(
    token_ids: Sequence[int],
    images: Sequence[Any],
    image_token_id: int,
    args: ImageArgs,
    sample_index: int = 0,
) -> tuple[list[int], list[int], list[ImageInput] | None]:
    """Expand each ``image_token_id`` placeholder into its full image token span."""
    num_placeholders = sum(token == image_token_id for token in token_ids)
    if num_placeholders != len(images):
        raise ValueError(f"Found {num_placeholders} image tokens but got {len(images)} images")
    if num_placeholders and not args.vision_enabled:
        raise ValueError("The model config has no vision tower but the prompt contains images")

    tokens: list[int] = []
    token_types: list[int] = []
    image_inputs: list[ImageInput] = []
    image_iter = iter(images)
    for tok in token_ids:
        if tok != image_token_id:
            tokens.append(int(tok))
            token_types.append(TEXT)
            continue
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(next(image_iter), args)
        types = image_token_types(n_llm_h, n_llm_w)
        image_inputs.append(ImageInput(sample_index, len(tokens), patches, n_vit_h, n_vit_w, types))
        tokens += [image_token_id] * types.numel()
        token_types += types.tolist()
    return tokens, token_types, image_inputs or None


def prepare_vl_inputs(
    prompt: _Prompt | str,
    images: Sequence[Any],
    tokenizer: Any,
    args: ImageArgs | None = None,
    *,
    sample_index: int = 0,
    strict_prompt: bool = True,
) -> tuple[list[int], list[int], list[ImageInput] | None]:
    """Tokenize ``prompt`` via the ``1214`` ``_Prompt``/``tokenize_prompt`` contract and expand
    every ``image_token_id`` placeholder into its :class:`ImageInput` span."""
    args = args or ImageArgs()
    prompt_tokens = prepare_vl_prompt_tokens(
        prompt,
        len(images),
        tokenizer,
        image_token_id=args.image_token_id,
        strict=strict_prompt,
    )
    return build_vl_inputs(
        prompt_tokens, images, args.image_token_id, args, sample_index=sample_index
    )
