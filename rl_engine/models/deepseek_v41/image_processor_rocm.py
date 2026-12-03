# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 image preprocessing (ROCm path): port of DeepSeek's official ``image_processor``.

Adapted from DeepSeek's DeepSeek-V4.1-Flash-1017 inference code (inference/vision.py,
inference/image_processor.py) at revision 08c8657f02291e11b6f6b63e0e16014f8e748518,
Copyright (c) DeepSeek, MIT License.

An image becomes a ``n_vit_h x n_vit_w`` patch grid for the ViT and a ``n_llm_h x n_llm_w`` token
grid after the 3x3 aligner downsample, which the LLM sees as

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every one of those positions carries ``image_token_id`` in ``input_ids``; only the token type
tells them apart. The IMAGE slots are filled with aligner rows in reading order.

Differences from the official file: no URL download (``load_image`` takes bytes, a PIL image or a
path), ``ImageInput`` also carries ``sample_index``, and :func:`build_vl_inputs` takes token ids
instead of a prompt and a tokenizer. The geometry and pixel math are unchanged. PIL and numpy are
imported lazily, only by :func:`load_image`.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Sequence

import torch

TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class ImageArgs:
    """The preprocessing fields of the official ``ModelArgs`` (released config values).

    ``vision_max_wh_ratio`` is not in the released vision config; ``None`` disables the
    wide-image branch."""

    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_min_pixels: int = 295936
    vision_max_n_token: int = 1024
    vision_max_wh_ratio: float | None = None
    image_token_id: int = -1
    vision_enabled: bool = True


@dataclass
class ImageInput:
    sample_index: int
    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int):
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio
    )


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    """Largest aspect-preserving pixel size whose token grid still fits in max_n_token."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def safe_resize(height, width, best_height, best_width, patch_size, downsample_ratio, max_n_token):
    """Shrink the pixel size until the image costs at most max_n_token LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(
            height, width, patch_size, downsample_ratio, max_n_token
        )
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, args):
    """Resize plan for an image of the given original size; a pure function of its arguments.

    Returns ``(n_llm_h, n_llm_w, best_height, best_width)``."""
    p = args.vision_patch_size
    if args.vision_max_wh_ratio is not None and width > height * args.vision_max_wh_ratio:
        width = height * args.vision_max_wh_ratio
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(
        height,
        width,
        best_height,
        best_width,
        p,
        args.vision_downsample_ratio,
        args.vision_max_n_token,
    )


def _open_image(source):
    from PIL import Image

    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(source))) as img:
            return img.convert("RGB")
    if isinstance(source, str) or hasattr(source, "__fspath__"):
        with Image.open(source) as img:
            return img.convert("RGB")
    raise TypeError(f"cannot load an image from {type(source).__name__}")


def load_image(source, args):
    """Load and transform one image (bytes, PIL image or path) into ViT patches.

    Returns ``(patches [n_vit_h * n_vit_w, 3, p, p] BF16, n_vit_h, n_vit_w, n_llm_h, n_llm_w)``."""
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
    """Default layout: the aligner grid in reading order, one IMAGE_NEW_LINE per row."""
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def build_vl_inputs(
    token_ids: Sequence[int], images: Sequence, image_token_id: int, args, sample_index: int = 0
):
    """Expand each ``image_token_id`` placeholder of the tokenized prompt into its image span.

    ``images`` holds one image source per placeholder (see :func:`load_image`). Returns
    ``(tokens, token_types, image_inputs)``: span positions carry ``image_token_id`` in
    ``tokens`` and are distinguished only by ``token_types`` (TEXT elsewhere); ``image_inputs``
    is a list of :class:`ImageInput` (``None`` when there are no images), whose ``start`` is the
    span's offset in ``tokens``. Raises ``ValueError`` if the placeholder count differs from the
    image count or the model has no vision tower."""
    num_placeholders = sum(token == image_token_id for token in token_ids)
    if num_placeholders != len(images):
        raise ValueError(f"Found {num_placeholders} image tokens but got {len(images)} images")
    if num_placeholders and not args.vision_enabled:
        raise ValueError("The model config has no vision tower but the prompt contains images")

    tokens, token_types, image_inputs = [], [], []
    image_iter = iter(images)
    for tok in token_ids:
        if tok != image_token_id:
            tokens.append(tok)
            token_types.append(TEXT)
            continue
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(next(image_iter), args)
        types = image_token_types(n_llm_h, n_llm_w)
        image_inputs.append(ImageInput(sample_index, len(tokens), patches, n_vit_h, n_vit_w, types))
        tokens += [image_token_id] * types.numel()
        token_types += types.tolist()
    return tokens, token_types, image_inputs or None
