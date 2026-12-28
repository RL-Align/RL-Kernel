# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vision side of the item-60 chain: strict MoonViT (#973) + projector, per-request and packed.

``encode_per_request`` is the ROLLOUT definition (each request encodes its own images);
``encode_packed`` is the TRAINER definition (one multi-image strict pack, independent of the
rollout's features). Both return the projected ``[N, 7168]`` BF16 soft tokens and, when asked, the
per-image per-stage records of #973's trace hook (digest + kept tensor) for first-drift reports.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.k31_moonvit import StrictConfig
from rl_engine.reference.multimodal.moonvit3d import (
    MoonViTConfig,
    PreparedImage,
    load_vision_weights,
    processor_pixel_values,
    vision_reference,
)
from rl_engine.validation.k31_vision.moonvit_trace import StageRecord, _make_hook

DEFAULT_VISION_DIR = "/root/autodl-tmp/work/k31_vision"
ENV_VISION_DIR = "K31_VISION_DIR"

Records = Dict[int, Dict[str, StageRecord]]


def vision_dir() -> str:
    return os.environ.get(ENV_VISION_DIR, DEFAULT_VISION_DIR)


def vision_available() -> Tuple[bool, str]:
    d = vision_dir()
    if not os.path.isfile(os.path.join(d, "config.json")) or not os.path.isfile(
        os.path.join(d, "model.safetensors.index.json")
    ):
        return False, f"vision weights missing in {d}"
    return True, ""


@contextmanager
def unpinned_sdpa(force: Optional[str] = None):
    """Control: the ViT attention without the FLASH_ATTENTION pin.

    ``force=None``: PyTorch's own dispatcher picks (on this H20 + torch it picks the flash
    kernel, so the bytes may coincide: reported as such). ``"efficient"`` / ``"math"``: the
    dispatcher's other choices (what an unpinned build picks when flash is not eligible), forced.
    """
    from rl_engine.ops.multimodal import moonvit3d

    orig = moonvit3d.strict_attention_image

    def free(q, k, v, out, _pinned="flash"):
        if force is None:
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            be = {"efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}[force]
            with sdpa_kernel([be]):
                o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out.view(q.shape[2], q.shape[1], q.shape[3]).copy_(o[0].transpose(0, 1))

    moonvit3d.strict_attention_image = free
    try:
        yield
    finally:
        moonvit3d.strict_attention_image = orig


class VisionStack:
    def __init__(self, weights_dir: Optional[str] = None, device: str = "cuda"):
        from rl_engine.ops.multimodal.moonvit3d import K31MoonViTStrict

        d = weights_dir or vision_dir()
        self.cfg = MoonViTConfig.from_model_config(os.path.join(d, "config.json"))
        self.weights = load_vision_weights(d, self.cfg, device)
        self.enc = K31MoonViTStrict(self.weights, self.cfg, device)
        self.device = device

    # ------------------------------------------------------------------------ strict encoder
    def encode(
        self,
        images: Sequence[PreparedImage],
        conf: StrictConfig = StrictConfig(),
        keys: Optional[Sequence[int]] = None,
        records: Optional[Records] = None,
        keep_rows: int = 8192,
    ) -> Tuple[Tensor, List[int]]:
        if not images:
            return (
                torch.zeros(0, self.cfg.text_hidden_size, dtype=torch.bfloat16, device=self.device),
                [],
            )
        hook = None
        if records is not None:
            order = list(keys) if keys is not None else list(range(len(images)))
            keep = {
                order[k]: im.grid_thw[0] * im.grid_thw[1] * im.grid_thw[2] <= keep_rows
                for k, im in enumerate(images)
            }
            hook = _make_hook(order, records, keep)
        feats, counts = self.enc.encode_images(list(images), conf, hook=hook)
        return feats, counts

    def encode_per_request(
        self,
        requests: Sequence[Sequence[PreparedImage]],
        conf: StrictConfig = StrictConfig(),
        records: Optional[Records] = None,
        first_key: int = 0,
    ) -> List[List[Tensor]]:
        """One strict pack per request; returns per request the list of per-image features."""
        out, key = [], first_key
        for imgs in requests:
            keys = list(range(key, key + len(imgs)))
            key += len(imgs)
            f, counts = self.encode(imgs, conf, keys, records)
            out.append(list(torch.split(f, counts)) if imgs else [])
        return out

    # ------------------------------------------------------------------------ HF reference
    def reference(self, images: Sequence[PreparedImage]) -> Tuple[Tensor, List[int]]:
        pv, gt = processor_pixel_values(list(images), self.cfg.media)
        feats, counts = vision_reference(self.weights, self.cfg, pv.to(self.device), gt.tolist())
        return feats, counts


def feats_equal(a: Tensor, b: Tensor) -> bool:
    return a.shape == b.shape and bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))
