# SPDX-License-Identifier: Apache-2.0
"""INK-65 / INK-70: image prompts for Inkling-2-Mini in Miles' TorchTitan backend.

The pinned Miles moves image tensors to the trainer (``multimodal_train_inputs``) but has no
processor for this checkpoint, and its TorchTitan trainer passes tokens only. With
``RL_KERNEL_INKLING2_IMAGES=1`` the bootstrap (``titan_bootstrap/sitecustomize.py``) hands two
Miles modules to this file; no Miles or TorchTitan source is changed:

* :func:`patch_processing`: ``load_processor`` returns :class:`Inkling2TrainProcessor`;
* :func:`patch_trainer`: ``TitanTrainer`` loads the frozen vision tower, encodes the images of
  each microbatch (one tower call per image) and gives the rows to the model, where they
  replace the output of ``embed_norm`` at the image positions. As in Miles' own frozen-tower
  backend, the tower is no submodule: FSDP, the optimizer and checkpoints never see it.

Both the unchanged Miles model (native arm) and the strict model take the rows this way.
Refused: video, audio, context or pipeline parallelism, any other multimodal tensor.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch

from rl_engine.integrations.common.inkling2_vision import (
    encode_images,
    images_enabled,
    load_tower,
    record_images,
)

ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
# Miles' _expand_inkling_sample writes this reserved id on every image row
PLACEHOLDER_ID = 200023
PATCHES, GRIDS, COUNTS, POSITIONS = (
    "mm_vision_patches",
    "mm_vision_grid_thw",
    "mm_vision_num_patches",
    "mm_vision_positions",
)
_ROWS, _ROW_POSITIONS = "rlk_image_rows", "rlk_image_positions"


class Inkling2TrainProcessor:
    """Miles main's ``Inkling2TrainProcessor`` on the SGLang modules of the pinned image.

    SGLang's renderer gives the token ids (one sentinel per image) and SGLang's image processor
    the patches, from the same PNG bytes the rollout request carries.
    """

    def __init__(self, hf_checkpoint: str):
        from miles.utils.processing_utils import load_tokenizer
        from sglang.srt.multimodal.inkling2 import Inkling2ImageProcessor
        from sglang.srt.parser.inkling_renderer import check_served_tokenizer

        check_served_tokenizer(
            load_tokenizer(hf_checkpoint, trust_remote_code=True), spec="inkling2"
        )
        self.image_processor = Inkling2ImageProcessor.from_pretrained(hf_checkpoint)

    def extract_media(self, prompt: list[dict[str, Any]]) -> dict[str, Any]:
        from miles_plugins.models.inkling.mm_processor import InklingTrainProcessor

        return InklingTrainProcessor.extract_media(self, prompt)

    def __call__(self, text=None, images=None, videos=None, audios=None, **kwargs):
        from miles.utils.processing_utils import encode_image_for_rollout_engine
        from sglang.srt.parser.inkling_renderer import render_inkling_messages
        from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID

        if videos or audios:
            raise ValueError("Inkling-2-Mini takes text and images only")
        if not isinstance(text, (list, tuple)):
            raise TypeError(
                "image prompts must stay message lists (run without --apply-chat-template), "
                f"got {type(text).__name__}"
            )
        input_ids = render_inkling_messages(text, spec="inkling2")
        images = list(images or [])
        if input_ids.count(IMAGE_TOKEN_ID) != len(images):
            raise ValueError(
                f"{input_ids.count(IMAGE_TOKEN_ID)} image placeholders for {len(images)} images"
            )
        out: dict[str, Any] = {"input_ids": [input_ids]}
        if images:
            features = self.image_processor.preprocess(
                [encode_image_for_rollout_engine(image) for image in images]
            )
            out[PATCHES] = features["vision_patches_bthwc"]
            out[GRIDS] = features["vision_grid_thw"]
            out[COUNTS] = torch.tensor(features["num_tokens"], dtype=torch.long)
        return out


def is_mini_checkpoint(name_or_path: str) -> bool:
    path = os.path.join(name_or_path, "config.json")
    if not os.path.isfile(path):
        return False
    with open(path) as f:
        config = json.load(f)
    return config.get("architectures") == [ARCHITECTURE] and bool(config.get("vision_config"))


def patch_processing(module) -> None:
    """``miles.utils.processing_utils``: this checkpoint gets our processor."""
    native = module.load_processor
    if not images_enabled() or getattr(native, "_rlk_images", False):
        return

    def load_processor(name_or_path: str, **kwargs):
        if is_mini_checkpoint(name_or_path):
            return Inkling2TrainProcessor(name_or_path)
        return native(name_or_path, **kwargs)

    load_processor._rlk_images = True  # type: ignore[attr-defined]
    module.load_processor = load_processor


class ImageRows:
    """Puts a forward's image rows into the decoder input of an Inkling-2 TorchTitan model.

    The rows travel as two extra keyword arguments. A pre-forward hook takes them off the call,
    and a hook on ``embed_norm`` (called once per forward, outside activation checkpointing)
    replaces its output at the image positions. Text rows are untouched.
    """

    def __init__(self, model: torch.nn.Module):
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None
        model.register_forward_pre_hook(self._take, with_kwargs=True)
        model.get_submodule("embed_norm").register_forward_hook(self._place)
        model.register_forward_hook(self._check_used)

    def _take(self, module, args, kwargs):
        rows, positions = kwargs.pop(_ROWS, None), kwargs.pop(_ROW_POSITIONS, None)
        self.pending = None if rows is None else (rows, positions)
        return args, kwargs

    def _place(self, module, args, output):
        if self.pending is None:
            return None
        from rl_engine.models.inkling2.multimodal_chain import inject_packed_features

        (rows, positions), self.pending = self.pending, None
        mask = torch.zeros(output.shape[0], dtype=torch.bool, device=output.device)
        mask[positions] = True
        return inject_packed_features(
            output, rows, positions, mask, platform="cuda" if output.is_cuda else "cpu"
        )

    def _check_used(self, module, args, output):
        if self.pending is not None:
            self.pending = None
            raise RuntimeError("the model never called embed_norm: image rows were not placed")


def image_kwargs(tower, batch: dict[str, Any], tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """The microbatch's encoded image rows and their packed positions, or ``{}`` without images."""
    media = batch.get("multimodal_train_inputs")
    if not media:
        return {}
    if set(media) != {PATCHES, GRIDS, COUNTS, POSITIONS}:
        raise ValueError(f"unsupported multimodal inputs for Inkling-2-Mini: {sorted(media)}")
    patches, grids, positions = media[PATCHES], media[GRIDS], media[POSITIONS]
    if grids.prod(dim=1).tolist() != media[COUNTS].tolist():
        raise ValueError("image grids and row counts disagree")
    if positions.shape[0] != patches.shape[0]:
        raise ValueError(f"{positions.shape[0]} image positions for {patches.shape[0]} patches")
    if not bool((tokens[positions.to(tokens.device)] == PLACEHOLDER_ID).all()):
        raise ValueError("an image position does not hold the image placeholder token")
    device = next(tower.parameters()).device
    patches = patches.to(device)
    rows = encode_images(tower, patches, grids)
    record_images("trainer", patches, grids, rows)
    return {_ROWS: torch.cat(rows), _ROW_POSITIONS: positions.to(device)}


def patch_trainer(module) -> None:
    """``miles.backends.torchtitan_utils.trainer``: encode images and pass them to the model."""
    cls = module.TitanTrainer
    if not images_enabled() or getattr(cls, "_rlk_images", False):
        return
    native_init, native_inputs = cls.__init__, cls._microbatch_inputs

    def __init__(self, config, **kwargs):
        native_init(self, config, **kwargs)
        if self.parallelism.pp_enabled or self.parallelism.cp_enabled:
            raise ValueError("Inkling-2-Mini images need PP = CP = 1 in the trainer")
        self._rlk_tower = load_tower(config.hf_assets_path, self.device)
        self._rlk_image_rows = ImageRows(self.model_parts[0])

    def _microbatch_inputs(self, batches: list) -> list[tuple]:
        prepared = native_inputs(self, batches)
        for batch, (_, _, model_kwargs, _) in zip(batches, prepared, strict=True):
            model_kwargs.update(image_kwargs(self._rlk_tower, batch, batch["tokens"].flatten()))
        return prepared

    cls.__init__ = __init__
    cls._microbatch_inputs = _microbatch_inputs
    cls._rlk_images = True
