# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 vision soft-token merge contract (RFC #924 item 59); see
docs/contracts/vision_merge_mask.md.

Pure Python (no torch). Sources, all public Hugging Face files (read, not imported):

* ``moonshotai/Kimi-K3.1-Pro``: ``media_utils.py`` (``navit_resize_image``, ``navit_patchify``),
  ``kimi_k3_vision_processing.py`` (``KimiK3VisionProcessor``), ``kimi_k3_processor.py``
  (``make_image_prompt``: ONE ``<|media_pad|>`` per image), ``config.json``.
* sibling repo ``moonshotai/Kimi-K3`` (same vision_config / weights) ``modeling_kimi_k3.py``:
  ``tpool_patch_merger`` (l.621), ``PatchMergerMLPV2`` (l.783),
  ``KimiK3ForConditionalGeneration._merge_input_ids_with_image_features`` (l.958), its call
  site in ``forward`` (l.1146-1170).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

K31_VISION_MERGE_PROFILE = "k31-vision-merge-v1"
MEDIA_PLACEHOLDER_TOKEN_ID = 163605  # "<|media_pad|>", config.json media_placeholder_token_id
PAD_TOKEN_ID = 163839  # config.json pad_token_id ("[PAD]")
IGNORE_INDEX = -100  # config.json ignore_index


class K31VisionMergeError(ValueError):
    """Raised (fail closed) when a vision-merge input violates the contract."""


@dataclass(frozen=True)
class K31VisionMergeContract:
    """Geometry (public processor) and the merge rules (public modeling code).

    Merge rules (``_merge_input_ids_with_image_features``, modeling_kimi_k3.py):
      * the prompt holds ONE placeholder per image; at merge time it occupies
        ``feature_length_i`` slots (l.992-998), images consumed in row-major (batch, position)
        order of the placeholders; placeholder count != image count fails closed;
      * features are written to the non-text slots in row-major order (l.1060-1074);
      * ``attention_mask`` is True on every soft token (l.1077), ``position_ids`` =
        ``cumsum(attention_mask) - 1`` (1 where masked out; l.1078): sequential, no restart, no
        pooling; the decoder attends causally over soft tokens like text;
      * labels of soft tokens are ``ignore_index``; padded slots get a zero embedding (l.1085);
      * text embeddings are cast to the feature dtype before the merge (l.1157), no other cast.
    """

    placeholder_token_id: int = MEDIA_PLACEHOLDER_TOKEN_ID
    pad_token_id: int = PAD_TOKEN_ID
    ignore_index: int = IGNORE_INDEX
    hidden_size: int = 7168  # vision_config.text_hidden_size
    patch_size: int = 14  # media_proc_cfg.patch_size
    merge_kernel_size: int = 2  # vision_config.merge_kernel_size [2, 2]
    in_patch_limit: int = 65536
    patch_limit_on_one_side: int = 512
    fixed_output_tokens: int | None = None
    profile: str = K31_VISION_MERGE_PROFILE

    def __post_init__(self) -> None:
        """Reject unsupported fields."""
        if self.profile != K31_VISION_MERGE_PROFILE:
            raise K31VisionMergeError(f"profile must be {K31_VISION_MERGE_PROFILE!r}")
        for name in ("patch_size", "merge_kernel_size", "in_patch_limit"):
            if getattr(self, name) <= 0:
                raise K31VisionMergeError(f"{name} must be positive")
        if self.hidden_size <= 0 or (self.hidden_size * 2) % 16 != 0:
            raise K31VisionMergeError("hidden_size must make a 16-byte aligned BF16 row")

    # ----------------------------------------------------------------------------- geometry
    def resize_config(self, width: int, height: int) -> dict[str, int]:
        """``navit_resize_image`` of media_utils.py, line for line (int() truncation, floor //)."""
        if width <= 0 or height <= 0:
            raise K31VisionMergeError(f"image size must be positive, got {width}x{height}")
        p = self.patch_size
        s1 = math.sqrt(self.in_patch_limit / (max(1.0, width // p) * max(1.0, height // p)))
        s2 = self.patch_limit_on_one_side * p / width
        s3 = self.patch_limit_on_one_side * p / height
        scale = min(1.0, s1, s2, s3)
        new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
        new_w = min(new_w, self.patch_limit_on_one_side * p)
        new_h = min(new_h, self.patch_limit_on_one_side * p)
        factor = self.merge_kernel_size * p
        pad_h = (factor - new_h % factor) % factor
        pad_w = (factor - new_w % factor) % factor
        tok_h = (new_h + pad_h) // factor
        tok_w = (new_w + pad_w) // factor
        if tok_h * self.merge_kernel_size > self.patch_limit_on_one_side:
            raise K31VisionMergeError("token_height exceeds patch_limit_on_one_side")
        if tok_w * self.merge_kernel_size > self.patch_limit_on_one_side:
            raise K31VisionMergeError("token_width exceeds patch_limit_on_one_side")
        return {
            "new_width": new_w,
            "new_height": new_h,
            "pad_width": pad_w,
            "pad_height": pad_h,
            "token_height": tok_h,
            "token_width": tok_w,
        }

    def grid_thw(self, width: int, height: int) -> tuple[int, int, int]:
        """The processor's ``grid_thws`` row: ``(1, (new_h+pad_h)/14, (new_w+pad_w)/14)``."""
        cfg = self.resize_config(width, height)
        p = self.patch_size
        return (
            1,
            (cfg["new_height"] + cfg["pad_height"]) // p,
            (cfg["new_width"] + cfg["pad_width"]) // p,
        )

    def soft_token_count(self, grid_thw: tuple[int, int, int]) -> int:
        """Soft tokens of one media item: ``(h / 2) * (w / 2)`` for any ``t``.

        ``tpool_patch_merger`` (l.621-646) averages the ``t`` frames (``.mean(dim=0)``) and
        emits ``(h/2 * w/2, 4, C)``; ``PatchMergerMLPV2`` (l.783) maps each ``4 * 1024`` row to one
        7168-d feature, so ``t`` never changes the count. The shipped processor only emits t=1.
        ``fixed_output_tokens`` (null in the shipped config) overrides the count like
        ``navit_resize_image`` does.
        """
        t, h, w = (int(v) for v in grid_thw)
        k = self.merge_kernel_size
        if t < 1:
            raise K31VisionMergeError(f"grid t must be >= 1, got {t}")
        if h <= 0 or w <= 0 or h % k or w % k:
            raise K31VisionMergeError(
                f"grid {h}x{w} must be positive multiples of the merge kernel {k}"
            )
        if self.fixed_output_tokens is not None:
            return int(self.fixed_output_tokens)
        return (h // k) * (w // k)

    def tokens_for_image(self, width: int, height: int) -> int:
        """Soft-token count straight from the pixel size (== ``media_tokens_calculator``)."""
        return self.soft_token_count(self.grid_thw(width, height))
