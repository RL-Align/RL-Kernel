# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The vLLM team.
# Copyright 2025 The Qwen Team.
# Copyright 2025 The HuggingFace Inc. team.
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM rollout mRoPE positions that the QW4-59 tests compare against, pinned.

The functions below are copied from the commits pinned here. Docstrings are
dropped and black rewraps long lines and comments; the code is otherwise
unchanged. The classes are stand-ins that carry the copied methods and the
attributes those methods read.

From vLLM ``VLLM_COMMIT``:

- ``vllm/model_executor/models/qwen3_vl.py``
  ``Qwen3VLForConditionalGeneration._iter_mm_grid_hw`` and
  ``._get_mrope_input_positions``: prompt positions. The Qwen4 model,
  ``Qwen4ExpForConditionalGeneration`` in ``vllm/models/qwen4_exp/nvidia/model.py``,
  inherits them through ``Qwen3_5ForConditionalGeneration``.
- ``vllm/model_executor/layers/rotary_embedding/mrope.py``
  ``MRotaryEmbedding.get_next_input_positions``: decode positions.
- ``vllm/v1/worker/gpu/mm/rope.py`` ``_prepare_rope_positions_kernel``: the
  batch the model runner builds, a Triton kernel transcribed for one request as
  ``vllm_runner_positions``.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from rl_engine.reference.rope import (
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_SPATIAL_MERGE_SIZE,
    QWEN4_VIDEO_TOKEN_ID,
)

VLLM_COMMIT = "937ab3837e9b19af5e79681c800e3c2edd3920e5"

# Qwen/Qwen4-35B-A3B config.json at revision 849378c8db0d4537b7c6731738147378729d8920.
QWEN4_VISION_START_TOKEN_ID = 248053
QWEN4_VISION_END_TOKEN_ID = 248054
QWEN4_CONFIG = SimpleNamespace(
    image_token_id=QWEN4_IMAGE_TOKEN_ID,
    video_token_id=QWEN4_VIDEO_TOKEN_ID,
    vision_start_token_id=QWEN4_VISION_START_TOKEN_ID,
    vision_end_token_id=QWEN4_VISION_END_TOKEN_ID,
    vision_config=SimpleNamespace(spatial_merge_size=QWEN4_SPATIAL_MERGE_SIZE),
)

# Types the copied annotations name.
MultiModalFeatureSpec = Any
Qwen3VLConfig = Any


class Qwen3VLForConditionalGeneration:

    @staticmethod
    def _iter_mm_grid_hw(
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
        video_token_id: int,
        vision_start_token_id: int,
        vision_end_token_id: int,
        spatial_merge_size: int,
    ) -> Iterator[tuple[int, int, int, int]]:
        for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
            offset = mm_feature.mm_position.offset
            data = mm_feature.data
            assert data is not None
            if mm_feature.modality == "image":
                grid = data["image_grid_thw"].data
                assert isinstance(grid, torch.Tensor)
                t, h, w = grid.tolist()
                assert t == 1, f"Image must have 1 frame, got {t}"
                llm_grid_h = h // spatial_merge_size
                llm_grid_w = w // spatial_merge_size
                yield offset, llm_grid_h, llm_grid_w, llm_grid_h * llm_grid_w
            elif mm_feature.modality == "video":
                grid = data["video_grid_thw"].data
                assert isinstance(grid, torch.Tensor)
                t, h, w = grid.tolist()
                llm_grid_h = h // spatial_merge_size
                llm_grid_w = w // spatial_merge_size

                for _ in range(t):
                    # When EVS is enabled, some frames may have 0 video tokens in the
                    # placeholder. We use `vision_start_token_id` to locate each frame
                    # since it is always present for every frame.
                    # We then look for the first `video_token_id` after
                    # `vision_start_token_id` and before `vision_end_token_id`.
                    offset = input_tokens.index(vision_start_token_id, offset)
                    vision_end_offset = input_tokens.index(vision_end_token_id, offset)

                    try:
                        actual_num_tokens = 0
                        video_offset = input_tokens.index(video_token_id, offset, vision_end_offset)
                        # NOTE: looking at the
                        # `Qwen3VLMultiModalProcessor.get_video_repl` code, we can
                        # see that we can use the below formula to get the token
                        # count, since everything in between `video_offset` and
                        # `vision_end_offset` is populated as `video_token_id`.
                        # This saves us from manually counting the number tokens
                        # that match `video_token_id` in between.
                        actual_num_tokens += vision_end_offset - video_offset
                    except ValueError:
                        # No `video_token_id` in this frame (EVS with 0 tokens for
                        # this frame) -> use `offset + 1`` to move past
                        # `vision_start_token_id`.
                        video_offset = offset + 1

                    yield video_offset, llm_grid_h, llm_grid_w, actual_num_tokens
                    # Move offset past this frame for next iteration.
                    offset = vision_end_offset + 1
            else:
                raise ValueError(f"Unsupported modality: {mm_feature.modality}")

    @staticmethod
    def _get_mrope_input_positions(
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
        config: Qwen3VLConfig,
    ):
        llm_pos_ids_list: list[np.ndarray] = []
        st = 0
        st_idx = 0
        for (
            offset,
            llm_grid_h,
            llm_grid_w,
            actual_num_tokens,
        ) in Qwen3VLForConditionalGeneration._iter_mm_grid_hw(
            input_tokens,
            mm_features,
            video_token_id=config.video_token_id,
            vision_start_token_id=config.vision_start_token_id,
            vision_end_token_id=config.vision_end_token_id,
            spatial_merge_size=config.vision_config.spatial_merge_size,
        ):
            text_len = offset - st
            llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)
            st_idx += text_len

            # With video pruning, the retained tokens of all frames are lumped
            # into the first frame (see `Qwen3VLMultiModalProcessor.get_video_repl`)
            # and laid out on consecutive grids until `recompute_mrope_positions`
            # replaces them. Every frame still advances by one grid, as without
            # pruning: the positions after the video are used as computed here
            # when the video is a prefix cache hit.
            grid_extent = max(llm_grid_h, llm_grid_w)
            num_grids, remainder = divmod(actual_num_tokens, llm_grid_h * llm_grid_w)
            if actual_num_tokens > 0:
                grid_indices = np.indices((1, llm_grid_h, llm_grid_w)).reshape(3, -1)
                for i in range(num_grids):
                    llm_pos_ids_list.append(grid_indices + st_idx + i * grid_extent)
                if remainder > 0:
                    llm_pos_ids_list.append(
                        grid_indices[:, :remainder] + st_idx + num_grids * grid_extent
                    )
            st_idx += grid_extent
            st = offset + actual_num_tokens

        text_len = len(input_tokens) - st
        llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = (llm_positions.max() + 1 - len(input_tokens)).item()
        return torch.from_numpy(llm_positions), mrope_position_delta


class MRotaryEmbedding:
    @staticmethod
    def get_next_input_positions(
        mrope_position_delta: int,
        context_len: int,
        seq_len: int,
    ) -> list[list[int]]:
        return [
            list(range(context_len + mrope_position_delta, seq_len + mrope_position_delta))
            for _ in range(3)
        ]


def vllm_runner_positions(
    prefill_positions: torch.Tensor,
    prefill_delta: int,
    prefill_len: int,
    input_positions: torch.Tensor,
) -> torch.Tensor:
    """One request of vLLM's ``_prepare_rope_positions_kernel``.

    A chunk that starts inside the prompt reads the staged prompt positions;
    any other chunk takes ``index + delta`` on every axis.
    """
    if input_positions[0] < prefill_len:
        return prefill_positions[:, input_positions]
    return (input_positions + prefill_delta).expand(3, -1)
