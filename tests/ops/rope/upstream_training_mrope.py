# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright 2024-2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026 RL-Kernel Contributors
"""Training-side mRoPE positions that the QW4-59 tests compare against, pinned.

The functions below are copied from the commits pinned here. Docstrings are
dropped and black rewraps long lines and comments; the code is otherwise
unchanged. The classes are stand-ins that carry the copied methods and the
attributes those methods read.

- transformers ``TRANSFORMERS_COMMIT`` (v5.26.0),
  ``src/transformers/models/qwen4_moe/modeling_qwen4_moe.py``:
  ``Qwen4MoeModel.get_vision_position_ids`` and ``.get_rope_index``.
- verl ``VERL_COMMIT``:
  ``verl/experimental/agent_loop/agent_loop.py``
  ``AgentLoopWorker._compute_position_ids``, which builds the ``(1, 4, seq_len)``
  position ids of one sample; ``verl/utils/tokenizer/tokenizer.py``
  ``get_processor_token_id``; ``verl/utils/tensor/padding.py``
  ``left_right_2_no_padding`` (its ``position_ids`` loop) with
  ``verl/workers/engine/fsdp/transformer_impl.py`` (``values().unsqueeze(1)``),
  together ``verl_pack_position_ids``; ``verl/workers/engine/utils.py``
  ``pad_packed_inputs``.
- VeOmni ``VEOMNI_COMMIT`` (v0.1.12),
  ``veomni/utils/seqlen_pos_transform_utils.py``:
  ``prepare_fa_kwargs_from_position_ids``, which
  ``verl/workers/engine/veomni/transformer_impl.py`` applies to row 0 of verl's
  ``(4, 1, total_nnz)`` position ids to find the packed sequences.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, Optional

import torch

from rl_engine.reference.rope import (
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_SPATIAL_MERGE_SIZE,
    QWEN4_VIDEO_TOKEN_ID,
)

TRANSFORMERS_COMMIT = "29794f6f32e02c53c7ef47e0435fe51e5dd569cb"
VERL_COMMIT = "c32d2e927982eca01b98de06f6b892ceb2ba0644"
VEOMNI_COMMIT = "fd99abfda9ef4d9d485f0dae14841de88d30963d"


class Qwen4MoeModel:
    config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=QWEN4_SPATIAL_MERGE_SIZE)
    )

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: float | torch.Tensor = 1.0,
        device: str | torch.device | None = None,
    ):
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = (torch.arange(llm_grid_t, device=device) * time_interval).long()
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        T_grid, H_grid, W_grid = torch.meshgrid(
            position_temporal, position_height, position_width, indexing="ij"
        )
        vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position  # must be after time_interval multiply
        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Separate video grid thw into multiple grids because timestamps are used to separate
        # videos.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(
                enumerate(input_token_type.tolist()), lambda x: x[1]
            ):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                # text == 0
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1)
                        + current_pos
                    )
                    current_pos += text_len
                # image == 1, video == 2
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(
                    position_ids.device
                )
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        mrope_position_deltas = torch.tensor(
            mrope_position_deltas, device=input_ids.device
        ).unsqueeze(1)
        return position_ids, mrope_position_deltas


def compute_position_id_with_mask(attention_mask):
    raise AssertionError("not reached: AgentLoopWorker's processor binds get_rope_index")


def get_processor_token_id(processor, token_name: str) -> int | None:

    if processor is None:
        return None

    token_id_attr = f"{token_name}_token_id"
    token_id = getattr(processor, token_id_attr, None)
    if token_id is not None:
        return int(token_id)

    token_attr = f"{token_name}_token"
    token = getattr(processor, token_attr, None)
    tokenizer = getattr(processor, "tokenizer", None)
    if token is not None and tokenizer is not None:
        converted = tokenizer.convert_tokens_to_ids(token)
        if converted is not None:
            return int(converted)

    return None


class AgentLoopWorker:
    def __init__(self) -> None:
        # verl c32d2e92's hf_processor has no Qwen4VLProcessor case (tracked
        # under QW4-56 / QW4-60 in #923); bind get_rope_index the way it does
        # for Qwen3VLProcessor.
        self.processor = SimpleNamespace(
            image_token_id=QWEN4_IMAGE_TOKEN_ID,
            video_token_id=QWEN4_VIDEO_TOKEN_ID,
            get_rope_index=Qwen4MoeModel().get_rope_index,
        )

    def _compute_position_ids(
        self,
        input_ids,
        attention_mask,
        multi_modal_inputs,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
    ) -> torch.Tensor:
        # text-only OR non-M-RoPE multimodal (e.g. Gemma4) -> standard 1D positions
        if self.processor is None or not hasattr(self.processor, "get_rope_index"):
            return compute_position_id_with_mask(attention_mask)  # (1, seq_len)

        multi_modal_kwargs = {
            "image_grid_thw": multi_modal_inputs.get("image_grid_thw"),
            "video_grid_thw": multi_modal_inputs.get("video_grid_thw"),
        }
        # For transformers>=5.3.0, mm_token_type_ids is only used to calculate position ids.
        if multi_modal_inputs.pop("mm_token_type_ids", None) is not None:
            mm_token_type_ids = torch.zeros_like(input_ids)
            image_token_id = get_processor_token_id(self.processor, "image")
            video_token_id = get_processor_token_id(self.processor, "video")
            if image_token_id is not None:
                mm_token_type_ids[0][input_ids[0] == image_token_id] = 1
            if video_token_id is not None:
                mm_token_type_ids[0][input_ids[0] == video_token_id] = 2
            multi_modal_kwargs["mm_token_type_ids"] = mm_token_type_ids

        # Allow model-specific processors to contribute additional RoPE inputs.
        get_rope_index_kwargs = getattr(self.processor, "get_rope_index_kwargs", None)
        if get_rope_index_kwargs is not None:
            multi_modal_kwargs.update(get_rope_index_kwargs(multi_modal_inputs))

        # Model's get_rope_index has been dynamically bind to the processor.
        vision_position_ids, _ = self.processor.get_rope_index(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **multi_modal_kwargs,
        )
        vision_position_ids = vision_position_ids.transpose(
            0, 1
        )  # (3, 1, seq_len) => (1, 3, seq_len)

        valid_mask = attention_mask[0].bool()
        text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
        text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
        text_position_ids = text_position_ids.unsqueeze(0)
        position_ids = torch.cat(
            (text_position_ids, vision_position_ids), dim=1
        )  # (1, 4, seq_length)
        return position_ids


def verl_pack_position_ids(
    position_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """verl's packed ``(4, 1, total_nnz)`` position ids of a left/right padded batch.

    The loop is ``left_right_2_no_padding``'s. The nested tensor it builds keeps
    the concatenation as ``values()``, which the FSDP engine unsqueezes.
    """
    position_ids_list = []
    for i in range(attention_mask.shape[0]):
        curr_mask = attention_mask[i].bool()
        curr_pos_ids = position_ids[i]
        if curr_pos_ids.dim() == 1:  # (seq_len,)
            valid_ids = curr_pos_ids[curr_mask]
        else:  # (4, seq_len)
            valid_ids = curr_pos_ids[:, curr_mask]
        position_ids_list.append(valid_ids)
    return torch.cat(position_ids_list, dim=-1).unsqueeze(1)


def pad_packed_inputs(
    input_ids_rmpad: torch.Tensor,
    position_ids_rmpad: torch.Tensor | None,
    pad_size: int,
    pad_value: float = 0,
):
    if pad_size <= 0:
        return input_ids_rmpad, position_ids_rmpad

    input_ids_rmpad = torch.nn.functional.pad(input_ids_rmpad, (0, pad_size), value=pad_value)
    if position_ids_rmpad is not None:
        pad_position_ids = torch.arange(
            pad_size, dtype=position_ids_rmpad.dtype, device=position_ids_rmpad.device
        ).unsqueeze(0)
        if position_ids_rmpad.dim() == 3:  # (rope_dim, 1, total_nnz) mRoPE layout
            pad_position_ids = pad_position_ids.unsqueeze(0).repeat(
                position_ids_rmpad.size(0), 1, 1
            )
        position_ids_rmpad = torch.cat((position_ids_rmpad, pad_position_ids), dim=-1)
    return input_ids_rmpad, position_ids_rmpad


def prepare_fa_kwargs_from_position_ids(position_ids):
    tensor_kwargs = {"dtype": torch.int32, "device": position_ids.device}

    position_ids = position_ids.view(-1)
    indices_q = (position_ids == 0).nonzero().view(-1)

    cu_seq_lens_q = torch.cat(
        (
            indices_q.to(**tensor_kwargs),
            torch.tensor(position_ids.size(), **tensor_kwargs),
        )
    )
    cu_seq_lens_k = cu_seq_lens_q

    # https://github.com/Dao-AILab/flash-attention/blob/2dd8078adc1d9b74e315ee99718c0dea0de8eeb6/flash_attn/flash_attn_interface.py#L1423-L1424
    # We should use cu_seq_lens instead of position_ids to get the max length since position_ids
    # is not always increasing for some models (e.g. qwen2-vl).
    max_length_q = cu_seq_lens_q.diff().max()
    # NOTE: With torch compile, this will cause a graph break if you don't set
    # `TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1` in the environment or call
    # `torch._dynamo.config.capture_scalar_outputs = True` before doing the forward pass.
    # This is a limitation of flash attention API, as the function `flash_attn_varlen_func`
    # requires `max_length_q`, `max_length_k` to be passed as `int` and not `torch.Tensor`.
    max_length_q = max_length_q.item()
    max_length_k = max_length_q

    return (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k)
