# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Faithful torch transcription of the public Kimi-K3 soft-token merge (RFC #924 item 59).

Source (third-party data, read and re-typed, never imported): Hugging Face
``moonshotai/Kimi-K3`` ``modeling_kimi_k3.py``,
``KimiK3ForConditionalGeneration._merge_input_ids_with_image_features`` (l.958-1090) and its
call site in ``forward`` (l.1146-1170: text embeddings are cast to the feature dtype first).
Only the module state (``self.config``) is replaced by explicit arguments; every tensor
operation, including its quirks (``left_padding`` inferred from the batch, the
``image_to_overwrite`` skip of ``nb_image_pad`` slots), is kept.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.k31_vision_merge import K31VisionMergeContract


def hf_merge_input_ids_with_image_features(
    image_features: list[torch.Tensor],
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    contract: K31VisionMergeContract | None = None,
):
    """Return ``(final_embedding, final_attention_mask, final_labels, position_ids)``."""
    contract = contract or K31VisionMergeContract()
    _, embed_dim = image_features[0].shape
    feature_lengths = [x.shape[0] for x in image_features]
    image_features = torch.cat(image_features, dim=0)

    image_token_index = contract.placeholder_token_id
    pad_token_id = contract.pad_token_id
    ignore_index = contract.ignore_index

    batch_size, sequence_length = input_ids.shape
    left_padding = not torch.sum(input_ids[:, -1] == torch.tensor(pad_token_id))

    # 1. mask of special image tokens
    _token_occupation_table = torch.ones_like(input_ids.flatten())
    _token_occupation_table[input_ids.flatten() == image_token_index] = torch.tensor(
        feature_lengths, dtype=torch.long, device=input_ids.device
    )
    _token_occupation_table = _token_occupation_table.reshape(input_ids.shape)

    max_embed_dim = _token_occupation_table.sum(-1).max().item()
    assert (
        max_embed_dim >= sequence_length
    ), f"The maximum embedding dimension ({max_embed_dim}) is less than the sequence length"
    batch_indices, non_image_indices = torch.where(input_ids != image_token_index)

    # 2. positions where text is written
    new_token_positions = torch.cumsum(_token_occupation_table, -1) - 1
    nb_image_pad = max_embed_dim - 1 - new_token_positions[:, -1]
    if left_padding:
        new_token_positions += nb_image_pad[:, None]
    text_to_overwrite = new_token_positions[batch_indices, non_image_indices]

    # 3. full padded embedding
    final_embedding = torch.zeros(
        batch_size, max_embed_dim, embed_dim, dtype=inputs_embeds.dtype, device=inputs_embeds.device
    )
    final_attention_mask = torch.zeros(
        batch_size, max_embed_dim, dtype=attention_mask.dtype, device=inputs_embeds.device
    )
    if labels is not None:
        final_labels = torch.full(
            (batch_size, max_embed_dim),
            ignore_index,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
    target_device = inputs_embeds.device
    batch_indices, non_image_indices, text_to_overwrite = (
        batch_indices.to(target_device),
        non_image_indices.to(target_device),
        text_to_overwrite.to(target_device),
    )
    attention_mask = attention_mask.to(target_device)

    # 4. text rows
    final_embedding[batch_indices, text_to_overwrite] = inputs_embeds[
        batch_indices, non_image_indices
    ]
    final_attention_mask[batch_indices, text_to_overwrite] = attention_mask[
        batch_indices, non_image_indices
    ]
    if labels is not None:
        final_labels[batch_indices, text_to_overwrite] = labels[batch_indices, non_image_indices]

    # 5. image rows
    image_to_overwrite = torch.full(
        (batch_size, max_embed_dim), True, dtype=torch.bool, device=inputs_embeds.device
    )
    image_to_overwrite[batch_indices, text_to_overwrite] = False
    image_to_overwrite &= image_to_overwrite.cumsum(-1) - 1 >= nb_image_pad[:, None].to(
        target_device
    )

    if image_to_overwrite.sum() != image_features.shape[:-1].numel():
        raise ValueError(
            f"The number of image tokens is {image_to_overwrite.sum()} while the number of "
            f"image features given to the model is {image_features.shape[:-1].numel()}."
        )

    final_embedding[image_to_overwrite] = (
        image_features.contiguous().reshape(-1, embed_dim).to(target_device)
    )
    final_attention_mask |= image_to_overwrite
    position_ids = (final_attention_mask.cumsum(-1) - 1).masked_fill_(
        (final_attention_mask == 0), 1
    )

    # 6. zero the padded positions
    batch_indices, pad_indices = torch.where(input_ids == pad_token_id)
    indices_to_mask = new_token_positions[batch_indices, pad_indices]
    final_embedding[batch_indices, indices_to_mask] = 0

    if labels is None:
        final_labels = None
    return final_embedding, final_attention_mask, final_labels, position_ids
