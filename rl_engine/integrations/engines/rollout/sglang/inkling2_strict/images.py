# SPDX-License-Identifier: Apache-2.0
"""Image inputs of the strict SGLang model (``RL_KERNEL_INKLING2_IMAGES=1``).

SGLang keeps its own image path: processor, placeholder spans, the embedding cache and the cut
of an image between two prefill chunks. Two parts of it are ours:

* :func:`encode_items` encodes one image per encoder call. SGLang gives the encoder all images
  of a batch at once, and then an image's rows depend on the other images.
* :func:`decoder_input` starts from the strict model's own token embedding and embed norm
  (:meth:`StrictInkling2Model.embed`), where SGLang writes the image rows.

Only prefill reads images; decode forwards run on token ids as before.
"""

import torch

from rl_engine.integrations.common.inkling2_vision import (
    IMAGES,
    encode_images,
    images_enabled,
    record_images,
)


def require_supported() -> None:
    """Refuse at start what this path was not checked for."""
    from sglang.srt.runtime_context import get_disagg, get_parallel

    if not images_enabled():
        raise RuntimeError(
            "strict Inkling2 serves text only; start without --enable-multimodal, "
            f"or set {IMAGES}=1 to serve images"
        )
    if get_parallel().attn_tp_group.world_size != 1:
        raise RuntimeError("strict Inkling2 serves images on one GPU per engine (TP1) only")
    disagg = get_disagg()
    if disagg.encoder_only or disagg.language_only or disagg.enable_adaptive_dispatch_to_encoder:
        raise RuntimeError("strict Inkling2 does not serve images with a separate encoder server")


def _span(item) -> int:
    if not item.is_image():
        raise RuntimeError(f"strict Inkling2 serves text and images, not {item.modality}")
    if getattr(item, "precomputed_embeddings", None) is not None:
        raise RuntimeError("strict Inkling2 encodes images itself: no precomputed embeddings")
    if len(item.offsets) != 1:
        raise RuntimeError(f"one image has {len(item.offsets)} placeholder spans, expected 1")
    start, end = item.offsets[0]
    return end - start + 1


def encode_items(tower: torch.nn.Module, items: list) -> list[torch.Tensor]:
    """``get_image_feature``: the rows of each item, one encoder call per image."""
    spans = [_span(item) for item in items]
    grids = torch.cat([item.model_specific_data["vision_grid_thw"] for item in items])
    if grids.shape[0] != len(items) or grids.prod(dim=1).tolist() != spans:
        raise RuntimeError(f"image grids {grids.tolist()} disagree with placeholders {spans}")
    device = next(tower.parameters()).device
    patches = torch.cat([item.feature for item in items]).to(device)
    rows = encode_images(tower, patches, grids)
    record_images("sglang", patches, grids, rows)
    return rows


class _Embedding:
    """The strict model's ``embed`` in the form SGLang's image routine calls."""

    def __init__(self, strict):
        self.strict = strict
        self.num_embeddings = strict.weights.embed.shape[0]

    def get_input_embeddings(self):
        return self

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.strict.embed(input_ids)


def decoder_input(model, input_ids: torch.Tensor, forward_batch) -> torch.Tensor | None:
    """The prefill's decoder input with its image rows, or None when it has no images.

    SGLang also replaces the image hashes in ``input_ids`` by the placeholder token, in place.
    """
    from sglang.srt.managers.mm_utils import prepare_mm_inputs
    from sglang.srt.multimodal.modality import Modality

    if forward_batch.forward_mode.is_decode() or not forward_batch.contains_mm_inputs():
        return None
    if model.visual is None:
        raise RuntimeError("image inputs require --enable-multimodal")
    for inputs in forward_batch.mm_inputs:
        for item in [] if inputs is None else inputs.mm_items:
            _span(item)
    # empty in a rollout, which scores sampled tokens only: no device sync there
    targets = forward_batch.extend_input_logprob_token_ids_gpu
    if targets is not None and targets.numel():
        # SGLang clamps the image hashes it finds as targets to the last id of the table
        if bool((targets >= model.rlk_strict.config.valid_vocab).any()):
            raise RuntimeError(
                "strict Inkling2 does not score image placeholders: "
                "set logprob_start_len to the last image row or later"
            )
    return prepare_mm_inputs(
        input_ids,
        forward_batch,
        _Embedding(model.rlk_strict),
        {},
        multimodal_model=model,
        data_embedding_funcs={Modality.IMAGE: model.get_image_feature},
    )
