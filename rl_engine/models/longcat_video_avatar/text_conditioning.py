# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Prompts to the UMT5 token states and tokenizer mask of LongCat-Video-Avatar 1.6.

Follows ``prompt_clean`` and ``encode_prompt`` in ``pipeline_longcat_video_avatar.py`` of
LongCat-Video at 58eb336edc5c, with one video per prompt and 512 tokens. The encoder is the UMT5
of Hugging Face, which the pinned pipeline uses too, with weights from verified files.
"""

import html
import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .base_weight_loader import load_base_weights
from .checkpoint_identity import verify_component

MAX_TOKENS = 512


def clean_prompt(text: str) -> str:
    import ftfy

    text = html.unescape(html.unescape(ftfy.fix_text(text)))
    return re.sub(r"\s+", " ", text).strip()


class PromptTokenizer:
    """Clean prompts, and cut or pad each to 512 tokens. The last kept token is always ``</s>``.

    It reads ``tokenizer.json`` directly, because ``AutoTokenizer`` of Transformers 5.13.1 gives
    other IDs than the pinned 4.41.0 for prompts with special tokens such as ``</s>`` or with
    characters outside the vocabulary.
    """

    def __init__(self, video_root: Path) -> None:
        from tokenizers import Tokenizer

        files = {path.name: path for path in verify_component(video_root, "tokenizer")}
        self.tokenizer = Tokenizer.from_file(str(files["tokenizer.json"]))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(length=MAX_TOKENS, pad_id=0, pad_token="<pad>")

    def __call__(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the token IDs and the mask, both int64 ``[B, 512]`` on the CPU."""
        # A bare string would become one prompt per character.
        valid = isinstance(prompts, (list, tuple)) and all(isinstance(p, str) for p in prompts)
        if not valid or not prompts:
            raise ValueError("expected a non-empty list of strings")
        rows = self.tokenizer.encode_batch([clean_prompt(p) for p in prompts])
        # A typed "<pad>" has ID 0 and mask 1, so the mask cannot be read from the IDs.
        ids = torch.tensor([r.ids for r in rows], device="cpu")
        return ids, torch.tensor([r.attention_mask for r in rows], device="cpu")


class TextStates(NamedTuple):
    states: torch.Tensor  # BF16 [B, 1, 512, C] on the encoder's device, not zeroed at the padding
    mask: torch.Tensor  # int64 [B, 512] on the encoder's device
    token_ids: torch.Tensor  # int64 [B, 512] on the CPU


class TextConditioner(nn.Module):
    """Frozen BF16 UMT5 encoder with its tokenizer.

    An outer autocast, or ``train()`` and ``requires_grad_()`` of a parent, does not change the
    states. An encoder that is not in BF16 is refused.
    """

    def __init__(self, video_root: Path) -> None:
        super().__init__()
        from transformers import UMT5Config, UMT5EncoderModel

        self.tokenizer = PromptTokenizer(video_root)
        weights = load_base_weights(video_root, "text_encoder")
        config = UMT5Config.from_json_file(video_root / "text_encoder" / "config.json")
        with torch.device("meta"):
            self.encoder = UMT5EncoderModel(config).encoder
        state = {k.removeprefix("text_encoder.encoder."): v for k, v in weights.items()}
        state["embed_tokens.weight"] = state.pop("text_encoder.shared.weight")
        self.encoder.load_state_dict(state, assign=True)
        self.encoder.requires_grad_(False)

    @torch.no_grad()
    def _encode(self, token_ids: torch.Tensor, mask: torch.Tensor) -> TextStates:
        dtypes = {p.dtype for p in self.encoder.parameters()}
        if dtypes != {torch.bfloat16}:
            raise ValueError(f"the text encoder must stay in BF16, found {dtypes}")
        self.encoder.eval()  # train() of a parent module switches its dropout on
        device = self.encoder.device
        mask = mask.to(device)
        with torch.autocast(device.type, enabled=False):
            output = self.encoder(input_ids=token_ids.to(device), attention_mask=mask)
        return TextStates(output.last_hidden_state[:, None], mask, token_ids)

    def forward(self, prompts: Sequence[str]) -> TextStates:
        """Encode all prompts in one encoder call."""
        return self._encode(*self.tokenizer(prompts))

    def encode_pair(
        self, prompts: Sequence[str], negatives: Sequence[str]
    ) -> tuple[TextStates, TextStates]:
        """Encode the prompts, then the negative prompts in a second call, as the pipeline does.

        A prompt without a negative one needs ``""``.
        """
        positive, negative = self.tokenizer(prompts), self.tokenizer(negatives)
        if len(prompts) != len(negatives):
            raise ValueError(f"got {len(prompts)} prompts, {len(negatives)} negative prompts")
        return self._encode(*positive), self._encode(*negative)
