# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview text features at the Row 03 sampler boundary (RFC #1114 row 30).

One request per call, without a chat template or padding across CFG branches.
The tokenizer split and hidden-state selection follow SandAI MAGI-2-preview
inference/model/qwen35.py at 073c84f (Apache-2.0).
"""

from dataclasses import dataclass
import json
from pathlib import Path

import torch


@dataclass(frozen=True)
class TextCondition:
    presentation: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    embedding: torch.Tensor

    @property
    def length(self) -> int:
        return self.input_ids.shape[1]


def _presentation(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Expected a non-empty Preview text prompt")
    try:
        obj = json.loads(prompt)
    except json.JSONDecodeError:
        return prompt
    if isinstance(obj, dict) and "global_layer" in obj:
        raise ValueError("Render structured prompts to compact Markdown before encoding")
    return prompt


def _preview_split():
    from tokenizers import Regex, pre_tokenizers

    # Keep the original escaped ranges. Python-decoded code points would also
    # change splits around uppercase Latin letters in the Preview prompts.
    pattern = Regex(
        r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
    )
    return pre_tokenizers.Split(pattern, behavior="isolated")


class PreviewTextEncoder:
    """Load only the local Preview text_encoder component, once for both branches."""

    def __init__(self, path: Path, *, device: str = "cuda"):
        from tokenizers import pre_tokenizers
        from transformers import AutoTokenizer, Qwen3_5TextModel

        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="right"
        )
        backend = self.tokenizer.backend_tokenizer
        backend.pre_tokenizer = pre_tokenizers.Sequence([_preview_split(), backend.pre_tokenizer])
        self.model = Qwen3_5TextModel.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16
        )
        if self.model.config.hidden_size != 5120 or self.model.config.num_hidden_layers != 64:
            raise ValueError("Expected the Preview Qwen3.5 text configuration")
        self.model.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def encode(self, prompt: str) -> TextCondition:
        text = _presentation(prompt)
        encoded = self.tokenizer(
            [text], padding="longest", truncation=True, max_length=7000, return_tensors="pt"
        )
        ids, mask = encoded["input_ids"], encoded["attention_mask"]
        if not ids.numel() or ids.shape != mask.shape or not mask.all():
            raise ValueError("Expected a single unpadded Preview text sequence")
        device = next(self.model.parameters()).device
        # Row 03 selects hidden_states[-3]. Retain just that decoder output
        # instead of the full 65-state history for a 7,000-token prompt.
        selected = []

        def capture(_layer, _inputs, output):
            selected.append(output)

        with self.model.layers[-3].register_forward_hook(capture):
            self.model(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                output_hidden_states=False,
                return_dict=True,
            )
        (hidden,) = selected
        hidden = hidden.contiguous()
        if hidden.shape != (*ids.shape, 5120) or hidden.dtype != torch.bfloat16:
            raise ValueError("Unexpected Preview text feature layout or dtype")
        if not torch.isfinite(hidden).all():
            raise ValueError("Non-finite Preview text features")
        return TextCondition(text, ids, mask, hidden)

    def conditioning(self, positive: str, negative: str) -> dict[str, torch.Tensor]:
        """Keyword arguments for prepare_model_input, without CFG concatenation."""
        return {
            "txt_feat": self.encode(positive).embedding,
            "null_txt_feat": self.encode(negative).embedding,
        }
