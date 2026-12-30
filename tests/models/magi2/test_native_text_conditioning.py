# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Preview positive/negative conditioning and Row 30 calibration checks."""

from dataclasses import replace
from copy import deepcopy

import pytest
import torch

from rl_engine.models.magi2.native_text_conditioning import PreviewTextEncoder, TextCondition
from rl_engine.models.magi2.official_fixtures import compute_tensor_limit
from tools.validation.models.magi2_text import CALIBRATION, REQUESTS, grade


class TextModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(3))
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, *, input_ids, attention_mask, output_hidden_states, return_dict):
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        assert not output_hidden_states and return_dict and not torch.is_grad_enabled()
        hidden = input_ids.unsqueeze(-1).expand(-1, -1, 5120).bfloat16()
        for layer in self.layers:
            hidden = layer(hidden) + 1
        return hidden


def encoder():
    def tokenize(texts, **kw):
        assert kw == dict(return_tensors="pt", padding="longest", max_length=7000, truncation=True)
        assert len(texts) == 1
        ids = torch.tensor([[ord(c) for c in texts[0]]])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    enc = object.__new__(PreviewTextEncoder)
    enc.model = TextModel()
    enc.tokenizer = tokenize
    return enc


def test_separate_unpadded_sampler_inputs():
    pair = encoder().conditioning(" a\n", "b")
    assert set(pair) == {"txt_feat", "null_txt_feat"}
    for key, text in [("txt_feat", " a\n"), ("null_txt_feat", "b")]:
        value = pair[key]
        assert value.is_contiguous() and value.shape == (1, len(text), 5120)
        assert value[0, :, 0].tolist() == [ord(c) for c in text]


@pytest.mark.parametrize("prompt", ["", None, '{"global_layer": {}}'])
def test_invalid_or_unrendered_prompt(prompt):
    with pytest.raises(ValueError):
        encoder().encode(prompt)


def refs():
    ids = torch.tensor([[1, 2]])
    feature = torch.ones(1, 2, 3, dtype=torch.bfloat16)
    candidate = TextCondition("ok", ids, torch.ones_like(ids), feature)
    released = deepcopy(vars(candidate))
    fp32 = dict(released, embedding=feature.float() + 0.01)
    limit = compute_tensor_limit(
        "text", [(key, feature, feature.float() + i / 1024) for i, key in enumerate(CALIBRATION, 1)]
    )
    return candidate, released, fp32, limit


def test_frozen_calibration_and_held_out_requests():
    assert len(set(CALIBRATION.values())) == 6
    assert all(REQUESTS[k] not in CALIBRATION.values() for k in ("held_positive", "held_negative"))
    candidate, bf, fp, limit = refs()
    assert limit.rel_l2_limit > 0
    assert grade(candidate, bf, fp, limit)["equal_bits"]
    candidate.embedding[0, 0, 0] += 1 / 128
    result = grade(candidate, bf, fp, limit)
    assert not result["equal_bits"]
    assert 0 < result["relative_l2"] <= limit.rel_l2_limit


def test_hook_removed_after_forward_error(monkeypatch):
    enc = encoder()
    layer = enc.model.layers[-3]

    def fail(_x):
        assert len(layer._forward_hooks) == 1
        raise RuntimeError("decoder failure")

    monkeypatch.setattr(enc.model.layers[-1], "forward", fail)
    with pytest.raises(RuntimeError, match="decoder failure"):
        enc.encode("prompt")
    assert not layer._forward_hooks


@pytest.mark.parametrize(
    "change",
    [
        dict(presentation="ok "),
        dict(input_ids=torch.tensor([[2, 1]])),
        dict(input_ids=torch.tensor([[1]])),
        dict(attention_mask=torch.tensor([[0, 1]])),
        dict(embedding=torch.zeros(1, 2, 3, dtype=torch.bfloat16)),
        dict(embedding=torch.full((1, 2, 3), float("nan"), dtype=torch.bfloat16)),
    ],
)
def test_bad_candidate(change):
    candidate, *args = refs()
    with pytest.raises(ValueError):
        grade(replace(candidate, **change), *args)


def test_invalid_limit():
    candidate, bf, fp, limit = refs()
    with pytest.raises(ValueError, match="calibration"):
        grade(candidate, bf, fp, replace(limit, valid=False, reason="unqualified"))


def test_preview_preserves_the_pinned_tokenizer_split():
    pytest.importorskip("tokenizers")
    from rl_engine.models.magi2.native_text_conditioning import _preview_split

    chunks = _preview_split().pre_tokenize_str(CALIBRATION["spacing"])
    assert [text for text, _ in chunks] == ["  ", "A", " close-up.\n", "T", "wo quick cuts!  "]
