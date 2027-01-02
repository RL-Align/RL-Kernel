# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Preview positive/negative conditioning and Row 30 calibration checks."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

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
    from rl_engine.models.magi2.official_fixtures_runner import (
        DEFAULT_NEGATIVE_PROMPT,
        DEFAULT_PROMPTS,
    )

    digest = hashlib.sha256(json.dumps(REQUESTS, sort_keys=True).encode()).hexdigest()
    assert digest == "9101ebaedcaaf3451941e2405deb4f9cb6de6e9db64a27b6d4fc2c370f0333e7"
    assert REQUESTS == {
        **CALIBRATION,
        "held_positive": DEFAULT_PROMPTS[42],
        "held_negative": DEFAULT_NEGATIVE_PROMPT,
    }
    assert CALIBRATION["fox"] == DEFAULT_PROMPTS[17]
    assert len(set(CALIBRATION.values())) == 6
    assert all(REQUESTS[k] not in CALIBRATION.values() for k in ("held_positive", "held_negative"))
    candidate, bf, fp, limit = refs()
    assert limit.rel_l2_limit > 0
    assert grade(candidate, bf, fp, limit)["equal_bits"]
    candidate.embedding[0, 0, 0] += 1 / 128
    result = grade(candidate, bf, fp, limit)
    assert not result["equal_bits"]
    assert result["relative_l2"] == pytest.approx((1 / 128) / 6**0.5)
    assert result["max_over_rms"] == pytest.approx(1 / 128)
    assert result["relative_l2"] <= limit.rel_l2_limit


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


@pytest.mark.parametrize("calls", [0, 2])
def test_capture_rejects_missing_or_repeated_model_calls(tmp_path, monkeypatch, calls):
    from types import SimpleNamespace

    from tools.validation.models import magi2_text

    class Encoder:
        def __init__(self, path, *, device, precision, skip_layer):
            self.text_model = TextModel().eval().to(precision)
            self.skip_layer = skip_layer

        def encode(self, prompt):
            ids = torch.ones(1, 2, dtype=torch.long)
            with torch.inference_mode():
                for _ in range(calls):
                    self.text_model(
                        input_ids=ids,
                        attention_mask=ids,
                        output_hidden_states=False,
                        return_dict=True,
                    )
            return torch.ones(1, 2, 5120, dtype=torch.bfloat16)

    source = tmp_path / "encoder.py"
    source.write_bytes(b"")
    monkeypatch.setattr(magi2_text, "OFFICIAL_SHA", hashlib.sha256(b"").hexdigest())
    monkeypatch.setattr(magi2_text.runpy, "run_path", lambda _: {"Qwen35TextEncoder": Encoder})
    args = SimpleNamespace(official=source, model=tmp_path, precision="bf16", out=tmp_path)
    with pytest.raises(ValueError, match="Bad reference|Expected one Preview"):
        magi2_text.capture(args)
    assert not (tmp_path / "bf16.pt").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA token tensors")
def test_grade_cuda_tokens_against_cpu_capture():
    candidate, *args = refs()
    device_candidate = replace(
        candidate,
        input_ids=candidate.input_ids.cuda(),
        attention_mask=candidate.attention_mask.cuda(),
        embedding=candidate.embedding.cuda(),
    )
    assert grade(device_candidate, *args) == grade(candidate, *args)
    with pytest.raises(ValueError, match="attention_mask"):
        grade(
            replace(
                device_candidate, attention_mask=torch.zeros_like(device_candidate.attention_mask)
            ),
            *args,
        )


def test_grade_strided_features_and_signed_zero():
    candidate, bf, fp, limit = refs()
    features = torch.ones(1, 2, 6, dtype=torch.bfloat16)[..., ::2]
    features[0, 0, 0] = 0.0
    bf["embedding"][0, 0, 0] = 0.0
    strided = replace(candidate, embedding=features)
    assert features.stride(-1) == 2
    assert grade(strided, bf, fp, limit)["equal_bits"]
    features[0, 0, 0] = -0.0
    assert not grade(strided, bf, fp, limit)["equal_bits"]
