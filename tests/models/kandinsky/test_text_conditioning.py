# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU/GPU synthetic tests for the pinned Kandinsky text-conditioning contract."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.text_conditioning import (
    _CLIP_MAX_LENGTH,
    _DEFAULT_NEGATIVE_PROMPT,
    _PROMPT_TEMPLATE,
    _QWEN_CROP_START,
    CLIP_MAX_LENGTH,
    DEFAULT_MAX_SEQUENCE_LENGTH,
    DEFAULT_NEGATIVE_PROMPT,
    PROMPT_TEMPLATE,
    QWEN_CROP_START,
    TextConditioningError,
    TextConditioningOutput,
    encode_prompt_branch,
    encode_text_conditioning,
)

_CONTRACT = load_contract()


def _ws1_tol(
    judgment: str = "forward_accuracy",
    op_class: str = "elementwise",
    dtype: torch.dtype = torch.float32,
) -> dict[str, float]:
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    return {"atol": spec.atol, "rtol": spec.rtol}


EMBED_TOL = _ws1_tol()

_EXPECTED_PROMPT_TEMPLATE = "\n".join(
    [
        "<|im_start|>system\nYou are a promt engineer. Describe the video in detail.",
        "Describe how the camera moves or shakes, describe the zoom and view angle, "
        "whether it follows the objects.",
        "Describe the location of the video, main characters or objects and their action.",
        "Describe the dynamism of the video and presented actions.",
        "Name the visual style of the video: whether it is a professional footage, "
        "user generated content, some kind of animation, video game or scren content.",
        "Describe the visual effects, postprocessing and transitions if they are "
        "presented in the video.",
        "Pay attention to the order of key actions shown in the scene.<|im_end|>",
        "<|im_start|>user\n{}<|im_end|>",
    ]
)
_EXPECTED_DEFAULT_NEGATIVE_PROMPT = (
    "Static, 2D cartoon, cartoon, 2d animation, paintings, images, "
    "worst quality, low quality, ugly, deformed, walking backwards"
)
_PAD_ID = 0
_CLIP_BOS_ID = 250
_CLIP_EOS_ID = 251
_VOCAB_SIZE = 300


class _Batch(dict):
    """Minimal ``BatchEncoding`` stand-in supporting ``.to(device)`` and key access."""

    def to(self, device: torch.device | str) -> _Batch:
        return _Batch(
            {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in self.items()
            }
        )


def _char_ids(text: str, max_length: int, *, offset: int = 1) -> tuple[list[int], int]:
    raw = [((ord(character) % 240) + offset) for character in text][:max_length]
    length = len(raw)
    return raw + [_PAD_ID] * (max_length - length), length


class _FakeQwenTokenizer:
    def __init__(self, *, padded_mask: bool = True, padding_side: str = "right") -> None:
        self.padded_mask = padded_mask
        self.padding_side = padding_side
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        *,
        text: list[str],
        images: Any = None,
        videos: Any = None,
        max_length: int,
        truncation: bool,
        return_tensors: str,
        padding: str,
    ) -> _Batch:
        self.calls.append(
            {
                "text": list(text),
                "images": images,
                "videos": videos,
                "max_length": max_length,
                "truncation": truncation,
                "return_tensors": return_tensors,
                "padding": padding,
            }
        )
        ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []
        for item in text:
            ids, length = _char_ids(item, max_length)
            ids_batch.append(ids)
            if self.padded_mask:
                mask_batch.append([1] * length + [0] * (max_length - length))
            else:
                mask_batch.append([1] * max_length)
        return _Batch(
            input_ids=torch.tensor(ids_batch, dtype=torch.long),
            attention_mask=torch.tensor(mask_batch, dtype=torch.long),
        )


class _FakeClipTokenizer:
    def __init__(self, *, padding_side: str = "right") -> None:
        self.padding_side = padding_side
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        prompt: list[str],
        *,
        max_length: int,
        truncation: bool,
        add_special_tokens: bool,
        padding: str,
        return_tensors: str,
    ) -> _Batch:
        self.calls.append(
            {
                "prompt": list(prompt),
                "max_length": max_length,
                "truncation": truncation,
                "add_special_tokens": add_special_tokens,
                "padding": padding,
                "return_tensors": return_tensors,
            }
        )
        ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []
        for item in prompt:
            raw_ids = [((ord(character) % 240) + 1) for character in item][: max_length - 2]
            tokens = [_CLIP_BOS_ID, *raw_ids, _CLIP_EOS_ID][:max_length]
            length = len(tokens)
            ids_batch.append(tokens + [_PAD_ID] * (max_length - length))
            mask_batch.append([1] * length + [0] * (max_length - length))
        return _Batch(
            input_ids=torch.tensor(ids_batch, dtype=torch.long),
            attention_mask=torch.tensor(mask_batch, dtype=torch.long),
        )


class _FakeQwenEncoder(torch.nn.Module):
    def __init__(self, *, seed: int = 0, hidden_size: int = 4) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embedding = torch.nn.Embedding(_VOCAB_SIZE, hidden_size)
        self.mix = torch.nn.Linear(hidden_size, hidden_size)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.randn(_VOCAB_SIZE, hidden_size, generator=generator) * 0.25
            )
            self.mix.weight.copy_(torch.randn(hidden_size, hidden_size, generator=generator) * 0.3)
            self.mix.bias.copy_(torch.randn(hidden_size, generator=generator) * 0.1)
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_dict: bool,
        output_hidden_states: bool,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "input_ids": input_ids.detach().cpu().clone(),
                "attention_mask": attention_mask.detach().cpu().clone(),
                "return_dict": return_dict,
                "output_hidden_states": output_hidden_states,
            }
        )
        first = self.embedding(input_ids)
        mask = attention_mask.to(first.dtype).unsqueeze(-1)
        sequence = input_ids.shape[1]
        positions = torch.arange(sequence, device=input_ids.device, dtype=first.dtype)
        positions = (positions / float(max(sequence, 1))).view(1, sequence, 1)
        mixed = torch.tanh(self.mix(first + positions))
        last = (first + 0.5 * mixed) * mask
        return {"hidden_states": (first * mask, last), "last_hidden_state": last}


class _FakeClipEncoder(torch.nn.Module):
    def __init__(self, *, seed: int = 0, hidden_size: int = 3) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embedding = torch.nn.Embedding(_VOCAB_SIZE, hidden_size)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.randn(_VOCAB_SIZE, hidden_size, generator=generator) * 0.25
            )
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        self.calls.append(
            {
                "input_ids": input_ids.detach().cpu().clone(),
                "attention_mask": (
                    None if attention_mask is None else attention_mask.detach().cpu().clone()
                ),
                "kwargs": dict(kwargs),
            }
        )
        hidden = self.embedding(input_ids)
        if attention_mask is None:
            weights = torch.ones(
                hidden.shape[:2], device=hidden.device, dtype=hidden.dtype
            ).unsqueeze(-1)
        else:
            weights = attention_mask.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return {"pooler_output": pooled}


@dataclass
class _Fakes:
    qwen_tokenizer: Any
    qwen_encoder: Any
    clip_tokenizer: Any
    clip_encoder: Any

    def kwargs(self) -> dict[str, Any]:
        return {
            "qwen_tokenizer": self.qwen_tokenizer,
            "qwen_encoder": self.qwen_encoder,
            "clip_tokenizer": self.clip_tokenizer,
            "clip_encoder": self.clip_encoder,
        }


def _make_fakes(
    *,
    padded_mask: bool = True,
    qwen_padding_side: str = "right",
    clip_padding_side: str = "right",
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> _Fakes:
    return _Fakes(
        qwen_tokenizer=_FakeQwenTokenizer(padded_mask=padded_mask, padding_side=qwen_padding_side),
        qwen_encoder=_FakeQwenEncoder(seed=seed).to(device),
        clip_tokenizer=_FakeClipTokenizer(padding_side=clip_padding_side),
        clip_encoder=_FakeClipEncoder(seed=seed).to(device),
    )


def _call_counts(fakes: _Fakes) -> tuple[int, int, int, int]:
    return (
        len(fakes.qwen_tokenizer.calls),
        len(fakes.qwen_encoder.calls),
        len(fakes.clip_tokenizer.calls),
        len(fakes.clip_encoder.calls),
    )


def _assert_tensors_close(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.dtype == want.dtype
    assert got.device == want.device
    assert got.shape == want.shape
    torch.testing.assert_close(
        got.detach().to(torch.float64),
        want.detach().to(torch.float64),
        **EMBED_TOL,
    )


def _pinned_pipeline_cls():
    pytest.importorskip("transformers")
    pipeline_module = pytest.importorskip(
        "diffusers.pipelines.kandinsky6.pipeline_kandinsky6_ti2va"
    )
    return pipeline_module.Kandinsky6TI2VAPipeline


class _PinnedPipelineStub:
    def __init__(
        self,
        *,
        qwen_tokenizer: Any,
        qwen_encoder: Any,
        clip_tokenizer: Any,
        clip_encoder: Any,
        device: torch.device,
    ) -> None:
        pipeline_cls = _pinned_pipeline_cls()
        self.tokenizer = qwen_tokenizer
        self.text_encoder = qwen_encoder
        self.tokenizer_2 = clip_tokenizer
        self.text_encoder_2 = clip_encoder
        self._execution_device = device
        self._DEFAULT_NEGATIVE_PROMPT = pipeline_cls._DEFAULT_NEGATIVE_PROMPT
        self._get_prompt_embeds = pipeline_cls._get_prompt_embeds


def _resolve_pinned_device(device: Any, encoder: Any) -> torch.device:
    if device is not None:
        return torch.device(device)
    for parameter in encoder.parameters():
        return parameter.device
    return torch.device("cpu")


def _pinned_get_prompt_embeds(
    prompt: Any,
    *,
    qwen_tokenizer: Any,
    qwen_encoder: Any,
    clip_tokenizer: Any,
    clip_encoder: Any,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: Any = None,
):
    pipeline_cls = _pinned_pipeline_cls()
    resolved_device = _resolve_pinned_device(device, qwen_encoder)
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    return pipeline_cls._get_prompt_embeds(
        prompts,
        qwen_tokenizer,
        qwen_encoder,
        clip_tokenizer,
        clip_encoder,
        max_sequence_length,
        resolved_device,
    )


def _pinned_encode_text_conditioning(
    prompt: Any,
    negative_prompt: Any = None,
    *,
    qwen_tokenizer: Any = None,
    qwen_encoder: Any = None,
    clip_tokenizer: Any = None,
    clip_encoder: Any = None,
    do_classifier_free_guidance: bool = True,
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: Any = None,
    dtype: torch.dtype | None = None,
    prompt_embeds: torch.Tensor | None = None,
    pooled_prompt_embeds: torch.Tensor | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    negative_pooled_prompt_embeds: torch.Tensor | None = None,
    negative_prompt_attention_mask: torch.Tensor | None = None,
):
    pipeline_cls = _pinned_pipeline_cls()
    resolved_device = _resolve_pinned_device(device, qwen_encoder)
    stub = _PinnedPipelineStub(
        qwen_tokenizer=qwen_tokenizer,
        qwen_encoder=qwen_encoder,
        clip_tokenizer=clip_tokenizer,
        clip_encoder=clip_encoder,
        device=resolved_device,
    )
    return pipeline_cls.encode_prompt(
        stub,
        prompt,
        negative_prompt,
        do_classifier_free_guidance=do_classifier_free_guidance,
        num_videos_per_prompt=num_videos_per_prompt,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        negative_prompt_embeds=negative_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        negative_prompt_attention_mask=negative_prompt_attention_mask,
        max_sequence_length=max_sequence_length,
        device=resolved_device,
        dtype=dtype,
    )


def _assert_outputs_equal(
    native: TextConditioningOutput,
    pinned: tuple[Any, ...],
    *,
    expect_tokens: bool | None = None,
) -> None:
    del expect_tokens
    got_tuple = native.as_encode_prompt_tuple()
    assert len(got_tuple) == len(pinned) == 6
    for got_item, want_item in zip(got_tuple, pinned, strict=True):
        if got_item is None or want_item is None:
            assert got_item is None and want_item is None
        elif got_item.is_floating_point():
            _assert_tensors_close(got_item, want_item)
        else:
            assert torch.equal(got_item, want_item)


def _encode_pair(
    prompt: Any,
    negative_prompt: Any = None,
    *,
    padded_mask: bool = True,
    seed: int = 0,
    **kwargs: Any,
) -> tuple[TextConditioningOutput, tuple[Any, ...], _Fakes, _Fakes]:
    native_fakes = _make_fakes(padded_mask=padded_mask, seed=seed)
    reference_fakes = _make_fakes(padded_mask=padded_mask, seed=seed)
    native = encode_text_conditioning(prompt, negative_prompt, **native_fakes.kwargs(), **kwargs)
    reference = _pinned_encode_text_conditioning(
        prompt, negative_prompt, **reference_fakes.kwargs(), **kwargs
    )
    return native, reference, native_fakes, reference_fakes


def test_pinned_constants_match_pipeline():
    assert PROMPT_TEMPLATE == _EXPECTED_PROMPT_TEMPLATE
    assert DEFAULT_NEGATIVE_PROMPT == _EXPECTED_DEFAULT_NEGATIVE_PROMPT
    assert QWEN_CROP_START == 129
    assert CLIP_MAX_LENGTH == 77
    assert _PROMPT_TEMPLATE == PROMPT_TEMPLATE
    assert _DEFAULT_NEGATIVE_PROMPT == DEFAULT_NEGATIVE_PROMPT
    assert _QWEN_CROP_START == QWEN_CROP_START
    assert _CLIP_MAX_LENGTH == CLIP_MAX_LENGTH


def test_padded_batch_native_matches_reference_and_records_tokens():
    prompts = ["a red cat running", "a blue dog jumping over a fence"]
    negative_prompt = ["ugly, blurry", "low quality, deformed"]
    native, reference, native_fakes, reference_fakes = _encode_pair(
        prompts, negative_prompt, seed=7
    )
    _assert_outputs_equal(native, reference)

    assert native.positive.prompts == tuple(prompts)
    assert native.negative is not None
    assert native.negative.prompts == tuple(negative_prompt)
    assert native.max_sequence_length == 1024
    max_length = 1024 + QWEN_CROP_START
    assert tuple(native.positive.qwen_input_ids.shape) == (2, max_length)
    assert tuple(native.positive.qwen_attention_mask.shape) == (2, max_length)
    assert tuple(native.positive.prompt_embeds.shape) == (2, 1024, 4)
    assert tuple(native.positive.prompt_attention_mask.shape) == (2, 1024)
    assert tuple(native.positive.clip_input_ids.shape) == (2, CLIP_MAX_LENGTH)
    assert tuple(native.positive.clip_attention_mask.shape) == (2, CLIP_MAX_LENGTH)
    assert tuple(native.positive.pooled_prompt_embeds.shape) == (2, 3)
    assert native.positive.qwen_input_ids.dtype == torch.long
    assert native.positive.clip_input_ids.dtype == torch.long
    assert native.positive.prompt_attention_mask.dtype == torch.bool

    assert native_fakes.qwen_tokenizer.calls[0] == {
        "text": [PROMPT_TEMPLATE.format(item) for item in prompts],
        "images": None,
        "videos": None,
        "max_length": max_length,
        "truncation": True,
        "return_tensors": "pt",
        "padding": "max_length",
    }
    assert native_fakes.qwen_tokenizer.calls[1]["text"] == [
        PROMPT_TEMPLATE.format(item) for item in negative_prompt
    ]
    assert native_fakes.clip_tokenizer.calls[0] == {
        "prompt": list(prompts),
        "max_length": CLIP_MAX_LENGTH,
        "truncation": True,
        "add_special_tokens": True,
        "padding": "max_length",
        "return_tensors": "pt",
    }
    assert native_fakes.clip_tokenizer.calls[1]["prompt"] == list(negative_prompt)

    qwen_calls = native_fakes.qwen_encoder.calls
    assert len(qwen_calls) == 2
    for call, branch in zip(qwen_calls, (native.positive, native.negative), strict=True):
        assert torch.equal(call["input_ids"], branch.qwen_input_ids.cpu())
        assert torch.equal(call["attention_mask"], branch.qwen_attention_mask.cpu())
        assert call["return_dict"] is True
        assert call["output_hidden_states"] is True
    clip_calls = native_fakes.clip_encoder.calls
    assert len(clip_calls) == 2
    for call, branch in zip(clip_calls, (native.positive, native.negative), strict=True):
        assert torch.equal(call["input_ids"], branch.clip_input_ids.cpu())
        assert torch.equal(call["attention_mask"], branch.clip_attention_mask.cpu())
        assert call["kwargs"] == {}

    # The template (plus prompt) is shorter than the padded max length, so padded
    # prompts must carry a cropped boolean mask with zeros.
    expected_mask = native.positive.qwen_attention_mask[:, QWEN_CROP_START:].to(torch.bool)
    assert not bool(expected_mask.all())
    assert torch.equal(native.positive.prompt_attention_mask, expected_mask)
    valid_lengths = [int(native.positive.qwen_attention_mask[i].sum()) for i in range(2)]
    assert valid_lengths == [len(PROMPT_TEMPLATE.format(item)) for item in prompts]
    for row in range(2):
        padded = native.positive.qwen_input_ids[row, valid_lengths[row]]
        assert padded.item() == _PAD_ID
        assert not bool(native.positive.qwen_input_ids[row, valid_lengths[row] :].ne(_PAD_ID).any())
    assert not torch.equal(native.positive.qwen_input_ids[0], native.positive.qwen_input_ids[1])

    encode_tuple = native.as_encode_prompt_tuple()
    assert encode_tuple[0] is native.positive.prompt_embeds
    assert encode_tuple[1] is native.positive.pooled_prompt_embeds
    assert encode_tuple[2] is native.positive.prompt_attention_mask
    assert encode_tuple[3] is native.negative.prompt_embeds
    assert encode_tuple[4] is native.negative.pooled_prompt_embeds
    assert encode_tuple[5] is native.negative.prompt_attention_mask
    _assert_outputs_equal(native, reference)


def test_unpadded_all_true_mask_returns_none():
    prompts = ["hello world", "goodbye"]
    native, reference, _, _ = _encode_pair(prompts, ["neg a", "neg b"], padded_mask=False, seed=3)
    _assert_outputs_equal(native, reference)
    assert native.positive.prompt_attention_mask is None
    assert native.negative is not None
    assert native.negative.prompt_attention_mask is None
    assert bool(native.positive.qwen_attention_mask.all())
    assert bool(native.positive.prompt_input_ids.eq(_PAD_ID).any())
    encode_tuple = native.as_encode_prompt_tuple()
    assert encode_tuple[2] is None
    assert encode_tuple[5] is None


@pytest.mark.parametrize("negative_prompt", [None, "", []])
def test_default_negative_prompt_substitution(negative_prompt):
    prompts = ["first prompt", "second prompt"]
    native, reference, native_fakes, _ = _encode_pair(prompts, negative_prompt, seed=5)
    _assert_outputs_equal(native, reference)
    assert native.negative is not None
    expected = (DEFAULT_NEGATIVE_PROMPT, DEFAULT_NEGATIVE_PROMPT)
    assert native.negative.prompts == expected
    assert len(native_fakes.qwen_tokenizer.calls) == 2
    assert (
        native_fakes.qwen_tokenizer.calls[1]["text"]
        == [PROMPT_TEMPLATE.format(DEFAULT_NEGATIVE_PROMPT)] * 2
    )
    assert native_fakes.clip_tokenizer.calls[1]["prompt"] == [DEFAULT_NEGATIVE_PROMPT] * 2
    assert torch.equal(native.negative.qwen_input_ids[0], native.negative.qwen_input_ids[1])
    assert not torch.equal(native.negative.qwen_input_ids[0], native.positive.qwen_input_ids[0])


class _ProcessorShapedTokenizer:
    def __init__(self, inner: _FakeQwenTokenizer) -> None:
        self.tokenizer = inner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.tokenizer(*args, **kwargs)


def test_padding_side_is_recorded_and_non_right_qwen_padding_is_rejected():
    fakes = _make_fakes(seed=1)
    native = encode_prompt_branch(["a prompt"], **fakes.kwargs())
    assert native.qwen_padding_side == "right"
    assert native.clip_padding_side == "right"

    left_fakes = _make_fakes(seed=1, qwen_padding_side="left")
    with pytest.raises(TextConditioningError, match="right padding"):
        encode_text_conditioning(["a prompt"], **left_fakes.kwargs())
    assert _call_counts(left_fakes) == (0, 0, 0, 0)

    bad_side_fakes = _make_fakes(seed=1, qwen_padding_side="middle")
    with pytest.raises(TextConditioningError, match="'left' or 'right'"):
        encode_prompt_branch(["a prompt"], **bad_side_fakes.kwargs())

    # Real Qwen2.5-VL exposes the setting on processor.tokenizer, not on the processor.
    processor = _ProcessorShapedTokenizer(_FakeQwenTokenizer(padding_side="right"))
    shaped = encode_text_conditioning(
        ["a prompt"],
        qwen_tokenizer=processor,
        qwen_encoder=fakes.qwen_encoder,
        clip_tokenizer=fakes.clip_tokenizer,
        clip_encoder=fakes.clip_encoder,
    )
    assert shaped.positive.qwen_padding_side == "right"
    assert shaped.positive.clip_padding_side == "right"

    left_processor = _ProcessorShapedTokenizer(_FakeQwenTokenizer(padding_side="left"))
    with pytest.raises(TextConditioningError, match="right padding"):
        encode_text_conditioning(
            ["a prompt"],
            qwen_tokenizer=left_processor,
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )

    unknown_processor = _ProcessorShapedTokenizer(_FakeQwenTokenizer(padding_side=None))
    with pytest.raises(TextConditioningError, match="must be known"):
        encode_text_conditioning(
            ["a prompt"],
            qwen_tokenizer=unknown_processor,
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )

    left_clip = encode_prompt_branch(
        ["a prompt"], **_make_fakes(seed=1, clip_padding_side="left").kwargs()
    )
    assert left_clip.clip_padding_side == "left"


def test_list_with_empty_string_negative_prompt_is_not_replaced():
    prompts = ["first prompt", "second prompt"]
    for negative_prompt, expected in (([""], ("", "")), (["", "neg prompt"], ("", "neg prompt"))):
        native, reference, native_fakes, _ = _encode_pair(prompts, negative_prompt, seed=6)
        _assert_outputs_equal(native, reference)
        assert native.negative is not None
        assert native.negative.prompts == expected
        assert native_fakes.qwen_tokenizer.calls[1]["text"] == [
            PROMPT_TEMPLATE.format(item) for item in expected
        ]
        assert native_fakes.clip_tokenizer.calls[1]["prompt"] == list(expected)
        assert DEFAULT_NEGATIVE_PROMPT not in native.negative.prompts


def test_negative_prompt_broadcast_and_ordering():
    prompts = ["first prompt", "second prompt", "third prompt"]
    for negative_prompt in ("single negative", ["single negative"]):
        native, reference, _, _ = _encode_pair(prompts, negative_prompt, seed=11)
        _assert_outputs_equal(native, reference)
        assert native.negative is not None
        assert native.negative.prompts == ("single negative",) * 3
        assert torch.equal(native.negative.qwen_input_ids[0], native.negative.qwen_input_ids[1])
        assert torch.equal(native.negative.qwen_input_ids[1], native.negative.qwen_input_ids[2])

    negatives = ["negative zero", "negative one", "negative two"]
    native, reference, native_fakes, _ = _encode_pair(prompts, negatives, seed=13)
    _assert_outputs_equal(native, reference)
    assert native.negative is not None
    assert native.negative.prompts == tuple(negatives)
    assert native_fakes.clip_tokenizer.calls[1]["prompt"] == negatives

    for index in range(3):
        single_positive = encode_prompt_branch([prompts[index]], **native_fakes.kwargs())
        single_negative = encode_prompt_branch([negatives[index]], **native_fakes.kwargs())
        assert torch.equal(native.positive.qwen_input_ids[index], single_positive.qwen_input_ids[0])
        assert torch.equal(native.negative.qwen_input_ids[index], single_negative.qwen_input_ids[0])
        _assert_tensors_close(
            native.positive.prompt_embeds[index], single_positive.prompt_embeds[0]
        )
        _assert_tensors_close(
            native.negative.prompt_embeds[index], single_negative.prompt_embeds[0]
        )
        _assert_tensors_close(
            native.positive.pooled_prompt_embeds[index],
            single_positive.pooled_prompt_embeds[0],
        )
        _assert_tensors_close(
            native.negative.pooled_prompt_embeds[index],
            single_negative.pooled_prompt_embeds[0],
        )

    reversed_prompts = list(reversed(prompts))
    reversed_negatives = list(reversed(negatives))
    reversed_output, _, _, _ = _encode_pair(reversed_prompts, reversed_negatives, seed=13)
    assert torch.equal(
        reversed_output.positive.qwen_input_ids, native.positive.qwen_input_ids.flip(0)
    )
    assert torch.equal(
        reversed_output.negative.qwen_input_ids, native.negative.qwen_input_ids.flip(0)
    )
    _assert_tensors_close(
        reversed_output.positive.prompt_embeds, native.positive.prompt_embeds.flip(0)
    )


def test_cfg_toggle_ignores_negative_prompt_and_skips_negative_encoding():
    prompts = ["a cat"]
    native_fakes = _make_fakes(seed=0)
    reference_fakes = _make_fakes(seed=0)
    native = encode_text_conditioning(
        prompts,
        ["ignored negative"],
        do_classifier_free_guidance=False,
        **native_fakes.kwargs(),
    )
    reference = _pinned_encode_text_conditioning(
        prompts,
        ["ignored negative"],
        do_classifier_free_guidance=False,
        **reference_fakes.kwargs(),
    )
    _assert_outputs_equal(native, reference)
    assert native.do_classifier_free_guidance is False
    assert native.negative is None
    assert native.as_encode_prompt_tuple()[3:] == (None, None, None)
    assert _call_counts(native_fakes) == (1, 1, 1, 1)
    assert _call_counts(reference_fakes) == (1, 1, 1, 1)

    cfg_native, _, _, _ = _encode_pair(prompts, ["ignored negative"], seed=0)
    assert torch.equal(native.positive.qwen_input_ids, cfg_native.positive.qwen_input_ids)
    _assert_tensors_close(native.positive.prompt_embeds, cfg_native.positive.prompt_embeds)


def test_num_videos_per_prompt_repeat_interleave():
    prompts = ["alpha", "beta"]
    negatives = ["gamma", "delta"]
    native, reference, _, _ = _encode_pair(prompts, negatives, num_videos_per_prompt=3, seed=17)
    _assert_outputs_equal(native, reference)
    assert native.num_videos_per_prompt == 3
    assert native.positive.prompts == ("alpha", "alpha", "alpha", "beta", "beta", "beta")
    assert native.negative.prompts == (
        "gamma",
        "gamma",
        "gamma",
        "delta",
        "delta",
        "delta",
    )
    for branch in (native.positive, native.negative):
        assert branch.prompt_embeds.shape[0] == 6
        assert branch.pooled_prompt_embeds.shape[0] == 6
        assert branch.qwen_input_ids.shape[0] == 6
        assert branch.qwen_attention_mask.shape[0] == 6
        assert branch.clip_input_ids.shape[0] == 6
        assert branch.prompt_attention_mask is not None
        assert branch.prompt_attention_mask.shape[0] == 6
        for start in (0, 3):
            for offset in (1, 2):
                assert torch.equal(
                    branch.qwen_input_ids[start],
                    branch.qwen_input_ids[start + offset],
                )
                assert torch.equal(
                    branch.clip_input_ids[start],
                    branch.clip_input_ids[start + offset],
                )
                _assert_tensors_close(
                    branch.prompt_embeds[start],
                    branch.prompt_embeds[start + offset],
                )
                _assert_tensors_close(
                    branch.pooled_prompt_embeds[start],
                    branch.pooled_prompt_embeds[start + offset],
                )
                assert torch.equal(
                    branch.prompt_attention_mask[start],
                    branch.prompt_attention_mask[start + offset],
                )
        assert not torch.equal(branch.qwen_input_ids[0], branch.qwen_input_ids[3])
    assert native.as_encode_prompt_tuple()[0].shape[0] == 6
    assert native.as_encode_prompt_tuple()[3].shape[0] == 6

    unpadded, _, _, _ = _encode_pair(
        prompts, negatives, padded_mask=False, num_videos_per_prompt=2, seed=17
    )
    assert unpadded.positive.prompt_attention_mask is None
    assert unpadded.negative is not None
    assert unpadded.negative.prompt_attention_mask is None


def test_dtype_and_device_casting():
    prompts = ["cast me"]
    negative_prompt = "bad"
    native, reference, native_fakes, _ = _encode_pair(
        prompts,
        negative_prompt,
        device=torch.device("cpu"),
        dtype=torch.float64,
        seed=19,
    )
    _assert_outputs_equal(native, reference)
    for branch in (native.positive, native.negative):
        assert branch.prompt_embeds.dtype == torch.float64
        assert branch.pooled_prompt_embeds.dtype == torch.float64
        assert branch.qwen_input_ids.dtype == torch.long
        assert branch.clip_input_ids.dtype == torch.long
        assert branch.prompt_attention_mask is not None
        assert branch.prompt_attention_mask.dtype == torch.bool
        assert branch.prompt_embeds.device == torch.device("cpu")
        assert branch.pooled_prompt_embeds.device == torch.device("cpu")
    assert native_fakes.qwen_encoder.calls[0]["input_ids"].device == torch.device("cpu")

    default_native, default_reference, _, _ = _encode_pair(
        prompts, negative_prompt, device="cpu", dtype=None, seed=19
    )
    _assert_outputs_equal(default_native, default_reference)
    assert default_native.positive.prompt_embeds.dtype == torch.float32
    assert default_native.positive.pooled_prompt_embeds.dtype == torch.float32


def test_passthrough_embeddings_and_previous_outputs():
    prompts = ["positive one", "positive two"]
    negatives = ["negative one", "negative two"]
    base_native, base_reference, _, _ = _encode_pair(prompts, negatives, seed=23)
    _assert_outputs_equal(base_native, base_reference)
    (
        prompt_embeds,
        pooled_prompt_embeds,
        prompt_attention_mask,
        negative_prompt_embeds,
        negative_pooled_prompt_embeds,
        negative_prompt_attention_mask,
    ) = base_native.as_encode_prompt_tuple()

    native_fakes = _make_fakes(seed=99)
    reference_fakes = _make_fakes(seed=99)
    passthrough_kwargs = {
        "do_classifier_free_guidance": True,
        "num_videos_per_prompt": 2,
        "dtype": torch.float64,
        "prompt_embeds": prompt_embeds,
        "pooled_prompt_embeds": pooled_prompt_embeds,
        "prompt_attention_mask": prompt_attention_mask,
        "negative_prompt_embeds": negative_prompt_embeds,
        "negative_pooled_prompt_embeds": negative_pooled_prompt_embeds,
        "negative_prompt_attention_mask": negative_prompt_attention_mask,
    }
    native = encode_text_conditioning(
        prompts, negatives, **native_fakes.kwargs(), **passthrough_kwargs
    )
    reference = _pinned_encode_text_conditioning(
        prompts, negatives, **reference_fakes.kwargs(), **passthrough_kwargs
    )
    _assert_outputs_equal(native, reference)
    assert _call_counts(native_fakes) == (0, 0, 0, 0)
    assert _call_counts(reference_fakes) == (0, 0, 0, 0)
    assert native.positive.prompts == (
        "positive one",
        "positive one",
        "positive two",
        "positive two",
    )
    assert native.negative.prompts == (
        "negative one",
        "negative one",
        "negative two",
        "negative two",
    )
    assert native.positive.prompt_embeds.dtype == torch.float64
    assert native.positive.pooled_prompt_embeds.dtype == torch.float64
    assert torch.equal(
        native.positive.prompt_embeds[0:2].to(torch.float32), prompt_embeds[0:1].expand(2, -1, -1)
    )
    assert torch.equal(
        native.positive.prompt_embeds[2:4].to(torch.float32), prompt_embeds[1:2].expand(2, -1, -1)
    )
    assert torch.equal(
        native.positive.prompt_attention_mask[0:2], prompt_attention_mask[0:1].expand(2, -1)
    )
    assert native.as_encode_prompt_tuple()[3].shape[0] == 4


def test_passthrough_one_side_still_encodes_other():
    prompts = ["positive"]
    native_fakes = _make_fakes(seed=29)
    reference_fakes = _make_fakes(seed=29)
    base = encode_text_conditioning(prompts, "base negative", **native_fakes.kwargs())
    passthrough = {
        "prompt_embeds": base.positive.prompt_embeds,
        "pooled_prompt_embeds": base.positive.pooled_prompt_embeds,
        "prompt_attention_mask": base.positive.prompt_attention_mask,
    }
    native_fakes = _make_fakes(seed=31)
    reference_fakes = _make_fakes(seed=31)
    native = encode_text_conditioning(prompts, None, **native_fakes.kwargs(), **passthrough)
    reference = _pinned_encode_text_conditioning(
        prompts, None, **reference_fakes.kwargs(), **passthrough
    )
    _assert_outputs_equal(native, reference)
    assert native.negative is not None
    assert native.negative.prompts == (DEFAULT_NEGATIVE_PROMPT,)
    # Positive was passed through; only the default negative branch was encoded.
    assert _call_counts(native_fakes) == (1, 1, 1, 1)
    assert native.positive.qwen_input_ids is None
    assert native.positive.qwen_attention_mask is None
    assert native.positive.clip_input_ids is None
    assert native.positive.clip_attention_mask is None
    assert native.positive.prompt_input_ids is None
    assert native.negative.qwen_input_ids is not None


def test_validation_rejects_malformed_inputs():
    fakes = _make_fakes(seed=0)
    with pytest.raises(TextConditioningError, match="string or a sequence"):
        encode_text_conditioning(None, **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="at least one prompt"):
        encode_text_conditioning([], **fakes.kwargs())
    with pytest.raises(TextConditioningError, match=r"prompt\[0\] must be a string"):
        encode_text_conditioning([1], **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="negative_prompt batch size"):
        encode_text_conditioning(["a", "b", "c"], ["x", "y"], **fakes.kwargs())
    with pytest.raises(TextConditioningError, match=r"negative_prompt\[0\] must be a string"):
        encode_text_conditioning(["a"], [1], **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="negative_prompt must be"):
        encode_text_conditioning(["a"], 123, **fakes.kwargs())
    for bad_num in (0, -1, True, 1.5):
        with pytest.raises(TextConditioningError, match="num_videos_per_prompt"):
            encode_text_conditioning(["a"], num_videos_per_prompt=bad_num, **fakes.kwargs())
    for bad_length in (0, -4, True):
        with pytest.raises(TextConditioningError, match="max_sequence_length"):
            encode_text_conditioning(["a"], max_sequence_length=bad_length, **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="floating-point"):
        encode_text_conditioning(["a"], dtype=torch.int64, **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="bool"):
        encode_text_conditioning(["a"], do_classifier_free_guidance=1, **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="requires prompt_embeds"):
        encode_text_conditioning(["a"], pooled_prompt_embeds=torch.zeros(1, 2), **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="requires prompt_embeds"):
        encode_text_conditioning(
            ["a"], prompt_attention_mask=torch.ones(1, 2, dtype=torch.bool), **fakes.kwargs()
        )
    with pytest.raises(TextConditioningError, match="pooled_prompt_embeds is required"):
        encode_text_conditioning(["a"], prompt_embeds=torch.zeros(1, 4, 3), **fakes.kwargs())
    with pytest.raises(TextConditioningError, match="do_classifier_free_guidance=True"):
        encode_text_conditioning(
            ["a"],
            do_classifier_free_guidance=False,
            negative_prompt_embeds=torch.zeros(1, 4, 3),
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="negative_pooled_prompt_embeds is required"):
        encode_text_conditioning(
            ["a"],
            prompt_embeds=torch.zeros(1, 4, 3),
            pooled_prompt_embeds=torch.zeros(1, 2),
            negative_prompt_embeds=torch.zeros(1, 4, 3),
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="must be a torch.Tensor"):
        encode_text_conditioning(
            ["a"],
            prompt_embeds=torch.zeros(1, 4, 3),
            pooled_prompt_embeds="not a tensor",
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="rank 3"):
        encode_text_conditioning(
            ["a"],
            prompt_embeds=torch.zeros(1, 4),
            pooled_prompt_embeds=torch.zeros(1, 2),
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="batch size"):
        encode_text_conditioning(
            ["a", "b"],
            prompt_embeds=torch.zeros(1, 4, 3),
            pooled_prompt_embeds=torch.zeros(1, 2),
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="must be bool"):
        encode_text_conditioning(
            ["a"],
            prompt_embeds=torch.zeros(1, 4, 3),
            pooled_prompt_embeds=torch.zeros(1, 2),
            prompt_attention_mask=torch.ones(1, 4),
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="must have shape"):
        encode_text_conditioning(
            ["a"],
            prompt_embeds=torch.zeros(1, 4, 3),
            pooled_prompt_embeds=torch.zeros(1, 2),
            prompt_attention_mask=torch.ones(1, 5, dtype=torch.bool),
            **fakes.kwargs(),
        )
    with pytest.raises(TextConditioningError, match="must be callable"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=None,
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    assert _call_counts(fakes) == (0, 0, 0, 0)


class _StaticQwenTokenizer:
    def __init__(self, output: Any, *, padding_side: str | None = "right") -> None:
        self.output = output
        self.padding_side = padding_side

    def __call__(self, **kwargs: Any) -> Any:
        return self.output


class _StaticClipTokenizer:
    def __init__(self, output: Any, *, padding_side: str | None = "right") -> None:
        self.output = output
        self.padding_side = padding_side

    def __call__(self, prompt: Any, **kwargs: Any) -> Any:
        return self.output


class _StaticOutputEncoder:
    def __init__(self, output: Any) -> None:
        self.output = output

    def __call__(self, **kwargs: Any) -> Any:
        return self.output


def _valid_qwen_batch(batch: int = 1, length: int = QWEN_CROP_START + 4) -> _Batch:
    return _Batch(
        input_ids=torch.ones(batch, length, dtype=torch.long),
        attention_mask=torch.ones(batch, length, dtype=torch.long),
    )


def _valid_clip_batch(batch: int = 1) -> _Batch:
    return _Batch(
        input_ids=torch.ones(batch, CLIP_MAX_LENGTH, dtype=torch.long),
        attention_mask=torch.ones(batch, CLIP_MAX_LENGTH, dtype=torch.long),
    )


def test_malformed_tokenizer_and_encoder_outputs_raise_custom_error():
    fakes = _make_fakes(seed=0)
    with pytest.raises(TextConditioningError, match="missing 'input_ids'"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_Batch(attention_mask=torch.ones(1, 140))),
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="missing 'attention_mask'"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(
                _Batch(input_ids=torch.ones(1, 140, dtype=torch.long))
            ),
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="batch size"):
        encode_text_conditioning(
            ["a", "b"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch(batch=1)),
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="must exceed crop start"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch(length=QWEN_CROP_START)),
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="Qwen tokenizer failed"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_RaisingCallable("tokenizer boom"),
            qwen_encoder=fakes.qwen_encoder,
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="hidden_states"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_StaticOutputEncoder({}),
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="non-empty"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_StaticOutputEncoder({"hidden_states": ()}),
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="does not align"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_StaticOutputEncoder({"hidden_states": (torch.zeros(1, 5, 2),)}),
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="Qwen encoder failed"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_RaisingCallable("encoder boom"),
            clip_tokenizer=fakes.clip_tokenizer,
            clip_encoder=fakes.clip_encoder,
        )
    valid_qwen_output = {"hidden_states": (torch.ones(1, QWEN_CROP_START + 4, 2),)}
    with pytest.raises(TextConditioningError, match="missing 'input_ids'"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_StaticOutputEncoder(valid_qwen_output),
            clip_tokenizer=_StaticClipTokenizer(_Batch(attention_mask=torch.ones(1, 77))),
            clip_encoder=fakes.clip_encoder,
        )
    with pytest.raises(TextConditioningError, match="pooler_output"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_StaticOutputEncoder(valid_qwen_output),
            clip_tokenizer=_StaticClipTokenizer(_valid_clip_batch()),
            clip_encoder=_StaticOutputEncoder({}),
        )
    with pytest.raises(TextConditioningError, match="shape \\[B, D\\]"):
        encode_text_conditioning(
            ["a"],
            qwen_tokenizer=_StaticQwenTokenizer(_valid_qwen_batch()),
            qwen_encoder=_StaticOutputEncoder(valid_qwen_output),
            clip_tokenizer=_StaticClipTokenizer(_valid_clip_batch()),
            clip_encoder=_StaticOutputEncoder({"pooler_output": torch.ones(1, 2, 3)}),
        )


class _RaisingCallable:
    def __init__(self, message: str) -> None:
        self.message = message
        self.padding_side = "right"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(self.message)


def test_pinned_get_prompt_embeds_matches_native_branch():
    prompts = ["branch parity prompt one", "branch parity two"]
    native_fakes = _make_fakes(seed=37)
    reference_fakes = _make_fakes(seed=37)
    native = encode_prompt_branch(prompts, **native_fakes.kwargs())
    pinned_embeds, pinned_pooled, pinned_mask = _pinned_get_prompt_embeds(
        prompts, **reference_fakes.kwargs()
    )
    assert native_fakes.qwen_tokenizer.calls == reference_fakes.qwen_tokenizer.calls
    assert native_fakes.clip_tokenizer.calls == reference_fakes.clip_tokenizer.calls
    _assert_tensors_close(native.prompt_embeds, pinned_embeds)
    _assert_tensors_close(native.pooled_prompt_embeds, pinned_pooled)
    assert native.prompt_attention_mask is not None
    assert pinned_mask is not None
    assert torch.equal(native.prompt_attention_mask, pinned_mask)
    assert native.qwen_input_ids is not None
    assert native.clip_input_ids is not None
    assert native.qwen_input_ids.shape[0] == 2
    assert native.clip_input_ids.shape[0] == 2


def test_negative_prompt_does_not_reuse_positive_token_ids():
    prompts = ["prompt alpha", "prompt beta"]
    negatives = ["negative alpha", "negative beta"]
    native, _, native_fakes, _ = _encode_pair(prompts, negatives, seed=41)
    assert native.positive.qwen_input_ids is not None
    assert native.negative is not None
    assert native.negative.qwen_input_ids is not None
    assert not torch.equal(native.positive.qwen_input_ids, native.negative.qwen_input_ids)
    assert native_fakes.qwen_tokenizer.calls[0]["text"] == [
        PROMPT_TEMPLATE.format(item) for item in prompts
    ]
    assert native_fakes.qwen_tokenizer.calls[1]["text"] == [
        PROMPT_TEMPLATE.format(item) for item in negatives
    ]


def test_module_import_does_not_import_transformers_or_diffusers():
    code = (
        "import importlib.abc, sys\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'transformers', 'diffusers'}:\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "from rl_engine.models.kandinsky import text_conditioning\n"
        "assert text_conditioning.QWEN_CROP_START == 129\n"
        "assert text_conditioning.CLIP_MAX_LENGTH == 77\n"
    )
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU not available")
def test_gpu_text_conditioning_matches_reference_when_available():
    device = torch.device("cuda", torch.cuda.current_device())
    prompts = ["gpu prompt one", "gpu prompt two"]
    negatives = ["gpu negative one", "gpu negative two"]
    native_fakes = _make_fakes(seed=43, device=device)
    reference_fakes = _make_fakes(seed=43, device=device)
    native = encode_text_conditioning(prompts, negatives, device=device, **native_fakes.kwargs())
    reference = _pinned_encode_text_conditioning(
        prompts, negatives, device=device, **reference_fakes.kwargs()
    )
    _assert_outputs_equal(native, reference)
    for branch in (native.positive, native.negative):
        assert branch.qwen_input_ids.device == device
        assert branch.qwen_attention_mask.device == device
        assert branch.clip_input_ids.device == device
        assert branch.prompt_embeds.device == device
        assert branch.pooled_prompt_embeds.device == device
        assert branch.prompt_attention_mask is not None
        assert branch.prompt_attention_mask.device == device
        assert branch.prompt_attention_mask.dtype == torch.bool
    assert native_fakes.qwen_encoder.calls[0]["input_ids"].device == torch.device("cpu")


@pytest.mark.skipif(
    not os.environ.get("KANDINSKY_LITE_RELEASE_DIR"),
    reason="set KANDINSKY_LITE_RELEASE_DIR to a local copy of the released Lite pipeline",
)
def test_matches_pinned_pipeline_with_local_release_encoders():
    if not torch.cuda.is_available():
        pytest.skip("real released text encoders are validated on CUDA")
    transformers = pytest.importorskip("transformers")
    release_dir = Path(os.environ["KANDINSKY_LITE_RELEASE_DIR"])
    if not release_dir.is_dir():
        pytest.skip(f"release directory does not exist: {release_dir}")
    device = torch.device("cuda", torch.cuda.current_device())
    qwen_tokenizer = transformers.Qwen2_5_VLProcessor.from_pretrained(
        release_dir / "tokenizer", local_files_only=True
    )
    qwen_encoder = (
        transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
            release_dir / "text_encoder",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    clip_tokenizer = transformers.CLIPTokenizer.from_pretrained(
        release_dir / "tokenizer_2", local_files_only=True
    )
    clip_encoder = (
        transformers.CLIPTextModel.from_pretrained(
            release_dir / "text_encoder_2",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    kwargs = {
        "qwen_tokenizer": qwen_tokenizer,
        "qwen_encoder": qwen_encoder,
        "clip_tokenizer": clip_tokenizer,
        "clip_encoder": clip_encoder,
        "do_classifier_free_guidance": True,
        "num_videos_per_prompt": 1,
        "max_sequence_length": DEFAULT_MAX_SEQUENCE_LENGTH,
        "device": device,
        "dtype": torch.bfloat16,
    }
    prompts = ["a cat walking in a park", "a blue dog jumping over a fence"]
    with torch.inference_mode():
        native = encode_text_conditioning(prompts, None, **kwargs)
        pinned = _pinned_encode_text_conditioning(prompts, None, **kwargs)
    for got_item, want_item in zip(native.as_encode_prompt_tuple(), pinned, strict=True):
        if got_item is None or want_item is None:
            assert got_item is None and want_item is None
        else:
            assert torch.equal(got_item, want_item)
