# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Kandinsky 6.0 text-conditioning contract (RFC #1209 row 09).

This module captures the preprocessing and encoding contract of the pinned
Diffusers ``Kandinsky6TI2VAPipeline._get_prompt_embeds`` and ``encode_prompt``:

* Qwen2.5-VL tokenizer chat-template wrapping, ``max_length = max_sequence_length + 129``,
  max-length padding and truncation, last hidden state cropped at ``_QWEN_CROP_START``,
  and a boolean prompt mask that is ``None`` when every position is valid.
* CLIP tokenizer ``max_length = 77`` with max-length padding and selection of the
  text encoder's ``pooler_output``.
* Pinned default negative prompt substitution for ``None``, empty string and empty
  lists, single-item broadcast to the prompt batch, ``repeat_interleave`` for
  ``num_videos_per_prompt``, and device/dtype casting.

Tokenizer and encoder objects are injected by the caller; neither ``transformers``
nor ``diffusers`` is imported here. ``encode_text_conditioning`` is the native path
and ``reference_encode_text_conditioning`` is an independent reference path that
mirrors the pinned pipeline call sequence for parity tests and capture replay.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

PROMPT_TEMPLATE = "\n".join(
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
# Number of template tokens preceding the user prompt in the Qwen sequence.
QWEN_CROP_START = 129
CLIP_MAX_LENGTH = 77
DEFAULT_MAX_SEQUENCE_LENGTH = 1024
DEFAULT_NEGATIVE_PROMPT = (
    "Static, 2D cartoon, cartoon, 2d animation, paintings, images, "
    "worst quality, low quality, ugly, deformed, walking backwards"
)

# Aliases matching the pinned pipeline's private names for easy cross-reference.
_PROMPT_TEMPLATE = PROMPT_TEMPLATE
_QWEN_CROP_START = QWEN_CROP_START
_CLIP_MAX_LENGTH = CLIP_MAX_LENGTH
_DEFAULT_NEGATIVE_PROMPT = DEFAULT_NEGATIVE_PROMPT

_MISSING = object()


class TextConditioningError(ValueError):
    """Raised when text-conditioning inputs or injected model outputs are malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TextConditioningError(message)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _validate_max_sequence_length(max_sequence_length: Any) -> int:
    _require(
        isinstance(max_sequence_length, int)
        and not isinstance(max_sequence_length, bool)
        and max_sequence_length > 0,
        f"max_sequence_length must be a positive integer, got {max_sequence_length!r}",
    )
    return max_sequence_length


def _validate_num_videos_per_prompt(num_videos_per_prompt: Any) -> int:
    _require(
        isinstance(num_videos_per_prompt, int)
        and not isinstance(num_videos_per_prompt, bool)
        and num_videos_per_prompt > 0,
        f"num_videos_per_prompt must be a positive integer, got {num_videos_per_prompt!r}",
    )
    return num_videos_per_prompt


def _validate_dtype(dtype: Any) -> torch.dtype | None:
    _require(
        dtype is None or isinstance(dtype, torch.dtype),
        f"dtype must be None or a torch.dtype, got {dtype!r}",
    )
    _require(
        dtype is None or dtype.is_floating_point,
        f"dtype must be a floating-point torch.dtype, got {dtype}",
    )
    return dtype


def _validate_guidance_flag(do_classifier_free_guidance: Any) -> bool:
    _require(
        isinstance(do_classifier_free_guidance, bool),
        "do_classifier_free_guidance must be a bool, "
        f"got {type(do_classifier_free_guidance).__name__}",
    )
    return do_classifier_free_guidance


def _normalize_prompts(prompt: Any, *, name: str = "prompt") -> list[str]:
    if isinstance(prompt, str):
        prompts = [prompt]
    elif _is_sequence(prompt):
        prompts = list(prompt)
    else:
        raise TextConditioningError(
            f"{name} must be a string or a sequence of strings, got {type(prompt).__name__}"
        )
    _require(bool(prompts), f"{name} must contain at least one prompt")
    for index, item in enumerate(prompts):
        _require(
            isinstance(item, str),
            f"{name}[{index}] must be a string, got {type(item).__name__}",
        )
    return prompts


def _resolve_negative_prompts(
    negative_prompt: Any,
    *,
    batch_size: int,
    do_classifier_free_guidance: bool,
) -> list[str] | None:
    if not do_classifier_free_guidance:
        return None
    if negative_prompt is None:
        return [DEFAULT_NEGATIVE_PROMPT] * batch_size
    if isinstance(negative_prompt, str):
        text = negative_prompt or DEFAULT_NEGATIVE_PROMPT
        return [text] * batch_size
    if _is_sequence(negative_prompt):
        items = list(negative_prompt)
        if not items:
            return [DEFAULT_NEGATIVE_PROMPT] * batch_size
        for index, item in enumerate(items):
            _require(
                isinstance(item, str),
                f"negative_prompt[{index}] must be a string, got {type(item).__name__}",
            )
        if len(items) == 1:
            items = items * batch_size
        _require(
            len(items) == batch_size,
            f"negative_prompt batch size {len(items)} does not match prompt batch size "
            f"{batch_size}",
        )
        return items
    raise TextConditioningError(
        "negative_prompt must be a string, a sequence of strings, or None, "
        f"got {type(negative_prompt).__name__}"
    )


def _first_tensor_device(tensors: tuple[torch.Tensor | None, ...]) -> torch.device | None:
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            return tensor.device
    return None


def _resolve_device(
    device: torch.device | str | None,
    modules: tuple[Any, ...],
    tensors: tuple[torch.Tensor | None, ...] = (),
    *,
    prefer_tensors: bool = False,
) -> torch.device:
    if device is not None:
        try:
            return torch.device(device)
        except (TypeError, RuntimeError) as exc:
            raise TextConditioningError(f"invalid device {device!r}: {exc}") from exc
    if prefer_tensors:
        tensor_device = _first_tensor_device(tensors)
        if tensor_device is not None:
            return tensor_device
    for module in modules:
        parameters = getattr(module, "parameters", None)
        if callable(parameters):
            try:
                first = next(iter(parameters()), None)
            except TypeError:
                first = None
            if isinstance(first, torch.Tensor):
                return first.device
        candidate = getattr(module, "device", None)
        if isinstance(candidate, torch.device):
            return candidate
        if isinstance(candidate, str):
            try:
                return torch.device(candidate)
            except (TypeError, RuntimeError):
                pass
    if not prefer_tensors:
        tensor_device = _first_tensor_device(tensors)
        if tensor_device is not None:
            return tensor_device
    return torch.device("cpu")


def _require_callables(**components: Any) -> None:
    for name, component in components.items():
        _require(callable(component), f"{name} must be callable, got {type(component).__name__}")


def _move_batch(batch: Any, device: torch.device, *, name: str) -> Any:
    _require(batch is not None, f"{name} tokenizer returned None")
    to_method = getattr(batch, "to", None)
    if callable(to_method):
        try:
            moved = to_method(device)
        except TypeError:
            moved = None
        except Exception as exc:
            raise TextConditioningError(
                f"{name} tokenizer output could not be moved to {device}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if moved is not None:
            return moved
    if isinstance(batch, Mapping):
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    raise TextConditioningError(
        f"{name} tokenizer returned unsupported output type {type(batch).__name__}"
    )


def _batch_item(batch: Any, key: str, *, name: str) -> Any:
    if isinstance(batch, Mapping):
        if key not in batch:
            raise TextConditioningError(f"{name} tokenizer output missing {key!r}")
        value = batch[key]
    else:
        try:
            value = batch[key]
        except Exception:
            value = getattr(batch, key, _MISSING)
        if value is _MISSING:
            raise TextConditioningError(f"{name} tokenizer output missing {key!r}")
    if value is None:
        raise TextConditioningError(f"{name} tokenizer output field {key!r} is None")
    return value


def _optional_batch_item(batch: Any, key: str) -> Any:
    if isinstance(batch, Mapping):
        return batch.get(key)
    try:
        return batch[key]
    except Exception:
        value = getattr(batch, key, None)
        return None if value is _MISSING else value


def _batch_kwargs(batch: Any, *, name: str) -> dict[str, Any]:
    if isinstance(batch, Mapping):
        return dict(batch)
    keys_method = getattr(batch, "keys", None)
    if callable(keys_method):
        try:
            return {key: batch[key] for key in keys_method()}
        except Exception as exc:
            raise TextConditioningError(
                f"{name} tokenizer output could not be unpacked as keyword arguments: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    raise TextConditioningError(
        f"{name} tokenizer output of type {type(batch).__name__} is not a mapping"
    )


def _get_output_field(output: Any, field: str, *, name: str) -> Any:
    if isinstance(output, Mapping):
        if field not in output:
            raise TextConditioningError(f"{name} output missing {field!r}")
        value = output[field]
    else:
        value = getattr(output, field, _MISSING)
        if value is _MISSING:
            try:
                value = output[field]
            except Exception as exc:
                raise TextConditioningError(f"{name} output missing {field!r}") from exc
    if value is None:
        raise TextConditioningError(f"{name} output field {field!r} is None")
    return value


def _validate_token_ids(value: Any, *, name: str) -> torch.Tensor:
    _require(isinstance(value, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(value.dim() == 2, f"{name} must have shape [B, L], got {tuple(value.shape)}")
    _require(
        value.dtype != torch.bool and not value.is_floating_point() and not value.is_complex(),
        f"{name} must have an integer dtype, got {value.dtype}",
    )
    _require(
        value.shape[0] > 0 and value.shape[1] > 0,
        f"{name} must be non-empty, got {tuple(value.shape)}",
    )
    return value


def _validate_mask(value: Any, *, name: str) -> torch.Tensor:
    _require(isinstance(value, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(value.dim() == 2, f"{name} must have shape [B, L], got {tuple(value.shape)}")
    _require(
        value.dtype == torch.bool or not value.is_floating_point() and not value.is_complex(),
        f"{name} must be bool or integer, got {value.dtype}",
    )
    return value


def _validate_qwen_inputs(
    qwen_input_ids: Any,
    qwen_attention_mask: Any,
    *,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = _validate_token_ids(qwen_input_ids, name="Qwen input_ids")
    mask = _validate_mask(qwen_attention_mask, name="Qwen attention_mask")
    _require(
        ids.shape[0] == batch_size,
        f"Qwen tokenizer batch size {ids.shape[0]} does not match prompt batch size "
        f"{batch_size}",
    )
    _require(
        tuple(mask.shape) == tuple(ids.shape),
        f"Qwen attention_mask shape {tuple(mask.shape)} does not match input_ids shape "
        f"{tuple(ids.shape)}",
    )
    _require(
        mask.device == ids.device,
        f"Qwen attention_mask device {mask.device} does not match input_ids device "
        f"{ids.device}",
    )
    _require(
        ids.shape[1] > QWEN_CROP_START,
        f"Qwen tokenizer sequence length {ids.shape[1]} must exceed crop start "
        f"{QWEN_CROP_START}",
    )
    return ids, mask


def _validate_clip_inputs(
    clip_input_ids: Any,
    clip_attention_mask: Any,
    *,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    ids = _validate_token_ids(clip_input_ids, name="CLIP input_ids")
    _require(
        ids.shape[0] == batch_size,
        f"CLIP tokenizer batch size {ids.shape[0]} does not match prompt batch size "
        f"{batch_size}",
    )
    mask: torch.Tensor | None = None
    if clip_attention_mask is not None:
        mask = _validate_mask(clip_attention_mask, name="CLIP attention_mask")
        _require(
            tuple(mask.shape) == tuple(ids.shape),
            f"CLIP attention_mask shape {tuple(mask.shape)} does not match input_ids shape "
            f"{tuple(ids.shape)}",
        )
        _require(
            mask.device == ids.device,
            f"CLIP attention_mask device {mask.device} does not match input_ids device "
            f"{ids.device}",
        )
    return ids, mask


def _extract_qwen_hidden_states(output: Any, *, name: str = "Qwen encoder") -> Any:
    hidden_states = _get_output_field(output, "hidden_states", name=name)
    _require(
        isinstance(hidden_states, (tuple, list)) and len(hidden_states) > 0,
        f"{name} hidden_states must be a non-empty tuple or list of tensors",
    )
    return hidden_states


def _validate_qwen_last_hidden(
    hidden_states: Any,
    qwen_input_ids: torch.Tensor,
    *,
    name: str = "Qwen encoder",
) -> torch.Tensor:
    last_hidden = hidden_states[-1]
    _require(
        isinstance(last_hidden, torch.Tensor),
        f"{name} hidden_states[-1] must be a torch.Tensor",
    )
    _require(
        last_hidden.dim() == 3,
        f"{name} hidden_states[-1] must have shape [B, L, D], got {tuple(last_hidden.shape)}",
    )
    _require(
        last_hidden.is_floating_point(),
        f"{name} hidden_states[-1] must be floating point, got {last_hidden.dtype}",
    )
    batch, sequence = qwen_input_ids.shape
    _require(
        last_hidden.shape[0] == batch and last_hidden.shape[1] == sequence,
        f"{name} hidden_states[-1] shape {tuple(last_hidden.shape)} does not align with "
        f"input_ids shape {tuple(qwen_input_ids.shape)}",
    )
    _require(
        last_hidden.shape[2] > 0,
        f"{name} hidden_states[-1] hidden dimension must be positive",
    )
    _require(
        last_hidden.device == qwen_input_ids.device,
        f"{name} hidden_states[-1] device {last_hidden.device} does not match input_ids "
        f"device {qwen_input_ids.device}",
    )
    _require(
        sequence > QWEN_CROP_START,
        f"{name} sequence length {sequence} must exceed crop start {QWEN_CROP_START}",
    )
    return last_hidden


def _extract_clip_pooled(
    output: Any,
    *,
    clip_input_ids: torch.Tensor,
    name: str = "CLIP encoder",
) -> torch.Tensor:
    pooled = _get_output_field(output, "pooler_output", name=name)
    _require(isinstance(pooled, torch.Tensor), f"{name} pooler_output must be a torch.Tensor")
    _require(
        pooled.dim() == 2,
        f"{name} pooler_output must have shape [B, D], got {tuple(pooled.shape)}",
    )
    _require(
        pooled.is_floating_point(),
        f"{name} pooler_output must be floating point, got {pooled.dtype}",
    )
    _require(
        pooled.shape[0] == clip_input_ids.shape[0],
        f"{name} pooler_output batch {pooled.shape[0]} does not match tokenizer batch "
        f"{clip_input_ids.shape[0]}",
    )
    _require(pooled.shape[1] > 0, f"{name} pooler_output hidden dimension must be positive")
    _require(
        pooled.device == clip_input_ids.device,
        f"{name} pooler_output device {pooled.device} does not match input_ids device "
        f"{clip_input_ids.device}",
    )
    return pooled


def _record_padding_side(tokenizer: Any, name: str, *, require_right: bool = False) -> str:
    padding_side = getattr(tokenizer, "padding_side", "right")
    _require(
        isinstance(padding_side, str) and padding_side in {"left", "right"},
        f"{name} tokenizer padding_side must be 'left' or 'right', got {padding_side!r}",
    )
    if require_right:
        _require(
            padding_side == "right",
            f"{name} tokenizer must use right padding for the pinned crop/contract, "
            f"got padding_side={padding_side!r}",
        )
    return padding_side


def _call_tokenizer(tokenizer: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    try:
        return tokenizer(*args, **kwargs)
    except TextConditioningError:
        raise
    except Exception as exc:
        raise TextConditioningError(
            f"{name} tokenizer failed: {type(exc).__name__}: {exc}"
        ) from exc


def _call_encoder(encoder: Any, name: str, **kwargs: Any) -> Any:
    try:
        return encoder(**kwargs)
    except TextConditioningError:
        raise
    except Exception as exc:
        raise TextConditioningError(f"{name} failed: {type(exc).__name__}: {exc}") from exc


@dataclass(frozen=True)
class PromptBranch:
    """Encoded positive or negative prompt branch with the token IDs that produced it.

    Token-ID and mask fields are ``None`` only when embeddings were supplied through
    the precomputed passthrough path. All tensors are batch-aligned after any
    ``num_videos_per_prompt`` repetition.
    """

    prompts: tuple[str, ...]
    qwen_input_ids: torch.Tensor | None
    qwen_attention_mask: torch.Tensor | None
    prompt_embeds: torch.Tensor
    prompt_attention_mask: torch.Tensor | None
    clip_input_ids: torch.Tensor | None
    clip_attention_mask: torch.Tensor | None
    pooled_prompt_embeds: torch.Tensor
    qwen_padding_side: str | None = None
    clip_padding_side: str | None = None

    @property
    def prompt_input_ids(self) -> torch.Tensor | None:
        """Qwen token IDs after the chat-template crop, aligned with ``prompt_embeds``."""
        if self.qwen_input_ids is None:
            return None
        return self.qwen_input_ids[:, QWEN_CROP_START:]


@dataclass(frozen=True)
class TextConditioningOutput:
    """Positive and optional negative conditioning plus pinned ``encode_prompt`` tuple view."""

    positive: PromptBranch
    negative: PromptBranch | None
    do_classifier_free_guidance: bool
    num_videos_per_prompt: int
    max_sequence_length: int

    @property
    def prompt_embeds(self) -> torch.Tensor:
        return self.positive.prompt_embeds

    @property
    def pooled_prompt_embeds(self) -> torch.Tensor:
        return self.positive.pooled_prompt_embeds

    @property
    def prompt_attention_mask(self) -> torch.Tensor | None:
        return self.positive.prompt_attention_mask

    @property
    def negative_prompt_embeds(self) -> torch.Tensor | None:
        return None if self.negative is None else self.negative.prompt_embeds

    @property
    def negative_pooled_prompt_embeds(self) -> torch.Tensor | None:
        return None if self.negative is None else self.negative.pooled_prompt_embeds

    @property
    def negative_prompt_attention_mask(self) -> torch.Tensor | None:
        return None if self.negative is None else self.negative.prompt_attention_mask

    def as_encode_prompt_tuple(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Return the six-tensor tuple produced by pinned ``encode_prompt``."""
        return (
            self.positive.prompt_embeds,
            self.positive.pooled_prompt_embeds,
            self.positive.prompt_attention_mask,
            self.negative_prompt_embeds,
            self.negative_pooled_prompt_embeds,
            self.negative_prompt_attention_mask,
        )


def encode_prompt_branch(
    prompt: str | Sequence[str],
    *,
    qwen_tokenizer: Any,
    qwen_encoder: Any,
    clip_tokenizer: Any,
    clip_encoder: Any,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: torch.device | str | None = None,
) -> PromptBranch:
    """Encode one prompt branch with the pinned preprocessing and encoder contract.

    The returned embeddings are not repeated or dtype-cast; use
    ``encode_text_conditioning`` for the full CFG/repetition contract.
    """
    prompts = _normalize_prompts(prompt)
    max_sequence_length = _validate_max_sequence_length(max_sequence_length)
    _require_callables(
        qwen_tokenizer=qwen_tokenizer,
        qwen_encoder=qwen_encoder,
        clip_tokenizer=clip_tokenizer,
        clip_encoder=clip_encoder,
    )
    resolved_device = _resolve_device(device, (qwen_encoder, clip_encoder))
    qwen_padding_side = _record_padding_side(qwen_tokenizer, "Qwen", require_right=True)
    clip_padding_side = _record_padding_side(clip_tokenizer, "CLIP")

    qwen_batch = _call_tokenizer(
        qwen_tokenizer,
        "Qwen",
        text=[PROMPT_TEMPLATE.format(item) for item in prompts],
        images=None,
        videos=None,
        max_length=max_sequence_length + QWEN_CROP_START,
        truncation=True,
        return_tensors="pt",
        padding="max_length",
    )
    qwen_batch = _move_batch(qwen_batch, resolved_device, name="Qwen")
    qwen_input_ids, qwen_attention_mask = _validate_qwen_inputs(
        _batch_item(qwen_batch, "input_ids", name="Qwen"),
        _batch_item(qwen_batch, "attention_mask", name="Qwen"),
        batch_size=len(prompts),
    )

    qwen_output = _call_encoder(
        qwen_encoder,
        "Qwen encoder",
        input_ids=qwen_input_ids,
        attention_mask=qwen_attention_mask,
        return_dict=True,
        output_hidden_states=True,
    )
    hidden_states = _extract_qwen_hidden_states(qwen_output)
    last_hidden = _validate_qwen_last_hidden(hidden_states, qwen_input_ids)
    prompt_embeds = last_hidden[:, QWEN_CROP_START:]
    prompt_attention_mask: torch.Tensor | None = qwen_attention_mask[:, QWEN_CROP_START:].to(
        dtype=torch.bool
    )
    if bool(prompt_attention_mask.all()):
        prompt_attention_mask = None

    clip_batch = _call_tokenizer(
        clip_tokenizer,
        "CLIP",
        prompts,
        max_length=CLIP_MAX_LENGTH,
        truncation=True,
        add_special_tokens=True,
        padding="max_length",
        return_tensors="pt",
    )
    clip_batch = _move_batch(clip_batch, resolved_device, name="CLIP")
    clip_input_ids, clip_attention_mask = _validate_clip_inputs(
        _batch_item(clip_batch, "input_ids", name="CLIP"),
        _optional_batch_item(clip_batch, "attention_mask"),
        batch_size=len(prompts),
    )
    clip_kwargs = _batch_kwargs(clip_batch, name="CLIP")
    clip_output = _call_encoder(clip_encoder, "CLIP encoder", **clip_kwargs)
    pooled_prompt_embeds = _extract_clip_pooled(clip_output, clip_input_ids=clip_input_ids)

    return PromptBranch(
        prompts=tuple(prompts),
        qwen_input_ids=qwen_input_ids,
        qwen_attention_mask=qwen_attention_mask,
        prompt_embeds=prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        clip_input_ids=clip_input_ids,
        clip_attention_mask=clip_attention_mask,
        pooled_prompt_embeds=pooled_prompt_embeds,
        qwen_padding_side=qwen_padding_side,
        clip_padding_side=clip_padding_side,
    )


def reference_get_prompt_embeds(
    prompt: str | Sequence[str],
    *,
    qwen_tokenizer: Any,
    qwen_encoder: Any,
    clip_tokenizer: Any,
    clip_encoder: Any,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: torch.device | str | None = None,
) -> PromptBranch:
    """Independent reference implementation of pinned ``_get_prompt_embeds``."""
    if isinstance(prompt, str):
        prompt = [prompt]
    _require(_is_sequence(prompt), "prompt must be a string or a sequence of strings")
    prompt_list = [item for item in prompt]
    _require(bool(prompt_list), "prompt must contain at least one prompt")
    for index, item in enumerate(prompt_list):
        _require(
            isinstance(item, str),
            f"prompt[{index}] must be a string, got {type(item).__name__}",
        )
    max_sequence_length = _validate_max_sequence_length(max_sequence_length)
    _require_callables(
        qwen_tokenizer=qwen_tokenizer,
        qwen_encoder=qwen_encoder,
        clip_tokenizer=clip_tokenizer,
        clip_encoder=clip_encoder,
    )
    resolved_device = _resolve_device(device, (qwen_encoder, clip_encoder))
    qwen_padding_side = _record_padding_side(qwen_tokenizer, "Qwen", require_right=True)
    clip_padding_side = _record_padding_side(clip_tokenizer, "CLIP")

    qwen_inputs = _call_tokenizer(
        qwen_tokenizer,
        "Qwen",
        text=[PROMPT_TEMPLATE.format(item) for item in prompt_list],
        images=None,
        videos=None,
        max_length=max_sequence_length + QWEN_CROP_START,
        truncation=True,
        return_tensors="pt",
        padding="max_length",
    )
    qwen_inputs = _move_batch(qwen_inputs, resolved_device, name="Qwen")
    qwen_input_ids, qwen_attention_mask = _validate_qwen_inputs(
        _batch_item(qwen_inputs, "input_ids", name="Qwen"),
        _batch_item(qwen_inputs, "attention_mask", name="Qwen"),
        batch_size=len(prompt_list),
    )
    qwen_output = _call_encoder(
        qwen_encoder,
        "Qwen encoder",
        input_ids=qwen_input_ids,
        attention_mask=qwen_attention_mask,
        return_dict=True,
        output_hidden_states=True,
    )
    hidden_states = _extract_qwen_hidden_states(qwen_output)
    last_hidden = _validate_qwen_last_hidden(hidden_states, qwen_input_ids)
    prompt_embeds = last_hidden[:, QWEN_CROP_START:]
    prompt_attention_mask: torch.Tensor | None = qwen_attention_mask[:, QWEN_CROP_START:].to(
        dtype=torch.bool
    )
    if prompt_attention_mask.all():
        prompt_attention_mask = None

    clip_inputs = _call_tokenizer(
        clip_tokenizer,
        "CLIP",
        prompt_list,
        max_length=CLIP_MAX_LENGTH,
        truncation=True,
        add_special_tokens=True,
        padding="max_length",
        return_tensors="pt",
    )
    clip_inputs = _move_batch(clip_inputs, resolved_device, name="CLIP")
    clip_input_ids, clip_attention_mask = _validate_clip_inputs(
        _batch_item(clip_inputs, "input_ids", name="CLIP"),
        _optional_batch_item(clip_inputs, "attention_mask"),
        batch_size=len(prompt_list),
    )
    clip_output = _call_encoder(
        clip_encoder,
        "CLIP encoder",
        **_batch_kwargs(clip_inputs, name="CLIP"),
    )
    pooled_prompt_embeds = _extract_clip_pooled(clip_output, clip_input_ids=clip_input_ids)

    return PromptBranch(
        prompts=tuple(prompt_list),
        qwen_input_ids=qwen_input_ids,
        qwen_attention_mask=qwen_attention_mask,
        prompt_embeds=prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        clip_input_ids=clip_input_ids,
        clip_attention_mask=clip_attention_mask,
        pooled_prompt_embeds=pooled_prompt_embeds,
        qwen_padding_side=qwen_padding_side,
        clip_padding_side=clip_padding_side,
    )


def _validate_embedding(
    embeds: Any,
    *,
    name: str,
    batch_size: int,
    rank: int,
) -> torch.Tensor:
    _require(isinstance(embeds, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(
        embeds.dim() == rank,
        f"{name} must have rank {rank}, got shape {tuple(embeds.shape)}",
    )
    _require(
        embeds.is_floating_point(),
        f"{name} must be floating point, got {embeds.dtype}",
    )
    _require(
        embeds.shape[0] == batch_size,
        f"{name} batch size {embeds.shape[0]} does not match prompt batch size {batch_size}",
    )
    _require(
        all(dim > 0 for dim in embeds.shape[1:]),
        f"{name} dimensions must be positive, got shape {tuple(embeds.shape)}",
    )
    return embeds


def _validate_precomputed_branch(
    *,
    embeds_name: str,
    pooled_name: str,
    mask_name: str,
    prompt_embeds: Any,
    pooled_prompt_embeds: Any,
    prompt_attention_mask: Any,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    _require(
        prompt_embeds is not None,
        f"{embeds_name} is required when pooled embeddings or a mask are precomputed",
    )
    if pooled_prompt_embeds is None:
        raise TextConditioningError(f"{pooled_name} is required when {embeds_name} is precomputed")
    token_embeds = _validate_embedding(
        prompt_embeds, name=embeds_name, batch_size=batch_size, rank=3
    )
    pooled = _validate_embedding(
        pooled_prompt_embeds,
        name=pooled_name,
        batch_size=batch_size,
        rank=2,
    )
    mask: torch.Tensor | None = None
    if prompt_attention_mask is not None:
        _require(
            isinstance(prompt_attention_mask, torch.Tensor),
            f"{mask_name} must be a torch.Tensor",
        )
        _require(
            prompt_attention_mask.dtype == torch.bool,
            f"{mask_name} must be bool, got {prompt_attention_mask.dtype}",
        )
        expected = (batch_size, token_embeds.shape[1])
        _require(
            tuple(prompt_attention_mask.shape) == expected,
            f"{mask_name} must have shape {expected}, got " f"{tuple(prompt_attention_mask.shape)}",
        )
        mask = prompt_attention_mask
    return token_embeds, pooled, mask


def _validate_passthrough_arguments(
    *,
    batch_size: int,
    do_classifier_free_guidance: bool,
    prompt_embeds: Any,
    pooled_prompt_embeds: Any,
    prompt_attention_mask: Any,
    negative_prompt_embeds: Any,
    negative_pooled_prompt_embeds: Any,
    negative_prompt_attention_mask: Any,
) -> None:
    if prompt_embeds is None:
        _require(
            pooled_prompt_embeds is None,
            "pooled_prompt_embeds requires prompt_embeds",
        )
        _require(
            prompt_attention_mask is None,
            "prompt_attention_mask requires prompt_embeds",
        )
    else:
        _validate_precomputed_branch(
            embeds_name="prompt_embeds",
            pooled_name="pooled_prompt_embeds",
            mask_name="prompt_attention_mask",
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            prompt_attention_mask=prompt_attention_mask,
            batch_size=batch_size,
        )
    if not do_classifier_free_guidance:
        _require(
            negative_prompt_embeds is None
            and negative_pooled_prompt_embeds is None
            and negative_prompt_attention_mask is None,
            "negative prompt embeddings require do_classifier_free_guidance=True",
        )
        return
    if negative_prompt_embeds is None:
        _require(
            negative_pooled_prompt_embeds is None,
            "negative_pooled_prompt_embeds requires negative_prompt_embeds",
        )
        _require(
            negative_prompt_attention_mask is None,
            "negative_prompt_attention_mask requires negative_prompt_embeds",
        )
    else:
        _validate_precomputed_branch(
            embeds_name="negative_prompt_embeds",
            pooled_name="negative_pooled_prompt_embeds",
            mask_name="negative_prompt_attention_mask",
            prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=negative_pooled_prompt_embeds,
            prompt_attention_mask=negative_prompt_attention_mask,
            batch_size=batch_size,
        )


def _cast_embeddings(
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    if dtype is None:
        return tensor.to(device=device)
    return tensor.to(device=device, dtype=dtype)


def _repeat_branch(
    branch: PromptBranch,
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    num_videos_per_prompt: int,
) -> PromptBranch:
    def repeat_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        moved = tensor.to(device=device)
        if num_videos_per_prompt == 1:
            return moved
        return moved.repeat_interleave(num_videos_per_prompt, dim=0)

    def cast_and_repeat(
        tensor: torch.Tensor,
        *,
        target_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        moved = _cast_embeddings(tensor, device=device, dtype=target_dtype)
        if num_videos_per_prompt == 1:
            return moved
        return moved.repeat_interleave(num_videos_per_prompt, dim=0)

    prompts = (
        branch.prompts
        if num_videos_per_prompt == 1
        else tuple(prompt for prompt in branch.prompts for _ in range(num_videos_per_prompt))
    )
    prompt_attention_mask = None
    if branch.prompt_attention_mask is not None:
        prompt_attention_mask = branch.prompt_attention_mask.to(device=device)
        if num_videos_per_prompt != 1:
            prompt_attention_mask = prompt_attention_mask.repeat_interleave(
                num_videos_per_prompt, dim=0
            )
    return PromptBranch(
        prompts=prompts,
        qwen_input_ids=repeat_tensor(branch.qwen_input_ids),
        qwen_attention_mask=repeat_tensor(branch.qwen_attention_mask),
        prompt_embeds=cast_and_repeat(branch.prompt_embeds, target_dtype=dtype),
        prompt_attention_mask=prompt_attention_mask,
        clip_input_ids=repeat_tensor(branch.clip_input_ids),
        clip_attention_mask=repeat_tensor(branch.clip_attention_mask),
        pooled_prompt_embeds=cast_and_repeat(branch.pooled_prompt_embeds, target_dtype=dtype),
        qwen_padding_side=branch.qwen_padding_side,
        clip_padding_side=branch.clip_padding_side,
    )


def _precomputed_branch(
    *,
    prompts: tuple[str, ...],
    prompt_embeds: Any,
    pooled_prompt_embeds: Any,
    prompt_attention_mask: Any,
) -> PromptBranch:
    return PromptBranch(
        prompts=prompts,
        qwen_input_ids=None,
        qwen_attention_mask=None,
        prompt_embeds=prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        clip_input_ids=None,
        clip_attention_mask=None,
        pooled_prompt_embeds=pooled_prompt_embeds,
    )


def encode_text_conditioning(
    prompt: str | Sequence[str],
    negative_prompt: str | Sequence[str] | None = None,
    *,
    qwen_tokenizer: Any = None,
    qwen_encoder: Any = None,
    clip_tokenizer: Any = None,
    clip_encoder: Any = None,
    do_classifier_free_guidance: bool = True,
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    prompt_embeds: torch.Tensor | None = None,
    pooled_prompt_embeds: torch.Tensor | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    negative_pooled_prompt_embeds: torch.Tensor | None = None,
    negative_prompt_attention_mask: torch.Tensor | None = None,
) -> TextConditioningOutput:
    """Encode positive and optional negative prompts under the pinned contract."""
    prompts = _normalize_prompts(prompt)
    do_classifier_free_guidance = _validate_guidance_flag(do_classifier_free_guidance)
    num_videos_per_prompt = _validate_num_videos_per_prompt(num_videos_per_prompt)
    max_sequence_length = _validate_max_sequence_length(max_sequence_length)
    dtype = _validate_dtype(dtype)
    _validate_passthrough_arguments(
        batch_size=len(prompts),
        do_classifier_free_guidance=do_classifier_free_guidance,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        negative_prompt_embeds=negative_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        negative_prompt_attention_mask=negative_prompt_attention_mask,
    )
    negative_prompts = _resolve_negative_prompts(
        negative_prompt,
        batch_size=len(prompts),
        do_classifier_free_guidance=do_classifier_free_guidance,
    )
    encoding_needed = prompt_embeds is None or (
        do_classifier_free_guidance and negative_prompt_embeds is None
    )
    resolved_device = _resolve_device(
        device,
        (qwen_encoder, clip_encoder),
        (prompt_embeds, negative_prompt_embeds),
        prefer_tensors=not encoding_needed,
    )

    if prompt_embeds is None:
        _require_callables(
            qwen_tokenizer=qwen_tokenizer,
            qwen_encoder=qwen_encoder,
            clip_tokenizer=clip_tokenizer,
            clip_encoder=clip_encoder,
        )
        positive_branch = encode_prompt_branch(
            prompts,
            qwen_tokenizer=qwen_tokenizer,
            qwen_encoder=qwen_encoder,
            clip_tokenizer=clip_tokenizer,
            clip_encoder=clip_encoder,
            max_sequence_length=max_sequence_length,
            device=resolved_device,
        )
    else:
        positive_branch = _precomputed_branch(
            prompts=tuple(prompts),
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            prompt_attention_mask=prompt_attention_mask,
        )

    negative_branch: PromptBranch | None = None
    if do_classifier_free_guidance:
        assert negative_prompts is not None
        if negative_prompt_embeds is None:
            _require_callables(
                qwen_tokenizer=qwen_tokenizer,
                qwen_encoder=qwen_encoder,
                clip_tokenizer=clip_tokenizer,
                clip_encoder=clip_encoder,
            )
            negative_branch = encode_prompt_branch(
                negative_prompts,
                qwen_tokenizer=qwen_tokenizer,
                qwen_encoder=qwen_encoder,
                clip_tokenizer=clip_tokenizer,
                clip_encoder=clip_encoder,
                max_sequence_length=max_sequence_length,
                device=resolved_device,
            )
        else:
            negative_branch = _precomputed_branch(
                prompts=tuple(negative_prompts),
                prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=negative_pooled_prompt_embeds,
                prompt_attention_mask=negative_prompt_attention_mask,
            )

    positive_branch = _repeat_branch(
        positive_branch,
        device=resolved_device,
        dtype=dtype,
        num_videos_per_prompt=num_videos_per_prompt,
    )
    if negative_branch is not None:
        negative_branch = _repeat_branch(
            negative_branch,
            device=resolved_device,
            dtype=dtype,
            num_videos_per_prompt=num_videos_per_prompt,
        )
    return TextConditioningOutput(
        positive=positive_branch,
        negative=negative_branch,
        do_classifier_free_guidance=do_classifier_free_guidance,
        num_videos_per_prompt=num_videos_per_prompt,
        max_sequence_length=max_sequence_length,
    )


def _reference_negative_prompts(
    negative_prompt: Any,
    *,
    batch_size: int,
) -> list[str]:
    if negative_prompt is None:
        negative_prompt = DEFAULT_NEGATIVE_PROMPT
    elif isinstance(negative_prompt, str):
        if not negative_prompt:
            negative_prompt = DEFAULT_NEGATIVE_PROMPT
    elif _is_sequence(negative_prompt):
        items = list(negative_prompt)
        if not items:
            negative_prompt = DEFAULT_NEGATIVE_PROMPT
        else:
            for index, item in enumerate(items):
                _require(
                    isinstance(item, str),
                    f"negative_prompt[{index}] must be a string, got {type(item).__name__}",
                )
            negative_prompt = items
    else:
        raise TextConditioningError(
            "negative_prompt must be a string, a sequence of strings, or None, "
            f"got {type(negative_prompt).__name__}"
        )
    if isinstance(negative_prompt, str):
        negative_prompt = [negative_prompt]
    if len(negative_prompt) == 1:
        negative_prompt = negative_prompt * batch_size
    _require(
        len(negative_prompt) == batch_size,
        f"negative_prompt batch size {len(negative_prompt)} does not match prompt batch size "
        f"{batch_size}",
    )
    return negative_prompt


def reference_encode_text_conditioning(
    prompt: str | Sequence[str],
    negative_prompt: str | Sequence[str] | None = None,
    *,
    qwen_tokenizer: Any = None,
    qwen_encoder: Any = None,
    clip_tokenizer: Any = None,
    clip_encoder: Any = None,
    do_classifier_free_guidance: bool = True,
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    prompt_embeds: torch.Tensor | None = None,
    pooled_prompt_embeds: torch.Tensor | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
    negative_pooled_prompt_embeds: torch.Tensor | None = None,
    negative_prompt_attention_mask: torch.Tensor | None = None,
) -> TextConditioningOutput:
    """Independent reference of pinned ``encode_prompt`` semantics."""
    if isinstance(prompt, str):
        prompt_list = [prompt]
    else:
        _require(
            _is_sequence(prompt),
            "prompt must be a string or a sequence of strings",
        )
        prompt_list = list(prompt)
    _require(bool(prompt_list), "prompt must contain at least one prompt")
    for index, item in enumerate(prompt_list):
        _require(
            isinstance(item, str),
            f"prompt[{index}] must be a string, got {type(item).__name__}",
        )
    do_classifier_free_guidance = _validate_guidance_flag(do_classifier_free_guidance)
    num_videos_per_prompt = _validate_num_videos_per_prompt(num_videos_per_prompt)
    max_sequence_length = _validate_max_sequence_length(max_sequence_length)
    dtype = _validate_dtype(dtype)
    _validate_passthrough_arguments(
        batch_size=len(prompt_list),
        do_classifier_free_guidance=do_classifier_free_guidance,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        prompt_attention_mask=prompt_attention_mask,
        negative_prompt_embeds=negative_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        negative_prompt_attention_mask=negative_prompt_attention_mask,
    )
    negative_prompts: list[str] | None = None
    if do_classifier_free_guidance:
        negative_prompts = _reference_negative_prompts(negative_prompt, batch_size=len(prompt_list))
    resolved_device = _resolve_device(
        device,
        (qwen_encoder, clip_encoder),
        (prompt_embeds, negative_prompt_embeds),
        prefer_tensors=not (
            prompt_embeds is None
            or (do_classifier_free_guidance and negative_prompt_embeds is None)
        ),
    )

    positive_prompts = prompt_list
    positive_branch: PromptBranch
    if prompt_embeds is None:
        _require_callables(
            qwen_tokenizer=qwen_tokenizer,
            qwen_encoder=qwen_encoder,
            clip_tokenizer=clip_tokenizer,
            clip_encoder=clip_encoder,
        )
        positive_branch = reference_get_prompt_embeds(
            positive_prompts,
            qwen_tokenizer=qwen_tokenizer,
            qwen_encoder=qwen_encoder,
            clip_tokenizer=clip_tokenizer,
            clip_encoder=clip_encoder,
            max_sequence_length=max_sequence_length,
            device=resolved_device,
        )
    else:
        positive_branch = _precomputed_branch(
            prompts=tuple(positive_prompts),
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            prompt_attention_mask=prompt_attention_mask,
        )

    negative_branch: PromptBranch | None = None
    if do_classifier_free_guidance:
        assert negative_prompts is not None
        if negative_prompt_embeds is None:
            _require_callables(
                qwen_tokenizer=qwen_tokenizer,
                qwen_encoder=qwen_encoder,
                clip_tokenizer=clip_tokenizer,
                clip_encoder=clip_encoder,
            )
            negative_branch = reference_get_prompt_embeds(
                negative_prompts,
                qwen_tokenizer=qwen_tokenizer,
                qwen_encoder=qwen_encoder,
                clip_tokenizer=clip_tokenizer,
                clip_encoder=clip_encoder,
                max_sequence_length=max_sequence_length,
                device=resolved_device,
            )
        else:
            negative_branch = _precomputed_branch(
                prompts=tuple(negative_prompts),
                prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=negative_pooled_prompt_embeds,
                prompt_attention_mask=negative_prompt_attention_mask,
            )

    def finalize(branch: PromptBranch) -> PromptBranch:
        repeated_prompts = tuple(
            item for item in branch.prompts for _ in range(num_videos_per_prompt)
        )

        def repeat_token_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None:
                return None
            return tensor.to(device=resolved_device).repeat_interleave(num_videos_per_prompt, dim=0)

        prompt_mask = branch.prompt_attention_mask
        if prompt_mask is not None:
            prompt_mask = prompt_mask.to(device=resolved_device).repeat_interleave(
                num_videos_per_prompt, dim=0
            )
        return PromptBranch(
            prompts=repeated_prompts,
            qwen_input_ids=repeat_token_tensor(branch.qwen_input_ids),
            qwen_attention_mask=repeat_token_tensor(branch.qwen_attention_mask),
            prompt_embeds=branch.prompt_embeds.to(
                device=resolved_device, dtype=dtype
            ).repeat_interleave(num_videos_per_prompt, dim=0),
            prompt_attention_mask=prompt_mask,
            clip_input_ids=repeat_token_tensor(branch.clip_input_ids),
            clip_attention_mask=repeat_token_tensor(branch.clip_attention_mask),
            pooled_prompt_embeds=branch.pooled_prompt_embeds.to(
                device=resolved_device, dtype=dtype
            ).repeat_interleave(num_videos_per_prompt, dim=0),
            qwen_padding_side=branch.qwen_padding_side,
            clip_padding_side=branch.clip_padding_side,
        )

    positive_branch = finalize(positive_branch)
    if negative_branch is not None:
        negative_branch = finalize(negative_branch)
    return TextConditioningOutput(
        positive=positive_branch,
        negative=negative_branch,
        do_classifier_free_guidance=do_classifier_free_guidance,
        num_videos_per_prompt=num_videos_per_prompt,
        max_sequence_length=max_sequence_length,
    )
