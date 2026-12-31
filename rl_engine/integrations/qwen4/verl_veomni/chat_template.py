# SPDX-License-Identifier: Apache-2.0
"""QW4-07: Official Qwen4 chat template (``enable_thinking`` & ``reasoning_effort``) and parity.

Matches pinned HF ``Qwen/Qwen4-35B-A3B`` (rev ``849378c8db0d4537b7c6731738147378729d8920``)
``tokenizer-compat/chat_template.jinja`` and ``tests/models/qwen4/fixtures/tokenizer_config.json``:
- Supported ``reasoning_effort`` values: ``("xhigh", "high", "low", "off")`` (default effective
  effort is ``"high"``; ``enable_thinking=False`` maps to ``"off"``).
- Rejects unsupported effort names (e.g. ``"medium"``) and contradictory combinations
  (``enable_thinking=True`` with ``reasoning_effort="off"``, or ``enable_thinking=False``
  with ``reasoning_effort`` in ``("xhigh", "high", "low")``).
- Emits leading system message:
  ``<|im_start|>system\\nReasoning effort is set to <effort>.<|im_end|>\\n``.
- Generation prompt ends with ``<|im_start|>assistant\\n<think>`` (no trailing newline), or
  ``<|im_start|>assistant\\n<think></think>`` when effective effort is ``"off"``.
- When an official HF ``Qwen4Tokenizer`` is passed, delegates directly to
  ``tokenizer.apply_chat_template(...)`` BEFORE standalone text-only checks so ``tools``,
  ``tool_calls``, and structured content blocks work natively.
- Standalone pure-Python fallback fails closed on ``tools``, ``tool_calls``, and non-string
  ``content`` blocks rather than silently dropping them.
- Token-ID parity requires two independent message-level tokenizers (never flat-string
  ``encode()``, which can miss per-segment special-token / newline boundary differences).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_START = "<think>"
THINK_END = "</think>"
ENDOFTEXT = "<|endoftext|>"

REQUIRED_SPECIAL_TOKENS: dict[str, str] = {
    "248044": ENDOFTEXT,
    "248045": IM_START,
    "248046": IM_END,
    "248068": THINK_START,
    "248069": THINK_END,
}

VALID_ROLES = ("system", "developer", "user", "assistant", "tool")
VALID_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
DEFAULT_REASONING_EFFORT = "high"


class TemplateParityError(ValueError):
    """Fail-closed error raised when actor and rollout prompt/token rendering diverge."""


@dataclass(frozen=True)
class ChatTemplateOptions:
    """Validated official Qwen4 chat template options."""

    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    preserve_thinking: bool = True
    add_generation_prompt: bool = True

    def __post_init__(self) -> None:
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ValueError(
                "Unexpected enable_thinking "
                f"{self.enable_thinking!r}. Expected true, false or none."
            )
        if type(self.preserve_thinking) is not bool:
            raise ValueError(
                "Unexpected preserve_thinking "
                f"{self.preserve_thinking!r}. Expected true or false."
            )
        if type(self.add_generation_prompt) is not bool:
            raise ValueError(
                "add_generation_prompt must be a bool, "
                f"got {type(self.add_generation_prompt).__name__}."
            )
        if self.reasoning_effort is not None:
            if (
                not isinstance(self.reasoning_effort, str)
                or self.reasoning_effort not in VALID_REASONING_EFFORTS
            ):
                raise ValueError(
                    f"Unexpected reasoning effort {self.reasoning_effort!r}. "
                    "Supported efforts are xhigh, high, low and off."
                )
        if self.enable_thinking is True and self.reasoning_effort == "off":
            raise ValueError(
                "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
            )
        if (
            self.enable_thinking is False
            and self.reasoning_effort is not None
            and self.reasoning_effort != "off"
        ):
            raise ValueError(
                "Conflicting thinking settings: enable_thinking=false with "
                f"reasoning_effort={self.reasoning_effort}."
            )

    @property
    def effective_effort(self) -> str:
        """Resolve effective reasoning effort matching official ``chat_template.jinja``."""
        if self.enable_thinking is False:
            return "off"
        return (
            self.reasoning_effort if self.reasoning_effort is not None else DEFAULT_REASONING_EFFORT
        )


def validate_qwen4_tokenizer_config(tokenizer_config: Mapping[str, Any]) -> None:
    """Fail closed if tokenizer_config lacks Qwen4 chat/thinking special tokens."""
    if not isinstance(tokenizer_config, Mapping):
        raise ValueError(
            f"tokenizer_config must be a mapping, got {type(tokenizer_config).__name__}."
        )
    decoder = tokenizer_config.get("added_tokens_decoder")
    if not isinstance(decoder, Mapping):
        raise ValueError("tokenizer_config.added_tokens_decoder is missing or not a mapping.")
    for token_id, expected_content in REQUIRED_SPECIAL_TOKENS.items():
        entry = decoder.get(token_id)
        if not isinstance(entry, Mapping) or entry.get("content") != expected_content:
            raise ValueError(
                f"tokenizer_config.added_tokens_decoder[{token_id!r}] must map to "
                f"{expected_content!r}, got {entry!r}."
            )
    if tokenizer_config.get("eos_token") != IM_END:
        raise ValueError(
            f"tokenizer_config.eos_token must be {IM_END!r}, "
            f"got {tokenizer_config.get('eos_token')!r}."
        )
    if tokenizer_config.get("pad_token") != ENDOFTEXT:
        raise ValueError(
            f"tokenizer_config.pad_token must be {ENDOFTEXT!r}, "
            f"got {tokenizer_config.get('pad_token')!r}."
        )


def _validate_message_sequence_basic(
    messages: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Minimal sequence check before delegating to an official HF tokenizer."""
    if (
        not isinstance(messages, Sequence)
        or isinstance(messages, (str, bytes))
        or len(messages) == 0
    ):
        raise ValueError("messages must be a non-empty sequence of role/content mappings.")
    result: list[Mapping[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise ValueError(f"messages[{idx}] must be a mapping, got {type(msg).__name__}.")
        result.append(msg)
    return result


def _validate_standalone_text_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Any] | None = None,
) -> list[Mapping[str, Any]]:
    """Fail closed on structures unsupported by the standalone text-only fallback."""
    if tools is not None and len(tools) > 0:
        raise ValueError(
            "Standalone Qwen4 text renderer does not support 'tools'; pass an official "
            "Qwen4Tokenizer via tokenizer=... to delegate tool formatting."
        )
    validated = _validate_message_sequence_basic(messages)
    for idx, msg in enumerate(validated):
        role = msg.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise ValueError(
                f"Unexpected message role {role!r}. "
                "Supported roles are system, developer, user, assistant and tool."
            )
        if msg.get("tool_calls"):
            raise ValueError(
                f"messages[{idx}].tool_calls is not supported by the standalone text renderer; "
                "pass an official Qwen4Tokenizer via tokenizer=... instead."
            )
        content = msg.get("content", "")
        if content is not None and not isinstance(content, str):
            raise ValueError(
                f"messages[{idx}].content must be a str or None in standalone text mode "
                f"(got {type(content).__name__}); pass an official Qwen4Tokenizer via "
                "tokenizer=... for structured content blocks."
            )
        for reasoning_key in ("reasoning_content", "reasoning"):
            if reasoning_key in msg:
                reasoning_val = msg[reasoning_key]
                if reasoning_val is not None and not isinstance(reasoning_val, str):
                    raise ValueError(
                        f"messages[{idx}].{reasoning_key} must be a str or None in standalone "
                        f"text mode (got {type(reasoning_val).__name__}); pass an official "
                        "Qwen4Tokenizer via tokenizer=... for structured reasoning blocks."
                    )
    return validated


def render_qwen4_chat_prompt(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
    add_generation_prompt: bool = True,
    tools: Sequence[Any] | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Render a Qwen4 chat prompt matching pinned official ``chat_template.jinja``.

    When ``tokenizer`` (with ``apply_chat_template``) is provided, validates options and
    delegates directly to ``tokenizer.apply_chat_template(..., tokenize=False)`` BEFORE
    standalone text-only checks so ``tools``, ``tool_calls``, and structured content blocks
    are handled natively by the official tokenizer.
    """
    opts = ChatTemplateOptions(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        add_generation_prompt=add_generation_prompt,
    )

    if tokenizer is not None:
        apply_fn = getattr(tokenizer, "apply_chat_template", None)
        if not callable(apply_fn):
            raise TypeError(
                f"tokenizer ({type(tokenizer).__name__}) must expose callable apply_chat_template."
            )
        raw_messages = _validate_message_sequence_basic(messages)
        call_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": opts.add_generation_prompt,
            "enable_thinking": opts.enable_thinking,
            "reasoning_effort": opts.reasoning_effort,
            "preserve_thinking": opts.preserve_thinking,
        }
        if tools is not None:
            call_kwargs["tools"] = list(tools)
        return str(apply_fn(raw_messages, **call_kwargs))

    validated = _validate_standalone_text_messages(messages, tools=tools)
    effort = opts.effective_effort
    last_user = -1
    if not opts.preserve_thinking:
        for idx, msg in enumerate(validated):
            if msg.get("role") == "user":
                last_user = idx

    parts: list[str] = [f"{IM_START}system\nReasoning effort is set to {effort}.{IM_END}\n"]

    for idx, msg in enumerate(validated):
        raw_role = str(msg["role"])
        role = "system" if raw_role == "developer" else raw_role
        content = "" if msg.get("content") is None else str(msg["content"])
        if role in ("system", "user"):
            parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
        elif role == "assistant":
            if not opts.preserve_thinking and idx < last_user:
                reasoning = ""
            elif "reasoning_content" in msg:
                reasoning = (
                    ""
                    if msg["reasoning_content"] is None
                    else str(msg["reasoning_content"]).strip()
                )
            elif "reasoning" in msg:
                reasoning = "" if msg["reasoning"] is None else str(msg["reasoning"]).strip()
            else:
                reasoning = ""
            trimmed_content = content.strip()
            if effort == "off" and not reasoning:
                parts.append(
                    f"{IM_START}assistant\n{THINK_START}{THINK_END}{trimmed_content}{IM_END}\n"
                )
            else:
                parts.append(
                    f"{IM_START}assistant\n{THINK_START}{reasoning}{THINK_END}"
                    f"{trimmed_content}{IM_END}\n"
                )
        elif role == "tool":
            parts.append(f"{IM_START}tool\n{content}\n{IM_END}\n")

    if opts.add_generation_prompt:
        if effort == "off":
            parts.append(f"{IM_START}assistant\n{THINK_START}{THINK_END}")
        else:
            parts.append(f"{IM_START}assistant\n{THINK_START}")

    return "".join(parts)


def tokenize_qwen4_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
    add_generation_prompt: bool = True,
    tools: Sequence[Any] | None = None,
) -> list[int]:
    """Tokenize messages directly via an official ``Qwen4Tokenizer.apply_chat_template``.

    Uses message-level ``tokenize=True`` (never flat-string ``encode()``) so per-segment
    special-token boundaries and ``allow_special=False`` on user data are preserved.
    """
    opts = ChatTemplateOptions(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        add_generation_prompt=add_generation_prompt,
    )
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        raise TypeError(
            f"tokenizer ({type(tokenizer).__name__}) must expose callable apply_chat_template."
        )
    raw_messages = _validate_message_sequence_basic(messages)
    call_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": opts.add_generation_prompt,
        "enable_thinking": opts.enable_thinking,
        "reasoning_effort": opts.reasoning_effort,
        "preserve_thinking": opts.preserve_thinking,
    }
    if tools is not None:
        call_kwargs["tools"] = list(tools)
    ids = apply_fn(raw_messages, **call_kwargs)
    return [int(t) for t in ids]


@dataclass(frozen=True)
class TemplateStringParityReport:
    """Result of verifying string-render parity ONLY (not token-ID parity)."""

    enable_thinking: bool | None
    reasoning_effort: str | None
    effective_effort: str
    prompt: str
    prompt_sha256: str


@dataclass(frozen=True)
class TemplateParityReport:
    """Result of verifying message-level actor (verl) vs rollout (vLLM) token-ID parity."""

    enable_thinking: bool | None
    reasoning_effort: str | None
    effective_effort: str
    token_ids: tuple[int, ...]
    token_ids_sha256: str


def _hash_token_ids(token_ids: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(",".join(str(t) for t in token_ids).encode("ascii"))
    return h.hexdigest()


def verify_template_string_parity(
    messages: Sequence[Mapping[str, Any]],
    *,
    actor_renderer: Callable[..., str],
    rollout_renderer: Callable[..., str],
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
    add_generation_prompt: bool = True,
) -> TemplateStringParityReport:
    """Verify rendered prompt-string parity between two independent renderers (string-only)."""
    opts = ChatTemplateOptions(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        add_generation_prompt=add_generation_prompt,
    )
    actor_prompt = actor_renderer(
        messages,
        enable_thinking=opts.enable_thinking,
        reasoning_effort=opts.reasoning_effort,
        preserve_thinking=opts.preserve_thinking,
        add_generation_prompt=opts.add_generation_prompt,
    )
    rollout_prompt = rollout_renderer(
        messages,
        enable_thinking=opts.enable_thinking,
        reasoning_effort=opts.reasoning_effort,
        preserve_thinking=opts.preserve_thinking,
        add_generation_prompt=opts.add_generation_prompt,
    )
    if actor_prompt != rollout_prompt:
        diff_idx = next(
            (
                i
                for i, (a, b) in enumerate(zip(actor_prompt, rollout_prompt, strict=False))
                if a != b
            ),
            min(len(actor_prompt), len(rollout_prompt)),
        )
        raise TemplateParityError(
            f"Actor (verl) and rollout (vLLM) prompts diverged at char {diff_idx}: "
            f"actor={actor_prompt[diff_idx : diff_idx + 32]!r} vs "
            f"rollout={rollout_prompt[diff_idx : diff_idx + 32]!r}."
        )
    return TemplateStringParityReport(
        enable_thinking=opts.enable_thinking,
        reasoning_effort=opts.reasoning_effort,
        effective_effort=opts.effective_effort,
        prompt=actor_prompt,
        prompt_sha256=hashlib.sha256(actor_prompt.encode("utf-8")).hexdigest(),
    )


def verify_actor_rollout_template_parity(
    messages: Sequence[Mapping[str, Any]],
    *,
    actor_tokenize_messages: Callable[..., Sequence[int]],
    rollout_tokenize_messages: Callable[..., Sequence[int]],
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
    add_generation_prompt: bool = True,
    tools: Sequence[Any] | None = None,
) -> TemplateParityReport:
    """Verify exact message-level token-ID parity between independent actor and rollout tokenizers.

    Requires two explicit message-level token-ID callables (e.g., each side's
    ``apply_chat_template(messages, tokenize=True, ...)``). Never falls back to a shared
    flat-string ``encode()`` call, which would mask per-segment tokenization differences
    (such as leading newlines or user-supplied special-token strings like ``<|im_end|>``).
    """
    if not callable(actor_tokenize_messages) or not callable(rollout_tokenize_messages):
        raise TypeError(
            "actor_tokenize_messages and rollout_tokenize_messages must both be callable."
        )
    opts = ChatTemplateOptions(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        add_generation_prompt=add_generation_prompt,
    )
    kwargs: dict[str, Any] = {
        "enable_thinking": opts.enable_thinking,
        "reasoning_effort": opts.reasoning_effort,
        "preserve_thinking": opts.preserve_thinking,
        "add_generation_prompt": opts.add_generation_prompt,
    }
    if tools is not None:
        kwargs["tools"] = tools

    actor_ids = tuple(int(t) for t in actor_tokenize_messages(messages, **kwargs))
    rollout_ids = tuple(int(t) for t in rollout_tokenize_messages(messages, **kwargs))

    if actor_ids != rollout_ids:
        diff_idx = next(
            (i for i, (a, b) in enumerate(zip(actor_ids, rollout_ids, strict=False)) if a != b),
            min(len(actor_ids), len(rollout_ids)),
        )
        actor_tok = actor_ids[diff_idx] if diff_idx < len(actor_ids) else None
        rollout_tok = rollout_ids[diff_idx] if diff_idx < len(rollout_ids) else None
        raise TemplateParityError(
            f"Actor and rollout token IDs diverged at index {diff_idx}: "
            f"actor_tok={actor_tok} (len={len(actor_ids)}) vs "
            f"rollout_tok={rollout_tok} (len={len(rollout_ids)})."
        )

    return TemplateParityReport(
        enable_thinking=opts.enable_thinking,
        reasoning_effort=opts.reasoning_effort,
        effective_effort=opts.effective_effort,
        token_ids=actor_ids,
        token_ids_sha256=_hash_token_ids(actor_ids),
    )
