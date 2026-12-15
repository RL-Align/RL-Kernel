# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM rollout prompt-boundary bridge for DeepSeek-V4.1-Flash-1214 (#1125 Task 03).

Ensures vLLM rollout inputs use the exact same ``1214`` ``_Prompt`` / ``tokenize_prompt``
boundary token IDs as the ``verl`` trainer and ``deepseek-recipe``, rejecting plain ``str``
prompts that would silently collapse literal control-token spellings inside user/tool text.
Nothing here imports vLLM so unit tests run cleanly on CPU.
"""

from __future__ import annotations

from typing import Any

from rl_engine.models.deepseek_v41.prompt_encoding import (
    PROMPT_CONTRACT_VERSION,
    _Prompt,
    append_eos_token_id,
    encode_messages,
    prepare_vl_prompt_tokens,
    tokenize_prompt,
)

__all__ = [
    "PROMPT_CONTRACT_VERSION",
    "tokenize_dsv41_messages",
    "tokenize_dsv41_prompt",
    "validate_rollout_prompt_contract",
]


def tokenize_dsv41_messages(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    thinking_mode: str = "thinking",
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
    append_eos: bool = False,
    image_token_id: int = 129264,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Encode and tokenize conversation messages for vLLM DSv4.1-1214 rollout.

    Returns ``(token_ids, image_records)`` using the strict ``_Prompt`` boundary contract.
    """
    prompt, media = encode_messages(
        messages,
        thinking_mode=thinking_mode,
        context=context,
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
        return_multi_modal_data=True,
    )
    images = media["images"]
    if images:
        token_ids = prepare_vl_prompt_tokens(
            prompt, len(images), tokenizer, image_token_id=image_token_id, strict=True
        )
        if append_eos:
            token_ids = tokenize_prompt(prompt, tokenizer, append_eos=True)
    else:
        token_ids = tokenize_prompt(prompt, tokenizer, append_eos=append_eos)
    return token_ids, images


def tokenize_dsv41_prompt(
    prompt: _Prompt,
    tokenizer: Any,
    *,
    append_eos: bool = False,
    eos_id: int | None = None,
) -> list[int]:
    """Tokenize an intact ``_Prompt`` for vLLM rollout; fails closed on plain ``str``."""
    ids = tokenize_prompt(prompt, tokenizer, append_eos=append_eos and eos_id is None)
    if append_eos and eos_id is not None:
        return append_eos_token_id(ids, eos_id)
    return ids


def validate_rollout_prompt_contract(
    rollout_token_ids: list[int],
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    thinking_mode: str = "thinking",
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
) -> None:
    """Fail closed if vLLM rollout token IDs diverge from the ``1214`` prompt boundary contract."""
    expected, _ = tokenize_dsv41_messages(
        messages,
        tokenizer,
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
    )
    if list(rollout_token_ids) != expected:
        first = next(
            (
                i
                for i, (a, b) in enumerate(zip(rollout_token_ids, expected, strict=False))
                if a != b
            ),
            min(len(rollout_token_ids), len(expected)),
        )
        raise ValueError(
            f"rollout prompt token IDs violate {PROMPT_CONTRACT_VERSION} at index {first}: "
            f"got len={len(rollout_token_ids)}, expected len={len(expected)}"
        )
