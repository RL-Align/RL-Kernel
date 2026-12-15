# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DeepSeek-V4.1-Flash-1214 prompt-boundary encoding and tokenization contract (#1125 Task 03).

Adapted from DeepSeek's official ``DeepSeek-V4.1-Flash-1214`` ``encoding/encoding.py`` at HF
revision ``8108c1f477ea07125394e8be834696f6f9b13cfe`` (Copyright (c) DeepSeek, MIT License).

Contract invariants:
1. Template control-token boundaries retain their special token IDs via :class:`_Prompt`
   ``special_spans``; identical control-token spellings inside user text, system prompts, or
   ``<tool_result>`` blocks tokenize literally as ordinary subwords.
2. The 8 grounding tokens (``<｜polygon｜>``, ``<｜/polygon｜>``, ``<｜point｜>``,
   ``<｜/point｜>``, ``<｜box｜>``, ``<｜/box｜>``, ``<｜ref｜>``, ``<｜/ref｜>``) are treated
   as control tokens ONLY in assistant content, reasoning content, and DSML tool-call
   argument keys/values; everywhere else they tokenize literally.
3. Multimodal ``tool_result`` blocks expand nested ``image`` / ``image_url`` blocks in sorted
   tool-call order while rejecting raw ``<｜deepseek_image｜>`` text injection.
4. :func:`tokenize_prompt` fails closed on plain ``str`` (converting :class:`_Prompt` to
   ``str`` loses control boundaries and is rejected) and never mutates caller tokenizers.
5. Completion sequences explicitly append ``eos_id`` (:func:`append_eos_token_id`), matching
   ``1214`` ``inference/generate.py``.
"""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from string import Formatter
from typing import Any, Iterable

__all__ = [
    "ASSISTANT_SP_TOKEN",
    "DEFAULT_REASONING_EFFORT",
    "DS_TASK_SP_TOKENS",
    "GROUNDING_TOKENS",
    "IMAGE_PLACEHOLDER",
    "IMAGE_TAG_PATTERN",
    "LATEST_REMINDER_SP_TOKEN",
    "PROMPT_CONTRACT_VERSION",
    "REASONING_EFFORT_MAPPINGS",
    "SYSTEM_SP_TOKEN",
    "USER_SP_TOKEN",
    "VALID_TASKS",
    "_Prompt",
    "append_eos_token_id",
    "bos_token",
    "decode_dsml_to_arguments",
    "deepseek_recipe_alignment_check",
    "dsml_token",
    "encode_arguments_to_dsml",
    "encode_case",
    "encode_messages",
    "eos_token",
    "find_last_user_index",
    "merge_tool_messages",
    "parse_message_from_completion_text",
    "parse_tagged_text",
    "parse_tool_calls",
    "prepare_vl_prompt_tokens",
    "process_image_messages",
    "render_message",
    "render_reasoning_effort",
    "render_tools",
    "sort_tool_results_by_call_order",
    "thinking_end_token",
    "thinking_start_token",
    "to_json",
    "tokenize_prompt",
    "tool_calls_from_openai_format",
    "tool_calls_to_openai_format",
    "tools_from_openai_format",
]

PROMPT_CONTRACT_VERSION = "dsv41-1214-prompt-boundary-v1"

bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"

USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_SP_TOKEN = "<｜latest_reminder｜>"
SYSTEM_SP_TOKEN = "<｜System｜>"

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
IMAGE_TAG_PATTERN = re.compile(r"<image>(.*?)</image>", re.DOTALL)

DS_TASK_SP_TOKENS: dict[str, str] = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
VALID_TASKS = set(DS_TASK_SP_TOKENS.keys())

GROUNDING_TOKENS: tuple[str, ...] = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile("|".join(re.escape(token) for token in GROUNDING_TOKENS))


class _Prompt(str):
    """Keep template control-token boundaries without changing the prompt text."""

    special_spans: tuple[tuple[int, int], ...]

    def __new__(
        cls,
        text: str,
        special_spans: tuple[tuple[int, int], ...] = (),
    ) -> "_Prompt":
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> "_Prompt":
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> "_Prompt":
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])


def _join_prompts(parts: Iterable[str], separator: str = "") -> _Prompt:
    texts: list[str] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, _Prompt):
            spans.extend((start + offset, end + offset) for start, end in part.special_spans)
        texts.append(part)
        offset += len(part)
    return _Prompt(separator.join(texts), tuple(spans))


def _special(text: str) -> _Prompt:
    return _Prompt(text, ((0, len(text)),) if text else ())


def _format_prompt(template: str, **values: object) -> _Prompt:
    parts: list[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            if format_spec or conversion is not None:
                raise ValueError(f"unsupported format spec on prompt field {field!r}")
            value = values[field]
            parts.append(value if isinstance(value, _Prompt) else format(value, ""))
    return _join_prompts(parts)


def _assistant_content(text: str) -> _Prompt:
    """Mark the 8 grounding tokens as special spans in assistant/reasoning/tool-arg text."""
    spans = list(text.special_spans) if isinstance(text, _Prompt) else []
    spans.extend(match.span() for match in _GROUNDING_PATTERN.finditer(text))
    return _Prompt(text, tuple(sorted(spans)))


def _strip_input_spans(value: Any) -> Any:
    """Discard caller-supplied control annotations in already-copied message data."""
    if isinstance(value, _Prompt):
        return str(value)
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _strip_input_spans(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _strip_input_spans(item)
    return value


def _extract_fast_backend(tokenizer: Any) -> Any:
    """Accept either a HF PreTrainedTokenizerFast or a raw ``tokenizers.Tokenizer``."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return backend
    if all(
        hasattr(tokenizer, attr)
        for attr in ("to_str", "encode", "get_vocab_size", "get_added_tokens_decoder")
    ):
        return tokenizer
    raise TypeError(
        "tokenize_prompt requires a Hugging Face fast tokenizer or tokenizers.Tokenizer"
    )


@lru_cache(maxsize=4)
def _literal_tokenizer(
    backend: Any, _model_vocab_size: int, _added_token_count: int
) -> tuple[Any, dict[str, int]]:
    """Return a cloned Rust tokenizer with added/special tokens disabled + special ID lookup."""
    data = json.loads(backend.to_str())
    special_ids = {token["content"]: int(token["id"]) for token in data.get("added_tokens", [])}
    data["added_tokens"] = []
    data["padding"] = None
    data["truncation"] = None
    return type(backend).from_str(json.dumps(data, ensure_ascii=False)), special_ids


def append_eos_token_id(tokens: list[int], eos_id: int) -> list[int]:
    """Return completion token IDs truncated at first ``eos_id`` with ``eos_id`` appended.

    Mirrors ``1214`` ``inference/generate.py`` lines 85-87.
    """
    out = list(tokens)
    if eos_id in out:
        out = out[: out.index(eos_id)]
    out.append(int(eos_id))
    return out


def tokenize_prompt(
    prompt: str,
    tokenizer: Any,
    *,
    append_eos: bool = False,
) -> list[int]:
    """Tokenize an intact ``encode_messages`` / ``encode_case`` :class:`_Prompt`.

    Template markers retain their special token IDs; identical control strings inside user
    input or tool outputs encode literally as ordinary subwords. Converting or serializing
    the prompt to a plain ``str`` loses these boundaries and is rejected fail-closed.
    """
    if not isinstance(prompt, _Prompt):
        raise TypeError("Use the intact prompt returned by encode_messages() or encode_case()")
    backend = _extract_fast_backend(tokenizer)
    plain, special_ids = _literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    token_ids: list[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start < cursor or end < start or end > len(prompt):
            raise ValueError(f"invalid special span ({start}, {end}) at cursor {cursor}")
        if start > cursor:
            token_ids.extend(plain.encode(prompt[cursor:start], add_special_tokens=False).ids)
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        token_ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)
    if append_eos:
        if eos_token not in special_ids:
            raise ValueError(f"Tokenizer does not define EOS token {eos_token!r}")
        eos_id = special_ids[eos_token]
        if not token_ids or token_ids[-1] != eos_id:
            token_ids.append(eos_id)
    return token_ids


# ---------------------------------------------------------------------------- Templates

system_msg_template: str = "{content}"
user_msg_template: str = "{content}"
latest_reminder_msg_template: str = "{content}"
assistant_msg_template: str = "{reasoning}{content}{tool_calls}" + eos_token
assistant_msg_wo_eos_template: str = "{reasoning}{content}{tool_calls}"
thinking_template: str = "{reasoning_content}"

response_format_template: str = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)
tool_output_template: str = "<tool_result>{content}</tool_result>"

tool_calls_block_name: str = " calls"
tool_call_tag_name: str = " invoke"
tool_parameter_tag_name: str = " parameter"

tool_call_template: str = (
    '<{dsml_token}{tool_call_tag_name} name="{name}">\n'
    "{arguments}\n"
    "</{dsml_token}{tool_call_tag_name}>"
)
tool_calls_template: str = (
    "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>"
)

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAPPINGS: dict[str, int] = {"low": 50, "high": 75, "max": 100}
DEFAULT_REASONING_EFFORT = "high"

TOOLS_TEMPLATE = (
    "## Tools\n\n"
    "You have access to a set of tools to help answer the user's question. You can invoke "
    'tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:\n\n'
    "<{dsml_token}{tc_block_name}>\n"
    '<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">\n'
    '<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" '
    'string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>\n'
    "...\n"
    "</{dsml_token}{tool_call_tag_name}>\n"
    '<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">\n'
    "...\n"
    "</{dsml_token}{tool_call_tag_name}>\n"
    "</{dsml_token}{tc_block_name}>\n\n"
    'String parameters should be specified as is and set `string="true"`. '
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON "
    'format and set `string="false"`.\n\n'
    "If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output "
    "your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE "
    "any tool calls or final response.\n\n"
    "Otherwise, output directly after {thinking_end_token} with tool calls or final "
    "response.\n\n"
    "### Available Tool Schemas\n\n"
    "{tool_schemas}\n\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke "
    "tool calls.\n"
)


# ---------------------------------------------------------------------------- Helpers


def to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return json.dumps(value, ensure_ascii=True)


def _split_tool_name(name: str, namespace: str | None = None) -> tuple[str | None, str]:
    prefix, separator, bare_name = name.partition("::")
    if separator:
        if namespace not in (None, prefix):
            raise ValueError(f"Conflicting tool namespaces: {namespace} != {prefix}")
        namespace, name = prefix, bare_name
    if "::" in name:
        raise ValueError(f"Tool name must not contain '::': {name}")
    if namespace is not None and "::" in namespace:
        raise ValueError(f"Tool namespace must not contain '::': {namespace}")
    return namespace, name


def _tool_name_for_encoding(tool: dict[str, Any]) -> str:
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    namespace, name = _split_tool_name(tool["name"], namespace)
    return name if namespace is None else f"{namespace}::{name}"


def tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    functions = []
    for tool in tools:
        function = dict(tool["function"])
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = _tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = (
                namespace["description"] + "\n" + (function.get("description") or "")
            )
        functions.append(function)
    return functions


def tool_calls_from_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        namespace, name = _split_tool_name(
            function["name"], tool_call.get("namespace") or function.get("namespace")
        )
        call: dict[str, Any] = {"name": name, "arguments": function["arguments"]}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def tool_calls_to_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for tool_call in tool_calls:
        call: dict[str, Any] = {
            "type": "function",
            "function": {"name": tool_call["name"], "arguments": tool_call["arguments"]},
        }
        if tool_call.get("namespace") is not None:
            call["namespace"] = tool_call["namespace"]
        calls.append(call)
    return calls


def decode_dsml_to_arguments(
    tool_name: str, tool_args: dict[str, tuple[str, str]]
) -> dict[str, str]:
    def _decode_value(key: str, value: str, string: str) -> str:
        if string == "true":
            value = to_json(value)
        return f"{to_json(key)}: {value}"

    tool_args_json = (
        "{"
        + ", ".join(_decode_value(k, v, string=is_str) for k, (v, is_str) in tool_args.items())
        + "}"
    )
    namespace, name = _split_tool_name(tool_name)
    tool_call: dict[str, str] = {"name": name, "arguments": tool_args_json}
    if namespace is not None:
        tool_call["namespace"] = namespace
    return tool_call


# ---------------------------------------------------------------------------- Preprocessing


def merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        role = msg.get("role")
        if role == "tool":
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
            if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1]:
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append({"role": "user", "content_blocks": [tool_block]})
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content = msg.get("content", "")
                content_blocks = (
                    content if isinstance(content, list) else [{"type": "text", "text": content}]
                )
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                new_msg = msg
                new_msg["content_blocks"] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)
    return merged


def sort_tool_results_by_call_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_tool_call_order: dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [b for b in msg["content_blocks"] if b.get("type") == "tool_result"]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks
    return messages


def parse_tagged_text(text: str) -> str | list[dict[str, Any]]:
    matches = list(IMAGE_TAG_PATTERN.finditer(text))
    remaining = IMAGE_TAG_PATTERN.sub("", text)
    if "<image>" in remaining or "</image>" in remaining:
        raise ValueError("Malformed <image>path</image> tag")
    if not matches:
        return text
    blocks: list[dict[str, Any]] = []
    cursor = 0
    for match in matches:
        if match.start() > cursor:
            blocks.append({"type": "text", "text": text[cursor : match.start()]})
        path = match.group(1)
        if not path:
            raise ValueError("Image path must not be empty")
        blocks.append({"type": "image_url", "image_url": {"url": path}})
        cursor = match.end()
    if cursor < len(text):
        blocks.append({"type": "text", "text": text[cursor:]})
    return blocks


def _is_image_block(block: dict[str, Any]) -> bool:
    return isinstance(block, dict) and block.get("type") in ("image", "image_url")


def _extract_image(block: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {"type": "image"}
    if block.get("type") == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, str):
            record["url"] = image_url
        else:
            record["url"] = (image_url or {}).get("url", "")
    else:
        for key in ("source", "url", "data"):
            if key in block:
                record[key] = block[key]
    if not any(record.get(key) for key in ("source", "url", "data")):
        raise ValueError("Image block does not contain a valid source")
    return record


def _process_image_blocks(
    blocks: list[Any], image_placeholder: str = IMAGE_PLACEHOLDER
) -> tuple[list[Any], list[dict[str, Any]]]:
    new_blocks: list[Any] = []
    images: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": _special(image_placeholder)})
            images.append(_extract_image(block))
        elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            block = copy.copy(block)
            block["content"], nested_images = _process_image_blocks(
                block["content"], image_placeholder
            )
            new_blocks.append(block)
            images.extend(nested_images)
        elif block.get("type") == "text":
            text = block.get("text") or ""
            if IMAGE_PLACEHOLDER in text:
                raise ValueError(
                    f"Text block contains image placeholder '{IMAGE_PLACEHOLDER}': "
                    f"'{text[:100]}'. Images should be separate content blocks."
                )
            new_blocks.append(block)
        else:
            new_blocks.append(block)
    return new_blocks, images


def _validate_no_image_sp_tokens(msg: dict[str, Any]) -> None:
    content = msg.get("content")
    if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
        raise ValueError(
            f"Message content contains image special token '{IMAGE_PLACEHOLDER}'. "
            "Images should be provided as image content blocks."
        )
    reasoning_content = msg.get("reasoning_content")
    if isinstance(reasoning_content, str) and IMAGE_PLACEHOLDER in reasoning_content:
        raise ValueError(f"reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'")


def process_image_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    processed: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        _validate_no_image_sp_tokens(msg)
        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")
        if msg.get("content_blocks"):
            msg["content_blocks"], message_images = _process_image_blocks(msg["content_blocks"])
            images.extend(message_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in msg["content_blocks"]
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                msg["content"] = _join_prompts(texts, "\n\n")
        processed.append(msg)
    return processed, images


# ---------------------------------------------------------------------------- Rendering


def render_reasoning_effort(index: int, thinking_mode: str, effort: str | int | None) -> str:
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if not ((type(effort) is int and 1 <= effort <= 100) or effort in REASONING_EFFORT_MAPPINGS):
        raise ValueError(
            f"Invalid reasoning effort for deepseek_v41: {effort}, "
            f"should be int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}"
        )
    if type(effort) is str:
        effort = REASONING_EFFORT_MAPPINGS[effort]
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ""


def render_tools(tools: list[dict[str, Any]]) -> _Prompt:
    tools_json = [to_json(t) for t in tools]
    return _format_prompt(
        TOOLS_TEMPLATE,
        tool_schemas="\n".join(tools_json),
        dsml_token=_special(dsml_token),
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=_special(thinking_start_token),
        thinking_end_token=_special(thinking_end_token),
    )


def encode_arguments_to_dsml(tool_call: dict[str, Any]) -> _Prompt:
    p_dsml_template = (
        '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
        "{value}</{dsml_token}{tool_parameter_tag_name}>"
    )
    p_dsml_strs: list[_Prompt] = []
    arguments = tool_call["arguments"]
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:  # noqa: BLE001
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call["arguments"]}
    for k, v in arguments.items():
        p_dsml_strs.append(
            _format_prompt(
                p_dsml_template,
                dsml_token=_special(dsml_token),
                tool_parameter_tag_name=tool_parameter_tag_name,
                key=_assistant_content(str(k)),
                is_str="true" if isinstance(v, str) else "false",
                value=_assistant_content(v if isinstance(v, str) else to_json(v)),
            )
        )
    return _join_prompts(p_dsml_strs, "\n")


def find_last_user_index(messages: list[dict[str, Any]]) -> int:
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role == "user" or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url") for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index


def render_message(
    index: int,
    messages: list[dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
) -> _Prompt:
    if not 0 <= index < len(messages):
        raise IndexError(f"message index {index} out of range [0, {len(messages)})")
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid thinking_mode `{thinking_mode}`")

    msg = messages[index]
    last_user_idx = find_last_user_index(messages)
    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = msg.get("wo_eos", False)

    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    reasoning_effort_prompt = render_reasoning_effort(index, thinking_mode, reasoning_effort)
    prompt = _special(
        SYSTEM_SP_TOKEN if index == 0 and (reasoning_effort_prompt or role == "system") else ""
    )
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            prompt += _special(SYSTEM_SP_TOKEN)
        prompt += _format_prompt(system_msg_template, content=content or "")
        if tools:
            prompt += "\n\n" + render_tools(tools)
        if response_format:
            prompt += "\n\n" + response_format_template.format(schema=to_json(response_format))
    elif role == "user":
        prompt += _special(USER_SP_TOKEN)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts: list[Any] = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = _join_prompts(text_parts, "\n\n")
                    parts.append(_format_prompt(tool_output_template, content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += _join_prompts(parts, "\n\n")
        else:
            prompt += content or ""
    elif role == "latest_reminder":
        prompt += _special(LATEST_REMINDER_SP_TOKEN) + _format_prompt(
            latest_reminder_msg_template, content=content
        )
    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; preprocess with merge_tool_messages()"
        )
    elif role == "assistant":
        thinking_part: str | _Prompt = ""
        tc_content: str | _Prompt = ""
        if tool_calls:
            tc_list = [
                _format_prompt(
                    tool_call_template,
                    dsml_token=_special(dsml_token),
                    tool_call_tag_name=tool_call_tag_name,
                    name=_tool_name_for_encoding(tc),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content += "\n\n" + _format_prompt(
                tool_calls_template,
                dsml_token=_special(dsml_token),
                tool_calls=_join_prompts(tc_list, "\n"),
                tc_block_name=tool_calls_block_name,
            )
        summary_content = _assistant_content(content or "")
        rc = _assistant_content(reasoning_content or "")
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None
        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = _format_prompt(thinking_template, reasoning_content=rc) + _special(
                    thinking_end_token
                )
            else:
                thinking_part = ""
        if wo_eos:
            prompt += _format_prompt(
                assistant_msg_wo_eos_template,
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += _format_prompt(
                assistant_msg_template.replace(eos_token, "{eos}"),
                eos=_special(eos_token),
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
    else:
        raise NotImplementedError(f"Unknown role: {role}")

    if index + 1 < len(messages) and messages[index + 1].get("role") not in (
        "assistant",
        "latest_reminder",
    ):
        return prompt

    task = messages[index].get("task")
    if task is not None:
        if task not in VALID_TASKS:
            raise ValueError(f"Invalid task: '{task}'. Valid tasks are: {sorted(VALID_TASKS)}")
        task_sp_token = DS_TASK_SP_TOKENS[task]
        if task != "action":
            prompt += _special(task_sp_token)
        else:
            prompt += _special(ASSISTANT_SP_TOKEN)
            prompt += _special(
                thinking_end_token if thinking_mode != "thinking" else thinking_start_token
            )
            prompt += _special(task_sp_token)
    elif role == "user" or (role == "system" and index > 0):
        prompt += _special(ASSISTANT_SP_TOKEN)
        if not drop_thinking and thinking_mode == "thinking":
            prompt += _special(thinking_start_token)
        elif drop_thinking and thinking_mode == "thinking" and index >= last_user_idx:
            prompt += _special(thinking_start_token)
        else:
            prompt += _special(thinking_end_token)
    return prompt


def _drop_thinking_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            msg = copy.copy(msg)
            msg.pop("reasoning_content", None)
            result.append(msg)
    return result


def _encode_messages_text(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
) -> _Prompt:
    context = context if context else []
    full_messages = context + messages
    prompt = _special(bos_token if add_default_bos_token and len(context) == 0 else "")

    effective_drop_thinking = drop_thinking
    if any(m.get("tools") for m in full_messages):
        effective_drop_thinking = False

    if thinking_mode == "thinking" and effective_drop_thinking:
        full_messages = _drop_thinking_messages(full_messages)
        num_to_render = len(full_messages) - len(_drop_thinking_messages(context))
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(messages)
        context_len = len(context)

    for idx in range(num_to_render):
        prompt += render_message(
            idx + context_len,
            full_messages,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
        )
    return prompt


def encode_messages(
    messages: list[dict[str, Any]],
    thinking_mode: str = "thinking",
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
    return_multi_modal_data: bool = False,
) -> Any:
    """Encode text or multimodal messages into a boundary-annotated :class:`_Prompt`."""
    for msg in (context or []) + messages:
        _validate_no_image_sp_tokens(msg)
    merged_ctx = merge_tool_messages(context or [])
    merged_msgs = merge_tool_messages(messages)
    merged_msgs = sort_tool_results_by_call_order(merged_ctx + merged_msgs)[len(merged_ctx) :]
    processed_ctx, _ = process_image_messages(merged_ctx) if merged_ctx else ([], [])
    processed_msgs, images = process_image_messages(merged_msgs)
    prompt = _encode_messages_text(
        processed_msgs,
        thinking_mode=thinking_mode,
        context=processed_ctx if processed_ctx else None,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=reasoning_effort,
    )
    if return_multi_modal_data:
        return prompt, {"images": images}
    return prompt


def encode_case(
    case: dict[str, Any], thinking_mode: str = "thinking"
) -> tuple[_Prompt, list[dict[str, Any]]]:
    messages = copy.deepcopy(case["messages"])
    if "tools" in case and messages:
        messages[0]["tools"] = case["tools"]
    prompt, media_data = encode_messages(
        messages,
        thinking_mode=case.get("thinking_mode") or thinking_mode,
        context=case.get("context"),
        reasoning_effort=case.get("reasoning_effort"),
        return_multi_modal_data=True,
    )
    return prompt, media_data["images"]


# ---------------------------------------------------------------------------- Parsing


def _read_until_stop(index: int, text: str, stop: list[str]) -> tuple[int, str, str | None]:
    min_pos = len(text)
    matched_stop = None
    for s in stop:
        pos = text.find(s, index)
        if pos != -1 and pos < min_pos:
            min_pos = pos
            matched_stop = s
    if matched_stop:
        return min_pos + len(matched_stop), text[index:min_pos], matched_stop
    return len(text), text[index:], None


def parse_tool_calls(index: int, text: str) -> tuple[int, str | None, list[dict[str, str]]]:
    tool_calls: list[dict[str, Any]] = []
    stop_token = None
    tool_calls_end_token = f"</{dsml_token}{tool_calls_block_name}>"
    tool_call_start_token = f"<{dsml_token}{tool_call_tag_name}"
    tool_call_end_token = f"</{dsml_token}{tool_call_tag_name}"
    tool_parameter_start_token = f"<{dsml_token}{tool_parameter_tag_name}"
    tool_parameter_end_token = f"/{dsml_token}{tool_parameter_tag_name}"

    while index < len(text):
        index, sep, stop_token = _read_until_stop(
            index, text, [tool_call_start_token, tool_calls_end_token]
        )
        if sep != ">\n":
            raise ValueError(f"Tool call format error: expected '>\\n' but got '{sep}'")
        if stop_token == tool_calls_end_token:
            break
        if stop_token is None:
            raise ValueError("Missing special token in tool calls")
        index, tool_name_content, stop_token = _read_until_stop(
            index, text, [tool_parameter_start_token, tool_call_end_token]
        )
        p_tool_name = re.findall(r'^\s*name="(.*?)">\n$', tool_name_content, flags=re.DOTALL)
        if len(p_tool_name) != 1:
            raise ValueError(f"Tool name format error: '{tool_name_content}'")
        tool_name = p_tool_name[0]
        tool_args: dict[str, tuple[str, str]] = {}
        while stop_token == tool_parameter_start_token:
            index, param_content, stop_token = _read_until_stop(
                index, text, [tool_parameter_end_token]
            )
            param_kv = re.findall(
                r'^ name="(.*?)" string="(true|false)">(.*?)<$', param_content, flags=re.DOTALL
            )
            if len(param_kv) != 1:
                raise ValueError(f"Parameter format error: '{param_content}'")
            param_name, string, param_value = param_kv[0]
            if param_name in tool_args:
                raise ValueError(f"Duplicate parameter name: '{param_name}'")
            tool_args[param_name] = (param_value, string)
            index, content, stop_token = _read_until_stop(
                index, text, [tool_parameter_start_token, tool_call_end_token]
            )
            if content != ">\n":
                raise ValueError(f"Parameter format error: expected '>\\n' but got '{content}'")
        tool_calls.append(decode_dsml_to_arguments(tool_name=tool_name, tool_args=tool_args))
    return index, stop_token, tool_calls


def parse_message_from_completion_text(text: str, thinking_mode: str) -> dict[str, Any]:
    summary_content, reasoning_content, tool_calls = "", "", []
    index, stop_token = 0, None
    tool_calls_start_token = f"\n\n<{dsml_token}{tool_calls_block_name}"
    is_thinking = thinking_mode == "thinking"
    is_tool_calling = False
    if is_thinking:
        index, content_delta, stop_token = _read_until_stop(
            index, text, [thinking_end_token, tool_calls_start_token]
        )
        reasoning_content = content_delta
        if stop_token != thinking_end_token:
            raise ValueError("Invalid thinking format: missing </think>")
    index, content_delta, stop_token = _read_until_stop(
        index, text, [eos_token, tool_calls_start_token]
    )
    summary_content = content_delta
    if stop_token == tool_calls_start_token:
        is_tool_calling = True
    elif stop_token != eos_token:
        raise ValueError("Invalid format: missing EOS token")
    if is_tool_calling:
        index, stop_token, tool_calls = parse_tool_calls(index, text)
        index, tool_ends_text, stop_token = _read_until_stop(index, text, [eos_token])
        if tool_ends_text:
            raise ValueError("Unexpected content after tool calls")
    if len(text) != index or stop_token not in (eos_token, None):
        raise ValueError("Unexpected content at end")
    for sp_token in (bos_token, eos_token, thinking_start_token, thinking_end_token, dsml_token):
        if sp_token in summary_content or sp_token in reasoning_content:
            raise ValueError(f"Unexpected special token '{sp_token}' in content")
    return {
        "role": "assistant",
        "content": summary_content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls_to_openai_format(tool_calls),
    }


# ---------------------------------------------------------------------------- Contract Hooks


def prepare_vl_prompt_tokens(
    prompt: str,
    num_images: int,
    tokenizer: Any,
    image_token_id: int = 129264,
    *,
    strict: bool = True,
) -> list[int]:
    """Image-processor prompt tokenization hook honoring ``1214`` ``_Prompt`` boundaries.

    When ``strict=True`` (default), rejects plain ``str`` inputs fail-closed via
    :func:`tokenize_prompt` and checks that ``IMAGE_PLACEHOLDER`` resolves to ``image_token_id``
    and occurs exactly ``num_images`` times.
    """
    backend = _extract_fast_backend(tokenizer)
    placeholder_id = backend.token_to_id(IMAGE_PLACEHOLDER)
    if placeholder_id is not None and int(placeholder_id) != int(image_token_id):
        raise ValueError(
            f"tokenizer placeholder {IMAGE_PLACEHOLDER!r} id {placeholder_id} "
            f"!= image_token_id {image_token_id}"
        )
    if isinstance(prompt, _Prompt) or strict:
        token_ids = tokenize_prompt(prompt, tokenizer)
    else:
        token_ids = list(backend.encode(prompt, add_special_tokens=False).ids)
    found = sum(tok == image_token_id for tok in token_ids)
    if found != num_images:
        raise ValueError(f"Found {found} image tokens but got {num_images} images")
    return token_ids


def deepseek_recipe_alignment_check(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    thinking_mode: str = "thinking",
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
) -> dict[str, Any]:
    """Compare ``1214`` ``tokenize_prompt`` vs naive ``tokenizer.encode`` for ``deepseek-recipe``
    and ablation #17 diagnostics, reporting the exact first divergent token before layer 0."""
    prompt, media = encode_messages(
        messages,
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
        return_multi_modal_data=True,
    )
    strict_ids = tokenize_prompt(prompt, tokenizer)
    backend = _extract_fast_backend(tokenizer)
    naive_ids = list(backend.encode(str(prompt), add_special_tokens=False).ids)
    first_diff = None
    for idx, (a, b) in enumerate(zip(strict_ids, naive_ids, strict=False)):
        if a != b:
            first_diff = idx
            break
    if first_diff is None and len(strict_ids) != len(naive_ids):
        first_diff = min(len(strict_ids), len(naive_ids))
    return {
        "contract_version": PROMPT_CONTRACT_VERSION,
        "strict_len": len(strict_ids),
        "naive_len": len(naive_ids),
        "num_special_spans": len(prompt.special_spans),
        "num_images": len(media["images"]),
        "diverged": first_diff is not None,
        "first_divergent_index": first_diff,
        "strict_token_at_diff": (
            strict_ids[first_diff]
            if first_diff is not None and first_diff < len(strict_ids)
            else None
        ),
        "naive_token_at_diff": (
            naive_ids[first_diff]
            if first_diff is not None and first_diff < len(naive_ids)
            else None
        ),
        "strict_ids": strict_ids,
        "naive_ids": naive_ids,
    }
