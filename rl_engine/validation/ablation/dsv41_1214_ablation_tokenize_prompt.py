# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DeepSeek-V4.1-Flash-1214 prompt ablation (#1125, row 17).

Compare IDs before image expansion, completion handling or layer zero. The
reference-only path also works on staging branches without the row 03 bridge.
Only the fixed synthetic messages below are included in reports.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from itertools import zip_longest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator

import tokenizers

REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
# Independent reference pins. The 1017 tokenizer has the very same digest.
SHA256 = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "model.safetensors.index.json": (
        "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e"
    ),
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "encoding/encoding.py": "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
}
GROUNDING = tuple(
    f"<｜{p}{tag}｜>" for tag in ("polygon", "point", "box", "ref") for p in ("", "/")
)
ASSISTANT = "<｜Assistant｜>"
EOS = "<｜end▁of▁sentence｜>"
CONTROLS = (
    "<｜begin▁of▁sentence｜>",
    EOS,
    "<｜System｜>",
    "<｜User｜>",
    ASSISTANT,
    "<think>",
    "</think>",
    "｜DSML｜",
)
IMAGE_ID = 129264


def load_reference(meta: Path) -> tuple[ModuleType, SimpleNamespace]:
    """Use the verified bytes themselves, including for Python (ignore local .pyc files)."""
    files = {}
    for name, digest in SHA256.items():
        data = (meta / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} does not match 1214@{REVISION}")
        files[name] = data
    source = "encoding/encoding.py"
    official = ModuleType("official_dsv41_1214")
    exec(compile(files[source], str(meta / source), "exec"), vars(official))
    backend = tokenizers.Tokenizer.from_buffer(files["tokenizer.json"])
    return official, SimpleNamespace(backend_tokenizer=backend)


def first_difference(
    strict: list[int], plain: list[int]
) -> tuple[int | None, int | None, int | None]:
    """Return the first unequal index and IDs. None marks an exhausted side."""
    for i, (a, b) in enumerate(zip_longest(strict, plain)):
        if a != b:
            return i, a, b
    return None, None, None


@dataclass(frozen=True)
class Case:
    name: str
    role: str
    messages: list[dict[str, Any]]
    literal: str = ""
    special: str = ""
    call_id: str | None = None
    images: tuple[str, ...] = ()
    mode: str = "thinking"
    drop_thinking: bool = False


def _parallel(
    text: str, *, images: bool = False, argument: str = "report", only_b: bool = False
) -> list[dict[str, Any]]:
    calls = [
        {
            "id": key,
            "type": "function",
            "function": {
                "name": "inspect",
                "arguments": json.dumps({"item": argument + key}, ensure_ascii=False),
            },
        }
        for key in "ab"
    ]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Compare both results."},
        {"role": "assistant", "content": "", "tool_calls": calls},
    ]
    # Reverse the arrival order. The first divergent result is in rendered order.
    for key in "ba":
        payload = "ok" if only_b and key == "a" else text
        blocks: list[dict[str, Any]] = [{"type": "text", "text": f"{key} {payload}"}]
        if images:
            blocks.append({"type": "image_url", "image_url": {"url": f"{key}.png"}})
        messages.append({"role": "tool", "tool_call_id": key, "content": blocks})
    return messages


def _answer(content: str, reasoning: str = "") -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "where?"},
        {"role": "assistant", "reasoning_content": reasoning, "content": content},
    ]


def cases() -> Iterator[Case]:
    """Keep the literal and annotated occurrences of each spelling independent."""
    control = ASSISTANT + EOS
    ground = "".join(a + "1" + b for a, b in zip(GROUNDING[::2], GROUNDING[1::2], strict=True))
    yield Case("clean", "user", [{"role": "user", "content": "hello"}])
    yield Case("user_literal", "user", [{"role": "user", "content": control}], literal=control)
    for name, text in (("tool_literal", control), ("tool_grounding", ground)):
        yield Case(name, "tool", _parallel(text), literal=text * 2, call_id="a")
    yield Case(
        "two_images",
        "tool",
        _parallel(control + ground, images=True),
        literal=(control + ground) * 2,
        call_id="a",
        images=("a.png", "b.png"),
    )
    yield Case("assistant", "assistant", _answer(ground, ground), special=ground * 2)
    yield Case("arguments", "arguments", _parallel("ok", argument=ground), special=ground * 2)
    yield Case("second_call", "tool", _parallel(EOS, only_b=True), literal=EOS, call_id="b")
    yield Case(
        "chat_history",
        "user",
        _answer("here") + [{"role": "user", "content": "next?"}],
        mode="chat",
    )
    for drop in (False, True):
        yield Case(
            "drop_reasoning" if drop else "keep_reasoning",
            "reasoning",
            _answer("here", ground) + [{"role": "user", "content": "next?"}],
            special="" if drop else ground,
            drop_thinking=drop,
        )
    yield Case("clean_images", "tool", _parallel("ok", images=True), images=("a.png", "b.png"))
    for marker in CONTROLS:
        yield Case(f"user_{marker}", "user", [{"role": "user", "content": marker}], literal=marker)
        yield Case(f"tool_{marker}", "tool", _parallel(marker), literal=marker * 2, call_id="a")
    for marker in GROUNDING:
        yield Case(f"tool_{marker}", "tool", _parallel(marker), literal=marker * 2, call_id="a")
        yield Case(f"body_{marker}", "assistant", _answer(marker), special=marker)
        yield Case(f"reasoning_{marker}", "reasoning", _answer("here", marker), special=marker)
        yield Case(
            f"argument_{marker}", "arguments", _parallel("ok", argument=marker), special=marker * 2
        )


def _observe(case: Case, prompt: Any, media: dict, strict: list[int], backend: Any) -> dict:
    raw = backend.encode(str(prompt), add_special_tokens=False)
    plain = raw.ids
    i, a, b = first_difference(strict, plain)
    if not strict or not plain or (i is not None) != bool(case.literal):
        raise ValueError(f"{case.name}: unexpected strict/plain result at {i}: {a} vs {b}")

    urls = [im["url"] for im in media["images"]]
    if urls != list(case.images) or strict.count(IMAGE_ID) != len(urls):
        raise ValueError(f"{case.name}: image order or count mismatch")
    if case.images and not (0 <= prompt.find("<tool_result>a ") < prompt.find("<tool_result>b ")):
        raise ValueError(f"{case.name}: tool results out of order")

    # A BPE split can change the space immediately before a marker. Attribute
    # the first differing plain token to the enclosing result, not the marker.
    if case.call_id and i is not None and i < len(plain):
        offset = raw.offsets[i][0]
        start = prompt.rfind("<tool_result>", 0, offset + 1)
        if start < 0 or not prompt.startswith(f"<tool_result>{case.call_id} ", start):
            raise ValueError(f"{case.name}: first change belongs to another tool call")

    annotated = Counter(prompt[start:end] for start, end in prompt.special_spans)
    counts = {}
    for marker in (*CONTROLS, *GROUNDING):
        token = backend.token_to_id(marker)
        special = annotated[marker]
        literal = prompt.count(marker) - special
        if (
            literal != case.literal.count(marker)
            or (marker in GROUNDING and special != case.special.count(marker))
            or strict.count(token) != special
            or plain.count(token) != special + literal
        ):
            raise ValueError(f"{case.name}: wrong boundary for {marker}")
        if special or literal:
            counts[marker] = {"annotated": special, "literal": literal}

    start = max(0, i - 3) if i is not None else 0
    return {
        "case": case.name,
        "role": case.role,
        "call_id": case.call_id,
        "mode": case.mode,
        "drop_thinking": case.drop_thinking,
        "media_order": urls,
        "spans": prompt.special_spans,
        "marker_counts": counts,
        "strict_len": len(strict),
        "plain_len": len(plain),
        "first_index": i,
        "strict_id": a,
        "plain_id": b,
        "context": (
            None
            if i is None
            else {
                "start": start,
                "strict": strict[start : i + 4],
                "plain": plain[start : i + 4],
            }
        ),
        "expected": "diverge" if case.literal else "equal",
        "observed": "diverge" if i is not None else "equal",
        "strict_ids": strict,
        "plain_ids": plain,
    }


def _check_candidate(
    case: Case,
    options: dict,
    tokenizer: Any,
    reference: Any,
    media: dict,
    row: dict,
    encoding: ModuleType,
    bridge: ModuleType,
) -> None:
    prompt, other = encoding.encode_messages(
        deepcopy(case.messages), return_multi_modal_data=True, **options
    )
    if str(prompt) != str(reference) or prompt.special_spans != reference.special_spans:
        raise ValueError(f"{case.name}: rendered text or special spans differ from official")
    if other != media:
        raise ValueError(f"{case.name}: rendered media differ from official")

    ids = encoding.tokenize_prompt(prompt, tokenizer)
    bridged, images = bridge.tokenize_dsv41_messages(deepcopy(case.messages), tokenizer, **options)
    if images != media["images"]:
        raise ValueError(f"{case.name}: rollout media differ from official")
    check = encoding.deepseek_recipe_alignment_check(deepcopy(case.messages), tokenizer, **options)
    for label, actual in (
        ("strict", ids),
        ("rollout bridge", bridged),
        ("alignment check", check["strict_ids"]),
    ):
        if actual != row["strict_ids"]:
            i, want, got = first_difference(row["strict_ids"], actual)
            raise ValueError(f"{case.name}: {label} differs at {i}: official={want}, got={got}")

    # Verify the diagnostic against an independently computed first difference,
    # including a missing ID when one side is a proper prefix of the other.
    expected = {
        "contract_version": encoding.PROMPT_CONTRACT_VERSION,
        "naive_ids": row["plain_ids"],
        "strict_len": row["strict_len"],
        "naive_len": row["plain_len"],
        "num_images": len(images),
        "num_special_spans": len(row["spans"]),
        "diverged": row["first_index"] is not None,
        "first_divergent_index": row["first_index"],
        "strict_token_at_diff": row["strict_id"],
        "naive_token_at_diff": row["plain_id"],
    }
    for field, value in expected.items():
        if check[field] != value:
            raise ValueError(f"{case.name}: alignment check mismatch for {field}")


def run_ablation(meta: Path, *, reference_only: bool = False) -> dict:
    """Return a complete report or raise. A missing row 03 must never imply parity."""
    official, tok = load_reference(meta)
    encoding = bridge = None
    if not reference_only:
        try:
            encoding = import_module("rl_engine.models.deepseek_v41.prompt_encoding")
            bridge = import_module("rl_engine.integrations.dsv41.prompt_bridge")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Row 03 (#1133) required for RL-Kernel parity. Missing {exc.name}. "
                "Use --reference-only for the official ablation alone."
            ) from exc
    rows = []
    for case in cases():
        options = {"thinking_mode": case.mode, "drop_thinking": case.drop_thinking}
        prompt, media = official.encode_messages(
            deepcopy(case.messages), return_multi_modal_data=True, **options
        )
        strict = official.tokenize_prompt(prompt, tok)
        row = _observe(case, prompt, media, strict, tok.backend_tokenizer)
        if encoding is not None and bridge is not None:
            _check_candidate(case, options, tok, prompt, media, row, encoding, bridge)
        rows.append(row)
    return {
        "revision": REVISION,
        "sha256": SHA256.copy(),
        "tokenizers": tokenizers.__version__,
        "stage": "before_layer_0",
        "contract_version": encoding.PROMPT_CONTRACT_VERSION if encoding else None,
        "rl_kernel_parity": "not_run" if reference_only else "passed",
        "cases": len(rows),
        "plain_divergences": sum(row["first_index"] is not None for row in rows),
        "rows": rows,
    }
