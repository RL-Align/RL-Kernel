# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3.8-27B L0 / L1 length set (RFC #954 section 4 item 8).

``tests/models/qwen3_8/length_set.json`` lists the cases; token IDs are generated here from
SHA-256 in counter mode, so they do not depend on a library's RNG. Cases that share a
``sequence_id`` are prefixes of one token stream, so the same tokens can be split into prompt
and response at different positions. Positions are text-only (three equal mRoPE axes).

L0 is at most 1,024 tokens. L1 is more than 1,024 and at most 8,192 tokens, prompt at most
1,024 plus response at most 7,168. A shorter length never certifies a longer one.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA = "qwen3_8_27b.length_set.v1"
# Ids from 248044 up are special tokens (eos, chat markers, vision); 248320 is the padded size.
TOKEN_ID_LIMIT = 248044
L0_MAX_TOKENS = 1024
L1_MAX_PROMPT = 1024
L1_MAX_RESPONSE = 7168

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LENGTH_SET = _REPO_ROOT / "tests" / "models" / "qwen3_8" / "length_set.json"


def token_ids(sequence_id: str, length: int) -> list[int]:
    """First ``length`` token IDs of the stream named ``sequence_id``."""

    if length < 0:
        raise ValueError("length must be non-negative")
    ids: list[int] = []
    block = 0
    while len(ids) < length:
        digest = hashlib.sha256(f"{SCHEMA}:{sequence_id}:{block}".encode()).digest()
        ids.extend(word % TOKEN_ID_LIMIT for word in struct.unpack("<8I", digest))
        block += 1
    return ids[:length]


def token_sha256(ids: Sequence[int]) -> str:
    """SHA-256 of the IDs as little-endian int64, the bytes of a ``torch.long`` tensor."""

    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def case_token_ids(case: Mapping[str, Any]) -> list[int]:
    return token_ids(case["sequence_id"], case["prompt_len"] + case["response_len"])


def _check_case(case: Mapping[str, Any]) -> None:
    prompt, response = case["prompt_len"], case["response_len"]
    if prompt < 1 or response < 1:
        raise ValueError(f"{case['case_id']}: prompt and response need at least one token")
    if case["tier"] == "L0":
        ok = prompt + response <= L0_MAX_TOKENS
    elif case["tier"] == "L1":
        ok = (
            prompt <= L1_MAX_PROMPT
            and response <= L1_MAX_RESPONSE
            and prompt + response > L0_MAX_TOKENS
        )
    else:
        ok = False
    if not ok:
        raise ValueError(f"{case['case_id']}: lengths are outside tier {case['tier']}")


def load_length_set(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Cases of the length set, with tier limits and recorded token hashes checked."""

    source = Path(path) if path is not None else DEFAULT_LENGTH_SET
    raw = json.loads(source.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"{source.name}: schema must be {SCHEMA}")
    cases = raw["cases"]
    if not cases:
        raise ValueError(f"{source.name}: no cases")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError(f"{source.name}: duplicate case_id")
    for case in cases:
        _check_case(case)
        if token_sha256(case_token_ids(case)) != case["token_sha256"]:
            raise ValueError(f"{case['case_id']}: token IDs differ from the recorded hash")
    return cases
