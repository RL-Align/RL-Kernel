# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Largest BF16 errors of Wan VACE for each card and attention kernel (RFC #1353, section 3).

``vace_native_kernels.json``, made by the ``join`` command of
``tools/validation/models/vace_native_kernels.py``::

    {"schema", "cases": {case: SHA-256 of its metrics.json},
     "cards": {gpu: {"identity", "sources": [{..., "sha256"}],
                     "base" | "adapter": {tensor: {kernel: [largest error / RMS, input]}}}}}

``null`` in the place of the kernels means that the card has no data for this tensor. Each identity
has only what its source states.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

from rl_engine.validation.common.native_limits import limits_from_errors

SCHEMA = "wan-vace-native-kernels.v1"
KERNEL_ERRORS = Path(__file__).with_suffix(".json")
NATIVE_KERNELS = ("flash", "efficient", "cudnn")
CARDS = ("NVIDIA B200", "NVIDIA RTX PRO 6000 Blackwell Server Edition")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def kernel_errors_json(errors: Mapping[str, Any]) -> bytes:
    """The content of the file, with one line for each tensor."""
    text = json.dumps(errors, indent=1, sort_keys=True)
    return (re.sub(r"\{[^{}]+\}", lambda row: " ".join(row[0].split()), text) + "\n").encode()


def check_kernel_errors(errors: Mapping[str, Any]) -> None:
    """Refuse a missing card, kernel or source, and a block tensor without data."""
    _require(errors.get("schema") == SCHEMA, "another schema of the kernel errors")
    found = sorted(errors["cards"])
    _require(found == sorted(CARDS), f"the kernel errors need the cards {CARDS}, not {found}")
    for gpu, card in errors["cards"].items():
        _require(card["identity"].get("gpu") == gpu, f"{gpu}: the identity is of another card")
        digests = [source.get("sha256", "") for source in card["sources"]]
        known = bool(digests) and all(re.fullmatch("[0-9a-f]{64}", x) for x in digests)
        _require(known, f"{gpu}: a source without SHA-256")
        for kind in ("base", "adapter"):
            for name, row in card[kind].items():
                if row is None:
                    call = name == "velocity" or name.startswith("hint.")
                    _require(call, f"{gpu}: no data for {kind} {name}")
                    continue
                complete = row.keys() == set(NATIVE_KERNELS)
                _require(complete, f"{gpu}: {kind} {name} needs the kernels {NATIVE_KERNELS}")
                valid = all(isfinite(value) and value >= 0 for value, _ in row.values())
                _require(valid, f"{gpu}: {kind} {name} has an invalid error")


def join_limits(limits: Mapping[str, Any]) -> dict[str, Any]:
    """Limits whose error over RMS is twice the largest one of all cards and kernels.

    The relative L2 limits and ``spread`` stay those of the recorded runs. Limits of other cases
    than those of the kernel errors come back unchanged. Joined limits give themselves again.
    """
    raw = KERNEL_ERRORS.read_bytes()
    errors = json.loads(raw)
    check_kernel_errors(errors)
    cases = {name: case["metrics_sha256"] for name, case in limits["cases"].items()}
    if errors["cases"] != cases:
        _require("cards" not in limits, "the kernel errors belong to other cases than the limits")
        return dict(limits)
    cards, own = errors["cards"], limits["identity"]["gpu"]
    same = own in cards and cards[own]["identity"] == limits["identity"]
    _require(same, f"the kernel errors of {own} have another identity than the limits")
    result = {
        **limits,
        "cards": {gpu: card["identity"] for gpu, card in cards.items()},
        "kernel_errors_sha256": hashlib.sha256(raw).hexdigest(),
    }
    for kind in ("base", "adapter"):
        for gpu, card in cards.items():
            other = sorted(card[kind].keys() ^ limits[kind].keys())
            _require(not other, f"{gpu}: missing or unknown tensors in {kind}: {other}")
        result[kind] = {}
        for name, entry in limits[kind].items():
            rows = {gpu: card[kind][name] for gpu, card in cards.items()}
            recorded = rows[own] and rows[own][NATIVE_KERNELS[0]][0]
            covered = recorded is not None and (
                "maximum" in entry or recorded >= entry["largest"][1]
            )
            _require(covered, f"{own}: {kind} {name} is below the recorded error")
            result[kind][name] = _join(entry, rows)
    return result


def _join(entry: Mapping[str, Any], rows: Mapping[str, Mapping[str, Any] | None]) -> dict[str, Any]:
    cells = [
        (value, place, gpu, kernel)
        for gpu, row in rows.items()
        for kernel, (value, place) in (row or {}).items()
    ]
    value, place, gpu, kernel = max(cells, key=lambda cell: cell[0])
    largest = [entry["largest"][0], value]
    limits, _ = limits_from_errors([{"": largest}])
    return {
        **entry,
        "largest": largest,
        "at": [entry["at"][0], place],
        "limit": list(limits[""]) if limits else None,
        "maximum": {
            "gpu": gpu,
            "kernel": kernel,
            "no_data": [gpu for gpu, row in rows.items() if row is None],
        },
    }
