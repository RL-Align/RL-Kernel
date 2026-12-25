# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Per-forward readback (plan 6.1 "recorder"): ``rlk.muse.forward_evidence.v1`` lines.

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/recorder.py`` (one JSON line
per strict forward in ``sglang-gpu<device>-<pid>.jsonl``; incomplete evidence fails the
request), with the record built by L1 ``MuseModel.forward_evidence`` (schema, kernel ids,
adapter digest and weight version) plus the strict marker fields the gate asserts. Adapter
installs (``lora_intercept``) write ``kind: "lora_install"`` lines to the same file.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import torch

from . import env

_LAST: dict[str, Any] = {}


def last_record() -> dict[str, Any]:
    return dict(_LAST)


def _path(directory: str) -> str:
    device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"sglang-gpu{device}-{os.getpid()}.jsonl")


def write_line(record: dict[str, Any]) -> None:
    directory = env.readback_dir()
    if directory:
        with open(_path(directory), "a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def record_forward(l1: Any, *, mode: str, rows: int, expected_layers: int, extra: dict[str, Any],
                   lora_kw: dict[str, Any] | None = None, layers_ran: int | None = None,
                   fixed_leaf_calls: int = 0) -> dict[str, Any]:
    """Build, check and write one rollout forward-evidence record (``lora_kw`` = the adapter
    override the forward ran with). ``layers`` is the number of L1 layers that RAN (counted around
    ``decoder_layer``) and ``fallback_free`` is false when a gen-1 fixed-leaf GEMM ran under gen 2
    (``common.muse_strict``); either failing raises, so the request fails."""
    from rl_engine.integrations.common import muse_strict

    rec = l1.forward_evidence(
        side="rollout", engine="sglang", mode=mode, rows=rows, base_sha256=extra.pop("base_sha256", None),
        **(lora_kw or {}),
    )
    if layers_ran is None:
        raise RuntimeError("strict forward evidence needs the counted layer visits")
    rec["layers"] = int(layers_ran)
    rec["fallback_free"] = bool(rec["fallback_free"]) and (
        fixed_leaf_calls == 0 or not muse_strict.gen2_requested()
    )
    if not rec["fallback_free"] or rec["layers"] != expected_layers:
        raise RuntimeError(
            f"strict forward evidence incomplete: {rec['layers']} of {expected_layers} layers ran, "
            f"{fixed_leaf_calls} gen-1 fixed-leaf GEMMs under gen 2"
        )
    rec.update(extra)
    rec["fixed_leaf_calls"] = int(fixed_leaf_calls)
    rec["t"] = time.time()
    rec["kind"] = "forward"
    rec["pid"] = os.getpid()
    _LAST.clear()
    _LAST.update(rec)
    write_line(rec)
    return rec
