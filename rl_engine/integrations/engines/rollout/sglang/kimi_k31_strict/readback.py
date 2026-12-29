# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Rollout readback lines in the shared Kimi-K3.1 schema (RFC #924 items 39 / 40).

Item 39's trainer binding writes ``trainer-r<rank>-p<pid>.jsonl``; the SGLang model
writes ``rollout-r<rank>-p<pid>.jsonl`` with the same fields (``schema``, ``t``,
``side``, ``rank``, ``pid``, ``mode``, ``arith``, ``ops``, ``bound``, ``unbound``,
``overrides``, ``fallbacks``, ``audit``, ``complete``, ``fallback_free``), so one
comparator reads both sides. Visits come from the SGLang dispatch ledger.
"""

from __future__ import annotations

import os
import time
from typing import Any

from rl_engine.integrations.common import kimi_k31_strict_env as contract

from . import rollout_env
from .seams import PENDING_GROUP, PENDING_SEAMS

#: item 39's ``readback.SCHEMA``
SCHEMA = "rlkernel.k31.miles_binding_readback.v1"


def contract_record(
    snap: dict[str, Any], backends: dict[str, Any], mode: str, rank: int
) -> dict[str, Any]:
    """The shared readback fields (item 39's schema) from the SGLang dispatch ledger.

    The contract's operator groups without an SGLang seam stay ``requested`` with zero
    visits, so a rollout line is ``complete`` only once every group is bound here.
    ``noop_control`` lines carry ``mode: strict`` like its counterfeit ledger; the
    capture recompute, not this record, rejects them.
    """
    seam_of = rollout_env.SEAM_OF_GROUP
    arith = str(backends.get("arith", contract.DEFAULT_ARITH))
    ops: dict[str, dict[str, Any]] = {}
    fallbacks: list[str] = []
    for op in contract.OP_GROUPS:
        requested = str(backends[op])
        seam = snap["seams"].get(seam_of.get(op, ""))
        by_backend: dict[str, int] = {}
        if seam is not None:
            if seam["strict"]:
                by_backend[requested] = int(seam["strict"])
            if seam["native"]:
                by_backend["native"] = int(seam["native"])
        ops[op] = {
            "requested": requested,
            "actual": sorted(by_backend),
            "profile": contract.profile_id(op, requested, arith) if seam else None,
            "visits": sum(by_backend.values()),
            "visits_by_backend": by_backend,
        }
        if any(b != requested for b in by_backend):
            fallbacks.append(f"{op}: ran a non-requested backend")
    expected = [op for op in contract.OP_GROUPS if backends[op] != "native"]
    complete = all(ops[op]["visits"] > 0 for op in expected)
    overrides = [str(o) for o in backends.get("overrides", ())]  # type: ignore[union-attr]
    unbound = (
        [f"{op} (no SGLang seam yet)" for op in contract.OP_GROUPS if op not in seam_of]
        + [f"{op} (native in this contract or overridden)" for op in contract.OP_GROUPS
           if op in seam_of and backends[op] == "native" and op not in contract.FULL_GROUPS]
        # the full-chain groups are reported by the SGLang call sites they leave native
        + [f"{seam} ({why})" for seam, why in sorted(PENDING_SEAMS.items())
           if backends.get(PENDING_GROUP[seam]) == "native"]
    )  # fmt: skip
    shared_mode = "strict" if mode in ("strict", "noop_control") else mode
    return {
        "schema": SCHEMA,
        "t": time.time(),
        "side": "rollout",
        "rank": rank,
        "pid": os.getpid(),
        "mode": shared_mode,
        "sglang_mode": mode,
        "arith": arith,
        "ops": ops,
        "bound": expected,
        "unbound": unbound,
        "overrides": overrides,
        "fallbacks": fallbacks,
        "audit": {},
        "complete": complete,
        "fallback_free": shared_mode == "strict" and complete and not fallbacks and not overrides,
    }


__all__ = ["SCHEMA", "contract_record"]
