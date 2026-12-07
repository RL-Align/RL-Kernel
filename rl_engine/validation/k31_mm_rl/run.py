# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Runs the whole item-60 matrix (WS1 rows, ablations, update, DP, v1 flow) and returns one dict."""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Optional

from rl_engine.contracts.diagnostics.k31_mm_rl import MM_ROWS, expected_first_drift, mm_row
from rl_engine.validation.k31_mm_rl import data as D
from rl_engine.validation.k31_mm_rl.matrix import Env, Matrix

STRICT_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}


def strict_env_ok() -> bool:
    return all(os.environ.get(k) == v for k, v in STRICT_ENV.items())


def run_all(
    env: Env,
    log: Callable[[str], None] = print,
    *,
    ws1_gen: int = 8,
    rl_gen: int = 8,
    group: int = 4,
    chunk: int = 200,
    rows: Optional[set] = None,
) -> Dict[str, object]:
    want = (lambda r: True) if rows is None else (lambda r: r in rows)
    m = Matrix(env, chunk=chunk, log=log)
    t0 = time.time()
    ws1 = env.fixture("ws1", D.WS1_SPECS, 1, ws1_gen)
    rl = env.fixture("rl", D.RL_SPECS, group, rl_gen)
    txt = env.fixture("text", D.TEXT_ONLY_SPECS, 2, ws1_gen)
    if want("A0"):
        m.A0(ws1)
        log(f"A0 bitwise={m.rows['A0']['bitwise_zero']} first={m.rows['A0']['first_drift']}")
    if want("T0"):
        m.text_only(txt)
        log(f"T0 bitwise={m.rows['T0']['bitwise_zero']}")
    for r, fn in (("C0", m.C0), ("C1", m.C1), ("C2", m.C2)):
        if want(r):
            fn(ws1)
            log(f"{r} bitwise={m.rows[r]['bitwise_zero']}")
    for k in ("M1", "M2", "M3", "M4", "M5"):
        if want(k):
            m.ablation(k, ws1)
            log(f"{k} detected={m.rows[k]['detected']} first={m.rows[k]['first_drift']}")
    if want("HF"):
        m.reference_rows(ws1)
        log("HF done")
    if want("U0"):
        log(f"update rows {m.update_rows(rl)}")
    if want("A0p") or want("M6"):
        m.policy_update_flow(rl)
        log(f"M6 first={m.rows['M6']['first_drift']} A0p={m.rows['A0p']['bitwise_zero']}")
    return {
        "rows": m.rows,
        "sampling": m.rl.ctx.describe(),
        "seconds": time.time() - t0,
        "matrix": m,
        "fixtures": {"ws1": ws1, "rl": rl, "text": txt},
    }


def verdicts(rows: dict) -> Dict[str, bool]:
    """Per-row pass flag against the contract expectation (bitwise 0 / drift detected)."""
    out = {}
    exp = expected_first_drift()
    for r in MM_ROWS:
        if r.row_id not in rows:
            continue
        v = rows[r.row_id]
        if r.expect == "bitwise":
            out[r.row_id] = bool(v.get("bitwise_zero"))
        elif r.expect == "drift":
            fd = v.get("first_drift") or {}
            out[r.row_id] = bool(v.get("detected")) and fd.get("stage") == exp[r.row_id][0]
        else:
            out[r.row_id] = True
    return out


__all__ = ["STRICT_ENV", "mm_row", "run_all", "strict_env_ok", "verdicts"]
