# SPDX-License-Identifier: Apache-2.0
"""Per-forward evidence (48 visits, fallback-free) and routing records.

Every strict forward must report 48 logical visits, all fallback-free;
otherwise the request fails instead of returning a logprob.

``RL_KERNEL_INKLING2_READBACK_DIR``: one JSON line per forward in
``sglang-gpu<device>-<pid>.jsonl`` (the trainer writes ``trainer-*.jsonl`` to the
same directory); ``miles_run_report --readback`` aggregates them per step.

``RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR``: one ``fwd-<pid>-<n>.pt`` per forward
holding, per request, its ``rid``, the positions of its rows and their routes
(``[rows, 48, 8]``, selection order). The routes come from the strict gate, not
from SGLang's routed-experts capturer, which indexes 24 physical layers so the
three core passes would overwrite each other. INK-59 ``export_selected_logprob``
consumes them after the caller aligns them with its token rows.
"""

from __future__ import annotations

import itertools
import json
import os
import time

import torch

from . import env

_COUNTER = itertools.count()
# values this process has compared across the TP ranks so far (env.CHECK_RANKS)
_COMPARED = {"token_ids": 0, "logprobs": 0}
_LAST: dict = {}


def last_record() -> dict:
    """The most recent forward's summary (mode, rows, evidence)."""
    return dict(_LAST)


def _request_keys(forward_batch, n: int) -> list:
    keys = getattr(forward_batch, "rids", None)
    if keys is not None and len(keys) == n:
        return list(keys)
    return [f"slot{int(r)}" for r in forward_batch.req_pool_indices.tolist()]


def count_compared(what: str, tensor: torch.Tensor) -> None:
    """The rank check compared ``tensor`` and found no difference."""
    _COMPARED[what] += tensor.numel()


def _readback_line(directory: str, evidence: dict, *, rows: int) -> None:
    records = evidence.get("records", [])
    names = env.backend_names()
    # a per-op override is a diagnostic run, never a gate run
    fallbacks = sorted({r["fallback"] for r in records if r.get("fallback")})
    fallbacks += [f"override:{o}" for o in names["overrides"]]
    line = {
        "t": time.time(),
        "side": "sglang",
        "arith": names["arith"],
        "ptxas": env.ptxas_record(),
        "backends": {k: names[k] for k in ("gemm", "attention", "moe")},
        # provenance: the strict model's kernel id(s) for this forward, as recorded
        "kernels": sorted({r["kernel"] for r in records if r.get("kernel")}),
        "logical_visits": evidence.get("logical_visits"),
        "complete": evidence.get("complete"),
        "fallback_free": bool(evidence.get("fallback_free")) and not fallbacks,
        "fallbacks": fallbacks,
        "rows": rows,
        "graph_replay": bool(evidence.get("graph_replay")),
    }
    tp = evidence.get("topology", {}).get("groups", {}).get("tp")
    if tp is not None:  # each rank writes its own file
        line["tp"] = tp
        line["ranks_compared"] = dict(_COMPARED)  # running totals, 0 with the check off
    device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"sglang-gpu{device}-{os.getpid()}.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(line) + "\n")


def replay_emitter(out):
    """Readback for each replay of a captured decode graph (called by the sampler hook).

    The evidence is the one the strict forward recorded at capture: a replay runs the
    same kernels on new batch contents. Per-request routes are not dumped for replays.
    """
    evidence = dict(out.evidence)
    evidence["graph_replay"] = True

    def emit(rows: int) -> None:
        readback = os.environ.get(env.READBACK_DIR)
        if readback:
            _readback_line(readback, evidence, rows=rows)

    return emit


def record_forward(forward_batch, cache, out, *, emit: bool = True) -> None:
    evidence = out.evidence
    readback = os.environ.get(env.READBACK_DIR)
    if readback and emit:
        _readback_line(readback, evidence, rows=cache.num_rows)
    if not evidence.get("fallback_free") or evidence.get("logical_visits") != 48:
        raise RuntimeError(
            f"strict forward evidence incomplete: {evidence.get('logical_visits')} visits"
        )
    routes = out.routes
    if routes.shape != (cache.num_rows, 48, 8):
        raise RuntimeError(f"unexpected strict routes {tuple(routes.shape)}")
    _LAST.clear()
    _LAST.update(
        mode="decode" if cache.is_decode else "extend", rows=cache.num_rows, evidence=evidence
    )
    directory = os.environ.get(env.ROUTES_DIR)
    if not directory or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return
    keys = _request_keys(forward_batch, len(cache.requests))
    requests = []
    for key, seg in zip(keys, cache.requests, strict=True):
        requests.append(
            {
                "key": key,
                "positions": (seg.prefix_len, seg.seq_len),
                "routes": routes[seg.row_start : seg.row_end].to(torch.int16).cpu(),
            }
        )
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"fwd-{os.getpid()}-{next(_COUNTER):08d}.pt")
    torch.save({"mode": _LAST["mode"], "requests": requests, "evidence": evidence}, path)
