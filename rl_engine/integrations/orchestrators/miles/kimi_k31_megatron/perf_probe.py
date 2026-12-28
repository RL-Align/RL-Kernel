# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: per-process timing and token probe for a Miles Kimi-K3.1 run.

Installed by the item-39 bootstrap ``sitecustomize`` when ``RL_KERNEL_KIMI_K31_PERF_DIR`` is
set, in the native arm and in the strict arm alike (it never touches an operator). Each process
appends JSON lines to ``<dir>/perf-<host>-p<pid>.jsonl``:

* ``phase``: every Miles ``Timer`` phase that ends in the process (``rollout`` in the rollout
  manager; ``train``, ``log_probs``, ``actor_train``, ``train_wait``, ``update_weights_*`` in
  trainer ranks), with ``t0`` / ``t1`` (``time.time()``, the clock Miles' timer uses), the
  torch.distributed rank when initialised, and the CUDA allocator peaks of the process at the end
  of the phase (``max_memory_allocated`` / ``max_memory_reserved``, cumulative: never reset, so
  Miles' own readers are not disturbed);
* ``sync``: the driver's ``miles.ray.placement_group.update_weights`` call (the whole trainer to
  rollout weight update, awaited by the driver), with its ``rollout_id`` (``None`` for the
  initial sync before step 0);
* ``tokens``: per training rollout, from ``miles.ray.rollout.metrics.log_rollout_data``: the
  number of samples, each response's length, generated tokens (their sum) and optimised tokens
  (``effective_response_length``, the loss-mask sum).

Everything is wall-clock and process-local; :mod:`tools.validation.kimi_k31_perf_steps` turns the
files plus the per-node memory sampler into ``kimi-k31.perf-step.v1`` rows. The driver awaits every
phase it starts, so driver ``sync`` boundaries are synchronised across ranks and engines.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

PERF_DIR_ENV = "RL_KERNEL_KIMI_K31_PERF_DIR"
SCHEMA = "kimi-k31.perf-probe.v1"

TIMER_MODULE = "miles.utils.timer"
PLACEMENT_MODULE = "miles.ray.placement_group"
ROLLOUT_METRICS_MODULE = "miles.ray.rollout.metrics"
#: Modules the bootstrap hooks for the probe (mirrored in ``sitecustomize.PERF_TARGETS``).
TARGETS = (TIMER_MODULE, PLACEMENT_MODULE, ROLLOUT_METRICS_MODULE)

_MARK = "_rlk_k31_perf"


class ProbeWriter:
    """Append-only JSONL writer for one process; thread safe, one flush per record."""

    def __init__(self, out_dir: str | os.PathLike[str]) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.host = socket.gethostname()
        self.pid = os.getpid()
        self.path = self.out_dir / f"perf-{self.host}-p{self.pid}.jsonl"
        self._lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        record = {"schema": SCHEMA, "kind": kind, "host": self.host, "pid": self.pid, **fields}
        line = json.dumps(record, sort_keys=True)
        with self._lock, self.path.open("a") as stream:
            stream.write(line + "\n")


_WRITER: ProbeWriter | None = None


def writer() -> ProbeWriter | None:
    """The process's writer, or ``None`` when the probe is off (no ``PERF_DIR``)."""
    global _WRITER
    out_dir = os.environ.get(PERF_DIR_ENV)
    if not out_dir:
        return None
    if _WRITER is None or _WRITER.pid != os.getpid():
        _WRITER = ProbeWriter(out_dir)
    return _WRITER


def _dist_rank() -> int | None:
    try:
        import torch.distributed as dist
    except Exception:  # pragma: no cover - torch is always present where Miles runs
        return None
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank())
    return None


def _cuda_peaks() -> dict[str, int] | None:
    try:
        import torch
    except Exception:  # pragma: no cover
        return None
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    device = torch.cuda.current_device()
    return {
        "device": int(device),
        "max_allocated": int(torch.cuda.max_memory_allocated(device)),
        "max_reserved": int(torch.cuda.max_memory_reserved(device)),
    }


class PhaseSink:
    """Miles ``Timer`` event sink: ``sink(name, t0, t1)`` on every phase end."""

    _rlk_k31_perf = True

    def __call__(self, name: str, t0: float, t1: float) -> None:
        out = writer()
        if out is None:
            return
        out.write(
            "phase",
            name=str(name),
            t0=float(t0),
            t1=float(t1),
            rank=_dist_rank(),
            cuda=_cuda_peaks(),
        )


def install_timer_sink(timer_module: Any) -> None:
    """Register :class:`PhaseSink` on the process's Miles ``Timer`` singleton (once)."""
    timer = timer_module.Timer()
    if any(getattr(sink, _MARK, False) for sink in timer.event_sinks):
        return
    timer.event_sinks.append(PhaseSink())


def wrap_update_weights(placement_module: Any) -> None:
    """Record the driver's trainer-to-rollout weight sync (awaited, so all ranks are done)."""
    native = placement_module.update_weights
    if getattr(native, _MARK, False):
        return

    @functools.wraps(native)
    async def update_weights(*args: Any, **kwargs: Any) -> Any:
        t0 = time.time()
        try:
            return await native(*args, **kwargs)
        finally:
            out = writer()
            if out is not None:
                out.write("sync", rollout_id=kwargs.get("rollout_id"), t0=t0, t1=time.time())

    setattr(update_weights, _MARK, True)
    placement_module.update_weights = update_weights


def _token_counts(samples: Any) -> dict[str, Any]:
    flat = list(_flatten(samples))
    lengths = [int(s.response_length) for s in flat]
    return {
        "samples": len(flat),
        "response_lengths": lengths,
        "generated_tokens": sum(lengths),
        "optimized_tokens": int(sum(int(s.effective_response_length) for s in flat)),
    }


def _flatten(samples: Any) -> Any:
    for item in samples:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        else:
            yield item


def wrap_log_rollout_data(metrics_module: Any) -> None:
    """Count generated / optimised tokens of each training rollout where Miles logs them."""
    native = metrics_module.log_rollout_data
    if getattr(native, _MARK, False):
        return
    signature = inspect.signature(native)

    @functools.wraps(native)
    def log_rollout_data(*args: Any, **kwargs: Any) -> Any:
        out = writer()
        if out is not None:
            bound = signature.bind_partial(*args, **kwargs)
            samples = bound.arguments.get("samples")
            if samples is not None:
                out.write(
                    "tokens",
                    rollout_id=bound.arguments.get("rollout_id"),
                    rollout_time=bound.arguments.get("rollout_time"),
                    t=time.time(),
                    **_token_counts(samples),
                )
        return native(*args, **kwargs)

    setattr(log_rollout_data, _MARK, True)
    metrics_module.log_rollout_data = log_rollout_data


HOOKS = {
    TIMER_MODULE: install_timer_sink,
    PLACEMENT_MODULE: wrap_update_weights,
    ROLLOUT_METRICS_MODULE: wrap_log_rollout_data,
}


def on_import(name: str, module: Any) -> None:
    """Bootstrap entry point: apply the probe hook of ``name`` to the freshly executed module."""
    hook = HOOKS.get(name)
    if hook is not None and writer() is not None:
        hook(module)
