# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA-graph policy (plan 6.1 "Graphs", plan item 25 graph-safe strict decode).

Two modes, chosen by ``RL_KERNEL_MUSE_SGLANG_GRAPHS`` (never inferred from the CLI alone):

* ``eager`` (default): both resolved CUDA-graph phases must be ``disabled`` (start with
  ``--disable-prefill-cuda-graph --disable-decode-cuda-graph``); a strict forward under capture
  raises. Ported from [I] ae646522b ``inkling2_strict/model.py:_restrict_cuda_graphs``.
* ``decode``: full CUDA graphs for pure-decode batches only. The decode phase must resolve to
  SGLang's ``full`` backend (breakable / piecewise / torch.compile refused), the prefill phase
  must stay ``disabled`` (``--disable-prefill-cuda-graph``); capture sizes are SGLang's buckets up
  to ``--cuda-graph-max-bs``. Prefill, chunked prefill and mixed steps run eager.

Decode mode hooks SGLang's ``DecodeCudaGraphRunner`` (pin-checked file):

* ``capture``: marks the strict capture window; the strict forward then runs its device-only
  decode path over static buffers (``paged_kv.StrictDecodeGraph``), never reading the host.
* ``can_run_graph``: SGLang's answer AND the strict admission (the captured L1 model, weight
  views and adapter slots are still the live ones; the batch's adapter state is the captured one).
  A refused batch runs the eager strict forward.
* ``execute``: before the replay, ONE host check of the scheduler's CPU metadata
  (``MuseStepLayout.from_lens`` + table / RoPE bounds), the in-place fill of the static buffers,
  the adapter-id guard and the forward-evidence record; after it, the strict hidden rows.
* the strict sampler reads the device error flags (slot range / duplicates, pages outside the
  cache, optional slot consistency) right after its selected-logprob read; a set flag raises.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any

import torch

logger = logging.getLogger(__name__)

GRAPHS_ENV = "RL_KERNEL_MUSE_SGLANG_GRAPHS"
GRAPH_MODES = ("eager", "decode")
# NC only: replace the adapter slots on install instead of copying into the captured storage
# (the graph then reads stale adapters; the gate must show mismatches)
NC_STALE_ENV = "RL_KERNEL_MUSE_SGLANG_GRAPH_NC_STALE"

STATE: dict[str, Any] = {
    "mode": None,
    "capturing": False,
    "hooked": False,
    "model": None,  # the strict model whose forward was captured
    "captured_l1": None,
    "captured_lora": None,  # the MuseLora object captured (None: base graphs)
    "captured_bs": [],
    "replays": 0,
    "eager_refusals": {},
    "step_flag": None,  # the device error bits of a step between its forward and its sampling
    "last_hidden": None,
    "last_sample": None,  # the one-pass head's projection of the replayed step
    "runner": None,
    "recaptures": 0,
}


def graph_mode() -> str:
    value = os.environ.get(GRAPHS_ENV, "eager") or "eager"
    if value not in GRAPH_MODES:
        raise RuntimeError(f"{GRAPHS_ENV}={value!r}; expected one of {GRAPH_MODES}")
    return value


def decode_graphs_on() -> bool:
    return STATE["mode"] == "decode"


def require_graph_config() -> str:
    """Resolve and check the strict graph mode against SGLang's resolved graph config."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_server_args

    mode = graph_mode()
    args = get_server_args()
    cfg = get_exec().graph.cuda_graph_config
    if mode == "eager":
        if cfg is None:
            # no resolved graph config at this pin's call site: the resolved CLI flags, never pass
            if not (args.disable_prefill_cuda_graph is True and args.disable_decode_cuda_graph is True):
                raise RuntimeError("strict Muse Glimmer v1 runs eager: no graph config and graphs not disabled")
        else:
            for phase_name in ("prefill", "decode"):
                phase = getattr(cfg, phase_name)
                if phase.backend != Backend.DISABLED:
                    raise RuntimeError(
                        f"strict Muse Glimmer eager mode: {phase_name} CUDA graph backend is "
                        f"{phase.backend}; start with --disable-prefill-cuda-graph --disable-decode-cuda-graph "
                        f"or set {GRAPHS_ENV}=decode"
                    )
        STATE["mode"] = "eager"
        return "eager"
    # decode mode: graphs are allowed, not forced; a server started with the decode graph disabled
    # runs eager (the marker and every record say so)
    if args.disable_decode_cuda_graph is True and (cfg is None or cfg.decode.backend == Backend.DISABLED):
        if not args.disable_prefill_cuda_graph:
            raise RuntimeError(f"{GRAPHS_ENV}=decode: the prefill CUDA graph must stay disabled")
        logger.info("RLK sglang-strict: %s=decode but the decode CUDA graph is disabled: eager", GRAPHS_ENV)
        STATE["mode"] = "eager"
        return "eager"
    if cfg is None:
        raise RuntimeError(f"{GRAPHS_ENV}=decode needs SGLang's resolved graph config")
    if cfg.prefill.backend != Backend.DISABLED or args.disable_prefill_cuda_graph is not True:
        raise RuntimeError(
            f"{GRAPHS_ENV}=decode: the prefill CUDA graph must stay disabled (--disable-prefill-cuda-graph), "
            f"got {cfg.prefill.backend}"
        )
    if cfg.decode.backend != Backend.FULL or args.disable_decode_cuda_graph is not False:
        raise RuntimeError(
            f"{GRAPHS_ENV}=decode: the decode CUDA graph backend must be {Backend.FULL!r}, got "
            f"{cfg.decode.backend!r} (breakable / piecewise backends are refused)"
        )
    if getattr(args, "enable_torch_compile", False):
        raise RuntimeError(f"{GRAPHS_ENV}=decode: torch.compile is refused")
    if getattr(args, "speculative_algorithm", None) is not None:
        raise RuntimeError(f"{GRAPHS_ENV}=decode: speculative decoding is refused")
    STATE["mode"] = "decode"
    STATE["max_bs"] = cfg.decode.max_bs
    install_hooks()
    return "decode"


def readback() -> dict[str, Any]:
    """The graph fields of the strict marker / forward records."""
    return {
        "mode": STATE["mode"],
        "captured_bs": list(STATE["captured_bs"]),
        "max_bs": STATE.get("max_bs"),
        "captured_lora": STATE["captured_lora"] is not None,
        "recaptures": STATE["recaptures"],
    }


def capturing() -> bool:
    return bool(STATE["capturing"])


def sample_buffers() -> Any:
    """Static storage for the one-pass head's outputs inside the capture window, else ``None``."""
    graph = getattr(STATE["model"], "rlk_graph", None) if capturing() else None
    return None if graph is None else graph.sample_buffers


def refuse_capture() -> None:
    """An eager strict forward must not run inside a capture (only the strict decode graph path may)."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("strict Muse Glimmer: this forward is not graph-capturable (eager path under capture)")


# ---------------------------------------------------------------------------------------------- hooks


def _strict_model(runner) -> Any:
    model = runner.model_runner.model
    return model if getattr(model, "rlk_strict", False) else None


def install_hooks() -> None:
    if STATE["hooked"]:
        return
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    native_capture = DecodeCudaGraphRunner.capture
    native_can_run = DecodeCudaGraphRunner.can_run_graph
    native_execute = DecodeCudaGraphRunner.execute
    native_after = DecodeCudaGraphRunner._process_output_after_replay

    def capture(self) -> None:
        model = _strict_model(self)
        if model is None:
            return native_capture(self)
        if model.rlk_l1 is None:
            raise RuntimeError("strict decode graphs: capture before the weights bound")
        STATE["runner"] = self
        STATE["capturing"] = True
        STATE["captured_bs"] = []
        try:
            model._rlk_graph_begin_capture(self)
            native_capture(self)
        finally:
            STATE["capturing"] = False
        model._rlk_graph_end_capture(self)
        logger.info("RLK sglang-strict: decode graphs captured bs=%s lora=%s",
                    sorted(set(STATE["captured_bs"])), STATE["captured_lora"] is not None)

    def can_run_graph(self, forward_batch) -> bool:
        ok = native_can_run(self, forward_batch)
        model = _strict_model(self)
        if not ok or model is None:
            return ok
        reason = model._rlk_graph_refusal(forward_batch)
        if reason is not None:
            STATE["eager_refusals"][reason] = STATE["eager_refusals"].get(reason, 0) + 1
            if STATE["eager_refusals"][reason] == 1:
                logger.info("RLK sglang-strict: decode batch runs eager (%s)", reason)
            return False
        return True

    def execute(self, forward_batch, pp_proxy_tensors=None):
        model = _strict_model(self)
        if model is None:
            return native_execute(self, forward_batch, pp_proxy_tensors)
        require_flags_read()
        model._rlk_graph_pre_replay(forward_batch)
        STATE["last_hidden"] = STATE["last_sample"] = None
        out = native_execute(self, forward_batch, pp_proxy_tensors)
        hidden, sample = STATE["last_hidden"], STATE["last_sample"]
        STATE["last_hidden"] = STATE["last_sample"] = None
        if hidden is None:
            raise RuntimeError("strict decode graph replay returned no strict hidden")
        raw = int(forward_batch.batch_size)
        from .logprob import HIDDEN_ATTR, SAMPLE_ATTR

        setattr(out, HIDDEN_ATTR, hidden[:raw])
        setattr(out, SAMPLE_ATTR, None if sample is None else sample.rows(raw))
        STATE["replays"] += 1
        STATE["step_flag"] = model.rlk_graph.flag
        return out

    def _process_output_after_replay(self, output, forward_batch):
        from .logprob import HIDDEN_ATTR, SAMPLE_ATTR

        if _strict_model(self) is not None:
            STATE["last_hidden"] = getattr(output, HIDDEN_ATTR, None)
            STATE["last_sample"] = getattr(output, SAMPLE_ATTR, None)
        return native_after(self, output, forward_batch)

    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor as BatchResultProcessor,
    )

    def checked(native):
        def process(self, batch, result):
            # SGLang's post-sampling sync of this step, then the strict device flags, then its outputs
            if result.copy_done is not None:
                result.copy_done.synchronize()
            if getattr(result, "logits_output", None) is not None:
                check_flags(result.logits_output)
            return native(self, batch, result)

        return process

    for name in ("process_batch_result_prefill", "process_batch_result_decode"):
        setattr(BatchResultProcessor, name, checked(getattr(BatchResultProcessor, name)))
    DecodeCudaGraphRunner.capture = capture
    DecodeCudaGraphRunner.can_run_graph = can_run_graph
    DecodeCudaGraphRunner.execute = execute
    DecodeCudaGraphRunner._process_output_after_replay = _process_output_after_replay
    STATE["hooked"] = True


FLAGS_ATTR = "rlk_graph_flags"
FLAG_TARGET = 32  # a sampled id outside the vocabulary (the LM-head forward narrowed it on the device)


def defer_checks() -> bool:
    """An eager strict step may leave its checks to device flags: SM100 builds with the hooks that read
    them (the decode-graph mode). Elsewhere the step reads the results on the host first."""
    from rl_engine.backends.extension import sm100_build

    return decode_graphs_on() and STATE["hooked"] and sm100_build()


def require_flags_read() -> None:
    """Every step's flags are read when SGLang processes its result (overlap: at most 2 in flight)."""
    unread = STATE.get("flag_snapshots", 0) - STATE.get("flag_checks", 0)
    if unread > 2 or STATE["step_flag"] is not None:
        raise RuntimeError(f"strict Muse Glimmer: {unread} steps' device flags were never read")


def flags_pending() -> bool:
    """The step being sampled carries device flags: a decode-graph replay, or :func:`defer_checks`."""
    return STATE["step_flag"] is not None


@contextmanager
def device_target_ids():
    """Scope of the sampled-id selected logprob of a step with device flags: the overlay LM-head forward narrows
    the ids on the device (no host read); the ids are range-checked into the device flags instead.
    """
    from rl_engine.backends.extension import _C, sm100_build

    name = (
        "softcap_sm100_set_device_targets" if sm100_build() else "softcap_wgmma_set_device_targets"
    )
    setter = getattr(_C, name, None)
    if setter is None:
        raise RuntimeError(f"strict decode graphs need rl_engine._C.{name}; rebuild _C")
    setter(True)
    try:
        yield
    finally:
        setter(False)


class _StepFlags:
    def __init__(self, flag: torch.Tensor):
        self.flag = flag  # the step's device error bits (a graph's: overwritten by the next replay)
        self.flags: torch.Tensor | None = None  # the step's own copy, sampled-id check included


@contextmanager
def replay_flags(logits_output: Any):
    """After sampling a step with device flags: the caller sets ``.flags``, a copy of ``.flag`` (one value or
    one per row) with the sampled-id range check added. It goes with the step's output; SGLang's
    result processing reads it after its own copy-done sync (``process_batch_result_*`` hooks),
    before any output of the step is emitted."""
    flag, STATE["step_flag"] = STATE["step_flag"], None
    if flag is None:
        raise RuntimeError("strict Muse Glimmer: no device flags pending for this step")
    step = _StepFlags(flag)
    yield step
    if step.flags is None:
        raise RuntimeError("strict Muse Glimmer: a step's device flags were dropped")
    setattr(logits_output, FLAGS_ATTR, step.flags)
    STATE["flag_snapshots"] = STATE.get("flag_snapshots", 0) + 1


def snapshot_flags(logits_output: Any, ids: torch.Tensor, vocab: int) -> None:
    """:func:`replay_flags` with the range check of ``ids`` alone."""
    with replay_flags(logits_output) as step:
        bad = ((ids < 0) | (ids >= vocab)).any().to(torch.int32).view(1) * FLAG_TARGET
        step.flags = step.flag.bitwise_or(bad)


def check_flags(logits_output: Any) -> None:
    """At the post-sampling sync of a step: a set device flag raises (fail closed)."""
    snap = getattr(logits_output, FLAGS_ATTR, None)
    if snap is None:
        return
    setattr(logits_output, FLAGS_ATTR, None)
    code = 0
    for value in snap.tolist():
        code |= value
    STATE["flag_checks"] = STATE.get("flag_checks", 0) + 1
    if code:
        graph = getattr(STATE["model"], "rlk_graph", None)
        what = graph.describe(code) if graph is not None else "?"
        if code & FLAG_TARGET:
            what += ", sampled id outside the vocabulary"
        raise RuntimeError(f"strict Muse Glimmer device check failed (flags 0x{code:x}: {what})")


def recapture() -> None:
    """Re-capture every decode graph (after the first adapter install: graphs then read the slots)."""
    runner = STATE["runner"]
    if runner is None:
        raise RuntimeError("strict decode graphs: nothing captured yet")
    STATE["recaptures"] += 1
    torch.cuda.synchronize()
    runner.capture()
