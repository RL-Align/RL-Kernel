# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared recording helpers for the engine operator traces (vLLM and Megatron).

The engine captures hook modules and wrap model functions; every hit becomes one record of
the current layer scope and phase. Hooks and wraps are undone by :meth:`TraceRecorder.close`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.qwen3_8.operator_sites import MODEL_SCOPE, operator_sites
from rl_engine.runtime.provenance.operator_trace import (
    OperatorTrace,
    check_operator_trace,
    load_records,
)

# (family, tensor_role) pairs one hooked operator stands for; a fused kernel has several.
Emissions = Sequence[tuple[str, str]]


def first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = first_tensor(item)
            if found is not None:
                return found
    return None


def type_path(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__name__}"


class TraceRecorder:
    """Records what runs while ``active``; ``phase`` and ``scope`` are set by the capture."""

    def __init__(self, trace: OperatorTrace, backend: str) -> None:
        self.trace = trace
        self.backend = backend
        self.active = False
        self.phase = ""
        self.scope: tuple[int | None, str] = (None, MODEL_SCOPE)
        self.backward = False
        self.state_slot: int | None = None
        self.kv_page: int | None = None
        self._undo: list[Callable[[], None]] = []

    def add_handle(self, handle: Any) -> None:
        """Remove a torch hook handle on :meth:`close`."""

        self._undo.append(handle.remove)

    def emit(self, emissions: Emissions, kernel: str, output: Any) -> None:
        tensor = first_tensor(output)
        if not self.active or tensor is None:
            return
        layer_id, layer_type = self.scope
        for family, role in emissions:
            identity: dict[str, Any] = dict(
                layer_id=layer_id,
                layer_type=layer_type,
                family=family,
                tensor_role=role,
                requested_backend=self.backend,
                actual_backend=self.backend,
                kernel_id=kernel,
                fallback=False,
            )
            if family in ("gdn_causal_conv", "gdn_recurrence"):
                identity["state_slot"] = self.state_slot
            if family == "attention_core":
                identity["kv_page"] = self.kv_page
            dtype = str(tensor.dtype).removeprefix("torch.")
            self.trace.record(phase=self.phase, dtype=dtype, **identity)
            if self.backward and tensor.requires_grad:
                # Fires only if the backward pass really reaches this output.
                tensor.register_hook(self._backward_hook(identity))

    def _backward_hook(self, identity: dict[str, Any]) -> Callable[[torch.Tensor], None]:
        # A gradient on a forward output does not show which backward kernel ran.
        identity = {**identity, "kernel_id": None}

        def record(grad: torch.Tensor) -> None:
            dtype = str(grad.dtype).removeprefix("torch.")
            self.trace.record(phase="backward", dtype=dtype, **identity)

        return record

    def hook(self, module: Any, emissions: Emissions, kernel: str | None = None) -> None:
        name = kernel or type_path(module)
        handle = module.register_forward_hook(lambda _m, _i, out: self.emit(emissions, name, out))
        self.add_handle(handle)

    def layer_scope(self, module: Any, layer_id: int, layer_type: str) -> None:
        def enter(_module: Any, _inputs: Any) -> None:
            self.scope = (layer_id, layer_type)

        def leave(_module: Any, _inputs: Any, _output: Any) -> None:
            self.scope = (None, MODEL_SCOPE)

        self.add_handle(module.register_forward_pre_hook(enter))
        self.add_handle(module.register_forward_hook(leave))

    def wrap(
        self,
        owner: Any,
        name: str,
        emissions: Emissions,
        *,
        kernel: str | None = None,
        output: Callable[[Any, tuple[Any, ...], dict[str, Any]], Any] | None = None,
    ) -> bool:
        """Record every call of ``owner.name``; ``output`` picks the tensor that stands for it."""

        original = getattr(owner, name, None)
        if original is None:
            return False
        label = kernel or f"{original.__module__}.{original.__qualname__}"

        @wraps(original)  # a second wrap still names the kernel, not the wrapper
        def traced(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            self.emit(emissions, label, result if output is None else output(result, args, kwargs))
            return result

        had_own = name in vars(owner)
        setattr(owner, name, traced)

        def restore() -> None:
            if had_own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)

        self._undo.append(restore)
        return True

    def close(self) -> None:
        while self._undo:
            self._undo.pop()()


def write_and_report(
    payload: dict[str, Any], out_dir: str | Path, num_layers: int, side: str
) -> int:
    """Write ``<side>.json`` and print its coverage; nonzero on an absent or unknown site."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{side}.json"
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    records = load_records([path])
    problems = check_operator_trace(records, operator_sites(num_layers, (side,)), mode="audit")
    absent = [problem for problem in problems if problem.endswith("no record")]
    unexpected = [problem for problem in problems if problem.startswith("unexpected")]
    print(f"records={len(records)} families={len({r.family for r in records})}")
    print(f"absent_sites={len(absent)} unexpected={len(unexpected)} problems={len(problems)}")
    for problem in (absent + unexpected)[:40]:
        print(f"  {problem}")
    return 1 if absent or unexpected else 0
