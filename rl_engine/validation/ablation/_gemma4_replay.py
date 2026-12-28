# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared selection and exact comparisons for Gemma 4 replay diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeGuard

import torch
from torch import Tensor

from rl_engine.validation.ablation.gemma4_overlay import _element_bits

Outputs = Mapping[str, Tensor]
Capture = Mapping[str, Any]
ControlPairs = Mapping[str, Mapping[str, Capture]]
Report = dict[str, Any]
# One aligned token per side. Each probe supplies its own shapes and dtypes.
Schema = dict[str, tuple[tuple[int | None, ...], tuple[torch.dtype, ...]]]
FLOATS = (torch.float16, torch.bfloat16, torch.float32)
FP32 = (torch.float32,)
_PAIRS = {
    "C0": ("baseline", "repartitioned", "partition_id"),
    "C1": ("alone", "batch", "batch_size"),
    "C2": ("prefill", "decode", "query_count"),
}


def _tensor(x: Any) -> TypeGuard[Tensor]:
    return (
        isinstance(x, Tensor)
        and x.layout == torch.strided
        and x.device.type in ("cpu", "cuda")
        and not x.is_nested
        and x.numel() > 0
    )


def dimension(capture: Capture, name: str, axis: int) -> int | None:
    x = capture.get(name)
    return x.shape[axis] if _tensor(x) and x.ndim > axis else None


@torch.no_grad()
def overlaps(a: Tensor, b: Tensor) -> bool:
    # Nonempty strided tensors. Disjoint slices of a single allocation are fine.
    # Treat intersecting byte spans conservatively, including interleaved views.
    def end(t: Tensor) -> int:
        last = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
        return t.data_ptr() + (last + 1) * t.element_size()

    return a.data_ptr() < end(b) and b.data_ptr() < end(a)


def compare(reference: Outputs, candidate: Outputs) -> Report:
    """Score only supplied boundaries in reference order. No intervention is implied."""
    if not isinstance(candidate, Mapping) or not candidate or candidate.keys() - reference.keys():
        raise ValueError(f"expected a nonempty subset of {list(reference)}")
    counts, indices, signed_zero_only = {}, {}, {}
    for name, x in reference.items():
        if name not in candidate:
            continue
        y = candidate[name]
        if not _tensor(y) or x.shape != y.shape or x.device != y.device or x.dtype != y.dtype:
            raise ValueError(f"incomparable {name} shape, device or dtype")
        if x.is_floating_point() and not bool(torch.isfinite(x).all() & torch.isfinite(y).all()):
            raise ValueError(f"non-finite {name}")
        changed = _element_bits(x) != _element_bits(y)
        counts[name] = int(changed.sum().item())
        if counts[name]:
            offset = int(changed.flatten().int().argmax().item())
            index = []
            for size in reversed(x.shape):
                offset, component = divmod(offset, size)
                index.append(component)
            indices[name] = index[::-1]
            if x.is_floating_point():
                signed_zero_only[name] = torch.equal(x, y)
    first = next(iter(indices), None)
    return dict(
        first_drift=first,
        bitwise_equal=first is None,
        mismatches=counts,
        first_mismatch_index=indices,
        signed_zero_only=signed_zero_only,
    )


def _text(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _pair(
    row: str, pair: Mapping[str, Capture], schema: Callable[[Capture], Schema], layered: bool
) -> Report:
    left, right, axis = _PAIRS[row]
    if not isinstance(pair, Mapping) or set(pair) != {left, right}:
        raise ValueError(f"{row} requires {left} and {right}")
    a, b = pair[left], pair[right]
    if not isinstance(a, Mapping) or not isinstance(b, Mapping) or a.keys() != b.keys():
        raise ValueError(f"{row} requires identical capture fields")
    shared = ["replay_id", "sample_id", "position"]
    if layered:
        shared.append("layer_index")
    if row == "C0":
        shared.append("ownership_id")
    context: dict[str, Any] = {}
    for name in shared:
        x, y = a.get(name), b.get(name)
        integer = type(x) is int and x >= 0
        valid = integer if name in ("position", "layer_index") else _text(x)
        if name == "sample_id":
            valid = valid or integer
        if not valid or type(x) is not type(y) or x != y:
            raise ValueError(f"{row} requires matching {name}")
        context[name] = x

    x, y = a.get(axis), b.get(axis)
    if row == "C0":
        if not _text(x) or not _text(y) or x.strip() == y.strip():
            raise ValueError("C0 requires distinct partition_id values")
    else:
        single, multi = (x, y) if row == "C1" else (y, x)
        if type(single) is not int or type(multi) is not int or single != 1 or multi <= 1:
            raise ValueError(f"{row} requires single and multi {axis} captures")
        if row == "C2" and multi > context["position"] + 1:
            raise ValueError("C2 prefill query_count exceeds the prefix at this position")
    context[axis] = [x, y]
    spec = schema(a)
    fields = a.keys() - context.keys()
    if not fields or fields - spec.keys():
        raise ValueError(f"{row} expects a nonempty subset of {list(spec)}")
    ref, got = {}, {}
    device = None
    float_dtype = None
    for name, (shape, dtypes) in spec.items():
        if name not in fields:
            continue
        x, y = a[name], b[name]
        if not _tensor(x) or not _tensor(y) or x.dtype not in dtypes:
            raise ValueError(f"{row} invalid tensor for {name}")
        if dtypes == FLOATS:
            float_dtype = float_dtype or x.dtype
            if x.dtype != float_dtype:
                raise ValueError(f"{row} inconsistent capture dtype for {name}")
        device = device or x.device
        if (
            x.device != device
            or x.ndim != len(shape)
            or any(n is not None and n != s for n, s in zip(shape, x.shape))
        ):
            raise ValueError(f"{row} invalid shape or device for {name}")
        if x.device == y.device and overlaps(x, y):
            raise ValueError(f"{row} {name} needs independent snapshots. Clone at capture time.")
        ref[name], got[name] = x, y
    return dict(compare(ref, got), labels=[left, right], context=context)


def plan(
    inputs: tuple[Any, ...],
    probes: set[str],
    schema: Callable[[Capture], Schema],
    runtime_outputs: Outputs | None,
    control_pairs: ControlPairs | None,
    checks: Sequence[str] | None,
    *,
    layered: bool = False,
    local_options: bool = False,
    local_c2: str | None = None,
) -> tuple[Report, set[str]]:
    """Resolve checks before local execution. Captured pairs never require local operators."""
    local = any(x is not None for x in inputs)
    if local and any(x is None for x in inputs):
        raise ValueError("supply all required local inputs together")
    if not local and (local_options or runtime_outputs is not None):
        raise ValueError("runtime_outputs and local options require local inputs")
    pairs = {} if control_pairs is None else control_pairs
    if (
        not isinstance(pairs, Mapping)
        or pairs.keys() - _PAIRS.keys()
        or (control_pairs is not None and not pairs)
    ):
        raise ValueError("control_pairs expects nonempty C0, C1 or C2 pairs")
    available = set(pairs)
    if local:
        available.update(probes | {"repeat_control"})
        if runtime_outputs is not None:
            available.add("runtime_outputs")
    if checks is None:
        selected = available
    else:
        if (
            not isinstance(checks, Sequence)
            or isinstance(checks, str)
            or not checks
            or not all(isinstance(c, str) for c in checks)
            or len(set(checks)) != len(checks)
        ):
            raise ValueError("checks expects a nonempty sequence of unique names")
        selected = set(checks)
        # Include both the local handoff and a saved C2 pair when available.
        if "C2" in selected and local_c2 is not None and local_c2 in available:
            if local_c2 in selected:
                raise ValueError(f"duplicate local C2 request: select C2 or {local_c2}")
            selected.add(local_c2)
            if "C2" not in pairs:
                selected.remove("C2")
        missing = selected - available
        if missing:
            raise ValueError(f"unknown checks or missing inputs for {sorted(missing)}")
    if not selected:
        raise ValueError("provide local inputs or control_pairs")
    captures = {k: _pair(k, pairs[k], schema, layered) for k in _PAIRS if k in selected}
    report: Report = dict(
        arms={}, control_pairs=captures, runtime_outputs=None, repeat_control=None
    )
    return report, selected - _PAIRS.keys()


def reference(
    report: Report,
    selected: set[str],
    compute: Callable[[], dict[str, Tensor]],
    runtime_outputs: Outputs | None,
) -> dict[str, Tensor]:
    baseline = compute()
    if "repeat_control" in selected:
        report["repeat_control"] = compare(baseline, compute())
    if "runtime_outputs" in selected:
        assert runtime_outputs is not None
        report["runtime_outputs"] = compare(baseline, runtime_outputs)
    return baseline
