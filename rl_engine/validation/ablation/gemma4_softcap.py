# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed-input Gemma 4 softcap diagnostics for the #415 replay matrix."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor

from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp
from rl_engine.validation.ablation.gemma4_overlay import compare_gemma4_boundaries
from rl_engine.validation.common.logprob_drift import summarize_logprob_drift

_Capture = Mapping[str, Any]
_Pair = Mapping[str, _Capture]
_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_ID_DTYPES = (torch.int32, torch.int64)
_BATCH = "softcap_batch_composition"
_DISABLED = "softcap_disabled"
_AFTER = "softcap_after_logprob"
_BF16 = "softcap_bf16_arithmetic"
_LOCAL = {_BATCH, _DISABLED, _AFTER, _BF16, "repeat_control"}
_PAIRS = {
    "C0": ("baseline", "repartitioned", "partition_id"),
    "C1": ("alone", "batch", "batch_size"),
    "C2": ("prefill", "decode", "query_count"),
}
_OUTPUTS = {"capped_logits": "pre_lse_logits", "logprob": "selected_score"}
_BOUNDARIES = {"raw_logits": "raw_logits", **_OUTPUTS}


def _dense(x: Any) -> bool:
    return isinstance(x, Tensor) and x.layout == torch.strided and not (x.is_meta or x.is_nested)


def _aligned(
    x: Any,
    shape: tuple[int, ...],
    device: torch.device,
    dtypes: tuple[torch.dtype, ...] = (torch.float32,),
) -> bool:
    return _dense(x) and x.shape == shape and x.device == device and x.dtype in dtypes


def _validate_inputs(
    logits: Tensor, target_ids: Tensor | None, active_mask: Tensor | None
) -> tuple[Tensor, Tensor | None, int]:
    if not _dense(logits) or logits.ndim < 2 or not all(logits.shape):
        raise ValueError("logits must have non-empty shape [*rows, vocab]")
    if logits.dtype not in _INPUT_DTYPES:
        raise ValueError("logits must be float16, bfloat16, or float32")
    shape, device = logits.shape[:-1], logits.device
    if active_mask is None:
        active_mask = torch.ones(shape, dtype=torch.bool, device=device)
    elif not _aligned(active_mask, shape, device, (torch.bool,)):
        raise ValueError("active_mask must be boolean and match the logits rows and device")
    active = logits[active_mask]
    if not len(active):
        raise ValueError("at least one row must be active")
    if not torch.isfinite(active).all():
        raise ValueError("active logits must be finite")
    if target_ids is None:
        return active_mask, None, len(active)
    if not _aligned(target_ids, shape, device, _ID_DTYPES):
        raise ValueError("target_ids must be int32/int64 and match the logits rows and device")
    ids = target_ids[active_mask]
    if ((ids < 0) | (ids >= logits.shape[-1])).any():
        raise ValueError("active target_ids must be within the vocabulary")
    return active_mask, target_ids.long().masked_fill(~active_mask, -100), len(active)


def _operators(
    device: torch.device, use_registry: bool, *, need_softcap: bool, need_logprob: bool
) -> tuple[Any, Any, dict[str, Any]]:
    needed = {}
    if need_softcap:
        needed["softcap"] = "final_logit_softcap"
    if need_logprob:
        needed["logprob"] = "batch_invariant_logp"
    ops: dict[str, Any] = {}
    preferred: dict[str, str] = {}
    if use_registry and needed:
        from rl_engine.runtime.provenance.identity import stable_operator_path
        from rl_engine.runtime.registry import kernel_registry
        from rl_engine.validation.operators.operator_specs import OP_SPECS

        for role, name in needed.items():
            first = kernel_registry.get_preferred_backend(name, device=device)
            if first is None:
                raise RuntimeError(f"No registered backend for {name} on {device}")
            op = kernel_registry.get_op(name, device=device)
            if stable_operator_path(op) not in OP_SPECS[name].candidate_paths.values():
                raise RuntimeError(f"Unexpected backend for {name}: {type(op).__name__}")
            ops[role] = op
            preferred[role] = first.value.rsplit(".", 1)[-1]
    else:
        native = {"softcap": NativeFinalLogitSoftcapOp, "logprob": NativeBatchInvariantLogpOp}
        ops = {k: native[k]() for k in needed}
        preferred = {k: type(op).__name__ for k, op in ops.items()}
    actual = {k: type(op).__name__ for k, op in ops.items()}
    route = {
        "requested_backend": "registry" if use_registry else "pytorch",
        "preferred_backend": preferred,
        "actual_backend": actual,
        "fallback": actual != preferred,
    }
    return ops.get("softcap"), ops.get("logprob"), route


def _run_fp32(op: Any, x: Tensor, ids: Tensor | None = None) -> Tensor:
    # Check the exact shape before a single-row result can broadcast in the C1 buffer.
    output = op(x) if ids is None else op(x, ids)
    expected = x.shape if ids is None else ids.shape
    if not _aligned(output, expected, x.device):
        raise ValueError(f"{type(op).__name__} must return aligned FP32 with shape {expected}")
    return output


def _capture(pre_lse: Tensor, targets: Tensor | None, logprob: Any) -> dict[str, Tensor]:
    result = {"pre_lse_logits": pre_lse}
    if targets is not None:
        result["selected_score"] = _run_fp32(logprob, pre_lse, targets)
    return result


def _bits(value: Tensor) -> Tensor:
    # FP16, BF16 and FP32 only. Numeric equality loses the sign of zero.
    return value.resolve_neg().view(torch.int32 if value.element_size() == 4 else torch.int16)


def _compare(
    reference: dict[str, Tensor],
    candidate: dict[str, Tensor],
    mask: Tensor,
    *,
    probe: str | None = None,
) -> dict[str, Any]:
    """Compare packed rows. Map the first difference back to input coordinates."""
    # Repeat and capture comparisons are outside the overlay.
    report = (
        compare_gemma4_boundaries(probe, reference, candidate)
        if probe
        else {"mismatches": {}, "first_drift": None}
    )
    counts = report["mismatches"]
    for name, got in candidate.items():
        ref = reference[name]
        first = None
        # The overlay already counted mismatches. Revisit only boundaries with drift.
        if not probe or counts[name]:
            changed = _bits(got) != _bits(ref)
            if not probe:
                counts[name] = int(changed.sum().item())
                if counts[name] and report["first_drift"] is None:
                    report["first_drift"] = name
            if counts[name]:
                offset = int(changed.flatten().int().argmax().item())
                row, col = divmod(offset, ref.size(1) if ref.ndim == 2 else 1)
                first = mask.nonzero()[row].tolist()
                if ref.ndim == 2:
                    first.append(col)

        if name == "selected_score":
            stats = asdict(summarize_logprob_drift(got, ref))
        else:
            diff = (got.float() - ref.float()).abs()
            stats = {
                "active_count": diff.numel(),
                "max_abs": diff.max().item(),
                "mean_abs": diff.double().mean().item(),
            }
        if not all(math.isfinite(value) for value in stats.values()):
            raise ValueError(f"non-finite {name} or FP32 difference in an active position")
        report[name] = dict(
            stats,
            bitwise_mismatch_count=counts[name],
            first_mismatch_index=first,
            signed_zero_only=bool(counts[name]) and torch.equal(ref, got),
        )
    return report


def _batch_composition(
    logits: Tensor,
    targets: Tensor | None,
    mask: Tensor,
    full: dict[str, Tensor],
    softcap: Any,
    logprob: Any,
) -> dict[str, Any]:
    """Replay each active row alone against its original batch, using the same ops."""
    rows = logits[mask]
    ids = targets[mask] if targets is not None else None
    alone = {name: torch.empty_like(value) for name, value in full.items()}
    for i in range(len(rows)):
        target = ids[i : i + 1] if ids is not None else None
        for name, value in _capture(_run_fp32(softcap, rows[i : i + 1]), target, logprob).items():
            alone[name][i] = value[0]

    result = _compare(alone, full, mask, probe=_BATCH)
    result["batch_rows"] = mask.numel()
    return result


def _runtime_boundaries(
    values: Mapping[str, Tensor], logits: Tensor, targets: Tensor | None, mask: Tensor
) -> dict[str, Tensor]:
    if not isinstance(values, Mapping) or not values or values.keys() - _OUTPUTS.keys():
        raise ValueError("runtime_outputs expects capped_logits, logprob, or both")
    if "logprob" in values and targets is None:
        raise ValueError("runtime_outputs logprob requires target_ids")
    packed = {}
    for key, name in _OUTPUTS.items():
        if key not in values:
            continue
        value = values[key]
        shape = logits.shape if key == "capped_logits" else mask.shape
        if not _aligned(value, shape, logits.device):
            raise ValueError(f"{name} must be aligned FP32 on the logits device")
        packed[name] = value[mask]
    return packed


def _pair_context(row: str, left: _Capture, right: _Capture) -> dict[str, Any]:
    axis = _PAIRS[row][2]
    shared = {"replay_id", "sample_id", "position"}
    if row == "C0":
        shared.add("ownership_id")
    if left.keys() - shared - {axis, "target_ids"} - _BOUNDARIES.keys():
        raise ValueError(f"unexpected {row} capture field")
    for key in shared:
        a, b = left.get(key), right.get(key)
        if key == "position" or (key == "sample_id" and type(a) is int):
            valid = type(a) is int and a >= 0
        else:
            valid = isinstance(a, str) and bool(a.strip())
        if not valid or type(a) is not type(b) or a != b:
            raise ValueError(f"{row} requires matching {key}")
    a, b = left.get(axis), right.get(axis)
    if row == "C0":
        plans = {v.strip() for v in (a, b) if isinstance(v, str) and v.strip()}
        if len(plans) != 2:
            raise ValueError("C0 requires distinct partition_id values")
    else:
        single, multi = (a, b) if row == "C1" else (b, a)
        if type(single) is not int or type(multi) is not int or single != 1 or multi <= 1:
            raise ValueError(f"{row} requires single and multi {axis} captures")
        if row == "C2" and multi > left["position"] + 1:
            raise ValueError("C2 prefill query_count exceeds the prefix at this position")
    return {**{k: left[k] for k in sorted(shared)}, axis: [a, b]}


def _overlap(a: Tensor, b: Tensor) -> bool:
    # Nonempty strided tensors. Disjoint slices of a single allocation are fine.
    # Treat intersecting byte spans conservatively, including interleaved views.
    def end(t: Tensor) -> int:
        last = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
        return t.data_ptr() + (last + 1) * t.element_size()

    return a.data_ptr() < end(b) and b.data_ptr() < end(a)


def _compare_pair(row: str, pair: _Pair) -> dict[str, Any]:
    """Compare snapshots of one logical token. The caller establishes the replay identity."""
    first, second, _ = _PAIRS[row]
    if not isinstance(pair, Mapping) or set(pair) != {first, second}:
        raise ValueError(f"{row} requires {first} and {second} captures")
    left, right = pair[first], pair[second]
    if not all(isinstance(t, Mapping) for t in (left, right)) or left.keys() != right.keys():
        raise ValueError(f"{row} requires identical capture fields")
    context = _pair_context(row, left, right)

    ref, got = {}, {}
    device = None
    vocab = 0
    for key, name in _BOUNDARIES.items():
        if key not in left:
            continue
        x, y = left[key], right[key]
        if not _dense(x):
            raise ValueError(f"{row} expects a dense tensor for {key}")
        device = device or x.device
        if key != "logprob" and not vocab:
            if x.ndim != 2 or not x.size(1):
                raise ValueError(f"{row} expects [1, vocab] for {key}")
            vocab = x.size(1)
        shape = (1,) if key == "logprob" else (1, vocab)
        dtypes = _INPUT_DTYPES if key == "raw_logits" else (torch.float32,)
        if not _aligned(x, shape, device, dtypes) or not _aligned(y, shape, device, (x.dtype,)):
            raise ValueError(f"incomparable {row} boundary {key}")
        if _overlap(x, y):
            raise ValueError(f"{row} {key} requires independent snapshots. Clone at capture time.")
        ref[name], got[name] = x, y
    if not ref:
        raise ValueError(f"{row} requires at least one boundary")
    if "logprob" in left and "target_ids" not in left:
        raise ValueError(f"{row} logprob requires target_ids")
    if "target_ids" in left:
        a, b = left["target_ids"], right["target_ids"]
        if (
            not _aligned(a, (1,), device, _ID_DTYPES)
            or not _aligned(b, (1,), device, (a.dtype,))
            or not torch.equal(a, b)
        ):
            raise ValueError(f"{row} requires matching target_ids of shape [1] and dtype")
        target = a.item()
        if target < 0 or (vocab and target >= vocab):
            raise ValueError(f"{row} target_ids outside vocabulary")
    result = _compare(ref, got, torch.ones(1, device=device, dtype=torch.bool))
    result.update(
        labels=[first, second], bitwise_equal=result["first_drift"] is None, context=context
    )
    return result


def _local_replay(
    logits: Tensor,
    target_ids: Tensor | None,
    active_mask: Tensor | None,
    use_registry: bool,
    runtime_outputs: Mapping[str, Tensor] | None,
    selected: set[str],
) -> dict[str, Any]:
    mask, targets, active_rows = _validate_inputs(logits, target_ids, active_mask)
    if _BATCH in selected and active_rows < 2:
        raise ValueError(
            "C1 (softcap_batch_composition) requires at least two active rows after active_mask. "
            "Provide another row or use checks=['repeat_control'] for a repeat only."
        )
    external = {}
    if "runtime_outputs" in selected and runtime_outputs is not None:
        external = _runtime_boundaries(runtime_outputs, logits, targets, mask)
    experiments = selected - {"runtime_outputs"}
    if not experiments and "selected_score" not in external:
        targets = None
    # Pure capture checks never need to re-dispatch the operator under test.
    dispatch = use_registry and bool(experiments)
    device = logits.device
    softcap, logprob, route = _operators(
        device,
        dispatch,
        need_softcap=bool(experiments - {_BF16}) or (bool(external) and not dispatch),
        need_logprob=targets is not None,
    )

    def capture(
        pre_lse: Tensor, ids: Tensor | None = targets, scorer: Any = logprob
    ) -> dict[str, Tensor]:
        return {k: v[mask] for k, v in _capture(pre_lse, ids, scorer).items()}

    # A registered kernel may reproduce its own bug. Compute a separate native
    # reference in mixed calls and reuse the native baseline in all other calls.
    ref = {}
    if external and dispatch:
        ref = capture(
            _run_fp32(NativeFinalLogitSoftcapOp(), logits),
            targets if "selected_score" in external else None,
            NativeBatchInvariantLogpOp(),
        )
    baseline = capture(_run_fp32(softcap, logits)) if softcap is not None else {}
    check = None
    if external:
        ref = ref or baseline
        # A non-target -inf can disappear in logsumexp in a score-only comparison.
        if (
            external.keys() == {"selected_score"}
            and not torch.isfinite(ref["pre_lse_logits"]).all()
        ):
            raise ValueError("non-finite pre_lse_logits before scoring")
        check = _compare(ref, external, mask)
        references = {"softcap": NativeFinalLogitSoftcapOp.__name__}
        if "selected_score" in external:
            references["logprob"] = NativeBatchInvariantLogpOp.__name__
        check["reference_implementations"] = references
        del ref

    repeat = None
    if "repeat_control" in selected:
        repeat = _compare(baseline, capture(_run_fp32(softcap, logits)), mask)

    arms = {}
    implementations = dict(route["actual_backend"])
    if _BATCH in selected:
        arms[_BATCH] = _batch_composition(logits, targets, mask, baseline, softcap, logprob)
    if selected & {_DISABLED, _AFTER}:
        raw = capture(logits.float())
        if _DISABLED in selected:
            arms[_DISABLED] = _compare(baseline, raw, mask, probe=_DISABLED)
        if _AFTER in selected:
            # Saturation would otherwise turn an infinite raw score into a finite value.
            if not torch.isfinite(raw["selected_score"]).all():
                raise ValueError("non-finite selected_score before softcap")
            misplaced = {**raw, "selected_score": _run_fp32(softcap, raw["selected_score"])}
            arms[_AFTER] = _compare(baseline, misplaced, mask, probe=_AFTER)
    if _BF16 in selected:
        # Both sides see identical BF16 inputs. Only the arithmetic precision changes.
        common = logits.bfloat16()
        if logits.dtype == torch.float32 and not torch.isfinite(common[mask]).all():
            raise ValueError("active logits overflow the common BF16 input")
        native = NativeFinalLogitSoftcapOp()
        low = (30.0 * torch.tanh(common / 30.0)).float()
        arms[_BF16] = _compare(capture(native(common)), capture(low), mask, probe=_BF16)
        implementations["bf16_arithmetic_softcap"] = type(native).__name__

    for name, arm in arms.items():
        dtype = torch.bfloat16 if name == _BF16 else logits.dtype
        arm["comparison_input_dtype"] = str(dtype)
        arm["input_quantized_for_comparison"] = dtype != logits.dtype
        if targets is not None:
            arm["score_semantics"] = "unnormalized_score" if name == _AFTER else "selected_logprob"

    cuda = device.type == "cuda"
    return {
        "scope": "softcap_only" if targets is None else "softcap_and_selected_logprob",
        "baseline": "fp32_softcap_before_logprob" if targets is not None else "fp32_softcap",
        "reference_implementations": implementations,
        "provenance": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if cuda else None,
            "cuda_capability": (
                list(torch.cuda.get_device_capability(device))
                if cuda and torch.version.cuda is not None
                else None
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "hip_version": torch.version.hip,
            "input_dtype": str(logits.dtype),
            "shape": list(logits.shape),
            "active_rows": active_rows,
            "cap": 30.0,
            **route,
        },
        "repeat_control": repeat,
        "runtime_outputs": check,
        "arms": arms,
    }


def _select_checks(available: set[str], checks: Sequence[str] | None) -> set[str]:
    if checks is None:
        if not available:
            raise ValueError("provide logits or control_pairs")
        return available
    if not isinstance(checks, Sequence) or isinstance(checks, str) or not checks:
        raise ValueError("checks expects a nonempty sequence of names")
    if not all(isinstance(c, str) for c in checks) or len(checks) != len(set(checks)):
        raise ValueError("checks expects unique names")
    selected = set(checks)
    # C1 selects both the local probe and a captured pair when both exist.
    if "C1" in selected and _BATCH in available:
        if _BATCH in selected:
            raise ValueError(f"duplicate local C1 request: select C1 or {_BATCH}")
        selected.add(_BATCH)
        if "C1" not in available:
            selected.remove("C1")

    missing = selected - available
    if not missing:
        return selected
    name = min(missing)
    if name in _PAIRS:
        left, right, _ = _PAIRS[name]
        source = "logits or control_pairs" if name == "C1" else "control_pairs"
        raise ValueError(f"{name} requires {source}['{name}'] with {left} and {right} captures")
    if name == "runtime_outputs":
        raise ValueError("runtime_outputs requires logits and captured capped_logits or logprob")
    if name == _AFTER:
        raise ValueError("softcap_after_logprob requires logits and target_ids")
    if name in _LOCAL:
        raise ValueError(f"local checks including {name} require logits")
    raise ValueError(f"unknown checks entry {name!r}")


@torch.no_grad()
def run_logit_softcap_ablation(
    logits: Tensor | None = None,
    target_ids: Tensor | None = None,
    *,
    runtime_outputs: Mapping[str, Tensor] | None = None,
    control_pairs: Mapping[str, _Pair] | None = None,
    checks: Sequence[str] | None = None,
    active_mask: Tensor | None = None,
    use_registry: bool = False,
) -> dict[str, Any]:
    """Replay raw LM-head logits or compare aligned runtime captures.

    With logits, run a repeat, local C1 (at least two active rows) and applicable A6
    probes. Add target_ids for scores, runtime_outputs for reference comparisons and
    control_pairs for captured C0/C1/C2. The registry only selects local experiments.
    Runtime comparisons always use native operators. Use checks to select a subset.
    See docs/validation/gemma4-softcap.md for examples and capture fields.
    """
    if not isinstance(use_registry, bool):
        raise ValueError("use_registry must be boolean")
    if logits is None and (
        use_registry or any(v is not None for v in (target_ids, active_mask, runtime_outputs))
    ):
        raise ValueError("target_ids, active_mask, runtime_outputs and use_registry require logits")
    pairs = {} if control_pairs is None else control_pairs
    if (
        not isinstance(pairs, Mapping)
        or pairs.keys() - _PAIRS.keys()
        or (control_pairs is not None and not pairs)
    ):
        raise ValueError("control_pairs expects nonempty C0, C1 or C2 pairs")

    available = set(pairs)
    if logits is not None:
        available.update(_LOCAL)
        if target_ids is None:
            available.remove(_AFTER)
        if runtime_outputs is not None:
            available.add("runtime_outputs")
    selected = _select_checks(available, checks)
    report: dict[str, Any] = {
        "schema_version": "rlkernel.gemma4.softcap_ablation.v2",
        "control_pairs": {k: _compare_pair(k, pairs[k]) for k in _PAIRS if k in selected},
    }
    local = selected - _PAIRS.keys()
    if local and logits is not None:
        report.update(
            _local_replay(logits, target_ids, active_mask, use_registry, runtime_outputs, local)
        )
    else:
        report.update(
            scope="captured_pairs_only", arms={}, repeat_control=None, runtime_outputs=None
        )
    return report
