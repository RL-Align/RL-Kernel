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
_LOCAL = (
    "repeat_control",
    "softcap_batch_composition",
    "softcap_disabled",
    "softcap_bf16_arithmetic",
    "softcap_after_logprob",
)
_PAIRS = {
    "C0": ("baseline", "repartitioned"),
    "C1": ("alone", "batch"),
    "C2": ("prefill", "decode"),
}
_OUTPUTS = {"capped_logits": "pre_lse_logits", "logprob": "selected_score"}
_BOUNDARIES = {"raw_logits": "raw_logits", **_OUTPUTS}


def _dense(value: Any) -> bool:
    return isinstance(value, Tensor) and value.layout == torch.strided and not value.is_meta


def _validate_inputs(
    logits: Tensor, target_ids: Tensor | None, active_mask: Tensor | None
) -> tuple[Tensor, Tensor | None]:
    if not _dense(logits) or logits.ndim < 2 or not all(logits.shape):
        raise ValueError("logits must have non-empty shape [*rows, vocab]")
    if logits.dtype not in _INPUT_DTYPES:
        raise ValueError("logits must be float16, bfloat16, or float32")
    if active_mask is None:
        active_mask = torch.ones(logits.shape[:-1], dtype=torch.bool, device=logits.device)
    if (
        not _dense(active_mask)
        or active_mask.shape != logits.shape[:-1]
        or active_mask.dtype != torch.bool
        or active_mask.device != logits.device
    ):
        raise ValueError("active_mask must be boolean and match the logits rows and device")
    if not bool(active_mask.any()):
        raise ValueError("at least one row must be active")
    if not bool(torch.isfinite(logits[active_mask]).all()):
        raise ValueError("active logits must be finite")
    if target_ids is None:
        return active_mask, None
    if (
        not _dense(target_ids)
        or target_ids.shape != logits.shape[:-1]
        or target_ids.dtype not in (torch.int32, torch.int64)
        or target_ids.device != logits.device
    ):
        raise ValueError("target_ids must be int32/int64 and match the logits rows and device")
    ids = target_ids[active_mask]
    if bool(((ids < 0) | (ids >= logits.shape[-1])).any()):
        raise ValueError("active target_ids must be within the vocabulary")
    return active_mask, target_ids.long().masked_fill(~active_mask, -100)


def _operators(
    device: torch.device, use_registry: bool, *, need_softcap: bool, need_logprob: bool
) -> tuple[Any, Any, dict[str, Any]]:
    names = {}
    if need_softcap:
        names["softcap"] = "final_logit_softcap"
    if need_logprob:
        names["logprob"] = "batch_invariant_logp"
    ops: dict[str, Any] = {}
    if use_registry and names:
        from rl_engine.runtime.registry import kernel_registry

        # Match get_op's hardware-adjusted order. Legacy paths can re-export classes.
        priority = kernel_registry._priority_map[kernel_registry._platform_for_device(device)]
        for key, name in names.items():
            ops[key] = kernel_registry.get_op(name, device=device)
        preferred = {key: priority[name][0].value.rsplit(".", 1)[-1] for key, name in names.items()}
    else:
        if need_softcap:
            ops["softcap"] = NativeFinalLogitSoftcapOp()
        if need_logprob:
            ops["logprob"] = NativeBatchInvariantLogpOp()
        preferred = {key: type(op).__name__ for key, op in ops.items()}
    actual = {key: type(op).__name__ for key, op in ops.items()}
    return (
        ops.get("softcap"),
        ops.get("logprob"),
        {
            "requested_backend": "registry" if use_registry else "pytorch",
            "preferred_backend": preferred,
            "actual_backend": actual,
            "fallback": actual != preferred,
        },
    )


def _run_fp32(op: Any, x: Tensor, ids: Tensor | None = None) -> Tensor:
    # A single-row result with the wrong shape could silently broadcast in the C1 buffer.
    output = op(x) if ids is None else op(x, ids)
    expected = x.shape if ids is None else ids.shape
    if (
        not _dense(output)
        or output.shape != expected
        or output.dtype != torch.float32
        or output.device != x.device
    ):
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
    if probe is not None:
        report = compare_gemma4_boundaries(probe, reference, candidate)
    else:
        # Repeats and external captures have no injected factor or overlay ID.
        counts = {
            name: int((_bits(got) != _bits(reference[name])).sum().item())
            for name, got in candidate.items()
        }
        report = {
            "mismatches": counts,
            "first_drift": next((key for key, count in counts.items() if count), None),
        }

    for name, got in candidate.items():
        ref = reference[name]
        first = None
        if report["mismatches"][name]:
            # Include signed zero. Avoid materializing all changed vocabulary indices.
            changed = _bits(got) != _bits(ref)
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
            stats, bitwise_mismatch_count=report["mismatches"][name], first_mismatch_index=first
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
    for i, row in enumerate(rows.split(1)):
        target = ids[i : i + 1] if ids is not None else None
        for name, value in _capture(_run_fp32(softcap, row), target, logprob).items():
            alone[name][i] = value[0]

    batch = full
    if len(rows) == 1:
        # A one-row input still needs a genuine change of batch and row position.
        mixed_logits = torch.cat((torch.zeros_like(rows), rows))
        mixed_ids = torch.cat((torch.zeros_like(ids), ids)) if ids is not None else None
        mixed = _capture(_run_fp32(softcap, mixed_logits), mixed_ids, logprob)
        batch = {name: value[1:] for name, value in mixed.items()}

    result = _compare(alone, batch, mask, probe="softcap_batch_composition")
    result["synthetic_peer"] = len(rows) == 1
    result["batch_rows"] = 2 if len(rows) == 1 else mask.numel()
    return result


def _observations(
    values: Mapping[str, Tensor], logits: Tensor, targets: Tensor | None, mask: Tensor
) -> dict[str, Tensor]:
    if not isinstance(values, Mapping) or not values or values.keys() - _OUTPUTS.keys():
        raise ValueError("observed expects capped_logits, logprob, or both")
    if "logprob" in values and targets is None:
        raise ValueError("observed logprob requires target_ids")
    packed = {}
    for key, name in _OUTPUTS.items():
        if key not in values:
            continue
        value = values[key]
        shape = logits.shape if key == "capped_logits" else mask.shape
        if (
            not _dense(value)
            or value.shape != shape
            or value.dtype != torch.float32
            or value.device != logits.device
        ):
            raise ValueError(f"{name} must be aligned FP32 on the logits device")
        packed[name] = value[mask]
    return packed


def _pair_context(row: str, left: _Capture, right: _Capture) -> dict[str, Any]:
    shared = {"replay_id", "sample_id", "position"}
    axis = {"C0": "partition_id", "C1": "batch_size", "C2": "query_count"}[row]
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
        if not all(isinstance(x, str) and x.strip() for x in (a, b)) or a == b:
            raise ValueError("C0 requires distinct partition_id values")
    else:
        single, multi = (a, b) if row == "C1" else (b, a)
        if type(single) is not int or type(multi) is not int or single != 1 or multi <= 1:
            raise ValueError(f"{row} requires single and multi {axis} captures")
    return {**{k: left[k] for k in sorted(shared)}, axis: [a, b]}


def _compare_pair(row: str, pair: _Pair) -> dict[str, Any]:
    """Compare one aligned position. Identity and the change of context are caller declarations."""
    labels = _PAIRS[row]
    if not isinstance(pair, Mapping) or set(pair) != set(labels):
        raise ValueError(f"{row} requires {labels[0]} and {labels[1]} captures")
    left, right = (pair[label] for label in labels)
    if (
        not isinstance(left, Mapping)
        or not isinstance(right, Mapping)
        or left.keys() != right.keys()
    ):
        raise ValueError(f"{row} requires identical capture fields")
    context = _pair_context(row, left, right)

    # A single logical token keeps row alignment explicit. Never gather or infer shard order.
    ref, got = {}, {}
    device = None
    vocab = None
    for key, name in _BOUNDARIES.items():
        if key not in left:
            continue
        x, y = left[key], right[key]
        if not _dense(x) or not _dense(y):
            raise ValueError(f"{row} expects dense tensors for {key}")
        device = x.device if device is None else device
        dtypes = _INPUT_DTYPES if key == "raw_logits" else (torch.float32,)
        if key != "logprob":
            if x.ndim != 2 or x.size(1) == 0:
                raise ValueError(f"{row} expects [1, vocab] for {key}")
            vocab = x.size(1) if vocab is None else vocab
        shape = (1,) if key == "logprob" else (1, vocab)
        if (
            x.shape != shape
            or y.shape != shape
            or x.dtype not in dtypes
            or y.dtype != x.dtype
            or x.device != device
            or y.device != device
        ):
            raise ValueError(f"incomparable {row} boundary {key}")
        ref[name], got[name] = x, y
    if not ref:
        raise ValueError(f"{row} requires at least one boundary")
    if "logprob" in left or "target_ids" in left:
        if "target_ids" not in left:
            raise ValueError(f"{row} logprob requires target_ids")
        ids = [left["target_ids"], right["target_ids"]]
        if any(
            not _dense(t)
            or t.dtype not in (torch.int32, torch.int64)
            or t.shape != (1,)
            or t.device != device
            for t in ids
        ) or not torch.equal(ids[0], ids[1]):
            raise ValueError(f"{row} requires matching target_ids of shape [1]")
        target = ids[0].item()
        if target < 0 or (vocab is not None and target >= vocab):
            raise ValueError(f"{row} target_ids outside vocabulary")
    result = _compare(ref, got, torch.ones(1, device=device, dtype=torch.bool))
    result.update(
        labels=list(labels),
        bitwise_equal=result["first_drift"] is None,
        context=context,
    )
    return result


def _local_replay(
    logits: Tensor,
    target_ids: Tensor | None,
    active_mask: Tensor | None,
    use_registry: bool,
    observed: Mapping[str, Tensor] | None,
    selected: set[str],
) -> dict[str, Any]:
    mask, targets = _validate_inputs(logits, target_ids, active_mask)
    external = _observations(observed, logits, targets, mask) if observed is not None else {}
    if selected == {"observed"} and "selected_score" not in external:
        targets = None
    softcap, logprob, route = _operators(
        logits.device,
        use_registry,
        need_softcap=selected != {"softcap_bf16_arithmetic"},
        need_logprob=targets is not None,
    )

    def capture(pre_lse: Tensor) -> dict[str, Tensor]:
        return {k: v[mask] for k, v in _capture(pre_lse, targets, logprob).items()}

    baseline = capture(_run_fp32(softcap, logits)) if softcap is not None else {}
    check = _compare(baseline, external, mask) if external else None
    repeat = None
    if "repeat_control" in selected:
        repeat = _compare(baseline, capture(_run_fp32(softcap, logits)), mask)

    arms = {}
    implementations = dict(route["actual_backend"])
    if "softcap_batch_composition" in selected:
        arms["softcap_batch_composition"] = _batch_composition(
            logits, targets, mask, baseline, softcap, logprob
        )
    if selected & {"softcap_disabled", "softcap_after_logprob"}:
        raw = capture(logits.float())
        if "softcap_disabled" in selected:
            arms["softcap_disabled"] = _compare(baseline, raw, mask, probe="softcap_disabled")
        if "softcap_after_logprob" in selected:
            misplaced = {**raw, "selected_score": _run_fp32(softcap, raw["selected_score"])}
            arms["softcap_after_logprob"] = _compare(
                baseline, misplaced, mask, probe="softcap_after_logprob"
            )
    if "softcap_bf16_arithmetic" in selected:
        # Both sides see identical BF16 inputs. Only the arithmetic precision changes.
        common = logits.bfloat16()
        if logits.dtype == torch.float32 and not bool(torch.isfinite(common[mask]).all()):
            raise ValueError("active logits overflow the common BF16 input")
        native = NativeFinalLogitSoftcapOp()
        low = (30.0 * torch.tanh(common / 30.0)).float()
        arms["softcap_bf16_arithmetic"] = _compare(
            capture(native(common)), capture(low), mask, probe="softcap_bf16_arithmetic"
        )
        implementations["bf16_arithmetic_softcap"] = type(native).__name__

    for name, arm in arms.items():
        dtype = torch.bfloat16 if name == "softcap_bf16_arithmetic" else logits.dtype
        arm["comparison_input_dtype"] = str(dtype)
        arm["input_quantized_for_comparison"] = dtype != logits.dtype
        if targets is not None:
            arm["score_semantics"] = (
                "unnormalized_score" if name == "softcap_after_logprob" else "selected_logprob"
            )

    device = logits.device
    return {
        "scope": "softcap_only" if targets is None else "softcap_and_selected_logprob",
        "baseline": "fp32_softcap_before_logprob" if targets is not None else "fp32_softcap",
        "reference_implementations": implementations,
        "provenance": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_capability": (
                list(torch.cuda.get_device_capability(device))
                if device.type == "cuda" and torch.version.cuda is not None
                else None
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "hip_version": torch.version.hip,
            "input_dtype": str(logits.dtype),
            "shape": list(logits.shape),
            "active_rows": int(mask.sum().item()),
            "cap": 30.0,
            **route,
        },
        "repeat_control": repeat,
        "observed": check,
        "arms": arms,
    }


@torch.no_grad()
def run_logit_softcap_ablation(
    logits: Tensor | None = None,
    target_ids: Tensor | None = None,
    *,
    active_mask: Tensor | None = None,
    use_registry: bool = False,
    observed: Mapping[str, Tensor] | None = None,
    comparisons: Mapping[str, _Pair] | None = None,
    only: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the applicable softcap probes on fixed [*rows, vocab] logits.

    Provide target_ids for selected-logprob checks. Pass aligned FP32 capped_logits
    and/or logprob in observed to check actual outputs. comparisons accepts pairs
    of externally captured rows under C0, C1 or C2, even without local logits.
    Use only to select overlay names, repeat_control, observed or supplied pair IDs.
    See docs/validation/gemma4-softcap.md for capture fields and scope.
    """
    if not isinstance(use_registry, bool):
        raise ValueError("use_registry must be boolean")
    if logits is None and (
        target_ids is not None or active_mask is not None or observed is not None or use_registry
    ):
        raise ValueError("target_ids, active_mask, observed and use_registry require logits")
    if comparisons is not None and (
        not isinstance(comparisons, Mapping)
        or not comparisons
        or comparisons.keys() - _PAIRS.keys()
    ):
        raise ValueError("comparisons expects nonempty C0, C1 or C2 pairs")
    pairs = comparisons or {}
    available = set(pairs)
    if logits is not None:
        available.update(_LOCAL)
        if target_ids is None:
            available.remove("softcap_after_logprob")
        if observed is not None:
            available.add("observed")
    if not available:
        raise ValueError("provide logits or comparisons")
    selected = available
    if only is not None:
        if (
            not isinstance(only, Sequence)
            or isinstance(only, str)
            or not only
            or not all(isinstance(name, str) for name in only)
            or len(only) != len(set(only))
        ):
            raise ValueError("only expects a nonempty sequence of unique names")
        selected = set(only)
        if selected - available:
            raise ValueError(f"unknown or missing inputs for {sorted(selected - available)}")

    report: dict[str, Any] = {
        "schema_version": "rlkernel.gemma4.softcap_ablation.v2",
        "scope": "captured_pairs_only",
        "arms": {},
        "repeat_control": None,
        "observed": None,
        "comparisons": {row: _compare_pair(row, pairs[row]) for row in _PAIRS if row in selected},
    }
    local = selected - _PAIRS.keys()
    if local and logits is not None:
        report.update(
            _local_replay(
                logits,
                target_ids,
                active_mask,
                use_registry,
                observed if "observed" in selected else None,
                local,
            )
        )
    return report
