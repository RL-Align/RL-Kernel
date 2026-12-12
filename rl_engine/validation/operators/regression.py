# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reusable operator regression judgments (RFC #642 task 67).

Each case reports independent judgments:

* ``forward_accuracy`` compares the candidate against an independent FP64
  reference using the tolerance contract.
* ``forward_invariance`` reruns the candidate on identical inputs and compares
  raw bits, so a numerically plausible but non-repeatable result cannot hide
  behind an accuracy tolerance. This is a run-to-run determinism judgment; the
  contract's batch/chunk layout invariance is covered separately by
  ``rl_engine.validation.operators.forward_invariance``. The contract judgment
  names are used only to resolve tolerances: results here are not evidence of
  the contract's ``batch_chunk_padding_layout`` invariance and must not be
  reported as such until the report distinguishes the two comparison scopes.
* ``gradient_accuracy`` / ``gradient_invariance`` apply the same split to the
  input gradients when the case declares ``grad_input_names``.

Edge-case inputs (empty, skewed, extreme) belong to the case builders; this
module only judges whatever it is given. A non-finite candidate output fails
the accuracy judgment instead of being folded into an error metric.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance

_ACCURACY_JUDGMENT = "forward_accuracy"
_BITWISE_JUDGMENT = "forward_invariance"

_INT_VIEW_DTYPES = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


@dataclass(frozen=True)
class RegressionCase:
    """One operator invocation compared against an independent FP64 reference.

    ``reference_fn`` receives the same named inputs as the candidate and must
    return a float64 tensor. Building the reference in FP64 is the point: a
    same-dtype reference cannot separate a real accuracy regression from the
    execution dtype's own rounding.
    """

    name: str
    op_name: str
    op_class: str
    dtype: torch.dtype
    inputs: Mapping[str, Any]
    candidate_fn: Callable[..., Any]
    reference_fn: Callable[..., Any]
    grad_input_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class JudgmentResult:
    """Result of one judgment; accuracy and bitwise never share a verdict."""

    judgment: str
    mode: str
    passed: bool
    atol: float
    rtol: float
    max_abs_error: float = 0.0
    mean_abs_error: float = 0.0
    max_rel_error: float = 0.0
    mismatched_elements: int = 0
    first_mismatch: tuple[int, ...] | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GradientResults:
    """Per-input gradient judgments; empty when the case declares no gradients."""

    accuracy: tuple[JudgmentResult, ...]
    bitwise: tuple[JudgmentResult, ...]

    @property
    def passed(self) -> bool:
        return all(result.passed for result in (*self.accuracy, *self.bitwise))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "accuracy": [result.to_dict() for result in self.accuracy],
            "bitwise": [result.to_dict() for result in self.bitwise],
        }


@dataclass(frozen=True)
class RegressionResult:
    """Forward and gradient judgments for one case, reported separately."""

    case_name: str
    op_name: str
    dtype: str
    accuracy: JudgmentResult
    bitwise: JudgmentResult
    gradients: GradientResults | None = None

    @property
    def passed(self) -> bool:
        return (
            self.accuracy.passed
            and self.bitwise.passed
            and (self.gradients is None or self.gradients.passed)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_name": self.case_name,
            "op_name": self.op_name,
            "dtype": self.dtype,
            "passed": self.passed,
            "accuracy": self.accuracy.to_dict(),
            "bitwise": self.bitwise.to_dict(),
            "gradients": None if self.gradients is None else self.gradients.to_dict(),
        }


@dataclass(frozen=True)
class RegressionSuiteReport:
    """Suite-level aggregation across cases."""

    suite_name: str
    results: tuple[RegressionResult, ...]

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.results)

    @property
    def accuracy_failures(self) -> tuple[RegressionResult, ...]:
        return tuple(result for result in self.results if not result.accuracy.passed)

    @property
    def bitwise_failures(self) -> tuple[RegressionResult, ...]:
        return tuple(result for result in self.results if not result.bitwise.passed)

    @property
    def gradient_failures(self) -> tuple[RegressionResult, ...]:
        return tuple(
            result
            for result in self.results
            if result.gradients is not None and not result.gradients.passed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "passed": self.passed,
            "results": [result.to_dict() for result in self.results],
        }


def run_regression_suite(
    suite_name: str,
    cases: Sequence[RegressionCase],
    *,
    contract: Mapping[str, Any] | None = None,
) -> RegressionSuiteReport:
    """Judge every case against both the accuracy and bitwise requirements."""

    loaded = dict(contract or load_contract())
    return RegressionSuiteReport(
        suite_name=suite_name,
        results=tuple(run_regression_case(case, contract=loaded) for case in cases),
    )


def run_regression_case(
    case: RegressionCase,
    *,
    contract: Mapping[str, Any] | None = None,
) -> RegressionResult:
    """Run one case and return independent accuracy and bitwise judgments."""

    loaded = dict(contract or load_contract())
    return RegressionResult(
        case_name=case.name,
        op_name=case.op_name,
        dtype=str(case.dtype),
        accuracy=_accuracy_judgment(case, loaded),
        bitwise=_bitwise_judgment(case, loaded),
        gradients=_gradient_judgments(case, loaded),
    )


def _accuracy_judgment(
    case: RegressionCase,
    contract: Mapping[str, Any],
) -> JudgmentResult:
    spec = resolve_tolerance(
        contract,
        judgment=_ACCURACY_JUDGMENT,
        op_class=case.op_class,
        dtype=case.dtype,
    )
    candidate = _as_float_tensor(_call(case.candidate_fn, case.inputs), "candidate")
    reference = _as_float_tensor(_call(case.reference_fn, case.inputs), "reference")
    if reference.dtype != torch.float64:
        raise ValueError(f"case {case.name!r} reference must be float64, got {reference.dtype}")
    if candidate.dtype != case.dtype:
        return JudgmentResult(
            judgment=_ACCURACY_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            detail=(f"candidate dtype {candidate.dtype} does not match case dtype {case.dtype}"),
        )
    if reference.shape != candidate.shape:
        return JudgmentResult(
            judgment=_ACCURACY_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            max_abs_error=float("inf"),
            mean_abs_error=float("inf"),
            max_rel_error=float("inf"),
            detail=(
                f"shape mismatch: candidate={tuple(candidate.shape)} "
                f"reference={tuple(reference.shape)}"
            ),
        )

    reference_device = reference.to(device=candidate.device)
    if not torch.isfinite(reference_device).all():
        raise ValueError(f"case {case.name!r} FP64 reference contains non-finite values")

    candidate_fp64 = candidate.double()
    abs_error = (candidate_fp64 - reference_device).abs()
    if not torch.isfinite(candidate_fp64).all():
        return JudgmentResult(
            judgment=_ACCURACY_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            max_abs_error=float("inf"),
            mean_abs_error=float("inf"),
            max_rel_error=float("inf"),
            detail="candidate produced a non-finite value",
        )
    if abs_error.numel() == 0:
        max_abs_error = mean_abs_error = max_rel_error = 0.0
    else:
        max_abs_error = float(abs_error.max().item())
        mean_abs_error = float(abs_error.mean().item())
        max_rel_error = float((abs_error / reference_device.abs().clamp_min(1e-12)).max().item())

    passed = bool(torch.allclose(candidate_fp64, reference_device, atol=spec.atol, rtol=spec.rtol))
    return JudgmentResult(
        judgment=_ACCURACY_JUDGMENT,
        mode=spec.mode,
        passed=passed,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        max_rel_error=max_rel_error,
        detail="" if passed else "candidate exceeds the FP64 reference tolerance",
    )


def _bitwise_judgment(
    case: RegressionCase,
    contract: Mapping[str, Any],
) -> JudgmentResult:
    spec = resolve_tolerance(
        contract,
        judgment=_BITWISE_JUDGMENT,
        op_class=case.op_class,
        dtype=case.dtype,
    )
    first = _as_float_tensor(_call(case.candidate_fn, _clone_inputs(case.inputs)), "candidate")
    second = _as_float_tensor(_call(case.candidate_fn, _clone_inputs(case.inputs)), "candidate")
    if first.shape != second.shape or first.dtype != second.dtype:
        return JudgmentResult(
            judgment=_BITWISE_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            mismatched_elements=second.numel(),
            detail=(
                f"output changed between runs: first={tuple(first.shape)}/{first.dtype} "
                f"second={tuple(second.shape)}/{second.dtype}"
            ),
        )
    if first.dtype != case.dtype:
        return JudgmentResult(
            judgment=_BITWISE_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            mismatched_elements=first.numel(),
            detail=f"candidate dtype {first.dtype} does not match case dtype {case.dtype}",
        )

    first_bits = _raw_bits(first)
    second_bits = _raw_bits(second).to(device=first_bits.device)
    mismatches = first_bits != second_bits
    mismatched_elements = int(mismatches.sum().item())
    if mismatched_elements == 0:
        max_abs_error = 0.0
        first_mismatch = None
    else:
        max_abs_error = float((first.double() - second.double()).abs().max().item())
        flat_index = int(mismatches.reshape(-1).nonzero()[0].item())
        first_mismatch = tuple(
            int(value) for value in torch.unravel_index(torch.tensor(flat_index), first.shape)
        )

    passed = mismatched_elements == 0
    return JudgmentResult(
        judgment=_BITWISE_JUDGMENT,
        mode=spec.mode,
        passed=passed,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mismatched_elements=mismatched_elements,
        first_mismatch=first_mismatch,
        detail="" if passed else "two identical runs differ at the raw-bit level",
    )


def _gradient_judgments(
    case: RegressionCase,
    contract: Mapping[str, Any],
) -> GradientResults | None:
    if not case.grad_input_names:
        return None
    accuracy_spec = resolve_tolerance(
        contract,
        judgment="gradient_accuracy",
        op_class=case.op_class,
        dtype=case.dtype,
    )
    bitwise_spec = resolve_tolerance(
        contract,
        judgment="gradient_invariance",
        op_class=case.op_class,
        dtype=case.dtype,
    )

    candidate_grads = _gradient_run(case, reference=False)
    reference_grads = _gradient_run(case, reference=True)
    repeated_grads = _gradient_run(case, reference=False)

    accuracy = tuple(
        _compare_gradient(
            name,
            candidate,
            reference,
            accuracy_spec,
            expected_dtype=case.dtype,
        )
        for name, candidate, reference in zip(
            case.grad_input_names, candidate_grads, reference_grads, strict=True
        )
    )
    bitwise = tuple(
        _compare_gradient_bits(name, first, second, bitwise_spec)
        for name, first, second in zip(
            case.grad_input_names, candidate_grads, repeated_grads, strict=True
        )
    )
    return GradientResults(accuracy=accuracy, bitwise=bitwise)


def _gradient_run(case: RegressionCase, *, reference: bool) -> list[torch.Tensor]:
    dtype = torch.float64 if reference else case.dtype
    inputs = _prepare_grad_inputs(case.inputs, case.grad_input_names, dtype)
    fn = case.reference_fn if reference else case.candidate_fn
    role = "reference" if reference else "candidate"
    output = _as_float_tensor(_call(fn, inputs), role)
    if reference and output.dtype != torch.float64:
        raise ValueError(
            f"case {case.name!r} gradient reference must be float64, got {output.dtype}"
        )
    upstream = _upstream_like(output, seed=123, quantization_dtype=case.dtype)
    grads = torch.autograd.grad(
        [output],
        [inputs[name] for name in case.grad_input_names],
        grad_outputs=[upstream],
        allow_unused=False,
    )
    return list(grads)


def _prepare_grad_inputs(
    inputs: Mapping[str, Any],
    grad_input_names: tuple[str, ...],
    dtype: torch.dtype,
) -> dict[str, Any]:
    grad_names = set(grad_input_names)
    prepared: dict[str, Any] = {}
    for name, value in inputs.items():
        if not isinstance(value, torch.Tensor):
            prepared[name] = value
        elif name in grad_names:
            prepared[name] = value.detach().to(dtype=dtype).clone().requires_grad_(True)
        else:
            prepared[name] = value.detach().clone()
    missing = grad_names.difference(prepared)
    if missing:
        raise ValueError(f"missing gradient inputs: {', '.join(sorted(missing))}")
    return prepared


def _upstream_like(
    output: torch.Tensor,
    *,
    seed: int,
    quantization_dtype: torch.dtype,
) -> torch.Tensor:
    """Return one deterministic upstream gradient shared by both gradient runs.

    The sample is generated in FP32 and quantized to the candidate's execution
    dtype before being cast to ``output.dtype``. The FP64 reference therefore
    receives exactly the values the candidate's backward sees, so a gradient
    mismatch cannot be caused by comparing two different upstream vectors.
    """

    generator = torch.Generator(device=output.device).manual_seed(seed)
    base = torch.randn(
        output.shape,
        generator=generator,
        device=output.device,
        dtype=torch.float32,
    )
    return base.to(dtype=quantization_dtype).to(dtype=output.dtype)


def _compare_gradient(
    name: str,
    candidate: torch.Tensor,
    reference: torch.Tensor,
    spec: Any,
    *,
    expected_dtype: torch.dtype,
) -> JudgmentResult:
    if candidate.dtype != expected_dtype:
        return JudgmentResult(
            judgment="gradient_accuracy",
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            detail=(
                f"gradient:{name} dtype {candidate.dtype} does not match "
                f"case dtype {expected_dtype}"
            ),
        )
    if candidate.shape != reference.shape:
        return JudgmentResult(
            judgment="gradient_accuracy",
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            max_abs_error=float("inf"),
            detail=(
                f"gradient:{name} shape mismatch: candidate={tuple(candidate.shape)} "
                f"reference={tuple(reference.shape)}"
            ),
        )
    reference_double = reference.double()
    if not torch.isfinite(reference_double).all():
        raise ValueError(f"gradient:{name} FP64 reference contains non-finite values")
    candidate_double = candidate.double()
    if not torch.isfinite(candidate_double).all():
        return JudgmentResult(
            judgment="gradient_accuracy",
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            max_abs_error=float("inf"),
            detail=f"gradient:{name} produced a non-finite value",
        )
    abs_error = (candidate_double - reference_double).abs()
    if abs_error.numel() == 0:
        max_abs_error = mean_abs_error = max_rel_error = 0.0
    else:
        max_abs_error = float(abs_error.max().item())
        mean_abs_error = float(abs_error.mean().item())
        max_rel_error = float((abs_error / reference_double.abs().clamp_min(1e-12)).max().item())
    passed = bool(
        torch.allclose(candidate_double, reference_double, atol=spec.atol, rtol=spec.rtol)
    )
    return JudgmentResult(
        judgment="gradient_accuracy",
        mode=spec.mode,
        passed=passed,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        max_rel_error=max_rel_error,
        detail=f"gradient:{name}" if passed else f"gradient:{name} exceeds tolerance",
    )


def _compare_gradient_bits(
    name: str,
    first: torch.Tensor,
    second: torch.Tensor,
    spec: Any,
) -> JudgmentResult:
    if first.shape != second.shape or first.dtype != second.dtype:
        return JudgmentResult(
            judgment="gradient_invariance",
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            mismatched_elements=second.numel(),
            detail=(
                f"gradient:{name} changed between runs: "
                f"first={tuple(first.shape)}/{first.dtype} "
                f"second={tuple(second.shape)}/{second.dtype}"
            ),
        )
    first_bits = _raw_bits(first)
    second_bits = _raw_bits(second)
    mismatches = first_bits != second_bits
    mismatched_elements = int(mismatches.sum().item())
    first_mismatch = None
    max_abs_error = 0.0
    if mismatched_elements:
        max_abs_error = float((first.double() - second.double()).abs().max().item())
        flat = int(mismatches.reshape(-1).nonzero()[0].item())
        first_mismatch = tuple(
            int(value) for value in torch.unravel_index(torch.tensor(flat), first.shape)
        )
    return JudgmentResult(
        judgment="gradient_invariance",
        mode=spec.mode,
        passed=mismatched_elements == 0,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mismatched_elements=mismatched_elements,
        first_mismatch=first_mismatch,
        detail=(
            f"gradient:{name}"
            if mismatched_elements == 0
            else f"gradient:{name} differs at the raw-bit level between runs"
        ),
    )


def _call(operator: Callable[..., Any] | Any, inputs: Mapping[str, Any]) -> Any:
    forward = getattr(operator, "forward", None)
    if not callable(forward):
        forward = operator
    return forward(**inputs)


def _as_float_tensor(value: Any, role: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{role} must be a Tensor, got {type(value)!r}")
    if not value.is_floating_point():
        raise TypeError(f"{role} must be floating point, got {value.dtype}")
    return value


def _clone_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value.detach().clone() if isinstance(value, torch.Tensor) else value
        for name, value in inputs.items()
    }


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat integer view that distinguishes every bit pattern.

    ``torch.equal`` treats ``+0.0`` and ``-0.0`` as equal and can ignore NaN
    payloads; comparing the integer view of the storage does not.
    """

    int_dtype = _INT_VIEW_DTYPES.get(tensor.dtype)
    if int_dtype is None:
        raise TypeError(f"raw-bit comparison does not support dtype {tensor.dtype}")
    return tensor.detach().contiguous().reshape(-1).view(int_dtype).cpu()


__all__ = [
    "GradientResults",
    "JudgmentResult",
    "RegressionCase",
    "RegressionResult",
    "RegressionSuiteReport",
    "run_regression_case",
    "run_regression_suite",
]
