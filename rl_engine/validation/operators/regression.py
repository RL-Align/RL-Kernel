# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reusable operator regression judgments (RFC #642 task 67).

Each case reports independent judgments:

* ``forward_accuracy`` compares the candidate against an independent FP64
  reference using the tolerance contract.
* ``forward_invariance`` reruns the candidate on identical inputs and compares
  raw bits, so a numerically plausible but non-repeatable result cannot hide
  behind an accuracy tolerance. Its ``comparison_scope`` is
  ``run_to_run_determinism``; it is not the contract's
  ``batch_chunk_padding_layout`` invariance, which ``rl_engine.validation.
  operators.forward_invariance`` covers separately.
* when a case declares ``layout_inputs_fn``, a separate ``forward_invariance``
  judgment with ``comparison_scope`` ``batch_chunk_padding_layout`` compares
  the candidate on a row subset against the matching full-batch prefix at the
  raw-bit level.
* ``gradient_accuracy`` / ``gradient_invariance`` apply the same split to the
  input gradients when the case declares ``grad_input_names``.

The contract judgment names resolve tolerances; ``comparison_scope`` in each
result states which property was actually exercised.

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
_LAYOUT_JUDGMENT = "forward_invariance"
_ACCURACY_SCOPE = "independent_fp64_reference"
_DETERMINISM_SCOPE = "run_to_run_determinism"
_LAYOUT_SCOPE = "batch_chunk_padding_layout"


class _CandidateGradientUnavailable(RuntimeError):
    """The candidate forward ran, but its declared backward path is absent."""


class _CandidateGradientShapeMismatch(_CandidateGradientUnavailable):
    """The candidate forward changed shape while gradients were requested."""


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
    layout_inputs_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None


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
    comparison_scope: str = ""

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
    layout: JudgmentResult | None = None

    @property
    def passed(self) -> bool:
        return (
            self.accuracy.passed
            and self.bitwise.passed
            and (self.gradients is None or self.gradients.passed)
            and (self.layout is None or self.layout.passed)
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
            "layout": None if self.layout is None else self.layout.to_dict(),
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

    @property
    def layout_failures(self) -> tuple[RegressionResult, ...]:
        return tuple(
            result
            for result in self.results
            if result.layout is not None and not result.layout.passed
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

    if not cases:
        raise ValueError(f"regression suite {suite_name!r} requires at least one case")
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
    candidate_first = _snapshot_candidate(case, _clone_inputs(case.inputs))
    reference = _as_float_tensor(_call(case.reference_fn, _clone_inputs(case.inputs)), "reference")
    accuracy = _accuracy_judgment(
        case,
        loaded,
        candidate=candidate_first,
        reference=reference,
    )
    candidate_rerun = _snapshot_candidate(case, _clone_inputs(case.inputs))
    bitwise = _bitwise_judgment(
        case,
        loaded,
        first=candidate_first,
        second=candidate_rerun,
    )
    layout = _layout_judgment(case, loaded, candidate_first)
    return RegressionResult(
        case_name=case.name,
        op_name=case.op_name,
        dtype=str(case.dtype),
        accuracy=accuracy,
        bitwise=bitwise,
        gradients=_gradient_judgments(case, loaded),
        layout=layout,
    )


def _snapshot_candidate(
    case: RegressionCase,
    inputs: Mapping[str, Any],
) -> torch.Tensor:
    candidate = _as_float_tensor(_call(case.candidate_fn, inputs), "candidate")
    return candidate.detach().clone()


def _accuracy_judgment(
    case: RegressionCase,
    contract: Mapping[str, Any],
    *,
    candidate: torch.Tensor,
    reference: torch.Tensor,
) -> JudgmentResult:
    spec = resolve_tolerance(
        contract,
        judgment=_ACCURACY_JUDGMENT,
        op_class=case.op_class,
        dtype=case.dtype,
    )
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
            comparison_scope=_ACCURACY_SCOPE,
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
            comparison_scope=_ACCURACY_SCOPE,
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
            comparison_scope=_ACCURACY_SCOPE,
        )
    empty_output = abs_error.numel() == 0
    if empty_output:
        max_abs_error = mean_abs_error = max_rel_error = 0.0
    else:
        max_abs_error = float(abs_error.max().item())
        mean_abs_error = float(abs_error.mean().item())
        max_rel_error = float((abs_error / reference_device.abs().clamp_min(1e-12)).max().item())

    passed = bool(torch.allclose(candidate_fp64, reference_device, atol=spec.atol, rtol=spec.rtol))
    if passed:
        detail = "empty output: no elements compared" if empty_output else ""
    else:
        detail = "candidate exceeds the FP64 reference tolerance"
    return JudgmentResult(
        judgment=_ACCURACY_JUDGMENT,
        mode=spec.mode,
        passed=passed,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        max_rel_error=max_rel_error,
        detail=detail,
        comparison_scope=_ACCURACY_SCOPE,
    )


def _bitwise_judgment(
    case: RegressionCase,
    contract: Mapping[str, Any],
    *,
    first: torch.Tensor,
    second: torch.Tensor,
) -> JudgmentResult:
    spec = resolve_tolerance(
        contract,
        judgment=_BITWISE_JUDGMENT,
        op_class=case.op_class,
        dtype=case.dtype,
    )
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
            comparison_scope=_DETERMINISM_SCOPE,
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
            comparison_scope=_DETERMINISM_SCOPE,
        )

    first_bits = _raw_bits(first)
    second_bits = _raw_bits(second).to(device=first_bits.device)
    mismatches = first_bits != second_bits
    mismatched_elements = int(mismatches.sum().item())
    if mismatched_elements == 0:
        max_abs_error = 0.0
        first_mismatch = None
        detail = "empty output: no elements compared" if first.numel() == 0 else ""
    else:
        max_abs_error = float(
            (first.double() - second.double().to(device=first.device)).abs().max().item()
        )
        flat_index = int(mismatches.reshape(-1).nonzero()[0].item())
        first_mismatch = tuple(
            int(value) for value in torch.unravel_index(torch.tensor(flat_index), first.shape)
        )
        detail = "two identical runs differ at the raw-bit level"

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
        detail=detail,
        comparison_scope=_DETERMINISM_SCOPE,
    )


def _layout_judgment(
    case: RegressionCase,
    contract: Mapping[str, Any],
    full_output: torch.Tensor,
) -> JudgmentResult | None:
    if case.layout_inputs_fn is None:
        return None
    spec = resolve_tolerance(
        contract,
        judgment=_LAYOUT_JUDGMENT,
        op_class=case.op_class,
        dtype=case.dtype,
    )
    variant_inputs = case.layout_inputs_fn(_clone_inputs(case.inputs))
    candidate_variant_inputs = _clone_inputs(variant_inputs)
    reference_variant_inputs = _clone_inputs(variant_inputs)
    variant = _snapshot_candidate(case, candidate_variant_inputs)
    expected_variant = _as_float_tensor(
        _call(case.reference_fn, reference_variant_inputs), "reference"
    )
    if expected_variant.dtype != torch.float64:
        raise ValueError(
            f"case {case.name!r} layout reference must be float64, got {expected_variant.dtype}"
        )
    if full_output.dtype != case.dtype or variant.dtype != case.dtype:
        return JudgmentResult(
            judgment=_LAYOUT_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            mismatched_elements=variant.numel(),
            detail=(
                f"layout variant dtype mismatch: full={full_output.dtype} "
                f"variant={variant.dtype} case={case.dtype}"
            ),
            comparison_scope=_LAYOUT_SCOPE,
        )
    if variant.shape != expected_variant.shape:
        return JudgmentResult(
            judgment=_LAYOUT_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            mismatched_elements=variant.numel(),
            detail=(
                f"layout variant shape {tuple(variant.shape)} does not match reference shape "
                f"{tuple(expected_variant.shape)}"
            ),
            comparison_scope=_LAYOUT_SCOPE,
        )
    if (
        full_output.dim() == 0
        or variant.dim() == 0
        or variant.shape[1:] != full_output.shape[1:]
        or variant.shape[0] > full_output.shape[0]
        or (variant.shape[0] == 0 and full_output.shape[0] > 0)
    ):
        return JudgmentResult(
            judgment=_LAYOUT_JUDGMENT,
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            mismatched_elements=variant.numel(),
            detail=(
                f"layout variant shape {tuple(variant.shape)} is not a prefix "
                f"of full output {tuple(full_output.shape)}"
            ),
            comparison_scope=_LAYOUT_SCOPE,
        )

    prefix = full_output[: variant.shape[0]]
    first_bits = _raw_bits(prefix)
    second_bits = _raw_bits(variant).to(device=first_bits.device)
    mismatches = first_bits != second_bits
    mismatched_elements = int(mismatches.sum().item())
    if mismatched_elements == 0:
        max_abs_error = 0.0
        first_mismatch = None
        detail = "empty output: no elements compared" if prefix.numel() == 0 else ""
    else:
        max_abs_error = float(
            (prefix.double() - variant.double().to(device=prefix.device)).abs().max().item()
        )
        flat_index = int(mismatches.reshape(-1).nonzero()[0].item())
        first_mismatch = tuple(
            int(value) for value in torch.unravel_index(torch.tensor(flat_index), prefix.shape)
        )
        detail = "row subset differs from the full-batch prefix at the raw-bit level"
    return JudgmentResult(
        judgment=_LAYOUT_JUDGMENT,
        mode=spec.mode,
        passed=mismatched_elements == 0,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mismatched_elements=mismatched_elements,
        first_mismatch=first_mismatch,
        detail=detail,
        comparison_scope=_LAYOUT_SCOPE,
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

    reference_grads, reference_shape = _gradient_run(case, reference=True)
    try:
        candidate_grads, _ = _gradient_run(case, reference=False, upstream_shape=reference_shape)
    except _CandidateGradientUnavailable as exc:
        detail = f"candidate backward unavailable: {exc}"
        return GradientResults(
            accuracy=tuple(
                _unavailable_gradient(
                    name,
                    "gradient_accuracy",
                    accuracy_spec,
                    _ACCURACY_SCOPE,
                    detail,
                )
                for name in case.grad_input_names
            ),
            bitwise=tuple(
                _unavailable_gradient(
                    name,
                    "gradient_invariance",
                    bitwise_spec,
                    _DETERMINISM_SCOPE,
                    detail,
                )
                for name in case.grad_input_names
            ),
        )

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
    try:
        repeated_grads, _ = _gradient_run(case, reference=False, upstream_shape=reference_shape)
    except _CandidateGradientUnavailable as exc:
        detail = f"candidate backward unavailable: {exc}"
        bitwise = tuple(
            _unavailable_gradient(
                name,
                "gradient_invariance",
                bitwise_spec,
                _DETERMINISM_SCOPE,
                detail,
            )
            for name in case.grad_input_names
        )
        return GradientResults(accuracy=accuracy, bitwise=bitwise)
    bitwise = tuple(
        _compare_gradient_bits(name, first, second, bitwise_spec)
        for name, first, second in zip(
            case.grad_input_names, candidate_grads, repeated_grads, strict=True
        )
    )
    return GradientResults(accuracy=accuracy, bitwise=bitwise)


def _unavailable_gradient(
    name: str,
    judgment: str,
    spec: Any,
    scope: str,
    detail: str,
) -> JudgmentResult:
    return JudgmentResult(
        judgment=judgment,
        mode=spec.mode,
        passed=False,
        atol=spec.atol,
        rtol=spec.rtol,
        detail=f"gradient:{name} {detail}",
        comparison_scope=scope,
    )


def _gradient_run(
    case: RegressionCase,
    *,
    reference: bool,
    upstream_shape: tuple[int, ...] | None = None,
) -> tuple[list[torch.Tensor | None], tuple[int, ...]]:
    dtype = torch.float64 if reference else case.dtype
    inputs = _prepare_grad_inputs(case.inputs, case.grad_input_names, dtype)
    fn = case.reference_fn if reference else case.candidate_fn
    role = "reference" if reference else "candidate"
    output = _as_float_tensor(_call(fn, inputs), role)
    if reference and output.dtype != torch.float64:
        raise ValueError(
            f"case {case.name!r} gradient reference must be float64, got {output.dtype}"
        )
    if not reference and not output.requires_grad:
        raise _CandidateGradientUnavailable("candidate output does not require grad")
    output_shape = tuple(output.shape)
    if not reference and upstream_shape is not None and output_shape != upstream_shape:
        raise _CandidateGradientShapeMismatch(
            f"candidate output shape {output_shape} does not match reference shape {upstream_shape}"
        )
    upstream = _upstream_like(
        output,
        seed=123,
        quantization_dtype=case.dtype,
        shape=upstream_shape if upstream_shape is not None else output_shape,
    )
    try:
        grads = torch.autograd.grad(
            [output],
            [inputs[name] for name in case.grad_input_names],
            grad_outputs=[upstream],
            allow_unused=not reference,
        )
    except RuntimeError as exc:
        if reference:
            raise
        raise _CandidateGradientUnavailable(str(exc)) from exc
    return [None if grad is None else grad.detach().clone() for grad in grads], output_shape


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
    shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Return one deterministic upstream gradient shared by all gradient runs.

    The sample is generated in FP32 on CPU for ``shape`` (defaulting to the
    output shape), then quantized to the candidate's execution dtype before
    being cast to ``output.dtype`` and moved to the output device. CPU
    generation keeps CPU and CUDA runs on the same values, and the FP64
    reference receives exactly what the candidate's backward sees, so a
    gradient mismatch cannot come from different upstream vectors.
    """

    target_shape = tuple(output.shape) if shape is None else shape
    generator = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(
        target_shape,
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    )
    return base.to(dtype=quantization_dtype).to(device=output.device, dtype=output.dtype)


def _compare_gradient(
    name: str,
    candidate: torch.Tensor | None,
    reference: torch.Tensor | None,
    spec: Any,
    *,
    expected_dtype: torch.dtype,
) -> JudgmentResult:
    if candidate is None or reference is None:
        missing = "candidate" if candidate is None else "reference"
        return JudgmentResult(
            judgment="gradient_accuracy",
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            detail=f"gradient:{name} {missing} backward unavailable for this input",
            comparison_scope=_ACCURACY_SCOPE,
        )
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
            comparison_scope=_ACCURACY_SCOPE,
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
            comparison_scope=_ACCURACY_SCOPE,
        )
    reference_double = reference.to(device=candidate.device).double()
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
            comparison_scope=_ACCURACY_SCOPE,
        )
    abs_error = (candidate_double - reference_double).abs()
    empty_output = abs_error.numel() == 0
    if empty_output:
        max_abs_error = mean_abs_error = max_rel_error = 0.0
    else:
        max_abs_error = float(abs_error.max().item())
        mean_abs_error = float(abs_error.mean().item())
        max_rel_error = float((abs_error / reference_double.abs().clamp_min(1e-12)).max().item())
    passed = bool(
        torch.allclose(candidate_double, reference_double, atol=spec.atol, rtol=spec.rtol)
    )
    if passed:
        detail = (
            f"gradient:{name}: empty output, no elements compared"
            if empty_output
            else f"gradient:{name}"
        )
    else:
        detail = f"gradient:{name} exceeds tolerance"
    return JudgmentResult(
        judgment="gradient_accuracy",
        mode=spec.mode,
        passed=passed,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        max_rel_error=max_rel_error,
        detail=detail,
        comparison_scope=_ACCURACY_SCOPE,
    )


def _compare_gradient_bits(
    name: str,
    first: torch.Tensor | None,
    second: torch.Tensor | None,
    spec: Any,
) -> JudgmentResult:
    if first is None or second is None:
        return JudgmentResult(
            judgment="gradient_invariance",
            mode=spec.mode,
            passed=False,
            atol=spec.atol,
            rtol=spec.rtol,
            detail=f"gradient:{name} candidate backward unavailable for this input",
            comparison_scope=_DETERMINISM_SCOPE,
        )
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
            comparison_scope=_DETERMINISM_SCOPE,
        )
    first_bits = _raw_bits(first)
    second_bits = _raw_bits(second)
    mismatches = first_bits != second_bits
    mismatched_elements = int(mismatches.sum().item())
    first_mismatch = None
    max_abs_error = 0.0
    if mismatched_elements:
        max_abs_error = float(
            (first.double() - second.double().to(device=first.device)).abs().max().item()
        )
        flat = int(mismatches.reshape(-1).nonzero()[0].item())
        first_mismatch = tuple(
            int(value) for value in torch.unravel_index(torch.tensor(flat), first.shape)
        )
    if mismatched_elements != 0:
        detail = f"gradient:{name} differs at the raw-bit level between runs"
    elif first.numel() == 0:
        detail = f"gradient:{name}: empty output, no elements compared"
    else:
        detail = f"gradient:{name}"
    return JudgmentResult(
        judgment="gradient_invariance",
        mode=spec.mode,
        passed=mismatched_elements == 0,
        atol=spec.atol,
        rtol=spec.rtol,
        max_abs_error=max_abs_error,
        mismatched_elements=mismatched_elements,
        first_mismatch=first_mismatch,
        detail=detail,
        comparison_scope=_DETERMINISM_SCOPE,
    )


def _call(operator: Callable[..., Any] | Any, inputs: Mapping[str, Any]) -> Any:
    if callable(operator):
        return operator(**inputs)
    forward = getattr(operator, "forward", None)
    if callable(forward):
        return forward(**inputs)
    raise TypeError(f"operator {operator!r} is not callable")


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
