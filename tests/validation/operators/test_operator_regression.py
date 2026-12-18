# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-safe tests for the task 67 regression judgments.

The GPU operator cases live next to the CUDA tests; these tests pin the
judgment semantics themselves, including one negative control per judgment.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from rl_engine.contracts.numerical import load_contract
from rl_engine.validation.operators.regression import (
    RegressionCase,
    run_regression_case,
    run_regression_suite,
)


def _case(
    candidate_fn,
    reference_fn,
    *,
    x=None,
    dtype=torch.float32,
    name: str = "case",
    grad_input_names: tuple[str, ...] = (),
    layout_inputs_fn=None,
) -> RegressionCase:
    tensor = torch.linspace(-1.0, 1.0, 8, dtype=dtype) if x is None else x
    return RegressionCase(
        name=name,
        op_name="test_op",
        op_class="elementwise",
        dtype=dtype,
        inputs={"x": tensor},
        candidate_fn=candidate_fn,
        reference_fn=reference_fn,
        grad_input_names=grad_input_names,
        layout_inputs_fn=layout_inputs_fn,
    )


class _DriftingCandidate:
    """Repeatable on the first call, then drifts by one ULP-scale step."""

    def __init__(self, delta: float) -> None:
        self._delta = delta
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x + (self._delta * (self.calls - 1) if self.calls > 1 else 0.0)


class _SignedZeroCandidate:
    """Returns +0.0 on the first call and -0.0 on the second."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return torch.zeros_like(x) * (-1.0 if self.calls > 1 else 1.0)


def test_repeatable_candidate_passes_both_judgments():
    result = run_regression_case(_case(lambda x: x * 2.0, lambda x: x.double() * 2.0))

    assert result.passed
    assert result.accuracy.judgment == "forward_accuracy"
    assert result.bitwise.judgment == "forward_invariance"
    assert result.accuracy.max_abs_error == 0.0
    assert result.bitwise.mismatched_elements == 0


def test_negative_control_accuracy_rejects_a_perturbed_output():
    """A wrong output must fail accuracy even when it is perfectly repeatable."""

    result = run_regression_case(_case(lambda x: x + 0.5, lambda x: x.double()))

    assert not result.accuracy.passed
    assert result.accuracy.max_abs_error == pytest.approx(0.5, abs=1e-6)
    assert result.bitwise.passed


def test_negative_control_bitwise_rejects_a_drifting_output():
    """A drift inside the accuracy tolerance must still fail the bitwise check."""

    candidate = _DriftingCandidate(delta=1e-6)
    result = run_regression_case(_case(candidate, lambda x: x.double()))

    assert result.accuracy.passed
    assert not result.bitwise.passed
    assert result.bitwise.mismatched_elements > 0
    assert result.bitwise.first_mismatch is not None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bitwise_check_distinguishes_signed_zero(dtype):
    """torch.equal treats +0.0 and -0.0 as equal; the raw-bit judgment must not.

    Parameterized over the execution dtypes so the integer-view mapping is
    exercised for FP16/BF16 as well as FP32 on CPU-only hosts.
    """

    result = run_regression_case(
        _case(
            _SignedZeroCandidate(),
            lambda x: torch.zeros_like(x).double(),
            dtype=dtype,
        )
    )

    assert result.accuracy.passed
    assert not result.bitwise.passed
    assert result.bitwise.mismatched_elements == 8


def test_non_finite_candidate_fails_accuracy():
    def overflow(x):
        return torch.full_like(x, float("inf"))

    result = run_regression_case(_case(overflow, lambda x: x.double() * 2.0))

    assert not result.accuracy.passed
    assert "non-finite" in result.accuracy.detail
    # Both runs produce the same non-finite bit pattern, so bitwise stays clean.
    assert result.bitwise.passed


def test_empty_input_is_a_zero_error_pass():
    empty = torch.empty(0, dtype=torch.float32)
    result = run_regression_case(_case(lambda x: x, lambda x: x.double(), x=empty))

    assert result.passed
    assert result.accuracy.max_abs_error == 0.0
    assert result.accuracy.mean_abs_error == 0.0
    assert "no elements compared" in result.accuracy.detail
    assert "no elements compared" in result.bitwise.detail


def test_empty_suite_is_rejected():
    with pytest.raises(ValueError, match="requires at least one case"):
        run_regression_suite("empty", [])


def test_accuracy_judges_independent_input_copies():
    x = torch.linspace(-1.0, 1.0, 8)
    x_original = x.clone()

    def mutating_candidate(x):
        return x.add_(1.0)

    result = run_regression_case(_case(mutating_candidate, lambda x: x.double(), x=x))

    assert not result.accuracy.passed
    assert result.accuracy.max_abs_error == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(x, x_original)


class _ReusingBufferCandidate:
    """Writes different values into one output buffer on every call."""

    def __init__(self) -> None:
        self._buffer = None
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        if self._buffer is None:
            self._buffer = torch.empty_like(x)
        self._buffer.fill_(float(self.calls))
        return self._buffer


def test_bitwise_snapshots_the_first_output_before_the_rerun():
    candidate = _ReusingBufferCandidate()
    result = run_regression_case(_case(candidate, lambda x: torch.ones_like(x).double()))

    assert result.accuracy.passed
    assert not result.bitwise.passed
    assert result.bitwise.mismatched_elements == 8


def test_layout_variant_is_judged_separately_from_run_to_run_bits():
    def candidate(x):
        return x + x.shape[0]

    def reference(x):
        return x.double() + x.shape[0]

    case = _case(
        candidate,
        reference,
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:1]},
    )
    result = run_regression_case(case)

    assert result.accuracy.passed
    assert result.bitwise.passed
    assert result.layout is not None
    assert result.layout.judgment == "forward_invariance"
    assert result.layout.comparison_scope == "batch_chunk_padding_layout"
    assert not result.layout.passed
    assert result.layout.mismatched_elements == 1
    assert not result.passed


def test_layout_judgment_rejects_variant_output_shape_mismatch():
    x = torch.ones(2, 2)
    case = _case(
        lambda x: torch.ones(2, 2),
        lambda x: x.double(),
        x=x,
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:1]},
    )
    result = run_regression_case(case)

    assert result.accuracy.passed
    assert result.bitwise.passed
    assert result.layout is not None
    assert not result.layout.passed
    assert "does not match reference shape" in result.layout.detail


def test_layout_judgment_rejects_empty_variant_from_nonempty_input():
    case = _case(
        lambda x: x * 2.0,
        lambda x: x.double() * 2.0,
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:0]},
    )
    result = run_regression_case(case)

    assert result.layout is not None
    assert not result.layout.passed
    assert "is not a prefix" in result.layout.detail


def test_layout_reference_inputs_are_not_affected_by_candidate_mutation():
    class _MutatingLayoutCandidate:
        def __call__(self, x):
            if x.shape[0] == 1:
                return x.resize_(2, 2).fill_(1.0)
            return x * 0.0 + 1.0

    x = torch.ones(2, 2)
    case = _case(
        _MutatingLayoutCandidate(),
        lambda x: x.double(),
        x=x,
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:1]},
    )
    result = run_regression_case(case)

    assert result.layout is not None
    assert not result.layout.passed
    assert "does not match reference shape" in result.layout.detail


def test_repeatable_layout_invariant_candidate_passes_layout_judgment():
    case = _case(
        lambda x: x * 2.0,
        lambda x: x.double() * 2.0,
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:1]},
    )
    result = run_regression_case(case)

    assert result.layout is not None
    assert result.layout.passed
    assert result.accuracy.comparison_scope == "independent_fp64_reference"
    assert result.bitwise.comparison_scope == "run_to_run_determinism"


def test_disconnected_candidate_backward_is_reported_without_aborting_suite():
    def disconnected(x):
        return x.detach()

    disconnected_case = _case(
        disconnected,
        lambda x: x.double(),
        name="disconnected",
        grad_input_names=("x",),
    )
    passing_case = _case(lambda x: x * 2.0, lambda x: x.double() * 2.0, name="passing")

    report = run_regression_suite("gradients", [disconnected_case, passing_case])

    assert len(report.results) == 2
    failed, passed = report.results
    assert failed.accuracy.passed
    assert failed.bitwise.passed
    assert failed.gradients is not None
    assert not failed.gradients.passed
    assert not failed.gradients.accuracy[0].passed
    assert not failed.gradients.bitwise[0].passed
    assert "unavailable" in failed.gradients.accuracy[0].detail
    assert passed.passed


def test_gradient_shape_change_on_requires_grad_is_reported():
    def shape_changing_candidate(x):
        return torch.cat([x, x]) if x.requires_grad else x

    result = run_regression_case(
        _case(
            shape_changing_candidate,
            lambda x: x.double(),
            grad_input_names=("x",),
        )
    )

    assert result.accuracy.passed
    assert result.bitwise.passed
    assert result.gradients is not None
    assert not result.gradients.accuracy[0].passed
    assert "does not match reference shape" in result.gradients.accuracy[0].detail


def test_rerun_only_backward_failure_preserves_accuracy_judgment():
    class _DropsRerunBackward:
        def __init__(self) -> None:
            self.gradient_calls = 0

        def __call__(self, x):
            if x.requires_grad:
                self.gradient_calls += 1
                if self.gradient_calls == 2:
                    return x.detach()
            return x * x

    result = run_regression_case(
        _case(
            _DropsRerunBackward(),
            lambda x: x.double() * x.double(),
            grad_input_names=("x",),
        )
    )

    assert result.gradients is not None
    assert result.gradients.accuracy[0].passed
    assert not result.gradients.bitwise[0].passed
    assert "unavailable" in result.gradients.bitwise[0].detail


def test_unused_candidate_gradient_fails_only_that_input():
    x = torch.linspace(-1.0, 1.0, 8)
    y = torch.linspace(1.0, 2.0, 8)
    case = RegressionCase(
        name="unused",
        op_name="test_op",
        op_class="elementwise",
        dtype=torch.float32,
        inputs={"x": x, "y": y},
        candidate_fn=lambda x, y: x + y.detach(),
        reference_fn=lambda x, y: x.double() + y.double(),
        grad_input_names=("x", "y"),
    )
    result = run_regression_case(case)

    assert result.accuracy.passed
    assert result.bitwise.passed
    assert result.gradients is not None
    assert result.gradients.accuracy[0].passed
    assert not result.gradients.accuracy[1].passed
    assert "unavailable" in result.gradients.accuracy[1].detail
    assert result.gradients.bitwise[0].passed
    assert not result.gradients.bitwise[1].passed


def test_call_uses_public_module_call_path_with_hooks():
    class _HookedCandidate(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_forward_hook(lambda _module, _inputs, output: output + 1.0)

        def forward(self, x):
            return x

    result = run_regression_case(_case(_HookedCandidate(), lambda x: x.double()))

    assert not result.accuracy.passed
    assert result.accuracy.max_abs_error == pytest.approx(1.0, abs=1e-6)


def test_reference_must_be_float64():
    with pytest.raises(ValueError, match="reference must be float64"):
        run_regression_case(_case(lambda x: x, lambda x: x))


def test_candidate_dtype_mismatch_fails_accuracy():
    result = run_regression_case(
        _case(lambda x: x.double(), lambda x: x.double(), dtype=torch.float32)
    )

    assert not result.accuracy.passed
    assert "dtype" in result.accuracy.detail


_GRADIENT_CALLS = [0]


class _DriftingGradient(torch.autograd.Function):
    """Identity forward; backward doubles its scale on the second run."""

    @staticmethod
    def forward(ctx, x):
        del ctx
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        del ctx
        _GRADIENT_CALLS[0] += 1
        scale = 1.0 if _GRADIENT_CALLS[0] == 1 else 2.0
        return grad_output * scale


def test_gradient_accuracy_and_bitwise_pass_for_a_repeatable_candidate():
    result = run_regression_case(
        _case(
            lambda x: x * x,
            lambda x: x.double() * x.double(),
            grad_input_names=("x",),
        )
    )

    assert result.gradients is not None
    assert result.gradients.passed
    assert result.gradients.accuracy[0].judgment == "gradient_accuracy"
    assert result.gradients.bitwise[0].judgment == "gradient_invariance"


def test_negative_control_gradient_accuracy_rejects_a_wrong_backward():
    """Forward is unchanged, so only the FP64 gradient reference can catch it."""

    def detached_forward(x):
        return (x * x).detach() + 0.0 * x

    result = run_regression_case(
        _case(
            detached_forward,
            lambda x: x.double() * x.double(),
            grad_input_names=("x",),
        )
    )

    assert result.accuracy.passed
    assert result.gradients is not None
    assert not result.gradients.accuracy[0].passed
    assert result.gradients.bitwise[0].passed


def test_gradient_reference_uses_the_candidate_upstream_values():
    """Both gradient runs must receive the same upstream vector.

    With an exact zero gradient tolerance, an FP64 reference fed an independently
    generated (unquantized) upstream would differ from the BF16 candidate by the
    downstream rounding and fail. Passing means the reference saw exactly the
    quantized values the candidate's backward used.
    """

    contract = deepcopy(load_contract())
    contract["judgments"]["gradient_accuracy"]["by_op_class"]["elementwise"]["bfloat16"].update(
        {"atol": 0.0, "rtol": 0.0}
    )

    result = run_regression_case(
        _case(
            lambda x: x,
            lambda x: x.double(),
            dtype=torch.bfloat16,
            grad_input_names=("x",),
        ),
        contract=contract,
    )

    assert result.gradients is not None
    judgement = result.gradients.accuracy[0]
    assert judgement.passed, judgement.detail
    assert judgement.max_abs_error == 0.0


def test_negative_control_gradient_bitwise_rejects_a_drifting_backward():
    _GRADIENT_CALLS[0] = 0

    def drifting(x):
        return _DriftingGradient.apply(x)

    result = run_regression_case(
        _case(
            drifting,
            lambda x: x.double(),
            grad_input_names=("x",),
        )
    )

    assert result.accuracy.passed
    assert result.gradients is not None
    assert result.gradients.accuracy[0].passed
    assert not result.gradients.bitwise[0].passed


def test_suite_reports_accuracy_and_bitwise_failures_separately():
    accuracy_case = _case(lambda x: x + 0.5, lambda x: x.double(), name="accuracy")
    bitwise_case = _case(_DriftingCandidate(delta=1e-6), lambda x: x.double(), name="bitwise")

    report = run_regression_suite("judgments", [accuracy_case, bitwise_case])

    assert not report.passed
    assert [result.case_name for result in report.accuracy_failures] == ["accuracy"]
    assert [result.case_name for result in report.bitwise_failures] == ["bitwise"]

    data = report.to_dict()
    by_name = {result["case_name"]: result for result in data["results"]}
    assert by_name["accuracy"]["accuracy"]["passed"] is False
    assert by_name["accuracy"]["bitwise"]["passed"] is True
    assert by_name["bitwise"]["accuracy"]["passed"] is True
    assert by_name["bitwise"]["bitwise"]["passed"] is False
