# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixtures for running every registered ordering and comparing output bits."""

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


def _bits(tensor):
    """Read the logical elements as a flat byte sequence, including the sign of zero."""
    # Even a contiguous one-element view can retain a non-unit stride.
    return tensor.reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)


@pytest.fixture(params=list(ReductionOrdering))
def order(request):
    """Supply one registered ordering's string value per test case.

    Pytest collects an empty parameter set while the enum has no members.
    Adding a member activates every test that takes this fixture.
    """
    return request.param.value


@pytest.fixture
def check_row_results():
    """Provide a shape, dtype and bitwise comparison for a strategy's three call paths.

    Pass ``reference``, ``training`` and ``inference`` as keyword callables.
    Each receives the same input and ``reduction_ordering`` keyword. The fixture
    wraps the inference call in ``torch.inference_mode()``.
    """

    def check(x, *, reference, training, inference, reduction_ordering=None):
        """Assert that both execution paths reproduce all logical output bits of the reference."""
        expected = reference(x, reduction_ordering=reduction_ordering)
        trained = training(x, reduction_ordering=reduction_ordering)
        with torch.inference_mode():
            inferred = inference(x, reduction_ordering=reduction_ordering)
        expected_bits = _bits(expected)
        for label, result in (("training", trained), ("inference", inferred)):
            assert result.shape == expected.shape, label
            assert result.dtype == expected.dtype, label
            assert torch.equal(_bits(result), expected_bits), label

    return check
