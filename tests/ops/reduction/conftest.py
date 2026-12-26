# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixtures for running every registered ordering and comparing output bits."""

from contextlib import nullcontext

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


def _bits(tensor):
    """Read the logical elements as a flat byte sequence, including the sign of zero."""
    # Even a contiguous one-element view can retain a non-unit stride.
    return tensor.reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)


@pytest.fixture(params=list(ReductionOrdering), ids=lambda order: order.name)
def order(request):
    """Supply one registered ordering member per test case.

    Pytest collects an empty parameter set while the enum has no members.
    Adding a member activates every test that takes this fixture.
    """
    return request.param


@pytest.fixture
def check_row_results():
    """Provide a shape, dtype and bitwise comparison for a strategy's three call paths.

    Pass ``reference``, ``training`` and ``inference`` as keyword callables.
    Each receives the same read-only input view and ``reduction_ordering``
    keyword. The fixture wraps the inference call in ``torch.inference_mode()``.
    """

    def check(x, *, reference, training, inference, reduction_ordering=None):
        """Assert that both execution paths reproduce all logical output bits of the reference."""
        input_bits = _bits(x)
        input_layout = (x.shape, x.stride(), x.storage_offset(), x.dtype, x.device)

        def run(path, label):
            """Pass through the original strides and detect writes before starting another path."""
            output = path(x, reduction_ordering=reduction_ordering)
            layout = (x.shape, x.stride(), x.storage_offset(), x.dtype, x.device)
            assert layout == input_layout, f"{label} modified the input layout"
            assert torch.equal(_bits(x), input_bits), f"{label} modified the input values"
            return output

        expected = run(reference, "reference")
        expected_shape, expected_dtype = expected.shape, expected.dtype
        expected_bits = _bits(expected)
        for label, path, mode in (
            ("training", training, nullcontext()),
            ("inference", inference, torch.inference_mode()),
        ):
            with mode:
                result = run(path, label)
            # A later call may reuse the current output buffer.
            assert result.shape == expected_shape, label
            assert result.dtype == expected_dtype, label
            assert torch.equal(_bits(result), expected_bits), label

    return check
