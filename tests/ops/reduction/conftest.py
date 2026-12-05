# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


def _bits(tensor):
    # Even a contiguous one-element view can retain a non-unit stride.
    return tensor.reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)


@pytest.fixture(params=list(ReductionOrdering))
def order(request):
    return request.param.value


@pytest.fixture
def check_row_results():
    """Compare one ordering's reference, training and inference calls on the same input."""

    def check(x, *, reference, training, inference, reduction_ordering=None):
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
