# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU checks for the bit-pattern comparisons used in the Hopper reports."""

import pytest
import torch

from benchmarks.benchmark_kimi_k31_mxfp4_grouped_gemm import _bf16_differences
from benchmarks.validate_kimi_k31_mxfp4_grouped_gemm import compare


def test_bf16_differences_count_signed_zero_and_reject_broadcasting():
    expected = torch.tensor([0.0, 1.0, 2.0], dtype=torch.bfloat16)
    actual = torch.tensor([-0.0, 1.0, 3.0], dtype=torch.bfloat16)
    assert _bf16_differences(expected, expected.clone()) == 0
    assert _bf16_differences(actual, expected) == 2
    with pytest.raises(RuntimeError, match="shapes"):
        _bf16_differences(actual[:1], expected)
    with pytest.raises(RuntimeError, match="dtypes"):
        _bf16_differences(actual.float(), expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_checkpoint_comparison_fails_on_bit_differences(dtype):
    expected = torch.tensor([0.0, 1.0], dtype=dtype)
    assert compare(expected, expected.clone()) == 0
    with pytest.raises(AssertionError, match="1 different bit pattern"):
        compare(torch.tensor([-0.0, 1.0], dtype=dtype), expected)
