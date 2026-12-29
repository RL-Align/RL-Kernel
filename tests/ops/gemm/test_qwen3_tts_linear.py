# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Token linear projections for Qwen3-TTS 0.6B (#1478, row 08)."""

import pytest

from tests.ops.gemm import test_token_linear
from tests.ops.gemm.token_linear_checks import check_packing, check_projection

pytestmark = pytest.mark.ws1
backend = test_token_linear.backend


@pytest.mark.parametrize(
    ("rows", "k", "n", "bias"),
    [
        (880, 2048, 2048, True),
        (880, 2048, 1024, True),
        (879, 2048, 1024, False),
        (879, 1024, 3072, False),
        (879, 3072, 1024, False),
    ],
)
def test_projection_and_gradients(backend, rows, k, n, bias):
    check_projection(backend, rows, k, n, bias=bias)


@pytest.mark.parametrize("parts", [(2048, 1024, 1024), (3072, 3072)], ids=["qkv", "gate-up"])
def test_packing_and_row_invariance(backend, parts):
    check_packing(backend, 879, 1024, parts)
