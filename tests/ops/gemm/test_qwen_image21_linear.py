# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Token linear projections for Qwen-Image 2.1 (#1475, row 09)."""

import pytest

from tests.ops.gemm import test_token_linear
from tests.ops.gemm.token_linear_checks import check_packing, check_projection

pytestmark = pytest.mark.ws1
backend = test_token_linear.backend


@pytest.mark.parametrize(
    ("rows", "k", "n"),
    [
        (1024, 256, 4096),
        (1024, 4096, 16384),
        (1024, 64, 4096),
        (4096, 4096, 64),
        (1024, 12288, 4096),
    ],
)
def test_projection_and_gradients(backend, rows, k, n):
    check_projection(backend, rows, k, n)


@pytest.mark.parametrize("parts", [(4096, 4096, 4096), (12288, 12288)], ids=["qkv", "gate-up"])
def test_packing_and_row_invariance(backend, parts):
    check_packing(backend, 1024, 4096, parts)
