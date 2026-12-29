# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Token linear projections for FLUX.3 Image Klein (#1477, row 08)."""

import pytest

from tests.ops.gemm import test_token_linear
from tests.ops.gemm.token_linear_checks import check_packing, check_projection

pytestmark = pytest.mark.ws1
backend = test_token_linear.backend


@pytest.mark.parametrize(
    ("rows", "k", "n"),
    [
        (576, 128, 3072),
        (576, 20480, 3072),
        (4096, 3072, 128),
        (576, 9216, 3072),
    ],
)
def test_projection_and_gradients(backend, rows, k, n):
    check_projection(backend, rows, k, n)


@pytest.mark.parametrize("parts", [(3072, 3072, 3072), (9216, 9216)], ids=["qkv", "mlp-in"])
def test_packing_and_row_invariance(backend, parts):
    check_packing(backend, 576, 3072, parts)
