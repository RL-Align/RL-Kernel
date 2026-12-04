# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


@pytest.fixture(params=list(ReductionOrdering), ids=lambda order: order.name)
def order(request):
    """Every backend contract test receives each public ordering."""
    return request.param.value
