# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance


@pytest.fixture(scope="session")
def f2_forward_tol():
    spec = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype=torch.bfloat16
    )
    return {"atol": spec.atol, "rtol": spec.rtol}
