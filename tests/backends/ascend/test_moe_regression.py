# SPDX-License-Identifier: Apache-2.0
"""Single-NPU replay of Qwen3.6 expert operators. Never substitute CPU kernels."""

import pytest
import torch

from rl_engine.backends.ascend.activation.swiglu import SwiGLUAscendOp
from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp
from rl_engine.models.qwen3_moe.spec import MOE_INTERMEDIATE_SIZE
from rl_engine.validation.operators.moe_regression import (
    PROJECTIONS,
    check_expert_swiglu,
    check_projection,
)

pytestmark = pytest.mark.ws1


@pytest.fixture(scope="module", autouse=True)
def require_npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU unavailable")
    # A missing native extension on a visible device must fail in the op constructor.


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_moe_projection(projection):
    check_projection(DetGemmAscendOp().linear, "npu", projection)


@pytest.mark.parametrize("tokens", [0, 1, 3, 4, 5, 33])
def test_expert_swiglu(tokens):
    check_expert_swiglu(SwiGLUAscendOp(), "npu", tokens)


def test_invalid_expert_swiglu_operands():
    op = SwiGLUAscendOp()
    gate = torch.zeros(2, MOE_INTERMEDIATE_SIZE, device="npu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        op(gate, gate[:, :-1])
    with pytest.raises(TypeError, match="dtype"):
        op(gate, gate.float())
