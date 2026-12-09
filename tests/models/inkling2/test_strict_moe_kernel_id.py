# SPDX-License-Identifier: Apache-2.0
"""INK-56: the strict MoE kernel id follows ``moe_triton.ARITHMETIC_CONTRACT``."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + Triton")

REUSE_TAG = ";bf16-experts=torch._grouped_mm(cutlass,no-split-k)"


@pytest.fixture(scope="module")
def model():
    from test_strict_model import _tiny

    from rl_engine.models.inkling2.strict import StrictInkling2Model, random_weights

    return StrictInkling2Model(random_weights(_tiny(), device="cuda", seed=3))


def _moe_id(model) -> str:
    return model.kernel_id.split(";moe=", 1)[1].split(";gemm=", 1)[0]


def test_default_moe_kernel_id_is_unchanged(model, monkeypatch):
    """Without a tag the id stays the one the B200/H100 references and the bindings pin."""
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels
    from rl_engine.models.inkling2 import moe_triton
    from rl_engine.models.inkling2.strict import moe

    monkeypatch.setattr(moe_triton, "ARITHMETIC_CONTRACT", kernels.ARITHMETIC_CONTRACT)
    expected = "rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge"
    assert moe.get_moe_backend("triton").kernel_id == expected
    for arith in ("v2", "v3"):
        monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", arith)
        assert _moe_id(model) == expected
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v1")
    assert _moe_id(model) == moe.REFERENCE_KERNEL_ID


@pytest.mark.parametrize("arith", ["v2", "v3"])
def test_moe_kernel_id_records_reuse_tag(model, monkeypatch, arith):
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels
    from rl_engine.models.inkling2 import moe_triton
    from rl_engine.models.inkling2.strict import moe

    monkeypatch.setattr(moe_triton, "ARITHMETIC_CONTRACT", kernels.ARITHMETIC_CONTRACT + REUSE_TAG)
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", arith)
    assert _moe_id(model) == moe.TRITON_KERNEL_ID + REUSE_TAG
    # v1 runs the reference experts: no tag.
    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v1")
    assert _moe_id(model) == moe.REFERENCE_KERNEL_ID


def test_moe_kernel_id_keeps_an_unrelated_contract(monkeypatch):
    from rl_engine.models.inkling2 import moe_triton
    from rl_engine.models.inkling2.strict import moe

    monkeypatch.setattr(moe_triton, "ARITHMETIC_CONTRACT", "other-moe-contract:x")
    assert moe.triton_moe.kernel_id == f"{moe.TRITON_KERNEL_ID}[contract=other-moe-contract:x]"
