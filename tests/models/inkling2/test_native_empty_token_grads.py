# SPDX-License-Identifier: Apache-2.0
"""Native CUDA backward functions with no token (zero gradients) or no hidden width (refused)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")

HIDDEN = 6
OUT = 4
EXPERTS = 3


@pytest.fixture(autouse=True)
def nan_in_uninitialized_memory():
    """PyTorch fills torch.empty with NaN here, so an unwritten gradient always shows."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    assert torch.empty(8, device="cuda").isnan().all()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    torch.utils.deterministic.fill_uninitialized_memory = fill


def _native(name):
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not _EXT_AVAILABLE or not hasattr(_C, name):
        pytest.skip(f"{name} is unavailable")


def _leaf(shape, dtype):
    return torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)


def _assert_zero_grads(output, leaves):
    assert output.shape == (0, OUT)
    output.sum().backward()
    for name, leaf in leaves.items():
        assert leaf.grad is not None, name
        assert leaf.grad.shape == leaf.shape, name
        assert torch.equal(leaf.grad, torch.zeros_like(leaf)), name


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_grouped_gemm(dtype):
    from rl_engine.models.inkling2.grouped_gemm import grouped_expert_gemm_cuda

    _native("inkling2_grouped_gemm_backward")
    leaves = {
        "tokens": _leaf((0, HIDDEN), dtype),
        "weights": _leaf((EXPERTS, OUT, HIDDEN), dtype),
        "bias": _leaf((EXPERTS, OUT), dtype),
    }
    experts = torch.empty(0, device="cuda", dtype=torch.int64)
    output = grouped_expert_gemm_cuda(leaves["tokens"], experts, leaves["weights"], leaves["bias"])
    _assert_zero_grads(output, leaves)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_expert_gate_up(dtype):
    from rl_engine.models.inkling2.expert_mlp import expert_gate_up_cuda

    _native("inkling2_expert_gate_up_backward")
    leaves = {
        "hidden": _leaf((0, HIDDEN), dtype),
        "gate": _leaf((OUT, HIDDEN), dtype),
        "up": _leaf((OUT, HIDDEN), dtype),
        "gate_bias": _leaf((OUT,), dtype),
        "up_bias": _leaf((OUT,), dtype),
    }
    _assert_zero_grads(expert_gate_up_cuda(*leaves.values()), leaves)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_attention_o_residual(dtype):
    from rl_engine.models.inkling2.attention_residual import attention_o_residual_cuda

    _native("inkling2_attention_o_residual_backward")
    leaves = {
        "attention": _leaf((0, OUT), dtype),
        "residual": _leaf((0, OUT), dtype),
        "weight": _leaf((OUT, OUT), dtype),
        "bias": _leaf((OUT,), dtype),
    }
    _assert_zero_grads(attention_o_residual_cuda(*leaves.values()), leaves)


@pytest.mark.parametrize("name", ["grouped_gemm", "expert_gate_up"])
def test_zero_hidden_size_is_refused(name):
    """Without a hidden width the output is the bias, so its gradient would not be zero."""
    from rl_engine.backends.extension import _C
    from rl_engine.models.inkling2.expert_mlp import expert_gate_up_cuda
    from rl_engine.models.inkling2.grouped_gemm import grouped_expert_gemm_cuda

    _native(f"inkling2_{name}_backward")
    tokens, dy = torch.ones(2, 0, device="cuda"), torch.ones(2, OUT, device="cuda")
    with pytest.raises(RuntimeError, match="hidden size must be positive"):
        if name == "grouped_gemm":
            ids = torch.zeros(2, device="cuda", dtype=torch.int64)
            grouped_expert_gemm_cuda(
                tokens, ids, torch.ones(1, OUT, 0, device="cuda"), torch.ones(1, OUT, device="cuda")
            )
        else:
            weight, bias = torch.ones(OUT, 0, device="cuda"), torch.ones(OUT, device="cuda")
            expert_gate_up_cuda(tokens, weight, weight, bias, bias)
    with pytest.raises(RuntimeError, match="hidden size must be positive"):
        if name == "grouped_gemm":
            _C.inkling2_grouped_gemm_backward(
                dy, tokens, ids, torch.ones(1, OUT, 0, device="cuda"), True
            )
        else:
            _C.inkling2_expert_gate_up_backward(
                dy, tokens, weight, weight, dy, dy, 4.0, 25.0, True, True
            )
