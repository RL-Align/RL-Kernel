# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend C SiLU kernel (WS1 #266 C5/C8, ascend_bf16 chain node).

SiLU is a required C2 chain node, so the Ascend profile needs its own kernel
rather than borrowing SwiGLU with a ones operand. The properties checked are
the ones the contract judges:

1. **Accuracy** - forward and backward match the FP32 PyTorch reference within
   the elementwise tolerances.
2. **Batch invariance** - an element's value and gradient are bitwise identical
   regardless of tensor size, its position, or how many AI-core blocks ran.
3. **Consistency with SwiGLU** - ``silu(x)`` equals ``swiglu(x, ones)`` bitwise,
   since both evaluate the same FP32 sigmoid sequence.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.activation.swiglu import NativeSiLUOp

_CONTRACT = load_contract()


def _tol(dtype: torch.dtype, judgment: str) -> tuple[float, float]:
    """Resolve the ws1.json elementwise tolerance (atol, rtol) for this judgment."""
    spec = resolve_tolerance(
        _CONTRACT,
        judgment=judgment,
        op_class="elementwise",
        dtype=dtype,
        backend_profile="ascend_bf16",
    )
    return spec.atol, spec.rtol


# Deliberately spans tile boundaries: TILE_LENGTH is 2048 and MAX_BLOCKS is 32,
# so 2047/2048/2049 and a size beyond one full strided sweep exercise the tail
# path, the exact-tile path, and the multi-pass loop.
_SIZES = (1, 31, 32, 2047, 2048, 2049, 4096, 70000)


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.activation.silu import _C_npu
    except Exception:
        return False
    return _C_npu is not None and all(
        hasattr(_C_npu, name) for name in ("silu_forward", "silu_backward", "silu_autograd")
    )


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="silu Ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.activation.silu import SiLUAscendOp

    return SiLUAscendOp()


def _rand(*shape, seed=0, dtype=torch.bfloat16):
    # Independent generator per call so a different tensor size cannot shift
    # the content of the leading elements the invariance checks compare.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=dtype).to("npu")


def _assert_same_bits(actual, expected):
    assert actual.dtype == expected.dtype
    bits = torch.int32 if actual.dtype == torch.float32 else torch.int16
    assert torch.equal(actual.cpu().contiguous().view(bits), expected.cpu().contiguous().view(bits))


@requires_ascend
class TestAscendSiLUCorrectness:
    @pytest.mark.parametrize("n", _SIZES)
    def test_forward_matches_fp32_reference(self, n):
        x = _rand(n)
        out = _get_op().forward(x)
        expected = NativeSiLUOp().forward_fp32(x.cpu().float())
        atol, rtol = _tol(torch.bfloat16, "forward_accuracy")
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.cpu().float(), expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_supported_dtypes_round_trip(self, dtype):
        x = _rand(4096, dtype=dtype)
        out = _get_op().forward(x)
        assert out.dtype == dtype
        expected = NativeSiLUOp().forward_fp32(x.cpu().float())
        atol, rtol = _tol(dtype, "forward_accuracy")
        torch.testing.assert_close(out.cpu().float(), expected, atol=atol, rtol=rtol)

    def test_forward_fp32_returns_fp32(self):
        x = _rand(1024)
        out = _get_op().forward_fp32(x)
        assert out.dtype == torch.float32

    def test_empty_tensor_is_supported(self):
        x = _rand(0, 512).requires_grad_()
        out = _get_op()(x)
        out.sum().backward()
        assert out.shape == x.shape == x.grad.shape

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("tokens", [0, 1, 3, 4, 5])
    def test_swiglu_expert_tokens(self, dtype, tokens):
        from rl_engine.backends.ascend.activation import SwiGLUAscendOp

        # Expert width 512 straddles the native 2048-element tile at 3/4/5 tokens.
        gate = _rand(512, tokens, dtype=dtype).t()
        if tokens:
            tiny = torch.finfo(dtype).tiny
            gate[0, :10] = torch.tensor(
                [-80, -20, -1, -tiny, -0.0, 0.0, tiny, 1, 20, 80],
                dtype=dtype,
                device="npu",
            )
        gate.requires_grad_()
        up = _rand(tokens, 512, dtype=dtype, seed=1).requires_grad_()
        grad = _rand(tokens, 512, dtype=dtype, seed=2)

        silu = _get_op()
        activated = silu(gate)
        (silu_grad,) = torch.autograd.grad(activated, (gate,), grad)
        fused = SwiGLUAscendOp()(gate, up)
        separate = (silu.forward_fp32(gate) * up.float()).to(dtype)
        fused_grads = torch.autograd.grad(fused, (gate, up), grad)
        separate_grads = torch.autograd.grad(separate, (gate, up), grad)
        for actual, expected in zip(
            (fused, *fused_grads), (separate, *separate_grads), strict=True
        ):
            _assert_same_bits(actual, expected)

        gate_ref = gate.detach().cpu().float().requires_grad_()
        up_ref = up.detach().cpu().float().requires_grad_()
        activated_ref = torch.nn.functional.silu(gate_ref)
        (silu_grad_ref,) = torch.autograd.grad(
            activated_ref, (gate_ref,), grad.cpu().float(), retain_graph=True
        )
        ref = activated_ref * up_ref
        ref_grads = torch.autograd.grad(ref, (gate_ref, up_ref), grad.cpu().float())
        for actual, expected in zip(
            (activated, silu_grad, fused, *fused_grads),
            (activated_ref, silu_grad_ref, ref, *ref_grads),
            strict=True,
        ):
            torch.testing.assert_close(actual.cpu(), expected.to(dtype))

    def test_multi_dimensional_shapes_are_preserved(self):
        x = _rand(3, 17, 128)
        assert _get_op().forward(x).shape == x.shape

    def test_backward_matches_fp32_reference(self):
        x = _rand(4096)
        xa = x.clone().requires_grad_(True)
        _get_op().forward(xa).backward(torch.ones_like(xa))

        ref = x.cpu().float().requires_grad_(True)
        NativeSiLUOp().forward_fp32(ref).backward(torch.ones_like(ref))
        atol, rtol = _tol(torch.bfloat16, "gradient_accuracy")
        torch.testing.assert_close(xa.grad.cpu().float(), ref.grad, atol=atol, rtol=rtol)


@requires_ascend
class TestAscendSiLUInvariance:
    @pytest.mark.parametrize("n", [2047, 2048, 4096, 70000])
    def test_forward_is_batch_invariant(self, n):
        """The first 1024 elements must not change when more elements join.

        Different sizes launch a different number of AI-core blocks and a
        different number of strided passes; a batch-invariant elementwise op
        evaluates each element identically regardless.
        """
        op = _get_op()
        small = _rand(1024, seed=7)
        large = torch.cat([small, _rand(n, seed=8)])
        _assert_same_bits(op.forward(small), op.forward(large)[:1024])

    def test_backward_is_batch_invariant(self):
        op = _get_op()
        base = _rand(1024, seed=11)

        def grad_of(x):
            xa = x.clone().requires_grad_(True)
            op.forward(xa).backward(torch.ones_like(xa))
            return xa.grad

        large = torch.cat([base, _rand(4096, seed=12)])
        _assert_same_bits(grad_of(base), grad_of(large)[:1024])

    def test_matches_swiglu_with_unit_up_bitwise(self):
        """silu(x) == swiglu(x, ones): both run the same FP32 sigmoid sequence."""

        from rl_engine.backends.ascend.activation.swiglu import SwiGLUAscendOp

        x = _rand(4096, seed=3)
        ones = torch.ones_like(x)
        _assert_same_bits(_get_op().forward(x), SwiGLUAscendOp().forward(x, ones))


@requires_ascend
class TestAscendSiLUContract:
    def test_cpu_tensors_are_rejected(self):
        with pytest.raises(RuntimeError, match="NPU"):
            _get_op().forward(torch.randn(16, dtype=torch.bfloat16))

    def test_unsupported_dtype_is_rejected(self):
        with pytest.raises(TypeError):
            _get_op().forward(_rand(16).to(torch.int32))
