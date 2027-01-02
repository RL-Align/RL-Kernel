# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for batch-invariant selected-logprob (issue #148).

The test suite validates two orthogonal properties:
1. **Correctness** - output matches ``log_softmax + gather`` reference.
2. **Batch-invariance** - the result for a given row is bitwise identical
   regardless of batch size, batch position, padding, or mixed-batch layout.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

from rl_engine.platforms.device import _npu_available, device_ctx
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp
from rl_engine.reference.logprob.logp import NativeLogpOp

_V = 300

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required.",
)

try:
    import triton  # noqa: F401

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

requires_triton_cuda = pytest.mark.skipif(
    not (_HAS_TRITON and torch.cuda.is_available()),
    reason="Triton batch-invariant logp requires CUDA device and Triton.",
)

requires_triton = pytest.mark.skipif(
    not _HAS_TRITON,
    reason="Triton package required.",
)


def _sm90_kernel_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except Exception:
        return False
    return (
        _EXT_AVAILABLE
        and hasattr(_C, "batch_invariant_logp_sm90")
        and torch.cuda.get_device_capability()[0] == 9
    )


requires_sm90 = pytest.mark.skipif(
    not _sm90_kernel_available(),
    reason="batch_invariant_logp_sm90 kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_SM90=1 on an SM90/Hopper device).",
)


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.logprob.batch_invariant_logp import (
            _NPU_EXT_AVAILABLE,
            _C_npu,
        )
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "batch_invariant_logp_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="batch_invariant_logp_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)

# 16-byte-aligned vocab so the TMA forward runs directly (not the fallback):
# bf16 needs V % 8 == 0, fp32 needs V % 4 == 0.
_VC = 1024


def _reference_logp(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Canonical reference: log_softmax(fp32) + gather."""
    logits_2d = logits.reshape(-1, logits.size(-1)).float()
    target_1d = target_ids.reshape(-1).long()
    log_probs = torch.log_softmax(logits_2d, dim=-1)
    selected = torch.gather(log_probs, dim=-1, index=target_1d.unsqueeze(1)).squeeze(1)
    return selected.reshape(target_ids.shape)


def _make_row(seed: int, vocab: int = _V, device: str = "cpu") -> torch.Tensor:
    """Generate a single deterministic logit row from a seed."""
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(1, vocab, generator=gen, device=device)


def _assert_same_bits(actual, expected):
    """Compare on CPU so the accelerator need not support dtype reinterpretation."""
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    actual = actual.detach().cpu().contiguous().flatten()
    expected = expected.detach().cpu().contiguous().flatten()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def _check_reference(op, device, shape, dtype, atol):
    logits = torch.randn(shape, device=device, dtype=dtype)
    target = torch.randint(0, shape[-1], shape[:-1], device=device)
    out = op(logits, target)
    assert out.shape == target.shape
    assert out.dtype == torch.float32
    assert out.device == logits.device
    assert torch.allclose(out, _reference_logp(logits, target), atol=atol)


# ---------------------------------------------------------------------------
# 1. Correctness tests
# ---------------------------------------------------------------------------


class TestCorrectness:
    """Output must match the canonical ``log_softmax + gather`` reference."""

    def test_matches_reference_basic(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cpu", (8, _V), torch.float32, 1e-6)

    def test_matches_native_logp_op(self):
        bi_op = NativeBatchInvariantLogpOp()
        native_op = NativeLogpOp()
        logits = torch.randn(16, _V)
        target = torch.randint(0, _V, (16,))
        out_bi = bi_op(logits, target)
        out_native = native_op.apply_fp32(logits, target)
        assert torch.allclose(out_bi, out_native, atol=1e-6)

    def test_leading_shape_preserved(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cpu", (3, 5, _V), torch.float32, 1e-6)

    def test_bf16_input_fp32_output(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cpu", (8, _V), torch.bfloat16, 1e-5)

    def test_fp16_input_fp32_output(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cpu", (8, _V), torch.float16, 1e-5)

    def test_single_token(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cpu", (1, _V), torch.float32, 1e-6)

    def test_vocab_size_1(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(4, 1)
        target = torch.zeros(4, dtype=torch.long)
        out = op(logits, target)
        assert torch.allclose(out, torch.zeros(4), atol=1e-6)

    def test_large_vocab(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cpu", (4, 128256), torch.float32, 1e-5)


# ---------------------------------------------------------------------------
# 2. Batch-invariance sweep tests - the core of issue #148
# ---------------------------------------------------------------------------


def _batch_with_row(row, target, size, pos):
    vocab = row.size(-1)
    logits = torch.randn(size, vocab, device=row.device)
    ids = torch.randint(0, vocab, (size,), device=row.device)
    logits[pos] = row.squeeze(0)
    ids[pos] = target.squeeze(0)
    return logits, ids


def _check_mixed_batch(op, device):
    row = _make_row(77, device=device)
    target = torch.tensor([25], device=device)
    expected = op(row, target).clone()
    for trial in range(20):
        torch.manual_seed(trial * 1000)
        logits, ids = _batch_with_row(row, target, 8, 3)
        _assert_same_bits(op(logits, ids)[3:4], expected)


class TestBatchInvariance:
    """Same row must produce bitwise-identical output regardless of batch context."""

    def test_mixed_batch_content(self):
        """Changing *other* rows in the batch must not affect our row's result."""
        _check_mixed_batch(NativeBatchInvariantLogpOp(), "cpu")

    def test_padding_layout_invariance(self):
        """Left-padding vs right-padding must not affect real rows."""
        op = NativeBatchInvariantLogpOp()
        row = _make_row(55)
        target = torch.tensor([42])

        pad_logits = torch.zeros(1, _V)
        pad_target = torch.tensor([0])

        batch_left = torch.cat([pad_logits, pad_logits, row], dim=0)
        target_left = torch.cat([pad_target, pad_target, target], dim=0)

        batch_right = torch.cat([row, pad_logits, pad_logits], dim=0)
        target_right = torch.cat([target, pad_target, pad_target], dim=0)

        out_left = op(batch_left, target_left)
        out_right = op(batch_right, target_right)

        _assert_same_bits(out_left[2], out_right[0])

    def test_batch_invariance_with_ignore_index(self):
        """Ignored positions must not affect other rows and must output 0.0."""
        op = NativeBatchInvariantLogpOp()
        row = _make_row(33)
        target_val = 10

        batch_a = torch.cat([row, torch.randn(3, _V)], dim=0)
        target_a = torch.tensor([target_val, 5, 8, 2])
        out_a = op(batch_a, target_a)

        target_b = torch.tensor([target_val, -100, -100, -100])
        out_b = op(batch_a, target_b)

        _assert_same_bits(out_a[0], out_b[0])
        assert out_b[1].item() == 0.0
        assert out_b[2].item() == 0.0
        assert out_b[3].item() == 0.0


# ---------------------------------------------------------------------------
# 3. Shape / validation tests
# ---------------------------------------------------------------------------


class TestValidation:
    def test_rejects_1d_logits(self):
        op = NativeBatchInvariantLogpOp()
        with pytest.raises(ValueError, match="at least 2-D"):
            op(torch.randn(10), torch.tensor([0]))

    def test_rejects_shape_mismatch(self):
        op = NativeBatchInvariantLogpOp()
        with pytest.raises(ValueError, match="must match"):
            op(torch.randn(4, _V), torch.randint(0, _V, (5,)))

    def test_rejects_negative_target(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(4, _V)
        target = torch.tensor([0, -1, 2, 3])
        with pytest.raises(ValueError, match="outside"):
            op(logits, target)

    def test_rejects_target_ge_vocab(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(4, _V)
        target = torch.tensor([0, 1, _V, 3])
        with pytest.raises(ValueError, match="outside"):
            op(logits, target)

    def test_negative_target_with_ignore_index_ok(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(4, _V)
        target = torch.tensor([0, -100, 2, 3])
        out = op(logits, target)
        assert out[1].item() == 0.0

    def test_3d_logits(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(2, 3, _V)
        target = torch.randint(0, _V, (2, 3))
        out = op(logits, target)
        assert out.shape == (2, 3)
        ref = _reference_logp(logits, target)
        assert torch.allclose(out, ref, atol=1e-6)


def test_ascend_backward_formula_matches_reference_without_full_onehot():
    from rl_engine.backends.ascend.logprob.batch_invariant_logp import (
        _batch_invariant_logp_backward,
    )

    logits = torch.randn(4, 17)
    original_logits = logits.clone()
    target = torch.tensor([0, -100, 8, 16])
    valid = target != -100
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    lse = torch.logsumexp(logits, dim=1)
    grad_output = torch.randn(4)

    actual = _batch_invariant_logp_backward(logits, target, lse, grad_output, -100)

    reference_logits = logits.clone().requires_grad_(True)
    selected = reference_logits.gather(1, safe_target.unsqueeze(1)).squeeze(1)
    reference = selected - torch.logsumexp(reference_logits, dim=1)
    reference = torch.where(valid, reference, torch.zeros_like(reference))
    (reference * grad_output).sum().backward()

    assert torch.equal(logits, original_logits)
    assert torch.allclose(actual, reference_logits.grad, atol=1e-6)


def test_ascend_backward_formula_accepts_empty_batch():
    from rl_engine.backends.ascend.logprob.batch_invariant_logp import (
        _batch_invariant_logp_backward,
    )

    grad = _batch_invariant_logp_backward(
        torch.empty(0, 17),
        torch.empty(0, dtype=torch.long),
        torch.empty(0),
        torch.empty(0),
        -100,
    )

    assert grad.shape == (0, 17)


# ---------------------------------------------------------------------------
# 4. Backward / gradient tests
# ---------------------------------------------------------------------------


def _check_backward(op, device, shape, dtype, atol):
    logits = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    target = torch.randint(0, shape[-1], shape[:-1], device=device)
    ref_logits = logits.detach().to(torch.float32, copy=True).requires_grad_()
    op(logits, target).sum().backward()
    _reference_logp(ref_logits, target).sum().backward()
    assert torch.allclose(logits.grad.float(), ref_logits.grad, atol=atol)


def _check_gradient_invariance(op, device, *, atol=None):
    row = _make_row(42, device=device)
    target = torch.tensor([7], device=device)
    alone = row.clone().requires_grad_()
    op(alone, target).sum().backward()
    for size in (4, 16, 64):
        logits, ids = _batch_with_row(row, target, size, 0)
        op(logits.requires_grad_(), ids).sum().backward()
        grad = logits.grad[:1]
        if atol is None:
            _assert_same_bits(grad, alone.grad)
        else:
            assert torch.allclose(
                alone.grad, grad, atol=atol
            ), f"gradient drift at batch size {size}"


class TestBackward:
    def test_backward_matches_reference(self):
        _check_backward(NativeBatchInvariantLogpOp(), "cpu", (4, _V), torch.float32, 1e-6)

    def test_gradient_batch_invariance(self):
        """Same row's gradient must be bitwise equal in batch=1 vs batch=N."""
        _check_gradient_invariance(NativeBatchInvariantLogpOp(), "cpu")


# ---------------------------------------------------------------------------
# 5. Edge cases: all-ignore and custom ignore_index
# ---------------------------------------------------------------------------


class TestIgnoreEdgeCases:
    def test_all_ignore_index_outputs_zero(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(4, _V)
        target = torch.full((4,), -100)
        out = op(logits, target)
        assert torch.equal(out, torch.zeros_like(out))

    def test_custom_ignore_index(self):
        op = NativeBatchInvariantLogpOp()
        logits = torch.randn(4, _V)
        target = torch.tensor([0, -1, 2, 3])
        out = op(logits, target, ignore_index=-1)
        assert out[1].item() == 0.0
        valid_idx = [0, 2, 3]
        ref = _reference_logp(logits[valid_idx], target[valid_idx])
        assert torch.allclose(out[valid_idx], ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. CUDA tests - same logic on GPU
# ---------------------------------------------------------------------------


@requires_cuda
class TestCUDACorrectness:
    """Correctness on CUDA device."""

    def test_matches_reference_cuda(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cuda", (8, _V), torch.float32, 1e-6)

    def test_bf16_cuda(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cuda", (8, _V), torch.bfloat16, 1e-5)

    def test_large_vocab_cuda(self):
        _check_reference(NativeBatchInvariantLogpOp(), "cuda", (4, 128256), torch.float32, 1e-5)


@requires_cuda
class TestCUDABatchInvariance:
    """Batch-invariance on CUDA - the most important GPU validation."""

    def test_cpu_gpu_cross_check(self):
        """Same input on CPU vs CUDA should match within tolerance."""
        op = NativeBatchInvariantLogpOp()
        logits_cpu = torch.randn(8, _V)
        target_cpu = torch.randint(0, _V, (8,))
        out_cpu = op(logits_cpu, target_cpu)
        out_cuda = op(logits_cpu.cuda(), target_cpu.cuda())
        assert torch.allclose(
            out_cpu, out_cuda.cpu(), atol=1e-6, rtol=1e-6
        ), "CPU vs CUDA result mismatch"


# ---------------------------------------------------------------------------
# 7. Shared accelerator checks and backend-specific regressions
# ---------------------------------------------------------------------------


def _triton_op():
    from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
        TritonBatchInvariantLogpOp,
    )

    return TritonBatchInvariantLogpOp()


def _sm90_op():
    from rl_engine.backends.cuda.logprob.batch_invariant_logp import BatchInvariantLogpSM90Op

    return BatchInvariantLogpSM90Op()


def _ascend_op():
    from rl_engine.backends.ascend.logprob.batch_invariant_logp import BatchInvariantLogpAscendOp

    return BatchInvariantLogpAscendOp()


@dataclass(frozen=True)
class _LogpCase:
    build: Callable
    device: str
    vocab: int
    bulk_dtype: torch.dtype = torch.float32
    fp32_atol: float = 1e-6
    bf16_atol: float = 1e-5
    large_atol: float = 1e-5


# Compiled kernels use aligned vocabularies and BF16 for large, 3D and repeat cases.
_ACCELERATORS = [
    pytest.param(
        _LogpCase(_triton_op, "cuda", _V, fp32_atol=1e-5, bf16_atol=1e-4),
        marks=requires_triton_cuda,
        id="triton",
    ),
    pytest.param(
        _LogpCase(
            _sm90_op, "cuda", _VC, torch.bfloat16, fp32_atol=1e-4, bf16_atol=1e-3, large_atol=2e-3
        ),
        marks=requires_sm90,
        id="sm90",
    ),
    pytest.param(
        _LogpCase(
            _ascend_op, "npu", _VC, torch.bfloat16, fp32_atol=1e-4, bf16_atol=1e-3, large_atol=2e-3
        ),
        marks=requires_ascend,
        id="ascend",
    ),
]


@pytest.mark.parametrize("case", _ACCELERATORS)
class TestAcceleratedCorrectness:
    def test_matches_reference_fp32(self, case):
        _check_reference(case.build(), case.device, (8, case.vocab), torch.float32, case.fp32_atol)

    def test_matches_reference_bf16(self, case):
        _check_reference(case.build(), case.device, (8, case.vocab), torch.bfloat16, case.bf16_atol)

    def test_large_vocab(self, case):
        _check_reference(case.build(), case.device, (4, 128256), case.bulk_dtype, case.large_atol)

    def test_single_token(self, case):
        _check_reference(case.build(), case.device, (1, case.vocab), torch.float32, case.fp32_atol)

    def test_3d_logits(self, case):
        atol = case.fp32_atol if case.bulk_dtype == torch.float32 else case.bf16_atol
        _check_reference(case.build(), case.device, (2, 3, case.vocab), case.bulk_dtype, atol)

    def test_matches_pytorch_op(self, case):
        op = case.build()
        logits = torch.randn(16, case.vocab, device=case.device)
        target = torch.randint(0, case.vocab, (16,), device=case.device)
        expected = NativeBatchInvariantLogpOp()(logits, target)
        assert torch.allclose(op(logits, target), expected, atol=case.fp32_atol)

    def test_backward_matches_reference(self, case):
        _check_backward(case.build(), case.device, (4, case.vocab), torch.float32, case.fp32_atol)

    def test_ignored_row_grad_is_zero(self, case):
        op = case.build()
        logits = torch.randn(4, case.vocab, device=case.device, requires_grad=True)
        target = torch.tensor([0, -100, 2, -100], device=case.device)
        op(logits, target).sum().backward()
        assert torch.count_nonzero(logits.grad[[1, 3]]) == 0

    def test_ignore_outputs_zero(self, case):
        op = case.build()
        logits = torch.randn(4, case.vocab, device=case.device)
        target = torch.tensor([0, -100, 2, -100], device=case.device)
        out = op(logits, target)
        assert out[1].item() == out[3].item() == 0.0
        ref = _reference_logp(logits[[0, 2]], target[[0, 2]])
        assert torch.allclose(out[[0, 2]], ref, atol=case.fp32_atol)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _LogpCase(NativeBatchInvariantLogpOp, "cpu", _V),
            id="native",
        ),
        pytest.param(
            _LogpCase(NativeBatchInvariantLogpOp, "cuda", _V),
            marks=requires_cuda,
            id="native-cuda",
        ),
        *_ACCELERATORS,
    ],
)
class TestRowInvariance:
    def test_batch_size_1_vs_n(self, case):
        op = case.build()
        vocab, device = case.vocab, case.device
        row = _make_row(42, vocab, device)
        target = torch.tensor([7], device=device)
        alone = op(row, target).clone()
        for size in (2, 4, 8, 16, 32, 64, 128):
            logits, ids = _batch_with_row(row, target, size, 0)
            _assert_same_bits(op(logits, ids)[:1], alone)

    def test_different_positions(self, case):
        op = case.build()
        vocab, device = case.vocab, case.device
        row = _make_row(99, vocab, device)
        target = torch.tensor([13], device=device)
        alone = op(row, target).clone()
        for pos in range(16):
            logits, ids = _batch_with_row(row, target, 16, pos)
            _assert_same_bits(op(logits, ids)[pos : pos + 1], alone)

    def test_repeated_runs(self, case):
        op = case.build()
        vocab, device = case.vocab, case.device
        logits = torch.randn(16, vocab, device=device, dtype=case.bulk_dtype)
        target = torch.randint(0, vocab, (16,), device=device)
        # Keep every output alive so a recycled allocation cannot hide a missing store.
        outputs = [op(logits, target)]
        # Snapshot once on the comparison device, even if the op reuses its own buffer.
        baseline = outputs[0].to("cpu", copy=True)
        assert baseline.shape == target.shape
        for _ in range(49):
            outputs.append(op(logits, target))
            _assert_same_bits(outputs[-1], baseline)


@requires_triton_cuda
class TestTritonCorrectness:
    def test_matches_reference_fp16(self):
        _check_reference(_triton_op(), "cuda", (8, _V), torch.float16, 1e-4)


@requires_triton_cuda
class TestTritonBatchInvariance:
    def test_mixed_batch_content(self):
        _check_mixed_batch(_triton_op(), "cuda")


@requires_triton_cuda
class TestTritonBackward:
    def test_gradient_batch_invariance(self):
        _check_gradient_invariance(_triton_op(), "cuda", atol=1e-5)

    def test_backward_bf16_input(self):
        _check_backward(_triton_op(), "cuda", (8, _V), torch.bfloat16, 1e-2)

    def test_backward_fp16_input(self):
        _check_backward(_triton_op(), "cuda", (8, _V), torch.float16, 1e-2)


@requires_triton_cuda
class TestTritonIgnoreIndex:
    def test_all_ignore(self):
        op = _triton_op()
        logits = torch.randn(4, _V, device="cuda")
        target = torch.full((4,), -100, device="cuda")
        out = op(logits, target)
        assert torch.equal(out, torch.zeros(4, device="cuda"))


@requires_triton
class TestTritonCPUValidation:
    def test_rejects_cpu_tensor(self):
        op = _triton_op()
        with pytest.raises(RuntimeError, match="requires a GPU"):
            op(torch.randn(4, _V), torch.randint(0, _V, (4,)))


@requires_triton_cuda
class TestTritonValidation:
    def test_rejects_1d_logits(self):
        op = _triton_op()
        with pytest.raises(ValueError, match="at least 2-D"):
            op(torch.randn(10, device="cuda"), torch.tensor([0], device="cuda"))

    def test_rejects_invalid_target(self):
        op = _triton_op()
        logits = torch.randn(4, _V, device="cuda")
        target = torch.tensor([0, -1, 2, 3], device="cuda")
        with pytest.raises(ValueError, match="outside"):
            op(logits, target, validate=True)


@requires_sm90
class TestCudaSM90Correctness:
    def test_unaligned_vocab(self):
        # V is 16-byte aligned (TMA row stride) but not a TMA box multiple,
        # so the kernel's global-read tail path runs. 50257 is *not* aligned
        # (V*2 % 16 != 0) and is rejected before launch.
        op = _sm90_op()
        vocab = 50264
        logits = torch.randn(8, vocab, device="cuda", dtype=torch.bfloat16)
        target = torch.randint(0, vocab, (8,), device="cuda")
        out = op(logits, target)
        ref = _reference_logp(logits.float(), target)
        assert torch.allclose(out, ref, atol=2e-3)

    def test_unaligned_row_stride_is_rejected(self):
        op = _sm90_op()
        logits = torch.randn(8, 50257, device="cuda", dtype=torch.bfloat16)
        target = torch.randint(0, 50257, (8,), device="cuda")
        with pytest.raises(RuntimeError, match="16-byte-aligned"):
            op(logits, target)


@requires_sm90
class TestCudaSM90UnsupportedInputs:
    def test_fp16_is_rejected(self):
        op = _sm90_op()
        logits = torch.randn(8, _VC, device="cuda", dtype=torch.float16)
        target = torch.randint(0, _VC, (8,), device="cuda")
        with pytest.raises(RuntimeError, match="fallback is forbidden"):
            op(logits, target)


@requires_ascend
class TestAscendCorrectness:
    def test_empty_batch(self):
        op = _ascend_op()
        logits = torch.empty(0, _VC, device="npu", requires_grad=True)
        target = torch.empty(0, device="npu", dtype=torch.long)
        out = op(logits, target)
        assert out.shape == (0,)
        assert out.dtype == torch.float32
        out.sum().backward()
        assert logits.grad.shape == logits.shape


@requires_ascend
class TestAscendValidation:
    def test_rejects_invalid_target_when_requested(self):
        op = _ascend_op()
        logits = torch.randn(4, _VC, device="npu")
        target = torch.tensor([0, -1, 2, 3], device="npu")
        with pytest.raises(ValueError, match="outside"):
            op(logits, target, validate=True)


@requires_ascend
class TestAscendFallback:
    def test_fp16_falls_back(self):
        op = _ascend_op()
        logits = torch.randn(8, _VC, device="npu", dtype=torch.float16)
        target = torch.randint(0, _VC, (8,), device="npu")
        out = op(logits, target)
        ref = _reference_logp(logits.float(), target)
        assert torch.allclose(out, ref, atol=1e-3)


# ---------------------------------------------------------------------------
# 8. Registry dispatch test
# ---------------------------------------------------------------------------


def test_registry_dispatches_correctly():
    from rl_engine.runtime.registry import kernel_registry

    op = kernel_registry.get_op("batch_invariant_logp")
    assert (
        isinstance(op, NativeBatchInvariantLogpOp)
        or type(op).__name__ == "TritonBatchInvariantLogpOp"
        or type(op).__name__ == "BatchInvariantLogpSM90Op"
        or type(op).__name__ == "BatchInvariantLogpAscendOp"
    )
    logits = torch.randn(4, _V, device=device_ctx.device)
    target = torch.randint(0, _V, (4,), device=logits.device)
    out = op(logits, target)
    ref = _reference_logp(logits, target)
    assert torch.allclose(out, ref, atol=1e-6)


def test_benchmark_selects_accelerated_op_for_active_device(monkeypatch):
    from benchmarks.operators.logprob import benchmark_batch_invariant_logp as benchmark

    cuda_op = object()
    ascend_op = object()
    monkeypatch.setattr(benchmark, "_maybe_sm90_op", lambda: cuda_op)
    monkeypatch.setattr(benchmark, "_maybe_ascend_op", lambda: ascend_op)

    monkeypatch.setattr(benchmark.device_ctx, "device_type", "npu")
    assert benchmark._maybe_accelerated_op() == ("ascend", ascend_op)

    monkeypatch.setattr(benchmark.device_ctx, "device_type", "cuda")
    assert benchmark._maybe_accelerated_op() == ("cuda", cuda_op)
