# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""WS1 row 09: zero-centered (``1 + w``) RMSNorm.

Qwen3.8-27B stores norm weights as ``zero_centered_gamma`` and computes
``output * (1.0 + weight.float())`` with the ``(1 + w)`` add frozen in FP32
(RFC #954 row 09). This module covers the input / post-attention / final norm
variant:

* forward, dX and dW are bitwise batch-invariant;
* CUDA scalar and vectorized paths are bitwise identical; both match the FP32
  golden, and the Triton port (rollout) agrees with it within dtype tolerance;
* the dW reduction order is fixed (ascending logical-key left fold);
* the Triton port meets the §4 item 13 contract-equivalence rule.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_cuda
from rl_engine.backends.shared.triton.norm.rmsnorm import (
    _TRITON_AVAILABLE,
    rmsnorm_triton,
    rmsnorm_triton_forward_with_rstd,
)
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32
from rl_engine.reference.norm.rms_norm import NativeRMSNormOp, shape_invariant_rstd

try:
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    _HAS_CUDA_RMSNORM = _EXT_AVAILABLE and all(
        hasattr(_C, name) for name in ("rmsnorm_forward", "rmsnorm_backward_dx")
    )
except ImportError:  # pragma: no cover - import can fail when the extension is not built.
    _HAS_CUDA_RMSNORM = False

# Qwen3.8-27B normalized dims this variant must cover.
_HIDDEN = 5120  # input / post-attention / final norm
_EPS = 1e-6


def _manual_zero_centered(x, weight, *, eps=_EPS):
    """Independent FP32 golden: ``(x * rstd) * (1 + w.float())``.

    Uses the shared shape-invariant rstd so the reference reduction order
    matches the implementation (see ``shape_invariant_rstd``).
    """
    x_f = x.float()
    rstd = shape_invariant_rstd(x_f, float(eps)).unsqueeze(-1)
    return (x_f * rstd) * (1.0 + weight.float())


def _run_forward_backward(fn, x, weight, dy):
    x_req = x.detach().clone().contiguous().requires_grad_(True)
    w_req = weight.detach().clone().contiguous().requires_grad_(True)
    y = fn(x_req, w_req, zero_centered=True)
    y.backward(dy.detach().clone().contiguous())
    return y.detach(), x_req.grad.detach(), w_req.grad.detach()


def _dtype_tolerance(dtype):
    if dtype is torch.float32:
        return 2e-5, 2e-5
    if dtype is torch.bfloat16:
        return 2e-2, 2e-2
    if dtype is torch.float16:
        return 2e-3, 2e-3
    raise ValueError(f"unsupported dtype: {dtype}")


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _cuda_forward(x, w, eps, weight_offset, vectorized=False):
    if vectorized:
        return _C.rmsnorm_forward_staged(x, w, eps, weight_offset)
    return _C.rmsnorm_forward(x, w, eps, weight_offset)


def _cuda_backward_dx(dy, x, w, rstd, weight_offset, vectorized=False):
    if vectorized:
        return _C.rmsnorm_backward_dx_staged(dy, x, w, rstd, weight_offset)
    return _C.rmsnorm_backward_dx(dy, x, w, rstd, weight_offset)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
requires_cuda_rmsnorm = pytest.mark.skipif(
    not torch.cuda.is_available() or not _HAS_CUDA_RMSNORM,
    reason="CUDA RMSNorm extension is unavailable",
)


# ---------------------------------------------------------------------------
# Reference (CPU, no accelerator): the FP32 golden and the +1 semantics.
# ---------------------------------------------------------------------------
def test_zero_centered_reference_matches_manual():
    op = NativeRMSNormOp()
    torch.manual_seed(0)
    x = torch.randn(4, 512, dtype=torch.float32)
    w = torch.randn(512, dtype=torch.float32)
    assert torch.equal(
        op.forward_fp32(x, w, eps=_EPS, zero_centered=True), _manual_zero_centered(x, w)
    )


def test_zero_centered_applies_plus_one():
    """The zero-centered form scales by (1 + w), not w."""
    op = NativeRMSNormOp()
    x = torch.ones(2, _HIDDEN, dtype=torch.float32)
    w = torch.zeros(_HIDDEN, dtype=torch.float32)
    # (1 + 0) == 1, so every output element equals the per-row rstd.
    out = op.forward_fp32(x, w, eps=_EPS, zero_centered=True)
    rstd = shape_invariant_rstd(x.float(), _EPS).unsqueeze(-1)
    assert torch.equal(out, rstd.expand(-1, _HIDDEN))
    # The plain variant with w == 0 would produce all zeros.
    assert torch.equal(op.forward_fp32(x, w, eps=_EPS, zero_centered=False), torch.zeros_like(x))


# ---------------------------------------------------------------------------
# CUDA / Triton: forward correctness vs the FP32 golden.
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "triton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows, hidden", [(1, 128), (32, 768), (128, _HIDDEN)])
def test_zero_centered_forward_matches_reference(impl, dtype, rows, hidden):
    if impl == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    torch.manual_seed(0)
    x_cpu = torch.randn(rows, hidden, dtype=torch.float32)
    w_cpu = torch.randn(hidden, dtype=torch.float32)
    # Round the reference inputs to the storage dtype first, then compute in
    # FP32, so the comparison isolates the kernel arithmetic rather than the
    # input quantization.
    x_ref = x_cpu.to(dtype).float()
    w_ref = w_cpu.to(dtype).float()
    # Keep the golden in FP32; the kernel's final BF16 rounding is within the
    # dtype tolerance when comparing against the unrounded FP32 golden.
    ref = _manual_zero_centered(x_ref, w_ref)

    fn = rmsnorm_cuda if impl == "cuda" else rmsnorm_triton
    y = fn(x_cpu.to("cuda", dtype=dtype), w_cpu.to("cuda", dtype=dtype), eps=_EPS, zero_centered=True)

    atol, rtol = _dtype_tolerance(dtype)
    torch.testing.assert_close(y.cpu().float(), ref, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# Backward correctness vs an independent autograd reference. This is the guard
# that catches a backward using w instead of (1 + w): the dot-product term must
# fold the same w_eff as the per-element scale.
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "triton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows, hidden", [(8, 128), (32, _HIDDEN)])
def test_zero_centered_backward_matches_reference(impl, dtype, rows, hidden):
    if impl == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    torch.manual_seed(0)
    native = NativeRMSNormOp()
    x_cpu = torch.randn(rows, hidden, dtype=torch.float32)
    w_cpu = torch.randn(hidden, dtype=torch.float32)
    dy_cpu = torch.randn(rows, hidden, dtype=torch.float32)

    x_ref = x_cpu.to(dtype).float().detach().requires_grad_(True)
    w_ref = w_cpu.to(dtype).float().detach().requires_grad_(True)
    dy_ref = dy_cpu.to(dtype).float()
    y_ref = native.forward_fp32(x_ref, w_ref, eps=_EPS, zero_centered=True)
    y_ref.backward(dy_ref)

    fn = rmsnorm_cuda if impl == "cuda" else rmsnorm_triton
    x_gpu = x_cpu.to("cuda", dtype=dtype).detach().requires_grad_(True)
    w_gpu = w_cpu.to("cuda", dtype=dtype).detach().requires_grad_(True)
    dy_gpu = dy_cpu.to("cuda", dtype=dtype)
    y_gpu = fn(x_gpu, w_gpu, eps=_EPS, zero_centered=True)
    y_gpu.backward(dy_gpu)

    atol, rtol = _dtype_tolerance(dtype)
    dw_scale = max(1.0, rows**0.5 / 4.0)
    torch.testing.assert_close(y_gpu.cpu().float(), y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_gpu.grad.cpu().float(), x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        w_gpu.grad.cpu().float(), w_ref.grad, atol=atol * dw_scale, rtol=rtol
    )


# ---------------------------------------------------------------------------
# Vectorized (128-bit) CUDA fast path: correctness vs the autograd reference,
# bitwise batch invariance, and (below) bitwise equality with the scalar path.
# ---------------------------------------------------------------------------
@requires_cuda_rmsnorm
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows, hidden", [(32, 512), (64, _HIDDEN)])
def test_zero_centered_vectorized_path(dtype, rows, hidden):
    torch.manual_seed(7)
    native = NativeRMSNormOp()
    x_cpu = torch.randn(rows, hidden, dtype=torch.float32)
    w_cpu = torch.randn(hidden, dtype=torch.float32)
    dy_cpu = torch.randn(rows, hidden, dtype=torch.float32)

    x_ref = x_cpu.to(dtype).float().requires_grad_(True)
    w_ref = w_cpu.to(dtype).float().requires_grad_(True)
    dy_ref = dy_cpu.to(dtype).float()
    y_ref = native.forward_fp32(x_ref, w_ref, eps=_EPS, zero_centered=True)
    y_ref.backward(dy_ref)

    x_gpu = x_cpu.to("cuda", dtype=dtype).detach().requires_grad_(True)
    w_gpu = w_cpu.to("cuda", dtype=dtype).detach().requires_grad_(True)
    dy_gpu = dy_cpu.to("cuda", dtype=dtype)
    y = rmsnorm_cuda(x_gpu, w_gpu, eps=_EPS, zero_centered=True, vectorized=True)
    y.backward(dy_gpu)

    atol, rtol = _dtype_tolerance(dtype)
    dw_scale = max(1.0, rows**0.5 / 4.0)
    torch.testing.assert_close(y.cpu().float(), y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_gpu.grad.cpu().float(), x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        w_gpu.grad.cpu().float(), w_ref.grad, atol=atol * dw_scale, rtol=rtol
    )

    # Bitwise batch invariance: a row's output must not depend on batch size.
    xd = x_gpu.detach()
    wd = w_gpu.detach()
    full = rmsnorm_cuda(xd, wd, eps=_EPS, zero_centered=True, vectorized=True)
    single = rmsnorm_cuda(xd[3:5], wd, eps=_EPS, zero_centered=True, vectorized=True)
    assert torch.equal(full[3:5], single)


# ---------------------------------------------------------------------------
# Forward / dX / dW bitwise batch invariance.
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_zero_centered_forward_batch_invariance_bitwise(impl):
    if impl == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    torch.manual_seed(1)
    fn = rmsnorm_cuda if impl == "cuda" else rmsnorm_triton
    x = torch.randn(32, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(_HIDDEN, device="cuda", dtype=torch.bfloat16)

    full = fn(x, w, eps=_EPS, zero_centered=True)
    single = fn(x[3:5], w, eps=_EPS, zero_centered=True)
    assert torch.equal(full[3:5], single)


@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_zero_centered_forward_padding_invariance_bitwise(impl):
    if impl == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    torch.manual_seed(2)
    fn = rmsnorm_cuda if impl == "cuda" else rmsnorm_triton
    x = torch.randn(8, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(_HIDDEN, device="cuda", dtype=torch.bfloat16)

    padded = torch.cat([x, torch.randn(24, _HIDDEN, device="cuda", dtype=torch.bfloat16)])
    full = fn(padded, w, eps=_EPS, zero_centered=True)
    assert torch.equal(full[:8], fn(x, w, eps=_EPS, zero_centered=True))


@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_zero_centered_backward_dx_batch_invariance_bitwise(impl):
    if impl == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    torch.manual_seed(3)
    fn = rmsnorm_cuda if impl == "cuda" else rmsnorm_triton
    w_full = torch.randn(_HIDDEN, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    x_full = torch.randn(32, _HIDDEN, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    dy_full = torch.randn(32, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    fn(x_full, w_full, eps=_EPS, zero_centered=True).backward(dy_full)
    grad_x_full_sliced = x_full.grad[3:5].clone()

    # Same weights and same rows as the full batch, with the matching upstream
    # gradient slice, so dx must be bitwise identical.
    w_slice = w_full.detach().clone().requires_grad_(True)
    x_slice = x_full[3:5].detach().clone().requires_grad_(True)
    fn(x_slice, w_slice, eps=_EPS, zero_centered=True).backward(dy_full[3:5])

    assert torch.equal(x_slice.grad, grad_x_full_sliced)


@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_zero_centered_dw_reduction_deterministic(impl):
    if impl == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    torch.manual_seed(4)
    fn = rmsnorm_cuda if impl == "cuda" else rmsnorm_triton
    x = torch.randn(64, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(_HIDDEN, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(64, _HIDDEN, device="cuda", dtype=torch.bfloat16)

    _, _, dw0 = _run_forward_backward(fn, x, w, dy)
    for _ in range(5):
        _, _, dw = _run_forward_backward(fn, x, w, dy)
        assert torch.equal(dw0, dw)


# ---------------------------------------------------------------------------
# Cast point: ``(1 + w)`` is added in FP32, not in the stored dtype.
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("impl", ["cuda", "cuda_vec", "triton"])
def test_zero_centered_cast_point_is_fp32(impl):
    if impl.startswith("cuda") and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is unavailable")
    if impl == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")
    # w = 2**-9 is exact in BF16. In FP32, 1 + 2**-9 == 1.001953125 exactly; in
    # BF16 the same add rounds to 1.0, so a BF16 (1 + w) would disagree with the
    # FP32 cast point the kernel must freeze. weight must be x dtype or FP32, so
    # both are BF16; filling every column with w = 2**-9 makes the BF16-add
    # variant differ after the BF16 output rounding.
    torch.manual_seed(5)
    hidden = 128
    x = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.full((hidden,), 2.0**-9, device="cuda", dtype=torch.bfloat16)

    if impl == "cuda":
        y, rstd = _C.rmsnorm_forward(x, w, _EPS, 1.0)
    elif impl == "cuda_vec":
        y, rstd = _C.rmsnorm_forward_staged(x, w, _EPS, 1.0)
    else:
        y, rstd = rmsnorm_triton_forward_with_rstd(x, w, _EPS, zero_centered=True)
    # Reference using the kernel's own rstd (no reduction-order effect), with
    # (1 + w) computed in FP32.
    r = rstd.reshape(rstd.shape[0], 1)
    ref_fp32 = ((x.float() * r) * (1.0 + w.float())).to(torch.bfloat16)
    # If the (1 + w) add were rounded back to BF16, w = 2**-9 would vanish.
    bf16_offset = (1.0 + w.float()).to(torch.bfloat16).float()
    ref_bf16_add = ((x.float() * r) * bf16_offset).to(torch.bfloat16)
    assert not torch.equal(_bits(ref_fp32), _bits(ref_bf16_add))
    assert torch.equal(_bits(y), _bits(ref_fp32))


# ---------------------------------------------------------------------------
# Canonical dW: chunk-boundary and reordering invariance (logical-key fold).
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("family", ["cuda", "triton"])
def test_canonical_zero_centered_chunk_boundary_invariance(family):
    if family == "cuda" and not _HAS_CUDA_RMSNORM:
        pytest.skip("CUDA RMSNorm extension is not available")
    if family == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not available")

    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
    from rl_engine.ops.norm.canonical_rmsnorm import canonical_cuda_rmsnorm, canonical_row_rmsnorm

    device = torch.device("cuda")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(20260812)

    rows, hidden = 140, _HIDDEN
    weight = torch.randn(hidden, generator=generator, device=device, dtype=dtype)
    x_all = torch.randn(rows, hidden, generator=generator, device=device, dtype=dtype)
    upstream = torch.randn(rows, hidden, generator=generator, device=device, dtype=dtype)
    # Non-monotonic relative to physical row order so an implementation that
    # ignores logical_keys and folds in row order produces different bits.
    row_ids = torch.arange(rows, device=device)
    keys = torch.stack((row_ids % 20, row_ids // 20), dim=-1)
    # Masked rows carry finite garbage (including nonzero upstream) but must
    # never contribute to dW.
    keys[19::20] = -1

    canonical_fn = canonical_cuda_rmsnorm if family == "cuda" else canonical_row_rmsnorm

    def run(partitions):
        parameter = weight.detach().clone().requires_grad_()
        output_by_row = torch.empty_like(x_all)
        dx_by_row = torch.empty_like(x_all)
        outputs, gradients, inputs = [], [], []
        with canonical_backward_session() as session:
            for selection in partitions:
                logical_keys = keys.index_select(0, selection)
                x = x_all.index_select(0, selection).clone().requires_grad_(True)
                kwargs = {
                    "eps": _EPS,
                    "logical_keys": logical_keys,
                    "parameter_id": "norm.0",
                    "zero_centered": True,
                }
                if family == "triton":
                    kwargs["forward_op"] = None
                y = canonical_fn(x, parameter, **kwargs)
                y.retain_grad()
                outputs.append(y)
                gradients.append(upstream.index_select(0, selection))
                inputs.append((selection, x))
                output_by_row[selection] = y.detach()
            torch.autograd.backward(outputs, gradients)
            session.validate_complete()
        for selection, x in inputs:
            dx_by_row[selection] = x.grad
        return output_by_row.cpu(), dx_by_row.cpu(), parameter.grad.cpu()

    indices = torch.arange(rows, device=device)
    expected = run([indices])

    # Independent dW that excludes the masked logical keys: a session that
    # failed to filter negative keys would include the nonzero masked rows and
    # diverge from this reduction. The family-specific forward matches the
    # canonical op's own rstd source (canonical_cuda_rmsnorm uses the scalar
    # `_C.rmsnorm_forward(...)` (strict scalar binding); canonical_row_rmsnorm uses the
    # Triton forward), and both reduce the per-row contributions in the same
    # ascending-row left fold as `reduce_rows_fp32`.
    valid_rows = torch.nonzero(keys[:, 0] >= 0, as_tuple=False).squeeze(-1)
    ordered_valid = valid_rows[torch.argsort(keys[valid_rows, 1], stable=True)]
    ordered_valid = ordered_valid[torch.argsort(keys[ordered_valid, 0], stable=True)]
    x_valid = x_all.index_select(0, ordered_valid).contiguous()
    dy_valid = upstream.index_select(0, ordered_valid).contiguous()
    if family == "cuda":
        _, rstd_valid = _C.rmsnorm_forward(
            x_valid, weight.contiguous(), _EPS, 1.0
        )
    else:
        _, rstd_valid = rmsnorm_triton_forward_with_rstd(
            x_valid, weight.contiguous(), _EPS, zero_centered=True
        )
    rows_valid = rmsnorm_dweight_rows_fp32(x_valid, dy_valid, rstd=rstd_valid)
    dw_reference = reduce_rows_fp32(rows_valid).to(weight.dtype)
    assert torch.equal(
        expected[2].view(torch.int16), dw_reference.cpu().view(torch.int16)
    )
    variants = (
        list(indices.split(7)),
        list(reversed(indices.split(7))),
        list(torch.randperm(rows, generator=torch.Generator().manual_seed(7)).to(device).split(11)),
    )
    for partitions in variants:
        actual = run(partitions)
        for name, lhs, rhs in zip(
            ("output", "dx", "norm.0.dw"), expected, actual, strict=True
        ):
            assert torch.equal(lhs.view(torch.int16), rhs.view(torch.int16)), name


@requires_cuda_rmsnorm
def test_vectorized_path_rejects_misaligned_views():
    # A contiguous view with a 4-byte storage offset is not 16-byte aligned;
    # the 128-bit path must reject it instead of issuing a misaligned load.
    base = torch.randn(1 + 8 * 64, device="cuda", dtype=torch.float32)
    x_misaligned = base[1:].view(8, 64)
    x_aligned = torch.randn(8, 64, device="cuda", dtype=torch.float32)
    weight = torch.randn(64, device="cuda", dtype=torch.float32)

    with pytest.raises(RuntimeError, match="16-byte aligned"):
        rmsnorm_cuda(x_misaligned, weight, eps=_EPS, zero_centered=True, vectorized=True)

    _, rstd = _C.rmsnorm_forward(x_aligned, weight, _EPS, 1.0)
    dy_aligned = torch.randn(8, 64, device="cuda", dtype=torch.float32)
    dy_misaligned = base[1:].view(8, 64)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        _C.rmsnorm_backward_dx_staged(
            dy_misaligned, x_aligned, weight, rstd, 1.0
        )
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        _C.rmsnorm_backward_dx_staged(
            dy_aligned, x_misaligned, weight, rstd, 1.0
        )
    with pytest.raises(RuntimeError, match="H divisible by"):
        _C.rmsnorm_forward_staged(
            torch.randn(8, 21, device="cuda", dtype=torch.float32),
            torch.randn(21, device="cuda", dtype=torch.float32),
            _EPS,
            0.0,
        )


def test_canonical_ascend_rejects_zero_centered():
    from rl_engine.ops.norm.canonical_rmsnorm import canonical_ascend_rmsnorm

    x = torch.randn(2, 8)
    weight = torch.randn(8)
    with pytest.raises(NotImplementedError, match="zero_centered"):
        canonical_ascend_rmsnorm(
            x,
            weight,
            eps=_EPS,
            logical_keys=torch.zeros((2, 2), dtype=torch.long),
            parameter_id="norm.0",
            zero_centered=True,
        )


# ---------------------------------------------------------------------------
# Bit-exact fast paths: fused dW and single-pass kernels.
# ---------------------------------------------------------------------------
@requires_cuda_rmsnorm
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_dw_matches_reference_left_fold_bitwise(dtype):
    if not (_EXT_AVAILABLE and hasattr(_C, "rmsnorm_backward_dw_fused")):
        pytest.skip("fused dW kernel is unavailable")

    torch.manual_seed(6)
    rows, hidden = 137, 128  # rows not a multiple of the 32-row unroll
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    weight = torch.randn(hidden, device="cuda", dtype=dtype)
    dy = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    mask = torch.rand(rows, device="cuda") > 0.25
    _, rstd = _C.rmsnorm_forward(x, weight, _EPS, 1.0)

    fused = _C.rmsnorm_backward_dw_fused(dy, x, rstd, mask)
    rows_fp32 = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
    rows_fp32 = rows_fp32 * mask.to(dtype=rows_fp32.dtype).unsqueeze(-1)
    reference = reduce_rows_fp32(rows_fp32)
    assert torch.equal(fused.view(torch.int32), reference.view(torch.int32))

    # IEEE propagation: an inactive row with a non-finite contribution
    # contributes NaN instead of being skipped.
    dy_nf = dy.clone()
    dy_nf[~mask, 0] = float("inf")
    fused_nf = _C.rmsnorm_backward_dw_fused(dy_nf, x, rstd, mask)
    rows_nf = rmsnorm_dweight_rows_fp32(x, dy_nf, rstd=rstd)
    rows_nf = rows_nf * mask.to(dtype=rows_nf.dtype).unsqueeze(-1)
    reference_nf = reduce_rows_fp32(rows_nf)
    assert torch.isnan(fused_nf[0]) and torch.isnan(reference_nf[0])
    assert torch.equal(fused_nf[1:].view(torch.int32), reference_nf[1:].view(torch.int32))


@requires_cuda_rmsnorm
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vectorized", [False, True])
def test_backward_dw_matches_reference_left_fold_with_mask(dtype, vectorized):
    torch.manual_seed(7)
    rows, hidden = 40, 128
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(hidden, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    mask = torch.ones(rows, device="cuda", dtype=torch.bool)
    mask[::5] = False

    y = rmsnorm_cuda(x, weight, eps=_EPS, mask=mask, zero_centered=True, vectorized=vectorized)
    y.backward(dy)

    _, rstd = _cuda_forward(
        x.detach(), weight.detach(), _EPS, 1.0, vectorized
    )
    rows_fp32 = rmsnorm_dweight_rows_fp32(x.detach(), dy, rstd=rstd)
    rows_fp32 = rows_fp32 * mask.to(dtype=rows_fp32.dtype).unsqueeze(-1)
    reference_dw = reduce_rows_fp32(rows_fp32).to(weight.dtype)
    assert torch.equal(weight.grad.view(torch.int16), reference_dw.view(torch.int16))


@requires_cuda_rmsnorm
def test_vectorized_empty_batch_is_noop():
    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    dy = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    for vectorized in (False, True):
        y, rstd = _cuda_forward(x, w, _EPS, 1.0, vectorized)
        assert y.shape == (0, 128) and rstd.shape == (0,)
        dx = _cuda_backward_dx(dy, x, w, rstd, 1.0, vectorized)
        assert dx.shape == (0, 128)


@requires_cuda_rmsnorm
def test_fused_dw_fallback_paths_bitwise():
    if not (_EXT_AVAILABLE and hasattr(_C, "rmsnorm_backward_dw_fused")):
        pytest.skip("fused dW kernel is unavailable")
    torch.manual_seed(9)

    # (a) H not divisible by VEC (BF16 VEC=8: 20 % 8 != 0; FP32 VEC=4: 21 % 4 != 0)
    # -> scalar fused kernel.
    for dtype in (torch.bfloat16, torch.float32):
        rows = 33
        hidden = 20 if dtype is torch.bfloat16 else 21
        x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
        dy = torch.randn(rows, hidden, device="cuda", dtype=dtype)
        w = torch.randn(hidden, device="cuda", dtype=dtype)
        mask = torch.ones(rows, device="cuda", dtype=torch.bool)
        mask[::7] = False
        _, rstd = _C.rmsnorm_forward(x, w, _EPS, 1.0)
        fused = _C.rmsnorm_backward_dw_fused(dy, x, rstd, mask)
        rows_fp32 = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
        rows_fp32 = rows_fp32 * mask.to(dtype=rows_fp32.dtype).unsqueeze(-1)
        reference = reduce_rows_fp32(rows_fp32)
        assert torch.equal(fused.view(torch.int32), reference.view(torch.int32))

    # (b) H divisible by VEC but misaligned x base pointer -> scalar fused kernel.
    rows, hidden = 40, 64
    base = torch.randn(rows * hidden + 1, device="cuda", dtype=torch.bfloat16)
    x = base[1:].view(rows, hidden)
    assert x.data_ptr() % 16 != 0
    dy = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(rows, device="cuda", dtype=torch.bool)
    mask[::5] = False
    _, rstd = _C.rmsnorm_forward(x, w, _EPS, 1.0)
    fused = _C.rmsnorm_backward_dw_fused(dy, x, rstd, mask)
    rows_fp32 = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
    rows_fp32 = rows_fp32 * mask.to(dtype=rows_fp32.dtype).unsqueeze(-1)
    reference = reduce_rows_fp32(rows_fp32)
    assert torch.equal(fused.view(torch.int32), reference.view(torch.int32))


# ---------------------------------------------------------------------------
# Supported dtype pairs (same as test-qwennext #467): x is float32/float16/
# bfloat16 and weight is x's dtype or float32; y / dx follow x's dtype, and dy
# must match x's dtype.
# ---------------------------------------------------------------------------
@requires_cuda_rmsnorm
@pytest.mark.parametrize(
    "x_dtype,w_dtype",
    [
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
    ],
)
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("vectorized", [False, True])
def test_mixed_x_weight_dtypes_forward_bit_exact(x_dtype, w_dtype, zero_centered, vectorized):
    torch.manual_seed(31)
    rows, hidden = 17, 128
    x = torch.randn(rows, hidden, dtype=torch.float32).to("cuda", dtype=x_dtype)
    weight = torch.randn(hidden, dtype=torch.float32).to("cuda", dtype=w_dtype)
    y, rstd = _cuda_forward(
        x,
        weight,
        _EPS,
        1.0 if zero_centered else 0.0,
        vectorized,
    )
    w_eff = 1.0 + weight.float() if zero_centered else weight.float()
    ref = ((x.float() * rstd.unsqueeze(-1)) * w_eff).to(x_dtype)
    assert torch.equal(_bits(y), _bits(ref))


@requires_cuda_rmsnorm
@pytest.mark.parametrize(
    "x_dtype,w_dtype",
    [
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
    ],
)
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("vectorized", [False, True])
def test_mixed_x_weight_dtypes_backward_matches_reference(
    x_dtype, w_dtype, zero_centered, vectorized
):
    torch.manual_seed(32)
    rows, hidden = 16, 128
    native = NativeRMSNormOp()
    x_cpu = torch.randn(rows, hidden, dtype=torch.float32)
    w_cpu = torch.randn(hidden, dtype=torch.float32)
    dy_cpu = torch.randn(rows, hidden, dtype=torch.float32)

    x_ref = x_cpu.to(x_dtype).float().detach().requires_grad_(True)
    w_ref = w_cpu.to(w_dtype).float().detach().requires_grad_(True)
    dy_ref = dy_cpu.to(x_dtype).float()
    y_ref = native.forward_fp32(x_ref, w_ref, eps=_EPS, zero_centered=zero_centered)
    y_ref.backward(dy_ref)

    x_gpu = x_cpu.to("cuda", dtype=x_dtype).detach().requires_grad_(True)
    w_gpu = w_cpu.to("cuda", dtype=w_dtype).detach().requires_grad_(True)
    dy_gpu = dy_cpu.to("cuda", dtype=x_dtype)
    y_gpu = rmsnorm_cuda(
        x_gpu, w_gpu, eps=_EPS, zero_centered=zero_centered, vectorized=vectorized
    )
    y_gpu.backward(dy_gpu)

    atol_x, rtol_x = _dtype_tolerance(x_dtype)
    atol_w, rtol_w = _dtype_tolerance(w_dtype)
    dw_scale = max(1.0, rows**0.5 / 4.0)
    torch.testing.assert_close(y_gpu.cpu().float(), y_ref, atol=atol_x, rtol=rtol_x)
    torch.testing.assert_close(x_gpu.grad.cpu().float(), x_ref.grad, atol=atol_x, rtol=rtol_x)
    torch.testing.assert_close(
        w_gpu.grad.cpu().float(), w_ref.grad, atol=atol_w * dw_scale, rtol=rtol_w
    )


@requires_cuda_rmsnorm
def test_rmsnorm_backward_rejects_mismatched_dtypes():
    rows, hidden = 8, 64
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hidden, device="cuda", dtype=torch.float32)
    _, rstd = _C.rmsnorm_forward(x, w, _EPS, 0.0)
    dy_bad = torch.randn(rows, hidden, device="cuda", dtype=torch.float32)
    mask = torch.ones(rows, device="cuda", dtype=torch.bool)
    with pytest.raises(RuntimeError, match="same dtype"):
        _C.rmsnorm_backward_dx(dy_bad, x, w, rstd, 0.0)
    with pytest.raises(RuntimeError, match="same dtype"):
        _C.rmsnorm_backward_dw(dy_bad, x, rstd, mask)
    if _EXT_AVAILABLE and hasattr(_C, "rmsnorm_backward_dw_fused"):
        with pytest.raises(RuntimeError, match="same dtype"):
            _C.rmsnorm_backward_dw_fused(dy_bad, x, rstd, mask)
    # float32 x only accepts float32 weight (test-qwennext #467 contract).
    with pytest.raises(RuntimeError, match="weight must have x dtype or float32"):
        _C.rmsnorm_forward(
            torch.randn(rows, hidden, device="cuda", dtype=torch.float32),
            torch.randn(hidden, device="cuda", dtype=torch.bfloat16),
            _EPS,
            0.0,
        )


def test_require_cuda_rmsnorm_rejects_stale_api_version(monkeypatch):
    import rl_engine.backends.cuda.norm.rmsnorm as rmsnorm_mod

    class _StaleC:
        rmsnorm_forward = staticmethod(lambda *a, **kw: None)
        rmsnorm_backward_dx = staticmethod(lambda *a, **kw: None)
        rmsnorm_api_version = 1

    monkeypatch.setattr(rmsnorm_mod, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(rmsnorm_mod, "_C", _StaleC())
    with pytest.raises(RuntimeError, match="API version 2"):
        rmsnorm_mod._require_cuda_rmsnorm()


# ---------------------------------------------------------------------------
# Bit-exactness of the vectorized path, large-T tiled dW, and API v2
# (weight_offset).
# ---------------------------------------------------------------------------
@requires_cuda_rmsnorm
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows, hidden", [(32, 512), (64, 5120), (17, 136)])
@pytest.mark.parametrize("zero_centered", [False, True])
def test_vectorized_matches_scalar_bitwise(dtype, rows, hidden, zero_centered):
    torch.manual_seed(41)
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    w = torch.randn(hidden, device="cuda", dtype=dtype)
    dy = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    mask = torch.ones(rows, device="cuda", dtype=torch.bool)
    mask[::5] = False
    w_off = 1.0 if zero_centered else 0.0
    # The default binding is the strict scalar kernel; vectorized=True uses the
    # explicit staged bindings. Both must produce identical bits.
    y_s, rstd_s = _cuda_forward(x, w, _EPS, w_off, vectorized=False)
    y_v, rstd_v = _cuda_forward(x, w, _EPS, w_off, vectorized=True)
    assert torch.equal(_bits(y_s), _bits(y_v))
    assert torch.equal(_bits(rstd_s), _bits(rstd_v))
    dx_s = _cuda_backward_dx(dy, x, w, rstd_s, w_off, vectorized=False)
    dx_v = _cuda_backward_dx(dy, x, w, rstd_v, w_off, vectorized=True)
    assert torch.equal(_bits(dx_s), _bits(dx_v))
    if _EXT_AVAILABLE and hasattr(_C, "rmsnorm_backward_dw_fused"):
        dw_s = _C.rmsnorm_backward_dw_fused(dy, x, rstd_s, mask)
        dw_v = _C.rmsnorm_backward_dw_fused(dy, x, rstd_v, mask)
        assert torch.equal(_bits(dw_s), _bits(dw_v))


@requires_cuda_rmsnorm
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hidden", [5120, 136])
def test_fused_dw_large_t_bitwise_matches_reference(dtype, hidden):
    if not (_EXT_AVAILABLE and hasattr(_C, "rmsnorm_backward_dw_fused")):
        pytest.skip("fused dW kernel is unavailable")
    torch.manual_seed(43)
    rows = 1000
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    w = torch.randn(hidden, device="cuda", dtype=dtype)
    dy = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    mask = torch.rand(rows, device="cuda") > 0.3
    _, rstd = _C.rmsnorm_forward(x, w, _EPS, 0.0)
    fused = _C.rmsnorm_backward_dw_fused(dy, x, rstd, mask)
    rows_fp32 = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
    rows_fp32 = rows_fp32 * mask.to(dtype=rows_fp32.dtype).unsqueeze(-1)
    reference = reduce_rows_fp32(rows_fp32)
    assert torch.equal(_bits(fused), _bits(reference))


@requires_cuda_rmsnorm
@pytest.mark.parametrize("weight_offset", [0.0, 1.0, -0.5])
def test_weight_offset_api_v2(weight_offset):
    assert _C.rmsnorm_api_version == 2
    torch.manual_seed(44)
    rows, hidden = 8, 128
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.float32)
    w = torch.randn(hidden, device="cuda", dtype=torch.float32)
    y, rstd = _C.rmsnorm_forward(x, w, _EPS, weight_offset)
    ref = (x.float() * rstd.unsqueeze(-1)) * (w.float() + weight_offset)
    assert torch.equal(_bits(y), _bits(ref))
