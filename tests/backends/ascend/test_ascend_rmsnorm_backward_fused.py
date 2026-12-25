# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm / QK-Norm Ascend C forward+backward: task-card 02 validation.

Target model dimensions (task card 02): text hidden ``H=2048``, QK-Norm
``head_dim=256``, BF16 execution, ``eps=1e-6``. Shapes ``T=1, 7, 128`` are the
card's required batch sweep; larger/multi-tile hidden sizes are kept as
supplementary tiling coverage.

The suite covers the repository's four judgments separately:

- ``forward_accuracy`` / ``gradient_accuracy``: candidate vs an independent
  float64 reference, at the contract tolerances resolved for
  ``op_class=reduction`` (fp32 ``atol=rtol=1e-4``; bf16 forward
  ``atol=0.05, rtol=0.02``, bf16 gradient ``atol=0.1, rtol=0.02``). fp16 is
  optional in the contract and is reported separately.
- ``forward_invariance`` / ``gradient_invariance``: the same logical row in
  different batch/chunk/position layouts must match on raw bits
  (``mismatch_count == 0``); the tests compute and assert that count rather
  than relying on ``allclose``.

The fused kernel is reached through the production wrapper
(``_rms_norm_backward_rows`` / ``_rms_norm_backward``); dx and the portable
FP32 contribution rows are asserted raw-bit identical, and the device fold is
asserted bitwise equal to ``reduce_rows_fp32(rows)``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance

try:  # torch_npu registers the npu device on import
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except ImportError:  # pragma: no cover - CPU-only hosts
    _HAS_NPU = False

pytestmark = pytest.mark.skipif(not _HAS_NPU, reason="NPU is unavailable")

if _HAS_NPU:
    from rl_engine.backends.ascend.norm import rmsnorm as ascend_rms
    from rl_engine.backends.ascend.norm.rmsnorm import (
        RMSNormAscendOp,
        _fixed_rstd,
        _rms_norm_backward,
        _rms_norm_backward_rows,
    )

_EPS = 1e-6  # task card 02
_CONTRACT = load_contract()


def _contract_tolerance(judgment: str, dtype: torch.dtype) -> tuple[float, float]:
    """Resolve the reduction tolerance through the shared contract resolver."""
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class="reduction", dtype=dtype)
    expected_status = "optional" if dtype is torch.float16 else "applicable"
    assert spec.status == expected_status, spec
    assert spec.mode == "tolerance", spec
    return spec.atol, spec.rtol


# Task card 02 target dimensions: text hidden 2048 and QK-Norm head_dim 256.
_TARGET_SHAPES = (
    (1, 2048),
    (7, 2048),
    (128, 2048),
    (1, 256),
    (7, 256),
    (128, 256),
)
# Supplementary tiling / unaligned coverage.
_EXTRA_SHAPES = (
    (140, 5120),  # multi-tile hidden
    (33, 12288),  # three-tile hidden
    (137, 4095),  # unaligned hidden tail
    (33, 100),  # small unaligned hidden
)


def _make_inputs(rows: int, hidden: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    x_cpu = torch.randn(rows, hidden, generator=gen)
    w_cpu = torch.randn(hidden, generator=gen)
    dy_cpu = torch.randn(rows, hidden, generator=gen)
    return x_cpu, w_cpu, dy_cpu


def _reference_forward(x_cpu: torch.Tensor, w_cpu: torch.Tensor, eps: float = _EPS):
    """Independent float64 RMSNorm definition."""
    x_ref = x_cpu.double()
    w_ref = w_cpu.double()
    return x_ref * torch.rsqrt(x_ref.square().mean(-1, keepdim=True) + eps) * w_ref


def _reference_backward(
    x_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    dy_cpu: torch.Tensor,
    eps: float = _EPS,
):
    """Independent float64 autograd of the RMSNorm definition."""
    x_ref = x_cpu.double().requires_grad_()
    w_ref = w_cpu.double().requires_grad_()
    y_ref = x_ref * torch.rsqrt(x_ref.square().mean(-1, keepdim=True) + eps) * w_ref
    return torch.autograd.grad(y_ref, (x_ref, w_ref), dy_cpu.double())


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int32 if tensor.dtype == torch.float32 else torch.int16)


def _mismatch(lhs: torch.Tensor, rhs: torch.Tensor) -> int:
    return int((_bits(lhs) != _bits(rhs)).sum().item())


def _max_abs_rel(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    diff = (actual.float() - expected.float()).abs()
    scale = expected.float().abs().clamp_min(torch.finfo(torch.float32).tiny)
    return float(diff.max().item()), float((diff / scale).max().item())


@pytest.fixture(autouse=True)
def _require_fused_ops():
    """Fail loudly instead of silently exercising a fallback path."""
    ext = ascend_rms._npu_ext()
    assert ext is not None, (
        "Ascend extension is unavailable; build it with "
        "KERNEL_ALIGN_FORCE_ASCEND=1 before running the fused tests"
    )
    for name in (
        "rmsnorm_ascend_forward_fused",
        "rmsnorm_ascend_backward_fused",
        "rmsnorm_ascend_backward",
    ):
        assert hasattr(ext, name), f"{name} is not compiled into the extension"


@pytest.mark.parametrize(("rows", "hidden"), _TARGET_SHAPES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_forward_accuracy_matches_float64(rows, hidden, dtype):
    """forward_accuracy: output vs the independent float64 definition."""
    atol, rtol = _contract_tolerance("forward_accuracy", dtype)
    x_cpu, w_cpu, _ = _make_inputs(rows, hidden, seed=rows * 3 + hidden)
    x_cpu = x_cpu.to(dtype).float()
    w_cpu = w_cpu.to(dtype).float()
    expected = _reference_forward(x_cpu, w_cpu)

    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    y = RMSNormAscendOp()(x, weight, eps=_EPS)

    actual = y.float().cpu()
    max_abs, max_rel = _max_abs_rel(actual, expected)
    assert max_abs <= atol + rtol * float(expected.abs().max()), (max_abs, max_rel)
    torch.testing.assert_close(actual, expected.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("hidden", (32, 64, 128, 256, 512, 1024, 2048))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("rows", (1, 7, 17))
def test_forward_fused_rstd_and_output_match_reference_bitwise(hidden, dtype, rows):
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp, shape_invariant_rstd

    assert ascend_rms._fused_rstd_supported(hidden)
    torch.manual_seed(rows * 1000 + hidden)
    x_cpu = torch.randn(rows, hidden)
    w_cpu = torch.randn(hidden)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)

    y, rstd = ascend_rms._npu_ext().rmsnorm_ascend_forward_fused(x, weight, _EPS)
    rstd_ref = shape_invariant_rstd(x.float(), _EPS)
    y_ref = NativeRMSNormOp()(x, weight, eps=_EPS)

    assert _mismatch(rstd.cpu(), rstd_ref.cpu()) == 0
    assert _mismatch(y.cpu(), y_ref.cpu()) == 0


@pytest.mark.parametrize("hidden", (32, 64, 128, 256, 512, 1024, 2048))
def test_forward_fused_empty_rows(hidden):
    """rows=0 returns empty y/rstd without touching the rstd storage."""
    ext = ascend_rms._npu_ext()
    x = torch.empty(0, hidden, device="npu")
    weight = torch.randn(hidden, device="npu")
    y, rstd = ext.rmsnorm_ascend_forward_fused(x, weight, _EPS)
    assert y.shape == (0, hidden) and y.dtype == x.dtype
    assert rstd.shape == (0,) and rstd.dtype == torch.float32
    y_wrap = RMSNormAscendOp()(x, weight, eps=_EPS)
    assert y_wrap.shape == (0, hidden)


@pytest.mark.parametrize(("rows", "hidden"), _TARGET_SHAPES + _EXTRA_SHAPES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("seed", (0, 1))
def test_backward_accuracy_matches_float64(rows, hidden, dtype, seed):
    """gradient_accuracy: dX and dWeight vs the independent float64 VJP."""
    atol, rtol = _contract_tolerance("gradient_accuracy", dtype)
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed)
    # The op consumes dtype-quantized inputs, so the reference must too.
    x_cpu = x_cpu.to(dtype).float()
    w_cpu = w_cpu.to(dtype).float()
    dy_cpu = dy_cpu.to(dtype).float()
    dx_ref, dw_ref = _reference_backward(x_cpu, w_cpu, dy_cpu)

    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)
    dx, dw = _rms_norm_backward(x, weight, rstd, dy)

    torch.testing.assert_close(dx.float().cpu(), dx_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dw.float().cpu(), dw_ref.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_backward_zero_and_large_finite_values(dtype):
    """Card 02: zero rows and small/large finite values stay accurate."""
    rows, hidden = 8, 2048
    atol, rtol = _contract_tolerance("gradient_accuracy", dtype)
    gen = torch.Generator().manual_seed(20261206)
    x_cpu = torch.randn(rows, hidden, generator=gen)
    x_cpu[0].zero_()
    x_cpu[1, 0] = 1.0e4
    x_cpu[1, -1] = -1.0e4
    x_cpu[2].fill_(1.0e-4)
    x_cpu[3].fill_(-1.0e4)
    w_cpu = torch.randn(hidden, generator=gen)
    dy_cpu = torch.randn(rows, hidden, generator=gen)
    x_cpu = x_cpu.to(dtype).float()
    w_cpu = w_cpu.to(dtype).float()
    dy_cpu = dy_cpu.to(dtype).float()
    dx_ref, dw_ref = _reference_backward(x_cpu, w_cpu, dy_cpu)

    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    dx, dw = _rms_norm_backward(x, weight, _fixed_rstd(x.float(), _EPS), dy)

    torch.testing.assert_close(dx.float().cpu(), dx_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dw.float().cpu(), dw_ref.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("hidden", (2048, 256))
def test_backward_noncontiguous_inputs(hidden):
    """Card 02: applicable non-contiguous layouts produce the same bits."""
    rows = 128
    gen = torch.Generator().manual_seed(77)
    x_base = torch.randn(rows, hidden * 2, generator=gen).to("npu", torch.bfloat16)
    dy_base = torch.randn(rows, hidden * 2, generator=gen).to("npu", torch.bfloat16)
    weight = torch.randn(hidden, generator=gen).to("npu", torch.bfloat16)
    x = x_base[:, ::2]
    dy = dy_base[:, ::2]
    assert not x.is_contiguous() and not dy.is_contiguous()

    dx_nc, dw_nc = _rms_norm_backward(x, weight, _fixed_rstd(x.contiguous().float(), _EPS), dy)
    dx_c, dw_c = _rms_norm_backward(
        x.contiguous(), weight, _fixed_rstd(x.contiguous().float(), _EPS), dy.contiguous()
    )
    assert _mismatch(dx_nc, dx_c) == 0
    assert _mismatch(dw_nc, dw_c) == 0


@pytest.mark.parametrize("hidden", (2048, 256))
@pytest.mark.parametrize("eps", (1e-6, 1e-5, 1e-8))
def test_backward_epsilon_sweep(hidden, eps):
    """Card 02: the saved rstd must carry the requested eps."""
    x_cpu, w_cpu, dy_cpu = _make_inputs(83, hidden, seed=hidden + 7)
    dx_ref, dw_ref = _reference_backward(x_cpu, w_cpu, dy_cpu, eps=eps)

    x = x_cpu.to("npu")
    weight = w_cpu.to("npu")
    dy = dy_cpu.to("npu")
    rstd = _fixed_rstd(x, eps)
    _, fused_rstd = ascend_rms._npu_ext().rmsnorm_ascend_forward_fused(x, weight, eps)
    assert _mismatch(fused_rstd.cpu(), rstd.cpu()) == 0
    dx, dw = _rms_norm_backward(x, weight, fused_rstd, dy)

    atol, rtol = _contract_tolerance("gradient_accuracy", torch.float32)
    torch.testing.assert_close(dx.cpu(), dx_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dw.cpu(), dw_ref.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("hidden", (2048, 256))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_forward_bitwise_invariant_to_batch_layout(hidden, dtype):
    """forward_invariance: a row's output is layout-independent (raw bits)."""
    rows = 128
    x_cpu, w_cpu, _ = _make_inputs(rows, hidden, seed=rows + hidden)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    op = RMSNormAscendOp()

    y_full = op(x, weight, eps=_EPS)
    y_slice = op(x[:7].clone(), weight, eps=_EPS)
    y_single = op(x[13:14].clone(), weight, eps=_EPS)
    permutation = torch.randperm(rows).to("npu")
    y_perm = op(x[permutation].clone(), weight, eps=_EPS)

    assert _mismatch(y_full[:7], y_slice) == 0
    assert _mismatch(y_full[13:14], y_single) == 0
    assert _mismatch(y_perm[torch.argsort(permutation)], y_full) == 0


@pytest.mark.parametrize("hidden", (2048, 256))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_gradient_bitwise_invariant_to_chunking(hidden, dtype):
    """gradient_invariance: dX and dWeight across chunk/permutation layouts."""
    rows = 128
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=rows * 7 + hidden)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)

    dx_full, dw_full = _rms_norm_backward(x, weight, rstd, dy)

    # Chunked calls in a permuted order: every logical row must reproduce the
    # full-batch dx bit for bit, regardless of which chunk it came from.
    generator = torch.Generator().manual_seed(rows + hidden)
    permutation = torch.randperm(rows, generator=generator)
    offsets = [0, 1, 5, 16, 64, 127, rows]
    dx_chunked = torch.empty_like(dx_full)
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        if start == end:
            continue
        selection = permutation[start:end].to("npu")
        dx_chunk, _ = _rms_norm_backward_rows(
            x[selection].reshape(-1, hidden),
            weight,
            rstd[selection],
            dy[selection].reshape(-1, hidden),
        )
        dx_chunked[selection] = dx_chunk
    assert _mismatch(dx_chunked, dx_full) == 0

    # dgamma keeps the exact fp32 left fold of the per-row contributions in
    # row order; compare the production fold against that baseline bit for bit.
    _, rows_fp32 = _rms_norm_backward_rows(x, weight, rstd, dy)
    acc = torch.zeros((hidden,), device="npu", dtype=torch.float32)
    for index in range(rows):
        acc = acc + rows_fp32[index]
    assert _mismatch(dw_full, acc.to(weight.dtype)) == 0


@pytest.mark.parametrize("hidden", (2048, 256))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_gradient_parameter_accumulation_in_global_row_order(dtype, hidden):
    """gradient_invariance: chunked dWeight matches the full-batch fold."""
    rows = 128
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=rows * 5 + hidden)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)
    _, dw_full = _rms_norm_backward(x, weight, rstd, dy)

    generator = torch.Generator().manual_seed(rows * 3 + hidden)
    permutation = torch.randperm(rows, generator=generator)
    contributions = torch.empty((rows, hidden), device="npu", dtype=torch.float32)
    offsets = [0, 7, 64, rows]
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        selection = permutation[start:end].to("npu")
        _, chunk_rows = _rms_norm_backward_rows(
            x[selection].reshape(-1, hidden),
            weight,
            rstd[selection],
            dy[selection].reshape(-1, hidden),
        )
        contributions[selection] = chunk_rows

    acc = torch.zeros((hidden,), device="npu", dtype=torch.float32)
    for index in range(rows):
        acc = acc + contributions[index]
    assert _mismatch(dw_full, acc.to(weight.dtype)) == 0


@pytest.mark.parametrize("hidden", (2048, 256))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_repeated_runs_are_bitwise_identical(hidden, dtype):
    """Determinism: 100 repeats of forward and backward match on raw bits."""
    rows = 128
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=11)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)
    op = RMSNormAscendOp()

    y0 = op(x, weight, eps=_EPS)
    dx0, dw0 = _rms_norm_backward(x, weight, rstd, dy)
    for _ in range(99):
        y = op(x, weight, eps=_EPS)
        dx, dw = _rms_norm_backward(x, weight, rstd, dy)
        assert _mismatch(y, y0) == 0
        assert _mismatch(dx, dx0) == 0
        assert _mismatch(dw, dw0) == 0


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_backward_dx_cast_is_round_to_nearest_even(dtype):
    """Card 02 cast: CAST_RINT equals torch's round-to-nearest ``.to(dtype)``.

    With ``x == 0`` the reduction term is exactly zero, so dx collapses to the
    elementwise ``(dy * w) * rstd`` fp32 product and the only remaining
    difference is the output cast.
    """
    rows, hidden = 19, 256
    gen = torch.Generator().manual_seed(31)
    dy_cpu = torch.randn(rows, hidden, generator=gen).to(dtype).float()
    w_cpu = torch.randn(hidden, generator=gen).to(dtype).float()
    x_cpu = torch.zeros(rows, hidden)

    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)
    dx, _ = _rms_norm_backward(x, weight, rstd, dy)
    dx_ref = ((dy_cpu * w_cpu) * rstd.cpu().unsqueeze(-1)).to(dtype)

    assert _mismatch(dx.cpu(), dx_ref) == 0


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_backward_rows_keep_the_portable_baseline(dtype):
    """The fused rows equal the portable VJP's fp32 row contributions."""
    rows, hidden = 128, 2048
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=23)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)

    _, fused_rows = _rms_norm_backward_rows(x, weight, rstd, dy)

    original = ascend_rms._npu_backward_available
    ascend_rms._npu_backward_available = lambda: False
    try:
        _, portable_rows = _rms_norm_backward_rows(x, weight, rstd, dy)
    finally:
        ascend_rms._npu_backward_available = original

    assert _mismatch(fused_rows, portable_rows) == 0


@pytest.mark.parametrize("hidden", (32, 100, 256, 512, 2048, 4095, 5120, 12288, 16384))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_backward_dx_and_rows_match_portable_vjp_bitwise(hidden, dtype):
    """dx, rows and the folded dWeight equal the portable VJP on raw bits."""
    rows = 5
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=rows * 13 + hidden)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)
    ext = ascend_rms._npu_ext()

    dx_fused, dw_fused = _rms_norm_backward(x, weight, rstd, dy)
    dx_rows, rows_fused = _rms_norm_backward_rows(x, weight, rstd, dy)
    dx_kernel, rows_kernel = ext.rmsnorm_ascend_backward(x, weight, rstd, dy)
    dx_portable, rows_portable = ascend_rms._rms_norm_backward_rows_portable(x, weight, rstd, dy)

    assert _mismatch(dx_fused, dx_portable) == 0
    assert _mismatch(dx_rows, dx_portable) == 0
    assert _mismatch(dx_kernel, dx_portable) == 0
    assert _mismatch(rows_fused, rows_portable) == 0
    assert _mismatch(rows_kernel, rows_portable) == 0
    assert _mismatch(dw_fused, ascend_rms._rows_to_weight(rows_portable, weight)) == 0


def test_fixed_rstd_zero_rows_and_zero_width():
    """M=0 is an empty rstd; zero-width hidden is rejected explicitly."""
    hidden = 2048
    z = torch.zeros(0, hidden, device="npu")
    rstd = _fixed_rstd(z, _EPS)
    assert rstd.shape == (0,) and rstd.dtype == torch.float32
    for shape in ((0, 0), (2, 0)):
        with pytest.raises(ValueError, match="non-empty last dimension"):
            _fixed_rstd(torch.zeros(shape, device="npu"), _EPS)
    with pytest.raises(ValueError, match="non-empty last dimension"):
        RMSNormAscendOp()(torch.zeros(2, 0, device="npu"), torch.zeros(0, device="npu"), eps=_EPS)


def test_backward_empty_and_invalid_inputs():
    """Card 02: empty input works; invalid shapes raise explicitly."""
    hidden = 2048
    w_cpu = torch.randn(hidden)
    weight = w_cpu.to("npu")
    z = torch.zeros(0, hidden, device="npu")
    rstd = _fixed_rstd(z, _EPS)

    dx, dw = _rms_norm_backward(z, weight, rstd, z)
    assert dx.shape == (0, hidden)
    assert dw.shape == (hidden,)
    assert torch.equal(dw, torch.zeros_like(dw))

    with pytest.raises(RuntimeError):
        _C_npu_backward(z, weight[:-1], rstd, z)

    ext = ascend_rms._npu_ext()
    w0 = torch.zeros(0, device="npu")
    z0 = torch.zeros(2, 0, device="npu")
    r0 = torch.zeros(0, device="npu")
    with pytest.raises(RuntimeError, match="hidden size must be positive"):
        ext.rmsnorm_ascend_forward_fused(z0, w0, _EPS)
    with pytest.raises(RuntimeError, match="hidden size must be positive"):
        ext.rmsnorm_ascend_backward(z0, w0, r0, z0)
    with pytest.raises(RuntimeError, match="hidden size must be positive"):
        ext.rmsnorm_ascend_backward_fused(z0, w0, r0, z0)
    with pytest.raises(ValueError, match="row reduction requires a non-empty"):
        _rms_norm_backward_rows(z0, w0, r0, z0)
    with pytest.raises(ValueError, match="row reduction requires a non-empty"):
        _rms_norm_backward(z0, w0, r0, z0)


@pytest.mark.parametrize("is_fused", (False, True))
def test_extension_rejects_invalid_arguments(is_fused):
    """Weight/rstd shape, dtype and device mismatches raise from the extension."""
    ext = ascend_rms._npu_ext()
    x = torch.randn(4, 256, device="npu")
    weight = torch.randn(256, device="npu")
    rstd = _fixed_rstd(x, _EPS)
    dy = torch.randn_like(x)
    bad_cases = (
        (torch.randn(128, device="npu"), rstd),
        (torch.randn(256, device="npu", dtype=torch.bfloat16), rstd),
        (torch.randn(256), rstd),
        (weight, rstd[:2]),
    )
    for bad_weight, bad_rstd in bad_cases:
        with pytest.raises(RuntimeError):
            if is_fused:
                ext.rmsnorm_ascend_backward_fused(x, bad_weight, bad_rstd, dy)
            else:
                ext.rmsnorm_ascend_backward(x, bad_weight, bad_rstd, dy)
    with pytest.raises(RuntimeError):
        ext.rmsnorm_ascend_forward_fused(x, torch.randn(128, device="npu"), _EPS)
    with pytest.raises(RuntimeError):
        w_bf16 = torch.randn(256, device="npu", dtype=torch.bfloat16)
        ext.rmsnorm_ascend_forward_fused(x, w_bf16, _EPS)
    with pytest.raises(RuntimeError):
        ext.rmsnorm_ascend_forward_fused(x, torch.randn(256), _EPS)


def _C_npu_backward(x, weight, rstd, dy):
    from rl_engine import _C_npu

    return _C_npu.rmsnorm_ascend_backward(x, weight, rstd, dy)


def test_backward_fp16_optional_accuracy():
    """fp16 is optional in the contract; report it separately, no relaxing."""
    rows, hidden = 128, 2048
    atol, rtol = _contract_tolerance("gradient_accuracy", torch.float16)
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=41)
    x_cpu = x_cpu.to(torch.float16).float()
    w_cpu = w_cpu.to(torch.float16).float()
    dy_cpu = dy_cpu.to(torch.float16).float()
    dx_ref, dw_ref = _reference_backward(x_cpu, w_cpu, dy_cpu)

    x = x_cpu.to("npu", torch.float16)
    weight = w_cpu.to("npu", torch.float16)
    dy = dy_cpu.to("npu", torch.float16)
    dx, dw = _rms_norm_backward(x, weight, _fixed_rstd(x.float(), _EPS), dy)

    torch.testing.assert_close(dx.float().cpu(), dx_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dw.float().cpu(), dw_ref.float(), atol=atol, rtol=rtol)


def test_fused_ops_are_selected_for_target_shapes():
    """Target shapes must route to the fused forward and backward kernels."""
    assert ascend_rms._fused_rstd_supported(2048)
    assert ascend_rms._fused_rstd_supported(256)
    x = torch.randn(7, 2048, device="npu", dtype=torch.float32)
    weight = torch.randn(2048, device="npu", dtype=torch.float32)
    dy = torch.randn_like(x)
    assert ascend_rms._fused_backward_ready(x, weight, _fixed_rstd(x, _EPS), dy)


@pytest.mark.parametrize(
    ("dtype", "hidden", "fits"),
    [
        (torch.bfloat16, 180224, True),
        (torch.bfloat16, 180225, False),
        (torch.float32, 260096, True),
        (torch.float32, 260097, False),
    ],
)
def test_fused_backward_budget_mirrors_kernel_limit(dtype, hidden, fits):
    elem_bytes = 4 if dtype == torch.float32 else 2
    assert ascend_rms._fold_ub_fits(hidden, elem_bytes) is fits


@pytest.mark.parametrize(
    ("dtype", "hidden"),
    [
        (torch.bfloat16, 180224),
        (torch.float32, 260096),
    ],
)
def test_fused_backward_accepted_ub_boundary_runs(dtype, hidden):
    """The accepted UB plan limit actually launches and matches the baseline."""
    elem_bytes = 4 if dtype == torch.float32 else 2
    assert ascend_rms._fold_ub_fits(hidden, elem_bytes)
    gen = torch.Generator().manual_seed(hidden)
    x = torch.randn(1, hidden, generator=gen).to(dtype).to("npu")
    weight = torch.randn(hidden, generator=gen).to(dtype).to("npu")
    dy = torch.randn(1, hidden, generator=gen).to(dtype).to("npu")
    rstd = _fixed_rstd(x.float(), _EPS)
    assert ascend_rms._fused_backward_ready(x, weight, rstd, dy)

    dx, dw = _rms_norm_backward(x, weight, rstd, dy)
    dx_portable, rows_portable = ascend_rms._rms_norm_backward_rows_portable(x, weight, rstd, dy)
    assert _mismatch(dx, dx_portable) == 0
    assert _mismatch(dw, ascend_rms._rows_to_weight(rows_portable, weight)) == 0


@pytest.mark.parametrize(
    ("dtype", "hidden"),
    [
        (torch.bfloat16, 180225),
        (torch.float32, 260097),
    ],
)
def test_fused_backward_rejects_over_ub_budget_directly(dtype, hidden):
    """The extension rejects limit+1 before launching any kernel."""
    elem_bytes = 4 if dtype == torch.float32 else 2
    assert not ascend_rms._fold_ub_fits(hidden, elem_bytes)
    ext = ascend_rms._npu_ext()
    x = torch.randn(1, hidden, device="npu", dtype=dtype)
    weight = torch.randn(hidden, device="npu", dtype=dtype)
    dy = torch.randn_like(x)
    rstd = _fixed_rstd(x.float(), _EPS)
    with pytest.raises(RuntimeError, match="UB budget exceeded"):
        ext.rmsnorm_ascend_backward_fused(x, weight, rstd, dy)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_wide_hidden_routes_to_row_path_instead_of_raising(dtype):
    hidden = 180225 if dtype == torch.bfloat16 else 260097
    x = torch.randn(1, hidden, device="npu", dtype=dtype)
    weight = torch.randn(hidden, device="npu", dtype=dtype)
    dy = torch.randn_like(x)
    rstd = _fixed_rstd(x.float(), _EPS)
    assert not ascend_rms._fused_backward_ready(x, weight, rstd, dy)
    dx, dw = _rms_norm_backward(x, weight, rstd, dy)
    assert dx.shape == x.shape
    assert dw.shape == weight.shape


def test_zero_row_wide_hidden_stays_on_fused_path():
    hidden = 300000
    x = torch.empty((0, hidden), device="npu", dtype=torch.bfloat16)
    weight = torch.zeros(hidden, device="npu", dtype=torch.bfloat16)
    dy = torch.empty_like(x)
    rstd = _fixed_rstd(x.float(), _EPS)
    # Hidden-wide fold plan would exceed the UB budget for non-empty rows, but
    # the extension's explicit zero-row early exit accepts it without a launch.
    assert not ascend_rms._fold_ub_fits(hidden, 2)
    assert ascend_rms._fused_backward_ready(x, weight, rstd, dy)
    dx, dw = _rms_norm_backward(x, weight, rstd, dy)
    assert dx.shape == (0, hidden)
    assert torch.equal(dw, torch.zeros_like(dw))
    ext = ascend_rms._npu_ext()
    dx_ext, dw_ext = ext.rmsnorm_ascend_backward_fused(x, weight, rstd, dy)
    assert dx_ext.shape == (0, hidden)
    assert torch.equal(dw_ext, torch.zeros_like(dw_ext))


def test_extension_accepts_keyword_arguments():
    ext = ascend_rms._npu_ext()
    x = torch.randn(3, 256, device="npu")
    weight = torch.randn(256, device="npu")
    rstd = _fixed_rstd(x, _EPS)
    dy = torch.randn_like(x)

    y = ext.rmsnorm_ascend(x=x, weight=weight, rstd=rstd)
    y_fused, rstd_out = ext.rmsnorm_ascend_forward_fused(x=x, weight=weight, eps=_EPS)
    dx, dw = ext.rmsnorm_ascend_backward_fused(x=x, weight=weight, rstd=rstd, dy=dy)
    dx_rows, rows = ext.rmsnorm_ascend_backward(x=x, weight=weight, rstd=rstd, dy=dy)

    assert y.shape == x.shape and y_fused.shape == x.shape
    assert rstd_out.shape == rstd.shape
    assert dx.shape == x.shape and dw.shape == weight.shape
    assert dx_rows.shape == x.shape and rows.shape == x.shape


def test_double_backward_keeps_dy_and_x_dependencies():
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

    x_cpu, w_cpu, dy_cpu = _make_inputs(7, 256, seed=5)
    x = x_cpu.to("npu").requires_grad_(True)
    weight = w_cpu.to("npu").requires_grad_(True)
    dy = dy_cpu.to("npu").requires_grad_(True)
    y = RMSNormAscendOp()(x, weight, eps=_EPS)
    dx, dw = torch.autograd.grad(y, (x, weight), dy, create_graph=True)
    grad_dy_w, grad_x_w = torch.autograd.grad(dw.sum(), (dy, x), retain_graph=True)
    grad_dy_x, grad_x_x, grad_w_x = torch.autograd.grad(dx.sum(), (dy, x, weight))

    y_ref = NativeRMSNormOp()(x, weight, eps=_EPS)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x, weight), dy, create_graph=True)
    grad_dy_w_ref, grad_x_w_ref = torch.autograd.grad(dw_ref.sum(), (dy, x), retain_graph=True)
    grad_dy_x_ref, grad_x_x_ref, grad_w_x_ref = torch.autograd.grad(dx_ref.sum(), (dy, x, weight))

    for actual, expected in (
        (grad_dy_w, grad_dy_w_ref),
        (grad_x_w, grad_x_w_ref),
        (grad_dy_x, grad_dy_x_ref),
        (grad_x_x, grad_x_x_ref),
        (grad_w_x, grad_w_x_ref),
    ):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_backward_helpers_keep_graph_when_grad_enabled():
    x_cpu, w_cpu, dy_cpu = _make_inputs(7, 256, seed=6)
    x = x_cpu.to("npu")
    weight = w_cpu.to("npu")
    rstd = _fixed_rstd(x, _EPS)
    dy = dy_cpu.to("npu").requires_grad_(True)

    _, dw = _rms_norm_backward(x, weight, rstd, dy)
    (grad_dy,) = torch.autograd.grad(dw.sum(), dy, retain_graph=True)
    expected = x * rstd.unsqueeze(-1)
    torch.testing.assert_close(grad_dy, expected, atol=1e-5, rtol=1e-5)

    dx, rows = _rms_norm_backward_rows(x, weight, rstd, dy)
    (grad_rows_dy,) = torch.autograd.grad(rows.sum(), dy)
    torch.testing.assert_close(grad_rows_dy, expected, atol=1e-5, rtol=1e-5)
    assert dx.shape == x.shape


@pytest.mark.parametrize(("need_x", "need_weight"), [(True, False), (False, True)])
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_backward_needs_input_grad_combinations(need_x, need_weight, dtype):
    """dx-only and dW-only paths match the independent float64 VJP."""
    rows, hidden = 32, 2048
    atol, rtol = _contract_tolerance("gradient_accuracy", dtype)
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=17)
    x_cpu = x_cpu.to(dtype).float()
    w_cpu = w_cpu.to(dtype).float()
    dy_cpu = dy_cpu.to(dtype).float()
    dx_ref, dw_ref = _reference_backward(x_cpu, w_cpu, dy_cpu)

    x = x_cpu.to("npu", dtype).requires_grad_(need_x)
    weight = w_cpu.to("npu", dtype).requires_grad_(need_weight)
    dy = dy_cpu.to("npu", dtype)
    y = RMSNormAscendOp()(x, weight, eps=_EPS)

    inputs = (x,) if need_x else (weight,)
    (grad,) = torch.autograd.grad(y, inputs, dy)
    expected = dx_ref if need_x else dw_ref
    torch.testing.assert_close(grad.float().cpu(), expected.float(), atol=atol, rtol=rtol)


def test_no_grad_inputs_create_no_graph():
    """(False, False): forward must not build an autograd node."""
    x = torch.randn(7, 2048, device="npu", dtype=torch.float32)
    weight = torch.randn(2048, device="npu", dtype=torch.float32)
    y = RMSNormAscendOp()(x, weight, eps=_EPS)
    assert not y.requires_grad


def test_autograd_path_uses_fused_kernels(monkeypatch):
    """The wrapper must actually hit both fused extension symbols."""
    ext = ascend_rms._npu_ext()
    calls = {"forward": 0, "backward": 0}
    orig_forward = ext.rmsnorm_ascend_forward_fused
    orig_backward = ext.rmsnorm_ascend_backward_fused

    def forward_fused(*args, **kwargs):
        calls["forward"] += 1
        return orig_forward(*args, **kwargs)

    def backward_fused(*args, **kwargs):
        calls["backward"] += 1
        return orig_backward(*args, **kwargs)

    monkeypatch.setattr(ext, "rmsnorm_ascend_forward_fused", forward_fused)
    monkeypatch.setattr(ext, "rmsnorm_ascend_backward_fused", backward_fused)

    x = torch.randn(7, 2048, device="npu", dtype=torch.float32).requires_grad_(True)
    weight = torch.randn(2048, device="npu", dtype=torch.float32).requires_grad_(True)
    dy = torch.randn_like(x)
    y = RMSNormAscendOp()(x, weight, eps=_EPS)
    torch.autograd.grad(y, (x, weight), dy)
    assert calls == {"forward": 1, "backward": 1}
