# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``bitwise_row_diff`` (bitwise-row-diff-v1): CUDA kernel byte-equal to the torch golden."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.validation.bitwise_row_diff import bitwise_row_diff
from rl_engine.validation.k31_regression.reference import INT64_MAX, ULP_NAN

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available() or torch.version.hip is not None:
    pytest.skip("bitwise_row_diff needs a CUDA device", allow_module_level=True)

DEV = "cuda"
FLOAT_DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.float64]
INT_DTYPES = [torch.int32, torch.int64]
ALL_DTYPES = FLOAT_DTYPES + INT_DTYPES


def _rand(shape, dtype, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    if dtype.is_floating_point:
        return torch.randn(shape, generator=g, device=DEV).to(dtype)
    info = torch.iinfo(dtype)
    return torch.randint(info.min, info.max, shape, generator=g, device=DEV, dtype=dtype)


def _perturb(x, frac, seed=1):
    """Copy of ``x`` with a fraction of random elements replaced by random bit patterns."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    y = x.clone()
    flat = y.view(-1)
    n = flat.numel()
    sel = torch.rand(n, generator=g, device=DEV) < frac
    words = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    info = torch.iinfo(words)
    junk = torch.randint(info.min, info.max, (n,), generator=g, device=DEV, dtype=words)
    flat_w = flat.view(words)
    flat_w[sel] = junk[sel]
    return y


def _assert_same(a, b, **kw):
    got = bitwise_row_diff(a, b, impl="cuda", **kw)
    exp = bitwise_row_diff(a, b, impl="torch", **kw)
    for name, g, e in zip(("first_col", "count", "max_ulp", "summary"), got.as_tuple(),
                          exp.as_tuple(), strict=True):  # fmt: skip
        assert g.dtype == e.dtype == torch.int64 and g.shape == e.shape, name
        assert torch.equal(g, e), name
    return got


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (64, 1024), (33, 4096), (13, 4097), (4, 70000)])
@pytest.mark.parametrize("frac", [0.0, 0.001, 0.5, 1.0])
def test_matches_golden(dtype, shape, frac):
    a = _rand(shape, dtype, seed=3)
    b = a if frac == 0.0 else _perturb(a, frac)
    res = _assert_same(a, b)
    if frac == 0.0:
        assert res.equal and res.first_divergence() is None
        assert res.summary.tolist() == [-1, 0, 0]
        assert (res.first_col == -1).all()


def test_known_values_fp32():
    a = torch.zeros(3, 6, device=DEV)
    b = a.clone()
    b[1, 4] = 1.0
    b[1, 2] = torch.nextafter(torch.tensor(0.0, device=DEV), torch.tensor(1.0, device=DEV))
    b[2, 5] = -0.0
    res = bitwise_row_diff(a, b)
    assert res.first_col.tolist() == [-1, 2, 5]
    assert res.count.tolist() == [0, 2, 1]
    one = torch.tensor(1.0).view(torch.int32).item()
    assert res.max_ulp[0] == 0 and res.max_ulp[2] == 1 and res.max_ulp[1] == one
    assert res.summary.tolist() == [1, 3, one]
    assert res.first_divergence() == (1, 2)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nan_signed_zero_inf(dtype):
    words = {torch.float32: torch.int32, torch.float64: torch.int64}.get(dtype, torch.int16)
    nan_bits = {torch.float32: 0x7FC00000, torch.bfloat16: 0x7FC0, torch.float16: 0x7E00,
                torch.float64: 0x7FF8000000000000}[dtype]  # fmt: skip
    a = torch.tensor([0.0, 1.0, float("inf"), 0.0, 1.0, 2.0, 0.0, -0.0], dtype=dtype, device=DEV)
    b = torch.tensor([-0.0, float("-inf"), float("inf"), 0.0, 1.0, 2.0, 0.0, -0.0], dtype=dtype,
                     device=DEV)  # fmt: skip
    nan = torch.tensor(nan_bits, dtype=words).view(dtype).to(DEV)
    a[3] = nan  # NaN vs 0 -> sentinel
    b[4] = nan  # 1 vs NaN -> sentinel
    a[5] = nan
    b[5] = nan  # identical NaN payload -> equal
    a[6] = nan
    b[6] = (nan.view(words) ^ 1).view(dtype)  # NaN with another payload -> differs, sentinel
    res = _assert_same(a[None], b[None])
    assert res.count.item() == 5  # elements 0, 1, 3, 4, 6
    assert res.max_ulp.item() == ULP_NAN == INT64_MAX
    # +-0 alone: ULP 1; +inf vs -inf: finite large
    only_zero = bitwise_row_diff(a[None, :1], b[None, :1])
    assert only_zero.max_ulp.item() == 1 and only_zero.count.item() == 1
    assert bitwise_row_diff(a[None, 7:], b[None, 7:]).equal  # -0 vs -0


def test_int_extremes_and_saturation():
    a = torch.tensor([[0, -1, 5, 2**31 - 1]], dtype=torch.int32, device=DEV)
    b = torch.tensor([[1, 1, 5, -(2**31)]], dtype=torch.int32, device=DEV)
    res = _assert_same(a, b)
    assert res.max_ulp.item() == 2**32 - 1
    lo, hi = torch.iinfo(torch.int64).min, torch.iinfo(torch.int64).max
    a = torch.tensor([[lo, 0, hi]], dtype=torch.int64, device=DEV)
    b = torch.tensor([[hi, 7, lo]], dtype=torch.int64, device=DEV)
    res = _assert_same(a, b)
    assert res.max_ulp.item() == INT64_MAX - 1  # saturated (true distance 2**64 - 1)
    assert res.count.item() == 3


def test_empty_and_degenerate_shapes():
    for shape in [(0, 7), (7, 0), (0, 0), (1,), (), (2, 3, 5)]:
        a = torch.randn(shape, device=DEV)
        res = _assert_same(a, a.clone())
        assert res.equal
    res = _assert_same(torch.randn(0, 5, device=DEV), torch.randn(0, 5, device=DEV))
    assert res.first_col.shape == (0,) and res.summary.tolist() == [-1, 0, 0]


@pytest.mark.parametrize("cols", [3, 1000, 4096, 4097, 5000, 1 << 20, (1 << 24) + 5])
def test_huge_rows(cols):
    a = _rand((2, cols), torch.float32, seed=9)
    b = a.clone()
    b[1, cols - 1] = b[1, cols - 1] + 1
    b[1, cols // 2] = -b[1, cols // 2] + 3
    res = _assert_same(a, b)
    assert res.first_col.tolist() == [-1, cols // 2]
    assert res.summary[0].item() == 1


def test_non_contiguous_and_unaligned():
    base = _rand((50, 130), torch.float32, seed=4)
    other = _perturb(base, 0.1)
    a, b = base[:, 3:97], other[:, 3:97]  # strided view, row stride 130
    assert not a.is_contiguous()
    res = _assert_same(a, b)
    assert res.count.sum().item() == (a != b).sum().item() or torch.isnan(a).any()
    ref = bitwise_row_diff(a.contiguous(), b.contiguous())
    assert torch.equal(res.count, ref.count)
    t = _rand((130, 50), torch.bfloat16, seed=5).t()  # transposed view
    _assert_same(t, _perturb(t.contiguous(), 0.05).view_as(t.contiguous()))
    # odd element offset: misaligned base pointer
    flat = _rand((4096 + 5,), torch.float32, seed=6)
    flat2 = _perturb(flat, 0.02)
    _assert_same(flat[5:].view(4, -1)[:, :1000].contiguous(), flat2[5:].view(4, -1)[:, :1000])


def test_multi_dim_rows_and_dtypes_all_views():
    a = _rand((4, 6, 16), torch.bfloat16, seed=1)
    b = _perturb(a, 0.2)
    res = _assert_same(a, b)
    assert res.first_col.shape == (24,)


def test_deterministic_run_to_run():
    a = _rand((300, 9000), torch.float32, seed=2)
    b = _perturb(a, 0.3)
    first = bitwise_row_diff(a, b)
    for _ in range(3):
        again = bitwise_row_diff(a, b)
        for x, y in zip(first.as_tuple(), again.as_tuple(), strict=True):
            assert torch.equal(x, y)


def test_fail_closed():
    a = torch.randn(4, 8, device=DEV)
    with pytest.raises(ValueError, match="shape mismatch"):
        bitwise_row_diff(a, torch.randn(4, 9, device=DEV))
    with pytest.raises(ValueError, match="dtype mismatch"):
        bitwise_row_diff(a, a.bfloat16())
    with pytest.raises(ValueError, match="device mismatch"):
        bitwise_row_diff(a, a.cpu())
    with pytest.raises(ValueError, match="unsupported dtype"):
        bitwise_row_diff(a.bool(), a.bool())
    with pytest.raises(ValueError, match="unsupported dtype"):
        bitwise_row_diff(a.to(torch.int8), a.to(torch.int8))
    with pytest.raises(ValueError, match="impl must be"):
        bitwise_row_diff(a, a, impl="triton")
    with pytest.raises(ValueError, match="CUDA tensors"):
        bitwise_row_diff(a.cpu(), a.cpu(), impl="cuda")
    with pytest.raises(ValueError, match="compares two tensors"):
        bitwise_row_diff(a, [1.0])  # type: ignore[arg-type]
    # the torch golden also works on CPU tensors
    assert bitwise_row_diff(a.cpu(), a.cpu(), impl="torch").equal
