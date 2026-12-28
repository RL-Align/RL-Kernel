# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 fused FP32 epilogue + MXFP8 re-quant (RFC #924 item 49): byte-equal to the golden.

The CUDA kernel must emit exactly the bytes of the unfused PyTorch golden (BF16 output and the
MXFP8 codes / E8M0 scales of that output), on edge values (NaN, inf, subnormals, saturation),
odd shapes, non-contiguous and misaligned inputs, and independent of the batch around a row.
Needs the CUDA extension built with ``csrc/cuda/quant/k31_mx_epilogue.cu``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.moe.mx_format import mx_quantize
from rl_engine.ops.quant import k31_mx_epilogue as mod

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.version.hip is None and mod.cuda_available()),
        reason="CUDA k31_mx_epilogue kernel not built",
    ),
]

DEV = "cuda"


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _heavy(m: int, n: int, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    g = _gen(seed)
    x = torch.randn(m, n, generator=g, device=DEV)
    gain = torch.exp(1.5 * torch.randn(m, n // 32, 1, generator=g, device=DEV))
    x = (x.view(m, n // 32, 32) * gain).view(m, n)
    out = torch.rand(m, n, generator=g, device=DEV) < 1e-3
    return torch.where(out, x * 40.0, x) * scale


def _i16(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _assert_same(a: mod.MXEpilogueResult, b: mod.MXEpilogueResult) -> None:
    assert torch.equal(_i16(a.out), _i16(b.out)), "BF16 output bytes differ"
    assert (a.mx is None) == (b.mx is None)
    if a.mx is not None:
        assert b.mx is not None
        assert torch.equal(a.mx.codes, b.mx.codes), "MXFP8 codes differ"
        assert torch.equal(a.mx.scales, b.mx.scales), "E8M0 scales differ"
        assert a.mx.shape == b.mx.shape


def _both(acc, **kw):
    return mod.k31_mx_epilogue(acc, impl="cuda", **kw), mod.k31_mx_epilogue(acc, impl="torch", **kw)


SHAPES = [(1, 32), (1, 7168), (3, 64), (17, 96), (33, 4096), (128, 7168), (5, 2048)]


@pytest.mark.parametrize("m,n", SHAPES)
@pytest.mark.parametrize("acc_dt", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("delta_dt", [None, torch.float32, torch.bfloat16])
def test_byte_equal_dtypes_and_shapes(m, n, acc_dt, delta_dt):
    acc = _heavy(m, n, 1, 3.0).to(acc_dt)
    delta = None if delta_dt is None else _heavy(m, n, 2, 0.5).to(delta_dt)
    _assert_same(*_both(acc, delta=delta, lora_scale=2.0, out_scale=0.75))


@pytest.mark.parametrize("requant", [True, False])
@pytest.mark.parametrize("out_scale", [1.0, 0.37, 4.0, 1.0 / 3.0])
@pytest.mark.parametrize("lora_scale", [2.0, 0.0625, -1.5])
def test_scales_and_requant_flag(requant, out_scale, lora_scale):
    acc, delta = _heavy(24, 1024, 3), _heavy(24, 1024, 4)
    _assert_same(
        *_both(acc, delta=delta, lora_scale=lora_scale, out_scale=out_scale, requant=requant)
    )


def test_row_and_col_e8m0_prescales():
    m, n = 20, 512
    acc, delta = _heavy(m, n, 5), _heavy(m, n, 6)
    g = _gen(7)
    row = torch.randint(100, 160, (m,), generator=g, device=DEV, dtype=torch.uint8)
    col = torch.randint(110, 150, (n,), generator=g, device=DEV, dtype=torch.uint8)
    for r, c in ((row, None), (None, col), (row, col)):
        _assert_same(*_both(acc, delta=delta, lora_scale=2.0, row_scale=r, col_scale=c))
        _assert_same(*_both(acc.bfloat16(), row_scale=r, col_scale=c, out_scale=3.0))


def test_extreme_e8m0_prescale_codes():
    # codes 0 (2^-127, subnormal), 1, 254 (2^127): no flush-to-zero, no overflow surprises
    m, n = 4, 64
    acc = _heavy(m, n, 8)
    row = torch.tensor([0, 1, 254, 127], dtype=torch.uint8, device=DEV)
    col = torch.full((n,), 127, dtype=torch.uint8, device=DEV)
    a = mod.k31_mx_epilogue(acc, row_scale=row, col_scale=col, requant=False)
    b = mod.k31_mx_epilogue(acc, row_scale=row, col_scale=col, requant=False, impl="torch")
    assert torch.equal(_i16(a.out), _i16(b.out))


def test_matches_unfused_pieces_in_the_repo():
    """Fused bytes == existing mxfp8_act_quant on the rounded output == lora epilogue kernel."""
    from rl_engine.kernels.ops.cuda.moe.mxfp8_act_quant import mxfp8_act_quant_fwd_cuda
    from rl_engine.models.kimi_k31.lora import lora_epilogue_add

    acc, delta = _heavy(64, 7168, 9, 2.0), _heavy(64, 7168, 10)
    res = mod.k31_mx_epilogue(acc, delta=delta, lora_scale=2.0)
    q = mxfp8_act_quant_fwd_cuda(res.out)
    assert torch.equal(res.mx.codes, q.codes) and torch.equal(res.mx.scales, q.scales)
    assert torch.equal(_i16(res.out), _i16(lora_epilogue_add(acc, delta, 2.0)))
    g = mx_quantize(res.out, "e4m3")
    assert torch.equal(res.mx.codes, g.codes) and torch.equal(res.mx.scales, g.scales)


def test_subnormal_zero_and_saturation_values():
    n = 128
    acc = torch.zeros(8, n, device=DEV)
    acc[0, :] = 1e-40  # FP32 subnormals
    acc[1, :] = -1e-40
    acc[2, ::2] = 1e-38  # at the normal/subnormal border
    acc[3, 0] = -0.0
    # amax mantissa > 1.75 -> the floor rule saturates the max element at 448
    acc[4, :] = 0.5
    acc[4, 7] = 1.9 * 2.0**10
    acc[5, :] = 3.0e-3
    acc[5, 31] = 255.99
    acc[6, 0:32] = 1.0e30  # BF16 range, E8M0 clamps at +127
    acc[7, 0:32] = 1.0e-30
    _assert_same(*_both(acc))
    _assert_same(*_both(acc, delta=acc.flip(0).contiguous(), lora_scale=1.0 / 3.0))


def test_all_zero_block_scale_is_one():
    acc = torch.zeros(2, 64, device=DEV)
    r = mod.k31_mx_epilogue(acc)
    assert bool((r.mx.scales == 127).all()) and bool((r.mx.codes == 0).all())
    assert torch.equal(_i16(r.out), _i16(mod.k31_mx_epilogue(acc, impl="torch").out))


def test_overflow_to_inf_is_fail_closed_with_requant():
    acc = torch.full((2, 64), 3.0e38, device=DEV)
    for impl in ("cuda", "torch"):
        with pytest.raises(ValueError, match="non-finite"):
            mod.k31_mx_epilogue(acc, out_scale=4.0, impl=impl)
    # without requant the BF16 infinities are just output
    a = mod.k31_mx_epilogue(acc, out_scale=4.0, requant=False)
    b = mod.k31_mx_epilogue(acc, out_scale=4.0, requant=False, impl="torch")
    assert torch.equal(_i16(a.out), _i16(b.out)) and bool(torch.isinf(a.out).all())


def test_nan_inf_output_bytes_match_torch_including_payload():
    acc = _heavy(6, 256, 11)
    acc[0, 3] = float("nan")
    acc[1, 40] = float("inf")
    acc[2, 5] = float("-inf")
    delta = _heavy(6, 256, 12)
    delta[3, 9] = float("nan")
    a = mod.k31_mx_epilogue(acc, delta, 2.0, requant=False)
    b = mod.k31_mx_epilogue(acc, delta, 2.0, requant=False, impl="torch")
    assert torch.equal(_i16(a.out), _i16(b.out))
    for impl in ("cuda", "torch"):
        with pytest.raises(ValueError, match="non-finite"):
            mod.k31_mx_epilogue(acc, delta, 2.0, impl=impl)


def test_nonfinite_requant_unchecked_matches_the_existing_quant_kernel():
    from rl_engine.kernels.ops.cuda.moe.mxfp8_act_quant import mxfp8_act_quant_fwd_cuda

    acc = _heavy(6, 256, 13)
    acc[0, 3] = float("nan")
    acc[1, 40] = float("inf")
    r = mod.k31_mx_epilogue(acc, check_finite=False)
    q = mxfp8_act_quant_fwd_cuda(r.out, check_finite=False)
    assert torch.equal(r.mx.codes, q.codes) and torch.equal(r.mx.scales, q.scales)


def test_non_contiguous_and_misaligned_inputs():
    base = _heavy(96, 64, 14)
    acc_t = base.t()  # [64, 96], strided
    assert not acc_t.is_contiguous()
    _assert_same(*_both(acc_t, delta=_heavy(64, 96, 15), lora_scale=2.0))
    buf = torch.randn(32 * 8 + 1, generator=_gen(16), device=DEV)
    mis = buf[1 : 1 + 32 * 8].view(8, 32)  # 4-byte offset: not 16-byte aligned
    assert mis.data_ptr() % 16 != 0
    _assert_same(*_both(mis, delta=mis.clone().flip(0), lora_scale=0.5))
    bf = torch.randn(1, 32 * 8 + 3, device=DEV).bfloat16().view(-1)[3 : 3 + 32 * 8].view(8, 32)
    _assert_same(*_both(bf))
    sliced = _heavy(40, 64, 17)[::2]  # row stride, contiguous after copy
    _assert_same(*_both(sliced))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_row_independence_batch_and_permutation(seed):
    m, n = 48, 2048
    acc, delta = _heavy(m, n, 20 + seed, 2.0), _heavy(m, n, 30 + seed)
    full = mod.k31_mx_epilogue(acc, delta, 2.0, out_scale=0.9)
    for i in (0, 7, 47):
        alone = mod.k31_mx_epilogue(acc[i : i + 1], delta[i : i + 1], 2.0, out_scale=0.9)
        assert torch.equal(_i16(alone.out), _i16(full.out[i : i + 1]))
        assert torch.equal(alone.mx.codes, full.mx.codes[i : i + 1])
        assert torch.equal(alone.mx.scales, full.mx.scales[i : i + 1])
    perm = torch.randperm(m, generator=torch.Generator().manual_seed(seed)).to(DEV)
    p = mod.k31_mx_epilogue(acc[perm], delta[perm], 2.0, out_scale=0.9)
    assert torch.equal(_i16(p.out), _i16(full.out[perm]))
    assert torch.equal(p.mx.codes, full.mx.codes[perm])
    assert torch.equal(p.mx.scales, full.mx.scales[perm])


def test_run_to_run_determinism():
    acc, delta = _heavy(256, 7168, 40), _heavy(256, 7168, 41)
    first = mod.k31_mx_epilogue(acc, delta, 2.0)
    for _ in range(3):
        _assert_same(first, mod.k31_mx_epilogue(acc, delta, 2.0))


def test_empty_batch():
    r = mod.k31_mx_epilogue(torch.empty(0, 64, device=DEV))
    assert r.out.shape == (0, 64) and r.mx.codes.shape == (0, 64) and r.mx.scales.shape == (0, 2)


def test_requant_shape_and_dtypes():
    r = mod.k31_mx_epilogue(_heavy(3, 96, 50))
    assert r.out.dtype == torch.bfloat16 and r.mx.codes.dtype == torch.uint8
    assert r.mx.scales.shape == (3, 3) and r.mx.elem_format == "e4m3" and r.mx.shape == (3, 96)
    nr = mod.k31_mx_epilogue(_heavy(3, 96, 50), requant=False)
    assert nr.mx is None


@pytest.mark.parametrize(
    "call,exc",
    [
        (lambda: mod.k31_mx_epilogue(torch.zeros(4, 64)), ValueError),  # CPU with impl=cuda
        (lambda: mod.k31_mx_epilogue(torch.zeros(4, 64, device=DEV), impl="bogus"), ValueError),
        (lambda: mod.k31_mx_epilogue(torch.zeros(64, device=DEV)), ValueError),
        (lambda: mod.k31_mx_epilogue(torch.zeros(2, 4, 64, device=DEV)), ValueError),
        (lambda: mod.k31_mx_epilogue(torch.zeros(4, 48, device=DEV)), ValueError),
        (
            lambda: mod.k31_mx_epilogue(torch.zeros(4, 64, device=DEV, dtype=torch.float16)),
            TypeError,
        ),
        (lambda: mod.k31_mx_epilogue(torch.zeros(4, 64, device=DEV, dtype=torch.int32)), TypeError),
        (
            lambda: mod.k31_mx_epilogue(
                torch.zeros(4, 64, device=DEV), torch.zeros(4, 32, device=DEV)
            ),
            ValueError,
        ),
        (
            lambda: mod.k31_mx_epilogue(
                torch.zeros(4, 64, device=DEV), torch.zeros(4, 64, device=DEV, dtype=torch.float16)
            ),
            TypeError,
        ),
        (
            lambda: mod.k31_mx_epilogue(torch.zeros(4, 64, device=DEV), lora_scale=float("nan")),
            ValueError,
        ),
        (
            lambda: mod.k31_mx_epilogue(torch.zeros(4, 64, device=DEV), out_scale=float("inf")),
            ValueError,
        ),
        (
            lambda: mod.k31_mx_epilogue(
                torch.zeros(4, 64, device=DEV), row_scale=torch.zeros(4, device=DEV)
            ),
            ValueError,
        ),
        (
            lambda: mod.k31_mx_epilogue(
                torch.zeros(4, 64, device=DEV),
                col_scale=torch.zeros(63, device=DEV, dtype=torch.uint8),
            ),
            ValueError,
        ),
        (
            lambda: mod.k31_mx_epilogue(
                torch.zeros(4, 64, device=DEV),
                row_scale=torch.full((4,), 255, device=DEV, dtype=torch.uint8),
            ),
            ValueError,
        ),
    ],
)
def test_fail_closed_inputs(call, exc):
    with pytest.raises(exc):
        call()


def test_reference_rejects_what_the_kernel_rejects():
    with pytest.raises(ValueError):
        mod.k31_mx_epilogue_reference(torch.zeros(4, 48, device=DEV))
    with pytest.raises(ValueError):
        mod.k31_mx_epilogue_reference(torch.zeros(4, 64, device=DEV), out_scale=float("nan"))


def test_c_extension_rejects_bad_calls_directly():
    from rl_engine import _C

    with pytest.raises(RuntimeError):
        _C.k31_mx_epilogue(torch.zeros(4, 64))  # CPU tensor
    with pytest.raises(RuntimeError):
        _C.k31_mx_epilogue(torch.zeros(4, 48, device=DEV))
    with pytest.raises(RuntimeError):
        _C.k31_mx_epilogue(torch.zeros(4, 64, device=DEV).t())  # non-contiguous
    with pytest.raises(RuntimeError):
        _C.k31_mx_epilogue(torch.zeros(4, 64, device=DEV, dtype=torch.float16))


def test_quick_benchmark_produces_roofline_points():
    from benchmarks.benchmark_kimi_k31_abl_mxfp import roofline_points, run_perf

    points = roofline_points(run_perf(quick=True))
    assert len(points) == 3
    assert all(point.seconds > 0 for point in points)
