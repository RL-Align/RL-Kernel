# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA kernel tests for Qwen4 QSA NVFP4 KV quantization, dequantization, and round-trip."""

from __future__ import annotations

import importlib

import pytest
import torch

from rl_engine.kernels.ops.cuda.quant import (
    Nvfp4KvQuantCudaOp,
    nvfp4_kv_dequantize_cuda,
    nvfp4_kv_quantize_cuda,
    nvfp4_kv_roundtrip_cuda,
)
from rl_engine.kernels.ops.pytorch.quant import (
    nvfp4_kv_dequantize,
    nvfp4_kv_quantize,
    nvfp4_kv_roundtrip,
)
from rl_engine.kernels.ops.pytorch.quant.nvfp4_kv_quant import (
    E4M3_NAN_BYTE,
    INPUT_DTYPES,
    QWEN4_HEAD_DIM,
)


def _cuda_nvfp4_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError:
        return False
    return all(
        hasattr(ext, sym)
        for sym in (
            "nvfp4_kv_quantize_forward",
            "nvfp4_kv_dequantize_forward",
            "nvfp4_kv_roundtrip_forward",
            "nvfp4_kv_ste_clamped_backward",
        )
    )


pytestmark = pytest.mark.skipif(
    not _cuda_nvfp4_available(), reason="CUDA nvfp4_kv_quant kernels not built"
)


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.contiguous().view(torch.int16)
    return t.contiguous().view(torch.uint8)


def _assert_bitwise_or_both_nan(got: torch.Tensor, want: torch.Tensor, label: str = "") -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, label
    got_nan = torch.isnan(got)
    want_nan = torch.isnan(want)
    assert torch.equal(got_nan, want_nan), f"{label}: NaN mask mismatch"
    valid = ~want_nan
    if valid.any():
        assert torch.equal(_bits(got)[valid], _bits(want)[valid]), (
            f"{label}: bitwise mismatch on finite elements, max diff="
            f"{(got.float()[valid] - want.float()[valid]).abs().max().item():.3e}"
        )


class TestNvfp4KvCudaCorrectness:
    @pytest.mark.parametrize("dtype", INPUT_DTYPES)
    @pytest.mark.parametrize(
        "shape",
        [
            (1, 16),
            (3, 16),
            (17, 48),
            (19, 2, QWEN4_HEAD_DIM),
            (3, 2, 17, QWEN4_HEAD_DIM),
        ],
    )
    def test_quantize_dequantize_roundtrip_bitwise_vs_golden(
        self, dtype: torch.dtype, shape: tuple[int, ...]
    ):
        gen = torch.Generator(device="cuda").manual_seed(101)
        x = (torch.randn(shape, device="cuda", generator=gen) * 5.0).to(dtype)

        ref_packed, ref_scales = nvfp4_kv_quantize(x.cpu())
        got_packed, got_scales = nvfp4_kv_quantize_cuda(x)
        assert torch.equal(got_packed.cpu(), ref_packed)
        assert torch.equal(got_scales.view(torch.uint8).cpu(), ref_scales.view(torch.uint8))

        ref_deq = nvfp4_kv_dequantize(ref_packed, ref_scales, out_dtype=dtype)
        got_deq = nvfp4_kv_dequantize_cuda(got_packed, got_scales, out_dtype=dtype)
        _assert_bitwise_or_both_nan(got_deq.cpu(), ref_deq, f"dequant {dtype} {shape}")

        got_rt = nvfp4_kv_roundtrip_cuda(x)
        _assert_bitwise_or_both_nan(got_rt.cpu(), ref_deq, f"roundtrip {dtype} {shape}")
        _assert_bitwise_or_both_nan(got_rt, got_deq, f"fused==unfused {dtype} {shape}")

    def test_all_256_e4m3fn_scale_bytes_dequantize_bitwise(self):
        # Exhaustively test all 256 E4M3FN bytes (subnormal, normal, -0.0, 0x7F/0xFF NaN)
        # combined with all 16 E2M1 nibble codes in each group.
        scales_u8 = torch.arange(256, dtype=torch.uint8, device="cuda").unsqueeze(1)
        nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
        packed_row = (nibbles[0::2] | (nibbles[1::2] << 4)).unsqueeze(0).expand(256, 8).contiguous()

        for out_dtype in INPUT_DTYPES:
            got = nvfp4_kv_dequantize_cuda(packed_row, scales_u8, out_dtype=out_dtype)
            ref = nvfp4_kv_dequantize(packed_row.cpu(), scales_u8.cpu(), out_dtype=out_dtype)
            _assert_bitwise_or_both_nan(got.cpu(), ref, f"all 256 E4M3 bytes {out_dtype}")

    def test_e4m3fn_scale_rounding_boundaries_and_subnormals_bitwise(self):
        # Construct amax values so amax * (1/6) hits every positive E4M3FN representable value,
        # exact midpoints between consecutive E4M3FN values (subnormal + normal), underflow,
        # and overflow above 448.0.
        pos_e4m3 = torch.arange(1, 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        midpoints = 0.5 * (pos_e4m3[:-1] + pos_e4m3[1:])
        eps_lo = torch.nextafter(midpoints, torch.zeros_like(midpoints))
        eps_hi = torch.nextafter(midpoints, torch.full_like(midpoints, float("inf")))
        specials = torch.tensor([0.0, 1e-30, 1e-10, 2.0**-10, 2.0**-9, 447.9, 448.0, 500.0, 1e30])
        target_scales = torch.cat([pos_e4m3, midpoints, eps_lo, eps_hi, specials])
        amax_vals = target_scales * 6.0

        # Place each amax at index 0 of its 16-element group.
        x = torch.zeros(amax_vals.numel(), 16, dtype=torch.float32)
        x[:, 0] = amax_vals
        x[:, 1] = -0.5 * amax_vals

        ref_packed, ref_scales = nvfp4_kv_quantize(x)
        got_packed, got_scales = nvfp4_kv_quantize_cuda(x.cuda())
        assert torch.equal(got_scales.view(torch.uint8).cpu(), ref_scales.view(torch.uint8))
        assert torch.equal(got_packed.cpu(), ref_packed)

    @pytest.mark.parametrize("dtype", INPUT_DTYPES)
    def test_exact_ties_signed_zero_nan_inf_bitwise(self, dtype: torch.dtype):
        x = torch.zeros(4, 16, dtype=dtype, device="cuda")
        x[0] = torch.tensor(
            [
                6.0,
                0.25,
                0.75,
                1.25,
                1.75,
                2.5,
                3.5,
                5.0,
                -0.0,
                -(2.0**-14),
                -0.25,
                -6.0,
                0,
                0,
                0,
                0,
            ],
            dtype=dtype,
            device="cuda",
        )
        x[1] = torch.linspace(-1.0, 1.0, 16, dtype=dtype, device="cuda")
        x[1, 7] = float("nan")
        x[2] = torch.linspace(-2.0, 2.0, 16, dtype=dtype, device="cuda")
        x[2, 15] = float("inf")
        x[3] = torch.linspace(-2.0, 2.0, 16, dtype=dtype, device="cuda")
        x[3, 0] = float("-inf")

        ref_p, ref_s = nvfp4_kv_quantize(x.cpu())
        got_p, got_s = nvfp4_kv_quantize_cuda(x)
        assert torch.equal(got_s.view(torch.uint8).cpu(), ref_s.view(torch.uint8))
        assert torch.equal(got_p.cpu(), ref_p)
        assert got_s.view(torch.uint8)[1, 0].item() == E4M3_NAN_BYTE
        assert got_s.view(torch.uint8)[2, 0].item() == E4M3_NAN_BYTE
        assert got_s.view(torch.uint8)[3, 0].item() == E4M3_NAN_BYTE

        got_rt = nvfp4_kv_roundtrip_cuda(x)
        ref_rt = nvfp4_kv_roundtrip(x.cpu())
        _assert_bitwise_or_both_nan(got_rt.cpu(), ref_rt, f"ties/nan/inf {dtype}")
        # Verify -0.0 sign bit survived CUDA round-trip.
        assert torch.signbit(got_rt[0, 8]).item() is True

    @pytest.mark.parametrize("in_dtype", INPUT_DTYPES)
    @pytest.mark.parametrize("out_dtype", INPUT_DTYPES)
    @pytest.mark.parametrize("ste_mode", ["identity", "clamped"])
    def test_roundtrip_cross_dtype_and_ste_backward_bitwise(
        self, in_dtype: torch.dtype, out_dtype: torch.dtype, ste_mode: str
    ):
        gen = torch.Generator(device="cuda").manual_seed(77)
        base = (torch.randn(5, 2, QWEN4_HEAD_DIM, device="cuda", generator=gen) * 4.0).to(in_dtype)
        # Inject an outlier (> 6 * 448 = 2688) and a NaN group to test clamped STE masking.
        base[0, 0, 3] = 3000.0
        base[1, 1, 17] = float("nan")
        grad_out = torch.randn(5, 2, QWEN4_HEAD_DIM, device="cuda", generator=gen).to(out_dtype)

        x_ref = base.cpu().detach().requires_grad_(True)
        y_ref = nvfp4_kv_roundtrip(x_ref, out_dtype=out_dtype, ste_mode=ste_mode)
        y_ref.backward(grad_out.cpu())

        x_cuda = base.detach().requires_grad_(True)
        op = Nvfp4KvQuantCudaOp()
        y_cuda = op(x_cuda, out_dtype=out_dtype, ste_mode=ste_mode)
        y_cuda.backward(grad_out)

        _assert_bitwise_or_both_nan(
            y_cuda.detach().cpu(), y_ref.detach(), f"fwd {in_dtype}->{out_dtype} {ste_mode}"
        )
        assert x_cuda.grad is not None and x_ref.grad is not None
        _assert_bitwise_or_both_nan(
            x_cuda.grad.cpu(), x_ref.grad, f"bwd {in_dtype}->{out_dtype} {ste_mode}"
        )

    def test_non_contiguous_and_unaligned_views(self):
        # Non-contiguous transpose + unaligned slice (offset by 1 BF16 element = 2 bytes).
        gen = torch.Generator(device="cuda").manual_seed(55)
        raw = torch.randn(
            3, 9, 2, QWEN4_HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        x_noncontig = raw.transpose(1, 2)  # [3, 2, 9, 256] non-contiguous
        _assert_bitwise_or_both_nan(
            nvfp4_kv_roundtrip_cuda(x_noncontig).cpu(),
            nvfp4_kv_roundtrip(x_noncontig.cpu()),
            "non-contiguous transpose",
        )

        flat = torch.randn(257, device="cuda", dtype=torch.bfloat16, generator=gen)
        unaligned = flat[1:]  # data_ptr % 16 == 2
        assert unaligned.data_ptr() % 16 != 0
        _assert_bitwise_or_both_nan(
            nvfp4_kv_roundtrip_cuda(unaligned).cpu(),
            nvfp4_kv_roundtrip(unaligned.cpu()),
            "unaligned slice",
        )

    def test_empty_tensor_and_cpu_rejection(self):
        empty = torch.empty(
            0, 2, QWEN4_HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        p, s = nvfp4_kv_quantize_cuda(empty.detach())
        assert p.shape == (0, 2, QWEN4_HEAD_DIM // 2)
        assert s.shape == (0, 2, QWEN4_HEAD_DIM // 16)
        d = nvfp4_kv_dequantize_cuda(p, s, out_dtype=torch.bfloat16)
        assert d.shape == empty.shape
        y = nvfp4_kv_roundtrip_cuda(empty, ste_mode="clamped")
        y.backward(torch.empty_like(y))
        assert empty.grad is not None and empty.grad.shape == empty.shape

        with pytest.raises(RuntimeError, match="CUDA tensor"):
            nvfp4_kv_roundtrip_cuda(torch.randn(2, 16, dtype=torch.bfloat16))

    @pytest.mark.parametrize("ste_mode", ["identity", "clamped"])
    def test_accepts_nn_parameter_fwd_and_ste_backward(self, ste_mode: str):
        gen = torch.Generator(device="cuda").manual_seed(314)
        base = (torch.randn(3, 2, QWEN4_HEAD_DIM, device="cuda", generator=gen) * 4.0).bfloat16()
        base[0, 0, 1] = 3000.0
        grad_out = torch.randn_like(base)

        p_cuda = torch.nn.Parameter(base.clone())
        y_cuda = nvfp4_kv_roundtrip_cuda(p_cuda, ste_mode=ste_mode)
        y_cuda.backward(grad_out)

        p_ref = torch.nn.Parameter(base.cpu().clone())
        y_ref = nvfp4_kv_roundtrip(p_ref, ste_mode=ste_mode)
        y_ref.backward(grad_out.cpu())

        _assert_bitwise_or_both_nan(y_cuda.detach().cpu(), y_ref.detach(), f"param fwd {ste_mode}")
        assert p_cuda.grad is not None and p_ref.grad is not None
        _assert_bitwise_or_both_nan(p_cuda.grad.cpu(), p_ref.grad, f"param bwd {ste_mode}")


class TestNvfp4KvCudaBatchInvariance:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("ste_mode", ["identity", "clamped"])
    def test_batch1_vs_batchN_and_padding_bitwise_fwd_and_bwd(
        self, dtype: torch.dtype, ste_mode: str
    ):
        gen = torch.Generator(device="cuda").manual_seed(999)
        x_single = (torch.randn(1, 2, 128, QWEN4_HEAD_DIM, device="cuda", generator=gen) * 3.0).to(
            dtype
        )
        g_single = torch.randn(1, 2, 128, QWEN4_HEAD_DIM, device="cuda", generator=gen).to(dtype)

        # Batch of 7 with adversarial outliers and NaNs in other batch items.
        x_batch = torch.randn(7, 2, 128, QWEN4_HEAD_DIM, device="cuda", generator=gen).to(dtype)
        x_batch[0] = x_single[0]
        x_batch[3, 1, 5, 0] = 5000.0
        x_batch[5, 0, 9, 12] = float("nan")
        g_batch = torch.randn(7, 2, 128, QWEN4_HEAD_DIM, device="cuda", generator=gen).to(dtype)
        g_batch[0] = g_single[0]

        # Single run
        xs = x_single.detach().requires_grad_(True)
        ys = nvfp4_kv_roundtrip_cuda(xs, ste_mode=ste_mode)
        ys.backward(g_single)

        # Batched run
        xb = x_batch.detach().requires_grad_(True)
        yb = nvfp4_kv_roundtrip_cuda(xb, ste_mode=ste_mode)
        yb.backward(g_batch)

        _assert_bitwise_or_both_nan(
            yb[0:1].detach(), ys.detach(), f"batch invariance fwd {dtype} {ste_mode}"
        )
        assert xb.grad is not None and xs.grad is not None
        _assert_bitwise_or_both_nan(
            xb.grad[0:1], xs.grad, f"batch invariance bwd {dtype} {ste_mode}"
        )

        # Packed quantize invariance
        ps, ss = nvfp4_kv_quantize_cuda(x_single)
        pb, sb = nvfp4_kv_quantize_cuda(x_batch)
        assert torch.equal(pb[0:1], ps)
        assert torch.equal(sb[0:1].view(torch.uint8), ss.view(torch.uint8))
