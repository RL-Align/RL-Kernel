# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU golden reference tests for Qwen4 QSA NVFP4 KV quantization and round-trip."""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.quant import (
    NVFP4_E2M1_GRID,
    NVFP4_E4M3_NAN_BYTE,
    NVFP4_GROUP_SIZE,
    NVFP4_ROW_BYTES_PER_GROUP,
    NVFP4_SCALE_MAX,
    NVFP4_SCALE_MIN,
    VLLM_NVFP4_PR_COMMIT,
    Nvfp4KvQuantOp,
    nvfp4_kv_dequantize,
    nvfp4_kv_quantize,
    nvfp4_kv_roundtrip,
    pack_vllm_nvfp4_row,
    unpack_vllm_nvfp4_row,
)
from rl_engine.reference.quant.nvfp4_kv_quant import (
    E4M3_NAN_BYTE,
    INPUT_DTYPES,
    QWEN4_HEAD_DIM,
)

# Pinned vLLM PR #71659 commit whose test_qsa_reference.py and _store_qat_row
# this reference mirrors bit-for-bit.
PINNED_VLLM_PR71659_COMMIT = "90d317c06a31765c1ab8326ac1afe60533be01a4"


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


def _independent_vllm_qat_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent tie-to-even nearest-grid reference from vLLM PR #71659.

    Pinned to commit ``90d317c06a31765c1ab8326ac1afe60533be01a4``
    (``tests/models/qwen4_exp/test_qsa_reference.py``).
    """
    values = x.float().unflatten(-1, (-1, 16))
    amax = values.abs().amax(-1)
    scale = (amax * (1.0 / 6.0)).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    scale_bytes = torch.where(amax.isfinite(), scale.view(torch.uint8), E4M3_NAN_BYTE)
    scales = scale_bytes.view(torch.float8_e4m3fn)

    # Even codes first so argmin breaks exact midpoint ties to even.
    codes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=x.device)
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    grid = scale.float()[..., None, None] * table[codes]
    magnitudes = codes[(values.abs().unsqueeze(-1) - grid).abs().argmin(-1)]
    nibbles = magnitudes | (values.signbit().to(torch.int64) << 3)
    even, odd = nibbles.unflatten(-1, (8, 2)).unbind(-1)
    packed = (even | (odd << 4)).to(torch.uint8).flatten(-2)
    return packed, scales


class TestNvfp4KvGolden:
    @pytest.mark.parametrize("dtype", INPUT_DTYPES)
    def test_matches_vllm_nearest_even_reference_bitwise(self, dtype: torch.dtype):
        gen = torch.Generator().manual_seed(13)
        x = torch.randn(7, 2, QWEN4_HEAD_DIM, generator=gen).to(dtype)
        # Exercise exact midpoint ties at scale=1.0 and signed zero (from vLLM test_qsa_reference).
        x[0, 0, :16] = torch.tensor(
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
        )
        x[0, 1, 0] = float("nan")
        x[1, 0, 16] = float("inf")
        x[1, 1, 32] = float("-inf")

        packed, scales = nvfp4_kv_quantize(x)
        ref_packed, ref_scales = _independent_vllm_qat_reference(x)

        assert torch.equal(scales.view(torch.uint8), ref_scales.view(torch.uint8))
        finite_groups = x.float().unflatten(-1, (-1, 16)).isfinite().all(dim=-1)
        assert torch.equal(
            packed.unflatten(-1, (-1, 8))[finite_groups],
            ref_packed.unflatten(-1, (-1, 8))[finite_groups],
        )

    def test_exact_ties_and_signed_zero_values(self):
        # With amax=6.0, scale=1.0; verify every tie rounds to nearest even E2M1 code.
        x = torch.tensor(
            [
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
                    -0.25,
                    -0.75,
                    -1.25,
                    -1.75,
                    -2.5,
                    -3.5,
                    -5.0,
                ]
            ],
            dtype=torch.float32,
        )
        y = nvfp4_kv_roundtrip(x)
        expected = torch.tensor(
            [
                [
                    6.0,
                    0.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    4.0,
                    4.0,
                    -0.0,
                    -0.0,
                    -1.0,
                    -1.0,
                    -2.0,
                    -2.0,
                    -4.0,
                    -4.0,
                ]
            ],
            dtype=torch.float32,
        )
        _assert_bitwise_or_both_nan(y, expected, "exact ties and -0.0")
        # Confirm -0.0 sign bit is explicitly preserved.
        assert torch.signbit(y[0, 8]).item() is True
        assert torch.signbit(y[0, 9]).item() is True

    def test_nan_and_inf_isolation_across_groups(self):
        x = torch.ones(2, 32, dtype=torch.bfloat16)
        x[0, 3] = float("nan")
        x[1, 19] = float("inf")

        packed, scales = nvfp4_kv_quantize(x)
        scale_u8 = scales.view(torch.uint8)
        assert scale_u8[0, 0].item() == E4M3_NAN_BYTE
        assert scale_u8[0, 1].item() != E4M3_NAN_BYTE
        assert scale_u8[1, 0].item() != E4M3_NAN_BYTE
        assert scale_u8[1, 1].item() == E4M3_NAN_BYTE

        y = nvfp4_kv_dequantize(packed, scales, out_dtype=torch.bfloat16)
        assert torch.isnan(y[0, :16]).all()
        assert torch.isfinite(y[0, 16:]).all()
        assert torch.isfinite(y[1, :16]).all()
        assert torch.isnan(y[1, 16:]).all()

    def test_amax_0x44e3ffff_scale_uses_reciprocal_mul_not_div(self):
        # Regression vector where amax * fp32(1/6) and amax / 6.0 disagree:
        # amax = 0x44e3ffff (1823.9998779296875) gives 304.0 with * fp32(1/6),
        # an exact E4M3FN midpoint that rounds to even 320.0 (0x7a), matching
        # vLLM _store_qat_row; true division gives 303.99997 -> 288.0 (0x79).
        # FP32 only: BF16/FP16 cannot represent 0x44e3ffff (both round to 1824.0).
        amax = torch.tensor(0x44E3FFFF, dtype=torch.int32).view(torch.float32)
        div_scale = (amax / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
        assert div_scale.view(torch.uint8).item() == 0x79

        x = torch.zeros(1, 16, dtype=torch.float32)
        x[0, 0] = amax
        x[0, 1] = -amax

        packed, scales = nvfp4_kv_quantize(x)
        ref_packed, ref_scales = _independent_vllm_qat_reference(x)
        assert scales.view(torch.uint8)[0, 0].item() == 0x7A
        assert scales.float()[0, 0].item() == 320.0
        assert torch.equal(scales.view(torch.uint8), ref_scales.view(torch.uint8))
        assert torch.equal(packed, ref_packed)

    def test_vllm_row_pack_unpack_roundtrip(self):
        x = torch.randn(3, 2, QWEN4_HEAD_DIM, dtype=torch.bfloat16)
        packed, scales = nvfp4_kv_quantize(x)
        row = pack_vllm_nvfp4_row(packed, scales)
        assert row.shape == (3, 2, 144)
        assert row.dtype == torch.uint8

        packed2, scales2 = unpack_vllm_nvfp4_row(row)
        assert torch.equal(packed, packed2)
        assert torch.equal(scales.view(torch.uint8), scales2.view(torch.uint8))

    @pytest.mark.parametrize("in_dtype", INPUT_DTYPES)
    @pytest.mark.parametrize("out_dtype", INPUT_DTYPES)
    def test_ste_identity_backward(self, in_dtype: torch.dtype, out_dtype: torch.dtype):
        # Pinned identity STE (matching VeOmni kv_round/fp4): dX == grad_out.to(in_dtype)
        # even for outliers (> 6 * 448 = 2688) and NaN groups.
        base = torch.linspace(-3.0, 3.0, 32, dtype=torch.float32).view(2, 16)
        base[0, 0] = 3000.0
        base[1, 5] = float("nan")
        grad_out = torch.linspace(0.5, 2.0, 32, dtype=out_dtype).view(2, 16)

        x_fn = base.to(in_dtype).detach().requires_grad_(True)
        y_fn = nvfp4_kv_roundtrip(x_fn, out_dtype=out_dtype)
        y_fn.backward(grad_out)
        assert x_fn.grad is not None
        _assert_bitwise_or_both_nan(x_fn.grad, grad_out.to(in_dtype), "identity STE fn")

        x_op = base.to(in_dtype).detach().requires_grad_(True)
        op = Nvfp4KvQuantOp()
        y_op = op(x_op, out_dtype=out_dtype)
        y_op.backward(grad_out)
        assert x_op.grad is not None
        _assert_bitwise_or_both_nan(x_op.grad, grad_out.to(in_dtype), "identity STE op")

    def test_empty_and_validation(self):
        empty = torch.empty(0, 2, QWEN4_HEAD_DIM, dtype=torch.bfloat16)
        packed, scales = nvfp4_kv_quantize(empty)
        assert packed.shape == (0, 2, QWEN4_HEAD_DIM // 2)
        assert scales.shape == (0, 2, QWEN4_HEAD_DIM // 16)
        y = nvfp4_kv_roundtrip(empty)
        assert y.shape == empty.shape and y.dtype == empty.dtype

        with pytest.raises(ValueError, match="multiple of 16"):
            nvfp4_kv_quantize(torch.randn(2, 24, dtype=torch.bfloat16))
        with pytest.raises(TypeError, match="BF16, FP16, or FP32"):
            nvfp4_kv_quantize(torch.randn(2, 16, dtype=torch.float64))

    def test_exported_spec_constants_and_nn_parameter_support(self):
        assert VLLM_NVFP4_PR_COMMIT == PINNED_VLLM_PR71659_COMMIT
        assert NVFP4_GROUP_SIZE == 16
        assert NVFP4_SCALE_MIN == 2.0**-9
        assert NVFP4_SCALE_MAX == 448.0
        assert NVFP4_E4M3_NAN_BYTE == 0x7F
        assert NVFP4_ROW_BYTES_PER_GROUP == 9
        assert NVFP4_E2M1_GRID == (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

        gen = torch.Generator().manual_seed(41)
        x = torch.randn(2, 32, generator=gen).bfloat16()
        p_x = torch.nn.Parameter(x.clone())
        packed_p, scales_p = nvfp4_kv_quantize(p_x)
        packed_t, scales_t = nvfp4_kv_quantize(x)
        assert torch.equal(packed_p, packed_t)
        assert torch.equal(scales_p.view(torch.uint8), scales_t.view(torch.uint8))

        y = nvfp4_kv_roundtrip(p_x)
        y.sum().backward()
        assert p_x.grad is not None and p_x.grad.shape == x.shape
