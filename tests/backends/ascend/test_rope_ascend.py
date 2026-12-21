# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend RoPE & canonical position-rule regression tests (CPU-runnable + NPU-gated)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor

import rl_engine.backends.ascend.rope.rope as ascend_rope_mod
import rl_engine.ops.rope.rope as ops_rope_mod
from rl_engine.ops.rope import (
    RoPELayout,
    apply_rope,
    build_rope_cos_sin,
    plan_rope_layout,
    resolve_rotary_dim,
)
from rl_engine.platforms.device import _npu_available
from rl_engine.reference.rope.rope import NativeRoPEOp

QWEN3_THETA = 1_000_000.0


def _ascend_rope_available() -> bool:
    return (
        _npu_available()
        and ascend_rope_mod._NPU_EXT_AVAILABLE
        and hasattr(ascend_rope_mod._C_npu, "rope_apply_ascend")
    )


requires_npu_rope = pytest.mark.skipif(
    not _ascend_rope_available(),
    reason="Ascend NPU and compiled _C_npu.rope_apply_ascend are required.",
)


class _AscendRoPEKernelStub:
    """Exact FP32 Python/PyTorch mirror of ``csrc/ascend/rope_ascend.asc``."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def rope_apply_ascend(self, x: Tensor, cos: Tensor, sin: Tensor, sin_sign: float) -> Tensor:
        assert x.ndim == 2 and x.is_contiguous()
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert cos.device == x.device and sin.device == x.device
        assert cos.dtype == torch.float32 and sin.dtype == torch.float32
        assert cos.ndim == 2 and sin.ndim == 2 and cos.shape == sin.shape
        assert cos.is_contiguous() and sin.is_contiguous()

        num_rows, head_dim = x.shape
        assert head_dim > 0 and head_dim % 2 == 0 and cos.shape[1] == head_dim // 2
        self.calls.append(
            {
                "num_rows": int(num_rows),
                "table_rows": int(cos.shape[0]),
                "head_dim": int(head_dim),
                "sin_sign": float(sin_sign),
                "dtype": x.dtype,
            }
        )
        if num_rows == 0:
            return torch.empty_like(x)

        table_rows = cos.shape[0]
        assert table_rows > 0 and num_rows % table_rows == 0
        half = head_dim // 2
        with torch.no_grad():
            storage_device = (
                x.device
                if isinstance(x.device, torch.device)
                else x.as_subclass(torch.Tensor).device
            )
            row_idx = torch.arange(num_rows, device=storage_device) % table_rows
            c = cos.index_select(0, row_idx)
            s = sin.index_select(0, row_idx) * float(sin_sign)
            x1, x2 = x[:, :half].float(), x[:, half:].float()
            out1 = x1 * c - x2 * s
            out2 = x2 * c + x1 * s
            return torch.cat((out1, out2), dim=-1).to(dtype=x.dtype).contiguous()


@pytest.fixture
def ascend_rope_stub(monkeypatch: pytest.MonkeyPatch):
    """Patch ``RoPEAscendOp`` to execute on CPU through the exact kernel stub."""
    stub = _AscendRoPEKernelStub()
    monkeypatch.setattr(ascend_rope_mod, "_C_npu", stub)
    monkeypatch.setattr(ascend_rope_mod, "_NPU_EXT_AVAILABLE", True)
    monkeypatch.setattr(ascend_rope_mod, "_EXPECTED_DEVICE_TYPE", "cpu")
    return ascend_rope_mod.RoPEAscendOp(), stub


def _fp64_rotate_half_reference(
    x: Tensor,
    positions: Tensor,
    *,
    theta: float,
    rotary_dim: int,
    layout: RoPELayout,
    sin_sign: float = 1.0,
) -> Tensor:
    """Independent FP64 GPT-NeoX rotate-half reference (does not share ops/rope code)."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, half, dtype=torch.float64, device=x.device) / half)
    )
    freqs = positions.to(device=x.device, dtype=torch.float64).unsqueeze(-1) * inv_freq
    cos, sin = freqs.cos(), freqs.sin() * float(sin_sign)

    if layout == "thd":
        cos_b, sin_b = cos.unsqueeze(1), sin.unsqueeze(1)
    elif layout == "bhsd":
        cos_b = cos[None, None, :, :] if positions.ndim == 1 else cos[:, None, :, :]
        sin_b = sin[None, None, :, :] if positions.ndim == 1 else sin[:, None, :, :]
    elif layout == "bshd":
        cos_b = cos[None, :, None, :] if positions.ndim == 1 else cos[:, :, None, :]
        sin_b = sin[None, :, None, :] if positions.ndim == 1 else sin[:, :, None, :]
    elif layout == "sbhd":
        cos_b = (
            cos[:, None, None, :] if positions.ndim == 1 else cos.transpose(0, 1)[:, :, None, :]
        )
        sin_b = (
            sin[:, None, None, :] if positions.ndim == 1 else sin.transpose(0, 1)[:, :, None, :]
        )
    else:
        raise AssertionError(f"Unsupported reference layout: {layout}")

    x64 = x.to(torch.float64)
    x1, x2 = x64[..., :half], x64[..., half:rotary_dim]
    out1 = x1 * cos_b - x2 * sin_b
    out2 = x2 * cos_b + x1 * sin_b
    if rotary_dim == x.shape[-1]:
        return torch.cat((out1, out2), dim=-1)
    return torch.cat((out1, out2, x64[..., rotary_dim:]), dim=-1)


def _randn(shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32, seed: int = 42) -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)


# ---------------------------------------------------------------------------
# 1. Shared helpers & backwards compatibility
# ---------------------------------------------------------------------------


class TestRoPEHelpersAndBackwardsCompat:
    def test_resolve_rotary_dim_modes(self):
        assert resolve_rotary_dim(128) == 128
        assert resolve_rotary_dim(256, rotary_dim=64) == 64
        assert resolve_rotary_dim(256, partial_rotary_factor=0.25) == 64
        assert resolve_rotary_dim(256, rotary_dim=64, partial_rotary_factor=0.25) == 64
        assert resolve_rotary_dim(128, partial_rotary_factor=1.0) == 128

    def test_build_rope_cos_sin_matches_native_reference_bitwise(self):
        positions = torch.tensor([0, 3, 17, 511], dtype=torch.int64)
        cos, sin = build_rope_cos_sin(positions, 128, theta=QWEN3_THETA)
        assert cos.shape == sin.shape == (4, 64) and cos.dtype == sin.dtype == torch.float32

        ref_cos, ref_sin = NativeRoPEOp._compute_cos_sin(
            _randn((1, 2, 4, 128)), positions, theta=QWEN3_THETA
        )
        assert torch.equal(cos, ref_cos[0, 0, :, :64])
        assert torch.equal(sin, ref_sin[0, 0, :, :64])

        cos_p, sin_p = build_rope_cos_sin(
            positions, 256, theta=10_000.0, partial_rotary_factor=0.25
        )
        cos_e, sin_e = build_rope_cos_sin(positions, 256, theta=10_000.0, rotary_dim=64)
        assert cos_p.shape == (4, 32)
        assert torch.equal(cos_p, cos_e) and torch.equal(sin_p, sin_e)

    def test_apply_rope_matches_native_bitwise_fp32(self):
        x = _randn((2, 4, 7, 128), dtype=torch.float32, seed=11)
        pos_1d = torch.tensor([0, 2, 5, 9, 12, 20, 31], dtype=torch.long)
        pos_2d = torch.stack([pos_1d, pos_1d + 100])
        native = NativeRoPEOp()

        assert torch.equal(
            apply_rope(x, pos_1d, theta=QWEN3_THETA),
            native.forward_fp32(x, pos_1d, theta=QWEN3_THETA),
        )
        assert torch.equal(
            apply_rope(x, pos_2d, theta=QWEN3_THETA),
            native.forward_fp32(x, pos_2d, theta=QWEN3_THETA),
        )

    def test_ascend_op_auto_layout_backwards_compatible(self, ascend_rope_stub):
        op, _ = ascend_rope_stub
        pos_1d = torch.arange(6, dtype=torch.long)
        pos_2d = torch.stack([pos_1d + b * 19 for b in range(3)])

        x_sd = _randn((6, 64), seed=1)
        assert torch.equal(op(x_sd, pos_1d, theta=QWEN3_THETA), apply_rope(x_sd, pos_1d))

        x_bsd = _randn((3, 6, 64), seed=2)
        assert torch.equal(op(x_bsd, pos_1d, theta=QWEN3_THETA), apply_rope(x_bsd, pos_1d))
        assert torch.equal(op(x_bsd, pos_2d, theta=QWEN3_THETA), apply_rope(x_bsd, pos_2d))

        x_bhsd = _randn((3, 4, 6, 64), seed=3)
        native = NativeRoPEOp()
        assert torch.equal(
            op(x_bhsd, pos_1d, theta=QWEN3_THETA),
            native.forward_fp32(x_bhsd, pos_1d, theta=QWEN3_THETA),
        )
        assert torch.equal(
            op(x_bhsd, pos_2d, theta=QWEN3_THETA),
            native.forward_fp32(x_bhsd, pos_2d, theta=QWEN3_THETA),
        )


# ---------------------------------------------------------------------------
# 2. Cross-phase bitwise parity (Prefill vs Decode vs Train)
# ---------------------------------------------------------------------------


class TestRoPECrossPhaseBitwiseParity:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("head_dim,rotary_dim", [(128, 128), (256, 64)])
    def test_prefill_decode_train_zero_bit_mismatch(
        self, ascend_rope_stub, dtype: torch.dtype, head_dim: int, rotary_dim: int
    ):
        """Prefill, single-token Decode, and Train layouts must match bitwise at every position."""
        op, _ = ascend_rope_stub
        n_heads, seq_len = 4, 12
        base_bhsd = _randn((1, n_heads, seq_len, head_dim), dtype=dtype, seed=2026)
        base_thd = base_bhsd[0].permute(1, 0, 2).contiguous()
        pos_prefill = torch.arange(seq_len, dtype=torch.long)
        kw: dict[str, Any] = {"theta": QWEN3_THETA, "rotary_dim": rotary_dim}

        # Prefill: [1, H, S, D] and packed [T, H, D]
        prefill_bhsd = op(base_bhsd, pos_prefill, layout="bhsd", **kw)
        prefill_thd = op(base_thd, pos_prefill, layout="thd", **kw)
        assert torch.equal(prefill_thd, prefill_bhsd[0].permute(1, 0, 2).contiguous())
        assert torch.equal(apply_rope(base_bhsd, pos_prefill, layout="bhsd", **kw), prefill_bhsd)
        assert torch.equal(apply_rope(base_thd, pos_prefill, layout="thd", **kw), prefill_thd)

        # Single-token Decode at every logical position k: [1, H, 1, D] and [1, H, D]
        for k in range(seq_len):
            pos_k = torch.tensor([k], dtype=torch.long)
            dec_bhsd = op(base_bhsd[:, :, k : k + 1, :], pos_k, layout="bhsd", **kw)
            dec_thd = op(base_thd[k : k + 1, :, :], pos_k, layout="thd", **kw)
            assert torch.equal(dec_bhsd[0, :, 0, :], prefill_bhsd[0, :, k, :])
            assert torch.equal(dec_thd[0], prefill_thd[k])

        # Train layouts with non-contiguous logical positions across a batch of 2
        idx_b0 = torch.tensor([9, 1, 7, 3, 11], dtype=torch.long)
        idx_b1 = torch.tensor([0, 10, 4, 2, 8], dtype=torch.long)
        pos_2d = torch.stack([idx_b0, idx_b1])
        train_bhsd = torch.stack(
            [base_bhsd[0].index_select(1, idx_b0), base_bhsd[0].index_select(1, idx_b1)], dim=0
        )
        train_bshd = train_bhsd.permute(0, 2, 1, 3).contiguous()
        train_sbhd = train_bhsd.permute(2, 0, 1, 3).contiguous()
        train_thd = torch.cat([train_bshd[0], train_bshd[1]], dim=0)
        train_thd_pos = torch.cat([idx_b0, idx_b1], dim=0)

        out_bhsd = op(train_bhsd, pos_2d, layout="bhsd", **kw)
        out_bshd = op(train_bshd, pos_2d, layout="bshd", **kw)
        out_sbhd = op(train_sbhd, pos_2d, layout="sbhd", **kw)
        out_thd = op(train_thd, train_thd_pos, layout="thd", **kw)

        assert torch.equal(out_bshd, out_bhsd.permute(0, 2, 1, 3).contiguous())
        assert torch.equal(out_sbhd, out_bhsd.permute(2, 0, 1, 3).contiguous())
        assert torch.equal(out_thd[:5], out_bshd[0]) and torch.equal(out_thd[5:], out_bshd[1])
        for b, indices in enumerate((idx_b0, idx_b1)):
            for step, k in enumerate(indices.tolist()):
                assert torch.equal(out_bhsd[b, :, step, :], prefill_bhsd[0, :, k, :])

        # Shared 1D positions on bshd and sbhd
        assert torch.equal(op(train_bshd, idx_b0, layout="bshd", **kw)[0], out_bshd[0])
        assert torch.equal(
            op(train_sbhd, idx_b0, layout="sbhd", **kw)[:, 0, :, :], out_sbhd[:, 0, :, :]
        )

    def test_cross_layout_backward_bitwise_parity(self, ascend_rope_stub):
        op, _ = ascend_rope_stub
        B, H, S, D = 2, 4, 5, 128
        x_bhsd = _randn((B, H, S, D), dtype=torch.bfloat16, seed=31)
        grad_bhsd = _randn((B, H, S, D), dtype=torch.bfloat16, seed=32)
        pos_2d = torch.tensor([[3, 7, 1, 9, 14], [0, 5, 12, 4, 21]], dtype=torch.long)

        def run_bwd(tensor: Tensor, grad: Tensor, positions: Tensor, layout: RoPELayout) -> Tensor:
            inp = tensor.detach().clone().requires_grad_(True)
            op(inp, positions, theta=QWEN3_THETA, layout=layout, rotary_dim=64).backward(grad)
            assert inp.grad is not None
            return inp.grad

        g_bhsd = run_bwd(x_bhsd, grad_bhsd, pos_2d, "bhsd")
        g_bshd = run_bwd(
            x_bhsd.permute(0, 2, 1, 3).contiguous(),
            grad_bhsd.permute(0, 2, 1, 3).contiguous(),
            pos_2d,
            "bshd",
        )
        g_sbhd = run_bwd(
            x_bhsd.permute(2, 0, 1, 3).contiguous(),
            grad_bhsd.permute(2, 0, 1, 3).contiguous(),
            pos_2d,
            "sbhd",
        )
        g_thd = run_bwd(
            x_bhsd.permute(0, 2, 1, 3).contiguous().reshape(B * S, H, D),
            grad_bhsd.permute(0, 2, 1, 3).contiguous().reshape(B * S, H, D),
            pos_2d.reshape(-1),
            "thd",
        )
        assert torch.equal(g_bshd, g_bhsd.permute(0, 2, 1, 3).contiguous())
        assert torch.equal(g_sbhd, g_bhsd.permute(2, 0, 1, 3).contiguous())
        assert torch.equal(g_thd, g_bshd.reshape(B * S, H, D))


# ---------------------------------------------------------------------------
# 3. Packed [T, H, D] regression test
# ---------------------------------------------------------------------------


class TestPackedTHDRegression:
    @pytest.mark.parametrize("T,H", [(5, 4), (7, 6), (4, 8)])
    @pytest.mark.parametrize("rotary_dim", [128, 64])
    def test_thd_token_head_uses_positions_t_forward_and_backward(
        self, ascend_rope_stub, T: int, H: int, rotary_dim: int
    ):
        """Token t, head h must use positions[t] — never the buggy (t * H + h) % T."""
        op, stub = ascend_rope_stub
        D = 128
        x = _randn((T, H, D), dtype=torch.float32, seed=70 + T + H)
        grad_out = _randn((T, H, D), dtype=torch.float32, seed=90 + T + H)
        positions = torch.arange(T, dtype=torch.long) * 13 + 5

        x_req = x.clone().requires_grad_(True)
        out = op(x_req, positions, theta=QWEN3_THETA, layout="thd", rotary_dim=rotary_dim)
        out.backward(grad_out)
        assert x_req.grad is not None

        for t in range(T):
            pos_t = positions[t : t + 1]
            for h in range(H):
                tok = x[t : t + 1, h : h + 1, :].clone().requires_grad_(True)
                tok_out = op(tok, pos_t, theta=QWEN3_THETA, layout="thd", rotary_dim=rotary_dim)
                tok_out.backward(grad_out[t : t + 1, h : h + 1, :])
                assert tok.grad is not None
                assert torch.equal(out[t, h], tok_out[0, 0]), f"fwd mismatch at (t={t}, h={h})"
                assert torch.equal(x_req.grad[t, h], tok.grad[0, 0]), (
                    f"bwd mismatch at (t={t}, h={h})"
                )

        # Explicitly prove this differs from the old buggy naive row % T assignment
        cos, sin = build_rope_cos_sin(positions, D, theta=QWEN3_THETA, rotary_dim=rotary_dim)
        buggy_in = x[..., :rotary_dim].contiguous().reshape(-1, rotary_dim)
        buggy_out = stub.rope_apply_ascend(buggy_in, cos, sin, 1.0).reshape(T, H, rotary_dim)
        assert not torch.equal(out[..., :rotary_dim], buggy_out)

    def test_auto_layout_rejects_mismatched_packed_thd_instead_of_silently_corrupting(
        self, ascend_rope_stub
    ):
        op, _ = ascend_rope_stub
        with pytest.raises(ValueError, match="layout='thd'"):
            op(_randn((5, 4, 64), seed=15), torch.arange(5, dtype=torch.long), theta=QWEN3_THETA)

    @pytest.mark.parametrize("rotary_dim", [8, 4])
    def test_thd_accepts_2d_positions_matching_1d_bitwise_forward_backward_and_cache(
        self, ascend_rope_stub, monkeypatch: pytest.MonkeyPatch, rotary_dim: int
    ):
        """Packed [6, 3, 8] with layout='thd' must accept 2D [2, 3] and [1, 6] positions."""
        op, _ = ascend_rope_stub
        x = _randn((6, 3, 8), dtype=torch.float32, seed=123)
        grad_out = _randn((6, 3, 8), dtype=torch.float32, seed=124)
        pos_1d = torch.tensor([0, 3, 7, 1, 5, 11], dtype=torch.long)
        pos_2x3 = pos_1d.reshape(2, 3)
        pos_1x6 = pos_1d.reshape(1, 6)
        pos_noncontig = pos_1d.reshape(3, 2).T  # shape [2, 3], non-contiguous
        assert not pos_noncontig.is_contiguous()

        def run_fwd_bwd(fn, positions: Tensor, **extra: Any) -> tuple[Tensor, Tensor]:
            inp = x.clone().requires_grad_(True)
            out = fn(
                inp,
                positions,
                theta=QWEN3_THETA,
                layout="thd",
                rotary_dim=rotary_dim,
                **extra,
            )
            out.backward(grad_out)
            assert inp.grad is not None
            return out, inp.grad

        for fn in (op, apply_rope):
            ref_out, ref_grad = run_fwd_bwd(fn, pos_1d)
            for pos_2d in (pos_2x3, pos_1x6):
                got_out, got_grad = run_fwd_bwd(fn, pos_2d)
                assert torch.equal(got_out, ref_out)
                assert torch.equal(got_grad, ref_grad)

            # Non-contiguous 2D positions flatten in logical row-major order
            nc_out, nc_grad = run_fwd_bwd(fn, pos_noncontig)
            nc_ref_out, nc_ref_grad = run_fwd_bwd(fn, pos_noncontig.reshape(-1))
            assert torch.equal(nc_out, nc_ref_out)
            assert torch.equal(nc_grad, nc_ref_grad)

        # Precomputed cos/sin with 2D positions on layout='thd' must not recompute trig
        cos, sin = build_rope_cos_sin(pos_2x3, 8, theta=QWEN3_THETA, rotary_dim=rotary_dim)
        cos_1d, sin_1d = build_rope_cos_sin(pos_1d, 8, theta=QWEN3_THETA, rotary_dim=rotary_dim)
        assert torch.equal(cos, cos_1d) and torch.equal(sin, sin_1d)

        def _forbid_trig(*args, **kwargs):
            raise AssertionError("build_rope_cos_sin must not be called when cos/sin are provided")

        monkeypatch.setattr(ops_rope_mod, "build_rope_cos_sin", _forbid_trig)
        ref_out_asc, ref_grad_asc = run_fwd_bwd(op, pos_1d, cos=cos, sin=sin)
        for pos_2d in (pos_2x3, pos_1x6):
            got_out, got_grad = run_fwd_bwd(op, pos_2d, cos=cos, sin=sin)
            assert torch.equal(got_out, ref_out_asc)
            assert torch.equal(got_grad, ref_grad_asc)

    def test_thd_2d_positions_fail_closed_on_mismatched_shape_rank_and_negative(
        self, ascend_rope_stub
    ):
        op, _ = ascend_rope_stub
        x = _randn((6, 3, 8), dtype=torch.float32, seed=125)

        for bad_shape in ((2, 4), (2, 6), (0, 6)):
            bad_pos = torch.zeros(bad_shape, dtype=torch.long)
            with pytest.raises(ValueError, match="incompatible"):
                op(x, bad_pos, layout="thd")
            with pytest.raises(ValueError, match="incompatible"):
                apply_rope(x, bad_pos, layout="thd")

        # >2D rank fails closed even when numel == T
        pos_3d = torch.arange(6, dtype=torch.long).reshape(1, 2, 3)
        with pytest.raises(ValueError, match="positions must be"):
            op(x, pos_3d, layout="thd")

        # Negative positions fail closed for both 1D and 2D
        with pytest.raises(ValueError, match="non-negative"):
            op(x, torch.tensor([-1, 0, 1, 2, 3, 4], dtype=torch.long), layout="thd")
        with pytest.raises(ValueError, match="non-negative"):
            op(x, torch.tensor([[0, 1, -2], [3, 4, 5]], dtype=torch.long), layout="thd")

        # Empty packed [0, 3, 8] accepts empty 2D positions [0, 3] and [2, 0]
        x_empty = torch.empty((0, 3, 8), dtype=torch.float32, requires_grad=True)
        out_empty = op(x_empty, torch.empty((0, 3), dtype=torch.long), layout="thd")
        assert out_empty.shape == (0, 3, 8)
        out_empty.backward(torch.empty_like(out_empty))
        assert x_empty.grad is not None and x_empty.grad.shape == (0, 3, 8)


# ---------------------------------------------------------------------------
# 4. Partial RoPE (accuracy vs FP64 reference + bitwise pass-through tail)
# ---------------------------------------------------------------------------


class TestPartialRoPE:
    @pytest.mark.parametrize(
        "dtype,atol,rtol",
        [(torch.float32, 1e-5, 1e-5), (torch.float16, 1e-3, 1e-3), (torch.bfloat16, 2e-2, 1.6e-2)],
    )
    @pytest.mark.parametrize(
        "head_dim,rotary_dim,partial_rotary_factor",
        [(256, 64, None), (256, None, 0.25), (128, 128, None)],
    )
    def test_partial_and_full_rope_forward_backward_and_passthrough_tail(
        self,
        ascend_rope_stub,
        dtype: torch.dtype,
        atol: float,
        rtol: float,
        head_dim: int,
        rotary_dim: int | None,
        partial_rotary_factor: float | None,
    ):
        op, stub = ascend_rope_stub
        resolved_r = resolve_rotary_dim(
            head_dim, rotary_dim=rotary_dim, partial_rotary_factor=partial_rotary_factor
        )
        x = _randn((2, 4, 7, head_dim), dtype=dtype, seed=404)
        grad_out = _randn((2, 4, 7, head_dim), dtype=dtype, seed=405)
        positions = torch.tensor([0, 4, 11, 23, 37, 51, 63], dtype=torch.long)

        x_req = x.clone().requires_grad_(True)
        out = op(
            x_req,
            positions,
            theta=QWEN3_THETA,
            layout="bhsd",
            rotary_dim=rotary_dim,
            partial_rotary_factor=partial_rotary_factor,
        )
        out.backward(grad_out)
        assert x_req.grad is not None

        assert len(stub.calls) == 2
        assert stub.calls[0]["head_dim"] == resolved_r and stub.calls[0]["sin_sign"] == 1.0
        assert stub.calls[1]["head_dim"] == resolved_r and stub.calls[1]["sin_sign"] == -1.0

        ref_fwd = _fp64_rotate_half_reference(
            x, positions, theta=QWEN3_THETA, rotary_dim=resolved_r, layout="bhsd", sin_sign=1.0
        )
        ref_bwd = _fp64_rotate_half_reference(
            grad_out,
            positions,
            theta=QWEN3_THETA,
            rotary_dim=resolved_r,
            layout="bhsd",
            sin_sign=-1.0,
        )
        assert torch.allclose(out.to(torch.float64), ref_fwd, atol=atol, rtol=rtol)
        assert torch.allclose(x_req.grad.to(torch.float64), ref_bwd, atol=atol, rtol=rtol)

        if resolved_r < head_dim:
            assert torch.equal(out[..., resolved_r:], x[..., resolved_r:])
            assert torch.equal(x_req.grad[..., resolved_r:], grad_out[..., resolved_r:])

    def test_non_contiguous_input_and_grad_with_partial_rope(self, ascend_rope_stub):
        op, _ = ascend_rope_stub
        q_view = _randn((6, 3, 4, 256), dtype=torch.bfloat16, seed=505)[:, 0, :, :]
        grad_view = _randn((6, 3, 4, 256), dtype=torch.bfloat16, seed=506)[:, 0, :, :]
        assert not q_view.is_contiguous() and not grad_view.is_contiguous()
        positions = torch.tensor([10, 11, 12, 0, 1, 2], dtype=torch.long)

        q_req = q_view.detach().requires_grad_(True)
        out = op(q_req, positions, theta=QWEN3_THETA, layout="thd", rotary_dim=64)
        out.backward(grad_view)

        q_contig = q_view.contiguous().detach().requires_grad_(True)
        out_contig = op(q_contig, positions, theta=QWEN3_THETA, layout="thd", rotary_dim=64)
        out_contig.backward(grad_view.contiguous())

        assert torch.equal(out, out_contig)
        assert q_req.grad is not None and q_contig.grad is not None
        assert torch.equal(q_req.grad, q_contig.grad)

    @pytest.mark.parametrize("head_dim,rotary_dim", [(128, 128), (256, 64)])
    @pytest.mark.parametrize("layout", ["bhsd", "thd"])
    def test_create_graph_higher_order_gradients_partial_and_full_rope(
        self,
        ascend_rope_stub,
        head_dim: int,
        rotary_dim: int,
        layout: RoPELayout,
    ):
        """Higher-order autograd (create_graph=True) must preserve rotated-slice gradients."""
        op, stub = ascend_rope_stub
        shape = (2, 4, 5, head_dim) if layout == "bhsd" else (5, 4, head_dim)
        x_base = _randn(shape, dtype=torch.float32, seed=510 + rotary_dim)
        weights = _randn(shape, dtype=torch.float32, seed=520 + rotary_dim)
        probe = _randn(shape, dtype=torch.float32, seed=530 + rotary_dim)
        positions = torch.tensor([2, 7, 13, 29, 41], dtype=torch.long)

        x_asc = x_base.clone().requires_grad_(True)
        out_asc = op(x_asc, positions, theta=QWEN3_THETA, layout=layout, rotary_dim=rotary_dim)
        loss_asc = (0.5 * (out_asc**2) * weights).sum()
        (grad1_asc,) = torch.autograd.grad(loss_asc, x_asc, create_graph=True)
        assert grad1_asc.requires_grad
        # create_graph=True backward routes through differentiable apply_rope_2d_fp32, not the
        # non-differentiable native kernel stub (only forward invoked the stub so far).
        assert len(stub.calls) == 1
        (grad2_asc,) = torch.autograd.grad((grad1_asc * probe).sum(), x_asc)
        assert grad2_asc[..., :rotary_dim].abs().max().item() > 0.0

        # Compare bitwise against pure-PyTorch apply_rope
        x_ref = x_base.clone().requires_grad_(True)
        out_ref = apply_rope(
            x_ref, positions, theta=QWEN3_THETA, layout=layout, rotary_dim=rotary_dim
        )
        loss_ref = (0.5 * (out_ref**2) * weights).sum()
        (grad1_ref,) = torch.autograd.grad(loss_ref, x_ref, create_graph=True)
        (grad2_ref,) = torch.autograd.grad((grad1_ref * probe).sum(), x_ref)

        assert torch.equal(grad1_asc, grad1_ref)
        assert torch.equal(grad2_asc, grad2_ref)

        # Independent FP64 analytical Hessian-vector product: R^T (weights * R(probe))
        rot_probe = _fp64_rotate_half_reference(
            probe, positions, theta=QWEN3_THETA, rotary_dim=rotary_dim, layout=layout, sin_sign=1.0
        )
        hvp_fp64 = _fp64_rotate_half_reference(
            (rot_probe * weights.to(torch.float64)),
            positions,
            theta=QWEN3_THETA,
            rotary_dim=rotary_dim,
            layout=layout,
            sin_sign=-1.0,
        )
        assert torch.allclose(grad2_asc.to(torch.float64), hvp_fp64, atol=1e-5, rtol=1e-5)

    def test_create_graph_empty_input_preserves_graph(self, ascend_rope_stub):
        op, stub = ascend_rope_stub
        x = torch.empty((0, 4, 128), dtype=torch.float32, requires_grad=True)
        pos = torch.empty((0,), dtype=torch.long)
        out = op(x, pos, layout="thd", rotary_dim=64)
        (grad1,) = torch.autograd.grad((out**2).sum(), x, create_graph=True)
        assert grad1.shape == x.shape and grad1.requires_grad
        assert len(stub.calls) == 0

    def test_restore_rope_supports_precomputed_cos_sin_without_positions(self):
        x_bhsd = _randn((2, 3, 5, 128), dtype=torch.float32, seed=540)
        pos = torch.arange(5, dtype=torch.long)
        cos, sin = build_rope_cos_sin(pos, 128, theta=QWEN3_THETA, rotary_dim=64)

        x_rot_2d, cos_t, sin_t = ascend_rope_mod._rope_table(
            x_bhsd, None, QWEN3_THETA, layout="bhsd", rotary_dim=64, cos=cos, sin=sin
        )
        assert x_rot_2d.shape == (2 * 3 * 5, 64)
        restored = ascend_rope_mod._restore_rope(
            x_rot_2d, x_bhsd, None, layout="bhsd", rotary_dim=64, cos=cos_t, sin=sin_t
        )
        assert torch.equal(restored, x_bhsd)

        x_thd = _randn((5, 3, 128), dtype=torch.float32, seed=541)
        x_thd_2d, _, _ = ascend_rope_mod._rope_table(
            x_thd, None, QWEN3_THETA, layout="thd", rotary_dim=64, cos=cos, sin=sin
        )
        assert torch.equal(
            ascend_rope_mod._restore_rope(
                x_thd_2d, x_thd, None, layout="thd", rotary_dim=64, cos=cos, sin=sin
            ),
            x_thd,
        )

        with pytest.raises(ValueError, match="positions must be provided"):
            ascend_rope_mod._restore_rope(x_rot_2d, x_bhsd, None, layout="bhsd", rotary_dim=64)


# ---------------------------------------------------------------------------
# 5. Long-sequence offsets, precomputed cos/sin caches, and empty tensors
# ---------------------------------------------------------------------------


class TestLongSequencePrecomputedAndEmpty:
    @pytest.mark.parametrize("offset", [8192, 32768, 131072])
    def test_long_sequence_offsets_and_precomputed_cos_sin_parity(
        self, ascend_rope_stub, monkeypatch: pytest.MonkeyPatch, offset: int
    ):
        op, _ = ascend_rope_stub
        H, S, D, R = 4, 8, 256, 64
        x_bhsd = _randn((1, H, S, D), dtype=torch.bfloat16, seed=offset)
        grad_out = _randn((1, H, S, D), dtype=torch.bfloat16, seed=offset + 1)
        positions = torch.arange(offset, offset + S, dtype=torch.long)

        x_otf = x_bhsd.clone().requires_grad_(True)
        out_otf = op(x_otf, positions, theta=QWEN3_THETA, layout="bhsd", rotary_dim=R)
        out_otf.backward(grad_out)

        # Single-token decode at the last position matches prefill bitwise
        last_pos = torch.tensor([offset + S - 1], dtype=torch.long)
        dec_last = op(
            x_bhsd[:, :, -1:, :], last_pos, theta=QWEN3_THETA, layout="bhsd", rotary_dim=R
        )
        assert torch.equal(dec_last[0, :, 0, :], out_otf[0, :, -1, :])

        # Precompute FP32 cos/sin cache, then forbid trig recomputation
        cos, sin = build_rope_cos_sin(positions, D, theta=QWEN3_THETA, rotary_dim=R)
        assert cos.shape == sin.shape == (S, R // 2) and cos.dtype == torch.float32

        def _forbid_trig(*args, **kwargs):
            raise AssertionError("build_rope_cos_sin must not be called when cos/sin are provided")

        monkeypatch.setattr(ops_rope_mod, "build_rope_cos_sin", _forbid_trig)

        x_pre = x_bhsd.clone().requires_grad_(True)
        out_pre = op(x_pre, positions, layout="bhsd", rotary_dim=R, cos=cos, sin=sin)
        out_pre.backward(grad_out)
        assert torch.equal(out_pre, out_otf)
        assert x_pre.grad is not None and x_otf.grad is not None
        assert torch.equal(x_pre.grad, x_otf.grad)

        # Cache-only path (positions=None) on bhsd and packed thd
        assert torch.equal(op(x_bhsd, None, layout="bhsd", rotary_dim=R, cos=cos, sin=sin), out_otf)
        x_thd = x_bhsd[0].permute(1, 0, 2).contiguous()
        assert torch.equal(
            op(x_thd, None, layout="thd", rotary_dim=R, cos=cos, sin=sin),
            out_otf[0].permute(1, 0, 2).contiguous(),
        )

    @pytest.mark.parametrize(
        "shape,pos_shape,layout",
        [
            ((2, 4, 0, 128), (0,), "bhsd"),
            ((0, 4, 5, 128), (5,), "bhsd"),
            ((0, 4, 5, 128), (0, 5), "bhsd"),
            ((0, 4, 0, 128), (0,), "auto"),
            ((2, 0, 4, 128), (0,), "bshd"),
            ((0, 2, 4, 128), (0,), "sbhd"),
            ((0, 4, 128), (0,), "thd"),
        ],
    )
    def test_empty_inputs_skip_kernel_and_preserve_autograd(
        self,
        ascend_rope_stub,
        shape: tuple[int, ...],
        pos_shape: tuple[int, ...],
        layout: RoPELayout,
    ):
        op, stub = ascend_rope_stub
        x = torch.empty(shape, dtype=torch.bfloat16, requires_grad=True)
        positions = (
            torch.empty(pos_shape, dtype=torch.long)
            if len(pos_shape) == 2
            else torch.arange(pos_shape[0], dtype=torch.long)
        )

        out = op(x, positions, theta=QWEN3_THETA, layout=layout, rotary_dim=64)
        assert out.shape == shape and out.dtype == torch.bfloat16 and out.device == x.device
        out.backward(torch.empty_like(out))
        assert x.grad is not None and x.grad.shape == shape and x.grad.dtype == torch.bfloat16
        assert len(stub.calls) == 0, "empty tensors must not launch _C_npu.rope_apply_ascend"

        x2 = torch.empty(shape, dtype=torch.bfloat16, requires_grad=True)
        out2 = apply_rope(x2, positions, theta=QWEN3_THETA, layout=layout, rotary_dim=64)
        assert out2.shape == shape
        out2.backward(torch.empty_like(out2))
        assert x2.grad is not None and x2.grad.shape == shape


# ---------------------------------------------------------------------------
# 6. Fail-closed validation
# ---------------------------------------------------------------------------


class TestFailClosedValidation:
    def test_rotary_dim_and_partial_factor_validation(self):
        with pytest.raises(ValueError, match="even"):
            resolve_rotary_dim(128, rotary_dim=63)
        for bad_dim in (0, -8, 130):
            with pytest.raises(ValueError):
                resolve_rotary_dim(128, rotary_dim=bad_dim)
        with pytest.raises(ValueError, match="Conflicting"):
            resolve_rotary_dim(256, rotary_dim=64, partial_rotary_factor=0.5)
        for bad_factor in (0.0, -0.25, 1.25, float("nan"), float("inf"), 0.3):
            with pytest.raises(ValueError):
                resolve_rotary_dim(128, partial_rotary_factor=bad_factor)
        with pytest.raises(ValueError, match="even"):
            resolve_rotary_dim(63)

    def test_cos_sin_shape_dtype_and_device_validation(self, ascend_rope_stub):
        op, _ = ascend_rope_stub
        x = _randn((1, 4, 6, 128), dtype=torch.bfloat16)
        pos = torch.arange(6, dtype=torch.long)
        cos_ok, sin_ok = build_rope_cos_sin(pos, 128, rotary_dim=64)

        with pytest.raises(ValueError, match="both be provided"):
            op(x, pos, layout="bhsd", rotary_dim=64, cos=cos_ok, sin=None)
        with pytest.raises(ValueError, match="both be provided"):
            op(x, pos, layout="bhsd", rotary_dim=64, cos=None, sin=sin_ok)
        with pytest.raises(ValueError, match="shape"):
            op(x, pos, layout="bhsd", rotary_dim=64, cos=cos_ok[:5], sin=sin_ok[:5])
        with pytest.raises(ValueError, match="shape"):
            op(x, pos, layout="bhsd", rotary_dim=128, cos=cos_ok, sin=sin_ok)
        for bad_dtype in (torch.float16, torch.bfloat16, torch.float64):
            with pytest.raises(TypeError, match="float32"):
                op(
                    x,
                    pos,
                    layout="bhsd",
                    rotary_dim=64,
                    cos=cos_ok.to(bad_dtype),
                    sin=sin_ok.to(bad_dtype),
                )
        cos_meta = torch.empty((6, 32), dtype=torch.float32, device="meta")
        sin_meta = torch.empty((6, 32), dtype=torch.float32, device="meta")
        with pytest.raises(ValueError, match="device"):
            op(x, pos, layout="bhsd", rotary_dim=64, cos=cos_meta, sin=sin_meta)
        with pytest.raises(ValueError, match="positions must be provided"):
            op(x, None, layout="bhsd", rotary_dim=64)

    def test_layout_positions_theta_and_dtype_validation(self, ascend_rope_stub):
        op, _ = ascend_rope_stub
        x_4d, x_3d = _randn((2, 4, 6, 64)), _randn((6, 4, 64))
        pos = torch.arange(6, dtype=torch.long)

        with pytest.raises(ValueError, match="Unsupported RoPE layout"):
            plan_rope_layout(x_4d, pos, layout="nhd")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="3D"):
            op(x_4d, pos, layout="thd")
        with pytest.raises(ValueError, match="incompatible"):
            op(x_3d, torch.zeros(2, 6, dtype=torch.long), layout="thd")
        with pytest.raises(ValueError, match="positions must be"):
            op(x_3d, torch.zeros(1, 2, 3, dtype=torch.long), layout="thd")
        with pytest.raises(ValueError, match="non-negative"):
            op(x_4d, torch.tensor([0, 1, -1, 3, 4, 5], dtype=torch.long), layout="bhsd")
        with pytest.raises(ValueError, match="4D"):
            op(x_3d, pos, layout="bshd")
        with pytest.raises(TypeError, match="integer dtype"):
            op(x_4d, pos.float(), layout="bhsd")
        with pytest.raises(ValueError, match="theta"):
            op(x_4d, pos, theta=-1.0, layout="bhsd")
        with pytest.raises(TypeError, match="fp16, bf16, and fp32"):
            op(x_4d.double(), pos, layout="bhsd")

    def test_rejects_non_npu_device_unpatched(self, monkeypatch: pytest.MonkeyPatch):
        """Real _EXPECTED_DEVICE_TYPE='npu' must fail closed on CPU tensors."""
        monkeypatch.setattr(ascend_rope_mod, "_C_npu", _AscendRoPEKernelStub())
        monkeypatch.setattr(ascend_rope_mod, "_NPU_EXT_AVAILABLE", True)
        op = ascend_rope_mod.RoPEAscendOp()
        with pytest.raises(RuntimeError, match="requires an NPU tensor"):
            op(_randn((1, 2, 4, 64)), torch.arange(4, dtype=torch.long))

    @pytest.mark.parametrize(
        "ext_available,c_npu_obj",
        [(False, None), (True, SimpleNamespace())],
    )
    def test_npu_missing_native_kernel_fails_closed_without_pytorch_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        ext_available: bool,
        c_npu_obj: Any,
    ):
        """apply_rope on NPU must fail closed if _C_npu.rope_apply_ascend is missing."""

        class _FakeNPUTensor(torch.Tensor):
            @property
            def device(self):  # type: ignore[override]
                return SimpleNamespace(type="npu")

        def _forbid_pytorch_fallback(*args, **kwargs):
            raise AssertionError("apply_rope must not silently fall back to PyTorch on NPU")

        monkeypatch.setattr(ascend_rope_mod, "_NPU_EXT_AVAILABLE", ext_available)
        monkeypatch.setattr(ascend_rope_mod, "_C_npu", c_npu_obj)
        monkeypatch.setattr(ops_rope_mod, "apply_rope_pytorch", _forbid_pytorch_fallback)

        fake_npu_x = _FakeNPUTensor._make_subclass(
            _FakeNPUTensor, _randn((1, 2, 4, 8), dtype=torch.bfloat16)
        )
        fake_npu_empty = _FakeNPUTensor._make_subclass(
            _FakeNPUTensor, torch.empty((0, 2, 4, 8), dtype=torch.bfloat16)
        )
        pos = torch.arange(4, dtype=torch.long)

        with pytest.raises(RuntimeError, match="rope_apply_ascend is not compiled"):
            apply_rope(fake_npu_x, pos)
        with pytest.raises(RuntimeError, match="rope_apply_ascend is not compiled"):
            ascend_rope_mod.apply_rope_ascend(fake_npu_x, pos)
        with pytest.raises(RuntimeError, match="rope_apply_ascend is not compiled"):
            ascend_rope_mod.apply_rope_ascend(fake_npu_empty, pos)

    def test_accelerator_positions_skip_d2h_sync_unless_explicitly_validated(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Non-CPU positions must not trigger D2H sync (bool/item/any/<0) on the hot path."""
        fake_npu_device = SimpleNamespace(type="npu")

        class _NoSyncNPUTensor(torch.Tensor):
            @property
            def device(self):  # type: ignore[override]
                return fake_npu_device

            def __bool__(self) -> bool:
                raise AssertionError("Unexpected D2H host sync via bool(tensor)")

            def item(self):
                raise AssertionError("Unexpected D2H host sync via tensor.item()")

            def tolist(self):
                raise AssertionError("Unexpected D2H host sync via tensor.tolist()")

            def any(self, *args, **kwargs):
                raise AssertionError("Unexpected D2H host sync via tensor.any()")

            def __lt__(self, other):
                raise AssertionError("Unexpected D2H host sync via tensor < other")

        class _FakeNPUTensor(torch.Tensor):
            @property
            def device(self):  # type: ignore[override]
                return fake_npu_device

        pos_cpu = torch.tensor([0, 2, 5, 9], dtype=torch.long)
        x_cpu = _randn((1, 2, 4, 16), dtype=torch.float32, seed=601)
        cos_cpu, sin_cpu = build_rope_cos_sin(pos_cpu, 16, theta=QWEN3_THETA, rotary_dim=8)

        pos_npu = _NoSyncNPUTensor._make_subclass(_NoSyncNPUTensor, pos_cpu)
        x_npu = _NoSyncNPUTensor._make_subclass(_NoSyncNPUTensor, x_cpu)
        cos_npu = _NoSyncNPUTensor._make_subclass(_NoSyncNPUTensor, cos_cpu)
        sin_npu = _NoSyncNPUTensor._make_subclass(_NoSyncNPUTensor, sin_cpu)

        # Layout planning, cache building, and prepare_rope_inputs must not sync on NPU tensors
        plan = plan_rope_layout(x_npu, pos_npu, layout="bhsd", rotary_dim=8)
        assert plan.table_rows == 4 and plan.rotary_dim == 8

        cos_built, sin_built = build_rope_cos_sin(
            pos_npu, 16, theta=QWEN3_THETA, rotary_dim=8, device="cpu"
        )
        assert torch.equal(cos_built, cos_cpu) and torch.equal(sin_built, sin_cpu)

        _, cos_prep, sin_prep = ops_rope_mod.prepare_rope_inputs(
            x_npu, pos_npu, layout="bhsd", rotary_dim=8, cos=cos_npu, sin=sin_npu
        )
        assert torch.equal(cos_prep, cos_cpu) and torch.equal(sin_prep, sin_cpu)

        # End-to-end RoPEAscendOp with real _EXPECTED_DEVICE_TYPE='npu' and precomputed cos/sin
        stub = _AscendRoPEKernelStub()
        monkeypatch.setattr(ascend_rope_mod, "_C_npu", stub)
        monkeypatch.setattr(ascend_rope_mod, "_NPU_EXT_AVAILABLE", True)
        op = ascend_rope_mod.RoPEAscendOp()
        out_npu = op(x_npu, pos_npu, layout="bhsd", rotary_dim=8, cos=cos_npu, sin=sin_npu)
        ref_cpu = apply_rope(x_cpu, pos_cpu, theta=QWEN3_THETA, layout="bhsd", rotary_dim=8)
        assert torch.equal(out_npu, ref_cpu)

        # Metadata checks still fail closed without touching device values
        with pytest.raises(TypeError, match="integer dtype"):
            plan_rope_layout(
                x_npu,
                _NoSyncNPUTensor._make_subclass(_NoSyncNPUTensor, pos_cpu.float()),
                layout="bhsd",
            )
        with pytest.raises(ValueError, match="positions must be"):
            plan_rope_layout(
                x_npu,
                _NoSyncNPUTensor._make_subclass(_NoSyncNPUTensor, pos_cpu.reshape(1, 2, 2)),
                layout="bhsd",
            )

        # Explicit opt-in validate_positions=True validates negative values on accelerator tensors
        neg_npu = _FakeNPUTensor._make_subclass(
            _FakeNPUTensor, torch.tensor([0, -1, 2, 3], dtype=torch.long)
        )
        plan_rope_layout(x_npu, neg_npu, layout="bhsd")  # default skips value sync on NPU
        with pytest.raises(ValueError, match="non-negative"):
            plan_rope_layout(x_npu, neg_npu, layout="bhsd", validate_positions=True)
        with pytest.raises(ValueError, match="non-negative"):
            build_rope_cos_sin(neg_npu, 16, device="cpu", validate_positions=True)

        # Explicit opt-out validate_positions=False skips value check even on CPU
        neg_cpu = torch.tensor([0, -1, 2, 3], dtype=torch.long)
        plan_rope_layout(x_cpu, neg_cpu, layout="bhsd", validate_positions=False)
        with pytest.raises(TypeError, match="validate_positions"):
            plan_rope_layout(x_cpu, pos_cpu, layout="bhsd", validate_positions="yes")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 7. Real Ascend NPU tests (skipped on non-NPU hosts)
# ---------------------------------------------------------------------------


@requires_npu_rope
class TestRoPEAscendNPU:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_npu_cross_phase_and_thd_bitwise_parity(self, dtype: torch.dtype):
        op = ascend_rope_mod.RoPEAscendOp()
        base_bhsd = _randn((1, 4, 10, 256), dtype=dtype, seed=700).to("npu")
        pos = torch.arange(10, dtype=torch.long, device="npu")
        prefill = op(base_bhsd, pos, theta=QWEN3_THETA, layout="bhsd", rotary_dim=64)

        out_thd = op(
            base_bhsd[0].permute(1, 0, 2).contiguous(),
            pos,
            theta=QWEN3_THETA,
            layout="thd",
            rotary_dim=64,
        )
        assert torch.equal(out_thd, prefill[0].permute(1, 0, 2).contiguous())

        dec = op(
            base_bhsd[:, :, 7:8, :],
            torch.tensor([7], dtype=torch.long, device="npu"),
            theta=QWEN3_THETA,
            layout="bhsd",
            rotary_dim=64,
        )
        assert torch.equal(dec[0, :, 0, :], prefill[0, :, 7, :])

    def test_npu_partial_rope_and_precomputed_long_offset(self):
        op = ascend_rope_mod.RoPEAscendOp()
        x = _randn((2, 4, 8, 256), dtype=torch.bfloat16, seed=701).to("npu")
        grad_out = _randn((2, 4, 8, 256), dtype=torch.bfloat16, seed=702).to("npu")
        positions = torch.arange(32768, 32768 + 8, dtype=torch.long, device="npu")
        cos, sin = build_rope_cos_sin(
            positions, 256, theta=QWEN3_THETA, partial_rotary_factor=0.25, device=x.device
        )

        x_otf = x.clone().requires_grad_(True)
        out_otf = op(x_otf, positions, theta=QWEN3_THETA, layout="bhsd", rotary_dim=64)
        out_otf.backward(grad_out)

        x_pre = x.clone().requires_grad_(True)
        out_pre = op(x_pre, positions, layout="bhsd", rotary_dim=64, cos=cos, sin=sin)
        out_pre.backward(grad_out)

        assert torch.equal(out_otf, out_pre) and torch.equal(out_otf[..., 64:], x[..., 64:])
        assert x_otf.grad is not None and x_pre.grad is not None
        assert torch.equal(x_otf.grad, x_pre.grad)
        assert torch.equal(x_otf.grad[..., 64:], grad_out[..., 64:])

    def test_npu_empty_thd_input(self):
        op = ascend_rope_mod.RoPEAscendOp()
        x = torch.empty((0, 4, 128), dtype=torch.bfloat16, device="npu", requires_grad=True)
        positions = torch.empty((0,), dtype=torch.long, device="npu")
        out = op(x, positions, layout="thd", rotary_dim=64)
        assert out.shape == (0, 4, 128)
        out.backward(torch.empty_like(out))
        assert x.grad is not None and x.grad.shape == (0, 4, 128)
