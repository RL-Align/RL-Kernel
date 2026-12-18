# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for QW4-20 partial-rotary interleaved mRoPE (PyTorch golden + CUDA).

Validates:
- Qwen4-35B-A3B contract: head_dim=256, rotary_dim=64, theta=1e7,
  interleaved mRoPE section [11, 11, 10] for text and 3-axis vision positions.
- Axis-selection equivalence with vLLM's apply_interleaved_rope / HF's
  apply_interleaved_mrope (interleaved) and split-and-concat (non-interleaved).
- Bitwise equivalence with RL-Kernel's FP32-cache / FP32-compute strict mRoPE
  contract (rebinds both train and rollout sides).
- Quantified non-zero ULP drift between the strict FP32 contract and native
  vLLM/HF model-dtype BF16/FP16 rotation arithmetic (both per-op rounding as in
  HF eager / vLLM forward_native and FMA-contracted rotation as in vLLM Triton),
  documenting and pinning the expected native-vs-strict drift.
- Bitwise passthrough preservation on [rotary_dim, head_dim) (including -0.0).
- Training [B, H, S, D] vs packed rollout [T, H, D] bitwise parity.
- Forward and orthogonal backward bitwise parity between CUDA and PyTorch golden.
- Axis-A bitwise batch, padding, and packing invariance (forward and backward).
- Fail-closed CUDA device validation for x, positions, and cos_sin_cache.
"""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock

import pytest
import torch

from rl_engine.reference.rope.mrope import (
    QWEN4_HEAD_DIM,
    QWEN4_MROPE_SECTION,
    QWEN4_ROTARY_DIM,
    QWEN4_THETA,
    NativeMRoPEOp,
    _make_axis_indices,
    _should_bypass_tensor_cache,
    build_mrope_cos_sin_cache,
    interleave_mrope_axes,
)


def _cuda_mrope_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError:
        return False
    return hasattr(ext, "mrope_apply_cuda")


requires_cuda_mrope = pytest.mark.skipif(
    not _cuda_mrope_available(), reason="CUDA mrope_apply_cuda kernel not built"
)
DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous().view(torch.int16)


def _assert_bitwise_equal(got: torch.Tensor, want: torch.Tensor, label: str = "") -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, label
    assert torch.equal(_bits(got), _bits(want)), (
        f"{label}: bitwise mismatch, max abs diff="
        f"{(got.float() - want.float()).abs().max().item():.3e}"
    )


def _ulp_distance_16bit(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 ULP distance between two finite BF16/FP16 tensors."""
    assert a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16)
    ia = a.contiguous().view(torch.int16).to(torch.int32)
    ib = b.contiguous().view(torch.int16).to(torch.int32)
    # Map sign-magnitude int16 onto a monotonic integer order (-0.0 and +0.0 both map to 0).
    oa = torch.where(ia < 0, -0x8000 - ia, ia)
    ob = torch.where(ib < 0, -0x8000 - ib, ib)
    return (oa - ob).abs()


def _ref_mrope_cos_sin_fp32(
    positions_3d: torch.Tensor,
    *,
    device: torch.device,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    mrope_section: tuple[int, int, int] = QWEN4_MROPE_SECTION,
    interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FP32 [T, 1, half] cos/sin tables using vLLM/HF axis selection rules."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    freqs = positions_3d.to(dtype=torch.float32, device=device).unsqueeze(-1) * inv_freq
    cos_3, sin_3 = freqs.cos(), freqs.sin()

    if interleaved:
        ch = torch.arange(half, device=device)
        is_h = (ch % 3 == 1) & (ch < mrope_section[1] * 3)
        is_w = (ch % 3 == 2) & (ch < mrope_section[2] * 3)
        cos = torch.where(is_w, cos_3[2], torch.where(is_h, cos_3[1], cos_3[0]))
        sin = torch.where(is_w, sin_3[2], torch.where(is_h, sin_3[1], sin_3[0]))
    else:
        cos = torch.cat([c[i] for i, c in enumerate(cos_3.split(mrope_section, dim=-1))], dim=-1)
        sin = torch.cat([s[i] for i, s in enumerate(sin_3.split(mrope_section, dim=-1))], dim=-1)
    return cos.unsqueeze(1), sin.unsqueeze(1)


def _strict_fp32_mrope_ref(
    x: torch.Tensor,
    positions_3d: torch.Tensor,
    *,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    mrope_section: tuple[int, int, int] = QWEN4_MROPE_SECTION,
    interleaved: bool = True,
) -> torch.Tensor:
    """Independent reference for RL-Kernel's strict FP32-cache / FP32-compute contract.

    Uses vLLM/HF's axis-selection rules (checked independently by the hardcoded layouts
    in test_interleave_pattern_matches_hardcoded_layout) and GPT-NeoX rotate-half, but
    keeps cos/sin and rotation math in FP32 with a single cast back to ``x.dtype``.
    Rebinds both train and rollout sides; not bit-identical to native BF16/FP16 vLLM/HF.
    Expects token-major x [T, H, D] and positions_3d [3, T].
    """
    half = rotary_dim // 2
    cos, sin = _ref_mrope_cos_sin_fp32(
        positions_3d,
        device=x.device,
        rotary_dim=rotary_dim,
        theta=theta,
        mrope_section=mrope_section,
        interleaved=interleaved,
    )
    x_rot = x[..., :rotary_dim].float()
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(dtype=x.dtype)
    return torch.cat((rot, x[..., rotary_dim:]), dim=-1)


def _native_model_dtype_mrope_ref(
    x: torch.Tensor,
    positions_3d: torch.Tensor,
    *,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    mrope_section: tuple[int, int, int] = QWEN4_MROPE_SECTION,
    interleaved: bool = True,
    fma: bool = False,
) -> torch.Tensor:
    """Reference mirroring native vLLM/HF low-precision model-dtype rotation.

    Both variants cast ``cos``/``sin`` to ``x.dtype`` (matching HF's cast to
    ``x.dtype`` and vLLM's ``cache.to(dtype)``):
    - ``fma=False``: per-op rounding in ``x.dtype`` (HF eager / vLLM ``forward_native``).
    - ``fma=True``: FMA-contracted rotation ``rnd(x1 * c - rnd(x2 * s))`` and
      ``rnd(x2 * c + rnd(x1 * s))`` (vLLM Triton ``_triton_mrope_forward`` default FMA
      contraction), evaluated via exact float64 product-add before casting to ``x.dtype``.
    Expects token-major x [T, H, D] and positions_3d [3, T].
    """
    half = rotary_dim // 2
    cos, sin = _ref_mrope_cos_sin_fp32(
        positions_3d,
        device=x.device,
        rotary_dim=rotary_dim,
        theta=theta,
        mrope_section=mrope_section,
        interleaved=interleaved,
    )
    cos_q, sin_q = cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
    x_rot = x[..., :rotary_dim]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    if fma:
        p2 = (x2 * sin_q).double()
        p1 = (x1 * sin_q).double()
        out1 = (x1.double() * cos_q.double() - p2).to(dtype=x.dtype)
        out2 = (x2.double() * cos_q.double() + p1).to(dtype=x.dtype)
    else:
        out1 = x1 * cos_q - x2 * sin_q
        out2 = x2 * cos_q + x1 * sin_q
    rot = torch.cat((out1, out2), dim=-1)
    return torch.cat((rot, x[..., rotary_dim:]), dim=-1)


def _make_vision_positions_3d(batch: int, seq: int, device: torch.device) -> torch.Tensor:
    """Synthetic mixed text + 2-D vision grid positions [3, B, S]."""
    t_pos = torch.arange(seq, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1)
    # Vision tokens occupy distinct (T, H, W) coordinates.
    h_pos = (torch.arange(seq, dtype=torch.long, device=device) // 4 + 3).unsqueeze(0) + (
        torch.arange(batch, dtype=torch.long, device=device).unsqueeze(1) * 7
    )
    w_pos = (torch.arange(seq, dtype=torch.long, device=device) % 4 + 5).unsqueeze(0) + (
        torch.arange(batch, dtype=torch.long, device=device).unsqueeze(1) * 11
    )
    return torch.stack((t_pos.clone(), h_pos, w_pos), dim=0)


class TestNativeMRoPEGolden:
    @pytest.mark.parametrize(
        "section, expected",
        [
            ((11, 11, 10), [0, 1, 2] * 10 + [0, 1]),
            # [13, 10, 9] puts the H bound (30) and the W bound (27) inside half = 32, so
            # an off-by-one in either bound changes the layout. In [11, 11, 10] the H
            # bound (33) is past the end.
            ((13, 10, 9), [0, 1, 2] * 9 + [0, 1, 0, 0, 0]),
        ],
    )
    def test_interleave_pattern_matches_hardcoded_layout(self, section, expected):
        # Marker values 0, 1, 2 for T, H, W axes. The exported helper and the table
        # the operator uses implement the rule separately, so check both.
        axes = torch.tensor([0, 1, 2], dtype=torch.int64).view(3, 1, 1).expand(3, 1, 32)
        assert interleave_mrope_axes(axes, section, interleaved=True)[0].tolist() == expected
        assert _make_axis_indices(section, True, torch.device("cpu")).tolist() == expected

    def test_non_interleaved_layout_is_contiguous_axis_blocks(self):
        assert _make_axis_indices((13, 10, 9), False, torch.device("cpu")).tolist() == (
            [0] * 13 + [1] * 10 + [2] * 9
        )

    @pytest.mark.parametrize("interleaved", [True, False])
    @pytest.mark.parametrize("section", [QWEN4_MROPE_SECTION, (13, 10, 9)])
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_matches_strict_fp32_contract_bitwise(self, dtype, section, interleaved):
        gen = torch.Generator().manual_seed(42)
        x = torch.randn(19, 16, QWEN4_HEAD_DIM, generator=gen).to(dtype)
        pos = _make_vision_positions_3d(1, 19, torch.device("cpu"))[:, 0, :]
        op = NativeMRoPEOp()
        got = op(x, pos, mrope_section=section, interleaved=interleaved)
        ref = _strict_fp32_mrope_ref(x, pos, mrope_section=section, interleaved=interleaved)
        _assert_bitwise_equal(got, ref, f"cpu strict fp32 ref {dtype} {section} {interleaved=}")

    @pytest.mark.parametrize("fma", [False, True])
    @pytest.mark.parametrize("interleaved", [True, False])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_quantifies_drift_vs_native_vllm_hf_model_dtype_arithmetic(
        self, dtype, interleaved, fma
    ):
        # Documents and pins the expected native-vs-strict drift in BF16/FP16:
        # RL-Kernel's strict FP32 path (FP32 cos/sin, FP32 math, single rounding) is
        # intentionally NOT byte-equal to native HF eager / vLLM forward_native (fma=False)
        # or native vLLM Triton FMA-contracted rotation (fma=True).
        gen = torch.Generator().manual_seed(42)
        x = torch.randn(64, 16, QWEN4_HEAD_DIM, generator=gen).to(dtype)
        pos = _make_vision_positions_3d(1, 64, torch.device("cpu"))[:, 0, :]

        strict = NativeMRoPEOp()(x, pos, interleaved=interleaved)
        native = _native_model_dtype_mrope_ref(x, pos, interleaved=interleaved, fma=fma)

        strict_rot = strict[..., :QWEN4_ROTARY_DIM]
        native_rot = native[..., :QWEN4_ROTARY_DIM]
        ulps = _ulp_distance_16bit(strict_rot, native_rot)
        mismatch_rate = (ulps > 0).float().mean().item()
        assert int(ulps.max().item()) >= 1, "expected non-zero ULP drift vs native model-dtype math"
        assert mismatch_rate > 0.05, f"expected >5% mismatched rotary elements, got {mismatch_rate}"

        eps = torch.finfo(dtype).eps
        abs_diff = (strict_rot.float() - native_rot.float()).abs()
        max_abs = abs_diff.max().item()
        max_abs_bound = 8.0 * eps
        assert max_abs <= max_abs_bound, f"{dtype}: max_abs={max_abs:.4e} > {max_abs_bound}"
        # Bound by the operand magnitude times dtype epsilon (covers cancellation near zero).
        half = QWEN4_ROTARY_DIM // 2
        x_rot_f = x[..., :QWEN4_ROTARY_DIM].float()
        scale = torch.maximum(x_rot_f[..., :half].abs(), x_rot_f[..., half:].abs())
        scale_full = torch.cat((scale, scale), dim=-1)
        assert (abs_diff <= 3.0 * scale_full * eps + 1e-6).all()

        # Pass-through dims are never touched by rotation and stay bit-identical.
        _assert_bitwise_equal(
            strict[..., QWEN4_ROTARY_DIM:],
            native[..., QWEN4_ROTARY_DIM:],
            f"passthrough vs native {dtype}",
        )

    def test_native_model_dtype_matches_strict_in_fp32(self):
        gen = torch.Generator().manual_seed(42)
        x = torch.randn(19, 16, QWEN4_HEAD_DIM, generator=gen, dtype=torch.float32)
        pos = _make_vision_positions_3d(1, 19, torch.device("cpu"))[:, 0, :]
        strict = NativeMRoPEOp()(x, pos)
        native = _native_model_dtype_mrope_ref(x, pos)
        _assert_bitwise_equal(strict, native, "fp32 strict vs native")

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_text_1d_matches_equal_3axis_positions(self, dtype):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(2, 2, 11, QWEN4_HEAD_DIM, generator=gen).to(dtype)
        pos_1d = torch.arange(11, dtype=torch.long)
        pos_2d = pos_1d.unsqueeze(0).expand(2, -1).contiguous()
        pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
        op = NativeMRoPEOp()
        out_1d = op(x, pos_1d)
        out_2d = op(x, pos_2d)
        out_3d = op(x, pos_3d)
        _assert_bitwise_equal(out_1d, out_2d, "1d vs 2d")
        _assert_bitwise_equal(out_1d, out_3d, "1d vs 3d")

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_passthrough_preserves_signed_zero_bits(self, dtype):
        x = torch.zeros(1, 2, 4, QWEN4_HEAD_DIM, dtype=dtype)
        x[..., QWEN4_ROTARY_DIM:] = -0.0
        pos = torch.tensor([0, 3, 7, 15], dtype=torch.long)
        out = NativeMRoPEOp()(x, pos)
        _assert_bitwise_equal(out[..., QWEN4_ROTARY_DIM:], x[..., QWEN4_ROTARY_DIM:], "signed zero")

    def test_cos_sin_cache_matches_dynamic_bitwise(self):
        gen = torch.Generator().manual_seed(13)
        x = torch.randn(2, 16, 13, QWEN4_HEAD_DIM, generator=gen).bfloat16()
        pos = _make_vision_positions_3d(2, 13, torch.device("cpu"))
        cache = build_mrope_cos_sin_cache(128)
        op = NativeMRoPEOp()
        _assert_bitwise_equal(op(x, pos), op(x, pos, cos_sin_cache=cache), "cache vs dynamic")
        pos_1d = torch.arange(13)
        _assert_bitwise_equal(
            op(x, pos_1d), op(x, pos_1d, cos_sin_cache=cache), "1-D cache vs dynamic"
        )

    def test_cos_sin_cache_on_another_device_is_rejected(self):
        # The cache is never copied per call, so a cache on another device must fail fast.
        x = torch.randn(2, 16, 13, QWEN4_HEAD_DIM)
        pos = _make_vision_positions_3d(2, 13, torch.device("cpu"))
        cache = build_mrope_cos_sin_cache(128, device="meta")
        with pytest.raises(RuntimeError, match="not copied per call"):
            NativeMRoPEOp()(x, pos, cos_sin_cache=cache)

    def test_cos_sin_cache_rejects_out_of_range_positions(self):
        # Advanced indexing would wrap -1 to the last row; the gather must fail instead.
        x = torch.randn(1, 2, 5, QWEN4_HEAD_DIM)
        cache = build_mrope_cos_sin_cache(16)
        for bad in (-1, 16):
            pos_1d = torch.tensor([0, 1, 2, bad, 4])
            for pos in (pos_1d, pos_1d.expand(3, 1, 5)):
                with pytest.raises(RuntimeError, match="out of bounds"):
                    NativeMRoPEOp()(x, pos, cos_sin_cache=cache)

    def test_validation_rejects_invalid_inputs(self):
        op = NativeMRoPEOp()
        x = torch.zeros(2, 4, 8, QWEN4_HEAD_DIM)
        pos = torch.arange(8, dtype=torch.long)
        with pytest.raises(ValueError, match="sum\\(mrope_section\\)"):
            op(x, pos, mrope_section=(10, 10, 10))
        with pytest.raises(ValueError, match="exceeds available H/W slots"):
            op(x, pos, mrope_section=(10, 12, 10), interleaved=True)
        with pytest.raises(ValueError, match="exceeds available H/W slots"):
            op(x, pos, mrope_section=(11, 10, 11), interleaved=True)
        with pytest.raises(ValueError, match="finite positive"):
            op(x, pos, theta=float("nan"))
        with pytest.raises(ValueError, match="finite positive"):
            op(x, pos, theta=float("inf"))
        with pytest.raises(ValueError, match="exceed head_dim"):
            op(torch.zeros(2, 4, 8, 32), pos, rotary_dim=64)
        with pytest.raises(TypeError, match="integer dtype"):
            op(x, pos.float())
        with pytest.raises(ValueError, match="must have shape"):
            op(x, torch.zeros(3, 8, dtype=torch.long))  # 2-D [3, S] rejected when B=2

    def test_accepts_nn_parameter_and_fake_tensor_does_not_poison_cache(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        op = NativeMRoPEOp()
        gen = torch.Generator().manual_seed(29)
        x = torch.randn(2, 4, 7, QWEN4_HEAD_DIM, generator=gen).bfloat16()
        pos = _make_vision_positions_3d(2, 7, torch.device("cpu"))
        cache = build_mrope_cos_sin_cache(64)

        # nn.Parameter inputs and cache must be accepted like regular tensors.
        p_x = torch.nn.Parameter(x.clone())
        p_cache = torch.nn.Parameter(cache.clone(), requires_grad=False)
        _assert_bitwise_equal(op(p_x, pos), op(x, pos), "nn.Parameter dynamic")
        _assert_bitwise_equal(
            op(p_x, pos, cos_sin_cache=p_cache),
            op(x, pos, cos_sin_cache=cache),
            "nn.Parameter cache",
        )

        # Tracing under FakeTensorMode must bypass all three global tensor caches
        # (inv_freq, axis_idx, col_indices) so subsequent eager calls never see
        # cached FakeTensors. Use a fresh geometry untouched by earlier calls.
        cold_rotary = 16
        cold_section = (3, 3, 2)
        cold_theta = 9_999_991.0
        cold_cache = build_mrope_cos_sin_cache(64, rotary_dim=cold_rotary, theta=cold_theta)
        with FakeTensorMode():
            fx = torch.randn(2, 4, 7, QWEN4_HEAD_DIM, dtype=torch.bfloat16)
            fpos = torch.arange(3 * 2 * 7, dtype=torch.long).view(3, 2, 7)
            fcache = torch.empty(64, cold_rotary, dtype=torch.float32)
            _ = op(fx, fpos, rotary_dim=cold_rotary, theta=cold_theta, mrope_section=cold_section)
            _ = op(
                fx,
                fpos,
                rotary_dim=cold_rotary,
                theta=cold_theta,
                mrope_section=cold_section,
                cos_sin_cache=fcache,
            )

        eager_out = op(x, pos, rotary_dim=cold_rotary, theta=cold_theta, mrope_section=cold_section)
        eager_cached = op(
            x,
            pos,
            rotary_dim=cold_rotary,
            theta=cold_theta,
            mrope_section=cold_section,
            cos_sin_cache=cold_cache,
        )
        assert not torch._subclasses.fake_tensor.is_fake(eager_out)
        assert not torch._subclasses.fake_tensor.is_fake(eager_cached)
        _assert_bitwise_equal(eager_cached, eager_out, "eager after FakeTensorMode")

    def test_missing_dispatch_stack_hook_bypasses_cache(self, monkeypatch):
        # Without the private hook a FakeTensorMode cannot be detected, so the
        # caches must be skipped rather than risk storing fake tensors.
        monkeypatch.delattr(torch._C, "_len_torch_dispatch_stack", raising=False)
        assert _should_bypass_tensor_cache(torch.device("cpu"))

    def test_cuda_wrapper_rejects_mismatched_devices_without_gpu(self, monkeypatch):
        import rl_engine.backends.cuda.rope.mrope as cuda_mrope_mod

        def _unexpected_kernel(*_args, **_kwargs):
            raise AssertionError("CUDA kernel must not be invoked on invalid device inputs")

        monkeypatch.setattr(
            cuda_mrope_mod, "_require_cuda_mrope_kernel", lambda: _unexpected_kernel
        )

        def _fake_cuda_tensor(dev: str) -> torch.Tensor:
            t = MagicMock(spec=torch.Tensor)
            t.device = torch.device(dev)
            t.is_cuda = True
            return t

        with pytest.raises(RuntimeError, match="CUDA tensor"):
            cuda_mrope_mod.mrope_cuda(torch.zeros(1, 2, 4, QWEN4_HEAD_DIM), torch.arange(4))

        x_cuda0 = _fake_cuda_tensor("cuda:0")
        pos_cuda0 = _fake_cuda_tensor("cuda:0")
        pos_cuda1 = _fake_cuda_tensor("cuda:1")
        cache_cuda1 = _fake_cuda_tensor("cuda:1")
        cpu_cache = build_mrope_cos_sin_cache(32, device="cpu")

        with pytest.raises(RuntimeError, match="positions.*same CUDA device"):
            cuda_mrope_mod.mrope_cuda(x_cuda0, torch.arange(4, dtype=torch.long))
        with pytest.raises(RuntimeError, match="positions.*same CUDA device"):
            cuda_mrope_mod.mrope_cuda(x_cuda0, pos_cuda1)
        with pytest.raises(
            RuntimeError, match="cos_sin_cache.*same CUDA device.*build_mrope_cos_sin_cache"
        ):
            cuda_mrope_mod.mrope_cuda(x_cuda0, pos_cuda0, cos_sin_cache=cpu_cache)
        with pytest.raises(
            RuntimeError, match="cos_sin_cache.*same CUDA device.*build_mrope_cos_sin_cache"
        ):
            cuda_mrope_mod.mrope_cuda(x_cuda0, pos_cuda0, cos_sin_cache=cache_cuda1)
        with pytest.raises(TypeError, match="positions must be a torch.Tensor"):
            cuda_mrope_mod.mrope_cuda(x_cuda0, [0, 1, 2, 3])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="cos_sin_cache must be a torch.Tensor"):
            cuda_mrope_mod.mrope_cuda(
                x_cuda0,
                pos_cuda0,
                cos_sin_cache=[[0.0]],  # type: ignore[arg-type]
            )


@requires_cuda_mrope
@pytest.mark.parametrize("dtype", DTYPES)
class TestMRoPECudaCorrectness:
    @pytest.mark.parametrize("num_heads", [2, 16])  # Qwen4 KV=2 and Q=16 heads
    @pytest.mark.parametrize("interleaved", [True, False])
    def test_head_major_4d_matches_golden_forward_and_backward(self, dtype, num_heads, interleaved):
        from rl_engine.backends.cuda.rope.mrope import MRoPECudaOp

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(101 + num_heads)
        x_base = torch.randn(3, num_heads, 17, QWEN4_HEAD_DIM, device=device, generator=gen).to(
            dtype
        )
        grad_out = torch.randn_like(x_base)
        pos = _make_vision_positions_3d(3, 17, device)

        x_ref = x_base.clone().requires_grad_(True)
        x_cuda = x_base.clone().requires_grad_(True)

        ref_out = NativeMRoPEOp()(x_ref, pos, interleaved=interleaved)
        cuda_out = MRoPECudaOp()(x_cuda, pos, interleaved=interleaved)
        _assert_bitwise_equal(cuda_out, ref_out, f"4d fwd {dtype} h={num_heads}")

        ref_out.backward(grad_out)
        cuda_out.backward(grad_out)
        assert x_ref.grad is not None and x_cuda.grad is not None
        _assert_bitwise_equal(x_cuda.grad, x_ref.grad, f"4d bwd {dtype} h={num_heads}")

    @pytest.mark.parametrize("use_cache", [False, True])
    def test_token_major_3d_matches_strict_fp32_and_head_major_bitwise(self, dtype, use_cache):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(202)
        batch, num_heads, seq = 2, 16, 15
        x_4d = torch.randn(batch, num_heads, seq, QWEN4_HEAD_DIM, device=device, generator=gen).to(
            dtype
        )
        pos_4d = _make_vision_positions_3d(batch, seq, device)
        cache = build_mrope_cos_sin_cache(256, device=device) if use_cache else None

        # Pack [B, H, S, D] -> [B*S, H, D] and [3, B, S] -> [3, B*S]
        x_3d = x_4d.permute(0, 2, 1, 3).contiguous().reshape(batch * seq, num_heads, QWEN4_HEAD_DIM)
        pos_3d = pos_4d.reshape(3, batch * seq).contiguous()

        out_4d = mrope_cuda(x_4d, pos_4d, cos_sin_cache=cache)
        out_3d = mrope_cuda(x_3d, pos_3d, cos_sin_cache=cache)
        ref_3d = _strict_fp32_mrope_ref(x_3d, pos_3d)

        _assert_bitwise_equal(out_3d, ref_3d, f"3d vs strict fp32 {dtype}")
        _assert_bitwise_equal(
            out_3d.reshape(batch, seq, num_heads, QWEN4_HEAD_DIM).permute(0, 2, 1, 3),
            out_4d,
            f"3d vs 4d {dtype}",
        )

    def test_multi_warp_stride_and_full_rotary_and_passthrough_bits(self, dtype):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(303)
        # rotary_dim=96 -> half=48 > warp size 32 exercises the multi-iteration warp loop.
        x = torch.randn(2, 4, 9, 128, device=device, generator=gen).to(dtype)
        x[..., 96:] = -0.0
        pos = _make_vision_positions_3d(2, 9, device)
        got = mrope_cuda(x, pos, rotary_dim=96, mrope_section=(16, 16, 16))
        want = NativeMRoPEOp()(x, pos, rotary_dim=96, mrope_section=(16, 16, 16))
        _assert_bitwise_equal(got, want, f"half=48 {dtype}")
        _assert_bitwise_equal(got[..., 96:], x[..., 96:], f"signed zero {dtype}")

        # Full rotary (rotary_dim == head_dim == 128, half=64).
        x_full = torch.randn(2, 4, 9, 128, device=device, generator=gen).to(dtype)
        got_full = mrope_cuda(x_full, pos, rotary_dim=128, mrope_section=(22, 21, 21))
        want_full = NativeMRoPEOp()(x_full, pos, rotary_dim=128, mrope_section=(22, 21, 21))
        _assert_bitwise_equal(got_full, want_full, f"full rotary {dtype}")

    def test_text_1d_and_2d_positions_and_noncontiguous_grad_out(self, dtype):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(404)
        x = torch.randn(3, 4, 12, QWEN4_HEAD_DIM, device=device, generator=gen).to(dtype)
        pos_1d = torch.arange(12, dtype=torch.int32, device=device)
        pos_2d = torch.stack((pos_1d, pos_1d + 10, pos_1d + 25), dim=0)

        for pos in (pos_1d, pos_2d):
            x_c = x.clone().requires_grad_(True)
            x_r = x.clone().requires_grad_(True)
            y_c = mrope_cuda(x_c, pos)
            y_r = NativeMRoPEOp()(x_r, pos)
            _assert_bitwise_equal(y_c, y_r, f"text pos ndim={pos.ndim}")
            # Non-contiguous grad_out (transposed view)
            g_base = torch.randn(3, 12, 4, QWEN4_HEAD_DIM, device=device, dtype=dtype)
            g = g_base.transpose(1, 2)
            assert not g.is_contiguous()
            y_c.backward(g)
            y_r.backward(g)
            _assert_bitwise_equal(x_c.grad, x_r.grad, f"noncontig grad ndim={pos.ndim}")

    def test_forward_fp32_and_empty_tensor(self, dtype):
        from rl_engine.backends.cuda.rope.mrope import MRoPECudaOp

        device = torch.device("cuda")
        op = MRoPECudaOp()
        x = torch.randn(2, 2, 5, QWEN4_HEAD_DIM, device=device).to(dtype)
        pos = torch.arange(5, device=device)
        _assert_bitwise_equal(op.forward_fp32(x, pos), NativeMRoPEOp().forward_fp32(x, pos))

        x_empty = torch.empty(0, 16, QWEN4_HEAD_DIM, device=device, dtype=dtype)
        pos_empty = torch.empty(3, 0, device=device, dtype=torch.long)
        out_empty = op(x_empty, pos_empty)
        assert out_empty.shape == x_empty.shape and out_empty.dtype == dtype


@requires_cuda_mrope
class TestMRoPECudaBatchInvariance:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_batch1_vs_batchN_and_padding_bitwise_fwd_and_bwd(self, dtype):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(505)
        x_full = torch.randn(5, 16, 23, QWEN4_HEAD_DIM, device=device, generator=gen).to(dtype)
        g_full = torch.randn_like(x_full)
        pos_full = _make_vision_positions_3d(5, 23, device)
        # Right padding: 9 unrelated tokens at position 0 appended to a sequence.
        x_pad = torch.randn(1, 16, 9, QWEN4_HEAD_DIM, device=device, generator=gen).to(dtype)
        g_pad = torch.randn_like(x_pad)
        pos_pad = torch.zeros(3, 1, 9, dtype=torch.long, device=device)

        xf = x_full.clone().requires_grad_(True)
        yf = mrope_cuda(xf, pos_full)
        yf.backward(g_full)

        for i in range(x_full.shape[0]):
            xs = x_full[i : i + 1].clone().requires_grad_(True)
            ys = mrope_cuda(xs, pos_full[:, i : i + 1, :])
            ys.backward(g_full[i : i + 1])
            _assert_bitwise_equal(yf[i], ys[0], f"batch fwd row {i}")
            _assert_bitwise_equal(xf.grad[i], xs.grad[0], f"batch bwd row {i}")

            xp = torch.cat((x_full[i : i + 1], x_pad), dim=2).requires_grad_(True)
            yp = mrope_cuda(xp, torch.cat((pos_full[:, i : i + 1, :], pos_pad), dim=2))
            yp.backward(torch.cat((g_full[i : i + 1], g_pad), dim=2))
            _assert_bitwise_equal(yp[0, :, :23], yf[i], f"padded fwd row {i}")
            _assert_bitwise_equal(xp.grad[0, :, :23], xf.grad[i], f"padded bwd row {i}")

    def test_packed_unrelated_tokens_invariance_bitwise(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(606)
        x_a = torch.randn(11, 16, QWEN4_HEAD_DIM, device=device, generator=gen).bfloat16()
        pos_a = _make_vision_positions_3d(1, 11, device)[:, 0, :]

        x_noise = torch.randn(37, 16, QWEN4_HEAD_DIM, device=device, generator=gen).bfloat16()
        pos_noise = _make_vision_positions_3d(1, 37, device)[:, 0, :] + 100

        out_alone = mrope_cuda(x_a, pos_a)
        out_packed = mrope_cuda(
            torch.cat((x_noise, x_a, x_noise[:5]), dim=0),
            torch.cat((pos_noise, pos_a, pos_noise[:, :5]), dim=1),
        )
        _assert_bitwise_equal(out_alone, out_packed[37:48], "packed invariance")

    def test_autograd_finite_difference_gradcheck(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        # Explicit central finite-difference directional derivative check in FP32
        # (avoids PyTorch gradcheck's FP64-only UserWarning while testing the full Jacobian).
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(707)
        x = torch.randn(2, 2, 3, 16, device=device, dtype=torch.float32, generator=gen)
        v = torch.randn_like(x)
        w = torch.randn_like(x)
        pos = _make_vision_positions_3d(2, 3, device)

        x_req = x.detach().clone().requires_grad_(True)
        y = mrope_cuda(x_req, pos, rotary_dim=8, mrope_section=(2, 1, 1))
        (y * w).sum().backward()
        assert x_req.grad is not None
        analytic = (x_req.grad * v).sum().item()

        eps = 1e-3
        with torch.no_grad():
            y_plus = mrope_cuda(x + eps * v, pos, rotary_dim=8, mrope_section=(2, 1, 1))
            y_minus = mrope_cuda(x - eps * v, pos, rotary_dim=8, mrope_section=(2, 1, 1))
        numeric = (((y_plus - y_minus) * w).sum() / (2.0 * eps)).item()
        assert abs(analytic - numeric) < 1e-3 * max(1.0, abs(analytic))

    def test_int32_positions_full_rotary_and_non_interleaved(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(222)
        # int32 positions (vLLM CUDA graph convention) + full rotary (rotary_dim == head_dim)
        x = torch.randn(11, 4, 64, device=device, dtype=torch.bfloat16, generator=gen)
        pos_i32 = _make_vision_positions_3d(1, 11, device)[:, 0, :].to(torch.int32)
        for interleaved in (True, False):
            ref = NativeMRoPEOp()(
                x, pos_i32, rotary_dim=64, mrope_section=(11, 11, 10), interleaved=interleaved
            )
            got = mrope_cuda(
                x, pos_i32, rotary_dim=64, mrope_section=(11, 11, 10), interleaved=interleaved
            )
            _assert_bitwise_equal(got, ref, f"int32 full rotary interleaved={interleaved}")

    def test_rejects_cpu_tensor(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        with pytest.raises(RuntimeError, match="CUDA tensor"):
            mrope_cuda(torch.zeros(1, 2, 4, QWEN4_HEAD_DIM), torch.arange(4))

    def test_rejects_positions_or_cache_on_another_device(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        x = torch.zeros(1, 2, 4, QWEN4_HEAD_DIM, device=device)
        pos = torch.arange(4, dtype=torch.long, device=device)
        with pytest.raises(RuntimeError, match="positions"):
            mrope_cuda(x, torch.arange(4, dtype=torch.long))
        cache = build_mrope_cos_sin_cache(32, device="cpu")
        with pytest.raises(RuntimeError, match="cos_sin_cache"):
            mrope_cuda(x, pos, cos_sin_cache=cache)

    def test_noncontiguous_forward_input_and_nn_parameter_bitwise(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(808)
        raw = torch.randn(2, 13, 4, QWEN4_HEAD_DIM, device=device, generator=gen).bfloat16()
        grad_out = torch.randn(2, 4, 13, QWEN4_HEAD_DIM, device=device, dtype=torch.bfloat16)
        pos = _make_vision_positions_3d(2, 13, device)

        # Non-contiguous forward view ([B, S, H, D].transpose(1, 2) -> [B, H, S, D]).
        x_nc_ref = raw.clone().requires_grad_(True)
        x_nc_cuda = raw.clone().requires_grad_(True)
        view_ref = x_nc_ref.transpose(1, 2)
        view_cuda = x_nc_cuda.transpose(1, 2)
        assert not view_cuda.is_contiguous()
        y_ref = NativeMRoPEOp()(view_ref, pos)
        y_cuda = mrope_cuda(view_cuda, pos)
        _assert_bitwise_equal(y_cuda, y_ref, "noncontig fwd")
        y_ref.backward(grad_out)
        y_cuda.backward(grad_out)
        assert x_nc_ref.grad is not None and x_nc_cuda.grad is not None
        _assert_bitwise_equal(x_nc_cuda.grad, x_nc_ref.grad, "noncontig fwd bwd")

        # nn.Parameter forward + backward parity.
        p_ref = torch.nn.Parameter(raw.transpose(1, 2).contiguous())
        p_cuda = torch.nn.Parameter(p_ref.detach().clone())
        py_ref = NativeMRoPEOp()(p_ref, pos)
        py_cuda = mrope_cuda(p_cuda, pos)
        _assert_bitwise_equal(py_cuda, py_ref, "nn.Parameter fwd")
        py_ref.backward(grad_out)
        py_cuda.backward(grad_out)
        assert p_ref.grad is not None and p_cuda.grad is not None
        _assert_bitwise_equal(p_cuda.grad, p_ref.grad, "nn.Parameter bwd")

    def test_cuda_graph_capture_and_post_graph_eager_bitwise(self):
        from rl_engine.backends.cuda.rope.mrope import mrope_cuda

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(909)
        x = torch.randn(2, 4, 16, QWEN4_HEAD_DIM, device=device, generator=gen).bfloat16()
        pos = _make_vision_positions_3d(2, 16, device)

        # Warm up allocator on a side stream, then capture with a cold geometry so
        # all three internal caches would poison eager if not bypassed during capture.
        cold_rotary = 24
        cold_section = (4, 4, 4)
        cold_theta = 7_777_771.0
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _ = mrope_cuda(x, pos, theta=8_888_881.0)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = mrope_cuda(
                x, pos, rotary_dim=cold_rotary, theta=cold_theta, mrope_section=cold_section
            )
        graph.replay()
        torch.cuda.synchronize()

        ref = NativeMRoPEOp()(
            x, pos, rotary_dim=cold_rotary, theta=cold_theta, mrope_section=cold_section
        )
        _assert_bitwise_equal(out_graph, ref, "cuda graph replay")
        del graph, out_graph
        torch.cuda.empty_cache()

        eager_after = mrope_cuda(
            x, pos, rotary_dim=cold_rotary, theta=cold_theta, mrope_section=cold_section
        )
        _assert_bitwise_equal(eager_after, ref, "eager after cuda graph")
