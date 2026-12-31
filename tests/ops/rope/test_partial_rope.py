# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""WS1 row 13: partial interleaved mRoPE (64 of 256 dims, theta 1e7).

Qwen3.8-27B uses ``partial_rotary_factor`` 0.25 (rotate the first 64 of 256
columns, pass the tail through) with interleaved mRoPE sections [11, 11, 10].
For text-only positions the three mRoPE axes (h, w, t) are equal, so the
interleaved form collapses exactly to a 1-D RoPE over the 64 rotated columns
with ``inv_freq[i] = 1 / theta^(i / 32)``. This module pins that equivalence,
plus the operator fail-closed behavior on an invalid ``rotary_dim``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.rope.rope import NativeRoPEOp

try:
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    _HAS_CUDA_ROPE = _EXT_AVAILABLE and hasattr(_C, "rope_apply_sm90")
except ImportError:  # pragma: no cover
    _HAS_CUDA_ROPE = False


def _is_hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


_CUDA_ROPE_AVAILABLE = _HAS_CUDA_ROPE and _is_hopper()

HEAD_DIM = 256
ROTARY_DIM = 64  # head_dim * partial_rotary_factor (0.25)
THETA = 10_000_000.0  # 1e7


def _manual_1d_rope_rot(x_rot, positions, theta):
    """Independent 1-D RoPE (GPT-NeoX rotate-half) over the rotated columns."""
    half = x_rot.shape[-1] // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = positions.float().unsqueeze(-1)
    freqs = pos * inv_freq  # [S, half]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, 2*half]
    cos = emb.cos()
    sin = emb.sin()
    xf = x_rot.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return xf * cos + rotated * sin


# ---------------------------------------------------------------------------
# Reference (CPU): partial == 1-D RoPE over the rotated columns.
# ---------------------------------------------------------------------------
def test_partial_rope_equals_1d_rope_reference():
    op = NativeRoPEOp()
    torch.manual_seed(0)
    x = torch.randn(2, 4, 8, HEAD_DIM, dtype=torch.float32)
    positions = torch.arange(8, dtype=torch.int64)

    partial = op.forward_fp32(x, positions, theta=THETA, rotary_dim=ROTARY_DIM)

    x_rot = x[..., :ROTARY_DIM]
    rot = _manual_1d_rope_rot(x_rot, positions, THETA)
    expected = torch.cat([rot, x[..., ROTARY_DIM:]], dim=-1)
    assert torch.equal(partial, expected)


def test_partial_rope_passes_tail_unchanged():
    op = NativeRoPEOp()
    torch.manual_seed(1)
    x = torch.randn(1, 4, 8, HEAD_DIM, dtype=torch.float32)
    positions = torch.arange(8, dtype=torch.int64)
    out = op.forward_fp32(x, positions, theta=THETA, rotary_dim=ROTARY_DIM)
    assert torch.equal(out[..., ROTARY_DIM:], x[..., ROTARY_DIM:])


def test_full_rotation_is_the_default():
    op = NativeRoPEOp()
    torch.manual_seed(2)
    x = torch.randn(2, 8, 128, dtype=torch.float32)
    positions = torch.arange(8, dtype=torch.int64)
    assert torch.equal(
        op.forward_fp32(x, positions, theta=1e6),
        op.forward_fp32(x, positions, theta=1e6, rotary_dim=128),
    )


def test_partial_rope_fail_closed_on_bad_rotary_dim():
    op = NativeRoPEOp()
    x = torch.randn(2, 8, HEAD_DIM, dtype=torch.float32)
    positions = torch.arange(8, dtype=torch.int64)
    for bad in (ROTARY_DIM + 1, HEAD_DIM + 2, 0, -4):  # odd, >head_dim, non-positive
        with pytest.raises(ValueError):
            op.forward_fp32(x, positions, theta=THETA, rotary_dim=bad)


# ---------------------------------------------------------------------------
# CUDA / Triton candidates vs the reference.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_partial_rope_candidate_matches_reference(impl, dtype):
    if impl == "cuda" and not _CUDA_ROPE_AVAILABLE:
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    if impl == "triton":
        try:
            import triton  # noqa: F401
        except ImportError:
            pytest.skip("Triton is not available")

    torch.manual_seed(3)
    native = NativeRoPEOp()
    x_cpu = torch.randn(2, 4, 8, HEAD_DIM, dtype=torch.float32)
    pos_cpu = torch.arange(8, dtype=torch.int64)

    gold = native.forward_fp32(x_cpu, pos_cpu, theta=THETA, rotary_dim=ROTARY_DIM)

    if impl == "cuda":
        from rl_engine.backends.cuda.rope.rope import RoPESM90Op

        op = RoPESM90Op()
    else:
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        op = TritonRoPEOp()

    x = x_cpu.to("cuda", dtype=dtype)
    pos = pos_cpu.to("cuda")
    got = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)

    atol = 2e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got.cpu().float(), gold, atol=atol, rtol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_partial_rope_backward_matches_reference(impl):
    if impl == "cuda" and not _CUDA_ROPE_AVAILABLE:
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    if impl == "triton":
        try:
            import triton  # noqa: F401
        except ImportError:
            pytest.skip("Triton is not available")

    torch.manual_seed(4)
    native = NativeRoPEOp()
    x_cpu = torch.randn(2, 4, 8, HEAD_DIM, dtype=torch.float32)
    pos_cpu = torch.arange(8, dtype=torch.int64)
    x_ref = x_cpu.float().requires_grad_(True)
    gold = native.forward_fp32(x_ref, pos_cpu, theta=THETA, rotary_dim=ROTARY_DIM)
    gold.backward(torch.ones_like(gold))

    if impl == "cuda":
        from rl_engine.backends.cuda.rope.rope import RoPESM90Op

        op = RoPESM90Op()
    else:
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        op = TritonRoPEOp()

    x = x_cpu.to("cuda", dtype=torch.bfloat16).detach().requires_grad_(True)
    pos = pos_cpu.to("cuda")
    out = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)
    out.backward(torch.ones_like(out))

    # The non-rotated tail is passed through, so d(tail)/d(tail) = 1: its
    # gradient equals the upstream gradient (ones here), not the input.
    assert torch.equal(x.grad[..., ROTARY_DIM:].float(), torch.ones_like(x[..., ROTARY_DIM:]).float())
    torch.testing.assert_close(
        x.grad[..., :ROTARY_DIM].float().cpu(), x_ref.grad[..., :ROTARY_DIM], atol=2e-2, rtol=2e-2
    )


def test_rope_reference_preserves_input_dtype():
    op = NativeRoPEOp()
    torch.manual_seed(5)
    positions = torch.arange(8, dtype=torch.int64)
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(2, 4, 8, HEAD_DIM, dtype=dtype)
        assert op(x, positions, theta=THETA).dtype == dtype
        partial = op(x, positions, theta=THETA, rotary_dim=ROTARY_DIM)
        assert partial.dtype == dtype
        expected = op.forward_fp32(x, positions, theta=THETA, rotary_dim=ROTARY_DIM).to(dtype)
        assert torch.equal(partial, expected)


def test_rope_table_rotary_dim_defaults_to_full():
    from rl_engine.backends.cuda.rope.rope import _rope_table

    torch.manual_seed(6)
    x = torch.randn(2, 4, 8, HEAD_DIM, dtype=torch.float32)
    positions = torch.arange(8, dtype=torch.int64)
    x_2d, cos, sin = _rope_table(x, positions, THETA)
    assert x_2d.shape == (64, HEAD_DIM)
    assert cos.shape == (8, HEAD_DIM // 2)
    assert sin.shape == (8, HEAD_DIM // 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_partial_rope_non_power_of_two_rotary_dim(impl):
    if impl == "cuda" and not _CUDA_ROPE_AVAILABLE:
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    if impl == "triton":
        try:
            import triton  # noqa: F401
        except ImportError:
            pytest.skip("Triton is not available")

    torch.manual_seed(7)
    native = NativeRoPEOp()
    x_cpu = torch.randn(2, 4, 8, HEAD_DIM, dtype=torch.float32)
    pos_cpu = torch.arange(8, dtype=torch.int64)
    rotary_dim = 96  # HALF = 48, not a power of two
    gold = native.forward_fp32(x_cpu, pos_cpu, theta=THETA, rotary_dim=rotary_dim)

    if impl == "cuda":
        from rl_engine.backends.cuda.rope.rope import RoPESM90Op

        op = RoPESM90Op()
    else:
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        op = TritonRoPEOp()

    x = x_cpu.to("cuda", dtype=torch.float32)
    pos = pos_cpu.to("cuda")
    got = op(x, pos, theta=THETA, rotary_dim=rotary_dim)
    torch.testing.assert_close(got.cpu(), gold, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_partial_rope_cuda_unaligned_view_matches_reference():
    if not _CUDA_ROPE_AVAILABLE:
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    from rl_engine.backends.cuda.rope.rope import RoPESM90Op

    torch.manual_seed(8)
    native = NativeRoPEOp()
    pos_cpu = torch.arange(8, dtype=torch.int64)
    x_cpu = torch.randn(2, 4, 8, HEAD_DIM, dtype=torch.float32)
    gold = native.forward_fp32(x_cpu, pos_cpu, theta=THETA, rotary_dim=ROTARY_DIM)

    # 4-byte storage offset: contiguous but not 16-byte aligned, exercising the
    # scalar-tail fallback of the fused kernel.
    base = torch.empty(2 * 4 * 8 * HEAD_DIM + 1, device="cuda", dtype=torch.float32)
    base[1:] = x_cpu.to("cuda").reshape(-1)
    x_view = base[1:].view(2, 4, 8, HEAD_DIM)
    assert x_view.is_contiguous()
    assert x_view.data_ptr() % 16 != 0

    op = RoPESM90Op()
    got = op(x_view, pos_cpu.to("cuda"), theta=THETA, rotary_dim=ROTARY_DIM)
    torch.testing.assert_close(got.cpu(), gold, atol=2e-5, rtol=2e-5)


# ---------------------------------------------------------------------------
# Fast paths: 2-D positions with [B, H, S, D] without permute copies,
# no-grad bypass, and the fused cos/sin table builder.
# ---------------------------------------------------------------------------
def _make_rope_op(impl):
    if impl == "cuda":
        from rl_engine.backends.cuda.rope.rope import RoPESM90Op

        return RoPESM90Op()
    from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

    return TritonRoPEOp()


def _skip_rope_impl(impl):
    if impl == "cuda" and not _CUDA_ROPE_AVAILABLE:
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    if impl == "triton":
        try:
            import triton  # noqa: F401
        except ImportError:
            pytest.skip("Triton is not available")


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_2d_positions_4d_x_mapped_layout(impl, dtype):
    _skip_rope_impl(impl)
    torch.manual_seed(11)
    native = NativeRoPEOp()
    batch, heads, seq = 2, 3, 5
    x_cpu = torch.randn(batch, heads, seq, HEAD_DIM, dtype=torch.float32)
    pos_cpu = torch.stack(
        [
            torch.arange(seq, dtype=torch.int64),
            torch.arange(seq, dtype=torch.int64) + 17,
        ]
    )
    gold = native.forward_fp32(x_cpu, pos_cpu, theta=THETA, rotary_dim=ROTARY_DIM)

    op = _make_rope_op(impl)
    x = x_cpu.to("cuda", dtype=dtype)
    pos = pos_cpu.to("cuda")
    got = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)

    atol = 2e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got.cpu().float(), gold, atol=atol, rtol=atol)

    # Bitwise identical to the per-batch 1-D-position calls the fast mapping
    # replaces: distinct per-batch positions make a wrong row mapping diverge.
    parts = torch.cat(
        [op(x[b : b + 1], pos[b], theta=THETA, rotary_dim=ROTARY_DIM) for b in range(batch)],
        dim=0,
    )
    assert torch.equal(_bits(got), _bits(parts))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_rope_2d_positions_4d_x_mapped_backward(impl):
    _skip_rope_impl(impl)
    torch.manual_seed(12)
    batch, heads, seq = 2, 3, 5
    x_cpu = torch.randn(batch, heads, seq, HEAD_DIM)
    pos_cpu = torch.stack(
        [
            torch.arange(seq, dtype=torch.int64),
            torch.arange(seq, dtype=torch.int64) + 17,
        ]
    )
    dy_cpu = torch.randn(batch, heads, seq, HEAD_DIM)

    op = _make_rope_op(impl)
    x = x_cpu.to("cuda", dtype=torch.float32).requires_grad_(True)
    pos = pos_cpu.to("cuda")
    out = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)
    out.backward(dy_cpu.to("cuda"))
    grad_full = x.grad

    per_batch = []
    for b in range(batch):
        xb = x_cpu[b : b + 1].to("cuda", dtype=torch.float32).requires_grad_(True)
        out_b = op(xb, pos[b], theta=THETA, rotary_dim=ROTARY_DIM)
        out_b.backward(dy_cpu[b : b + 1].to("cuda"))
        per_batch.append(xb.grad)
    assert torch.equal(_bits(grad_full), _bits(torch.cat(per_batch, dim=0)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_rope_3d_x_2d_positions(impl):
    _skip_rope_impl(impl)
    torch.manual_seed(13)
    batch, seq = 2, 5
    x_cpu = torch.randn(batch, seq, HEAD_DIM)
    pos_cpu = torch.stack(
        [
            torch.arange(seq, dtype=torch.int64),
            torch.arange(seq, dtype=torch.int64) + 17,
        ]
    )
    op = _make_rope_op(impl)
    x = x_cpu.to("cuda", dtype=torch.float32)
    pos = pos_cpu.to("cuda")
    got = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)

    flat = op(
        x.reshape(batch * seq, HEAD_DIM),
        pos.reshape(-1),
        theta=THETA,
        rotary_dim=ROTARY_DIM,
    ).reshape(batch, seq, HEAD_DIM)
    assert torch.equal(_bits(got), _bits(flat))

    native = NativeRoPEOp()
    gold = native.forward_fp32(
        x_cpu.reshape(batch, 1, seq, HEAD_DIM), pos_cpu, theta=THETA, rotary_dim=ROTARY_DIM
    ).reshape(batch, seq, HEAD_DIM)
    torch.testing.assert_close(got.cpu(), gold, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
def test_rope_no_grad_matches_grad_enabled(impl):
    _skip_rope_impl(impl)
    torch.manual_seed(14)
    batch, heads, seq = 2, 3, 5
    op = _make_rope_op(impl)
    x = (
        torch.randn(batch, heads, seq, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        .requires_grad_(True)
    )
    pos = torch.stack(
        [torch.arange(seq, dtype=torch.int64), torch.arange(seq, dtype=torch.int64) + 17]
    ).to("cuda")
    with_grad = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)
    assert with_grad.requires_grad
    with torch.no_grad():
        no_grad = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)
    assert not no_grad.requires_grad
    assert torch.equal(_bits(with_grad.detach()), _bits(no_grad.detach()))
    # Grad mode with an input that does not require grad also skips autograd.
    no_grad_input = op(x.detach(), pos, theta=THETA, rotary_dim=ROTARY_DIM)
    assert not no_grad_input.requires_grad
    assert torch.equal(_bits(no_grad_input), _bits(no_grad.detach()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("impl", ["cuda", "triton"])
@pytest.mark.parametrize("bad", [ROTARY_DIM + 1, HEAD_DIM + 2, 0, -4])
def test_candidate_fail_closed_on_bad_rotary_dim(impl, bad):
    _skip_rope_impl(impl)
    op = _make_rope_op(impl)
    x = torch.randn(1, 2, 4, HEAD_DIM, device="cuda", dtype=torch.float32)
    pos = torch.arange(4, device="cuda")
    with pytest.raises(ValueError):
        op(x, pos, theta=THETA, rotary_dim=bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_rope_apply_sm90_rejects_empty_table_and_handles_zero_rows():
    if not _CUDA_ROPE_AVAILABLE:
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    x0 = torch.empty(0, HEAD_DIM, device="cuda", dtype=torch.float32)
    cos_empty = torch.empty(0, ROTARY_DIM // 2, device="cuda", dtype=torch.float32)
    sin_empty = torch.empty_like(cos_empty)
    with pytest.raises(RuntimeError, match="non-empty"):
        _C.rope_apply_sm90(x0, cos_empty, sin_empty, 1.0, 4, 2)
    cos1 = torch.zeros(4, ROTARY_DIM // 2, device="cuda", dtype=torch.float32)
    sin1 = torch.zeros_like(cos1)
    out = _C.rope_apply_sm90(x0, cos1, sin1, 1.0)
    assert out.shape == x0.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_rope_cos_sin_builder_bitwise_matches_torch():
    if not (_CUDA_ROPE_AVAILABLE and hasattr(_C, "rope_build_cos_sin")):
        pytest.skip("CUDA RoPE extension requires Hopper (SM90)")
    from rl_engine.backends.shared.rope_tables import cached_inv_freq

    dev = torch.device("cuda")
    half = 32
    inv_freq = cached_inv_freq(half, THETA, dev)
    torch.manual_seed(15)
    pos_cases = [
        torch.arange(4096, dtype=torch.int64, device=dev),
        torch.randint(0, 262144, (512,), dtype=torch.int64, device=dev),
        torch.randint(0, 262144, (256,), dtype=torch.int32, device=dev),
        torch.randint(0, 262144, (256,), dtype=torch.float32, device=dev),
    ]
    for pos in pos_cases:
        cos, sin = _C.rope_build_cos_sin(pos.contiguous(), inv_freq)
        freqs = pos.to(torch.float32).reshape(-1, 1) * inv_freq
        ref_cos = freqs.cos().contiguous()
        ref_sin = freqs.sin().contiguous()
        assert torch.equal(cos.view(torch.int32), ref_cos.view(torch.int32))
        assert torch.equal(sin.view(torch.int32), ref_sin.view(torch.int32))


def test_reference_partial_rope_low_rank_x():
    op = NativeRoPEOp()
    torch.manual_seed(16)
    pos = torch.arange(8, dtype=torch.int64)
    x2 = torch.randn(8, HEAD_DIM)
    out2 = op.forward_fp32(x2, pos, theta=THETA, rotary_dim=ROTARY_DIM)
    assert out2.shape == x2.shape
    expected2 = torch.cat(
        [_manual_1d_rope_rot(x2[..., :ROTARY_DIM], pos, THETA), x2[..., ROTARY_DIM:]],
        dim=-1,
    )
    torch.testing.assert_close(out2, expected2, atol=1e-5, rtol=1e-5)
    assert op.forward_fp32(x2, pos, theta=THETA).shape == x2.shape

    batch = 2
    x3 = torch.randn(batch, 8, HEAD_DIM)
    pos2 = torch.stack([pos, pos + 17])
    out3 = op.forward_fp32(x3, pos2, theta=THETA, rotary_dim=ROTARY_DIM)
    assert out3.shape == x3.shape
    assert op.forward_fp32(x3, pos, theta=THETA).shape == x3.shape
    assert op.forward(x3.bfloat16(), pos2, theta=THETA, rotary_dim=ROTARY_DIM).shape == x3.shape
    x4 = x3.unsqueeze(1)
    out4 = op.forward_fp32(x4, pos2, theta=THETA, rotary_dim=ROTARY_DIM)
    torch.testing.assert_close(out4.squeeze(1), out3, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_rocm_deterministic_rope_rejects_partial_rotary_dim():
    from rl_engine.backends.cuda.rope.rope import RocmDeterministicRoPEOp

    op = object.__new__(RocmDeterministicRoPEOp)
    x = torch.randn(1, 2, 4, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(4, device="cuda")
    with pytest.raises(ValueError, match="full-dimension rotation"):
        op.forward(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)
    with pytest.raises(ValueError, match="full-dimension rotation"):
        op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pos_dtype", [torch.int64, torch.int32, torch.float32])
def test_cuda_rope_inline_table_bitwise_matches_table_path(dtype, pos_dtype):
    if not (_CUDA_ROPE_AVAILABLE and hasattr(_C, "rope_apply_sm90_inline")):
        pytest.skip("CUDA RoPE inline kernel requires Hopper (SM90)")
    from rl_engine.backends.cuda.rope.rope import (
        RoPESM90Op,
        _build_cos_sin,
        _rope_apply,
        _rope_layout,
    )

    torch.manual_seed(21)
    B, H, S = 2, 3, 5
    x_cpu = torch.randn(B, H, S, HEAD_DIM, dtype=torch.float32)
    pos1d_cpu = torch.arange(S, dtype=torch.int64)
    pos2d_cpu = torch.stack([pos1d_cpu, pos1d_cpu + 17])
    x = x_cpu.to("cuda", dtype=dtype)
    op = RoPESM90Op()

    for pos_cpu in (pos1d_cpu, pos2d_cpu):
        pos = pos_cpu.to(device="cuda", dtype=pos_dtype)
        got = op(x, pos, theta=THETA, rotary_dim=ROTARY_DIM)
        x_2d, rd, pos_flat, seq_len, heads, _perm = _rope_layout(
            x, pos, ROTARY_DIM, allow_permute=False
        )
        cos, sin = _build_cos_sin(pos_flat, rd // 2, THETA, x.device)
        ref = _rope_apply(x_2d, cos, sin, 1.0, seq_len=seq_len, heads=heads).reshape(x.shape)
        assert torch.equal(_bits(got.detach()), _bits(ref))

        xg = x.detach().requires_grad_(True)
        out = op(xg, pos, theta=THETA, rotary_dim=ROTARY_DIM)
        dy = torch.randn_like(out)
        out.backward(dy)
        g_2d = dy.contiguous().reshape(-1, HEAD_DIM)
        ref_grad = _rope_apply(g_2d, cos, sin, -1.0, seq_len=seq_len, heads=heads).reshape(x.shape)
        assert torch.equal(_bits(xg.grad), _bits(ref_grad))
