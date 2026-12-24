# SPDX-License-Identifier: Apache-2.0
"""Wan 3D RoPE tables and rotated Q/K against pinned Diffusers (RFC #1352 row 05).

Diffusers is the upstream reference: its tables and its attention processor run unchanged,
with identity projections so that the captured Q/K are the rotation alone. The table
digests below were recorded from that Diffusers on arm64 (torch 2.16) and x86_64
(torch 2.9.1) with equal bytes, so the bitwise table check also runs without Diffusers.
"""

import hashlib
import math

import pytest
import torch

from rl_engine.ops.rope.multi_axis_rope import get_multi_axis_rope_op
from rl_engine.ops.rope.wan_rope import (
    AXES_DIMS,
    MAX_SEQ_LEN,
    THETA,
    build_wan_rope_cos_sin,
    wan_rope_positions,
)

# (frames, height, width) after the (1, 2, 2) patch embedding -> SHA-256 of Diffusers' cos
# then sin bytes, [S, 64] each. Nonsquare grids, so a swap of the height and width axes
# changes values. 3x22x40 is wan5-recipe, 6x30x52 wan13-short and 21x30x52 wan13-long.
DIFFUSERS_TABLE_SHA256 = {
    (1, 1, 1): "cd7e9627ec9cd9a96d820930586698c4c1e67f2958a3b5f08db3371cb4826368",
    (2, 3, 5): "e117de9af008a436a48aa7bd1a811c66f109786b71878b05cc5afd8b70b08d78",
    (3, 22, 40): "355f0bbc21ae3495f2ccd819af7b9eb2989aa75364750bef7f5cbaf08cf28dce",
    (6, 30, 52): "583d3a76a675005f53e262b324088dd058d124f40384db406fa5915b27da0f9a",
    (21, 30, 52): "05b3cabcaa3884a7a054640e25d89e5429fffe035bcb4226bd3b5c9528a00778",
}
# WS1 elementwise tier, forward and gradient rows.
ELEMENTWISE = {torch.float32: (1e-5, 1e-5), torch.bfloat16: (2e-2, 1.6e-2)}


def assert_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def within(a, b, dtype):
    atol, rtol = ELEMENTWISE[dtype]
    return torch.allclose(a.double(), b.double(), atol=atol, rtol=rtol)


def table_sha256(cos, sin):
    return hashlib.sha256(cos.numpy().tobytes() + sin.numpy().tobytes()).hexdigest()


@pytest.fixture
def diffusers_wan(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    if diffusers.__version__ != "0.43.0":
        pytest.skip("pinned Diffusers 0.43.0 (423ab905) required")
    from diffusers.models.transformers import transformer_wan as wan

    # Diffusers builds FP32 frequencies when MPS is available and FP64 otherwise. Patch
    # after the import, which reads the original function, so a Mac follows the FP64 path.
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    return wan


def diffusers_tables(wan, frames, height, width, device="cpu"):
    rope = wan.WanRotaryPosEmbed(128, (1, 2, 2), MAX_SEQ_LEN)
    cos, sin = rope(torch.empty(1, 1, frames, 2 * height, 2 * width))
    return cos.to(device), sin.to(device)


class _Captured(Exception):
    pass


def diffusers_rotated_qk(wan, monkeypatch, x, y, cos, sin, heads):
    """Self-attention Q from x and K from y, rotated by Diffusers' own processor."""
    attn = wan.WanAttention(
        dim=heads * 128, heads=heads, dim_head=128, processor=wan.WanAttnProcessor()
    )
    for name in ("to_q", "to_k", "to_v", "norm_q", "norm_k"):
        setattr(attn, name, torch.nn.Identity())
    captured = {}

    def capture(query, key, value, **kwargs):
        captured["q"], captured["k"] = query, key
        raise _Captured

    monkeypatch.setattr(wan, "dispatch_attention_fn", capture)
    with pytest.raises(_Captured):
        attn(hidden_states=x, encoder_hidden_states=y, rotary_emb=(cos, sin))
    return captured["q"], captured["k"]


def _require_gpu_backend(backend):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA required")
    if backend == "cuda":
        from rl_engine.backends.cuda.rope.multi_axis_rope import native_available

        if not native_available():
            pytest.skip("native CUDA multi_axis_rope extension required")
    if backend == "triton":
        pytest.importorskip("triton")


@pytest.fixture(params=["reference", "cuda", "triton"])
def implementation(request):
    backend = request.param
    device = "cpu" if backend == "reference" else "cuda"
    if device == "cuda":
        _require_gpu_backend(backend)
    return get_multi_axis_rope_op(backend, device=device), device


def bf16_values(*shape, seed):
    # BF16-representable values, so the FP32 case is the same rotation before rounding.
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).bfloat16()


@pytest.mark.parametrize("grid", DIFFUSERS_TABLE_SHA256)
def test_tables_match_recorded_diffusers_digest(grid):
    cos, sin = build_wan_rope_cos_sin(wan_rope_positions(*grid))
    assert cos.dtype == sin.dtype == torch.float32
    assert cos.shape == sin.shape == (math.prod(grid), 64)
    assert table_sha256(cos, sin) == DIFFUSERS_TABLE_SHA256[grid]


@pytest.mark.parametrize("grid", DIFFUSERS_TABLE_SHA256)
def test_tables_match_diffusers_bits(diffusers_wan, grid):
    ref_cos, ref_sin = diffusers_tables(diffusers_wan, *grid)
    # Diffusers stores each frequency twice; the rotation reads cos at even and sin at odd.
    assert torch.equal(ref_cos[..., 0::2], ref_cos[..., 1::2])
    assert torch.equal(ref_sin[..., 0::2], ref_sin[..., 1::2])
    ref_cos, ref_sin = ref_cos[0, :, 0, 0::2].contiguous(), ref_sin[0, :, 0, 1::2].contiguous()
    assert table_sha256(ref_cos, ref_sin) == DIFFUSERS_TABLE_SHA256[grid]
    cos, sin = build_wan_rope_cos_sin(wan_rope_positions(*grid))
    assert_bits(cos, ref_cos)
    assert_bits(sin, ref_sin)


def test_tables_match_fp64_formula():
    positions = torch.tensor([[0, 0, 0], [1, 2, 3], [1023, 511, 1], [7, 1023, 1023]])
    cos, sin = build_wan_rope_cos_sin(positions)
    for row, position in enumerate(positions.tolist()):
        offset = 0
        for axis, dim in enumerate(AXES_DIMS):
            for pair in range(dim // 2):
                angle = position[axis] * THETA ** (-2 * pair / dim)
                # One FP32 rounding of a value in [-1, 1], plus FP64 phase error.
                assert abs(cos[row, offset + pair].item() - math.cos(angle)) < 1e-7
                assert abs(sin[row, offset + pair].item() - math.sin(angle)) < 1e-7
            offset += dim // 2


def test_positions_are_frame_major_from_zero():
    positions = wan_rope_positions(2, 3, 5)
    assert positions.dtype == torch.int64 and positions.device.type == "cpu"
    assert positions.shape == (30, 3)
    assert positions[0].tolist() == [0, 0, 0]
    assert positions[1].tolist() == [0, 0, 1]
    assert positions[5].tolist() == [0, 1, 0]
    assert positions[15].tolist() == [1, 0, 0]
    assert positions[-1].tolist() == [1, 2, 4]


def test_chunk_tables():
    clip = build_wan_rope_cos_sin(wan_rope_positions(21, 30, 52))
    for start_frame in range(19):
        chunk = build_wan_rope_cos_sin(wan_rope_positions(3, 30, 52, start_frame=start_frame))
        for table, whole in zip(chunk, clip):
            assert_bits(table, whole[start_frame * 1560 : (start_frame + 3) * 1560])


def test_table_end():
    assert wan_rope_positions(2, 1, 1, start_frame=1022)[:, 0].tolist() == [1022, 1023]
    for start_frame in (-1, 1023, 1024):
        with pytest.raises(ValueError, match="positions must be in"):
            build_wan_rope_cos_sin(wan_rope_positions(2, 1, 1, start_frame=start_frame))


def causal_rope_apply(x, start_frame, frames=3):
    """Self-Forcing's rotation at 33593df3 on 30 x 52 patches, in FP64 and before its last cast."""
    axes = torch.arange(start_frame, start_frame + frames), torch.arange(30), torch.arange(52)
    phase = torch.cat(
        [
            torch.outer(axis.flatten(), 1.0 / THETA ** (torch.arange(0, dim, 2).double() / dim))
            for axis, dim in zip(torch.meshgrid(*axes, indexing="ij"), AXES_DIMS)
        ],
        dim=-1,
    )
    pairs = torch.view_as_complex(x.double().unflatten(-1, (64, 2)))
    rotated = pairs * torch.polar(torch.ones_like(phase), phase)[:, None]
    return torch.view_as_real(rotated).flatten(-2)


def causal_qrope_apply(x, start_frame):
    """TempAct's rotation at 83096848 of Q and the new K of a chunk."""
    return causal_rope_apply(x, min(9, start_frame))


def causal_krope_apply(x, start_frame):
    """TempAct's rotation of the stored K that a chunk reads."""
    return causal_rope_apply(x, 0, frames=min(9, start_frame))


# The official call after ``history`` frames, and what it rotates at which frame.
@pytest.mark.parametrize(
    "official,history,frames,start_frame",
    [
        (causal_rope_apply, 0, 3, 0),
        (causal_rope_apply, 3, 3, 3),
        (causal_rope_apply, 18, 3, 18),
        (causal_qrope_apply, 6, 3, 6),
        (causal_krope_apply, 6, 6, 0),
        (causal_qrope_apply, 9, 3, 9),
        (causal_krope_apply, 9, 9, 0),
        (causal_qrope_apply, 12, 3, 9),
        (causal_krope_apply, 12, 9, 0),
    ],
)
def test_chunk_rotation(implementation, official, history, frames, start_frame):
    op, device = implementation
    keys = bf16_values(1, frames * 1560, 2, 128, seed=1354)
    positions = wan_rope_positions(frames, 30, 52, start_frame=start_frame)
    cos, sin = build_wan_rope_cos_sin(positions, device=device)
    expected = official(keys, history)
    rotated = op(keys.float().to(device), cos, sin)
    assert within(rotated.cpu(), expected, torch.float32)
    rounded = op(keys.to(device), cos, sin)
    assert_bits(rounded, rotated.bfloat16())
    assert within(rounded.cpu(), expected.bfloat16(), torch.bfloat16)


def test_wrong_tables():
    op = get_multi_axis_rope_op("reference")
    keys = bf16_values(1, 3 * 1560, 2, 128, seed=1354).float()
    expected = causal_rope_apply(keys, 3)
    chunk = build_wan_rope_cos_sin(wan_rope_positions(3, 30, 52, start_frame=3))
    assert within(op(keys, *chunk), expected, torch.float32)
    restarted = build_wan_rope_cos_sin(wan_rope_positions(3, 30, 52))
    rounded = [table.bfloat16().float() for table in chunk]
    for wrong in (restarted, rounded):
        assert not within(op(keys, *wrong), expected, torch.float32)


def test_tables_copy_to_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    positions = wan_rope_positions(2, 3, 5)
    cos, sin = build_wan_rope_cos_sin(positions, device="cuda")
    assert cos.device.type == sin.device.type == "cuda"
    expected_cos, expected_sin = build_wan_rope_cos_sin(positions)
    assert_bits(cos.cpu(), expected_cos)
    assert_bits(sin.cpu(), expected_sin)


@pytest.mark.parametrize(
    "args,error",
    [
        ((0, 1, 1), ValueError),
        ((1, 1025, 1), ValueError),
        ((1.0, 1, 1), TypeError),
        ((True, 1, 1), TypeError),
    ],
)
def test_reject_invalid_grids(args, error):
    with pytest.raises(error):
        wan_rope_positions(*args)


@pytest.mark.parametrize(
    "positions,error",
    [
        (torch.tensor([[0, 0, MAX_SEQ_LEN]]), ValueError),
        (torch.tensor([[-1, 0, 0]]), ValueError),
        (torch.zeros(4, 2, dtype=torch.int64), ValueError),
        (torch.zeros(2, 4, 3, dtype=torch.int64), ValueError),
        (torch.zeros(4, 3), TypeError),
    ],
)
def test_reject_invalid_positions(positions, error):
    with pytest.raises(error):
        build_wan_rope_cos_sin(positions)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rotated_qk_and_input_gradients_match_diffusers(
    diffusers_wan, monkeypatch, implementation, dtype
):
    op, device = implementation
    grid, heads, batch = (3, 22, 40), 3, 2
    seq = math.prod(grid)
    ref_cos, ref_sin = diffusers_tables(diffusers_wan, *grid, device=device)
    cos, sin = build_wan_rope_cos_sin(wan_rope_positions(*grid), device=device)
    x0 = bf16_values(batch, seq, heads * 128, seed=1352).to(device, dtype)
    y0 = bf16_values(batch, seq, heads * 128, seed=1353).to(device, dtype)
    grad_q = bf16_values(batch, seq, heads, 128, seed=1354).to(device, dtype)
    grad_k = bf16_values(batch, seq, heads, 128, seed=1355).to(device, dtype)

    x, y = x0.clone().requires_grad_(), y0.clone().requires_grad_()
    ref_q, ref_k = diffusers_rotated_qk(diffusers_wan, monkeypatch, x, y, ref_cos, ref_sin, heads)
    ref_dx, ref_dy = torch.autograd.grad((ref_q, ref_k), (x, y), (grad_q, grad_k))

    x, y = x0.clone().requires_grad_(), y0.clone().requires_grad_()
    q = op(x.view(batch, seq, heads, 128), cos, sin)
    k = op(y.view(batch, seq, heads, 128), cos, sin)
    dx, dy = torch.autograd.grad((q, k), (x, y), (grad_q, grad_k))

    # Both sides multiply and add in FP32 and round once, so the outputs have equal bits.
    assert_bits(q, ref_q)
    assert_bits(k, ref_k)
    if dtype == torch.float32:
        assert_bits(dx, ref_dx)
        assert_bits(dy, ref_dy)
    else:
        # Diffusers' autograd rounds each product's gradient to BF16 before the sum; the
        # strict gradient is the FP32 one rounded once.
        assert within(dx, ref_dx, dtype) and within(dy, ref_dy, dtype)
        x, y = x0.float().requires_grad_(), y0.float().requires_grad_()
        q = op(x.view(batch, seq, heads, 128), cos, sin)
        k = op(y.view(batch, seq, heads, 128), cos, sin)
        dx32, dy32 = torch.autograd.grad((q, k), (x, y), (grad_q.float(), grad_k.float()))
        assert_bits(dx, dx32.bfloat16())
        assert_bits(dy, dy32.bfloat16())


def test_wrong_variants_fail(diffusers_wan, monkeypatch):
    op = get_multi_axis_rope_op("reference")
    grid, heads = (3, 22, 40), 2
    seq = math.prod(grid)
    ref_cos, ref_sin = diffusers_tables(diffusers_wan, *grid)
    x = bf16_values(1, seq, heads * 128, seed=1356)
    ref_fp32, _ = diffusers_rotated_qk(
        diffusers_wan, monkeypatch, x.float(), x.float(), ref_cos, ref_sin, heads
    )
    ref_bf16, _ = diffusers_rotated_qk(diffusers_wan, monkeypatch, x, x, ref_cos, ref_sin, heads)
    q = x.view(1, seq, heads, 128)
    positions = wan_rope_positions(*grid)
    _assert_wrong_variants_fail(op, q, positions, ref_fp32, ref_bf16)


def test_wrong_variants_fail_without_diffusers():
    # Check negative-control sensitivity even when the upstream live oracle is absent.
    # This does not replace the independent rotation-parity test above.
    op = get_multi_axis_rope_op("reference")
    grid, heads = (3, 22, 40), 2
    positions = wan_rope_positions(*grid)
    cos, sin = build_wan_rope_cos_sin(positions)
    assert table_sha256(cos, sin) == DIFFUSERS_TABLE_SHA256[grid]
    q = bf16_values(1, math.prod(grid), heads, 128, seed=1356)
    ref_fp32 = op(q.float(), cos, sin)
    ref_bf16 = op(q, cos, sin)
    _assert_wrong_variants_fail(op, q, positions, ref_fp32, ref_bf16)


def _assert_wrong_variants_fail(op, q, positions, ref_fp32, ref_bf16):
    cos, sin = build_wan_rope_cos_sin(positions[:, [0, 2, 1]])
    assert not within(op(q.float(), cos, sin), ref_fp32, torch.float32)
    assert not same_bits(op(q, cos, sin), ref_bf16)

    cos, sin = build_wan_rope_cos_sin(positions)
    rounded = cos.bfloat16().float(), sin.bfloat16().float()
    assert not within(op(q.float(), *rounded), ref_fp32, torch.float32)
    assert not same_bits(op(q, *rounded), ref_bf16)

    even, odd = q[..., 0::2], q[..., 1::2]
    c, s = cos.bfloat16().unsqueeze(-2), sin.bfloat16().unsqueeze(-2)
    bf16_math = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)
    assert bf16_math.dtype == torch.bfloat16
    assert not same_bits(bf16_math, ref_bf16)
