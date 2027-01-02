# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1388 row 14: strict MLA norm + interleaved RoPE qualification tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch

from rl_engine.models.glm_loop.config import GlmMlaConfig, GlmMlaWeights, IndexerRoPEConfig
from rl_engine.models.glm_loop.mla import (
    MlaKVCache,
    build_mla_kv_cache,
    mla_kv_rope,
    mla_q_rope,
    mla_qkv_rope,
    reconstruct_mla_kv,
    strict_linear,
    strict_rmsnorm,
)
from rl_engine.models.glm_loop.rope import (
    _DEFAULT_TABLE_CACHE,
    DEFAULT_MAX_POSITION,
    apply_indexer_rope,
    apply_interleaved_rope,
    build_indexer_rope_table,
    build_rope_cos_sin_table,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SMALL = GlmMlaConfig(
    hidden_size=64,
    num_heads=4,
    q_lora_rank=32,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=8,
    rms_norm_eps=1e-5,
    rope_theta=10_000.0,
)


def _weights(config: GlmMlaConfig, *, dtype=torch.float32, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.05):
        return (torch.randn(*shape, generator=gen) * scale).to(device=DEVICE, dtype=dtype)

    def norm(width):
        return (torch.ones(width) + 0.02 * torch.randn(width, generator=gen)).to(
            device=DEVICE, dtype=dtype
        )

    return GlmMlaWeights(
        q_a_proj=rand(config.q_lora_rank, config.hidden_size),
        q_a_norm=norm(config.q_lora_rank),
        q_b_proj=rand(config.q_proj_out, config.q_lora_rank),
        kv_a_proj=rand(config.kv_a_out, config.hidden_size),
        kv_a_norm=norm(config.kv_lora_rank),
        kv_b_proj=rand(config.kv_proj_out, config.kv_lora_rank),
    )


def _ref_rope_fp64(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    theta: float,
    *,
    inverse: bool = False,
    table_fp32: bool = False,
):
    x64 = x.to(device="cpu", dtype=torch.float64)
    pos = positions.to(device="cpu", dtype=torch.float64)
    half = rope_dim // 2
    if table_fp32:
        # Model the strict contract exactly: an FP32 cos/sin table (built by
        # the module under test) with the rotation evaluated in FP64. The FP32
        # table quantizes position x frequency angles at large positions, so
        # sharing the table isolates the candidate's rotation arithmetic from
        # the declared table representation. The table itself is covered
        # against the exact FP64 angles by the small-position tests above.
        pos_long = positions.to(device="cpu", dtype=torch.long)
        table = build_rope_cos_sin_table(
            int(pos_long.max()) + 1 if pos_long.numel() else 0, rope_dim, theta
        )
        cs = table[pos_long]
        cos = cs[:, :half].to(torch.float64)
        sin = cs[:, half:].to(torch.float64)
    else:
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float64) / float(rope_dim))
        )
        freqs = pos[:, None] * inv_freq[None, :]
        cos = freqs.cos()
        sin = freqs.sin()
    extra = x64.dim() - 2
    if extra > 0:
        cos = cos.view(cos.shape[0], *([1] * extra), half)
        sin = sin.view(sin.shape[0], *([1] * extra), half)
    rope = x64[..., -rope_dim:]
    pairs = rope.unflatten(-1, (half, 2))
    x0, x1 = pairs[..., 0], pairs[..., 1]
    if inverse:
        out0 = x0 * cos + x1 * sin
        out1 = x1 * cos - x0 * sin
    else:
        out0 = x0 * cos - x1 * sin
        out1 = x1 * cos + x0 * sin
    rotated = torch.stack((out0, out1), dim=-1).flatten(-2)
    if rope_dim == x64.shape[-1]:
        return rotated
    return torch.cat((x64[..., :-rope_dim], rotated), dim=-1)


def _ref_rmsnorm_fp64(x, weight, eps):
    x64 = x.to(device="cpu", dtype=torch.float64)
    w64 = weight.to(device="cpu", dtype=torch.float64)
    var = (x64 * x64).mean(dim=-1, keepdim=True)
    return x64 * torch.rsqrt(var + float(eps)) * w64


def _ref_mla_fp64(hidden, positions, weights, config: GlmMlaConfig, *, table_fp32=False):
    h = hidden.to(device="cpu", dtype=torch.float64)
    w = {
        name: getattr(weights, name).to(device="cpu", dtype=torch.float64)
        for name in (
            "q_a_proj",
            "q_a_norm",
            "q_b_proj",
            "kv_a_proj",
            "kv_a_norm",
            "kv_b_proj",
        )
    }
    pos = positions.to(device="cpu", dtype=torch.long)
    t = h.shape[0]
    q_latent = h @ w["q_a_proj"].t()
    q_norm = _ref_rmsnorm_fp64(q_latent, w["q_a_norm"], config.rms_norm_eps)
    q = (q_norm @ w["q_b_proj"].t()).view(t, config.num_heads, config.qk_head_dim)
    q_nope = q[..., : config.qk_nope_head_dim]
    q_rope = _ref_rope_fp64(
        q[..., config.qk_nope_head_dim :],
        pos,
        config.qk_rope_head_dim,
        config.rope_theta,
        table_fp32=table_fp32,
    )
    kv_a = h @ w["kv_a_proj"].t()
    kv_raw = kv_a[:, : config.kv_lora_rank]
    k_rope_raw = kv_a[:, config.kv_lora_rank :]
    kv_latent = _ref_rmsnorm_fp64(kv_raw, w["kv_a_norm"], config.rms_norm_eps)
    kv = (kv_latent @ w["kv_b_proj"].t()).view(
        t, config.num_heads, config.qk_nope_head_dim + config.v_head_dim
    )
    k_nope = kv[..., : config.qk_nope_head_dim]
    v = kv[..., config.qk_nope_head_dim :]
    k_rope = _ref_rope_fp64(
        k_rope_raw.unsqueeze(1),
        pos,
        config.qk_rope_head_dim,
        config.rope_theta,
        table_fp32=table_fp32,
    )
    return {
        "q_nope": q_nope,
        "q_rope": q_rope,
        "k_nope": k_nope,
        "k_rope": k_rope,
        "v": v,
        "q_latent": q_latent,
        "q_norm": q_norm,
        "kv_latent": kv_latent,
        "k_rope_raw": k_rope_raw,
    }


def _assert_close_fp64(actual, expected, *, rtol=1e-5, atol=1e-5):
    actual64 = actual.to(device="cpu", dtype=torch.float64)
    assert torch.allclose(
        actual64, expected, rtol=rtol, atol=atol
    ), f"max abs diff {(actual64 - expected).abs().max().item():.3e}"


def _assert_rope_close_fp64(actual, expected, positions):
    """FP64 comparison with the FP32 inv_freq/angle envelope.

    The strict table computes ``inv_freq = theta ** (-2i/64)`` in FP32; the
    ``pow`` implementation differs by up to 1.82 ULP between CPU and CUDA on
    4 of 32 pairs (measured). That frequency error scales the angle linearly
    with position: the measured CPU-vs-CUDA table deviation is 4.5e-5 at pos
    4,095 (pair 4) and 1.56e-2 at the 1,048,576-position config limit. The
    trig evaluation itself is correctly rounded on both platforms (pair 0,
    whose inv_freq is exactly 1, agrees with FP64 to 2.7e-9 at pos 4,095). A
    rotation pair (x0, x1) then moves by at most delta * (|x0| + |x1|), so
    the per-token envelope below uses twice the row magnitude. Real defects
    (pairing order, theta, nope/V swap, off-by-one positions, cache aliasing)
    shift outputs by O(row max) and still fail by ~3 orders of magnitude.
    Tight 1e-5 coverage of the rotation itself lives in the small-position
    tests.
    """
    actual64 = actual.to(device="cpu", dtype=torch.float64)
    pos = positions.to(device="cpu", dtype=torch.float64)
    view = (pos.shape[0],) + (1,) * (expected.dim() - 1)
    row_max = expected.abs().amax(dim=tuple(range(1, expected.dim())), keepdim=True)
    envelope = 2e-5 + 2e-5 * expected.abs() + pos.view(view) * 2.0**-22 * row_max
    diff = (actual64 - expected).abs()
    worst = (diff / envelope).max().item()
    assert worst <= 1.0, f"max abs diff {diff.max().item():.3e} ({worst:.2f}x envelope)"


# ---------------------------------------------------------------------------
# Interleaved RoPE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inverse", [False, True])
def test_interleaved_rope_matches_fp64_reference(inverse):
    x = torch.randn(3, 2, 12, generator=torch.Generator().manual_seed(7)).to(DEVICE)
    positions = torch.tensor([0, 7, 100], dtype=torch.long, device=DEVICE)
    out = apply_interleaved_rope(
        x, positions, rope_dim=8, theta=10_000.0, inverse=inverse, out_dtype=torch.float32
    )
    ref = _ref_rope_fp64(x, positions, 8, 10_000.0, inverse=inverse)
    _assert_close_fp64(out, ref)
    # Only the last rope_dim channels may change.
    assert torch.equal(out[..., :4], x[..., :4])


def test_rope_position_offset_and_packed_reset():
    x = torch.randn(4, 2, 8, generator=torch.Generator().manual_seed(11)).to(DEVICE)
    for positions in (
        torch.tensor([0, 1, 2, 0], dtype=torch.long, device=DEVICE),
        torch.tensor([128, 129, 130, 128], dtype=torch.long, device=DEVICE),
    ):
        out = apply_interleaved_rope(
            x, positions, rope_dim=8, theta=10_000.0, out_dtype=torch.float32
        )
        ref = _ref_rope_fp64(x, positions, 8, 10_000.0)
        _assert_close_fp64(out, ref)

    # Negative control: restarting positions at zero is not equivalent to an offset.
    pos_offset = torch.tensor([5, 6, 7, 5], dtype=torch.long, device=DEVICE)
    pos_zero = torch.tensor([0, 1, 2, 0], dtype=torch.long, device=DEVICE)
    out_offset = apply_interleaved_rope(
        x, pos_offset, rope_dim=8, theta=10_000.0, out_dtype=torch.float32
    )
    out_zero = apply_interleaved_rope(
        x, pos_zero, rope_dim=8, theta=10_000.0, out_dtype=torch.float32
    )
    assert not torch.allclose(out_offset, out_zero, rtol=0, atol=1e-6)


def test_rope_backward_is_inverse_rotation():
    x = torch.randn(3, 2, 8, generator=torch.Generator().manual_seed(3)).to(DEVICE)
    x.requires_grad_(True)
    positions = torch.tensor([0, 9, 31], dtype=torch.long, device=DEVICE)
    out = apply_interleaved_rope(x, positions, rope_dim=8, theta=10_000.0, out_dtype=torch.float32)
    grad_out = torch.randn(out.shape, generator=torch.Generator().manual_seed(5)).to(DEVICE)
    out.backward(grad_out)
    expected = _ref_rope_fp64(grad_out, positions, 8, 10_000.0, inverse=True)
    _assert_close_fp64(x.grad, expected)


def test_rope_rejects_bad_table_and_shapes():
    x = torch.randn(2, 1, 8, device=DEVICE)
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    bad_table = build_rope_cos_sin_table(4, 8, 10_000.0, device=DEVICE).to(torch.bfloat16)
    with pytest.raises(ValueError, match="FP32"):
        apply_interleaved_rope(x, positions, rope_dim=8, theta=10_000.0, cos_sin_cache=bad_table)
    with pytest.raises(ValueError, match="even"):
        apply_interleaved_rope(x, positions, rope_dim=7, theta=10_000.0)
    with pytest.raises(ValueError, match="outside the RoPE table"):
        apply_interleaved_rope(
            x,
            torch.tensor([0, 9], dtype=torch.long, device=DEVICE),
            rope_dim=8,
            theta=10_000.0,
            cos_sin_cache=build_rope_cos_sin_table(4, 8, 10_000.0, device=DEVICE),
        )
    with pytest.raises(ValueError, match="non-negative"):
        apply_interleaved_rope(
            x,
            torch.tensor([0, -1], dtype=torch.long, device=DEVICE),
            rope_dim=8,
            theta=10_000.0,
        )
    with pytest.raises(ValueError, match="length"):
        apply_interleaved_rope(
            x,
            torch.tensor([0], dtype=torch.long, device=DEVICE),
            rope_dim=8,
            theta=10_000.0,
        )


def test_interleaved_rope_differs_from_rotate_half_negative_control():
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]], device=DEVICE)
    positions = torch.tensor([1], dtype=torch.long, device=DEVICE)
    out = apply_interleaved_rope(x, positions, rope_dim=8, theta=10_000.0, out_dtype=torch.float32)
    ref = _ref_rope_fp64(x, positions, 8, 10_000.0)
    _assert_close_fp64(out, ref)
    half = 4
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, 8, 2, dtype=torch.float64) / 8))
    ang = 1.0 * inv_freq
    cos, sin = ang.cos(), ang.sin()
    x64 = x.cpu().to(torch.float64)
    a, b = x64[..., :half], x64[..., half:]
    rotate_half = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    assert (out.cpu().to(torch.float64) - rotate_half).abs().max().item() > 1e-2


def test_bf16_table_or_bf16_arithmetic_negative_controls():
    x = torch.tensor([[[10.0, -7.0, 3.0, 5.0, 8.0, -2.0, 4.0, 6.0]]], device=DEVICE)
    positions = torch.tensor([4097], dtype=torch.long, device=DEVICE)
    table = build_rope_cos_sin_table(8192, 8, 10_000.0, device=DEVICE)
    good = apply_interleaved_rope(
        x, positions, rope_dim=8, theta=10_000.0, cos_sin_cache=table, out_dtype=torch.float32
    )
    # Wrong table rounded to BF16.
    bad_table = table.to(torch.bfloat16).to(torch.float32)
    bad = apply_interleaved_rope(
        x,
        positions,
        rope_dim=8,
        theta=10_000.0,
        cos_sin_cache=bad_table,
        out_dtype=torch.float32,
    )
    assert (good - bad).abs().max().item() > 1e-3
    # Wrong arithmetic: round products/inputs to BF16 before the add.
    cos, sin = table[positions][:, :4], table[positions][:, 4:]
    x_bf16 = x.to(torch.bfloat16).float()
    pairs = x_bf16.unflatten(-1, (4, 2))
    wrong = torch.stack(
        (
            (pairs[..., 0] * cos.to(torch.bfloat16)).float()
            - (pairs[..., 1] * sin.to(torch.bfloat16)).float(),
            (pairs[..., 1] * cos.to(torch.bfloat16)).float()
            + (pairs[..., 0] * sin.to(torch.bfloat16)).float(),
        ),
        dim=-1,
    ).flatten(-2)
    assert (good - wrong).abs().max().item() > 1e-3


# ---------------------------------------------------------------------------
# MLA Q/KV norm + split + RoPE
# ---------------------------------------------------------------------------


def test_mla_qkv_matches_fp64_reference():
    config = SMALL
    hidden = torch.randn(3, config.hidden_size, generator=torch.Generator().manual_seed(1)).to(
        DEVICE
    )
    positions = torch.tensor([0, 13, 257], dtype=torch.long, device=DEVICE)
    weights = _weights(config)
    out = mla_qkv_rope(hidden, positions, weights, config)
    ref = _ref_mla_fp64(hidden, positions, weights, config)

    assert out.q_nope.shape == (3, config.num_heads, config.qk_nope_head_dim)
    assert out.q_rope.shape == (3, config.num_heads, config.qk_rope_head_dim)
    assert out.k_nope.shape == (3, config.num_heads, config.qk_nope_head_dim)
    assert out.k_rope.shape == (3, 1, config.qk_rope_head_dim)
    assert out.v.shape == (3, config.num_heads, config.v_head_dim)

    for name in ("q_nope", "q_rope", "k_nope", "k_rope", "v", "q_latent", "q_norm", "kv_latent"):
        _assert_close_fp64(getattr(out, name), ref[name])

    # Negative controls: rotate the nope prefix or rotate V.
    q_full = torch.cat((out.q_nope, out.q_rope), dim=-1)
    wrong_nope = apply_interleaved_rope(
        q_full[..., : config.qk_nope_head_dim],
        positions,
        rope_dim=config.qk_rope_head_dim,
        theta=config.rope_theta,
    )
    assert not torch.allclose(wrong_nope, out.q_nope, rtol=0, atol=1e-5)
    wrong_v = apply_interleaved_rope(
        out.v,
        positions,
        rope_dim=config.qk_rope_head_dim,
        theta=config.rope_theta,
    )
    assert not torch.allclose(wrong_v, out.v, rtol=0, atol=1e-5)


def test_mla_bf16_output_and_rope_pre_round():
    config = SMALL
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(2)).to(
        DEVICE
    )
    positions = torch.tensor([4, 9], dtype=torch.long, device=DEVICE)
    weights = _weights(config, dtype=torch.bfloat16)
    out = mla_qkv_rope(hidden.to(torch.bfloat16), positions, weights, config)
    assert out.q_rope.dtype == torch.bfloat16
    assert out.v.dtype == torch.bfloat16

    raw = torch.randn(
        2,
        config.num_heads,
        config.qk_rope_head_dim,
        generator=torch.Generator().manual_seed(6),
    ).to(device=DEVICE, dtype=torch.bfloat16)
    rounded = apply_interleaved_rope(
        raw, positions, rope_dim=config.qk_rope_head_dim, theta=config.rope_theta
    )
    pre = apply_interleaved_rope(
        raw,
        positions,
        rope_dim=config.qk_rope_head_dim,
        theta=config.rope_theta,
        out_dtype=torch.float32,
    )
    assert torch.equal(pre.to(torch.bfloat16), rounded)


def test_full_glm_shapes_smoke():
    config = GlmMlaConfig()
    hidden = torch.randn(1, config.hidden_size, generator=torch.Generator().manual_seed(4)).to(
        DEVICE
    )
    positions = torch.tensor([17], dtype=torch.long, device=DEVICE)
    weights = _weights(config)
    out = mla_qkv_rope(hidden, positions, weights, config)
    assert out.q_nope.shape == (1, 64, 192)
    assert out.q_rope.shape == (1, 64, 64)
    assert out.k_nope.shape == (1, 64, 192)
    assert out.k_rope.shape == (1, 1, 64)
    assert out.v.shape == (1, 64, 256)
    for tensor in (out.q_nope, out.q_rope, out.k_nope, out.k_rope, out.v):
        assert torch.isfinite(tensor).all()


def test_per_head_norm_and_wrong_eps_negative_controls():
    config = SMALL
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(9)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    weights = _weights(config)
    q = mla_q_rope(hidden, positions, weights, config)

    # Wrong: normalize q_latent per "head" chunk instead of the full 2048/32 width.
    ql = q.q_latent
    chunks = ql.view(2, 4, config.q_lora_rank // 4)
    wrong_norm = (chunks * torch.rsqrt(chunks.square().mean(-1, keepdim=True) + 1e-5)).view_as(ql)
    wrong_norm = wrong_norm * weights.q_a_norm
    assert not torch.allclose(wrong_norm, q.q_norm, rtol=0, atol=1e-6)

    # Wrong eps matters on a low-variance input.
    low = (
        torch.randn(2, config.q_lora_rank, generator=torch.Generator().manual_seed(10)) * 1e-3
    ).to(DEVICE)
    good = strict_rmsnorm(low, weights.q_a_norm, 1e-5)
    bad = strict_rmsnorm(low, weights.q_a_norm, 1e-6)
    assert (good - bad).abs().max().item() > 1e-6


# ---------------------------------------------------------------------------
# Cached vs reconstructed KV
# ---------------------------------------------------------------------------


def test_cached_vs_reconstructed_kv_bitwise():
    config = SMALL
    hidden = torch.randn(4, config.hidden_size, generator=torch.Generator().manual_seed(12)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1, 128, 129], dtype=torch.long, device=DEVICE)
    weights = _weights(config)
    direct = mla_kv_rope(hidden, positions, weights, config)

    latent_cache = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)
    expanded_cache = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)
    rebuilt = reconstruct_mla_kv(latent_cache, weights, config)
    expanded = reconstruct_mla_kv(expanded_cache, weights, config)

    for field in ("k_nope", "k_rope", "v", "kv_latent", "k_rope_raw"):
        expected = getattr(direct, field)
        assert torch.equal(getattr(rebuilt, field), expected), field
        assert torch.equal(getattr(expanded, field), expected), field
    assert torch.equal(rebuilt.k_rope, expanded.k_rope)

    # Negative control: reconstructing with reset positions changes k_rope.
    wrong_cache = build_mla_kv_cache(
        hidden, torch.tensor([0, 1, 2, 3], dtype=torch.long, device=DEVICE), weights, config
    )
    wrong = reconstruct_mla_kv(wrong_cache, weights, config)
    assert not torch.allclose(wrong.k_rope, direct.k_rope, rtol=0, atol=1e-6)


def test_chunked_cache_matches_direct():
    config = SMALL
    hidden = torch.randn(4, config.hidden_size, generator=torch.Generator().manual_seed(13)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=DEVICE)
    weights = _weights(config)
    # Compare each chunk against the direct call on the same rows: cross-batch
    # GEMM equality is owned by row 13's strict GEMM, not this cache test.
    for start, stop in ((0, 2), (2, 4)):
        direct = mla_kv_rope(hidden[start:stop], positions[start:stop], weights, config)
        cache = build_mla_kv_cache(
            hidden[start:stop], positions[start:stop], weights, config, store_expanded=False
        )
        part = reconstruct_mla_kv(cache, weights, config)
        assert torch.equal(part.k_nope, direct.k_nope)
        assert torch.equal(part.k_rope, direct.k_rope)
        assert torch.equal(part.v, direct.v)


# ---------------------------------------------------------------------------
# Indexer rotation is separate
# ---------------------------------------------------------------------------


def test_indexer_rope_is_separate_from_attention_rope():
    attn_config = SMALL
    indexer = IndexerRoPEConfig(num_heads=32, head_dim=128, rope_dim=64, theta=500_000.0)
    x_idx = torch.randn(
        2, indexer.num_heads, indexer.head_dim, generator=torch.Generator().manual_seed(21)
    ).to(DEVICE)
    positions = torch.tensor([3, 10], dtype=torch.long, device=DEVICE)
    idx_out = apply_indexer_rope(x_idx, positions, indexer, out_dtype=torch.float32)
    _assert_close_fp64(idx_out, _ref_rope_fp64(x_idx, positions, indexer.rope_dim, indexer.theta))

    # Attention output is independent of the indexer theta.
    hidden = torch.randn(
        2, attn_config.hidden_size, generator=torch.Generator().manual_seed(22)
    ).to(DEVICE)
    weights = _weights(attn_config)
    attn_before = mla_qkv_rope(hidden, positions, weights, attn_config)
    other_indexer = IndexerRoPEConfig(num_heads=32, head_dim=128, rope_dim=64, theta=1_000.0)
    _ = apply_indexer_rope(x_idx, positions, other_indexer, out_dtype=torch.float32)
    attn_after = mla_qkv_rope(hidden, positions, weights, attn_config)
    assert torch.equal(attn_before.q_rope, attn_after.q_rope)
    assert torch.equal(attn_before.k_rope, attn_after.k_rope)

    # Negative control: using the attention table for the indexer changes the output.
    attn_table = build_rope_cos_sin_table(32, 64, attn_config.rope_theta, device=DEVICE)
    wrong = apply_indexer_rope(
        x_idx, positions, indexer, cos_sin_cache=attn_table, out_dtype=torch.float32
    )
    assert not torch.allclose(wrong, idx_out, rtol=0, atol=1e-4)

    # And the indexer table is not the attention table.
    indexer_table = build_indexer_rope_table(32, indexer, device=DEVICE)
    assert indexer_table.shape == attn_table.shape
    assert not torch.equal(indexer_table, attn_table)


# ---------------------------------------------------------------------------
# Release-pinned configuration values
# ---------------------------------------------------------------------------


def test_glm54_config_pins_release_values():
    """Defaults must match the pinned GLM-5.4 ``config.json`` (rows 01/03).

    Values from the released text config: ``rope_theta`` 8,000,000 with
    ``rope_type="default"`` (no YaRN scaling), ``rope_interleave=True`` and
    ``partial_rotary_factor=1.0``; ``indexer_rope_interleave=True`` with no
    separate indexer theta. The ``mrope_section=[8, 12, 12]`` multimodal
    sectioning is vision-only and intentionally not modelled here.
    """
    config = GlmMlaConfig()
    assert config.hidden_size == 6144
    assert config.num_heads == 64
    assert config.q_lora_rank == 2048
    assert config.kv_lora_rank == 512
    assert config.qk_nope_head_dim == 192
    assert config.qk_rope_head_dim == 64
    assert config.v_head_dim == 256
    assert config.rms_norm_eps == 1e-5
    assert config.rope_theta == 8_000_000.0
    assert config.max_position == 1_048_576
    assert config.qk_head_dim == 192 + 64
    assert config.q_proj_out == 64 * 256
    assert config.kv_proj_out == 64 * (192 + 256)
    assert config.kv_a_out == 512 + 64

    indexer = IndexerRoPEConfig()
    assert indexer.num_heads == 32  # index_n_heads
    assert indexer.head_dim == 128  # index_head_dim
    assert indexer.rope_dim == 64
    assert indexer.theta == config.rope_theta


def test_glm54_default_theta_changes_rotation_negative_control():
    """A 10,000 table must not pass against the pinned 8,000,000 theta."""
    x = torch.randn(2, 1, 64, generator=torch.Generator().manual_seed(31)).to(DEVICE)
    positions = torch.tensor([1000, 5000], dtype=torch.long, device=DEVICE)
    good = apply_interleaved_rope(
        x, positions, rope_dim=64, theta=8_000_000.0, out_dtype=torch.float32
    )
    wrong = apply_interleaved_rope(
        x, positions, rope_dim=64, theta=10_000.0, out_dtype=torch.float32
    )
    assert not torch.allclose(good, wrong, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Packed prefill vs cached decode at identical positions
# ---------------------------------------------------------------------------


def test_packed_prefill_vs_cached_decode_identical_positions():
    """Packed prefill and incremental decode agree per logical token.

    The packed run holds two sequences whose positions restart at zero; the
    decode run appends the same tokens to one growing latent cache. Per-token
    decode shapes match the direct call exactly, so the comparison is bitwise
    within one token; the cross-batch packed run is compared at FP32 level
    because cross-batch GEMM equality is row 13's contract, not this row's.
    """
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(6, config.hidden_size, generator=torch.Generator().manual_seed(41)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long, device=DEVICE)

    packed = mla_kv_rope(hidden, positions, weights, config)

    caches = [
        build_mla_kv_cache(
            hidden[t : t + 1], positions[t : t + 1], weights, config, store_expanded=False
        )
        for t in range(hidden.shape[0])
    ]
    merged = MlaKVCache(
        positions=torch.cat([c.positions for c in caches]),
        kv_latent=torch.cat([c.kv_latent for c in caches]),
        k_rope_raw=torch.cat([c.k_rope_raw for c in caches]),
    )
    decoded = reconstruct_mla_kv(merged, weights, config)

    # The decode cache must carry the same positions the packed run used.
    assert torch.equal(decoded.positions, packed.positions)
    # FP32-level equality across batch shapes (GEMM tiling may reorder).
    for field in ("k_nope", "k_rope", "v", "kv_latent", "k_rope_raw"):
        expected = getattr(packed, field).float()
        actual = getattr(decoded, field).float()
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5), field

    # Same-shape rows are bitwise: reconstructing token t from the cache
    # equals a direct call on that token.
    for t in range(hidden.shape[0]):
        direct = mla_kv_rope(hidden[t : t + 1], positions[t : t + 1], weights, config)
        one = MlaKVCache(
            positions=caches[t].positions,
            kv_latent=caches[t].kv_latent,
            k_rope_raw=caches[t].k_rope_raw,
        )
        rebuilt = reconstruct_mla_kv(one, weights, config)
        assert torch.equal(rebuilt.k_rope, direct.k_rope)
        assert torch.equal(rebuilt.k_nope, direct.k_nope)
        assert torch.equal(rebuilt.v, direct.v)

    # Negative control: a decode path that ignores the packed reset (keeps
    # counting positions globally) must not reproduce the packed values.
    runaway = MlaKVCache(
        positions=torch.arange(hidden.shape[0], dtype=torch.long, device=DEVICE),
        kv_latent=merged.kv_latent,
        k_rope_raw=merged.k_rope_raw,
    )
    wrong = reconstruct_mla_kv(runaway, weights, config)
    assert not torch.allclose(wrong.k_rope, packed.k_rope, rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# Real GLM-5.4 shapes on CUDA (WS1 evidence)
# ---------------------------------------------------------------------------


@pytest.mark.ws1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU")
class TestGlm54MlaRopeRealShapes:
    """Released GLM-5.4 MLA shapes against the FP64 reference (row 14)."""

    def test_real_shapes_match_fp64_reference_multi_seed(self):
        config = GlmMlaConfig()
        positions = torch.tensor(
            [0, 1, 63, 64, 127, 128, 2047, 4095], dtype=torch.long, device=DEVICE
        )
        for seed in (0, 1, 2):
            weights = _weights(config, seed=seed)
            hidden = torch.randn(
                positions.shape[0],
                config.hidden_size,
                generator=torch.Generator().manual_seed(100 + seed),
            ).to(DEVICE)
            out = mla_qkv_rope(hidden, positions, weights, config)
            ref = _ref_mla_fp64(hidden, positions, weights, config, table_fp32=True)
            for name in ("q_nope", "k_nope", "v", "q_norm", "kv_latent"):
                _assert_close_fp64(getattr(out, name), ref[name], rtol=2e-5, atol=2e-5)
            for name in ("q_rope", "k_rope"):
                _assert_rope_close_fp64(getattr(out, name), ref[name], positions)

    def test_real_shapes_decode_cache_bitwise(self):
        config = GlmMlaConfig()
        weights = _weights(config, seed=7)
        positions = torch.tensor([0, 1, 127, 128], dtype=torch.long, device=DEVICE)
        for t in range(positions.shape[0]):
            hidden = torch.randn(
                1, config.hidden_size, generator=torch.Generator().manual_seed(200 + t)
            ).to(DEVICE)
            direct = mla_kv_rope(hidden, positions[t : t + 1], weights, config)
            cache = build_mla_kv_cache(hidden, positions[t : t + 1], weights, config)
            rebuilt = reconstruct_mla_kv(cache, weights, config)
            assert torch.equal(rebuilt.k_rope, direct.k_rope)
            assert torch.equal(rebuilt.k_nope, direct.k_nope)
            assert torch.equal(rebuilt.v, direct.v)


# ---------------------------------------------------------------------------
# Environment hardening and out_dtype consistency (review round 1)
# ---------------------------------------------------------------------------


def test_strict_linear_ignores_autocast_and_tf32():
    """The strict GEMM pins its FP32 arithmetic against the environment.

    Regression for the review finding: a CPU BF16 autocast region changed
    every FP32 output of a 16x32 projection (512 outputs).
    """
    gen = torch.Generator().manual_seed(51)
    x = torch.randn(16, 32, generator=gen, dtype=torch.float32).to(DEVICE)
    w = torch.randn(64, 32, generator=gen, dtype=torch.float32).to(DEVICE)
    expected = strict_linear(x, w)
    assert expected.shape == (16, 64)

    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
        out = strict_linear(x, w)
    assert out.dtype == torch.float32
    assert torch.equal(out, expected)

    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        out_high = strict_linear(x, w)
    finally:
        torch.set_float32_matmul_precision(prev)
    assert torch.equal(out_high, expected)


def test_out_dtype_propagates_to_all_outputs_and_cache_forms():
    """out_dtype=FP32 must not leave nope/V behind in the pipeline dtype."""
    config = SMALL
    weights = _weights(config, dtype=torch.bfloat16, seed=4)
    hidden = torch.randn(3, config.hidden_size, generator=torch.Generator().manual_seed(15)).to(
        DEVICE, dtype=torch.bfloat16
    )
    positions = torch.tensor([0, 5, 9], dtype=torch.long, device=DEVICE)

    out = mla_qkv_rope(hidden, positions, weights, config, out_dtype=torch.float32)
    for name in (
        "q_nope",
        "q_rope",
        "k_nope",
        "k_rope",
        "v",
        "q_latent",
        "q_norm",
        "kv_latent",
        "k_rope_raw",
    ):
        assert getattr(out, name).dtype == torch.float32, name

    bf = mla_qkv_rope(hidden, positions, weights, config)
    for name in ("q_nope", "q_rope", "k_nope", "k_rope", "v"):
        assert getattr(bf, name).dtype == torch.bfloat16, name

    latent = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)
    expanded = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)
    lv = reconstruct_mla_kv(latent, weights, config)
    ev = reconstruct_mla_kv(expanded, weights, config)
    assert torch.equal(lv.k_nope, ev.k_nope)
    assert torch.equal(lv.k_rope, ev.k_rope)

    # out_dtype=FP32 forces the expanded cache to recompute from the latent
    # state; both cache forms still agree, and rounding the FP32 result gives
    # back the BF16 path.
    lv32 = reconstruct_mla_kv(latent, weights, config, out_dtype=torch.float32)
    ev32 = reconstruct_mla_kv(expanded, weights, config, out_dtype=torch.float32)
    for name in ("k_nope", "k_rope", "v"):
        a, b = getattr(lv32, name), getattr(ev32, name)
        assert a.dtype == b.dtype == torch.float32
        assert torch.equal(a, b), name
        assert torch.equal(a.to(torch.bfloat16), getattr(lv, name)), name


def test_empty_float_positions_rejected():
    """Empty positions still have to be integer-typed."""
    with pytest.raises(TypeError, match="integer"):
        apply_interleaved_rope(
            torch.randn(0, 1, 8, device=DEVICE),
            torch.tensor([], dtype=torch.float32, device=DEVICE),
            rope_dim=8,
            theta=10_000.0,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="cross-device positions validation requires CUDA"
)
def test_positions_device_validation():
    """Cross-device positions fail closed instead of copying implicitly."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(61)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    cpu_pos = positions.cpu()
    with pytest.raises(ValueError, match="positions are on"):
        mla_qkv_rope(hidden, cpu_pos, weights, config)
    with pytest.raises(ValueError, match="positions are on"):
        apply_interleaved_rope(
            torch.randn(2, 1, 8, device=DEVICE),
            torch.tensor([0, 1], dtype=torch.long),
            rope_dim=8,
            theta=10_000.0,
        )


# ---------------------------------------------------------------------------
# Cache and positions hardening (review round 2 / OCR)
# ---------------------------------------------------------------------------


def test_mla_rejects_non_integer_positions():
    """Float positions must fail closed, not be truncated by .long()."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(71)).to(
        DEVICE
    )
    float_pos = torch.tensor([0.9, 1.9], dtype=torch.float32, device=DEVICE)
    with pytest.raises(TypeError, match="integer"):
        mla_qkv_rope(hidden, float_pos, weights, config)
    bool_pos = torch.tensor([True, False], dtype=torch.bool, device=DEVICE)
    with pytest.raises(TypeError, match="integer"):
        mla_qkv_rope(hidden, bool_pos, weights, config)

    # A hand-built cache with float positions is rejected on reconstruction.
    latent = build_mla_kv_cache(
        hidden, torch.tensor([0, 1], dtype=torch.long, device=DEVICE), weights, config
    )
    bad = MlaKVCache(
        positions=torch.tensor([0.0, 1.0], dtype=torch.float32, device=DEVICE),
        kv_latent=latent.kv_latent,
        k_rope_raw=latent.k_rope_raw,
    )
    with pytest.raises(TypeError, match="integer"):
        reconstruct_mla_kv(bad, weights, config)


def test_expanded_cache_table_identity_keeps_forms_consistent():
    """A custom-table expansion must not be served as if it were the default."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(3, config.hidden_size, generator=torch.Generator().manual_seed(72)).to(
        DEVICE
    )
    positions = torch.tensor([0, 3, 7], dtype=torch.long, device=DEVICE)
    custom = build_rope_cos_sin_table(8, config.qk_rope_head_dim, 123_456.0, device=DEVICE)

    expanded_custom = build_mla_kv_cache(
        hidden, positions, weights, config, store_expanded=True, cos_sin_cache=custom
    )
    latent = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)

    # Reconstructing without a table must recompute with the default table,
    # matching the latent cache, not return the stored custom rotation.
    recon_exp_default = reconstruct_mla_kv(expanded_custom, weights, config)
    recon_lat_default = reconstruct_mla_kv(latent, weights, config)
    assert torch.equal(recon_exp_default.k_rope, recon_lat_default.k_rope)
    assert not torch.allclose(recon_exp_default.k_rope, expanded_custom.k_rope, rtol=0, atol=1e-6)

    # Requesting the build table returns the stored expansion, bitwise equal to
    # recomputing the latent cache with the same table.
    recon_exp_custom = reconstruct_mla_kv(expanded_custom, weights, config, cos_sin_cache=custom)
    recon_lat_custom = reconstruct_mla_kv(latent, weights, config, cos_sin_cache=custom)
    assert torch.equal(recon_exp_custom.k_rope, expanded_custom.k_rope)
    assert torch.equal(recon_exp_custom.k_rope, recon_lat_custom.k_rope)


def test_reconstruct_rejects_wrong_cache_widths():
    """A malformed cache (wider k_rope_raw, wrong latent width) fails closed."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(73)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    base = build_mla_kv_cache(hidden, positions, weights, config)

    wide_rope = MlaKVCache(
        positions=base.positions.clone(),
        kv_latent=base.kv_latent,
        k_rope_raw=torch.randn(2, config.qk_rope_head_dim + 64, device=DEVICE),
    )
    with pytest.raises(ValueError, match="k_rope_raw"):
        reconstruct_mla_kv(wide_rope, weights, config)

    wrong_latent = MlaKVCache(
        positions=base.positions.clone(),
        kv_latent=torch.randn(2, config.kv_lora_rank + 8, device=DEVICE),
        k_rope_raw=base.k_rope_raw,
    )
    with pytest.raises(ValueError, match="kv_latent"):
        reconstruct_mla_kv(wrong_latent, weights, config)


# ---------------------------------------------------------------------------
# Review round 3: cache device/dtype validation, thread safety, table reuse
# ---------------------------------------------------------------------------


def test_reconstruct_rejects_malformed_expanded_cache_and_validates_types_first():
    """Expanded tensors must match device/dtype; bad types raise TypeError."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(81)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    expanded = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)

    # Non-Tensor positions must raise TypeError, not AttributeError from
    # accessing .shape before validating the field.
    bad_positions = MlaKVCache(
        positions=[0, 1],
        kv_latent=expanded.kv_latent,
        k_rope_raw=expanded.k_rope_raw,
    )
    with pytest.raises(TypeError, match="positions"):
        reconstruct_mla_kv(bad_positions, weights, config)

    # Expanded tensors with mismatched dtypes are rejected.
    mixed = MlaKVCache(
        positions=expanded.positions.clone(),
        kv_latent=expanded.kv_latent,
        k_rope_raw=expanded.k_rope_raw,
        k_nope=expanded.k_nope,
        k_rope=expanded.k_rope.to(torch.float16),
        v=expanded.v,
        store_expanded=True,
        expansion_cos_sin_cache=expanded.expansion_cos_sin_cache,
    )
    with pytest.raises(ValueError, match="dtype"):
        reconstruct_mla_kv(mixed, weights, config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cross-device cache check requires CUDA")
def test_reconstruct_rejects_wrong_device_expanded_cache_and_table():
    """Offloaded expanded tensors and tables fail closed with clear errors."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(82)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    expanded = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)

    offloaded = MlaKVCache(
        positions=expanded.positions.clone(),
        kv_latent=expanded.kv_latent,
        k_rope_raw=expanded.k_rope_raw,
        k_nope=expanded.k_nope,
        k_rope=expanded.k_rope,
        v=expanded.v.cpu(),
        store_expanded=True,
        expansion_cos_sin_cache=expanded.expansion_cos_sin_cache,
    )
    with pytest.raises(ValueError, match="v is on"):
        reconstruct_mla_kv(offloaded, weights, config)

    cpu_table = build_rope_cos_sin_table(4, config.qk_rope_head_dim, 10_000.0, device="cpu")
    with pytest.raises(ValueError, match="cos_sin_cache is on"):
        reconstruct_mla_kv(expanded, weights, config, cos_sin_cache=cpu_table)

    bad_stored = MlaKVCache(
        positions=expanded.positions.clone(),
        kv_latent=expanded.kv_latent,
        k_rope_raw=expanded.k_rope_raw,
        k_nope=expanded.k_nope,
        k_rope=expanded.k_rope,
        v=expanded.v,
        store_expanded=True,
        expansion_cos_sin_cache=cpu_table,
    )
    with pytest.raises(ValueError, match="expansion_cos_sin_cache is on"):
        reconstruct_mla_kv(bad_stored, weights, config)


def test_strict_linear_thread_safe_precision_restore():
    """Concurrent strict_linear calls stay exact and restore global precision."""
    gen = torch.Generator().manual_seed(91)
    x = torch.randn(16, 32, generator=gen, dtype=torch.float32).to(DEVICE)
    w = torch.randn(32, 32, generator=gen, dtype=torch.float32).to(DEVICE)
    expected = strict_linear(x, w)

    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")

        def run(_):
            return [torch.equal(strict_linear(x, w), expected) for _ in range(20)]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run, range(4)))
        assert all(all(batch) for batch in results)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(prev)


def test_default_rope_table_cache_grows_and_slices():
    """A cached table for a larger position range serves smaller requests."""
    gen = torch.Generator().manual_seed(92)
    x = torch.randn(2, 1, 8, generator=gen, dtype=torch.float32).to(DEVICE)
    far = torch.tensor([200, 201], dtype=torch.long, device=DEVICE)
    near = torch.tensor([3, 4], dtype=torch.long, device=DEVICE)
    theta = 654_321.0

    far_out = apply_interleaved_rope(x, far, rope_dim=8, theta=theta)
    near_out = apply_interleaved_rope(x, near, rope_dim=8, theta=theta)
    ref_table = build_rope_cos_sin_table(202, 8, theta, device=DEVICE)
    assert torch.equal(
        far_out, apply_interleaved_rope(x, far, rope_dim=8, theta=theta, cos_sin_cache=ref_table)
    )
    assert torch.equal(
        near_out, apply_interleaved_rope(x, near, rope_dim=8, theta=theta, cos_sin_cache=ref_table)
    )


# ---------------------------------------------------------------------------
# Review round 4: bounded default tables, cache storage, weight dtype, theta
# ---------------------------------------------------------------------------


def test_default_rope_table_bounds_positions_before_allocation():
    """Default tables reject out-of-range positions; explicit tables may extend."""
    gen = torch.Generator().manual_seed(101)
    x = torch.randn(1, 1, 8, generator=gen, dtype=torch.float32).to(DEVICE)
    too_far = torch.tensor([DEFAULT_MAX_POSITION], dtype=torch.long, device=DEVICE)
    with pytest.raises(ValueError, match="outside the default-table range"):
        apply_interleaved_rope(x, too_far, rope_dim=8, theta=10_000.0)

    # A config-level limit fails closed in the MLA entry points too.
    limited = replace(SMALL, max_position=16)
    weights = _weights(limited)
    hidden = torch.randn(1, limited.hidden_size, generator=gen).to(DEVICE)
    with pytest.raises(ValueError, match="outside the configured range"):
        mla_qkv_rope(
            hidden,
            torch.tensor([16], dtype=torch.long, device=DEVICE),
            weights,
            limited,
        )

    # An explicit table still works beyond the default-table bound.
    custom_limit = 8
    table = build_rope_cos_sin_table(20, 8, 10_000.0, device=DEVICE)
    out = apply_interleaved_rope(
        x,
        torch.tensor([19], dtype=torch.long, device=DEVICE),
        rope_dim=8,
        theta=10_000.0,
        cos_sin_cache=table,
        max_position=custom_limit,
    )
    assert out.shape == x.shape


def test_latent_cache_does_not_pin_full_kv_a_storage():
    """k_rope_raw must own only its slice, not the discarded kv_a columns."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(4, config.hidden_size, generator=torch.Generator().manual_seed(102)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=DEVICE)
    cache = build_mla_kv_cache(hidden, positions, weights, config)
    expected_bytes = cache.k_rope_raw.numel() * cache.k_rope_raw.element_size()
    assert cache.k_rope_raw.untyped_storage().nbytes() == expected_bytes


def test_validate_weights_rejects_integer_dtype():
    """Non-floating weights fail closed instead of being silently cast."""
    config = SMALL
    weights = _weights(config)
    bad = replace(weights, q_a_proj=weights.q_a_proj.to(torch.int32))
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(103)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    with pytest.raises(TypeError, match="floating point"):
        mla_qkv_rope(hidden, positions, bad, config)


def test_expanded_default_cache_theta_mismatch_recomputes():
    """A default-table expansion built with one theta is not reused for another."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(3, config.hidden_size, generator=torch.Generator().manual_seed(104)).to(
        DEVICE
    )
    positions = torch.tensor([0, 3, 7], dtype=torch.long, device=DEVICE)
    expanded = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)
    latent = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)

    other = replace(config, rope_theta=20_000.0)
    recon_exp = reconstruct_mla_kv(expanded, weights, other)
    recon_lat = reconstruct_mla_kv(latent, weights, other)
    assert torch.equal(recon_exp.k_rope, recon_lat.k_rope)
    assert not torch.allclose(recon_exp.k_rope, expanded.k_rope, rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# Review round 5: explicit-table escape hatch, negative positions, cache dtype
# ---------------------------------------------------------------------------


def test_explicit_table_unblocks_long_positions_in_mla_and_reconstruct():
    """A caller-supplied table allows positions beyond the config default bound."""
    config = replace(SMALL, max_position=8)
    weights = _weights(config)
    gen = torch.Generator().manual_seed(111)
    hidden = torch.randn(2, config.hidden_size, generator=gen).to(DEVICE)
    positions = torch.tensor([20, 21], dtype=torch.long, device=DEVICE)
    table = build_rope_cos_sin_table(32, config.qk_rope_head_dim, config.rope_theta, device=DEVICE)

    direct = mla_qkv_rope(hidden, positions, weights, config, cos_sin_cache=table)
    assert direct.k_rope.shape == (2, 1, config.qk_rope_head_dim)

    # A latent-only cache can be built with long positions, then reconstructed
    # with the explicit table; the default-table path still fails closed.
    latent = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)
    rebuilt = reconstruct_mla_kv(latent, weights, config, cos_sin_cache=table)
    assert torch.equal(rebuilt.k_rope, direct.k_rope)
    with pytest.raises(ValueError, match="configured range"):
        reconstruct_mla_kv(latent, weights, config)

    expanded = build_mla_kv_cache(
        hidden, positions, weights, config, store_expanded=True, cos_sin_cache=table
    )
    rebuilt_exp = reconstruct_mla_kv(expanded, weights, config, cos_sin_cache=table)
    assert torch.equal(rebuilt_exp.k_rope, expanded.k_rope)


def test_reconstruct_reuses_pre_expanded_cache_beyond_current_config_bound():
    """A stored expansion remains valid if the caller tightens max_position."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(112)).to(
        DEVICE
    )
    positions = torch.tensor([20, 21], dtype=torch.long, device=DEVICE)
    expanded = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)
    limited = replace(config, max_position=8)
    rebuilt = reconstruct_mla_kv(expanded, weights, limited)
    assert torch.equal(rebuilt.k_rope, expanded.k_rope)


def test_negative_positions_rejected_on_all_mla_paths():
    """Negative positions fail closed before any projection or cache store."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(113)).to(
        DEVICE
    )
    neg = torch.tensor([-1, 0], dtype=torch.long, device=DEVICE)
    with pytest.raises(ValueError, match="non-negative"):
        mla_qkv_rope(hidden, neg, weights, config)
    with pytest.raises(ValueError, match="non-negative"):
        build_mla_kv_cache(hidden, neg, weights, config, store_expanded=False)


def test_reconstruct_rejects_non_floating_latent_cache():
    """Integer latent fields fail closed instead of producing integer K/V."""
    config = SMALL
    weights = _weights(config)
    hidden = torch.randn(2, config.hidden_size, generator=torch.Generator().manual_seed(114)).to(
        DEVICE
    )
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    base = build_mla_kv_cache(hidden, positions, weights, config)
    bad_latent = replace(base, kv_latent=base.kv_latent.to(torch.int32))
    with pytest.raises(TypeError, match="floating point"):
        reconstruct_mla_kv(bad_latent, weights, config)
    bad_rope = replace(base, k_rope_raw=base.k_rope_raw.to(torch.int64))
    with pytest.raises(TypeError, match="floating point"):
        reconstruct_mla_kv(bad_rope, weights, config)


# ---------------------------------------------------------------------------
# Review round 6: stale expanded KV invalidation and table separation
# ---------------------------------------------------------------------------


def test_inplace_rope_table_update_invalidates_expanded_cache():
    """Mutating the explicit table in place must not reuse stale k_rope."""
    config = SMALL
    weights = _weights(config)
    gen = torch.Generator().manual_seed(121)
    hidden = torch.randn(3, config.hidden_size, generator=gen).to(DEVICE)
    positions = torch.tensor([0, 3, 7], dtype=torch.long, device=DEVICE)
    table = build_rope_cos_sin_table(16, config.qk_rope_head_dim, 123_456.0, device=DEVICE)
    expanded = build_mla_kv_cache(
        hidden, positions, weights, config, store_expanded=True, cos_sin_cache=table
    )
    latent = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)
    stale = expanded.k_rope.clone()

    # In-place update of the caller's table: the cache snapshot must detect it.
    table.copy_(build_rope_cos_sin_table(16, config.qk_rope_head_dim, 10_000.0, device=DEVICE))
    rebuilt_exp = reconstruct_mla_kv(expanded, weights, config, cos_sin_cache=table)
    rebuilt_lat = reconstruct_mla_kv(latent, weights, config, cos_sin_cache=table)
    assert torch.equal(rebuilt_exp.k_rope, rebuilt_lat.k_rope)
    assert not torch.allclose(rebuilt_exp.k_rope, stale, rtol=0, atol=1e-5)


def test_projection_update_invalidates_expanded_cache():
    """A kv_b_proj replacement or in-place update invalidates stored K/V."""
    config = SMALL
    weights = _weights(config)
    gen = torch.Generator().manual_seed(122)
    hidden = torch.randn(2, config.hidden_size, generator=gen).to(DEVICE)
    positions = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    expanded = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=True)
    latent = build_mla_kv_cache(hidden, positions, weights, config, store_expanded=False)
    stale_nope = expanded.k_nope.clone()
    stale_v = expanded.v.clone()

    # In-place projection update (normal tensor op increments _version).
    weights.kv_b_proj.neg_()
    rebuilt_exp = reconstruct_mla_kv(expanded, weights, config)
    rebuilt_lat = reconstruct_mla_kv(latent, weights, config)
    assert torch.equal(rebuilt_exp.k_nope, rebuilt_lat.k_nope)
    assert torch.equal(rebuilt_exp.v, rebuilt_lat.v)
    assert not torch.allclose(rebuilt_exp.k_nope, stale_nope, rtol=0, atol=1e-5)
    assert not torch.allclose(rebuilt_exp.v, stale_v, rtol=0, atol=1e-5)

    # Replacing the projection tensor object also invalidates.
    weights.kv_b_proj = -weights.kv_b_proj
    rebuilt_exp2 = reconstruct_mla_kv(expanded, weights, config)
    rebuilt_lat2 = reconstruct_mla_kv(latent, weights, config)
    assert torch.equal(rebuilt_exp2.k_nope, rebuilt_lat2.k_nope)
    assert torch.equal(rebuilt_exp2.v, rebuilt_lat2.v)


def test_attention_and_indexer_default_tables_never_alias():
    """Attention and indexer default tables use separate cache namespaces."""
    theta = 424_242.0
    gen = torch.Generator().manual_seed(123)
    x = torch.randn(2, 1, 8, generator=gen).to(DEVICE)
    positions = torch.tensor([1, 2], dtype=torch.long, device=DEVICE)
    apply_interleaved_rope(x, positions, rope_dim=8, theta=theta)
    indexer = IndexerRoPEConfig(num_heads=1, head_dim=8, rope_dim=8, theta=theta)
    apply_indexer_rope(x, positions, indexer)

    device_key = str(x.device)
    keys = [
        key
        for key in _DEFAULT_TABLE_CACHE
        if key[1] == 8 and key[2] == theta and key[3] == device_key
    ]
    namespaces = {key[0] for key in keys}
    assert {"attention", "indexer"} <= namespaces
    # Different theta values still get distinct entries within each namespace.
    other_theta = 777_777.0
    apply_interleaved_rope(x, positions, rope_dim=8, theta=other_theta)
    assert any(
        key[0] == "attention" and key[2] == other_theta and key[3] == device_key
        for key in _DEFAULT_TABLE_CACHE
    )
