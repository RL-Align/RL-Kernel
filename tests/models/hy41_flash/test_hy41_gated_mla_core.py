# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash Gated MLA core, Interleaved MRoPE, and FP32 Sink (RFC #1408 item 10)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.shared.triton.hy41_flash.gated_mla import (
    _TRITON_AVAILABLE,
    ATTN_BWD_DKV_KERNEL_ID,
    ATTN_BWD_DQ_KERNEL_ID,
    ATTN_BWD_DSINK_KERNEL_ID,
    GATE_MUL_BWD_KERNEL_ID,
    MROPE_KERNEL_ID,
)
from rl_engine.models.hy41_flash.gated_mla import (
    HY41_QK_HEAD_DIM,
    HY41_QK_ROPE_HEAD_DIM,
    HY41_SPARSE_ROPE_THETA,
    HY41_SWA_ROPE_THETA,
    HY41_V_HEAD_DIM,
    Hy41GatedMLAConfig,
    Hy41GatedMLACore,
    apply_hy41_interleaved_mrope,
    compute_interleaved_mrope_cos_sin,
    hy41_sigmoid_gate_mul,
    hy41_sink_attention,
    hy41_sink_attention_reference_fp64,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)


def _requires_cuda_triton():
    return pytest.mark.skipif(
        not (torch.cuda.is_available() and _TRITON_AVAILABLE),
        reason="requires CUDA + Triton",
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous()


def _assert_bytes(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(_bits(a), _bits(b))


def test_hy41_gated_mla_config_and_mrope_cpu():
    sparse_cfg = Hy41GatedMLAConfig(layer_type="indexed_attention")
    assert sparse_cfg.num_heads == 32 and sparse_cfg.rope_theta == 1e7
    assert sparse_cfg.sliding_window == -1
    assert sparse_cfg.qk_head_dim == 256 and sparse_cfg.v_head_dim == 256

    swa_cfg = Hy41GatedMLAConfig(layer_type="sliding_attention")
    assert swa_cfg.num_heads == 64 and swa_cfg.rope_theta == 1e4
    assert swa_cfg.sliding_window == 512

    # Negative controls: wrong head count, swapped theta, invalid window, invalid MRoPE section.
    with pytest.raises(ValueError, match="num_heads=32"):
        Hy41GatedMLAConfig(layer_type="indexed_attention", num_heads=64)
    with pytest.raises(ValueError, match="rope_theta"):
        Hy41GatedMLAConfig(layer_type="indexed_attention", rope_theta=1e4)
    with pytest.raises(ValueError, match="rope_theta"):
        Hy41GatedMLAConfig(layer_type="sliding_attention", rope_theta=1e7)
    with pytest.raises(ValueError, match="sliding_window"):
        Hy41GatedMLAConfig(layer_type="sliding_attention", sliding_window=-1)
    with pytest.raises(ValueError, match="sliding_window=512"):
        Hy41GatedMLAConfig(layer_type="sliding_attention", sliding_window=256)
    with pytest.raises(ValueError, match="mrope_section"):
        Hy41GatedMLAConfig(mrope_section=(10, 10, 10))

    # Verify interleaved MRoPE [12, 10, 10] layout and negative control for swapped axes.
    pos_thw = torch.stack(
        [
            torch.arange(8).unsqueeze(0),
            torch.arange(100, 108).unsqueeze(0),
            torch.arange(200, 208).unsqueeze(0),
        ],
        dim=0,
    )
    cos_ok, sin_ok = compute_interleaved_mrope_cos_sin(pos_thw, rope_theta=HY41_SWA_ROPE_THETA)
    assert cos_ok.shape == (1, 8, 32) and cos_ok.dtype == torch.float32

    pos_swapped = pos_thw[[1, 0, 2]]  # swap T and H axes
    cos_bad, _ = compute_interleaved_mrope_cos_sin(pos_swapped, rope_theta=HY41_SWA_ROPE_THETA)
    assert not torch.allclose(cos_ok, cos_bad, atol=1e-4)


@_requires_cuda_triton()
@pytest.mark.parametrize("rope_theta", [HY41_SPARSE_ROPE_THETA, HY41_SWA_ROPE_THETA])
def test_hy41_interleaved_mrope_fwd_bwd_and_swapped_axes_negative_control(rope_theta):
    torch.manual_seed(1001)
    b_size, h_size, s_len = 2, 16, 48
    pos_3d = torch.stack(
        [
            torch.arange(s_len, device="cuda").unsqueeze(0).expand(b_size, -1),
            (torch.arange(s_len, device="cuda") * 2 + 5).unsqueeze(0).expand(b_size, -1),
            (torch.arange(s_len, device="cuda") * 3 + 11).unsqueeze(0).expand(b_size, -1),
        ],
        dim=0,
    )
    cos_h, sin_h = compute_interleaved_mrope_cos_sin(pos_3d, rope_theta=rope_theta)
    x = torch.randn(
        b_size, h_size, s_len, HY41_QK_ROPE_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    g_out = torch.randn_like(x)

    x_req = x.detach().clone().requires_grad_(True)
    reset_backward_runtime()
    y = apply_hy41_interleaved_mrope(x_req, cos_h, sin_h)
    (y * g_out).sum().backward()
    events = snapshot_backward_runtime()
    assert events["hy41_interleaved_mrope"]["kernel_id"] == MROPE_KERNEL_ID

    # Independent FP64 golden forward + backward.
    x_ref = x.detach().double().requires_grad_(True)
    cd = cos_h.double().unsqueeze(1)
    sd = sin_h.double().unsqueeze(1)
    ev, od = x_ref[..., 0::2], x_ref[..., 1::2]
    y_ref = torch.stack([ev * cd - od * sd, od * cd + ev * sd], dim=-1).flatten(-2)
    (y_ref * g_out.double()).sum().backward()

    torch.testing.assert_close(y.double(), y_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(x_req.grad.double(), x_ref.grad, atol=2e-2, rtol=1e-2)

    # Negative control: swapping MRoPE axes MUST strictly fail tolerance check.
    cos_swapped, sin_swapped = compute_interleaved_mrope_cos_sin(
        pos_3d[[0, 2, 1]], rope_theta=rope_theta
    )
    y_swapped = apply_hy41_interleaved_mrope(x, cos_swapped, sin_swapped)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_swapped.double(), y_ref, atol=5e-2, rtol=5e-2)


@_requires_cuda_triton()
@pytest.mark.parametrize("num_heads", [32, 64])
def test_hy41_sink_attention_fwd_bwd_vs_fp64_and_sink_not_value_negative_control(num_heads):
    torch.manual_seed(1002 + num_heads)
    b_size, s_len = 2, 72
    q = torch.randn(b_size, num_heads, s_len, HY41_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b_size, num_heads, s_len, HY41_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b_size, num_heads, s_len, HY41_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    # Non-trivial FP32 sink values so p_sink is ~0.2-0.5 and d_sink has strong O(1) RMS!
    sinks = torch.linspace(0.5, 2.5, num_heads, device="cuda", dtype=torch.float32)

    q_req = q.detach().clone().requires_grad_(True)
    k_req = k.detach().clone().requires_grad_(True)
    v_req = v.detach().clone().requires_grad_(True)
    s_req = sinks.detach().clone().requires_grad_(True)

    reset_backward_runtime()
    out, lse = hy41_sink_attention(q_req, k_req, v_req, s_req, return_lse=True)
    assert not lse.requires_grad
    g_out = torch.randn_like(out) * 2.0
    (out * g_out).sum().backward()
    events = snapshot_backward_runtime()
    kid = events["hy41_sink_attention"]["kernel_id"]
    assert ATTN_BWD_DQ_KERNEL_ID in kid
    assert ATTN_BWD_DKV_KERNEL_ID in kid
    assert ATTN_BWD_DSINK_KERNEL_ID in kid

    # Independent FP64 golden forward + backward.
    q_ref = q.detach().double().requires_grad_(True)
    k_ref = k.detach().double().requires_grad_(True)
    v_ref = v.detach().double().requires_grad_(True)
    s_ref = sinks.detach().double().requires_grad_(True)
    out_ref, lse_ref = hy41_sink_attention_reference_fp64(q_ref, k_ref, v_ref, s_ref)
    (out_ref * g_out.double()).sum().backward()

    torch.testing.assert_close(out.double(), out_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(lse.double(), lse_ref, atol=2e-4, rtol=2e-4)

    for name, got, ref, lim in (
        ("dq", q_req.grad.double(), q_ref.grad, (3e-2, 2e-2)),
        ("dk", k_req.grad.double(), k_ref.grad, (3e-2, 2e-2)),
        ("dv", v_req.grad.double(), v_ref.grad, (3e-2, 2e-2)),
        # dsink sums over B * S_Q tokens from BF16 O (~0.8% ULP per element).
        ("dsink", s_req.grad.double(), s_ref.grad, (6e-2, 2e-2)),
    ):
        rms = float(ref.pow(2).mean().sqrt().item())
        assert rms >= 0.25, f"{name} RMS too small: {rms:.4f}"
        torch.testing.assert_close(got, ref, atol=lim[0], rtol=lim[1])
        for bad in (torch.zeros_like(got), -got):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(bad, ref, atol=lim[0], rtol=lim[1])

    # Negative control: sink MUST NOT enter value numerator!
    out_buggy_sink_val, _ = hy41_sink_attention_reference_fp64(
        q.detach(), k.detach(), v.detach(), sinks.detach(), include_sink_as_value=True
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out.double(), out_buggy_sink_val, atol=5e-2, rtol=5e-2)

    # Non-FP32 sink fails closed.
    with pytest.raises(TypeError, match="float32"):
        hy41_sink_attention(q, k, v, sinks.bfloat16())


@_requires_cuda_triton()
@pytest.mark.parametrize("layer_type", ["indexed_attention", "sliding_attention"])
def test_hy41_gated_mla_core_32h_and_64h_end_to_end_and_invariance(layer_type):
    """End-to-end Gated MLA core on real Hy4.1-flash 32H (1e7) and 64H (1e4) dims."""
    torch.manual_seed(1010 if layer_type == "indexed_attention" else 1020)
    cfg = Hy41GatedMLAConfig(layer_type=layer_type)
    mod = Hy41GatedMLACore(cfg, device="cuda")
    with torch.no_grad():
        mod.learnable_sink_param.uniform_(0.2, 1.2)

    b_size, seq_len = 2, 40
    x = torch.randn(b_size, seq_len, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(b_size, -1)

    x_req = x.detach().clone().requires_grad_(True)
    reset_backward_runtime()
    y = mod(x_req, pos)
    assert y.shape == (b_size, seq_len, cfg.hidden_size) and y.dtype == torch.bfloat16
    g_out = torch.randn_like(y) * 0.25
    (y * g_out).sum().backward()
    events = snapshot_backward_runtime()
    assert "hy41_sigmoid_gate_mul" in events
    assert events["hy41_sigmoid_gate_mul"]["kernel_id"] == GATE_MUL_BWD_KERNEL_ID
    assert mod.learnable_sink_param.grad is not None
    assert bool(mod.learnable_sink_param.grad.isfinite().all())
    assert float(mod.learnable_sink_param.grad.abs().max().item()) > 0.0

    # Independent FP64 forward comparison.
    with torch.no_grad():
        y_ref = mod.forward_reference_fp64(x, pos)
    torch.testing.assert_close(y.double(), y_ref, atol=6e-2, rtol=3e-2)

    # Batch & repeatability invariance: B=1 slice matches B=2 batch bit-for-bit!
    with torch.no_grad():
        y_rep = mod(x, pos)
        _assert_bytes(y, y_rep)
        y_b0 = mod(x[0:1], pos[0:1])
        y_b1 = mod(x[1:2], pos[1:2])
        _assert_bytes(y[0:1], y_b0)
        _assert_bytes(y[1:2], y_b1)
        # Reversed batch order matches bit-for-bit!
        y_rev = mod(x[[1, 0]], pos[[1, 0]])
        _assert_bytes(y[[1, 0]], y_rev)


@_requires_cuda_triton()
def test_hy41_sigmoid_gate_mul_fwd_bwd_vs_fp64():
    torch.manual_seed(1099)
    x = torch.randn(32, 64, 256, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(32, 64, 256, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x) * 2.0

    x_req = x.detach().clone().requires_grad_(True)
    g_req = g.detach().clone().requires_grad_(True)
    y = hy41_sigmoid_gate_mul(x_req, g_req)
    (y * dy).sum().backward()

    x_ref = x.detach().double().requires_grad_(True)
    g_ref = g.detach().double().requires_grad_(True)
    y_ref = x_ref * torch.sigmoid(g_ref)
    (y_ref * dy.double()).sum().backward()

    torch.testing.assert_close(y.double(), y_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(x_req.grad.double(), x_ref.grad, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(g_req.grad.double(), g_ref.grad, atol=3e-2, rtol=2e-2)


@_requires_cuda_triton()
def test_hy41_long_context_grid_and_int64_offset_regression():
    """Verify S > 65,535 gridDim.x placement and (when >=24 GiB free) numel > 2^31 int64 offsets."""
    from rl_engine.backends.shared.triton.hy41_flash.gated_mla import (
        interleaved_mrope_triton,
        sigmoid_gate_mul_backward_triton,
        sigmoid_gate_mul_forward_triton,
    )

    # S = 70,000 > 65,535 (CUDA gridDim.y cap) must succeed without invalid-config launch failure.
    s_long = 70000
    pos = torch.arange(s_long, device="cuda", dtype=torch.int64).view(1, 1, s_long)
    pos_3d = pos.expand(3, 1, s_long).contiguous()
    cos_l, sin_l = compute_interleaved_mrope_cos_sin(pos_3d, rope_theta=1e4)
    x_long = torch.randn(1, 2, s_long, 64, device="cuda", dtype=torch.bfloat16)
    y_long = interleaved_mrope_triton(x_long, cos_l, sin_l)
    assert y_long.shape == x_long.shape and bool(torch.isfinite(y_long).all())

    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes >= 24 * 1024**3:
        n_big = (1 << 31) + 4096
        xb = torch.full((n_big,), 1.5, device="cuda", dtype=torch.bfloat16)
        gb = torch.zeros((n_big,), device="cuda", dtype=torch.bfloat16)
        ob = sigmoid_gate_mul_forward_triton(xb, gb)
        assert float(ob[0].item()) == 0.75 and float(ob[1 << 31].item()) == 0.75
        assert float(ob[-1].item()) == 0.75
        # Verify backward beyond 2^31 (dx only to keep peak VRAM ~17 GiB).
        dx_b, _ = sigmoid_gate_mul_backward_triton(xb, gb, ob, need_x=True, need_g=False)
        assert float(dx_b[-1].item()) == 0.375
        del xb, gb, ob, dx_b
        torch.cuda.empty_cache()


@_requires_cuda_triton()
def test_hy41_gated_mla_empty_batch_telemetry_and_grid_y_guard():
    """Empty inputs must not emit backward telemetry; b*h > 65535 fails closed on host."""
    from rl_engine.backends.shared.triton.hy41_flash.gated_mla import (
        interleaved_mrope_triton,
        sink_attention_backward_triton,
        sink_attention_forward_triton,
    )

    # Empty-batch backward telemetry guards across all 3 autograd wrappers.
    x_empty = torch.empty((0, 4, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos_empty = torch.empty((0, 8, 32), device="cuda", dtype=torch.float32)
    sin_empty = torch.empty((0, 8, 32), device="cuda", dtype=torch.float32)
    reset_backward_runtime()
    y_mrope = apply_hy41_interleaved_mrope(x_empty, cos_empty, sin_empty)
    y_mrope.sum().backward()
    assert snapshot_backward_runtime() == {}

    q_e = torch.empty((0, 4, 8, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_e = torch.empty((0, 4, 8, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_e = torch.empty((0, 4, 8, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s_e = torch.zeros((4,), device="cuda", dtype=torch.float32, requires_grad=True)
    reset_backward_runtime()
    o_e, lse_e = hy41_sink_attention(q_e, k_e, v_e, s_e, return_lse=True)
    assert not lse_e.requires_grad
    o_e.sum().backward()
    assert snapshot_backward_runtime() == {}

    gx_e = torch.empty((0, 4, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gg_e = torch.empty((0, 4, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reset_backward_runtime()
    hy41_sigmoid_gate_mul(gx_e, gg_e).sum().backward()
    assert snapshot_backward_runtime() == {}

    # Host gridDim.y guard (b_size * h_size > 65535) fails closed before kernel launch.
    x_ov = torch.empty((1025, 64, 0, 64), device="cuda", dtype=torch.bfloat16)
    c_ov = torch.empty((1025, 0, 32), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="gridDim.y"):
        interleaved_mrope_triton(x_ov, c_ov, c_ov)

    q_ov = torch.empty((1025, 64, 0, 256), device="cuda", dtype=torch.bfloat16)
    s_ov = torch.zeros((64,), device="cuda", dtype=torch.float32)
    lse_ov = torch.empty((1025, 64, 0), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="gridDim.y"):
        sink_attention_forward_triton(q_ov, q_ov, q_ov, s_ov, scale=0.0625)
    with pytest.raises(ValueError, match="gridDim.y"):
        sink_attention_backward_triton(q_ov, q_ov, q_ov, s_ov, q_ov, lse_ov, q_ov, scale=0.0625)


@_requires_cuda_triton()
def test_hy41_sliding_attention_default_window_512_beyond_512_tokens():
    """Verify sliding_attention defaults to 512-token window and strictly evicts t-512."""
    torch.manual_seed(1512)
    s_len = 544  # > 512
    # 1. Core module with sliding_attention config defaults to window_size=512 (no explicit arg).
    cfg = Hy41GatedMLAConfig(layer_type="sliding_attention")
    assert cfg.sliding_window == 512
    mod = Hy41GatedMLACore(cfg, device="cuda")
    x = torch.randn(1, s_len, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(s_len, device="cuda").unsqueeze(0)

    with torch.no_grad():
        y_base = mod(x, pos)
        x_poison = x.clone()
        x_poison[:, 0, :].fill_(25.0)
        y_poison = mod(x_poison, pos)
        # Position 511 sees token 0 (inside [0, 511]) -> output changes.
        assert not torch.equal(_bits(y_base[:, 511]), _bits(y_poison[:, 511]))
        # Positions >= 512 strictly evict token 0 -> outputs stay bit-identical.
        _assert_bytes(y_base[:, 512:], y_poison[:, 512:])

    # 2. Direct windowed sink attention fwd + bwd vs FP64 oracle at S=544, window_size=512.
    q = torch.randn(1, 8, s_len, HY41_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 8, s_len, HY41_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 8, s_len, HY41_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sinks = torch.linspace(0.5, 2.0, 8, device="cuda", dtype=torch.float32)

    # Downstream grad only on queries >= 512 must produce strictly zero grad on key/value 0.
    q_ev = q.clone().requires_grad_(True)
    k_ev = k.clone().requires_grad_(True)
    v_ev = v.clone().requires_grad_(True)
    out_ev = hy41_sink_attention(q_ev, k_ev, v_ev, sinks, window_size=512)
    dy_ev = torch.zeros_like(out_ev)
    dy_ev[:, :, 512:, :].normal_(0.0, 2.0)
    (out_ev * dy_ev).sum().backward()
    assert torch.equal(k_ev.grad[:, :, 0, :], torch.zeros_like(k_ev.grad[:, :, 0, :]))
    assert torch.equal(v_ev.grad[:, :, 0, :], torch.zeros_like(v_ev.grad[:, :, 0, :]))
    assert float(k_ev.grad[:, :, 1:, :].abs().max().item()) > 0.0

    # Full dense fwd + bwd comparison against FP64 golden at S=544, window_size=512.
    q1, k1, v1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, sinks)]
    o1, lse1 = hy41_sink_attention(q1, k1, v1, s1, window_size=512, return_lse=True)
    dy = torch.randn_like(o1) * 4.0
    (o1 * dy).sum().backward()

    q2, k2, v2, s2 = [t.double().requires_grad_(True) for t in (q, k, v, sinks)]
    o2, lse2 = hy41_sink_attention_reference_fp64(q2, k2, v2, s2, window_size=512)
    (o2 * dy.double()).sum().backward()

    torch.testing.assert_close(o1.double(), o2, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(lse1.double(), lse2, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(q1.grad.double(), q2.grad, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(k1.grad.double(), k2.grad, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(v1.grad.double(), v2.grad, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(s1.grad.double(), s2.grad, atol=3e-1, rtol=2e-2)
