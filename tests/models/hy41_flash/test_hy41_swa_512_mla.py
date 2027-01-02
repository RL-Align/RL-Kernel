# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash 512-token SWA Gated MLA + FP32 Sink (RFC #1408 item 14)."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from rl_engine.backends.shared.triton.hy41_flash.swa_mla import (
    _TRITON_AVAILABLE,
    SWA_BWD_DKV_KERNEL_ID,
    SWA_BWD_DQ_KERNEL_ID,
    SWA_BWD_DSINK_KERNEL_ID,
    SWA_GATE_BWD_KERNEL_ID,
)
from rl_engine.models.hy41_flash.swa_mla import (
    HY41_SWA_NUM_HEADS,
    HY41_SWA_QK_HEAD_DIM,
    HY41_SWA_V_HEAD_DIM,
    HY41_SWA_WINDOW,
    Hy41SwaKvCache,
    hy41_swa_512_attention,
    hy41_swa_512_attention_reference_fp64,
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


def test_hy41_swa_512_validation_cpu():
    q = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    k = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    v = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    s = torch.zeros(8, dtype=torch.float32)
    with pytest.raises(ValueError, match="window_size"):
        hy41_swa_512_attention(q, k, v, s, window_size=0)
    with pytest.raises(ValueError, match="must be on CUDA"):
        hy41_swa_512_attention(q, k, v, s)
    with pytest.raises(ValueError, match="ring capacity"):
        Hy41SwaKvCache(num_seqs=1, num_heads=8, window_size=512, capacity=256, device="cpu")
    with pytest.raises(ValueError, match="power of two"):
        Hy41SwaKvCache(num_seqs=1, num_heads=8, d_qk=48, d_v=64, window_size=4, device="cpu")
    with pytest.raises(ValueError, match="power of two"):
        Hy41SwaKvCache(num_seqs=1, num_heads=8, d_qk=64, d_v=96, window_size=4, device="cpu")
    with pytest.raises(TypeError, match="cache dtype"):
        Hy41SwaKvCache(
            num_seqs=1,
            num_heads=8,
            d_qk=64,
            d_v=64,
            window_size=4,
            dtype=torch.float16,
            device="cpu",
        )
    with pytest.raises(TypeError, match="integer dtype"):
        hy41_swa_512_attention_reference_fp64(
            q, k, v, s, cu_seqlens_q=torch.tensor([0.0, 4.0]), cu_seqlens_k=[0, 4]
        )
    with pytest.raises(TypeError, match="must be ints"):
        hy41_swa_512_attention_reference_fp64(
            q, k, v, s, cu_seqlens_q=[False, 4], cu_seqlens_k=[0, 4]
        )

    # Atomic multi-seq preflight on CPU: if seq 1 overflows capacity, seq 0 must NOT mutate.
    cache_cpu = Hy41SwaKvCache(
        num_seqs=2, num_heads=8, d_qk=64, d_v=64, window_size=4, capacity=6, device="cpu"
    )
    k_before = cache_cpu.k_buf.clone()
    v_before = cache_cpu.v_buf.clone()
    q_bad = torch.randn(10, 8, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="exceeding ring capacity"):
        cache_cpu.append_and_attend(q_bad, q_bad, q_bad, s, cu_seqlens_q=[0, 3, 10])
    assert cache_cpu.seq_lens == [0, 0]
    assert torch.equal(cache_cpu.k_buf, k_before)
    assert torch.equal(cache_cpu.v_buf, v_before)


@_requires_cuda_triton()
@pytest.mark.parametrize("seq_len", [511, 512, 513, 1024])
def test_hy41_swa_512_boundaries_prefill_chunked_cached_decode_bitwise(seq_len):
    """Test exact 511/512/513/1024 boundaries + 0-bit prefill == chunked == ring-cache decode."""
    torch.manual_seed(1400 + seq_len)
    num_heads = 16 if seq_len == 1024 else 8
    q = torch.randn(seq_len, num_heads, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq_len, num_heads, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq_len, num_heads, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(seq_len, num_heads, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sinks = torch.linspace(0.2, 1.8, num_heads, device="cuda", dtype=torch.float32)

    # 1. Full prefill vs FP64 masked oracle.
    out_full, lse_full = hy41_swa_512_attention(
        q, k, v, sinks, gate=gate, window_size=HY41_SWA_WINDOW, return_lse=True
    )
    out_ref, lse_ref = hy41_swa_512_attention_reference_fp64(
        q, k, v, sinks, gate=gate, window_size=HY41_SWA_WINDOW
    )
    torch.testing.assert_close(out_full.double(), out_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(lse_full.double(), lse_ref, atol=2e-4, rtol=2e-4)

    # 2. Chunked prefill with uneven chunks + evicting ring-buffer cache (capacity=768 < 1024):
    #    MUST match full prefill BIT-FOR-BIT!
    cache_chunk = Hy41SwaKvCache(
        num_seqs=1,
        num_heads=num_heads,
        window_size=HY41_SWA_WINDOW,
        capacity=HY41_SWA_WINDOW + 256,
        device="cuda",
    )
    chunk_outs, chunk_lses = [], []
    chunk_sizes = [137, 251, 125, 199, 173, 139]
    pos = 0
    for cs in chunk_sizes:
        if pos >= seq_len:
            break
        end = min(seq_len, pos + cs)
        o_c, l_c = cache_chunk.append_and_attend(
            q[pos:end], k[pos:end], v[pos:end], sinks, gate=gate[pos:end], return_lse=True
        )
        chunk_outs.append(o_c)
        chunk_lses.append(l_c)
        pos = end
    _assert_bytes(out_full, torch.cat(chunk_outs, dim=0))
    _assert_bytes(lse_full, torch.cat(chunk_lses, dim=0))

    # 3. Cached decode (prefill prefix + 1-token-at-a-time decode across boundary):
    #    Minimal 512-slot evicting ring buffer for decode (after prefix <= 512) -> 0-bit parity!
    prefix_len = min(HY41_SWA_WINDOW, max(1, seq_len - 8))
    cache_dec = Hy41SwaKvCache(
        num_seqs=1,
        num_heads=num_heads,
        window_size=HY41_SWA_WINDOW,
        capacity=HY41_SWA_WINDOW,
        device="cuda",
    )
    if seq_len > HY41_SWA_WINDOW:
        with pytest.raises(ValueError, match="exceeding ring capacity"):
            cache_dec.append_and_attend(q, k, v, sinks)
    dec_outs = [
        cache_dec.append_and_attend(
            q[:prefix_len], k[:prefix_len], v[:prefix_len], sinks, gate=gate[:prefix_len]
        )
    ]
    for t in range(prefix_len, seq_len):
        dec_outs.append(
            cache_dec.append_and_attend(
                q[t : t + 1], k[t : t + 1], v[t : t + 1], sinks, gate=gate[t : t + 1]
            )
        )
    _assert_bytes(out_full, torch.cat(dec_outs, dim=0))


@_requires_cuda_triton()
def test_hy41_swa_512_negative_control_excludes_t_minus_512_and_cross_sample_leak():
    """Mandatory negative controls: t-512 strictly evicted; packed samples strictly isolated."""
    torch.manual_seed(1409)
    num_heads = 16
    # 1. Poison key 0 with extreme value: at t=511 (512th token) key 0 IS visible;
    #    at t=512 (513th token) key 0 = t - 512 MUST have ZERO effect!
    seq_len = 515
    q = torch.randn(seq_len, num_heads, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq_len, num_heads, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq_len, num_heads, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    sinks = torch.zeros(num_heads, device="cuda", dtype=torch.float32)

    out_base, lse_base = hy41_swa_512_attention(q, k, v, sinks, return_lse=True)

    k_poison = k.clone()
    v_poison = v.clone()
    k_poison[0] = q[512] * 5.0  # would dominate softmax at t=512 if t-512 leaked!
    v_poison[0].fill_(50.0)
    out_poison, lse_poison = hy41_swa_512_attention(q, k_poison, v_poison, sinks, return_lse=True)

    # At t=511 (key 0 is inside [0, 511]), poisoning key 0 MUST change output.
    assert not torch.equal(_bits(out_base[511]), _bits(out_poison[511]))
    # At t=512, 513, 514 (key 0 is <= t-512), output & LSE MUST be byte-identical!
    _assert_bytes(out_base[512:], out_poison[512:])
    _assert_bytes(lse_base[512:], lse_poison[512:])

    # Negative control: buggy [t-512, t] oracle disagrees massively at t=512!
    out_buggy, _ = hy41_swa_512_attention_reference_fp64(
        q, k_poison, v_poison, sinks, buggy_retain_t_minus_w=True
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out_poison[512].double(), out_buggy[512], atol=1e-1, rtol=1e-1)

    # 2. Packed multi-sample isolation: [513, 511, 520] packed into one tensor.
    lens = [513, 511, 520]
    cu = [0, 513, 513 + 511, 513 + 511 + 520]
    tot = cu[-1]
    qp = torch.randn(tot, num_heads, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    kp = torch.randn(tot, num_heads, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    vp = torch.randn(tot, num_heads, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    out_packed = hy41_swa_512_attention(qp, kp, vp, sinks, cu_seqlens_q=cu, cu_seqlens_k=cu)
    # Poison entire sample 0 -> samples 1 and 2 MUST stay bit-for-bit unchanged!
    kp_bad = kp.clone()
    vp_bad = vp.clone()
    kp_bad[:513].fill_(10.0)
    vp_bad[:513].fill_(-50.0)
    out_packed_bad = hy41_swa_512_attention(
        qp, kp_bad, vp_bad, sinks, cu_seqlens_q=cu, cu_seqlens_k=cu
    )
    _assert_bytes(out_packed[513:], out_packed_bad[513:])

    # Also verify each packed sample matches running it standalone bit-for-bit!
    for r in range(len(lens)):
        s0, s1 = cu[r], cu[r + 1]
        out_single = hy41_swa_512_attention(qp[s0:s1], kp[s0:s1], vp[s0:s1], sinks)
        _assert_bytes(out_packed[s0:s1], out_single)


@_requires_cuda_triton()
def test_hy41_swa_512_64h_backward_vs_fp64_and_evicted_key_zero_grad():
    """Full 64H SWA-512 Gated MLA + Sink backward vs FP64 (with O(1) RMS & negative controls)."""
    torch.manual_seed(1414)
    # Packed two samples [520, 515] at full Hy4.1-flash 64H SWA head count!
    cu = [0, 520, 1035]
    tot = cu[-1]
    q = torch.randn(
        tot, HY41_SWA_NUM_HEADS, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        tot, HY41_SWA_NUM_HEADS, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn(
        tot, HY41_SWA_NUM_HEADS, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    gate = torch.randn(
        tot, HY41_SWA_NUM_HEADS, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    sinks = torch.linspace(0.5, 2.0, HY41_SWA_NUM_HEADS, device="cuda", dtype=torch.float32)

    q_req = q.detach().clone().requires_grad_(True)
    k_req = k.detach().clone().requires_grad_(True)
    v_req = v.detach().clone().requires_grad_(True)
    g_req = gate.detach().clone().requires_grad_(True)
    s_req = sinks.detach().clone().requires_grad_(True)

    reset_backward_runtime()
    out = hy41_swa_512_attention(
        q_req, k_req, v_req, s_req, cu_seqlens_q=cu, cu_seqlens_k=cu, gate=g_req
    )
    # Verify key 0 of sample 0 receives ZERO gradient if only queries >= 512 carry upstream grad!
    d_out_evict = torch.zeros_like(out)
    d_out_evict[512:520].normal_(0.0, 2.0)
    (out * d_out_evict).sum().backward()
    assert torch.equal(k_req.grad[0], torch.zeros_like(k_req.grad[0]))
    assert torch.equal(v_req.grad[0], torch.zeros_like(v_req.grad[0]))
    assert float(k_req.grad[1:520].abs().max().item()) > 0.0
    # Sample 1 must also receive strictly zero gradient when only sample 0 carries upstream grad!
    assert torch.equal(q_req.grad[520:], torch.zeros_like(q_req.grad[520:]))
    assert torch.equal(k_req.grad[520:], torch.zeros_like(k_req.grad[520:]))
    assert torch.equal(v_req.grad[520:], torch.zeros_like(v_req.grad[520:]))

    events = snapshot_backward_runtime()
    kid = events["hy41_swa_512_mla"]["kernel_id"]
    assert SWA_BWD_DQ_KERNEL_ID in kid
    assert SWA_BWD_DKV_KERNEL_ID in kid
    assert SWA_BWD_DSINK_KERNEL_ID in kid
    assert events["hy41_swa_gate_mul"]["kernel_id"] == SWA_GATE_BWD_KERNEL_ID

    # Full dense gradient comparison vs FP64 golden on [515, 513] packed with 8H (fast FP64).
    cu_s = [0, 515, 1028]
    tot_s = cu_s[-1]
    qs = torch.randn(tot_s, 8, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    ks = torch.randn(tot_s, 8, HY41_SWA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    vs = torch.randn(tot_s, 8, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    gs = torch.randn(tot_s, 8, HY41_SWA_V_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    ss = torch.linspace(0.5, 2.0, 8, device="cuda", dtype=torch.float32)
    dy = torch.randn_like(vs) * 10.0

    q1, k1, v1, g1, s1 = [t.detach().clone().requires_grad_(True) for t in (qs, ks, vs, gs, ss)]
    o1 = hy41_swa_512_attention(q1, k1, v1, s1, cu_seqlens_q=cu_s, cu_seqlens_k=cu_s, gate=g1)
    (o1 * dy).sum().backward()

    q2, k2, v2, g2, s2 = [t.detach().double().requires_grad_(True) for t in (qs, ks, vs, gs, ss)]
    o2, _ = hy41_swa_512_attention_reference_fp64(
        q2, k2, v2, s2, cu_seqlens_q=cu_s, cu_seqlens_k=cu_s, gate=g2
    )
    (o2 * dy.double()).sum().backward()

    torch.testing.assert_close(o1.double(), o2, atol=2e-2, rtol=1e-2)
    for name, got, ref, lim in (
        ("dq", q1.grad.double(), q2.grad, (8e-2, 2e-2)),
        ("dk", k1.grad.double(), k2.grad, (8e-2, 2e-2)),
        ("dv", v1.grad.double(), v2.grad, (8e-2, 2e-2)),
        ("dgate", g1.grad.double(), g2.grad, (8e-2, 2e-2)),
        ("dsink", s1.grad.double(), s2.grad, (6e-1, 2e-2)),
    ):
        rms = float(ref.pow(2).mean().sqrt().item())
        min_rms = max(0.25, 2.0 * lim[0])
        assert rms >= min_rms, f"{name} RMS too small vs tolerance: {rms:.4f} < {min_rms:.4f}"
        torch.testing.assert_close(got, ref, atol=lim[0], rtol=lim[1])
        for bad in (torch.zeros_like(got), -got):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(bad, ref, atol=lim[0], rtol=lim[1])


def test_hy41_swa_sigmoid_gate_int64_index_contract_cpu():
    """Always-run static guard that both sigmoid-gate kernels widen program_id to int64."""
    import inspect

    from rl_engine.backends.shared.triton.hy41_flash import swa_mla as swa_backend

    src = inspect.getsource(swa_backend)
    assert src.count("offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)") == 2


@_requires_cuda_triton()
def test_hy41_swa_sigmoid_gate_int64_offset_beyond_int32_max():
    """Verify SWA sigmoid gate fwd/bwd beyond 2^31 elements (skipped on <24 GiB free VRAM)."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 24 * 1024**3:
        pytest.skip("requires >= 24 GiB free VRAM for >2^31-element regression test")
    from rl_engine.backends.shared.triton.hy41_flash.swa_mla import (
        swa_sigmoid_gate_backward_triton,
        swa_sigmoid_gate_forward_triton,
    )

    n_big = (1 << 31) + 4096
    xb = torch.full((n_big,), 1.5, device="cuda", dtype=torch.bfloat16)
    gb = torch.zeros((n_big,), device="cuda", dtype=torch.bfloat16)
    ob = swa_sigmoid_gate_forward_triton(xb, gb)
    assert float(ob[0].item()) == 0.75 and float(ob[1 << 31].item()) == 0.75
    assert float(ob[-1].item()) == 0.75
    dx_b, _ = swa_sigmoid_gate_backward_triton(xb, gb, ob, need_x=True, need_g=False)
    assert float(dx_b[-1].item()) == 0.375
    del xb, gb, ob, dx_b
    torch.cuda.empty_cache()


@_requires_cuda_triton()
def test_hy41_swa_512_lse_nondiff_empty_telemetry_and_grid_y_guard():
    """Verify non-differentiable LSE, empty-batch backward telemetry, and h_size > 65535 guard."""
    from rl_engine.backends.shared.triton.hy41_flash.swa_mla import (
        swa_packed_backward_triton,
        swa_packed_forward_triton,
    )

    q_e = torch.empty((0, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_e = torch.empty((0, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_e = torch.empty((0, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g_e = torch.empty((0, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s_e = torch.zeros((8,), device="cuda", dtype=torch.float32, requires_grad=True)
    reset_backward_runtime()
    out_e, lse_e = hy41_swa_512_attention(q_e, k_e, v_e, s_e, gate=g_e, return_lse=True)
    assert not lse_e.requires_grad
    out_e.sum().backward()
    assert snapshot_backward_runtime() == {}

    # Non-empty forward also marks lse non-differentiable.
    q_ne = torch.randn((4, 8, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_ne = torch.randn_like(q_ne, requires_grad=True)
    v_ne = torch.randn_like(q_ne, requires_grad=True)
    _, lse_ne = hy41_swa_512_attention(q_ne, k_ne, v_ne, s_e, return_lse=True)
    assert not lse_ne.requires_grad

    # Host gridDim.y guard (h_size > 65535) fails closed before kernel launch.
    h_ov = 65536
    q_ov = torch.empty((0, h_ov, 64), device="cuda", dtype=torch.bfloat16)
    s_ov = torch.zeros((h_ov,), device="cuda", dtype=torch.float32)
    lse_ov = torch.empty((0, h_ov), device="cuda", dtype=torch.float32)
    empty_i32 = torch.empty((0,), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="gridDim.y"):
        swa_packed_forward_triton(
            q_ov,
            q_ov,
            q_ov,
            s_ov,
            q_seq_ids=empty_i32,
            q_logical_pos=empty_i32,
            k_seq_starts=empty_i32,
            k_seq_lens=empty_i32,
            scale=0.125,
        )
    with pytest.raises(ValueError, match="gridDim.y"):
        swa_packed_backward_triton(
            q_ov,
            q_ov,
            q_ov,
            s_ov,
            q_ov,
            lse_ov,
            q_ov,
            q_seq_ids=empty_i32,
            q_logical_pos=empty_i32,
            k_seq_ids=empty_i32,
            k_logical_pos=empty_i32,
            q_seq_starts=empty_i32,
            q_seq_lens=empty_i32,
            q_seq_offsets=empty_i32,
            k_seq_starts=empty_i32,
            k_seq_lens=empty_i32,
            scale=0.125,
        )


@_requires_cuda_triton()
def test_hy41_swa_kv_cache_validation_and_atomic_multiseq_preflight():
    """Verify packed K/V length checks, strict sinks/gate/dtype checks, and atomic ring updates."""
    q = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(5, 8, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    sinks = torch.zeros(8, device="cuda", dtype=torch.float32)

    # Packed k/v token length mismatch fails closed.
    with pytest.raises(ValueError, match="token lengths must match"):
        hy41_swa_512_attention(q, k, v, sinks)

    cache = Hy41SwaKvCache(
        num_seqs=2, num_heads=8, d_qk=64, d_v=64, window_size=4, capacity=6, device="cuda"
    )
    # Seed seq 0 & seq 1 with valid initial tokens.
    q_init = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    k_init = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    v_init = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    g_init = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    out_init = cache.append_and_attend(
        q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], gate=g_init
    )
    assert out_init.shape == (4, 8, 64) and cache.seq_lens == [2, 2]

    k_snap = cache.k_buf.clone()
    v_snap = cache.v_buf.clone()

    # Non-FP32 sinks rejected without mutating cache.
    with pytest.raises(TypeError, match="float32"):
        cache.append_and_attend(q_init, k_init, v_init, sinks.bfloat16(), cu_seqlens_q=[0, 2, 4])
    # Mismatched gate shape/dtype/device rejected without mutating cache.
    with pytest.raises(ValueError, match="gate shape"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], gate=g_init[:2]
        )
    with pytest.raises(TypeError, match="gate dtype"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], gate=g_init.float()
        )
    with pytest.raises(ValueError, match="gate must be on"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], gate=g_init.cpu()
        )
    # Wrong q/k/v dim or dtype rejected without mutating cache.
    with pytest.raises(ValueError, match="incompatible shapes"):
        cache.append_and_attend(
            torch.randn(4, 8, 32, device="cuda", dtype=torch.bfloat16),
            k_init,
            v_init,
            sinks,
            cu_seqlens_q=[0, 2, 4],
        )
    with pytest.raises(TypeError, match="cache dtype"):
        cache.append_and_attend(
            q_init.float(), k_init.float(), v_init.float(), sinks, cu_seqlens_q=[0, 2, 4]
        )
    # Multi-seq capacity overflow on seq 1 (seq 0 fits 2+1=3<=6, seq 1 needs 2+5=7>6) is atomic.
    q_ov = torch.randn(6, 8, 64, device="cuda", dtype=torch.bfloat16)
    k_ov = torch.randn(6, 8, 64, device="cuda", dtype=torch.bfloat16)
    v_ov = torch.randn(6, 8, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="exceeding ring capacity"):
        cache.append_and_attend(q_ov, k_ov, v_ov, sinks, cu_seqlens_q=[0, 1, 6])

    # Invalid scale (non-numeric, NaN, Inf, bool) MUST fail BEFORE mutating K/V or seq_lens!
    bad_scale: Any = "bad_scale"
    with pytest.raises(TypeError, match="real number"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], scale=bad_scale
        )
    with pytest.raises(ValueError, match="scale must be finite"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], scale=float("nan")
        )
    with pytest.raises(ValueError, match="scale must be finite"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], scale=float("inf")
        )
    bool_scale: Any = True
    with pytest.raises(TypeError, match="real number"):
        cache.append_and_attend(
            q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4], scale=bool_scale
        )

    # Unsupported non-power-of-two head dims on a mutated cache instance MUST fail before write!
    cache.d_qk = 48
    with pytest.raises(ValueError, match="power of two"):
        cache.append_and_attend(q_init, k_init, v_init, sinks, cu_seqlens_q=[0, 2, 4])
    cache.d_qk = 64

    # Inference-only contract: gradient-bearing inputs rejected under grad mode WITHOUT mutation!
    for grad_args in (
        (q_init.clone().requires_grad_(True), k_init, v_init, sinks, None),
        (q_init, k_init.clone().requires_grad_(True), v_init, sinks, None),
        (q_init, k_init, v_init.clone().requires_grad_(True), sinks, None),
        (q_init, k_init, v_init, sinks.clone().requires_grad_(True), None),
        (q_init, k_init, v_init, sinks, g_init.clone().requires_grad_(True)),
    ):
        with pytest.raises(ValueError, match="inference-only"):
            cache.append_and_attend(
                grad_args[0],
                grad_args[1],
                grad_args[2],
                grad_args[3],
                cu_seqlens_q=[0, 2, 4],
                gate=grad_args[4],
            )

    # Every rejected call must have left ring buffer and seq_lens byte-identical.
    assert cache.seq_lens == [2, 2]
    _assert_bytes(cache.k_buf, k_snap)
    _assert_bytes(cache.v_buf, v_snap)

    # Under torch.no_grad(), nn.Parameter-like requires_grad=True inputs run cleanly!
    with torch.no_grad():
        out_ng = cache.append_and_attend(
            q_init.clone().requires_grad_(True),
            k_init,
            v_init,
            sinks.clone().requires_grad_(True),
            cu_seqlens_q=[0, 2, 4],
        )
    assert out_ng.shape == (4, 8, 64) and not out_ng.requires_grad and cache.seq_lens == [4, 4]


@_requires_cuda_triton()
def test_hy41_swa_triton_launcher_and_multigpu_device_validation():
    """Verify exported Triton launchers & hy41_swa_512_attention validate device/shape/window."""
    from rl_engine.backends.shared.triton.hy41_flash.swa_mla import (
        swa_packed_backward_triton,
        swa_packed_forward_triton,
        swa_sigmoid_gate_backward_triton,
        swa_sigmoid_gate_forward_triton,
    )

    q_cpu = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    s_cpu = torch.zeros(8, dtype=torch.float32)
    i_cpu = torch.zeros(4, dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA"):
        swa_packed_forward_triton(
            q_cpu,
            q_cpu,
            q_cpu,
            s_cpu,
            q_seq_ids=i_cpu,
            q_logical_pos=i_cpu,
            k_seq_starts=i_cpu[:1],
            k_seq_lens=i_cpu[:1],
            scale=0.125,
        )
    with pytest.raises(ValueError, match="CUDA"):
        swa_sigmoid_gate_forward_triton(q_cpu, q_cpu)

    q_gpu = q_cpu.cuda()
    s_gpu = s_cpu.cuda()
    i_gpu = i_cpu.cuda()
    with pytest.raises(ValueError, match="window_size"):
        swa_packed_forward_triton(
            q_gpu,
            q_gpu,
            q_gpu,
            s_gpu,
            q_seq_ids=i_gpu,
            q_logical_pos=i_gpu,
            k_seq_starts=i_gpu[:1],
            k_seq_lens=i_gpu[:1],
            scale=0.125,
            window_size=0,
        )
    with pytest.raises(ValueError, match="ring_capacity.*window_size"):
        swa_packed_forward_triton(
            q_gpu,
            q_gpu,
            q_gpu,
            s_gpu,
            q_seq_ids=i_gpu,
            q_logical_pos=i_gpu,
            k_seq_starts=i_gpu[:1],
            k_seq_lens=i_gpu[:1],
            scale=0.125,
            window_size=8,
            ring_capacity=4,
        )
    with pytest.raises(ValueError, match="cu_seqlens_q"):
        hy41_swa_512_attention_reference_fp64(
            q_cpu.double(),
            q_cpu.double(),
            q_cpu.double(),
            s_cpu.double(),
            cu_seqlens_q=[0, 2, 4],
            cu_seqlens_k=[0, 4],
        )
    with pytest.raises(ValueError, match="shapes must match"):
        swa_sigmoid_gate_forward_triton(q_gpu, q_gpu[:2])
    with pytest.raises(ValueError, match="shapes must match"):
        swa_sigmoid_gate_backward_triton(q_gpu, q_gpu, q_gpu[:2], need_x=True, need_g=True)
    with pytest.raises(ValueError, match="incompatible backward shapes"):
        swa_packed_backward_triton(
            q_gpu,
            q_gpu,
            q_gpu,
            s_gpu,
            q_gpu[:2],
            torch.zeros(4, 8, device="cuda"),
            q_gpu,
            q_seq_ids=i_gpu,
            q_logical_pos=i_gpu,
            k_seq_ids=i_gpu,
            k_logical_pos=i_gpu,
            q_seq_starts=i_gpu[:1],
            q_seq_lens=i_gpu[:1],
            q_seq_offsets=i_gpu[:1],
            k_seq_starts=i_gpu[:1],
            k_seq_lens=i_gpu[:1],
            scale=0.125,
        )

    if torch.cuda.device_count() >= 2:
        k_dev1 = q_cpu.to("cuda:1")
        with pytest.raises(ValueError, match="same CUDA device"):
            hy41_swa_512_attention(q_gpu, k_dev1, q_gpu, s_gpu)
        with pytest.raises(ValueError, match="must be on"):
            swa_sigmoid_gate_forward_triton(q_gpu, k_dev1)
