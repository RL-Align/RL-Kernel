# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 varlen sink attention (RFC #1114 row 13)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.magi2.varlen_sink_attention import (
    BACKEND_ID,
    CONTRACT,
    varlen_sink_attention,
    varlen_sink_attention_with_metadata,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.model_specific.magi2.varlen_sink_attention import (
    varlen_sink_attention_reference,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cu_seqlens(lengths: list[int], device: torch.device) -> torch.Tensor:
    out = [0]
    for length in lengths:
        out.append(out[-1] + length)
    return torch.tensor(out, device=device, dtype=torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _assert_bf16_grads_rms_normalized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    softcap: float,
    causal: bool,
) -> None:
    """Check each BF16 gradient with ``dy`` scaled so its FP32 oracle gradient has RMS ~= 1."""
    q_r0 = q.float().detach().requires_grad_(True)
    k_r0 = k.float().detach().requires_grad_(True)
    v_r0 = v.float().detach().requires_grad_(True)
    s_r0 = sink.float().detach().requires_grad_(True) if sink is not None else None
    out_r0, _ = varlen_sink_attention_reference(
        q_r0, k_r0, v_r0, cu_q, cu_k, sink=s_r0, softcap=softcap, causal=causal
    )
    out_r0.backward(grad_out.float())

    targets: list[tuple[str, torch.Tensor]] = [
        ("dq", q_r0.grad),
        ("dk", k_r0.grad),
        ("dv", v_r0.grad),
    ]
    if s_r0 is not None:
        targets.append(("dsink", s_r0.grad))

    for name, ref_base in targets:
        rms = _rms(ref_base)
        assert rms > 0.0, f"{name} reference gradient must be non-trivial"
        dy_scaled = (grad_out.float() / rms).to(q.dtype)

        q_c = q.detach().clone().requires_grad_(True)
        k_c = k.detach().clone().requires_grad_(True)
        v_c = v.detach().clone().requires_grad_(True)
        s_c = sink.detach().clone().requires_grad_(True) if sink is not None else None
        out_c, _ = varlen_sink_attention(
            q_c, k_c, v_c, cu_q, cu_k, sink=s_c, softcap=softcap, causal=causal
        )
        out_c.backward(dy_scaled)

        q_r = q.float().detach().requires_grad_(True)
        k_r = k.float().detach().requires_grad_(True)
        v_r = v.float().detach().requires_grad_(True)
        s_r = sink.float().detach().requires_grad_(True) if sink is not None else None
        out_r, _ = varlen_sink_attention_reference(
            q_r, k_r, v_r, cu_q, cu_k, sink=s_r, softcap=softcap, causal=causal
        )
        out_r.backward(dy_scaled.float())

        got_map = {
            "dq": q_c.grad,
            "dk": k_c.grad,
            "dv": v_c.grad,
            "dsink": s_c.grad if s_c is not None else None,
        }
        ref_map = {
            "dq": q_r.grad,
            "dk": k_r.grad,
            "dv": v_r.grad,
            "dsink": s_r.grad if s_r is not None else None,
        }
        got = got_map[name]
        ref = ref_map[name]
        assert got is not None and ref is not None
        if name == "dsink":
            assert got.dtype == torch.float32
        torch.testing.assert_close(got.float(), ref, atol=5e-2, rtol=2e-2)


def _make_inputs(
    q_lens: list[int],
    k_lens: list[int],
    *,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    dtype: torch.dtype,
    num_sinks: int | None = 1,
    seed: int = 17,
    device: torch.device | None = None,
):
    dev = torch.device("cuda") if device is None else device
    gen = torch.Generator(device=dev).manual_seed(seed)
    total_q = sum(q_lens)
    total_k = sum(k_lens)
    q = torch.randn((total_q, num_heads_q, head_dim), generator=gen, device=dev, dtype=dtype) * 0.5
    k = torch.randn((total_k, num_heads_kv, head_dim), generator=gen, device=dev, dtype=dtype) * 0.5
    v = torch.randn((total_k, num_heads_kv, head_dim), generator=gen, device=dev, dtype=dtype) * 0.5
    sink = (
        torch.randn((num_sinks, num_heads_q), generator=gen, device=dev, dtype=torch.float32) * 1.25
        if num_sinks is not None
        else None
    )
    cu_q = _cu_seqlens(q_lens, dev)
    cu_k = _cu_seqlens(k_lens, dev)
    grad_out = (
        torch.randn((total_q, num_heads_q, head_dim), generator=gen, device=dev, dtype=dtype) * 0.5
    )
    return q, k, v, sink, cu_q, cu_k, grad_out


@pytest.mark.parametrize(
    ("q_lens", "k_lens", "hq", "hkv", "dim", "num_sinks", "softcap", "causal"),
    [
        # MAGI-2 Preview native shape (24 heads, D=128, 1 sink, bidirectional, unequal segments).
        ([37, 129, 64, 15], [37, 129, 64, 15], 24, 24, 128, 1, 0.0, False),
        # GQA + multi-sink + softcap + non-square lengths.
        ([45, 96, 17], [73, 96, 33], 12, 4, 64, 2, 30.0, False),
        # Causal + sink.
        ([65, 31, 130], [65, 31, 130], 8, 4, 128, 1, 0.0, True),
        # No sink (sink=None).
        ([33, 64], [33, 64], 8, 8, 64, None, 0.0, False),
    ],
)
def test_bf16_forward_lse_and_backward_match_fp32_oracle(
    q_lens: list[int],
    k_lens: list[int],
    hq: int,
    hkv: int,
    dim: int,
    num_sinks: int | None,
    softcap: float,
    causal: bool,
) -> None:
    q, k, v, sink, cu_q, cu_k, grad_out = _make_inputs(
        q_lens,
        k_lens,
        num_heads_q=hq,
        num_heads_kv=hkv,
        head_dim=dim,
        dtype=torch.bfloat16,
        num_sinks=num_sinks,
        seed=42,
    )

    q_c = q.clone().requires_grad_(True)
    k_c = k.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    s_c = sink.clone().requires_grad_(True) if sink is not None else None

    reset_backward_runtime()
    res = varlen_sink_attention_with_metadata(
        q_c,
        k_c,
        v_c,
        cu_q,
        cu_k,
        sink=s_c,
        softcap=softcap,
        causal=causal,
    )
    assert res.contract == CONTRACT
    assert res.backend_id == BACKEND_ID
    assert res.out.dtype == torch.bfloat16
    assert res.lse.dtype == torch.float32
    assert res.lse.shape == (hq, sum(q_lens))
    res.out.backward(grad_out)

    snap = snapshot_backward_runtime()
    assert "varlen_sink_attention" in snap
    assert snap["varlen_sink_attention"]["family"] == "triton"

    q_r = q.float().detach().requires_grad_(True)
    k_r = k.float().detach().requires_grad_(True)
    v_r = v.float().detach().requires_grad_(True)
    s_r = sink.float().detach().requires_grad_(True) if sink is not None else None
    out_r, lse_r = varlen_sink_attention_reference(
        q_r,
        k_r,
        v_r,
        cu_q,
        cu_k,
        sink=s_r,
        softcap=softcap,
        causal=causal,
    )
    out_r.backward(grad_out.float())

    # WS1 attention BF16 tier (atol=5e-2, rtol=2e-2); LSE is FP32 (atol=1e-4, rtol=1e-4).
    torch.testing.assert_close(res.out.float(), out_r, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(res.lse, lse_r, atol=1e-4, rtol=1e-4)
    if s_c is not None and s_r is not None:
        assert s_c.grad.dtype == torch.float32
        assert torch.any(s_c.grad != 0.0), "sink gradient must be non-trivial"
    _assert_bf16_grads_rms_normalized(
        q, k, v, sink, cu_q, cu_k, grad_out, softcap=softcap, causal=causal
    )


def test_softcap_backward_exercises_tanh_derivative_near_cap() -> None:
    """Use small softcap and large scores so 1 - tanh^2(s/c) << 1 is strongly exercised."""
    q, k, v, sink, cu_q, cu_k, grad_out = _make_inputs(
        [33, 47],
        [33, 47],
        num_heads_q=8,
        num_heads_kv=4,
        head_dim=64,
        dtype=torch.float32,
        num_sinks=1,
        seed=314,
    )
    # Scale Q and K up so raw attention logits are O(3-6) against softcap=2.0 ->
    # tanh(s / 2.0) approaches +-1 and 1 - tanh^2(s / 2.0) is far below 1.
    q_big = q * 4.0
    k_big = k * 4.0
    softcap = 2.0

    # Verify the test actually saturates the softcap significantly.
    raw_scores = (
        torch.matmul(
            q_big[:33].permute(1, 0, 2), k_big[:33].repeat_interleave(2, dim=1).permute(1, 2, 0)
        )
        / 8.0
    )
    mean_sech2 = float((1.0 - torch.tanh(raw_scores / softcap).pow(2)).mean().item())
    assert (
        mean_sech2 < 0.75
    ), f"expected strong softcap saturation, got mean sech^2={mean_sech2:.3f}"

    # FP32 exact check.
    q_c = q_big.clone().requires_grad_(True)
    k_c = k_big.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    s_c = sink.clone().requires_grad_(True)
    out_c, lse_c = varlen_sink_attention(q_c, k_c, v_c, cu_q, cu_k, sink=s_c, softcap=softcap)
    out_c.backward(grad_out)

    q_r = q_big.clone().requires_grad_(True)
    k_r = k_big.clone().requires_grad_(True)
    v_r = v.clone().requires_grad_(True)
    s_r = sink.clone().requires_grad_(True)
    out_r, lse_r = varlen_sink_attention_reference(
        q_r, k_r, v_r, cu_q, cu_k, sink=s_r, softcap=softcap
    )
    out_r.backward(grad_out)

    torch.testing.assert_close(out_c, out_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lse_c, lse_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(q_c.grad, q_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k_c.grad, k_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_c.grad, v_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_c.grad, s_r.grad, atol=1e-4, rtol=1e-4)

    # BF16 RMS-normalized gradient check with the same saturated softcap.
    _assert_bf16_grads_rms_normalized(
        q_big.to(torch.bfloat16),
        k_big.to(torch.bfloat16),
        v.to(torch.bfloat16),
        sink,
        cu_q,
        cu_k,
        grad_out.to(torch.bfloat16),
        softcap=softcap,
        causal=False,
    )


def test_fp32_exact_ieee_matches_fp32_oracle_tightly() -> None:
    q, k, v, sink, cu_q, cu_k, grad_out = _make_inputs(
        [29, 71, 16],
        [29, 71, 16],
        num_heads_q=8,
        num_heads_kv=4,
        head_dim=64,
        dtype=torch.float32,
        num_sinks=2,
        seed=99,
    )
    q_c = q.clone().requires_grad_(True)
    k_c = k.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    s_c = sink.clone().requires_grad_(True)

    out_c, lse_c = varlen_sink_attention(q_c, k_c, v_c, cu_q, cu_k, sink=s_c)
    out_c.backward(grad_out)

    q_r = q.clone().requires_grad_(True)
    k_r = k.clone().requires_grad_(True)
    v_r = v.clone().requires_grad_(True)
    s_r = sink.clone().requires_grad_(True)
    out_r, lse_r = varlen_sink_attention_reference(q_r, k_r, v_r, cu_q, cu_k, sink=s_r)
    out_r.backward(grad_out)

    # WS1 FP32 attention tier: atol=1e-4, rtol=1e-4.
    torch.testing.assert_close(out_c, out_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lse_c, lse_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(q_c.grad, q_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(k_c.grad, k_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_c.grad, v_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_c.grad, s_r.grad, atol=1e-4, rtol=1e-4)


def test_empty_segment_boundaries_and_asymmetric_zero_key_or_query() -> None:
    # Leading empty, interior empty, asymmetric empty-K (q=11, k=0),
    # asymmetric empty-Q (q=0, k=13), and trailing empty.
    q_lens = [0, 25, 0, 11, 0, 19, 0]
    k_lens = [0, 25, 0, 0, 13, 19, 0]
    q, k, v, sink, cu_q, cu_k, grad_out = _make_inputs(
        q_lens,
        k_lens,
        num_heads_q=8,
        num_heads_kv=8,
        head_dim=128,
        dtype=torch.bfloat16,
        num_sinks=1,
        seed=123,
    )
    q_c = q.clone().requires_grad_(True)
    k_c = k.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    s_c = sink.clone().requires_grad_(True)
    out_c, lse_c = varlen_sink_attention(q_c, k_c, v_c, cu_q, cu_k, sink=s_c)
    out_c.backward(grad_out)

    # Empty-K segment (q rows 25..36) must produce exact 0 output, sink LSE, and 0 dQ.
    assert torch.all(out_c[25:36] == 0)
    assert torch.all(q_c.grad[25:36] == 0)
    torch.testing.assert_close(
        lse_c[:, 25:36],
        sink.squeeze(0).unsqueeze(1).expand(8, 11),
        atol=1e-5,
        rtol=1e-5,
    )
    # Empty-Q segment (k rows 25..38) must receive exact 0 dK and dV.
    assert torch.all(k_c.grad[25:38] == 0)
    assert torch.all(v_c.grad[25:38] == 0)

    # Compare full packed tensors against FP32 oracle.
    q_r = q.float().detach().requires_grad_(True)
    k_r = k.float().detach().requires_grad_(True)
    v_r = v.float().detach().requires_grad_(True)
    s_r = sink.float().detach().requires_grad_(True)
    out_r, lse_r = varlen_sink_attention_reference(q_r, k_r, v_r, cu_q, cu_k, sink=s_r)
    out_r.backward(grad_out.float())
    torch.testing.assert_close(out_c.float(), out_r, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(lse_c, lse_r, atol=1e-4, rtol=1e-4)
    _assert_bf16_grads_rms_normalized(
        q, k, v, sink, cu_q, cu_k, grad_out, softcap=0.0, causal=False
    )

    # All-empty batch must work cleanly without error.
    dev = q.device
    empty_q = torch.empty((0, 8, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    empty_k = torch.empty((0, 8, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    empty_v = torch.empty((0, 8, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    empty_s = sink.clone().requires_grad_(True)
    empty_cu = _cu_seqlens([0, 0], dev)
    e_out, e_lse = varlen_sink_attention(
        empty_q, empty_k, empty_v, empty_cu, empty_cu, sink=empty_s
    )
    assert e_out.shape == (0, 8, 128)
    assert e_lse.shape == (8, 0)
    e_out.backward(torch.empty_like(e_out))
    assert torch.all(empty_s.grad == 0)


def test_bitwise_segment_isolation_reordering_and_repeatability() -> None:
    q_lens = [41, 83, 19]
    q, k, v, sink, cu_q, cu_k, grad_out = _make_inputs(
        q_lens,
        q_lens,
        num_heads_q=24,
        num_heads_kv=24,
        head_dim=128,
        dtype=torch.bfloat16,
        num_sinks=1,
        seed=7,
    )

    def _run(q_in, k_in, v_in, s_in, cq, ck, go):
        qt = q_in.detach().clone().requires_grad_(True)
        kt = k_in.detach().clone().requires_grad_(True)
        vt = v_in.detach().clone().requires_grad_(True)
        st = s_in.detach().clone().requires_grad_(True)
        o, lse = varlen_sink_attention(qt, kt, vt, cq, ck, sink=st)
        o.backward(go)
        return o, lse, qt.grad, kt.grad, vt.grad, st.grad

    o1, lse1, dq1, dk1, dv1, ds1 = _run(q, k, v, sink, cu_q, cu_k, grad_out)
    o2, lse2, dq2, dk2, dv2, ds2 = _run(q, k, v, sink, cu_q, cu_k, grad_out)
    for a, b in ((o1, o2), (lse1, lse2), (dq1, dq2), (dk1, dk2), (dv1, dv2), (ds1, ds2)):
        assert torch.equal(a, b), "repeated runs must be bitwise identical"

    # Run segment 1 (rows 41..124) completely standalone -> bitwise equal to packed slice.
    s1_start, s1_end = 41, 124
    cu_solo = _cu_seqlens([83], q.device)
    osolo, lsolo, dqsolo, dksolo, dvsolo, _ = _run(
        q[s1_start:s1_end],
        k[s1_start:s1_end],
        v[s1_start:s1_end],
        sink,
        cu_solo,
        cu_solo,
        grad_out[s1_start:s1_end],
    )
    assert torch.equal(osolo, o1[s1_start:s1_end])
    assert torch.equal(lsolo, lse1[:, s1_start:s1_end])
    assert torch.equal(dqsolo, dq1[s1_start:s1_end])
    assert torch.equal(dksolo, dk1[s1_start:s1_end])
    assert torch.equal(dvsolo, dv1[s1_start:s1_end])

    # Perturb segment 0 heavily (100x) and verify segment 1 & segment 2 are bitwise untouched.
    q_mut = q.clone()
    k_mut = k.clone()
    v_mut = v.clone()
    go_mut = grad_out.clone()
    q_mut[:41] *= 100.0
    k_mut[:41] *= -50.0
    v_mut[:41] += 25.0
    go_mut[:41] *= -10.0
    om, lsem, dqm, dkm, dvm, _ = _run(q_mut, k_mut, v_mut, sink, cu_q, cu_k, go_mut)
    assert torch.equal(om[41:], o1[41:])
    assert torch.equal(lsem[:, 41:], lse1[:, 41:])
    assert torch.equal(dqm[41:], dq1[41:])
    assert torch.equal(dkm[41:], dk1[41:])
    assert torch.equal(dvm[41:], dv1[41:])

    # Reverse segment order + insert empty segments -> every segment slice stays bitwise equal.
    slices = [(0, 41), (41, 124), (124, 143)]
    rev_q = torch.cat([q[a:b] for a, b in reversed(slices)], dim=0)
    rev_k = torch.cat([k[a:b] for a, b in reversed(slices)], dim=0)
    rev_v = torch.cat([v[a:b] for a, b in reversed(slices)], dim=0)
    rev_go = torch.cat([grad_out[a:b] for a, b in reversed(slices)], dim=0)
    cu_rev = _cu_seqlens([0, 19, 0, 83, 41, 0], q.device)
    orev, lserev, dqrev, dkrev, dvrev, _ = _run(rev_q, rev_k, rev_v, sink, cu_rev, cu_rev, rev_go)
    # Segment 1 now lives at rows 19..102 in rev.
    assert torch.equal(orev[19:102], o1[41:124])
    assert torch.equal(lserev[:, 19:102], lse1[:, 41:124])
    assert torch.equal(dqrev[19:102], dq1[41:124])
    assert torch.equal(dkrev[19:102], dk1[41:124])
    assert torch.equal(dvrev[19:102], dv1[41:124])


def test_input_validation_rejects_bad_cu_seqlens_and_sinks() -> None:
    q, k, v, sink, cu_q, cu_k, _ = _make_inputs(
        [16, 16],
        [16, 16],
        num_heads_q=8,
        num_heads_kv=8,
        head_dim=64,
        dtype=torch.bfloat16,
        num_sinks=1,
    )
    dev = q.device
    with pytest.raises(ValueError, match="non-decreasing"):
        varlen_sink_attention(
            q, k, v, torch.tensor([0, 20, 16], device=dev, dtype=torch.int32), cu_k, sink=sink
        )
    with pytest.raises(ValueError, match="start at 0"):
        varlen_sink_attention(
            q, k, v, torch.tensor([1, 16, 32], device=dev, dtype=torch.int32), cu_k, sink=sink
        )
    with pytest.raises(ValueError, match="does not match"):
        varlen_sink_attention(
            q, k, v, torch.tensor([0, 16, 30], device=dev, dtype=torch.int32), cu_k, sink=sink
        )
    with pytest.raises(ValueError, match="float32"):
        varlen_sink_attention(q, k, v, cu_q, cu_k, sink=sink.bfloat16())
    with pytest.raises(ValueError, match="softcap"):
        varlen_sink_attention(q, k, v, cu_q, cu_k, sink=sink, softcap=float("nan"))

    # Any softcap <= 0 (notably -1.0 from magi2_config.py) means "off" and matches softcap=0.0.
    for off_cap in (-1.0, -30.0):
        q0 = q.clone().requires_grad_(True)
        k0 = k.clone().requires_grad_(True)
        v0 = v.clone().requires_grad_(True)
        s0 = sink.clone().requires_grad_(True)
        o0, l0 = varlen_sink_attention(q0, k0, v0, cu_q, cu_k, sink=s0, softcap=0.0)
        dy = torch.ones_like(o0)
        o0.backward(dy)

        q1 = q.clone().requires_grad_(True)
        k1 = k.clone().requires_grad_(True)
        v1 = v.clone().requires_grad_(True)
        s1 = sink.clone().requires_grad_(True)
        o1, l1 = varlen_sink_attention(q1, k1, v1, cu_q, cu_k, sink=s1, softcap=off_cap)
        o1.backward(dy)

        assert torch.equal(o0, o1)
        assert torch.equal(l0, l1)
        assert torch.equal(q0.grad, q1.grad)
        assert torch.equal(k0.grad, k1.grad)
        assert torch.equal(v0.grad, v1.grad)
        assert torch.equal(s0.grad, s1.grad)
        o_ref0, l_ref0 = varlen_sink_attention_reference(
            q, k, v, cu_q, cu_k, sink=sink, softcap=0.0
        )
        o_ref1, l_ref1 = varlen_sink_attention_reference(
            q, k, v, cu_q, cu_k, sink=sink, softcap=off_cap
        )
        assert torch.equal(o_ref0, o_ref1)
        assert torch.equal(l_ref0, l_ref1)
