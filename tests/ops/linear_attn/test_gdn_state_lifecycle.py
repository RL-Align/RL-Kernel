# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 23: GDN state lifecycle at Qwen3.8-27B size, CUDA and Triton operators.

Synthetic tensors with the model's GDN geometry (16 QK heads, 48 V heads, head dims 128 / 128,
conv width 4, 10240 conv channels). No checkpoint. The GDN layer core is the packed causal conv
(SiLU), the gates + Q/K L2 norm and the token-serial recurrence of rows 18-20; the backward is the
row 21 backward. Each test runs once per backend; the two backends are not compared bitwise.

State bytes after the prompt are the same whether the prompt was prefilled in one pass or fed
incrementally, at every boundary tested; injecting the rollout state at the prompt boundary into a
training pass reproduces the response outputs and gradients of the full pass bitwise; a reused
slot, padding (empty sequences), unused slots and a reset bank behave as the contract says; a state
built with old weights is detectably different. These are operator-isolation tests: the full-model
run does not inject rollout state. Lines starting with ``[`` are report-only (run with ``-s``).
"""

from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
H, HV, KD, VD = 16, 48, 128, 128
WIDTH = 2 * H * KD + HV * VD  # 10240 conv channels
CONV_W = 4
PROMPT = 1024
INTERVAL = 16  # divides PROMPT, so full and replayed passes share their chunk boundaries


def _backends():
    found = {}
    if _EXT_AVAILABLE and hasattr(_C, "gdn_recurrence_backward"):
        from rl_engine.backends.cuda.linear_attn import backward as bw
        from rl_engine.backends.cuda.linear_attn.causal_conv1d import causal_conv1d_packed_cuda
        from rl_engine.backends.cuda.linear_attn.gates_l2norm import gdn_gates_l2norm_cuda
        from rl_engine.backends.cuda.linear_attn.recurrence import (
            gdn_recurrence_with_checkpoints_cuda,
        )

        found["cuda"] = SimpleNamespace(
            conv=causal_conv1d_packed_cuda,
            gates=gdn_gates_l2norm_cuda,
            rec=gdn_recurrence_with_checkpoints_cuda,
            conv_bwd=bw.gdn_conv_backward_cuda,
            gates_bwd=bw.gdn_gates_l2norm_backward_cuda,
            rec_bwd=bw.gdn_recurrence_backward_cuda,
        )
    try:
        from rl_engine.backends.shared.triton.linear_attn import backward as tb
        from rl_engine.backends.shared.triton.linear_attn.causal_conv1d import (
            causal_conv1d_packed_triton,
        )
        from rl_engine.backends.shared.triton.linear_attn.gates_l2norm import (
            gdn_gates_l2norm_triton,
        )
        from rl_engine.backends.shared.triton.linear_attn.recurrence import (
            gdn_recurrence_with_checkpoints_triton,
        )

        found["triton"] = SimpleNamespace(
            conv=causal_conv1d_packed_triton,
            gates=gdn_gates_l2norm_triton,
            rec=gdn_recurrence_with_checkpoints_triton,
            conv_bwd=tb.gdn_conv_backward_triton,
            gates_bwd=tb.gdn_gates_l2norm_backward_triton,
            rec_bwd=tb.gdn_recurrence_backward_triton,
        )
    except ImportError:  # pragma: no cover - Triton is optional
        pass
    return found


BACKENDS = _backends()
if not BACKENDS:  # pragma: no cover
    pytestmark = pytest.mark.skip(reason="no GDN operator backend is available")


@pytest.fixture(params=sorted(BACKENDS))
def ops(request):
    return BACKENDS[request.param]


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _layer_inputs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, WIDTH, generator=g).bfloat16()
    w = (torch.randn(WIDTH, CONV_W, generator=g) * 0.5).bfloat16()
    a = torch.randn(n, HV, generator=g).bfloat16()
    b = torch.randn(n, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(HV, generator=g)
    return [t.to(DEV) for t in (x, w, a, b, A_log, dt_bias)]


def _banks(blocks=4, zero=True, seed=3):
    g = torch.Generator().manual_seed(seed)
    conv = torch.randn(blocks, WIDTH, CONV_W - 1, generator=g).bfloat16()
    ssm = torch.randn(blocks, HV, VD, KD, generator=g) * 0.1
    if zero:
        conv, ssm = conv * 0, ssm * 0
    return conv.to(DEV), ssm.to(DEV)


def _cu(*bounds):
    return torch.tensor(bounds, dtype=torch.int32)


def _forward(ops, inp, conv_bank, ssm_bank, slots, cu, lo, hi, *, keep=False):
    """Conv with SiLU, gates + L2 norm, then the recurrence: the GDN layer core."""
    x, w, a, b, A_log, dt_bias = inp
    slots = torch.tensor(slots, dtype=torch.int64, device=DEV)
    y, conv_bank = ops.conv(x[lo:hi], w, conv_bank, cu, slots, activation="silu")
    q, k, g, beta = ops.gates(
        y, a[lo:hi], b[lo:hi], A_log, dt_bias, num_k_heads=H, head_dim=KD, scale=KD**-0.5
    )
    v = y[:, 2 * H * KD :].reshape(-1, HV, VD).contiguous()
    out, ssm_bank, ckpt = ops.rec(
        q, k, v, g, beta, ssm_bank, cu, slots, interval=INTERVAL, out_fp32=True
    )
    if keep:
        return out, conv_bank, ssm_bank, (y, q, k, v, g, beta, ckpt, slots)
    return out, conv_bank, ssm_bank


def _core(ops, inp, conv_bank, ssm_bank, slot, lo, hi):
    return _forward(ops, inp, conv_bank, ssm_bank, [slot], _cu(0, hi - lo), lo, hi)


def test_state_bytes_at_every_boundary_equal_prefill_and_incremental_paths(ops):
    n = PROMPT + 76
    inp = _layer_inputs(n)
    conv0, ssm0 = _banks()
    # Rollout path: prompt prefill, then one decode token at a time.
    out_p, conv, ssm = _core(ops, inp, conv0, ssm0, 2, 0, PROMPT)
    rollout = {PROMPT: (conv.clone(), ssm.clone())}
    outs = [out_p]
    for t in range(PROMPT, n):
        o, conv, ssm = _core(ops, inp, conv, ssm, 2, t, t + 1)
        outs.append(o)
        rollout[t + 1] = (conv.clone(), ssm.clone())
    rollout_out = torch.cat(outs)
    # Trainer path: rebuild the state from token ids in one pass over each prefix.
    for boundary in (PROMPT, PROMPT + 1, PROMPT + 2, PROMPT + 17, PROMPT + 64, n):
        out_t, conv_t, ssm_t = _core(ops, inp, conv0, ssm0, 2, 0, boundary)
        assert _same(conv_t, rollout[boundary][0]), f"conv state at {boundary}"
        assert _same(ssm_t, rollout[boundary][1]), f"recurrent state at {boundary}"
        assert _same(out_t, rollout_out[:boundary]), f"outputs up to {boundary}"


def _response_pass(ops, inp, conv_bank, ssm_bank, lo, slot):
    """Forward and backward from token ``lo`` on, with a loss on the response outputs only."""
    x, w, a, b, A_log, dt_bias = inp
    n = x.shape[0]
    cu = _cu(0, n - lo)
    out, _, _, saved = _forward(ops, inp, conv_bank, ssm_bank, [slot], cu, lo, n, keep=True)
    y, q, k, v, g, beta, ckpt, slots = saved
    weight = torch.randn(n - PROMPT, HV, VD, generator=torch.Generator().manual_seed(8)).to(DEV)
    dout = torch.zeros_like(out)
    dout[PROMPT - lo :] = weight
    dq, dk, dv, dg, dbeta, _ = ops.rec_bwd(
        q, k, v, g, beta, ssm_bank, cu, slots, ckpt, dout, interval=INTERVAL
    )
    dqkv, da, db, _, _ = ops.gates_bwd(
        y, a[lo:], b[lo:], A_log, dt_bias, dq, dk, dg, dbeta,
        num_k_heads=H, head_dim=KD, scale=KD**-0.5,
    )  # fmt: skip
    dqkv[:, 2 * H * KD :] = dv.reshape(-1, HV * VD)
    dx, _, _, _ = ops.conv_bwd(x[lo:], w, conv_bank, cu, slots, dqkv, activation="silu")
    cut = PROMPT - lo
    return out[cut:], [dx[cut:], da[cut:], db[cut:], dv[cut:]]


def test_replaying_the_rollout_state_into_a_training_pass_reproduces_the_response(ops):
    n = PROMPT + 40
    inp = _layer_inputs(n)
    conv0, ssm0 = _banks()
    _, conv_p, ssm_p = _core(ops, inp, conv0, ssm0, 1, 0, PROMPT)  # rollout state at the boundary
    full_out, full_grads = _response_pass(ops, inp, conv0, ssm0, 0, 1)
    replay_out, replay_grads = _response_pass(ops, inp, conv_p, ssm_p, PROMPT, 1)
    assert _same(replay_out, full_out), "response outputs"
    for name, got, want in zip(("dx", "da", "db", "dv"), replay_grads, full_grads, strict=True):
        assert _same(got, want), name


def test_a_reused_slot_does_not_leak_the_previous_sequence(ops):
    inp_a, inp_b = _layer_inputs(90, seed=1), _layer_inputs(70, seed=2)
    conv0, ssm0 = _banks(blocks=5)
    _, conv, ssm = _core(ops, inp_a, conv0, ssm0, 3, 0, 90)  # sequence A leaves state in slot 3
    assert not torch.equal(conv[3], conv0[3]) and not torch.equal(ssm[3], ssm0[3])
    conv, ssm = conv.clone(), ssm.clone()
    conv[3], ssm[3] = 0, 0  # the slot is released and reset
    out_b, conv_b, ssm_b = _core(ops, inp_b, conv, ssm, 3, 0, 70)
    out_fresh, conv_f, ssm_f = _core(ops, inp_b, conv0, ssm0, 3, 0, 70)
    assert _same(out_b, out_fresh) and _same(conv_b[3], conv_f[3]) and _same(ssm_b[3], ssm_f[3])
    # Without the reset the old state is read, and the bits show it.
    stale_conv, stale_ssm = _core(ops, inp_a, conv0, ssm0, 3, 0, 90)[1:]
    out_stale, _, _ = _core(ops, inp_b, stale_conv, stale_ssm, 3, 0, 70)
    assert not _same(out_stale, out_fresh)


def test_padding_and_unused_slots_do_not_advance_state(ops):
    inp = _layer_inputs(60)
    conv0, ssm0 = _banks(blocks=6, zero=False)
    conv_in, ssm_in = conv0.clone(), ssm0.clone()
    # empty, real, empty, empty (padding rows)
    out, conv, ssm = _forward(ops, inp, conv0, ssm0, [4, 1, 5, 0], _cu(0, 0, 60, 60, 60), 0, 60)
    assert _same(conv0, conv_in) and _same(ssm0, ssm_in), "input banks are not modified"
    for slot in (4, 5, 0, 2, 3):  # padded sequences and unused slots keep their bytes
        assert _same(conv[slot], conv0[slot]) and _same(ssm[slot], ssm0[slot]), slot
    out_ref, conv_ref, ssm_ref = _core(ops, inp, conv0, ssm0, 1, 0, 60)  # the same, unpadded
    assert _same(out, out_ref) and _same(conv[1], conv_ref[1]) and _same(ssm[1], ssm_ref[1])


def test_state_after_a_weight_update_is_stale_until_the_bank_is_reset(ops):
    inp = _layer_inputs(80)
    updated = list(inp)
    updated[4] = inp[4] + 0.05  # A_log after an update
    updated[1] = (inp[1].float() * 1.01).bfloat16()  # conv weight after an update
    conv0, ssm0 = _banks()
    _, conv_old, ssm_old = _core(ops, inp, conv0, ssm0, 2, 0, 80)  # state built with old weights
    out_fresh, _, _ = _core(ops, updated, conv0, ssm0, 2, 0, 80)
    out_reset, _, _ = _core(ops, updated, conv0 * 0, ssm0 * 0, 2, 0, 80)
    out_stale, _, _ = _core(ops, updated, conv_old, ssm_old, 2, 0, 80)
    assert _same(out_reset, out_fresh), "a reset bank is a fresh bank"
    assert not _same(out_stale, out_fresh), "stale state must be detectable"
