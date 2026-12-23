# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 21 (part 2): deterministic backward of the GDN token-serial recurrence.

16 q/k heads, 48 value heads, K = V = 128. Held to FP64 autograd within a declared bound, bitwise
reproducible run to run, bitwise independent of the checkpoint interval, and per-sequence gradients
(dq, dk, dv, dg, dbeta, dstate) bitwise invariant to packing, batch composition and slot. The state
rounding of a BF16 bank has the identity as its gradient. Lines starting with ``[`` are report-only
(run with ``-s``).
"""

import time

import pytest
import torch

from rl_engine.backends.cuda.linear_attn.backward import gdn_recurrence_backward_cuda
from rl_engine.backends.cuda.linear_attn.recurrence import gdn_recurrence_with_checkpoints_cuda
from rl_engine.backends.extension import _C, _EXT_AVAILABLE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
if not (_EXT_AVAILABLE and hasattr(_C, "gdn_recurrence_backward")):  # pragma: no cover
    pytestmark = pytest.mark.skip(reason="extension built without the recurrence backward kernel")

DEV = "cuda"
H, HV, K = 16, 48, 128
NAMES = ("dq", "dk", "dv", "dg", "dbeta", "dstate")


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _cu(*lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _rel(got, want):
    got, want = got.double().cpu(), want.double().cpu()
    return float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))


def _make(lengths, *, slots, bank=8, state_dtype=torch.float32, seed=0):
    g_ = torch.Generator().manual_seed(seed)
    t = sum(lengths)

    def unit(shape):
        x = torch.randn(*shape, generator=g_)
        return x / x.norm(dim=-1, keepdim=True)

    q = unit((t, H, K)) * K**-0.5
    k = unit((t, H, K))
    v = torch.randn(t, HV, K, generator=g_)
    g = -torch.rand(t, HV, generator=g_) * 0.3
    beta = torch.rand(t, HV, generator=g_)
    state = (torch.randn(bank, HV, K, K, generator=g_) * 0.2).to(state_dtype)
    dout = torch.randn(t, HV, K, generator=g_)
    dnew = torch.randn(bank, HV, K, K, generator=g_) * 0.1
    to = lambda x: x.to(DEV)  # noqa: E731
    return (
        *map(to, (q, k, v, g, beta, state)),
        _cu(*lengths),
        to(torch.tensor(slots)),
        to(dout),
        to(dnew),
    )


def _grads(args, interval):
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    out, new_state, ckpt = gdn_recurrence_with_checkpoints_cuda(
        q, k, v, g, beta, state, cu, slots, interval=interval, out_fp32=True
    )
    return gdn_recurrence_backward_cuda(
        q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew
    )


def _fp64(args):
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    leaves = [t.detach().double().requires_grad_(True) for t in (q, k, v, g, beta, state)]
    q6, k6, v6, g6, b6, s6 = leaves
    head_of = torch.arange(HV, device=q.device) // (HV // H)
    outs, new_state = [], s6.clone()
    bounds = cu.tolist()
    for n, slot in enumerate(slots.tolist()):
        S = s6[slot]
        for t in range(bounds[n], bounds[n + 1]):
            kt, qt = k6[t][head_of], q6[t][head_of]
            D = S * torch.exp(g6[t])[:, None, None]
            delta = (v6[t] - (D * kt[:, None, :]).sum(-1)) * b6[t][:, None]
            S = D + delta[..., None] * kt[:, None, :]
            outs.append((S * qt[:, None, :]).sum(-1))
        if bounds[n + 1] > bounds[n]:
            new_state = new_state.index_copy(0, torch.tensor([slot], device=q.device), S[None])
    out = torch.stack(outs)
    return torch.autograd.grad([out, new_state], leaves, [dout.double(), dnew.double()])


@pytest.mark.parametrize(("state_dtype", "bound"), [(torch.float32, 1e-4), (torch.bfloat16, 5e-2)])
def test_backward_matches_fp64_autograd(state_dtype, bound):
    args = _make([0, 1, 2, 17, 40], slots=[3, 0, 5, 1, 2], state_dtype=state_dtype)
    got = _grads(args, interval=16)
    want = _fp64(args)
    errs = {n: _rel(a.float(), b) for n, a, b in zip(NAMES, got, want, strict=True)}
    print(f"[rec-bwd-vs-fp64] {state_dtype} " + " ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    assert all(v < bound for v in errs.values()), errs


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_result_is_independent_of_the_checkpoint_interval_and_reproducible(state_dtype):
    args = _make([70, 33], slots=[4, 1], state_dtype=state_dtype)
    base = _grads(args, interval=16)
    for interval in (1, 3, 7, 33, 64, 128):
        other = _grads(args, interval=interval)
        for name, a, b in zip(NAMES, base, other, strict=True):
            assert _same(a, b), (interval, name)
    again = _grads(args, interval=16)
    assert all(_same(a, b) for a, b in zip(base, again, strict=True))


def test_per_sequence_gradients_are_invariant_to_batch_composition_packing_and_slot():
    lengths, slots = [40, 7, 53], [2, 5, 0]
    args = _make(lengths, slots=slots, state_dtype=torch.bfloat16)
    q, k, v, g, beta, state, cu, slot_t, dout, dnew = args
    full = _grads(args, interval=16)
    bounds = cu.tolist()
    for i, n in enumerate(lengths):
        lo, hi = bounds[i], bounds[i + 1]
        for slot in (slots[i], 6):
            st, dn = state.clone(), dnew.clone()
            st[slot], dn[slot] = state[slots[i]], dnew[slots[i]]
            sl = lambda x: x[lo:hi].contiguous()  # noqa: E731
            one = _grads(
                (
                    sl(q),
                    sl(k),
                    sl(v),
                    sl(g),
                    sl(beta),
                    st,
                    _cu(n),
                    torch.tensor([slot], device=DEV),
                    sl(dout),
                    dn,
                ),
                interval=16,
            )
            for j, name in enumerate(NAMES[:5]):
                assert _same(one[j], full[j][lo:hi]), (i, slot, name)
            assert _same(one[5][slot], full[5][slots[i]]), (i, slot, "dstate")
    for slot in (1, 3, 4, 6, 7):  # untouched slots pass the new-state gradient through
        assert _same(full[5][slot], dnew[slot].to(full[5].dtype))


def test_gradient_of_a_split_sequence_chains_to_the_unsplit_one():
    """The state gradient chains across calls: dstate of the second half is dnew of the first."""
    n, cut = 90, 37
    args = _make([n], slots=[2], state_dtype=torch.float32)
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    full = _grads(args, interval=16)
    sl = lambda x, a, b: x[a:b].contiguous()  # noqa: E731
    out1, mid, _ = gdn_recurrence_with_checkpoints_cuda(
        sl(q, 0, cut), sl(k, 0, cut), sl(v, 0, cut), sl(g, 0, cut), sl(beta, 0, cut), state,
        _cu(cut), slots, interval=16, out_fp32=True,
    )  # fmt: skip
    second = _grads(
        (sl(q, cut, n), sl(k, cut, n), sl(v, cut, n), sl(g, cut, n), sl(beta, cut, n), mid,
         _cu(n - cut), slots, sl(dout, cut, n), dnew), interval=16,
    )  # fmt: skip
    dmid = torch.zeros_like(dnew)
    dmid[2] = second[5][2]
    first = _grads(
        (sl(q, 0, cut), sl(k, 0, cut), sl(v, 0, cut), sl(g, 0, cut), sl(beta, 0, cut), state,
         _cu(cut), slots, sl(dout, 0, cut), dmid), interval=16,
    )  # fmt: skip
    for j, name in enumerate(NAMES[:5]):
        both = torch.cat([first[j], second[j]])
        assert _rel(both, full[j]) < 1e-4, name
    assert _rel(first[5][2], full[5][2]) < 1e-4


def test_l1_size_backward_runs_and_reports_time_and_memory():
    n = 8192
    args = _make([n], slots=[0], bank=1, state_dtype=torch.bfloat16)
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    _, _, ckpt = gdn_recurrence_with_checkpoints_cuda(
        q, k, v, g, beta, state, cu, slots, interval=16, out_fp32=True
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    grads = gdn_recurrence_backward_cuda(
        q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew
    )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    print(f"[rec-bwd-l1] {ms:.0f} ms for {n} tokens x 48 heads, extra memory {extra:.0f} MiB")
    assert all(torch.isfinite(x.float()).all() for x in grads)


def test_backward_fails_closed_on_checkpoints_of_another_call():
    args = _make([40, 7], slots=[1, 2], state_dtype=torch.bfloat16)
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    _, _, ckpt = gdn_recurrence_with_checkpoints_cuda(
        q, k, v, g, beta, state, cu, slots, interval=16
    )

    def backward(bad):
        return gdn_recurrence_backward_cuda(
            q, k, v, g, beta, state, cu, slots, bad, dout, dnew_state=dnew
        )

    for bad in (
        ckpt._replace(interval=8),  # needs more chunks than were saved
        ckpt._replace(states=ckpt.states[:, :-1].contiguous()),
        ckpt._replace(states=ckpt.states.float()),
        ckpt._replace(states=ckpt.states[:1].contiguous()),
        ckpt.states,  # a bare tensor carries no interval
    ):
        with pytest.raises(ValueError, match="ckpt"):
            backward(bad)
    # the binding checks the shape on its own
    with pytest.raises(RuntimeError, match="ckpt"):
        _C.gdn_recurrence_backward(
            q, k, v.float(), g, beta, dout.float(), ckpt.states, dnew,
            _cu(40, 7).to(DEV), slots, 8,
        )  # fmt: skip


def test_backward_rejects_host_tensors_and_zero_heads():
    q, k, v, g, beta, state, cu, slots, dout, dnew = _make([5, 3], slots=[1, 2])
    _, _, ckpt = gdn_recurrence_with_checkpoints_cuda(
        q, k, v, g, beta, state, cu, slots, interval=16
    )
    host = [t.cpu() for t in (q, k, v, g, beta, state, cu, slots)]
    with pytest.raises(ValueError, match="CUDA"):
        gdn_recurrence_backward_cuda(*host, ckpt, dout.cpu())
    with pytest.raises(RuntimeError, match="positive multiple"):
        _C.gdn_recurrence_backward(  # the binding divides by the head count
            q[:, :0].contiguous(), k[:, :0].contiguous(), v, g, beta, dout, ckpt.states, dnew,
            cu.to(DEV), slots, ckpt.interval,
        )  # fmt: skip
