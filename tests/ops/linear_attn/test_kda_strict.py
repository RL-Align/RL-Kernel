# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GPU acceptance for the strict KDA recurrence (RFC #924 items 11, 12, 13).

Every bitwise claim is checked with ``torch.equal``; numerical accuracy is
scored against the FP64 reference. Both implementations (``cuda`` and
``triton``) are covered; each is a separate numeric profile.
"""

import pytest
import torch

from rl_engine.contracts.operators.kda import KDAContract
from rl_engine.reference.linear_attn.kda import kda_sequence_reference

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available() or torch.version.hip is not None:
    pytest.skip("strict KDA kernels need a CUDA device", allow_module_level=True)

from rl_engine.ops.linear_attn.kda import kda_decode_, kda_recurrent  # noqa: E402

IMPLS = ["cuda", "triton"]
DEV = "cuda"


def _contract(gate="lower_bound_sigmoid", H=2, HV=4, K=128, V=128):
    lb = -5.0 if gate == "lower_bound_sigmoid" else None
    return KDAContract(num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
                       gate_mode=gate, lower_bound=lb)  # fmt: skip


def _inputs(contract, lengths, dtype=torch.bfloat16, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(lengths)
    H, HV, K, V = contract.num_heads, contract.num_v_heads, contract.head_k_dim, contract.head_v_dim

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=DEV) * scale).to(dtype)

    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64)
    return dict(
        q=rnd(T, H, K),
        k=rnd(T, H, K),
        v=rnd(T, HV, V),
        g=rnd(T, HV, K, scale=2.0),
        beta=rnd(T, HV),
        A_log=torch.randn(HV, generator=gen, device=DEV) * 0.5,
        dt_bias=torch.randn(HV * K, generator=gen, device=DEV) * 0.5,
        cu_seqlens=cu,
    )


def _slice_tokens(x, sl, length):
    out = {k: (v[sl] if k in ("q", "k", "v", "g", "beta") else v) for k, v in x.items()}
    out["cu_seqlens"] = torch.tensor([0, length], dtype=torch.int64)
    return out


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


# --------------------------------------------------------------------------- forward


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("gate", ["lower_bound_sigmoid", "softplus"])
@pytest.mark.parametrize("geom", [(2, 4, 128, 128), (1, 2, 64, 64), (2, 2, 128, 64)])
def test_forward_matches_fp64_reference(impl, gate, geom):
    contract = _contract(gate, *geom)
    x = _inputs(contract, [37, 0, 130, 1], dtype=torch.float32)
    h0 = torch.randn(4, geom[1], geom[3], geom[2], device=DEV) * 0.1
    o, ht = kda_recurrent(**x, contract=contract, impl=impl, initial_state=h0,
                          output_final_state=True)  # fmt: skip
    ref_o, ref_ht = kda_sequence_reference(**x, contract=contract, initial_state=h0)
    assert _rel(o, ref_o) < 2e-6
    assert _rel(ht, ref_ht) < 2e-6
    # The empty sequence returns its initial state untouched.
    assert torch.equal(ht[1], h0[1])


@pytest.mark.parametrize("impl", IMPLS)
def test_bf16_forward_accuracy_and_dtype(impl):
    contract = _contract()
    x = _inputs(contract, [200, 57])
    o = kda_recurrent(**x, contract=contract, impl=impl)
    assert o.dtype == torch.bfloat16
    o32 = kda_recurrent(**x, contract=contract, impl=impl, out_dtype=torch.float32)
    ref, _ = kda_sequence_reference(**x, contract=contract)
    assert torch.equal(o, o32.to(torch.bfloat16))
    assert _rel(o32, ref) < 2e-6


@pytest.mark.parametrize("impl", IMPLS)
def test_matches_fla_fused_recurrent_provider(impl):
    """Same semantics as the rollout provider (fla ``fused_recurrent_kda``)."""
    fla = pytest.importorskip("fla.ops.kda")
    contract = _contract(H=4, HV=4)
    x = _inputs(contract, [96, 33], dtype=torch.float32)
    o = kda_recurrent(**x, contract=contract, impl=impl)
    cu = x["cu_seqlens"].to(DEV)
    ref, _ = fla.fused_recurrent_kda(
        q=x["q"][None], k=x["k"][None], v=x["v"][None], g=x["g"][None], beta=x["beta"][None],
        A_log=x["A_log"], dt_bias=x["dt_bias"], cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, lower_bound=-5.0,
        state_v_first=True, inplace_final_state=False,
    )  # fmt: skip
    assert _rel(o, ref[0].float()) < 1e-5


# --------------------------------------------------------------------------- parity (item 12)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_prefill_equals_token_by_token_decode(impl, dtype):
    contract = _contract()
    T = 150
    x = _inputs(contract, [T], dtype=dtype)
    o_pre, ht = kda_recurrent(**x, contract=contract, impl=impl, output_final_state=True)
    pool = torch.full((3, 4, 128, 128), float("nan"), device=DEV)
    pool[2].zero_()
    idx = torch.tensor([2], dtype=torch.int64, device=DEV)
    outs = []
    for t in range(T):
        step = {k: (v[t : t + 1] if k in ("q", "k", "v", "g", "beta") else v) for k, v in x.items()}
        step.pop("cu_seqlens")
        outs.append(kda_decode_(**step, state_pool=pool, state_indices=idx, contract=contract,
                                impl=impl))  # fmt: skip
    assert torch.equal(torch.cat(outs), o_pre)
    assert torch.equal(pool[2], ht[0])
    assert torch.isnan(pool[0]).all() and torch.isnan(pool[1]).all()


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("splits", [[1, 63, 64, 22], [7, 7, 7, 129], [150]])
def test_chunked_prefill_continuation_is_bitwise(impl, splits):
    contract = _contract()
    T = sum(splits)
    x = _inputs(contract, [T], seed=3)
    o_ref, ht_ref = kda_recurrent(**x, contract=contract, impl=impl, output_final_state=True)
    state, start, outs = None, 0, []
    for n in splits:
        part = _slice_tokens(x, slice(start, start + n), n)
        o, state = kda_recurrent(**part, contract=contract, impl=impl, initial_state=state,
                                 output_final_state=True)  # fmt: skip
        outs.append(o)
        start += n
    assert torch.equal(torch.cat(outs), o_ref)
    assert torch.equal(state, ht_ref)


@pytest.mark.parametrize("impl", IMPLS)
def test_decode_with_multi_token_appends_and_mixed_batch(impl):
    """Rollout batch: sequences at different positions appending 1..n tokens."""
    contract = _contract()
    lengths = [40, 9, 77]
    x = _inputs(contract, lengths, seed=5)
    o_ref, ht_ref = kda_recurrent(**x, contract=contract, impl=impl, output_final_state=True)
    starts = x["cu_seqlens"].tolist()
    pool = torch.zeros(5, 4, 128, 128, device=DEV)
    slots = torch.tensor([4, 0, 2], dtype=torch.int64, device=DEV)
    pos = [0, 0, 0]
    out = torch.empty_like(o_ref)
    plan = [[5, 1, 30], [1, 8, 1], [34, 0, 46]]  # tokens appended per round
    for rnd in plan:
        rows, cu = [], [0]
        for n, take in enumerate(rnd):
            take = min(take, lengths[n] - pos[n])
            rows.append(torch.arange(starts[n] + pos[n], starts[n] + pos[n] + take))
            cu.append(cu[-1] + take)
        rows_t = torch.cat(rows).to(DEV)
        step = {k: (v[rows_t] if k in ("q", "k", "v", "g", "beta") else v) for k, v in x.items()}
        step.pop("cu_seqlens")
        o = kda_decode_(**step, state_pool=pool, state_indices=slots, contract=contract,
                        impl=impl, cu_seqlens=torch.tensor(cu))  # fmt: skip
        out[rows_t] = o
        for n, take in enumerate(rnd):
            pos[n] += min(take, lengths[n] - pos[n])
    assert pos == lengths
    assert torch.equal(out, o_ref)
    for n, slot in enumerate(slots.tolist()):
        assert torch.equal(pool[slot], ht_ref[n])


@pytest.mark.parametrize("impl", IMPLS)
def test_batch_invariance_neighbours_and_order(impl):
    contract = _contract()
    x = _inputs(contract, [300, 5, 128], seed=7)
    o_all = kda_recurrent(**x, contract=contract, impl=impl)
    cu = x["cu_seqlens"].tolist()
    for n in range(3):
        alone = _slice_tokens(x, slice(cu[n], cu[n + 1]), cu[n + 1] - cu[n])
        assert torch.equal(kda_recurrent(**alone, contract=contract, impl=impl),
                           o_all[cu[n] : cu[n + 1]])  # fmt: skip
    # Reversed packing order.
    perm = torch.cat(
        [torch.arange(cu[2], cu[3]), torch.arange(cu[1], cu[2]), torch.arange(0, cu[1])]
    )
    rev = {k: (v[perm.to(DEV)] if k in ("q", "k", "v", "g", "beta") else v) for k, v in x.items()}
    rev["cu_seqlens"] = torch.tensor([0, 128, 133, 433])
    o_rev = kda_recurrent(**rev, contract=contract, impl=impl)
    assert torch.equal(o_rev, o_all[perm.to(DEV)])


def test_strict_inputs_fail_closed():
    contract = _contract()
    x = _inputs(contract, [4])
    with pytest.raises(ValueError, match="impl must be one of"):
        kda_recurrent(**x, contract=contract, impl="fla_chunk")
    with pytest.raises(ValueError, match="FP32"):
        kda_recurrent(**x, contract=contract, initial_state=torch.zeros(1, 4, 128, 128,
                      dtype=torch.bfloat16, device=DEV))  # fmt: skip
    x64 = {k: (v.double() if k in ("q", "k", "v", "g", "beta") else v) for k, v in x.items()}
    with pytest.raises(ValueError, match="reference-only"):
        kda_recurrent(**x64, contract=contract)


# --------------------------------------------------------------------------- backward (item 13)


def _grads(impl, contract, x, h0=None, ckpt_interval=64, seed=11):
    leaves = {k: v.detach().clone().requires_grad_() for k, v in x.items() if k != "cu_seqlens"}
    h0l = None if h0 is None else h0.detach().clone().requires_grad_()
    o, ht = kda_recurrent(**leaves, cu_seqlens=x["cu_seqlens"], contract=contract, impl=impl,
                          initial_state=h0l, output_final_state=True,
                          ckpt_interval=ckpt_interval)  # fmt: skip
    gen = torch.Generator(device=DEV).manual_seed(seed)
    do = torch.randn(o.shape, generator=gen, device=DEV).to(o.dtype)
    dht = torch.randn(ht.shape, generator=gen, device=DEV) * 0.01
    torch.autograd.backward((o, ht), (do, dht))
    grads = {k: v.grad for k, v in leaves.items()}
    if h0l is not None:
        grads["h0"] = h0l.grad
    return grads, do, dht


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("gate", ["lower_bound_sigmoid", "softplus"])
def test_backward_matches_fp64_autograd(impl, gate):
    contract = _contract(gate, H=2, HV=4)
    x = _inputs(contract, [70, 0, 45], dtype=torch.float32, seed=2)
    h0 = torch.randn(3, 4, 128, 128, device=DEV) * 0.05
    grads, do, dht = _grads(impl, contract, x, h0=h0)
    ref_leaves = {
        k: v.detach().double().requires_grad_() for k, v in x.items() if k != "cu_seqlens"
    }
    h0r = h0.double().requires_grad_()
    ref = _fp64_reference_grads(contract, ref_leaves, h0r, x["cu_seqlens"], do, dht)
    for name, value in grads.items():
        assert _rel(value, ref[name]) < 2e-5, name


def _fp64_reference_grads(contract, leaves, h0, cu, do, dht):
    """Autograd through a pure-FP64 transcription (the contract allows FP64 only here)."""
    from rl_engine.reference.linear_attn import kda as ref_mod

    HV = contract.num_v_heads
    q, k, v, g, beta = (leaves[n] for n in ("q", "k", "v", "g", "beta"))
    gk = ref_mod.kda_gate_reference(g, leaves["A_log"], leaves["dt_bias"], contract)
    b = torch.sigmoid(beta)
    qn = ref_mod.kda_l2norm_reference(q) * contract.resolved_scale
    kn = ref_mod.kda_l2norm_reference(k)
    head_of = torch.arange(HV, device=q.device) // contract.group
    qn, kn = qn[:, head_of], kn[:, head_of]
    bounds = cu.tolist()
    outs, finals = [], []
    for n in range(len(bounds) - 1):
        S = h0[n]
        for t in range(bounds[n], bounds[n + 1]):
            S = S * torch.exp(gk[t]).unsqueeze(1)
            u = (S * kn[t].unsqueeze(1)).sum(-1)
            w = b[t].unsqueeze(-1) * (v[t] - u)
            S = S + w.unsqueeze(-1) * kn[t].unsqueeze(1)
            outs.append((S * qn[t].unsqueeze(1)).sum(-1))
        finals.append(S)
    o = torch.stack(outs)
    ht = torch.stack(finals)
    torch.autograd.backward((o, ht), (do.double(), dht.double()))
    out = {name: leaves[name].grad for name in leaves}
    out["h0"] = h0.grad
    return out


@pytest.mark.parametrize("impl", IMPLS)
def test_backward_is_deterministic_and_checkpoint_invariant(impl):
    contract = _contract()
    x = _inputs(contract, [257, 64, 3], seed=4)
    base, _, _ = _grads(impl, contract, x, ckpt_interval=64)
    again, _, _ = _grads(impl, contract, x, ckpt_interval=64)
    for interval in (1, 16, 100):
        other, _, _ = _grads(impl, contract, x, ckpt_interval=interval)
        for name in base:
            assert torch.equal(base[name], other[name]), (interval, name)
    for name in base:
        assert torch.equal(base[name], again[name]), name


@pytest.mark.parametrize("impl", IMPLS)
def test_backward_per_token_grads_are_batch_invariant(impl):
    contract = _contract()
    x = _inputs(contract, [120, 33], seed=8)
    packed, do, _ = _grads(impl, contract, x)
    alone_x = _slice_tokens(x, slice(120, 153), 33)
    leaves = {
        k: v.detach().clone().requires_grad_() for k, v in alone_x.items() if k != "cu_seqlens"
    }
    o, ht = kda_recurrent(**leaves, cu_seqlens=alone_x["cu_seqlens"], contract=contract,
                          impl=impl, output_final_state=True)  # fmt: skip
    gen = torch.Generator(device=DEV).manual_seed(11)
    torch.randn(153, 4, 128, generator=gen, device=DEV)  # same stream as _grads
    dht = torch.randn(2, 4, 128, 128, generator=gen, device=DEV) * 0.01
    torch.autograd.backward((o, ht), (do[120:], dht[1:2]))
    for name in ("q", "k", "v", "g", "beta"):
        assert torch.equal(leaves[name].grad, packed[name][120:153]), name


@pytest.mark.parametrize("impl", IMPLS)
def test_large_sequence_head_grid(impl):
    contract = _contract(H=1, HV=4, K=64, V=64)
    x = _inputs(contract, [1] * 16384)
    for name in ("A_log", "dt_bias"):
        x[name] = torch.stack((x[name], torch.zeros_like(x[name])), dim=-1)[:, 0]
    o, ht = kda_recurrent(**x, contract=contract, impl=impl, output_final_state=True)
    tail = _slice_tokens(x, slice(-1, None), 1)
    ref, state = kda_sequence_reference(**tail, contract=contract)
    assert _rel(o[-1:], ref) < 0.01
    assert _rel(ht[-1:], state) < 2e-6


@pytest.mark.parametrize("bad", ["h0", "ht", "g", "beta"])
def test_native_forward_rejects_incomplete_buffers(bad):
    from rl_engine.backends.cuda.linear_attn.kda import backend

    x = _inputs(_contract(), [2])
    if bad in ("g", "beta"):
        x[bad] = x[bad][:1]
    state = torch.zeros(1, 4, 128, 128, device=DEV)
    with pytest.raises(RuntimeError, match="paired|must be"):
        backend().kda_recurrent_fwd(
            x["q"], x["k"], x["v"], x["g"], x["beta"], x["A_log"], x["dt_bias"],
            x["cu_seqlens"].to(DEV, torch.int32), torch.empty_like(x["v"]),
            state if bad == "h0" else None, None, state if bad == "ht" else None, None,
            None, None, 0, -5.0, 1.0, 1e-6, True, 16,
        )


@pytest.mark.parametrize("bad", ["dv", "dh0", "dht"])
def test_native_backward_rejects_short_gradients(bad):
    from rl_engine.backends.cuda.linear_attn.kda import backend

    x = _inputs(_contract(), [2])
    state = torch.zeros(1, 4, 128, 128, device=DEV)
    dv = torch.empty_like(x["v"], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="invalid dout or dv|invalid state gradient"):
        backend().kda_recurrent_bwd(
            x["q"], x["k"], x["v"], x["g"], x["beta"], x["A_log"], x["dt_bias"],
            x["cu_seqlens"].to(DEV, torch.int32), torch.zeros_like(x["v"]), state,
            torch.zeros(1, device=DEV, dtype=torch.int64), state[:0] if bad == "dht" else None,
            state, state, state, state, state, dv[:1] if bad == "dv" else dv,
            state[:0] if bad == "dh0" else None, 0, -5.0, 1.0, 1e-6, True, 16,
        )
