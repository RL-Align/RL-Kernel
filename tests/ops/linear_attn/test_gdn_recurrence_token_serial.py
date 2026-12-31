# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 20: FP32 token-serial Gated DeltaNet recurrence at Qwen3.8-27B size.

16 q/k heads, 48 value heads, K = V = 128, V-major state ``[slots, 48, 128, 128]`` in FP32 or BF16.
The CUDA kernel is held bitwise to an executable specification written here in plain PyTorch
(token-serial, explicit FP32 operations in the pinned order). Output and state are bitwise
invariant to chunk boundaries, to the prompt / response split, to batch composition, to packing
and to the state slot. The Triton port equals the specification bitwise when the decay is
exact (``g = 0``), tracks it within FP32 round-off drift otherwise, and is held to its own
invariances. Lines starting with ``[`` are report-only (run with ``-s``).
"""

import time

import pytest
import torch

from rl_engine.backends.cuda.linear_attn.recurrence import gdn_recurrence_cuda
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.linear_attn.recurrence import _TRITON_AVAILABLE as _HAS_TRITON
from rl_engine.backends.shared.triton.linear_attn.recurrence import gdn_recurrence_triton

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
H, HV, K = 16, 48, 128
FAMILIES = ("cuda", "triton")


def _family_skip(name):
    if name == "triton":
        return None if _HAS_TRITON else "Triton is unavailable"
    if not (_EXT_AVAILABLE and hasattr(_C, "gdn_recurrence_token_serial")):
        return "extension built without the recurrence kernel"
    return None


@pytest.fixture(params=FAMILIES)
def family(request):
    reason = _family_skip(request.param)
    if reason:
        pytest.skip(f"{request.param}: {reason}")
    return request.param


def _rec(family, *args, **kwargs):
    fn = gdn_recurrence_cuda if family == "cuda" else gdn_recurrence_triton
    return fn(*args, **kwargs)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _cu(*lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _make(
    lengths, *, slots=None, bank=8, v_dtype=torch.bfloat16, state_dtype=torch.float32, seed=0
):
    g_ = torch.Generator().manual_seed(seed)
    t = sum(lengths)

    def unit(shape):
        x = torch.randn(*shape, generator=g_)
        return x / x.norm(dim=-1, keepdim=True)

    q = unit((t, H, K)) * K**-0.5
    k = unit((t, H, K))
    v = torch.randn(t, HV, K, generator=g_).to(v_dtype)
    g = -torch.rand(t, HV, generator=g_) * 0.3
    beta = torch.rand(t, HV, generator=g_)
    state = (torch.randn(bank, HV, K, K, generator=g_) * 0.2).to(state_dtype)
    slot = torch.tensor(slots if slots is not None else list(range(len(lengths))))
    to = lambda x: x.to(DEV)  # noqa: E731
    return tuple(map(to, (q, k, v, g, beta, state))) + (_cu(*lengths), to(slot))


def _fold(prod):
    """Pinned reduction R over the last axis: lane-strided left fold, xor butterfly 16..1."""
    partial = prod[..., :32]
    for i in range(1, prod.shape[-1] // 32):
        partial = partial + prod[..., 32 * i : 32 * i + 32]
    lane = torch.arange(32, device=prod.device)
    for offset in (16, 8, 4, 2, 1):
        partial = partial + partial[..., lane ^ offset]
    return partial[..., 0]


def _spec(q, k, v, g, beta, state, cu, slots, out_fp32=False):
    out = torch.zeros(v.shape, dtype=torch.float32 if out_fp32 else v.dtype, device=v.device)
    new_state = state.clone()
    head_of = torch.arange(HV, device=v.device) // (HV // H)
    bounds = cu.tolist()
    for n, slot in enumerate(slots.tolist()):
        S = state[slot].float()
        for t in range(bounds[n], bounds[n + 1]):
            kt, qt = k[t][head_of], q[t][head_of]  # [HV, K]
            D = S * torch.exp(g[t])[:, None, None]
            dot = _fold(D * kt[:, None, :])
            delta = (v[t].float() - dot) * beta[t][:, None]
            U = D + delta[..., None] * kt[:, None, :]
            out[t] = _fold(U * qt[:, None, :]).to(out.dtype)
            S = U.to(state.dtype).float()
        if bounds[n + 1] > bounds[n]:
            new_state[slot] = S.to(state.dtype)
    return out, new_state


@pytest.mark.parametrize(
    ("state_dtype", "out_fp32"),
    [
        (torch.float32, True),
        (torch.float32, False),
        (torch.bfloat16, False),
        (torch.bfloat16, True),
    ],
)
def test_cuda_bits_equal_the_executable_spec(state_dtype, out_fp32):
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    lengths = [0, 1, 2, 5, 17, 40]
    args = _make(lengths, slots=[3, 0, 5, 7, 1, 2], state_dtype=state_dtype)
    out, new_state = gdn_recurrence_cuda(*args, out_fp32=out_fp32)
    want_out, want_state = _spec(*args, out_fp32=out_fp32)
    assert _same(out, want_out)
    assert _same(new_state, want_state)


def test_bf16_state_rounds_after_every_token():
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    args = _make([30], slots=[1], state_dtype=torch.bfloat16)
    _, new_state = gdn_recurrence_cuda(*args)
    fp32_args = (*args[:5], args[5].float(), *args[6:])
    _, fp32_state = gdn_recurrence_cuda(*fp32_args)
    assert new_state.dtype == torch.bfloat16
    assert not _same(new_state[1].float(), fp32_state[1])  # the per-token rounding is observable


def test_chunk_boundaries_and_prompt_response_split_do_not_change_bits(family):
    n = 150
    q, k, v, g, beta, state, _, _ = _make([n], slots=[2], state_dtype=torch.bfloat16)
    slot = torch.tensor([2], device=DEV)
    full, full_state = _rec(family, q, k, v, g, beta, state, _cu(n), slot)

    def run(cuts):
        s, outs, lo = state, [], 0
        for hi in [*cuts, n]:
            o, s = _rec(
                family, q[lo:hi].contiguous(), k[lo:hi].contiguous(), v[lo:hi].contiguous(),
                g[lo:hi].contiguous(), beta[lo:hi].contiguous(), s, _cu(hi - lo), slot,
            )  # fmt: skip
            outs.append(o)
            lo = hi
        return torch.cat(outs), s

    for cuts in ([1], [64], [149], [1, 2, 3], [100]):
        out, end = run(cuts)
        assert _same(out, full) and _same(end, full_state), cuts
    # prompt (100 tokens at once) then the response one token at a time
    out, end = run([100, *range(101, n)])
    assert _same(out, full) and _same(end, full_state)


def test_batch_composition_packing_and_slot_do_not_change_a_sequence(family):
    lengths = [40, 7, 90]
    args = _make(lengths, slots=[2, 5, 0])
    q, k, v, g, beta, state, cu, slots = args
    out, new_state = _rec(family, *args)
    bounds = cu.tolist()
    for i, n in enumerate(lengths):
        lo, hi = bounds[i], bounds[i + 1]
        for slot in (int(slots[i]), 6):
            st = state.clone()
            st[slot] = state[int(slots[i])]
            alone, end = _rec(
                family, q[lo:hi].contiguous(), k[lo:hi].contiguous(), v[lo:hi].contiguous(),
                g[lo:hi].contiguous(), beta[lo:hi].contiguous(), st, _cu(n),
                torch.tensor([slot], device=DEV),
            )  # fmt: skip
            assert _same(alone, out[lo:hi])
            assert _same(end[slot], new_state[int(slots[i])])
    order = [2, 0, 1]

    def cat(x):
        return torch.cat([x[bounds[i] : bounds[i + 1]] for i in order]).contiguous()

    out2, state2 = _rec(
        family, cat(q), cat(k), cat(v), cat(g), cat(beta), state, _cu(*[lengths[i] for i in order]),
        torch.tensor([int(slots[i]) for i in order], device=DEV),
    )  # fmt: skip
    assert _same(state2, new_state)
    pos = 0
    for i in order:
        assert _same(out2[pos : pos + lengths[i]], out[bounds[i] : bounds[i + 1]])
        pos += lengths[i]


def test_untouched_slots_and_empty_sequences_keep_their_bits(family):
    args = _make([0, 9], slots=[4, 1])
    _, new_state = _rec(family, *args)
    state = args[5]
    for slot in (0, 2, 3, 4, 5, 6, 7):
        assert _same(new_state[slot], state[slot])
    assert not _same(new_state[1], state[1])


def test_training_and_rollout_entries_give_equal_bits(family):
    args = _make([20, 33])
    with torch.no_grad():
        a = _rec(family, *args)
    with torch.enable_grad():
        b = _rec(family, *args)
    assert _same(a[0], b[0]) and _same(a[1], b[1])


@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_triton_bits_equal_the_executable_spec_for_an_exact_decay(state_dtype, dim):
    """``exp(0) = 1`` in every library, so only the declared arithmetic and order are left."""
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    g_ = torch.Generator().manual_seed(7)
    n, bank = 48, 2

    def rand(*shape):
        return torch.randn(*shape, generator=g_).to(DEV)

    q, k = rand(n, H, dim) * dim**-0.5, rand(n, H, dim) * dim**-0.5
    v, beta = rand(n, HV, dim).bfloat16(), torch.rand(n, HV, generator=g_).to(DEV)
    state = (rand(bank, HV, dim, dim) * 0.2).to(state_dtype)
    args = (q, k, v, torch.zeros_like(beta), beta, state, _cu(17, 31), torch.tensor([1, 0]).to(DEV))
    out, new_state = gdn_recurrence_triton(*args, out_fp32=True)
    want_out, want_state = _spec(*args, out_fp32=True)
    assert _same(out, want_out) and _same(new_state, want_state)
    if not _family_skip("cuda"):
        cuda_out, cuda_state = gdn_recurrence_cuda(*args, out_fp32=True)
        assert _same(out, cuda_out) and _same(new_state, cuda_state)


def test_triton_tracks_the_spec_and_reports_bit_equality():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    args = _make([60, 25], slots=[1, 4], state_dtype=torch.float32)
    out, state = gdn_recurrence_triton(*args, out_fp32=True)
    want_out, want_state = _spec(*args, out_fp32=True)
    err = (out - want_out).abs().max() / want_out.abs().max()
    serr = (state - want_state).abs().max() / want_state.abs().max()
    print(f"[recurrence-triton-vs-spec] out max_rel={err:.2e} state max_rel={serr:.2e}")
    assert err < 1e-4 and serr < 1e-4
    if not _family_skip("cuda"):
        cuda_out, _ = gdn_recurrence_cuda(*args, out_fp32=True)
        print(
            "[recurrence-triton-vs-cuda] "
            f"bits_equal={(_bits(out) == _bits(cuda_out)).float().mean():.5f}"
        )


def test_invalid_calls_are_rejected(family):
    q, k, v, g, beta, state, cu, slots = _make([4, 4], slots=[1, 2])
    with pytest.raises(ValueError):
        _rec(family, q, k, v, g, beta, state, cu, torch.tensor([1, 1], device=DEV))
    with pytest.raises(ValueError):
        _rec(family, q, k, v, g, beta, state, _cu(4, 3), slots)
    with pytest.raises(ValueError):
        _rec(family, q, k, v, g.bfloat16(), beta, state, cu, slots)
    with pytest.raises(ValueError):
        _rec(family, q, k, v, g, beta, state.half(), cu, slots)


def test_zero_heads_are_rejected_before_the_modulo(family):
    q, k, v, g, beta, state, cu, slots = _make([4], slots=[1])
    with pytest.raises(ValueError, match="positive"):
        _rec(family, q[:, :0], k[:, :0], v, g, beta, state, cu, slots)


def test_triton_rejects_a_head_dim_below_its_row_block():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    q, k, v, g, beta, state, cu, slots = _make([4], slots=[1])
    q8, k8, v8 = (t[..., :8].contiguous() for t in (q, k, v))
    with pytest.raises(ValueError, match="at least 16"):
        gdn_recurrence_triton(q8, k8, v8, g, beta, state[..., :8, :8].contiguous(), cu, slots)


def test_l1_size_runs_split_invariant_and_reports_time_and_memory(family):
    """8192 tokens (prompt 1024 + response 7168), one sequence, 48 value heads."""
    n = 8192
    q, k, v, g, beta, state, _, _ = _make([n], slots=[0], bank=1, state_dtype=torch.bfloat16)
    slot = torch.tensor([0], device=DEV)
    full, full_state = _rec(family, q, k, v, g, beta, state, _cu(n), slot)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    _rec(family, q, k, v, g, beta, state, _cu(n), slot)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    print(f"[recurrence-l1] {family} {ms:.1f} ms for {n} tokens, extra memory {extra:.1f} MiB")
    a, mid = _rec(
        family, q[:1024].contiguous(), k[:1024].contiguous(), v[:1024].contiguous(),
        g[:1024].contiguous(), beta[:1024].contiguous(), state, _cu(1024), slot,
    )  # fmt: skip
    b, end = _rec(
        family, q[1024:].contiguous(), k[1024:].contiguous(), v[1024:].contiguous(),
        g[1024:].contiguous(), beta[1024:].contiguous(), mid, _cu(n - 1024), slot,
    )  # fmt: skip
    assert _same(torch.cat([a, b]), full) and _same(end, full_state)


def test_host_inputs_and_zero_heads_are_rejected(family):
    q, k, v, g, beta, state, cu, slots = _make([3, 2])
    host = tuple(t.cpu() for t in (q, k, v, g, beta, state, cu, slots))
    with pytest.raises(ValueError, match="CUDA"):
        _rec(family, *host)
    if family == "cuda":  # the binding itself must not divide by a zero head count
        with pytest.raises(RuntimeError):
            _C.gdn_recurrence_token_serial(
                q[:, :0].contiguous(),
                k[:, :0].contiguous(),
                v,
                g,
                beta,
                state,
                cu.to(torch.int32),
                slots.to(torch.int64),
                False,
                0,
            )


def test_zero_value_heads_and_tokens_without_a_sequence_are_rejected(family):
    q, k, v, g, beta, state, cu, slots = _make([3, 2])
    empty = (v[:, :0].contiguous(), g[:, :0].contiguous(), beta[:, :0].contiguous())
    with pytest.raises(ValueError, match="HV must be positive"):
        _rec(family, q, k, *empty, state[:, :0].contiguous(), cu, slots)
    if family == "cuda":
        bounds = torch.zeros(1, dtype=torch.int32, device=DEV)
        with pytest.raises(RuntimeError, match="at least one sequence"):
            _C.gdn_recurrence_token_serial(
                q, k, v, g, beta, state, bounds, slots[:0].to(torch.int64), False, 0
            )


BAD_PACKING = [
    ([0, 2], [0], "span"),  # one token: the kernel would read a second one
    ([1, 1], [0], "span"),
    ([0, 2, 1], [0, 1], "nondecreasing"),
    ([0, 1], [2], "inside the state bank"),
    ([0, 1], [-1], "inside the state bank"),
    ([0, 1, 1], [0, 0], "unique"),
]


@pytest.mark.parametrize("interval", [0, 16])  # 16: the checkpoints are sized from the bounds
@pytest.mark.parametrize(("bounds", "slots", "message"), BAD_PACKING)
def test_binding_checks_bounds_and_slots_before_the_launch(bounds, slots, message, interval):
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    q, k, v, g, beta, state, _, _ = _make([1], bank=2)
    cu = torch.tensor(bounds, dtype=torch.int32, device=DEV)
    slot = torch.tensor(slots, dtype=torch.int64, device=DEV)
    with pytest.raises(RuntimeError, match=message):
        _C.gdn_recurrence_token_serial(q, k, v, g, beta, state, cu, slot, False, interval)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_triton_runs_on_the_device_of_its_inputs():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    args = _make([3, 2])
    want = gdn_recurrence_triton(*args)
    assert torch.cuda.current_device() == 0
    # through the host: a GPU-to-GPU copy would open peer access and hide a wrong launch device
    got = gdn_recurrence_triton(*(t.cpu().to("cuda:1") for t in args))
    assert all(_same(a.cpu(), b.cpu()) for a, b in zip(got, want, strict=True))
