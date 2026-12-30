# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 18: packed causal depthwise conv1d at Qwen3.8-27B size.

Width-4 depthwise conv over 10240 channels on packed sequences with a boundary-state
bank in and out. The CUDA kernel is held bitwise to ``reference/linear_attn/
causal_conv1d.py`` run on the device token by token; output and state are invariant to
packing, slot and split position. The Triton port is held to the reference bound and to
its own invariances. Lines starting with ``[`` are report-only (run with ``-s``).
"""

import time

import pytest
import torch

from rl_engine.backends.cuda.linear_attn.causal_conv1d import causal_conv1d_packed_cuda
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.linear_attn.causal_conv1d import (
    _TRITON_AVAILABLE as _HAS_TRITON,
)
from rl_engine.backends.shared.triton.linear_attn.causal_conv1d import causal_conv1d_packed_triton
from rl_engine.reference.linear_attn.causal_conv1d import CausalConv1dUpdateOp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
CHANNELS, WIDTH = 10240, 4
BF16, FP32 = torch.bfloat16, torch.float32
FAMILIES = ("cuda", "triton")


def _family_skip(name):
    if name == "triton":
        return None if _HAS_TRITON else "Triton is unavailable"
    if not (_EXT_AVAILABLE and hasattr(_C, "causal_conv1d_packed_forward")):
        return "extension built without the packed causal conv kernel"
    return None


@pytest.fixture(params=FAMILIES)
def family(request):
    reason = _family_skip(request.param)
    if reason:
        pytest.skip(f"{request.param}: {reason}")
    return request.param


def _conv(family, *args, **kwargs):
    fn = causal_conv1d_packed_cuda if family == "cuda" else causal_conv1d_packed_triton
    return fn(*args, **kwargs)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _cu(*lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _make(lengths, *, slots=None, bank=8, w_dtype=BF16, cache=BF16, bias=True, seed=0):
    """Return x, weight, bias, state, cu_seqlens, slots (device tensors, cu on the CPU)."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(sum(lengths), CHANNELS, generator=g) * 2).to(BF16)
    weight = (torch.randn(CHANNELS, WIDTH, generator=g) * 0.5).to(w_dtype)
    b = (torch.randn(CHANNELS, generator=g) * 0.1).to(w_dtype) if bias else None
    state = (torch.randn(bank, CHANNELS, WIDTH - 1, generator=g) * 2).to(cache)
    slot = torch.tensor(slots if slots is not None else list(range(len(lengths))))
    return (
        x.to(DEV),
        weight.to(DEV),
        None if b is None else b.to(DEV),
        state.to(DEV),
        _cu(*lengths),
        slot.to(DEV),
    )


def _reference(x, weight, bias, state, cu, slots, activation="silu"):
    """Token-serial reference on the device; slot 0 is shifted away (it is the null block)."""
    op = CausalConv1dUpdateOp()
    bank = torch.cat([torch.zeros_like(state[:1]), state])
    out = torch.zeros_like(x)
    bounds = cu.tolist()
    lens = [b - a for a, b in zip(bounds, bounds[1:])]
    idx = (slots + 1).to(DEV)
    for step in range(max(lens, default=0)):
        rows = [i for i, n in enumerate(lens) if n > step]
        tok = torch.tensor([bounds[i] + step for i in rows], device=DEV)
        res, bank = op(x[tok], bank, weight, idx[rows], bias=bias, activation=activation)
        out[tok] = res
    return out, bank[1:]


@pytest.mark.parametrize(
    ("w_dtype", "cache", "activation"),
    [(BF16, BF16, "silu"), (FP32, BF16, "silu"), (BF16, BF16, None), (FP32, FP32, "silu")],
)
def test_cuda_is_bitwise_equal_to_the_reference_semantics(w_dtype, cache, activation):
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    # empty, one token, shorter than W - 1, exactly W - 1, W, longer, long.
    lengths = [0, 1, 2, 3, 4, 5, 37, 130]
    x, weight, bias, state, cu, slots = _make(
        lengths, slots=[5, 0, 3, 7, 1, 6, 2, 4], w_dtype=w_dtype, cache=cache
    )
    out, new_state = causal_conv1d_packed_cuda(
        x, weight, state, cu, slots, bias=bias, activation=activation
    )
    want_out, want_state = _reference(x, weight, bias, state, cu, slots, activation)
    assert _same(out, want_out)
    assert _same(new_state, want_state)


def test_triton_matches_the_reference_within_a_bf16_ulp_and_exactly_without_silu():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    lengths = [0, 1, 2, 3, 4, 5, 37, 130]
    x, weight, bias, state, cu, slots = _make(lengths, slots=[5, 0, 3, 7, 1, 6, 2, 4])
    for activation in (None, "silu"):
        out, new_state = causal_conv1d_packed_triton(
            x, weight, state, cu, slots, bias=bias, activation=activation
        )
        want_out, want_state = _reference(x, weight, bias, state, cu, slots, activation)
        assert _same(new_state, want_state)
        equal = (_bits(out) == _bits(want_out)).float().mean().item()
        print(f"[conv-triton-vs-reference] activation={activation} bits_equal={equal:.5f}")
        if activation is None:
            assert equal == 1.0
        else:
            err = (out.float() - want_out.float()).abs() / want_out.float().abs().clamp_min(1e-2)
            assert float(err.max()) < 2**-7


@pytest.mark.parametrize("bias", [True, False])
def test_triton_fp32_products_are_not_fused(bias):
    """FP32 weights give FP32 products; without SiLU the bits are those of the reference."""
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    x, weight, b, state, cu, slots = _make([5, 130], w_dtype=FP32, bias=bias)
    x = x.float()
    out, new_state = causal_conv1d_packed_triton(
        x, weight, state, cu, slots, bias=b, activation=None
    )
    want_out, want_state = _reference(x, weight, b, state, cu, slots, None)
    assert _same(out, want_out)
    assert _same(new_state, want_state)


def test_bias_stride_is_honoured_and_bias_device_is_checked(family):
    x, weight, bias, state, cu, slots = _make([9, 4])
    want, _ = _conv(family, x, weight, state, cu, slots, bias=bias)
    strided = torch.stack([bias, -bias], dim=1)[:, 0]
    assert not strided.is_contiguous()
    got, _ = _conv(family, x, weight, state, cu, slots, bias=strided)
    assert _same(got, want)
    with pytest.raises(ValueError):
        _conv(family, x, weight, state, cu, slots, bias=bias.cpu())


def test_split_position_does_not_change_output_or_state(family):
    length = 200
    x, weight, bias, state, _, _ = _make([length], slots=[3])
    slot = torch.tensor([3], device=DEV)
    full, full_state = _conv(family, x, weight, state, _cu(length), slot, bias=bias)
    for cut in (1, 2, 3, 4, 5, 64, 199):
        a, mid = _conv(family, x[:cut].contiguous(), weight, state, _cu(cut), slot, bias=bias)
        b, end = _conv(
            family, x[cut:].contiguous(), weight, mid, _cu(length - cut), slot, bias=bias
        )
        assert _same(torch.cat([a, b]), full), cut
        assert _same(end, full_state), cut


def test_packing_order_and_slot_do_not_change_a_sequence(family):
    lengths = [40, 7, 130]
    x, weight, bias, state, cu, slots = _make(lengths, slots=[2, 5, 0])
    out, new_state = _conv(family, x, weight, state, cu, slots, bias=bias)
    bounds = cu.tolist()
    for i, n in enumerate(lengths):
        xi = x[bounds[i] : bounds[i + 1]].contiguous()
        for slot in (int(slots[i]), 6):
            st = state.clone()
            st[slot] = state[int(slots[i])]
            alone, end = _conv(
                family, xi, weight, st, _cu(n), torch.tensor([slot], device=DEV), bias=bias
            )
            assert _same(alone, out[bounds[i] : bounds[i + 1]])
            assert _same(end[slot], new_state[int(slots[i])])
    order = [2, 0, 1]
    xs = torch.cat([x[bounds[i] : bounds[i + 1]] for i in order]).contiguous()
    cu2 = _cu(*[lengths[i] for i in order])
    out2, state2 = _conv(
        family,
        xs,
        weight,
        state,
        cu2,
        torch.tensor([int(slots[i]) for i in order], device=DEV),
        bias=bias,
    )
    assert _same(state2, new_state)
    for pos, i in enumerate(order):
        assert _same(out2[cu2[pos] : cu2[pos + 1]], out[bounds[i] : bounds[i + 1]])


def test_untouched_slots_and_empty_sequences_keep_their_bits(family):
    x, weight, bias, state, cu, slots = _make([0, 9], slots=[4, 1])
    _, new_state = _conv(family, x, weight, state, cu, slots, bias=bias)
    for slot in (0, 2, 3, 4, 5, 6, 7):
        assert _same(new_state[slot], state[slot])
    assert not _same(new_state[1], state[1])


def test_invalid_calls_are_rejected(family):
    x, weight, bias, state, cu, slots = _make([5, 5], slots=[1, 2])
    with pytest.raises(ValueError):
        _conv(family, x, weight, state, cu, torch.tensor([1, 1], device=DEV), bias=bias)
    with pytest.raises(ValueError):
        _conv(family, x, weight, state, cu, torch.tensor([1, 99], device=DEV), bias=bias)
    with pytest.raises(ValueError):
        _conv(family, x, weight, state, _cu(5, 4), slots, bias=bias)
    with pytest.raises(ValueError):
        _conv(family, x, weight, state, cu, slots, bias=bias, activation="gelu")


def test_l1_size_runs_and_is_split_invariant(family):
    """8192 tokens (prompt 1024 + response 7168) as one sequence, report the time."""
    n = 8192
    x, weight, bias, state, _, _ = _make([n], slots=[0], bank=1)
    slot = torch.tensor([0], device=DEV)
    full, full_state = _conv(family, x, weight, state, _cu(n), slot, bias=bias)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        _conv(family, x, weight, state, _cu(n), slot, bias=bias)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1e3
    print(f"[conv-l1] {family} {ms:.2f} ms for {n} tokens x {CHANNELS}")
    a, mid = _conv(family, x[:1024].contiguous(), weight, state, _cu(1024), slot, bias=bias)
    b, end = _conv(family, x[1024:].contiguous(), weight, mid, _cu(n - 1024), slot, bias=bias)
    assert _same(torch.cat([a, b]), full) and _same(end, full_state)


@pytest.mark.parametrize("family", ["cuda", "triton"])
def test_float64_and_host_inputs_are_rejected(family):
    reason = _family_skip(family)
    if reason:
        pytest.skip(reason)
    x, weight, bias, state, cu, slots = _make([5, 4])
    with pytest.raises(ValueError, match="FP32, BF16 or FP16"):
        _conv(family, x.double(), weight.double(), state.double(), cu, slots)
    with pytest.raises(ValueError, match="CUDA"):
        _conv(family, x.cpu(), weight.cpu(), state.cpu(), cu.cpu(), slots.cpu())


def test_binding_rejects_tokens_without_a_sequence_and_zero_channels():
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    x, weight, _, state, _, slots = _make([5, 4])
    no_slots = slots[:0].to(torch.int64)
    bounds = torch.zeros(1, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="at least one sequence"):
        _C.causal_conv1d_packed_forward(x, weight, None, state, bounds, no_slots, True)
    empty = (x[:, :0].contiguous(), weight[:0], state[:, :0].contiguous())
    with pytest.raises(ValueError, match="channels"):
        _conv("cuda", *empty, _cu(5, 4), slots)


BAD_PACKING = [
    ([0, 2], [0], "span"),  # one token: the kernel would read a second one
    ([1, 1], [0], "span"),
    ([0, 2, 1], [0, 1], "nondecreasing"),
    ([0, 1], [2], "inside the state bank"),
    ([0, 1], [-1], "inside the state bank"),
    ([0, 1, 1], [0, 0], "unique"),
]


@pytest.mark.parametrize(("bounds", "slots", "message"), BAD_PACKING)
def test_binding_checks_bounds_and_slots_before_the_launch(bounds, slots, message):
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    x, weight, _, state, _, _ = _make([1], bank=2)
    cu = torch.tensor(bounds, dtype=torch.int32, device=DEV)
    slot = torch.tensor(slots, dtype=torch.int64, device=DEV)
    with pytest.raises(RuntimeError, match=message):
        _C.causal_conv1d_packed_forward(x, weight, None, state, cu, slot, True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_triton_runs_on_the_device_of_its_inputs():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    x, weight, bias, state, cu, slots = _make([5, 4])
    want = _conv("triton", x, weight, state, cu, slots, bias=bias)
    # through the host: a GPU-to-GPU copy would open peer access and hide a wrong launch device
    moved = [t.cpu().to("cuda:1") for t in (x, weight, state, cu, slots, bias)]
    assert torch.cuda.current_device() == 0
    got = _conv("triton", *moved[:5], bias=moved[5])
    assert all(_same(a.cpu(), b.cpu()) for a, b in zip(got, want, strict=True))
