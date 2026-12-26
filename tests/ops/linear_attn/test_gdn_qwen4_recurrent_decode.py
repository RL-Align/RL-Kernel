# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #923 QW4-17: in-place GDN decode at Qwen4-35B-A3B shapes (16 QK / 32 V heads, d128).

``gated_delta_rule_decode_`` must reproduce the canonical recurrence
(``gated_delta_rule_recurrent``, profile ``vllm_decode_v1``) bit for bit with
FP32 and BF16 state: one step, a prefill-then-decode chain, any batch or slot
placement, and under CUDA-graph replay. Slots it does not name stay unchanged.
"""

import pytest
import torch

from rl_engine.backends.shared.triton.linear_attn import gated_delta_rule
from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import gated_delta_rule_decode_, gated_delta_rule_recurrent

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
H, HV, K, V = 16, 32, 128, 128  # Qwen4-35B-A3B linear_num_{key,value}_heads, head dims
WIDTH = 2 * H * K + HV * V
CONTRACT = GDNContract(H, HV, K, V, scale=K**-0.5, use_qk_l2norm=True)
STATE_DTYPES = [torch.float32, torch.bfloat16]


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _inputs(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    qkv = torch.randn(tokens, WIDTH, generator=g).bfloat16()
    a = torch.randn(tokens, HV, generator=g).bfloat16()
    b = torch.randn(tokens, HV, generator=g).bfloat16()
    return [t.to(DEV) for t in (qkv, a, b)]


def _params(seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g).to(dtype)
    dt_bias = torch.randn(HV, generator=g).to(dtype)
    return A_log.to(DEV), dt_bias.to(DEV)


def _bank(blocks, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(blocks, HV, V, K, generator=g) * 0.1).to(dtype).to(DEV)


def _recurrent(qkv, a, b, params, bank, slots, cu):
    with torch.no_grad():
        return gated_delta_rule_recurrent(qkv, a, b, *params, bank, slots, cu, contract=CONTRACT)


def _decode(qkv, a, b, params, bank, slots, **kw):
    with torch.no_grad():
        return gated_delta_rule_decode_(qkv, a, b, *params, bank, slots, contract=CONTRACT, **kw)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("batch", [1, 3, 64])
@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
def test_one_step_equals_recurrence_and_leaves_other_slots(state_dtype, batch, param_dtype):
    qkv, a, b = _inputs(batch, seed=batch)
    params = _params(1, param_dtype)
    bank = _bank(batch + 5, state_dtype, seed=2)
    slots = torch.randperm(batch + 5, generator=torch.Generator().manual_seed(3))[:batch]
    slots = slots.to(DEV)  # may include slot 0: no null sentinel
    want_out, want_bank = _recurrent(qkv, a, b, params, bank, slots, torch.arange(batch + 1))
    live = bank.clone()
    out = _decode(qkv, a, b, params, live, slots)
    assert _same(out, want_out)
    assert _same(live, want_bank)  # named slots updated, every other slot byte-identical


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_prefill_then_decode_chain_equals_one_prefill(state_dtype):
    prompt, steps = [7, 1, 12], 9
    seqs = len(prompt)
    params = _params(4)
    bank = _bank(6, state_dtype, seed=5)
    slots = torch.tensor([4, 0, 2], device=DEV)
    total = [p + steps for p in prompt]
    qkv, a, b = _inputs(sum(total), seed=6)
    full_cu = torch.tensor([0, *torch.tensor(total).cumsum(0).tolist()])
    want_out, want_bank = _recurrent(qkv, a, b, params, bank, slots, full_cu)

    starts = full_cu[:-1].tolist()
    pre_rows = torch.cat([torch.arange(s, s + p) for s, p in zip(starts, prompt, strict=True)])
    pre_cu = torch.tensor([0, *torch.tensor(prompt).cumsum(0).tolist()])
    pre_out, live = _recurrent(qkv[pre_rows], a[pre_rows], b[pre_rows], params, bank, slots, pre_cu)
    got = torch.empty_like(want_out)
    got[pre_rows.to(DEV)] = pre_out
    for step in range(steps):
        rows = torch.tensor([s + p + step for s, p in zip(starts, prompt, strict=True)])
        got[rows.to(DEV)] = _decode(qkv[rows], a[rows], b[rows], params, live, slots)
    assert seqs == len(slots)
    assert _same(got, want_out)
    assert _same(live, want_bank)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_decode_bits_do_not_depend_on_batch_or_slot(state_dtype):
    batch = 64
    qkv, a, b = _inputs(batch, seed=7)
    params = _params(8)
    bank = _bank(batch + 1, state_dtype, seed=9)
    slots = torch.randperm(batch + 1, generator=torch.Generator().manual_seed(10))[:batch].to(DEV)
    live = bank.clone()
    batched = _decode(qkv, a, b, params, live, slots)
    for row in (0, 17, batch - 1):
        alone = torch.zeros(2, HV, V, K, dtype=state_dtype, device=DEV)
        alone[1] = bank[slots[row]]
        out = _decode(
            qkv[row : row + 1],
            a[row : row + 1],
            b[row : row + 1],
            params,
            alone,
            slots.new_tensor([1]),
        )
        assert _same(out[0], batched[row])
        assert _same(alone[1], live[slots[row]])


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
def test_cuda_graph_replay_equals_eager_chain(state_dtype, param_dtype):
    batch, steps = 8, 5
    params = _params(11, param_dtype)
    bank = _bank(batch + 2, state_dtype, seed=12)
    slots = torch.arange(batch, device=DEV).flip(0)
    feeds = [_inputs(batch, seed=100 + s) for s in range(steps)]

    eager_bank = bank.clone()
    eager = [_decode(*f, params, eager_bank, slots).clone() for f in feeds]

    graph_bank = bank.clone()
    static = [t.clone() for t in feeds[0]]
    out = torch.empty(batch, 1, HV, V, dtype=torch.bfloat16, device=DEV)
    warm = graph_bank.clone()
    _decode(*static, params, warm, slots, out=out)  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _decode(*static, params, graph_bank, slots, out=out)
    graph_bank.copy_(bank)
    for f, want in zip(feeds, eager, strict=True):
        for dst, src in zip(static, f, strict=True):
            dst.copy_(src)
        graph.replay()
        assert _same(out[:, 0], want)
    assert _same(graph_bank, eager_bank)


def test_cuda_graph_survives_offset_cache_growth(monkeypatch):
    """A graph holds the offsets' raw pointer: growing the cache must not free them."""
    monkeypatch.setattr(gated_delta_rule, "_DECODE_OFFSETS", {})
    batch = 8
    params, feed = _params(21), _inputs(batch, seed=22)
    bank = _bank(batch, torch.float32, seed=23)
    slots = torch.arange(batch, device=DEV)
    out = torch.empty(batch, HV, V, dtype=torch.bfloat16, device=DEV)
    want_bank = bank.clone()
    want = _decode(*feed, params, want_bank, slots).clone()
    live = bank.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _decode(*feed, params, live, slots, out=out)
    old = gated_delta_rule._decode_offsets(batch, bank.device).data_ptr()
    grown = gated_delta_rule._decode_offsets(4096, bank.device)
    assert grown.tolist() == list(range(4097))
    # Take any freed block of the old buffer's size; zero offsets mean no tokens.
    reuse = [torch.zeros(1024, dtype=torch.int64, device=DEV) for _ in range(64)]
    assert old not in {t.data_ptr() for t in reuse}
    live.copy_(bank)
    out.zero_()
    graph.replay()
    assert _same(out, want)
    assert _same(live, want_bank)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_more_sequence_heads_than_a_cuda_grid_y_axis(state_dtype):
    """2,048 sequences x 32 heads = 65,536 programs, one past CUDA's y/z grid limit."""
    batch, k, v = 2048, 8, 8
    contract = GDNContract(H, HV, k, v, scale=k**-0.5, use_qk_l2norm=True)
    g = torch.Generator().manual_seed(31)
    qkv = torch.randn(batch, 2 * H * k + HV * v, generator=g).bfloat16().to(DEV)
    a, b = (torch.randn(batch, HV, generator=g).bfloat16().to(DEV) for _ in range(2))
    params = _params(32)
    bank = (torch.randn(batch + 1, HV, v, k, generator=g) * 0.1).to(state_dtype).to(DEV)
    slots = torch.randperm(batch + 1, generator=g)[:batch].to(DEV)
    live = bank.clone()
    with torch.no_grad():
        want_out, want_bank = gated_delta_rule_recurrent(
            qkv, a, b, *params, bank, slots, torch.arange(batch + 1), contract=contract
        )
        out = gated_delta_rule_decode_(qkv, a, b, *params, live, slots, contract=contract)
    assert _same(out, want_out)
    assert _same(live, want_bank)


def _offset(t):
    """Same values, one element past an aligned pointer."""
    buffer = torch.zeros(t.numel() + 1, device=t.device, dtype=t.dtype)
    buffer[1:] = t.reshape(-1)
    return buffer[1:].view(t.shape)


def _padded_rows(t):
    """Same values, three unused elements after every row."""
    width = t[0].numel()
    buffer = torch.zeros(t.shape[0], width + 3, device=t.device, dtype=t.dtype)
    buffer[:, :width] = t.reshape(t.shape[0], width)
    return buffer.as_strided(t.shape, (width + 3, *t.contiguous().stride()[1:]))


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("batch", [1, 16])
def test_memory_layout_does_not_change_bits(state_dtype, batch):
    inputs = _inputs(batch, seed=batch)
    params = _params(1)
    bank = _bank(batch, state_dtype, seed=2)
    slots = torch.arange(batch, device=DEV)
    want_out, want_bank = _recurrent(*inputs, params, bank, slots, torch.arange(batch + 1))
    for position in range(3):  # mixed_qkv, a, b
        for view in (_offset, _padded_rows):
            moved = list(inputs)
            moved[position] = view(inputs[position])
            live = bank.clone()
            assert _same(_decode(*moved, params, live, slots), want_out)
            assert _same(live, want_bank)
    for view in (_offset, _padded_rows):  # in place: rejected, never silently different
        live = view(bank)
        with pytest.raises(ValueError, match="state"):
            _decode(*inputs, params, live, slots)
        assert _same(live, bank)


def _strided(slots):
    """The slots as a column of a scheduler-style ``[B, 2]`` table (stride 2)."""
    table = torch.zeros(slots.shape[0], 2, dtype=slots.dtype, device=slots.device)
    table[:, 0] = slots
    table[:, 1] = 7  # never read: a kernel that ignores the stride would pick these up
    view = table[:, 0]
    assert not view.is_contiguous()
    return view


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_noncontiguous_slot_indices_name_the_same_slots(state_dtype, slot_dtype):
    batch = 5
    qkv, a, b = _inputs(batch, seed=11)
    params = _params(1)
    bank = _bank(batch + 4, state_dtype, seed=2)
    slots = torch.tensor([6, 0, 3, 8, 1], dtype=slot_dtype, device=DEV)
    cu = torch.arange(batch + 1)
    want_out, want_bank = _recurrent(qkv, a, b, params, bank, slots, cu)
    got_out, got_bank = _recurrent(qkv, a, b, params, bank, _strided(slots), cu)
    assert _same(got_out, want_out)
    assert _same(got_bank, want_bank)
    # the in-place decode reads the same slots through the same view
    live = bank.clone()
    out = _decode(qkv, a, b, params, live, _strided(slots))
    assert _same(out, want_out)
    assert _same(live, want_bank)


def test_rejects_bad_inputs():
    qkv, a, b = _inputs(2, seed=13)
    params = _params(14)
    bank = _bank(4, torch.float32, seed=15)
    slots = torch.tensor([0, 1], device=DEV)
    with pytest.raises(ValueError, match="state"):
        _decode(qkv, a, b, params, bank.transpose(2, 3), slots)
    with pytest.raises(ValueError, match="state"):
        _decode(qkv, a, b, params, bank.half(), slots)
    with pytest.raises(ValueError, match="mixed_qkv"):
        _decode(qkv[:, :-1], a, b, params, bank, slots)
    with pytest.raises(ValueError, match="indices"):
        _decode(qkv, a, b, params, bank, slots.float())
    with pytest.raises(ValueError, match="out"):
        _decode(qkv, a, b, params, bank, slots, out=torch.empty(2, HV, V, device=DEV))
    with pytest.raises(ValueError, match="slots"):
        _decode(qkv, a, b, params, bank, torch.tensor([1, 1], device=DEV), check_indices=True)
    with pytest.raises(ValueError, match="slots"):
        _decode(qkv, a, b, params, bank, torch.tensor([0, 4], device=DEV), check_indices=True)
    with pytest.raises(ValueError, match="CUDA"):
        _decode(qkv, a, b, params, bank.cpu(), slots)
    with pytest.raises(NotImplementedError):
        gated_delta_rule_decode_(
            qkv.requires_grad_(), a, b, *params, bank, slots, contract=CONTRACT
        )


def test_empty_batch_is_a_no_op():
    params = _params(16)
    bank = _bank(3, torch.float32, seed=17)
    live = bank.clone()
    qkv, a, b = (t[:0] for t in _inputs(1, seed=18))
    out = _decode(qkv, a, b, params, live, torch.zeros(0, dtype=torch.int32, device=DEV))
    assert out.shape == (0, HV, V)
    assert _same(live, bank)


TRAIN_CONTRACT = GDNContract(H, HV, K, V, scale=K**-0.5, profile="train_fp32_v1")


def _train_case(lengths, scale, seed=18):
    g = torch.Generator().manual_seed(seed)
    tokens = sum(lengths)

    def draw(*shape):
        return (torch.randn(*shape, generator=g) * scale).to(DEV)

    # FP32 activations, so outputs are compared before any cast to BF16
    qkv, a, b = draw(tokens, WIDTH), draw(tokens, HV), draw(tokens, HV)
    bank = draw(len(lengths) + 2, HV, V, K)
    slots = torch.arange(len(lengths), device=DEV).flip(0)
    cu = torch.tensor([0, *lengths]).cumsum(0)
    return qkv, a, b, (draw(HV), draw(HV)), bank, slots, cu


def _decode_all(case, lengths, contract):
    qkv, a, b, params, bank, slots, cu = case
    live, out = bank.clone(), torch.empty(sum(lengths), HV, V, device=DEV, dtype=qkv.dtype)
    for step in range(max(lengths)):
        seqs = [i for i, n in enumerate(lengths) if step < n]
        rows = [int(cu[i]) + step for i in seqs]
        with torch.no_grad():
            out[rows] = gated_delta_rule_decode_(
                qkv[rows], a[rows], b[rows], *params, live, slots[seqs], contract=contract
            )
    return out, live


@pytest.mark.parametrize("scale", [0.1, 1.0])
@pytest.mark.parametrize("lengths", [(1,), (1, 0, 5), (17, 32, 65)])
def test_train_profile_equals_training_forward_before_the_bf16_cast(lengths, scale):
    training = pytest.importorskip(
        "rl_engine.ops.linear_attn.qwen4_gdn_backward", reason="needs QW4-18 (#1019)"
    )
    case = _train_case(lengths, scale)
    qkv, a, b, params, bank, slots, cu = case
    with torch.no_grad():
        want_out, want_bank = training.qwen4_gdn_training(
            qkv, a, b, *params, bank, slots, cu, contract=CONTRACT, gradient_policy=training.POLICY
        )
        got_out, got_bank = gated_delta_rule_recurrent(
            qkv, a, b, *params, bank, slots, cu, contract=TRAIN_CONTRACT
        )
    assert want_out.dtype == torch.float32
    assert _same(got_out, want_out) and _same(got_bank, want_bank)
    step_out, step_bank = _decode_all(case, lengths, TRAIN_CONTRACT)
    assert _same(step_out, want_out) and _same(step_bank, want_bank)


def test_train_profile_decode_equals_prefill_and_differs_from_default():
    lengths = (17, 0, 32, 65)
    case = _train_case(lengths, 1.0)
    qkv, a, b, params, bank, slots, cu = case
    with torch.no_grad():
        out, state = gated_delta_rule_recurrent(
            qkv, a, b, *params, bank, slots, cu, contract=TRAIN_CONTRACT
        )
    step_out, step_bank = _decode_all(case, lengths, TRAIN_CONTRACT)
    assert _same(step_out, out) and _same(step_bank, state)
    default_out, default_state = _recurrent(qkv, a, b, params, bank, slots, cu)
    assert not _same(default_out, out) and not _same(default_state, state)
    torch.testing.assert_close(default_out, out, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(default_state, state, rtol=1e-4, atol=1e-5)


def test_train_profile_keeps_the_softplus_tail():
    # exp(-18) is lost in 1 + exp(x); exp(A_log) = exp(18) makes the decay exp(-1)
    qkv, b = torch.zeros(1, WIDTH, device=DEV), torch.zeros(1, HV, device=DEV)
    a, A_log = torch.full((1, HV), -18.0, device=DEV), torch.full((HV,), 18.0, device=DEV)
    decay = {}
    for contract in (CONTRACT, TRAIN_CONTRACT):
        bank = torch.ones(1, HV, V, K, device=DEV)
        slot = torch.tensor([0], device=DEV)
        gated_delta_rule_decode_(
            qkv, a, b, A_log, torch.zeros(HV, device=DEV), bank, slot, contract=contract
        )
        decay[contract.profile] = bank
    assert bool((decay["vllm_decode_v1"] == 1).all())
    torch.testing.assert_close(
        decay["train_fp32_v1"], torch.full_like(bank, -1.0).exp(), rtol=1e-5, atol=0
    )


def test_train_profile_accepts_small_k_and_rejects_bf16_state():
    contract = GDNContract(1, 2, 8, 8, scale=8**-0.5, profile="train_fp32_v1")
    qkv, gates = torch.randn(3, 32, device=DEV), torch.randn(2, 3, 2, device=DEV)
    params, bank = torch.randn(2, 2, device=DEV), torch.randn(1, 2, 8, 8, device=DEV)
    slot, cu = torch.tensor([0], device=DEV), torch.tensor([0, 3])
    default = GDNContract(1, 2, 8, 8, scale=8**-0.5)
    got = gated_delta_rule_recurrent(qkv, *gates, *params, bank, slot, cu, contract=contract)
    want = gated_delta_rule_recurrent(qkv, *gates, *params, bank, slot, cu, contract=default)
    for x, y in zip(got, want, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)
    low = bank.bfloat16()
    with pytest.raises(ValueError, match="FP32 recurrent state"):
        gated_delta_rule_recurrent(qkv, *gates, *params, low, slot, cu, contract=contract)
    with pytest.raises(ValueError, match="FP32 recurrent state"):
        gated_delta_rule_decode_(
            qkv[:1], gates[0, :1], gates[1, :1], *params, low, slot, contract=contract
        )
