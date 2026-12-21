# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 23: canonical fixed-order GDN recurrence on CUDA.

Accuracy against the Task 20 CPU reference and an FP64 oracle; bit-exact
reproducibility for identical logical prefixes across chunking, decode steps,
batch composition, slot choice and appended suffixes.
"""

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import gated_delta_rule_recurrent
from rl_engine.reference.linear_attn import gated_delta_rule_sequence

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
QWEN3_6 = (16, 32, 128, 128)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _case(
    lengths,
    geom=QWEN3_6,
    blocks=None,
    dtype=torch.bfloat16,
    state_dtype=torch.float32,
    l2norm=True,
    seed=0,
    param_dtype=torch.float32,
):
    h, hv, k, v = geom
    g = torch.Generator().manual_seed(seed)
    contract = GDNContract(h, hv, k, v, scale=k**-0.5, use_qk_l2norm=l2norm)
    tokens = sum(lengths)
    blocks = blocks or len(lengths) + 2
    width = 2 * h * k + hv * v
    scale = 1.0 if l2norm else k**-0.5
    qkv = (torch.randn(tokens, width, generator=g) * scale).to(dtype)
    a = torch.randn(tokens, hv, generator=g).to(dtype)
    b = torch.randn(tokens, hv, generator=g).to(dtype)
    A_log = torch.empty(hv).uniform_(0, 2.7, generator=g).to(param_dtype)
    dt_bias = torch.randn(hv, generator=g).to(param_dtype)
    state = (torch.randn(blocks, hv, v, k, generator=g) * 0.1).to(state_dtype)
    slots = torch.randperm(blocks, generator=g)[: len(lengths)]
    cu = torch.tensor([0, *torch.tensor(lengths, dtype=torch.int64).cumsum(0).tolist()])
    tensors = [qkv, a, b, A_log, dt_bias, state, slots]
    return contract, [t.to(DEV) for t in tensors] + [cu]


def _run(contract, args):
    with torch.no_grad():
        return gated_delta_rule_recurrent(*args, contract=contract)


def _fp64_oracle(contract, args):
    """Independent per-token FP64 recurrence (repeat-interleave head grouping)."""
    qkv, a, b, A_log, dt_bias, state, slots, cu = [
        t.cpu().double() if t.is_floating_point() else t.cpu() for t in args
    ]
    h, hv, kd, vd = contract.num_k_heads, contract.num_v_heads, contract.key_dim, contract.value_dim
    bank = state.clone()
    outs = []
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        S = bank[slots[seq]].clone()
        for t in range(lo, hi):
            q = qkv[t, : h * kd].reshape(h, kd)
            k = qkv[t, h * kd : 2 * h * kd].reshape(h, kd)
            v = qkv[t, 2 * h * kd :].reshape(hv, vd)
            if contract.use_qk_l2norm:
                q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
                k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            q = q * contract.scale
            head = torch.arange(hv) // (hv // h)
            q, k = q[head], k[head]
            gate = -torch.exp(A_log) * torch.nn.functional.softplus(a[t] + dt_bias)
            beta = torch.sigmoid(b[t])
            S = S * torch.exp(gate)[:, None, None]
            delta = (v - torch.einsum("hvk,hk->hv", S, k)) * beta[:, None]
            S = S + delta[:, :, None] * k[:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", S, q))
        bank[slots[seq]] = S
    return torch.stack(outs) if outs else qkv.new_zeros(0, hv, vd), bank


@pytest.mark.parametrize("geom", [QWEN3_6, (2, 4, 64, 32), (1, 1, 16, 48)])
@pytest.mark.parametrize("l2norm", [True, False])
def test_matches_fp64_oracle_and_cpu_reference(geom, l2norm):
    contract, args = _case([9, 1, 4], geom=geom, l2norm=l2norm)
    out, state = _run(contract, args)
    oracle_out, oracle_state = _fp64_oracle(contract, args)
    torch.testing.assert_close(out.double().cpu(), oracle_out, rtol=1e-2, atol=1e-2)  # BF16 output
    torch.testing.assert_close(state.double().cpu(), oracle_state, rtol=1e-4, atol=1e-5)
    cpu = [t.cpu() for t in args]
    ref_out, ref_state = gated_delta_rule_sequence(*cpu, contract=contract)
    # BF16 output: within one output rounding of the CPU profile.
    torch.testing.assert_close(out.float().cpu(), ref_out.float(), rtol=2**-7, atol=1e-4)
    torch.testing.assert_close(state.cpu(), ref_state, rtol=1e-5, atol=1e-6)


def test_bf16_state_rounds_every_token_like_reference():
    contract, args = _case([6, 3], geom=(2, 4, 32, 32), state_dtype=torch.bfloat16)
    out, state = _run(contract, args)
    assert state.dtype == torch.bfloat16
    ref_out, ref_state = gated_delta_rule_sequence(*[t.cpu() for t in args], contract=contract)
    torch.testing.assert_close(state.float().cpu(), ref_state.float(), rtol=2**-7, atol=1e-3)
    torch.testing.assert_close(out.float().cpu(), ref_out.float(), rtol=2**-6, atol=1e-3)
    # Splitting with a BF16 bank is still bit-exact: rounding happens every token anyway.
    contract, args = _case([9], geom=(2, 4, 32, 32), state_dtype=torch.bfloat16)
    full_out, full_state = _run(contract, args)
    qkv, a, b, A_log, dt_bias, bank, slots, _ = args
    outs = []
    for lo, hi in ((0, 4), (4, 5), (5, 9)):
        o, bank = _run(
            contract,
            [
                qkv[lo:hi],
                a[lo:hi],
                b[lo:hi],
                A_log,
                dt_bias,
                bank,
                slots,
                torch.tensor([0, hi - lo]),
            ],
        )
        outs.append(o)
    assert torch.equal(_bits(torch.cat(outs)), _bits(full_out))
    assert torch.equal(_bits(bank), _bits(full_state))


@pytest.mark.parametrize("splits", [[1] * 16, [7, 9], [1, 15], [15, 1], [3, 3, 3, 7]])
def test_chunked_and_decode_calls_reproduce_one_prefill(splits):
    contract, args = _case([16])
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    full_out, full_state = _run(contract, args)
    outs, bank, lo = [], state, 0
    for n in splits:
        o, bank = _run(
            contract,
            [
                qkv[lo : lo + n],
                a[lo : lo + n],
                b[lo : lo + n],
                A_log,
                dt_bias,
                bank,
                slots,
                torch.tensor([0, n]),
            ],
        )
        outs.append(o)
        lo += n
    assert torch.equal(_bits(torch.cat(outs)), _bits(full_out))
    assert torch.equal(_bits(bank), _bits(full_state))


def test_prefix_outputs_do_not_depend_on_suffix_batch_or_slot():
    contract, args = _case([40], blocks=8)
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    prefix_out, prefix_state = _run(
        contract, [qkv[:25], a[:25], b[:25], A_log, dt_bias, state, slots, torch.tensor([0, 25])]
    )
    full_out, _ = _run(contract, args)
    assert torch.equal(_bits(full_out[:25]), _bits(prefix_out))

    _, others = _case([5, 31], blocks=8, seed=9)
    o_qkv, o_a, o_b = others[0], others[1], others[2]
    packed = [
        torch.cat(p)
        for p in (
            (o_qkv[:5], qkv[:25], o_qkv[5:]),
            (o_a[:5], a[:25], o_a[5:]),
            (o_b[:5], b[:25], o_b[5:]),
        )
    ]
    bank = others[5].clone()
    bank[6] = state[slots[0]]
    new_slots = torch.tensor([1, 6, 3], device=DEV)
    out, new_bank = _run(
        contract, [*packed, A_log, dt_bias, bank, new_slots, torch.tensor([0, 5, 30, 61])]
    )
    assert torch.equal(_bits(out[5:30]), _bits(prefix_out))
    assert torch.equal(_bits(new_bank[6]), _bits(prefix_state[slots[0]]))


def test_slot_zero_empty_sequences_unused_slots_and_no_mutation():
    contract, args = _case([3, 0, 2], blocks=5)
    qkv, a, b, A_log, dt_bias, state, _, cu = args
    slots = torch.tensor([0, 4, 2], device=DEV)
    before = [t.clone() for t in (qkv, a, b, state)]
    out, bank = _run(contract, [qkv, a, b, A_log, dt_bias, state, slots, cu])
    for t, saved in zip((qkv, a, b, state), before):
        assert torch.equal(t, saved)
    assert bank.data_ptr() != state.data_ptr()
    assert not torch.equal(bank[0], state[0])  # slot 0 is a real slot
    assert torch.equal(bank[4], state[4])  # empty sequence does not advance
    assert torch.equal(bank[[1, 3]], state[[1, 3]])
    assert out.shape == (5, 32, 128)


def test_strided_slot_indices_equal_dense_indices():
    contract, args = _case([3, 5], geom=(2, 4, 32, 32), blocks=4)
    strided = torch.tensor([0, 2, 1, 2], device=DEV)[::2]  # logical [0, 1], stride 2
    dense = torch.tensor([0, 1], device=DEV)
    got = _run(contract, [*args[:6], strided, args[7]])
    want = _run(contract, [*args[:6], dense, args[7]])
    for x, y in zip(got, want):
        assert torch.equal(_bits(x), _bits(y))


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


@pytest.mark.parametrize("lengths", [[33, 8], [1]])  # [1]: contiguous() keeps a padded stride
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_memory_layout_does_not_change_bits(lengths, dtype):
    contract, args = _case(lengths, dtype=dtype, blocks=len(lengths))
    want = _run(contract, args)
    for position in (0, 5):  # mixed_qkv, state
        for view in (_offset, _padded_rows):
            moved = list(args)
            moved[position] = view(args[position])
            assert torch.equal(moved[position], args[position])
            for x, y in zip(_run(contract, moved), want):
                assert torch.equal(_bits(x), _bits(y))


def test_more_sequence_heads_than_a_cuda_grid_y_axis():
    """2,048 sequences x 32 heads = 65,536 programs, one past CUDA's y/z grid limit."""
    contract, args = _case([1] * 2048, geom=(16, 32, 8, 8), blocks=2048)
    out, bank = _run(contract, args)
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    last = [qkv[-1:], a[-1:], b[-1:], A_log, dt_bias, state, slots[-1:], torch.tensor([0, 1])]
    alone_out, alone_bank = _run(contract, last)
    assert torch.equal(_bits(out[-1:]), _bits(alone_out))
    assert torch.equal(_bits(bank[slots[-1]]), _bits(alone_bank[slots[-1]]))


def test_bf16_parameters_equal_widened_parameters():
    contract, args = _case([5, 2], param_dtype=torch.bfloat16)
    low = _run(contract, args)
    wide_args = list(args)
    wide_args[3], wide_args[4] = args[3].float(), args[4].float()
    wide = _run(contract, wide_args)
    for x, y in zip(low, wide):
        assert torch.equal(_bits(x), _bits(y))


def test_vllm_packed_decode_kernel_agrees_bitwise():
    """Provider agreement: one decode step equals vLLM 0.30.0's packed decode kernel."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = None
    if vllm_version != "0.30.0":
        pytest.skip(f"needs the audited vLLM 0.30.0 decode kernel, found {vllm_version}")
    ops = pytest.importorskip("vllm.third_party.flash_linear_attention.ops")
    contract, args = _case([1, 1, 1, 1], blocks=6)
    qkv, a, b, A_log, dt_bias, state, slots, cu = args
    slots = torch.tensor([1, 2, 3, 5], device=DEV)  # vLLM reserves slot 0
    out, bank = _run(contract, [qkv, a, b, A_log, dt_bias, state, slots, cu])
    v_state = state.clone()
    v_out = torch.zeros(4, 1, 32, 128, device=DEV, dtype=qkv.dtype)
    ops.fused_recurrent_gated_delta_rule_packed_decode(
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        contract.scale,
        v_state,
        v_out,
        slots,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.equal(_bits(out), _bits(v_out[:, 0]))
    assert torch.equal(_bits(bank), _bits(v_state))


def test_rejects_bad_inputs_and_autograd():
    contract, args = _case([2])
    bad = list(args)
    bad[7] = args[7].to(DEV)
    with pytest.raises(ValueError):
        _run(contract, bad)
    bad = list(args)
    bad[3] = args[3].half()
    with pytest.raises(ValueError):
        _run(contract, bad)
    with pytest.raises(ValueError):
        _run(contract, [t.cpu() for t in args])
    # Gradients are supported since Task 25 (tests/ops/linear_attn/test_gdn_backward.py).
    leaf = args[0].clone().requires_grad_(True)
    out, _ = gated_delta_rule_recurrent(leaf, *args[1:], contract=contract)
    assert out.requires_grad
