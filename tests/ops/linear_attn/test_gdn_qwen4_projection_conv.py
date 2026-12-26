# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #923 QW4-14: Qwen4-35B-A3B GDN projection layout and causal conv k4.

Qwen4's GDN layers have 16 Q/K heads and 32 V heads of width 128, a flat
``in_proj_qkv`` (8192 rows) with separate ``in_proj_z/b/a`` and a k=4
depthwise ``conv1d`` without bias. The CPU tests pin the per-rank fused rows
that vLLM and SGLang build from those tensors; the CUDA tests run
``causal_conv1d_sequence`` at Qwen4's full and per-rank widths.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from rl_engine.ops.linear_attn import (
    GDNProjectionGeometry,
    ba_tp_index,
    causal_conv1d_sequence,
    flat_qkv_tp_index,
    flat_qkvz_tp_index,
    split_flat_qkvz,
)
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp

# The GDN fields of Qwen/Qwen4-35B-A3B config.json (nested text_config).
QWEN4_CONFIG = {
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": 2048,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
    },
}
QWEN4 = GDNProjectionGeometry.from_hf_config(QWEN4_CONFIG)
WIDTH = QWEN4_CONFIG["text_config"]["linear_conv_kernel_dim"]
TP_SIZES = (1, 2, 4, 8)


def test_qwen4_geometry_widths():
    assert (QWEN4.num_k_heads, QWEN4.num_v_heads, QWEN4.head_k_dim, QWEN4.head_v_dim) == (
        16,
        32,
        128,
        128,
    )
    assert (QWEN4.key_dim, QWEN4.value_dim, QWEN4.qkv_dim, QWEN4.v_per_k) == (2048, 4096, 8192, 2)
    for tp in TP_SIZES:
        local = QWEN4.local(tp)
        assert local.qkv_dim == 8192 // tp and local.num_v_heads == 32 // tp
    with pytest.raises(ValueError):
        QWEN4.local(32)


@pytest.mark.parametrize(
    "vllm_report, passes",
    [
        ({"all_byte_equal": True}, True),
        ({"all_byte_equal": False}, False),
        ({"skipped": "--skip-vllm"}, True),
        ({"skipped": "vLLM not importable: ImportError: x"}, False),
    ],
)
def test_check_tool_fails_when_vllm_is_missing(vllm_report, passes):
    path = Path(__file__).parents[3] / (
        "tools/validation/models/qwen4/qwen4_gdn_projection_conv_check.py"
    )
    spec = importlib.util.spec_from_file_location("qwen4_gdn_projection_conv_check", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    report = {"checkpoint": {"ok": True}, "tensors_ok": True, "vllm_tp_bytes": vllm_report}
    assert tool.gates(report)["all"] is passes


def _merged_column_rows(output_sizes, rank, tp):
    """Independent construction of a MergedColumnParallelLinear rank's rows:
    each logical shard is split into ``tp`` contiguous pieces, rank r keeps piece r."""
    rows, offset = [], 0
    for size in output_sizes:
        piece = size // tp
        rows += list(range(offset + rank * piece, offset + (rank + 1) * piece))
        offset += size
    return torch.tensor(rows)


@pytest.mark.parametrize("tp", TP_SIZES)
def test_fused_qkvz_and_ba_rows_match_merged_column_split(tp):
    g = QWEN4
    covered_qkvz, covered_ba = [], []
    for rank in range(tp):
        qkvz = flat_qkvz_tp_index(g, rank, tp)
        ba = ba_tp_index(g, rank, tp)
        # vLLM: in_proj_qkvz output_sizes [key, key, value, value], in_proj_ba [HV, HV].
        sizes = [g.key_dim, g.key_dim, g.value_dim, g.value_dim]
        assert torch.equal(qkvz, _merged_column_rows(sizes, rank, tp))
        assert torch.equal(ba, _merged_column_rows([g.num_v_heads] * 2, rank, tp))
        # The conv weight is sharded like the q/k/v part (mamba_v2 loader, [qk, qk, v]).
        assert torch.equal(flat_qkv_tp_index(g, rank, tp), _merged_column_rows(sizes[:3], rank, tp))
        covered_qkvz.append(qkvz)
        covered_ba.append(ba)
    assert torch.equal(torch.cat(covered_qkvz).sort().values, torch.arange(g.qkv_dim + g.value_dim))
    assert torch.equal(torch.cat(covered_ba).sort().values, torch.arange(2 * g.num_v_heads))


def test_split_flat_qkvz_returns_local_qkv_and_z():
    tp, rank = 4, 2
    local = QWEN4.local(tp)
    rows = torch.arange(QWEN4.qkv_dim + QWEN4.value_dim)[flat_qkvz_tp_index(QWEN4, rank, tp)]
    qkv, z = split_flat_qkvz(rows[None], local)
    assert torch.equal(qkv[0], flat_qkv_tp_index(QWEN4, rank, tp))
    assert torch.equal(z[0], QWEN4.qkv_dim + rank * local.value_dim + torch.arange(local.value_dim))
    with pytest.raises(ValueError):
        split_flat_qkvz(rows[None, 1:], local)
    with pytest.raises(ValueError):
        ba_tp_index(QWEN4, tp, tp)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DEV = "cuda"


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _case(lengths, *, channels=QWEN4.qkv_dim, blocks=6, dtype=torch.bfloat16, seed=923):
    """Qwen4-like conv inputs: BF16 activations and state, BF16 [C, 4] weight, no bias."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(sum(lengths), channels, generator=g).to(dtype)
    weight = (torch.randn(channels, WIDTH, generator=g) * 0.5).to(dtype)
    state = torch.randn(blocks, channels, WIDTH - 1, generator=g).to(dtype)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    slots = torch.randperm(blocks, generator=g)[: len(lengths)]
    return x.to(DEV), weight.to(DEV), state.to(DEV), slots.to(DEV), cu


def _run(x, weight, state, slots, cu, activation="silu"):
    return causal_conv1d_sequence(x, weight, state, slots, cu, activation=activation)


@cuda
def test_qwen4_width_preactivation_matches_cpu_update_reference_bitwise():
    x, w, state, slots, cu = _case([5, 1, 3])
    y, new_state = _run(x, w, state, slots, cu, activation=None)
    op = CausalConv1dUpdateOp()
    bank = torch.cat([state[:1] * 0, state]).cpu()
    outs = []
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        for t in range(lo, hi):
            out, bank = op.forward_fp32(
                x[t : t + 1].cpu(), bank, w.cpu(), (slots[seq : seq + 1] + 1).cpu(), activation=None
            )
            outs.append(out)
    assert torch.equal(_bits(y.cpu()), _bits(torch.cat(outs).to(y.dtype)))
    assert torch.equal(_bits(new_state.cpu()), _bits(bank[1:]))


@cuda
@pytest.mark.parametrize("splits", [[40], [17, 1, 1, 21], [1] * 6 + [34], [39, 1]])
def test_qwen4_width_prefill_then_decode_reproduces_one_call(splits):
    x, w, state, slots, _ = _case([40])
    y_full, s_full = _run(x, w, state, slots, torch.tensor([0, 40]))
    outs, bank, start = [], state, 0
    for n in splits:
        y, bank = _run(x[start : start + n], w, bank, slots, torch.tensor([0, n]))
        outs.append(y)
        start += n
    assert torch.equal(_bits(torch.cat(outs)), _bits(y_full))
    assert torch.equal(_bits(bank), _bits(s_full))


@cuda
def test_qwen4_width_batched_decode_equals_per_sequence_prefill():
    """Three sequences prefilled together, then decoded one token each per call."""
    prompt, steps = [9, 1, 30], 4
    x, w, state, slots, _ = _case([p + steps for p in prompt], blocks=4)
    starts = torch.tensor([0, *torch.tensor([p + steps for p in prompt]).cumsum(0).tolist()])
    ref = [
        _run(x[lo:hi], w, state, slots[i : i + 1], torch.tensor([0, hi - lo]))
        for i, (lo, hi) in enumerate(zip(starts.tolist(), starts.tolist()[1:]))
    ]
    pre = torch.cat([x[lo : lo + p] for lo, p in zip(starts.tolist(), prompt)])
    cu = torch.tensor([0, *torch.tensor(prompt).cumsum(0).tolist()])
    y_pre, bank = _run(pre, w, state, slots, cu)
    got = [[y_pre[a:b]] for a, b in zip(cu.tolist(), cu.tolist()[1:])]
    for k in range(steps):
        tok = torch.stack([x[lo + p + k] for lo, p in zip(starts.tolist(), prompt)])
        y_dec, bank = _run(tok, w, bank, slots, torch.arange(len(prompt) + 1))
        for i in range(len(prompt)):
            got[i].append(y_dec[i : i + 1])
    want_bank = state.clone()
    for i, (y_ref, s_ref) in enumerate(ref):
        assert torch.equal(_bits(torch.cat(got[i])), _bits(y_ref))
        want_bank[slots[i]] = s_ref[slots[i]]
    assert len(slots) < len(state)  # the whole bank is compared, unused slot included
    assert torch.equal(_bits(bank), _bits(want_bank))


@cuda
def test_qwen4_width_packing_and_slot_do_not_change_bits():
    x, w, state, _, _ = _case([70])
    alone, s_alone = _run(x, w, state, torch.tensor([2], device=DEV), torch.tensor([0, 70]))
    other = torch.randn(9, QWEN4.qkv_dim, device=DEV).to(x.dtype)
    tail = torch.randn(130, QWEN4.qkv_dim, device=DEV).to(x.dtype)
    bank = state.clone()
    bank[5] = state[2]
    y, s = _run(
        torch.cat([other, x, tail]),
        w,
        bank,
        torch.tensor([0, 5, 1], device=DEV),
        torch.tensor([0, 9, 79, 209]),
    )
    assert torch.equal(_bits(y[9:79]), _bits(alone))
    assert torch.equal(_bits(s[5]), _bits(s_alone[2]))


@cuda
@pytest.mark.parametrize("tp", TP_SIZES[1:])
def test_tp_channel_shard_equals_slice_of_full_conv(tp):
    """Each rank's conv on its flat_qkv_tp_index channels equals the full conv's channels."""
    x, w, state, slots, cu = _case([33, 1, 12])
    y, s = _run(x, w, state, slots, cu)
    for rank in range(tp):
        idx = flat_qkv_tp_index(QWEN4, rank, tp).to(DEV)
        y_r, s_r = _run(x[:, idx].contiguous(), w[idx], state[:, idx], slots, cu)
        assert torch.equal(_bits(y_r), _bits(y[:, idx]))
        assert torch.equal(_bits(s_r), _bits(s[:, idx]))


def _float64_conv(x, w, state, slots, cu):
    outs, finals = [], state.clone()
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:])):
        window = torch.cat([state[slots[seq]].T, x[lo:hi]])
        acc = sum(window[j : j + hi - lo] * w[:, j] for j in range(w.shape[1]))
        outs.append(acc * torch.sigmoid(acc))
        finals = finals.index_put((slots[seq : seq + 1],), window[hi - lo :].T[None])
    return torch.cat(outs), finals


def _rel(got, want):
    return float((got.double() - want).norm() / want.norm())


@cuda
@pytest.mark.parametrize(
    "dtype,channels,bound",
    [
        (torch.float32, QWEN4.local(8).qkv_dim, 1e-6),
        (torch.bfloat16, QWEN4.local(4).qkv_dim, 1e-2),
    ],
)
def test_qwen4_width_backward_matches_float64(dtype, channels, bound):
    x, w, state, slots, cu = _case([7, 0, 70], channels=channels, dtype=dtype)
    leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, state)]
    y, s = _run(*leaves, slots, cu)
    gy, gs = torch.randn_like(y), torch.randn_like(s)
    grads = torch.autograd.grad((y * gy).sum() + (s * gs).sum(), leaves)

    ref = [t.detach().double().requires_grad_(True) for t in (x, w, state)]
    y64, s64 = _float64_conv(*ref, slots, cu)
    want = torch.autograd.grad((y64 * gy.double()).sum() + (s64 * gs.double()).sum(), ref)
    for got, exp in zip(grads, want):
        assert got.dtype == dtype
        assert _rel(got, exp) < bound

    y2, s2 = _run(*leaves, slots, cu)
    again = torch.autograd.grad((y2 * gy).sum() + (s2 * gs).sum(), leaves)
    for first, second in zip(grads, again):
        assert torch.equal(_bits(first), _bits(second))  # run-to-run deterministic


@cuda
@pytest.mark.parametrize("tp", [2, 8])
def test_tp_channel_shard_backward_equals_slice_of_full_backward(tp):
    x, w, state, slots, cu = _case([40, 3])
    leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, state)]
    y, s = _run(*leaves, slots, cu)
    gy, gs = torch.randn_like(y), torch.randn_like(s)
    full = torch.autograd.grad((y * gy).sum() + (s * gs).sum(), leaves)
    for rank in range(tp):
        idx = flat_qkv_tp_index(QWEN4, rank, tp).to(DEV)
        part = [t[:, idx].contiguous() if i != 1 else t[idx] for i, t in enumerate((x, w, state))]
        part = [t.detach().clone().requires_grad_(True) for t in part]
        y_r, s_r = _run(*part, slots, cu)
        got = torch.autograd.grad((y_r * gy[:, idx]).sum() + (s_r * gs[:, idx]).sum(), part)
        assert torch.equal(_bits(got[0]), _bits(full[0][:, idx]))
        assert torch.equal(_bits(got[1]), _bits(full[1][idx]))
        assert torch.equal(_bits(got[2]), _bits(full[2][:, idx]))
