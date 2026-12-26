# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 25: GDN backward and state gradients on CUDA.

The independent reference is a plain per-token FP64 PyTorch recurrence that
autograd differentiates (it shares no code, no derivation and no kernel with the
Triton backward). Boundary tests cover sequence split points with state
handoff, zero-length sequences and unused slots, checkpoint-interval
independence, packing independence and run-to-run bit equality.
"""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import (
    causal_conv1d_sequence,
    gated_delta_rule_recurrent,
    gdn_gates,
    gdn_qk_l2norm,
)
from rl_engine.reference.linear_attn import gated_delta_rule_sequence
from rl_engine.reference.linear_attn.fp64_autograd import gated_delta_rule_fp64_autograd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
QWEN3_6 = (16, 32, 128, 128)
SMALL = (2, 4, 48, 40)  # K and V are not powers of two: masked K lanes and a V-tile tail
NAMES = ("dqkv", "da", "db", "dA_log", "ddt_bias", "dstate")
# FP32 kernels against the FP64 oracle: the worst error over these cases is 6.2e-7 on B200
# (2.7e-7 in the evidence case on B200 and H100), so this is about 8x the worst measured.
ORACLE_TOL = 5e-6


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _case(
    lengths,
    geom=QWEN3_6,
    blocks=None,
    dtype=torch.float32,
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
    # Loss weights exactly representable in the output / state dtypes.
    w_out = torch.randn(tokens, hv, v, generator=g).to(dtype)
    w_state = torch.randn(blocks, hv, v, k, generator=g).to(state_dtype)
    return (
        contract,
        [t.to(DEV) for t in (qkv, a, b, A_log, dt_bias, state, slots)] + [cu],
        (
            w_out.to(DEV),
            w_state.to(DEV),
        ),
    )


def _leaves(args):
    return [t.clone().requires_grad_(True) for t in args[:6]]


def _kernel_grads(contract, args, weights, interval=32):
    leaves = _leaves(args)
    out, bank = gated_delta_rule_recurrent(
        *leaves, *args[6:], contract=contract, checkpoint_interval=interval
    )
    loss = (out.double() * weights[0].double()).sum() + (bank.double() * weights[1].double()).sum()
    grads = torch.autograd.grad(loss, leaves)
    return grads, out.detach(), bank.detach()


def _fp64_oracle_grads(contract, args, weights):
    """Grads of the same loss through the FP64 autograd oracle (CPU, independent of kernels)."""
    leaves = [t.detach().cpu().double().requires_grad_(True) for t in args[:6]]
    out, bank = gated_delta_rule_fp64_autograd(*leaves, args[6].cpu(), args[7], contract=contract)
    loss = (out * weights[0].cpu().double()).sum() + (bank * weights[1].cpu().double()).sum()
    return torch.autograd.grad(loss, leaves), out, bank


def _agree(x, y, geom, label):
    """Bitwise at the Qwen3.6 geometry; FP32 round-off elsewhere.

    The replay kernel recomputes states with the forward's expression sequence. At
    K = V = 128 the compiler gives both kernels the same reduction layout, so the
    states, and everything derived from them, are bit-identical. For other widths
    (here K = 48 padded to 64) it may pick another layout, which moves the last bit
    of a state by about one ulp.
    """
    if geom == QWEN3_6:
        assert torch.equal(_bits(x), _bits(y)), label
    else:
        assert _rel(x, y) < 1e-6, (label, _rel(x, y))


def _rel(got, ref):
    got, ref = got.detach().cpu().double(), ref.detach().cpu().double()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


@pytest.mark.parametrize(
    ("geom", "lengths", "interval"),
    [
        (QWEN3_6, [37, 1, 20], 8),
        (QWEN3_6, [64], 32),
        (SMALL, [5, 0, 33, 2], 4),
        (SMALL, [7, 7], 64),
    ],
)
@pytest.mark.parametrize("l2norm", [True, False])
def test_gradients_match_fp64_autograd_oracle(geom, lengths, interval, l2norm):
    contract, args, weights = _case(lengths, geom=geom, l2norm=l2norm)
    got, out, bank = _kernel_grads(contract, args, weights, interval)
    ref, out_ref, bank_ref = _fp64_oracle_grads(contract, args, weights)
    assert _rel(out, out_ref) < 1e-5
    assert _rel(bank, bank_ref) < 1e-5
    for name, g, r in zip(NAMES, got, ref, strict=True):
        assert g.shape == r.shape and g.dtype == torch.float32, name
        assert _rel(g, r) < ORACLE_TOL, (name, _rel(g, r))


def test_gradients_match_cpu_reference_autograd():
    contract, args, weights = _case([9, 4], geom=SMALL)
    got, _, _ = _kernel_grads(contract, args, weights, 4)
    cpu = [t.detach().cpu().clone().requires_grad_(True) for t in args[:6]]
    out, bank = gated_delta_rule_sequence(*cpu, args[6].cpu(), args[7], contract=contract)
    loss = (out * weights[0].cpu()).sum() + (bank * weights[1].cpu()).sum()
    ref = torch.autograd.grad(loss, cpu)
    for name, g, r in zip(NAMES, got, ref, strict=True):
        assert _rel(g, r) < 5e-4, (name, _rel(g, r))


def test_bf16_inputs_and_params_match_oracle_to_rounding():
    contract, args, weights = _case(
        [11, 6], geom=SMALL, dtype=torch.bfloat16, param_dtype=torch.bfloat16
    )
    got, out, _ = _kernel_grads(contract, args, weights, 4)
    ref, _, _ = _fp64_oracle_grads(contract, args, weights)
    assert got[0].dtype == got[1].dtype == got[2].dtype == torch.bfloat16
    assert got[3].dtype == got[4].dtype == torch.bfloat16
    for name, g, r in zip(NAMES, got, ref, strict=True):
        assert _rel(g.float(), r) < (3e-2 if name in ("dA_log", "ddt_bias") else 1.5e-2), name


def test_bf16_state_is_straight_through():
    """BF16 state rounds every token forward; the gradient ignores that rounding."""
    contract, args, weights = _case([12, 9], geom=SMALL, state_dtype=torch.bfloat16)
    got, out, bank = _kernel_grads(contract, args, weights, 4)
    assert got[5].dtype == torch.bfloat16
    ref, _, _ = _fp64_oracle_grads(contract, args, weights)
    # The oracle keeps FP64 state, so only a coarse agreement is expected.
    for name, g, r in zip(NAMES, got, ref, strict=True):
        assert torch.isfinite(g).all(), name
        assert _rel(g.float(), r) < 0.15, (name, _rel(g.float(), r))


@pytest.mark.parametrize("geom", [QWEN3_6, SMALL])
def test_checkpoint_interval_does_not_change_a_bit(geom):
    contract, args, weights = _case([23, 1, 40], geom=geom)
    base, out0, bank0 = _kernel_grads(contract, args, weights, 32)
    for interval in (1, 3, 8, 64, 1000):
        got, out, bank = _kernel_grads(contract, args, weights, interval)
        assert torch.equal(_bits(out), _bits(out0))
        assert torch.equal(_bits(bank), _bits(bank0))
        for name, g, r in zip(NAMES, got, base, strict=True):
            _agree(g, r, geom, (interval, name))


def test_training_forward_is_the_inference_forward():
    contract, args, weights = _case([17, 5], state_dtype=torch.bfloat16)
    with torch.no_grad():
        out0, bank0 = gated_delta_rule_recurrent(*args, contract=contract)
    leaves = _leaves(args)
    out1, bank1 = gated_delta_rule_recurrent(*leaves, *args[6:], contract=contract)
    assert out1.requires_grad
    assert torch.equal(_bits(out0), _bits(out1.detach()))
    assert torch.equal(_bits(bank0), _bits(bank1.detach()))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_pass_reproduces_the_forward_states(state_dtype):
    """Every saved anchor equals the final state of the forward run on that prefix."""
    # imported here: the module imports Triton, which CPU-only CI runners do not have
    from rl_engine.backends.shared.triton.linear_attn.gated_delta_rule_backward import (
        launch_state_checkpoints,
    )

    contract, args, _ = _case([21, 6], state_dtype=state_dtype)
    qkv, a, b, A_log, dt_bias, state, slots, cu = args
    interval = 4
    cu_dev = torch.tensor(cu.tolist(), dtype=torch.int64, device=DEV)
    ckpt, starts, final = launch_state_checkpoints(
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        slots,
        cu_dev,
        tuple(cu.tolist()),
        num_k_heads=contract.num_k_heads,
        use_qk_l2norm=True,
        interval=interval,
    )
    with torch.no_grad():
        _, bank = gated_delta_rule_recurrent(*args, contract=contract)
    assert torch.equal(_bits(final), _bits(bank))
    for seq, (lo, hi) in enumerate(zip(cu.tolist(), cu.tolist()[1:], strict=False)):
        for j in range(-(-(hi - lo) // interval)):
            n = j * interval
            slot = int(slots[seq])
            if n == 0:
                expect = state[slot]
            else:
                sl = slice(lo, lo + n)
                with torch.no_grad():
                    _, prefix = gated_delta_rule_recurrent(
                        qkv[sl],
                        a[sl],
                        b[sl],
                        A_log,
                        dt_bias,
                        state,
                        slots[seq : seq + 1],
                        torch.tensor([0, n]),
                        contract=contract,
                    )
                expect = prefix[slot]
            got = ckpt[int(starts[seq]) + j]
            assert torch.equal(_bits(got), _bits(expect.float())), (seq, j)


def test_run_to_run_bit_equality():
    contract, args, weights = _case([31, 12, 3], geom=QWEN3_6)
    first, _, _ = _kernel_grads(contract, args, weights, 8)
    for _ in range(4):
        again, _, _ = _kernel_grads(contract, args, weights, 8)
        for name, g, r in zip(NAMES, again, first, strict=True):
            assert torch.equal(_bits(g), _bits(r)), name


def test_sequence_gradients_do_not_depend_on_packing():
    """A sequence's input and state gradients are the same alone or packed with others."""
    contract, args, weights = _case([14, 9, 21])
    packed, _, _ = _kernel_grads(contract, args, weights, 4)
    qkv, a, b, A_log, dt_bias, state, slots, cu = args
    w_out, w_state = weights
    lo, hi = 14, 23  # the middle sequence
    solo_args = [qkv[lo:hi], a[lo:hi], b[lo:hi], A_log, dt_bias, state, slots[1:2]]
    solo_args += [torch.tensor([0, hi - lo])]
    keep = torch.zeros_like(w_state)
    keep[slots[1]] = w_state[slots[1]]
    solo, _, _ = _kernel_grads(contract, solo_args, (w_out[lo:hi], keep), 4)
    for name, i in (("dqkv", 0), ("da", 1), ("db", 2)):
        assert torch.equal(_bits(packed[i][lo:hi]), _bits(solo[i])), name
    slot = int(slots[1])
    assert torch.equal(_bits(packed[5][slot]), _bits(solo[5][slot]))


@pytest.mark.parametrize("geom", [QWEN3_6, SMALL])
@pytest.mark.parametrize("splits", [[1, 20], [7, 13], [10, 1, 9], [1] * 6])
def test_split_calls_with_state_handoff_reproduce_the_unsplit_gradients(splits, geom):
    """Chain calls through the returned bank; a loss on every output and the last state."""
    n = sum(splits)
    contract, args, weights = _case([n], geom=geom)
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    w_out, w_state = weights
    whole, out_whole, bank_whole = _kernel_grads(contract, args, weights, 4)

    leaves = _leaves(args)
    bank, pos, outs = leaves[5], 0, []
    for m in splits:
        sl = slice(pos, pos + m)
        o, bank = gated_delta_rule_recurrent(
            leaves[0][sl],
            leaves[1][sl],
            leaves[2][sl],
            leaves[3],
            leaves[4],
            bank,
            slots,
            torch.tensor([0, m]),
            contract=contract,
            checkpoint_interval=3,
        )
        outs.append(o)
        pos += m
    out = torch.cat(outs)
    loss = (out.double() * w_out.double()).sum() + (bank.double() * w_state.double()).sum()
    split = torch.autograd.grad(loss, leaves)
    assert torch.equal(_bits(out), _bits(out_whole))
    assert torch.equal(_bits(bank.detach()), _bits(bank_whole))
    for name, i in (("dqkv", 0), ("da", 1), ("db", 2), ("dstate", 5)):
        _agree(split[i], whole[i], geom, (splits, name))
    # Parameter gradients sum over tokens in a different association: FP32 round-off only.
    for i in (3, 4):
        assert _rel(split[i], whole[i]) < 1e-5


def test_empty_sequences_and_unused_slots_pass_the_state_gradient_through():
    contract, args, weights = _case([6, 0, 4, 0], geom=SMALL, blocks=9)
    got, _, _ = _kernel_grads(contract, args, weights, 4)
    slots = args[6]
    w_state = weights[1]
    for seq in (1, 3):  # zero-length: the final state is the initial state
        assert torch.equal(got[5][slots[seq]], w_state[slots[seq]])
    unused = [s for s in range(9) if s not in slots.tolist()]
    assert unused
    for s in unused:
        assert torch.equal(got[5][s], w_state[s])
    ref, _, _ = _fp64_oracle_grads(contract, args, weights)
    assert _rel(got[5], ref[5]) < ORACLE_TOL


def test_zero_token_call_returns_zero_gradients():
    contract, args, weights = _case([0, 0], geom=SMALL)
    got, out, bank = _kernel_grads(contract, args, weights, 4)
    assert out.shape[0] == 0
    assert torch.equal(got[5], weights[1])
    for i in (0, 1, 2, 3, 4):
        assert not got[i].any()


def test_nonfinite_free_on_extreme_gates():
    contract, args, weights = _case([16], geom=SMALL)
    args[1] = args[1] * 40  # a: softplus past the identity threshold and deep negative
    args[2] = args[2] * 40  # b: saturated sigmoid
    got, _, _ = _kernel_grads(contract, args, weights, 4)
    ref, _, _ = _fp64_oracle_grads(contract, args, weights)
    for name, g, r in zip(NAMES, got, ref, strict=True):
        assert torch.isfinite(g).all(), name
        assert _rel(g, r) < 5e-4, (name, _rel(g, r))


def test_standalone_gate_and_l2norm_gradients():
    g = torch.Generator().manual_seed(3)
    tokens, hv = 301, 32
    a = (torch.randn(tokens, hv, generator=g) * 6).to(DEV).requires_grad_(True)
    b = (torch.randn(tokens, hv, generator=g) * 3).to(DEV).requires_grad_(True)
    A_log = torch.empty(hv).uniform_(0, 2.7, generator=g).to(DEV).requires_grad_(True)
    dt_bias = torch.randn(hv, generator=g).to(DEV).requires_grad_(True)
    wg = torch.randn(tokens, hv, generator=g).to(DEV)
    wb = torch.randn(tokens, hv, generator=g).to(DEV)
    gate, beta = gdn_gates(a, b, A_log, dt_bias)
    got = torch.autograd.grad((gate * wg).sum() + (beta * wb).sum(), [a, b, A_log, dt_bias])
    leaf = [t.detach().cpu().double().requires_grad_(True) for t in (a, b, A_log, dt_bias)]
    x = leaf[0] + leaf[3]
    softplus = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
    loss = ((-torch.exp(leaf[2]) * softplus) * wg.cpu().double()).sum()
    loss = loss + (torch.sigmoid(leaf[1]) * wb.cpu().double()).sum()
    ref = torch.autograd.grad(loss, leaf)
    for name, gr, rf in zip(("da", "db", "dA_log", "ddt_bias"), got, ref, strict=True):
        assert _rel(gr, rf) < 2e-5, (name, _rel(gr, rf))
    again = torch.autograd.grad(
        (gdn_gates(a, b, A_log, dt_bias)[0] * wg).sum()
        + (gdn_gates(a, b, A_log, dt_bias)[1] * wb).sum(),
        [a, b, A_log, dt_bias],
    )
    for u, v in zip(got, again, strict=True):
        assert torch.equal(u, v)

    x = torch.randn(7, 3, 128, generator=g).to(DEV).requires_grad_(True)
    w = torch.randn(7, 3, 128, generator=g).to(DEV)
    (dx,) = torch.autograd.grad((gdn_qk_l2norm(x) * w).sum(), [x])
    xr = x.detach().cpu().double().requires_grad_(True)
    yr = xr / torch.sqrt((xr * xr).sum(-1, keepdim=True) + 1e-6)
    (dr,) = torch.autograd.grad((yr * w.cpu().double()).sum(), [xr])
    assert _rel(dx, dr) < 2e-5


def test_conv_gates_recurrence_chain_matches_fp64_oracle():
    """Task 21+22+23+25 together: conv(+SiLU) -> q|k|v -> gated recurrence, one loss."""
    h, hv, kd, vd = SMALL
    width = 2 * h * kd + hv * vd
    g = torch.Generator().manual_seed(11)
    lengths = [9, 14]
    tokens = sum(lengths)
    contract = GDNContract(h, hv, kd, vd, scale=kd**-0.5)
    x = torch.randn(tokens, width, generator=g)
    w = torch.randn(width, 4, generator=g) * 0.5
    bias = torch.randn(width, generator=g) * 0.1
    conv_state = torch.randn(4, width, 3, generator=g)
    a = torch.randn(tokens, hv, generator=g)
    b = torch.randn(tokens, hv, generator=g)
    A_log = torch.empty(hv).uniform_(0, 2.7, generator=g)
    dt_bias = torch.randn(hv, generator=g)
    state = torch.randn(4, hv, vd, kd, generator=g) * 0.1
    slots = torch.tensor([2, 0])
    cu = torch.tensor([0, 9, 23])
    wo = torch.randn(tokens, hv, vd, generator=g)
    ws = torch.randn(4, hv, vd, kd, generator=g)
    wc = torch.randn(4, width, 3, generator=g)
    names = ("dx", "dw", "dbias", "dconv_state", "da", "db", "dA_log", "ddt", "dstate")

    leaves = [
        t.to(DEV).requires_grad_(True)
        for t in (x, w, bias, conv_state, a, b, A_log, dt_bias, state)
    ]
    y, new_conv = causal_conv1d_sequence(
        leaves[0], leaves[1], leaves[3], slots.to(DEV), cu, bias=leaves[2]
    )
    out, bank = gated_delta_rule_recurrent(
        y,
        leaves[4],
        leaves[5],
        leaves[6],
        leaves[7],
        leaves[8],
        slots.to(DEV),
        cu,
        contract=contract,
    )
    loss = (out * wo.to(DEV)).sum() + (bank * ws.to(DEV)).sum() + (new_conv * wc.to(DEV)).sum()
    got = torch.autograd.grad(loss, leaves)

    ref_leaves = [
        t.double().requires_grad_(True)
        for t in (x, w, bias, conv_state, a, b, A_log, dt_bias, state)
    ]
    rx, rw, rb, rcs, ra, rbb, rA, rdt, rst = ref_leaves
    ys, conv_bank = [], list(rcs.unbind(0))
    for seq in range(2):
        lo, hi = cu[seq].item(), cu[seq + 1].item()
        slot = int(slots[seq])
        window = torch.cat([conv_bank[slot].T, rx[lo:hi]])
        acc = sum(window[j : j + hi - lo] * rw[:, j] for j in range(4)) + rb
        ys.append(acc * torch.sigmoid(acc))
        conv_bank[slot] = window[-3:].T
    yq = torch.cat(ys)
    out_r, bank_r = gated_delta_rule_fp64_autograd(
        yq, ra, rbb, rA, rdt, rst, slots, cu, contract=contract
    )
    loss_r = (out_r * wo.double()).sum() + (bank_r * ws.double()).sum()
    loss_r = loss_r + (torch.stack(conv_bank) * wc.double()).sum()
    ref = torch.autograd.grad(loss_r, ref_leaves)
    for name, gr, rf in zip(names, got, ref, strict=True):
        assert _rel(gr, rf) < 5e-4, (name, _rel(gr, rf))


def test_invalid_checkpoint_interval_is_rejected():
    contract, args, _ = _case([4], geom=SMALL)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            gated_delta_rule_recurrent(*args, contract=contract, checkpoint_interval=bad)


@pytest.mark.parametrize("geom", [QWEN3_6, SMALL])
def test_input_layout_does_not_change_a_bit(geom):
    """Padded rows (``big[:, :width]``, odd stride) and 4-byte offset pointers.

    Neither may move a bit of the outputs or gradients, nor make them depend on the
    checkpoint interval, and no store may land outside its gradient tensor.
    """
    contract, args, weights = _case([11, 0, 6], geom=geom)

    def check(leaves, views, interval, pick):
        out, bank = gated_delta_rule_recurrent(
            *views, *args[6:], contract=contract, checkpoint_interval=interval
        )
        loss = (out.double() * weights[0].double()).sum()
        loss = loss + (bank.double() * weights[1].double()).sum()
        got = [pick(i, g) for i, g in enumerate(torch.autograd.grad(loss, leaves))]
        assert torch.equal(_bits(out), _bits(out_want))
        assert torch.equal(_bits(bank), _bits(bank_want))
        for name, g, w in zip(NAMES, got, want, strict=True):
            assert torch.equal(_bits(g), _bits(w)), (name, interval)

    def unpad(i, g):
        if i >= 3:
            return g
        assert not g[:, want[i].shape[1] :].any()
        return g[:, : want[i].shape[1]]

    # Against the dense call at the same interval: across intervals the bits only
    # agree at the Qwen3.6 geometry (checked by the checkpoint-interval test).
    for interval in (4, 32):
        want, out_want, bank_want = _kernel_grads(contract, args, weights, interval)
        padded = [F.pad(t, (0, 9)).requires_grad_(True) for t in args[:3]]
        rest = [t.clone().requires_grad_(True) for t in args[3:6]]
        views = [p[:, : t.shape[1]] for p, t in zip(padded, args[:3], strict=True)]
        check(padded + rest, views + rest, interval, unpad)

        for moved in (0, 5):  # mixed_qkv, state
            leaves = _leaves(args)
            leaves[moved] = F.pad(args[moved].flatten(), (1, 0)).requires_grad_(True)
            views = list(leaves)
            views[moved] = leaves[moved][1:].view(args[moved].shape)
            check(
                leaves,
                views,
                interval,
                lambda i, g, m=moved: g[1:].view(args[m].shape) if i == m else g,
            )


@pytest.mark.parametrize("step", [1, 2])
def test_standalone_gate_gradients_of_strided_inputs(step):
    """``base[:, :HV]`` (padded rows) and ``base[:, ::2]`` (strided heads)."""
    g = torch.Generator().manual_seed(4)
    tokens, hv = 133, 8
    base = [torch.randn(tokens, 2 * hv, generator=g).to(DEV).requires_grad_(True) for _ in "ab"]
    cols = slice(0, hv) if step == 1 else slice(0, None, step)
    A_log = torch.empty(hv).uniform_(0, 2.7, generator=g).to(DEV)
    dt_bias = torch.randn(hv, generator=g).to(DEV)
    w = torch.randn(2, tokens, hv, generator=g).to(DEV)

    def grads(a, b, leaves):
        gate, beta = gdn_gates(a, b, A_log, dt_bias)
        return torch.autograd.grad((gate * w[0]).sum() + (beta * w[1]).sum(), leaves)

    got = grads(base[0][:, cols], base[1][:, cols], base)
    dense = [t.detach()[:, cols].contiguous().requires_grad_(True) for t in base]
    want = grads(*dense, dense)
    for full, ref in zip(got, want, strict=True):
        assert torch.equal(full[:, cols], ref)
        assert full.abs().sum() == full[:, cols].abs().sum()


def test_huge_checkpoint_interval_is_one_anchor_per_sequence():
    contract, args, weights = _case([40, 3])
    want, _, _ = _kernel_grads(contract, args, weights, 32)
    for interval in (2**31, 2**63 - 1, 2**70):
        got, _, _ = _kernel_grads(contract, args, weights, interval)
        for name, g, w in zip(NAMES, got, want, strict=True):
            assert torch.equal(_bits(g), _bits(w)), (name, interval)


def test_l2norm_backward_survives_a_norm_whose_cube_overflows():
    g = torch.Generator().manual_seed(6)
    x = (torch.randn(5, 128, generator=g) * 1e13).to(DEV).requires_grad_(True)
    w = (torch.randn(5, 128, generator=g) * 1e13).to(DEV)
    (dx,) = torch.autograd.grad((gdn_qk_l2norm(x) * w).sum(), [x])
    xr = x.detach().cpu().double().requires_grad_(True)
    yr = xr / torch.sqrt((xr * xr).sum(-1, keepdim=True) + 1e-6)
    (dr,) = torch.autograd.grad((yr * w.cpu().double()).sum(), [xr])
    assert _rel(dx, dr) < 2e-5

    # The same formula in the recurrence's Q/K reduction.
    contract, args, weights = _case([9], geom=SMALL)
    h, _, k, _ = SMALL
    args[0][:, : 2 * h * k] *= 1e13
    got, _, _ = _kernel_grads(contract, args, weights, 4)
    ref, _, _ = _fp64_oracle_grads(contract, args, weights)
    assert _rel(got[0][:, : 2 * h * k], ref[0][:, : 2 * h * k]) < 1e-4


def test_a_loss_on_one_output_is_enough():
    """Autograd fills the unused output's gradient with zeros before ``backward``."""
    contract, args, weights = _case([12, 5], geom=SMALL)
    for used in (0, 1):
        leaves = _leaves(args)
        outputs = gated_delta_rule_recurrent(*leaves, *args[6:], contract=contract)
        one = torch.autograd.grad((outputs[used] * weights[used]).sum(), leaves)
        only = [w if i == used else torch.zeros_like(w) for i, w in enumerate(weights)]
        both, _, _ = _kernel_grads(contract, args, only)
        for name, g, w in zip(NAMES, one, both, strict=True):
            _agree(g, w, SMALL, name)

    a, b = (args[i].clone().requires_grad_(True) for i in (1, 2))
    gate, beta = gdn_gates(a, b, args[3], args[4])
    (da, db) = torch.autograd.grad(gate.sum(), [a, b])
    assert da.any() and not db.any()


def test_fp64_oracle_gradients_stay_finite_past_the_softplus_threshold():
    contract, args, weights = _case([3], geom=SMALL)
    args[1] = torch.full_like(args[1], 1000.0)
    ref, _, _ = _fp64_oracle_grads(contract, args, weights)
    for name, g in zip(NAMES, ref, strict=True):
        assert torch.isfinite(g).all(), name


def test_backward_with_more_sequence_heads_than_a_cuda_grid_y_axis():
    """2,048 sequences x 32 heads = 65,536 programs, one past CUDA's y/z grid limit."""
    contract, args, weights = _case([1] * 2048, geom=(16, 32, 8, 8), blocks=2048)
    got, _, _ = _kernel_grads(contract, args, weights)
    qkv, a, b, A_log, dt_bias, state, slots, _ = args
    last = [qkv[-1:], a[-1:], b[-1:], A_log, dt_bias, state, slots[-1:], torch.tensor([0, 1])]
    keep = torch.zeros_like(weights[1])
    keep[slots[-1]] = weights[1][slots[-1]]
    alone, _, _ = _kernel_grads(contract, last, (weights[0][-1:], keep))
    for i in range(3):
        assert torch.equal(_bits(got[i][-1:]), _bits(alone[i])), NAMES[i]
    assert torch.equal(_bits(got[5][slots[-1]]), _bits(alone[5][slots[-1]]))


def test_backward_with_strided_slot_indices_equals_dense_indices():
    contract, args, weights = _case([3, 5], geom=SMALL, blocks=4)
    dense = torch.tensor([0, 1], device=DEV)
    strided = torch.tensor([0, 2, 1, 2], device=DEV)[::2]  # logical [0, 1], stride 2
    want, _, _ = _kernel_grads(contract, [*args[:6], dense, args[7]], weights)
    got, _, _ = _kernel_grads(contract, [*args[:6], strided, args[7]], weights)
    for name, g, w in zip(NAMES, got, want, strict=True):
        assert torch.equal(_bits(g), _bits(w)), name


def _offset(t):
    """The same values behind a pointer 4 bytes off 16-byte alignment."""
    return F.pad(t.flatten(), (1, 0))[1:].view(t.shape)


def _padded_row(t):
    """A one-row tensor whose first stride is not its row size (still ``is_contiguous``)."""
    row = t[0].numel()
    base = F.pad(t.flatten(), (0, 9))
    return torch.as_strided(base, t.shape, (row + 9, *t.stride()[1:]))


def test_one_row_padded_views_do_not_change_a_bit():
    """One token, one slot: ``contiguous()`` keeps such a stride, the kernels must not see it."""
    contract, args, weights = _case([1], blocks=1)
    want, out_want, bank_want = _kernel_grads(contract, args, weights)
    for moved in (0, 5):  # mixed_qkv, state
        leaves = _leaves(args)
        views = list(leaves)
        views[moved] = _padded_row(leaves[moved])
        assert views[moved].stride(0) != views[moved][0].numel()
        out, bank = gated_delta_rule_recurrent(*views, *args[6:], contract=contract)
        loss = (out.double() * weights[0].double()).sum()
        loss = loss + (bank.double() * weights[1].double()).sum()
        got = torch.autograd.grad(loss, leaves)
        assert torch.equal(_bits(out), _bits(out_want)), moved
        assert torch.equal(_bits(bank), _bits(bank_want)), moved
        for name, g, w in zip(NAMES, got, want, strict=True):
            assert torch.equal(_bits(g.contiguous()), _bits(w)), (moved, name)


def test_layout_of_the_incoming_gradients_does_not_change_a_bit():
    contract, args, weights = _case([11, 0, 6])
    leaves = _leaves(args)
    outputs = gated_delta_rule_recurrent(*leaves, *args[6:], contract=contract)
    grads = [w.to(o.dtype) for w, o in zip(weights, outputs, strict=True)]
    want = torch.autograd.grad(outputs, leaves, grad_outputs=grads, retain_graph=True)
    for moved in (0, 1):  # dout, dstate
        views = list(grads)
        views[moved] = _offset(grads[moved])
        got = torch.autograd.grad(outputs, leaves, grad_outputs=views, retain_graph=True)
        for name, g, w in zip(NAMES, got, want, strict=True):
            assert torch.equal(_bits(g), _bits(w)), (moved, name)


def test_replay_scratch_is_bounded_and_the_grouping_does_not_change_a_bit(monkeypatch):
    from rl_engine.backends.shared.triton.linear_attn import gated_delta_rule_backward as bwd

    # 2,048 sequences of 32+ tokens at the Qwen3.6 geometry: 128 GiB if held at once.
    group = bwd.replay_sequences_per_launch(2048, 32, 4, 32, 32, 128)
    assert 1 <= group < 2048
    assert group * 4 * 32 * 32 * 32 * 128 * 4 <= bwd.REPLAY_BUDGET_BYTES

    contract, args, weights = _case([40, 3, 17, 1, 33])
    want, _, _ = _kernel_grads(contract, args, weights, 8)
    for budget in (1, 2 << 20):  # one sequence per launch, then two or three
        monkeypatch.setattr(bwd, "REPLAY_BUDGET_BYTES", budget)
        got, _, _ = _kernel_grads(contract, args, weights, 8)
        for name, g, w in zip(NAMES, got, want, strict=True):
            assert torch.equal(_bits(g), _bits(w)), (budget, name)


@pytest.mark.parametrize("kind", ["offset", "padded"])
@pytest.mark.parametrize("moved", [1, 2, 3, 4], ids=["a", "b", "A_log", "dt_bias"])
def test_gate_operand_layout_does_not_change_a_bit(moved, kind):
    contract, args, weights = _case([11, 0, 6])
    if kind == "padded" and args[moved].ndim != 2:
        pytest.skip("a vector has no row stride")
    want, out_want, bank_want = _kernel_grads(contract, args, weights, 4)
    leaves = _leaves(args)
    if kind == "offset":
        base = F.pad(args[moved].flatten(), (1, 0)).requires_grad_(True)
        view = base[1:].view(args[moved].shape)
        back = lambda g: g[1:].view(args[moved].shape)  # noqa: E731
    else:
        base = F.pad(args[moved], (0, 9)).requires_grad_(True)
        view = base[:, : args[moved].shape[1]]
        back = lambda g: g[:, : args[moved].shape[1]]  # noqa: E731
    leaves[moved], views = base, list(leaves)
    views[moved] = view
    out, bank = gated_delta_rule_recurrent(
        *views, *args[6:], contract=contract, checkpoint_interval=4
    )
    loss = (out.double() * weights[0].double()).sum()
    loss = loss + (bank.double() * weights[1].double()).sum()
    got = [back(g) if i == moved else g for i, g in enumerate(torch.autograd.grad(loss, leaves))]
    assert torch.equal(_bits(out), _bits(out_want))
    assert torch.equal(_bits(bank), _bits(bank_want))
    for name, g, w in zip(NAMES, got, want, strict=True):
        assert torch.equal(_bits(g), _bits(w)), name


def test_fp64_oracle_accepts_an_empty_state_bank():
    contract, args, _ = _case([3], geom=SMALL)
    empty = args[5][:0]
    slots = torch.zeros(0, dtype=torch.int64)
    out, bank = gated_delta_rule_fp64_autograd(
        args[0][:0], args[1][:0], args[2][:0], args[3], args[4], empty, slots,
        torch.tensor([0]), contract=contract,
    )  # fmt: skip
    assert out.shape == (0, SMALL[1], SMALL[3]) and bank.shape == empty.shape
