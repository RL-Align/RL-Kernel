# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 21: the Triton L2 and recurrence backward reduce in the declared order.

The references are written here in plain PyTorch, one FP32 operation at a time, in the order of
``gdn_backward.cu`` (32-lane left fold, xor butterfly) and ``gdn_recurrence_backward.cu`` (ascending
left folds over the key columns and over the value rows). The Triton bits must equal the reference
and the CUDA operators, and must not depend on the warp count. ``tl.exp`` is not ``expf``, so the
recurrence is compared at decays where both give the same bits; the fraction of equal bits at random
decays is reported (lines starting with ``[``, run with ``-s``).
"""

import numpy as np
import pytest
import torch
from test_gdn_backward_conv_gates import SCALE, _gate_inputs
from test_gdn_backward_recurrence import HV, NAMES, H, K, _bits, _cu, _make, _same
from test_gdn_recurrence_token_serial import _fold

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

triton = pytest.importorskip("triton")
import triton.language as tl  # noqa: E402

from rl_engine.backends.cuda.linear_attn.backward import (  # noqa: E402
    gdn_gates_l2norm_backward_cuda,
    gdn_recurrence_backward_cuda,
)
from rl_engine.backends.cuda.linear_attn.recurrence import (  # noqa: E402
    gdn_recurrence_with_checkpoints_cuda,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE  # noqa: E402
from rl_engine.backends.shared.triton.linear_attn import backward as triton_backward  # noqa: E402
from rl_engine.backends.shared.triton.linear_attn.recurrence import (  # noqa: E402
    gdn_recurrence_with_checkpoints_triton,
)

DEV = "cuda"
HAS_CUDA_OPS = _EXT_AVAILABLE and hasattr(_C, "gdn_recurrence_backward")


class _WithWarps:
    """A Triton kernel that ignores the ``num_warps`` of its caller."""

    def __init__(self, kernel, num_warps):
        self.kernel, self.num_warps = kernel, num_warps

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs["num_warps"] = self.num_warps
            return self.kernel[grid](*args, **kwargs)

        return launch


def _equal_fraction(a, b):
    return float((_bits(a) == _bits(b)).float().mean())


# ---- L2 norm ---------------------------------------------------------------------------


def _l2_inputs(tokens, head_dim, dtype, heads=2, hv=4):
    g = torch.Generator().manual_seed(head_dim)
    qkv = (torch.randn(tokens, (2 * heads + hv) * head_dim, generator=g) * 3).to(dtype)
    a, b, dg, dbeta = (torch.randn(tokens, hv, generator=g) for _ in range(4))
    A_log, dt = torch.randn(hv, generator=g), torch.randn(hv, generator=g)
    dq, dk = (torch.randn(tokens, heads, head_dim, generator=g) for _ in range(2))
    args = (qkv, a.to(dtype), b.to(dtype), A_log, dt, dq, dk, dg, dbeta)
    kw = {"num_k_heads": heads, "head_dim": head_dim, "scale": head_dim**-0.5}
    return tuple(t.to(DEV) for t in args), kw


def _l2_reference(args, kw, normalize, fold=_fold):
    qkv, dq, dk = args[0].cpu(), args[5].cpu(), args[6].cpu()
    heads, dim = kw["num_k_heads"], kw["head_dim"]
    x = qkv[:, : 2 * heads * dim].float().view(-1, 2 * heads, dim)
    dy = torch.cat((dq * torch.tensor(kw["scale"], dtype=torch.float32), dk), dim=1)
    if normalize:
        n = fold(x * x) + torch.tensor(1e-6, dtype=torch.float32)
        n = torch.from_numpy(np.sqrt(n.numpy()))  # torch's CPU sqrt is not correctly rounded
        coeff = fold(dy * x) / ((n * n) * n)
        dy = dy / n[..., None] - x * coeff[..., None]
    return dy.reshape(x.shape[0], -1).to(qkv.dtype)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
def test_l2_backward_bits_equal_the_reference_and_cuda(head_dim, dtype, normalize):
    args, kw = _l2_inputs(33, head_dim, dtype)
    got = triton_backward.gdn_gates_l2norm_backward_triton(*args, **kw, use_qk_l2norm=normalize)[0]
    want = _l2_reference(args, kw, normalize)
    assert _same(got[:, : want.shape[1]].cpu(), want)
    if HAS_CUDA_OPS:
        cuda = gdn_gates_l2norm_backward_cuda(*args, **kw, use_qk_l2norm=normalize)[0]
        assert _same(got, cuda)


def test_l2_reference_is_sensitive_to_the_order():
    """The inputs above tell the declared order from a plain left fold."""
    args, kw = _l2_inputs(33, 128, torch.float32)

    def left_fold(x):
        total = x[..., 0]
        for i in range(1, x.shape[-1]):
            total = total + x[..., i]
        return total

    assert not _same(_l2_reference(args, kw, True), _l2_reference(args, kw, True, left_fold))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_l2_backward_bits_do_not_depend_on_the_warp_count(dtype, monkeypatch):
    args = _gate_inputs(130, dtype)
    kw = {"num_k_heads": H, "head_dim": K, "scale": SCALE}
    want = triton_backward.gdn_gates_l2norm_backward_triton(*args, **kw)
    kernel = triton_backward._l2_backward_kernel
    for warps in (1, 2, 4, 8):
        monkeypatch.setattr(triton_backward, "_l2_backward_kernel", _WithWarps(kernel, warps))
        got = triton_backward.gdn_gates_l2norm_backward_triton(*args, **kw)
        assert _same(got[0], want[0]), warps


# ---- recurrence -------------------------------------------------------------------------


@triton.jit
def _exp_kernel(X, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + i, tl.exp(tl.load(X + i, mask=i < N, other=0.0)), mask=i < N)


def _decays_with_one_exp(shape, seed=0):
    """Random ``g`` in (-0.3, 0) for which ``tl.exp`` and ``expf`` give the same bits."""
    x = -torch.rand(1 << 16, generator=torch.Generator().manual_seed(seed)).to(DEV) * 0.3
    y = torch.empty_like(x)
    _exp_kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), BLOCK=256)
    x = x[_bits(y) == _bits(torch.exp(x))]
    count = torch.Size(shape).numel()
    assert x.numel() >= count
    return x[:count].reshape(shape).contiguous()


def _recurrence_inputs(lengths, slots, dim, state_dtype, heads, hv, seed=0):
    g_ = torch.Generator().manual_seed(seed)
    t, bank = sum(lengths), max(slots) + 2

    def rand(*shape):
        return torch.randn(*shape, generator=g_).to(DEV)

    q, k = rand(t, heads, dim) * dim**-0.5, rand(t, heads, dim) * dim**-0.5
    v, dout = rand(t, hv, dim), rand(t, hv, dim)
    beta = torch.rand(t, hv, generator=g_).to(DEV)
    state = (rand(bank, hv, dim, dim) * 0.2).to(state_dtype)
    dnew = rand(bank, hv, dim, dim) * 0.1
    slot_t = torch.tensor(slots).to(DEV)
    return [q, k, v, torch.zeros_like(beta), beta, state, _cu(*lengths), slot_t, dout, dnew]


def _grads(args, interval, family="triton"):
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    forward, backward = {
        "triton": (
            gdn_recurrence_with_checkpoints_triton,
            triton_backward.gdn_recurrence_backward_triton,
        ),
        "cuda": (gdn_recurrence_with_checkpoints_cuda, gdn_recurrence_backward_cuda),
    }[family]
    ckpt = forward(q, k, v, g, beta, state, cu, slots, interval=interval, out_fp32=True)[2]
    return backward(q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew)


def _ascending(x, axis):
    parts = x.unbind(axis)
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _blocks_of_16(x, axis):  # the row fold of the port before it followed the declared order
    return _ascending(
        torch.stack([_ascending(p, axis) for p in x.split(16, dim=axis)], dim=axis), axis
    )


def _reference(args, row_fold=_ascending):
    """The recurrence backward in the declared order, one FP32 operation per tensor operation."""
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    (tokens, heads, dim), hv = q.shape, v.shape[1]
    head_of = torch.arange(hv, device=q.device) // (hv // heads)
    dq_hv, dk_hv = torch.zeros(tokens, hv, dim, device=DEV), torch.zeros(
        tokens, hv, dim, device=DEV
    )
    dv, dg, dbeta = torch.zeros_like(v), torch.zeros_like(g), torch.zeros_like(beta)
    dstate = dnew.clone()
    bounds = cu.tolist()
    for i, slot in enumerate(slots.tolist()):
        saved, S = [], state[slot].float()
        for t in range(bounds[i], bounds[i + 1]):
            kt = k[t][head_of][:, None, :]
            D = S * torch.exp(g[t])[:, None, None]
            va = v[t] - _fold(D * kt)
            delta = va * beta[t][:, None]
            U = D + delta[..., None] * kt
            saved.append((S, D, va, delta[..., None], U))
            S = U.to(state.dtype).float()
        dS = dnew[slot]
        for t in reversed(range(bounds[i], bounds[i + 1])):
            S, D, va, delta, U = saved[t - bounds[i]]
            kt, qt = k[t][head_of][:, None, :], q[t][head_of][:, None, :]
            dO, decay = dout[t][..., None], torch.exp(g[t])
            dU = dS + dO * qt
            ddelta = _ascending(dU * kt, 2)
            dv[t] = ddelta * beta[t][:, None]
            da = -dv[t][..., None]
            dD = dU + da * kt
            dg[t] = row_fold(_ascending(dD * S, 2), 1) * decay
            dbeta[t] = row_fold(ddelta * va, 1)
            dq_hv[t] = row_fold(dO * U, 1)
            dk_hv[t] = row_fold(dU * delta + da * D, 1)
            dS = dD * decay[:, None, None]
        dstate[slot] = dS

    def group(x):
        return _ascending(x.view(tokens, heads, hv // heads, dim), 2)

    return group(dq_hv), group(dk_hv), dv, dg, dbeta, dstate.to(state.dtype)


def _assert_same(got, want, what=""):
    for name, a, b in zip(NAMES, got, want, strict=True):
        assert _same(a, b), (name, what, _equal_fraction(a, b))


@pytest.mark.parametrize("dim", [32, 64, 128, 256])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decay", ["one", "random"])
def test_recurrence_backward_bits_equal_the_reference(decay, state_dtype, dim):
    args = _recurrence_inputs([5, 0, 9], [2, 1, 0], dim, state_dtype, heads=2, hv=4)
    if decay == "random":
        args[3] = _decays_with_one_exp(args[3].shape)
    _assert_same(_grads(args, 4), _reference(args))


def test_recurrence_reference_is_sensitive_to_the_row_order():
    args = _recurrence_inputs([6], [0], 128, torch.float32, heads=2, hv=4)
    want, blocks = _reference(args), _reference(args, row_fold=_blocks_of_16)
    for name, a, b in zip(NAMES, want, blocks, strict=True):
        assert _same(a, b) == (name in ("dv", "dstate")), name  # no row fold in these two


@pytest.mark.skipif(not HAS_CUDA_OPS, reason="extension built without the recurrence backward")
@pytest.mark.parametrize("interval", [1, 7, 16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decay", ["one", "random"])
def test_recurrence_backward_bits_equal_cuda(decay, state_dtype, interval):
    args = list(_make([0, 1, 2, 17, 40], slots=[3, 0, 5, 1, 2], state_dtype=state_dtype))
    args[3] = _decays_with_one_exp(args[3].shape) if decay == "random" else args[3] * 0
    assert args[2].shape[1:] == (HV, K)
    _assert_same(_grads(args, interval), _grads(args, interval, "cuda"))


@pytest.mark.skipif(not HAS_CUDA_OPS, reason="extension built without the recurrence backward")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrence_backward_reports_equal_bits_at_random_decays(state_dtype):
    args = _make([0, 1, 2, 17, 40], slots=[3, 0, 5, 1, 2], state_dtype=state_dtype)
    got, want = _grads(args, 16), _grads(args, 16, "cuda")
    parts = [f"{n}={_equal_fraction(a, b):.4f}" for n, a, b in zip(NAMES, got, want, strict=True)]
    print(f"[triton-vs-cuda rec equal bits] {state_dtype} " + " ".join(parts))


@pytest.mark.parametrize(("dim", "warp_counts"), [(16, (1, 2, 4)), (128, (2, 4, 8))])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrence_backward_bits_do_not_depend_on_the_warp_count(
    state_dtype, dim, warp_counts, monkeypatch
):
    args = _recurrence_inputs([5, 0, 20], [2, 1, 0], dim, state_dtype, heads=2, hv=4)
    args[3] = -torch.rand(args[3].shape, generator=torch.Generator().manual_seed(1)).to(DEV) * 0.3
    want = _grads(args, 8)
    kernel = triton_backward._recurrence_bwd_kernel
    for warps in warp_counts:
        monkeypatch.setattr(triton_backward, "_recurrence_bwd_kernel", _WithWarps(kernel, warps))
        _assert_same(_grads(args, 8), want, warps)
