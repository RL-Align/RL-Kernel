# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 21: Triton ports of the GDN backward (conv, gates / L2 norm, recurrence).

The ports are held to the FP64 autograd golden of the CUDA tests (same inputs, same bounds), to run
to run reproducibility and to the same invariances. The CUDA-vs-Triton distance is reported
(``[triton-vs-cuda]``) and bounded here; ``test_gdn_backward_triton_declared_order.py`` holds the L2
and recurrence bits to the declared order. Run with ``-s`` to see the report lines.
"""

import pytest
import torch
from test_gdn_backward_conv_gates import (
    SCALE,
    H,
    K,
    _conv_fp64,
    _conv_inputs,
    _gate_inputs,
    _gates_fp64,
)
from test_gdn_backward_conv_gates import _rel as _crel
from test_gdn_backward_conv_gates import _same as _csame
from test_gdn_backward_recurrence import NAMES, _cu, _fp64, _make

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

pytest.importorskip("triton")
_C = pytest.importorskip("rl_engine._C")
if not hasattr(_C, "gdn_recurrence_backward"):  # the tests compare with the CUDA operators
    pytest.skip("extension built without the GDN backward kernels", allow_module_level=True)
from rl_engine.backends.cuda.linear_attn.backward import (  # noqa: E402
    gdn_conv_backward_cuda,
    gdn_gates_l2norm_backward_cuda,
    gdn_recurrence_backward_cuda,
)
from rl_engine.backends.cuda.linear_attn.recurrence import (  # noqa: E402
    gdn_recurrence_with_checkpoints_cuda,
)
from rl_engine.backends.shared.triton.linear_attn.backward import (  # noqa: E402
    gdn_conv_backward_triton,
    gdn_gates_l2norm_backward_triton,
    gdn_recurrence_backward_triton,
)
from rl_engine.backends.shared.triton.linear_attn.recurrence import (  # noqa: E402
    gdn_recurrence_with_checkpoints_triton,
)

DEV = "cuda"


def _line(tag, errs, extra=""):
    print(f"[{tag}] {extra}" + " ".join(f"{k}={v:.2e}" for k, v in errs.items()))


@pytest.mark.parametrize(("dtype", "bound"), [(torch.float32, 2e-5), (torch.bfloat16, 5e-2)])
def test_conv_backward_matches_fp64_autograd_and_cuda(dtype, bound):
    args = _conv_inputs([0, 1, 2, 3, 4, 37, 90], [3, 0, 5, 7, 1, 6, 2], dtype)
    x, weight, bias, state, cu, slots, dout, dnew = args
    got = gdn_conv_backward_triton(x, weight, state, cu, slots, dout, bias=bias, dnew_state=dnew)
    want = _conv_fp64(*args)
    errs = {n: _crel(a, b) for n, a, b in zip(("dx", "dw", "db", "dstate"), got, want, strict=True)}
    _line("triton-conv-bwd-vs-fp64", errs, f"{dtype} ")
    assert all(v < bound for v in errs.values()), errs
    cuda = gdn_conv_backward_cuda(x, weight, state, cu, slots, dout, bias=bias, dnew_state=dnew)
    gap = {n: _crel(a, b) for n, a, b in zip(("dx", "dw", "db", "dstate"), got, cuda, strict=True)}
    _line("triton-vs-cuda conv", gap, f"{dtype} ")
    assert all(v < 2 * bound for v in gap.values()), gap


def test_conv_backward_is_reproducible_and_per_sequence_invariant():
    lengths, slots = [41, 5, 77], [4, 1, 6]
    args = _conv_inputs(lengths, slots, torch.bfloat16)
    x, weight, bias, state, cu, slot_t, dout, dnew = args
    full = gdn_conv_backward_triton(x, weight, state, cu, slot_t, dout, bias=bias, dnew_state=dnew)
    again = gdn_conv_backward_triton(x, weight, state, cu, slot_t, dout, bias=bias, dnew_state=dnew)
    assert all(_csame(a, b) for a, b in zip(full, again, strict=True))
    bounds = cu.tolist()
    for i in range(len(lengths)):
        lo, hi = bounds[i], bounds[i + 1]
        one = gdn_conv_backward_triton(
            x[lo:hi].contiguous(), weight, state, torch.tensor([0, hi - lo], dtype=torch.int32),
            slot_t[i : i + 1], dout[lo:hi].contiguous(), bias=bias, dnew_state=dnew,
        )  # fmt: skip
        assert _csame(one[0], full[0][lo:hi]), i
        assert _csame(one[3][slots[i]], full[3][slots[i]]), i


@pytest.mark.parametrize(("dtype", "bound"), [(torch.float32, 2e-5), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("normalize", [True, False])
def test_gates_l2norm_backward_matches_fp64_autograd_and_cuda(dtype, bound, normalize):
    args = _gate_inputs(130, dtype)
    kw = {"num_k_heads": H, "head_dim": K, "scale": SCALE, "use_qk_l2norm": normalize}
    got = gdn_gates_l2norm_backward_triton(*args, **kw)
    want = _gates_fp64(*args, normalize=normalize)
    assert float(got[0][:, 2 * H * K :].abs().max()) == 0.0
    errs = {
        "dqk": _crel(got[0][:, : 2 * H * K], want[0][:, : 2 * H * K]),
        "da": _crel(got[1], want[1]),
        "db": _crel(got[2], want[2]),
        "dA_log": _crel(got[3], want[3]),
        "ddt_bias": _crel(got[4], want[4]),
    }
    _line("triton-gates-bwd-vs-fp64", errs, f"{dtype} norm={normalize} ")
    assert all(v < bound for v in errs.values()), errs
    cuda = gdn_gates_l2norm_backward_cuda(*args, **kw)
    gap = {n: _crel(a, b) for n, a, b in zip(("dqkv", "da", "db", "dA", "ddt"), got, cuda)}
    _line("triton-vs-cuda gates", gap, f"{dtype} norm={normalize} ")
    assert all(v < 2 * bound for v in gap.values()), gap


def test_gates_backward_is_reproducible_and_row_invariant():
    args = _gate_inputs(150, torch.bfloat16)
    kw = {"num_k_heads": H, "head_dim": K, "scale": SCALE}
    full = gdn_gates_l2norm_backward_triton(*args, **kw)
    again = gdn_gates_l2norm_backward_triton(*args, **kw)
    assert all(_csame(a, b) for a, b in zip(full, again, strict=True))
    qkv, a, b, A, dt, dq, dk, dg, dbeta = args
    for lo, hi in ((0, 1), (7, 8), (149, 150), (3, 90)):
        part = gdn_gates_l2norm_backward_triton(
            qkv[lo:hi].contiguous(), a[lo:hi].contiguous(), b[lo:hi].contiguous(), A, dt,
            dq[lo:hi].contiguous(), dk[lo:hi].contiguous(), dg[lo:hi].contiguous(),
            dbeta[lo:hi].contiguous(), **kw,
        )  # fmt: skip
        assert all(_csame(p, f[lo:hi]) for p, f in zip(part[:3], full[:3], strict=True)), (lo, hi)


def _rec_grads(args, interval):
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    _, _, ckpt = gdn_recurrence_with_checkpoints_triton(
        q, k, v, g, beta, state, cu, slots, interval=interval, out_fp32=True
    )
    return gdn_recurrence_backward_triton(
        q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew
    )


@pytest.mark.parametrize(("state_dtype", "bound"), [(torch.float32, 1e-4), (torch.bfloat16, 5e-2)])
def test_recurrence_backward_matches_fp64_autograd_and_cuda(state_dtype, bound):
    args = _make([0, 1, 2, 17, 40], slots=[3, 0, 5, 1, 2], state_dtype=state_dtype)
    got = _rec_grads(args, 16)
    want = _fp64(args)
    errs = {n: _crel(a.float(), b) for n, a, b in zip(NAMES, got, want, strict=True)}
    _line("triton-rec-bwd-vs-fp64", errs, f"{state_dtype} ")
    assert all(v < bound for v in errs.values()), errs
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    _, _, ckpt = gdn_recurrence_with_checkpoints_cuda(
        q, k, v, g, beta, state, cu, slots, interval=16, out_fp32=True
    )
    cuda = gdn_recurrence_backward_cuda(
        q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew
    )
    gap = {n: _crel(a.float(), b.float()) for n, a, b in zip(NAMES, got, cuda, strict=True)}
    _line("triton-vs-cuda rec", gap, f"{state_dtype} ")
    assert all(v < 2 * bound for v in gap.values()), gap


def test_recurrence_backward_is_reproducible_and_per_sequence_invariant():
    lengths, slots = [40, 7, 53], [2, 5, 0]
    args = _make(lengths, slots=slots, state_dtype=torch.bfloat16)
    q, k, v, g, beta, state, cu, slot_t, dout, dnew = args
    full = _rec_grads(args, 16)
    again = _rec_grads(args, 16)
    assert all(_csame(a, b) for a, b in zip(full, again, strict=True))
    bounds = cu.tolist()
    for i, n in enumerate(lengths):
        lo, hi = bounds[i], bounds[i + 1]
        sl = lambda x: x[lo:hi].contiguous()  # noqa: E731
        one = _rec_grads(
            (
                sl(q),
                sl(k),
                sl(v),
                sl(g),
                sl(beta),
                state,
                _cu(n),
                slot_t[i : i + 1],
                sl(dout),
                dnew,
            ),
            16,
        )
        for j, name in enumerate(NAMES[:5]):
            assert _csame(one[j], full[j][lo:hi]), (i, name)
        assert _csame(one[5][slots[i]], full[5][slots[i]]), (i, "dstate")


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrence_backward_checkpoint_interval_dependence_is_small(state_dtype):
    """The replay is the forward's arithmetic, so the intervals agree (measured, not required)."""
    args = _make([70, 33], slots=[4, 1], state_dtype=state_dtype)
    base = _rec_grads(args, 16)
    errs = {}
    for interval in (1, 7, 64):
        other = _rec_grads(args, interval)
        for name, a, b in zip(NAMES, base, other, strict=True):
            errs[f"{name}@{interval}"] = _crel(a.float(), b.float())
    _line("triton-rec-bwd-interval", errs, f"{state_dtype} ")
    assert all(v < 1e-5 for v in errs.values()), errs


def test_l1_size_backward_runs_and_reports_time_and_memory():
    import time

    n = 8192
    args = _make([n], slots=[0], bank=1, state_dtype=torch.bfloat16)
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    _, _, ckpt = gdn_recurrence_with_checkpoints_triton(
        q, k, v, g, beta, state, cu, slots, interval=16, out_fp32=True
    )
    gdn_recurrence_backward_triton(  # compile outside the timed call
        q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    grads = gdn_recurrence_backward_triton(
        q, k, v, g, beta, state, cu, slots, ckpt, dout, dnew_state=dnew
    )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    print(
        f"[triton-rec-bwd-l1] {ms:.0f} ms for {n} tokens x 48 heads, extra memory {extra:.0f} MiB"
    )
    assert all(torch.isfinite(x.float()).all() for x in grads)


def test_gates_backward_folds_every_value_head_beyond_64():
    hv, tokens = 96, 33
    g = torch.Generator().manual_seed(3)
    qkv = torch.randn(tokens, (2 * H + hv) * K, generator=g)
    a, b = torch.randn(tokens, hv, generator=g), torch.randn(tokens, hv, generator=g)
    A_log, dt = torch.randn(hv, generator=g) * 0.5, torch.randn(hv, generator=g)
    dq, dk = torch.randn(tokens, H, K, generator=g), torch.randn(tokens, H, K, generator=g)
    dg, dbeta = torch.randn(tokens, hv, generator=g), torch.randn(tokens, hv, generator=g)
    args = [t.to(DEV) for t in (qkv, a, b, A_log, dt, dq, dk, dg, dbeta)]
    kw = {"num_k_heads": H, "head_dim": K, "scale": SCALE}
    got = gdn_gates_l2norm_backward_triton(*args, **kw)
    want = gdn_gates_l2norm_backward_cuda(*args, **kw)
    for i in (3, 4):  # dA_log, ddt_bias
        assert bool((got[i][64:] != 0).all())
        assert _crel(got[i], want[i]) < 1e-5


def test_recurrence_backward_triton_fails_closed_on_checkpoints_of_another_call():
    args = _make([40, 7], slots=[1, 2], state_dtype=torch.bfloat16)
    q, k, v, g, beta, state, cu, slots, dout, dnew = args
    _, _, ckpt = gdn_recurrence_with_checkpoints_triton(
        q, k, v, g, beta, state, cu, slots, interval=16
    )
    for bad in (
        ckpt._replace(interval=8),
        ckpt._replace(states=ckpt.states[:, :-1].contiguous()),
        ckpt._replace(states=ckpt.states.float()),
        ckpt.states,
    ):
        with pytest.raises(ValueError, match="ckpt"):
            gdn_recurrence_backward_triton(
                q, k, v, g, beta, state, cu, slots, bad, dout, dnew_state=dnew
            )


def test_gates_backward_reads_strided_parameter_vectors():
    args = list(_gate_inputs(5, torch.bfloat16))
    kw = {"num_k_heads": H, "head_dim": K, "scale": SCALE}
    want = gdn_gates_l2norm_backward_triton(*args, **kw)
    args[3], args[4] = (torch.stack([t, -t], dim=1)[:, 0] for t in (args[3], args[4]))
    assert not args[3].is_contiguous()
    got = gdn_gates_l2norm_backward_triton(*args, **kw)
    assert all(_csame(x, y) for x, y in zip(want, got))


def test_backward_binding_rejects_a_repeated_slot():
    x, weight, bias, state, cu, slots, dout, dnew = _conv_inputs([3, 2], [1, 4], torch.bfloat16)
    repeated = slots.to(torch.int64).clone().fill_(1)
    with pytest.raises(RuntimeError, match="unique"):
        _C.gdn_conv_backward(
            x, weight, bias, state, cu.to(DEV, torch.int32), repeated.to(DEV), dout, dnew, True
        )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_triton_backward_runs_on_the_device_of_its_inputs():
    def run(args):
        x, weight, bias, state, cu, slots, dout, dnew = args
        return gdn_conv_backward_triton(
            x, weight, state, cu, slots, dout, bias=bias, dnew_state=dnew
        )

    args = _conv_inputs([3, 2], [1, 4], torch.bfloat16)
    want = run(args)
    assert torch.cuda.current_device() == 0
    # through the host: a GPU-to-GPU copy would open peer access and hide a wrong launch device
    got = run(tuple(t.cpu().to("cuda:1") for t in args))
    assert all(_csame(a.cpu(), b.cpu()) for a, b in zip(got, want, strict=True))
