# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 22: Gated DeltaNet gated RMSNorm at Qwen3.8-27B size.

``y = ((x * rstd) * w) * silu(gate)`` per value head (48 heads, head dim 128, plain
weight), then the 6144 -> 5120 ``out_proj``. Synthetic tensors, no checkpoint.

The CUDA kernel (``rl_engine._C.rmsnorm_gated_*``) is the strict Phase A path; the
Triton port is held to the FP32 golden and to its own invariances. Lines starting
with ``[`` are report-only (run with ``-s``).
"""

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

try:
    from rl_engine.backends.shared.triton.gemm import deterministic_gemm_triton
    from rl_engine.backends.shared.triton.norm.gated_rmsnorm import (
        GatedRMSNormTritonOp,
        gated_rmsnorm_triton,
    )

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - Triton is optional
    _HAS_TRITON = False

from rl_engine.backends.cuda.norm.gated_rmsnorm import GatedRMSNormCudaOp, gated_rmsnorm_cuda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
HEADS, HEAD_DIM, HIDDEN = 48, 128, 5120
V_DIM = HEADS * HEAD_DIM  # 6144
EPS = 1e-6
FAMILIES = ("cuda", "triton")


def _family_skip(name):
    if name == "triton":
        return None if _HAS_TRITON else "Triton is unavailable"
    if not (_EXT_AVAILABLE and hasattr(_C, "rmsnorm_gated_forward")):
        return "extension built without the gated RMSNorm kernel"
    return None


@pytest.fixture(params=FAMILIES)
def family(request):
    reason = _family_skip(request.param)
    if reason:
        pytest.skip(f"{request.param}: {reason}")
    return request.param


def _norm(family, x, w, g, eps=EPS):
    fn = gated_rmsnorm_cuda if family == "cuda" else gated_rmsnorm_triton
    return fn(x, w, g, eps)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _inputs(rows, dtype=torch.bfloat16, seed=0, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, HEAD_DIM, generator=g) * 2).to(dtype)
    gate = (torch.randn(rows, HEAD_DIM, generator=g) * 3).to(dtype)
    w = (torch.randn(HEAD_DIM, generator=g) * 0.5 + 1).to(dtype)
    tensors = [t.to(DEV) for t in (x, w, gate)]
    if requires_grad:
        tensors = [t.requires_grad_(True) for t in tensors]
    return tensors


def _golden64(x, w, gate, eps=EPS):
    x, w, gate = x.double(), w.double(), gate.double()
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return x * rstd * w * (gate * torch.sigmoid(gate))


def _rel(got, ref):
    got, ref = got.detach().double().cpu(), ref.detach().double().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


# --- forward ----------------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "bound"), [(torch.float32, 5e-6), (torch.bfloat16, 1e-2)])
def test_forward_matches_the_fp64_golden(family, dtype, bound):
    x, w, g = _inputs(1000, dtype)
    y = _norm(family, x, w, g)
    assert y.dtype == dtype and y.shape == x.shape
    err = _rel(y.float(), _golden64(x, w, g))
    print(f"[gated-norm-vs-fp64] {family} {dtype} max_rel_err={err:.3e}")
    assert err < bound


def test_forward_is_invariant_to_row_count_position_and_order(family):
    rows = 130 * HEADS
    x, w, g = _inputs(rows)
    full = _norm(family, x, w, g)
    for lo, hi in ((0, 1), (7, 8), (HEADS, 3 * HEADS), (rows - 1, rows), (31, 97)):
        assert _same(_norm(family, x[lo:hi].contiguous(), w, g[lo:hi].contiguous()), full[lo:hi])
    perm = torch.randperm(rows, generator=torch.Generator().manual_seed(1)).to(DEV)
    assert _same(_norm(family, x[perm].contiguous(), w, g[perm].contiguous()), full[perm])


def test_ops_wrappers_reshape_heads_and_match_the_functions(family):
    x, w, g = _inputs(9 * HEADS)
    op = GatedRMSNormCudaOp() if family == "cuda" else GatedRMSNormTritonOp()
    out = op(x.view(9, HEADS, HEAD_DIM), w, g.view(9, HEADS, HEAD_DIM))
    assert out.shape == (9, HEADS, HEAD_DIM)
    assert _same(out.reshape(-1, HEAD_DIM), _norm(family, x, w, g))


def test_train_and_rollout_entries_give_equal_bits(family):
    x, w, g = _inputs(300, requires_grad=True)
    with torch.no_grad():
        rollout = _norm(family, x, w, g)
    train = _norm(family, x, w, g)
    assert train.requires_grad and _same(train.detach(), rollout)


def test_extreme_inputs_stay_finite(family):
    x = torch.zeros(4, HEAD_DIM, device=DEV)
    x[1] = 1e-30
    x[2] = 1e15
    x[3, 0] = 3.0
    g = torch.tensor([-100.0, -30.0, 100.0, 100.0], device=DEV).view(4, 1).repeat(1, HEAD_DIM)
    w = torch.ones(HEAD_DIM, device=DEV)
    y = _norm(family, x.contiguous(), w, g.contiguous())
    assert torch.isfinite(y).all()
    assert (y[0] == 0).all() or y[0].abs().max() < 1e-30  # silu(-100) is about -0
    # x * rstd is 1 for the large constant row, so its value is silu(100) = 100.
    torch.testing.assert_close(y[2], torch.full_like(y[2], 100.0), rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("misplaced", (0, 1, 2), ids=("x", "weight", "gate"))
def test_forward_rejects_tensors_off_the_common_device(family, misplaced):
    tensors = _inputs(4)
    tensors[misplaced] = tensors[misplaced].cpu()
    with pytest.raises(ValueError, match="CUDA tensors|same device|accelerator"):
        _norm(family, *tensors)


def test_cuda_and_triton_agree_to_fp32_roundoff_and_report_bit_equality():
    reasons = [_family_skip(f) for f in FAMILIES]
    if any(reasons):
        pytest.skip("needs both families")
    x, w, g = _inputs(8192, torch.float32)
    a, b = _norm("cuda", x, w, g), _norm("triton", x, w, g)
    equal = (_bits(a) == _bits(b)).float().mean().item()
    print(f"[gated-norm-cuda-vs-triton] fp32 bits_equal={equal:.4f} max_rel={_rel(a, b):.2e}")
    assert _rel(a, b) < 1e-5


def test_cast_point_difference_to_the_huggingface_form_is_reported():
    """HF rounds the normalized value to the input dtype before the weight multiply."""
    available = [name for name in FAMILIES if _family_skip(name) is None]
    if not available:
        pytest.skip("no gated RMSNorm family available")
    x, w, g = _inputs(8192)
    y = _norm(available[0], x, w, g)
    x32 = x.float()
    n = (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + EPS)).to(x.dtype)
    hf = ((w * n).float() * torch.nn.functional.silu(g.float())).to(x.dtype)
    differ = (_bits(y) != _bits(hf)).float().mean().item()
    print(f"[gated-norm-vs-hf-cast] bf16 elements_differing={differ:.4f}")


# --- backward ---------------------------------------------------------------------


def _grads(family, x, w, g, dy):
    xs, ws, gs = (t.detach().clone().requires_grad_(True) for t in (x, w, g))
    y = _norm(family, xs, ws, gs)
    return torch.autograd.grad(y, (xs, ws, gs), dy)


@pytest.mark.parametrize(("dtype", "bound"), [(torch.float32, 5e-5), (torch.bfloat16, 3e-2)])
def test_backward_matches_the_fp64_autograd(family, dtype, bound):
    x, w, g = _inputs(600, dtype)
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(2)).to(dtype).to(DEV)
    got = _grads(family, x, w, g, dy)
    leaves = [t.detach().double().requires_grad_(True) for t in (x, w, g)]
    want = torch.autograd.grad(_golden64(*leaves), leaves, dy.double())
    errs = {}
    for name, a, b in zip(("dx", "dw", "dgate"), got, want, strict=True):
        errs[name] = _rel(a.float(), b)
        assert errs[name] < bound, (name, errs[name])
    print(
        f"[gated-norm-bwd-vs-fp64] {family} {dtype} "
        + " ".join(f"{k}={v:.2e}" for k, v in errs.items())
    )


def test_dx_and_dgate_are_row_invariant_and_dw_is_repeatable(family):
    rows = 70 * HEADS
    x, w, g = _inputs(rows)
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(3)).bfloat16().to(DEV)
    dx, dw, dg = _grads(family, x, w, g, dy)
    for lo, hi in ((0, 1), (5, 6), (HEADS, 4 * HEADS), (rows - 1, rows)):
        sub = _grads(
            family, x[lo:hi].contiguous(), w, g[lo:hi].contiguous(), dy[lo:hi].contiguous()
        )
        assert _same(sub[0], dx[lo:hi]) and _same(sub[2], dg[lo:hi])
    for _ in range(3):
        again = _grads(family, x, w, g, dy)
        assert all(_same(p, q) for p, q in zip(again, (dx, dw, dg), strict=True))


def test_dw_ignores_zero_gradient_padding_rows_anywhere(family):
    x, w, g = _inputs(200)
    dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(4)).bfloat16().to(DEV)
    base_dw = _grads(family, x, w, g, dy)[1]
    pad_x, _, pad_g = _inputs(37, seed=9)
    pad_dy = torch.zeros_like(pad_x)
    for at in (0, 100, 200):
        xs = torch.cat([x[:at], pad_x, x[at:]])
        gs = torch.cat([g[:at], pad_g, g[at:]])
        dys = torch.cat([dy[:at], pad_dy, dy[at:]])
        assert _same(_grads(family, xs, w, gs, dys)[1], base_dw), at


# --- out_proj chain ---------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton is unavailable")
def test_norm_then_out_proj_is_row_count_invariant_at_model_size(family):
    """[T, 48, 128] -> gated norm -> [T, 6144] -> out_proj [5120, 6144], one row vs 130."""
    tokens = 130
    x, w, g = _inputs(tokens * HEADS)
    wo = (
        (torch.randn(HIDDEN, V_DIM, generator=torch.Generator().manual_seed(5)) * 0.02)
        .bfloat16()
        .to(DEV)
    )

    def block(lo, hi):
        y = _norm(
            family,
            x[lo * HEADS : hi * HEADS].contiguous(),
            w,
            g[lo * HEADS : hi * HEADS].contiguous(),
        )
        return deterministic_gemm_triton(y.view(hi - lo, V_DIM), wo.t().contiguous())

    full = block(0, tokens)
    assert full.shape == (tokens, HIDDEN) and torch.isfinite(full.float()).all()
    for lo, hi in ((0, 1), (64, 65), (tokens - 1, tokens), (3, 40)):
        assert _same(block(lo, hi), full[lo:hi]), (lo, hi)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_triton_runs_on_the_device_of_its_inputs():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    g = torch.Generator().manual_seed(0)
    x, gate = (torch.randn(5, HEAD_DIM, generator=g).to(torch.bfloat16) for _ in range(2))
    w = torch.randn(HEAD_DIM, generator=g).to(torch.bfloat16)
    results = []
    assert torch.cuda.current_device() == 0
    for device in ("cuda:0", "cuda:1"):
        leaves = [t.to(device).requires_grad_(True) for t in (x, w, gate)]
        y = gated_rmsnorm_triton(*leaves)
        y.backward(torch.ones_like(y))
        assert y.device == leaves[0].device
        assert all(t.grad.device == t.device for t in leaves)
        results.append([y.detach().cpu()] + [t.grad.cpu() for t in leaves])
    assert all(_same(a, b) for a, b in zip(*results, strict=True))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_bindings_reject_a_tensor_on_another_gpu():
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    x, w, g = _inputs(4)
    y, rstd = _C.rmsnorm_gated_forward(x, w, g, EPS)
    calls = (
        (lambda *a: _C.rmsnorm_gated_forward(*a, EPS), (x, w, g)),
        (_C.rmsnorm_gated_backward, (torch.ones_like(y), x, w, g, rstd)),
    )
    for call, args in calls:
        for i in range(len(args)):
            moved = [t.to("cuda:1") if i == j else t for j, t in enumerate(args)]
            with pytest.raises(RuntimeError, match="device"):
                call(*moved)
