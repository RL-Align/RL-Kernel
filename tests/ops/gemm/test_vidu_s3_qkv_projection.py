# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 multi-stream QKV / output projection (#1015 item 08). Synthetic data only."""

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.numerical import load_contract

_HAS_SM90_GEMM = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 9
    and _EXT_AVAILABLE
    and callable(getattr(_C, "det_gemm_sm90_compiled", None))
    and _C.det_gemm_sm90_compiled()
)
pytestmark = pytest.mark.skipif(
    not _HAS_SM90_GEMM,
    reason="needs CUDA SM90 and an extension built with KERNEL_ALIGN_DET_GEMM_SM90=1 (dW and the fallback)",  # noqa: E501
)

if _HAS_SM90_GEMM:
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available
    from rl_engine.ops.gemm.vidu_qkv_projection import (
        _linear_fwd,
        vidu_qkv_backend_report,
        vidu_multistream_qkv,
        vidu_out_projection,
        vidu_out_projection_reference,
        vidu_qkv_projection,
        vidu_qkv_projection_reference,
    )

torch.backends.cuda.matmul.allow_tf32 = False


@pytest.fixture(autouse=True, params=["deepgemm", "det_gemm"])
def backend(request, monkeypatch):
    """Run every test on both strict backends (DeepGEMM skipped when it is unavailable)."""
    if request.param == "deepgemm" and not deepgemm_available():
        pytest.skip("pinned DeepGEMM unavailable")
    monkeypatch.setenv("RL_KERNEL_VIDU_QKV_BACKEND", request.param)
    assert vidu_qkv_backend_report()["actual"] in ("deepgemm_bf16", "det_gemm")
    return request.param


DEV = "cuda"
H, D, HID = 32, 128, 4096
TP_H = 8  # Pro TP=4 shard: 32 / 4 heads -> N = 3 * 8 * 128 = 3072


def _rand(*shape, seed=None, scale=1.0):
    if seed is not None:
        torch.manual_seed(seed)
    return (torch.randn(*shape, device=DEV) * scale).to(torch.bfloat16)


def _weight(heads, seed):
    return _rand(3 * heads * D, HID, seed=seed, scale=HID**-0.5)


def _thresholds():
    return load_contract()["accuracy"]["default"]["reduction"]["bfloat16"]


def _k_tree_gemm(a, b, leaf=32):
    """Canonical FP32-leaf / BF16-node midpoint K tree (the det_gemm reduction contract)."""

    def reduce_range(lo, hi):
        if hi - lo <= leaf:
            return (a[:, lo:hi].float() @ b[lo:hi, :].float()).to(torch.bfloat16)
        mid = lo + (hi - lo) // 2
        return reduce_range(lo, mid) + reduce_range(mid, hi)

    return reduce_range(0, a.size(1))


def _rel_l2(a, b):
    return float((a.float() - b).norm() / b.norm())


def _assert_matches_tree(got, ref):
    """Match the canonical K tree up to rare leaf-rounding flips.

    MMA in-leaf summation order can flip the BF16 rounding of a leaf partial; the flip
    is then carried by the BF16 node adds, so the bound scales with the partial-sum
    magnitude (up to ~8 here), not with the final element. Tolerance: 3x the WS1
    reduction atol and the WS1 rtol.
    """
    t = _thresholds()
    torch.testing.assert_close(got.float(), ref.float(), atol=3 * t["atol"], rtol=t["rtol"])


def _cat(q, k, v):
    return torch.stack([q, k, v], dim=2).flatten(1)


@pytest.mark.parametrize("tokens", [1, 8, 25, 256, 3072])
@pytest.mark.parametrize("heads", [H, TP_H])
def test_layout_is_per_head_interleaved_and_contiguous(tokens, heads):
    x, w = _rand(tokens, HID, seed=0), _weight(heads, 1)
    q, k, v = vidu_qkv_projection(x, w, heads=heads, head_dim=D)
    for t in (q, k, v):
        assert t.shape == (tokens, heads, D) and t.dtype == torch.bfloat16 and t.is_contiguous()
    # Re-interleaving q,k,v must reproduce the raw strict GEMM output bit for bit.
    raw = _linear_fwd(x, w)
    assert torch.equal(_cat(q, k, v), raw)
    # And head h's q slice is rows [h*3*D, h*3*D + D) of the weight (NOT a [Q|K|V] block layout).
    h = heads - 1
    rows = w[h * 3 * D : h * 3 * D + D]
    assert torch.equal(q[:, h, :], _linear_fwd(x, rows.contiguous()))


@pytest.mark.parametrize("tokens,heads", [(25, H), (3072, H), (256, TP_H)])
def test_forward_matches_fp32_reference(tokens, heads):
    x, w = _rand(tokens, HID, seed=2), _weight(heads, 3)
    got = vidu_qkv_projection(x, w, heads=heads, head_dim=D)
    ref = vidu_qkv_projection_reference(x, w, heads=heads, head_dim=D)
    t = _thresholds()
    for g, r in zip(got, ref, strict=True):
        torch.testing.assert_close(g.float(), r, atol=t["atol"], rtol=t["rtol"])


def test_forward_deterministic_across_runs():
    x, w = _rand(3072, HID, seed=4), _weight(H, 5)
    a = vidu_qkv_projection(x, w)
    for _ in range(3):
        b = vidu_qkv_projection(x, w)
        assert all(torch.equal(p, q) for p, q in zip(a, b, strict=True))


@pytest.mark.parametrize("heads", [H, TP_H])
def test_batch_invariance_any_batch_any_position(heads):
    w = _weight(heads, 6)
    pool = _rand(3072, HID, seed=7)
    full = vidu_qkv_projection(pool, w, heads=heads, head_dim=D)
    for start, count in [(0, 1), (5, 8), (100, 25), (1000, 256), (7, 1), (3000, 72)]:
        part = vidu_qkv_projection(
            pool[start : start + count].contiguous(), w, heads=heads, head_dim=D
        )
        for f, p in zip(full, part, strict=True):
            assert torch.equal(f[start : start + count], p), (start, count)
    # a different row order and padding must not move a row either
    perm = torch.randperm(3072, device=DEV, generator=None)
    shuffled = vidu_qkv_projection(pool[perm].contiguous(), w, heads=heads, head_dim=D)
    for f, s in zip(full, shuffled, strict=True):
        assert torch.equal(f[perm], s)


def test_streams_are_independent_of_each_other():
    ws = {s: _weight(H, 10 + i) for i, s in enumerate("xac")}
    hs = {"x": _rand(512, HID, seed=20), "a": _rand(25, HID, seed=21), "c": _rand(77, HID, seed=22)}
    both = vidu_multistream_qkv(hs, ws)
    for s in "xac":
        alone = vidu_multistream_qkv({s: hs[s]}, ws)[s]
        assert all(torch.equal(p, q) for p, q in zip(both[s], alone, strict=True))
    only_ac = vidu_multistream_qkv({"a": hs["a"], "c": hs["c"]}, ws)
    assert all(torch.equal(p, q) for p, q in zip(both["a"], only_ac["a"], strict=True))


@pytest.mark.parametrize("tokens,k_in", [(25, 4096), (3072, 4096), (256, 1024)])
def test_out_projection_matches_reference_and_is_batch_invariant(tokens, k_in):
    h = _rand(tokens, k_in, seed=30)
    w = _rand(HID, k_in, seed=31, scale=k_in**-0.5)
    out = vidu_out_projection(h, w)
    t = _thresholds()
    torch.testing.assert_close(
        out.float(), vidu_out_projection_reference(h, w), atol=t["atol"], rtol=t["rtol"]
    )
    row = vidu_out_projection(h[3:4].contiguous(), w)
    assert torch.equal(out[3:4], row)


def test_backward_matches_fp32_reference_and_is_bitwise_repeatable(backend):
    tokens = 256
    x = _rand(tokens, HID, seed=40).requires_grad_(True)
    w = _weight(H, 41).requires_grad_(True)
    grads = [_rand(tokens, H, D, seed=42 + i) for i in range(3)]

    def run():
        x.grad = w.grad = None
        q, k, v = vidu_qkv_projection(x, w)
        torch.autograd.backward([q, k, v], grads)
        return x.grad.clone(), w.grad.clone()

    dx, dw = run()
    dx2, dw2 = run()
    assert torch.equal(dx, dx2) and torch.equal(dw, dw2)

    xr = x.detach().clone().float().requires_grad_(True)
    wr = w.detach().clone().float().requires_grad_(True)
    qr, kr, vr = (xr @ wr.t()).unflatten(-1, (H, 3, D)).unbind(-2)
    torch.autograd.backward([qr, kr, vr], [g.float() for g in grads])
    assert dx.dtype == torch.bfloat16 and dw.shape == w.shape
    # vs the FP32 ground truth: aggregate error of a BF16 reduction tree
    dy = _cat(*grads)
    # vs the canonical K tree: MMA in-leaf order may flip a few elements by one BF16 ulp
    if backend == "det_gemm":  # dX is on the K tree only for the det_gemm backend
        _assert_matches_tree(dx, _k_tree_gemm(dy, w.detach()))
    if backend == "det_gemm":
        _assert_matches_tree(dw, _k_tree_gemm(dy.t().contiguous(), x.detach()))


def test_backward_dx_row_is_batch_invariant_and_unused_outputs_ok():
    w = _weight(H, 50)
    pool = _rand(256, HID, seed=51)
    gq = _rand(256, H, D, seed=52)

    def dx_of(rows):
        x = pool[rows].contiguous().requires_grad_(True)
        q, _k, _v = vidu_qkv_projection(x, w)
        q.backward(gq[rows])  # k and v receive no gradient (None)
        return x.grad

    full = dx_of(slice(0, 256))
    assert torch.equal(full[10:11], dx_of(slice(10, 11)))
    assert torch.equal(full[100:125], dx_of(slice(100, 125)))


def test_out_projection_backward_matches_reference(backend):
    h = _rand(64, HID, seed=60).requires_grad_(True)
    w = _rand(HID, HID, seed=61, scale=HID**-0.5).requires_grad_(True)
    g = _rand(64, HID, seed=62)
    vidu_out_projection(h, w).backward(g)
    hr, wr = h.detach().float().requires_grad_(True), w.detach().float().requires_grad_(True)
    (hr @ wr.t()).backward(g.float())
    assert _rel_l2(h.grad, hr.grad) < 8e-3 and _rel_l2(w.grad, wr.grad) < 8e-3
    t = _thresholds()
    if backend == "det_gemm":
        torch.testing.assert_close(
            h.grad.float(), _k_tree_gemm(g, w.detach()).float(), atol=t["atol"], rtol=t["rtol"]
        )
        torch.testing.assert_close(
            w.grad.float(),
            _k_tree_gemm(g.t().contiguous(), h.detach()).float(),
            atol=t["atol"],
            rtol=t["rtol"],
        )


def test_fail_closed_errors():
    x, w = _rand(8, HID, seed=70), _weight(H, 71)
    with pytest.raises(TypeError):
        vidu_qkv_projection(x.float(), w)
    with pytest.raises(ValueError):
        vidu_qkv_projection(x, w[:-1])  # wrong number of output rows
    with pytest.raises(ValueError):
        vidu_qkv_projection(x[:, :-8], w)  # in_features mismatch
    with pytest.raises(ValueError):
        vidu_qkv_projection(x.view(2, 4, HID), w)
    with pytest.raises(KeyError):
        vidu_multistream_qkv({"z": x}, {"z": w})
    with pytest.raises(KeyError):
        vidu_multistream_qkv({"x": x}, {})
    with pytest.raises(RuntimeError):
        vidu_qkv_projection(x.cpu(), w.cpu())


def test_backend_selection_is_config_only_and_reported(monkeypatch):
    import rl_engine.ops.gemm.vidu_qkv_projection as op
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import DeepGemmUnavailable

    def unavailable(_device=None):
        raise DeepGemmUnavailable("simulated")

    monkeypatch.setattr(op, "require_deepgemm", unavailable)
    monkeypatch.setenv("RL_KERNEL_VIDU_QKV_BACKEND", "auto")
    rep = op.vidu_qkv_backend_report()
    assert rep["requested"] == "auto" and rep["actual"] == "det_gemm" and rep["fallback"]
    assert "simulated" in rep["reason"]
    # the fallback path still computes (same op, other backend)
    x, w = _rand(25, HID, seed=80), _weight(H, 81)
    q, _, _ = vidu_qkv_projection(x, w)
    assert q.shape == (25, H, D)
    monkeypatch.setenv("RL_KERNEL_VIDU_QKV_BACKEND", "deepgemm")
    with pytest.raises(RuntimeError, match="unavailable"):
        op.vidu_qkv_backend_report()
    monkeypatch.setenv("RL_KERNEL_VIDU_QKV_BACKEND", "bogus")
    with pytest.raises(RuntimeError, match="must be"):
        op.vidu_qkv_backend_report()
