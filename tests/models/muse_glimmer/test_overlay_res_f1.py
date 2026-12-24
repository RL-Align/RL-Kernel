# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RL_KERNEL_MUSE_OVERLAY switch for res_f1: OFF = the reference [F1] call, ON = the res_f1
consumer kernel with the same bytes (GPU check on SM90 builds that carry the kernel)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.muse_glimmer import overlay

H = 6656


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(overlay.ENV, raising=False)
    monkeypatch.delenv(overlay.ENV_OPS, raising=False)
    overlay._reset_for_tests()
    yield
    overlay._reset_for_tests()


def _spy(monkeypatch):
    calls = []

    def ref(*a, **k):
        calls.append("reference")
        return a[1], a[0]

    def kern(h2, r2, *a):
        calls.append(overlay.INTEGRATED["res_f1"][1])
        return r2, h2

    monkeypatch.setattr(overlay, "_reference_fused_add_norm", ref)
    monkeypatch.setattr(overlay, "_res_f1_call", kern)
    monkeypatch.setattr(overlay, "_res_f1_eligible", lambda *a: True)
    monkeypatch.setattr(overlay, "_require_res_f1_kernel", lambda: None)
    return calls


def _call(backend="cuda"):
    x = torch.zeros(3, H, dtype=torch.bfloat16)
    w = torch.zeros(H, dtype=torch.bfloat16)
    return overlay.fused_add_norm(x, x, w, w, post_eps=1e-6, pre_eps=1e-6, backend=backend)


@pytest.mark.parametrize(
    "env, ops, expect",
    [
        (None, None, "reference"),
        ("0", None, "reference"),
        ("1", None, "kernel"),
        ("1", "res_f1", "kernel"),
        ("1", " res_f1 ,", "kernel"),
    ],
)
def test_switch_selects_kernel_symbol(monkeypatch, env, ops, expect):
    if env is not None:
        monkeypatch.setenv(overlay.ENV, env)
    if ops is not None:
        monkeypatch.setenv(overlay.ENV_OPS, ops)
    calls = _spy(monkeypatch)
    _call()
    want = "reference" if expect == "reference" else overlay.INTEGRATED["res_f1"][1]
    assert calls == [want]
    if expect == "reference":
        assert overlay.kernel_ids() == ()
        assert overlay.readback()["ran"] == {}
    else:
        (kid,) = overlay.kernel_ids()
        assert kid.startswith("muse_glimmer.overlay.res_f1@6e10bd8efa73:")
        assert "seg8_res_f1_persist_kernel" in kid
        assert overlay.readback()["ran"] == {kid: 1}


def test_non_cuda_backend_stays_reference(monkeypatch):
    monkeypatch.setenv(overlay.ENV, "1")
    calls = _spy(monkeypatch)
    _call(backend="triton")
    assert calls == ["reference"]


def test_unknown_op_raises(monkeypatch):
    monkeypatch.setenv(overlay.ENV, "1")
    monkeypatch.setenv(overlay.ENV_OPS, "res_f1,nope")
    with pytest.raises(ValueError, match="unknown overlay ops"):
        overlay.selected()


def test_autograd_and_cpu_are_out_of_scope():
    x = torch.zeros(2, H, dtype=torch.bfloat16)
    w = torch.zeros(H, dtype=torch.bfloat16)
    assert not overlay._res_f1_eligible(x, x, w, w)  # CPU tensors
    if torch.cuda.is_available():
        xg = x.cuda().requires_grad_()
        wg = w.cuda()
        assert not overlay._res_f1_eligible(xg, xg.detach(), wg, wg)


def _sm90_kernel():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    from rl_engine.backends.cuda.gemm.seg8_res_f1 import seg8_res_f1_sm90_available

    return seg8_res_f1_sm90_available()


@pytest.mark.skipif(not _sm90_kernel(), reason="needs SM90 and _C with seg8_res_f1_persist_sm90")
@pytest.mark.parametrize("rows", [0, 1, 7, 64, 333, 2048])
@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
def test_overlay_bytes_equal_reference(monkeypatch, rows, wdtype):
    g = torch.Generator(device="cuda").manual_seed(rows + 17)
    hidden = (torch.randn(rows, H, device="cuda", generator=g) * 3).bfloat16()
    residual = (torch.randn(rows, H, device="cuda", generator=g) * 5).bfloat16()
    post_w = (torch.randn(H, device="cuda", generator=g) * 0.1).to(wdtype)
    pre_w = (torch.randn(H, device="cuda", generator=g) * 0.1).to(wdtype)
    with torch.no_grad():
        ref = overlay.fused_add_norm(
            hidden, residual, post_w, pre_w, post_eps=1e-6, pre_eps=1e-6, backend="cuda"
        )
        monkeypatch.setenv(overlay.ENV, "1")
        overlay._reset_for_tests()
        out = overlay.fused_add_norm(
            hidden, residual, post_w, pre_w, post_eps=1e-6, pre_eps=1e-6, backend="cuda"
        )
    assert overlay.readback()["ran"] == {overlay.kernel_id("res_f1"): 1}
    for a, b in zip(ref, out):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
