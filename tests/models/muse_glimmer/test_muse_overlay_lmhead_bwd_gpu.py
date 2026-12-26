# SPDX-License-Identifier: Apache-2.0
"""RL_KERNEL_MUSE_OVERLAY lmhead_logp forward + bounded backward: the same bytes as the
reference (overlay OFF = bundle0) for logp, grad_hidden and grad_weight, compared as raw words.
An SM100 build has no overlay-OFF path: there the reference is
the Triton op. The real-shape gate (V 202048, D 6656, real weights) is out-gen2fix/lmhead."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.strict_build import strict_major


def _available() -> bool:
    if not strict_major():
        return False
    try:
        from rl_engine.backends.cuda.logprob.softcap_backward_sm90 import _ext
    except Exception:
        return False
    return _ext() is not None


pytestmark = pytest.mark.skipif(
    not _available(), reason="requires SM90 or SM100 and the overlay build"
)

MULT = 0.19611613513818404


def _run(monkeypatch, on, n, v, d, need_w, seed):
    from rl_engine.ops import muse_overlay as overlay
    from rl_engine.ops.logprob.softcap_linear_logp import softcap_linear_logp

    if on:
        monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    else:
        monkeypatch.delenv(overlay.OVERLAY_ENV, raising=False)
    backend = "cuda" if on or strict_major() == 9 else "triton"
    g = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(n, d, device="cuda", generator=g).bfloat16().requires_grad_(True)
    w = (torch.randn(v, d, device="cuda", generator=g) * 0.125).bfloat16().requires_grad_(need_w)
    t = torch.randint(0, v, (n,), device="cuda", generator=g)
    up = torch.randn(n, device="cuda", generator=g)
    lp = softcap_linear_logp(h, w, t, cap=20.0, multiplier=MULT, backend=backend)
    lp.backward(up)
    out = [lp.detach().view(torch.int32), h.grad.view(torch.int16)]
    if need_w:
        out.append(w.grad.view(torch.int16))
    return out


@pytest.mark.parametrize("n", [1, 300, 1537, 4097])
@pytest.mark.parametrize("need_w", [True, False])
def test_overlay_backward_bytes_equal_reference(monkeypatch, n, need_w):
    from rl_engine.ops import muse_overlay as overlay

    overlay._reset_for_tests()
    off = _run(monkeypatch, False, n, 16384 + 300, 64, need_w, seed=n)
    assert overlay.ran() == ()
    on = _run(monkeypatch, True, n, 16384 + 300, 64, need_w, seed=n)
    assert overlay.ran() == (("lmhead_logp", "backward"), ("lmhead_logp", "forward"))
    overlay._reset_for_tests()
    assert len(on) == len(off)
    for a, b in zip(on, off, strict=True):
        assert torch.equal(a, b)
