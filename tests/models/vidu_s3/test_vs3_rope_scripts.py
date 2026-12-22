# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 09/10 gate and survey helpers (RFC #1015), on CPU."""

from __future__ import annotations

import pathlib
import sys
import types

import pytest
import torch

from rl_engine.reference.vidu_s3.rope import RotaryPhases

SCRIPTS = pathlib.Path(__file__).resolve().parents[3] / "benchmarks" / "vidu_s3"
sys.path.insert(0, str(SCRIPTS))


@pytest.mark.parametrize("shape", [(4, 1), (4,), (3, 8)])
def test_a_wrong_shape_fails_the_accuracy_check(shape):
    from _rope_gate_common import Report

    rep = Report("t")
    assert not rep.close("bad", torch.ones(shape), torch.ones(4, 8), tol=1.0)
    assert rep.checks[-1]["pass"] is False
    assert rep.close("good", torch.ones(4, 8), torch.ones(4, 8), tol=0.0)


def test_an_empty_report_does_not_pass(monkeypatch):
    from _rope_gate_common import Report

    device = types.SimpleNamespace(name="none", major=0, minor=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: device)
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="0"))
    assert not Report("t").write(None)


def test_prior_art_adapters_process_every_head_once(monkeypatch):
    """vLLM and FlashInfer rotate Q and K per call; the adapters give each half of the heads."""
    survey = pytest.importorskip("prior_art_rope_qknorm")
    seen = []

    def fused(qkv, nq, nk, nv, d, eps, qw, kw, cache, neox, pos):
        seen.append((nq, nk, nv))
        t = qkv.view(qkv.shape[0], nq + nk + nv, d)
        t[:, :nq] *= 2
        t[:, nq : nq + nk] *= 3

    ops = types.SimpleNamespace(fused_qk_norm_rope=fused)
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(_custom_ops=ops))

    def rope(pos, q, k, d, cache, neox):
        seen.append((q.shape[1] // d, k.shape[1] // d))
        return q * 2, k * 3

    stub = types.SimpleNamespace(
        norm=types.SimpleNamespace(rmsnorm=lambda x, w, eps: x),
        rope=types.SimpleNamespace(apply_rope_with_cos_sin_cache=rope),
    )
    monkeypatch.setitem(sys.modules, "flashinfer", stub)
    x, w = torch.randn(5, 4, 128), torch.ones(128)
    phases = RotaryPhases(torch.ones(5, 64), torch.zeros(5, 64), (32, 48, 48))
    want = torch.cat((x[:, :2] * 2, x[:, 2:] * 3), 1)
    for factory in (survey.make_vllm, survey.make_flashinfer):
        run, _ = factory()
        assert torch.equal(run(x, w, phases, torch.zeros(1, 128), True), want)
    assert seen == [(2, 2, 2), (2, 2)]
