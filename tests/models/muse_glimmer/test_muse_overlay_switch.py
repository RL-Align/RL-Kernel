# SPDX-License-Identifier: Apache-2.0
"""RL_KERNEL_MUSE_OVERLAY selects the lmhead_logp overlay forward kernel; OFF is the reference.

CPU-only: the extension module is replaced by a stand-in whose two forward entries record
which one ran, so the dispatch of the TP1 backend and of the vocabulary-parallel partial
forward is checked without a GPU. The kernel bits are the kernel loop's GPU evidence.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import rl_engine.backends.cuda.logprob.softcap_linear_logp as cuda_softcap
import rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp as vpsl
import rl_engine.runtime.muse_overlay as overlay

REF = "fused_softcap_linear_logp_sm90"
OVL = overlay.INTEGRATED_OPS["lmhead_logp"].symbol


def _fake_c(calls):
    def entry(name):
        def run(*args):
            calls.append(name)
            n = args[0].size(0)
            if len(args) > 6 and args[6]:
                parts = [torch.zeros(1, n) for _ in range(3)]
                return parts + [torch.zeros(n, 1)] if args[7] else parts
            return torch.zeros(n), torch.zeros(n)

        return run

    return SimpleNamespace(**{REF: entry(REF), OVL: entry(OVL)})


@pytest.fixture
def fake_c(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(cuda_softcap, "_C", _fake_c(calls))
    monkeypatch.setattr(overlay, "_used", {})
    monkeypatch.setattr(overlay, "_used_backward", {})
    monkeypatch.delenv(overlay.OVERLAY_ENV, raising=False)
    monkeypatch.delenv(overlay.OVERLAY_OPS_ENV, raising=False)
    return calls


def _hidden(rows=4, dim=64):
    return torch.zeros(rows, dim, dtype=torch.bfloat16)


@pytest.mark.parametrize("env", [None, "0", "off", ""])
def test_default_off_selects_reference(fake_c, monkeypatch, env):
    if env is not None:
        monkeypatch.setenv(overlay.OVERLAY_ENV, env)
    kernel, ran = cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    assert kernel is getattr(cuda_softcap._C, REF) and not ran
    assert overlay.overlay_kernel_ids() == ()


@pytest.mark.parametrize("ops", [None, "lmhead_logp", " lmhead_logp , "])
def test_on_selects_overlay_symbol(fake_c, monkeypatch, ops):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    if ops is not None:
        monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, ops)
    kernel, ran = cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    assert kernel is getattr(cuda_softcap._C, OVL) and ran


def test_unknown_op_fails_closed(fake_c, monkeypatch):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "lmhead_logp,lmhead_lgop")
    with pytest.raises(ValueError, match="unknown overlay ops"):
        cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)


def test_missing_overlay_symbol_fails_closed(monkeypatch):
    monkeypatch.setattr(cuda_softcap, "_C", SimpleNamespace(**{REF: object()}))
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.delenv(overlay.OVERLAY_OPS_ENV, raising=False)
    with pytest.raises(RuntimeError, match=OVL):
        cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)


@pytest.mark.parametrize(
    "hidden,bias,cap",
    [
        (_hidden(rows=0), None, 20.0),
        (_hidden(dim=48), None, 20.0),
        (_hidden(), torch.zeros(8, dtype=torch.bfloat16), 20.0),
        (_hidden(), None, 30.0),
    ],
)
def test_out_of_scope_calls_run_reference(fake_c, monkeypatch, hidden, bias, cap):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    kernel, ran = cuda_softcap.softcap_forward_kernel(hidden, bias, cap)
    assert kernel is getattr(cuda_softcap._C, REF) and not ran


def test_other_op_list_turns_lmhead_back_to_reference(fake_c, monkeypatch):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setitem(overlay.INTEGRATED_OPS, "other", overlay.INTEGRATED_OPS["lmhead_logp"])
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "other")
    kernel, ran = cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    assert kernel is getattr(cuda_softcap._C, REF) and not ran


@pytest.mark.parametrize("on", [False, True])
def test_vocab_parallel_partial_forward_dispatch(fake_c, monkeypatch, on):
    if on:
        monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    x, w = _hidden(), torch.zeros(256, 64, dtype=torch.bfloat16)
    projections: list[torch.Tensor] = []
    parts = vpsl._partial_forward(x, w, torch.zeros(4, dtype=torch.long), "cuda", projections)
    assert len(parts) == 3 and len(projections) == 1
    assert fake_c == [OVL if on else REF]
    want = (overlay.INTEGRATED_OPS["lmhead_logp"].kernel_id,) if on else ()
    assert overlay.overlay_kernel_ids() == want


def test_kernel_id_recorded_once(fake_c, monkeypatch, caplog):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    with caplog.at_level("WARNING", logger=overlay.__name__):
        for _ in range(3):
            overlay.note_overlay_ran("lmhead_logp")
    kernel_id = overlay.INTEGRATED_OPS["lmhead_logp"].kernel_id
    assert kernel_id == f"overlay.lmhead_logp@{overlay.LMHEAD_COMMIT[:12]}:{OVL}"
    assert overlay.overlay_kernel_ids() == (kernel_id,)
    assert sum(kernel_id in r.getMessage() for r in caplog.records) == 1


def test_model_kernel_ids_readback(fake_c, monkeypatch):
    from rl_engine.models.muse_glimmer.model import MuseModel

    fake = SimpleNamespace(
        kernels=SimpleNamespace(backend="cuda"), head=SimpleNamespace(backend="cuda")
    )
    base = (
        "muse_glimmer.l1[cuda]",
        "muse_glimmer.head.selected_logprob[cuda]",
    )
    assert MuseModel.kernel_ids.fget(fake) == base
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    overlay.note_overlay_ran("lmhead_logp")
    assert MuseModel.kernel_ids.fget(fake) == base + (
        overlay.INTEGRATED_OPS["lmhead_logp"].kernel_id,
    )


# Backward: the same switch routes a bias-free SM90 call to the bounded-scratch backward.
import rl_engine.backends.cuda.logprob.softcap_backward_sm90 as bounded  # noqa: E402


@pytest.mark.parametrize("env", [None, "0"])
def test_backward_route_off_is_reference(fake_c, monkeypatch, env):
    if env is not None:
        monkeypatch.setenv(overlay.OVERLAY_ENV, env)
    monkeypatch.setattr(bounded, "_ext", lambda: pytest.fail("must not look up the kernels"))
    w = torch.zeros(256, 64, dtype=torch.bfloat16)
    route = cuda_softcap.softcap_backward_route(_hidden(), w, None, torch.bfloat16, torch.bfloat16)
    assert route is False
    assert overlay.overlay_backward_kernel_ids() == ()


def test_backward_route_missing_kernels_fails_closed(fake_c, monkeypatch):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setattr(bounded, "_ext", lambda: None)
    w = torch.zeros(256, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="bounded backward"):
        cuda_softcap.softcap_backward_route(_hidden(), w, None, torch.bfloat16, torch.bfloat16)


def test_backward_route_out_of_scope_is_reference(fake_c, monkeypatch):
    # CPU tensors (and any call bounded_backward_applies rejects) keep the reference backward.
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setattr(bounded, "_ext", lambda: object())
    w = torch.zeros(256, 64, dtype=torch.bfloat16)
    route = cuda_softcap.softcap_backward_route(_hidden(), w, None, torch.bfloat16, torch.bfloat16)
    assert route is False


def test_backward_route_other_op_list_is_reference(fake_c, monkeypatch):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setitem(overlay.INTEGRATED_OPS, "other", overlay.INTEGRATED_OPS["lmhead_logp"])
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "other")
    monkeypatch.setattr(bounded, "_ext", lambda: pytest.fail("must not look up the kernels"))
    w = torch.zeros(256, 64, dtype=torch.bfloat16)
    assert not cuda_softcap.softcap_backward_route(
        _hidden(), w, None, torch.bfloat16, torch.bfloat16
    )


def test_backward_kernel_id_is_not_forward_evidence(fake_c, monkeypatch, caplog):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    with caplog.at_level("WARNING", logger=overlay.__name__):
        for _ in range(3):
            overlay.note_overlay_backward_ran("lmhead_logp")
    kernel_id = overlay.BACKWARD_KERNELS["lmhead_logp"].kernel_id
    assert kernel_id == (
        f"overlay.lmhead_logp_bwd@{overlay.LMHEAD_COMMIT[:12]}:bounded_softcap_backward_sm90"
    )
    assert overlay.overlay_backward_kernel_ids() == (kernel_id,)
    assert overlay.overlay_kernel_ids() == ()
    assert sum(kernel_id in r.getMessage() for r in caplog.records) == 1
