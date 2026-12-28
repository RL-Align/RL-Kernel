# SPDX-License-Identifier: Apache-2.0
"""RL_KERNEL_MUSE_OVERLAY (``rl_engine.ops.muse_overlay``): the lmhead_logp overlay forward kernel
is selected only when switched on; OFF is the reference. The L1 model's forward-evidence
``kernel_ids`` name every selected op.

CPU-only: the extension module is replaced by a stand-in whose two forward entries record
which one ran, so the dispatch of the TP1 backend and of the vocabulary-parallel partial
forward is checked without a GPU. The kernel bits are the GPU overlay gate's evidence.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import rl_engine.backends.cuda.logprob.softcap_linear_logp as cuda_softcap
import rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp as vpsl
from rl_engine.backends.extension import sm100_build
from rl_engine.ops import muse_overlay as overlay

REF = "fused_softcap_linear_logp_sm90"
SM100 = sm100_build()
no_reference = pytest.mark.skipif(SM100, reason="an SM100 build has no reference path; it raises")
OVL = overlay.LMHEAD_LOGP.entry_points[0]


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

    backward = {name: object() for name in overlay.LMHEAD_LOGP.entry_points[1:]}
    return SimpleNamespace(**{REF: entry(REF), OVL: entry(OVL)}, **backward)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(overlay.OVERLAY_ENV, raising=False)
    monkeypatch.delenv(overlay.OVERLAY_OPS_ENV, raising=False)
    overlay._reset_for_tests()
    yield
    overlay._reset_for_tests()


@pytest.fixture
def fake_c(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(cuda_softcap, "_C", _fake_c(calls))
    return calls


def _hidden(rows=4, dim=64):
    return torch.zeros(rows, dim, dtype=torch.bfloat16)


@no_reference
@pytest.mark.parametrize("env", [None, "0", ""])
def test_default_off_selects_reference(fake_c, monkeypatch, env):
    if env is not None:
        monkeypatch.setenv(overlay.OVERLAY_ENV, env)
    kernel, ran = cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    assert kernel is getattr(cuda_softcap._C, REF) and not ran
    assert overlay.kernel_ids() == () and overlay.ran() == ()


@pytest.mark.parametrize("env", ["true", "on", "2"])
def test_switch_value_other_than_0_or_1_raises(fake_c, monkeypatch, env):
    monkeypatch.setenv(overlay.OVERLAY_ENV, env)
    with pytest.raises(ValueError, match="must be 0 or 1"):
        cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)


@pytest.mark.parametrize(
    "ops", [None, "all", "lmhead_logp", " lmhead_logp , ", "lmhead_logp.forward,gated_attn"]
)
def test_on_selects_overlay_symbol(fake_c, monkeypatch, ops):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    if ops is not None:
        monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, ops)
    kernel, ran = cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    assert kernel is getattr(cuda_softcap._C, OVL) and ran


def test_unknown_op_fails_closed(fake_c, monkeypatch):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "lmhead_logp,lmhead_lgop")
    with pytest.raises(ValueError, match="known entries"):
        cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "lmhead_logp.bwd")
    with pytest.raises(ValueError, match="known entries"):
        cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)


def test_missing_overlay_symbol_fails_closed(monkeypatch):
    monkeypatch.setattr(cuda_softcap, "_C", SimpleNamespace(**{REF: object()}))
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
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
    if SM100:
        if hidden.size(0) == 0:  # the SM100 kernel takes an empty batch itself
            assert cuda_softcap.softcap_forward_kernel(hidden, bias, cap)[1]
            return
        with pytest.raises(RuntimeError, match="refusing any other path"):
            cuda_softcap.softcap_forward_kernel(hidden, bias, cap)
        return
    kernel, ran = cuda_softcap.softcap_forward_kernel(hidden, bias, cap)
    assert kernel is getattr(cuda_softcap._C, REF) and not ran


@no_reference
def test_other_op_list_turns_lmhead_back_to_reference(fake_c, monkeypatch):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "gated_attn,res_f1")
    kernel, ran = cuda_softcap.softcap_forward_kernel(_hidden(), None, 20.0)
    assert kernel is getattr(cuda_softcap._C, REF) and not ran


@no_reference
@pytest.mark.parametrize("on", [False, True])
def test_vocab_parallel_partial_forward_dispatch(fake_c, monkeypatch, on):
    if on:
        monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    x, w = _hidden(), torch.zeros(256, 64, dtype=torch.bfloat16)
    projections: list[torch.Tensor] = []
    parts = vpsl._partial_forward(x, w, torch.zeros(4, dtype=torch.long), "cuda", projections)
    assert len(parts) == 3 and len(projections) == 1
    assert fake_c == [OVL if on else REF]
    assert overlay.ran() == ((("lmhead_logp", "forward"),) if on else ())


def test_kernel_id_logged_once(fake_c, monkeypatch, capsys):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    for _ in range(3):
        overlay.note_ran("lmhead_logp", "forward")
    kernel_id = overlay.LMHEAD_LOGP.kernel_id(("forward",))
    symbol = OVL if SM100 else "softcap_linear_logp_wgmma_sm90_kernel"
    commit = overlay.LMHEAD_LOGP.commit[:9]
    assert SM100 or commit == "9f52c6809"
    assert kernel_id == f"muse_overlay.lmhead_logp@{commit}{{forward}}[{symbol}]"
    err = capsys.readouterr().err
    assert err.count("[rlk-muse-overlay]") == 1
    assert f"op=lmhead_logp path=forward commit={overlay.LMHEAD_LOGP.commit}" in err
    assert f"kernel_id={kernel_id}" in err
    assert overlay.readback()["ran"] == {"lmhead_logp.forward": 3}


def _fake_model(l1="cuda", head="cuda"):
    return SimpleNamespace(
        kernels=SimpleNamespace(backend=l1, gen2=frozenset()), head=SimpleNamespace(backend=head)
    )


def test_model_kernel_ids_readback(monkeypatch):
    from rl_engine.models.muse_glimmer.model import MuseModel

    ids = MuseModel.kernel_ids.fget
    base = ("muse_glimmer.l1[cuda]", "muse_glimmer.head.selected_logprob[cuda]")
    assert ids(_fake_model()) == base
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    every = tuple(overlay.OPS[n].kernel_id() for n in sorted(overlay.DEFAULT_OPS))
    assert ids(_fake_model()) == base + every
    # The ids depend only on the switch and the backends (trainer and rollout report the same).
    assert overlay.ran() == ()
    # A Triton head runs the reference head; Triton layers run no CUDA layer overlay.
    assert overlay.LMHEAD_LOGP.kernel_id() not in ids(_fake_model(head="triton"))
    assert ids(_fake_model(l1="triton", head="triton")) == (
        "muse_glimmer.l1[triton]",
        "muse_glimmer.head.selected_logprob[triton]",
    )
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "lmhead_logp,gated_attn.decode")
    assert ids(_fake_model()) == base + (
        overlay.GATED_ATTN.kernel_id(("decode",)),
        overlay.LMHEAD_LOGP.kernel_id(),
    )


# Backward: lmhead_logp.backward routes a bias-free SM90 call to the bounded-scratch backward.
import rl_engine.backends.cuda.logprob.softcap_backward_sm90 as bounded  # noqa: E402


def _route():
    w = torch.zeros(256, 64, dtype=torch.bfloat16)
    return cuda_softcap.softcap_backward_route(_hidden(), w, None, torch.bfloat16, torch.bfloat16)


@pytest.mark.parametrize("env,ops", [(None, None), ("0", None), ("1", "lmhead_logp.forward")])
def test_backward_route_off_is_reference(fake_c, monkeypatch, env, ops):
    if env is not None:
        monkeypatch.setenv(overlay.OVERLAY_ENV, env)
    if ops is not None:
        monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, ops)
    monkeypatch.setattr(bounded, "_ext", lambda: pytest.fail("must not look up the kernels"))
    if SM100:
        with pytest.raises(RuntimeError, match="refusing any other path"):
            _route()
    else:
        assert _route() is False
    assert overlay.ran() == ()


@pytest.mark.parametrize("ops", [None, "lmhead_logp", "lmhead_logp.backward"])
def test_backward_route_missing_kernels_fails_closed(monkeypatch, ops):
    monkeypatch.setattr(cuda_softcap, "_C", SimpleNamespace(**{REF: object(), OVL: object()}))
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    if ops is not None:
        monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, ops)
    with pytest.raises(RuntimeError, match=bounded._DW):
        _route()


def test_backward_route_out_of_scope_is_reference(fake_c, monkeypatch):
    # CPU tensors (and any call bounded_backward_applies rejects) keep the reference backward.
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "lmhead_logp.backward")
    monkeypatch.setattr(bounded, "_ext", lambda: object())
    if SM100:
        with pytest.raises(RuntimeError, match="refusing any other path"):
            _route()
        return
    assert _route() is False


def test_backward_kernel_id_and_log(fake_c, monkeypatch, capsys):
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    for _ in range(2):
        overlay.note_ran("lmhead_logp", "backward")
    kernel_id = overlay.LMHEAD_LOGP.kernel_id(("backward",))
    commit = overlay.LMHEAD_LOGP.commit[:9]
    assert kernel_id.startswith(f"muse_overlay.lmhead_logp@{commit}{{backward}}[")
    assert (bounded._DW if SM100 else "softcap_dw_wgmma_sm90_kernel") in kernel_id
    err = capsys.readouterr().err
    assert err.count("[rlk-muse-overlay]") == 1 and f"kernel_id={kernel_id}" in err
    assert overlay.readback()["ran"] == {"lmhead_logp.backward": 2}
    # Forward evidence names the selected paths (switch only), not what ran.
    assert overlay.LMHEAD_LOGP.kernel_id() in overlay.kernel_ids()
    monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, "lmhead_logp.forward")
    assert overlay.kernel_ids() == (overlay.LMHEAD_LOGP.kernel_id(("forward",)),)


# One-pass head: lmhead_logp.sample exists on SM100 builds only.
def _head(world=1, backend="cuda"):
    from rl_engine.models.muse_glimmer.head import MuseHead

    config = SimpleNamespace(softcap=20.0, output_multiplier=0.5)
    weights = SimpleNamespace(lm_head=None, config=config, tp=SimpleNamespace(world=world))
    return MuseHead(weights, backend=backend, ops=frozenset({"seg8"}))


@pytest.mark.parametrize(
    "env,ops,sm100",
    [
        (None, None, False),
        ("1", None, True),
        ("1", "lmhead_logp", True),
        ("1", "lmhead_logp.sample,lmhead_logp.forward", True),
        ("1", "lmhead_logp.forward,lmhead_logp.backward", False),
        ("1", "gated_attn", False),
    ],
)
def test_one_pass_head_route(monkeypatch, env, ops, sm100):
    if env is not None:
        monkeypatch.setenv(overlay.OVERLAY_ENV, env)
    if ops is not None:
        monkeypatch.setenv(overlay.OVERLAY_OPS_ENV, ops)
    if not SM100:
        assert "sample" not in overlay.LMHEAD_LOGP.paths
        if ops is not None and "sample" in ops:
            with pytest.raises(ValueError, match="known entries"):
                overlay.active_ops()
        else:
            assert not _head().one_pass
        return
    assert _head().one_pass is sm100
    assert not _head(world=2).one_pass and not _head(backend="triton").one_pass


@pytest.mark.skipif(not SM100, reason="SM90 builds have no one-pass kernels")
def test_one_pass_head_missing_kernels_fail_closed(monkeypatch):
    monkeypatch.setattr(cuda_softcap, "_C", SimpleNamespace(**{OVL: object()}))
    monkeypatch.setenv(overlay.OVERLAY_ENV, "1")
    with pytest.raises(RuntimeError, match="softcap_sampled_logp_sm100"):
        cuda_softcap.softcap_sample(_hidden(), _hidden(8), cap=20.0, multiplier=1.0)
