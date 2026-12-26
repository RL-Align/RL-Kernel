# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gen-2 LoRA switch (``gen2_lora``) dispatch on CPU, toy weights.

OFF (default) the model is bundle0's ``muse-lora-v1`` bit for bit; ON (``RL_KERNEL_MUSE_GEN2=1``
with ``lora`` and ``seg8`` in ``RL_KERNEL_MUSE_GEN2_OPS``) every adapted projection is one fused
``seg8_lora_fp32_sm90.v1`` call (k / v as one 2-slice call), forward and autograd backward, the
gen-1 delta refuses to run and the profile / readback / evidence name the gen-2 kernel. The SM90
kernels are replaced by a recording CPU stand-in here; their bytes are gated on the H100.
"""

from __future__ import annotations

import types

import pytest
import torch

from rl_engine.integrations.common.logprob_gate import check_forward_evidence
from rl_engine.models.muse_glimmer import gen2_lora
from rl_engine.models.muse_glimmer.lora import (
    PROFILE,
    MuseLora,
    MuseLoraConfig,
    adapter_sha256,
    export_adapters,
    init_adapters,
    install_adapters,
    lora_delta,
    lora_profile,
)
from rl_engine.models.muse_glimmer.model import TPContext
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.models.muse_glimmer.workload import MuseGlimmerWorkloadError
from tests.models.muse_glimmer.l1_toy import tokens, toy_model

VOCAB = 512
LAYERS = 2
CFG = MuseLoraConfig()


@pytest.fixture(scope="module")
def model2(tmp_path_factory):
    return toy_model(tmp_path_factory.mktemp("g2lora") / "ckpt", layers=LAYERS)


def _bits(t):
    return t.contiguous().view(torch.int16)


def _adapters(model, seed, b_std=0.05):
    tensors = init_adapters(model.config, CFG, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    for name, t in tensors.items():
        if name.endswith("lora_B.weight") and b_std:
            t.copy_(torch.randn(t.shape, generator=g) * b_std)
    return tensors


class _Prep:
    def __init__(self, w, a, b, slices, backward):
        assert w.dtype == a.dtype == b.dtype == torch.bfloat16
        self.w, self.a, self.b, self.slices, self.backward = w, a, b, slices, backward
        self.n, self.k = w.shape
        self.u, self.r = a.size(0), a.size(0) // slices
        self.ns = self.n // slices


def _fake_backend(calls):
    """FP64 composition with the contract's roundings (u, v, y, dX, dA, dB in BF16)."""

    def bd(p):  # block-diagonal B [N, U]
        out = torch.zeros(p.n, p.u, dtype=torch.float64)
        for i in range(p.slices):
            rows, cols = slice(i * p.ns, (i + 1) * p.ns), slice(i * p.r, (i + 1) * p.r)
            out[rows, cols] = p.b[rows].double()
        return out

    def lora_prep(w, a, b, slices, *, backward=False, forward=True):
        assert forward or backward
        calls.append(("prep", tuple(w.shape), slices, backward))
        return _Prep(w, a, b, slices, backward)

    def lora_forward(x, s, p, *, segments, write_u=False, ride="auto"):
        calls.append(("fwd", tuple(p.w.shape), p.slices, x.size(0)))
        u = (x.double() @ p.a.double().t()).to(torch.bfloat16)
        y = x.double() @ p.w.double().t() + s * (u.double() @ bd(p).t())
        return y.to(torch.bfloat16), (u if write_u else None)

    def lora_dx(g, s, p, *, segments, ride="auto"):
        assert p.backward
        calls.append(("dx", tuple(p.w.shape), p.slices, g.size(0)))
        v = (s * (g.double() @ bd(p))).to(torch.bfloat16)
        dx = g.double() @ p.w.double() + v.double() @ p.a.double()
        return dx.to(torch.bfloat16), v

    def lora_grads(x, g, u, v, s, p, *, pad_to=None):
        if pad_to is not None:  # the backend zero-pads the tokens to pad_to
            x, g, u, v = (torch.nn.functional.pad(t, (0, 0, 0, pad_to - t.size(0))) for t in (x, g, u, v))
        calls.append(("grads", tuple(p.w.shape), p.slices, x.size(0)))
        assert x.size(0) % 512 == 0  # tokens padded for the token reductions
        db_full = g.double().t() @ u.double() * s
        db = torch.cat(
            [db_full[i * p.ns:(i + 1) * p.ns, i * p.r:(i + 1) * p.r] for i in range(p.slices)]
        )
        da = v.double().t() @ x.double()
        return da.to(torch.bfloat16), db.to(torch.bfloat16)

    return types.SimpleNamespace(
        lora_prep=lora_prep, lora_forward=lora_forward, lora_dx=lora_dx, lora_grads=lora_grads
    )


@pytest.fixture
def gen2_on(monkeypatch):
    calls = []
    monkeypatch.setattr(gen2_lora, "_be", lambda: _fake_backend(calls))
    monkeypatch.setattr(gen2_lora, "_CACHE", {})
    monkeypatch.setenv(gen2_lora.GEN2_ENV, "1")
    monkeypatch.setenv(gen2_lora.GEN2_OPS_ENV, "seg8,lora")
    return calls


def test_switch_parsing(monkeypatch):
    monkeypatch.delenv(gen2_lora.GEN2_ENV, raising=False)
    monkeypatch.delenv(gen2_lora.GEN2_OPS_ENV, raising=False)
    assert gen2_lora.gen2_ops() == frozenset() and not gen2_lora.lora_active()
    assert lora_profile() == PROFILE and gen2_lora.lora_readback_fields() == {}
    monkeypatch.setenv(gen2_lora.GEN2_ENV, "1")
    assert gen2_lora.gen2_ops() == frozenset(gen2_lora.GEN2_OPS) and gen2_lora.lora_active()
    assert lora_profile() == f"muse-lora-v1+gen2.lora.{gen2_lora.LORA_CONTRACT}"
    assert gen2_lora.lora_readback_fields()["kernel"] == f"rlkernel.gemm.{gen2_lora.LORA_CONTRACT}"
    monkeypatch.setenv(gen2_lora.GEN2_OPS_ENV, "seg8,qkvg")
    assert not gen2_lora.lora_active() and lora_profile() == PROFILE
    monkeypatch.setenv(gen2_lora.GEN2_OPS_ENV, "lora")
    # One switch (gen2.active_ops): its ValueError, same fail-closed rules.
    with pytest.raises(ValueError, match="needs op 'seg8'"):
        gen2_lora.lora_active()
    monkeypatch.setenv(gen2_lora.GEN2_OPS_ENV, "seg8,lora,nope")
    with pytest.raises(ValueError, match="unknown ops"):
        gen2_lora.gen2_ops()
    monkeypatch.setenv(gen2_lora.GEN2_ENV, "yes")
    with pytest.raises(ValueError):
        gen2_lora.gen2_ops()


def test_off_is_bundle0(model2, monkeypatch):
    """Switch OFF: no gen-2 call, and the toy forward equals the forward with the switch absent."""
    monkeypatch.setattr(gen2_lora, "_be", lambda: pytest.fail("gen-2 backend used while OFF"))
    ids = tokens(70, VOCAB, seed=2)
    layout = MuseStepLayout.from_lens([40, 30])
    lora = MuseLora.from_tensors(_adapters(model2, 3), model2.config, CFG)
    monkeypatch.delenv(gen2_lora.GEN2_ENV, raising=False)
    with torch.no_grad():
        want = model2.forward_train(ids, layout, lora=lora)
    for env in ({gen2_lora.GEN2_ENV: "0"}, {gen2_lora.GEN2_ENV: "1",
                                            gen2_lora.GEN2_OPS_ENV: "seg8,qkvg,gateup,resf1"}):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        with torch.no_grad():
            got = model2.forward_train(ids, layout, lora=lora)
        assert torch.equal(_bits(got), _bits(want))


def test_on_routes_every_adapted_projection_forward_and_backward(model2, gen2_on):
    calls = gen2_on
    ids = tokens(70, VOCAB, seed=4)
    layout = MuseStepLayout.from_lens([40, 30])
    masters = {n: t.clone().requires_grad_(True) for n, t in _adapters(model2, 5).items()}
    lora = MuseLora.from_tensors(masters, model2.config, CFG)
    hidden = model2.forward_train(ids, layout, lora=lora)
    fwd = [c for c in calls if c[0] == "fwd"]
    # Per layer: q, (k|v) as one 2-slice call, o, gate, up, down.
    assert len(fwd) == LAYERS * 6 and sum(c[2] == 2 for c in fwd) == LAYERS
    logp = model2.selected_logprob(hidden[:-1], ids[1:])
    grads = torch.autograd.grad(logp.sum(), list(masters.values()))
    assert len([c for c in calls if c[0] == "dx"]) == LAYERS * 6
    assert len([c for c in calls if c[0] == "grads"]) == LAYERS * 6
    assert all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in grads)
    # B's gradient is non-zero where A x is (masters start at A != 0).
    assert any(g.abs().sum() > 0 for n, g in zip(masters, grads, strict=True) if "lora_B" in n)


def test_on_trainer_masters_equal_installed_adapters(model2, gen2_on):
    ids = tokens(90, VOCAB, seed=6)
    layout = MuseStepLayout.from_lens([90])
    masters = {n: t.clone().requires_grad_(True) for n, t in _adapters(model2, 7).items()}
    lora = MuseLora.from_tensors(masters, model2.config, CFG)
    train = model2.forward_train(ids, layout, lora=lora).detach()
    exported = export_adapters(lora)
    record = install_adapters(model2, exported, CFG, weight_version=1)
    try:
        assert record["profile"] == lora_profile() != PROFILE
        assert record["kernel_commit"] == gen2_lora.LORA_KERNEL_COMMIT
        assert all(e["kernel"] == gen2_lora.LORA_KERNEL_ID
                   for e in model2.readback_installed_lora_adapters())
        with torch.no_grad():
            got = model2.forward_train(ids, layout)
            again = model2.forward_train(ids, layout)  # cached operands
        assert torch.equal(_bits(got), _bits(train)) and torch.equal(_bits(again), _bits(got))
        records = [
            model2.forward_evidence(side="trainer", engine="toy", mode="train", rows=90,
                                    lora=lora, adapter_sha256=adapter_sha256(exported),
                                    weight_version=1),
            model2.forward_evidence(side="rollout", engine="toy", mode="prefill", rows=90),
        ]
        assert any(lora_profile() in k for k in records[0]["kernel_ids"])
        assert check_forward_evidence(records, expected_layers=LAYERS)["status"] == "PASS"
    finally:
        model2.lora = None


def test_marker_catches_a_gen1_side(model2, gen2_on, monkeypatch):
    exported = export_adapters(MuseLora.from_tensors(_adapters(model2, 9), model2.config, CFG))
    install_adapters(model2, exported, CFG, weight_version=1)
    try:
        on = model2.forward_evidence(side="trainer", engine="toy", mode="train", rows=8,
                                     adapter_sha256=adapter_sha256(exported), weight_version=1)
        monkeypatch.setenv(gen2_lora.GEN2_ENV, "0")
        off = model2.forward_evidence(side="rollout", engine="toy", mode="prefill", rows=8)
        assert check_forward_evidence([on, off], expected_layers=LAYERS)["status"] != "PASS"
    finally:
        model2.lora = None


def test_on_refuses_gen1_delta_and_tp(model2, gen2_on):
    lora = MuseLora.from_tensors(_adapters(model2, 11), model2.config, CFG)
    f = lora[0].get("self_attn.q_proj")
    x = torch.zeros(3, f.spec.in_features, dtype=torch.bfloat16)
    with pytest.raises(MuseGlimmerWorkloadError, match="gen-1 delta must not run"):
        lora_delta(x, f.a, f.b, f.scale, None, f.spec, backend="reference")
    with pytest.raises(NotImplementedError, match="TP1 only"):
        gen2_lora.lora_linear(x, model2.weights.layers[0].q_proj, f, TPContext(object(), 0, 2))
