# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gen-2 switch of the L1 model (``gen2.py``), CPU: the environment parsing, the contract id and
the dispatch. With ``RL_KERNEL_MUSE_GEN2=1`` every dense projection (q/k/v/attention gate, o,
MLP gate/up, down, the sampling ``lm_head``) reaches the seg8 symbol and none the fixed-leaf
one, its backward is the dX-only cuBLASLt symbol; off, nothing changes. The seg8 and cuBLASLt
symbols are stubbed here (they are SM90 kernels); ``test_l1_gen2_gpu.py`` runs them."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators import seg8_sm100
from rl_engine.models.muse_glimmer import gen2
from rl_engine.models.muse_glimmer import head as head_mod
from rl_engine.models.muse_glimmer import model as model_mod
from rl_engine.models.muse_glimmer.lora import MuseLora, MuseLoraConfig, init_adapters
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from tests.models.muse_glimmer.l1_toy import run_chunks, tokens, toy_model

VOCAB = 512
LAYERS = 4
PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "gate_proj",
    "o_proj",
    "mlp_gate_proj",
    "mlp_up_proj",
    "mlp_down_proj",
)
BASE = "rlk.muse.l1.test"


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(gen2.GEN2_ENV, raising=False)
    monkeypatch.delenv(gen2.GEN2_OPS_ENV, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    ("flag", "ops", "want"),
    (
        (None, None, frozenset()),
        ("0", None, frozenset()),
        ("", "seg8", frozenset()),  # ops are ignored while the switch is off
        ("1", None, frozenset(gen2.OPS)),
        ("1", " seg8 ", frozenset({"seg8"})),
        ("1", "resf1,seg8", frozenset({"seg8", "resf1"})),
    ),
)
def test_active_ops(clean_env, flag, ops, want):
    if flag is not None:
        clean_env.setenv(gen2.GEN2_ENV, flag)
    if ops is not None:
        clean_env.setenv(gen2.GEN2_OPS_ENV, ops)
    assert gen2.active_ops() == want


@pytest.mark.parametrize(
    ("flag", "ops", "error"),
    (
        ("yes", None, ValueError),
        ("1", ",", ValueError),
        ("1", "seg8,bogus", ValueError),
        ("1", "lora", ValueError),  # lora's B == 0 is the seg8 base: needs seg8
        ("1", "qkvg", ValueError),  # qkvg needs seg8
        ("1", "resf1", ValueError),  # resf1 is the seg8 o/down group: needs seg8
    ),
)
def test_active_ops_fail_closed(clean_env, flag, ops, error):
    clean_env.setenv(gen2.GEN2_ENV, flag)
    if ops is not None:
        clean_env.setenv(gen2.GEN2_OPS_ENV, ops)
    with pytest.raises(error):
        gen2.active_ops()


def test_contract_id_and_kernel_ids():
    assert gen2.strict_contract(BASE, frozenset()) == BASE
    assert gen2.strict_contract(BASE, frozenset({"seg8"})) == BASE + gen2.CONTRACT_PREFIX + "seg8v1"
    assert gen2.kernel_ids(frozenset()) == ()
    (kid,) = gen2.kernel_ids(frozenset({"seg8"}))
    assert kid == (
        f"muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm100.v1@{seg8_sm100.SOURCE_ID[:9]}]"
        if gen2.SM100
        else "muse_glimmer.gen2.seg8[rlkernel.gemm.seg8_fp32_sm90.v1@430612656]"
    )
    (rb,) = gen2.readback(frozenset({"seg8"}))
    assert rb["commit"] == gen2.OPS["seg8"].commit and rb["backward"].startswith("dX:")
    both = frozenset({"resf1", "seg8"})
    assert gen2.strict_contract(BASE, both) == BASE + gen2.CONTRACT_PREFIX + "seg8v1.resf1v1"
    assert [r["op"] for r in gen2.readback(both)] == ["seg8", "resf1"]
    assert gen2.kernel_ids(both)[1] == (
        f"muse_glimmer.gen2.resf1[{gen2.OPS['resf1'].kernel_id}@6e10bd8ef]"
    )


def test_trainable_base_weight_is_refused():
    w = torch.zeros(8, 512, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(NotImplementedError):
        gen2.seg8_dense_linear(torch.zeros(2, 512, dtype=torch.bfloat16), w)


class _Calls:
    """Stubs for the SM90 symbols plus a spy on the fixed-leaf ones: who ran which weight."""

    def __init__(self, monkeypatch):
        self.seg8, self.dx, self.fixed = [], [], []

        def seg8(x, w):
            assert not torch.is_grad_enabled() or not (x.requires_grad or w.requires_grad)
            self.seg8.append(w.data_ptr())
            return fixed_leaf_linear(x, w, backend="reference")

        def dx(g, w):
            self.dx.append(w.data_ptr())
            return torch.mm(g, w)

        def fixed(x, w, *, backend):
            self.fixed.append(w.data_ptr())
            return fixed_leaf_linear(x, w, backend=backend)

        monkeypatch.setattr(gen2, "seg8_linear", seg8)
        monkeypatch.setattr(gen2, "_cublaslt_dx", dx)
        monkeypatch.setattr(model_mod, "fixed_leaf_linear", fixed)
        monkeypatch.setattr(head_mod, "fixed_leaf_linear", fixed)

    def clear(self):
        self.seg8.clear()
        self.dx.clear()
        self.fixed.clear()


def _projection_ptrs(model):
    return {getattr(w, name).data_ptr() for w in model.weights.layers for name in PROJECTIONS}


def _run(model, ids, lora_tensors):
    """Trainer forward + backward with LoRA masters; base-model paged prefill + decode and its
    sampling logits."""
    masters = {n: t.clone().requires_grad_(True) for n, t in lora_tensors.items()}
    lora = MuseLora.from_tensors(masters, model.config, MuseLoraConfig())
    layout = MuseStepLayout.from_lens([len(ids)])
    hidden = model.forward_train(ids, layout, lora=lora)
    grads = torch.autograd.grad(
        model.selected_logprob(hidden[:-1], ids[1:]).sum(), list(masters.values())
    )
    with torch.no_grad():
        pool = model.new_kv_pool({"sliding_attention": 64, "full_attention": 64})
        pool.add("a")
        steps = [{"a": len(ids) - 2}, {"a": 1}, {"a": 1}]
        paged = run_chunks(model, pool, ["a"], {"a": ids}, steps)
        logits = model.head.logits(paged["a"])
    return hidden.detach(), grads, paged["a"], logits


def test_dispatch_on_picks_seg8_off_picks_fixed_leaf(clean_env, tmp_path):
    calls = _Calls(clean_env)
    off = toy_model(tmp_path / "off", layers=LAYERS, vocab=VOCAB)
    clean_env.setenv(gen2.GEN2_ENV, "1")
    clean_env.setenv(gen2.GEN2_OPS_ENV, "seg8")  # the toy runs backend "reference" (no qkvg)
    on = toy_model(tmp_path / "on", layers=LAYERS, vocab=VOCAB)  # same seed, same weights
    assert off.kernels.gen2 == frozenset() and on.kernels.gen2 == frozenset({"seg8"})
    assert off.kernel_ids == (
        "muse_glimmer.l1[reference]",
        "muse_glimmer.head.selected_logprob[reference]",
    )
    assert on.kernel_ids == off.kernel_ids + gen2.kernel_ids(frozenset({"seg8"}))
    assert (
        off.strict_contract(BASE) == BASE
        and on.strict_contract(BASE) == BASE + gen2.CONTRACT_PREFIX + "seg8v1"
    )
    assert off.readback_gen2() == [] and [r["op"] for r in on.readback_gen2()] == ["seg8"]

    ids = tokens(40, VOCAB, seed=1)
    adapters = init_adapters(off.config, MuseLoraConfig(), seed=2)
    g = torch.Generator().manual_seed(3)
    for name, t in adapters.items():
        if name.endswith("lora_B.weight"):
            t.copy_(torch.randn(t.shape, generator=g) * 0.05)

    calls.clear()
    out_off = _run(off, ids, adapters)
    assert calls.seg8 == [] and calls.dx == []
    assert _projection_ptrs(off) <= set(calls.fixed)
    assert off.weights.lm_head.data_ptr() in calls.fixed

    calls.clear()
    out_on = _run(on, ids, adapters)
    assert calls.fixed == [], "a base projection reached the fixed-leaf symbol with gen 2 on"
    assert _projection_ptrs(on) | {on.weights.lm_head.data_ptr()} == set(calls.seg8)
    # Backward: dX only, on every projection whose input carries a gradient (all but layer 0's
    # q/k/v/attention gate, whose input is the frozen embedding).
    first = on.weights.layers[0]
    frozen_input = {getattr(first, n).data_ptr() for n in PROJECTIONS[:4]}
    assert set(calls.dx) == _projection_ptrs(on) - frozen_input

    # The stub returns the fixed-leaf bytes, so the forwards agree: only the GEMM call moved.
    for a, b in ((out_off[0], out_on[0]), (out_off[2], out_on[2]), (out_off[3], out_on[3])):
        assert torch.equal(a, b)
    assert all(torch.isfinite(x).all() and x.abs().sum() > 0 for x in out_on[1])


def test_resf1_dispatch(clean_env, tmp_path):
    """Op resf1: no-grad o/down groups with a next norm reach the consumer symbol; autograd
    forwards and the last layer's post-norm + add do not. The consumer stub returns the F1
    bytes, so the outputs equal the seg8-only model's (the GPU gate checks the real kernel)."""
    _Calls(clean_env)
    consumer = []

    def in_scope(hidden, residual, post_w, pre_w, backend):
        return not (torch.is_grad_enabled() and (hidden.requires_grad or residual.requires_grad))

    def kernel(h2, r2, post_w, pre_w, post_eps, pre_eps):
        consumer.append(h2.shape[0])
        return model_mod.fused_add_norm(
            h2, r2, post_w, pre_w, post_eps=post_eps, pre_eps=pre_eps, backend="reference"
        )

    clean_env.setattr(gen2, "_resf1_in_scope", in_scope)
    clean_env.setattr(gen2, "_resf1_kernel", kernel)
    clean_env.setenv(gen2.GEN2_ENV, "1")
    clean_env.setenv(gen2.GEN2_OPS_ENV, "seg8")
    plain = toy_model(tmp_path / "plain", layers=LAYERS, vocab=VOCAB)
    clean_env.setenv(gen2.GEN2_OPS_ENV, "seg8,resf1")
    fused = toy_model(tmp_path / "fused", layers=LAYERS, vocab=VOCAB)
    assert fused.kernels.gen2 == frozenset({"seg8", "resf1"})
    assert fused.strict_contract(BASE) == BASE + gen2.CONTRACT_PREFIX + "seg8v1.resf1v1"
    assert fused.kernel_ids == plain.kernel_ids + gen2.kernel_ids(frozenset({"resf1"}))

    ids = tokens(40, VOCAB, seed=1)
    adapters = init_adapters(plain.config, MuseLoraConfig(), seed=2)
    consumer.clear()
    out_plain = _run(plain, ids, adapters)
    assert consumer == []
    out_fused = _run(fused, ids, adapters)
    # Trainer forward (autograd): F1. Paged prefill (38 rows) + 2 decodes: 2 groups per layer,
    # minus the last layer's down (post-norm + add only).
    assert consumer == [38] * (2 * LAYERS - 1) + [1] * (2 * (2 * LAYERS - 1))
    for a, b in zip(out_plain, out_fused):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
        else:
            assert all(torch.equal(x, y) for x, y in zip(a, b))
    consumer.clear()
    with torch.no_grad():
        layout = MuseStepLayout.from_lens([len(ids)])
        h_plain = plain.forward_train(ids, layout)
        h_fused = fused.forward_train(ids, layout)
    assert consumer == [len(ids)] * (2 * LAYERS - 1)
    assert torch.equal(h_plain, h_fused)


def test_resf1_out_of_scope_runs_f1():
    h = torch.randn(3, 64).to(torch.bfloat16)
    r = torch.randn(3, 64).to(torch.bfloat16)
    w = torch.ones(64, dtype=torch.bfloat16)
    before = gen2.resf1_calls()
    got = gen2.resf1_add_norm(h, r, w, w, post_eps=1e-6, pre_eps=1e-6, backend="reference")
    want = model_mod.fused_add_norm(h, r, w, w, post_eps=1e-6, pre_eps=1e-6, backend="reference")
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    after = gen2.resf1_calls()
    assert after["f1"] == before["f1"] + 1 and after["res_f1"] == before["res_f1"]
