# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gen-2 op ``seg8`` on the GPU (SM90 or SM100, ``RL_KERNEL_MUSE_GEN2=1``): a toy with the real head
layout and seg8-compatible widths (every reduced dimension a multiple of 512). The gen-2 model
is checked against itself as the gen-1 tests check gen 1: train == prefill == chunked prefill ==
decode bitwise with LoRA (FP32 masters, BF16 transport, installed adapters), ``B == 0`` is the
base model, the backward is byte-identical run to run and with recompute, and each projection's
dX (cuBLASLt no-split-K) is FP64-accurate. No fixed-leaf symbol runs a base projection.

The backward needs the cuBLASLt no-split-K startup contract: run with
``CUBLASLT_WORKSPACE_SIZE=1 CUBLAS_WORKSPACE_CONFIG=:16:8``."""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.backends.extension import sm100_build
from rl_engine.integrations.common.logprob_gate import check_forward_evidence, compare_logprobs
from rl_engine.models.muse_glimmer import gen2
from rl_engine.models.muse_glimmer import model as model_mod
from rl_engine.models.muse_glimmer.lora import (
    MuseLora,
    MuseLoraConfig,
    adapter_sha256,
    export_adapters,
    init_adapters,
    install_adapters,
)
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.ops import muse_overlay
from rl_engine.ops.gemm.seg8_linear import seg8_linear
from tests.helpers.strict_build import strict_major
from tests.models.muse_glimmer.l1_toy import run_chunks, tokens, toy_model

pytestmark = [
    pytest.mark.skipif(not strict_major(), reason="needs SM90 or SM100 and its seg8 build"),
    pytest.mark.skipif(
        os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1"
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8",
        reason="the gen-2 dX backward needs CUBLASLT_WORKSPACE_SIZE=1 "
        "CUBLAS_WORKSPACE_CONFIG=:16:8",
    ),
]
VOCAB = 2048
DIMS = dict(hidden=512, intermediate=1024, heads=32, kv_heads=2, vocab=VOCAB)
LORA = MuseLoraConfig()
CHUNKS = (([2600], 0), ([512, 1000, 600, 455, 1, 1, 1, 30], 512), ([2047, 1, 1, 520, 31], 512))


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(gen2.GEN2_ENV, "1")
        mp.setenv(gen2.GEN2_OPS_ENV, "seg8")
        m = toy_model(
            tmp_path_factory.mktemp("gen2-seg8") / "ckpt",
            backend="cuda",
            device="cuda",
            rope_length=8192,
            layers=4,
            **DIMS,
        )
    assert m.kernels.gen2 == frozenset({"seg8"})
    return m


@pytest.fixture(autouse=True)
def sm100_head(monkeypatch):
    """An SM100 build has the overlay LM head only."""

    if strict_major() == 10:
        monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")


@pytest.fixture(autouse=True)
def no_fixed_leaf_projection(model, monkeypatch):
    """Every base projection must take the seg8 path while these tests run."""

    def refuse(*args, **kwargs):
        raise AssertionError("a base projection reached fixed_leaf_linear with gen 2 on")

    monkeypatch.setattr(model_mod, "fixed_leaf_linear", refuse)


def _adapters(model, seed, b_std=0.05):
    tensors = init_adapters(model.config, LORA, seed=seed, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    for name, t in tensors.items():
        if name.endswith("lora_B.weight") and b_std:
            t.copy_(torch.randn(t.shape, generator=g, device="cuda") * b_std)
    return tensors


def _masters(tensors):
    return {n: t.clone().requires_grad_(True) for n, t in tensors.items()}


def _wrap(model, tensors):
    return MuseLora.from_tensors(tensors, model.config, LORA)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _logp(model, hidden, ids):
    return model.selected_logprob(hidden[:-1], ids[1:].cuda())


def _paged(model, ids, chunks, origin=None):
    pool = model.new_kv_pool({"sliding_attention": 512, "full_attention": 512})
    pool.add("a")
    out = run_chunks(model, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]
    if origin is not None:
        assert pool._seqs["a"].origin == origin, chunks
    return out


def test_projection_is_the_seg8_kernel(model):
    w = model.weights.layers[1]
    u = torch.randn(300, DIMS["hidden"], device="cuda").to(torch.bfloat16)
    ops = model.kernels.gen2
    for weight, x in ((w.q_proj, u), (w.mlp_up_proj, u)):
        assert _same(model_mod._linear(x, weight, "cuda", ops=ops), seg8_linear(x, weight))
    a = torch.randn(300, w.o_proj.shape[1], device="cuda").to(torch.bfloat16)
    assert _same(model_mod._linear(a, w.o_proj, "cuda", ops=ops), seg8_linear(a, w.o_proj))
    h = torch.randn(7, DIMS["hidden"], device="cuda").to(torch.bfloat16)
    logits = model.head.logits(h)
    assert logits.dtype == torch.float32 and logits.shape == (7, VOCAB)
    assert model.head.one_pass == sm100_build()
    if model.head.one_pass:  # the engine samples from the projection of the reported logprob
        sample, picked = model.head.sample(h), logits.argmax(-1)
        assert _same(sample.logits, logits)
        lp = model.head.sampled_logprob(sample, picked)
        assert _same(lp, model.selected_logprob(h, picked))


def test_dx_backward_is_deterministic_and_fp64_accurate(model):
    w = model.weights.layers[2].mlp_down_proj  # [hidden, intermediate]
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(700, w.shape[1], device="cuda", generator=g).to(torch.bfloat16)
    dy = torch.randn(700, w.shape[0], device="cuda", generator=g).to(torch.bfloat16)
    grads = []
    for _ in range(2):
        xi = x.clone().requires_grad_(True)
        (dx,) = torch.autograd.grad(gen2.seg8_dense_linear(xi, w), xi, dy)
        grads.append(dx)
    assert _same(grads[0], grads[1]) and grads[0].dtype == torch.bfloat16
    ref = dy.double() @ w.double()
    err = (grads[0].double() - ref).norm() / ref.norm()
    assert err < 1e-2, float(err)


def test_train_prefill_chunked_decode_bitwise_with_lora(model):
    n = 2600
    ids = tokens(n, VOCAB, seed=1)
    layout = MuseStepLayout.from_lens([n], device="cuda")
    masters = _masters(_adapters(model, 3))
    lora = _wrap(model, masters)
    train = model.forward_train(ids.cuda(), layout, lora=lora)
    train_logp = _logp(model, train, ids)
    grads = torch.autograd.grad(train_logp.sum(), list(masters.values()))
    assert all(torch.isfinite(g).all() for g in grads) and all(g.abs().sum() > 0 for g in grads)
    train, train_logp = train.detach(), train_logp.detach()
    exported = export_adapters(lora)
    digest = adapter_sha256(exported)
    with torch.no_grad():
        base = model.forward_train(ids.cuda(), layout, lora=None)
        transport = model.forward_train(ids.cuda(), layout, lora=_wrap(model, exported))
    assert _same(transport, train) and not _same(base, train)
    install_adapters(model, exported, LORA, weight_version=1)
    try:
        for chunks, origin in CHUNKS:
            got = _paged(model, ids, chunks, origin)
            assert _same(got, train), chunks
            gate = compare_logprobs(train_logp, _logp(model, got, ids))
            assert gate.passed and gate.tokens == n - 1, (chunks, gate.as_dict())
        records = [
            model.forward_evidence(
                side="trainer",
                engine="toy",
                mode="train",
                rows=n,
                lora=lora,
                adapter_sha256=digest,
                weight_version=1,
            ),
            model.forward_evidence(side="rollout", engine="toy", mode="chunked_prefill", rows=n),
        ]
        verdict = check_forward_evidence(records, expected_layers=len(model.weights.layers))
        assert verdict["status"] == "PASS", verdict["problems"]
        assert gen2.kernel_ids(frozenset({"seg8"}))[0] in verdict["kernel_ids"]
    finally:
        model.lora = None


def test_lora_zero_b_is_the_base_model_bitwise(model):
    n = 1200
    ids = tokens(n, VOCAB, seed=2)
    layout = MuseStepLayout.from_lens([n], device="cuda")
    lora = _wrap(model, _masters(_adapters(model, 5, b_std=0)))
    train = model.forward_train(ids.cuda(), layout, lora=lora)
    with torch.no_grad():
        base = model.forward_train(ids.cuda(), layout, lora=None)
    assert _same(train.detach(), base)


def test_lora_gradients_byte_identical_run_to_run_and_with_recompute(model):
    ids = tokens(900, VOCAB, seed=5).cuda()
    layout = MuseStepLayout.from_lens([600, 300], device="cuda")
    logical = _adapters(model, 9)
    names = sorted(logical)
    results = []
    for recompute in (False, False, True):
        masters = _masters(logical)
        hidden = model.forward_train(ids, layout, lora=_wrap(model, masters), recompute=recompute)
        logp = model.selected_logprob(hidden, torch.roll(ids, -1))
        grads = torch.autograd.grad(logp.sum(), [masters[n] for n in names])
        results.append((logp.detach(), grads))
    (l0, g0) = results[0]
    for l1, g1 in results[1:]:
        assert torch.equal(l0, l1)
        for name, a, b in zip(names, g0, g1, strict=True):
            assert a.dtype == torch.float32 and torch.isfinite(a).all(), name
            assert a.abs().sum() > 0 and _same(a, b), name
