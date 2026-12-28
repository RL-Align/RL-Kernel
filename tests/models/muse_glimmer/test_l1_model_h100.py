# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Real-weight L1 checks for the H100 box: set MUSE_GLIMMER_30B_PATH and/or
MUSE_GLIMMER_1_5_30B_PATH to the pinned snapshots (SM90 for the CUDA LM head).

A layer cut of the real checkpoint runs train == chunked prefill == decode bitwise on the
strict CUDA kernels and matches the FP64 oracle (and transformers' MuseGlimmer, when the
installed transformers has it) within a tolerance; with strict LoRA, the trainer's FP32
masters under autograd equal the installed BF16 adapters in chunked prefill and decode, and
``B == 0`` is the base model; the layer-cut tool round-trips and is labelled not for closeout.
Run with ``-s`` to see the measured errors."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from rl_engine.integrations.common.logprob_gate import check_forward_evidence, compare_logprobs
from rl_engine.models.muse_glimmer.loader import INDEX_FILE, PROVENANCE_FILE, truncated_text_config
from rl_engine.models.muse_glimmer.lora import (
    MuseLora,
    MuseLoraConfig,
    adapter_sha256,
    export_adapters,
    init_adapters,
    install_adapters,
)
from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.models.muse_glimmer.workload import load_manifest, text_weight_schema
from rl_engine.ops import muse_overlay
from tests.helpers.strict_build import strict_major
from tests.models.muse_glimmer.l1_oracle import PREFIX, MuseOracle
from tests.models.muse_glimmer.l1_toy import run_chunks, tokens

SNAPSHOTS = {"1.0": "MUSE_GLIMMER_30B_PATH", "1.5": "MUSE_GLIMMER_1_5_30B_PATH"}
LAYERS = 4


@pytest.fixture(autouse=True)
def _sm100_head(monkeypatch):
    if strict_major() == 10:  # an SM100 build has the overlay LM head only
        monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")


def _snapshot(variant):
    path = os.environ.get(SNAPSHOTS[variant])
    if not path:
        pytest.skip(f"set {SNAPSHOTS[variant]} to the pinned snapshot")
    if not strict_major():
        pytest.skip("requires an SM90 or SM100 GPU and its strict build")
    return path


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_real_layer_cut_train_equals_paged(variant):
    path = _snapshot(variant)
    weights = MuseWeights.from_checkpoint(path, variant, layers=LAYERS, device="cuda")
    assert weights.provenance["note"] == f"layer cut {LAYERS}, not for closeout"
    assert not weights.closeout_eligible
    model = MuseModel(weights, backend="cuda")
    n = 4700
    ids = tokens(n, weights.config.vocab, seed=1)
    with torch.no_grad():
        layout = MuseStepLayout.from_lens([n], device="cuda")
        train = model.forward_train(ids.cuda(), layout)
        want = model.selected_logprob(train[:-1], ids[1:].cuda())
    pool = model.new_kv_pool({"sliding_attention": 400, "full_attention": 400})
    pool.add("a")
    chunks = [512, 1000, 600, 455, 1, 1, 1, 30, 2100]
    got = run_chunks(model, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]
    assert torch.equal(got, train)
    assert torch.equal(model.selected_logprob(got[:-1], ids[1:].cuda()), want)


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_real_layer_cut_lora_trainer_equals_rollout(variant):
    path = _snapshot(variant)
    weights = MuseWeights.from_checkpoint(path, variant, layers=LAYERS, device="cuda")
    model = MuseModel(weights, backend="cuda")
    cfg = MuseLoraConfig()
    n = 4700
    ids = tokens(n, weights.config.vocab, seed=3)
    layout = MuseStepLayout.from_lens([n], device="cuda")
    chunks = [512, 1000, 600, 455, 1, 1, 1, 30, 2100]  # the 512 / 2048 edges and decodes
    with torch.no_grad():
        base = model.forward_train(ids.cuda(), layout, lora=None)
    for b_std in (0.0, 0.02):
        logical = init_adapters(weights.config, cfg, seed=7, device="cuda")
        g = torch.Generator().manual_seed(8)
        for name, t in logical.items():
            if name.endswith("lora_B.weight") and b_std:
                t.copy_(torch.randn(t.shape, generator=g) * b_std)
        masters = {k: t.requires_grad_(True) for k, t in logical.items()}
        lora = MuseLora.from_tensors(masters, weights.config, cfg)
        train = model.forward_train(ids.cuda(), layout, lora=lora)
        train_logp = model.selected_logprob(train[:-1], ids[1:].cuda())
        grads = torch.autograd.grad(train_logp.sum(), list(masters.values()))
        assert all(torch.isfinite(x).all() for x in grads), b_std
        train, train_logp = train.detach(), train_logp.detach()
        assert torch.equal(train, base) == (b_std == 0.0), b_std  # B == 0 is the base model
        exported = export_adapters(lora)
        install_adapters(model, exported, cfg, weight_version=1)
        try:
            pool = model.new_kv_pool({"sliding_attention": 400, "full_attention": 400})
            pool.add("a")
            got = run_chunks(model, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]
            assert torch.equal(got.view(torch.int16), train.view(torch.int16)), b_std
            gate = compare_logprobs(train_logp, model.selected_logprob(got[:-1], ids[1:].cuda()))
            assert gate.passed and gate.tokens == n - 1, (b_std, gate.as_dict())
            records = [
                model.forward_evidence(
                    side="trainer",
                    engine="layer-cut",
                    mode="train",
                    rows=n,
                    lora=lora,
                    adapter_sha256=adapter_sha256(exported),
                    weight_version=1,
                ),
                model.forward_evidence(
                    side="rollout", engine="layer-cut", mode="chunked_prefill", rows=n
                ),
            ]
            verdict = check_forward_evidence(records, expected_layers=LAYERS)
            assert verdict["status"] == "PASS", verdict["problems"]
            assert records[0]["variant"] == variant
        finally:
            model.lora = None
        del masters, lora, grads, exported
    torch.cuda.empty_cache()


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_layer_cut_tool_round_trip(variant, tmp_path):
    from tools.weights.muse_glimmer_layer_cut import cut_checkpoint

    path = _snapshot(variant)
    cut = cut_checkpoint(path, tmp_path / "cut", layers=LAYERS, variant=variant)  # hashes 60 GB
    record = json.loads((cut / PROVENANCE_FILE).read_text())
    assert record["kind"] == "layer_cut" and record["note"] == "layer cut 4, not for closeout"
    shards = load_manifest(variant=variant).model_identity["weight_snapshot"]["shards"]
    assert sorted(record["source"]["shards_hashed"]) == sorted(s["filename"] for s in shards)
    a = MuseWeights.from_checkpoint(cut, variant)
    b = MuseWeights.from_checkpoint(path, variant, layers=LAYERS)
    assert a.provenance["note"] == b.provenance["note"]
    assert torch.equal(a.lm_head, b.lm_head)
    assert all(torch.equal(x.o_proj, y.o_proj) for x, y in zip(a.layers, b.layers))


def _hf_tensors(path):
    """HF-named tensors read straight from the snapshot, bypassing the RL-Kernel name mapping."""
    from safetensors import safe_open

    weight_map = json.loads((Path(path) / INDEX_FILE).read_text())["weight_map"]
    handles = {}

    def get(name):
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(str(Path(path) / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    return get


def _rel(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


def _transformers_muse():
    try:
        from transformers.models.muse_glimmer import modeling_muse_glimmer
    except ImportError:
        return None
    return modeling_muse_glimmer


def _transformers_run(hf, get, text, ids, dtype):
    """Final hidden and selected log-probabilities from transformers' MuseGlimmer text model."""
    config = hf.MuseGlimmerTextConfig(
        **{k: v for k, v in text.items() if k != "model_type"}, attn_implementation="eager"
    )
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)  # parameters in dtype; RoPE inv_freq stays FP32
    try:
        with torch.device("cuda"):
            model = hf.MuseGlimmerTextModel(config).eval()
    finally:
        torch.set_default_dtype(default)
    names = [n for n in text_weight_schema(text) if n.startswith(PREFIX)]
    model.load_state_dict({n[len(PREFIX) :]: get(n) for n in names}, strict=True)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            hidden = model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
            head = get("lm_head.weight").to(device="cuda", dtype=dtype)
            logits = torch.nn.functional.linear(hidden[:-1], head)
            cap = float(text["final_logit_softcapping"])
            logits = torch.tanh(logits * float(text["output_multiplier"]) / cap) * cap
            logp = torch.log_softmax(logits.float(), -1).gather(-1, ids[1:, None])[:, 0]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    del model, head, logits
    torch.cuda.empty_cache()
    return hidden.float(), logp.double()


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_real_layer_cut_matches_oracle_and_transformers(variant):
    path = _snapshot(variant)
    manifest = load_manifest(variant=variant)
    text = truncated_text_config(manifest.text_config, LAYERS)
    weights = MuseWeights.from_checkpoint(path, variant, layers=LAYERS, device="cuda")
    model = MuseModel(weights, backend="cuda")
    n = 2600  # past the 2048 window
    ids = tokens(n, weights.config.vocab, seed=2).cuda()
    with torch.no_grad():
        hidden = model.forward_train(ids, MuseStepLayout.from_lens([n], device="cuda"))
        logp = model.selected_logprob(hidden[:-1], ids[1:]).double()
    del model, weights
    torch.cuda.empty_cache()
    get = _hf_tensors(path)
    oracle = MuseOracle(get, text, manifest.raw["frozen_semantics"], device="cuda")
    want = oracle.hidden(ids, [n])
    want_logp = oracle.selected_logprob(want[:-1], ids[1:])
    strict = (_rel(hidden, want), float((logp - want_logp).abs().mean()))
    print(
        f"\n[{variant}] strict vs FP64 oracle: hidden rel {strict[0]:.3e}, logp mae {strict[1]:.3e}"
    )
    hf = _transformers_muse()
    if hf is None:
        print(f"[{variant}] transformers has no MuseGlimmer; fixed bounds only")
        # A coarse floor: random toy weights with this check give 0.081 and 0.098.
        assert strict[0] < 0.1 and strict[1] < 0.15, strict
        return
    fp32 = _transformers_run(hf, get, text, ids, torch.float32)
    bf16 = _transformers_run(hf, get, text, ids, torch.bfloat16)
    hf32 = (_rel(fp32[0], want), float((fp32[1] - want_logp).abs().mean()))
    hf16 = (_rel(bf16[0], want), float((bf16[1] - want_logp).abs().mean()))
    print(f"[{variant}] transformers FP32 vs oracle: {hf32}; transformers BF16 vs oracle: {hf16}")
    # The oracle is transformers' text model in FP64; the strict BF16 model is about as
    # accurate as transformers' own BF16 forward.
    assert hf32[0] < 1e-3 and hf32[1] < 1e-3, hf32
    assert strict[0] < max(2 * hf16[0], 0.02) and strict[1] < max(2 * hf16[1], 0.02), (
        strict,
        hf16,
    )
