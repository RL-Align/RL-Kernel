# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict unmerged LoRA on the L1 Muse Glimmer model (CPU reference backend, toy weights).

The arithmetic is checked against FP64 (the op, and the model through the oracle with merged
FP64 weights), and its bytes against themselves: the trainer's FP32 masters under autograd, the
BF16 transport and the rollout's installed adapters in paged prefill, chunked prefill and
decode give the same bits; ``B == 0`` is the base model bit for bit, signed zeros included;
export and install round-trip the bytes. ``test_l1_lora_tp.py`` covers TP > 1.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.common.logprob_gate import check_forward_evidence, compare_logprobs
from rl_engine.integrations.common.weight_sync_identity import (
    WeightSyncPolicy,
    WeightUpdateRejectedError,
    _check_installed_lora,
    lora_scaling,
)
from rl_engine.models.muse_glimmer import lora as lora_mod
from rl_engine.models.muse_glimmer.lora import (
    LORA_TARGETS,
    SKIP_ADAPTER_SYNC_ENV,
    MuseLora,
    MuseLoraConfig,
    adapter_sha256,
    export_adapters,
    init_adapters,
    install_adapters,
    lora_delta,
    muse_lora_specs,
)
from rl_engine.models.muse_glimmer.model import (
    TP1,
    MuseConfig,
    MuseHidden,
    TPContext,
    decoder_layer,
)
from rl_engine.models.muse_glimmer.paged import MuseStepLayout
from rl_engine.models.muse_glimmer.tp_canonical_tree import lora_projection, muse_projection
from rl_engine.models.muse_glimmer.weight_sync import muse_glimmer_shard_specs
from rl_engine.models.muse_glimmer.workload import (
    CANONICAL_TP,
    VARIANTS,
    MuseGlimmerWorkloadError,
    load_manifest,
)
from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from tests.models.muse_glimmer.l1_oracle import MuseOracle
from tests.models.muse_glimmer.l1_toy import run_chunks, tokens, toy_model
from tools.weights.make_museglimmer_toy_checkpoint import toy_tensors, toy_text_config

VOCAB = 512
LAYERS = 4
CFG = MuseLoraConfig()
NEG_ZERO = -32768  # BF16 -0.0 as int16


@pytest.fixture(scope="module")
def model4(tmp_path_factory):
    return toy_model(tmp_path_factory.mktemp("lora4") / "ckpt", layers=LAYERS)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _adapters(model, *, seed, b_std=0.05):
    """Logical FP32 masters: PEFT's kaiming A and, unless ``b_std`` is 0, a trained-looking B."""
    tensors = init_adapters(model.config, CFG, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    for name, t in tensors.items():
        if name.endswith("lora_B.weight") and b_std:
            t.copy_(torch.randn(t.shape, generator=g) * b_std)
    return tensors


def _masters(tensors):
    return {n: t.clone().requires_grad_(True) for n, t in tensors.items()}


def _wrap(model, tensors):
    return MuseLora.from_tensors(tensors, model.config, CFG)


def _logp(model, hidden, ids):
    return model.selected_logprob(hidden[:-1], ids[1:])


def _paged(model, ids, chunks):
    pool = model.new_kv_pool({"sliding_attention": 256, "full_attention": 256})
    pool.add("a")
    with torch.no_grad():
        return run_chunks(model, pool, ["a"], {"a": ids}, [{"a": c} for c in chunks])["a"]


# ---------------------------------------------------------------------------- configuration


def test_defaults_peft_round_trip_and_weight_sync_metadata(model4):
    assert (CFG.rank, CFG.alpha, CFG.scale, CFG.targets) == (32, 64.0, 2.0, LORA_TARGETS)
    assert "self_attn.gate_proj" not in CFG.targets
    assert MuseLoraConfig.from_peft_config(CFG.peft_config()) == CFG
    # PEFT matches bare names by suffix; only gate_proj is ambiguous, so it stays qualified.
    bare = ["q_proj", "k_proj", "v_proj", "o_proj", "mlp.gate_proj", "up_proj", "down_proj"]
    peft = {"r": 32, "lora_alpha": 64, "target_modules": bare}
    assert MuseLoraConfig.from_peft_config(peft) == CFG
    assert MuseLoraConfig(targets=tuple(reversed(LORA_TARGETS))).targets == LORA_TARGETS
    entries = CFG.adapters(LAYERS)
    assert len(entries) == LAYERS * 7 and entries == sorted(entries, key=lambda e: e["target"])
    assert all(lora_scaling(e) == CFG.scale for e in entries)
    # The strict weight-sync policy accepts the metadata and derives every adapter's spec.
    policy = WeightSyncPolicy(muse_glimmer_shard_specs(model4.config.schema_config()), 8)
    specs, _ = policy.specs("unmerged", entries)
    assert len(specs) - len(policy.shard_specs) == 2 * len(entries)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(targets=("self_attn.gate_proj",)), "never a LoRA target"),
        (dict(targets=("lm_head",)), "never a LoRA target"),
        (dict(targets=("model.language_model.embed_tokens",)), "never a LoRA target"),
        (dict(targets=("q_proj",)), "fully qualified"),
        (dict(targets=("self_attn.q_proj", "self_attn.q_proj")), "duplicate"),
        (dict(targets="self_attn.q_proj"), "sequence"),
        (dict(rank=16), "multiple of 32"),
        (dict(rank=32.0), "multiple of 32"),
        (dict(alpha=3.3), "BF16"),
        (dict(alpha=0.0), "BF16"),
        (dict(alpha=-64.0), "BF16"),
        (dict(alpha=float("nan")), "BF16"),
        (dict(alpha=1e300), "BF16"),
        (dict(alpha=True), "number"),
    ],
)
def test_config_refusals(kwargs, match):
    with pytest.raises(MuseGlimmerWorkloadError, match=match):
        MuseLoraConfig(**kwargs)


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(target_modules=["gate_proj"]), "never a LoRA target"),
        (dict(target_modules="all-linear"), "fully qualified"),
        (dict(target_modules=["self_attn.qkv"]), "matches nothing"),
        (dict(lora_dropout=0.1), "lora_dropout"),
        (dict(use_dora=True), "use_dora"),
        (dict(use_rslora=True), "use_rslora"),
        (dict(rank_pattern={"q_proj": 64}), "rank_pattern"),
        (dict(bias="all"), "bias"),
        (dict(exclude_modules=["model.language_model.layers.0.mlp.up_proj"]), "exclude_modules"),
        (dict(target_parameters=["experts.gate_up_proj"]), "target_parameters"),
        (dict(lora_bias=True), "lora_bias"),
        (dict(init_lora_weights="pissa"), "init_lora_weights"),
        (dict(init_lora_weights=False), "init_lora_weights"),
        (dict(trainable_token_indices=[200018]), "trainable_token_indices"),
        (dict(peft_type="IA3"), "not LoRA"),
        (dict(rlkernel_profile="dsv4-lora-v1"), "profile"),
    ],
)
def test_peft_config_refusals(change, match):
    with pytest.raises(MuseGlimmerWorkloadError, match=match):
        MuseLoraConfig.from_peft_config({**CFG.peft_config(), **change})


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_specs_put_row_hosts_lora_a_on_the_canonical_tree(variant):
    text = load_manifest(variant=variant).text_config
    specs = muse_lora_specs(MuseConfig.from_text_config(text, variant), CFG)
    for name, k, width in (("self_attn.o_proj", 4096, 512), ("mlp.down_proj", 19968, 2496)):
        tree = lora_projection(muse_projection(name), 32)  # the frozen host's canonical shards
        assert specs[name].tree == tree and specs[name].kind == "row"
        assert (tree.name, tree.in_features, tree.out_features) == (f"{name}.lora_A", k, 32)
        assert tree.canonical_width == width and width * CANONICAL_TP == k
    # Column hosts reduce lora_B's input gradient over their output; k/v over whole heads.
    assert specs["self_attn.q_proj"].tree.out_features == 4096
    assert specs["mlp.up_proj"].tree.out_features == 19968
    assert specs["self_attn.k_proj"].kind == "kv"
    assert specs["self_attn.k_proj"].tree.out_features == 256
    assert specs["self_attn.v_proj"].local_b_shape(8) == (128, 32)  # one whole head per rank


# ---------------------------------------------------------------------- op-level arithmetic


def _op_case(model, target, *, seed, b_std=0.05, n=37):
    spec = muse_lora_specs(model.config, CFG)[target]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, spec.in_features, generator=g).bfloat16()
    w = torch.randn(spec.out_features, spec.in_features, generator=g) / spec.in_features**0.5
    a = torch.empty(spec.rank, spec.in_features)
    torch.nn.init.kaiming_uniform_(a, a=5**0.5, generator=g)
    b = torch.randn(spec.out_features, spec.rank, generator=g) * b_std
    return spec, x, w.bfloat16(), a, b


@pytest.mark.parametrize("target", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj"])
def test_lora_delta_forward_and_backward_match_fp64(model4, target):
    spec, x, w, a, b = _op_case(model4, target, seed=11)
    for t in (x, a, b):
        t.requires_grad_(True)
    base = fixed_leaf_linear(x, w, backend="reference")
    y = lora_delta(x, a, b, CFG.scale, TP1, spec, backend="reference", base=base)
    probe = torch.randn(y.shape, generator=torch.Generator().manual_seed(5))
    grads = torch.autograd.grad((y.float() * probe).sum(), (x, a, b))
    # The base-less form is the FP32 delta of the same single add.
    delta = lora_delta(x, a, b, CFG.scale, TP1, spec, backend="reference")
    assert delta.dtype == torch.float32 and _same((base.float() + delta).bfloat16(), y)

    x64, a64, b64 = (t.detach().bfloat16().double().requires_grad_(True) for t in (x, a, b))
    base64 = x64 @ w.double().T
    y64 = base64 + CFG.scale * (x64 @ a64.T) @ b64.T
    want = torch.autograd.grad((y64 * probe.double()).sum(), (x64, a64, b64))
    size = float((delta.detach().double() / (y64 - base64).detach()).median())
    assert 0.9 < size < 1.1, "the adapter must contribute at the scale of the test"
    assert float((y.detach().double() - y64.detach()).norm() / y64.detach().norm()) < 1e-2
    for got, ref, name in zip(grads, want, ("dx", "dA", "dB"), strict=True):
        assert got.dtype == (torch.bfloat16 if name == "dx" else torch.float32), name
        err = float((got.double() - ref).norm() / ref.norm())
        assert err < 2e-2, (name, err)


@pytest.mark.parametrize("target", ["self_attn.q_proj", "self_attn.o_proj"])
def test_signed_zero_lora_case(model4, target):
    """A zero delta leaves the base bits, -0 included, on the trainer and rollout paths alike."""
    spec, x, w, a, b = _op_case(model4, target, seed=21)
    x[3] = 0.0  # this token's h is +0, so its delta is zero for every B
    base = fixed_leaf_linear(x, w, backend="reference")
    base[0, :4] = torch.tensor([-0.0, 0.0, -0.0, 0.0])
    base[3, ::2] = -0.0
    zero_b = torch.zeros_like(b)
    for bb in (zero_b, b):
        a32, b32 = a.clone().requires_grad_(True), bb.clone().requires_grad_(True)
        trainer = lora_delta(x, a32, b32, CFG.scale, TP1, spec, backend="reference", base=base)
        with torch.no_grad():
            rollout = lora_delta(
                x, a.bfloat16(), bb.bfloat16(), CFG.scale, TP1, spec, backend="reference", base=base
            )
        assert trainer.requires_grad and _same(trainer.detach(), rollout)
        assert _same(rollout[3], base[3]) and int((_bits(rollout[3]) == NEG_ZERO).sum()) > 0
        assert _same(rollout, base) == (bb is zero_b)
    # The textbook BF16(y + s * (h B^T)) turns every -0 base output into +0.
    h = fixed_leaf_linear(x, a.bfloat16(), backend="reference")
    d = fixed_leaf_linear(h, zero_b.bfloat16(), backend="reference")
    naive = (base.float() + CFG.scale * d.float()).bfloat16()
    assert torch.equal(naive, base) and not _same(naive, base)


def test_lora_delta_fails_closed(model4):
    spec, x, w, a, b = _op_case(model4, "self_attn.q_proj", seed=1)

    def run(x=x, a=a, b=b, scale=CFG.scale, base=None):
        return lora_delta(x, a, b, scale, TP1, spec, backend="reference", base=base)

    with pytest.raises(MuseGlimmerWorkloadError, match=r"BF16 \[T"):
        run(x=x.float())
    with pytest.raises(MuseGlimmerWorkloadError, match="shards"):
        run(a=a[:, :-1])
    with pytest.raises(MuseGlimmerWorkloadError, match="FP32 or BF16"):
        run(b=b.half())
    with pytest.raises(MuseGlimmerWorkloadError, match="BF16 value"):
        run(scale=2.0 / 3.0)
    with pytest.raises(MuseGlimmerWorkloadError, match="base output"):
        run(base=torch.zeros(3, spec.out_features, dtype=torch.bfloat16))


# ----------------------------------------------------------------------- model-level bytes


def test_zero_b_is_the_base_model_bitwise_and_always_runs(model4, monkeypatch):
    ids = tokens(300, VOCAB, seed=2)
    layout = MuseStepLayout.from_lens([200, 99, 1])
    lora = _wrap(model4, _masters(_adapters(model4, seed=3, b_std=0)))
    calls = []
    real = lora_mod.fixed_leaf_linear

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lora_mod, "fixed_leaf_linear", counted)
    hidden = model4.forward_train(ids, layout, lora=lora)
    # One counted GEMM per target and layer (a column host's h, a row host's e): B == 0 runs.
    assert len(calls) == LAYERS * len(CFG.targets) and hidden.requires_grad
    with torch.no_grad():
        base = model4.forward_train(ids, layout, lora=None)
    target_ids = torch.roll(ids, -1)
    assert _same(hidden.detach(), base)
    assert _same(
        model4.selected_logprob(hidden, target_ids).detach(),
        model4.selected_logprob(base, target_ids),
    )
    # Rollout: installed zero-B adapters over prefill and decode steps equal the base steps.
    install_adapters(model4, export_adapters(lora), CFG)
    try:
        got = _paged(model4, ids[:200], [150, 49, 1])
        with model4.disable_adapter():
            assert _same(got, _paged(model4, ids[:200], [150, 49, 1]))
        assert _same(got, base[:200])
    finally:
        model4.lora = None


def test_trainer_and_rollout_paths_bitwise_with_adapters(model4):
    """FP32 masters under autograd, the BF16 transport, and the rollout's installed adapters in
    prefill, chunked prefill across the 2048 window edge and decode: one set of bits."""
    n = 2100
    ids = tokens(n, VOCAB, seed=4)
    layout = MuseStepLayout.from_lens([n])
    trainer_lora = _wrap(model4, _masters(_adapters(model4, seed=5)))
    train = model4.forward_train(ids, layout, lora=trainer_lora)
    train_logp = _logp(model4, train, ids)
    assert train.requires_grad and train_logp.requires_grad
    exported = export_adapters(trainer_lora)
    assert all(t.dtype == torch.bfloat16 for t in exported.values())
    with torch.no_grad():
        base = model4.forward_train(ids, layout, lora=None)
        transport = model4.forward_train(ids, layout, lora=_wrap(model4, exported))
    assert _same(transport, train.detach()) and not _same(base, transport)
    install_adapters(model4, exported, CFG, weight_version=1)
    try:
        for chunks in ([n], [512, 1000, 537, 49, 1, 1]):
            got = _paged(model4, ids, chunks)
            assert _same(got, transport), chunks
            gate = compare_logprobs(train_logp.detach(), _logp(model4, got, ids))
            assert gate.passed and gate.tokens == n - 1, (chunks, gate)
    finally:
        model4.lora = None


def test_recompute_keeps_lora_gradients(model4):
    ids = tokens(40, VOCAB, seed=6)
    layout = MuseStepLayout.from_lens([25, 15])
    logical = _adapters(model4, seed=7)
    names = sorted(logical)
    results = []
    for recompute in (False, True):
        masters = _masters(logical)
        hidden = model4.forward_train(ids, layout, lora=_wrap(model4, masters), recompute=recompute)
        loss = model4.selected_logprob(hidden, torch.roll(ids, -1)).sum()
        results.append(torch.autograd.grad(loss, [masters[n] for n in names]))
    for a, b in zip(*results, strict=True):
        assert a.dtype == torch.float32 and torch.isfinite(a).all() and _same(a, b)
    assert all(g.abs().sum() > 0 for g in results[0])


def _merged_oracle(adapters, scale):
    """The FP64 oracle over the toy checkpoint's tensors with ``W + scale * B @ A`` merged."""
    text = toy_text_config("1.0", layers=LAYERS, vocab=VOCAB)
    state = {n: t.double() for n, t in toy_tensors(text, seed=0).items()}
    for name, a in adapters.items():
        if name.endswith(".lora_A.weight"):
            module = name.removesuffix(".lora_A.weight")
            b = adapters[f"{module}.lora_B.weight"]
            state[f"{module}.weight"] = state[f"{module}.weight"] + scale * b @ a
    sem = load_manifest(variant="1.0").raw["frozen_semantics"]
    return MuseOracle(state, text, sem)


def test_lora_model_matches_the_fp64_oracle(model4):
    """Composition: each adapter on its own projection (the FP64 merged-weight forward), and
    the adapter gradients through the whole model."""
    lens = [300, 41]
    ids = tokens(sum(lens), VOCAB, seed=8)
    targets = torch.roll(ids, -1)
    layout = MuseStepLayout.from_lens(lens)
    logical = _adapters(model4, seed=9, b_std=0.1)
    masters = _masters(logical)
    hidden = model4.forward_train(ids, layout, lora=_wrap(model4, masters))
    logp = model4.selected_logprob(hidden, targets)
    names = [n for n in sorted(masters) if ".layers.1." in n or ".layers.3." in n]
    grads = torch.autograd.grad(logp.sum(), [masters[n] for n in names])

    leaves = {n: t.bfloat16().double().requires_grad_(n in names) for n, t in logical.items()}
    oracle = _merged_oracle(leaves, CFG.scale)
    want = oracle.hidden(ids, lens)
    want_logp = oracle.selected_logprob(want, targets)
    want_grads = torch.autograd.grad(want_logp.sum(), [leaves[n] for n in names])
    with torch.no_grad():
        base = model4.forward_train(ids, layout, lora=None)
    hidden, want = hidden.detach(), want.detach()
    err = (hidden.double() - want).norm(dim=-1) / want.norm(dim=-1)
    shift = (base.double() - want).norm(dim=-1) / want.norm(dim=-1)
    assert float(err.mean()) < 0.1 and float(err.max()) < 0.3, (err.mean(), err.max())
    assert float(shift.mean()) > 3 * float(err.mean()), "the adapters must move the model"
    lp_err = (logp.detach().double() - want_logp.detach()).abs()
    assert float(lp_err.mean()) < 0.12 and float(lp_err.max()) < 1.0
    for name, got, ref in zip(names, grads, want_grads, strict=True):
        cos = torch.nn.functional.cosine_similarity(got.double().flatten(), ref.flatten(), dim=0)
        rel = (got.double() - ref).norm() / ref.norm()
        assert cos > 0.97 and rel < 0.25, (name, float(cos), float(rel))


# ------------------------------------------------------------- export, install, readback


def test_export_install_round_trip_bitwise(model4):
    exported = export_adapters(_wrap(model4, _masters(_adapters(model4, seed=10))))
    digest = adapter_sha256(exported)
    peft_named = {f"base_model.model.{n}": t for n, t in exported.items()}
    record = install_adapters(model4, peft_named, CFG, 0, 1, weight_version=7)
    try:
        assert record["installed"] and record["sha256"] == record["active_sha256"] == digest
        assert record["tensors"] == 2 * LAYERS * 7 and model4.lora.weight_version == 7
        installed = model4.lora.named_tensors()
        assert set(installed) == set(exported)
        assert all(_same(installed[n], exported[n]) for n in exported)
        again = export_adapters(model4.lora)
        assert adapter_sha256(again) == digest
        assert all(_same(again[n], exported[n]) for n in again)
        entries = CFG.adapters(LAYERS)
        assert model4.readback_installed_lora_adapters() == [
            {"target": e["target"], "rank": e["rank"], "scaling": lora_scaling(e)} for e in entries
        ]
        _check_installed_lora(entries, model4.readback_installed_lora_adapters())
        with pytest.raises(WeightUpdateRejectedError, match="scaling 2.0"):
            _check_installed_lora(
                MuseLoraConfig(alpha=32.0).adapters(LAYERS), model4.lora.readback()
            )
        policy = WeightSyncPolicy(muse_glimmer_shard_specs(model4.config.schema_config()), 8)
        specs, _ = policy.specs("unmerged", entries)
        for name, t in installed.items():
            specs[name].check(name, t, 0, 1)
        evidence = model4.forward_evidence(side="rollout", engine="toy", mode="decode", rows=1)
        assert (evidence["adapter_sha256"], evidence["weight_version"]) == (digest, 7)
        # All or nothing: a bad payload leaves the installed adapters in place.
        name = "model.language_model.layers.2.mlp.up_proj.lora_B.weight"
        extra = "model.language_model.layers.9.mlp.up_proj.lora_A.weight"
        fused = "model.language_model.layers.0.self_attn.qkv_proj.lora_A.weight"
        for bad, match in (
            ({k: v for k, v in exported.items() if k != name}, "missing"),
            ({**exported, extra: exported[name]}, "extra"),
            ({**exported, name: exported[name].half()}, "FP32 or BF16"),
            ({**exported, name: exported[name][:-1]}, "shape"),
            ({**exported, fused: exported[name]}, "fused"),
            ({**exported, f"base_model.model.{name}": exported[name]}, "twice"),
        ):
            with pytest.raises(MuseGlimmerWorkloadError, match=match):
                install_adapters(model4, bad, CFG)
            assert model4.lora.sha256 == digest
        with pytest.raises(MuseGlimmerWorkloadError, match="rank 1 of 2"):
            install_adapters(model4, exported, CFG, 1, 2)
        with pytest.raises(MuseGlimmerWorkloadError, match="BF16 bytes"):
            adapter_sha256({name: exported[name].float()})
    finally:
        model4.lora = None
    assert model4.readback_installed_lora_adapters() == []


def test_skip_adapter_sync_negative_control(model4, monkeypatch):
    ids = tokens(64, VOCAB, seed=12)
    layout = MuseStepLayout.from_lens([64])
    v1 = export_adapters(_wrap(model4, _adapters(model4, seed=13)))
    v2 = export_adapters(_wrap(model4, _adapters(model4, seed=14)))
    with torch.no_grad():
        train_v1 = _logp(model4, model4.forward_train(ids, layout, lora=_wrap(model4, v1)), ids)
        train_v2 = _logp(model4, model4.forward_train(ids, layout, lora=_wrap(model4, v2)), ids)
    monkeypatch.setenv(SKIP_ADAPTER_SYNC_ENV, "1")
    first = install_adapters(model4, v1, CFG, weight_version=1)
    assert not first["installed"] and first["active_sha256"] is None and model4.lora is None
    monkeypatch.delenv(SKIP_ADAPTER_SYNC_ENV)
    install_adapters(model4, v1, CFG, weight_version=1)
    try:
        monkeypatch.setenv(SKIP_ADAPTER_SYNC_ENV, "1")
        record = install_adapters(model4, v2, CFG, weight_version=2)
        assert not record["installed"] and record["active_sha256"] == adapter_sha256(v1)
        assert model4.lora.weight_version == 1
        rollout = _logp(model4, _paged(model4, ids, [40, 24]), ids)
        assert compare_logprobs(train_v1, rollout).passed
        gate = compare_logprobs(train_v2, rollout)
        assert gate.mismatches > 0 and gate.k3_sum > 0 and not gate.passed
    finally:
        model4.lora = None


def test_forward_evidence_names_the_adapters_the_forward_ran(model4, monkeypatch):
    """Trainer records name the digest of the trainer's export, rollout records the installed
    adapters; a skipped sync, or adapters on one side only, fails the readback."""
    lora_id = f"muse_glimmer.lora.{lora_mod.PROFILE}"
    layers = len(model4.weights.layers)
    kw = dict(engine="toy", rows=8)
    masters = _wrap(model4, _masters(_adapters(model4, seed=18)))
    digest = adapter_sha256(export_adapters(masters))

    def trainer(lora, **fields):
        return model4.forward_evidence(side="trainer", mode="score", lora=lora, **kw, **fields)

    def rollout(**fields):
        return model4.forward_evidence(side="rollout", mode="decode", **kw, **fields)

    with pytest.raises(ValueError, match="needs their adapter_sha256"):
        trainer(masters)
    t1 = trainer(masters, adapter_sha256=digest, weight_version=1)
    assert lora_id in t1["kernel_ids"]
    with pytest.raises(ValueError, match="no adapters"):
        rollout(adapter_sha256=digest)  # nothing is installed
    plain = rollout()
    assert plain["adapter_sha256"] is None and lora_id not in plain["kernel_ids"]
    assert check_forward_evidence([t1, plain], expected_layers=layers)["status"] == "FAIL"
    install_adapters(model4, export_adapters(masters), CFG, weight_version=1)
    try:
        r1 = rollout()
        verdict = check_forward_evidence([t1, r1], expected_layers=layers)
        assert verdict["status"] == "PASS", verdict["problems"]
        assert verdict["adapter"] == dict(weight_version=1, adapter_sha256=digest)
        with pytest.raises(ValueError, match="the adapters carry"):
            rollout(weight_version=2)
        # The trainer moves to version 2; the rollout skips the sync and keeps version 1.
        v2 = export_adapters(_wrap(model4, _adapters(model4, seed=19)))
        t2 = trainer(_wrap(model4, v2), adapter_sha256=adapter_sha256(v2), weight_version=2)
        monkeypatch.setenv(SKIP_ADAPTER_SYNC_ENV, "1")
        install_adapters(model4, v2, CFG, weight_version=2)
        stale = rollout()
        assert (stale["weight_version"], stale["adapter_sha256"]) == (1, digest)
        assert check_forward_evidence([t2, stale], expected_layers=layers)["status"] == "FAIL"
        # The reference policy runs no adapters: no digest and no LoRA kernel.
        with model4.disable_adapter():
            ref = trainer(masters)
            assert rollout()["adapter_sha256"] is None
        assert ref["adapter_sha256"] is None and ref["kernel_ids"] == sorted(model4.kernel_ids)
    finally:
        model4.lora = None


def test_disable_adapter_runs_the_base_model(model4):
    ids = tokens(48, VOCAB, seed=15)
    layout = MuseStepLayout.from_lens([30, 18])
    exported = export_adapters(_wrap(model4, _adapters(model4, seed=16)))
    install_adapters(model4, exported, CFG, weight_version=3)
    try:
        with torch.no_grad():
            base = model4.forward_train(ids, layout, lora=None)
            adapted = model4.forward_train(ids, layout)
            with model4.disable_adapter():
                assert _same(model4.forward_train(ids, layout), base)
                explicit = _wrap(model4, exported)
                assert _same(model4.forward_train(ids, layout, lora=explicit), base)
                with model4.disable_adapter():
                    pass
                assert _same(model4.forward_train(ids, layout), base)  # still disabled
                record = model4.forward_evidence(
                    side="trainer", engine="toy", mode="score", rows=48
                )
                assert record["adapter_sha256"] is None
            assert _same(model4.forward_train(ids, layout), adapted)
        assert not _same(adapted, base)
    finally:
        model4.lora = None


def test_lora_inputs_fail_closed(model4):
    w = model4.weights
    zeros = torch.zeros(1, w.config.hidden, dtype=torch.bfloat16)
    layout = MuseStepLayout.from_lens([1])
    with pytest.raises(TypeError, match="MuseLayerLora"):
        decoder_layer(
            w.layers[0],
            MuseHidden(zeros, zeros),
            layout,
            TP1,
            lora_i=object(),
            kernels=model4.kernels,
        )
    logical = _adapters(model4, seed=17)
    ids = tokens(4, VOCAB, seed=1)
    with pytest.raises(ValueError, match="per loaded layer"):
        model4.forward_train(
            ids, MuseStepLayout.from_lens([4]), lora=list(_wrap(model4, logical))[:3]
        )
    tp2 = MuseLora.from_tensors(
        logical, model4.config, CFG, TPContext(collective=object(), rank=0, world=2)
    )
    with pytest.raises(ValueError, match="different TP ranks"):
        model4.forward_train(ids, MuseStepLayout.from_lens([4]), lora=tp2)
    # Adapters cover exactly the loaded layers: a 2-layer cut refuses 4 layers of adapters.
    cut = MuseConfig.from_text_config(toy_text_config("1.0", layers=LAYERS), "1.0", layers=2)
    with pytest.raises(MuseGlimmerWorkloadError, match="extra"):
        MuseLora.from_tensors(logical, cut, CFG)
