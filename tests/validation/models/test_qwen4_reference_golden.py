# SPDX-License-Identifier: Apache-2.0
"""QW4-03 CPU contracts and opt-in native VeOmni replay with synthetic weights."""

import json
import os
from pathlib import Path

import pytest
import torch

from rl_engine.validation.models import qwen4_reference_golden as ref


def test_text_subset():
    keys = [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.3.mlp.gate.weight",
        "model.language_model.layers.30.mlp.gate.weight",
        "model.visual.weight",
        "mtp.head.weight",
    ]
    index = dict.fromkeys(keys, "shard")
    assert list(ref.text_keys(index, 4)) == keys[:5]
    assert list(ref.text_keys(index, 40)) == keys[:6]
    with pytest.raises(ValueError, match="4 or 40"):
        ref.text_keys(index, 8)


@pytest.mark.parametrize("length", [11, 33])
def test_prompt(length):
    tokens, seed = ref.request(length)
    assert tokens.dtype == torch.long and len(tokens) == length
    assert seed.shape == tokens[1:].shape and seed.dtype == torch.float32
    assert torch.equal(tokens, ref.request(11)[0].repeat(length // 11))
    assert torch.isfinite(seed).all() and seed.count_nonzero()
    with pytest.raises(ValueError, match="11 or 33"):
        ref.request(12)


def test_bad_inventory_before_payload():
    with pytest.raises(ValueError, match="inventory"):
        ref.install_weights(torch.nn.Linear(2, 2), {}, pytest.fail, "cpu")


def test_no_unverified_snapshot(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(ValueError, match="index"):
        ref.load_reference(tmp_path, 4)


@pytest.fixture
def synthetic():
    pytest.importorskip("veomni")
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

    def build(depth):
        config = json.loads(
            (Path(__file__).parents[2] / "models/qwen4/fixtures/config.json").read_bytes()
        )
        config["text_config"].update(
            hidden_size=64,
            vocab_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            ngram_vocab_size_base=100,
            split_ngram_parts=2,
            hc_lowrank=16,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = ref.build_meta(config, depth)
        emb = Qwen4ExpTextNGramEmbedding(model.decoder.config, 2048, 1)
        slots = model.state_dict()
        rng = torch.Generator().manual_seed(923)

        def read(key):
            slot = slots[key]
            if not slot.is_floating_point():
                return emb.get_buffer(key.split(".")[-1])
            shape = list(slot.shape)
            if ".ngram_embedding.shard_" in key:
                shape[0] = emb.rows_per_checkpoint_shard
            return (torch.randn(shape, generator=rng) * 0.03).bfloat16()

        return model, slots, read

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        yield build
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("fault", ["dtype", "shape", "rows"])
def test_loader_rejects_drift(synthetic, fault):
    model, slots, read = synthetic(4)

    def damaged(name):
        value = read(name)
        if fault == "dtype":
            return value.float()
        if fault == "shape" or ".ngram_embedding.shard_" in name:
            return value[:-1]
        return value

    with pytest.raises(ValueError, match="expected|PLE rows"):
        ref.install_weights(model, slots, damaged, "cpu")


@pytest.mark.parametrize("depth,length", [(4, 11), (4, 33), (40, 11), (40, 33)])
def test_native_replay(tmp_path, synthetic, depth, length):
    api = pytest.importorskip("rl_engine.runtime.provenance.qwen4_trace")
    pytest.importorskip("rl_engine.validation.models.qwen4_veomni_trace")
    from safetensors.torch import load_file

    device = os.environ.get("QW4_03_TEST_DEVICE", "cpu")
    if device == "cuda":
        from tools.validation.models.qwen4.reference_golden import configure_cuda

        configure_cuda()
    model, slots, read = synthetic(depth)
    ref.install_weights(model, slots, read, device, host_ple=length == 33)
    assert len(model.frozen) == 2 and len(model.unused) == 3 * depth // 4
    for key in model.frozen:
        table = model.get_parameter(key)
        assert not table.requires_grad
        rows = model.decoder.layers[1].ple.ple_embedding.rows_per_checkpoint_shard
        assert table.size(0) > rows and not table[rows:].count_nonzero()
    tokens, seed = ref.request(length)
    tokens = tokens.to(device)
    out = tmp_path / "synthetic"
    digest = ref.checkpoint._digest(
        {k: ref.checkpoint._tensor_record(v) for k, v in model.state_dict().items()}
    )
    result = ref.export_reference(model, tokens, seed, out, digest, "synthetic-923")
    assert result["ple_placement"] == ("cpu" if length == 33 else device)
    assert result["forward_records"] == 7 * depth + 5
    assert len(result["gradients"]) == {4: 125, 40: 1142}[depth]
    assert len(result["decisions"]) == depth * 9 // 4
    assert not set(model.unused).intersection(result["gradients"])
    assert all(p.grad is None for p in model.parameters())
    trace = api.OperatorTrace.from_json((out / "forward.json").read_text())
    assert [
        (i, rec.layer_id) for i, rec in enumerate(trace.records) if rec.layer_type == "ple"
    ] == [(9, 1)]
    saved = load_file(out / "request.safetensors")
    assert torch.equal(saved["targets"], tokens[1:].cpu())
    assert api.hash_tensor(saved["logits"]) == trace.records[-2].tensor_hash
    for name, record in result["gradients"].items():
        assert (
            ref.checkpoint._tensor_record(load_file(out / (name + ".safetensors"))[name]) == record
        )
    with pytest.raises(ValueError, match="request or logits"):
        ref.capture_backward(model, tokens.flip(0), seed, trace, pytest.fail)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    assert not any(p._post_accumulate_grad_hooks for p in model.parameters())


def test_parallel_verification(tmp_path, monkeypatch):
    ck = ref.checkpoint
    index = {"one": "b", "two": "a", "three": "a"}
    monkeypatch.setattr(ck, "_weight_map", lambda root: index)
    monkeypatch.setattr(ck, "_scan_checkpoint", lambda root: {})
    from hashlib import sha256

    for key in ("a", "b"):
        (tmp_path / key).write_bytes(key.encode())
    expected = {key: sha256(key.encode()).hexdigest() for key in ("a", "b")}
    monkeypatch.setattr(ck, "FILES_SHA256", ck._digest(expected))
    assert ck.verify_files(tmp_path, workers=2) == ck.verify_files(tmp_path)
    (tmp_path / "a").write_bytes(b"changed")
    with pytest.raises(ValueError, match="content differs"):
        ck.verify_files(tmp_path, workers=2)


@pytest.mark.parametrize(
    "target,error",
    [
        ("layers.1.ple", "layers.1.ple: saved gradient differs"),
        ("logits", "request.safetensors: saved tensors differ"),
        ("layers.0.routes", "decisions.safetensors: saved tensors differ"),
    ],
)
def test_corrupt_saved_tensor_aborts_replay(tmp_path, synthetic, monkeypatch, target, error):
    pytest.importorskip("rl_engine.runtime.provenance.qwen4_trace")
    pytest.importorskip("rl_engine.validation.models.qwen4_veomni_trace")
    from safetensors import torch as storage

    model, slots, read = synthetic(4)
    ref.install_weights(model, slots, read, "cpu")
    tokens, seed = ref.request(11)
    original = storage.save_file

    def corrupt(tensors, filename):
        if target in tensors:
            damaged = tensors[target].clone()
            damaged.view(torch.uint8).reshape(-1)[0].bitwise_xor_(1)
            tensors = {**tensors, target: damaged}
        original(tensors, filename)

    monkeypatch.setattr(storage, "save_file", corrupt)
    output = tmp_path / "corrupt"
    with pytest.raises(ValueError, match=error):
        ref.export_reference(model, tokens, seed, output, "a" * 64, "synthetic-923")
    assert not (output / "manifest.json").exists()
    assert all(p.grad is None for p in model.parameters())
