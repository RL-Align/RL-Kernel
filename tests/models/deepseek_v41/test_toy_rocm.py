# SPDX-License-Identifier: Apache-2.0
"""Toy-size DSv4.1 checkpoint for the ROCm model: layout checks (CPU) and a GPU smoke run."""

import hashlib
import json
import struct

import pytest
import torch

from rl_engine.models.deepseek_v41.checkpoint import LayerCheckpoint
from rl_engine.models.deepseek_v41.config import DeepSeekV41Config
from rl_engine.models.deepseek_v41.toy_rocm import checkpoint_spec, random_checkpoint, toy_config

_ST = {
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.float8_e8m0fnu,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I8": torch.int8,
    "I64": torch.int64,
}


def _header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def _digest(directory):
    h = hashlib.sha256()
    for p in sorted(directory.iterdir()):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    # Few routed experts keep the CPU checks fast; the GPU test uses all 384.
    config = toy_config(n_routed_experts=16)
    return config, random_checkpoint(tmp_path_factory.mktemp("toy_small"), config, seed=1)


def test_toy_config_validates():
    config = DeepSeekV41Config(toy_config())
    t = config.text
    assert t["num_hidden_layers"] == 7 and len(t["compress_ratios"]) == 7
    assert (t["n_routed_experts"], t["num_experts_per_tok"], t["head_dim"]) == (384, 6, 512)
    assert t["hidden_size"] % 128 == 0 and t["moe_intermediate_size"] % 64 == 0
    config.plan_layers(tuple(range(7)))
    config.validate_topology(tp=4, world_size=4)


def test_every_spec_key_is_in_the_index(small):
    config, directory = small
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    spec = checkpoint_spec(config)
    assert set(index) == set(spec)
    headers = {}
    for name, (shape, dtype, _kind) in spec.items():
        shard = index[name]
        if shard not in headers:
            headers[shard] = _header(directory / shard)
        info = headers[shard][name]
        assert _ST[info["dtype"]] == dtype, name
        assert tuple(info["shape"]) == tuple(shape), name
    assert (directory / "token-map.safetensors").exists()
    assert (directory / "engram-1-rows.safetensors").exists()


def test_layer_checkpoint_projection(small):
    _, directory = small
    ck = LayerCheckpoint(directory)
    w, s = ck.projection("layers.0.attn.wq_a", device="cpu")
    assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.float8_e8m0fnu
    assert s.shape == ((w.shape[0] + 31) // 32, w.shape[1] // 32)
    w, s = ck.projection("layers.3.ffn.experts.5.w1", device="cpu")
    assert w.dtype == torch.uint8 and s.dtype == torch.uint8
    assert s.shape == (w.shape[0], w.shape[1] // 16)
    w, s = ck.projection("layers.1.attn.compressor.wkv", device="cpu")
    assert w.dtype == torch.bfloat16 and s is None
    t = ck.tensor("layers.0.ffn.gate.bias")
    assert t.dtype == torch.float32 and torch.isfinite(t).all()


def test_token_map_and_engram_rows(small):
    from safetensors.torch import load_file

    config, directory = small
    t = DeepSeekV41Config(config).text
    tm = load_file(str(directory / "token-map.safetensors"))["token_map"]
    assert tm.dtype == torch.int64 and tm.numel() == t["vocab_size"]
    assert int(tm.min()) == 0 and int(tm.max()) + 1 == t["engram_compressed_vocab_size"]
    rows = load_file(str(directory / "engram-1-rows.safetensors"))
    assert rows["original_row_ids"].shape[0] == t["engram_num_embeddings"][0]
    assert rows["layers.1.engram.embed.weight"].dtype == torch.float8_e4m3fn


def test_same_seed_is_bitwise_identical(tmp_path):
    config = toy_config(n_routed_experts=8)
    a = random_checkpoint(tmp_path / "a", config, seed=7, layers=2)
    b = random_checkpoint(tmp_path / "b", config, seed=7, layers=2)
    c = random_checkpoint(tmp_path / "c", config, seed=8, layers=2)
    assert _digest(a) == _digest(b)
    assert _digest(a) != _digest(c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_smoke_prefill_and_decode(tmp_path):
    from rl_engine.models.deepseek_v41.model import DeepSeekV41TextModel

    directory = random_checkpoint(tmp_path / "toy", toy_config(), seed=0)
    assert sum(p.stat().st_size for p in directory.iterdir()) < 3 * 2**30
    before = torch.cuda.memory_allocated()
    model = DeepSeekV41TextModel.from_checkpoint(
        directory, layer_ids=tuple(range(7)), device="cuda", max_seq_len=64, max_batch_size=2
    )
    assert torch.cuda.memory_allocated() - before < 12 * 2**30
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(3, 2048, (2, 24), generator=g).cuda()
    steps = torch.randint(3, 2048, (2, 2), generator=g).cuda()

    def run():
        outs = [model(ids, start_pos=0).logits]
        for i in range(2):
            outs.append(model(steps[:, i : i + 1], start_pos=24 + i).logits)
        return outs

    first = run()
    assert [tuple(x.shape) for x in first] == [(2, 24, 2048), (2, 1, 2048), (2, 1, 2048)]
    assert all(torch.isfinite(x).all() for x in first)
    second = run()
    for x, y in zip(first, second, strict=True):
        assert torch.equal(x, y)
