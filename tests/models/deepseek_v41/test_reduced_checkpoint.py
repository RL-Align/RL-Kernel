# SPDX-License-Identifier: Apache-2.0
import json
import shutil
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.models.deepseek_v41 import reduced_checkpoint as rc
from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

FIXTURES = Path(__file__).parent / "fixtures"
PROFILE_LAYERS = (0, 1, 2, 3, 20, 21, 22, 24)


class LocalReader:
    """Stands in for PinnedCheckpointReader over local shard files."""

    revision = "0" * 40
    base = "local://"

    def __init__(self, root: Path, index: dict[str, str]):
        self.root, self.index = root, index

    def header(self, shard):
        with (self.root / shard).open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            return size + 8, json.loads(f.read(size))


def make_release(root: Path):
    g = torch.Generator().manual_seed(0)
    shards = {
        "model-00001-of-00002.safetensors": {
            "embed.weight": torch.randn(11, 6, generator=g, dtype=torch.float32),
            "layers.5.attn.wq_a.weight": torch.randn(3, 5, generator=g).bfloat16(),
            "norm.weight": torch.randn(6, generator=g).bfloat16(),
            "mtp.0.norm.weight": torch.randn(6, generator=g).bfloat16(),
            **{
                f"layers.{i}.attn_norm.weight": torch.randn(6 + i, generator=g).bfloat16()
                for i in PROFILE_LAYERS[:4]
            },
        },
        "model-00002-of-00002.safetensors": {
            "head.weight": torch.randn(11, 6, generator=g).bfloat16(),
            "layers.1.engram.embed.weight": torch.randint(
                -128, 127, (97, 3), generator=g, dtype=torch.int8
            ),
            "layers.23.ffn_norm.weight": torch.randn(4, generator=g).bfloat16(),
            **{
                f"layers.{i}.ffn_norm.weight": torch.randn(i, generator=g).bfloat16()
                for i in PROFILE_LAYERS[4:]
            },
        },
    }
    index = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(root / shard))
        index.update({k: shard for k in tensors})
    return index, {k: v for t in shards.values() for k, v in t.items()}


def prepare_output(out: Path):
    out.mkdir()
    shutil.copy(FIXTURES / "config.json", out / "config.json")
    for name in rc.SIDE_FILES:
        (out / name).write_text("{}")


def local_fetch(root, calls, fail_after=None):
    def fetch(reader, shard, start, end, retries):
        if fail_after is not None and len(calls) >= fail_after:
            raise RuntimeError("injected network failure")
        calls.append((shard, start, end))
        with (root / shard).open("rb") as f:
            f.seek(start)
            return f.read(end - start)

    return fetch


def test_selects_profile_layers_and_globals_only(tmp_path):
    index, _ = make_release(tmp_path)
    profile = DeepSeekV41Config.from_json(FIXTURES / "config.json").reduced_profile("4+4")
    assert profile.layer_ids == PROFILE_LAYERS
    keys = rc.reduced_keys(index, profile)
    assert "layers.23.ffn_norm.weight" not in keys and "mtp.0.norm.weight" not in keys
    assert "layers.1.engram.embed.weight" in keys
    del index["layers.24.ffn_norm.weight"]
    with pytest.raises(ValueError, match="layers"):
        rc.reduced_keys(index, profile)


def test_plan_splits_and_merges_only_contiguous_bytes(tmp_path):
    index, _ = make_release(tmp_path)
    reader = LocalReader(tmp_path, index)
    _, header = reader.header("model-00001-of-00002.safetensors")
    keys = ["embed.weight", "norm.weight"]
    prefix, total, chunks = rc.plan_shard(header, keys, chunk_bytes=40)
    assert all(hi - lo <= 40 for lo, hi, _ in chunks)
    copied = sum(hi - lo for lo, hi, _ in chunks)
    assert total == len(prefix) + copied
    assert copied == sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in keys)


def test_slice_is_bytewise_exact_and_resumes(tmp_path, monkeypatch):
    src = tmp_path / "release"
    src.mkdir()
    index, tensors = make_release(src)
    out = tmp_path / "slice"
    prepare_output(out)
    reader = LocalReader(src, index)

    calls = []
    monkeypatch.setattr(rc, "_fetch_range", local_fetch(src, calls, fail_after=5))
    with pytest.raises(RuntimeError, match="injected"):
        rc.fetch_reduced(out, "4+4", workers=1, chunk_bytes=16, reader=reader)
    assert not (out / "manifest.json").exists()
    first = list(calls)

    calls.clear()
    monkeypatch.setattr(rc, "_fetch_range", local_fetch(src, calls))
    manifest = rc.fetch_reduced(out, "4+4", workers=3, chunk_bytes=16, reader=reader)
    assert not set(first) & set(calls), "completed chunks must not be fetched again"

    selected = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(selected) == set(rc.reduced_keys(index, reader_profile()))
    for shard in set(selected.values()):
        for key, value in load_file(str(out / shard)).items():
            assert selected[key] == shard
            assert value.dtype == tensors[key].dtype
            assert torch.equal(value.view(torch.uint8), tensors[key].view(torch.uint8))
    assert manifest["profile_fingerprint"] == reader_profile().fingerprint
    profile = json.loads((out / "reduced_profile.json").read_text())
    assert profile["decoder_layer_ids"] == [20, 21, 22, 24]
    assert not list(out.glob("*.partial")) and not list(out.glob("*.progress.jsonl"))

    calls.clear()
    rc.fetch_reduced(out, "4+4", workers=1, chunk_bytes=16, reader=reader)
    assert calls == []


def test_tampered_slice_is_rejected(tmp_path, monkeypatch):
    src = tmp_path / "release"
    src.mkdir()
    index, _ = make_release(src)
    out = tmp_path / "slice"
    prepare_output(out)
    reader = LocalReader(src, index)
    monkeypatch.setattr(rc, "_fetch_range", local_fetch(src, []))
    rc.fetch_reduced(out, "4+4", workers=2, chunk_bytes=64, reader=reader)
    shard = out / "model-00002-of-00002.safetensors"
    with shard.open("ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="differs"):
        rc.fetch_reduced(out, "4+4", reader=reader)


def reader_profile():
    return DeepSeekV41Config.from_json(FIXTURES / "config.json").reduced_profile("4+4")
