# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The reduced-layer Qwen3.6 fixture used by the SGLang rollout evidence (RFC #642 Task 46).

CPU only: a synthetic eight-layer checkpoint with the real tensor naming stands in for the
pinned shards.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

safetensors_torch = pytest.importorskip("safetensors.torch")
torch = pytest.importorskip("torch")

from tools.validation.models import qwen3_5_moe_fixture as fixture  # noqa: E402
from tools.validation.models import qwen3_5_moe_sglang_rollout as tool  # noqa: E402

LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
LM = "model.language_model."


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_names() -> dict[str, str]:
    """Tensor name -> shard file, spread over three shards like the real checkpoint."""
    names = {
        f"{LM}embed_tokens.weight": "model-00001-of-00003.safetensors",
        f"{LM}norm.weight": "model-00003-of-00003.safetensors",
        "lm_head.weight": "model-00003-of-00003.safetensors",
        "model.visual.patch_embed.proj.weight": "model-00003-of-00003.safetensors",
        "mtp.fc.weight": "model-00003-of-00003.safetensors",
    }
    for layer in range(8):
        shard = (
            "model-00001-of-00003.safetensors" if layer < 3 else "model-00002-of-00003.safetensors"
        )
        names[f"{LM}layers.{layer}.input_layernorm.weight"] = shard
        names[f"{LM}layers.{layer}.mlp.gate.weight"] = shard
    return names


@pytest.fixture
def shards(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "shards"
    root.mkdir()
    weight_map = _tensor_names()
    by_file: dict[str, dict[str, torch.Tensor]] = {}
    for i, (name, shard) in enumerate(sorted(weight_map.items())):
        by_file.setdefault(shard, {})[name] = torch.full((2, 3), float(i), dtype=torch.bfloat16)
    for shard, tensors in by_file.items():
        safetensors_torch.save_file(tensors, str(root / shard), metadata={"format": "pt"})
    index = root / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 8,
            "layer_types": LAYER_TYPES * 2,
            "mtp_num_hidden_layers": 1,
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text("{}")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "manifest_id": "synthetic_v1",
                "model_identity": {
                    "model_id": "synthetic/Qwen3.6",
                    "revision": "0" * 40,
                    "weight_snapshot": {
                        "index_file": index.name,
                        "index_sha256": _sha(index),
                        "shards": [
                            {"filename": shard, "sha256": _sha(root / shard)} for shard in by_file
                        ],
                    },
                },
            }
        )
    )
    return root, manifest


def test_build_keeps_the_first_four_layers_and_records_the_cut(shards, tmp_path):
    root, manifest = shards
    out = tmp_path / "fixture"
    record = fixture.build(root, out, manifest, layers=4)

    from safetensors import safe_open

    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        kept = set(handle.keys())
    layers = {int(n.split(".")[3]) for n in kept if n.startswith(f"{LM}layers.")}
    assert layers == {0, 1, 2, 3}
    assert {f"{LM}embed_tokens.weight", f"{LM}norm.weight", "lm_head.weight"} <= kept
    assert "model.visual.patch_embed.proj.weight" in kept
    assert not any(n.startswith("mtp.") for n in kept)
    # Tensors are copied unchanged.
    with safe_open(str(root / "model-00002-of-00003.safetensors"), framework="pt") as src:
        name = f"{LM}layers.3.mlp.gate.weight"
        with safe_open(str(out / "model.safetensors"), framework="pt") as dst:
            assert torch.equal(src.get_tensor(name), dst.get_tensor(name))

    text = json.loads((out / "config.json").read_text())["text_config"]
    assert text == {"num_hidden_layers": 4, "layer_types": LAYER_TYPES, "mtp_num_hidden_layers": 0}
    assert (out / "tokenizer.json").is_file()
    assert record["source"] == fixture.SOURCE
    assert record["layer_types"] == LAYER_TYPES
    assert record["tensors"] == len(kept)
    assert (
        record["tensor_names_sha256"]
        == hashlib.sha256("\n".join(sorted(kept)).encode()).hexdigest()
    )
    assert record["model_safetensors_sha256"] == _sha(out / "model.safetensors")
    assert set(record["source_shards"]) == {
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    }
    assert json.loads((out / fixture.RECORD).read_text()) == record


def test_build_refuses_a_shard_that_differs_from_the_manifest(shards, tmp_path):
    root, manifest = shards
    data = json.loads(manifest.read_text())
    data["model_identity"]["weight_snapshot"]["shards"][0]["sha256"] = "f" * 64
    manifest.write_text(json.dumps(data))
    with pytest.raises(fixture.FixtureError, match="differs from the manifest"):
        fixture.build(root, tmp_path / "fixture", manifest)


def test_load_reports_the_diagnostic_topology_and_verifies_weights(shards, tmp_path):
    root, manifest = shards
    out = tmp_path / "fixture"
    record = fixture.build(root, out, manifest)
    loaded = fixture.load(out, verify_weights=True)
    assert loaded["diagnostic_topology"] is True
    assert loaded["weights_verified"] is True
    assert loaded["source"] == fixture.SOURCE
    assert loaded["model_safetensors_sha256"] == record["model_safetensors_sha256"]
    assert fixture.describe(out) == {**loaded, "weights_verified": False}


def test_a_two_layer_cut_is_not_the_diagnostic_topology(shards, tmp_path):
    root, manifest = shards
    out = tmp_path / "fixture"
    fixture.build(root, out, manifest, layers=2)
    assert fixture.load(out)["diagnostic_topology"] is False


def test_load_refuses_a_config_that_differs_from_the_record(shards, tmp_path):
    root, manifest = shards
    out = tmp_path / "fixture"
    fixture.build(root, out, manifest)
    config = json.loads((out / "config.json").read_text())
    config["text_config"]["layer_types"][3] = "linear_attention"
    config["text_config"]["mtp_num_hidden_layers"] = 1
    (out / "config.json").write_text(json.dumps(config))
    with pytest.raises(fixture.FixtureError, match="layer_types.*mtp_num_hidden_layers"):
        fixture.load(out)


def test_changed_weights_are_caught_only_when_verified(shards, tmp_path):
    root, manifest = shards
    out = tmp_path / "fixture"
    fixture.build(root, out, manifest)
    safetensors_torch.save_file({"x": torch.zeros(1)}, str(out / "model.safetensors"))
    fixture.load(out)
    with pytest.raises(fixture.FixtureError, match="model.safetensors sha256"):
        fixture.load(out, verify_weights=True)


def test_a_checkpoint_without_a_record(tmp_path):
    assert fixture.describe(tmp_path) is None
    with pytest.raises(fixture.FixtureError, match="not a recorded fixture"):
        fixture.load(tmp_path)


def test_a_record_written_before_the_source_field(shards, tmp_path):
    root, manifest = shards
    out = tmp_path / "fixture"
    record = fixture.build(root, out, manifest)
    del record["source"]
    (out / fixture.RECORD).write_text(json.dumps(record))
    assert fixture.load(out)["source"] == fixture.SOURCE


def test_run_stops_before_the_engine_on_a_mismatched_fixture(shards, tmp_path, monkeypatch):
    root, manifest = shards
    out = tmp_path / "fixture"
    fixture.build(root, out, manifest)
    config = json.loads((out / "config.json").read_text())
    config["text_config"]["num_hidden_layers"] = 40
    (out / "config.json").write_text(json.dumps(config))

    def no_engine(*args, **kwargs):
        raise AssertionError("the engine must not start")

    monkeypatch.setattr(tool.subprocess, "run", no_engine)
    with pytest.raises(SystemExit, match="STOP: .*num_hidden_layers 40"):
        tool.main(["run", "--model", str(out), "--out", str(tmp_path / "run"), "--mode", "observe"])


def test_run_records_the_fixture_in_run_json(shards, tmp_path, monkeypatch):
    root, manifest = shards
    out = tmp_path / "fixture"
    fixture.build(root, out, manifest)
    run_dir = tmp_path / "run"

    def refused_engine(argv, **kwargs):
        response = Path(argv[argv.index("--response") + 1])
        response.write_text(json.dumps({"engine_start_error": "RuntimeError: refused"}))
        return tool.subprocess.CompletedProcess(argv, 1)

    for name in (
        "PYTHONPATH",
        "RL_KERNEL_SGLANG_ROLLOUT",
        "RL_KERNEL_SGLANG_READBACK_DIR",
        "RL_KERNEL_SGLANG_SHADOW",
        "RL_KERNEL_SGLANG_ALLOW_UNTESTED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tool.sys, "path", list(tool.sys.path))
    monkeypatch.setattr(tool.subprocess, "run", refused_engine)
    assert tool.main(["run", "--model", str(out), "--out", str(run_dir), "--mode", "strict"]) == 1
    result = json.loads((run_dir / "run.json").read_text())
    assert result["fixture"] == fixture.load(out)
    assert result["fixture"]["diagnostic_topology"] is True
