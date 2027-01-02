# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the GLM-5.4 source and launch evidence."""

import hashlib
import io
import json
import sys
import tarfile

import pytest

from rl_engine.validation.models import glm54_framework_snapshot as snapshot
from tools.validation.models.glm54_framework_snapshot import collect, main


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def test_verify_image_and_detect_layer_substitution(tmp_path, monkeypatch):
    # Mirror the final four layers without contacting a registry.
    layers = [{}] * 121
    for n, (root, (branch, commit)) in enumerate(snapshot.CHECKOUTS.items(), 121):
        path = tmp_path / f"{n}.tar.gz"
        files = {"HEAD": commit}
        if branch:
            files = {"HEAD": f"ref: {branch}", branch: commit}
        with tarfile.open(path, "w:gz") as archive:
            for name, value in files.items():
                entry = tarfile.TarInfo(f"{root}/.git/{name}")
                entry.size = len(value)
                archive.addfile(entry, io.BytesIO(value.encode()))
        layers.append({"digest": digest(path.read_bytes())})
    with tarfile.open(tmp_path / "124.tar.gz", "w:gz"):
        pass
    layers.append({"digest": digest((tmp_path / "124.tar.gz").read_bytes())})
    manifest = json.dumps({"layers": layers}).encode()
    index = json.dumps(
        {
            "manifests": [
                {
                    "platform": {"os": "linux", "architecture": "amd64"},
                    "digest": digest(manifest),
                }
            ]
        }
    ).encode()
    (tmp_path / "index.json").write_bytes(index)
    (tmp_path / "amd64.json").write_bytes(manifest)
    monkeypatch.setattr(snapshot, "INDEX", digest(index))
    monkeypatch.setattr(snapshot, "AMD64", digest(manifest))
    result = snapshot.image_snapshot(tmp_path)
    assert result["checkouts"]["root/miles"]["ref"] == "refs/heads/glm-5.4"
    assert result["checkouts"]["root/Megatron-LM"]["ref"] is None

    path.write_bytes(b"substituted layer")
    with pytest.raises(ValueError, match="tar.gz: expected"):
        snapshot.image_snapshot(tmp_path)
    (tmp_path / "amd64.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="amd64.json: expected"):
        snapshot.image_snapshot(tmp_path)
    (tmp_path / "index.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="index.json: expected"):
        snapshot.image_snapshot(tmp_path)


def test_missing_git_head_is_not_an_installed_revision():
    with pytest.raises(ValueError, match="HEAD"):
        snapshot._checkout_refs([])


def test_mixed_checkpoint_is_rejected_before_loading_frameworks(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"model_type":"glm_loop"}')
    with pytest.raises(ValueError, match="config.json: expected"):
        snapshot._config(config)


def recipe(full):
    checkpoint = "/test/" + ("GLM-5.4-BF16" if full else snapshot.REDUCED)
    flags = f"""
    --num-layers {106 if full else 19} --num-experts {256 if full else 16}
    --actor-num-nodes {4 if full else 1} --actor-num-gpus-per-node 8
    --tensor-model-parallel-size 2 --context-parallel-size 4 --pipeline-model-parallel-size 1
    --expert-model-parallel-size {32 if full else 8}
    --rollout-num-gpus-per-engine {32 if full else 2}
    --sglang-attn-dp-size {32 if full else 2} --sglang-ep-size {32 if full else 2}
    --sglang-dsa-topk-backend flashinfer --sglang-lora-backend triton
    --sglang-router-policy consistent_hashing --sequence-parallel --allgather-cp
    --lora-rank 16 --lora-alpha 32 --target-modules q_a_proj,o_proj
    --use-rollout-routing-replay --check-lora-weight-equal --use-output-store --colocate
    --advantage-estimator grpo --rm-type deepscaler --rollout-temperature 1
    --spec miles_plugins.models.glm_loop.glm_loop get_glm_loop_spec
    --hf-checkpoint {checkpoint} --ref-load {checkpoint} --prompt-data /data
    --unused-private-flag do-not-emit --object-store-backend mooncake
    """
    store = dict(
        protocol="tcp",
        global_segment_size="32gb" if full else "16gb",
        master_server_address="127.0.0.1:50051",
        local_buffer_size="2gb",
    )
    args = flags.split() + ["--mooncake-store-init-kwargs", json.dumps(store)]
    if full:
        args.extend(["--sglang-kv-cache-dtype", "bfloat16"])
    return args


@pytest.mark.parametrize("model", [snapshot.FULL, snapshot.REDUCED])
def test_bf16_recipe_and_redaction(model):
    full = model == snapshot.FULL
    report = snapshot.recipe_snapshot(model, recipe(full))
    assert report["sglang-kv-cache-dtype"] == ("bfloat16" if full else None)
    assert report["actor-num-gpus-per-node"] == 8
    assert report["rollout-num-gpus-per-engine"] == (32 if full else 2)
    assert "do-not-emit" not in json.dumps(report)


@pytest.mark.parametrize(
    "name,value",
    [
        ("--num-layers", "78"),
        ("--ref-load", "/another"),
        ("--spec", "other"),
        ("--sglang-kv-cache-dtype", "fp8"),
        ("--rollout-num-gpus-per-engine", "2"),
    ],
)
def test_reject_recipe_drift(name, value):
    args = recipe(True)
    args[args.index(name) + 1] = value
    with pytest.raises(ValueError):
        snapshot.recipe_snapshot(snapshot.FULL, args)


def test_missing_duplicate_and_bridge_flags():
    args = recipe(False)
    for changed in (
        [t for t in args if t != "--allgather-cp"],
        args + ["--num-layers", "19"],
        args + ["--num-layers=106"],
        args + ["--megatron-to-hf-mode", "bridge"],
        args + ["--sglang-kv-cache-dtype=bfloat16"],
    ):
        with pytest.raises(ValueError):
            snapshot.recipe_snapshot(snapshot.REDUCED, changed)


def test_failed_probe_does_not_hide_independent_evidence(tmp_path):
    def unavailable():
        raise ImportError("missing optional dependency")

    (tmp_path / "verl").mkdir()
    (tmp_path / "verl/model.py").write_text("class GlmLoopModel: pass")
    report = collect({"spec": unavailable, "verl": lambda: snapshot.verl_snapshot(tmp_path)})
    assert report["spec"]["status"] == "error"
    assert report["spec"]["type"] == "ImportError"
    assert report["verl"]["result"]["hits"] == ["verl/model.py"]
    assert not report["verl"]["result"]["runtime_tested"]


def test_cli_persists_other_results_and_returns_nonzero_on_error(tmp_path, monkeypatch):
    (tmp_path / "verl").mkdir()
    (tmp_path / "verl/package.py").write_text("")
    output = tmp_path / "snapshot.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "snapshot",
            "--output",
            str(output),
            "--image-dir",
            str(tmp_path),
            "--verl-root",
            str(tmp_path),
        ],
    )
    assert main() == 1
    report = json.loads(output.read_text())
    assert report["image"]["type"] == "FileNotFoundError"
    assert report["verl_source"]["result"]["hits"] == []
