# SPDX-License-Identifier: MIT
"""CPU-only tests for the AMD bootstrap and report adapter."""

import importlib.util
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/operators/dsv4_4l"


def module(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


boot = module("prepare_dsv4_rocm_n1_n5")
report = module("package_dsv4_rocm_report")


def test_stage_retains_original_and_rejects_conflict(tmp_path):
    src, dst = tmp_path / "original", tmp_path / "stage/input"
    src.write_bytes(b"model")
    boot.stage_file(src, dst)
    boot.stage_file(src, dst)
    assert src.read_bytes() == dst.read_bytes() == b"model"
    other = tmp_path / "other"
    other.write_bytes(b"different")
    with pytest.raises(RuntimeError, match="Existing asset differs"):
        boot.stage_file(other, dst)
    assert dst.read_bytes() == b"model"


def test_stage_same_path(tmp_path):
    src = tmp_path / "source"
    src.write_bytes(b"data")
    boot.stage_file(src, src)
    assert src.read_bytes() == b"data"


def test_no_secret_forwarding(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "test-secret")
    monkeypatch.setenv("WANDB_ENTITY", "test-team")
    monkeypatch.setenv("GPUS", "0 1")
    env = boot.safe_env()
    assert not any(key.startswith("WANDB_") for key in env)
    assert env["GPUS"] == "0 1"


def test_namespaced_runs():
    class Fake:
        def init(self, **kwargs):
            return kwargs

    first = report.NamespacedWandb(Fake(), "20261130T010000Z-abc123")
    second = report.NamespacedWandb(Fake(), "20261130T020000Z-def456")
    a = first.init(id="dsv4-7l-N1", name="N1")
    b = second.init(id="dsv4-7l-N1", name="N1")
    assert a["id"] != b["id"]
    assert a["name"] == b["name"] == "N1"
    assert "-" not in a["id"]
    sync = report.sync_instructions(
        [a["id"]], "RL-Kernel", "dsv4-rocm", "https://api.wandb.ai"
    )
    assert a["id"] in sync
    assert "https://wandb.ai/RL-Kernel/dsv4-rocm" in sync


def test_existing_runtime_lock_is_immutable(monkeypatch, tmp_path):
    repo = tmp_path / "recipes"
    commit = "a" * 40
    pins = {"kernel": {"commit": boot.RLK_SHA}}
    image_id = "sha256:" + "b" * 64
    runtime = tmp_path / "runtime" / f"runtime-{commit[:12]}-gfx942.lock.json"
    boot.write(
        runtime,
        dict(recipe_commit=commit, sources=pins, gpu_arch="gfx942", image_id=image_id),
    )
    monkeypatch.setattr(boot, "git", lambda *args: commit)
    monkeypatch.setattr(boot, "output", lambda *args: image_id)
    assert boot.prepare_runtime(tmp_path, repo, pins, "gfx942") == runtime
    monkeypatch.setattr(boot, "output", lambda *args: "sha256:" + "c" * 64)
    with pytest.raises(RuntimeError, match="Locked runtime image not present"):
        boot.prepare_runtime(tmp_path, repo, pins, "gfx942")


def test_source_pin_is_distinct_from_recipe_reference():
    assert len(boot.RECIPES_SHA) == len(boot.RLK_SHA) == len(boot.VERL_SHA) == 40
    assert boot.RECIPES_SHA != boot.RLK_SHA != boot.VERL_SHA
    assert len(boot.MODEL_SHA) == len(boot.DAPO_SHA) == 64
