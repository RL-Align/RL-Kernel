# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The row 03 framework gate fails on its own checks (RFC #954)."""

from __future__ import annotations

import importlib
import importlib.util
import io
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

GATE = Path(__file__).resolve().parents[2] / "tools" / "validation" / "qwen3_8_framework_gate"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"qwen3_8_gate_{name}", GATE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ARCHS = ["Qwen3_5ForConditionalGeneration", "Qwen3_5MTP"]


@pytest.mark.parametrize("registered, code", [(ARCHS, 0), (ARCHS[:1], 1), ([], 1)])
def test_missing_vllm_arch_fails_the_import_check(monkeypatch, capsys, registered, code):
    check = _load("check_imports")
    registry = SimpleNamespace(
        ModelRegistry=SimpleNamespace(get_supported_archs=lambda: registered)
    )

    class _Anything:
        def __getattr__(self, name):
            return name

    def fake(name):
        return registry if name.endswith("models.registry") else _Anything()

    monkeypatch.setattr(check.importlib, "import_module", fake)
    assert check.main() == code
    assert ("FAIL vllm registry" in capsys.readouterr().out) == bool(code)


def _rows(logprobs=(-1.0, -2.0), ids=(5, 6), mask=True):
    mask = SimpleNamespace(token_ids=[[i] for i in ids], logprobs=[[-1.0]] * len(ids))
    return [(list(ids), list(logprobs), mask)]


def test_a_good_rollout_passes():
    smoke = _load("rollout_smoke")
    other = _rows(logprobs=(-3.0, -4.0))
    assert smoke.failures(_rows(), other, _rows()) == []


@pytest.mark.parametrize(
    "bad",
    [
        _rows(logprobs=(float("-inf"), -1.0)),
        _rows(logprobs=(float("nan"), -1.0)),
        _rows(logprobs=(0.5, -1.0)),
        _rows(logprobs=()),
        [([5, 6], [-1.0, -2.0], None)],
        [([5, 6], [-1.0, -2.0], SimpleNamespace(token_ids=[[5]], logprobs=[[-1.0]]))],
    ],
)
def test_bad_logprobs_or_mask_fail_the_rollout(bad):
    smoke = _load("rollout_smoke")
    assert smoke.failures(bad, _rows(logprobs=(-3.0, -4.0)), bad)


def test_unchanged_or_unrestored_weights_fail_the_rollout():
    smoke = _load("rollout_smoke")
    other = _rows(logprobs=(-3.0, -4.0))
    assert smoke.failures(_rows(), _rows(), _rows())
    assert smoke.failures(_rows(), other, other)
    assert smoke.failures([], [], [])


def _layer(path, entries):
    with tarfile.open(path, "w") as tar:
        for name, link, data in entries:
            info = tarfile.TarInfo(name)
            if link:
                info.type, info.linkname = tarfile.SYMTYPE, link
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return str(path)


@pytest.fixture()
def image(tmp_path):
    if b"GNU tar" not in subprocess.run(["tar", "--version"], capture_output=True).stdout:
        pytest.skip("the unpacker needs GNU tar")
    root, outside = tmp_path / "rootfs", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    return _load("unpack_image"), str(root.resolve()), outside


def test_layer_is_applied_inside_the_root(tmp_path, image):
    unpack, root, _ = image
    unpack.apply_layer(root, _layer(tmp_path / "ok.tar", [("file", None, b"x")]))
    assert (Path(root) / "file").read_bytes() == b"x"


def test_layer_entry_outside_the_root_stops_the_unpack(tmp_path, image):
    unpack, root, outside = image
    (Path(root) / "a").symlink_to(outside)  # left by an earlier layer
    with pytest.raises(RuntimeError, match="outside the root"):
        unpack.apply_layer(root, _layer(tmp_path / "bad.tar", [("a/evil", None, b"x")]))
    assert not list(outside.iterdir())


@pytest.mark.parametrize("link", ["absolute", "../outside"])
def test_link_and_member_in_one_layer_cannot_leave_the_root(tmp_path, image, link):
    unpack, root, outside = image
    target = str(outside) if link == "absolute" else link
    layer = _layer(tmp_path / "bad.tar", [("a", target, b""), ("a/evil", None, b"x")])
    with pytest.raises(subprocess.CalledProcessError):
        unpack.apply_layer(root, layer)
    assert not list(outside.iterdir())


def test_tiny_checkpoint_does_not_copy_a_weight_index_or_directories(tmp_path):
    tiny = _load("make_tiny_checkpoint")
    meta, out = tmp_path / "meta", tmp_path / "out"
    (meta / "subdir").mkdir(parents=True)
    out.mkdir()
    for name in ("tokenizer.json", "config.json", "model.safetensors.index.json"):
        (meta / name).write_text("{}")
    tiny.copy_metadata(meta, out)
    assert [path.name for path in out.iterdir()] == ["tokenizer.json"]


def test_a_mask_without_the_sampled_token_fails_the_rollout():
    smoke = _load("rollout_smoke")
    ids, logprobs, mask = _rows()[0]
    wrong = SimpleNamespace(token_ids=[[ids[0] + 1000]] * len(ids), logprobs=mask.logprobs)
    bad = [(ids, logprobs, wrong)]
    assert smoke.failures(bad, _rows(logprobs=(-3.0, -4.0)), bad)


@pytest.mark.parametrize("name", [".wh.", ".wh..", "d/.wh..."])
def test_a_whiteout_without_a_target_stops_the_unpack(tmp_path, image, name):
    unpack, root, _ = image
    (Path(root) / "d").mkdir()
    (Path(root) / "keep").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="malformed whiteout"):
        unpack.apply_layer(root, _layer(tmp_path / "bad.tar", [(name, None, b"")]))
    assert (Path(root) / "keep").exists()
