# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The pinned SGLang commit for the Qwen3.6 rollout adapter (RFC #642 Task 46)."""

from __future__ import annotations

import json
from pathlib import Path

from rl_engine.integrations.engines.rollout.sglang import qwen3_5_moe as adapter
from tools.validation.models import qwen3_5_moe_sglang_rollout as tool


def _pin() -> dict:
    return json.loads(tool.SGLANG_PIN.read_text())


def test_the_pinned_commit_is_the_validated_revision():
    pin = _pin()
    label = adapter.TESTED_SGLANG_SOURCES[pin["sglang"]["seam_files_digest"]]
    assert pin["sglang"]["commit"][:8] in label
    assert pin["miles"]["commit"][:8] in label
    assert len(pin["sglang"]["commit"]) == 40
    assert len(pin["miles"]["commit"]) == 40
    # The image's own SGLang is a different, refused revision.
    assert not any(
        d.startswith(pin["runtime"]["image_sglang_seam_files_digest"])
        for d in adapter.TESTED_SGLANG_SOURCES
    )


def _fake_sglang(root: Path, text: str = "x") -> Path:
    for name in adapter.SOURCE_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{name}:{text}")
    return root


def test_check_sglang_rejects_another_tree(tmp_path, capsys):
    root = _fake_sglang(tmp_path / "sglang")
    checked = tool.check_sglang(root)
    assert checked["matches_pin"] is False
    assert checked["missing_files"] == []
    assert checked["tested"] is None
    assert tool.main(["check-sglang", "--root", str(root)]) == 1
    assert json.loads(capsys.readouterr().out)["pinned_commit"] == _pin()["sglang"]["commit"]


def test_check_sglang_names_missing_seam_files(tmp_path):
    root = _fake_sglang(tmp_path / "sglang")
    (root / adapter.SOURCE_FILES[0]).unlink()
    checked = tool.check_sglang(root)
    assert checked["missing_files"] == [adapter.SOURCE_FILES[0]]
    assert checked["digest"] is None
    assert checked["matches_pin"] is False


def test_check_sglang_accepts_the_pinned_digest(tmp_path):
    root = _fake_sglang(tmp_path / "sglang")
    pin = _pin()
    pin["sglang"]["seam_files_digest"] = adapter.sglang_identity(root)["digest"]
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin))
    assert tool.check_sglang(root, pin_path)["matches_pin"] is True
    assert tool.main(["check-sglang", "--root", str(root), "--pin", str(pin_path)]) == 0


def test_check_sglang_stdout_is_only_json(tmp_path):
    """RL-Kernel logs on import; in a fresh process they must go to stderr, not stdout."""
    import os
    import subprocess
    import sys

    root = _fake_sglang(tmp_path / "sglang")
    env = {k: v for k, v in os.environ.items() if k != "RL_KERNEL_LOG_STREAM"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tool.REPO), env.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, str(Path(tool.__file__)), "check-sglang", "--root", str(root)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 1, done.stderr
    assert json.loads(done.stdout)["matches_pin"] is False
