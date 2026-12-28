# SPDX-License-Identifier: Apache-2.0
"""CPU tests of ``pins.py`` (the per-file sha256 refusal every hook runs first)."""

import hashlib
import types

import pytest

from rl_engine.integrations.orchestrators.miles import pins


def _module(tmp_path, name, text):
    path = tmp_path / f"{name.replace('.', '_')}.py"
    path.write_text(text)
    m = types.ModuleType(name)
    m.__file__ = str(path)
    return m, hashlib.sha256(text.encode()).hexdigest()


def test_verify_accepts_the_pinned_bytes(tmp_path):
    m, digest = _module(tmp_path, "miles.x", "A = 1\n")
    assert pins.verify(m, {"miles.x": digest}) == digest


def test_verify_refuses_drift(tmp_path):
    m, digest = _module(tmp_path, "miles.x", "A = 1\n")
    with pytest.raises(pins.PinError, match="sha256"):
        pins.verify(m, {"miles.x": "0" * 64})


def test_verify_refuses_an_unpinned_module(tmp_path):
    m, _ = _module(tmp_path, "miles.y", "")
    with pytest.raises(pins.PinError, match="no pin"):
        pins.verify(m, {})


def test_table_covers_every_hook_target():
    import ast
    from pathlib import Path

    # read TARGETS without importing the bootstrap (importing it runs the shadowed sitecustomize)
    src = Path(pins.__file__).with_name("bootstrap") / "sitecustomize.py"
    tree = ast.parse(src.read_text())
    targets = next(
        ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "TARGETS"
    )
    assert set(targets) <= set(pins.FILES) and len(targets) == 7
    assert all(len(v) == 64 for v in pins.FILES.values())
    assert pins.MILES_REVISION.startswith("95d7d277")


def test_checkout_revision_reads_git_head(tmp_path):
    (tmp_path / ".git/refs/heads").mkdir(parents=True)
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/release\n")
    (tmp_path / ".git/refs/heads/release").write_text(pins.MILES_REVISION + "\n")
    assert pins.miles_checkout_revision(str(tmp_path)) == pins.MILES_REVISION
    assert pins.miles_checkout_revision(str(tmp_path / "none")) is None


@pytest.mark.parametrize("box", ["h100", "b200"])
def test_hardware_manifest_matches_the_pins(box):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[4]
    m = json.loads((root / f"configs/hardware/muse_glimmer_miles_{box}.json").read_text())
    assert m["schema"] == "rlk.hardware.miles.v1"
    assert m["pins"] == {"miles": pins.MILES_REVISION, "sglang_miles": pins.SGLANG_REVISION, "torchtitan": pins.TORCHTITAN_REVISION}
    assert m["packages"]["torch"] == pins.TORCH_VERSION and len(m["gpus"]) == 2
