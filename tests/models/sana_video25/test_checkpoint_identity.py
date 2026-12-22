# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import re

import pytest

from rl_engine.models.sana_video25 import checkpoint_identity as identity
from rl_engine.models.sana_video25.checkpoint_identity import BASE_WEIGHTS, verify_files

pytestmark = pytest.mark.unit
FEW_STEP_WEIGHTS = "checkpoints/SANA_Video_2.5_fewstep.safetensors"


def test_release_pins():
    """The pins are unchanged since they were compared with GitHub and Hugging Face."""
    pins = json.dumps(identity.CHECKPOINT, sort_keys=True).encode()
    assert hashlib.sha256(pins).hexdigest() == (
        "f2f6de3b65f85b2d2a1242bdaa09ccc75b0e262103a2788ff1351602c45ab066"
    )
    assert identity.FILES[BASE_WEIGHTS]["size"] == 33835143848


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    """Tiny base weights, a notice longer than one read, and few-step weights without a pin."""
    files = {BASE_WEIGHTS: b"base", "NOTICE": bytes((1 << 20) + 1)}
    (tmp_path / "checkpoints").mkdir()
    for name, data in (files | {FEW_STEP_WEIGHTS: b"few-step"}).items():
        (tmp_path / name).write_bytes(data)
    pins = {n: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in files.items()}
    monkeypatch.setattr(identity, "FILES", pins)
    return tmp_path


def test_valid_snapshot(snapshot):
    verify_files(snapshot, identity.FILES)


@pytest.mark.parametrize("name", [BASE_WEIGHTS, "NOTICE"])
def test_changed_content(snapshot, name):
    data = (snapshot / name).read_bytes()
    (snapshot / name).write_bytes(data[:-1] + b"?")
    with pytest.raises(ValueError, match=f"{re.escape(name)}: SHA-256"):
        verify_files(snapshot, identity.FILES)
    verify_files(snapshot, identity.FILES.keys() - {name})  # reads only the files it is given


def test_few_step_weights(snapshot):
    (snapshot / FEW_STEP_WEIGHTS).replace(snapshot / BASE_WEIGHTS)
    with pytest.raises(ValueError, match=f"{re.escape(BASE_WEIGHTS)}: 8 bytes, pinned 4"):
        verify_files(snapshot, [BASE_WEIGHTS])


def test_missing_pin(snapshot):
    del identity.FILES["NOTICE"]
    for name in ("NOTICE", FEW_STEP_WEIGHTS):
        with pytest.raises(ValueError, match=f"{re.escape(name)}: not pinned"):
            verify_files(snapshot, [name])


def test_missing_file(snapshot):
    (snapshot / "NOTICE").unlink()
    with pytest.raises(FileNotFoundError, match="NOTICE"):
        verify_files(snapshot, identity.FILES)
