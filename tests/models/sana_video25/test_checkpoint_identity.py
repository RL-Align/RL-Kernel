# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json

import pytest

from rl_engine.models.sana_video25 import checkpoint_identity as identity
from rl_engine.models.sana_video25.checkpoint_identity import BASE_WEIGHTS, verify_files

pytestmark = pytest.mark.unit


def test_release_pins():
    """The pins are unchanged since they were compared with GitHub and Hugging Face."""
    pins = json.dumps(identity.CHECKPOINT, sort_keys=True).encode()
    assert hashlib.sha256(pins).hexdigest() == (
        "f2f6de3b65f85b2d2a1242bdaa09ccc75b0e262103a2788ff1351602c45ab066"
    )


def test_few_step_weights(tmp_path):
    with pytest.raises(ValueError, match="not pinned"):
        verify_files(tmp_path, ["checkpoints/SANA_Video_2.5_fewstep.safetensors"])
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / BASE_WEIGHTS).write_bytes(b"few-step")
    with pytest.raises(ValueError, match="8 bytes, pinned 33835143848"):
        verify_files(tmp_path, [BASE_WEIGHTS])


def test_changed_digest_and_missing_pin(tmp_path, monkeypatch):
    pins = {}
    for name, data in {"LICENSE": b"license", "NOTICE": bytes((1 << 20) + 1)}.items():
        (tmp_path / name).write_bytes(data)
        pins[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    monkeypatch.setattr(identity, "FILES", pins)
    verify_files(tmp_path, pins)
    with (tmp_path / "NOTICE").open("r+b") as stream:
        stream.seek(-1, 2)  # in the second chunk
        stream.write(b"?")
    with pytest.raises(ValueError, match="NOTICE: SHA-256"):
        verify_files(tmp_path, pins)
    verify_files(tmp_path, ["LICENSE"])  # reads only the files it is given
    del pins["NOTICE"]
    with pytest.raises(ValueError, match="NOTICE: not pinned"):
        verify_files(tmp_path, ["NOTICE"])
