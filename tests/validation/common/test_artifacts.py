# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared validation shards."""

import json

import pytest
import torch

from rl_engine.validation.common.artifacts import (
    check_tensor,
    check_tensors,
    load_shard,
    save_shard,
    write_json,
)

pytestmark = pytest.mark.unit


def test_shard_round_trip(tmp_path):
    path = tmp_path / "inputs.safetensors"
    tokens = torch.arange(6).reshape(2, 3)
    digest = save_shard(path, {"ids": tokens, "transposed": tokens.T})
    values = load_shard(path, digest)
    assert torch.equal(values["transposed"], tokens.T)
    check_tensor("ids", values["ids"], (2, 3), torch.int64)
    specs = {"ids": ((2, 3), torch.int64), "transposed": ((3, 2), torch.int64)}
    check_tensors(values, specs)
    with pytest.raises(ValueError, match="ids"):
        check_tensor("ids", values["ids"], (2, 3), torch.int32)
    with pytest.raises(ValueError, match="unexpected or missing"):
        check_tensors({"ids": values["ids"]}, specs)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        load_shard(path, digest)

    report = tmp_path / "report.json"
    pending = tmp_path / "report.json.tmp"
    pending.write_text("another writer")
    write_json(report, {"sha256": digest})
    with pytest.raises(ValueError):
        write_json(report, {"error": float("nan")})
    assert json.loads(report.read_text()) == {"sha256": digest}
    assert pending.read_text() == "another writer"
    assert set(tmp_path.iterdir()) == {path, report, pending}
