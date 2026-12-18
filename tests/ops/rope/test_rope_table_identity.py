# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import hashlib
import json
import struct

import pytest
import torch

from rl_engine.ops.rope.rope_table import (
    RoPETableIdentity,
    build_shared_rope_table,
    load_shared_rope_table,
    table_identity,
)


def artifact(length=1):
    # Independent serialized fixture: position zero is exactly cos=1, sin=0.
    c = torch.ones(length, 64, dtype=torch.bfloat16)
    s = torch.zeros_like(c)
    metadata = dict(
        algorithm="f2-torch-fp32-pow-recip-mul-cos-sin-bf16-v1",
        theta=500000.0,
        dimension=128,
        position_start=0,
        length=length,
        layout="cos-then-sin/bf16-le/row-major/Px64",
    )
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    payload += struct.pack("<64H", *([0x3F80] * 64)) * length + bytes(128 * length)
    return c, s, RoPETableIdentity(length, hashlib.sha256(payload).hexdigest())


def test_load_identity_and_ownership():
    c, s, expected = artifact()
    a, b = load_shared_rope_table(c, s, expected=expected, device="cpu")
    assert table_identity(a, b) == expected
    c.zero_()
    assert torch.all(a == 1)
    assert table_identity(a, b) == expected


@pytest.mark.parametrize("bad", ["zero", "swap", "bit", "theta", "algorithm", "manifest_length"])
def test_reject_bad_artifact(bad):
    c, s, expected = artifact()
    if bad == "zero":
        c.zero_()
    elif bad == "swap":
        c, s = s, c
    elif bad == "bit":
        c.view(torch.int16)[0, 1] += 1
    elif bad == "theta":
        expected = replace(expected, theta=10000.0)
    elif bad == "algorithm":
        expected = replace(expected, algorithm="unknown")
    else:
        expected = replace(expected, length=2)
    with pytest.raises(ValueError):
        load_shared_rope_table(c, s, expected=expected, device="cpu")


def test_reject_table_beyond_context():
    table = torch.empty((131073, 64), dtype=torch.bfloat16)
    expected = RoPETableIdentity(131073, "0" * 64)
    with pytest.raises(ValueError, match="table coverage exceeds context"):
        load_shared_rope_table(table, table, expected=expected, device="cpu")


def test_reject_unregistered_mixed_and_modified_pairs():
    c, s, expected = artifact()
    with pytest.raises(ValueError, match="unverified"):
        table_identity(c, s)
    a, b = load_shared_rope_table(c, s, expected=expected, device="cpu")
    x, y = load_shared_rope_table(c, s, expected=expected, device="cpu")
    with pytest.raises(ValueError, match="unverified"):
        table_identity(a, y)
    a.add_(1)
    with pytest.raises(ValueError, match="modified"):
        table_identity(a, b)
    assert table_identity(x, y) == expected


def test_cpu_cannot_be_canonical_producer():
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        build_shared_rope_table(1, device="cpu")


def test_hip_validation_loads_pinned_tables(tmp_path, monkeypatch):
    from rl_engine.validation.operators import f2_tables

    def producer(length, *, device):
        assert device == "cuda" and torch.version.hip is None
        c, s, expected = artifact(length)
        return load_shared_rope_table(c, s, expected=expected, device="cpu")

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(f2_tables, "build_shared_rope_table", producer)
    tables = tmp_path / "payload"
    manifest = tmp_path / "trusted.json"
    manifest.write_text(json.dumps(f2_tables.export_tables(tables, [0, 1])), encoding="utf-8")
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setenv("RL_KERNEL_F2_TABLE_DIR", str(tables))
    monkeypatch.setenv("RL_KERNEL_F2_TRUSTED_MANIFEST", str(manifest))
    c, s, expected = artifact()
    assert table_identity(*f2_tables.validation_table(0, "cpu")).length == 0
    assert table_identity(*f2_tables.validation_table(1, "cpu")) == expected
    torch.save((s, c), tables / "1.pt")
    with pytest.raises(ValueError, match="content"):
        f2_tables.validation_table(1, "cpu")


@pytest.mark.parametrize("inference_source", [False, True])
def test_load_inside_inference_mode_keeps_version_tracking(inference_source):
    with torch.inference_mode(inference_source):
        c, s, expected = artifact()
    assert c.is_inference() == s.is_inference() == inference_source
    with torch.inference_mode():
        a, b = load_shared_rope_table(c, s, expected=expected, device="cpu")
        c.zero_()
        assert torch.all(a == 1)
        assert table_identity(a, b) == expected
    assert not a.is_inference() and not b.is_inference()
    b.add_(1)
    with pytest.raises(ValueError, match="modified"):
        table_identity(a, b)


def test_inference_source_still_checks_structure_and_hash():
    with torch.inference_mode():
        c, s, expected = artifact()
        with pytest.raises(ValueError, match="BF16"):
            load_shared_rope_table(c.float(), s, expected=expected, device="cpu")
        s.fill_(1)
        with pytest.raises(ValueError, match="content"):
            load_shared_rope_table(c, s, expected=expected, device="cpu")
