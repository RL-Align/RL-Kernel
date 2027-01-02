# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Trajectory ledger: first-drift locator and noise ledger (RFC #1015 item 14 evidence)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.models.vidu_s3_trajectory import (
    EntryKey,
    Ledger,
    first_drift,
    gate_report,
    tensor_digest,
)


def _fill(ledger: Ledger, tweak: bool = False) -> None:
    for chunk in range(2):
        for step in range(3):
            t = torch.full((4, 3), float(chunk * 10 + step), dtype=torch.bfloat16)
            if tweak and (chunk, step) == (1, 1):
                t[0, 0] += 1
            ledger.record(t, chunk=chunk, step=step, layer=0, stream="video", name="velocity")
        ledger.record_noise(torch.full((2,), float(chunk)), chunk=chunk)


def test_equal_ledgers_pass():
    a, b = Ledger("stream"), Ledger("replay")
    _fill(a)
    _fill(b)
    r = gate_report(a, b)
    assert r["pass"] and r["first_drift"] is None and r["compared_entries"] == 6


def test_first_drift_is_located_with_magnitude():
    a, b = Ledger("stream", keep=True), Ledger("replay", keep=True)
    _fill(a)
    _fill(b, tweak=True)
    r = gate_report(a, b)
    assert not r["pass"]
    assert (r["first_drift"]["chunk"], r["first_drift"]["step"]) == (1, 1)
    assert r["first_drift"]["max_abs_diff"] == 1.0


def test_subset_keys_and_missing_entries():
    a, b = Ledger("stream"), Ledger("replay")
    _fill(a)
    _fill(b)
    keys = [EntryKey(1, s, 0, "video", "velocity") for s in range(3)]
    assert gate_report(a, b, keys=keys)["pass"]
    r = gate_report(a, b, keys=[EntryKey(5, 0, 0, "video", "velocity")])
    assert r["first_drift"]["reason"].startswith("missing")


def test_noise_drift_detected():
    a, b = Ledger("stream"), Ledger("replay")
    _fill(a)
    _fill(b)
    b.noise.pop()
    assert gate_report(a, b)["noise_drift"]["reason"] == "2 vs 1 draws"


def test_noise_layout_is_part_of_the_contract():
    x = torch.arange(6.0)
    a, b, c = Ledger("stream"), Ledger("replay"), Ledger("replay")
    a.record_noise(x.view(2, 3), chunk=0)
    b.record_noise(x.view(3, 2), chunk=0)
    c.record_noise(x.view(2, 3).view(torch.int32), chunk=0)
    for other in (b, c):
        r = gate_report(a, other)
        assert not r["pass"] and "layout" in r["noise_drift"]["reason"]


def test_empty_comparison_is_refused():
    with pytest.raises(ValueError, match="nothing to compare"):
        gate_report(Ledger("stream"), Ledger("replay"))
    a, b = Ledger("stream"), Ledger("replay")
    _fill(a)
    _fill(b)
    with pytest.raises(ValueError, match="nothing to compare"):
        gate_report(a, b, keys=[])


def test_noise_only_ledgers_are_a_valid_gate():
    a, b = Ledger("stream"), Ledger("replay")
    for ledger in (a, b):
        ledger.record_noise(torch.ones(2), chunk=0)
    r = gate_report(a, b)
    assert r["pass"] and r["compared_entries"] == 0 and r["noise_draws"] == 1


def test_digest_is_dtype_exact():
    x = torch.tensor([1.0, 2.0])
    assert tensor_digest(x) != tensor_digest(x.to(torch.bfloat16))
    assert tensor_digest(x) == tensor_digest(x.clone())


def test_an_entry_only_the_candidate_has_is_a_drift():
    a, b = Ledger("stream"), Ledger("replay")
    _fill(a)
    _fill(b)
    b.record(torch.ones(2), chunk=2, name="extra")
    r = gate_report(a, b)
    assert not r["pass"]
    assert (r["first_drift"]["chunk"], r["first_drift"]["reason"]) == (2, "missing in reference")
    assert gate_report(a, b, keys=[e.key for e in a.entries])["pass"]


def test_digest_covers_the_bytes_of_any_dtype():
    import hashlib

    raw = torch.arange(1, 9, dtype=torch.uint8)
    want = hashlib.sha256(bytes(range(1, 9))).hexdigest()
    for dtype in (torch.bfloat16, torch.float32, torch.int8, torch.float8_e4m3fn):
        assert tensor_digest(raw.view(dtype)) == want
    assert tensor_digest(torch.zeros(3, 0)) == hashlib.sha256(b"").hexdigest()
    assert tensor_digest(torch.tensor(1.5)) == tensor_digest(torch.tensor([1.5]))


def test_digest_of_a_strided_slice_equals_its_copy():
    table = torch.arange(12.0).view(3, 4)
    for part in (table[:1, 1], table[1:2, 2:3], table[:, 1], table[:, ::2], table.t()):
        assert tensor_digest(part) == tensor_digest(
            part.clone(memory_format=torch.contiguous_format)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ledgers_of_two_devices_compare():
    a, b = Ledger("cpu", keep=True), Ledger("cuda", keep=True)
    x = torch.ones(4)
    a.record(x, chunk=0, name="v")
    b.record(x.cuda() + 0.5, chunk=0, name="v")
    assert b.tensor(b.entries[0].key).device.type == "cpu"
    assert first_drift(a, b).max_abs_diff == 0.5
