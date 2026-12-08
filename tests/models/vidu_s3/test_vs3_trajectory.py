# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Trajectory ledger: first-drift locator and noise ledger (RFC #1015 item 14 evidence)."""

from __future__ import annotations

import torch

from rl_engine.validation.models.vidu_s3_trajectory import (
    EntryKey,
    Ledger,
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


def test_digest_is_dtype_exact():
    x = torch.tensor([1.0, 2.0])
    assert tensor_digest(x) != tensor_digest(x.to(torch.bfloat16))
    assert tensor_digest(x) == tensor_digest(x.clone())
