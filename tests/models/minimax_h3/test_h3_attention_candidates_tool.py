"""h3_attention_candidates.py (CPU, ``measure`` stubbed): the #553 baseline is compared with every
candidate whatever the order given, and a deterministic-algorithms candidate runs its whole
measurement (forward and backward) with the setting on, restored afterwards."""

import json
import sys

import torch

from tools.validation.models import h3_attention_candidates as ac


def test_the_baseline_runs_first_and_detalg_holds_over_the_measurement(monkeypatch, tmp_path):
    seen = []

    def measure(name, fn, *args):
        seen.append((name, torch.are_deterministic_algorithms_enabled()))
        out = torch.zeros(1) if name == "h3_full_553" else torch.ones(1)
        return {"candidate": name, "ok": True}, [out]

    monkeypatch.setattr(ac, "measure", measure)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "stub")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    # main() switches TF32 off; restored after the test by hand: torch 2.14's cuBLASModule keeps
    # the flag behind __getattr__, so monkeypatch's undo would delete it and stop there
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    order = "sdpa_flash_detalg,sdpa_flash,h3_full_553"
    monkeypatch.setattr(
        sys, "argv", ["h3_attention_candidates", "--candidates", order, "--out", str(tmp_path)]
    )

    before = torch.are_deterministic_algorithms_enabled()
    try:
        ac.main()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32

    assert seen == [("h3_full_553", before), ("sdpa_flash_detalg", True), ("sdpa_flash", before)]
    assert torch.are_deterministic_algorithms_enabled() == before
    report = json.loads((tmp_path / "report.json").read_text())
    assert [c["candidate"] for c in report["candidates"]] == [
        "h3_full_553",
        "sdpa_flash_detalg",
        "sdpa_flash",
    ]
    assert [c["bitwise_vs_553"] for c in report["candidates"]] == [True, False, False]
