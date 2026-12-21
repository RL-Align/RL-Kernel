"""h3_attention_candidates.py (CPU, ``measure`` stubbed): the #553 baseline is compared with every
candidate whatever the order given, and a deterministic-algorithms candidate runs its whole
measurement (forward and backward) with the setting on, restored afterwards."""

import json
import sys

import pytest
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


def test_the_h3_flash_head_count_is_restored_after_its_measurement(monkeypatch, tmp_path):
    """``_h3_flash`` relaxes ``h3_flash.HEADS`` for its runs; ``main`` puts it back, also when the
    measurement fails."""

    h3_flash = pytest.importorskip("rl_engine.backends.shared.triton.attention.h3_flash")
    before, seen = h3_flash.HEADS, []

    def measure(name, fn, *args):
        monkeypatch.setattr(h3_flash, "H3FlashAttentionOp", lambda: lambda q, k, v: q)
        fn(*[torch.zeros(1, 2, 7, ac.D)] * 3)
        seen.append(h3_flash.HEADS)
        raise RuntimeError("the measurement fails")

    monkeypatch.setattr(ac, "measure", measure)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "stub")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    monkeypatch.setattr(
        sys,
        "argv",
        ["h3_attention_candidates", "--candidates", "h3_flash_576", "--out", str(tmp_path)],
    )
    try:
        ac.main()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    assert seen == [7] and h3_flash.HEADS == before == 56


def test_the_fp64_reference_per_head_equals_all_heads_at_once():
    """The FP64 reference runs one head at a time; the result is the all-heads computation's."""

    g = torch.Generator().manual_seed(0)
    q, k, v, go = (torch.randn(1, 33, 3, ac.D, generator=g).to(torch.bfloat16) for _ in range(4))
    got = ac._fp64(q, k, v, go)
    qd, kd, vd = (x.double().requires_grad_(True) for x in (q, k, v))
    p = (torch.einsum("bshd,bthd->bhst", qd, kd) * ac.SCALE).softmax(-1)
    out = torch.einsum("bhst,bthd->bshd", p, vd)
    out.backward(go.double())
    for a, b in zip(got, (out, qd.grad, kd.grad, vd.grad), strict=True):
        assert a.dtype == torch.float64 and a.shape == b.shape
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
