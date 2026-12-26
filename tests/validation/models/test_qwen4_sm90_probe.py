# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise the standalone CLI without any CUDA calls or hardware skips."""

import json
import logging
import sys

import pytest
import torch

from tools.validation.models import qwen4_sm90_probe as probe


def test_default_runs_cpu_oracle_and_storage_probe(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected GPU probe"))
    path = tmp_path / "cpu.json"
    assert probe.main(["--output", str(path)]) == 0
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["mode"] == "cpu" and report["status"] == "completed"
    assert report["comparison_only"] and not report["release_gate"]
    assert "gpu" not in report and "provider" not in report
    assert report["cases"]["exact"]["status"] == "exact_match"
    wide = report["cases"]["qwen4_width"]
    assert (wide["rows"], wide["hidden"], wide["ffn"]) == (8, 2048, 512)
    assert wide["weight_storage"]["output_elements"] == 16384
    assert len(wide["reference_sha256"]) == 64
    assert set(wide["input_sha256"]) == {"x", "gate_up", "down"}


def test_output_error_fails_before_printing_success(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(probe, "_run", lambda report: None)
    assert probe.main(["--output", str(tmp_path / "missing" / "probe.json")]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "failed" and "probe.json" in report["error"]


@pytest.mark.parametrize("invalid", [float("nan"), object()], ids=["nan", "nonserializable"])
def test_invalid_result_emits_valid_failure_json(monkeypatch, tmp_path, capsys, invalid):
    monkeypatch.setattr(probe, "_run", lambda report: report.update(provider=invalid))
    path = tmp_path / "probe.json"
    assert probe.main(["--output", str(path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["error"]
    assert report["comparison_only"] and not report["release_gate"]
    assert "provider" not in report


def test_in_process_probe_isolates_stdout_and_restores_threads(monkeypatch, capsys):
    logger = logging.getLogger("RL-Kernel")
    handler = logging.StreamHandler(sys.stdout)
    monkeypatch.setattr(logger, "handlers", [handler])

    def run(report):
        logger.warning("provider diagnostic")
        report["threads"] = torch.get_num_threads()
        raise RuntimeError("probe failed")

    monkeypatch.setattr(probe, "_run", run)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        assert probe.main([]) == 1
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(threads)
    assert handler.stream is sys.stdout
    outputs = capsys.readouterr()
    report = json.loads(outputs.out)
    assert report["threads"] == 1 and report["status"] == "failed"
    assert "provider diagnostic" in outputs.err


@pytest.fixture
def fake_host(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test device")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))


@pytest.mark.parametrize("mode", ["host", "sm90"])
def test_missing_cuda_is_an_error(mode, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert probe.main(["--mode", mode]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "failed" and "CUDA" in report["error"]
    assert "cases" not in report


def test_wrong_gpu_stops_before_kernel(fake_host, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    assert probe.main(["--mode", "sm90"]) != 0
    assert "SM90" in json.loads(capsys.readouterr().out)["error"]


def test_host_check_does_not_require_built_extension(fake_host, monkeypatch, capsys):
    monkeypatch.setattr(probe, "_provider_info", lambda: pytest.fail("unexpected kernel"))
    monkeypatch.setattr(probe.shutil, "which", lambda name: None)
    assert probe.main(["--mode", "host"]) != 0
    assert "nvcc" in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setattr(probe.shutil, "which", lambda name: "/bin/nvcc" if name == "nvcc" else None)
    assert probe.main(["--mode", "host"]) == 0
    assert "cases" not in json.loads(capsys.readouterr().out)


def test_unbuilt_extension_is_an_error(fake_host, monkeypatch, capsys):
    def missing():
        raise NotImplementedError("missing compiled provider")

    monkeypatch.setattr(probe, "_provider_info", missing)
    assert probe.main(["--mode", "sm90"]) != 0
    assert "missing compiled provider" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("fail_exact", [True, False])
def test_only_exact_fixture_requires_identical_words(fake_host, monkeypatch, capsys, fail_exact):
    monkeypatch.setattr(probe, "_provider_info", lambda: {})
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 2048)

    def compare(x, gate_up, down):
        return {"changed_bf16_words": int(fail_exact or x.shape[1] == 2048)}

    monkeypatch.setattr(probe, "compare_sm90_expert", compare)
    assert probe.main(["--mode", "sm90"]) == int(fail_exact)
    report = json.loads(capsys.readouterr().out)
    if fail_exact:
        assert report["cases"]["exact"]["status"] == "mismatch"
        assert "qwen4_width" not in report["cases"]
    else:
        assert report["cases"]["qwen4_width"]["status"] == "diagnostic"
        assert report["peak_torch_allocated_bytes"] == 1024
        assert report["peak_torch_reserved_bytes"] == 2048
