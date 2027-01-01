# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native-bit checks for compact QW4-03 exports."""

import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from rl_engine.validation.models.qwen4_saved_backward import (
    DecisionMismatch,
    DigestReport,
    SavedBackward,
    _digest,
    _verify,
)
from tools.validation.models import qwen4_compare_backward as cli


def test_digest_logical_order_and_signed_zero():
    x = torch.tensor([[1, 2], [0, 3]], dtype=torch.bfloat16).T
    record = dict(
        shape=[2, 2],
        dtype="torch.bfloat16",
        sha256=sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest(),
    )
    _verify("edge", x, record)
    x[0, 1] = -0.0
    with pytest.raises(ValueError, match="digest differs"):
        _verify("edge", x, record)
    with pytest.raises(ValueError, match="shape or dtype"):
        _digest("edge", x.float(), record)
    x[0, 1] = torch.inf
    with pytest.raises(ValueError, match="non-finite"):
        _digest("edge", x, record)


def test_digest_failure_without_forward_error():
    report = DigestReport((), {}, gradient_count=2, mismatched_gradients=("edge",))
    assert not report.passed and report.first_mismatch == "edge"


def _layers():
    return [
        dict(
            layer_id=3,
            kv=dict(
                requested_backend="qw4_21_cuda",
                actual_backend="qw4_21_cuda",
                fallback_state=False,
                block_size=16,
                scale_hash="test",
                ste="identity",
                scale_dtype="e4m3fn",
                quant_scale_rounding_id="test",
            ),
        )
    ]


def test_verify_every_qsa_dispatch():
    layers = _layers()
    assert cli._verified_backend(layers, 4, "test") == "qw4_21_cuda"
    with pytest.raises(ValueError, match="incomplete"):
        cli._verified_backend(layers, 40, "test")
    with pytest.raises(ValueError, match="inconsistent"):
        cli._verified_backend(layers, 4, "different")
    layers[0]["kv"]["actual_backend"] = "standalone_pytorch"
    with pytest.raises(ValueError, match="inconsistent"):
        cli._verified_backend(layers, 4, "test")


def test_missing_loader_has_staging_instructions(monkeypatch):
    monkeypatch.setitem(sys.modules, "rl_engine.validation.models.qwen4_reference_golden", None)
    with pytest.raises(RuntimeError, match="Stage QW4-03.*qwen4-ws1-backward.md"):
        cli.preflight(None, 4, "test")


def test_preflight_error_persisted_once(tmp_path):
    args = SimpleNamespace(
        output=tmp_path / "result.json", depth=4, weight_hash="test", reference=tmp_path
    )
    with pytest.raises((RuntimeError, FileNotFoundError)):
        cli._write_run(args)
    saved = json.loads(args.output.read_text())
    assert saved["stage"] == "preflight" and not saved["passed"] and saved["error"]["message"]
    with pytest.raises(FileExistsError):
        cli._write_run(args)


@pytest.mark.parametrize("case", ["routes", "gradient"])
def test_failed_pass_keeps_previous_result(monkeypatch, tmp_path, case):
    args = SimpleNamespace(
        output=tmp_path / "result.json",
        depth=4,
        weight_hash="test",
        reference=tmp_path,
        full_gradients=False,
    )
    candidate = SimpleNamespace()
    calls = 0

    def compare(model, root, **kwargs):
        nonlocal calls
        assert kwargs["manifest_sha256"] == "pinned"
        calls += 1
        model.provenance = _layers()
        if calls == 1:
            return DigestReport((), {}, gradient_count=1)
        # Exercise the same comparison code as the streaming sink without CUDA.
        ref = SavedBackward.__new__(SavedBackward)
        ref.details = {}
        ref.decisions = {"layers.2.routes": torch.tensor([[1, 2], [3, 4]])}
        if case == "routes":
            ref.compare("layers.2.routes", torch.tensor([[1, 2], [4, 3]]))
        name = "layers.1.ple"
        value = torch.ones(2, dtype=torch.bfloat16)
        record = dict(shape=[2], dtype=str(value.dtype))
        record["sha256"] = _digest(name, value, record)
        value.view(torch.uint8)[0] ^= 1
        ref.gradients = {name: record}
        ref.digests_only = True
        ref.failed_digests = set()
        ref.compare(name, value)
        return DigestReport(
            (), {}, gradient_count=1, mismatched_gradients=tuple(ref.failed_digests)
        )

    def live(args, metadata):
        metadata.update(stage="compare", configured_profile={"quant_scale_rounding_id": "test"})
        cli._compare_passes(args, candidate, metadata)

    monkeypatch.setattr(cli, "preflight", lambda *a: {"reference_manifest_sha256": "pinned"})
    monkeypatch.setattr(cli, "_live", live)
    monkeypatch.setattr(cli, "check_saved_backward", compare)
    with pytest.raises(DecisionMismatch if case == "routes" else SystemExit):
        cli._write_run(args)
    saved = json.loads(args.output.read_text())
    first, second = saved["runs"]
    assert not saved["passed"] and first["passed"] and not second["passed"]
    assert second["pass_number"] == 2 and first["layers"] == second["layers"] == _layers()
    failure = second["failure"]
    if case == "routes":
        assert failure["tensor"] == "layers.2.routes" and failure["layer_id"] == 2
        assert failure["index"] == [1, 0] and (failure["expected"], failure["actual"]) == (3, 4)
    else:
        assert failure == dict(kind="gradient_digest", tensor="layers.1.ple", layer_id=1)


def test_manifest_replaced_after_preflight(tmp_path):
    (tmp_path / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest changed since preflight"):
        SavedBackward(
            tmp_path, depth=4, weight_hash="test", manifest_sha256=sha256(b"old").hexdigest()
        )
