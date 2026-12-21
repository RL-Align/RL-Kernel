# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from rl_engine.runtime.plan import Implementation
from rl_engine.runtime.semantic_registry import OperatorInstanceProvenance
from rl_engine.validation.capture import (
    CAPTURE_COMPARE_SCHEMA_VERSION,
    CAPTURE_MANIFEST_SCHEMA_VERSION,
    CAPTURE_VALIDATE_SCHEMA_VERSION,
    SYNTHETIC_DISCLAIMER,
    Axis,
    CaptureManifest,
    CaptureSide,
    ModelIdentity,
    OperatorProvenance,
    ProducerIdentity,
    RouteTag,
    ShardSpec,
    StateKind,
    TensorSpec,
    TopologySpec,
    WorkloadIdentity,
    write_capture_bundle,
)

ROOT = Path(__file__).resolve().parents[3]


def _manifest(capture_id: str, side: CaptureSide, source_path: str) -> CaptureManifest:
    instance = OperatorInstanceProvenance(
        semantic_op="linear",
        backend_id="cpu",
        target="cpu",
        factory_reference="tests.capture.factory",
        concrete_implementation="tests.capture.Implementation",
        descriptor_fingerprint="d" * 64,
        implementation_fingerprint="i" * 64,
        instance_fingerprint="n" * 64,
        factory_options={"device": "cpu"},
        factory_options_fingerprint="f" * 64,
    )
    operator = OperatorProvenance(
        name="op0",
        semantic_op="linear",
        instance=instance,
        fallback=False,
        fallback_reason=None,
    )
    tensor = TensorSpec(
        name="t0",
        operator="op0",
        state_kind=StateKind.ACTIVATION,
        dtype="float32",
        shape=(2, 2),
        axis=Axis.TOKEN,
        shards=(ShardSpec(rank=0, start=0, length=2, payload_key="t0:r0"),),
        replicated=False,
        owner_rank=None,
        layer=0,
        token=None,
        expert=None,
        slot=1,
    )
    return CaptureManifest(
        schema_version=CAPTURE_MANIFEST_SCHEMA_VERSION,
        capture_id=capture_id,
        side=side,
        route_tag=RouteTag.PRODUCTION_PRODUCTION,
        model=ModelIdentity("synthetic-model", "rev-1", "float32"),
        workload=WorkloadIdentity("workload-1", ((0, 0), (0, 1))),
        producer=ProducerIdentity(source_path, Implementation.PRODUCTION),
        topology=TopologySpec(1),
        operators=(operator,),
        tensors=(tensor,),
        artifact=None,
    )


def _write_pair(
    tmp_path: Path,
    rollout_tensor: torch.Tensor,
    train_tensor: torch.Tensor,
    *,
    rollout_id: str = "rollout-cli",
    train_id: str = "train-cli",
    rollout_source: str = "/tmp/cli-rollout.py",
    train_source: str = "/tmp/cli-train.py",
) -> tuple[Path, Path]:
    rollout_dir = tmp_path / "rollout"
    train_dir = tmp_path / "train"
    write_capture_bundle(
        rollout_dir,
        _manifest(rollout_id, CaptureSide.ROLLOUT, rollout_source),
        {"t0:r0": rollout_tensor},
    )
    write_capture_bundle(
        train_dir,
        _manifest(train_id, CaptureSide.TRAIN, train_source),
        {"t0:r0": train_tensor},
    )
    return rollout_dir, train_dir


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rl_engine.validation.capture", *args],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _parse_strict_stdout(stdout: str) -> dict[str, Any]:
    assert stdout.endswith("\n")
    assert len(stdout.strip().splitlines()) == 1
    assert "NaN" not in stdout
    assert "Infinity" not in stdout
    payload = json.loads(stdout)
    assert isinstance(payload, dict)
    json.dumps(payload, allow_nan=False)
    return payload


def test_validate_cli_valid_and_invalid(tmp_path: Path) -> None:
    rollout_dir, _ = _write_pair(
        tmp_path,
        torch.ones((2, 2), dtype=torch.float32),
        torch.ones((2, 2), dtype=torch.float32),
    )
    result = _run("validate", str(rollout_dir))
    assert result.returncode == 0
    payload = _parse_strict_stdout(result.stdout)
    assert payload["schema_version"] == CAPTURE_VALIDATE_SCHEMA_VERSION
    assert payload["status"] == "valid"
    assert payload["valid"] is True
    assert payload["capture_id"] == "rollout-cli"
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()

    manifest_path = rollout_dir / "manifest.json"
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_payload["unexpected"] = True
    manifest_path.write_text(
        json.dumps(manifest_payload, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result = _run("validate", str(rollout_dir))
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "invalid"
    assert payload["valid"] is False
    assert payload["error_type"]
    assert payload["error"]
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()

    result = _run("validate", str(tmp_path / "missing"))
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "invalid"
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()


def test_compare_cli_pass_mismatch_and_output_file(tmp_path: Path) -> None:
    identical = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    pass_rollout, pass_train = _write_pair(
        tmp_path / "pass",
        identical,
        identical.clone(),
    )
    result = _run("compare", "--rollout", str(pass_rollout), "--train", str(pass_train))
    assert result.returncode == 0
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "pass"
    assert payload["passed"] is True
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert payload["route_tag"] == "production/production"
    assert payload["model"] == {
        "model_name": "synthetic-model",
        "revision": "rev-1",
        "dtype": "float32",
    }
    assert payload["workload_id"] == "workload-1"
    assert payload["rollout"]["capture_id"] == "rollout-cli"
    assert payload["train"]["capture_id"] == "train-cli"
    assert payload["tensors"] == [
        {
            "name": "t0",
            "state_kind": "activation",
            "dtype": "float32",
            "shape": [2, 2],
            "passed": True,
            "mismatch_count": 0,
        }
    ]
    assert result.stderr.strip()

    mismatch_rollout, mismatch_train = _write_pair(
        tmp_path / "mismatch",
        torch.tensor([[1.0, 2.0], [3.0, 0.0]], dtype=torch.float32),
        torch.tensor([[1.0, 2.0], [3.0, -0.0]], dtype=torch.float32),
    )
    result = _run(
        "compare",
        "--rollout",
        str(mismatch_rollout),
        "--train",
        str(mismatch_train),
    )
    assert result.returncode == 1
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "mismatch"
    assert payload["passed"] is False
    assert payload["locator"]["flat_index"] == 3
    assert payload["token_key"] == [0, 1]
    assert payload["lhs_bits"] == "0x80000000"
    assert payload["rhs_bits"] == "0x00000000"
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()

    output_path = tmp_path / "reports" / "compare.json"
    result = _run(
        "compare",
        "--rollout",
        str(mismatch_rollout),
        "--train",
        str(mismatch_train),
        "--output",
        str(output_path),
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip()
    text = output_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "NaN" not in text
    file_payload = json.loads(text)
    assert list(file_payload) == sorted(file_payload)
    assert file_payload["status"] == "mismatch"
    assert file_payload["disclaimer"] == SYNTHETIC_DISCLAIMER


def test_compare_cli_invalid_nonfinite_and_anti_copy(tmp_path: Path) -> None:
    nan_tensor = torch.tensor([[0x7FC00001, 1.0], [2.0, 3.0]], dtype=torch.int32).view(
        torch.float32
    )
    nan_rollout, nan_train = _write_pair(
        tmp_path / "nan",
        nan_tensor,
        nan_tensor.clone(),
    )
    result = _run("compare", "--rollout", str(nan_rollout), "--train", str(nan_train))
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "invalid"
    assert payload["passed"] is False
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert any("non-finite" in error for error in payload["artifact_errors"])
    assert result.stderr.strip()

    copied_rollout, copied_train = _write_pair(
        tmp_path / "copied",
        torch.ones((2, 2), dtype=torch.float32),
        torch.ones((2, 2), dtype=torch.float32),
        rollout_id="same-id",
        train_id="same-id",
        rollout_source="/tmp/same-rollout.py",
        train_source="/tmp/same-train.py",
    )
    result = _run(
        "compare",
        "--rollout",
        str(copied_rollout),
        "--train",
        str(copied_train),
    )
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "invalid"
    assert payload["anti_copy"]["ok"] is False
    assert any("identical capture_id" in error for error in payload["anti_copy"]["errors"])
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()


def test_compare_cli_argparse_and_pre_report_errors_are_strict_json(tmp_path: Path) -> None:
    valid_rollout, valid_train = _write_pair(
        tmp_path,
        torch.ones((2, 2), dtype=torch.float32),
        torch.ones((2, 2), dtype=torch.float32),
    )
    result = _run("compare", "--rollout", str(valid_rollout))
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["schema_version"] == CAPTURE_COMPARE_SCHEMA_VERSION
    assert payload["status"] == "invalid"
    assert payload["error_type"]
    assert payload["error"]
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()

    missing = tmp_path / "does-not-exist"
    result = _run(
        "compare",
        "--rollout",
        str(missing),
        "--train",
        str(valid_train),
    )
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["status"] == "invalid"
    assert "FileNotFoundError" in payload["error_type"]
    assert payload["error"]
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()

    output_path = tmp_path / "error.json"
    result = _run(
        "compare",
        "--rollout",
        str(missing),
        "--train",
        str(valid_train),
        "--output",
        str(output_path),
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.strip()
    text = output_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    payload = json.loads(text)
    assert payload["status"] == "invalid"
    assert "FileNotFoundError" in payload["error_type"]
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER


def test_validate_cli_argparse_error_uses_validate_schema_version() -> None:
    result = _run("validate")
    assert result.returncode == 2
    payload = _parse_strict_stdout(result.stdout)
    assert payload["schema_version"] == CAPTURE_VALIDATE_SCHEMA_VERSION
    assert payload["status"] == "invalid"
    assert payload["error_type"]
    assert payload["error"]
    assert payload["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert result.stderr.strip()
