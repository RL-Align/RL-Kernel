# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "ci/scripts/run_gpu_ci.sh"
A100_PCIE = "NVIDIA A100 80GB PCIe"
A100_SXM = "NVIDIA A100-SXM4-80GB"


def run_gpu_ci(tmp_path, **env):
    runpodctl = tmp_path / "runpodctl"
    runpodctl.write_text(
        r"""#!/usr/bin/env bash
set -u
if [[ "$1" == "config" ]]; then
  [[ "$2" == "--apiKey" && "$3" == "test-runpod-key" ]] || exit 1
  touch runpod-configured
  exit 0
fi
if [[ "$1 $2" == "pod create" ]]; then
  [[ -f runpod-configured ]] || exit 1
  shift 2
  while (( $# )); do
    case "$1" in
      --gpu-id) gpu_id=$2 ;;
      --gpu-count) gpu_count=$2 ;;
    esac
    shift 2
  done
  printf '%s x %s\n' "$gpu_count" "$gpu_id" >> pod-creates
  if [[ "$gpu_id" == "${AVAILABLE_GPU:-}" ]]; then
    echo '{"id":"testpod123"}'
    exit 0
  fi
  echo 'Error: There are no longer any instances available with the requested specifications.' >&2
  exit 1
fi
if [[ "$1 $2" == "pod get" ]]; then
  echo '{"ip":"192.0.2.1","port":2222}'
  exit 0
fi
[[ "$1 $2" == "pod remove" ]]
"""
    )
    runpodctl.chmod(0o755)
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "${!#}" > remote-command\n')
    ssh.chmod(0o755)

    result = subprocess.run(
        ["bash", SCRIPT],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "RUNPOD_API_KEY": "test-runpod-key",
            "GPU_ID": A100_PCIE,
            "TARGET_SM": "8.0",
            **env,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=5,
    )
    return result, (tmp_path / "pod-creates").read_text().splitlines()


def test_target_sm_without_fallback_stops_after_primary(tmp_path):
    result, creates = run_gpu_ci(tmp_path)

    assert creates == ["2 x NVIDIA A100 80GB PCIe"], result.stdout
    assert result.returncode == 1, result.stdout
    assert "TARGET_SM=8.0" in result.stdout
    assert "no same-SM fallback configured" in result.stdout
    assert "Please try CI again later." in result.stdout


def test_target_sm_uses_configured_fallback_at_tp1(tmp_path):
    result, creates = run_gpu_ci(tmp_path, FALLBACK_GPU_ID=A100_SXM, AVAILABLE_GPU=A100_SXM)

    assert creates == ["2 x NVIDIA A100 80GB PCIe", "1 x NVIDIA A100-SXM4-80GB"], result.stdout
    assert result.returncode == 0, result.stdout
    assert "Distributed Execution Mode: TP=1" in result.stdout
    assert "torch.distributed.run" not in (tmp_path / "remote-command").read_text()


def test_target_sm_with_exhausted_fallback_stops_after_two_attempts(tmp_path):
    result, creates = run_gpu_ci(tmp_path, FALLBACK_GPU_ID=A100_SXM)

    assert creates == ["2 x NVIDIA A100 80GB PCIe", "1 x NVIDIA A100-SXM4-80GB"], result.stdout
    assert result.returncode == 1, result.stdout
    assert "TARGET_SM=8.0" in result.stdout, result.stdout
    assert "Please try CI again later." in result.stdout


def test_untargeted_run_keeps_default_fallback(tmp_path):
    result, creates = run_gpu_ci(tmp_path, TARGET_SM="", AVAILABLE_GPU="NVIDIA A40")

    assert creates == ["2 x NVIDIA A100 80GB PCIe", "1 x NVIDIA A40"], result.stdout
    assert result.returncode == 0, result.stdout


def test_primary_success_keeps_tp2_and_skips_fallback(tmp_path):
    result, creates = run_gpu_ci(tmp_path, FALLBACK_GPU_ID=A100_SXM, AVAILABLE_GPU=A100_PCIE)

    assert creates == ["2 x NVIDIA A100 80GB PCIe"], result.stdout
    assert result.returncode == 0, result.stdout
    assert "torch.distributed.run --nproc_per_node=2" in (tmp_path / "remote-command").read_text()


def test_workflow_passes_same_sm_fallbacks_to_runpod_script():
    path = ROOT / ".github/workflows/gpu-ci.yml"
    # GitHub Actions uses "on" as a key. BaseLoader keeps it and the SM values as strings.
    job = yaml.load(path.read_text(), Loader=yaml.BaseLoader)["jobs"]["gpu-tests"]
    rows = job["strategy"]["matrix"]["include"]
    expected = {"8.6": "NVIDIA A40", "9.0": "NVIDIA H100 PCIe"}
    assert {row["target_sm"] for row in rows} == expected.keys()
    for row in rows:
        assert row.get("fallback_gpu_id") == expected[row["target_sm"]], row

    (step,) = (step for step in job["steps"] if step.get("run") == "bash ci/scripts/run_gpu_ci.sh")
    assert step["env"]["TARGET_SM"] == "${{ matrix.target_sm }}"
    assert step["env"]["FALLBACK_GPU_ID"] == "${{ matrix.fallback_gpu_id }}"
