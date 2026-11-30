# SPDX-License-Identifier: MIT
"""CPU-only launcher topology checks; never allocate GPUs."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/operators/dsv4_4l/run_deepseek_v4_flash_rocm_n1_n5.sh"
)


def dry_run(*groups, **overrides):
    env = {
        **os.environ,
        "NNODES": "1",
        "NGPUS_PER_NODE": "8",
        "GPUS": "0 1 2 3 4 5 6 7",
        "TARGET_DATASET": "dapo",
        **overrides,
    }
    return subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *groups],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_shell_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_full_matrix():
    result = dry_run()
    assert result.returncode == 0, result.stderr
    assert "N1 1/2/1/1/1/1 2 1/1/1/1 1 2" in result.stdout
    assert "N2 1/2/1/1/1/1 2 2/1/1/1 2 2" in result.stdout
    assert "N3 1/2/1/1/1/1 2 4/1/1/1 4 4" in result.stdout
    assert "N4 1/2/1/1/1/1 2 8/1/1/1 8 8" in result.stdout
    assert "N5 1/2/4/1/1/4 8 8/1/1/1 8 8" in result.stdout
    assert "Target=dapo Updates=3 TargetBatch=8x16 Prompt=1024 Response=7168" in result.stdout
    assert "DRY_RUN" in result.stdout


def test_four_gpu_subset():
    result = dry_run("N1", "N2", "N3", GPUS="4 5 6 7")
    assert result.returncode == 0, result.stderr
    assert "N4 " not in result.stdout
    assert "N5 " not in result.stdout


@pytest.mark.parametrize("group", ["N4", "N5"])
def test_no_topology_fallback(group):
    result = dry_run(group, GPUS="0 1 2 3")
    assert result.returncode != 0
    assert f"{group} needs 8 GPUs" in result.stderr


@pytest.mark.parametrize(
    ("groups", "overrides"),
    [
        (("N1", "N1"), {}),
        (("N6",), {}),
        (("N1",), {"GPUS": "0 0"}),
        (("N1",), {"GPUS": "0 8"}),
        (("N1",), {"GPUS": "0"}),
        (("N1",), {"NNODES": "4"}),
        (("N1",), {"TARGET_DATASET": "lccsmoke"}),
    ],
)
def test_invalid_selection(groups, overrides):
    assert dry_run(*groups, **overrides).returncode != 0


def test_lcc_is_explicit():
    result = dry_run("N1", TARGET_DATASET="lcc")
    assert result.returncode == 0, result.stderr
    assert "Target=lcc" in result.stdout
