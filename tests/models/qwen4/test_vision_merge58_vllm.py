# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-58 vs vLLM merger: identical pre-merger features (TP=1 and TP=2)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.vision_merger import Qwen4VisionPatchMerger
from rl_engine.models.qwen4.vision_weights import load_qwen4_vision_merger
from rl_engine.reference.vision.qwen3_vllm_merger import (
    VLLM_MERGER_CLASS,
    VLLM_MERGER_PINNED_SHA,
    Qwen3VllmVisionPatchMergerTP1,
)

UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()
_LIVE_CHECK = Path(__file__).resolve().parent / "_live_vllm_merger_check.py"
_LIVE_TP2_CHECK = Path(__file__).resolve().parent / "_live_vllm_merger_tp2_check.py"

# Prefer an explicit override, then common local installs on this machine.
_VLLM_PYTHON_CANDIDATES = (
    os.environ.get("RL_KERNEL_VLLM_PYTHON"),
    "/mnt/2/44/dxsam/envs/vllm/bin/python",
    "/mnt/2/hc/envs/vllm/bin/python",
    sys.executable,
)


def _resolve_vllm_python() -> str | None:
    """Return a Python that can ``import vllm`` (+ torch), else None."""
    for candidate in _VLLM_PYTHON_CANDIDATES:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_file():
            continue
        probe = subprocess.run(
            [
                str(path),
                "-c",
                "import vllm, torch; print(vllm.__version__)",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env={
                **os.environ,
                # Let the child locate CUDA 13 runtime shipped next to torch.
                "LD_LIBRARY_PATH": _augment_ld_library_path(str(path)),
            },
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return str(path)
    return None


def _augment_ld_library_path(python_bin: str) -> str:
    """Prepend ``site-packages/nvidia/cu13/lib`` when present for that interpreter."""
    probe = subprocess.run(
        [
            python_bin,
            "-c",
            "import torch, pathlib; "
            "p=pathlib.Path(torch.__file__).resolve().parent.parent/"
            "'nvidia'/'cu13'/'lib'; "
            "print(p if p.is_dir() else '')",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    extra = probe.stdout.strip() if probe.returncode == 0 else ""
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    return f"{extra}{os.pathsep}{cur}" if extra else cur


def test_vllm_merger_pin_and_tp1_contract_documented() -> None:
    assert VLLM_MERGER_PINNED_SHA
    assert VLLM_MERGER_CLASS == "Qwen3_VisionPatchMerger"


def test_identical_features_match_vllm_tp1_reference() -> None:
    """Claim gate: same ViT features → merger output matches vLLM TP=1 math."""
    torch.manual_seed(7)
    ours = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch").eval()
    vllm_ref = Qwen3VllmVisionPatchMergerTP1().eval()
    # Shared dense weights (Column/RowParallel @ TP=1 ≡ nn.Linear).
    vllm_ref.load_state_dict(
        {
            "norm.weight": ours.norm.weight.detach().clone(),
            "norm.bias": ours.norm.bias.detach().clone(),
            "linear_fc1.weight": ours.linear_fc1.weight.detach().clone(),
            "linear_fc1.bias": ours.linear_fc1.bias.detach().clone(),
            "linear_fc2.weight": ours.linear_fc2.weight.detach().clone(),
            "linear_fc2.bias": ours.linear_fc2.bias.detach().clone(),
        },
        strict=True,
    )
    x = torch.randn(16, 1152, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(ours(x), vllm_ref(x))


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_identical_features_real_weights_match_vllm_tp1_reference() -> None:
    ours = load_qwen4_vision_merger(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32, linear_backend="pytorch")
    vllm_ref = Qwen3VllmVisionPatchMergerTP1().eval()
    vllm_ref.load_state_dict(
        {
            "norm.weight": ours.norm.weight.detach().clone(),
            "norm.bias": ours.norm.bias.detach().clone(),
            "linear_fc1.weight": ours.linear_fc1.weight.detach().clone(),
            "linear_fc1.bias": ours.linear_fc1.bias.detach().clone(),
            "linear_fc2.weight": ours.linear_fc2.weight.detach().clone(),
            "linear_fc2.bias": ours.linear_fc2.bias.detach().clone(),
        },
        strict=True,
    )
    x = torch.randn(64, 1152, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(ours(x), vllm_ref(x))


def test_live_vllm_merger_tp1_identical_features_bitwise() -> None:
    """Live ``Qwen3_VisionPatchMerger`` @ TP=1 vs production (subprocess).

    Base conda often lacks a working ``import vllm`` (wrong env / missing
    libcudart). This gate discovers a vLLM interpreter via
    ``RL_KERNEL_VLLM_PYTHON`` or known local paths and runs the live check
    there. Same-pixel full-tower parity remains RoPE-blocked (QW4-57/59).
    """
    vpy = _resolve_vllm_python()
    if vpy is None:
        pytest.skip(
            "no usable vLLM Python found; set RL_KERNEL_VLLM_PYTHON to "
            "an interpreter that can `import vllm, torch` "
            "(tried RL_KERNEL_VLLM_PYTHON, /mnt/2/44/dxsam/envs/vllm, "
            "/mnt/2/hc/envs/vllm, sys.executable)"
        )
    assert _LIVE_CHECK.is_file(), _LIVE_CHECK
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": _augment_ld_library_path(vpy),
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
    }
    proc = subprocess.run(
        [vpy, str(_LIVE_CHECK)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"live vLLM merger check failed (python={vpy}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    assert "PASS" in proc.stdout


def test_live_vllm_merger_tp2_identical_features_allclose() -> None:
    """Live ``Qwen3_VisionPatchMerger`` @ TP=2 via ``torch.distributed.run``.

    Single-GPU hosts use gloo TP collectives (NCCL cannot share one GPU across
    two ranks). Float32 Column/RowParallel reductions are checked with
    ``allclose``, not bitwise equality to the dense reference.
    """
    vpy = _resolve_vllm_python()
    if vpy is None:
        pytest.skip(
            "no usable vLLM Python found; set RL_KERNEL_VLLM_PYTHON to "
            "an interpreter that can `import vllm, torch`"
        )
    assert _LIVE_TP2_CHECK.is_file(), _LIVE_TP2_CHECK
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": _augment_ld_library_path(vpy),
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        "GLOO_SOCKET_IFNAME": os.environ.get("GLOO_SOCKET_IFNAME", "lo"),
        "VLLM_LOGGING_LEVEL": os.environ.get("VLLM_LOGGING_LEVEL", "ERROR"),
    }
    # Empty CVD hides all devices; drop it so CUDA compute stays available.
    if env.get("CUDA_VISIBLE_DEVICES", None) == "":
        del env["CUDA_VISIBLE_DEVICES"]
    master_port = os.environ.get("RL_KERNEL_VLLM_TP2_MASTER_PORT", "29740")
    proc = subprocess.run(
        [
            vpy,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc_per_node=2",
            "--node_rank=0",
            "--master_addr=127.0.0.1",
            f"--master_port={master_port}",
            str(_LIVE_TP2_CHECK),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"live vLLM merger TP=2 check failed (python={vpy}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    assert "PASS" in proc.stdout
