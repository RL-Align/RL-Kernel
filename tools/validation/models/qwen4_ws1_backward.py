# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reproduce the reduced QW4-31 checks and save per-tensor results."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
from pathlib import Path

import torch

from tests.validation.models.qwen4_chain_fixture import IDS, SEED, H, check, models

ROOT = Path(__file__).resolve().parents[3]


def _environment(device):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    checkout = (ROOT / ".git").exists()
    env = {
        "device": device,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "revision": git("rev-parse", "HEAD") if checkout else None,
        "dirty": bool(git("status", "--porcelain")) if checkout else None,
        "autocast": False,
        "tf32": False,
    }
    if device == "cuda":
        if torch.version.hip or not torch.cuda.is_available() or not torch.version.cuda:
            raise RuntimeError("CUDA requested but no NVIDIA CUDA device is available")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("the requested CUDA device does not support BF16")
        env["gpu"] = torch.cuda.get_device_name()
        env["capability"] = torch.cuda.get_device_capability()
        env["cudnn"] = torch.backends.cudnn.version()
        if shutil.which("nvidia-smi"):
            env["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).splitlines()[0]
        try:
            env["triton"] = importlib.metadata.version("triton")
        except importlib.metadata.PackageNotFoundError:
            env["triton"] = None
    return env


def _run(device, depth, dtype, exact, repeats, scratch_dir):
    ref, candidate = models(dtype, depth, exact)
    if exact:
        ref = candidate if scratch_dir is not None else ref.to(device)
    candidate.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    report = check(
        ref,
        candidate,
        ids=IDS.repeat(repeats),
        seed=SEED.repeat(repeats),
        exact=exact,
        scratch_dir=scratch_dir,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    return {
        "depth": depth,
        "tokens": IDS.numel() * repeats,
        "candidate": str(dtype),
        "reference": str(dtype if exact else torch.float32),
        "reference_device": device if exact else "cpu",
        "mode": "native_bits" if exact else "ws1_accuracy",
        "shared_replay_model": ref is candidate,
        "reference_gradient_bytes": sum(p.nbytes for p in ref.parameters() if p.requires_grad),
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        ),
        "passed": report.passed,
        "first_mismatch": report.first_mismatch,
        "elements": sum(math.prod(c.shape) for c in report.comparisons),
        "violations": sum(report.violations.values()),
        "details": [
            {**c.to_dict(), "violations": report.violations[c.tensor_name]}
            for c in report.comparisons
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        help="Stream reference gradients through a temporary file in this existing directory.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    fixture = {
        "seed": 923,
        "width": H,
        "token_ids": IDS.tolist(),
        "targets": IDS.roll(-1).tolist(),
        "cotangent": SEED.tolist(),
        "profile": "identity STE, frozen PLE, fixed routes, one request",
        "longer_request": "Repeat IDs and cotangent three times, then roll IDs by -1 for targets.",
    }
    payload = {
        "scope": "Reduced PyTorch fixture only. No checkpoint or production kernel qualification.",
        "requested_device": args.device,
        "gradient_storage": "temporary_file" if args.scratch_dir is not None else "memory",
        "fixture": fixture,
        "fixture_sha256": hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
        "runs": [],
        "passed": False,
    }
    cases = [(4, torch.bfloat16, exact, repeats) for repeats in (1, 3) for exact in (False, True)]
    if args.device == "cpu":
        cases += [(4, torch.float32, False, 1), (40, torch.float32, False, 1)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload["environment"] = _environment(args.device)
        for case in cases:
            result = _run(args.device, *case, args.scratch_dir)
            payload["runs"].append(result)
            print(
                result["depth"],
                result["tokens"],
                result["candidate"],
                result["mode"],
                f'{result["violations"]}/{result["elements"]} violations',
                result["first_mismatch"] or "",
                flush=True,
            )
        payload["passed"] = all(r["passed"] for r in payload["runs"])
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", "utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
