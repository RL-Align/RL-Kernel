# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Record reproducible QW4-19 cache tests; GPU mode fails on absent CUDA or skips.

Run from a checkout with PyTorch and pytest installed. No checkpoint or vLLM
installation is needed for these adapter tests. This does not qualify strict
GDN arithmetic, scheduler integration, or full-model serving.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS = [
    "tests/integrations/engines/test_gdn_cache_adapter.py",
    "tests/integrations/engines/test_gdn_cache_session.py",
    "tests/reference/linear_attn/test_gdn_cache_boundary.py",
    "tests/reference/linear_attn/test_gdn_state_lifecycle.py",
    "tests/reference/linear_attn/test_gdn_sequence.py",
]


def capture(command):
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument(
        "--cpu-only", action="store_true", help="local checks, not GPU qualification"
    )
    parser.add_argument(
        "--memcheck", action="store_true", help="require compute-sanitizer memcheck"
    )
    args = parser.parse_args()
    if args.cpu_only and args.memcheck:
        parser.error("memcheck requires GPU mode")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "hip_runtime": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "mode": "cpu-only" if args.cpu_only else "gpu",
        "git_head": capture(["git", "rev-parse", "HEAD"]),
        "git_status": capture(["git", "status", "--porcelain"]),
        "nvidia_smi": capture(["nvidia-smi"]),
        "installed_packages": capture([sys.executable, "-m", "pip", "freeze"]),
    }
    if torch.cuda.is_available():
        environment["devices"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "capability": torch.cuda.get_device_capability(i),
            }
            for i in range(torch.cuda.device_count())
        ]
    # HEAD alone cannot identify uncommitted/untracked implementation files.
    paths = list(ROOT.joinpath("rl_engine").rglob("*.py"))
    paths += [ROOT / test for test in TESTS] + [
        Path(__file__).resolve(),
        ROOT / "tests/conftest.py",
        ROOT / "scripts/benchmark_qw4_19_cache.py",
        ROOT / "pyproject.toml",
    ]
    environment["source_sha256"] = {
        str(path.relative_to(ROOT))
        .replace("\\", "/"): hashlib.sha256(path.read_bytes())
        .hexdigest()
        for path in sorted(set(paths))
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    if not args.cpu_only and (not torch.cuda.is_available() or torch.version.hip is not None):
        print("BLOCKED: NVIDIA CUDA is required; environment recorded, no GPU pass claimed.")
        return 2
    command = [
        sys.executable,
        "-m",
        "pytest",
        *TESTS,
        "-q",
        "-rs",
        f"--junitxml={output / 'tests.xml'}",
    ]
    if args.memcheck:
        sanitizer = shutil.which("compute-sanitizer")
        if sanitizer is None:
            print("BLOCKED: compute-sanitizer not found.")
            return 2
        command = [sanitizer, "--tool", "memcheck", "--error-exitcode", "99", *command]
    (output / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    with (output / "tests.log").open("w", encoding="utf-8") as log:
        env = os.environ.copy()
        if args.cpu_only:
            env["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    print((output / "tests.log").read_text(encoding="utf-8"))
    report = output / "tests.xml"
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    if report.exists():
        for suite in ET.parse(report).getroot().iter("testsuite"):
            for key in counts:
                counts[key] += int(suite.get(key, 0))
    passed = (
        result.returncode == 0
        and counts["tests"] > 0
        and counts["failures"] == counts["errors"] == 0
        and (args.cpu_only or counts["skipped"] == 0)
    )
    summary = {
        "scope": "eager cache copies and host lifecycle only",
        "mode": environment["mode"],
        "passed": passed,
        "counts": counts,
        "process_returncode": result.returncode,
        "memcheck_requested": args.memcheck,
        "full_qw4_19_acceptance": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
