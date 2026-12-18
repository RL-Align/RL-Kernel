# SPDX-License-Identifier: Apache-2.0
"""Run from repository root. Preserve separate logs and propagate failures."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--fla", action="store_true")
    parser.add_argument("--memcheck", action="store_true")
    parser.add_argument("--racecheck", action="store_true")
    parser.add_argument("--initcheck", action="store_true")
    parser.add_argument("--synccheck", action="store_true")
    parser.add_argument("--long", action="store_true", help="2048-token FP32 oracle with --chain")
    parser.add_argument("--chain", action="store_true", help="require and test #919 or #1022")
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.long and not opts.chain:
        parser.error("--long requires --chain")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise SystemExit("NVIDIA CUDA is required; no qualification was performed.")
    import triton

    target = "tests/reference/linear_attn/test_qwen4_gdn_cuda.py"
    if not Path(target).is_file():
        parser.error("run from the repository root")
    targets = [target]
    if opts.chain:
        targets.append("tests/reference/linear_attn/test_qwen4_gdn_chain.py")
        targets.append("tests/reference/linear_attn/test_qwen4_gdn_review.py")
        probe = subprocess.run(
            [sys.executable, "-c", "from rl_engine.ops.linear_attn import causal_conv1d_sequence"],
            capture_output=True,
            text=True,
        )
        if probe.returncode:
            detail = probe.stderr.strip().splitlines()
            reason = detail[-1] if detail else "provider import failed"
            parser.error(f"--chain requires causal_conv1d_sequence from #919 or #1022. {reason}")
    directory = opts.output or Path(
        "qw418-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    directory.mkdir(parents=True, exist_ok=False)
    files = [
        *targets,
        "tests/reference/linear_attn/qwen4_gdn_oracle.py",
        "scripts/validate_qwen4_gdn_backward_cuda.py",
        "scripts/benchmark_qwen4_gdn_backward.py",
        "scripts/compare_qwen4_gdn_rollout.py",
        "scripts/compare_qwen4_gdn_replay.py",
        "rl_engine/backends/shared/triton/linear_attn/qwen4_gdn_backward.py",
        "rl_engine/ops/linear_attn/qwen4_gdn_backward.py",
        "rl_engine/contracts/profiles/precision/ws1.json",
    ]
    if opts.chain:
        files.extend(
            str(path)
            for folder in (
                "rl_engine/ops/linear_attn",
                "rl_engine/backends/shared/triton/linear_attn",
            )
            for path in sorted(Path(folder).glob("*.py"))
            if str(path) not in files
        )
        if Path("provider.json").is_file():
            files.append("provider.json")
    metadata = dict(
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
    )
    for key, cmd in [
        ("driver", ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        ("head", ["git", "rev-parse", "HEAD"]),
        ("changes", ["git", "status", "--short"]),
    ]:
        try:
            metadata[key] = subprocess.check_output(
                cmd, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            metadata[key] = None
    print(directory, metadata, flush=True)
    (directory / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    tests = [sys.executable, "-m", "pytest", "-q", "-s", "-rs", *targets]
    commands = {"validation": tests}
    if opts.benchmark or opts.quick or opts.fla:
        commands["benchmark"] = [sys.executable, "-m", "scripts.benchmark_qwen4_gdn_backward"] + [
            flag for flag in ("--quick", "--fla", "--chain") if getattr(opts, flag[2:])
        ]
    if opts.long:
        commands["long"] = [*tests, "-k", "test_long_chain"]
    for tool in ("memcheck", "racecheck", "initcheck", "synccheck"):
        if not getattr(opts, tool):
            continue
        commands[tool] = [
            "compute-sanitizer",
            "--tool",
            tool,
            "--error-exitcode",
            "99",
            *tests,
            "-k",
            "test_cuda or (packed_transformations and cuda)",
        ]
    statuses = {}
    for label, cmd in commands.items():
        print("Running", label, flush=True)
        with (directory / (label + ".log")).open("w", encoding="utf8") as log:
            try:
                with subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env={**os.environ, "QW418_LONG": "1" if label == "long" else "0"},
                ) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
                    statuses[label] = proc.wait()
            except OSError as exc:
                statuses[label] = 127
                print(exc, file=log)
                print(exc, file=sys.stderr)
        (directory / "status.json").write_text(json.dumps(statuses, indent=2), encoding="utf8")
    return int(any(statuses.values()))


if __name__ == "__main__":
    raise SystemExit(main())
