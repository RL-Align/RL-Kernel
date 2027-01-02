# SPDX-License-Identifier: Apache-2.0
"""Reproduce RFC 923 QW4-08 on one Hopper. Each backend starts before importing torch."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
BACKENDS = ("sm90", "cublaslt_nosplitk")


def _git(*args):
    """Source identity is optional for exported source trees."""
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_info(kernel_base=None):
    revision = _git("rev-parse", "--verify", "HEAD")
    changes = _git(
        "status", "--porcelain", "--", "csrc", "benchmarks", "rl_engine", "build_tools", "setup.py"
    )
    return {
        "schema_version": 2,
        "source_revision": revision,
        "source_dirty": None if changes is None else bool(changes),
        # An installed extension may predate the current checkout.
        "kernel_base": kernel_base,
    }


def _device_info():
    """Read all GPU-specific fields from the same logical device as the workload."""
    import torch

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "device": props.name,
        "compute_capability": [props.major, props.minor],
        "num_sms": props.multi_processor_count,
    }


def worker(backend):
    import torch

    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend_id
    from rl_engine.backends.extension import _C
    from rl_engine.models.qwen4.reuse_qualification import (
        COVERAGE,
        FAMILIES,
        PROJECTION_MAP,
        local_smoke,
        qualify,
    )

    if det_gemm_backend_id() != f"rlkernel.det_gemm.{backend}.v1":
        raise RuntimeError(f"Requested {backend}, got {det_gemm_backend_id()}")
    cases = []
    for family in FAMILIES if backend == "sm90" else ("gemm",):
        cases.extend(qualify(family))
    return {
        **_device_info(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "extension_sha256": hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest(),
        "coverage": COVERAGE,
        "projection_map": [
            {
                "component": row["component"],
                "entry_point": row["entry_point"],
                "logical_shape": list(row["logical_shape"]),
                "fused_shapes": [list(s) for s in row["fused_shapes"]],
                "qualified_in": row["qualified_in"],
            }
            for row in PROJECTION_MAP
        ],
        "local_smoke": local_smoke() if backend == "sm90" else {},
        "cases": cases,
    }


def report():
    with tempfile.TemporaryDirectory(prefix="qw4-08-") as staging:
        runs = []
        environments = {}
        for backend in BACKENDS:
            env = os.environ.copy()
            env["RL_KERNEL_DET_GEMM_BACKEND"] = backend
            env.pop("CUBLAS_WORKSPACE_CONFIG", None)
            env.pop("CUBLASLT_WORKSPACE_SIZE", None)
            if backend == "cublaslt_nosplitk":
                env.update(CUBLAS_WORKSPACE_CONFIG=":16:8", CUBLASLT_WORKSPACE_SIZE="1")
            environments[backend] = {
                key: env.get(key)
                for key in (
                    "RL_KERNEL_DET_GEMM_BACKEND",
                    "CUBLAS_WORKSPACE_CONFIG",
                    "CUBLASLT_WORKSPACE_SIZE",
                )
            }
            output = Path(staging) / f"{backend}.json"
            subprocess.run(
                [sys.executable, __file__, "--worker", backend, "--out", str(output)],
                env=env,
                check=True,
            )
            runs.append(json.loads(output.read_text()))
    result, lt = runs
    common = (
        "device",
        "compute_capability",
        "num_sms",
        "driver",
        "extension_sha256",
        "torch",
        "cuda",
    )
    if any(lt[key] != result[key] for key in common):
        raise RuntimeError("GEMM workers used different devices, extensions or runtimes")

    # The LT backend configures process-global PyTorch BLAS preferences. Use the
    # matching native measurement from the unmodified BLAS process for both ratios.
    def key(case):
        shape = case["shape"]
        return shape["M"], shape["N"], shape["K"], case["direction"]

    native = {
        key(c): (c["latency"]["native_ms"], c["peak_extra_bytes"]["native"])
        for c in result["cases"]
        if c["reported_backend_id"] == "rlkernel.det_gemm.sm90.v1"
    }
    for case in lt["cases"]:
        timing = case["latency"]
        timing["native_ms"], case["peak_extra_bytes"]["native"] = native[key(case)]
        timing["ratio"] = timing["strict_ms"] / timing["native_ms"]
    from rl_engine.models.qwen4.reuse_qualification import evaluate_release_gate

    result["gemm_native_reference"] = (
        "PyTorch mm/linear, default BLAS in sm90 child, matched M/N/K and direction"
    )
    result["backend_environments"] = environments
    result["cases"].extend(lt["cases"])
    result["status_counts"] = dict(Counter(c["status"] for c in result["cases"]))
    result["release_gate"] = evaluate_release_gate(result["cases"])
    print("Qualification verdicts", json.dumps(result["status_counts"]))
    print(
        "Release gate",
        json.dumps(
            {
                k: result["release_gate"][k]
                for k in (
                    "collection_complete",
                    "all_entries_releasable",
                    "missing_binding_blocks_release",
                    "missing_binding_entries",
                    "pending_semantics_entries",
                    "releasable_entry_count",
                    "blocked_entry_count",
                )
            }
        ),
    )
    print("family          cases  median strict/native (executable cases)")
    for family in dict.fromkeys(c["family"] for c in result["cases"]):
        cases = [c for c in result["cases"] if c["family"] == family]
        ratios = [c["latency"]["ratio"] for c in cases if c["latency"]]
        print(f"{family:16} {len(cases):4}  {statistics.median(ratios):8.2f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--kernel-base", help="Known extension source commit, if recorded at build time"
    )
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.kernel_base is not None and (
        len(args.kernel_base) != 40 or any(c not in "0123456789abcdef" for c in args.kernel_base)
    ):
        parser.error("--kernel-base requires a full lowercase Git commit SHA")
    if args.worker:
        data = worker(args.worker)
    else:
        source = _source_info(args.kernel_base)
        data = report()
        if _source_info(args.kernel_base) != source:
            raise RuntimeError("The source checkout changed during measurement")
        data.update(source)
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    if args.out.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    if not args.worker and not data["release_gate"]["collection_complete"]:
        print(
            "Qualification collection incomplete:",
            json.dumps(
                {
                    k: data["release_gate"][k]
                    for k in (
                        "missing_case_count",
                        "duplicate_case_count",
                        "unexpected_case_count",
                        "invalid_case_count",
                    )
                }
            ),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
