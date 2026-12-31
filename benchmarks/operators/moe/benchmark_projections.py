# SPDX-License-Identifier: Apache-2.0
"""Run from the checkout with python -m benchmarks.operators.moe.benchmark_projections."""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.validation.operators import accelerator
from rl_engine.validation.reports.moe import PROJECTIONS, assemble_report, load_config, run_metadata

MODULE = "benchmarks.operators.moe.benchmark_projections"


def _cpu_name():
    # platform.processor() often returns only "aarch64" on an Ascend host.
    if sys.platform == "linux":
        try:
            info = subprocess.check_output(
                ["lscpu"], env={**os.environ, "LC_ALL": "C"}, text=True, timeout=5
            )
            for line in info.splitlines():
                if line.startswith("Model name:"):
                    return line.partition(":")[2].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def _backend(device_type, rank, row):
    if device_type == "cpu":
        row.update(chip=_cpu_name(), backend="torch.nn.functional.linear")
        return torch.device("cpu"), torch.nn.functional.linear

    device = accelerator.resolve_device(f"npu:{rank}", profile="ascend_bf16")
    if rank >= torch.npu.device_count():
        raise RuntimeError(f"no visible NPU for rank {rank}")
    accelerator.set_device(device)
    row.update(
        chip=accelerator.device_name(device),
        torch_npu=accelerator.runtime_version("npu"),
        cann_version=getattr(torch.version, "cann", None),
        cann_home=os.getenv("ASCEND_HOME_PATH"),
        arch=accelerator.arch_key(device),
    )
    from rl_engine import _C_npu
    from rl_engine.backends.ascend.gemm.det_gemm import (
        ASCEND_DET_GEMM_BF16_BACKEND_ID,
        DetGemmAscendOp,
    )

    op = DetGemmAscendOp()
    row.update(
        backend=ASCEND_DET_GEMM_BF16_BACKEND_ID,
        extension_sha256=hashlib.sha256(Path(_C_npu.__file__).read_bytes()).hexdigest(),
    )
    return device, op.linear


def _measure(linear, x, weight, config):
    def sync():
        if x.device.type == "npu":
            torch.npu.synchronize(x.device)

    for _ in range(config["warmup"]):
        linear(x, weight)
    sync()
    start = perf_counter()
    for _ in range(config["iterations"]):
        linear(x, weight)
    sync()
    return 1000 * (perf_counter() - start) / config["iterations"]


def run_rank(rank, device_type, config):
    row = {"rank": rank, "cases": [], "device": f"npu:{rank}" if device_type == "npu" else "cpu"}
    try:
        device, linear = _backend(device_type, rank, row)
        contract = load_contract()
        tol = resolve_tolerance(
            contract, judgment="forward_accuracy", op_class="reduction", dtype=torch.bfloat16
        )
        row["tolerance"] = {"contract": contract["version"], "atol": tol.atol, "rtol": tol.rtol}
        rng = torch.Generator().manual_seed(config["seed"])

        def sample(*shape):
            return torch.randint(-1, 2, shape, generator=rng).bfloat16() / 8

        for name, (width, out) in PROJECTIONS.items():
            weight = sample(out, width)
            w = weight.to(device)
            for tokens in config["tokens"]:
                case = {"operator": name, "tokens": tokens}
                row["cases"].append(case)
                inputs = sample(tokens, width)
                gold = inputs.double() @ weight.double().T
                x = inputs.to(device)
                outputs = []
                for _ in range(2):
                    y = linear(x, w)
                    if y.device != device or y.shape != gold.shape or y.dtype != torch.bfloat16:
                        raise RuntimeError(f"unexpected output {y.device} {y.shape} {y.dtype}")
                    outputs.append(y.cpu().contiguous().clone())
                first, replay = outputs
                case["output_sha256"] = hashlib.sha256(first.view(torch.uint8).numpy()).hexdigest()
                accurate = torch.isclose(first.double(), gold, atol=tol.atol, rtol=tol.rtol)
                case["accuracy_mismatches"] = int((~accurate).sum())
                case["bit_mismatches"] = int(
                    (first.view(torch.int16) != replay.view(torch.int16)).sum()
                )
                if not case["accuracy_mismatches"] and not case["bit_mismatches"]:
                    case["mean_ms"] = _measure(linear, x, w, config)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_workers(device, ranks, config):
    if ranks == 1:
        return [run_rank(0, device, config)]
    results = []
    with ProcessPoolExecutor(
        max_workers=ranks, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [pool.submit(run_rank, rank, device, config) for rank in range(ranks)]
        for rank, job in enumerate(jobs):
            try:
                results.append(job.result())
            except Exception as exc:
                results.append({"rank": rank, "error": f"{type(exc).__name__}: {exc}"})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmarks/qwen3_moe.json"))
    parser.add_argument("--device", choices=["cpu", "npu"], required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.ranks < 1:
        parser.error("--ranks must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("launch once with --ranks instead of torchrun")
    config = load_config(args.config)
    metadata = run_metadata(config, args.device, args.ranks, ["python", "-m", MODULE, *argv])
    try:
        results = run_workers(args.device, args.ranks, config)
    except Exception as exc:
        results = []
        metadata["launcher_error"] = f"{type(exc).__name__}: {exc}"
    report = assemble_report(metadata, results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output, "PASS" if report["passed"] else "FAIL", *report["errors"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
