# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Per-call cost of small expert GEMMs: host (launch) time vs GPU time, by path.

Times a loop of ``--calls`` GEMMs per shape, the pattern of a per-expert MoE loop, and
reports per call:

* ``wall_us``: wall time of the whole loop (synchronized at the end) / calls;
* ``host_us``: time for the Python loop to return, before synchronizing / calls (the
  launch cost the CPU pays);
* ``gpu_us``: CUDA-event time of the loop / calls (when the GPU is the bottleneck, this
  approaches ``wall_us``);
* ``kernels``: CUDA kernel names launched by one call (from ``torch.profiler``);
* ``bits``: a digest of the output; operands depend only on the shape, so digests of
  different paths compare.

Ops (``--op``), for a linear layer with weight ``W`` [N, K] and ``rows`` tokens:
``fwd`` ``X @ W.T``, ``dgrad`` ``dY @ W`` (input gradient), ``wgrad`` ``dY.T @ X`` (weight
gradient). Every path computes the same ``mat1 @ mat2``.

Paths: ``mm`` (``torch.mm`` with the process's current BLAS preference), ``mm_lt`` (the same
after ``preferred_blas_library("cublaslt")``), ``lt_cached``
(``_C.det_gemm_cublaslt_cached_mm`` under the cuBLASLt preference: the same cuBLASLt call
with its algorithm cached per problem), ``det`` (the strict ``det_gemm`` entry point for the
op: ``det_gemm_linear``, ``det_gemm_linear_input_gradient`` or
``det_gemm_linear_weight_gradient``; SM90 only) and ``det_cached`` (``det`` with
``RL_KERNEL_DET_GEMM_LT_CACHE=1``). ``det`` paths configure cuBLASLt for the rest of the
process, so list them last.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Gemm = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


OPS = ("fwd", "dgrad", "wgrad")
DET_PATHS = ("det", "det_cached")


def _det_entry(op: str) -> Gemm:
    from rl_engine.backends.cuda.gemm import det_gemm

    if op == "fwd":  # mat1 = X, mat2 = W.T
        return lambda m1, m2: det_gemm.det_gemm_linear(m1, m2.t())
    if op == "dgrad":  # mat1 = dY, mat2 = W
        return det_gemm.det_gemm_linear_input_gradient
    # wgrad: mat1 = dY.T, mat2 = X; det_gemm_linear_weight_gradient(a, grad_output)
    return lambda m1, m2: det_gemm.det_gemm_linear_weight_gradient(m2, m1.t())


def _paths(names: list[str], op: str) -> dict[str, Gemm]:
    paths: dict[str, Gemm] = {}
    for name in names:
        if name in ("mm", "mm_lt"):
            paths[name] = torch.mm
        elif name == "lt_cached":
            from rl_engine.backends.extension import _C

            if _C is None or not hasattr(_C, "det_gemm_cublaslt_cached_mm"):
                raise RuntimeError("extension built without det_gemm_cublaslt_cached_mm")
            paths[name] = lambda m1, m2: _C.det_gemm_cublaslt_cached_mm(m1, m2, None)
        elif name in DET_PATHS:
            paths[name] = _det_entry(op)
        else:
            raise ValueError(name)
    return paths


def _kernels(fn: Gemm, a: torch.Tensor, w: torch.Tensor) -> list[str]:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(a, w)
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"})


def measure(fn: Gemm, a: torch.Tensor, w: torch.Tensor, calls: int, repeats: int) -> dict:
    for _ in range(3):
        fn(a, w)
    torch.cuda.synchronize()
    walls, hosts, gpus = [], [], []
    for _ in range(repeats):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_ev.record()
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(a, w)
        t1 = time.perf_counter()
        end_ev.record()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        walls.append((t2 - t0) / calls * 1e6)
        hosts.append((t1 - t0) / calls * 1e6)
        gpus.append(start_ev.elapsed_time(end_ev) / calls * 1e3)
    return {
        "wall_us": statistics.median(walls),
        "host_us": statistics.median(hosts),
        "gpu_us": statistics.median(gpus),
    }


def operands(op: str, rows: int, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mat1, mat2)`` for one op; they depend only on (op, shape), not on the path."""

    gen = torch.Generator().manual_seed(rows * 1_000_003 + n * 1_009 + k + OPS.index(op))
    w = torch.randn(n, k, generator=gen).bfloat16().cuda()
    x = torch.randn(rows, k, generator=gen).bfloat16().cuda()
    dy = torch.randn(rows, n, generator=gen).bfloat16().cuda()
    if op == "fwd":
        return x, w.t()
    if op == "dgrad":
        return dy, w
    return dy.t(), x


def bits_digest(fn: Gemm, a: torch.Tensor, w: torch.Tensor) -> str:
    out = fn(a, w).contiguous().view(torch.int16).cpu().long()
    weighted = int((out * torch.arange(out.numel()).view_as(out)).sum())
    return f"{int(out.sum())}:{weighted}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--op", choices=OPS, default="fwd")
    parser.add_argument("--paths", default="mm,mm_lt,lt_cached,det")
    parser.add_argument("--rows", default="1,4,32,256,2048")
    parser.add_argument(
        "--shapes", default="1536x2048,2048x768", help="N x K per GEMM (Qwen3-30B-A3B experts)"
    )
    parser.add_argument("--calls", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    env: dict[str, Any] = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "git_sha": os.environ.get("RLK_GIT_SHA"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "CUBLASLT_WORKSPACE_SIZE": os.environ.get("CUBLASLT_WORKSPACE_SIZE"),
        "RL_KERNEL_DET_GEMM_BACKEND": os.environ.get("RL_KERNEL_DET_GEMM_BACKEND"),
        "op": args.op,
    }
    results: dict[str, Any] = {}
    try:
        paths = _paths(args.paths.split(","), args.op)
    except RuntimeError as exc:
        print(f"path setup failed: {exc}")
        return 2
    cache_env = os.environ.get("RL_KERNEL_DET_GEMM_LT_CACHE")
    for name, fn in paths.items():
        if name in ("mm_lt", "lt_cached"):
            torch.backends.cuda.preferred_blas_library("cublaslt")
        if name in DET_PATHS:
            os.environ["RL_KERNEL_DET_GEMM_LT_CACHE"] = "1" if name == "det_cached" else "0"
        env[f"blas_{name}"] = str(torch.backends.cuda.preferred_blas_library())
        per_path: dict[str, Any] = {}
        try:
            for shape in args.shapes.split(","):
                n, k = (int(v) for v in shape.split("x"))
                for rows in (int(v) for v in args.rows.split(",")):
                    # Same operands for every path, so bit digests compare across paths.
                    a, w = operands(args.op, rows, n, k)
                    cell = measure(fn, a, w, args.calls, args.repeats)
                    cell["kernels"] = _kernels(fn, a, w)
                    cell["bits"] = bits_digest(fn, a, w)
                    per_path[f"{rows}x{n}x{k}"] = cell
        except Exception as exc:  # noqa: BLE001 - recorded per path
            per_path["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        results[name] = per_path
        if name in ("mm_lt", "lt_cached"):
            torch.backends.cuda.preferred_blas_library("default")
    if cache_env is None:
        os.environ.pop("RL_KERNEL_DET_GEMM_LT_CACHE", None)
    else:
        os.environ["RL_KERNEL_DET_GEMM_LT_CACHE"] = cache_env
    payload = {"environment": env, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    for name, per_path in results.items():
        for key, cell in per_path.items():
            if isinstance(cell, dict):
                print(
                    f"{name:10s} {key:16s} wall {cell['wall_us']:8.1f} host {cell['host_us']:8.1f} "
                    f"gpu {cell['gpu_us']:8.1f} us  {cell['bits']}  "
                    f"{','.join(cell['kernels'])[:90]}"
                )
            else:
                print(f"{name:10s} {key}: {cell}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
