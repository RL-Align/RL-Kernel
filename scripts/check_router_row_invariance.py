# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Router-logit GEMM row invariance across batch sizes (#872 task 25, D13 recheck).

The strict MoE router projection must give each token the same FP32 logits whatever the
batch around it: rollout and training batch the same tokens differently. For each router
shape ``(H, E)`` and each projection, ``probe`` rows are computed alone and as the last rows
of batches of every size in ``--batches``; the report gives, per batch size:

* ``logits``: rows whose FP32 logits differ in any bit, and the max ULP / abs difference;
* ``gates``: rows whose strict gate weights differ (``reference_route`` on each side);
* ``routes``: rows whose top-k ids differ;
* ``kernels``: the GPU kernel names the projection launched (``torch.profiler``);

plus ``cast_ok`` (the BF16 -> FP32 input cast is the same bits alone and in the batch) and the
max relative error of the probe logits against an FP64 CPU reference.

Projections:

* ``mm_lt``: ``torch.mm`` in FP32 with cuBLASLt preferred (the strict path before D13's revision);
* ``mm``: ``torch.mm`` in FP32 with the default cuBLAS backend;
* ``triton_det``: RL-Kernel's fixed-tile Triton GEMM with FP32 output (pinned 64x64x32
  blocks, one program per output tile walking K in order, no autotune, no split-K);
* ``triton_kahan``: the candidate strict router projection
  (``rl_engine.backends.cuda.moe.router_projection``): the same fixed tiling with Kahan
  compensation across the K chunks;
* ``mm_lt_chunk1024``: ``torch.mm`` with cuBLASLt, always on 1,024-row zero-padded chunks
  (``fixed_shape_cublaslt_router_logits``, the strict router since D13's revision).

``ms`` gives the median time per projection at 16 and 8,192 rows. ``digest`` hashes each
projection's probe logits; ``--compare`` reports which digests equal another run's (for
example rollout's environment against training's: a Triton kernel's bits may depend on the
Triton version).

Run under the D13 contract env (``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1``)
so ``mm_lt`` and ``mm`` are measured as the strict path would run them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

SHAPES = {
    "unit_test_64x8": (64, 8),
    "qwen3_30b_a3b_2048x128": (2048, 128),
    "qwen3_235b_4096x128": (4096, 128),
    "qwen3_next_2048x512": (2048, 512),
    "deepseek_v3_7168x256": (7168, 256),
}
BATCHES = (1, 2, 4, 8, 16, 17, 32, 64, 100, 128, 256, 512, 1000, 1016, 2048, 4096, 8192, 16384)


def _ulp(a: Any, b: Any) -> Any:
    import torch

    ia = a.contiguous().view(torch.int32).long()
    ib = b.contiguous().view(torch.int32).long()
    # map the sign-magnitude float order onto a monotone integer line
    ia = torch.where(ia < 0, -(ia & 0x7FFFFFFF), ia)
    ib = torch.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    return (ia - ib).abs()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shapes", default=",".join(SHAPES))
    parser.add_argument("--batches", default=",".join(map(str, BATCHES)))
    parser.add_argument("--probe", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--projections", default="mm_lt,mm,triton_det,triton_kahan,mm_lt_chunk1024")
    parser.add_argument("--compare", type=Path, help="another run's JSON: equal digests")
    args = parser.parse_args(argv)

    import torch

    from rl_engine.backends.cuda.moe.router_projection import (
        fixed_shape_cublaslt_router_logits,
        row_invariant_router_logits,
    )
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32
    from rl_engine.contracts.moe_hybrid import RouterSpec, reference_route

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")

    def project(name: str, x: Any, w: Any) -> Any:
        if name == "triton_det":
            return _triton_gemm_fp32(x, w.t())
        if name == "triton_kahan":
            return row_invariant_router_logits(x, w)
        if name == "mm_lt_chunk1024":
            return fixed_shape_cublaslt_router_logits(x, w, 1024)
        torch.backends.cuda.preferred_blas_library("cublaslt" if name == "mm_lt" else "cublas")
        return torch.mm(x.float(), w.float().t())

    def kernels(name: str, x: Any, w: Any) -> list[str]:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            project(name, x, w)
            torch.cuda.synchronize()
        names = sorted(
            {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
        )
        return [n for n in names if "memcpy" not in n.lower() and "memset" not in n.lower()]

    def timing(name: str, x: Any, w: Any) -> float:
        for _ in range(5):
            project(name, x, w)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(20):
            start.record()
            project(name, x, w)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return sorted(times)[len(times) // 2]

    report: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "env": {
            k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")
        },
        "probe": args.probe,
        "shapes": {},
    }
    batches = [int(b) for b in args.batches.split(",")]
    for shape_name in args.shapes.split(","):
        hidden, experts = SHAPES[shape_name]
        top_k = min(args.top_k, experts)
        spec = RouterSpec(num_experts=experts, top_k=top_k)
        gen = torch.Generator().manual_seed(hidden * 1000 + experts)
        w = (torch.randn(experts, hidden, generator=gen) * hidden**-0.5).bfloat16().to(device)
        pool = torch.randn(max(batches) + args.probe, hidden, generator=gen).bfloat16().to(device)
        probe = pool[-args.probe :].contiguous()
        exact = (probe.double().cpu() @ w.double().cpu().t()).float()
        shape_report: dict[str, Any] = {"hidden": hidden, "experts": experts, "top_k": top_k}
        for name in args.projections.split(","):
            alone = project(name, probe, w)
            torch.cuda.synchronize()
            alone_ids, alone_gates = reference_route(alone, spec)
            rel = ((alone.cpu() - exact).abs() / exact.abs().clamp_min(1e-6)).max()
            per_batch: dict[str, Any] = {}
            for batch in batches:
                rows = pool[-(batch + args.probe) :] if batch else probe
                x = rows.contiguous()
                inside = project(name, x, w)[-args.probe :]
                torch.cuda.synchronize()
                cast_ok = torch.equal(
                    x.float()[-args.probe :].view(torch.int32), probe.float().view(torch.int32)
                )
                diff_rows = (alone.view(torch.int32) != inside.view(torch.int32)).any(-1)
                ids, gates = reference_route(inside, spec)
                entry: dict[str, Any] = {
                    "m": batch + args.probe,
                    "cast_ok": bool(cast_ok),
                    "logits_rows_differ": int(diff_rows.sum()),
                    "logits_max_ulp": int(_ulp(alone, inside).max()),
                    "logits_max_abs": float((alone - inside).abs().max()),
                    "routes_rows_differ": int((ids != alone_ids).any(-1).sum()),
                    "gates_rows_differ": int(
                        (gates.view(torch.int32) != alone_gates.view(torch.int32)).any(-1).sum()
                    ),
                }
                if batch in (0, 1, 16, 1000, 4096):
                    entry["kernels"] = kernels(name, x, w)
                per_batch[str(batch)] = entry
            exact_err = (alone.cpu().double() - exact.double()).pow(2).mean().sqrt()
            shape_report[name] = {
                "digest": hashlib.sha256(
                    alone.cpu().view(torch.int32).numpy().tobytes()
                ).hexdigest()[:16],
                "alone_kernels": kernels(name, probe, w),
                "rms_rel_err_vs_fp64": float(exact_err / exact.double().pow(2).mean().sqrt()),
                "ms": {
                    "16": timing(name, pool[:16].contiguous(), w),
                    "8192": timing(name, pool[:8192].contiguous(), w),
                },
                "max_rel_err_vs_fp64": float(rel),
                "batches_with_logit_diffs": [
                    b for b, e in per_batch.items() if e["logits_rows_differ"]
                ],
                "row_invariant": all(not e["logits_rows_differ"] for e in per_batch.values()),
                "per_batch": per_batch,
            }
        report["shapes"][shape_name] = shape_report
    report["summary"] = {
        shape: {p: v[p]["row_invariant"] for p in args.projections.split(",")}
        for shape, v in report["shapes"].items()
    }
    try:
        import triton

        report["triton"] = triton.__version__
    except ImportError:
        report["triton"] = None
    if args.compare is not None:
        other = json.loads(args.compare.read_text())
        report["compare"] = {
            "other_torch": other.get("torch"),
            "other_triton": other.get("triton"),
            "equal_digests": {
                shape: {
                    p: v[p]["digest"] == other["shapes"].get(shape, {}).get(p, {}).get("digest")
                    for p in args.projections.split(",")
                }
                for shape, v in report["shapes"].items()
            },
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"summary": report["summary"], "compare": report.get("compare")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
