# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Probe pinned DeepGEMM BF16 GEMMs for batch invariance at the Vidu S3 attention shapes (SM90).

Same methodology as ``probe_dsv41_deepgemm_bf16_bi.py`` (rows of the largest batch against
prefixes, single rows, windows at several offsets, run to run), extended to the Vidu
families, to the dX GEMM (``bf16_gemm_nn``, the path ``Bf16Linear.backward_dx`` takes) and to
misaligned M. cuBLAS is probed as the negative control. dW reduces over the token (batch)
dimension, so row invariance is not defined for it; it stays on ``det_gemm`` (fixed order)
and is only checked for run-to-run determinism here.

Usage (CUDA_HOME must be a CUDA 12.8+ toolkit):
    python scripts/probe_vidu_s3_deepgemm_bf16_bi.py [--output report.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

SHAPES = (  # (name, N, K)
    ("qkv", 12288, 4096),
    ("proj", 4096, 4096),
    ("qkv_tp4", 3072, 4096),
    ("proj_tp4", 4096, 1024),
)
M_MAX = 8192
M_LIST = (1, 7, 8, 25, 129, 256, 1000, 1024, 3072, 4096)
SINGLE_ROWS = (0, 1, 24, 127, 128, 129, 3071, 4095, 8191)
WINDOWS = ((0, 25), (1000, 129), (3072, 1024), (4097, 25), (8100, 92))


def _same(a, b) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _fwd_dg(dg, x, w):
    y = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device="cuda")
    if x.shape[0]:
        dg.bf16_gemm_nt(x, w, y)
    return y


def _dx_dg(dg, dy, w):
    dx = torch.empty(dy.shape[0], w.shape[1], dtype=torch.bfloat16, device="cuda")
    if dy.shape[0]:
        dg.bf16_gemm_nn(dy, w, dx)
    return dx


def _fwd_cublas(_dg, x, w):
    return torch.nn.functional.linear(x, w)


def _dx_cublas(_dg, dy, w):
    return dy @ w


def probe(fn, dg, a_k, w, seed_name):
    """``fn(dg, a[M, *], w)``; rows of the full result vs every slicing of ``a``."""
    full = fn(dg, a_k, w)
    checks = {"run_to_run": _same(fn(dg, a_k, w), full)}
    for m in M_LIST:
        checks[f"prefix_m{m}"] = _same(fn(dg, a_k[:m].contiguous(), w), full[:m])
    for r in SINGLE_ROWS:
        checks[f"row{r}_alone"] = _same(fn(dg, a_k[r : r + 1].contiguous(), w), full[r : r + 1])
    for off, m in WINDOWS:
        checks[f"window{off}_{m}"] = _same(
            fn(dg, a_k[off : off + m].contiguous(), w), full[off : off + m]
        )
    # misaligned base address (offset view that is still contiguous)
    pad = torch.cat([a_k[:1], a_k[:25]]).contiguous()
    checks["misaligned_view_m25"] = _same(fn(dg, pad[1:], w), full[:25])
    return {
        "case": seed_name,
        "passed": all(checks.values()),
        "failed": [c for c, ok in checks.items() if not ok],
        "n_checks": len(checks),
    }


DW_M = (25, 256, 1000, 1024, 3072, 8192)


def probe_dw(dg, name, n, k, m, seed, runs=6):
    """dW = dY.T @ X (``bf16_gemm_tn``) reduces over tokens: check run-to-run bit equality
    (misaligned token view included) and the error against the FP32 reference."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m + 1, k, generator=gen).to("cuda", torch.bfloat16)
    dy = torch.randn(m + 1, n, generator=gen).to("cuda", torch.bfloat16)

    def run(a, b):
        d = torch.empty(n, k, dtype=torch.bfloat16, device="cuda")
        dg.bf16_gemm_tn(a, b, d)
        return d

    outs = [run(dy[1:], x[1:]) for _ in range(runs)]
    ref = dy[1:].float().t() @ x[1:].float()
    return {
        "case": f"{name}/dw_tn/m{m}/seed{seed}",
        "runs": runs,
        "deterministic": all(_same(outs[0], o) for o in outs[1:]),
        "misaligned_equals_aligned": _same(outs[0], run(dy[1:].contiguous(), x[1:].contiguous())),
        "rel_l2_vs_fp32": float((outs[0].float() - ref).norm() / ref.norm()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import require_deepgemm

    dg, cap = require_deepgemm()
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "device": torch.cuda.get_device_name(0),
        "deep_gemm_version": cap.version,
        "pinned": cap.pinned,
        "nvcc": list(cap.nvcc_version),
        "num_sms": cap.num_sms,
        "cases": [],
        "negative_control": [],
    }
    for name, n, k in SHAPES:
        for seed in (0, 1):
            gen = torch.Generator(device="cpu").manual_seed(seed)
            w = (torch.randn(n, k, generator=gen) / k**0.5).to("cuda", torch.bfloat16)
            x = torch.randn(M_MAX, k, generator=gen).to("cuda", torch.bfloat16)
            dy = torch.randn(M_MAX, n, generator=gen).to("cuda", torch.bfloat16)
            for kind, fn, ctl, a in (
                ("fwd_nt", _fwd_dg, _fwd_cublas, x),
                ("dx_nn", _dx_dg, _dx_cublas, dy),
            ):
                r = probe(fn, dg, a, w, f"{name}/{kind}/seed{seed}")
                report["cases"].append(r)
                print(
                    f"deepgemm {r['case']:<28} {'PASS' if r['passed'] else 'FAIL ' + str(r['failed'])}"  # noqa: E501
                )
                if seed == 0:
                    c = probe(ctl, dg, a, w, f"{name}/{kind}")
                    report["negative_control"].append(c)
                    print(
                        f"cublas   {c['case']:<28} {'invariant' if c['passed'] else 'VARIES ' + str(c['failed'][:4])}"  # noqa: E501
                    )
    report["dw"] = []
    for name, n, k in SHAPES:
        for m in DW_M:
            for seed in (0, 1):
                r = probe_dw(dg, name, n, k, m, seed)
                report["dw"].append(r)
                ok_dw = r["deterministic"] and r["misaligned_equals_aligned"]
                print(
                    f"deepgemm {r['case']:<34} {'PASS' if ok_dw else 'FAIL'} rel={r['rel_l2_vs_fp32']:.2e}"  # noqa: E501
                )
    ok = all(c["passed"] for c in report["cases"]) and all(
        r["deterministic"] and r["misaligned_equals_aligned"] for r in report["dw"]
    )
    report["passed"] = ok
    print("ALL BI CHECKS PASS" if ok else "SOME BI CHECKS FAIL")
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
