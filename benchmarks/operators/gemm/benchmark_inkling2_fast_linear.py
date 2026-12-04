# SPDX-License-Identifier: Apache-2.0
"""Strict Inkling 2 dense layers: fast_linear vs det-GEMM (FP32 FFMA tile) vs cuBLAS.

``det`` is the strict model's ``det_linear``: ``_det_gemm_fp32_kernel``
(64x64x32, inputs promoted to FP32, no TF32) forward and backward, as in
``rl_engine/models/inkling2/strict/ops.py``.  ``cublas`` is ``torch.mm`` on BF16
(``out_dtype=float32`` for FP32 outputs): not row invariant, a speed bound only.
Prints one JSON line per (layer, tokens) and writes them to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import triton

from rl_engine.backends.shared.triton.gemm.det_gemm import (
    _BLOCK_K,
    _BLOCK_M,
    _BLOCK_N,
    _det_gemm_fp32_kernel,
)
from rl_engine.models.inkling2.dense_linear import fast_linear

F32, BF16 = torch.float32, torch.bfloat16
LAYERS = [
    ("wq", 2304, 3072, BF16),
    ("wk/wv", 2304, 1024, BF16),
    ("wr", 2304, 384, BF16),
    ("sink", 2304, 24, BF16),
    ("wo", 3072, 2304, BF16),
    ("ctrl_down", 4608, 64, BF16),
    ("ctrl_gain", 64, 2304, BF16),
    ("router", 2304, 128, F32),
    ("lm_head", 2304, 200058, F32),
]


def det_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=F32)
    _det_gemm_fp32_kernel[(triton.cdiv(m, _BLOCK_M), triton.cdiv(n, _BLOCK_N))](
        a, b, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=_BLOCK_M, BLOCK_N=_BLOCK_N, BLOCK_K=_BLOCK_K, PROMOTE_INPUTS=True,
    )  # fmt: skip
    return c


def _time(fn, iters: int) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def bench(name, k, n, out, tokens, iters, skip_det_bwd):
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(tokens, k, device="cuda", generator=gen) * 0.5).bfloat16()
    w = (torch.randn(n, k, device="cuda", generator=gen) / k**0.5).bfloat16()
    grad = torch.randn(tokens, n, device="cuda", generator=gen).to(out)
    row = {"layer": name, "tokens": tokens, "k": k, "n": n, "out": str(out).split(".")[-1]}
    fast = fast_linear(x, w, out)
    det = det_gemm(x, w.t()).to(out)
    row["fast_vs_det_bitwise"] = bool(torch.equal(fast, det))
    ref = x.double() @ w.double().T
    row["fast_rel_err"] = ((fast.double() - ref).norm() / ref.norm()).item()
    row["det_rel_err"] = ((det.double() - ref).norm() / ref.norm()).item()
    del ref
    row["fast_fwd_ms"] = _time(lambda: fast_linear(x, w, out), iters)
    row["det_fwd_ms"] = _time(lambda: det_gemm(x, w.t()).to(out), iters)
    if out == F32:
        row["cublas_fwd_ms"] = _time(lambda: torch.mm(x, w.T, out_dtype=F32), iters)
    else:
        row["cublas_fwd_ms"] = _time(lambda: torch.mm(x, w.T), iters)
    xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()

    def fast_fwd_bwd():
        xg.grad = wg.grad = None
        fast_linear(xg, wg, out).backward(grad)

    def det_fwd_bwd():
        det_gemm(x, w.t()).to(out)
        det_gemm(grad, w).to(BF16)  # dX, as det_linear's backward
        det_gemm(grad.t(), x).to(BF16)  # dW

    def cublas_fwd_bwd():
        xg.grad = wg.grad = None
        (torch.mm(xg, wg.T, out_dtype=F32) if out == F32 else torch.mm(xg, wg.T)).backward(grad)

    row["fast_fwd_bwd_ms"] = _time(fast_fwd_bwd, iters)
    if not skip_det_bwd:
        row["det_fwd_bwd_ms"] = _time(det_fwd_bwd, max(2, iters // 4))
    try:
        row["cublas_fwd_bwd_ms"] = _time(cublas_fwd_bwd, iters)
    except RuntimeError as exc:  # mm(out_dtype=float32) has no autograd formula
        row["cublas_fwd_bwd_ms"] = None
        row["cublas_note"] = str(exc).splitlines()[0][:80]
    row["speedup_fwd_vs_det"] = row["det_fwd_ms"] / row["fast_fwd_ms"]
    if row.get("det_fwd_bwd_ms"):
        row["speedup_fwd_bwd_vs_det"] = row["det_fwd_bwd_ms"] / row["fast_fwd_bwd_ms"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--lm-head-tokens", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", default="inkling2_fast_linear_bench.jsonl")
    args = parser.parse_args()
    rows = []
    for name, k, n, out in LAYERS:
        for tokens in [args.lm_head_tokens] if name == "lm_head" else args.tokens:
            row = bench(name, k, n, out, tokens, args.iters, skip_det_bwd=False)
            rows.append(row)
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
