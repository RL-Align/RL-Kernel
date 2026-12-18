# SPDX-License-Identifier: Apache-2.0
"""Strict Inkling 2 dense layers: fast_linear vs det-GEMM (FP32 FFMA tile) vs cuBLAS.

``fast`` is the model's path (BF16 forward and dX on ``torch._grouped_mm`` on
SM100 and on the Triton kernel on SM90; dW and FP32 outputs on the Triton
kernel); ``triton`` runs all three products on the Triton kernel, so on SM90
``fast`` and ``triton`` run the same kernels.  ``reuse_vs_triton_inkling2.py``
times ``torch._grouped_mm`` on SM90.

Every backend computes the same three products by direct calls (no autograd):
forward ``x @ w.T``, ``dX = grad @ w`` and ``dW = grad.T @ x``.
``det`` is the strict model's ``det_linear``: ``_det_gemm_fp32_kernel``
(64x64x32, inputs promoted to FP32, no TF32), as in
``rl_engine/models/inkling2/strict/ops.py``.  ``cublas`` is ``torch.mm`` on BF16;
FP32-output layers use ``out_dtype=float32`` and TorchTitan's ``HiMidLoLinear``
("hi_mid") backward.  cuBLAS is not row invariant: a speed bound only.
``*_ms`` is wall time per call (includes launch overhead); ``*_gpu_ms`` is the
same work replayed from a CUDA graph (GPU time only).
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
from rl_engine.models.inkling2 import dense_linear as dl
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


def _graph_time(fn, iters: int) -> float | None:
    """GPU time of ``fn`` replayed from a CUDA graph (no launch overhead)."""
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
    except RuntimeError:
        return None
    return _time(graph.replay, iters)


def _pieces(t: torch.Tensor, n: int) -> list[torch.Tensor]:
    out, rest = [], t
    for _ in range(n):
        piece = rest.bfloat16()
        out.append(piece)
        rest = rest - piece.float()
    return out


def bench(name, k, n, out, tokens, iters):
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
    # Direct calls, no autograd, the same three products for every backend:
    # forward x @ w.T, dX = grad @ w, dW = grad.T @ x (det_linear's backward).
    impls = {
        "fast": (
            lambda: fast_linear(x, w, out),
            lambda: dl._input_grad(grad, w, BF16),
            lambda: dl._weight_grad(grad, x, BF16),
        ),
        # the Triton kernel for every product (on SM100 fast runs BF16 fwd/dX on
        # torch._grouped_mm)
        "triton": (
            lambda: dl._triton_forward(x, w, out),
            lambda: dl._triton_input_grad(grad, w, BF16),
            lambda: dl._weight_grad(grad, x, BF16),
        ),
        "det": (
            lambda: det_gemm(x, w.t()).to(out),
            lambda: det_gemm(grad, w).to(BF16),
            lambda: det_gemm(grad.t(), x).to(BF16),
        ),
    }
    if out == F32:  # TorchTitan HiMidLoLinear default ("hi_mid", two BF16 pieces)
        impls["cublas"] = (
            lambda: torch.mm(x, w.T, out_dtype=F32),
            lambda: sum(torch.mm(p, w, out_dtype=F32) for p in _pieces(grad, 2)).to(BF16),
            lambda: sum(torch.mm(p.t(), x, out_dtype=F32) for p in _pieces(grad, 2)).to(BF16),
        )
    else:
        impls["cublas"] = (
            lambda: torch.mm(x, w.T),
            lambda: torch.mm(grad, w),
            lambda: torch.mm(grad.t(), x),
        )
    for impl, (fwd, dx, dw) in impls.items():
        slow = impl == "det" and tokens * n * k > 4e11
        n_iter = max(2, iters // 4) if slow else iters

        def fwd_bwd(fwd=fwd, dx=dx, dw=dw):
            fwd()
            dx()
            dw()

        row[f"{impl}_fwd_ms"] = _time(fwd, n_iter)
        row[f"{impl}_fwd_bwd_ms"] = _time(fwd_bwd, n_iter)
        row[f"{impl}_fwd_gpu_ms"] = _graph_time(fwd, n_iter)
        row[f"{impl}_fwd_bwd_gpu_ms"] = _graph_time(fwd_bwd, n_iter)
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
            row = bench(name, k, n, out, tokens, args.iters)
            rows.append(row)
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
