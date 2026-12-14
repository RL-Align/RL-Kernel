# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MoE expert-MLP cost per layer, forward and forward+backward: grouped vs per-expert loops.

One Qwen3-30B-A3B-shaped layer (H=2048, FFN=768, E=128, K=8): gate/up GEMM, SwiGLU, down
GEMM over expert-sorted rows, with routes drawn uniformly at random per token count.
Paths:

* ``grouped``   ``grouped_expert_linear`` (``torch._grouped_mm``, one launch per GEMM);
* ``loop_torch`` per-expert ``torch.mm`` with autograd;
* ``loop_det``  per-expert ``det_gemm`` (``_DetLinearFn``; SM90, backend from
  ``RL_KERNEL_DET_GEMM_BACKEND``).

Reports median ms for the forward and for forward+backward (gradients for the
activations and both weights), plus a bit digest of the forward output and of the
weight gradients per path.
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

Linear = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, list[int]], torch.Tensor]


def _grouped(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, counts: list[int]):
    from rl_engine.backends.cuda.moe.grouped_expert_gemm import grouped_expert_linear

    return grouped_expert_linear(x, w, offs)


def _loop(mm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> Linear:
    def run(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, counts: list[int]):
        # torch.split / unbind, not slicing / indexing: their backward concatenates or
        # stacks once instead of allocating a full-size gradient per expert.
        parts, weights = torch.split(x, counts), w.unbind(0)
        return torch.cat([mm(p, weights[e]) for e, p in enumerate(parts) if counts[e]])

    return run


def _det_mm(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from rl_engine.backends.cuda.gemm.det_gemm import _DetLinearFn

    return _DetLinearFn.apply(a.contiguous(), w)


PATHS: dict[str, Linear] = {
    "grouped": _grouped,
    "loop_torch": _loop(lambda a, w: a @ w.t()),
    "loop_det": _loop(_det_mm),
}


def _digest(t: torch.Tensor) -> str:
    v = t.detach().contiguous().view(torch.int16).cpu().long().flatten()
    return f"{int(v.sum())}:{int((v * torch.arange(v.numel())).sum())}"


def layer_step(linear: Linear, x, w13, w2, offs, counts, ffn: int, grad: torch.Tensor | None):
    gate_up = linear(x, w13, offs, counts)
    gate, up = gate_up.float().split(ffn, dim=-1)
    act = (torch.nn.functional.silu(gate) * up).bfloat16()
    out = linear(act, w2, offs, counts)
    if grad is not None:
        out.backward(grad)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", default="grouped,loop_torch")
    parser.add_argument("--tokens", default="64,1024,8192,32768")
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--ffn", type=int, default=768)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(872)
    e, h, f = args.num_experts, args.hidden, args.ffn
    w13_0 = (torch.randn(e, 2 * f, h, generator=gen) * h**-0.5).bfloat16().to(device)
    w2_0 = (torch.randn(e, h, f, generator=gen) * f**-0.5).bfloat16().to(device)
    env: dict[str, Any] = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "git_sha": os.environ.get("RLK_GIT_SHA"),
        "RL_KERNEL_DET_GEMM_BACKEND": os.environ.get("RL_KERNEL_DET_GEMM_BACKEND"),
        "shape": {"hidden": h, "ffn": f, "num_experts": e, "top_k": args.top_k},
    }
    results: dict[str, Any] = {}
    for name in args.paths.split(","):
        linear = PATHS[name]
        per_path: dict[str, Any] = {}
        try:
            for tokens in (int(v) for v in args.tokens.split(",")):
                g = torch.Generator().manual_seed(tokens)
                ids = torch.rand(tokens, e, generator=g).topk(args.top_k, dim=-1).indices
                counts_t = torch.bincount(ids.flatten(), minlength=e)
                counts = counts_t.tolist()
                rows = tokens * args.top_k
                offs = torch.cumsum(counts_t, 0, dtype=torch.int32).to(device)
                x0 = torch.randn(rows, h, generator=g).bfloat16().to(device)
                dy = torch.randn(rows, h, generator=g).bfloat16().to(device)
                cell: dict[str, Any] = {}
                for mode in ("fwd", "fwd_bwd"):
                    samples = []
                    for step in range(args.warmup + args.repeats):
                        x = x0.clone().requires_grad_(mode == "fwd_bwd")
                        w13 = w13_0.clone().requires_grad_(mode == "fwd_bwd")
                        w2 = w2_0.clone().requires_grad_(mode == "fwd_bwd")
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        with torch.set_grad_enabled(mode == "fwd_bwd"):
                            out = layer_step(
                                linear,
                                x,
                                w13,
                                w2,
                                offs,
                                counts,
                                f,
                                dy if mode == "fwd_bwd" else None,
                            )
                        torch.cuda.synchronize()
                        if step >= args.warmup:
                            samples.append((time.perf_counter() - start) * 1e3)
                    cell[f"{mode}_ms"] = statistics.median(samples)
                    if mode == "fwd":
                        cell["out_bits"] = _digest(out)
                    else:
                        cell["dw13_bits"] = _digest(w13.grad)
                        cell["dw2_bits"] = _digest(w2.grad)
                        cell["dx_bits"] = _digest(x.grad)
                per_path[str(tokens)] = cell
        except Exception as exc:  # noqa: BLE001 - recorded per path
            per_path["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        results[name] = per_path
        print(name, json.dumps(per_path))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"environment": env, "results": results}, indent=2, sort_keys=True) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
