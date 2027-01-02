# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Measure MoE router latency and extra allocated memory on a real CUDA GPU.

Compare the plain PyTorch router (``torch.softmax`` + ``torch.topk`` + renormalize)
with ``MoERouterCudaOp.route`` for forward, backward and combined calls. Forward also
times the bare kernel, without the input checks ``route`` runs. --dry-run only lists
workloads; it needs no GPU and never emits fabricated measurements.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.profiler import PerformanceProfiler  # noqa: E402
from benchmarks.operators.rope.benchmark_qwen3_6_partial_rope import (  # noqa: E402
    MODES,
    _measure_interleaved,
    _measure_peak_memory,
    _positive_int,
    _revision,
)
from rl_engine.contracts.numerical import load_contract, resolve_tolerance  # noqa: E402
from rl_engine.reference.moe.router import NativeMoERouterOp  # noqa: E402

# The reference runs one token at a time on the CPU, so check only the first tokens.
REFERENCE_TOKENS = 256


def build_arg_parser() -> argparse.ArgumentParser:
    """Expose workload sizes and repetitions; no device work happens while parsing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=_positive_int, default=[1, 256, 8192, 65536])
    parser.add_argument("--num-experts", type=_positive_int, default=256)
    parser.add_argument("--top-k", type=_positive_int, default=8)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=_positive_int, default=30)
    parser.add_argument("--repeat", type=_positive_int, default=100)
    parser.add_argument("--seed", type=int, default=642)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmarks/moe-router"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def plain_route(logits, top_k):
    """Plain PyTorch router: no tie rule, no fixed summation order, no input checks."""
    weights, expert_ids = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    return expert_ids, weights / weights.sum(dim=-1, keepdim=True)


def _make_workload(route, logits, top_k, grad_weights, mode):
    """Return one call; input creation and backward graph setup are untimed."""
    if mode == "forward":

        @torch.no_grad()
        def forward():
            route(logits, top_k)

        return forward
    leaf = logits.detach().requires_grad_(True)
    if mode == "backward":
        _, weights = route(leaf, top_k)

        def backward():
            torch.autograd.grad(weights, leaf, grad_weights, retain_graph=True)

        return backward
    if mode == "forward_backward":

        def forward_backward():
            _, weights = route(leaf, top_k)
            torch.autograd.grad(weights, leaf, grad_weights)

        return forward_backward
    raise ValueError(f"unknown mode: {mode}")


def _run(route, logits, top_k, grad_weights):
    leaf = logits.detach().requires_grad_(True)
    expert_ids, weights = route(leaf, top_k)
    (grad_logits,) = torch.autograd.grad(weights, leaf, grad_weights)
    return expert_ids, weights.detach(), grad_logits


def _check_accuracy(route, logits, top_k, grad_weights):
    """Gate on the reference: same expert IDs and slots, weights and gradient in tolerance."""
    actual = [value[:REFERENCE_TOKENS].cpu() for value in _run(route, logits, top_k, grad_weights)]
    gold = _run(
        _slots(NativeMoERouterOp()),
        logits[:REFERENCE_TOKENS].cpu(),
        top_k,
        grad_weights[:REFERENCE_TOKENS].cpu(),
    )
    if not torch.equal(actual[0], gold[0]):
        raise AssertionError("expert IDs or slots differ from the reference")
    errors = {"checked_tokens": actual[0].shape[0]}
    for label, value, expected, judgment in (
        ("weights", actual[1], gold[1], "forward_accuracy"),
        ("gradient", actual[2], gold[2], "gradient_accuracy"),
    ):
        tolerance = resolve_tolerance(
            load_contract(), judgment=judgment, op_class="reduction", dtype=torch.float32
        )
        torch.testing.assert_close(value, expected, atol=tolerance.atol, rtol=tolerance.rtol)
        errors[label] = {
            "max_abs_error": (value - expected).abs().max().item(),
            "atol": tolerance.atol,
            "rtol": tolerance.rtol,
        }
    return errors


def _slots(op):
    """Adapt ``route`` to the ``(expert_ids, weights)`` pair every provider returns."""

    def route(logits, top_k):
        result = op.route(logits, top_k)
        return result.expert_ids, result.weights

    return route


def run_benchmark(args):
    """Run the accuracy gate before timing; reject CPU rather than timing the reference."""
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("requires a real CUDA GPU; use --dry-run to inspect workloads")
    from rl_engine.backends.cuda.moe.router import MoERouterCudaOp
    from rl_engine.backends.extension import _C

    with torch.cuda.device(device):
        profiler = PerformanceProfiler(device=device, warmup=args.warmup, repeat=args.repeat)
        report = {
            "environment": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "gpu": torch.cuda.get_device_name(device),
                "runtime": torch.version.cuda,
                "torch": torch.__version__,
                "python": platform.python_version(),
                "git_commit": _revision(),
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "warmup": args.warmup,
                "repeat": args.repeat,
                "seed": args.seed,
                "inputs": "random normal FP32 logits and weight gradients",
                "timer": "interleaved CUDA events, median and sample SD; eager, no torch.compile",
                "memory": "extra peak allocated MiB; excludes inputs and the prebuilt graph",
            },
            "results": [],
        }
        route = _slots(MoERouterCudaOp())
        for tokens in args.tokens:
            generator = torch.Generator(device=device).manual_seed(args.seed)
            logits = torch.randn(tokens, args.num_experts, generator=generator, device=device)
            grad_weights = torch.randn(tokens, args.top_k, generator=generator, device=device)
            accuracy = _check_accuracy(route, logits, args.top_k, grad_weights)
            for mode in args.modes:
                providers = {"pytorch": plain_route, "cuda": route}
                if mode == "forward":
                    providers["cuda_kernel_only"] = _C.moe_router_forward
                workload = (logits, args.top_k, grad_weights, mode)
                functions = {name: _make_workload(fn, *workload) for name, fn in providers.items()}
                measurements = _measure_interleaved(profiler, functions)
                del functions
                gc.collect()  # Release the timing graphs before the separate memory probes.
                for name, measurement in measurements.items():
                    fn = _make_workload(providers[name], *workload)
                    measurement["peak_extra_mib"] = _measure_peak_memory(profiler, fn)
                    del fn
                    row = {"provider": name, "tokens": tokens, "mode": mode, **measurement}
                    if name == "cuda":
                        row["accuracy"] = accuracy
                    report["results"].append(row)
                    print(json.dumps(row), flush=True)
    return report


def _markdown(report):
    """Render absolute times and allocations; raw JSON retains each sample."""
    env = report["environment"]
    lines = [
        "# MoE router benchmark",
        "",
        f"{env['gpu']}; PyTorch {env['torch']}; CUDA {env['runtime']}; commit {env['git_commit']}.",
        f"{env['num_experts']} experts, top {env['top_k']}; {env['inputs']}.",
        f"Timer: {env['timer']}. Warmup {env['warmup']}; repeat {env['repeat']}.",
        "",
        "| Tokens | Mode | Provider | Median us | Std us | Extra MiB |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        std = "n/a" if r["std_us"] is None else f"{r['std_us']:.1f}"
        lines.append(
            f"| {r['tokens']} | {r['mode']} | {r['provider']} | "
            f"{r['median_us']:.1f} | {std} | {r['peak_extra_mib']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    """List the workloads or write measured JSON/Markdown under the requested directory."""
    args = build_arg_parser().parse_args()
    if args.dry_run:
        plan = {
            "shapes": [[tokens, args.num_experts] for tokens in args.tokens],
            "top_k": args.top_k,
            "modes": args.modes,
            "providers": ["pytorch", "cuda", "cuda_kernel_only (forward)"],
            "measured": False,
        }
        print(json.dumps(plan, indent=2))
        return
    report = run_benchmark(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "report.md").write_text(_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
