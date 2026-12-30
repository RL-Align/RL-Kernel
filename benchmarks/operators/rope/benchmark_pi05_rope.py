# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark pi0.5 RoPE (RFC #1538 row 10) on CUDA.

Measures the optimized fused Triton path against RLinf's eager PyTorch
``_apply_rope_eager`` reference on the actual pi0.5 Q/K shapes
(prefix T=968, head_dim=256, Q heads=8, KV heads=1, theta=10000).
Every case passes bytewise forward checks against eager RLinf and a bytewise
single-rounding FP32 input-gradient check before timing.

Usage:
    python benchmarks/operators/rope/benchmark_pi05_rope.py
    python benchmarks/operators/rope/benchmark_pi05_rope.py --batch 2 --heads 8 --iters 100
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp  # noqa: E402

DEFAULT_BATCH = (1, 2)
DEFAULT_HEADS = (8, 1)
DEFAULT_SEQ = 968
DEFAULT_HEAD_DIM = 256
DEFAULT_THETA = 10_000.0
DEFAULT_WARMUP = 20
DEFAULT_ITERS = 100
DEFAULT_ROUNDS = 3


def positive_int(value: str) -> int:
    """Reject empty or negative benchmark dimensions and measurement counts."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv=None):
    """Parse benchmark shapes and timing controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=positive_int, default=list(DEFAULT_BATCH))
    parser.add_argument("--heads", nargs="+", type=positive_int, default=list(DEFAULT_HEADS))
    parser.add_argument("--seq", type=positive_int, default=DEFAULT_SEQ)
    parser.add_argument("--head-dim", type=positive_int, default=DEFAULT_HEAD_DIM)
    parser.add_argument("--theta", type=float, default=DEFAULT_THETA)
    parser.add_argument("--warmup", type=positive_int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=positive_int, default=DEFAULT_ITERS)
    parser.add_argument("--rounds", type=positive_int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=1538)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for field in ("batch", "heads"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f"--{field} must not contain duplicates")
    if args.theta <= 0:
        parser.error("--theta must be positive")
    return args


def case_plan(args) -> dict:
    """Describe benchmark cases without touching CUDA."""
    cases = [
        {
            "batch": batch,
            "seq": args.seq,
            "heads": heads,
            "head_dim": args.head_dim,
            "theta": args.theta,
        }
        for batch in args.batch
        for heads in args.heads
    ]
    return {
        "cases": cases,
        "warmup": args.warmup,
        "iters": args.iters,
        "rounds": args.rounds,
        "providers": ["triton", "rlinf_eager"],
        "metrics": ["forward", "backward", "fresh_fwd_bwd"],
    }


def rlinf_rope_eager(
    x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10_000.0
) -> torch.Tensor:
    """Exact copy of RLinf 926e01da ``_apply_rope_eager`` (Apache-2.0)."""
    head_dim = x.shape[-1]
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    res = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return res.to(x.dtype)


def rlinf_rope_single_round_grad(
    grad_out: torch.Tensor,
    positions: torch.Tensor,
    max_wavelength: float = 10_000.0,
) -> torch.Tensor:
    """FP32 inverse rotation with one input-dtype rounding (RFC Section 3)."""
    head_dim = grad_out.shape[-1]
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=grad_out.device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    g1, g2 = grad_out.float().chunk(2, dim=-1)
    return torch.cat([g1 * cos + g2 * sin, g2 * cos - g1 * sin], dim=-1).to(grad_out.dtype)


def assert_bits(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    """Require matching shape, dtype, and raw BF16 bytes."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{name}: shape/dtype mismatch {tuple(actual.shape)}/{actual.dtype} vs "
            f"{tuple(expected.shape)}/{expected.dtype}"
        )
    if not torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    ):
        diff = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: bits differ; max abs diff {diff.max().item():.6g}, "
            f"elements {(actual != expected).sum().item()}/{actual.numel()}"
        )


def build_positions(batch: int, seq: int, device: torch.device) -> torch.Tensor:
    """pi0.5-style prefix positions that skip a masked 256-token camera slot."""
    mask = torch.ones(batch, seq, dtype=torch.bool)
    if seq >= 256:
        mask[:, :256] = False
    if batch > 1 and seq >= 32:
        mask[1:, -32:] = False
    return (torch.cumsum(mask.int(), dim=1) - 1).to(device)


def build_inputs(
    batch: int,
    seq: int,
    heads: int,
    head_dim: int,
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(batch, seq, heads, head_dim, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )


def check_case(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    theta: float,
    triton_op: TritonRoPEOp,
) -> None:
    """Bytewise forward against eager RLinf and single-round gradient gate."""
    grad_out = torch.randn_like(x)
    triton_x = x.clone().requires_grad_(True)
    triton_out = triton_op(triton_x, positions, theta=theta)
    rlinf_out = rlinf_rope_eager(x, positions, theta)
    assert_bits(triton_out.detach(), rlinf_out.detach(), "forward")
    triton_out.backward(grad_out)
    assert triton_x.grad is not None
    expected_grad = rlinf_rope_single_round_grad(grad_out, positions, theta)
    assert_bits(triton_x.grad, expected_grad, "input_gradient")
    with torch.no_grad():
        assert_bits(
            triton_op(x, positions, theta=theta),
            rlinf_rope_eager(x, positions, theta),
            "no_grad_forward",
        )


def measure_providers(functions: dict, *, warmup: int, iters: int, rounds: int) -> dict:
    """CUDA-event timing with provider order alternated across rounds."""
    for fn in functions.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    names = list(functions)
    samples = {name: [] for name in names}
    for round_index in range(rounds):
        order = names if round_index % 2 == 0 else list(reversed(names))
        for name in order:
            fn = functions[name]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0 / iters)
    return {
        name: {"median_us": statistics.median(values), "samples_us": values}
        for name, values in samples.items()
    }


def benchmark_case(
    *,
    batch: int,
    seq: int,
    heads: int,
    head_dim: int,
    theta: float,
    seed: int,
    warmup: int,
    iters: int,
    rounds: int,
) -> dict:
    """Validate one case and measure forward/backward for each provider."""
    if not torch.cuda.is_available():
        raise RuntimeError("pi0.5 RoPE benchmark requires CUDA")
    device = torch.device("cuda")
    x = build_inputs(batch, seq, heads, head_dim, device=device, seed=seed)
    positions = build_positions(batch, seq, device)
    triton_op = TritonRoPEOp(angle_form="divide", layout="bshd")
    check_case(x, positions, theta=theta, triton_op=triton_op)

    grad_out = torch.randn_like(x)
    providers = {
        "triton": lambda value, pos: triton_op(value, pos, theta=theta),
        "rlinf_eager": lambda value, pos: rlinf_rope_eager(value, pos, theta),
    }

    def forward_fn(provider):
        def run():
            with torch.no_grad():
                provider(x, positions)

        return run

    backward_graphs = {}
    for name, provider in providers.items():
        grad_x = x.clone().requires_grad_(True)
        out = provider(grad_x, positions)
        backward_graphs[name] = (grad_x, out)

    def backward_fn(name):
        grad_x, out = backward_graphs[name]

        def run():
            torch.autograd.grad(out, grad_x, grad_out, retain_graph=True)

        return run

    def fresh_fn(provider):
        def run():
            value = x.clone().requires_grad_(True)
            out = provider(value, positions)
            out.backward(grad_out)

        return run

    forward_results = measure_providers(
        {name: forward_fn(provider) for name, provider in providers.items()},
        warmup=warmup,
        iters=iters,
        rounds=rounds,
    )
    backward_results = measure_providers(
        {name: backward_fn(name) for name in providers},
        warmup=warmup,
        iters=iters,
        rounds=rounds,
    )
    fresh_results = measure_providers(
        {name: fresh_fn(provider) for name, provider in providers.items()},
        warmup=warmup // 2 or 1,
        iters=iters,
        rounds=rounds,
    )
    results = {
        name: {
            "forward": forward_results[name],
            "backward": backward_results[name],
            "fresh_fwd_bwd": fresh_results[name],
        }
        for name in providers
    }
    return {
        "shape": {"batch": batch, "seq": seq, "heads": heads, "head_dim": head_dim},
        "theta": theta,
        "results": results,
        "speedups": {
            metric: results["rlinf_eager"][metric]["median_us"]
            / results["triton"][metric]["median_us"]
            for metric in ("forward", "backward", "fresh_fwd_bwd")
        },
    }


def main(argv=None):
    args = parse_args(argv)
    plan = case_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return plan
    payload = {
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "plan": plan,
        "cases": [
            benchmark_case(
                batch=case["batch"],
                seq=case["seq"],
                heads=case["heads"],
                head_dim=case["head_dim"],
                theta=case["theta"],
                seed=args.seed,
                warmup=args.warmup,
                iters=args.iters,
                rounds=args.rounds,
            )
            for case in plan["cases"]
        ],
    }
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
