# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark strict unmasked self-attention (RFC #1538 row 09) on CUDA.

Compares the production FA4 operator, the direct-vs-public FA4 core paths,
and PyTorch SDPA-efficient on pi0.5's 16-head, 256-patch, D=72 shape and the
shared LingBot-VLA D=64 width.

Usage:
    python benchmarks/operators/attention/benchmark_unmasked_self_attention.py
    python benchmarks/operators/attention/benchmark_unmasked_self_attention.py \
        --batch 2 --head-dim 72
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_engine.backends.cuda.attention.unmasked_self_attention import (  # noqa: E402
    UnmaskedSelfAttentionOp,
)
from rl_engine.contracts.numerical import load_contract, resolve_tolerance  # noqa: E402

DEFAULT_BATCH = (1, 2, 8)
DEFAULT_HEAD_DIMS = (72, 64)
DEFAULT_HEADS = 16
DEFAULT_SEQ = 256
DEFAULT_WARMUP = 20
DEFAULT_ITERS = 100
DEFAULT_ROUNDS = 3


def positive_int(value: str) -> int:
    """Reject empty or non-positive benchmark dimensions and timing counts."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=positive_int, default=list(DEFAULT_BATCH))
    parser.add_argument("--head-dim", nargs="+", type=positive_int, default=list(DEFAULT_HEAD_DIMS))
    parser.add_argument("--heads", type=positive_int, default=DEFAULT_HEADS)
    parser.add_argument("--seq", type=positive_int, default=DEFAULT_SEQ)
    parser.add_argument("--warmup", type=positive_int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=positive_int, default=DEFAULT_ITERS)
    parser.add_argument("--rounds", type=positive_int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=1538)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for field in ("batch", "head_dim"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f"--{field} must not contain duplicates")
    return args


def case_plan(args) -> dict:
    """Describe benchmark cases without touching CUDA."""
    cases = [
        {
            "batch": batch,
            "heads": args.heads,
            "seq": args.seq,
            "head_dim": head_dim,
        }
        for batch in args.batch
        for head_dim in args.head_dim
    ]
    return {
        "cases": cases,
        "warmup": args.warmup,
        "iters": args.iters,
        "rounds": args.rounds,
        "providers": ["fa4_op", "fa4_direct", "fa4_public", "sdpa_efficient"],
        "metrics": ["forward"],
    }


def build_inputs(batch: int, heads: int, seq: int, head_dim: int, *, device, seed: int):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (batch, heads, seq, head_dim)
    q = torch.randn(shape, generator=generator, device="cpu").to(
        device=device, dtype=torch.bfloat16
    )
    k = torch.randn(shape, generator=generator, device="cpu").to(
        device=device, dtype=torch.bfloat16
    )
    v = torch.randn(shape, generator=generator, device="cpu").to(
        device=device, dtype=torch.bfloat16
    )
    return q, k, v


def fp32_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / float(q.shape[-1]) ** 0.5
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), v.float())


def assert_bits(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{name}: shape/dtype mismatch {tuple(actual.shape)}/{actual.dtype} vs "
            f"{tuple(expected.shape)}/{expected.dtype}"
        )
    if not torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    ):
        diff = (actual.float() - expected.float()).abs().max().item()
        raise AssertionError(f"{name}: bits differ; max abs diff {diff:.6g}")


def _direct_raw(core, q, k, v):
    result = core.forward_bshd_with_lse(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        causal=False,
        scale=None,
        output_dtype=q.dtype,
    )
    return result.out.transpose(1, 2).contiguous()


def _public_raw(core, q, k, v):
    return core.forward_with_lse(q, k, v, causal=False, scale=None, output_dtype=q.dtype).out


def check_case(op, q, k, v):
    """Validate correctness and return max FP32-reference error."""
    with torch.no_grad():
        out = op(q, k, v)
        direct = _direct_raw(op._core, q, k, v)
        public = _public_raw(op._core, q, k, v)
    assert_bits(out, direct, "fa4_op vs fa4_direct")
    assert_bits(out, public, "fa4_op vs fa4_public")
    tolerance = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="attention", dtype=torch.bfloat16
    )
    expected = fp32_reference(q, k, v)
    torch.testing.assert_close(
        out.float(),
        expected,
        atol=tolerance.atol,
        rtol=tolerance.rtol,
        msg="fa4_op vs fp32 reference",
    )
    return float((out.float() - expected).abs().max().item())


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
    heads: int,
    seq: int,
    head_dim: int,
    seed: int,
    warmup: int,
    iters: int,
    rounds: int,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("row 09 attention benchmark requires CUDA")
    device = torch.device("cuda")
    q, k, v = build_inputs(batch, heads, seq, head_dim, device=device, seed=seed)
    op = UnmaskedSelfAttentionOp()
    max_abs_error = check_case(op, q, k, v)

    def run_op():
        with torch.no_grad():
            return op(q, k, v)

    def run_direct():
        with torch.no_grad():
            return _direct_raw(op._core, q, k, v)

    def run_public():
        with torch.no_grad():
            return _public_raw(op._core, q, k, v)

    def run_sdpa():
        with torch.no_grad():
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v)

    results = measure_providers(
        {
            "fa4_op": run_op,
            "fa4_direct": run_direct,
            "fa4_public": run_public,
            "sdpa_efficient": run_sdpa,
        },
        warmup=warmup,
        iters=iters,
        rounds=rounds,
    )
    speedups = {
        "direct_vs_public": results["fa4_public"]["median_us"] / results["fa4_direct"]["median_us"],
        "op_vs_sdpa_efficient": results["sdpa_efficient"]["median_us"]
        / results["fa4_op"]["median_us"],
    }
    return {
        "shape": {"batch": batch, "heads": heads, "seq": seq, "head_dim": head_dim},
        "max_abs_error_vs_fp32": max_abs_error,
        "results": results,
        "speedups": speedups,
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
                heads=case["heads"],
                seq=case["seq"],
                head_dim=case["head_dim"],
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
