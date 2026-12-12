# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper forward timing for 16 equally populated Kimi K3.1 routed experts."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import statistics
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.extension import _C
from rl_engine.moe.mx_format import e4m3_decode
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    W4A8,
    W4A16,
    K31GroupedWeight,
    K31MXFP4GroupedGemmContract,
    k31_mxfp4_ep_combine,
    k31_mxfp4_grouped_gemm_provenance,
    k31_mxfp4_routed_expert_mlp,
)
from rl_engine.ops.moe.mxfp4_weight_dequant import (
    mxfp4_dequant_weight,
    validate_k31_mxfp4_weight_pair,
)


def measure(fn: Callable[[], Tensor], warmups: int, samples: int) -> dict[str, Any]:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(samples):
        start.record()
        output = fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del output
    return dict(
        sample_ms=times,
        median_ms=statistics.median(times),
        resident_bytes=resident,
        incremental_peak_bytes=torch.cuda.max_memory_allocated() - resident,
    )


def make_bank(name: str, n: int, k: int) -> K31GroupedWeight:
    codes = torch.randint(0, 256, (28, n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(114, 119, (28, n, k // 32), device="cuda", dtype=torch.uint8)
    pair = validate_k31_mxfp4_weight_pair(codes, scales)
    return K31GroupedWeight(pair, name, 1, tuple(range(28)))


def hashes(banks: tuple[K31GroupedWeight, ...]) -> list[str]:
    return [
        hashlib.sha256(x.cpu().numpy()).hexdigest()
        for b in banks
        for x in (b.weight._packed, b.weight._scales)
    ]


def baseline(v: Tensor, bank: K31GroupedWeight, mx: bool) -> Tensor:
    # Diagnostic only. Expand exactly the active experts on every invocation.
    if mx:
        codes, scales, _ = _C.mxfp8_act_quant_forward(v, False)
        blocks = e4m3_decode(codes).view(len(v), -1, 32)
        v = torch.ldexp(blocks, scales.int().unsqueeze(-1) - 127).reshape(v.shape).bfloat16()
    w = mxfp4_dequant_weight(bank.weight._packed[:16], bank.weight._scales[:16])
    return torch.bmm(v.view(16, -1, v.shape[1]), w.transpose(1, 2)).view(-1, w.shape[1])


def load_comparison(path: Path) -> ModuleType:
    """Load one explicitly requested, trusted build with the same Python ABI."""
    spec = importlib.util.spec_from_file_location("comparison._C", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module is _C or not module.__file__ or not path.samefile(module.__file__):
        raise RuntimeError("failed to load a distinct comparison extension")
    return module


def verify_bits(
    previous: ModuleType,
    x: Tensor,
    p: Tensor,
    banks: tuple[K31GroupedWeight, K31GroupedWeight],
    mx: bool,
    inv: Tensor,
) -> dict[str, int]:
    """Compare the exact packed path, including both unrounded FP32 projections and VJPs."""
    t = len(p)
    ids = torch.arange(16, device=x.device, dtype=torch.int32).repeat_interleave(t)
    generator = torch.Generator(device=x.device).manual_seed(92422)
    grad = torch.randn(t, 3584, device=x.device, dtype=x.dtype, generator=generator)
    first, second = ((b.weight._packed, b.weight._scales, ids) for b in banks)

    def run(lib: ModuleType) -> dict[str, Tensor]:
        z = lib.k31_mxfp4_grouped_gemm_fwd(x, *first, mx)
        h = lib.k31_mxfp4_situ(z.bfloat16(), None, None)[0]
        y = lib.k31_mxfp4_grouped_gemm_fwd(h, *second, mx)
        rows = y.bfloat16().index_select(0, inv.flatten())
        out = lib.k31_mxfp4_ep_combine_fwd(rows, p)
        dy, dp = lib.k31_mxfp4_ep_combine_bwd(rows, p, grad)
        dy = dy.view(t, 16, 3584).transpose(0, 1).reshape(-1, 3584)
        dh = lib.k31_mxfp4_grouped_gemm_bwd_dx(dy, *second)
        dz = lib.k31_mxfp4_situ(z.bfloat16(), None, dh.bfloat16())[0]
        dx = lib.k31_mxfp4_grouped_gemm_bwd_dx(dz, *first)
        d_lat = lib.k31_mxfp4_ep_combine_fwd(dx.bfloat16().index_select(0, inv.flatten()), None)
        return dict(z=z, h=h, y=y, out=out, dy=dy, dp=dp, dh=dh, dz=dz, dx=dx, d_lat=d_lat)

    expected, actual = run(previous), run(_C)
    counts = {}
    for name, a in actual.items():
        b = expected[name]
        if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all():
            raise AssertionError(f"invalid shape, dtype or nonfinite value at {name}")
        view = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        counts[name] = int((a.view(view) != b.view(view)).sum())
        if counts[name]:
            raise AssertionError(f"{counts[name]} different bit patterns at {name}")
    return counts


def case(
    t: int,
    profile: str,
    banks: tuple[K31GroupedWeight, K31GroupedWeight],
    roof: float,
    warmups: int,
    samples: int,
    previous: ModuleType | None = None,
) -> dict[str, Any]:
    cfg = K31MXFP4GroupedGemmContract(ep_size=32, profile=profile)
    x = torch.randn(t, 3584, device="cuda", dtype=torch.bfloat16).repeat(16, 1)
    p = torch.rand(t, 16, device="cuda")
    p = p / p.sum(dim=-1, keepdim=True)
    offsets = torch.arange(29, device="cuda", dtype=torch.int32).clamp(max=16) * t
    inv = torch.arange(16 * t, device="cuda").view(16, t).T.contiguous()

    def strict() -> Tensor:
        y = k31_mxfp4_routed_expert_mlp(x, *banks, offsets, contract=cfg)
        return k31_mxfp4_ep_combine(y, p, inv=inv)

    def expanded() -> Tensor:
        z = baseline(x, banks[0], profile == W4A8)
        h = _C.k31_mxfp4_situ(z, None, None)[0]
        y = baseline(h, banks[1], profile == W4A8)
        return k31_mxfp4_ep_combine(y, p, inv=inv)

    # This logical traffic lower bound counts active packed bytes once. It
    # deliberately excludes rereads, scratch and any baseline expansion.
    traffic = 16 * 33030144 * 17 // 32 + x.nbytes + p.nbytes + t * 3584 * 2
    stats: dict[str, Any] = dict(
        tokens=t,
        owner_rows=t * 16,
        profile=profile,
        counts=[t] * 16 + [0] * 12,
        logical_bytes=traffic,
    )
    a, b = strict(), expanded()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise RuntimeError("nonfinite output")
    stats["baseline_different_bf16"] = int((a.view(torch.int16) != b.view(torch.int16)).sum())
    del a, b
    for key, fn in (("packed", strict), ("active_dequant_bmm", expanded)):
        metric = measure(fn, warmups, samples)
        ms = metric["median_ms"]
        metric["useful_tflops"] = 2 * t * 16 * 33030144 / (ms * 1e9)
        metric["logical_gbps"] = traffic / (ms * 1e6)
        metric["fraction_copy_roof"] = metric["logical_gbps"] / roof
        stats[key] = metric
    if previous is not None:
        stats["packed_bit_differences"] = verify_bits(previous, x, p, banks, profile == W4A8, inv)
    return stats


def copy_roof(warmups: int, samples: int) -> tuple[dict[str, Any], float]:
    source = torch.zeros(256 * 2**20, device="cuda", dtype=torch.uint8)
    target = torch.empty_like(source)
    result = measure(lambda: target.copy_(source), warmups, samples)
    return result, 2 * source.nbytes / (result["median_ms"] * 1e6)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 64, 512, 2048, 4096])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=92422)
    parser.add_argument(
        "--compare-extension", type=Path, help="compare bits with a trusted earlier _C.so build"
    )
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1 or min(args.tokens) < 1:
        parser.error("positive tokens and samples, nonnegative warmups required")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    previous = load_comparison(args.compare_extension) if args.compare_extension else None
    copy, roof = copy_roof(args.warmups, args.samples)
    banks = (make_bank("w13", 6144, 3584), make_bank("w2", 3584, 3072))
    before = hashes(banks)
    cases: list[dict[str, Any]] = []
    report = dict(
        seed=args.seed,
        host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),
        job=os.getenv("SLURM_JOB_ID"),
        step=os.getenv("SLURM_STEP_ID"),
        warmups=args.warmups,
        samples=args.samples,
        copy=copy,
        copy_roof_gbps=roof,
        scope="owner MLP and local weighted combine, no transport, no LoRA",
        packed_bytes=28 * 33030144 * 17 // 32,
        active_packed_bytes=16 * 33030144 * 17 // 32,
        validation_clone_bytes=[w.weight._packed.nbytes + w.weight._scales.nbytes for w in banks],
        full_layer_packed_bytes=896 * 33030144 * 17 // 32,
        full_layer_bf16_bytes=896 * 33030144 * 2,
        hashes_before=before,
        cases=cases,
        kernels=[
            k31_mxfp4_grouped_gemm_provenance(
                K31MXFP4GroupedGemmContract(ep_size=32, profile=p), weights=banks
            )
            for p in (W4A16, W4A8)
        ],
    )
    if previous is not None:
        assert previous.__file__ and _C.__file__
        previous_sha = hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest()
        current_sha = hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest()
        if current_sha == previous_sha:
            raise ValueError("the two extension builds are identical")
        report["comparison"] = dict(previous=previous_sha, current=current_sha, grad_seed=92422)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    for profile in (W4A16, W4A8):
        for t in args.tokens:
            result = case(t, profile, banks, roof, args.warmups, args.samples, previous)
            cases.append(result)
            print(
                profile,
                t,
                result["packed"]["median_ms"],
                result["active_dequant_bmm"]["median_ms"],
                flush=True,
            )
            args.json.write_text(json.dumps(report, indent=2) + "\n")
    report["hashes_after"] = hashes(banks)
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    if report["hashes_after"] != before:
        raise RuntimeError("packed bank mutated")


if __name__ == "__main__":
    main()
