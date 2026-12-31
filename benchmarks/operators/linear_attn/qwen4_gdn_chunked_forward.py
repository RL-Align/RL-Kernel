# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare QW4-16 with the recurrent and training forwards on identical inputs."""

import argparse
import json
import statistics
import time
from dataclasses import replace
from importlib.metadata import version

import torch

from rl_engine.ops.linear_attn import gated_delta_rule_recurrent, qwen4_gdn_chunked_forward
from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn_training
from scripts.benchmark_qwen4_gdn_backward import C, fla_forward


@torch.no_grad()
def compare(n, slow, profile, sd, seed, chunk_size, fla):
    c = replace(C, profile=profile)
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return (torch.randn(*shape, generator=rng) * 0.2).cuda()

    a, b, al, bias = draw(n, 32), draw(n, 32), draw(32), draw(32)
    if slow:
        a.fill_(-8)
        al.zero_()
        bias.zero_()
    args = (
        draw(n, 8192).bfloat16(),
        a.bfloat16(),
        b.bfloat16(),
        al,
        bias,
        draw(1, 32, 128, 128).to(sd),
        torch.tensor([0], device="cuda"),
        torch.tensor([0, n]),
    )
    cu = args[-1].cuda()

    def recurrent():
        return gated_delta_rule_recurrent(*args, contract=c)

    opts = dict(contract=c, chunk_size=chunk_size, backend="triton")
    methods = {
        "16": lambda: qwen4_gdn_chunked_forward(*args, **opts),
        "17": recurrent,
    }
    if profile == "train_fp32_v1":
        methods["18"] = lambda: qwen4_gdn_training(*args, contract=c, gradient_policy=POLICY)
        if fla is not None:
            methods["FLA"] = lambda: fla_forward(args[:6], cu, fla)
    ref = recurrent()

    def diff(got):
        if any(x.shape != z.shape or x.dtype != z.dtype for x, z in zip(got, ref, strict=True)):
            raise AssertionError("incompatible output or state")
        return [
            int((x.contiguous().view(torch.uint8) != z.contiguous().view(torch.uint8)).sum())
            for x, z in zip(got, ref, strict=True)
        ]

    results = {}
    for name, f in methods.items():
        y = f()
        d = diff(y)
        if name != "FLA" and any(d):
            raise AssertionError((n, slow, profile, name, d))
        if not all(torch.isfinite(x).all() for x in y):
            raise AssertionError(f"non-finite output or state from {name}")
        results[name] = {
            "diff_bytes": d,
            "max_abs": [
                float((x.float() - z.float()).abs().max()) for x, z in zip(y, ref, strict=True)
            ],
        }
        del y
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = f()
        torch.cuda.synchronize()
        results[name]["peak_MiB"] = (torch.cuda.max_memory_allocated() - start) / 2**20
        del y
    samples = {k: [] for k in methods}
    names = list(methods)
    for i in range(20):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = methods[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - t) * 1e3)
            del y
    for name, times in samples.items():
        results[name].update(
            ms=round(statistics.median(times), 4),
            p10=round(sorted(times)[2], 4),
            p90=round(sorted(times)[17], 4),
        )
    print(
        json.dumps(
            dict(
                n=n,
                slow=slow,
                profile=profile,
                state=str(sd),
                chunk_size=chunk_size,
                seed=seed,
                results=results,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--seed", type=int, default=1561)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--fla", action="store_true", help="Include FLA for FP32 training state")
    args = parser.parse_args()
    if min(args.lengths) <= 0 or args.chunk_size <= 0:
        parser.error("lengths and chunk size must be positive")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("requires NVIDIA CUDA")
    import triton

    fla = None
    if args.fla:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        fla = chunk_gated_delta_rule
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                triton=triton.__version__,
                fla=version("fla-core") if args.fla else None,
                warmup=3,
                repeats=20,
            )
        )
    )
    for profile, dtype in (
        ("train_fp32_v1", torch.float32),
        ("vllm_decode_v1", torch.bfloat16),
        ("vllm_decode_v1", torch.float32),
    ):
        for n in args.lengths:
            for slow in (False, True):
                compare(n, slow, profile, dtype, args.seed, args.chunk_size, fla)


if __name__ == "__main__":
    main()
