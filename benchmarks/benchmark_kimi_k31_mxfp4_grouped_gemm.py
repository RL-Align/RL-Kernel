# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper K3.1 grouped forward, graph replay and training VJP measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.cuda.moe.k31_grouped_matmul import quantized_input
from rl_engine.backends.extension import _C
from rl_engine.ops.activation.situ_glu import situ_glu
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.moe.latent_expert_mapping import build_k31_expert_dispatch_map
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    W4A8,
    W4A16,
    K31ExpertLoRASpec,
    K31GroupedWeight,
    K31MXFP4GroupedGemmContract,
    k31_mxfp4_ep_combine,
    k31_mxfp4_grouped_gemm_provenance,
    k31_mxfp4_routed_expert_mlp,
)
from rl_engine.ops.moe.mxfp4_weight_dequant import validate_k31_mxfp4_weight_pair


def measure(fn: Callable[[], object], warmups: int, samples: int) -> dict[str, Any]:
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


def make_bank(name: str, n: int, k: int, experts: int = 28) -> K31GroupedWeight:
    codes = torch.randint(0, 256, (experts, n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(114, 119, (experts, n, k // 32), device="cuda", dtype=torch.uint8)
    pair = validate_k31_mxfp4_weight_pair(codes, scales)
    return K31GroupedWeight(pair, name, 1, tuple(range(experts)))


def hashes(banks: tuple[K31GroupedWeight, ...]) -> list[str]:
    return [
        hashlib.sha256(x.cpu().numpy()).hexdigest()
        for b in banks
        for x in (b.weight._packed, b.weight._scales)
    ]


def baseline(v: Tensor, bank: K31GroupedWeight, mx: bool) -> Tensor:
    # Diagnostic only. Expand exactly the active experts on every invocation.
    if mx:
        v = quantized_input(v)
    # Slice the already validated snapshot, exactly as in the grouped path.
    w = _C.k31_mxfp4_dequant_bf16(bank.weight._packed[:16], bank.weight._scales[:16])
    return torch.bmm(v.view(16, -1, v.shape[1]), w.transpose(1, 2)).view(-1, w.shape[1])


def case(
    t: int,
    profile: str,
    banks: tuple[K31GroupedWeight, K31GroupedWeight],
    roof: float,
    warmups: int,
    samples: int,
    backward: bool,
    graph_replay: bool,
) -> dict[str, Any]:
    cfg = K31MXFP4GroupedGemmContract(ep_size=32, profile=profile)
    x = torch.randn(t, 3584, device="cuda", dtype=torch.bfloat16).repeat(16, 1)
    p = torch.rand(t, 16, device="cuda")
    p = p / p.sum(dim=-1, keepdim=True)
    offsets = torch.arange(29, device="cuda", dtype=torch.int32).clamp(max=16) * t
    inv = torch.arange(16 * t, device="cuda").view(16, t).T.contiguous()

    p_s = p.t().contiguous().flatten()

    def strict() -> Tensor:
        y = k31_mxfp4_routed_expert_mlp(x, *banks, offsets, contract=cfg, p_s=p_s)
        return k31_mxfp4_ep_combine(y, inv=inv)

    def expanded() -> Tensor:
        z = baseline(x, banks[0], profile == W4A8)
        h = situ_glu(z, beta=4.0, linear_beta=25.0, routing_weights=p_s)
        y = baseline(h, banks[1], profile == W4A8)
        return k31_mxfp4_ep_combine(y, inv=inv)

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
    if graph_replay:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = strict()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = strict()
            graph.replay()
            if not torch.equal(captured.view(torch.int16), eager.view(torch.int16)):
                raise RuntimeError("graph replay differs from eager output")
            replay = measure(graph.replay, warmups, samples)
            # The graph owns preallocated buffers, so report only timing.
            stats["graph_replay"] = {
                "median_ms": replay["median_ms"],
                "sample_ms": replay["sample_ms"],
                "bit_differences": 0,
            }
            del graph, captured, eager
        torch.cuda.current_stream().wait_stream(stream)
    if backward:
        with torch.enable_grad():
            x.requires_grad_()
            p_s.requires_grad_()
            output = strict()
            # An independent VJP seed keeps every forward input identical with or
            # without --backward, including the cases that follow this one.
            rng = torch.Generator(device=x.device).manual_seed(torch.initial_seed() + t)
            grad = torch.randn(output.shape, dtype=output.dtype, device=x.device, generator=rng)

            def vjp():
                return torch.autograd.grad(output, (x, p_s), grad, retain_graph=True)

            dx, dp = vjp()
            if not (torch.isfinite(dx).all() and torch.isfinite(dp).all()):
                raise AssertionError("non-finite input or routing gradient")
            del dx, dp
            stats["packed_backward"] = measure(vjp, warmups, samples)
    return stats


def _check_bits(actual: Tensor | None, expected: Tensor, name: str) -> None:
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    if (
        actual is None
        or actual.dtype != expected.dtype
        or not torch.equal(actual.view(bits), expected.view(bits))
    ):
        raise RuntimeError(f"full-owner bit mismatch for {name}")


def full_owner(t: int, warmups: int, samples: int) -> dict[str, Any]:
    """Time an EP=1 synthetic bank with uneven routing and trainable rank-8 adapters."""
    cfg = K31MXFP4GroupedGemmContract()
    experts = cfg.owner.num_local_experts
    banks = (
        make_bank("w13", 6144, 3584, experts),
        make_bank("w2", 3584, 3072, experts),
    )
    ids = torch.rand(t, experts, device="cuda").topk(16).indices
    p = torch.rand(t, 16, device="cuda").softmax(1)
    plan = build_k31_expert_dispatch_map(ids, p)
    counts = plan.expert_offsets.diff()
    inv = plan.output_slot.argsort()
    latent = torch.randn(t, 3584, device="cuda", dtype=torch.bfloat16)
    x = plan.gather_latent(latent).requires_grad_()
    weights = plan.route_weights.requires_grad_()
    grad = torch.randn_like(latent)
    result: dict[str, Any] = dict(
        scope="W4A16 EP=1 synthetic weights, precomputed dispatch, autograd forward and VJP",
        tokens=t,
        active_experts=int((counts > 0).sum()),
        min_rows=int(counts.min()),
        max_rows=int(counts.max()),
        bank_fingerprints=[bank.weight.fingerprint for bank in banks],
    )

    def adapter(n: int, k: int) -> K31ExpertLoRASpec:
        a = (torch.randn(experts, 8, k, device=x.device, dtype=x.dtype) / 128).requires_grad_()
        b = (torch.randn(experts, n, 8, device=x.device, dtype=x.dtype) / 128).requires_grad_()
        return K31ExpertLoRASpec(a, b, alpha=8.0)

    @torch.enable_grad()
    def training_case(
        first: K31ExpertLoRASpec | None, second: K31ExpertLoRASpec | None
    ) -> dict[str, Any]:
        leaves = [x, weights]
        for spec in (first, second):
            if spec is not None:
                leaves.extend((spec.a, spec.b))

        def forward() -> Tensor:
            y = k31_mxfp4_routed_expert_mlp(
                x,
                *banks,
                plan.expert_offsets,
                contract=cfg,
                p_s=weights,
                global_slot_keys=plan.global_slot_keys,
                lora13=first,
                lora2=second,
            )
            return k31_mxfp4_ep_combine(y, inv=inv)

        forward_stats = measure(forward, warmups, samples)
        out = forward()

        def backward() -> tuple[Tensor, ...]:
            return torch.autograd.grad(out, leaves, grad, retain_graph=True)

        grads = backward()
        if not all(torch.isfinite(v).all() for v in (out, *grads)):
            raise RuntimeError("non-finite full-owner training value")
        for lhs, rhs in zip(grads, backward(), strict=True):
            _check_bits(lhs, rhs, "repeated VJP")
        del grads, lhs, rhs
        stats = dict(
            forward=forward_stats,
            backward=measure(backward, warmups, samples),
            bitwise_repeatable_gradients=len(leaves),
        )

        # Outside the timing loop, regroup the same logical tokens. A singleton
        # changes active windows and the number of valid rows per tile.
        if first is not None and second is not None and t > 1:
            expected = backward()
            order = torch.randperm(t, device=x.device)
            parts = [order[:1], *order[1:].tensor_split(2)]
            runs = []
            with canonical_backward_session() as session:
                for tokens in parts:
                    if not len(tokens):
                        continue
                    sub = build_k31_expert_dispatch_map(
                        ids[tokens], p[tokens], global_token_ids=tokens
                    )
                    rows = sub.gather_latent(latent[tokens]).requires_grad_()
                    prob = sub.route_weights.requires_grad_()
                    y = k31_mxfp4_routed_expert_mlp(
                        rows,
                        *banks,
                        sub.expert_offsets,
                        contract=cfg,
                        p_s=prob,
                        global_slot_keys=sub.global_slot_keys,
                        lora13=first,
                        lora2=second,
                    )
                    combined = k31_mxfp4_ep_combine(y, inv=sub.output_slot.argsort())
                    _check_bits(combined, out[tokens], "split output")
                    pos = inv[sub.global_slot_keys]
                    runs.append((combined, tokens, rows, prob, pos))
                for combined, tokens, rows, prob, pos in reversed(runs):
                    combined.backward(grad[tokens])
                    _check_bits(rows.grad, expected[0][pos], "split input gradient")
                    _check_bits(prob.grad, expected[1][pos], "split route gradient")
                session.validate_complete()
            for param, target in zip(leaves[2:], expected[2:], strict=True):
                _check_bits(param.grad, target, "split adapter gradient")
            stats["bitwise_split_tokens"] = [len(part) for part in parts if len(part)]
        return stats

    result["base"] = training_case(None, None)
    result["rank8"] = training_case(adapter(6144, 3584), adapter(3584, 3072))
    return result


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
        "--backward", action="store_true", help="time dX and dP on a retained graph"
    )
    parser.add_argument("--graph", action="store_true", help="also time forward CUDA Graph replay")
    parser.add_argument(
        "--full-owner",
        action="store_true",
        help="also time all 896 experts and rank-8 LoRA at the largest T (large GPU required)",
    )
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1 or min(args.tokens) < 1:
        parser.error("positive tokens and samples, nonnegative warmups required")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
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
        scope="owner MLP with weighted SiTU and local unweighted combine, no transport or LoRA",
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
    args.json.parent.mkdir(parents=True, exist_ok=True)
    for profile in (W4A16, W4A8):
        for t in args.tokens:
            result = case(
                t, profile, banks, roof, args.warmups, args.samples, args.backward, args.graph
            )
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
    if args.full_owner:
        torch.manual_seed(args.seed)
        report["full_owner"] = full_owner(max(args.tokens), args.warmups, args.samples)
        print("full owner", report["full_owner"], flush=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    if report["hashes_after"] != before:
        raise RuntimeError("packed bank mutated")


if __name__ == "__main__":
    main()
