#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark strict Kimi-K3.1 DSA scoring and measure score and top-2048 drift."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.dsa_indexer import BACKEND_ID, scores_cuda
from rl_engine.contracts.operators.dsa_indexer import (
    FP8_CACHE_PROFILE,
    PAGE_SIZE,
    DSAIndexerContract,
    packed_causal_ranges,
)
from rl_engine.kernels.ops.cuda.indexer.select import indexer_logits_prefill
from rl_engine.kernels.ops.cuda.matmul.deepgemm import DeepGemmUnavailable, require_deepgemm
from rl_engine.ops.attention.dsa_indexer import (
    dsa_indexer_provenance,
    dsa_indexer_quantize_k_fp8,
    dsa_indexer_quantize_q_and_gate_fp8,
    dsa_indexer_store_k_fp8,
    dsa_indexer_topk,
    dsa_indexer_weights_bf16,
)
from rl_engine.reference.attention.dsa_indexer import (
    dsa_head_gate_fp8_ref,
    dsa_indexer_scores_fp32_ref,
    dsa_indexer_scores_fp64,
)

LENGTHS = [512, 2048, 4096, 16384, 32768]


def latency_us(call: Callable[[], Tensor], replays: int) -> float:
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / replays)
    del result
    return statistics.median(samples)


def native_scores(
    q: Tensor, k: Tensor, weights: Tensor, scale: Tensor | None, valid: Tensor, *, batched: bool
) -> Tensor:
    """Eager FP32 matmul, ReLU and head sum with TF32 disabled by the caller."""
    qf, kf = q.float(), k.float().T
    if batched:
        dots = torch.bmm(qf, kf.expand(q.size(0), -1, -1))
    else:
        dots = (qf.flatten(0, 1) @ kf).reshape(q.size(0), q.size(1), k.size(0))
    result = (dots.relu_() * weights[..., None]).sum(dim=1)
    if scale is not None:
        result *= scale
    return result.masked_fill_(~valid, -torch.inf)


def error_metrics(a: Tensor, b: Tensor, valid: Tensor) -> dict[str, float]:
    delta = (a[valid].double() - b[valid].double()).abs()
    return {"max_abs": delta.max().item(), "rmse": delta.square().mean().sqrt().item()}


def drift_metrics(a: Tensor, b: Tensor, starts: Tensor, ends: Tensor, valid: Tensor) -> dict:
    a_topk, b_topk = (dsa_indexer_topk(x, starts, ends) for x in (a, b))
    selected = a_topk >= 0
    # Offset by one so the -1 sentinel occupies its own column.
    membership = torch.zeros((a.size(0), a.size(1) + 1), device=a.device, dtype=torch.bool)
    membership.scatter_(1, b_topk.long() + 1, True)
    matched = membership.gather(1, a_topk.long() + 1) & selected
    return {
        **error_metrics(a, b, valid),
        "raw_bit_diffs": int((a.view(torch.int32) != b.view(torch.int32)).sum().item()),
        "top2048_rank_mismatches": int((a_topk != b_topk).sum().item()),
        "top2048_set_overlap": float(matched.sum().item() / selected.sum().item()),
    }


def profile_error(
    q: Tensor,
    k: Tensor,
    gate: Tensor,
    q8: Tensor,
    k8: Tensor,
    q_scale: Tensor,
    k_scale: Tensor,
    weights: Tensor,
    a: Tensor,
    b: Tensor,
    starts: Tensor,
    ends: Tensor,
    valid: Tensor,
) -> dict:
    bf16_weights = dsa_indexer_weights_bf16(gate)
    seq_a = dsa_indexer_scores_fp32_ref(q, k, bf16_weights, starts, ends)
    seq_b = dsa_indexer_scores_fp32_ref(q8, k8, weights, starts, ends, k_scale=k_scale)
    oracle_a = dsa_indexer_scores_fp64(q, k, bf16_weights, starts, ends)
    oracle_b = dsa_indexer_scores_fp64(q8, k8, weights, starts, ends, k_scale=k_scale)

    # Remove the Q scale from the representation by dequantizing Q. Both sides
    # then use the same SGLang-rounded gate, evaluated with q_scale=1.
    shared_gate = dsa_head_gate_fp8_ref(gate, torch.ones_like(q_scale))
    quantized = dsa_indexer_scores_fp64(
        q8.double() * q_scale[..., None],
        k8.double() * k_scale[:, None],
        shared_gate,
        starts,
        ends,
    )
    original = dsa_indexer_scores_fp64(q, k, shared_gate, starts, ends)
    for actual, sequential, oracle in ((a, seq_a, oracle_a), (b, seq_b, oracle_b)):
        torch.testing.assert_close(actual.view(torch.int32), sequential.view(torch.int32))
        torch.testing.assert_close(actual.double(), oracle, atol=1e-4, rtol=1e-4)

    return {
        "scorer_algorithmic_exactness": {
            "bf16_raw_bit_diffs": int((a.view(torch.int32) != seq_a.view(torch.int32)).sum()),
            "fp8_raw_bit_diffs": int((b.view(torch.int32) != seq_b.view(torch.int32)).sum()),
            "bf16_vs_fp64": error_metrics(a, oracle_a, valid),
            "fp8_vs_fp64": error_metrics(b, oracle_b, valid),
            "fp64_gate": {"atol": 1e-4, "rtol": 1e-4},
        },
        "isolated_qk_quantization_same_head_gate": error_metrics(quantized, original, valid),
        "end_to_end_profile_b_vs_a": drift_metrics(b, a, starts, ends, valid),
    }


def lossless_rounding_probe() -> dict[str, float]:
    q = torch.zeros((1, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
    q[0, 0, 0], q[0, 0, 1] = 448, 1
    k[0, 1], k[0, 2] = 1, 448
    gate = torch.ones((1, 32), device="cuda", dtype=torch.bfloat16)
    q8, qs, wb = dsa_indexer_quantize_q_and_gate_fp8(q, gate)
    k8, ks = dsa_indexer_quantize_k_fp8(k)
    torch.testing.assert_close(q8.float() * qs[..., None], q.float(), rtol=0, atol=0)
    torch.testing.assert_close(k8.float() * ks[:, None], k.float(), rtol=0, atol=0)
    starts = torch.zeros(1, device="cuda", dtype=torch.int32)
    ends = starts + 1
    a = scores_cuda(
        q,
        k,
        dsa_indexer_weights_bf16(gate),
        None,
        starts,
        ends,
        width=1,
        profile=DSAIndexerContract.kimi_k31().profile,
    ).item()
    b = scores_cuda(q8, k8, wb, ks, starts, ends, width=1, profile=FP8_CACHE_PROFILE).item()
    assert (a, b, qs[0, 0].item(), ks[0].item()) == (0.015625, 0.015623331069946289, 1, 1)
    return {"profile_a": a, "profile_b": b, "abs_delta": abs(a - b), "q_scale": 1, "k_scale": 1}


def non_fma_probe() -> dict[str, float]:
    q = torch.zeros((1, 32, 128), device="cuda")
    q[0, :2, 0] = 1
    k = torch.ones((1, 128), device="cuda")
    weights = torch.zeros((1, 32), device="cuda")
    weights[0, :2] = torch.tensor([-(1 + 2**-7), 1 + 2**-7], device=q.device)
    starts = torch.zeros(1, device="cuda", dtype=torch.int32)
    ends = starts + 1
    result = {}
    for contract in (
        DSAIndexerContract.kimi_k31(),
        DSAIndexerContract.kimi_k31(profile=FP8_CACHE_PROFILE),
    ):
        fp8 = contract.profile == FP8_CACHE_PROFILE
        q[0, 1, 1] = 2**-9 if fp8 else 2**-17
        k[0, 1] = 2**-8 if fp8 else 1
        scale = torch.ones(1, device=q.device) if fp8 else None
        score = scores_cuda(
            q.to(contract.qk_dtype),
            k.to(contract.qk_dtype),
            weights,
            scale,
            starts,
            ends,
            width=1,
            profile=contract.profile,
        ).item()
        assert score == 7.62939453125e-6
        result[contract.profile] = score
    return result


def load_miles(path: Path | None) -> Callable | None:
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("miles_indexer_fwd", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Miles scorer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.indexer_fwd


def benchmark_length(length: int, args, rng: torch.Generator, deepgemm: bool, miles) -> dict:
    rows = args.rows
    q = torch.randn((rows, 32, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    k = torch.randn((length, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((rows, 32), generator=rng, device="cuda", dtype=torch.bfloat16)
    weights = dsa_indexer_weights_bf16(gate)
    q8, q_scale, weights8 = dsa_indexer_quantize_q_and_gate_fp8(q, gate)
    k8, k_scale = dsa_indexer_quantize_k_fp8(k)
    starts, ends = packed_causal_ranges(
        torch.tensor([0, length]),
        rows=rows,
        width=length,
        device=q.device,
        query_start=length - rows,
    )
    valid = torch.arange(length, device=q.device)[None, :] < ends[:, None]
    page_count = length // PAGE_SIZE
    page_order = torch.randperm(page_count, generator=rng, device="cuda", dtype=torch.int32)
    table = page_order[None].expand(rows, -1).contiguous()
    slots = (page_order[:, None] * PAGE_SIZE + torch.arange(PAGE_SIZE, device=q.device)).flatten()
    bf16_cache = torch.empty_like(k).view(page_count, PAGE_SIZE, 128)
    bf16_cache.view(-1, 128)[slots] = k
    cache = torch.empty((page_count, PAGE_SIZE * 132), device=q.device, dtype=torch.uint8)
    dsa_indexer_store_k_fp8(k, cache, slots)

    results: dict = {"key_count": length, "profiles": {}}
    strict_scores = []
    for profile, q_codes, k_codes, w, s, pages in (
        (DSAIndexerContract.kimi_k31().profile, q, k, weights, None, bf16_cache),
        (FP8_CACHE_PROFILE, q8, k8, weights8, k_scale, cache),
    ):
        prefill = partial(
            scores_cuda, q_codes, k_codes, w, s, starts, ends, width=length, profile=profile
        )
        decode = partial(
            scores_cuda,
            q_codes,
            pages,
            w,
            None,
            starts,
            ends,
            width=length,
            profile=profile,
            block_table=table,
            page_size=PAGE_SIZE,
        )
        native_prefill = partial(native_scores, q_codes, k_codes, w, s, valid, batched=False)
        native_decode = partial(native_scores, q_codes, k_codes, w, s, valid, batched=True)
        strict_prefill, strict_decode = prefill(), decode()
        strict_scores.append(strict_prefill)
        strict_drift = drift_metrics(strict_prefill, strict_decode, starts, ends, valid)
        assert strict_drift["raw_bit_diffs"] == strict_drift["top2048_rank_mismatches"] == 0
        prefill_us = latency_us(prefill, args.replays)
        useful_bytes = sum(
            x.numel() * x.element_size()
            for x in (q_codes, k_codes, w, s, starts, ends, strict_prefill)
            if x is not None
        )
        results["profiles"][profile] = {
            "strict_prefill_us": prefill_us,
            "strict_paged_decode_us": latency_us(decode, args.replays),
            "native_pytorch_prefill_us": latency_us(native_prefill, args.replays),
            "native_pytorch_batched_us": latency_us(native_decode, args.replays),
            "strict_prefill_vs_paged_decode": strict_drift,
            "native_pytorch_flat_vs_batched": drift_metrics(
                native_prefill(), native_decode(), starts, ends, valid
            ),
            "min_io_bytes": useful_bytes,
            "min_io_bandwidth_gbps": useful_bytes / prefill_us / 1000,
            "peak_hbm_floor_us": useful_bytes / (args.peak_hbm_gbps * 1000),
        }

    if deepgemm:
        dg_args = (q8, weights8, k8, k_scale, starts, ends)
        dg = partial(indexer_logits_prefill, *dg_args)
        results["deepgemm_fp8_prefill_us"] = latency_us(dg, args.replays)
        mask = dg().masked_fill(~valid, -torch.inf)
        results["deepgemm_fp8_vs_strict"] = drift_metrics(
            mask, strict_scores[1], starts, ends, valid
        )
    if length == 4096:
        a, b = strict_scores
        results["profile_b_error_attribution"] = profile_error(
            q, k, gate, q8, k8, q_scale, k_scale, weights8, a, b, starts, ends, valid
        )
        if miles is not None:
            out = torch.empty_like(strict_scores[0])
            miles(
                q,
                k,
                weights,
                starts,
                ends,
                out,
                clean_logits=True,
                block_rows=256,
                block_n=64,
                num_warps=8,
                num_stages=2,
            )
            results["miles_bf16_vs_strict"] = drift_metrics(
                out, strict_scores[0], starts, ends, valid
            )
    return results


def benchmark_causal_prefill(length: int, replays: int, rng: torch.Generator) -> dict:
    """Measure the scorer alone for all T query rows, with precomputed causal ranges."""
    q = torch.randn((length, 32, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    k = torch.randn((length, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((length, 32), generator=rng, device="cuda", dtype=torch.bfloat16)
    starts = torch.zeros(length, dtype=torch.int32, device=q.device)
    ends = torch.arange(1, length + 1, dtype=torch.int32, device=q.device)
    q8, _, weights8 = dsa_indexer_quantize_q_and_gate_fp8(q, gate)
    k8, scales = dsa_indexer_quantize_k_fp8(k)
    output = torch.empty((length, length), dtype=torch.float32, device=q.device)
    result: dict = {"query_rows": length, "keys": length, "profiles": {}}
    for contract, query, keys, weights, scale in (
        (DSAIndexerContract.kimi_k31(), q, k, dsa_indexer_weights_bf16(gate), None),
        (DSAIndexerContract.kimi_k31(profile=FP8_CACHE_PROFILE), q8, k8, weights8, scales),
    ):
        score = partial(
            scores_cuda,
            query,
            keys,
            weights,
            scale,
            starts,
            ends,
            width=length,
            profile=contract.profile,
            out=output,
        )
        score()
        for row in (0, length // 2, length - 1):
            single = scores_cuda(
                query[row : row + 1],
                keys,
                weights[row : row + 1],
                scale,
                starts[row : row + 1],
                ends[row : row + 1],
                width=length,
                profile=contract.profile,
            )
            assert torch.equal(single[0].view(torch.int32), output[row].view(torch.int32))
        latency = latency_us(score, replays)
        result["profiles"][contract.profile] = {
            "strict_causal_prefill_us": latency,
            "valid_pairs_per_second": length * (length + 1) * 0.5e6 / latency,
        }
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="*", default=LENGTHS)
    parser.add_argument(
        "--prefill-lengths",
        type=int,
        nargs="+",
        default=[],
        help="Also measure all T causal rows. Use empty --lengths for only these.",
    )
    parser.add_argument("--rows", type=int, default=17)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--peak-hbm-gbps", type=float, default=3900.0, help="H100 NVL default")
    parser.add_argument("--miles-indexer", type=Path, help="optional upstream Triton scorer module")
    parser.add_argument("--json", dest="output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.lengths or args.prefill_lengths) or any(t < 1 for t in args.prefill_lengths):
        parser.error("provide at least one positive length")
    if args.lengths and (
        not 0 < args.rows <= min(args.lengths) or any(k % PAGE_SIZE for k in args.lengths)
    ):
        parser.error("lengths must be page multiples and at least as large as the query-row count")
    if args.replays <= 0 or args.peak_hbm_gbps <= 0:
        parser.error("--replays and --peak-hbm-gbps must be positive")
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        parser.error("this benchmark requires NVIDIA Hopper SM90")

    torch.backends.cuda.matmul.allow_tf32 = False
    rng = torch.Generator(device="cuda").manual_seed(92415)
    miles = load_miles(args.miles_indexer)
    try:
        require_deepgemm(torch.device("cuda", torch.cuda.current_device()))
    except DeepGemmUnavailable as error:
        deepgemm = False
        dg_status = str(error)
    else:
        deepgemm, dg_status = True, "available"
    report = {
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "provenance": [
            dsa_indexer_provenance(DSAIndexerContract.kimi_k31()),
            dsa_indexer_provenance(DSAIndexerContract.kimi_k31(profile=FP8_CACHE_PROFILE)),
        ],
        "backend": BACKEND_ID,
        "seed": 92415,
        "rows": args.rows,
        "graph_replays_per_sample": args.replays,
        "peak_hbm_gbps": args.peak_hbm_gbps,
        "deepgemm": dg_status,
        "miles_source_sha256": (
            hashlib.sha256(args.miles_indexer.read_bytes()).hexdigest()
            if args.miles_indexer is not None
            else None
        ),
        "lossless_fp8_head_gate_rounding": lossless_rounding_probe(),
        "non_fma_probe": non_fma_probe(),
        "measurements": [],
        "causal_prefill": [],
    }
    for length in args.prefill_lengths:
        measurement = benchmark_causal_prefill(length, args.replays, rng)
        report["causal_prefill"].append(measurement)
        print(json.dumps(measurement), flush=True)
    for length in args.lengths:
        measurement = benchmark_length(length, args, rng, deepgemm, miles)
        report["measurements"].append(measurement)
        print(json.dumps(measurement), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
