# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired NoPE cache writes and attention on shuffled pages, including prefix reads."""

import argparse
import json
import subprocess
from copy import copy
from importlib.metadata import version
from pathlib import Path

import torch

from benchmarks.operators.attention.benchmark_nemotron3_nope_gqa import measure
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.attention.nope_gqa import NoPEKVCache, nope_gqa_attention
from rl_engine.reference.attention.nope_gqa import reference_nope_gqa


def check_outputs(data, strict, native):
    # Check the entire prefix, including row ownership and right-aligned masks.
    paged = strict()
    dense = nope_gqa_attention(*data)
    for x, y, dtype in ((paged.out, dense.out, torch.int16), (paged.lse, dense.lse, torch.int32)):
        if not torch.isfinite(x).all() or not torch.equal(
            x.contiguous().view(dtype), y.contiguous().view(dtype)
        ):
            raise AssertionError("paged attention differs from its dense logical prefix")
    actual = {"strict": paged.out, "native": native()}
    tol = resolve_tolerance(
        load_contract(), op_class="attention", dtype=torch.bfloat16, judgment="forward_accuracy"
    )
    # Limit the memory used by the FP64 oracle's expanded K and V.
    error = {name: 0.0 for name in actual}
    for lo in range(0, data[0].size(0), 8):
        rows = slice(lo, lo + 8)
        reference, _ = reference_nope_gqa(*(x[rows] for x in data))
        for name, y in actual.items():
            value = y[rows].double()
            torch.testing.assert_close(value, reference, atol=tol.atol, rtol=tol.rtol)
            error[name] = max(error[name], (value - reference).abs().max().item())
    return {
        "matches_dense_bits": True,
        "max_abs_error_vs_fp64": error,
        "layout": paged.provenance["kv_cache_layout"],
        "backend": paged.provenance["attention_backend"],
        "num_splits": paged.provenance["num_splits"],
        "fa_source": paged.provenance["fa_api_source"],
        "fa_version": paged.provenance["fa_package_version"],
    }


@torch.inference_mode()
def run_case(mode, batch, length, warmup, repeats):
    from vllm._custom_ops import reshape_and_cache_flash
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    sq = {"decode": 1, "prefill": length, "chunk": 129}[mode]
    start = length - sq
    page_size = 16
    width = (length + page_size - 1) // page_size
    pages = torch.randperm(batch * width, device="cpu").view(batch, width)
    block_table = pages.to(device="cuda", dtype=torch.int32)
    slots = block_table.long().unsqueeze(-1) * page_size + torch.arange(page_size, device="cuda")
    slots = slots.view(batch, -1)[:, :length]

    def sample(t, heads):
        return torch.randn(batch, t, heads, 128, dtype=torch.bfloat16, device="cuda")

    q, k, v = sample(sq, 32), sample(length, 2), sample(length, 2)
    cache = NoPEKVCache(
        batch, length, device="cuda", page_size=page_size, block_table=pages.tolist()
    )
    key = k.new_empty(batch * width, page_size, 2, 128)
    value = torch.empty_like(key)
    scale = torch.ones((), device="cuda")

    def writes(span):
        return (
            k[:, span].reshape(-1, 2, 128).contiguous(),
            v[:, span].reshape(-1, 2, 128).contiguous(),
            key,
            value,
            slots[:, span].reshape(-1).contiguous(),
            "auto",
            scale,
            scale,
        )

    if start:
        # Prepare both prefixes outside the timed region. Prefix queries are discarded.
        cache.append(
            q[:, :1].transpose(1, 2).expand(-1, -1, start, -1),
            k[:, :start].transpose(1, 2),
            v[:, :start].transpose(1, 2),
        )
        reshape_and_cache_flash(*writes(slice(start)))

    data = tuple(t.transpose(1, 2) for t in (q, k, v))
    append = writes(slice(start, length))
    suffix = (data[0], *(t.view(batch, sq, 2, 128).transpose(1, 2) for t in append[:2]))
    query = q.flatten(0, 1)
    offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * sq
    lengths = torch.full((batch,), length, device="cuda", dtype=torch.int32)

    def strict():
        # Reuse the backing storage and the prefix cursor, overwriting the same suffix.
        return copy(cache).append(*suffix)

    def native():
        reshape_and_cache_flash(*append)
        out = flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=offsets,
            max_seqlen_q=sq,
            max_seqlen_k=length,
            seqused_k=lengths,
            block_table=block_table,
            softmax_scale=128**-0.5,
            causal=True,
            fa_version=3,
            num_splits=0,
        )
        return out.view(batch, sq, 32, 128).transpose(1, 2)

    checks = check_outputs(data, strict, native)
    timings = measure({"strict": strict, "native": native}, warmup, repeats)
    for result in timings.values():
        result["tokens_per_second"] = batch * sq * 1000 / result["median_ms"]
    return {
        "mode": mode,
        "batch": batch,
        "query_length": sq,
        "kv_length": length,
        "page_size": page_size,
        **checks,
        "strict_over_native": timings["strict"]["median_ms"] / timings["native"]["median_ms"],
        **timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("warmup and repeats must be positive")
    torch.manual_seed(434)
    cases = [("decode", b, n) for b in (1, 8, 32, 64, 128) for n in (512, 2048, 8192)]
    cases += [("prefill", 1, n) for n in (128, 512, 2048, 4096)]
    cases += [("chunk", 1, 550)]
    report = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "vllm": version("vllm"),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "scope": "BF16 projected Q/K/V, shuffled 16-token pages, suffix write and attention",
        "strict": "NoPEKVCache, FA4, num_splits=1, returns output and LSE",
        "native": "vLLM reshape_and_cache_flash and paged FA3, num_splits=0, output only",
        "cases": [],
    }
    for case in cases:
        row = run_case(*case, args.warmup, args.repeats)
        print(case, row["strict_over_native"], flush=True)
        report["cases"].append(row)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
