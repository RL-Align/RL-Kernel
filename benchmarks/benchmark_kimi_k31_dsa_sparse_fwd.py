#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SM90/SM100 ablation, CUDA-graph latency, and roofline benchmark for Kimi-K3.1 DSA sparse fwd.

RFC #924 Item 17 benchmark harness with three parts:
  - Part A: Controlled mismatch ablation at T in (2500, 4096, 8192) (H=96, K=2048, d_qk=576,
    d_v=512) comparing strict packed vs strict zero-copy paged vs strict explicit-gather paged
    vs uncanonicalized rank-order raw FlashMLA vs FP32 reference.
  - Part B: CUDA-graph latency across decode (B in (1, 8, 32, 64, 128), ctx in
    (2048, 8192, 32768, 131072), H in (96, 48, 24, 12)) and prefill (T in
    (512, 2048, 4096, 8192, 16384)), reporting overhead ratio vs raw FlashMLA (RFC gate: <= 1.3x).
  - Part C: Analytical roofline model (FLOPs = 2176 * T_q * H * K_eff, compulsory HBM bytes)
    writing ``ablation.json``, ``perf.json``, ``summary.md``, and optional PNG plots.

Usage:
    python benchmarks/benchmark_kimi_k31_dsa_sparse_fwd.py \
        --out-dir docs/assets/validation/kimi-k31-dsa-sparse-fwd
    python benchmarks/benchmark_kimi_k31_dsa_sparse_fwd.py --quick --out-dir /tmp/dsa_bench
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.dsa_sparse_fwd import (
    DSADecodeBuffers,
    cuda_dsa_fwd_ext_available,
    pad_q_cuda,
)
from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_FWD_SM90_PROFILE,
    DSA_SPARSE_FWD_SM100_PROFILE,
    DSASparseAttnContract,
)
from rl_engine.kernels.ops.cuda.attention.flashmla import FlashMlaUnavailable, require_flashmla
from rl_engine.ops.attention.dsa_sparse_fwd import (
    dsa_sparse_attention_fwd,
    dsa_sparse_attention_paged_fwd,
)

# Optional shared roofline helper if present on the target branch (PR #932/#935).
try:
    from benchmarks.common import roofline as _shared_roofline  # type: ignore[import-not-found]
except ImportError:
    _shared_roofline = None


@dataclass(frozen=True)
class DeviceRooflineSpec:
    name: str
    bf16_tflops: float
    hbm_gbps: float


def _detect_roofline_spec(device: torch.device) -> DeviceRooflineSpec:
    if _shared_roofline is not None and hasattr(_shared_roofline, "detect_gpu_spec"):
        try:
            spec = _shared_roofline.detect_gpu_spec(device)
            return DeviceRooflineSpec(
                name=str(getattr(spec, "name", torch.cuda.get_device_name(device))),
                bf16_tflops=float(getattr(spec, "bf16_tflops", 989.0)),
                hbm_gbps=float(getattr(spec, "hbm_gbps", 3350.0)),
            )
        except Exception:
            pass
    name = torch.cuda.get_device_name(device)
    upper = name.upper()
    if "GB200" in upper:
        return DeviceRooflineSpec(name=name, bf16_tflops=2500.0, hbm_gbps=8000.0)
    if "B200" in upper:
        return DeviceRooflineSpec(name=name, bf16_tflops=2250.0, hbm_gbps=8000.0)
    if "B100" in upper:
        return DeviceRooflineSpec(name=name, bf16_tflops=1750.0, hbm_gbps=8000.0)
    if "H200" in upper:
        return DeviceRooflineSpec(name=name, bf16_tflops=989.0, hbm_gbps=4800.0)
    if "H100" in upper and "PCI" in upper:
        return DeviceRooflineSpec(name=name, bf16_tflops=756.0, hbm_gbps=2039.0)
    return DeviceRooflineSpec(name=name, bf16_tflops=989.0, hbm_gbps=3350.0)


def _active_flashmla_target(device: torch.device) -> tuple[Any, Any, str, str, str]:
    fm, cap = require_flashmla(device, supported_majors=(9, 10))
    if cap.device_capability[0] == 10:
        return fm, cap, DSA_SPARSE_FWD_SM100_PROFILE, "flashmla_sm100", "SM100"
    return fm, cap, DSA_SPARSE_FWD_SM90_PROFILE, "flashmla_sm90", "SM90"


def _flops_and_bytes(
    *,
    t_q: int,
    h: int,
    k_eff: float,
    unique_kv_rows: int,
    d_qk: int = 576,
    d_v: int = 512,
) -> tuple[float, float]:
    """Compute exact absorbed sparse MLA FLOPs and compulsory HBM bytes."""
    flops = 2.0 * t_q * h * k_eff * (d_qk + d_v)  # 2176 * T_q * H * K_eff
    bytes_q = t_q * h * d_qk * 2.0
    bytes_kv = unique_kv_rows * d_qk * 2.0
    bytes_idx = t_q * k_eff * 4.0
    bytes_out = t_q * h * d_v * 2.0
    bytes_lse = t_q * h * 4.0
    return flops, bytes_q + bytes_kv + bytes_idx + bytes_out + bytes_lse


def _roofline_metrics(
    ms: float,
    flops: float,
    compulsory_bytes: float,
    spec: DeviceRooflineSpec,
) -> dict[str, float]:
    sec = max(ms * 1e-3, 1e-12)
    achieved_tflops = (flops / sec) / 1e12
    achieved_gbps = (compulsory_bytes / sec) / 1e9
    t_compute_ms = (flops / (spec.bf16_tflops * 1e12)) * 1e3
    t_mem_ms = (compulsory_bytes / (spec.hbm_gbps * 1e9)) * 1e3
    sol_ms = max(t_compute_ms, t_mem_ms)
    return {
        "achieved_tflops": round(achieved_tflops, 3),
        "achieved_hbm_gbps": round(achieved_gbps, 2),
        "arithmetic_intensity": round(flops / max(compulsory_bytes, 1.0), 3),
        "sol_compute_ms": round(t_compute_ms, 5),
        "sol_memory_ms": round(t_mem_ms, 5),
        "sol_ms": round(sol_ms, 5),
        "pct_sol": round(100.0 * sol_ms / max(ms, 1e-12), 2),
    }


def _bit_diff_stats(a: Tensor, b: Tensor) -> dict[str, Any]:
    view_dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    va = a.contiguous().view(view_dtype)
    vb = b.contiguous().view(view_dtype)
    diffs = va != vb
    n_diff = int(diffs.sum().item())
    total = int(a.numel())
    max_abs = float((a.float() - b.float()).abs().max().item()) if total > 0 else 0.0
    return {
        "bit_diffs": n_diff,
        "mismatch_rate": float(n_diff / max(total, 1)),
        "max_abs": max_abs,
    }


def _select_rank_order_topk(
    t_q: int,
    s_kv: int,
    top_k: int,
    gen: torch.Generator,
    device: torch.device,
) -> Tensor:
    """Produce realistic rank-order causal sparse indices using stable_topk if available."""
    logits = torch.randn((t_q, s_kv), generator=gen, device=device, dtype=torch.float32)
    row_starts = torch.zeros((t_q,), dtype=torch.int32, device=device)
    # Causal window ending at s_kv - t_q + r + 1 so prefill lengths span up to s_kv.
    base = s_kv - t_q
    row_ends = torch.arange(base + 1, s_kv + 1, dtype=torch.int32, device=device)
    try:
        from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

        return stable_topk_per_row_cuda(logits, row_starts, row_ends, top_k=top_k)
    except Exception:
        # Fallback: exact per-row topk descending on GPU (still produces unsorted logical order).
        k_eff = min(top_k, s_kv)
        out = torch.full((t_q, top_k), -1, dtype=torch.int32, device=device)
        col = torch.arange(s_kv, device=device)[None, :]
        masked = logits.masked_fill(col >= row_ends[:, None], float("-inf"))
        vals, idx = torch.topk(masked, k=k_eff, dim=-1, largest=True, sorted=True)
        valid = torch.isfinite(vals)
        out[:, :k_eff] = torch.where(valid, idx.to(torch.int32), -1)
        return out


def _make_shuffled_paged_kv(
    kv_packed: Tensor,
    block_size: int,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Pack a single sequence [S_kv, 1, D] into a shuffled paged KV cache [num_blocks, BS, 1, D]."""
    s_kv, _, d_qk = kv_packed.shape
    num_blocks = (s_kv + block_size - 1) // block_size
    total_blocks = num_blocks + 8  # Extra spare blocks to ensure non-trivial shuffling.
    device = kv_packed.device
    kv_cache = torch.randn(
        (total_blocks, block_size, 1, d_qk),
        generator=gen,
        device=device,
        dtype=kv_packed.dtype,
    )
    perm = torch.randperm(total_blocks, generator=gen, device=device)[:num_blocks].to(torch.int32)
    for lb in range(num_blocks):
        pb = int(perm[lb].item())
        lo = lb * block_size
        hi = min(lo + block_size, s_kv)
        kv_cache[pb, : hi - lo] = kv_packed[lo:hi]
    return kv_cache.contiguous(), perm.unsqueeze(0).contiguous()


def run_ablation(
    device: torch.device,
    seq_lens: list[int],
    seed: int = 2026,
) -> list[dict[str, Any]]:
    fm, _, profile, impl, _ = _active_flashmla_target(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)
    rows: list[dict[str, Any]] = []

    for seq_len in seq_lens:
        q = (
            torch.randn((seq_len, 96, 576), generator=gen, device=device, dtype=torch.bfloat16)
            * 0.2
        )
        kv = (
            torch.randn((seq_len, 1, 576), generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        )
        raw_indices = _select_rank_order_topk(seq_len, seq_len, 2048, gen, device)

        # 1. Strict packed
        out_packed, lse_packed, aux_packed = dsa_sparse_attention_fwd(
            q, kv, raw_indices, contract=contract, impl=impl, return_aux=True
        )

        # 2. Strict flat paged zero-copy (shuffled block_table, block_size=64)
        kv_cache, block_table = _make_shuffled_paged_kv(kv, block_size=64, gen=gen)
        token_req = torch.zeros((seq_len,), dtype=torch.int32, device=device)
        seq_lens_t = torch.tensor([seq_len], dtype=torch.int32, device=device)
        out_zc, lse_zc = dsa_sparse_attention_paged_fwd(
            q,
            kv_cache,
            block_table,
            token_req,
            raw_indices,
            contract=contract,
            seq_lens=seq_lens_t,
            gather_mode="zero_copy",
            impl=impl,
        )

        # 3. Strict explicit gather on a 128-query tail slice (keeps workspace bounded for large T)
        sl = slice(max(0, seq_len - 128), seq_len)
        out_eg, lse_eg = dsa_sparse_attention_paged_fwd(
            q[sl],
            kv_cache,
            block_table,
            token_req[sl],
            raw_indices[sl],
            contract=contract,
            seq_lens=seq_lens_t,
            gather_mode="explicit_gather",
            impl=impl,
        )

        # 4. Uncanonicalized rank-order raw FlashMLA (no ascending logical sort)
        q_pad = pad_q_cuda(q, contract.padded_heads)
        raw_out_pad, _, raw_lse_pad = fm.flash_mla_sparse_fwd(
            q_pad,
            kv,
            raw_indices.unsqueeze(1).contiguous(),
            contract.resolved_softmax_scale,
            contract.d_v,
            None,
            aux_packed.topk_lengths,
        )
        raw_out = raw_out_pad[:, :96, :]
        raw_lse = raw_lse_pad[:, :96]

        # 5. FP32 explicit-gather reference on last 64 tokens (real sparse >2048 keys)
        ref_sl = slice(max(0, seq_len - 64), seq_len)
        ref_out, ref_lse = dsa_sparse_attention_fwd(
            q[ref_sl],
            kv,
            raw_indices[ref_sl],
            contract=contract,
            impl="reference_fp32",
        )
        out_err = (out_packed[ref_sl].float() - ref_out.float()).abs()
        lse_err = (lse_packed[ref_sl] - ref_lse).abs()

        rows.append(
            {
                "seq_len": seq_len,
                "num_heads": 96,
                "top_k": 2048,
                "packed_vs_zero_copy_paged": {
                    "out": _bit_diff_stats(out_packed, out_zc),
                    "lse": _bit_diff_stats(lse_packed, lse_zc),
                },
                "packed_vs_explicit_gather_tail128": {
                    "out": _bit_diff_stats(out_packed[sl], out_eg),
                    "lse": _bit_diff_stats(lse_packed[sl], lse_eg),
                },
                "strict_vs_uncanonicalized_rank_order": {
                    "out": _bit_diff_stats(out_packed, raw_out),
                    "lse": _bit_diff_stats(lse_packed, raw_lse),
                },
                "strict_vs_fp32_ref_tail64": {
                    "out_max_abs": float(out_err.max().item()),
                    "out_mean_abs": float(out_err.mean().item()),
                    "lse_max_abs": float(lse_err.max().item()),
                },
            }
        )
    return rows


def _time_cuda_graph(fn: Callable[[], Any], *, warmup: int = 5, iters: int = 50) -> float:
    """Capture ``fn`` inside a CUDA graph (after warmup) and return mean replay time in ms."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


def _eager_pytorch_baseline(q: Tensor, kv_flat: Tensor, indices: Tensor, scale: float) -> Tensor:
    idx = indices.clamp(min=0).long()
    valid = indices >= 0
    k_sel = kv_flat[idx]  # [T, K, 576]
    v_sel = k_sel[..., :512]
    logits = torch.bmm(q.float(), k_sel.float().transpose(1, 2)) * scale
    logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.bmm(probs, v_sel.float()).to(q.dtype)


def run_decode_benchmarks(
    device: torch.device,
    spec: DeviceRooflineSpec,
    *,
    batches: list[int],
    contexts: list[int],
    heads_list: list[int],
    seed: int = 2026,
) -> list[dict[str, Any]]:
    fm, _, profile, impl, _ = _active_flashmla_target(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    block_size = 64
    records: list[dict[str, Any]] = []

    for h in heads_list:
        contract = DSASparseAttnContract(num_heads=h, profile=profile)
        for ctx in contexts:
            blocks_per_req = (ctx + block_size - 1) // block_size
            for b in batches:
                # Cap total KV cache allocation to keep multi-request 131K benches within H100 80GB.
                total_blocks = b * blocks_per_req
                kv_bytes = total_blocks * block_size * 576 * 2
                if kv_bytes > 28 * (1024**3):
                    # Reuse a shared physical block pool with distinct shuffled block_tables.
                    pool_blocks = max(blocks_per_req, 4096)
                else:
                    pool_blocks = total_blocks

                kv_cache = torch.randn(
                    (pool_blocks, block_size, 1, 576),
                    generator=gen,
                    device=device,
                    dtype=torch.bfloat16,
                )
                block_table = torch.randint(
                    0,
                    pool_blocks,
                    (b, blocks_per_req),
                    generator=gen,
                    device=device,
                    dtype=torch.int32,
                )
                token_req = torch.arange(b, dtype=torch.int32, device=device)
                seq_lens_t = torch.full((b,), ctx, dtype=torch.int32, device=device)
                q = torch.randn((b, h, 576), generator=gen, device=device, dtype=torch.bfloat16)

                # Unsorted unique logical indices in [0, ctx)
                k_eff = min(2048, ctx)
                local_indices = torch.full((b, 2048), -1, dtype=torch.int32, device=device)
                for r in range(b):
                    local_indices[r, :k_eff] = torch.randperm(ctx, generator=gen, device=device)[
                        :k_eff
                    ].to(torch.int32)

                buf_zc = DSADecodeBuffers.allocate(
                    max_tokens=b, contract=contract, device=device, include_workspace=False
                )
                ms_zc = _time_cuda_graph(
                    lambda: dsa_sparse_attention_paged_fwd(
                        q,
                        kv_cache,
                        block_table,
                        token_req,
                        local_indices,
                        contract=contract,
                        seq_lens=seq_lens_t,
                        gather_mode="zero_copy",
                        impl=impl,
                        check_indices=False,
                        buffers=buf_zc,
                    )
                )

                # Raw FlashMLA baseline (pre-canonicalized slots + pre-padded Q)
                _, _, aux_once = dsa_sparse_attention_paged_fwd(
                    q,
                    kv_cache,
                    block_table,
                    token_req,
                    local_indices,
                    contract=contract,
                    seq_lens=seq_lens_t,
                    gather_mode="zero_copy",
                    impl=impl,
                    check_indices=False,
                    return_aux=True,
                )
                q_pad = pad_q_cuda(q, contract.padded_heads)
                flat_kv = kv_cache.view(-1, 1, 576)
                ms_raw = _time_cuda_graph(
                    lambda: fm.flash_mla_sparse_fwd(
                        q_pad,
                        flat_kv,
                        aux_once.canonical_indices,
                        contract.resolved_softmax_scale,
                        contract.d_v,
                        None,
                        aux_once.topk_lengths,
                    )
                )

                ms_eg: float | None = None
                if b <= 64:
                    buf_eg = DSADecodeBuffers.allocate(
                        max_tokens=b, contract=contract, device=device, include_workspace=True
                    )
                    ms_eg = _time_cuda_graph(
                        lambda: dsa_sparse_attention_paged_fwd(
                            q,
                            kv_cache,
                            block_table,
                            token_req,
                            local_indices,
                            contract=contract,
                            seq_lens=seq_lens_t,
                            gather_mode="explicit_gather",
                            impl=impl,
                            check_indices=False,
                            buffers=buf_eg,
                        )
                    )

                ms_eager: float | None = None
                if b <= 16 and h == 96 and ctx <= 8192:
                    flat_kv2 = flat_kv[:, 0, :]
                    ms_eager = _time_cuda_graph(
                        lambda: _eager_pytorch_baseline(
                            q,
                            flat_kv2,
                            aux_once.canonical_indices[:, 0, :],
                            contract.resolved_softmax_scale,
                        ),
                        warmup=3,
                        iters=20,
                    )

                flops, comp_bytes = _flops_and_bytes(
                    t_q=b, h=h, k_eff=float(k_eff), unique_kv_rows=b * k_eff
                )
                records.append(
                    {
                        "mode": "decode",
                        "batch": b,
                        "ctx": ctx,
                        "num_heads": h,
                        "k_eff": k_eff,
                        "strict_zero_copy_ms": round(ms_zc, 4),
                        "raw_flashmla_ms": round(ms_raw, 4),
                        "overhead_vs_raw": round(ms_zc / max(ms_raw, 1e-9), 4),
                        "strict_explicit_gather_ms": None if ms_eg is None else round(ms_eg, 4),
                        "eager_pytorch_ms": None if ms_eager is None else round(ms_eager, 4),
                        "roofline": _roofline_metrics(ms_zc, flops, comp_bytes, spec),
                    }
                )
    return records


def run_prefill_benchmarks(
    device: torch.device,
    spec: DeviceRooflineSpec,
    *,
    lengths: list[int],
    seed: int = 2026,
) -> list[dict[str, Any]]:
    fm, _, profile, impl, _ = _active_flashmla_target(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    contract = DSASparseAttnContract(num_heads=96, profile=profile)
    records: list[dict[str, Any]] = []

    for t_q in lengths:
        q = torch.randn((t_q, 96, 576), generator=gen, device=device, dtype=torch.bfloat16)
        kv = torch.randn((t_q, 1, 576), generator=gen, device=device, dtype=torch.bfloat16)
        raw_indices = _select_rank_order_topk(t_q, t_q, 2048, gen, device)
        buf = DSADecodeBuffers.allocate(
            max_tokens=t_q, contract=contract, device=device, include_workspace=False
        )
        ms_strict = _time_cuda_graph(
            lambda: dsa_sparse_attention_fwd(
                q,
                kv,
                raw_indices,
                contract=contract,
                impl=impl,
                check_indices=False,
                buffers=buf,
            )
        )
        _, _, aux_once = dsa_sparse_attention_fwd(
            q,
            kv,
            raw_indices,
            contract=contract,
            impl=impl,
            check_indices=False,
            return_aux=True,
        )
        q_pad = pad_q_cuda(q, contract.padded_heads)
        ms_raw = _time_cuda_graph(
            lambda: fm.flash_mla_sparse_fwd(
                q_pad,
                kv,
                aux_once.canonical_indices,
                contract.resolved_softmax_scale,
                contract.d_v,
                None,
                aux_once.topk_lengths,
            )
        )

        k_eff = float(aux_once.topk_lengths.float().mean().item())
        flops, comp_bytes = _flops_and_bytes(t_q=t_q, h=96, k_eff=k_eff, unique_kv_rows=t_q)
        records.append(
            {
                "mode": "prefill",
                "seq_len": t_q,
                "num_heads": 96,
                "mean_k_eff": round(k_eff, 2),
                "strict_packed_ms": round(ms_strict, 4),
                "raw_flashmla_ms": round(ms_raw, 4),
                "overhead_vs_raw": round(ms_strict / max(ms_raw, 1e-9), 4),
                "roofline": _roofline_metrics(ms_strict, flops, comp_bytes, spec),
            }
        )
    return records


def _try_write_plots(
    out_dir: Path,
    spec: DeviceRooflineSpec,
    decode_rows: list[dict[str, Any]],
    prefill_rows: list[dict[str, Any]],
    arch_tag: str = "SM90",
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    written: list[str] = []
    # Prefill latency comparison plot
    if prefill_rows:
        xs = [r["seq_len"] for r in prefill_rows]
        ys_strict = [r["strict_packed_ms"] for r in prefill_rows]
        ys_raw = [r["raw_flashmla_ms"] for r in prefill_rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(xs, ys_strict, marker="o", label=f"Strict DSA Fwd ({arch_tag})")
        ax.plot(xs, ys_raw, marker="s", linestyle="--", label="Raw FlashMLA Baseline")
        ax.set_xlabel("Sequence Length T")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Kimi-K3.1 DSA Sparse Forward Prefill Latency (H=96, K=2048)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        p = out_dir / "prefill_latency.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        written.append(p.name)

    # Decode overhead plot at H=96
    dec96 = [r for r in decode_rows if r["num_heads"] == 96]
    if dec96:
        ctxs = sorted({r["ctx"] for r in dec96})
        fig, ax = plt.subplots(figsize=(7, 4))
        for ctx in ctxs:
            sub = sorted([r for r in dec96 if r["ctx"] == ctx], key=lambda x: x["batch"])
            ax.plot(
                [r["batch"] for r in sub],
                [r["strict_zero_copy_ms"] for r in sub],
                marker="o",
                label=f"ctx={ctx}",
            )
        ax.set_xlabel("Decode Batch Size B")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Kimi-K3.1 DSA Zero-Copy Paged Decode Latency (H=96, K=2048)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        p = out_dir / "decode_latency.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        written.append(p.name)

    # Analytical roofline plot (log-log)
    if prefill_rows or decode_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ridge = (spec.bf16_tflops * 1e3) / max(spec.hbm_gbps, 1.0)
        ai_grid = [1.0, 4.0, 16.0, 64.0, ridge, 1000.0, 4000.0]
        ai_grid = sorted(set(ai_grid))
        roof = [min(spec.bf16_tflops, (ai * spec.hbm_gbps) / 1e3) for ai in ai_grid]
        ax.loglog(ai_grid, roof, color="black", linewidth=2.0, label=f"{spec.name} Roofline")
        ax.axvline(
            ridge, color="gray", linestyle=":", linewidth=1.0, label=f"Ridge ({ridge:.0f} F/B)"
        )
        if prefill_rows:
            ax.scatter(
                [r["roofline"]["arithmetic_intensity"] for r in prefill_rows],
                [r["roofline"]["achieved_tflops"] for r in prefill_rows],
                marker="o",
                s=55,
                label="Prefill (H=96, packed)",
                zorder=4,
            )
        if decode_rows:
            for h, marker in ((96, "^"), (48, "s"), (24, "D"), (12, "v")):
                sub = [r for r in decode_rows if r["num_heads"] == h and r["batch"] >= 32]
                if sub:
                    ax.scatter(
                        [r["roofline"]["arithmetic_intensity"] for r in sub],
                        [r["roofline"]["achieved_tflops"] for r in sub],
                        marker=marker,
                        s=40,
                        alpha=0.8,
                        label=f"Decode zero-copy H={h} (B>=32)",
                        zorder=3,
                    )
        ax.set_xlabel("Arithmetic Intensity (FLOPs / compulsory HBM byte)")
        ax.set_ylabel("Achieved Throughput (BF16 TFLOP/s)")
        ax.set_title(f"Kimi-K3.1 DSA Sparse Forward Roofline — {spec.name}")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
        p = out_dir / "roofline.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        written.append(p.name)
    return written


def _format_summary_md(
    spec: DeviceRooflineSpec,
    flashmla_version: str,
    ablation: list[dict[str, Any]],
    decode: list[dict[str, Any]],
    prefill: list[dict[str, Any]],
    plots: list[str],
    arch_tag: str = "SM90",
    profile: str = DSA_SPARSE_FWD_SM90_PROFILE,
) -> str:
    lines = [
        f"# Kimi-K3.1 DSA Sparse Attention Forward — {arch_tag} Validation & Benchmark Summary",
        "",
        (
            f"- **GPU**: {spec.name} ({spec.bf16_tflops:.0f} BF16 TFLOP/s, "
            f"{spec.hbm_gbps:.0f} GB/s HBM)"
        ),
        f"- **Profile**: `{profile}`",
        f"- **FlashMLA**: `{flashmla_version}`",
        "",
        "## Part A: Controlled Mismatch Ablation (H=96, K=2048, d_qk=576, d_v=512)",
        "",
        (
            "| T | Packed vs Zero-Copy Paged (out/lse bit diffs) "
            "| Packed vs Explicit Gather (out/lse bit diffs) "
            "| Strict vs Uncanonicalized Rank-Order (out diff rate / max abs) "
            "| Strict vs FP32 Ref (out / lse max abs) |"
        ),
        "| ---: | :---: | :---: | :---: | :---: |",
    ]
    for row in ablation:
        zc = row["packed_vs_zero_copy_paged"]
        eg = row["packed_vs_explicit_gather_tail128"]
        unc = row["strict_vs_uncanonicalized_rank_order"]
        ref = row["strict_vs_fp32_ref_tail64"]
        lines.append(
            f"| {row['seq_len']} | {zc['out']['bit_diffs']} / {zc['lse']['bit_diffs']} "
            f"| {eg['out']['bit_diffs']} / {eg['lse']['bit_diffs']} "
            f"| {unc['out']['mismatch_rate']:.4%} / {unc['out']['max_abs']:.3e} "
            f"| {ref['out_max_abs']:.3e} / {ref['lse_max_abs']:.3e} |"
        )

    lines += [
        "",
        "## Part B: Prefill CUDA-Graph Latency & Roofline (H=96, K=2048)",
        "",
        "| T | Strict Packed (ms) | Raw FlashMLA (ms) | Overhead | TFLOP/s | % SOL |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in prefill:
        rf = r["roofline"]
        lines.append(
            f"| {r['seq_len']} | {r['strict_packed_ms']:.4f} | {r['raw_flashmla_ms']:.4f} "
            f"| {r['overhead_vs_raw']:.3f}x | {rf['achieved_tflops']:.1f} | {rf['pct_sol']:.1f}% |"
        )

    lines += [
        "",
        "## Part C: Decode CUDA-Graph Latency & Roofline (Zero-Copy Paged)",
        "",
        (
            "| H | ctx | B | Zero-Copy (ms) | Explicit Gather (ms) "
            "| Raw FlashMLA (ms) | Overhead | GB/s | % SOL |"
        ),
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in decode:
        rf = r["roofline"]
        eg_val = r["strict_explicit_gather_ms"]
        eg_str = "-" if eg_val is None else f"{eg_val:.4f}"
        lines.append(
            f"| {r['num_heads']} | {r['ctx']} | {r['batch']} | {r['strict_zero_copy_ms']:.4f} "
            f"| {eg_str} | {r['raw_flashmla_ms']:.4f} | {r['overhead_vs_raw']:.3f}x "
            f"| {rf['achieved_hbm_gbps']:.1f} | {rf['pct_sol']:.1f}% |"
        )

    if plots:
        lines += ["", "## Plots", ""] + [f"- `{name}`" for name in plots]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="Target SM90/SM100 CUDA device")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/assets/validation/kimi-k31-dsa-sparse-fwd"),
        help="Output directory for JSON, Markdown, and optional PNGs",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run reduced shape grid for smoke testing"
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    try:
        _, cap, profile, _, arch_tag = _active_flashmla_target(device)
    except FlashMlaUnavailable as exc:
        print(f"UNAVAILABLE: {exc}", file=sys.stderr)
        return 2
    if not cuda_dsa_fwd_ext_available():
        print(
            "UNAVAILABLE: rl_engine._C lacks kimi_k31_dsa_* kernels; rebuild extension.",
            file=sys.stderr,
        )
        return 2

    spec = _detect_roofline_spec(device)
    ablation_ts = [2500, 4096] if args.quick else [2500, 4096, 8192]
    decode_batches = [1, 8, 32] if args.quick else [1, 8, 32, 64, 128]
    decode_ctxs = [2048, 8192] if args.quick else [2048, 8192, 32768, 131072]
    decode_heads = [96, 12] if args.quick else [96, 48, 24, 12]
    prefill_ts = [512, 2048, 4096] if args.quick else [512, 2048, 4096, 8192, 16384]

    ablation = run_ablation(device, ablation_ts, seed=args.seed)
    decode = run_decode_benchmarks(
        device,
        spec,
        batches=decode_batches,
        contexts=decode_ctxs,
        heads_list=decode_heads,
        seed=args.seed + 1,
    )
    prefill = run_prefill_benchmarks(device, spec, lengths=prefill_ts, seed=args.seed + 2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ablation_payload = {
        "gpu": asdict(spec),
        "profile": profile,
        "flashmla_version": cap.version,
        "ablation": ablation,
    }
    (args.out_dir / "ablation.json").write_text(
        json.dumps(ablation_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "perf.json").write_text(
        json.dumps(
            {
                "gpu": asdict(spec),
                "profile": profile,
                "flashmla_version": cap.version,
                "prefill": prefill,
                "decode": decode,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plots = _try_write_plots(args.out_dir, spec, decode, prefill, arch_tag=arch_tag)
    summary = _format_summary_md(
        spec,
        cap.version,
        ablation,
        decode,
        prefill,
        plots,
        arch_tag=arch_tag,
        profile=profile,
    )
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
