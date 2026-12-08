# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-H100 TP-slicing probe for the SM90-only K3.1 strict kernels (RFC #924 item 31).

The strict gated MLA projections (#956) and the DSA indexer (#957) refuse every
device except SM90, so the B200 TP matrix runs a portable DSA cell instead. This
probe qualifies the TP placement of the strict SM90 kernels themselves on one
H100. Shards are computed one after another on the same device and combined
with ``software_fixed_tree``, the arithmetic of the IPC fixed-tree all-reduce;
the B200 matrix checks that equivalence (``collective_tree_check``).

Cells (TP 2/4/8, every rank):

* P1 ``gated_mla_qkv_proj`` with a heads-local contract and ``q_b``/``kv_b``
  row shards vs the TP1 heads slice (column-parallel; expected bitwise).
* P2 ``gated_mla_output_gate_proj`` with heads-local ``latent_out``/``g_proj``
  and an ``o_proj`` column shard: rank partials fixed-tree combined vs TP1.
  ``o_proj`` is fused into this op, so this measures whether its fixed-tile
  GEMM K order is prefix consistent with the TP slices. Reported, not assumed.
* P3 DSA indexer project + prefill scores, replicated: run-to-run and
  query-chunked vs whole (no TP dependence by placement).
* P4 ``det_gemm`` TMA kernel on sm_90a: row-parallel K slices + fixed tree vs
  TP1 (the same check the B200 matrix runs on sm_100a). TP1 uses canonical K
  chunking above K = 32768 (layer-0 dense ``down_proj``, K = 33792), where an
  unchunked call silently takes the naive kernel; ``P4_vs_unchunked_tp1``
  records that drift.
* P5 cuBLASLt no-split-K route (``det_gemm_linear`` with the startup contract):
  row-parallel slices vs full K, expected to drift without canonical chunking.

Usage::

    CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \\
        python benchmarks/kimi_k31_tp_sm90_probe.py --out probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_engine.validation.distributed import k31_tp_matrix as tpm  # noqa: E402

TP_SIZES = (2, 4, 8)


def _cmp(ref: torch.Tensor, got: torch.Tensor) -> dict:
    ref_f, got_f = ref.float(), got.float()
    mism = int((ref_f != got_f).sum())
    diff = (ref_f - got_f).abs()
    return {
        "elements": ref.numel(),
        "mismatched": mism,
        "max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
        "bitwise_equal": bool(torch.equal(ref, got)),
    }


def _ctx(tp: int, rank: int) -> tpm.TPContext:
    return tpm.TPContext(tp_size=tp, tp_rank=rank, group=object(), case=tpm.STRICT_CASE)


def probe_gated_mla(tokens: int, bank: tpm.WeightBank) -> dict:
    from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract
    from rl_engine.ops.attention.gated_mla import gated_mla_output_gate_proj, gated_mla_qkv_proj

    g = tpm.K31TPGeometry()
    p = "probe.layers.3.self_attn"
    qk = g.qk_nope_head_dim + g.qk_rope_head_dim
    kv_unit = g.qk_nope_head_dim + g.v_head_dim
    x = bank.full("probe.x", tokens, g.hidden, scale=0.5)
    q_a = bank.full(f"{p}.q_a_proj", g.q_lora_rank, g.hidden)
    q_norm = bank.full(f"{p}.q_a_norm", 1, g.q_lora_rank, scale=0.1).reshape(-1) + 1
    kv_a = bank.full(f"{p}.kv_a_proj", g.kv_lora_rank + g.qk_rope_head_dim, g.hidden)
    kv_norm = bank.full(f"{p}.kv_a_norm", 1, g.kv_lora_rank, scale=0.1).reshape(-1) + 1
    latent = bank.full("probe.latent_out", tokens * g.num_heads, g.kv_lora_rank, scale=0.5)
    latent = latent.view(tokens, g.num_heads, g.kv_lora_rank)

    def run(tp: int, rank: int):
        ctx = _ctx(tp, rank)
        heads = g.num_heads // tp
        contract = GatedMLAProjectionContract(num_attention_heads=heads)
        q_b = bank.rows(f"{p}.q_b_proj", g.num_heads * qk, g.q_lora_rank, ctx, unit=qk)
        kv_b = bank.rows(f"{p}.kv_b_proj", g.num_heads * kv_unit, g.kv_lora_rank, ctx, unit=kv_unit)
        g_proj = bank.rows(f"{p}.g_proj", g.attn_out_width, g.hidden, ctx, unit=g.v_head_dim)
        o_proj = bank.cols(f"{p}.o_proj", g.hidden, g.attn_out_width, ctx)
        with torch.no_grad():
            qkv = gated_mla_qkv_proj(x, q_a, q_norm, q_b, kv_a, kv_norm, kv_b, contract=contract)
            h0 = rank * heads
            out = gated_mla_output_gate_proj(
                x, latent[:, h0 : h0 + heads].contiguous(), kv_b, g_proj, o_proj, contract=contract
            )
        return qkv, out

    ref_qkv, ref_out = run(1, 0)
    cells = []
    for tp in TP_SIZES:
        heads = g.num_heads // tp
        partials, q_ok, rep_ok, detail = [], True, True, []
        for rank in range(tp):
            qkv, out = run(tp, rank)
            sl = slice(rank * heads, (rank + 1) * heads)
            c = _cmp(ref_qkv.q_absorbed[:, sl], qkv.q_absorbed)
            q_ok &= c["bitwise_equal"]
            rep_ok &= torch.equal(ref_qkv.q_lora, qkv.q_lora) and torch.equal(
                ref_qkv.kv_compressed, qkv.kv_compressed
            )
            detail.append(c)
            partials.append(out)
        combined = tpm.software_fixed_tree(partials)
        cells.append(
            {
                "tp": tp,
                "P1_q_absorbed_heads_bitwise": q_ok,
                "P1_replicated_q_lora_kv_bitwise": rep_ok,
                "P1_rank_detail": detail,
                "P2_output_gate_oproj_fixed_tree_vs_tp1": _cmp(ref_out, combined),
            }
        )
    return {"tokens": tokens, "cells": cells}


def probe_indexer(tokens: int, bank: tpm.WeightBank) -> dict:
    from rl_engine.ops.attention.dsa_indexer import (
        dsa_indexer_project,
        dsa_indexer_scores_prefill,
        dsa_indexer_weights_bf16,
    )

    g = tpm.K31TPGeometry()
    p = "probe.layers.3.self_attn.indexer"
    q_lora = bank.full("probe.q_lora", tokens, g.q_lora_rank, scale=0.5)
    hidden = bank.full("probe.x", tokens, g.hidden, scale=0.5)
    args = (
        q_lora,
        hidden,
        bank.full(f"{p}.wq_b", g.index_heads * g.index_head_dim, g.q_lora_rank),
        bank.full(f"{p}.wk", g.index_head_dim, g.hidden),
        bank.full(f"{p}.k_norm", 1, g.index_head_dim, scale=0.1).reshape(-1) + 1,
        bank.full(f"{p}.k_norm_bias", 1, g.index_head_dim, scale=0.1).reshape(-1),
        bank.full(f"{p}.weights_proj", g.index_heads, g.hidden),
    )
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=hidden.device)

    def scores(query_start: int = 0, rows: int | None = None):
        q, k, gate = dsa_indexer_project(*args)
        w = dsa_indexer_weights_bf16(gate)
        stop = tokens if rows is None else query_start + rows
        return dsa_indexer_scores_prefill(
            q[query_start:stop], k, w[query_start:stop], cu_seqlens=cu, query_start=query_start
        )

    a, b = scores(), scores()
    half = tokens // 2
    chunked = torch.cat((scores(0, half), scores(half, tokens - half)), dim=0)
    return {
        "tokens": tokens,
        "P3_run_to_run": _cmp(a, b),
        "P3_query_chunked_vs_whole": _cmp(a, chunked),
    }


def probe_det_gemm(tokens: int, bank: tpm.WeightBank) -> dict:
    from rl_engine.backends.extension import _C

    g = tpm.K31TPGeometry()
    out: dict[str, Any] = {"det_gemm_tma_compiled": bool(_C.det_gemm_sm90_compiled()), "cells": []}
    for name, k_size in g.row_parallel_k().items():
        x = bank.full(f"probe.{name}.x", tokens, k_size, scale=0.5)
        w = bank.full(f"probe.{name}.w", g.hidden, k_size)
        raw_ref = _C.det_gemm_fwd_rhs_transposed(x, w)
        ref = tpm.canonical_row_parallel_gemm(x, w, _C.det_gemm_fwd_rhs_transposed)
        cublas_ref = None
        if os.environ.get("CUBLASLT_WORKSPACE_SIZE") == "1":
            from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

            cublas_ref = det_gemm_linear(x, w)
        for tp in TP_SIZES:
            per = k_size // tp
            parts = [
                _C.det_gemm_fwd_rhs_transposed(
                    x[:, r * per : (r + 1) * per].contiguous(),
                    w[:, r * per : (r + 1) * per].contiguous(),
                )
                for r in range(tp)
            ]
            cell = {
                "op": name,
                "k": k_size,
                "tp": tp,
                "tp1_k_chunks": tpm.canonical_k_chunks(k_size),
            }
            combined = tpm.software_fixed_tree(parts)
            cell["P4_tma_tree"] = _cmp(ref, combined)
            cell["P4_vs_unchunked_tp1"] = _cmp(raw_ref, combined)
            if cublas_ref is not None:
                from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

                cparts = [
                    det_gemm_linear(
                        x[:, r * per : (r + 1) * per].contiguous(),
                        w[:, r * per : (r + 1) * per].contiguous(),
                    )
                    for r in range(tp)
                ]
                cell["P5_cublaslt_nosplitk"] = _cmp(cublas_ref, tpm.software_fixed_tree(cparts))
            out["cells"].append(cell)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument(
        "--det-gemm-only",
        action="store_true",
        help="run only P4 (the det_gemm TMA kernel also runs on sm_100a)",
    )
    args = ap.parse_args()
    if args.det_gemm_only:
        torch.backends.cuda.matmul.allow_tf32 = False
        report: dict[str, Any] = {
            "schema": "rlkernel.k31.tp_sm90_probe.v1",
            "gpu": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "det_gemm": probe_det_gemm(args.tokens, tpm.WeightBank()),
        }
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2)[:4000])
        return
    if torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("this probe qualifies the SM90-only kernels; run it on an H100 (cc 9.0)")
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = tpm.WeightBank()
    from rl_engine.backends.extension import _C

    report = {
        "schema": "rlkernel.k31.tp_sm90_probe.v1",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ext_file": Path(_C.__file__).name,
        "gated_mla": probe_gated_mla(args.tokens, bank),
        "indexer": probe_indexer(args.tokens, bank),
        "det_gemm": probe_det_gemm(args.tokens, bank),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:4000])


if __name__ == "__main__":
    main()
