#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Standalone SM90/SM100 FlashMLA batch-invariance probe for Kimi-K3.1 DSA (RFC #924 Item 17).

Qualifies pinned ``flash_mla_sparse_fwd`` on Hopper SM90 or Blackwell SM100 (B100/B200) at the
exact Kimi-K3.1-Pro absorbed DSA geometry (``d_qk=576``, ``d_v=512``, ``top_k=2048``,
``scale=192**-0.5``, ``attn_sink=None``, ``H in (12, 24, 48, 96)``) by verifying raw bit equality
(``int16`` for BF16 ``out``, ``int32`` for FP32 ``lse``) across:
  1. Run-to-run repeatability
  2. Query-slice / singleton / reversed-query batch invariance
  3. KV buffer base-offset shift invariance (with NaN sentinel prefix)
  4. ``topk_length`` vs ``-1`` padding equivalence + unselected-KV NaN isolation
  5. TP head-sharding invariance (``H=96`` sliced vs direct ``H=48/24/12``)
  6. Empty query row (``n_valid=0``) convention (``out=0``, ``lse=+inf``, ``max_logits=-inf``)
  7. Positive control: unsorted index permutation changes raw FlashMLA bits, while ascending
     canonicalization restores exact bit equality.
  8. (SM100 only) Positive control: ``head64`` (``B_TOPK=64``) diverges from ``head128``
     (``B_TOPK=128``), justifying unified ``H_pad=128`` for full ``TP=1..16`` bit equality.

Usage:
    python scripts/probe_kimi_k31_flashmla_bi.py --output flashmla_bi_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_sparse_attn import (
    DSA_SPARSE_FWD_SM90_PROFILE,
    DSA_SPARSE_FWD_SM100_PROFILE,
    DSA_SPARSE_INDEX_ALIGN,
    align_topk_width,
    padded_head_count,
)
from rl_engine.kernels.ops.cuda.attention.flashmla import FlashMlaUnavailable, require_flashmla

D_QK = 576
D_V = 512
TOP_K = 2048
SCALE = 192.0**-0.5


def _bit_diff_count(a: Tensor, b: Tensor) -> int:
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"mismatch: {(a.shape, a.dtype)} vs {(b.shape, b.dtype)}")
    view_dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    va = a.contiguous().view(view_dtype)
    vb = b.contiguous().view(view_dtype)
    return int((va != vb).sum().item())


def _pad_q(q: Tensor, h_pad: int) -> Tensor:
    t_q, h, d = q.shape
    if h == h_pad:
        return q.contiguous()
    out = torch.zeros((t_q, h_pad, d), dtype=q.dtype, device=q.device)
    out[:, :h, :] = q
    return out


def _run_raw_flashmla(
    fm: Any,
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    topk_length: Tensor | None,
    *,
    profile: str = DSA_SPARSE_FWD_SM90_PROFILE,
    h_pad_override: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    h = q.shape[1]
    h_pad = padded_head_count(h, profile=profile) if h_pad_override is None else h_pad_override
    q_pad = _pad_q(q, h_pad)
    out_pad, max_pad, lse_pad = fm.flash_mla_sparse_fwd(
        q_pad, kv, indices, SCALE, D_V, None, topk_length
    )
    return out_pad[:, :h, :], max_pad[:, :h], lse_pad[:, :h]


def _make_canonical_indices(
    t_q: int,
    s_kv: int,
    lengths: list[int],
    gen: torch.Generator,
    device: torch.device,
    *,
    width: int = TOP_K,
) -> tuple[Tensor, Tensor]:
    k_pad = align_topk_width(width, DSA_SPARSE_INDEX_ALIGN)
    idx = torch.full((t_q, 1, k_pad), -1, dtype=torch.int32, device=device)
    for r, n_val in enumerate(lengths):
        if n_val == 0:
            continue
        perm = torch.randperm(s_kv, generator=gen, device=device)[:n_val]
        idx[r, 0, :n_val] = perm.sort().values.to(torch.int32)
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    return idx, lens


def run_probe(device: torch.device, seed: int = 2026) -> dict[str, Any]:
    fm, cap = require_flashmla(device, supported_majors=(9, 10))
    profile = (
        DSA_SPARSE_FWD_SM100_PROFILE
        if cap.device_capability[0] == 10
        else DSA_SPARSE_FWD_SM90_PROFILE
    )
    gen = torch.Generator(device=device).manual_seed(seed)

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device),
        "device_capability": list(cap.device_capability),
        "profile": profile,
        "flashmla_version": cap.version,
        "flashmla_pinned": cap.pinned,
        "geometry": {"d_qk": D_QK, "d_v": D_V, "top_k": TOP_K, "scale": SCALE},
        "checks": {},
    }

    all_passed = True

    def record(name: str, passed: bool, details: dict[str, Any]) -> None:
        nonlocal all_passed
        all_passed = all_passed and passed
        results["checks"][name] = {"passed": passed, **details}

    # 1. Run-to-run repeatability across all Kimi-K3.1 TP head counts.
    s_kv = 4096
    kv = torch.randn((s_kv, 1, D_QK), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    t_q = 16
    lengths = [1, 63, 64, 65, 127, 128, 129, 255, 512, 1000, 1024, 1500, 2047, 2048, 0, 777]
    idx, lens = _make_canonical_indices(t_q, s_kv, lengths, gen, device)

    repeat_details: dict[str, Any] = {}
    repeat_ok = True
    for h in (12, 24, 48, 96):
        q = torch.randn((t_q, h, D_QK), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        ref_out, _, ref_lse = _run_raw_flashmla(fm, q, kv, idx, lens, profile=profile)
        max_out_diff = 0
        max_lse_diff = 0
        for _ in range(4):
            o, _, lse = _run_raw_flashmla(fm, q, kv, idx, lens, profile=profile)
            max_out_diff = max(max_out_diff, _bit_diff_count(ref_out, o))
            max_lse_diff = max(max_lse_diff, _bit_diff_count(ref_lse, lse))
        ok = (max_out_diff == 0) and (max_lse_diff == 0)
        repeat_ok = repeat_ok and ok
        repeat_details[f"H={h}"] = {"out_bit_diffs": max_out_diff, "lse_bit_diffs": max_lse_diff}
    record("run_to_run_repeatability", repeat_ok, repeat_details)

    # 2. Query-slice / singleton / reversed-query batch invariance (H=96, 48, 24, 12).
    batch_details: dict[str, Any] = {}
    batch_ok = True
    for h in (96, 48, 24, 12):
        q = torch.randn((t_q, h, D_QK), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        full_out, _, full_lse = _run_raw_flashmla(fm, q, kv, idx, lens, profile=profile)
        out_diffs = 0
        lse_diffs = 0
        # Singleton queries vs full batch
        for r in range(t_q):
            so, _, sl = _run_raw_flashmla(
                fm, q[r : r + 1], kv, idx[r : r + 1], lens[r : r + 1], profile=profile
            )
            out_diffs += _bit_diff_count(full_out[r : r + 1], so)
            lse_diffs += _bit_diff_count(full_lse[r : r + 1], sl)
        # Reversed batch order
        rev = torch.arange(t_q - 1, -1, -1, device=device)
        ro, _, rl = _run_raw_flashmla(fm, q[rev], kv, idx[rev], lens[rev], profile=profile)
        out_diffs += _bit_diff_count(full_out[rev], ro)
        lse_diffs += _bit_diff_count(full_lse[rev], rl)
        # Contiguous mid-slice
        mo, _, ml = _run_raw_flashmla(fm, q[3:11], kv, idx[3:11], lens[3:11], profile=profile)
        out_diffs += _bit_diff_count(full_out[3:11], mo)
        lse_diffs += _bit_diff_count(full_lse[3:11], ml)

        ok = (out_diffs == 0) and (lse_diffs == 0)
        batch_ok = batch_ok and ok
        batch_details[f"H={h}"] = {"out_bit_diffs": out_diffs, "lse_bit_diffs": lse_diffs}
    record("query_batch_and_slice_invariance", batch_ok, batch_details)

    # 3. KV buffer base-offset shift invariance with NaN-poisoned prefix.
    shift = 137
    nan_prefix = torch.full((shift, 1, D_QK), float("nan"), dtype=torch.bfloat16, device=device)
    kv_shifted = torch.cat([nan_prefix, kv], dim=0)
    idx_shifted = torch.where(idx >= 0, idx + shift, idx)
    q96 = torch.randn((t_q, 96, D_QK), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    base_out, _, base_lse = _run_raw_flashmla(fm, q96, kv, idx, lens, profile=profile)
    shift_out, _, shift_lse = _run_raw_flashmla(
        fm, q96, kv_shifted, idx_shifted, lens, profile=profile
    )
    od = _bit_diff_count(base_out, shift_out)
    ld = _bit_diff_count(base_lse, shift_lse)
    record(
        "kv_offset_shift_invariance",
        od == 0 and ld == 0,
        {"shift": shift, "out_bit_diffs": od, "lse_bit_diffs": ld},
    )

    # 4. topk_length vs -1 padding equivalence + unselected-KV NaN isolation.
    boundary_lens = [1, 63, 64, 65, 127, 128, 129, 513, 2047, 2048]
    q_b = (
        torch.randn(
            (len(boundary_lens), 96, D_QK), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    idx_b, lens_b = _make_canonical_indices(len(boundary_lens), s_kv, boundary_lens, gen, device)
    out_with_len, _, lse_with_len = _run_raw_flashmla(fm, q_b, kv, idx_b, lens_b, profile=profile)
    out_no_len, _, lse_no_len = _run_raw_flashmla(fm, q_b, kv, idx_b, None, profile=profile)
    od_len = _bit_diff_count(out_with_len, out_no_len)
    ld_len = _bit_diff_count(lse_with_len, lse_no_len)

    # Poison every unselected KV row for rows with varied lengths.
    nan_iso_out_diffs = 0
    nan_iso_lse_diffs = 0
    for r in (0, 3, 6, 8):
        kv_poison = torch.full_like(kv, float("nan"))
        valid_ids = idx_b[r, 0, : boundary_lens[r]].long()
        kv_poison[valid_ids] = kv[valid_ids]
        po, _, pl = _run_raw_flashmla(
            fm, q_b[r : r + 1], kv_poison, idx_b[r : r + 1], lens_b[r : r + 1], profile=profile
        )
        nan_iso_out_diffs += _bit_diff_count(out_with_len[r : r + 1], po)
        nan_iso_lse_diffs += _bit_diff_count(lse_with_len[r : r + 1], pl)
    record(
        "topk_length_and_nan_isolation",
        (od_len == 0 and ld_len == 0 and nan_iso_out_diffs == 0 and nan_iso_lse_diffs == 0),
        {
            "with_vs_without_topk_length_out_diffs": od_len,
            "with_vs_without_topk_length_lse_diffs": ld_len,
            "unselected_nan_out_diffs": nan_iso_out_diffs,
            "unselected_nan_lse_diffs": nan_iso_lse_diffs,
        },
    )

    # 5. TP head-sharding invariance: H=96 sliced vs direct H=48, 24, 12.
    tp_details: dict[str, Any] = {}
    tp_ok = True
    for tp in (2, 4, 8):
        h_local = 96 // tp
        out_diffs = 0
        lse_diffs = 0
        for rank in range(tp):
            lo = rank * h_local
            hi = lo + h_local
            so, _, sl = _run_raw_flashmla(
                fm, q96[:, lo:hi, :].contiguous(), kv, idx, lens, profile=profile
            )
            out_diffs += _bit_diff_count(base_out[:, lo:hi, :], so)
            lse_diffs += _bit_diff_count(base_lse[:, lo:hi], sl)
        ok = (out_diffs == 0) and (lse_diffs == 0)
        tp_ok = tp_ok and ok
        tp_details[f"TP={tp}_H={h_local}"] = {
            "out_bit_diffs": out_diffs,
            "lse_bit_diffs": lse_diffs,
        }
    record("tp_head_sharding_invariance", tp_ok, tp_details)

    # 6. Empty query row convention (n_valid = 0).
    idx_empty = torch.full((2, 1, TOP_K), -1, dtype=torch.int32, device=device)
    lens_empty = torch.zeros((2,), dtype=torch.int32, device=device)
    out_e, max_e, lse_e = _run_raw_flashmla(fm, q96[:2], kv, idx_empty, lens_empty, profile=profile)
    empty_ok = (
        bool((out_e == 0).all().item())
        and bool(torch.isposinf(lse_e).all().item())
        and bool(torch.isneginf(max_e).all().item())
    )
    record(
        "empty_row_convention",
        empty_ok,
        {
            "all_zero_out": bool((out_e == 0).all().item()),
            "all_posinf_lse": bool(torch.isposinf(lse_e).all().item()),
            "all_neginf_max_logits": bool(torch.isneginf(max_e).all().item()),
        },
    )

    # 7. Positive control: index permutation sensitivity vs canonical ascending restoration.
    idx_rev = idx.clone()
    for r, n_val in enumerate(lengths):
        if n_val > 1:
            idx_rev[r, 0, :n_val] = idx[r, 0, :n_val].flip(0)
    rev_out, _, rev_lse = _run_raw_flashmla(fm, q96, kv, idx_rev, lens, profile=profile)
    raw_perm_out_diffs = _bit_diff_count(base_out, rev_out)
    raw_perm_lse_diffs = _bit_diff_count(base_lse, rev_lse)

    # Re-canonicalize idx_rev back to ascending order and confirm 0 diffs.
    idx_recanon = torch.full_like(idx_rev, -1)
    for r, n_val in enumerate(lengths):
        if n_val > 0:
            idx_recanon[r, 0, :n_val] = idx_rev[r, 0, :n_val].sort().values
    rec_out, _, rec_lse = _run_raw_flashmla(fm, q96, kv, idx_recanon, lens, profile=profile)
    rec_out_diffs = _bit_diff_count(base_out, rec_out)
    rec_lse_diffs = _bit_diff_count(base_lse, rec_lse)
    perm_ok = (raw_perm_out_diffs > 0) and (rec_out_diffs == 0) and (rec_lse_diffs == 0)
    record(
        "index_permutation_positive_control",
        perm_ok,
        {
            "raw_reversed_out_bit_diffs": raw_perm_out_diffs,
            "raw_reversed_lse_bit_diffs": raw_perm_lse_diffs,
            "recanonicalized_out_bit_diffs": rec_out_diffs,
            "recanonicalized_lse_bit_diffs": rec_lse_diffs,
        },
    )

    # 8. SM100-specific positive control: head64 (B_TOPK=64) vs head128 (B_TOPK=128) divergence.
    if cap.device_capability[0] == 10:
        o48_h64, _, l48_h64 = _run_raw_flashmla(
            fm, q96[:, :48, :].contiguous(), kv, idx, lens, h_pad_override=64
        )
        o48_h128, _, l48_h128 = _run_raw_flashmla(
            fm, q96[:, :48, :].contiguous(), kv, idx, lens, h_pad_override=128
        )
        div_o = _bit_diff_count(base_out[:, :48, :], o48_h64)
        div_l = _bit_diff_count(base_lse[:, :48], l48_h64)
        uni_o = _bit_diff_count(base_out[:, :48, :], o48_h128)
        uni_l = _bit_diff_count(base_lse[:, :48], l48_h128)
        record(
            "sm100_head64_vs_head128_unification_control",
            (div_o > 0 and uni_o == 0 and uni_l == 0),
            {
                "head128_vs_head64_out_bit_diffs": div_o,
                "head128_vs_head64_lse_bit_diffs": div_l,
                "unified_head128_out_bit_diffs": uni_o,
                "unified_head128_lse_bit_diffs": uni_l,
            },
        )

    results["all_passed"] = all_passed
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="Target SM90/SM100 CUDA device")
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    try:
        device = torch.device(args.device)
        report = run_probe(device, seed=args.seed)
    except FlashMlaUnavailable as exc:
        print(f"SKIP/UNAVAILABLE: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")

    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
