# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 strict DSA sparse attention forward: consistency ablation + performance.

RFC #924 work item 17 (``dsa_sparse_attention_fwd``), K3.1 shapes: top-2048 selected keys out
of a longer single-sequence history, non-absorbed MLA (``Dq = 192``, ``Dv = 128``, ``Hkv = H``)
and absorbed latent MLA (``Dq = 576``, ``Dv = 512``, ``Hkv = 1``, ``k``/``v`` views of one
latent cache).

Part A (consistency), per layout:

* ``strict``: the CUDA kernel vs the PyTorch golden on the GPU and vs the one-hot masked
  reference (bit for bit), batch invariance (each row alone and inside 2x / shuffled
  batches), prefill vs token-by-token decode over a growing cache, run to run, the ids of
  every row permuted, and (absorbed layout) a paged latent cache with shuffled blocks read
  through a block table vs the packed cache;
* ``native``: the eager path a non-strict stack runs (gather, BF16 SDPA with a padding mask),
  checked for the same batch / decode invariance, and its max error vs the FP64 masked
  softmax next to the strict one.

Part B times both forwards for several query counts. Part C times short-context decode:
``K = 2048`` slots of which only ``n`` are valid (RL contexts are often shorter than 2048),
and the paged absorbed forward against the packed one. Results go to ``--out`` as
``results.json`` and ``summary.md``.

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_dsa_sparse_fwd.py``.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from rl_engine.ops.attention.k31_dsa_sparse_fwd import (
    dsa_sparse_attention_fwd,
    dsa_sparse_attention_fwd_paged,
    latent_kv,
)
from rl_engine.reference.attention.dsa_sparse_attention import (
    SPARSE_ATTN_PROFILE,
    dsa_sparse_attention_dense_fp64,
    dsa_sparse_attention_golden,
    dsa_sparse_attention_masked_reference,
)

DEV = "cuda"
TOPK = 2048
SCALE = 192**-0.5
LAYOUTS = {
    "nonabsorbed": dict(heads=16, hkv=16, dq=192, dv=128),
    "absorbed": dict(heads=16, hkv=1, dq=576, dv=512),
}


def make_case(layout: str, t_len: int, history: int, seed: int):
    cfg = LAYOUTS[layout]
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(t_len, cfg["heads"], cfg["dq"], generator=g, device=DEV).bfloat16()
    if layout == "absorbed":
        latent = torch.randn(history, cfg["dq"], generator=g, device=DEV).bfloat16()
        k, v = latent_kv(latent, cfg["dv"])
    else:
        k = torch.randn(history, cfg["hkv"], cfg["dq"], generator=g, device=DEV).bfloat16()
        v = torch.randn(history, cfg["hkv"], cfg["dv"], generator=g, device=DEV).bfloat16()
    # causal history: query t sees keys [0, history - t_len + t + 1); stable top-2048
    ends = torch.arange(history - t_len + 1, history + 1, device=DEV)
    scores = torch.randn(t_len, history, generator=g, device=DEV)
    cols = torch.arange(history, device=DEV)
    scores = scores.masked_fill(cols[None] >= ends[:, None], float("-inf"))
    order = torch.sort(scores, dim=1, descending=True, stable=True).indices[:, :TOPK]
    valid = torch.gather(scores, 1, order) > float("-inf")
    idx = torch.where(valid, order, torch.full_like(order, -1)).to(torch.int32)
    return q, k, v, idx


def strict(q, k, v, idx):
    return dsa_sparse_attention_fwd(q, k, v, idx, scale=SCALE, impl="cuda", check_indices=False)


def paged_cache(k, block_size: int, seed: int):
    """The latent table behind ``k`` as a paged cache with shuffled blocks."""
    latent = k[:, 0]
    nblk = (latent.shape[0] + block_size - 1) // block_size
    g = torch.Generator(device=DEV).manual_seed(seed)
    perm = torch.randperm(nblk + 4, generator=g, device=DEV)[:nblk]
    cache = torch.full(
        (nblk + 4, block_size, latent.shape[1]), float("nan"), dtype=latent.dtype, device=DEV
    )
    for b in range(nblk):
        rows_ = latent[b * block_size : (b + 1) * block_size]
        cache[perm[b], : rows_.shape[0]] = rows_
    return cache, perm.to(torch.int32).unsqueeze(0)


def strict_paged(q, cache, bt, idx):
    req = torch.zeros(q.shape[0], dtype=torch.int32, device=DEV)
    return dsa_sparse_attention_fwd_paged(
        q, cache, idx, bt, req, scale=SCALE, impl="cuda", check_indices=False
    )


def permuted_ids(idx, seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)
    perm = torch.argsort(torch.rand(idx.shape, generator=g, device=DEV), dim=1)
    return torch.gather(idx, 1, perm)


def sdpa_inputs(q, k, v, idx):
    """Eagerly gathered SDPA inputs ``(query, key, value, padding mask)``."""
    heads = q.shape[1]
    safe = idx.clamp(min=0).long()
    gk = k[safe].expand(-1, -1, heads, -1) if k.shape[1] == 1 else k[safe]  # [T, K, H, D]
    gv = v[safe].expand(-1, -1, heads, -1) if v.shape[1] == 1 else v[safe]
    mask = (idx >= 0)[:, None, None, :]  # [T, 1, 1, K]
    return q.unsqueeze(2), gk.transpose(1, 2), gv.transpose(1, 2), mask


def native(q, k, v, idx):
    """Eager gather + BF16 SDPA with a padding mask (no strict ordering)."""
    qs, gk, gv, mask = sdpa_inputs(q, k, v, idx)
    o = F.scaled_dot_product_attention(qs, gk, gv, attn_mask=mask, scale=SCALE)
    return o.squeeze(2).float(), None


def native_backend(q, k, v, idx) -> str:
    """Name of the SDPA backend PyTorch dispatches these inputs to."""
    qs, gk, gv, mask = sdpa_inputs(q, k, v, idx)
    choice = int(torch._fused_sdp_choice(qs, gk, gv, attn_mask=mask, scale=SCALE))
    return next(n for n, b in SDPBackend.__members__.items() if int(b) == choice)


def bits_equal(x, y) -> bool:
    """Raw FP32 bits, so ``-0.0`` and ``+0.0`` differ."""
    return x.shape == y.shape and torch.equal(
        x.contiguous().view(torch.int32), y.contiguous().view(torch.int32)
    )


def same(a, b) -> bool:
    return all(
        (x is None and y is None) or (x is not None and y is not None and bits_equal(x, y))
        for x, y in zip(a, b)
    )


def rows(out, sl):
    return tuple(None if x is None else x[sl] for x in out)


def invariance(fn, q, k, v, idx) -> dict:
    full = fn(q, k, v, idx)
    singles = all(
        same(rows(full, slice(t, t + 1)), fn(q[t : t + 1], k, v, idx[t : t + 1]))
        for t in range(q.shape[0])
    )
    perm = torch.randperm(q.shape[0], device=DEV)
    shuffled = same(rows(full, perm), fn(q[perm], k, v, idx[perm]))
    t_len = q.shape[0]
    big = fn(torch.cat([q, q]), k, v, torch.cat([idx, idx]))
    doubled = same(full, rows(big, slice(t_len, 2 * t_len)))
    return {
        "row_alone_vs_batch": singles,
        "shuffled_batch": shuffled,
        "doubled_batch": doubled,
        "run_to_run": same(full, fn(q, k, v, idx)),
    }


def decode_equals_prefill(fn, q, k, v, idx) -> bool:
    """Prefill over the full history vs decode with a cache that holds only keys < end."""
    full = fn(q, k, v, idx)
    history = k.shape[0]
    t_len = q.shape[0]
    ok = True
    for t in range(t_len):
        end = history - t_len + t + 1
        kc = k[:end].clone() if k.shape[1] != 1 else k[:end].contiguous()
        vc = v[:end].clone() if v.shape[1] != 1 else v[:end].contiguous()
        ok &= same(rows(full, slice(t, t + 1)), fn(q[t : t + 1], kc, vc, idx[t : t + 1]))
    return bool(ok)


def max_err(out, ref) -> float:
    return float((out[0].double() - ref[0]).abs().max())


def timeit(fn, *args, iters=20) -> list[float]:
    """Wall time in ms of each of ``iters`` synchronized calls after three warm-up calls."""
    for _ in range(3):
        fn(*args)
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return samples


def timing(name: str, fn, *args) -> dict:
    samples = timeit(fn, *args)
    return {f"{name}_ms": statistics.median(samples), f"{name}_samples_ms": samples}


def part_a(layout: str, history: int) -> dict:
    q, k, v, idx = make_case(layout, 8, history, seed=1)
    assert int(idx.max()) >= 2048 and bool((idx >= 0).all())
    out = strict(q, k, v, idx)
    gold = dsa_sparse_attention_golden(q, k, v, idx, scale=SCALE, chunk=1)
    qs, idxs = q[:2], idx[:2]
    masked = dsa_sparse_attention_masked_reference(qs, k, v, idxs, scale=SCALE)
    fp64 = dsa_sparse_attention_dense_fp64(q, k, v, idx, scale=SCALE)
    nat = native(q, k, v, idx)
    extra = {"ids_permuted": same(out, strict(q, k, v, permuted_ids(idx, 5)))}
    if layout == "absorbed":
        cache, bt = paged_cache(k, 64, seed=6)
        extra["paged_equals_packed"] = same(out, strict_paged(q, cache, bt, idx))
    return {
        "strict": {
            "bitwise_vs_golden_gpu": same(out, gold),
            "bitwise_vs_masked_reference": same(rows(out, slice(0, 2)), masked),
            **invariance(strict, q, k, v, idx),
            "decode_equals_prefill": decode_equals_prefill(strict, q, k, v, idx),
            **extra,
            "max_abs_err_vs_fp64": max_err(out, fp64),
        },
        "native": {
            **invariance(native, q, k, v, idx),
            "decode_equals_prefill": decode_equals_prefill(native, q, k, v, idx),
            "max_abs_err_vs_fp64": max_err(nat, fp64),
            "bitwise_vs_strict": bits_equal(nat[0], out[0]),
            "sdpa_backend": native_backend(q, k, v, idx),
        },
    }


def part_b(layout: str, history: int, tokens) -> list[dict]:
    res = []
    for t_len in tokens:
        q, k, v, idx = make_case(layout, t_len, history, seed=2)
        res.append(
            {
                "tokens": t_len,
                **timing("strict", strict, q, k, v, idx),
                **timing("native", native, q, k, v, idx),
                "native_backend": native_backend(q, k, v, idx),
            }
        )
    return res


def part_c(layout: str, history: int, tokens, lengths) -> list[dict]:
    """Short-context decode: K = 2048 slots, the first n valid, the rest -1."""
    res = []
    for t_len in tokens:
        q, k, v, idx = make_case(layout, t_len, history, seed=3)
        cache = bt = None
        if layout == "absorbed":
            cache, bt = paged_cache(k, 64, seed=7)
        for n in lengths:
            short = idx.clone()
            short[:, n:] = -1
            row = {
                "tokens": t_len,
                "valid": n,
                **timing("strict", strict, q, k, v, short),
                **timing("native", native, q, k, v, short),
                "native_backend": native_backend(q, k, v, short),
            }
            if cache is not None:
                row.update(timing("strict_paged", strict_paged, q, cache, bt, short))
                row["paged_bitwise"] = same(
                    strict(q, k, v, short), strict_paged(q, cache, bt, short)
                )
            res.append(row)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("dsa_sparse_fwd_results"))
    ap.add_argument("--history", type=int, default=8192)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 16, 128, 512])
    ap.add_argument("--decode-tokens", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--valid", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    result = {
        "profile": SPARSE_ATTN_PROFILE,
        "device": props.name,
        "capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "history": args.history,
        "topk": TOPK,
        "layouts": {k: dict(v) for k, v in LAYOUTS.items()},
        "consistency": {},
        "perf": {},
        "short_context": {},
    }
    for layout in LAYOUTS:
        result["consistency"][layout] = part_a(layout, args.history)
        result["perf"][layout] = part_b(layout, args.history, args.tokens)
        result["short_context"][layout] = part_c(
            layout, args.history, args.decode_tokens, args.valid
        )
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        f"# DSA sparse attention forward ({SPARSE_ATTN_PROFILE})",
        "",
        f"{result['device']} (sm_{props.major}{props.minor}), torch {result['torch']}, "
        f"CUDA {result['cuda']}; history {args.history}, top-{TOPK}.",
        "",
        "| layout | stack | check | result |",
        "| --- | --- | --- | --- |",
    ]
    for layout, stacks in result["consistency"].items():
        for stack, checks in stacks.items():
            for name, val in checks.items():
                shown = f"{val:.3e}" if isinstance(val, float) else str(val)
                lines.append(f"| {layout} | {stack} | {name} | {shown} |")
    lines += [
        "",
        "Median of 20 calls; ``results.json`` has every sample.",
        "",
        "| layout | tokens | strict ms | native ms | native backend |",
        "| --- | --- | --- | --- | --- |",
    ]
    for layout, rows_ in result["perf"].items():
        for r in rows_:
            lines.append(
                f"| {layout} | {r['tokens']} | {r['strict_ms']:.3f} | {r['native_ms']:.3f} | "
                f"{r['native_backend']} |"
            )
    lines += [
        "",
        f"Short context: K = {TOPK} slots, n valid (strict / native ms; absorbed also paged).",
        "",
        "| layout | tokens | valid | strict ms | native ms | strict paged ms | paged bitwise |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for layout, rows_ in result["short_context"].items():
        for r in rows_:
            paged = f"{r['strict_paged_ms']:.3f}" if "strict_paged_ms" in r else "-"
            lines.append(
                f"| {layout} | {r['tokens']} | {r['valid']} | {r['strict_ms']:.3f} | "
                f"{r['native_ms']:.3f} | {paged} | {r.get('paged_bitwise', '-')} |"
            )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
