#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-71 single-GPU long-context checks of the strict Inkling 2 Mini stack (128K, kernel at 1M).

``kernel``  No weights. The batch-invariant attention kernel over a paged K/V cache of ``--keys``
            rows (default 1,048,576): a prefill chunk and a decode step at the end of the
            context, full and local layers, page sizes 128 and 64, an identity and a shuffled
            page table, and the contiguous chunk entry point. All results must be bit-identical.
``model``   Real weights, windowed local KV (``StrictKVPool(max_chunk=...)``):
            * ring pool == dense pool (32K tokens);
            * chunked prefill of ``--tokens`` tokens with several chunk sizes, one run with a
              decode tail: every selected logprob bit-identical;
            * two sequences packed in one call == each alone;
            * ``forward_full`` (training layout) at growing lengths == the chunked logprobs.
            An out-of-memory error is recorded as a result, never worked around.

Every gate is a bitwise comparison on the same GPU. Usage:
  inkling2_long_context_check.py kernel --out DIR [--keys N]
  inkling2_long_context_check.py model --checkpoint DIR --out DIR [--tokens N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time

import torch


def bits(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().contiguous().view(torch.int32)


def digest(x: torch.Tensor) -> str:
    return hashlib.sha256(bits(x).cpu().numpy().tobytes()).hexdigest()[:16]


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Bitwise comparison of two tensors of one shape."""
    if a.shape != b.shape:
        return {"equal": False, "reason": f"shape {tuple(a.shape)} vs {tuple(b.shape)}"}
    diff = (bits(a) != bits(b)).reshape(-1)
    n = int(diff.sum())
    row = {"equal": n == 0, "elements": diff.numel(), "mismatches": n}
    if n:
        row["first_mismatch"] = int(diff.nonzero()[0])
    return row


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - t0


def gib(n: int) -> float:
    return round(n / (1 << 30), 2)


# ---------------------------------------------------------------------------- kernel stage
def kernel_stage(args) -> dict:
    from rl_engine.backends.shared.triton.attention import inkling2_attention as K

    n_keys, n_q, heads, kv_heads, dim, extent = args.keys, args.queries, 24, 8, 128, 1024
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(71)

    def rnd(*shape, scale=1.0):
        return (
            torch.randn(*shape, device=dev, dtype=torch.float32, generator=g) * scale
        ).bfloat16()

    k, v = rnd(n_keys, kv_heads, dim, scale=0.5), rnd(n_keys, kv_heads, dim)
    q = rnd(n_q, heads, dim, scale=0.5)
    rel = rnd(n_q, heads, extent, scale=0.1)
    start = n_keys - n_q
    scale = dim**-0.5
    cu = torch.tensor([0, n_q], dtype=torch.int32, device=dev)
    q0 = torch.tensor([start], dtype=torch.int32, device=dev)
    report: dict = {"keys": n_keys, "queries": n_q, "cases": {}}

    def pool_for(page: int, shuffle: bool):
        pages = n_keys // page
        table = torch.arange(pages, dtype=torch.int32, device=dev)
        if shuffle:
            table = torch.randperm(pages, generator=g, device=dev).to(torch.int32)
        kp = torch.empty_like(k).view(pages, page, kv_heads, dim)
        vp = torch.empty_like(v).view(pages, page, kv_heads, dim)
        kp[table.long()] = k.view(pages, page, kv_heads, dim)
        vp[table.long()] = v.view(pages, page, kv_heads, dim)
        return kp.view(-1, kv_heads, dim), vp.view(-1, kv_heads, dim), table[None, :].contiguous()

    for name, window in (("full", None), ("local", 1023)):
        outs: dict[str, tuple] = {}

        def paged(label, page, shuffle, qq=q, rr=rel, c=cu, s=q0, *, window=window, outs=outs):
            kp, vp, table = pool_for(page, shuffle)
            (o, lse), t = timed(
                lambda: K.inkling2_attention_paged(
                    qq,
                    kp,
                    vp,
                    rr,
                    c,
                    s,
                    table,
                    page_size=page,
                    window=window,
                    scale=scale,
                    out_dtype=torch.bfloat16,
                )
            )
            outs[label] = (o, lse, t)
            kp = vp = None  # free the permuted pool before the next case
            torch.cuda.empty_cache()

        paged("paged128", 128, False)
        paged("paged128_shuffled", 128, True)
        paged("paged64_shuffled", 64, True)
        (o, lse), t = timed(
            lambda window=window: K.inkling2_attention_chunk(
                q,
                k,
                v,
                rel,
                cu,
                q0,
                torch.zeros(1, dtype=torch.int32, device=dev),
                window=window,
                scale=scale,
                out_dtype=torch.bfloat16,
            )
        )
        outs["chunk_contiguous"] = (o, lse, t)
        # decode: the last query alone (heads packed per KV head), same cache
        paged(
            "decode_last",
            128,
            True,
            qq=q[-1:],
            rr=rel[-1:],
            c=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            s=torch.tensor([n_keys - 1], dtype=torch.int32, device=dev),
        )
        ref_o, ref_l, _ = outs["paged128"]
        rows = {}
        for label, (o, lse, t) in outs.items():
            ro, rl = (ref_o[-1:], ref_l[-1:]) if label == "decode_last" else (ref_o, ref_l)
            rows[label] = {
                "out": compare(o, ro),
                "lse": compare(lse, rl),
                "seconds": round(t, 4),
                "finite": bool(torch.isfinite(o.float()).all() and torch.isfinite(lse).all()),
            }
        report["cases"][name] = rows
    report["peak_gib"] = gib(torch.cuda.max_memory_allocated())
    report["gates"] = {
        f"{case}.{label}": r["out"]["equal"] and r["lse"]["equal"] and r["finite"]
        for case, rows in report["cases"].items()
        for label, r in rows.items()
    }
    report["all_gates"] = all(report["gates"].values())
    return report


# ----------------------------------------------------------------------------- model stage
def model_stage(args) -> dict:
    from rl_engine.models.inkling2.strict import StrictInkling2Model, StrictKVPool, load_hf_weights

    report: dict = {"tokens": args.tokens, "device": torch.cuda.get_device_name()}
    weights, t_load = timed(lambda: load_hf_weights(args.checkpoint, device="cuda"))
    model = StrictInkling2Model(weights)
    cfg = model.config
    report["load_s"] = round(t_load, 1)
    report["kernel_id"] = model.kernel_id
    report["weights_gib"] = gib(torch.cuda.memory_allocated())
    g = torch.Generator().manual_seed(71)
    doc_all = torch.randint(0, cfg.valid_vocab, (args.tokens,), generator=g).cuda()
    targets_all = torch.cat((doc_all[1:], doc_all.new_full((1,), -100)))
    flags: list = []

    def note(out):
        flags.append(bool(out.evidence.get("fallback_free")) and out.evidence.get("complete", True))

    def chunked(docs, chunk, *, ring, decode_tail=0, page=128):
        """Prefill each doc (all docs in one call per chunk), decode the last rows one by one."""
        torch.cuda.reset_peak_memory_stats()
        pages = max(-(-len(d) // page) for d in docs) + 1
        pool = StrictKVPool(
            cfg,
            num_pages=pages * len(docs),
            page_size=page,
            max_chunk=chunk if ring else None,
            max_sequences=len(docs),
        )
        states = [model.new_sequence(pool) for _ in docs]
        tg = [torch.cat((d[1:], d.new_full((1,), -100))) for d in docs]
        n = len(docs[0])
        lps: list[list] = [[] for _ in docs]
        steps: list[float] = []

        def go():
            for s in range(0, n - decode_tail, chunk):
                e = min(s + chunk, n - decode_tail)
                out = model.prefill_chunk(
                    states, [d[s:e] for d in docs], targets=[t[s:e] for t in tg]
                )
                note(out)
                for i, lp in enumerate(out.logprob.split(e - s)):
                    lps[i].append(lp)
            for p in range(n - decode_tail, n):
                (out), dt = timed(
                    lambda p=p: model.decode_step(
                        states,
                        torch.stack([d[p] for d in docs]),
                        targets=torch.stack([t[p] for t in tg]),
                    )
                )
                note(out)
                steps.append(dt)
                for i, lp in enumerate(out.logprob.split(1)):
                    lps[i].append(lp)

        _, seconds = timed(go)
        result = [torch.cat(x) for x in lps]
        info = {
            "seconds": round(seconds, 1),
            "tok_per_s": round(len(docs) * n / seconds),
            "peak_gib": gib(torch.cuda.max_memory_allocated()),
            "pool_gib": gib(pool.nbytes),
            "digest": [digest(r) for r in result],
        }
        if steps:
            info["decode_step_median_s"] = round(statistics.median(steps), 4)
        pool = states = None  # free the KV pool before the next run
        torch.cuda.empty_cache()
        return result, info

    gates: dict[str, bool] = {}
    runs: dict[str, dict] = {}

    def gate(name, a, b):
        row = compare(a, b)
        runs[name] = row
        gates[name] = bool(row["equal"])

    # 1. ring pool == dense pool at 32K
    n32 = min(32768, args.tokens)
    (dense,), runs["dense_32k"] = chunked([doc_all[:n32]], 4096, ring=False)
    (ring,), runs["ring_32k"] = chunked([doc_all[:n32]], 4096, ring=True)
    gate("ring_equals_dense_32k", ring, dense)

    # 2. chunk sizes (one with a decode tail) at the full length
    sizes = [int(c) for c in args.chunks.split(",")]
    base = None
    for i, c in enumerate(sizes):
        tail = args.decode if i == 1 else 0
        try:
            (lp,), runs[f"chunk{c}" + (f"_decode{tail}" if tail else "")] = chunked(
                [doc_all], c, ring=True, decode_tail=tail
            )
        except torch.OutOfMemoryError as e:
            runs[f"chunk{c}"] = {"oom": str(e).splitlines()[0]}
            gates[f"chunk{c}_fits"] = False
            torch.cuda.empty_cache()
            continue
        if base is None:
            base = lp
        else:
            gate(
                f"chunk{c}" + (f"_decode{tail}" if tail else "") + "_equals_chunk" + str(sizes[0]),
                lp,
                base,
            )

    # 3. two sequences packed in one call == each alone (half length each)
    half = args.tokens // 2
    a, b = doc_all[:half], doc_all[half : 2 * half]
    (alone_a,), _ = chunked([a], sizes[0], ring=True)
    (alone_b,), _ = chunked([b], sizes[0], ring=True)
    (pa, pb), runs["packed2"] = chunked([a, b], sizes[0], ring=True)
    gate("packed_a_equals_alone", pa, alone_a)
    gate("packed_b_equals_alone", pb, alone_b)

    # 4. forward_full (training layout) vs the chunked logprobs, growing lengths
    for length in [int(x) for x in args.full_lengths.split(",") if int(x) <= args.tokens]:
        if base is None:
            break
        key = f"forward_full_{length}"
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                out, dt = timed(
                    lambda length=length: model.forward_full(
                        doc_all[:length],
                        torch.arange(length, device="cuda"),
                        targets=targets_all[:length],
                    )
                )
            note(out)
            gate(f"{key}_equals_chunked", out.logprob, base[:length])
            runs[key] = {
                "seconds": round(dt, 1),
                "peak_gib": gib(torch.cuda.max_memory_allocated()),
            }
            del out
        except torch.OutOfMemoryError as e:
            runs[key] = {
                "oom": str(e).splitlines()[0],
                "peak_gib": gib(torch.cuda.max_memory_allocated()),
            }
        torch.cuda.empty_cache()

    report["runs"] = runs
    report["gates"] = gates
    report["fallback_free_all_forwards"] = bool(flags) and all(flags)
    report["all_gates"] = (
        bool(gates) and all(gates.values()) and report["fallback_free_all_forwards"]
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("kernel", "model"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--keys", type=int, default=1 << 20)
    ap.add_argument("--queries", type=int, default=4096)
    ap.add_argument("--tokens", type=int, default=131072)
    ap.add_argument("--chunks", default="8192,4096,12288")
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--full-lengths", default="32768,65536,131072")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "model" and not args.checkpoint:
        ap.error("model stage needs --checkpoint")
    report = kernel_stage(args) if args.stage == "kernel" else model_stage(args)
    report["torch"] = torch.__version__
    path = os.path.join(args.out, f"{args.stage}_report.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps({k: report[k] for k in ("gates", "all_gates")}, indent=1))
    raise SystemExit(0 if report["all_gates"] else 1)


if __name__ == "__main__":
    main()
