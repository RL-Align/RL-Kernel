#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-56 P1 single-GPU check of the strict Inkling 2 Mini model on real weights.

1. Bitwise: ``forward_full`` vs ``prefill_chunk`` + ``decode_step`` (several
   chunk sizes), one document vs eight packed documents in two orders, and
   batch-1 vs batch-8 decode.
2. Semantics: selected logprob of recorded Miles GRPO rollouts against the
   native Miles trainer (``old_log_probs``) and SGLang prefill logprobs of the
   same tokens, original weights.
3. Timing of one forward / prefill / decode step, provenance and exports.

Inputs: the BF16 checkpoint, an SGLang scores file (``tokens``, ``rl``,
``rlp``, ``prefill`` per sample) and the matching Miles ``--dump-details``
directory (``policy_loss_debug/rank_*_call_*.pt``).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time

import torch

from rl_engine.models.inkling2.strict import StrictInkling2Model, StrictKVPool, load_hf_weights
from rl_engine.validation.models.inkling2.logprob_export import export_selected_logprob
from rl_engine.validation.models.inkling2.visit_trace import VisitTrace


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().contiguous().view(torch.int32)


def _key(values) -> bytes:
    return torch.tensor(values, dtype=torch.float32).numpy().tobytes()


def load_samples(scores_path: str, dump_dir: str) -> list[dict]:
    items = torch.load(scores_path, weights_only=False)
    want = {(i["rl"], _key(i["rlp"])): i for i in items}
    samples = {}
    for path in sorted(glob.glob(os.path.join(dump_dir, "policy_loss_debug", "rank_*_call_*.pt"))):
        for s in torch.load(path, weights_only=False, map_location="cpu")["samples"]:
            key = (s["response_length"], _key(s["rollout_log_probs"].flatten().tolist()))
            item = want.get(key)
            if item is None or key in samples:
                continue
            samples[key] = {
                "tokens": torch.tensor(item["tokens"]),
                "response_length": item["rl"],
                "trainer": s["old_log_probs"].flatten().float(),
                "mask": s["local_loss_mask"].flatten().bool(),
                "sglang_prefill": torch.tensor(item["prefill"], dtype=torch.float32),
                "sglang_decode": torch.tensor(item["rlp"], dtype=torch.float32),
            }
    return sorted(samples.values(), key=lambda s: len(s["tokens"]))


def targets_of(doc: torch.Tensor) -> torch.Tensor:
    return torch.cat((doc[1:], doc.new_full((1,), -100)))


def full_logprob(model, docs, **kwargs):
    tokens = torch.cat(docs).cuda()
    positions = torch.cat([torch.arange(len(d)) for d in docs]).cuda()
    targets = torch.cat([targets_of(d) for d in docs]).cuda()
    with torch.no_grad():
        out = model.forward_full(tokens, positions, targets=targets, **kwargs)
    return out, list(out.logprob.split([len(d) for d in docs]))


def incremental_logprob(model, doc, prefill: int, chunk: int, page_size: int):
    pool = StrictKVPool(model.config, num_pages=-(-len(doc) // page_size) + 1, page_size=page_size)
    state = model.new_sequence(pool)
    doc, targets = doc.cuda(), targets_of(doc).cuda()
    rows = [model.prefill_chunk([state], [doc[:prefill]], targets=[targets[:prefill]]).logprob]
    start = prefill
    while start < len(doc):
        stop = min(start + chunk, len(doc))
        if chunk == 1:
            out = model.decode_step([state], doc[start:stop], targets=targets[start:stop])
        else:
            out = model.prefill_chunk([state], [doc[start:stop]], targets=[targets[start:stop]])
        rows.append(out.logprob)
        start = stop
    state.release()
    return torch.cat(rows)


def batched_decode(model, docs, prompts, page_size: int):
    pages = sum(-(-len(d) // page_size) for d in docs) + len(docs)
    pool = StrictKVPool(model.config, num_pages=pages, page_size=page_size)
    states = [model.new_sequence(pool) for _ in docs]
    docs = [d.cuda() for d in docs]
    tg = [targets_of(d) for d in docs]
    first = model.prefill_chunk(
        states,
        [d[:p] for d, p in zip(docs, prompts, strict=True)],
        targets=[t[:p] for t, p in zip(tg, prompts, strict=True)],
    )
    got = [[x] for x in first.logprob.split(prompts)]
    step = 0
    while True:
        live = [i for i, d in enumerate(docs) if prompts[i] + step < len(d)]
        if not live:
            break
        tok = torch.stack([docs[i][prompts[i] + step] for i in live])
        tgt = torch.stack([tg[i][prompts[i] + step] for i in live])
        lp = model.decode_step([states[i] for i in live], tok, targets=tgt).logprob
        for j, i in enumerate(live):
            got[i].append(lp[j : j + 1])
        step += 1
    return [torch.cat(g) for g in got]


def stat(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.float() - b.float()).abs()
    return {
        "tokens": int(d.numel()),
        "not_equal": int((a != b).sum()),
        "mean_abs": float(d.mean()),
        "p99_abs": float(torch.quantile(d, 0.99)),
        "max_abs": float(d.max()),
    }


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bitwise-len", type=int, default=300)
    ap.add_argument("--semantic-samples", type=int, default=4)
    ap.add_argument("--semantic-max-len", type=int, default=1200)
    ap.add_argument("--skip", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    skip = set(args.skip.split(",")) - {""}
    report: dict = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}

    weights, t_load = timed(lambda: load_hf_weights(args.checkpoint, device="cuda"))
    model = StrictInkling2Model(weights)
    report["load_s"] = t_load
    report["kernel_id"] = model.kernel_id
    print("loaded", t_load, flush=True)

    samples = load_samples(args.scores, args.dump)
    report["matched_samples"] = len(samples)
    print("samples", [len(s["tokens"]) for s in samples], flush=True)

    # 2. semantics vs Miles native trainer / SGLang (original weights)
    if "semantic" not in skip:
        rows = {"trainer": [], "sglang_prefill": [], "sglang_decode": [], "native_t_vs_p": []}
        per_sample = []
        chosen = [s for s in samples if len(s["tokens"]) <= args.semantic_max_len]
        for s in chosen[: args.semantic_samples]:
            doc = s["tokens"]
            _, (lp,) = full_logprob(model, [doc])
            prompt = len(doc) - s["response_length"]
            strict = lp[prompt - 1 : len(doc) - 1].cpu()
            m = s["mask"]
            entry = {"tokens": len(doc), "response": s["response_length"]}
            for name in ("trainer", "sglang_prefill", "sglang_decode"):
                rows[name].append((strict[m], s[name][m]))
                entry[name] = stat(strict[m], s[name][m])
            rows["native_t_vs_p"].append((s["trainer"][m], s["sglang_prefill"][m]))
            entry["native_trainer_vs_sglang_prefill"] = stat(
                s["trainer"][m], s["sglang_prefill"][m]
            )
            per_sample.append(entry)
            print("semantic", entry, flush=True)
        report["semantic"] = {
            "per_sample": per_sample,
            **{
                f"strict_vs_{k}" if k != "native_t_vs_p" else "native_trainer_vs_sglang_prefill": (
                    stat(torch.cat([a for a, _ in v]), torch.cat([b for _, b in v]))
                )
                for k, v in rows.items()
                if v
            },
        }

    # 1. bitwise mode / batch / packing invariance
    if "bitwise" not in skip:
        n = args.bitwise_len
        docs = [s["tokens"][: n - 23 * i] for i, s in enumerate(samples[:8])]
        doc = docs[0]
        (out, (full,)), t_full = timed(lambda: full_logprob(model, [doc]))
        bit = {"doc_len": len(doc), "checks": {}}
        report["timing"] = {"forward_full_s": t_full, "forward_full_tokens": len(doc)}
        for name, prefill, chunk, page in (
            ("prefill_all", len(doc), len(doc), 128),
            ("prefill_128_chunks", 128, 128, 128),
            ("prefill_37_chunks_page16", 37, 37, 16),
            ("prefill_100_then_decode", 100, 1, 128),
        ):
            got, t = timed(lambda: incremental_logprob(model, doc, prefill, chunk, page))
            bit["checks"][name] = {"bit_mismatches": int((_bits(got) != _bits(full)).sum()), "s": t}
            print(name, bit["checks"][name], flush=True)
        (_, packed), t_pack = timed(lambda: full_logprob(model, docs))
        _, reordered = full_logprob(model, docs[::-1])
        reordered = reordered[::-1]
        bit["checks"]["packed8_vs_alone"] = {
            "bit_mismatches": int((_bits(packed[0]) != _bits(full)).sum())
        }
        bit["checks"]["packed8_order"] = {
            "bit_mismatches": sum(
                int((_bits(a) != _bits(b)).sum()) for a, b in zip(packed, reordered, strict=True)
            )
        }
        prompts = [60 + 9 * i for i in range(len(docs))]
        dec, t_dec = timed(lambda: batched_decode(model, docs, prompts, 128))
        bit["checks"]["batch8_decode_vs_packed_full"] = {
            "bit_mismatches": sum(
                int((_bits(a) != _bits(b)).sum()) for a, b in zip(dec, packed, strict=True)
            ),
            "s": t_dec,
        }
        bit["packed_tokens"] = sum(len(d) for d in docs)
        report["timing"]["forward_full_packed8_s"] = t_pack
        report["bitwise"] = bit
        print("bitwise", json.dumps(bit), flush=True)

        # 3. per-step timing, provenance, trace and INK-59 export
        pool = StrictKVPool(model.config, num_pages=8, page_size=128)
        state = model.new_sequence(pool)
        d = doc.cuda()
        _, t_pre = timed(lambda: model.prefill_chunk([state], [d[:256]]))
        steps = []
        for i in range(256, 266):
            _, t_step = timed(lambda i=i: model.decode_step([state], d[i : i + 1]))
            steps.append(t_step)
        report["timing"]["prefill_256_s"] = t_pre
        report["timing"]["decode_step_s"] = sorted(steps)[len(steps) // 2]
        pool8 = StrictKVPool(model.config, num_pages=24)
        states8 = [model.new_sequence(pool8) for _ in range(8)]
        model.prefill_chunk(states8, [d[:256]] * 8)
        _, t8 = timed(lambda: model.decode_step(states8, d[256:257].repeat(8)))
        report["timing"]["decode_step_batch8_s"] = t8

        weights_sha = hashlib.sha256(model.kernel_id.encode()).hexdigest()
        input_sha = hashlib.sha256(doc.numpy().tobytes()).hexdigest()
        meta = {"weights_sha256": weights_sha, "input_sha256": input_sha, "note": "P1 check"}
        traced, _ = full_logprob(model, [doc], trace=VisitTrace(meta))
        export = export_selected_logprob(
            traced.logprob,
            torch.arange(len(doc), device="cuda"),
            targets_of(doc).cuda().clamp(min=0),
            traced.routes,
            weight_version="original",
            weights_sha256=weights_sha,
            input_sha256=input_sha,
            platform="cuda",
            runtime_revision="ink56-p1",
            engine="miles",
            kernel_id=model.kernel_id,
            visit_trace=traced.trace,
        )
        report["evidence"] = {
            k: traced.evidence[k] for k in ("complete", "fallback_free", "logical_visits")
        }
        report["evidence"]["kernel"] = traced.evidence["records"][0]["kernel"]
        report["export"] = {
            "routes_shape": list(traced.routes.shape),
            "visit_hashes": len(export["visit_hashes"]),
            "route_hashes": len(export["route_hashes"]),
            "trace_records": len(traced.trace["records"]),
        }
        with open(os.path.join(args.out, "trace.json"), "w") as f:
            json.dump(traced.trace, f)
        with open(os.path.join(args.out, "export.json"), "w") as f:
            json.dump(export, f)
    report["max_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
