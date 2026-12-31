#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-34 / INK-71 sequence checks of the strict SGLang binding (one GPU, Miles image).

``probe`` starts one strict TP1 SGLang server (the flags of
``inkling2_sglang_strict_check.py``, plus ``--extra``) and runs any of:

* ``--long DOC.json`` (repeatable; INK-71): score every position of one long
  document (prefill), then sample 8 tokens after it (temperature 1, fixed seed).
  Records the prefill time and the time of the generation request.
* ``--chunk-sample SAMPLES.json`` (INK-34 chunking): score the longest sample.
  Run the probe once per ``--chunked-prefill-size`` and compare the outputs.
* ``--unrelated SAMPLES.json`` (INK-34 unrelated rows): send the 8 samples
  concurrently (score every position + 8 sampled tokens each), then again with
  sample 2 replaced by random tokens of the same length.

``compare`` checks the unrelated-row invariance inside one probe output and the
chunk scores across several outputs. ``recompute`` runs the strict model's
``forward_full`` on every sequence a probe scored or sampled and counts FP32 bit
mismatches, prefill and decode separately. ``--chunk N`` recomputes by chunked
prefill over a windowed KV pool instead, for sequences whose ``forward_full``
does not fit on the card (1M tokens).
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling2_sglang_strict_check as base  # noqa: E402

DECODE = 8
SEED = 4242


def full_request(server, tokens: list[int], new_tokens: int, seed: int) -> dict:
    """Logprob of every input token after the first, then ``new_tokens`` sampled ones."""
    out = server.post(
        "/generate",
        {
            "input_ids": tokens,
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {
                "max_new_tokens": new_tokens,
                "temperature": 1.0 if new_tokens else 0,
                "top_p": 1.0,
                "top_k": -1,
                "sampling_seed": seed,
                "skip_special_tokens": False,
            },
        },
    )
    meta = out["meta_info"]
    prefill = [x[0] for x in meta["input_token_logprobs"]][1:]
    rows = meta.get("output_token_logprobs") or []
    return {
        "prompt": tokens,
        "prefill": prefill,
        "tokens": [t for _, t, _ in rows],
        "logprobs": [lp for lp, _, _ in rows],
    }


def probe(a) -> None:
    for path in [*a.long, a.chunk_sample, a.unrelated]:
        if path and not os.path.isfile(path):
            raise SystemExit(f"missing input {path}")  # before the server spends minutes starting
    port = int(os.environ.get("INK_PORT", "31000"))
    server = base.Server(a.model, "strict", port, a.log, a.extra)
    res: dict = {"extra": a.extra, "long": {}, "seconds": {}}
    try:
        for path in a.long:
            doc = json.load(open(path))["tokens"]
            name = os.path.basename(path)
            t0 = time.time()
            score = full_request(server, doc, 0, SEED)
            t1 = time.time()
            gen = full_request(server, doc, DECODE, SEED)
            t2 = time.time()
            res["long"][name] = {
                "score": score,
                "gen": gen,
                "prefill_seconds": t1 - t0,
                "gen_request_seconds": t2 - t1,
            }
            print(
                json.dumps({name: {"tokens": len(doc), "prefill_s": t1 - t0, "gen_s": t2 - t1}}),
                flush=True,
            )
        if a.chunk_sample:
            samples = json.load(open(a.chunk_sample))["samples"]
            longest = max(samples, key=lambda s: len(s["tokens"]))["tokens"]
            t0 = time.time()
            res["chunk"] = full_request(server, longest, 0, SEED)
            res["seconds"]["chunk"] = time.time() - t0
        if a.unrelated:
            prompts = [s["tokens"] for s in json.load(open(a.unrelated))["samples"]]
            rng = random.Random(SEED)
            swapped = list(prompts)
            swapped[1] = [rng.randrange(0, 200000) for _ in prompts[1]]
            for key, batch in (("unrelated_a", prompts), ("unrelated_b", swapped)):
                t0 = time.time()
                with cf.ThreadPoolExecutor(len(batch)) as ex:
                    res[key] = list(
                        ex.map(
                            lambda i: full_request(server, batch[i], DECODE, SEED + i),
                            range(len(batch)),
                        )
                    )
                res["seconds"][key] = time.time() - t0
    finally:
        server.close()
        torch.save(res, a.out)


def _cmp(x: list, y: list) -> dict:
    return base.compare_lists([x], [y])


def compare(a) -> None:
    runs = {p: torch.load(p, weights_only=False) for p in a.probes}
    report: dict = {}
    for p, r in runs.items():
        if "unrelated_a" in r:
            rows = {}
            for i, (u, v) in enumerate(zip(r["unrelated_a"], r["unrelated_b"], strict=True)):
                if i == 1:
                    continue  # the replaced row
                rows[f"row{i}"] = {
                    "prefill": _cmp(u["prefill"], v["prefill"]),
                    "decode": base.compare_lists([u], [v]),
                }
            report[f"{os.path.basename(p)}:unrelated_rows"] = rows
    chunks = [(p, r["chunk"]) for p, r in runs.items() if "chunk" in r]
    for (p, x), (q, y) in zip(chunks, chunks[1:]):
        report[f"chunk:{os.path.basename(p)}_vs_{os.path.basename(q)}"] = _cmp(
            x["prefill"], y["prefill"]
        )
    print(json.dumps(report, indent=1))
    json.dump(report, open(a.out, "w"), indent=1)


def _chunked_logprobs(strict, tokens: list[int], chunk: int) -> torch.Tensor:
    """Logprob of every token after the first, as ``forward_full`` reports it."""
    from rl_engine.models.inkling2.strict import StrictKVPool

    seq = torch.tensor(tokens, device="cuda")
    inputs, targets, page = seq[:-1], seq[1:], 128
    pool = StrictKVPool(
        strict.config,
        num_pages=-(-len(inputs) // page) + 1,
        page_size=page,
        max_chunk=chunk,
        max_sequences=1,
    )
    state = [strict.new_sequence(pool)]
    return torch.cat(
        [
            strict.prefill_chunk(state, [x], targets=[t]).logprob
            for x, t in zip(inputs.split(chunk), targets.split(chunk), strict=True)
        ]
    )


def recompute(a) -> None:
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict.env import pin_ptxas

    pin_ptxas()  # assemble the strict kernels with the ptxas the engine uses
    from safetensors import safe_open

    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict.weights import (
        strict_weights_from,
    )
    from rl_engine.models.inkling2.strict import StrictInkling2Config, StrictInkling2Model

    index = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
    tensors = {}
    for file in sorted({f for n, f in index.items() if n.startswith("model.llm.")}):
        with safe_open(f"{a.model}/{file}", "pt", device="cuda") as f:
            for n in f.keys():
                if n.startswith("model.llm."):
                    tensors[n] = f.get_tensor(n)
    config = StrictInkling2Config.from_hf(a.model)
    strict = StrictInkling2Model(strict_weights_from(config, lambda n: tensors["model.llm." + n]))
    report: dict = {}

    def check(key: str, item: dict) -> None:
        seq = item["prompt"] + item["tokens"]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            if a.chunk:
                ref = _chunked_logprobs(strict, seq, a.chunk).tolist()
            else:
                ref = base._full_logprobs(strict, [(seq, 1)], a.pack_tokens)[0]
        except torch.OutOfMemoryError as exc:
            report[key] = {"error": f"OutOfMemoryError: {str(exc)[:200]}"}
            torch.cuda.empty_cache()
            return
        n = len(item["prompt"])
        report[key] = {
            "prefill": _cmp(item["prefill"], ref[: n - 1]),
            "decode": _cmp(item["logprobs"], ref[n - 1 :]) if item["tokens"] else None,
            "seconds": time.time() - t0,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(json.dumps({key: report[key]}), flush=True)

    for p in a.probes:
        r = torch.load(p, weights_only=False)
        tag = os.path.basename(p)
        for name, item in r.get("long", {}).items():
            check(f"{tag}:{name}:score", item["score"])
            check(f"{tag}:{name}:gen", item["gen"])
        if "chunk" in r:
            check(f"{tag}:chunk", r["chunk"])
        for key in ("unrelated_a", "unrelated_b"):
            for i, item in enumerate(r.get(key, [])):
                check(f"{tag}:{key}:row{i}", item)
    json.dump(report, open(a.out, "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--long", action="append", default=[])
    p.add_argument("--chunk-sample")
    p.add_argument("--unrelated")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("probes", nargs="+")
    r = sub.add_parser("recompute")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--pack-tokens", type=int, default=40000)
    r.add_argument("--chunk", type=int, default=0, help="chunked prefill instead of forward_full")
    r.add_argument("probes", nargs="+")
    a = ap.parse_args()
    {"probe": probe, "compare": compare, "recompute": recompute}[a.cmd](a)


if __name__ == "__main__":
    main()
