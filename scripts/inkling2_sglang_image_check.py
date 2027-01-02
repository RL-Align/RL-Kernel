#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-62 / INK-65: image prompts of the strict SGLang engine against the trainer's recompute.

One GPU, inside the Miles image, with ``RL_KERNEL_INKLING2_IMAGES=1``. The image twin of
``inkling2_sglang_strict_check.py`` (same server, sampling and weight update).

``probe`` starts one strict server and records sampled generations and prefill scores, one
request at a time and all at once, before and after a weight update. The prompts are
Geometry3K problems with one image, with two images, and text-only ones in the same batch.
``--extra --chunked-prefill-size 128`` cuts images between two prefill chunks.

``recompute`` encodes the images with the trainer's tower, places the rows in the decoder
input and compares ``forward_full``'s selected logprobs with every returned one, bit by bit.
"""

import argparse
import json
import os
import time

import torch
from inkling2_sglang_strict_check import (
    Server,
    _strict_model,
    compare_lists,
    run_many,
    weight_update,
)

PLACEHOLDER = 200023  # the id Miles writes on every image row
SENTINEL = -101  # one per image in the request's token ids


def load_items(data: str, singles: int, pairs: int, texts: int) -> list[dict]:
    """Requests from Geometry3K: ``prompt`` (one sentinel per image), ``images`` (data URIs)."""
    from miles.utils.processing_utils import encode_image_for_rollout_engine
    from PIL import Image
    from sglang.srt.parser.inkling_renderer import render_inkling_messages

    with open(f"{data}/geo3k_train.jsonl") as f:
        messages = [json.loads(next(f))["prompt"] for _ in range(singles + 2 * pairs + texts)]
    groups = [m for m in messages[:singles]]
    for i in range(singles, singles + 2 * pairs, 2):  # two problems, two images, one message
        first, second = messages[i], messages[i + 1]
        groups.append([{"role": "user", "content": first[0]["content"] + second[0]["content"]}])
    for m in messages[singles + 2 * pairs :]:
        text = [part for part in m[0]["content"] if part["type"] == "text"]
        groups.append([{"role": "user", "content": text}])
    items = []
    for group in groups:
        paths = [part["image"] for part in group[0]["content"] if part["type"] == "image"]
        prompt = render_inkling_messages(group, spec="inkling2")
        if prompt.count(SENTINEL) != len(paths):
            raise RuntimeError(f"{prompt.count(SENTINEL)} image tokens for {len(paths)} images")
        images = [encode_image_for_rollout_engine(Image.open(path)) for path in paths]
        items.append({"prompt": prompt, "images": images})
    return items


def expand(item: dict, processor) -> dict:
    """The trainer's view: a placeholder id per image row, the rows' positions, the patches."""
    tokens, positions = [], []
    out = processor.preprocess(item["images"]) if item["images"] else {"num_tokens": []}
    counts = iter(out["num_tokens"])
    for token in item["prompt"]:
        if token != SENTINEL:
            tokens.append(token)
            continue
        n = int(next(counts))
        positions += range(len(tokens), len(tokens) + n)
        tokens += [PLACEHOLDER] * n
    return {
        "tokens": tokens,
        "positions": positions,
        "counts": list(map(int, out["num_tokens"])),
        "patches": out.get("vision_patches_bthwc"),
        "grids": out.get("vision_grid_thw"),
    }


def request(server: Server, item: dict, response: list[int], expanded: int, seed: int, n: int):
    """Generate ``n`` tokens, or with ``n = 0`` score ``response``."""
    body = {
        "input_ids": item["prompt"] + response,
        "return_logprob": True,
        "sampling_params": {
            "max_new_tokens": n,
            "temperature": 1.0 if n else 0,
            "skip_special_tokens": False,
            **({"sampling_seed": seed, "top_p": 1.0, "top_k": -1} if n else {}),
        },
    }
    if item["images"]:
        body["image_data"] = item["images"]
    if not n:
        body["logprob_start_len"] = expanded - 1
    meta = server.post("/generate", body)["meta_info"]
    if meta["prompt_tokens"] != expanded + len(response):
        raise RuntimeError(f"engine saw {meta['prompt_tokens']} tokens, expected {expanded}")
    if not n:
        got = meta["input_token_logprobs"][-len(response) :]
        return {"tokens": [t for _, t, _ in got], "logprobs": [lp for lp, _, _ in got]}
    rows = meta["output_token_logprobs"]
    return {"tokens": [t for _, t, _ in rows], "logprobs": [lp for lp, _, _ in rows]}


def probe(a) -> None:
    from sglang.srt.multimodal.inkling2 import Inkling2ImageProcessor

    items = load_items(a.data, a.singles, a.pairs, a.texts)
    processor = Inkling2ImageProcessor()
    trainer = [expand(item, processor) for item in items]
    port = int(os.environ.get("INK_PORT", "31000"))
    server = Server(a.model, a.mode, port, a.log, ["--enable-multimodal", *a.extra])
    res: dict = {"items": trainer, "extra": a.extra, "seconds": {}}

    def run(key, responses, n, workers):
        args = [
            (server, item, r, len(t["tokens"]), 1000 + i, n)
            for i, (item, t, r) in enumerate(zip(items, trainer, responses, strict=True))
        ]
        start = time.time()
        res[key] = run_many(request, args, workers)
        res["seconds"][key] = time.time() - start

    empty: list[list[int]] = [[] for _ in items]
    try:
        for suffix in ("", "_upd"):
            if suffix:
                res["weight_update"] = weight_update(server, a.model)
            run("gen_solo" + suffix, empty, a.max_new_tokens, 1)
            run("gen_conc" + suffix, empty, a.max_new_tokens, len(items))
            sampled = [g["tokens"] for g in res["gen_solo" + suffix]]
            run("prefill_solo" + suffix, sampled, 0, 1)
            run("prefill_conc" + suffix, sampled, 0, len(items))
    finally:
        server.close()
        torch.save(res, a.out)
    print(json.dumps({"out": a.out, "seconds": res["seconds"]}))


KEYS = ("gen_solo", "gen_conc", "prefill_solo", "prefill_conc")


def images_cut(items: list[dict], extra: list[str]) -> int:
    """Images that a request alone in the engine gets in two or more prefill chunks."""
    if "--chunked-prefill-size" not in extra:
        return 0
    size, cut = int(extra[extra.index("--chunked-prefill-size") + 1]), 0
    for item in items:
        start = 0
        for n in item["counts"]:
            first, last = item["positions"][start], item["positions"][start + n - 1]
            cut += first // size != last // size
            start += n
    return cut


def recompute(a) -> None:
    from rl_engine.integrations.common import inkling2_vision as V

    tower = V.load_tower(a.model, "cuda")
    probes = {path: torch.load(path, weights_only=False) for path in a.probe}
    report: dict = {}
    for suffix in ("", "_upd"):
        strict = _strict_model(a.model, bool(suffix))
        for path, res in probes.items():
            name = os.path.splitext(os.path.basename(path))[0]
            inputs = []
            for t in res["items"]:
                rows = None
                if t["counts"]:
                    patches = t["patches"].cuda()
                    encoded = V.encode_images(tower, patches, t["grids"])
                    V.record_images("trainer", patches, t["grids"], encoded)
                    rows = torch.cat(encoded)
                inputs.append(rows)
            for key in (k + suffix for k in KEYS):
                want = []
                for t, rows, got in zip(res["items"], inputs, res[key], strict=True):
                    tokens = torch.tensor(t["tokens"] + got["tokens"], device="cuda")
                    first = len(t["tokens"])
                    with torch.no_grad():
                        decoder_input = strict.embed(tokens)
                        if rows is not None:
                            decoder_input[torch.tensor(t["positions"], device="cuda")] = rows
                        logprob = strict.forward_full(
                            tokens,
                            torch.arange(len(tokens), device="cuda"),
                            targets=torch.cat((tokens[1:], tokens.new_full((1,), -100))),
                            decoder_input=decoder_input,
                        ).logprob
                    want.append(
                        {"tokens": got["tokens"], "logprobs": logprob[first - 1 : -1].tolist()}
                    )
                report[f"{name}:{key}_vs_forward_full"] = compare_lists(res[key], want)
            gen, conc = "gen_solo" + suffix, "gen_conc" + suffix
            report[f"{name}:{gen}_vs_{conc}"] = compare_lists(res[gen], res[conc])
            report[f"{name}:prompts"] = {
                "requests": len(res["items"]),
                "images": sum(len(t["counts"]) for t in res["items"]),
                "two_images": sum(len(t["counts"]) == 2 for t in res["items"]),
                "text_only": sum(not t["counts"] for t in res["items"]),
                "images_cut_by_a_chunk": images_cut(res["items"], res["extra"]),
            }
        del strict
        torch.cuda.empty_cache()
    if os.environ.get(V.READBACK_DIR):
        report["features"] = V.compare_records(V.read_records(os.environ[V.READBACK_DIR]))
    values = [r for k, r in report.items() if "_vs_" in k]
    bad = sum(r["bit_mismatch"] + r["token_mismatch_rows"] for r in values)
    bad += report.get("features", {}).get("mismatched_images", 0)
    report["pass"] = bad == 0 and all(r["values"] for r in values)
    print(json.dumps(report, indent=1))
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    raise SystemExit(0 if report["pass"] else 1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--mode", choices=("native", "strict"), default="strict")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="geo3k directory with geo3k_train.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--singles", type=int, default=16)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--texts", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="server flags")
    r = sub.add_parser("recompute")
    r.add_argument("--probe", required=True, nargs="+", help="outputs of probe")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"probe": probe, "recompute": recompute}[a.cmd](a)


if __name__ == "__main__":
    main()
