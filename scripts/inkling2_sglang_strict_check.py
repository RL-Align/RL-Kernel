#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-54 / INK-56 P3: single-engine SGLang probe for the strict Inkling-2-Mini binding.

Runs inside the Miles image (SGLang 99f0be56 + Miles partial-load patch), on one GPU,
or on N GPUs with ``--extra --tp-size N``.

``probe`` starts one SGLang server with the engine flags Miles uses and records,
for the first ``--n`` distinct prompts of a Miles rollout dump:

* prefill scores of the dumped sequences, one request at a time and 16 concurrent;
* sampled generations (temperature 1, per-prompt ``sampling_seed``) with their
  returned logprobs, one at a time and 16 concurrent;
* the same after one ``update_weights_from_tensor`` call (``flattened_bucket``)
  that rescales a few checkpoint tensors, including a fused ``qkvr`` shard and an
  AttnRes query;
* generation throughput of ``--tput-requests`` concurrent requests.

``--mode native`` runs stock SGLang; ``passthrough`` / ``strict`` load
``rl_engine.integrations.engines.rollout.sglang.inkling2_strict`` through
``SGLANG_EXTERNAL_MODEL_PACKAGE``. Every mode uses the same flags.

``recompute`` runs the shared strict model's ``forward_full`` (the trainer's
whole-sequence recompute) on every probed sequence, packed, and compares its
selected-token logprobs bitwise with what SGLang returned.

``--routes`` (INK-60) also asks for every request's routed experts
(``--enable-return-routed-experts``), adds a run whose requests are retracted half way, and
makes ``recompute`` compare the returned ``[tokens, 48 visits, 8]`` ids, in slot order, with
the routes of the same ``forward_full``. For a strict probe any difference is exit status 1.

``compare a.pt b.pt`` reports FP32 bit mismatches (+0.0 vs -0.0 counts) and token
mismatches between two probe outputs, key by key.
"""

import argparse
import base64
import concurrent.futures as cf
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import torch

PACKAGE = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "local-ink56"
# The engine flags Miles passes for this recipe (one TP1 engine per GPU).
SERVER_FLAGS = [
    "--trust-remote-code",
    "--random-seed",
    "1234",
    "--skip-server-warmup",
    "--mem-fraction-static",
    "0.55",
    "--page-size",
    "128",
    "--disable-radix-cache",
    "--attention-backend",
    "fa4",
    "--bf16-gemm-backend",
    "torch",
    "--cuda-graph-backend-prefill",
    "disabled",
    "--device",
    "cuda",
    "--enable-memory-saver",
    "--no-enable-decoder-swa-bounded-replay",
    "--lora-use-virtual-experts",
]
UPDATED = (
    "model.llm.layers.7.attn.wq_du.weight",
    "model.llm.layers.7.attn.attn_sink_proj.weight",
    "model.llm.attn_res.attn_queries.7",
    "model.llm.layers.13.mlp.experts.w13_weight",
    "model.llm.layers.20.mlp_norm.weight",
)


def load_items(rollout: str, n: int) -> list[dict]:
    samples = torch.load(rollout, weights_only=False)["samples"]
    seen, items = set(), []
    for s in samples:
        get = s.__getitem__ if isinstance(s, dict) else lambda k, s=s: getattr(s, k)
        toks, rl = list(get("tokens")), int(get("response_length"))
        prompt = tuple(toks[: len(toks) - rl])
        if rl <= 8 or prompt in seen:
            continue
        seen.add(prompt)
        items.append({"tokens": toks, "rl": rl})
    return items[:n]


class Server:
    def __init__(
        self, model: str, mode: str, port: int, log: str, extra: list[str], routes: bool = False
    ):
        env = dict(os.environ)
        self.routes = routes
        if routes:
            extra = ["--enable-return-routed-experts", *extra]
        if mode != "native":
            env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = PACKAGE
            env["RL_KERNEL_INKLING2_STRICT"] = "1" if mode == "strict" else "0"
            env["RL_KERNEL_INKLING2_SGLANG_MODE"] = mode
            # validation: check every strict KV slot against SGLang's own (costs host syncs)
            if env.get("RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH") != "1":  # the check syncs
                env.setdefault("RL_KERNEL_INKLING2_SGLANG_CHECK_SLOTS", "1")
            env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--admin-api-key",
            KEY,
            *SERVER_FLAGS,
            *extra,
        ]
        # The health poll below accepts whoever answers. With another server on this port (another
        # job on the same node) the probe would send it requests, weight updates included, while our
        # own server fails to bind.
        with socket.socket() as sock:
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_REUSEADDR, 1
            )  # a closed server's TIME_WAIT is free
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise SystemExit(f"port {port} is in use, refusing to start: {exc}") from exc
        self.port = port
        self.tp = int(extra[extra.index("--tp-size") + 1]) if "--tp-size" in extra else 1
        self.proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"server died, see {log}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                return
            except Exception:
                if time.time() - t0 > 1800:
                    raise SystemExit("server start timeout")
                time.sleep(5)

    def post(self, path: str, obj: dict, timeout: int = 1800) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(obj).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode()
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                return {"text": body[:200]}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read().decode()[:2000]}") from exc

    def get(self, path: str) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", headers={"Authorization": f"Bearer {KEY}"}
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return {"status": r.status, "body": r.read().decode()[:200]}

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(90)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def returned_routes(meta: dict, rows: int) -> torch.Tensor:
    """``[rows, layers, 8]`` ids of a response, with the layer count the server sent."""
    ids = torch.frombuffer(bytearray(base64.b64decode(meta["routed_experts"])), dtype=torch.int32)
    return ids.view(rows, -1, 8)


def score(server: Server, it: dict):
    """Prefill logprobs of the dumped response tokens (FP32 values as returned)."""
    pl = len(it["tokens"]) - it["rl"]
    out = server.post(
        "/generate",
        {
            "input_ids": it["tokens"],
            "return_logprob": True,
            "return_routed_experts": server.routes,
            "logprob_start_len": pl - 1,
            "sampling_params": {
                "max_new_tokens": 0,
                "temperature": 0,
                "skip_special_tokens": False,
            },
        },
    )
    logprobs = [x[0] for x in out["meta_info"]["input_token_logprobs"]][-it["rl"] :]
    if not server.routes:
        return logprobs
    routes = returned_routes(out["meta_info"], len(it["tokens"]) - 1)
    return {"tokens": it["tokens"], "logprobs": logprobs, "routes": routes}


def generate(server: Server, it: dict, seed: int, n: int, ignore_eos: bool = False) -> dict:
    pl = len(it["tokens"]) - it["rl"]
    out = server.post(
        "/generate",
        {
            "input_ids": it["tokens"][:pl],
            "return_logprob": True,
            "return_routed_experts": server.routes,
            "sampling_params": {
                "max_new_tokens": n,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "sampling_seed": seed,
                "skip_special_tokens": False,
                "ignore_eos": ignore_eos,
            },
        },
    )
    rows = out["meta_info"]["output_token_logprobs"]
    res = {
        "prompt": it["tokens"][:pl],
        "tokens": [t for _, t, _ in rows],
        "logprobs": [lp for lp, _, _ in rows],
    }
    if server.routes:
        res["routes"] = returned_routes(out["meta_info"], pl + len(rows) - 1)
    return res


def run_many(fn, args: list, workers: int) -> list:
    if workers == 1:
        return [fn(*a) for a in args]
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda a: fn(*a), args))


def generate_retracted(server: Server, items: list[dict], n: int, delay: float) -> list[dict]:
    """Concurrent generations that SGLang retracts (KV dropped, prefilled again) half way."""
    with cf.ThreadPoolExecutor(len(items)) as ex:
        jobs = [ex.submit(generate, server, it, 3000 + i, n, True) for i, it in enumerate(items)]
        time.sleep(delay)
        server.post("/pause_generation", {"mode": "retract"})
        unfinished = sum(not j.done() for j in jobs)
        print("retracted; unfinished requests:", unfinished)
        server.post("/continue_generation", {})
        if not unfinished:
            raise SystemExit("every request had finished: use a smaller --retract-after")
        return [j.result() for j in jobs]


def weight_update(server: Server, model: str) -> dict:
    """The Miles weight-update session with one ``flattened_bucket`` per tensor.

    The rescale runs on the CPU (IEEE FP32 multiply, round to BF16: the same bits as
    ``recompute``'s GPU version) and each tensor reaches the GPU only while its bucket
    is sent, so the probe needs at most one tensor's memory next to the server. As in Miles,
    every rank of the server gets its own copy, on its own GPU.
    """
    from safetensors import safe_open
    from sglang.srt.utils import MultiprocessingSerializer

    try:
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket
    except ImportError:
        from sglang.srt.model_executor.model_runner import FlattenedTensorBucket

    index = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
    # The session Miles opens around every sync (updater.update_weights).
    results = [server.post("/pause_generation", {"mode": "retract"})]
    results.append(server.get("/flush_cache"))
    results.append(server.post("/begin_weight_update", {"selector": "all", "sync_base": True}))
    for name in UPDATED:
        with safe_open(f"{model}/{index[name]}", "pt", device="cpu") as f:
            w = f.get_tensor(name)
        # deterministic elementwise rescale: identical bits in every run
        new = (w.float() * 1.0625).to(w.dtype)
        data = []
        for rank in range(server.tp):
            bucket = FlattenedTensorBucket(named_tensors=[(name, new.cuda(rank))])
            data.append(
                {
                    "flattened_tensor": bucket.get_flattened_tensor(),
                    "metadata": bucket.get_metadata(),
                }
            )
            torch.cuda.synchronize(rank)
        results.append(
            server.post(
                "/update_weights_from_tensor",
                {
                    "serialized_named_tensors": [
                        MultiprocessingSerializer.serialize(d, output_str=True) for d in data
                    ],
                    "load_format": "flattened_bucket",
                    "selector": "all",
                },
            )
        )
        del bucket, data
        torch.cuda.empty_cache()
    results.append(server.post("/end_weight_update", {"expected_lora_checksums": None}))
    results.append(server.post("/continue_generation", {}))
    return {"updated": list(UPDATED), "responses": results}


def probe(a) -> None:
    items = load_items(a.rollout, a.n)
    port = int(os.environ.get("INK_PORT", "31000"))
    server = Server(a.model, a.mode, port, a.log, a.extra, a.routes)
    res: dict = {"mode": a.mode, "n": len(items), "max_new_tokens": a.max_new_tokens}
    res["routes"] = a.routes
    try:
        gen_args = [(server, it, 1000 + i, a.max_new_tokens) for i, it in enumerate(items[:16])]
        timing = res["seconds"] = {}
        for key, fn, args, workers in (
            ("prefill_solo", score, [(server, it) for it in items], 1),
            ("prefill_conc16", score, [(server, it) for it in items], 16),
            ("gen_solo", generate, gen_args, 1),
            ("gen_conc16", generate, gen_args, 16),
        ):
            t0 = time.time()
            res[key] = run_many(fn, args, workers)
            timing[key] = time.time() - t0
        if a.routes:
            res["gen_retract"] = generate_retracted(server, items[:16], 256, a.retract_after)
        timing["prefill_tokens"] = sum(len(it["tokens"]) for it in items)
        nreq = a.tput_requests
        t0 = time.time()
        tput = run_many(
            generate,
            [(server, it, 2000 + i, a.tput_tokens) for i, it in enumerate((items * nreq)[:nreq])],
            nreq,
        )
        dt = time.time() - t0
        ntok = sum(len(g["tokens"]) for g in tput)
        res["throughput"] = {
            "requests": nreq,
            "tokens": ntok,
            "seconds": dt,
            "tokens_per_s": ntok / dt,
        }
        res["gen_tput"] = tput
        if a.no_update:
            return
        res["weight_update"] = weight_update(server, a.model)
        res["prefill_solo_upd"] = run_many(score, [(server, it) for it in items], 1)
        res["gen_solo_upd"] = run_many(generate, gen_args, 1)
        res["gen_conc16_upd"] = run_many(generate, gen_args, 16)
    finally:
        server.close()
        torch.save(res, a.out)
    print(
        json.dumps(
            {
                "out": a.out,
                "throughput": res.get("throughput"),
                "weight_update": res.get("weight_update"),
            },
            indent=1,
        )
    )


def bits(values: list) -> torch.Tensor:
    return torch.tensor(
        [float("nan") if v is None else v for v in values], dtype=torch.float32
    ).view(torch.int32)


def compare_lists(x: list, y: list) -> dict:
    out = {"rows": len(x), "values": 0, "bit_mismatch": 0, "token_mismatch_rows": 0}
    for u, v in zip(x, y, strict=True):
        if isinstance(u, dict):
            if u["tokens"] != v["tokens"]:
                out["token_mismatch_rows"] += 1
                continue
            u, v = u["logprobs"], v["logprobs"]
        out["values"] += len(u)
        out["bit_mismatch"] += int((bits(u) != bits(v)).sum())
        if u:
            d = (bits(u).view(torch.float32) - bits(v).view(torch.float32)).abs()
            out["sum_abs"] = out.get("sum_abs", 0.0) + float(d.sum())
            out["max_abs"] = max(out.get("max_abs", 0.0), float(d.max()))
    if out["values"]:
        out["mean_abs"] = out.pop("sum_abs", 0.0) / out["values"]
    return out


def compare(a) -> None:
    x, y = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
    keys = (
        "prefill_solo",
        "prefill_conc16",
        "gen_solo",
        "gen_conc16",
        "prefill_solo_upd",
        "gen_solo_upd",
        "gen_conc16_upd",
    )
    report = {k: compare_lists(x[k], y[k]) for k in keys if k in x and k in y}
    for label, side in (("a", x), ("b", y)):
        for p, q in (
            ("prefill_solo", "prefill_conc16"),
            ("gen_solo", "gen_conc16"),
            ("gen_solo_upd", "gen_conc16_upd"),
        ):
            if p in side and q in side:
                report[f"{label}:{p}_vs_{q}"] = compare_lists(side[p], side[q])
    print(json.dumps(report, indent=1))


def _strict_model(model: str, updated: bool):
    """The shared strict model on the checkpoint (optionally after the probe's update)."""
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict.env import pin_ptxas

    pin_ptxas()  # assemble the strict kernels with the ptxas the engine uses
    from safetensors import safe_open

    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict.weights import (
        strict_weights_from,
    )
    from rl_engine.models.inkling2.strict import StrictInkling2Config, StrictInkling2Model

    index = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
    tensors = {}
    for file in sorted({f for n, f in index.items() if n.startswith("model.llm.")}):
        with safe_open(f"{model}/{file}", "pt", device="cuda") as f:
            for n in f.keys():
                if n.startswith("model.llm."):
                    tensors[n] = f.get_tensor(n)
    if updated:
        for n in UPDATED:
            tensors[n] = (tensors[n].float() * 1.0625).to(tensors[n].dtype)
    config = StrictInkling2Config.from_hf(model)
    weights = strict_weights_from(config, lambda n: tensors["model.llm." + n])
    return StrictInkling2Model(weights)


def _full_logprobs(
    strict, seqs: list[tuple[list[int], int]], pack_tokens: int
) -> tuple[list[list[float]], list[torch.Tensor]]:
    """forward_full over packed sequences; for each (tokens, first) the logprobs of
    tokens[first:] (row i scores tokens[i + 1]) and the routes of tokens[:-1]."""
    out: list = [None] * len(seqs)
    routes: list = [None] * len(seqs)
    order = list(range(len(seqs)))
    while order:
        pack, total = [], 0
        while order and (not pack or total + len(seqs[order[0]][0]) <= pack_tokens):
            i = order.pop(0)
            pack.append(i)
            total += len(seqs[i][0])
        toks, pos, tgt = [], [], []
        for i in pack:
            t = seqs[i][0]
            toks += t
            pos += list(range(len(t)))
            tgt += t[1:] + [-100]
        res = strict.forward_full(
            torch.tensor(toks, device="cuda"),
            torch.tensor(pos, device="cuda"),
            targets=torch.tensor(tgt, device="cuda"),
        )
        lp, ids, start = res.logprob.float().cpu(), res.routes.cpu(), 0
        for i in pack:
            t, first = seqs[i]
            out[i] = lp[start + first - 1 : start + len(t) - 1].tolist()
            routes[i] = ids[start : start + len(t) - 1]
            start += len(t)
    return out, routes


def compare_routes(got: list[torch.Tensor], ref: list[torch.Tensor]) -> dict:
    """Returned ids against the strict model's own, per (token, visit) row of eight."""
    out: dict = {
        "ok": False,
        "requests": len(got),
        "layers": sorted({g.shape[1] for g in got}),
        "tokens": sum(len(g) for g in got),
        "all_zero_tokens": sum(int((g == 0).flatten(1).all(1).sum()) for g in got),
    }
    if any(g.shape != r.shape for g, r in zip(got, ref, strict=True)):
        return {**out, "shape_mismatch": True}
    x, y = torch.cat(got), torch.cat(ref)
    out["rows"] = x.shape[0] * x.shape[1]
    out["slot_order_mismatch_rows"] = int((x != y).any(-1).sum())
    out["expert_set_mismatch_rows"] = int((x.sort(-1).values != y.sort(-1).values).any(-1).sum())
    out["ok"] = not out["slot_order_mismatch_rows"] and not out["all_zero_tokens"]
    return out


def recompute(a) -> None:
    """Training-side recompute: strict forward_full on every probed sequence."""
    res = torch.load(a.probe, weights_only=False)
    report = {}
    for updated in (False, True):
        keys = (
            [
                k
                for k in (
                    "prefill_solo",
                    "prefill_conc16",
                    "gen_solo",
                    "gen_conc16",
                    "gen_retract",
                    "gen_tput",
                )
                if k in res
            ]
            if not updated
            else [k for k in ("prefill_solo_upd", "gen_solo_upd", "gen_conc16_upd") if k in res]
        )
        if not keys:
            continue
        strict = _strict_model(a.model, updated)
        items = load_items(a.rollout, res["n"])
        for k in keys:
            if k.startswith("prefill"):
                seqs = [(it["tokens"], len(it["tokens"]) - it["rl"]) for it in items]
                got = [g["logprobs"] if isinstance(g, dict) else g for g in res[k]]
            else:
                seqs = [(g["prompt"] + g["tokens"], len(g["prompt"])) for g in res[k]]
                got = [g["logprobs"] for g in res[k]]
            t0 = time.time()
            ref, ref_routes = _full_logprobs(strict, seqs, a.pack_tokens)
            report[f"{k}_vs_forward_full"] = compare_lists(got, ref)
            report[f"{k}_vs_forward_full"]["seconds"] = time.time() - t0
            if res.get("routes"):
                report[f"{k}_routes"] = compare_routes([g["routes"] for g in res[k]], ref_routes)
        del strict
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=1))
    json.dump(report, open(a.out, "w"), indent=1)
    if res["mode"] == "strict" and not all(r.get("ok", True) for r in report.values()):
        raise SystemExit("returned routes differ from forward_full")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--mode", choices=("native", "passthrough", "strict"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--rollout", required=True, help="Miles dump rollout_data/<step>.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--tput-tokens", type=int, default=256)
    p.add_argument("--tput-requests", type=int, default=64)
    p.add_argument("--routes", action="store_true", help="return and record routed experts")
    p.add_argument("--retract-after", type=float, default=2.0, help="seconds, with --routes")
    p.add_argument("--no-update", action="store_true", help="skip the weight-update part")
    p.add_argument(
        "--extra",
        nargs=argparse.REMAINDER,
        default=[],
        help="additional server flags, e.g. --disable-cuda-graph",
    )
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    r = sub.add_parser("recompute")
    r.add_argument("--probe", required=True, help="output of probe")
    r.add_argument("--model", required=True)
    r.add_argument("--rollout", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--pack-tokens", type=int, default=16384)
    a = ap.parse_args()
    {"probe": probe, "compare": compare, "recompute": recompute}[a.cmd](a)


if __name__ == "__main__":
    main()
