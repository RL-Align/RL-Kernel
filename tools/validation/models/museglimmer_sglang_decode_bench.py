# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Decode throughput of one SGLang server arm (plan item 25 speed check).

Arms (``--arm``):

* ``strict-graph``: strict Muse Glimmer, ``RL_KERNEL_MUSE_SGLANG_GRAPHS=decode`` (decode CUDA graphs up to
  ``--max-bs``, prefill eager), the strict flags otherwise;
* ``strict-eager``: strict Muse Glimmer, both graph phases disabled (the v1 strict flags);
* ``native``: plain SGLang, no external model package, SGLang's defaults (decode CUDA graph on, radix
  cache on, page size 1, its own attention backend); only the model / dtype / context / memory flags are
  shared with the strict arms.

Measures (temperature 1, ``ignore_eos``, ``return_logprob`` as Miles asks): batch-1 decode output tok/s
(one request at a time, median of ``--reps``) and concurrency-``--conc`` output tok/s (all requests sent
at once, median of ``--reps`` rounds), after a warm-up. Writes one JSON with the numbers and the argv.

    gpu_run.sh --priority any1 600 $PY tools/validation/models/museglimmer_sglang_decode_bench.py \
        --cut <cut> --arm strict-graph --out <dir>
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from rl_engine.backends.extension import sm100_build  # noqa: E402

PY = sys.executable
TOKENIZERS = {"1.0": Path.home() / "models/Muse-Glimmer-30B", "1.5": Path.home() / "models/Muse-Glimmer-1.5-30B"}
SHARED = ["--tp-size", "1", "--language-model-only", "--dtype", "bfloat16", "--context-length", "40960",
          "--mem-fraction-static", "0.6", "--skip-server-warmup", "--log-level", "info"]
STRICT = ["--kv-cache-dtype", "bfloat16", "--page-size", "16", "--disable-radix-cache",
          "--disable-prefill-cuda-graph", "--disable-hybrid-swa-memory", "--chunked-prefill-size", "512"]


def variant(cut: str) -> str:
    cfg = json.loads((Path(cut) / "config.json").read_text())
    text = json.dumps(cfg)
    return "1.5" if "1.5" in Path(cut).name or "m15" in Path(cut).name or '"glimmer_1_5"' in text else "1.0"


def arm_argv(arm: str, cut: str, port: int, max_bs: int, chunk: int = 512) -> tuple[list[str], dict]:
    argv = [PY, "-s", "-m", "sglang.launch_server", "--model-path", cut, "--host", "127.0.0.1", "--port", str(port),
            "--tokenizer-path", str(TOKENIZERS[variant(cut)]), *SHARED]
    env = dict(os.environ)
    if arm == "native":
        for k in list(env):
            if k.startswith("RL_KERNEL_MUSE_") or k == "SGLANG_EXTERNAL_MODEL_PACKAGE":
                env.pop(k)
        return argv, env
    env.update(SGLANG_EXTERNAL_MODEL_PACKAGE="rl_engine.integrations.engines.rollout.sglang.models",
               RL_KERNEL_MUSE_SGLANG_MODE="strict",
               PYTHONPATH=str(REPO) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""))
    argv += STRICT[:-1] + [str(chunk)]
    if sm100_build():
        argv.append("--disable-flashinfer-autotune")
    if arm == "strict-graph":
        env["RL_KERNEL_MUSE_SGLANG_GRAPHS"] = "decode"
        argv += ["--cuda-graph-backend-decode", "full", "--cuda-graph-max-bs-decode", str(max_bs)]
    elif arm == "strict-eager":
        env["RL_KERNEL_MUSE_SGLANG_GRAPHS"] = "eager"
        argv += ["--disable-decode-cuda-graph"]
    else:
        raise ValueError(arm)
    return argv, env


def post(url: str, body: dict, timeout: float = 600) -> dict:
    import requests

    r = requests.post(url + "/generate", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def one(url: str, ids: list[int], new: int) -> int:
    out = post(url, {"input_ids": ids, "return_logprob": True,
                     "sampling_params": {"max_new_tokens": new, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                                         "ignore_eos": True}})
    meta = out["meta_info"]
    n = int(meta["completion_tokens"])
    if n != new:
        raise RuntimeError(f"asked {new} tokens, got {n}")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True)
    ap.add_argument("--arm", choices=("strict-graph", "strict-eager", "native"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=31911)
    ap.add_argument("--max-bs", type=int, default=64)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--b1-prompt", type=int, default=128)
    ap.add_argument("--b1-new", type=int, default=512)
    ap.add_argument("--c-prompt", type=int, default=256)
    ap.add_argument("--c-new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=512, help="strict arms' --chunked-prefill-size (recipe: 512)")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--py-spy", type=float, default=0, help="record the scheduler for this many seconds of the b1 phase")
    ap.add_argument("--load-timeout", type=float, default=500)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(a.cut).name}-{a.arm}{a.tag_suffix}"
    argv, env = arm_argv(a.arm, a.cut, a.port, a.max_bs, a.chunk)
    spy = None
    if a.py_spy:
        # an ancestor of the scheduler (ptrace_scope 1): py-spy launches the server; stopped by SIGINT
        spy = out / f"{tag}.pyspy.txt"
        argv = [str(Path(PY).parent / "py-spy"), "record", "--subprocesses", "--nonblocking", "-r", "100", "-f", "raw",
                "-o", str(spy), "--", *argv]
    log = open(out / f"{tag}.server.log", "w")
    log.write("argv: " + " ".join(argv) + "\n")
    log.flush()
    p = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{a.port}"
    res: dict = {"tag": tag, "arm": a.arm, "cut": a.cut, "argv": argv,
                 "env": {k: v for k, v in env.items() if k.startswith(("RL_KERNEL_MUSE_", "SGLANG_EXTERNAL", "CUBLAS"))}}
    try:
        import requests

        t0 = time.time()
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"server exited rc={p.returncode}")
            try:
                if requests.get(url + "/health", timeout=5).status_code == 200:
                    break
            except Exception:
                pass
            if time.time() - t0 > a.load_timeout:
                raise RuntimeError("server load timeout")
            time.sleep(2)
        res["ready_s"] = time.time() - t0
        rng = random.Random(7)

        def prompt(n: int) -> list[int]:
            return [rng.randrange(1000, 60000) for _ in range(n)]

        # warm-up: batch 1 and the concurrent round once
        one(url, prompt(a.b1_prompt), 32)
        with cf.ThreadPoolExecutor(a.conc) as ex:
            list(ex.map(lambda _: one(url, prompt(a.c_prompt), 16), range(a.conc)))
        b1 = []
        for _ in range(a.reps):
            ids = prompt(a.b1_prompt)
            t = time.perf_counter()
            n = one(url, ids, a.b1_new)
            b1.append(n / (time.perf_counter() - t))
        conc = []
        for _ in range(a.reps):
            prompts = [prompt(a.c_prompt) for _ in range(a.conc)]
            t = time.perf_counter()
            with cf.ThreadPoolExecutor(a.conc) as ex:
                ns = list(ex.map(lambda ids: one(url, ids, a.c_new), prompts))
            conc.append(sum(ns) / (time.perf_counter() - t))
        res.update(b1_tok_s=statistics.median(b1), b1_runs=b1, conc_tok_s=statistics.median(conc), conc_runs=conc,
                   b1={"prompt": a.b1_prompt, "new": a.b1_new}, concurrency={"n": a.conc, "prompt": a.c_prompt,
                                                                              "new": a.c_new})
        res["status"] = "OK"
    except Exception as exc:
        res["status"] = "ERROR"
        res["error"] = repr(exc)[-2000:]
    finally:
        if spy is not None:
            try:
                os.kill(p.pid, signal.SIGINT)
                time.sleep(15)
            except Exception:
                pass
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(30)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
        log.close()
    text = (out / f"{tag}.server.log").read_text(errors="replace")
    res["graph_capture_lines"] = [ln[-160:] for ln in text.splitlines() if "decode CUDA graph end" in ln][-1:]
    res["strict_marker"] = any("RLK strict MuseGlimmer contract=" in ln for ln in text.splitlines())
    (out / f"{tag}.bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("tag", "status", "b1_tok_s", "conc_tok_s", "ready_s", "error")}))
    return 0 if res["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
