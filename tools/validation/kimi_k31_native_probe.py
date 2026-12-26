# SPDX-License-Identifier: Apache-2.0
"""RFC #924 row 03: score fixed tokens on the live SGLang rollout engines in every rollout.

Native Miles samples new tokens every rollout, so its own logs never show the same token scored
before and after an update. This sidecar does that from outside: once per rollout window (the
engines' access log shows Miles' own generate requests completing after the latest memory release,
so the KV cache is resident) it scores a fixed set of
prompt + response token ids with the request Miles itself uses for prefill scoring (``input_ids``,
``max_new_tokens`` 0, ``return_logprob``, ``logprob_start_len`` one before the response,
``lora_path`` = Miles' single adapter ``miles_lora``). It only reads: a handful of prefill
requests next to the rollout's own, no weight, flag or state of the run is touched.

    python -m tools.validation.kimi_k31_native_probe make-tokens --tokenizer <ckpt> \
        --data <dapo-math-17k.jsonl> --out probe_tokens.json
    python -m tools.validation.kimi_k31_native_probe watch --tokens probe_tokens.json \
        --log <run>/native.log --out <run>/probe.jsonl --until <run>/exit.json

Each output line: ``{"window", "weight_version", "engine", "time", "rows": [{"id", "token_ids",
"logprobs", "bits"}]}``; ``bits`` are the FP32 bit patterns of the logprobs (hex).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ADAPTER = "miles_lora"
URL = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}")
# a short, fixed answer scored after each prompt; the same token ids at every version
ANSWER = "Let me work through this step by step. The answer is \\boxed{42}."


def fp32_bits(value: float) -> str:
    return struct.pack(">f", value).hex()


def payload(row: dict[str, Any]) -> dict[str, Any]:
    ids, prompt_len = row["input_ids"], row["prompt_len"]
    if not 0 < prompt_len < len(ids):
        raise ValueError("probe row needs prompt and response tokens")
    return {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": 0, "temperature": 0, "skip_special_tokens": False},
        "return_logprob": True,
        "logprob_start_len": prompt_len - 1,
        "lora_path": ADAPTER,
    }


def response_logprobs(row: dict[str, Any], meta: dict[str, Any]) -> tuple[list[int], list[float]]:
    """The response tail of ``input_token_logprobs``, checked against the sent token ids."""
    items = meta.get("input_token_logprobs") or []
    n = len(row["input_ids"]) - row["prompt_len"]
    tail = items[-n:]
    tokens = [int(x[1]) for x in tail]
    if len(tail) != n or tokens != row["input_ids"][-n:]:
        raise ValueError("probe token alignment mismatch")
    values = [x[0] for x in tail]
    if any(v is None for v in values):
        raise ValueError("engine returned no logprob for a response token")
    return tokens, [float(v) for v in values]


def _http(url: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (cluster-local)
        return json.loads(resp.read())


def discover(log: Path) -> list[str]:
    """Every http://ip:port the run's log names; the ones answering /model_info are engines."""
    if not log.exists():
        return []
    return sorted(set(URL.findall(log.read_text(errors="replace"))))


def score(engine: str, rows: list[dict[str, Any]], timeout: float) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        meta = _http(f"{engine}/generate", payload(row), timeout=timeout)["meta_info"]
        tokens, values = response_logprobs(row, meta)
        out.append(
            {
                "id": row["id"],
                "token_ids": tokens,
                "logprobs": values,
                "bits": [fp32_bits(v) for v in values],
            }
        )
    return out


RELEASE = re.compile(r'"POST /release_memory_occupation HTTP/1\.1" 200')
GENERATE_OK = re.compile(r'"POST /generate HTTP/1\.1" 200')


def rollout_window(log_text: str, own_since_release: int) -> tuple[int, int]:
    """(window, Miles generate completions in it) from the engines' access log.

    A colocated engine releases its memory before every weight sync and serves ``/generate`` only
    once Miles resumed it for a rollout. The window is the number of releases seen so far; Miles'
    own completed generate requests after the last release (minus the probe's) show the rollout is
    running, so its KV cache is resident. Probing at any other time (released KV cache) crashes the
    scheduler.
    """
    releases = list(RELEASE.finditer(log_text))
    since = releases[-1].end() if releases else 0
    done = len(GENERATE_OK.findall(log_text, since))
    return len(releases), max(0, done - own_since_release)


def watch(a: argparse.Namespace) -> int:
    rows = json.loads(Path(a.tokens).read_text())["rows"]
    done: set[tuple[str, int]] = set()
    own: dict[int, int] = {}
    out, log = Path(a.out), Path(a.log)
    deadline = time.time() + a.max_hours * 3600
    while time.time() < deadline and not (a.until and Path(a.until).exists()):
        text = log.read_text(errors="replace") if log.exists() else ""
        for engine in discover(log) + list(a.engine or []):
            window, running = rollout_window(text, own.get(len(RELEASE.findall(text)), 0))
            if (engine, window) in done or running < a.min_rollout_requests:
                continue
            try:
                version = str(_http(f"{engine}/model_info", timeout=5)["weight_version"])
            except (urllib.error.URLError, OSError, KeyError, ValueError):
                continue
            own[window] = own.get(window, 0) + len(rows)
            try:
                scored = score(engine, rows, a.timeout)
            except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
                print(f"probe {engine} window {window}: {exc}", file=sys.stderr)
                done.add((engine, window))  # never retry inside a window
                continue
            # a release during scoring means the window closed: keep nothing from it
            text = log.read_text(errors="replace")
            if len(RELEASE.findall(text)) != window:
                done.add((engine, window))
                continue
            done.add((engine, window))
            record = {
                "window": window,
                "weight_version": version,
                "engine": engine,
                "time": time.time(),
                "rows": scored,
            }
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"probe {engine} window {window}: {len(scored)} rows", file=sys.stderr)
        time.sleep(a.interval)
    return 0


def make_tokens(a: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    answer = tok.encode(ANSWER, add_special_tokens=False)
    rows: list[dict[str, Any]] = []
    with open(a.data) as f:
        for i, line in enumerate(f):
            if len(rows) == a.n:
                break
            prompt = json.loads(line)[a.input_key]
            messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            rows.append(
                {"id": f"dapo-{i}", "input_ids": list(ids) + answer, "prompt_len": len(ids)}
            )
    Path(a.out).write_text(
        json.dumps({"schema": "kimi-k31.native-probe-tokens.v1", "answer": ANSWER, "rows": rows})
        + "\n"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-tokens")
    m.add_argument("--tokenizer", required=True)
    m.add_argument("--data", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, default=4)
    m.add_argument("--input-key", default="prompt")
    w = sub.add_parser("watch")
    w.add_argument("--tokens", required=True)
    w.add_argument("--log", required=True)
    w.add_argument("--engine", action="append", help="extra engine URL besides the log's")
    w.add_argument("--out", required=True)
    w.add_argument("--until", help="stop once this file exists")
    w.add_argument("--interval", type=float, default=10.0)
    w.add_argument("--timeout", type=float, default=600.0)
    w.add_argument("--max-hours", type=float, default=12.0)
    w.add_argument(
        "--min-rollout-requests",
        type=int,
        default=1,
        help="Miles generate completions in the current window before probing",
    )
    a = p.parse_args(argv)
    return make_tokens(a) if a.cmd == "make-tokens" else watch(a)


if __name__ == "__main__":
    sys.exit(main())
