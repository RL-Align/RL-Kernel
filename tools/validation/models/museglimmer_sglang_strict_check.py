# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict SGLang Muse Glimmer vs L1 reference probe (plan W5, milestones M1a / M1b).

Ported from [I] origin/test-Inkling ae646522b ``scripts/inkling2_sglang_strict_check.py``
(:162-260 server + requests, :365-458 recompute and bitwise compare), adapted to Muse and to
the run-first method: ONE warm server per (cut, mode) serves every probe mode, ONE reference
process loads the cut once and recomputes every sequence with L1 ``forward_train`` +
``MuseHead.selected_logprob`` (the trainer's function), with an on-disk cache keyed by
(cut, tokens, adapter, contract id).

    gpu_run.sh --priority 0,1 900 $PY tools/validation/models/museglimmer_sglang_strict_check.py \
        job --cut <cut dir> --mode strict --out <dir> [--probes score,solo,concurrent,chunked,decode]

``job``: server on the first visible GPU, probes, server down, reference on the second GPU,
compare. Gate (plan item 16/22): int32 view of FP32 logprobs, position 0 skipped, equal
compared-token counts, FP64 k3 reported (``logprob_gate.compare_logprobs``).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
STRICT_FLAGS = [
    "--tp-size", "1", "--language-model-only", "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16",
    "--page-size", "16", "--disable-radix-cache", "--disable-prefill-cuda-graph",
    "--disable-decode-cuda-graph", "--disable-hybrid-swa-memory",
]
PROBES = ("score", "solo", "concurrent", "chunked", "decode")


# ----------------------------------------------------------------------------- server
def server_env(mode: str, readback: str, extra: dict[str, str]) -> dict[str, str]:
    e = dict(os.environ)
    e.update(
        SGLANG_EXTERNAL_MODEL_PACKAGE="rl_engine.integrations.engines.rollout.sglang.models",
        RL_KERNEL_MUSE_SGLANG_MODE=mode,
        RL_KERNEL_MUSE_READBACK_DIR=readback,
        PYTHONPATH=str(REPO) + (":" + e["PYTHONPATH"] if e.get("PYTHONPATH") else ""),
    )
    e.update(extra)
    return e


TOKENIZERS = {"1.0": Path.home() / "models/Muse-Glimmer-30B", "1.5": Path.home() / "models/Muse-Glimmer-1.5-30B"}


def cut_variant(cut: str) -> str:
    prov = Path(cut) / "muse_glimmer_provenance.json"
    return json.loads(prov.read_text())["variant"] if prov.is_file() else ("1.5" if "1.5" in cut else "1.0")


def start_server(cut: str, port: int, mode: str, log: Path, readback: str, extra_env: dict, extra_args: list[str]):
    argv = [PY, "-m", "sglang.launch_server", "--model-path", cut, "--host", "127.0.0.1", "--port", str(port),
            "--tokenizer-path", str(TOKENIZERS[cut_variant(cut)]),
            "--log-level", "info", *STRICT_FLAGS, "--context-length", "40960", "--chunked-prefill-size", "512",
            "--mem-fraction-static", "0.6", *extra_args]
    f = open(log, "w")
    f.write("argv: " + " ".join(argv) + "\n")
    f.flush()
    p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=server_env(mode, readback, extra_env),
                         cwd=str(REPO), start_new_session=True)
    return p, argv


def stop_server(p) -> None:
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(60)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


def wait_ready(url: str, p, timeout: float, log: Path) -> float:
    import requests

    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            raise RuntimeError(f"server died rc={p.returncode}; tail:\n" + "".join(open(log).readlines()[-40:]))
        try:
            if requests.get(url + "/health", timeout=5).status_code == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("server not ready")


def generate(url: str, body: dict, timeout: float = 900) -> dict:
    import requests

    r = requests.post(url + "/generate", json=body, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"/generate HTTP {r.status_code}: {r.text[:1500]}")
    return r.json()


# ----------------------------------------------------------------------------- probes
def prompt(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1000, 150000) for _ in range(n)]


def sp(max_new: int, seed: int) -> dict:
    return {"max_new_tokens": max_new, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "ignore_eos": True,
            "sampling_seed": seed}


def pack(req_ids: list[int], out: dict) -> dict:
    mi = out["meta_info"]
    inp = mi.get("input_token_logprobs") or []
    outp = mi.get("output_token_logprobs") or []
    return {
        "prompt": req_ids,
        "output": [int(t) for _, t, *_ in outp],
        "input_lp": [None if v is None else float(v).hex() for v, *_ in inp],
        "output_lp": [None if v is None else float(v).hex() for v, *_ in outp],
        "input_ids_echo": [int(t) for _, t, *_ in inp],
    }


def run_probes(url: str, probes: list[str], seed: int, lora: str | None = None) -> dict:
    rng = random.Random(seed)
    res: dict = {}

    def one(ids, max_new, s, start=0):
        body = {"input_ids": ids, "sampling_params": sp(max_new, s), "return_logprob": True,
                "logprob_start_len": start}
        if lora:
            body["lora_path"] = lora
        return pack(ids, generate(url, body))

    for name in probes:
        t0 = time.time()
        if name == "score":
            items = [one(prompt(rng, 300), 1, seed)]
        elif name == "solo":
            items = [one(prompt(rng, 64), 64, seed + 1)]
        elif name == "concurrent":
            ps = [prompt(rng, rng.randrange(16, 200)) for _ in range(16)]
            with cf.ThreadPoolExecutor(16) as ex:
                items = list(ex.map(lambda i: one(ps[i], 64, seed + 100 + i), range(16)))
        elif name == "chunked":
            items = [one(prompt(rng, 2600), 16, seed + 2)]
        elif name == "decode":
            ps = [prompt(rng, 32) for _ in range(4)]
            lens = [64, 128, 256, 512]
            with cf.ThreadPoolExecutor(4) as ex:
                items = list(ex.map(lambda i: one(ps[i], lens[i], seed + 200 + i), range(4)))
        else:
            raise ValueError(name)
        dt = time.time() - t0
        ntok_out = sum(len(x["output"]) for x in items)
        ntok_in = sum(len(x["prompt"]) for x in items)
        res[name] = {"items": items, "wall_s": dt, "out_tokens": ntok_out, "in_tokens": ntok_in,
                     "out_tok_s": ntok_out / dt, "total_tok_s": (ntok_out + ntok_in) / dt}
        print(f"[probe] {name}: {len(items)} req, in {ntok_in} out {ntok_out} tok, {dt:.2f}s", flush=True)
    return res


# ----------------------------------------------------------------------------- reference
def _hex_to_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<f", float.fromhex(h)))[0]


def reference(cut: str, probes_json: Path, out_json: Path, cache_dir: Path, adapter: str | None = None) -> None:
    import torch

    from rl_engine.integrations.engines.rollout.sglang import env as senv
    from rl_engine.models.muse_glimmer.loader import PROVENANCE_FILE
    from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights
    from rl_engine.models.muse_glimmer.paged import MuseStepLayout

    prov = json.loads((Path(cut) / PROVENANCE_FILE).read_text())
    t0 = time.time()
    weights = MuseWeights.from_checkpoint(cut, prov["variant"], layers=prov["layers"], device="cuda")
    model = MuseModel(weights, backend=senv.backend())
    adapter_sha = None
    if adapter:
        from rl_engine.models.muse_glimmer.lora import MuseLoraConfig, install_adapters  # noqa: F401
        blob = torch.load(adapter, map_location="cpu")
        install_adapters(model, blob["tensors"], MuseLoraConfig.from_peft_config(blob["peft_config"]),
                         weight_version=int(blob.get("weight_version", 1)))
        adapter_sha = model.lora.sha256
    contract = senv.contract_id(model)
    load_s = time.time() - t0
    data = json.loads(probes_json.read_text())
    cut_key = hashlib.sha256((Path(cut) / PROVENANCE_FILE).read_bytes()).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"contract": contract, "load_s": load_s, "adapter_sha256": adapter_sha, "probes": {}}
    t1 = time.time()
    n_seq = n_tok = hits = 0
    for name, probe in data["probes"].items():
        lps = []
        for item in probe["items"]:
            seq = item["prompt"] + item["output"]
            key = hashlib.sha256(json.dumps([cut_key, seq, adapter_sha, contract]).encode()).hexdigest()[:24]
            path = cache_dir / f"{cut_key}-{key}.pt"
            if path.exists():
                lp = torch.load(path)
                hits += 1
            else:
                ids = torch.tensor(seq, dtype=torch.int64, device="cuda")
                layout = MuseStepLayout.from_lens([len(seq)], device="cuda")
                with torch.no_grad():
                    h = model.forward_train(ids, layout)
                    lp = model.selected_logprob(h[:-1].contiguous(), ids[1:]).float().cpu()
                torch.save(lp, path)
            lps.append([float(v).hex() for v in lp.tolist()])
            n_seq += 1
            n_tok += len(seq)
        result["probes"][name] = lps
    torch.cuda.synchronize()
    result.update(ref_s=time.time() - t1, sequences=n_seq, tokens=n_tok, cache_hits=hits)
    out_json.write_text(json.dumps(result))
    print(f"[ref] {n_seq} seq {n_tok} tok, load {load_s:.1f}s, compute {result['ref_s']:.1f}s, hits {hits}", flush=True)


# ----------------------------------------------------------------------------- compare
def compare(probes_json: Path, ref_json: Path) -> dict:
    import torch

    from rl_engine.integrations.common.logprob_gate import compare_logprobs

    data = json.loads(probes_json.read_text())
    ref = json.loads(ref_json.read_text())
    report: dict = {"probes": {}, "contract_ref": ref["contract"]}
    total = {"tokens": 0, "mismatches": 0, "nonfinite": 0}
    for name, probe in data["probes"].items():
        rows = {"output": ([], []), "input": ([], [])}
        for item, r in zip(probe["items"], ref["probes"][name], strict=True):
            r = [_hex_to_f32(h) for h in r]
            P = len(item["prompt"])
            if item["input_ids_echo"] and item["input_ids_echo"] != item["prompt"][: len(item["input_ids_echo"])]:
                raise RuntimeError(f"{name}: input logprob ids do not echo the prompt")
            for p, h in enumerate(item["input_lp"]):
                if p == 0:
                    if h is not None:
                        raise RuntimeError("position 0 has a logprob (expected None)")
                    continue  # position 0 skipped explicitly (plan item 16)
                if h is None:
                    raise RuntimeError(f"{name}: missing input logprob at position {p}")
                rows["input"][0].append(r[p - 1])
                rows["input"][1].append(_hex_to_f32(h))
            if len(item["output_lp"]) != len(item["output"]):
                raise RuntimeError(f"{name}: {len(item['output_lp'])} logprobs for {len(item['output'])} tokens")
            for i, h in enumerate(item["output_lp"]):
                if h is None:
                    raise RuntimeError(f"{name}: output logprob {i} is None")
                rows["output"][0].append(r[P + i - 1])
                rows["output"][1].append(_hex_to_f32(h))
        out = {}
        for kind, (tr, ro) in rows.items():
            if not tr:
                out[kind] = {"tokens": 0}
                continue
            g = compare_logprobs(torch.tensor(tr, dtype=torch.float32), torch.tensor(ro, dtype=torch.float32))
            out[kind] = {"tokens": g.tokens, "mismatches": g.mismatches, "nonfinite": g.nonfinite,
                         "k3_sum": g.k3_sum, "first_difference": g.first_difference}
            for k in total:
                total[k] += out[kind][k]
        report["probes"][name] = out
    report["total"] = total
    return report


def readback_summary(readback: str) -> dict:
    recs = []
    for p in Path(readback).glob("sglang-gpu*.jsonl"):
        recs += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    fwd = [r for r in recs if r.get("kind") == "forward"]
    return {
        "forwards": len(fwd),
        "modes": sorted({r["mode"] for r in fwd}),
        "fallback_free": all(r["fallback_free"] for r in fwd) if fwd else None,
        "layers": sorted({r["layers"] for r in fwd}),
        "kernel_ids": sorted({tuple(r["kernel_ids"]) for r in fwd}),
        "contracts": sorted({r["contract"] for r in fwd}),
        "base_sha256": sorted({r["base_sha256"] for r in fwd}),
        "adapters": sorted({(r["adapter_sha256"], r["weight_version"]) for r in fwd}, key=str),
        "classes": sorted({r["model_module"] + "." + r["model_class"] for r in fwd}),
        "lora_installs": [r for r in recs if r.get("kind") == "lora_install"],
    }


# ----------------------------------------------------------------------------- job
def cmd_job(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{Path(a.cut).name}-{a.mode}"
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    readback = str(out / f"{tag}.readback")
    os.makedirs(readback, exist_ok=True)
    for f in Path(readback).glob("*.jsonl"):
        f.unlink()
    extra_env = dict(kv.split("=", 1) for kv in a.env)
    extra_env.setdefault("RL_KERNEL_MUSE_SGLANG_CHECK_SLOTS", "1")
    if a.verify:
        extra_env["RL_KERNEL_MUSE_SGLANG_VERIFY_WEIGHTS"] = a.cut
    url = f"http://127.0.0.1:{a.port}"
    report: dict = {"tag": tag, "cut": a.cut, "mode": a.mode, "t_start": time.time(), "env": extra_env}
    probes = a.probes.split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
    p = None
    try:
        p, argv = start_server(a.cut, a.port, a.mode, out / f"{tag}.server.log", readback, extra_env, a.server_arg)
        report["argv"] = argv
        report["ready_s"] = wait_ready(url, p, a.load_timeout, out / f"{tag}.server.log")
        print(f"[job] {tag} ready in {report['ready_s']:.1f}s", flush=True)
        if a.expect_fail:
            report["status"] = "UNEXPECTED_START"
            return 1
        res = run_probes(url, probes, a.seed)
        report["throughput"] = {k: {kk: v[kk] for kk in ("wall_s", "out_tokens", "in_tokens", "out_tok_s", "total_tok_s")}
                                for k, v in res.items()}
        (out / f"{tag}.probes.json").write_text(json.dumps({"probes": res}))
    except Exception as exc:
        if a.expect_fail:
            report["status"] = "FAILED_AS_EXPECTED"
            report["error"] = repr(exc)[-3000:]
            (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1))
            print(f"[job] {tag} failed as expected: {repr(exc)[-800:]}")
            return 0
        report["status"] = "ERROR"
        report["error"] = repr(exc)[-3000:]
        (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1))
        raise
    finally:
        stop_server(p)
    report["readback"] = readback_summary(readback)
    if not a.no_ref:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[-1], PYTHONPATH=str(REPO))
        rc = subprocess.run([PY, __file__, "reference", "--cut", a.cut, "--probes-json", str(out / f"{tag}.probes.json"),
                             "--out-json", str(out / f"{tag}.ref.json"), "--cache", str(Path(a.cache))], env=env).returncode
        if rc:
            raise RuntimeError(f"reference failed rc={rc}")
        report["reference"] = {k: v for k, v in json.loads((out / f"{tag}.ref.json").read_text()).items() if k != "probes"}
        report["compare"] = compare(out / f"{tag}.probes.json", out / f"{tag}.ref.json")
        t = report["compare"]["total"]
        contracts_ok = a.mode != "strict" or report["readback"]["contracts"] == [report["reference"]["contract"]]
        report["contract_match"] = contracts_ok
        if a.mode == "strict":
            ok = t["tokens"] > 0 and t["mismatches"] == 0 and t["nonfinite"] == 0 and contracts_ok and \
                report["readback"]["fallback_free"] is True
            report["status"] = "PASS" if ok else "FAIL"
        else:
            report["status"] = "PASS(negative control: mismatches>0)" if t["mismatches"] > 0 else "FAIL(native matched)"
        print(f"[job] {tag}: {report['status']} total={t}", flush=True)
    report["t_end"] = time.time()
    (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1))
    return 0 if report.get("status", "").startswith("PASS") or a.no_ref else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--cut", required=True)
    j.add_argument("--mode", choices=("strict", "passthrough"), required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--tag")
    j.add_argument("--port", type=int, default=31711)
    j.add_argument("--probes", default=",".join(PROBES))
    j.add_argument("--seed", type=int, default=1234)
    j.add_argument("--cache", default=str(Path.home() / "rlk-muse/out-miles/track-s/refcache"))
    j.add_argument("--env", action="append", default=[], help="KEY=VALUE for the server")
    j.add_argument("--server-arg", action="append", default=[])
    j.add_argument("--load-timeout", type=float, default=600)
    j.add_argument("--verify", action="store_true", help="bitwise weight-view check at load")
    j.add_argument("--no-ref", action="store_true")
    j.add_argument("--expect-fail", action="store_true", help="the server must fail to start")
    r = sub.add_parser("reference")
    r.add_argument("--cut", required=True)
    r.add_argument("--probes-json", required=True)
    r.add_argument("--out-json", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--adapter")
    c = sub.add_parser("compare")
    c.add_argument("--probes-json", required=True)
    c.add_argument("--ref-json", required=True)
    a = ap.parse_args()
    if a.cmd == "job":
        return cmd_job(a)
    if a.cmd == "reference":
        reference(a.cut, Path(a.probes_json), Path(a.out_json), Path(a.cache), a.adapter)
        return 0
    print(json.dumps(compare(Path(a.probes_json), Path(a.ref_json)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
