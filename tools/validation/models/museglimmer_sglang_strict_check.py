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
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from rl_engine.backends.extension import sm100_build  # noqa: E402

PY = sys.executable
STRICT_FLAGS = [
    "--tp-size", "1", "--language-model-only", "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16",
    "--page-size", "16", "--disable-radix-cache", "--disable-prefill-cuda-graph",
    "--disable-decode-cuda-graph", "--disable-hybrid-swa-memory",
]
PROBES = ("score", "solo", "concurrent", "chunked", "decode")


# ----------------------------------------------------------------------------- server
_DEFAULT_EXPECT = ("StrictServingError", "StrictEnvError", "RuntimeError: strict", "TP>1 not yet qualified")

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


def strict_flags(decode_graphs: int = 0) -> list[str]:
    """``decode_graphs`` > 0: strict decode CUDA graphs (plan item 25) up to that batch size."""
    if decode_graphs <= 0:
        return list(STRICT_FLAGS)
    flags = [f for f in STRICT_FLAGS if f != "--disable-decode-cuda-graph"]
    return flags + ["--cuda-graph-backend-decode", "full", "--cuda-graph-max-bs-decode", str(decode_graphs)]


def start_server(cut: str, port: int, mode: str, log: Path, readback: str, extra_env: dict, extra_args: list[str],
                 decode_graphs: int = 0):
    argv = [PY, "-m", "sglang.launch_server", "--model-path", cut, "--host", "127.0.0.1", "--port", str(port),
            "--tokenizer-path", str(TOKENIZERS[cut_variant(cut)]),
            "--log-level", "info", *strict_flags(decode_graphs), "--context-length", "40960", "--chunked-prefill-size", "512",
            "--mem-fraction-static", "0.6", "--skip-server-warmup", *extra_args]
    if mode == "strict" and sm100_build():
        argv.append("--disable-flashinfer-autotune")
    f = open(log, "w")
    f.write("argv: " + " ".join(argv) + "\n")
    f.flush()
    if os.environ.get("PROBE_PYSPY"):  # diagnostic: sample the server (all processes) with py-spy, raw stacks
        argv = [str(Path(PY).parent / "py-spy"), "record", "--subprocesses", "--rate", "200", "--format", "raw",
                "--nonblocking", "-o", os.environ["PROBE_PYSPY"], "--", *argv]
    p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=server_env(mode, readback, extra_env),
                         cwd=str(REPO), start_new_session=True)
    return p, argv


def stop_server(p) -> None:
    if p is None or p.poll() is not None:
        return
    if os.environ.get("PROBE_PYSPY"):
        try:  # py-spy is the direct child: SIGINT makes it stop sampling and write the profile
            os.kill(p.pid, signal.SIGINT)
            p.wait(60)
        except Exception:
            pass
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
        elif name.startswith("b") and name[1:].isdigit():
            # decode bucket probe (plan item 25 graph == eager): b concurrent requests, 32 new tokens each
            b = int(name[1:])
            ps = [prompt(rng, rng.randrange(16, 80)) for _ in range(b)]
            with cf.ThreadPoolExecutor(b) as ex:
                items = list(ex.map(lambda i: one(ps[i], 32, seed + 1000 * b + i), range(b)))
        else:
            raise ValueError(name)
        dt = time.time() - t0
        ntok_out = sum(len(x["output"]) for x in items)
        ntok_in = sum(len(x["prompt"]) for x in items)
        res[name] = {"items": items, "wall_s": dt, "out_tokens": ntok_out, "in_tokens": ntok_in,
                     "out_tok_s": ntok_out / dt, "total_tok_s": (ntok_out + ntok_in) / dt}
        print(f"[probe] {name}: {len(items)} req, in {ntok_in} out {ntok_out} tok, {dt:.2f}s", flush=True)
    return res


def marker_check(server_log: Path, cut: str, readback: dict, tree: str) -> dict:
    """Gate 7 strict marker (probes/tpgate/strict_marker.py, the one parser): exactly one per rank, the
    contract the strict forwards recorded, this checkout's tree, the cut's variant; plus the readback line."""
    import importlib.util
    import re

    spec = importlib.util.spec_from_file_location("strict_marker", Path.home() / "rlk-muse/probes/tpgate/strict_marker.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    text = server_log.read_text(errors="replace")
    contracts = readback.get("contracts") or ["<none recorded>"]
    rep = sm.check_text(text, 1, contracts[0], tree, [cut_variant(cut)])
    rep["readback_lines"] = re.findall(r"RLK MuseGlimmer collective=\S+ calls=\d+ tp=\d+/\d+", text)[:4]
    rep["readback_ok"] = len(rep["readback_lines"]) == 1
    return {k: rep[k] for k in ("pass", "per_rank", "problems", "lines", "readback_lines", "readback_ok")}


# ----------------------------------------------------------------------------- LoRA session (M1b)
LORA_NAME = "miles_lora"  # = miles.utils.lora.utils.LORA_ADAPTER_NAME
# Miles' LoRA targets (Track T/M, CONTRACTS.md): fnmatch globs over the full HF module name; Miles registers
# them as the adapter's target_modules and passes them to SGLang as --lora-target-modules
MILES_TARGETS = ["*.self_attn.q_proj", "*.self_attn.k_proj", "*.self_attn.v_proj", "*.self_attn.o_proj",
                 "*.mlp.gate_proj", "*.mlp.up_proj", "*.mlp.down_proj"]


def make_adapter(cut: str, seed: int, path: Path, version: int) -> dict:
    """A nonzero rank-32 adapter (PEFT kaiming A, random B), BF16, HF PEFT names."""
    import torch

    from rl_engine.models.muse_glimmer.loader import open_weight_source
    from rl_engine.models.muse_glimmer.lora import MuseLoraConfig, adapter_sha256, init_adapters
    from rl_engine.models.muse_glimmer.model import MuseConfig

    src = open_weight_source(cut, cut_variant(cut))
    cfg = MuseConfig.from_text_config(src.text_config, src.variant, layers=src.layers)
    lcfg = MuseLoraConfig()
    t = init_adapters(cfg, lcfg, seed=seed)
    g = torch.Generator().manual_seed(seed + 7)
    for k in t:
        if ".lora_B." in k:
            t[k] = torch.randn(t[k].shape, generator=g) * 0.02
    t = {k: v.to(torch.bfloat16).contiguous() for k, v in t.items()}
    blob = {"tensors": t, "peft_config": lcfg.peft_config(), "weight_version": version, "sha256": adapter_sha256(t)}
    torch.save(blob, path)
    return blob


def flip_one_lsb(tensors: dict) -> tuple[dict, str]:
    import torch

    key = sorted(k for k in tensors if ".lora_B." in k)[0]
    out = dict(tensors)
    flipped = tensors[key].clone()
    flipped.view(torch.int16).view(-1)[0] ^= 1
    out[key] = flipped
    return out, key


def post(url: str, path: str, body=None, method: str = "post", timeout: float = 600):
    import requests

    r = getattr(requests, method)(url + path, json=body, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"{path} HTTP {r.status_code}: {r.text[:1500]}")
    return r.json() if r.text and r.headers.get("content-type", "").startswith("application/json") else r.text


def push_adapter(url: str, tensors: dict, peft: dict, version: int, register: bool) -> dict:
    """Miles http-lora session ([MI] weight_update/updater.py:_sync, protocols/http_lora.py):
    pause, flush, register, begin(sync_base=False), ``miles_lora:<hf_key>`` bucket, end with the
    sha256 manifest, weight version, continue."""
    import base64

    import requests
    from miles.backends.sglang_utils.sglang_api_client import encode_update_weights_from_tensor_body
    from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256
    from miles.backends.training_utils.weight_update.protocols.http_lora import _pickle_with_torch_globals

    t0 = time.time()
    post(url, "/pause_generation", {"mode": "retract"})
    post(url, "/flush_cache", None, method="get")
    if register:
        post(url, "/register_lora_adapter", {"lora_name": LORA_NAME, "config_dict": dict(peft), "pinned": False})
    post(url, "/begin_weight_update", {"selector": "all", "sync_base": False})
    named = [(f"{LORA_NAME}:{k}", v.detach().to("cpu", copy=True).contiguous()) for k, v in sorted(tensors.items())]
    checksums = {LORA_NAME: {n.split(":", 1)[1]: hash_tensor_sha256(v) for n, v in named}}
    blob = base64.b64encode(_pickle_with_torch_globals(named)).decode("ascii")
    body = encode_update_weights_from_tensor_body(serialized_named_tensors=[blob], flush_cache=False, selector="all")
    r = requests.post(url + "/update_weights_from_tensor", data=body, headers={"Content-Type": "application/json"},
                      timeout=600)
    if r.status_code != 200:
        raise RuntimeError(f"update_weights_from_tensor HTTP {r.status_code}: {r.text[:1500]}")
    end = post(url, "/end_weight_update", {"expected_lora_checksums": checksums})
    try:
        post(url, "/update_weight_version", {"new_version": str(version)})
    except RuntimeError as exc:  # optional endpoint
        print(f"[session] update_weight_version: {exc}", flush=True)
    post(url, "/continue_generation", {})
    return {"version": version, "end": end, "push_s": time.time() - t0, "n_tensors": len(named)}


# ----------------------------------------------------------------------------- reference
def _hex_to_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<f", float.fromhex(h)))[0]


def reference(cut: str, probes_json: Path, out_json: Path, cache_dir: Path, adapter: str | None = None,
              dumps_dir: str | None = None) -> None:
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
    dumps = sorted(Path(dumps_dir).glob("logits-*.pt")) if dumps_dir else []
    eq = []
    for d in dumps:
        blob = torch.load(d)
        with torch.no_grad():
            mine = model.head.logits(blob["hidden"].cuda()).float().cpu()
        got = blob["logits"]
        eq.append({"file": d.name, "rows": int(got.shape[0]), "shape_equal": tuple(got.shape) == tuple(mine.shape),
                   "bitwise_equal": tuple(got.shape) == tuple(mine.shape) and bool(torch.equal(got.view(torch.int32), mine.view(torch.int32)))})
    result["sampling_logits_equality"] = eq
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
        "graph_replays": sum(1 for r in fwd if (r.get("graph") or {}).get("replay")),
        "graph_replay_rows": sorted({r["rows"] for r in fwd if (r.get("graph") or {}).get("replay")}),
        "eager_decode_forwards": sum(1 for r in fwd if r["mode"] == "decode" and not (r.get("graph") or {}).get("replay")),
        "graph_modes": sorted({(r.get("graph") or {}).get("mode", "eager") for r in fwd}),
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
    if a.mode == "strict":
        extra_env.setdefault("RL_KERNEL_MUSE_SGLANG_DUMP_LOGITS", str(out / f"{tag}.dumps"))
    if a.lora_session:
        a.server_arg = list(a.server_arg) + ["--enable-lora", "--max-lora-rank", "32", "--max-device-loras", "1",
                                             "--lora-target-modules", *MILES_TARGETS]
    if a.verify:
        extra_env["RL_KERNEL_MUSE_SGLANG_VERIFY_WEIGHTS"] = a.cut
    if a.decode_graphs > 0:
        extra_env.setdefault("RL_KERNEL_MUSE_SGLANG_GRAPHS", "decode")
    url = f"http://127.0.0.1:{a.port}"
    from rl_engine.integrations.engines.rollout.sglang import env as senv

    report: dict = {"tag": tag, "cut": a.cut, "mode": a.mode, "t_start": time.time(), "env": extra_env,
                    "tree": senv.git_tree()}
    probes = a.probes.split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
    p = None
    try:
        p, argv = start_server(a.cut, a.port, a.mode, out / f"{tag}.server.log", readback, extra_env, a.server_arg,
                               a.decode_graphs)
        report["argv"] = argv
        report["ready_s"] = wait_ready(url, p, a.load_timeout, out / f"{tag}.server.log")
        print(f"[job] {tag} ready in {report['ready_s']:.1f}s", flush=True)
        if a.expect_fail:
            report["status"] = "UNEXPECTED_START"
            return 1
        phases = [(tag, None, None)]
        if a.lora_session:
            a1, a2 = out / f"{tag}.adapter-v1.pt", out / f"{tag}.adapter-v2.pt"
            b1, b2 = make_adapter(a.cut, a.seed, a1, 1), make_adapter(a.cut, a.seed + 1, a2, 2)
            flipped, fkey = flip_one_lsb(b2["tensors"])
            report["adapters"] = {"v1": b1["sha256"], "v2": b2["sha256"], "flip_key": fkey}
            phases = [(f"{tag}-v1", (b1["tensors"], 1, True), a1), (f"{tag}-v2", (b2["tensors"], 2, False), a2),
                      (f"{tag}-flip", (flipped, 3, False), a2)]
            peft = dict(b1["peft_config"], target_modules=list(MILES_TARGETS))
        report["phases"] = {}
        for ptag, push, adapter in phases:
            ph: dict = {"adapter_ref": str(adapter) if adapter else None}
            if push is not None:
                ph["push"] = push_adapter(url, push[0], peft, push[1], push[2])
                print(f"[job] pushed {ptag}: {ph['push']}", flush=True)
            res = run_probes(url, probes, a.seed, lora=LORA_NAME if push is not None else None)
            ph["throughput"] = {k: {kk: v[kk] for kk in ("wall_s", "out_tokens", "in_tokens", "out_tok_s", "total_tok_s")}
                                for k, v in res.items()}
            (out / f"{ptag}.probes.json").write_text(json.dumps({"probes": res}))
            report["phases"][ptag] = ph
        report["throughput"] = report["phases"][phases[0][0]]["throughput"]
    except Exception as exc:
        log_text = (out / f"{tag}.server.log").read_text(errors="replace") if (out / f"{tag}.server.log").exists() else ""
        expect = a.expect_message or list(_DEFAULT_EXPECT)
        expected = a.expect_fail and any(m in log_text for m in expect)
        if a.expect_fail and not expected:
            report["status"] = "FAILED_FOR_ANOTHER_REASON"
            report["error"] = repr(exc)[-3000:]
            (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1))
            print(f"[job] {tag} failed, but the server log has none of {expect}: {repr(exc)[-400:]}")
            return 1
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
    report["marker"] = marker_check(out / f"{tag}.server.log", a.cut, report["readback"], report["tree"])
    if not a.no_ref:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[-1], PYTHONPATH=str(REPO))
        verdicts = []
        for ptag, push, adapter in phases:
            cmd = [PY, __file__, "reference", "--cut", a.cut, "--probes-json", str(out / f"{ptag}.probes.json"),
                   "--out-json", str(out / f"{ptag}.ref.json"), "--cache", str(Path(a.cache))]
            if adapter:
                cmd += ["--adapter", str(adapter)]
            if ptag == phases[0][0] and a.mode == "strict":
                cmd += ["--dumps", str(out / f"{tag}.dumps")]
            rc = subprocess.run(cmd, env=env).returncode
            if rc:
                raise RuntimeError(f"reference failed rc={rc}")
            ph = report["phases"][ptag]
            ph["reference"] = {k: v for k, v in json.loads((out / f"{ptag}.ref.json").read_text()).items() if k != "probes"}
            ph["compare"] = compare(out / f"{ptag}.probes.json", out / f"{ptag}.ref.json")
            t = ph["compare"]["total"]
            contracts_ok = a.mode != "strict" or report["readback"]["contracts"] == [ph["reference"]["contract"]]
            ph["contract_match"] = contracts_ok
            eqs = ph["reference"].get("sampling_logits_equality", [])
            logits_ok = all(e["bitwise_equal"] for e in eqs) and (bool(eqs) or ptag != phases[0][0])
            if ptag.endswith("-flip"):
                ok = t["mismatches"] > 0
                ph["status"] = "PASS(LSB flip detected)" if ok else "FAIL(LSB flip not detected)"
            elif a.mode == "strict":
                # decode graphs requested: the run must prove it replayed graphs (else it secretly ran eager)
                graphs_ok = a.decode_graphs <= 0 or (report["readback"]["graph_replays"] > 0 and
                                                     report["readback"]["graph_modes"] == ["decode"])
                ok = t["tokens"] > 0 and t["mismatches"] == 0 and t["nonfinite"] == 0 and contracts_ok and \
                    report["readback"]["fallback_free"] is True and logits_ok and report["marker"]["pass"] and \
                    report["marker"]["readback_ok"] and graphs_ok
                ph["status"] = "PASS" if ok else "FAIL"
            else:
                ok = t["mismatches"] > 0 and not report["marker"]["pass"]
                ph["status"] = "PASS(negative control: mismatches>0, no strict marker)" if ok else "FAIL(native matched or marked strict)"
            verdicts.append(ok)
            print(f"[job] {ptag}: {ph['status']} total={t}", flush=True)
        if a.lora_session and a.mode == "strict":
            installs = report["readback"]["lora_installs"]
            want = [report["adapters"]["v1"], report["adapters"]["v2"]]
            got = [(i["streamed_sha256"], i["slot_sha256"]) for i in installs]
            sha_ok = len(got) == 3 and got[0] == (want[0], want[0]) and got[1] == (want[1], want[1]) and \
                got[2][0] == got[2][1] and got[2][0] != want[1]
            report["adapter_ack"] = {"ok": sha_ok, "installs": got, "expected": want}
            verdicts.append(sha_ok)
        report["status"] = "PASS" if all(verdicts) else "FAIL"
        print(f"[job] {tag}: {report['status']}", flush=True)
    report["t_end"] = time.time()
    (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1))
    if a.no_ref:
        return 3  # SKIP: nothing was compared (never reads as a pass)
    return 0 if report.get("status", "").startswith("PASS") else 1


def cmd_ge_compare(a) -> int:
    """Graph arm vs eager arm (plan item 25): per probe group, sampled tokens and every returned logprob
    (FP32 hex = bitwise) identical, request by request."""
    g = json.loads(Path(a.graph).read_text())["probes"]
    e = json.loads(Path(a.eager).read_text())["probes"]
    out: dict = {"groups": {}, "pass": True}
    if sorted(g) != sorted(e):
        out["pass"] = False
        out["problem"] = f"probe groups differ: {sorted(g)} vs {sorted(e)}"
    for name in sorted(set(g) & set(e)):
        gi, ei = g[name]["items"], e[name]["items"]
        bad_tok = bad_out = bad_in = 0
        for x, y in zip(gi, ei):
            if x["prompt"] != y["prompt"]:
                raise RuntimeError(f"{name}: the arms sent different prompts")
            bad_tok += x["output"] != y["output"]
            bad_out += sum(p != q for p, q in zip(x["output_lp"], y["output_lp"])) + abs(len(x["output_lp"]) - len(y["output_lp"]))
            bad_in += sum(p != q for p, q in zip(x["input_lp"], y["input_lp"])) + abs(len(x["input_lp"]) - len(y["input_lp"]))
        n_out = sum(len(x["output_lp"]) for x in gi)
        ok = len(gi) == len(ei) and not bad_tok and not bad_out and not bad_in
        out["groups"][name] = {"requests": len(gi), "output_tokens": n_out, "token_seq_mismatch": bad_tok,
                               "output_lp_mismatch": bad_out, "input_lp_mismatch": bad_in, "pass": ok}
        out["pass"] = out["pass"] and ok
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v["pass"], v["requests"], v["output_tokens"]) for k, v in out["groups"].items()}))
    print("GE", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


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
    j.add_argument("--expect-message", action="append", default=None,
                   help="with --expect-fail: one of these must appear in the server log; given messages REPLACE "
                        f"the default {list(_DEFAULT_EXPECT)} (FIX_REVIEW m-3)")
    j.add_argument("--lora-session", action="store_true", help="M1b: Miles-style adapter pushes v1, v2, LSB flip")
    j.add_argument("--decode-graphs", type=int, default=0,
                   help="strict decode CUDA graphs (plan item 25) up to this batch size; 0 = eager")
    r = sub.add_parser("reference")
    r.add_argument("--cut", required=True)
    r.add_argument("--probes-json", required=True)
    r.add_argument("--out-json", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--adapter")
    r.add_argument("--dumps")
    c = sub.add_parser("compare")
    c.add_argument("--probes-json", required=True)
    c.add_argument("--ref-json", required=True)
    g = sub.add_parser("ge-compare")
    g.add_argument("--graph", required=True, help="probes.json of the decode-graph arm")
    g.add_argument("--eager", required=True, help="probes.json of the eager arm (same seed)")
    g.add_argument("--out-json", required=True)
    a = ap.parse_args()
    if a.cmd == "ge-compare":
        return cmd_ge_compare(a)
    if a.cmd == "job":
        return cmd_job(a)
    if a.cmd == "reference":
        reference(a.cut, Path(a.probes_json), Path(a.out_json), Path(a.cache), a.adapter, a.dumps)
        return 0
    print(json.dumps(compare(Path(a.probes_json), Path(a.ref_json)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
