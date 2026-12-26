# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Two strict SGLang TP1 engines, one Miles-style adapter session (plan item 23 piece, 2-GPU).

    gpu_run.sh --priority 0,1 720 $PY tools/validation/models/muse_glimmer_sglang_two_engine_check.py \
        --cut <cut dir> --out <dir>

Engine A on the first visible GPU, engine B on the second, both up at the same time with the strict
flags and Miles' LoRA flags of ``museglimmer_sglang_strict_check`` (W5). Every push goes to BOTH
engines concurrently, as Miles' updater does across its engines: v1 (register), v2 (the second
push), then v2 with one BF16 LSB flipped (negative control). After each push both engines serve the
same W5 probes (score, solo, 16-concurrent, chunked 2600, decode 64-512). Then the servers go down
and one L1 reference process per phase (``forward_train`` + ``MuseHead.selected_logprob``, gen 2,
adapter installed from the pushed file) recomputes every sequence of each engine.

PASS needs, on EACH engine: v1 and v2 0 mismatches (int32 view, position 0 skipped, equal counts,
FP64 k3) with tokens > 0 and no non-finite, the flip phase detected (mismatches > 0), streamed sha ==
slot sha for every install and == the pushed adapter sha (v1, v2), the strict marker (one per rank,
contract == the reference's, this tree, the variant) and readback line, fallback-free forwards, the
sampling-logits dumps bitwise equal to L1. Also reported: A and B byte-identical (tokens + logprob
bits) per phase.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
_spec = importlib.util.spec_from_file_location("museglimmer_sglang_strict_check",
                                               Path(__file__).with_name("museglimmer_sglang_strict_check.py"))
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def log(msg: str) -> None:
    print(f"[2eng {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag")
    ap.add_argument("--ports", default="31721,31722")
    ap.add_argument("--probes", default=",".join(sc.PROBES))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--load-timeout", type=float, default=600)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{Path(a.cut).name}-2eng"
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(gpus) < 2:
        raise SystemExit("needs two visible GPUs")
    ports = [int(p) for p in a.ports.split(",")]
    engines = {"A": {"gpu": gpus[0], "port": ports[0]}, "B": {"gpu": gpus[1], "port": ports[1]}}
    from rl_engine.integrations.engines.rollout.sglang import env as senv

    report: dict = {"tag": tag, "cut": a.cut, "t_start": time.time(), "tree": senv.git_tree(),
                    "gen_env": {k: v for k, v in os.environ.items() if k.startswith(("RL_KERNEL_", "CUBLAS"))},
                    "engines": {}}
    server_args = ["--enable-lora", "--max-lora-rank", "32", "--max-device-loras", "1",
                   "--lora-target-modules", *sc.MILES_TARGETS]
    for name, e in engines.items():
        e["tag"] = f"{tag}-{name}"
        e["url"] = f"http://127.0.0.1:{e['port']}"
        e["readback"] = str(out / f"{e['tag']}.readback")
        e["dumps"] = str(out / f"{e['tag']}.dumps")
        os.makedirs(e["readback"], exist_ok=True)
        for f in Path(e["readback"]).glob("*.jsonl"):
            f.unlink()
        e["env"] = {"CUDA_VISIBLE_DEVICES": e["gpu"], "RL_KERNEL_MUSE_SGLANG_CHECK_SLOTS": "1",
                    "RL_KERNEL_MUSE_SGLANG_DUMP_LOGITS": e["dumps"],
                    "RL_KERNEL_MUSE_SGLANG_VERIFY_WEIGHTS": a.cut}

    # adapters: v1, v2 (second push), v2 with one LSB flipped
    a1, a2 = out / f"{tag}.adapter-v1.pt", out / f"{tag}.adapter-v2.pt"
    b1, b2 = sc.make_adapter(a.cut, a.seed, a1, 1), sc.make_adapter(a.cut, a.seed + 1, a2, 2)
    flipped, fkey = sc.flip_one_lsb(b2["tensors"])
    report["adapters"] = {"v1": b1["sha256"], "v2": b2["sha256"], "flip_key": fkey}
    peft = dict(b1["peft_config"], target_modules=list(sc.MILES_TARGETS))
    phases = [("v1", (b1["tensors"], 1, True), a1), ("v2", (b2["tensors"], 2, False), a2),
              ("flip", (flipped, 3, False), a2)]

    procs = {}
    try:
        for name, e in engines.items():
            procs[name], e["argv"] = sc.start_server(a.cut, e["port"], "strict", out / f"{e['tag']}.server.log",
                                                     e["readback"], e["env"], server_args)
        with cf.ThreadPoolExecutor(2) as ex:
            ready = {n: ex.submit(sc.wait_ready, e["url"], procs[n], a.load_timeout, out / f"{e['tag']}.server.log")
                     for n, e in engines.items()}
            for n in engines:
                engines[n]["ready_s"] = ready[n].result()
        log(f"both ready: A {engines['A']['ready_s']:.1f}s B {engines['B']['ready_s']:.1f}s")
        for ptag, push, _ in phases:
            with cf.ThreadPoolExecutor(2) as ex:  # the same push to both engines at once
                fut = {n: ex.submit(sc.push_adapter, e["url"], push[0], peft, push[1], push[2]) for n, e in engines.items()}
                pushes = {n: f.result() for n, f in fut.items()}
            log(f"pushed {ptag} to A,B: " + ", ".join(f"{n} {p['push_s']:.2f}s" for n, p in pushes.items()))
            with cf.ThreadPoolExecutor(2) as ex:  # both engines serve the same probes at once
                fut = {n: ex.submit(sc.run_probes, e["url"], a.probes.split(","), a.seed, sc.LORA_NAME)
                       for n, e in engines.items()}
                res = {n: f.result() for n, f in fut.items()}
            for n, e in engines.items():
                (out / f"{e['tag']}-{ptag}.probes.json").write_text(json.dumps({"probes": res[n]}))
                e.setdefault("phases", {})[ptag] = {
                    "push": pushes[n],
                    "throughput": {k: {kk: v[kk] for kk in ("wall_s", "out_tokens", "in_tokens", "out_tok_s")}
                                   for k, v in res[n].items()}}
            same = all(res["A"][k]["items"][i][f] == res["B"][k]["items"][i][f]
                       for k in res["A"] for i in range(len(res["A"][k]["items"]))
                       for f in ("output", "output_lp", "input_lp"))
            report.setdefault("a_b_identical", {})[ptag] = same
            log(f"{ptag}: engines A/B byte-identical tokens+logprobs = {same}")
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = repr(exc)[-3000:]
        report["engines"] = {n: {k: v for k, v in e.items()} for n, e in engines.items()}
        (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1, default=str))
        raise
    finally:
        for p in procs.values():
            sc.stop_server(p)

    verdicts: dict[str, bool] = {}
    cache = out / f"{tag}.refcache"  # fresh per run: every reference value is computed here
    for n, e in engines.items():
        e["readback_summary"] = sc.readback_summary(e["readback"])
        e["marker"] = sc.marker_check(out / f"{e['tag']}.server.log", a.cut, e["readback_summary"], report["tree"])
        rb = e["readback_summary"]
        for ptag, _, adapter in phases:
            ptn = f"{e['tag']}-{ptag}"
            cmd = [sc.PY, sc.__file__, "reference", "--cut", a.cut, "--probes-json", str(out / f"{ptn}.probes.json"),
                   "--out-json", str(out / f"{ptn}.ref.json"), "--cache", str(cache), "--adapter", str(adapter)]
            if ptag == "v1":
                cmd += ["--dumps", e["dumps"]]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=e["gpu"], PYTHONPATH=str(REPO))
            rc = subprocess.run(cmd, env=env).returncode
            if rc:
                raise RuntimeError(f"reference {ptn} failed rc={rc}")
            ph = e["phases"][ptag]
            ph["reference"] = {k: v for k, v in json.loads((out / f"{ptn}.ref.json").read_text()).items() if k != "probes"}
            ph["compare"] = sc.compare(out / f"{ptn}.probes.json", out / f"{ptn}.ref.json")
            t = ph["compare"]["total"]
            contracts_ok = rb["contracts"] == [ph["reference"]["contract"]]
            eqs = ph["reference"].get("sampling_logits_equality", [])
            logits_ok = all(x["bitwise_equal"] for x in eqs) and (bool(eqs) or ptag != "v1")
            if ptag == "flip":
                ok = t["mismatches"] > 0
                ph["status"] = "PASS(LSB flip detected)" if ok else "FAIL(LSB flip not detected)"
            else:
                ok = (t["tokens"] > 0 and t["mismatches"] == 0 and t["nonfinite"] == 0 and contracts_ok
                      and rb["fallback_free"] is True and logits_ok and e["marker"]["pass"] and e["marker"]["readback_ok"])
                ph["status"] = "PASS" if ok else "FAIL"
            ph.update(contract_match=contracts_ok, logits_ok=logits_ok, n_logit_dumps=len(eqs))
            verdicts[f"{n}.{ptag}"] = ok
            log(f"engine {n} {ptag}: {ph['status']} total={t} contract={contracts_ok} logits={logits_ok}({len(eqs)})")
        installs = rb["lora_installs"]
        got = [(i["streamed_sha256"], i["slot_sha256"]) for i in installs]
        want = [report["adapters"]["v1"], report["adapters"]["v2"]]
        sha_ok = (len(got) == 3 and got[0] == (want[0], want[0]) and got[1] == (want[1], want[1])
                  and got[2][0] == got[2][1] and got[2][0] != want[1])
        e["adapter_ack"] = {"ok": sha_ok, "installs": got, "expected": want}
        verdicts[f"{n}.adapter_ack"] = sha_ok
        verdicts[f"{n}.marker"] = bool(e["marker"]["pass"] and e["marker"]["readback_ok"])
        log(f"engine {n}: installs slot==streamed {[s == t for s, t in got]} ack={sha_ok} marker={e['marker']['pass']}"
            f" readback={e['marker']['readback_ok']} problems={e['marker']['problems']}")
    report["engines"] = {n: {k: v for k, v in e.items()} for n, e in engines.items()}
    report["verdicts"] = verdicts
    report["status"] = "PASS" if all(verdicts.values()) else "FAIL"
    report["t_end"] = time.time()
    (out / f"{tag}.report.json").write_text(json.dumps(report, indent=1, default=str))
    log(f"{tag}: {report['status']} failed={[k for k, v in verdicts.items() if not v]} "
        f"a_b_identical={report.get('a_b_identical')} wall={report['t_end'] - report['t_start']:.0f}s")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
