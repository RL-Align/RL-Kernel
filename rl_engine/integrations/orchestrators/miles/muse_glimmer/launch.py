# SPDX-License-Identifier: Apache-2.0
"""Launcher and verdict of the strict Muse-Glimmer Miles run (plan 6.5 "Watcher", W9; items 15, 18, 21, 26, 28).

``python -m rl_engine.integrations.orchestrators.miles.muse_glimmer.launch <cmd>``:

* ``plan``   print cwd/argv/env/manifest (CPU, nothing started);
* ``run``    stage the cut (+ tokenizer of its source checkpoint), start a PRIVATE Ray head (own temp
  dir; the Miles legacy launcher's ``pkill -9 sglang; ray stop --force`` would kill other jobs on a
  shared box, so it is not used), run Miles' synchronous ``train.py``, stop only our Ray, then
  ``report``;
* ``report`` the run verdict from the gate records, Miles' CI-history metrics, the trainer/rollout
  markers and adapter acks; ``--expect-flip nc-a|nc-b|nc-c`` asserts a control's signature.

Contract with ``probes/m2/m2_controls.sh``: ``run --model <cut> --data <dir|jsonl> --reward-fn
<path:function> --steps N --out <RUN>``; ``<RUN>/bundle_gate.jsonl`` + ``bundle_gate.rc``.

Ported from [I] origin/test-Inkling ae646522b ``rl_engine/integrations/orchestrators/miles/inkling2_recipe.py``
(``launch``: pinned-revision and tracked-modification refusal, ``run.json``, strict env recorded) and
``rl_engine/validation/models/inkling2/miles_run_report.py`` (per-step verdict over readback +
metrics). Fail closed: unknown flags (argparse), TP>1, a missing marker, a missing gate record, an
unknown ``RL_KERNEL_MUSE_*`` variable.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles import pins
from rl_engine.integrations.orchestrators.miles.muse_glimmer import recipe

REPO = Path(__file__).resolve().parents[5]
BOOTSTRAP = REPO / "rl_engine/integrations/orchestrators/miles/bootstrap"
MILES_ROOT = Path(os.environ.get("RLK_MILES_ROOT", str(Path.home() / "rlk-muse/miles-v021")))
SOURCES = {"1.0": Path.home() / "models/Muse-Glimmer-30B", "1.5": Path.home() / "models/Muse-Glimmer-1.5-30B"}
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
)
CONTROLS = ("nc-a", "nc-b", "nc-c")


class LaunchError(RuntimeError):
    """The run cannot be launched or its evidence is incomplete."""


# ----------------------------------------------------------------------------- staging
def stage_model(model: str, out: Path) -> tuple[Path, dict[str, Any]]:
    """A directory of symlinks: the cut's files plus the tokenizer files of its source checkpoint
    (cuts made by ``tools/weights/muse_glimmer_layer_cut.py`` carry no tokenizer)."""
    src = Path(model).resolve()
    prov_path = src / "muse_glimmer_provenance.json"
    if (src / "tokenizer.json").exists():
        return src, {"model": str(src), "staged": False}
    if not prov_path.exists():
        raise LaunchError(f"{src}: neither a tokenizer nor muse_glimmer_provenance.json (only tool-made cuts)")
    prov = json.loads(prov_path.read_text())
    if prov.get("kind") != "layer_cut":
        raise LaunchError(f"{prov_path}: kind {prov.get('kind')!r}, expected layer_cut")
    source = Path(prov.get("source", {}).get("path") or SOURCES[prov["variant"]])
    dst = out / "model"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in sorted(src.iterdir()):
        (dst / f.name).symlink_to(f)
    for name in TOKENIZER_FILES:
        if (source / name).exists():
            (dst / name).symlink_to(source / name)
    if not (dst / "tokenizer.json").exists():
        raise LaunchError(f"no tokenizer.json in the cut's source {source}")
    return dst, {
        "model": str(src),
        "staged": str(dst),
        "variant": prov["variant"],
        "layers": prov["layers"],
        "tokenizer_from": str(source),
    }


def _data_file(data: str) -> str:
    p = Path(data)
    if p.is_dir():
        for name in ("train.jsonl", "train.miles.parquet"):
            if (p / name).exists():
                return str(p / name)
        raise LaunchError(f"{p}: no train.jsonl / train.miles.parquet")
    if not p.exists():
        raise LaunchError(f"{p}: missing")
    return str(p)


def _reward(reward_fn: str) -> tuple[str, str]:
    """``path/to/reward_fn.py:function`` -> (PYTHONPATH entry, ``module.function``)."""
    path, sep, fn = reward_fn.partition(":")
    if not sep or not fn or not path.endswith(".py") or not Path(path).is_file():
        raise LaunchError(f"--reward-fn {reward_fn!r}: expected <existing file.py>:<function>")
    return str(Path(path).resolve().parent), f"{Path(path).stem}.{fn}"


# ----------------------------------------------------------------------------- plan
def plan(ns: argparse.Namespace) -> dict[str, Any]:
    cfg = recipe.load_config(ns.config, json.loads(ns.override) if ns.override else None)
    out = Path(ns.out).resolve()
    reward_dir, reward_mod = _reward(ns.reward_fn)
    native = ns.native
    if native and ns.control:
        raise LaunchError("--native is the unhooked plumbing arm; controls run on the strict arm")
    env: dict[str, str] = {}
    if not native:
        env = menv.gated_env(
            gate_dir=str(out / "gate"),
            readback_dir=str(out / "readback"),
            control=ns.control,
            selftest=ns.selftest,
            observe=ns.observe or ns.passthrough,
            gen2=not ns.no_gen2,
        )
        if ns.passthrough:
            env[menv.SGLANG_MODE] = "passthrough"
        if getattr(ns, "overlay", False):
            # ov/all (byte-identical overlay ops) without gen 2: the L1 kernel ids name the overlay ops
            # on both sides; only valid with --no-gen2 (gen 2 already sets the overlay switch)
            if not ns.no_gen2:
                raise LaunchError("--overlay is the gen-1 + ov/all arm; it needs --no-gen2")
            env[menv.OVERLAY] = "1"
    elif getattr(ns, "overlay", False):
        raise LaunchError("--overlay needs the strict arm (not --native)")
    env.update(menv.NCCL_ENV)  # every arm: the broadcast weight-sync group needs stock NCCL on the trainer too
    env["MILES_CI_GATE_RECORD_DIR"] = str(out / "ci")
    env["M2_REWARD_TOKENIZER"] = "@staged"
    env["PYTHONPATH"] = os.pathsep.join(([str(BOOTSTRAP)] if not native else []) + [str(REPO), reward_dir])
    env["PYTHONUNBUFFERED"] = "1"
    argv_args = dict(model="@staged", data=_data_file(ns.data), reward_fn=reward_mod, steps=ns.steps, out=str(out))
    argv = recipe.miles_argv(cfg, strict=not native, **argv_args)
    return dict(cwd=str(MILES_ROOT), argv=argv, env=env, config=cfg, out=str(out),
                control=ns.control, passthrough=bool(ns.passthrough), native=native, steps=ns.steps,
                gpus=cfg["trainer_gpus"] + (cfg["rollout_gpus"] if cfg["topology"] == "disagg" else 0))


def _check_miles_checkout() -> str:
    # git, not .git parsing: the pinned checkout may be a worktree (.git is a file)
    rev = subprocess.run(["git", "-C", str(MILES_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if rev != pins.MILES_REVISION:
        raise LaunchError(f"Miles checkout {MILES_ROOT} at {rev}, pinned {pins.MILES_REVISION}")
    dirty = subprocess.run(["git", "-C", str(MILES_ROOT), "status", "--porcelain", "-uno"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise LaunchError(f"Miles checkout has tracked modifications:\n{dirty}")
    return rev


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stop_ray(tmp: str) -> list[int]:
    """Kill only the Ray processes of OUR head (matched by its private temp dir)."""
    killed = []
    for pid_dir in glob.glob("/proc/[0-9]*"):
        try:
            cmd = open(os.path.join(pid_dir, "cmdline"), "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if tmp in cmd:
            pid = int(os.path.basename(pid_dir))
            try:
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except OSError:
                pass
    time.sleep(3)
    for pid in killed:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return killed


def preflight(ns: argparse.Namespace) -> dict[str, Any]:
    """Everything ``run`` checks before it touches a GPU (run.sh calls it on the CPU first)."""
    p = plan(ns)
    rev = _check_miles_checkout()
    with tempfile.TemporaryDirectory() as tmp:
        staged, info = stage_model(ns.model, Path(tmp))
        if not (staged / "config.json").exists():
            raise LaunchError(f"{staged}: no config.json")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(menv.PREFIX)}, **p["env"]}
    if not p["native"]:
        menv.check_known(env)
    return dict(status="OK", miles_revision=rev, stage=info, argv_len=len(p["argv"]), env=p["env"])


def run(ns: argparse.Namespace) -> int:
    p = plan(ns)
    out = Path(p["out"])
    out.mkdir(parents=True, exist_ok=True)
    rev = _check_miles_checkout()
    staged, stage_info = stage_model(ns.model, out)
    argv = [str(staged) if a == "@staged" else a for a in p["argv"]]
    py = os.environ.get("PY", sys.executable)
    base = {k: v for k, v in os.environ.items() if not k.startswith(menv.PREFIX)}
    base.pop(menv.SGLANG_PACKAGE_ENV, None)
    env = {**base, **p["env"]}
    env["M2_REWARD_TOKENIZER"] = str(staged)
    if not p["native"]:
        menv.check_known(env)
    tmp = tempfile.mkdtemp(prefix="rlkm", dir="/tmp")  # short: Ray's unix socket paths are length-limited
    port = _free_port()
    env["RAY_ADDRESS"] = f"127.0.0.1:{port}"
    record = {
        **{k: p[k] for k in ("cwd", "control", "passthrough", "native", "steps", "gpus", "config")},
        "argv": [py, "-s", "train.py", *argv],
        "miles_revision": rev,
        "stage": stage_info,
        "ray": {"tmp": tmp, "port": port},
        "environment": menv.recorded(env),
        "gen2": not p["native"] and not ns.no_gen2,
        "overlay": p["env"].get(menv.OVERLAY) == "1",
        "started": time.time(),
        "host": socket.gethostname(),
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    log = open(out / "train.log", "w")
    rc = 1
    try:
        ray_cmd = [str(Path(py).parent / "ray"), "start", "--head", f"--port={port}", f"--temp-dir={tmp}",
                   f"--num-gpus={p['gpus']}", "--disable-usage-stats", "--include-dashboard=false"]
        subprocess.run(ray_cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        proc = subprocess.Popen(record["argv"], cwd=p["cwd"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=ns.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(10)
            os.killpg(proc.pid, signal.SIGKILL)
            rc = 124
        record["train_wall_s"] = time.time() - t0
        record["train_rc"] = rc
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        log.flush()
        record["ray_killed"] = _stop_ray(tmp)
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        log.close()
    verdict = report_run(out, expect_flip=ns.control, train_rc=rc, native=p["native"],
                         passthrough=p["passthrough"] or ns.control == "nc-b")
    return 0 if verdict["status"] in ("PASS", "PASS-AS-CONTROL") else 1


# ----------------------------------------------------------------------------- report
def _jsonl(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _ci_metrics(ci_dir: Path) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list] = {}
    for row in _jsonl(str(ci_dir / "*.jsonl")):
        key = row.get("metric")
        if key:
            out.setdefault(key, []).extend(tuple(x) for x in row.get("series", []))
    return out


def _metric(metrics: dict[str, list], suffix: str) -> list[tuple[int, Any]]:
    """The series logged under ``suffix`` (exact, or with a policy prefix ``<p>/<suffix>``)."""
    for key, series in metrics.items():
        if key == suffix or key.endswith("/" + suffix):
            return sorted(series)
    return []


def _markers(readback: Path) -> list[dict[str, Any]]:
    """Trainer markers (T: marker-*.json) and rollout markers from S's readback records."""
    from rl_engine.integrations.common.logprob_gate import MARKER_SCHEMA

    out = []
    for path in sorted(glob.glob(str(readback / "marker-*.json"))):
        out.append(json.loads(Path(path).read_text()))
    seen = set()
    for row in _jsonl(str(readback / "sglang-gpu*.jsonl")):
        if row.get("kind") == "lora_install" or "model_module" not in row:
            continue
        key = (row.get("model_module"), row.get("model_class"), row.get("contract"), row.get("tp_rank"))
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(
            schema=MARKER_SCHEMA, side="rollout", engine=row.get("engine", "sglang"),
            module=row["model_module"], cls=row.get("model_class"), strict=bool(row.get("strict_marker")),
            contract=row.get("contract"), tree=row.get("tree"), variant=row.get("variant"),
            tp_rank=row.get("tp_rank", 0), tp_world=row.get("tp_world", 1), gen2=row.get("gen2", {}),
        ))
    return out


def report_run(out: Path, *, expect_flip: str | None = None, train_rc: int | None = None,
               native: bool = False, passthrough: bool = False) -> dict[str, Any]:
    """The run verdict (section 2 gates 1-6 in their M2 form); writes verdict.json + bundle_gate.*."""
    from rl_engine.integrations.common.logprob_gate import check_markers

    out = Path(out)
    problems: list[str] = []
    gate = _jsonl(str(out / "gate" / "gate-rank*.jsonl"))
    metrics = _ci_metrics(out / "ci")
    steps: dict[Any, dict[str, Any]] = {}
    for g in gate:
        s = steps.setdefault(g["rollout_id"], dict(tokens=0, mismatches=0, nonfinite=0, k3_sum=0.0, microbatches=0,
                                                   adapter=set(), selftest_k=g.get("selftest_k", 0)))
        for k in ("tokens", "mismatches", "nonfinite"):
            s[k] += g[k]
        s["k3_sum"] += g["k3_sum"]
        s["microbatches"] += 1
        s["adapter"].add(g.get("adapter_sha256"))
    run_json = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    want_steps = run_json.get("steps")
    if not native:
        if not gate:
            problems.append("no gate records (the custom-TIS gate never ran)")
        if want_steps is not None and len(steps) != want_steps:
            problems.append(f"gate records for {len(steps)} rollout steps, expected {want_steps}")
        for rid, s in sorted(steps.items(), key=lambda kv: str(kv[0])):
            if s["tokens"] <= 0:
                problems.append(f"step {rid}: no compared tokens")
    abs_diff = _metric(metrics, "train/train_rollout_logprob_abs_diff")
    kl = _metric(metrics, "train/train_rollout_kl")
    ppo_kl = _metric(metrics, "train/ppo_kl")
    grad = _metric(metrics, "train/grad_norm")
    nonzero_grad = sum(1 for _, v in grad if isinstance(v, (int, float)) and v > 0)
    mismatch_total = sum(s["mismatches"] for s in steps.values())
    bits_ok = bool(steps) and all(s["mismatches"] == 0 and s["nonfinite"] == 0 and s["k3_sum"] == 0.0 for s in steps.values())
    miles_ok = bool(abs_diff) and all(v == 0.0 for _, v in abs_diff) and bool(kl) and all(v == 0.0 for _, v in kl)
    markers = _markers(out / "readback")
    marker_verdict = check_markers(markers, expect_strict={"rollout": not passthrough}) if not native else None
    trainer_exports = _jsonl(str(out / "readback" / "adapter-trainer-rank*.jsonl"))
    installs = [r for r in _jsonl(str(out / "readback" / "sglang-gpu*.jsonl")) if r.get("kind") == "lora_install"]
    adapter_problems = []
    for i, inst in enumerate(installs):
        if inst.get("slot_sha256") != inst.get("streamed_sha256"):
            adapter_problems.append(f"install {i}: slot {inst.get('slot_sha256')} != streamed {inst.get('streamed_sha256')}")
        if i < len(trainer_exports) and inst.get("slot_sha256") != trainer_exports[i]["sha256"]:
            adapter_problems.append(f"install {i}: slot {inst.get('slot_sha256')} != trainer export {trainer_exports[i]['sha256']}")
    if not native:
        if marker_verdict["status"] != "PASS":
            problems += [f"marker: {m}" for m in marker_verdict["problems"]]
        if not passthrough and not installs:
            problems.append("no SGLang adapter-install records (adapter ack missing)")
        problems += adapter_problems
        if not abs_diff or not kl:
            problems.append("Miles CI-history lacks train_rollout_logprob_abs_diff / train_rollout_kl")
    if train_rc not in (None, 0):
        problems.append(f"train.py exited {train_rc}")
    status = "PASS" if (not problems and bits_ok and miles_ok) else "FAIL"
    flip = None
    if expect_flip:
        if expect_flip == "nc-a":
            flip = mismatch_total > 0 or bool(adapter_problems)
        elif expect_flip == "nc-b":
            # the rollout marker reads native (checked with expect_strict rollout=False) and bits differ
            flip = mismatch_total > 0 and marker_verdict is not None and marker_verdict["status"] == "PASS"
        elif expect_flip == "nc-c":
            ks = {s["selftest_k"] for s in steps.values()}
            per_mb = [g["mismatches"] == g.get("selftest_k") for g in gate]
            flip = bool(gate) and all(per_mb) and ks and min(ks) > 0
        status = "PASS-AS-CONTROL" if flip and status == "FAIL" else ("BROKEN-GATE" if status == "PASS" else "FAIL")
    step_time = None
    if run_json.get("train_wall_s") and want_steps:
        step_time = run_json["train_wall_s"] / want_steps
    verdict = dict(
        status=status,
        gated_gen2=bool(run_json.get("gen2")),
        overlay=bool(run_json.get("overlay")),
        problems=problems,
        steps={str(k): {**v, "adapter": sorted(map(str, v["adapter"]))} for k, v in steps.items()},
        mismatches=mismatch_total,
        miles=dict(train_rollout_logprob_abs_diff=abs_diff, train_rollout_kl=kl, ppo_kl=ppo_kl,
                   grad_norm=grad, nonzero_grad_steps=nonzero_grad),
        markers=marker_verdict,
        adapter_installs=len(installs),
        trainer_exports=len(trainer_exports),
        expect_flip=expect_flip,
        train_rc=train_rc,
        train_wall_s=run_json.get("train_wall_s"),
        wall_per_step_s=step_time,
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str) + "\n")
    with open(out / "bundle_gate.jsonl", "w") as fh:
        for rid, s in sorted(verdict["steps"].items()):
            fh.write(json.dumps({"check": "bits", "step": rid, **s}, default=str) + "\n")
        fh.write(json.dumps({"check": "markers", **(marker_verdict or {})}, default=str) + "\n")
        fh.write(json.dumps({"check": "miles_metrics", "abs_diff": abs_diff, "kl": kl}) + "\n")
    (out / "bundle_gate.rc").write_text("0\n" if status in ("PASS", "PASS-AS-CONTROL") else "1\n")
    return verdict


# ----------------------------------------------------------------------------- CLI
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="muse_glimmer.launch", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "preflight", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=None)
        sp.add_argument("--override", default=None, help="JSON object of recipe overrides")
        sp.add_argument("--model", required=True)
        sp.add_argument("--data", required=True)
        sp.add_argument("--reward-fn", required=True)
        sp.add_argument("--steps", type=int, required=True)
        sp.add_argument("--out", required=True)
        sp.add_argument("--control", choices=CONTROLS, default=None)
        sp.add_argument("--selftest", type=int, default=8)
        sp.add_argument("--observe", action="store_true")
        sp.add_argument("--passthrough", action="store_true", help="strict trainer + native (passthrough) rollout")
        sp.add_argument("--native", action="store_true", help="unhooked plumbing arm (no gate)")
        sp.add_argument("--no-gen2", action="store_true",
                        help="DEV ONLY: bundle0 L1 has no gen-2 switch; such a run is never a gated (item 28) run")
        sp.add_argument("--overlay", action="store_true",
                        help="with --no-gen2: RL_KERNEL_MUSE_OVERLAY=1 on both sides (ov/all byte-identical ops)")
        sp.add_argument("--timeout", type=int, default=840)
    rp = sub.add_parser("report")
    rp.add_argument("--out", required=True)
    rp.add_argument("--expect-flip", choices=CONTROLS, default=None)
    rp.add_argument("--passthrough", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ns = _parser().parse_args(argv)
    if ns.cmd == "plan":
        print(json.dumps(plan(ns), indent=2, default=str))
        return 0
    if ns.cmd == "preflight":
        print(json.dumps(preflight(ns), indent=2, default=str))
        return 0
    if ns.cmd == "run":
        return run(ns)
    v = report_run(Path(ns.out), expect_flip=ns.expect_flip, passthrough=ns.passthrough)
    print(json.dumps({k: v[k] for k in ("status", "problems", "mismatches", "wall_per_step_s")}, indent=2))
    return 0 if v["status"] in ("PASS", "PASS-AS-CONTROL") else 1


if __name__ == "__main__":
    sys.exit(main())
