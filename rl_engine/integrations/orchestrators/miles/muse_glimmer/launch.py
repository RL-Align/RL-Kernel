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
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rl_engine.backends.extension import sm100_build
from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles import pins
from rl_engine.integrations.orchestrators.miles.muse_glimmer import recipe

REPO = Path(__file__).resolve().parents[5]
BOOTSTRAP = REPO / "rl_engine/integrations/orchestrators/miles/bootstrap"
# same default as preflight.py P07 / run_8x.sh ($RLK_ROOT/miles-v021): a box restored to another RLK_ROOT must not
# launch a different (or missing) Miles checkout than the one preflight checked
MILES_ROOT = Path(
    os.environ.get(
        "RLK_MILES_ROOT",
        str(Path(os.environ.get("RLK_ROOT", str(Path.home() / "rlk-muse"))) / "miles-v021"),
    )
)
MODELS_ROOT = Path(os.environ.get("RLK_MODELS_ROOT", str(Path.home() / "models")))
SOURCES = {"1.0": MODELS_ROOT / "Muse-Glimmer-30B", "1.5": MODELS_ROOT / "Muse-Glimmer-1.5-30B"}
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
        return src, {"model": str(src), "staged": False, **_checkpoint_identity(src)}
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


def _checkpoint_identity(src: Path) -> dict[str, Any]:
    """Variant (L0 ``detect_variant``: config.json sha256 against the registered manifests; an
    unregistered checkpoint raises) and layer count of a full checkpoint, so the verdict checks the
    markers' variant and the per-layer forward evidence exactly as for a cut (M3-lite)."""
    from rl_engine.models.muse_glimmer.workload import VARIANTS, detect_variant

    found = detect_variant(src)
    key = next((k for k, v in VARIANTS.items() if v is found), None)
    if key is None:
        raise LaunchError(f"{src}: variant {found.name!r} has no registry key")
    cfg = json.loads((src / "config.json").read_text())
    layers = (cfg.get("text_config") or cfg).get("num_hidden_layers")
    if type(layers) is not int or layers < 1:
        raise LaunchError(f"{src}/config.json: no num_hidden_layers")
    return {"variant": key, "layers": layers}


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
_M2_ARGS = {  # m2_controls.sh passes these; they must equal the recipe (items 26-27), never change it
    "rollout_batch_size": lambda cfg: cfg["rollout_batch_size"],
    "n_samples_per_prompt": lambda cfg: cfg["n_samples_per_prompt"],
    "global_batch_size": lambda cfg: cfg["rollout_batch_size"] * cfg["n_samples_per_prompt"],
    "num_steps_per_rollout": lambda cfg: 1,
    "update_weights_interval": lambda cfg: 1,
}


def _check_m2_args(ns: argparse.Namespace, cfg: dict[str, Any]) -> None:
    for name, want in _M2_ARGS.items():
        got = getattr(ns, name, None)
        if got is not None and got != want(cfg):
            raise LaunchError(f"--{name.replace('_', '-')} {got} != the strict recipe's {want(cfg)} (items 26-27)")
    if getattr(ns, "save", None) or getattr(ns, "save_interval", None):
        # Miles asserts --save/--save-hf/--lora-adapter-path with LoRA (miles/utils/lora/arguments.py:253-264,
        # plan 0.1 item 5): a resume case cannot run through this launcher at the pin
        raise LaunchError("--save/--save-interval: Miles 95d7d277 refuses checkpoint save with LoRA "
                          "(miles/utils/lora/arguments.py:253-264); resume cases are not runnable at the pin")


def plan(ns: argparse.Namespace) -> dict[str, Any]:
    cfg = recipe.load_config(ns.config, json.loads(ns.override) if ns.override else None)
    if cfg["topology"] != "disagg":
        raise LaunchError(
            "topology colocate is refused until its safeguards exist (memory-saver resume: KV re-zero and base "
            "digest recheck; engine i == engine j probe, plan item 23); REVIEW.md lens failclosed 9"
        )
    _check_m2_args(ns, cfg)
    lay = recipe.layout(cfg)
    if getattr(ns, "no_verify_weights", False) and not ns.native:
        # FIX_REVIEW M-1: a disabled check never reaches a gated verdict (row 7 rests on the views check)
        raise LaunchError("--no-verify-weights is refused on a gated run: SGLang's bitwise views-vs-checkpoint "
                          "check is part of the verdict (FIX_REVIEW M-1); only the --native plumbing arm skips it")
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
            verify_weights=str(Path(ns.model).resolve()) if not getattr(ns, "no_verify_weights", False) else None,
            m2_dir=str(out),  # items 26-27 evidence: <out>/weight_identity, <out>/adapters (probes/m2 layout)
            decode_graphs=bool(cfg["sglang_decode_graph_max_bs"]),  # item 25 (recipe flags match)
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
    if env.get(menv.SGLANG_MODE) == "strict" and sm100_build():
        argv.append("--sglang-disable-flashinfer-autotune")  # guards.check_server_args requires it there
    if not native:
        # hook H3 only runs on Miles' ray_backend launcher; ours runs train.py directly, so the trainer
        # actors get the strict env explicitly (miles/ray/specs/train.py:223, --train-env-vars JSON)
        argv += ["--train-env-vars", json.dumps(menv.forwarded(env), sort_keys=True)]
    return dict(cwd=str(MILES_ROOT), argv=argv, env=env, config=cfg, out=str(out),
                control=ns.control, passthrough=bool(ns.passthrough), native=native, steps=ns.steps,
                gpus=lay["total_gpus"], layout=lay)


def _visible_gpus(environ: dict[str, str]) -> int:
    """GPUs this launch may use: CUDA_VISIBLE_DEVICES when set, else ``nvidia-smi -L``."""
    cvd = environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return len([d for d in cvd.split(",") if d.strip() not in ("", "-1")])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def _check_gpus(lay: dict[str, Any], environ: dict[str, str]) -> int:
    """Plan item 23: the layout's GPU count must be visible (Ray gets exactly that many)."""
    have = _visible_gpus(environ)
    if have < lay["total_gpus"]:
        raise LaunchError(f"layout needs {lay['total_gpus']} GPUs (trainer DP{lay['trainer_dp']} on "
                          f"{lay['trainer_gpus']}, {lay['engines']} TP1 engines on {lay['engine_gpus']}), "
                          f"{have} visible")
    return have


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
    keep = menv.check_inherited(os.environ, p["env"])
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(menv.PREFIX)}, **p["env"], **keep}
    if not p["native"]:
        menv.check_known(env)
    if os.environ.get("RAY_ADDRESS"):
        raise LaunchError("RAY_ADDRESS is set: the launcher starts its own private Ray head (env reaches the "
                          "workers through it); an external cluster would not carry the strict env")
    return dict(status="OK", miles_revision=rev, stage=info, argv_len=len(p["argv"]), env=p["env"])


def run(ns: argparse.Namespace) -> int:
    p = plan(ns)
    out = Path(p["out"])
    out.mkdir(parents=True, exist_ok=True)
    rev = _check_miles_checkout()
    staged, stage_info = stage_model(ns.model, out)
    argv = [str(staged) if a == "@staged" else a for a in p["argv"]]
    py = os.environ.get("PY", sys.executable)
    keep = menv.check_inherited(os.environ, p["env"])  # raises on unknown / conflicting caller switches
    if os.environ.get("RAY_ADDRESS"):
        raise LaunchError("RAY_ADDRESS is set: the launcher starts its own private Ray head")
    base = {k: v for k, v in os.environ.items() if not k.startswith(menv.PREFIX)}
    base.pop(menv.SGLANG_PACKAGE_ENV, None)
    env = {**base, **p["env"], **keep}
    env["M2_REWARD_TOKENIZER"] = str(staged)
    # Ray's driver-side log dedup (on by default) folds lines that differ only in numbers across actors into one
    # "<last line> [repeated Nx across cluster]" (and drops a single repeat): with 4 engines the SGLang
    # views-vs-checkpoint reports (and decode stats, markers) that the verdict parses from train.log would be
    # dropped or made unparseable. The 2x layout has one engine and never hit it.
    env["RAY_DEDUP_LOGS"] = "0"
    if not p["native"]:
        menv.check_known(env)
    _check_gpus(p["layout"], env)
    tmp = tempfile.mkdtemp(prefix="rlkm", dir="/tmp")  # short: Ray's unix socket paths are length-limited
    port = _free_port()
    env["RAY_ADDRESS"] = f"127.0.0.1:{port}"
    record = {
        **{k: p[k] for k in ("cwd", "control", "passthrough", "native", "steps", "gpus", "config", "layout")},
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
_PLACEHOLDER_TREES = ("nogit", "unknown", "", None)


def _jsonl(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _jsonl_files(pattern: str) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for path in sorted(glob.glob(pattern)):
        out[path] = [json.loads(line) for line in open(path) if line.strip()]
    return out


def _ci_metrics(ci_dir: Path) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list] = {}
    for row in _jsonl(str(ci_dir / "*.jsonl")):
        key = row.get("metric")
        if key:
            out.setdefault(key, []).extend(tuple(x) for x in row.get("series", []))
    return out


def _metric(metrics: dict[str, list], suffix: str) -> list[tuple[int, Any]]:
    """The series logged under ``suffix`` (exact, or with a policy prefix ``<p>/<suffix>``); two keys
    matching is ambiguous and raises."""
    hits = [key for key in metrics if key == suffix or key.endswith("/" + suffix)]
    if len(hits) > 1:
        raise LaunchError(f"metric {suffix!r} is ambiguous: {sorted(hits)}")
    return sorted(metrics[hits[0]]) if hits else []


def _finite_zero(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0.0


def _finite_pos(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v not in (float("inf"),) and v > 0


def _rollout_files(readback: Path) -> dict[str, list[dict[str, Any]]]:
    return _jsonl_files(str(readback / "sglang-gpu*.jsonl"))


def _markers(readback: Path) -> list[dict[str, Any]]:
    """Trainer markers (T: marker-*.json) and one rollout marker per SGLang engine process (S writes
    its marker fields on every forward record of ``sglang-gpu<dev>-<pid>.jsonl``; one file = one engine
    rank), so "a marker on every rank" is checked per file, not collapsed by contract."""
    from rl_engine.integrations.common.logprob_gate import MARKER_SCHEMA

    out = []
    for path in sorted(glob.glob(str(readback / "marker-*.json"))):
        out.append(json.loads(Path(path).read_text()))
    for path, rows in _rollout_files(readback).items():
        for row in rows:
            if row.get("kind") == "lora_install" or "model_module" not in row:
                continue
            out.append(dict(
                schema=MARKER_SCHEMA, side="rollout", engine=row.get("engine", "sglang"),
                module=row["model_module"], cls=row.get("model_class"), strict=bool(row.get("strict_marker")),
                contract=row.get("contract"), tree=row.get("tree"), variant=row.get("variant"),
                tp_rank=row.get("tp_rank", 0), tp_world=row.get("tp_world", 1), gen2=row.get("gen2"),
                source=Path(path).name,
            ))
            break
    return out


def _run_layout(run_json: dict[str, Any]) -> dict[str, Any] | None:
    """The run's layout (plan item 23): recorded by ``run``; older records (1+1) carry only the config."""
    if run_json.get("layout"):
        return run_json["layout"]
    cfg = run_json.get("config")
    if not cfg:
        return None
    try:
        return recipe.layout({**recipe.DEFAULTS, **cfg})
    except (recipe.RecipeError, RuntimeError, KeyError, TypeError):
        return None


def _check_marker_counts(markers: list[dict[str, Any]], lay: dict[str, Any], *, passthrough: bool) -> list[str]:
    """FIX_REVIEW n-2 / item 23: one trainer marker per DP rank and one rollout marker per engine (an engine
    restart or a missing engine changes the count)."""
    problems = []
    trainer = [m for m in markers if m.get("side") == "trainer"]
    rollout = [m for m in markers if m.get("side") == "rollout"]
    if len(trainer) != lay["trainer_dp"]:
        problems.append(f"{len(trainer)} trainer markers for trainer DP {lay['trainer_dp']}")
    if not passthrough and len(rollout) != lay["engines"]:
        problems.append(f"{len(rollout)} rollout engine markers ({sorted(m.get('source') for m in rollout)}) for "
                        f"{lay['engines']} engines")
    return problems


def _check_tree_variant(markers: list[dict[str, Any]], variant: str | None) -> list[str]:
    problems = []
    trees = sorted({str(m.get("tree")) for m in markers})
    if len(trees) != 1:
        problems.append(f"markers name different trees {trees}")
    for t in trees:
        if t in map(str, _PLACEHOLDER_TREES) or t.endswith("+dirty"):
            problems.append(f"marker tree {t!r} is a placeholder or a dirty checkout")
    variants = sorted({str(m.get("variant")) for m in markers if m.get("variant") is not None})
    if len(variants) > 1:
        problems.append(f"markers name different variants {variants}")
    if variant is not None:
        from rl_engine.models.muse_glimmer.workload import get_variant

        want = get_variant(variant).name
        if variants != [want]:
            problems.append(f"marker variants {variants} are not the cut's {want!r} ({variant})")
    return problems


def _gen2_from_markers(markers: list[dict[str, Any]]) -> dict[str, Any]:
    """Gen 2 as the markers show it (not as the CLI asked): every marker's switch record has GEN2=1 and
    the (single) contract names every gen-2 and overlay op of this L1 tree."""
    from rl_engine.integrations.common import muse_strict

    if not markers:
        return {"gated_gen2": False, "why": "no markers"}
    on = all(isinstance(m.get("gen2"), dict) and str(m["gen2"].get(muse_strict.GEN2_ENV)) == "1" for m in markers)
    contracts = sorted({m.get("contract") for m in markers if m.get("strict")}, key=str)
    if not on or len(contracts) != 1 or not contracts[0]:
        return {"gated_gen2": False, "why": f"switch on every marker={on}, contracts={contracts}"}
    ids = contracts[0].split("+")
    missing = [op for op in muse_strict.required_gen2_ops() if not any(i.startswith(f"muse_glimmer.gen2.{op}[") for i in ids)]
    missing += [f"overlay:{op}" for op in muse_strict.required_overlay_ops()
                if not any(i.startswith(f"muse_overlay.{op}") for i in ids)]
    return {"gated_gen2": not missing, "why": f"contract lacks {missing}" if missing else "ok"}


def _forward_steps(out: Path, *, steps: int, layers: int | None, passthrough: bool) -> dict[str, Any]:
    """Plan gate 4: per rollout step, every trainer forward (``trainer-rank*.jsonl``, keyed by the
    ``rollout_id`` it ran under) and every rollout adapter forward (``sglang-gpu*.jsonl``, keyed by the
    adapter install that preceded it in the same file) through ``check_forward_evidence``."""
    from rl_engine.integrations.common.logprob_gate import _EVIDENCE_FIELDS, check_forward_evidence

    readback = out / "readback"
    per_step: dict[int, list[dict[str, Any]]] = {}
    base_forwards = 0
    rollout_forwards = 0
    fixed_leaf = 0
    per_engine: dict[str, int] = {}
    for path, rows in _rollout_files(readback).items():
        installs_seen = 0
        per_engine[Path(path).name] = 0
        for row in rows:
            if row.get("kind") == "lora_install":
                installs_seen += 1
                continue
            if row.get("kind") != "forward":
                continue
            rollout_forwards += 1
            fixed_leaf += int(row.get("fixed_leaf_calls") or 0)
            if row.get("adapter_sha256") is None:
                base_forwards += 1  # admitted health check (S refuses any other base request)
                continue
            per_engine[Path(path).name] += 1
            per_step.setdefault(installs_seen - 1, []).append({k: row[k] for k in _EVIDENCE_FIELDS})
    trainer_rows = _jsonl(str(readback / "trainer-rank*-*.jsonl"))
    for row in trainer_rows:
        rid = row.get("rollout_id")
        if rid is None:
            continue
        fixed_leaf += int(row.get("fixed_leaf_calls") or 0)
        per_step.setdefault(int(rid), []).append(row["record"])
    problems: list[str] = []
    verdicts = {}
    if not trainer_rows:
        problems.append("no trainer forward evidence (readback/trainer-rank*.jsonl)")
    if not passthrough and rollout_forwards == 0:
        problems.append("no rollout forward evidence (readback/sglang-gpu*.jsonl)")
    if not passthrough:
        # item 23: every engine served adapter forwards (the per-step records then go through the same
        # check_forward_evidence: one base digest, one (weight_version, adapter) per step, every layer)
        idle = sorted(name for name, n in per_engine.items() if n == 0)
        if idle:
            problems.append(f"engines without an adapter forward: {idle}")
    for step in range(steps):
        recs = per_step.get(step, [])
        if passthrough:
            recs = [r for r in recs if r["side"] == "trainer"]
            if not recs:
                problems.append(f"step {step}: no trainer forward evidence")
            continue
        if layers is None:
            problems.append("unknown layer count (no cut provenance)")
            break
        v = check_forward_evidence(recs, expected_layers=layers)
        verdicts[step] = v
        problems += [f"step {step} readback: {m}" for m in v["problems"][:6]]
    return dict(problems=problems, steps=verdicts, base_forwards=base_forwards, rollout_forwards=rollout_forwards,
                trainer_forwards=len(trainer_rows), fixed_leaf_calls=fixed_leaf, engine_forwards=per_engine)


def _adapter_steps(out: Path, *, steps: int, gate: list[dict[str, Any]], engines_expected: int = 1,
                   dp: int = 1) -> dict[str, Any]:
    """Plan gate 5 / item 18 / item 23: per engine (every one of ``engines_expected``), exactly one install
    per rollout step, keyed by its weight version; install k == export k (rank 0's k-th export) == slot
    digest. Under FSDP2 DP-N every rank gathers the full adapter, so a rank > 0 that records its exports
    must record exactly rank 0's sequence (a rank outside 0..DP-1 or a different digest fails)."""
    readback = out / "readback"
    exports = _jsonl(str(readback / "adapter-trainer-rank*.jsonl"))
    exports = sorted(exports, key=lambda r: (r.get("rank", 0), r["export_index"]))
    by_rank: dict[int, list] = {}
    for e in exports:
        by_rank.setdefault(int(e.get("rank", 0)), []).append(e)
    problems: list[str] = []
    if 0 not in by_rank or not set(by_rank) <= set(range(dp)):
        problems.append(f"adapter exports from ranks {sorted(by_rank)}; expected rank 0 (and only ranks 0..{dp - 1})")
    exp = by_rank.get(0, [])
    if [e["export_index"] for e in exp] != list(range(len(exp))):
        problems.append(f"export indices {[e['export_index'] for e in exp]} are not 0..n-1")
    for r, seq in sorted(by_rank.items()):
        if r and [(e["export_index"], e["sha256"]) for e in seq] != [(e["export_index"], e["sha256"]) for e in exp]:
            problems.append(f"rank {r} exported a different adapter sequence than rank 0 (FSDP2 regather)")
    engines = {}
    for path, rows in _rollout_files(readback).items():
        inst = [r for r in rows if r.get("kind") == "lora_install"]
        engines[Path(path).name] = inst
    if not any(engines.values()):
        problems.append("no SGLang adapter-install records (adapter ack missing)")
    if len(engines) != engines_expected:
        problems.append(f"{len(engines)} SGLang engine record files {sorted(engines)} for {engines_expected} engines")
    for name, inst in engines.items():
        if len(inst) != steps or len(exp) != steps:
            problems.append(f"{name}: {len(inst)} installs, {len(exp)} exports for {steps} rollout steps")
        for k, rec in enumerate(inst):
            if rec.get("weight_version") != k + 1:
                problems.append(f"{name}: install {k} has weight_version {rec.get('weight_version')}, expected {k + 1}")
            if rec.get("slot_sha256") != rec.get("streamed_sha256"):
                problems.append(f"{name}: install {k}: slot {rec.get('slot_sha256')} != streamed {rec.get('streamed_sha256')}")
            if k < len(exp) and rec.get("streamed_sha256") != exp[k]["sha256"]:
                problems.append(f"{name}: install {k}: streamed {rec.get('streamed_sha256')} != trainer export {exp[k]['sha256']}")
            if rec.get("rank") != 32 or float(rec.get("alpha") or 0) != 64.0:
                problems.append(f"{name}: install {k}: LoRA r{rec.get('rank')} alpha {rec.get('alpha')} (plan D5: r32 alpha 64)")
    acks = [g.get("adapter_ack") for g in gate]
    if gate and not all(a is True for a in acks):
        problems.append(f"in-loop adapter ack not True on {sum(1 for a in acks if a is not True)} of {len(acks)} microbatches")
    return dict(problems=problems, installs={k: len(v) for k, v in engines.items()}, exports=len(exp),
                exporting_ranks=sorted(by_rank))


def _backward_steps(out: Path, *, steps: int, gen2: bool, dp: int = 1) -> dict[str, Any]:
    """Item 28: the trainer's backward kernels per rollout step and DP rank (H6 writes
    ``snapshot_backward_runtime`` after each ``train(rollout_id)``). Under gen 2 each record must hold
    exactly the gated gen-2 backward set (FIX_REVIEW m-2, ``muse_strict.check_gen2_backward_required``);
    item 27 / m-1: each record's weight-guard report is ok (every layer checked in every backward)."""
    from rl_engine.integrations.common import muse_strict

    rows = _jsonl(str(out / "readback" / "trainer-bwd-rank*.jsonl"))
    problems: list[str] = []
    seen = {}
    for r in rows:
        seen.setdefault(int(r["rollout_id"]), []).append(r)
    kernels = sorted({rec.get("kernel_id") for r in rows for rec in (r.get("snapshot") or {}).values()}, key=str)
    for step in range(steps):
        recs = seen.get(step, [])
        if not recs or not any(r.get("snapshot") for r in recs):
            problems.append(f"step {step}: no trainer backward-kernel record")
        ranks = sorted(int(r.get("rank", 0)) for r in recs)
        if recs and ranks != list(range(dp)):
            problems.append(f"step {step}: backward records from ranks {ranks}, expected one per DP rank 0..{dp - 1}")
        for r in recs:
            snap = r.get("snapshot") or {}
            if gen2:
                problems += [f"step {step} rank {r.get('rank')}: {m}" for m in muse_strict.check_gen2_backward_required(snap)]
            guard = r.get("weight_guard")
            if not isinstance(guard, dict) or guard.get("ok") is not True:
                problems.append(f"step {step} rank {r.get('rank')}: item-27 weight guard not ok: {guard}")
    return dict(problems=problems, kernels=kernels)


def _one_update_steps(out: Path, *, steps: int, dp: int, microbatches: int) -> dict[str, Any]:
    """Items 26-27 at any DP: per rollout step, a weight-identity record (``fwd_bwd_identity``, 1-based
    steps) from every DP rank, each judged ok (forward -> backward -> optimizer saw one weight set) with
    exactly one optimizer step, and the grad forwards of all ranks summing to the global batch's
    microbatches (global batch = rollout batch, split over the DP ranks)."""
    from rl_engine.integrations.orchestrators.miles import fwd_bwd_identity as fbi

    path = out / "weight_identity"
    problems: list[str] = []
    recs = fbi.read_records(str(path)) if path.exists() else {}
    per_step = {}
    for k in range(1, steps + 1):
        by_rank = recs.get(k, {})
        ok, detail = fbi.check_step(by_rank, world_size=dp)
        if not ok:
            problems.append(f"step {k - 1}: weight identity {'missing' if ok is None else 'FAIL'}: {json.dumps(detail)[:240]}")
            if ok is None:
                continue
        opt = {r: (rec.get("n") or {}).get("opt_pre", 0) for r, rec in by_rank.items()}
        fwd = {r: (rec.get("n") or {}).get("fwd", 0) for r, rec in by_rank.items()}
        if any(v != 1 for v in opt.values()):
            problems.append(f"step {k - 1}: optimizer steps per rank {opt}, expected exactly 1 (item 26)")
        if sum(fwd.values()) != microbatches or any(v < 1 for v in fwd.values()):
            problems.append(f"step {k - 1}: grad forwards per rank {fwd} (sum {sum(fwd.values())}), expected "
                            f"{microbatches} microbatches over {dp} ranks (global batch = rollout batch)")
        per_step[k - 1] = {"opt": opt, "fwd": fwd}
    return dict(problems=problems, steps=per_step)


_VIEWS_LINE = "RLK sglang-strict: weight views vs checkpoint: "
_RAY_DEDUP_TAIL = re.compile(r"\s*(?:\x1b\[[0-9;]*m)*\s*\[repeated \d+x across cluster\].*$")


def _weight_views_verified(out: Path) -> dict[str, Any]:
    """FIX_REVIEW M-1: a strict rollout run passes only if SGLang's bitwise views-vs-checkpoint check
    ran (``--no-verify-weights`` skips it) and found nothing: at least one report line in train.log,
    each with checked > 0, no mismatched tensor and zero padding rows. Row 7 (trainer base ==
    checkpoint == rollout views) rests on this check."""
    problems: list[str] = []
    reports = []
    env = (json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}).get("environment") or {}
    if not env.get(menv.SGLANG_VERIFY_WEIGHTS):
        problems.append(f"run.json environment has no {menv.SGLANG_VERIFY_WEIGHTS} (weight verification off; FIX_REVIEW M-1)")
    log = out / "train.log"
    for line in log.read_text(errors="replace").splitlines() if log.exists() else []:
        i = line.find(_VIEWS_LINE)
        if i < 0:
            continue
        try:  # tolerate a Ray dedup suffix ("... [repeated 3x across cluster]", possibly ANSI-dimmed)
            reports.append(json.loads(_RAY_DEDUP_TAIL.sub("", line[i + len(_VIEWS_LINE):]).strip()))
        except json.JSONDecodeError:
            problems.append(f"unparseable views-vs-checkpoint report: {line[i:][:160]}")
    if not reports:
        problems.append("no SGLang views-vs-checkpoint report (run with weight verification; FIX_REVIEW M-1)")
    for r in reports:
        if not isinstance(r, dict) or int(r.get("checked") or 0) <= 0 or r.get("mismatched"):
            problems.append(f"views-vs-checkpoint: {str(r)[:200]}")
        elif int((r.get("padding") or {}).get("nonzero") or 0):
            problems.append(f"views-vs-checkpoint: non-zero padding rows {r['padding']}")
    return dict(problems=problems, reports=reports)


def _recount(out: Path) -> dict[str, Any]:
    from rl_engine.validation.models.muse_glimmer.miles_run_report import recount

    try:
        r = recount(out)
    except Exception as exc:  # noqa: BLE001 - reported as a failed check, never skipped
        return {"status": "ERROR", "problems": [f"recount raised {type(exc).__name__}: {exc}"]}
    return {k: r[k] for k in ("status", "problems", "calls", "tokens", "mismatches", "nonfinite")}


def report_run(out: Path, *, expect_flip: str | None = None, train_rc: int | None = None,
               native: bool = False, passthrough: bool = False) -> dict[str, Any]:
    """The run verdict (section 2 gates 1-6 in their M2 form); writes verdict.json + bundle_gate.*.

    Status: ``PASS`` only for a gated gen-2 run (gen 2 read from the markers) with every gate met;
    ``DEV-PASS`` for the same evidence without gen 2 (never an acceptance result, rc 1); controls give
    ``PASS-AS-CONTROL`` only with their full signature, ``BROKEN-GATE`` when the baseline gate passed."""
    from rl_engine.integrations.common.logprob_gate import check_markers

    out = Path(out)
    problems: list[str] = []
    gate = _jsonl(str(out / "gate" / "gate-rank*.jsonl"))
    metrics = _ci_metrics(out / "ci")
    steps: dict[int, dict[str, Any]] = {}
    for g in gate:
        s = steps.setdefault(int(g["rollout_id"]), dict(tokens=0, response_tokens=0, mismatches=0, nonfinite=0,
                                                        k3_sum=0.0, microbatches=0, adapter=set(),
                                                        selftest_k=g.get("selftest_k", 0), flips=0))
        for k in ("tokens", "mismatches", "nonfinite"):
            s[k] += g[k]
        s["response_tokens"] += int(g.get("response_tokens", -10**9))
        s["k3_sum"] += g["k3_sum"]
        s["microbatches"] += 1
        s["flips"] += len(g.get("selftest_positions") or [])
        s["adapter"].add(g.get("adapter_sha256"))
    run_json = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    want_steps = int(run_json.get("steps") or len(steps) or 0)
    layers = (run_json.get("stage") or {}).get("layers")
    variant = (run_json.get("stage") or {}).get("variant")
    lay = _run_layout(run_json)
    dp = lay["trainer_dp"] if lay else 1
    if not native:
        # FIX_REVIEW m-5: the step count and the variant come from the launch record, never from the evidence
        if not run_json.get("steps"):
            problems.append("no run.json step count (the step-count check cannot run)")
        if variant is None:
            problems.append("no run.json stage variant (the marker-variant check cannot run)")
        if lay is None:
            problems.append("no run.json layout/config (engine count and DP size cannot be checked; item 23)")
        gate_ranks: dict[int, set[int]] = {}
        for g in gate:
            gate_ranks.setdefault(int(g["rollout_id"]), set()).add(int(g.get("rank", 0)))
        for rid, ranks in sorted(gate_ranks.items()):
            if sorted(ranks) != list(range(dp)):
                problems.append(f"step {rid}: gate records from trainer ranks {sorted(ranks)}, expected every DP rank 0..{dp - 1}")
        if not gate:
            problems.append("no gate records (the custom-TIS gate never ran)")
        if sorted(steps) != list(range(want_steps)):
            problems.append(f"gate records for rollout steps {sorted(steps)}, expected 0..{want_steps - 1}")
        for rid, s in sorted(steps.items()):
            if s["tokens"] <= 0:
                problems.append(f"step {rid}: no compared tokens")
            if s["tokens"] != s["response_tokens"]:
                problems.append(f"step {rid}: compared tokens {s['tokens']} != sum of response lengths {s['response_tokens']}")
    abs_diff = _metric(metrics, "train/train_rollout_logprob_abs_diff")
    kl = _metric(metrics, "train/train_rollout_kl")
    ppo_kl = _metric(metrics, "train/ppo_kl")
    grad = _metric(metrics, "train/grad_norm")
    nonzero_grad = sum(1 for _, v in grad if _finite_pos(v))
    mismatch_total = sum(s["mismatches"] for s in steps.values())
    bits_ok = bool(steps) and all(s["mismatches"] == 0 and s["nonfinite"] == 0 and s["k3_sum"] == 0.0 for s in steps.values())
    if not native and steps and not bits_ok:
        bad = {rid: (s["mismatches"], s["nonfinite"], s["k3_sum"]) for rid, s in sorted(steps.items())
               if s["mismatches"] or s["nonfinite"] or s["k3_sum"]}
        problems.append(f"bits: (mismatches, nonfinite, k3) per failing step {bad}")
    miles_problems = []
    for name, series, check in (("train_rollout_logprob_abs_diff", abs_diff, _finite_zero),
                                ("train_rollout_kl", kl, _finite_zero), ("ppo_kl", ppo_kl, _finite_zero)):
        if len(series) != want_steps:
            miles_problems.append(f"Miles {name}: {len(series)} values for {want_steps} steps")
        bad = [(st, v) for st, v in series if not check(v)]
        if bad:
            miles_problems.append(f"Miles {name} != 0.0 at {bad[:4]}")
    if len(grad) != want_steps:
        miles_problems.append(f"Miles grad_norm: {len(grad)} values for {want_steps} steps")
    if any(not (_finite_pos(v) or _finite_zero(v)) for _, v in grad):
        miles_problems.append(f"Miles grad_norm has a non-finite value: {grad}")
    if nonzero_grad < 1:
        miles_problems.append("no step with grad_norm > 0 (item 18: the adapter never trained)")
    miles_ok = not miles_problems
    markers = _markers(out / "readback")
    marker_verdict = check_markers(markers, expect_strict={"rollout": not passthrough}) if not native else None
    gen2_state = _gen2_from_markers([m for m in markers if m.get("strict")]) if not native else {"gated_gen2": False}
    fwd = adapters = bwd = recount = updates = None
    if not native:
        problems += miles_problems
        if marker_verdict["status"] != "PASS":
            problems += [f"marker: {m}" for m in marker_verdict["problems"]]
        problems += [f"marker: {m}" for m in _check_tree_variant(markers, variant)]
        if lay is not None:
            problems += [f"marker: {m}" for m in _check_marker_counts(markers, lay, passthrough=passthrough)]
        fwd = _forward_steps(out, steps=want_steps, layers=layers, passthrough=passthrough)
        problems += fwd["problems"]
        if not passthrough:
            adapters = _adapter_steps(out, steps=want_steps, gate=gate, engines_expected=lay["engines"] if lay else 1,
                                      dp=dp)
            problems += adapters["problems"]
        bwd = _backward_steps(out, steps=want_steps, gen2=gen2_state["gated_gen2"], dp=dp)
        problems += bwd["problems"]
        if lay is not None:
            mbs = int((run_json.get("config") or {}).get("micro_batch_size") or 1)
            updates = _one_update_steps(out, steps=want_steps, dp=dp, microbatches=lay["global_batch"] // mbs)
            problems += updates["problems"]
        if not passthrough:
            views = _weight_views_verified(out)
            problems += views["problems"]
        recount = _recount(out)
        if recount["status"] != "AGREE":
            problems += [f"recount: {m}" for m in recount["problems"][:6]] or ["recount did not AGREE"]
        if run_json.get("gen2") and not gen2_state["gated_gen2"]:
            problems.append(f"run asked for gen 2 but the markers do not show it: {gen2_state['why']}")
    if train_rc not in (None, 0):
        problems.append(f"train.py exited {train_rc}")
    gate_ok = not problems and bits_ok and miles_ok
    if gate_ok:
        status = "PASS" if gen2_state["gated_gen2"] else "DEV-PASS"
    else:
        status = "FAIL"
    flip = None
    signature: list[str] = []
    if expect_flip:
        full = train_rc in (None, 0) and sorted(steps) == list(range(want_steps)) and want_steps > 0
        if not full:
            signature.append("control run incomplete (train rc != 0 or a rollout step without gate records)")
        if expect_flip == "nc-a":
            # gate 6(a): the initial adapter stays installed; from the first optimizer step on every
            # rollout mismatches, grad_norm > 0 at step 0, and the adapter ack fails at those steps
            later = [rid for rid in steps if rid >= 1]
            if want_steps < 2:
                signature.append("NC-A needs >= 2 rollout steps")
            if steps.get(0, {}).get("mismatches", 1) != 0:
                signature.append("NC-A step 0 (initial adapter on both sides) must match")
            if not all(steps[r]["mismatches"] > 0 for r in later) or not later:
                signature.append("NC-A: a rollout after the first optimizer step had 0 mismatches")
            if not (grad and _finite_pos(grad[0][1])):
                signature.append("NC-A precondition grad_norm > 0 at step 0 not met")
            # the skipped installs leave the slots on the initial adapter: slot != streamed (== export)
            if not adapters or not any(("trainer export" in m or "slot" in m) for m in adapters["problems"]):
                signature.append("NC-A: the adapter-digest check did not fail")
            if not all(g.get("adapter_ack") is False for g in gate if g["rollout_id"] >= 1):
                signature.append("NC-A: the in-loop adapter ack did not fail after step 0")
        elif expect_flip == "nc-b":
            if steps.get(0, {}).get("mismatches", 0) <= 0:
                signature.append("NC-B: no mismatch at the first rollout step")
            if marker_verdict is None or marker_verdict["status"] != "PASS":
                signature.append("NC-B: the rollout marker did not read native")
        elif expect_flip == "nc-c":
            per_mb = [g["mismatches"] == len(g.get("selftest_positions") or []) for g in gate]
            full_k = [len(g.get("selftest_positions") or []) == g.get("selftest_k") for g in gate]
            if not gate or not all(per_mb):
                signature.append("NC-C: a microbatch's mismatches != its flipped positions")
            if not any(full_k) or not any(g.get("selftest_k", 0) > 0 for g in gate):
                signature.append("NC-C: no microbatch flipped the full k (k > 0)")
            if not all(s["k3_sum"] > 0 for s in steps.values() if s["flips"]):
                signature.append("NC-C: FP64 k3 == 0 on a step with flips")
        flip = not signature
        if status in ("PASS", "DEV-PASS"):
            status = "BROKEN-GATE"
        elif flip:
            status = "PASS-AS-CONTROL" if gen2_state["gated_gen2"] or passthrough else "DEV-PASS-AS-CONTROL"
        else:
            status = "FAIL"
    step_time = None
    if run_json.get("train_wall_s") and want_steps:
        step_time = run_json["train_wall_s"] / want_steps
    verdict = dict(
        status=status,
        gated_gen2=gen2_state["gated_gen2"],
        gen2_detail=gen2_state,
        overlay=bool(run_json.get("overlay")),
        problems=problems,
        control_signature=signature,
        steps={str(k): {**v, "adapter": sorted(map(str, v["adapter"]))} for k, v in sorted(steps.items())},
        mismatches=mismatch_total,
        miles=dict(train_rollout_logprob_abs_diff=abs_diff, train_rollout_kl=kl, ppo_kl=ppo_kl,
                   grad_norm=grad, nonzero_grad_steps=nonzero_grad),
        markers=marker_verdict,
        readback=None if fwd is None else {k: v for k, v in fwd.items() if k != "steps"},
        adapters=adapters,
        backward=bwd,
        one_update=updates,
        layout=lay,
        recount=recount,
        expect_flip=expect_flip,
        train_rc=train_rc,
        train_wall_s=run_json.get("train_wall_s"),
        wall_per_step_s=step_time,
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str) + "\n")
    with open(out / "bundle_gate.jsonl", "w") as fh:
        for rid, s in sorted(verdict["steps"].items(), key=lambda kv: int(kv[0])):
            fh.write(json.dumps({"check": "bits", "step": int(rid), **s}, default=str) + "\n")
        fh.write(json.dumps({"check": "markers", **(marker_verdict or {})}, default=str) + "\n")
        fh.write(json.dumps({"check": "miles_metrics", "abs_diff": abs_diff, "kl": kl, "ppo_kl": ppo_kl}) + "\n")
        fh.write(json.dumps({"check": "verdict", "status": status, "gated_gen2": gen2_state["gated_gen2"]}) + "\n")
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
        sp.add_argument("--no-verify-weights", action="store_true",
                        help="--native arm only: a gated run refuses it (FIX_REVIEW M-1)")
        # m2_controls.sh arguments: checked equal to the recipe (never change it)
        for name in _M2_ARGS:
            sp.add_argument("--" + name.replace("_", "-"), type=int, default=None)
        sp.add_argument("--save", default=None)
        sp.add_argument("--save-interval", type=int, default=None)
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
    out = Path(ns.out)
    rj = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    if "train_rc" not in rj:
        # FIX_REVIEW M-3: a run without its recorded exit code is never re-judged as a pass
        print(json.dumps({"status": "FAIL", "problems": [f"{out}/run.json has no train_rc"]}, indent=2))
        return 1
    v = report_run(out, expect_flip=ns.expect_flip, train_rc=rj["train_rc"], native=bool(rj.get("native")),
                   passthrough=ns.passthrough or bool(rj.get("passthrough")) or rj.get("control") == "nc-b")
    print(json.dumps({k: v[k] for k in ("status", "problems", "mismatches", "wall_per_step_s")}, indent=2))
    return 0 if v["status"] in ("PASS", "PASS-AS-CONTROL") else 1


if __name__ == "__main__":
    sys.exit(main())
