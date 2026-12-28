#!/usr/bin/env python3
"""Preflight of the RELEASE v1 8x run (plan 0.1 item 23): 4 strict SGLang TP1 engines + TorchTitan FSDP2 DP4.

Called by ``preflight.sh`` (which sources the miles-env first) and by ``run_8x.sh`` before anything starts.
Every check is PASS, FAIL, WARN (recorded, does not block) or SKIP. Exit 0 only when no check FAILs.
With ``--dry-run`` the checks that need the 8x hardware or a GPU are SKIPped, the rest run, and the exit code
is 0 whatever they say: the report then reads "WOULD REFUSE" instead of "REFUSE". Results go to stdout and to
``<out>/preflight.json``.

Checks (ids are stable; docs/integrations/orchestrators/miles/muse-glimmer.md lists them):
  P01 gpus        GPU count, one SKU, >= 79 GiB, driver >= 580, a compute capability with strict kernels: 9.0 (H100)
                  or 10.0 (B200) (nvidia-smi); it selects the evidence box (BOXES) of P03, P07, P09 and P14
  P02 gpu_idle    no compute process on any GPU
  P03 sku         SKU and SM count vs the evidence box; a new SKU makes P14 mandatory
  P04 topology    nvidia-smi topo -m (recorded only)
  P05 host_ram    MemTotal >= 256 GiB (plan D8; WARN below 600 GiB, 8X_READINESS S0), MemAvailable >= 200 GiB
  P06 disk        free space under --out >= 50 GB (WARN below 150 GB)
  P07 env_pins    torch / transformers / triton / ray versions (the box manifest, configs/hardware/muse_glimmer_miles_*.json),
                  sglang-miles, torchtitan and Miles commits (pins.py) with clean checkouts, CUDA_HOME = CUDA 13.4 shim,
                  SGLANG_RUST_BUILD_MODE=never, HF offline, RAY_ADDRESS unset
  P08 tree        the release tree: HEAD, git tree, clean (a dirty tree makes every marker FAIL), tag recorded
  P09 ext         rl_engine/_C of THIS tree: imports, det_gemm_sm90_compiled(), every *sm90* entry point the strict
                  model and the CUDA backends call is present (the sm_90a code itself runs in P14). On an SM100 box:
                  a KERNEL_ALIGN_SM100=1 build with every *sm100* entry point
  P10 models      checkpoint present, variant identified by config.json, verify_checkpoint + prompt identity
                  (tools/validation/models/museglimmer_reference.py; all shards hashed unless --no-hash-shards)
  P11 launch      launcher plan + preflight for the 8x config: gen 2 on both sides (OVERLAY=1 GEN2=1, no op subsets),
                  CUBLASLT_WORKSPACE_SIZE=1 CUBLAS_WORKSPACE_CONFIG=:16:8, strict mode, 4 engines x TP1, DP4,
                  seq 16384, one optimizer update per rollout step, LoRA r32/a64 on the 7 fully qualified targets,
                  the exact gate; decode CUDA graph state (plan item 25) recorded
  P12 cuts        layer cuts m10/m15 x L1/L4/L16 (tool provenance); the L4 cuts are required (smoke + P14)
  P13 gate7       gate 7 pre-W10 result recorded at this tree (probes/tpgate/gate7_status.py record-8x);
                  recorded, never blocking for the TP1 run (plan section 2)
  P14 bitcheck    gen-2 bit check on this box (probes/gen2all/g2_gate.py sections E,B,C on m10-L4 and m15-L4, one
                  GPU, ~45 s): self-consistency PASS and every digest equal to the evidence box's reference
                  (kernels/*/STATE.md "Device dependencies": run it first on a new SKU; run_8x.sh runs it always)
  P15 data_reward selected prompt set present with its pinned sha256; the correctness reward (probes/m2/m2_rewards.py,
                  M2_REWARD=correct) scores a right / wrong GSM8K and MATH answer 1 / 0 through the tokenizer path
  P16 tools       probes the gate report needs (m2_step_report, nc_gate, m2_rewards, reward_fn, g2_gate,
                  gate7_status) and the verl reward scorers m2_rewards loads
  P17 limits      host limits that only bite with 8 GPU processes on a fresh box: /dev/shm (NCCL SHM transport,
                  Ray object store; FAIL < 2 GiB free, WARN < 32) and the open-file soft limit (FAIL < 8192, WARN < 65536)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[2]
R = Path(os.environ.get("RLK_ROOT", str(Path.home() / "rlk-muse")))
MODELS_ROOT = Path(os.environ.get("RLK_MODELS_ROOT", str(Path.home() / "models")))
MODELS = {"1.0": MODELS_ROOT / "Muse-Glimmer-30B", "1.5": MODELS_ROOT / "Muse-Glimmer-1.5-30B"}
VTAG = {"1.0": "m10", "1.5": "m15"}
CONFIG_8X = REPO / "configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml"
# The selected sets (probes/m2/READINESS_NOTE.md item 4; train.parquet prefixes 110630c9 / d5b95fc9 / 1f50ef9a there).
# The launcher reads train.jsonl (launch._data_file), so that file is pinned.
DATA_PINS = {
    "data/m2-mix/selected-full/m10/train.jsonl": "f14ec52bebaff5d9f5fb6cdb5aaf43ae1ad4af5b4e6aa28d6f1f330105a91107",
    "data/m2-mix/selected-full/m15/train.jsonl": "0985067a84fee933feb55e842308c93a487a913f8dc71c2601900891d91ff5ee",
    "data/m2-mix/selected-full/both/train.jsonl": "6d527d698f3a045457134b758d04e2c26fa60ecec431f10aaa61abfec99414c8",
    "data/m2-mix/selected-full/selection.json": "141c2cd07012f715bc2e6be83ede03b283e4ab7b3e4047f8fc990d5be5901a2b",
}
BITCHECK_REF = REPO / "docs/validation/muse-glimmer-miles-sglang"


class Box(NamedTuple):
    """An evidence box. The architecture picks the strict kernels, so each has its own environment manifest,
    P14 reference digests and ``_C`` build switches; the two are never compared with each other."""

    sku: str
    sm: int
    cc: str
    manifest: Path
    refs: Path
    build: str


BOXES = {
    "9.0": Box(
        "NVIDIA H100 80GB HBM3",
        132,
        "9.0",
        REPO / "configs/hardware/muse_glimmer_miles_h100.json",
        BITCHECK_REF / "bitcheck-ref",
        "TORCH_CUDA_ARCH_LIST=9.0 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1",
    ),
    "10.0": Box(
        "NVIDIA B200",
        148,
        "10.0",
        REPO / "configs/hardware/muse_glimmer_miles_b200.json",
        BITCHECK_REF / "bitcheck-ref-b200",
        "TORCH_CUDA_ARCH_LIST=10.0 KERNEL_ALIGN_SM100=1",
    ),
}
LORA_TARGETS = "*.self_attn.q_proj,*.self_attn.k_proj,*.self_attn.v_proj,*.self_attn.o_proj,*.mlp.gate_proj,*.mlp.up_proj,*.mlp.down_proj"
GATE_PATH = "rl_engine.integrations.orchestrators.miles.gate.exact_gate"
# --layout 2x: a runbook rehearsal on the 2x box (trainer GPU0 + one engine GPU1), never the release run
REHEARSAL_2X = {"trainer_gpus": 1, "rollout_gpus": 1}


class Report:
    def __init__(self, dry_run: bool):
        self.rows: list[dict] = []
        self.dry_run = dry_run
        self.facts: dict = {}

    def add(self, cid: str, name: str, status: str, detail: str) -> None:
        assert status in ("PASS", "FAIL", "WARN", "SKIP"), status
        self.rows.append({"id": cid, "check": name, "status": status, "detail": detail})
        print(f"[preflight] {cid} {name:<12} {status:<4} {detail}", flush=True)

    def hard_fail(self, cid: str, name: str, detail: str) -> None:
        """FAIL; in a dry run a SKIP that the verdict lists under "would refuse"."""
        if self.dry_run:
            self.rows.append({"id": cid, "check": name, "status": "SKIP", "detail": detail, "would_fail": True})
            print(f"[preflight] {cid} {name:<12} SKIP (dry-run; WOULD FAIL) {detail}", flush=True)
        else:
            self.add(cid, name, "FAIL", detail)

    def failed(self) -> list[str]:
        return [r["id"] for r in self.rows if r["status"] == "FAIL"]

    def would_fail(self) -> list[str]:
        return [r["id"] for r in self.rows if r.get("would_fail")]


def sh(cmd: list[str], *, env: dict | None = None, timeout: int = 600, cwd: str | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, cwd=cwd)
    except FileNotFoundError as e:
        return 127, str(e)
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout} s: {' '.join(cmd)}"
    return p.returncode, (p.stdout + p.stderr).strip()


def git(path: Path, *args: str) -> str:
    rc, out = sh(["git", "-C", str(path), *args])
    return out if rc == 0 else ""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_tail(text: str) -> dict:
    """The JSON object a launcher subcommand prints after rl_engine's stdout log lines."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("{"):
            return json.loads("\n".join(lines[i:]))
    raise ValueError("no JSON object in the output")


def py_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_KERNEL_MUSE_")}
    env.update(extra)
    return env


# ----------------------------------------------------------------------------------------------- checks
def check_gpus(rep: Report, a) -> list[dict]:
    rc, out = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,compute_cap",
                  "--format=csv,noheader,nounits"], timeout=60)
    if rc != 0:
        rep.add("P01", "gpus", "FAIL", f"nvidia-smi rc={rc}: {out[:200]}")
        return []
    gpus = []
    for line in out.splitlines():
        idx, name, mem, drv, cc = [x.strip() for x in line.split(",")]
        gpus.append({"index": int(idx), "name": name, "mem_mib": int(float(mem)), "driver": drv, "cc": cc})
    rep.facts["gpus"] = gpus
    problems = []
    if len(gpus) != a.gpus:
        problems.append(f"{len(gpus)} GPUs, need {a.gpus}")
    names = sorted({g["name"] for g in gpus})
    if len(names) != 1:
        problems.append(f"mixed SKUs {names}")
    if not all(g["mem_mib"] >= 79 * 1024 for g in gpus):
        problems.append("a GPU has < 79 GiB")
    if not all(int(g["driver"].split(".")[0]) >= 580 for g in gpus):
        problems.append(
            f"driver {sorted({g['driver'] for g in gpus})} < 580 (cu134 wheels need >= 580)"
        )
    ccs = sorted({g["cc"] for g in gpus})
    if len(ccs) != 1 or ccs[0] not in BOXES:
        problems.append(f"compute capability {ccs}: strict kernels exist for {sorted(BOXES)} only")
    else:
        a.box = BOXES[ccs[0]]
        model = a.box.sku.split()[1]
        if not all(model in g["name"] for g in gpus):
            problems.append(f"not {model}: {names}")
    if problems:
        rep.hard_fail("P01", "gpus", "; ".join(problems))
    else:
        rep.add(
            "P01",
            "gpus",
            "PASS",
            f"{len(gpus)} x {names[0]}, driver {gpus[0]['driver']}, cc {ccs[0]}",
        )
    return gpus


def check_idle(rep: Report, a) -> None:
    rc, out = sh(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader"], timeout=60)
    if rep.dry_run:
        rep.add("P02", "gpu_idle", "SKIP", f"dry-run ({len(out.splitlines()) if rc == 0 else '?'} compute processes now)")
        return
    busy = [ln for ln in out.splitlines() if ln.strip()] if rc == 0 else ["nvidia-smi failed"]
    if busy and a.layout == "2x":  # the shared 2x box: the rehearsal's GPU jobs queue on gpu_run.sh
        rep.add("P02", "gpu_idle", "WARN", f"2x rehearsal on a shared box, busy now: {busy[:4]}")
        return
    rep.add("P02", "gpu_idle", "FAIL" if busy else "PASS", f"busy: {busy[:4]}" if busy else "no compute process")


def check_sku(rep: Report, a, gpus: list[dict]) -> bool:
    """True when the box differs from the evidence box (P14 then must run and pass)."""
    if rep.dry_run:
        rep.add("P03", "sku", "SKIP", "dry-run (no CUDA context on a shared box)")
        return False
    code = ("import json, torch; p = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())];"
            "print(json.dumps([[x.name, x.multi_processor_count, f'{x.major}.{x.minor}'] for x in p]))")
    rc, out = sh([a.py, "-s", "-c", code], timeout=120)
    try:
        props = json.loads(out.splitlines()[-1])
    except (ValueError, IndexError):
        rep.add("P03", "sku", "FAIL", f"torch device query failed rc={rc}: {out[-200:]}")
        return True
    rep.facts["device_props"] = props
    ref = (a.box.sku, a.box.sm, a.box.cc)
    new = any(tuple(p) != ref for p in props)
    rep.add(
        "P03",
        "sku",
        "WARN" if new else "PASS",
        (
            f"NEW SKU vs the evidence box ({ref}): {sorted({tuple(p) for p in props})}; P14 is mandatory"
            if new
            else f"{props[0][0]}, {props[0][1]} SMs, cc {props[0][2]} = evidence box"
        ),
    )
    return new


def check_topology(rep: Report, a) -> None:
    rc, out = sh(["nvidia-smi", "topo", "-m"], timeout=60)
    (a.out / "topology.txt").write_text(out + "\n")
    rep.add("P04", "topology", "WARN" if rc else "PASS", f"recorded {a.out / 'topology.txt'} (rc={rc}; record only)")


def check_ram(rep: Report, a) -> None:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.split()[0]) / 2**20  # GiB
    tot, av = info.get("MemTotal", 0), info.get("MemAvailable", 0)
    rep.facts["ram_gib"] = {"total": round(tot, 1), "available": round(av, 1)}
    if tot < 256 or av < 200:
        rep.hard_fail("P05", "host_ram",
                      f"MemTotal {tot:.0f} GiB (need >= 256), MemAvailable {av:.0f} GiB (need >= 200)")
    else:
        rep.add("P05", "host_ram", "WARN" if tot < 600 else "PASS",
                f"MemTotal {tot:.0f} GiB, MemAvailable {av:.0f} GiB" + (" (< 600 GiB of 8X_READINESS S0)" if tot < 600 else ""))


def check_disk(rep: Report, a) -> None:
    free = shutil.disk_usage(a.out).free / 1e9
    rep.facts["disk_free_gb"] = round(free, 1)
    if free < 50:
        rep.hard_fail("P06", "disk", f"{free:.0f} GB free under {a.out}, need >= 50")
    else:
        rep.add("P06", "disk", "WARN" if free < 150 else "PASS", f"{free:.0f} GB free under {a.out}")


def _version(a, dist: str) -> str:
    rc, out = sh([a.py, "-s", "-c", f"import importlib.metadata as m; print(m.version({dist!r}))"], timeout=60)
    return out.splitlines()[-1] if rc == 0 and out else f"<missing {dist}>"


def _origin(a, mod: str) -> Path | None:
    rc, out = sh([a.py, "-s", "-c", f"import importlib.util as u; s = u.find_spec({mod!r}); print(s.origin if s else '')"],
                 timeout=60)
    line = out.splitlines()[-1] if rc == 0 and out else ""
    return Path(line) if line else None


def check_env(rep: Report, a) -> None:
    sys.path.insert(0, str(REPO))
    from rl_engine.integrations.orchestrators.miles import pins

    hw = json.loads(a.box.manifest.read_text())["packages"]
    problems, facts = [], {}
    for dist in ("torch", "transformers", "triton", "ray"):
        got = _version(a, dist)
        facts[dist] = got
        if got != hw[dist]:
            problems.append(f"{dist} {got} != {hw[dist]}")
    if facts.get("torch") != pins.TORCH_VERSION:
        problems.append(f"torch {facts.get('torch')} != pins.TORCH_VERSION {pins.TORCH_VERSION}")
    for mod, want in (("sglang", pins.SGLANG_REVISION), ("torchtitan", pins.TORCHTITAN_REVISION)):
        origin = _origin(a, mod)
        if origin is None:
            problems.append(f"{mod} not importable")
            continue
        top = git(origin.parent, "rev-parse", "--show-toplevel")
        rev = git(origin.parent, "rev-parse", "HEAD")
        dirty = git(Path(top), "status", "--porcelain", "-uno") if top else "?"
        facts[mod] = {"rev": rev, "path": top}
        if rev != want:
            problems.append(f"{mod} at {rev or '<no git>'} != pin {want}")
        if dirty:
            problems.append(f"{mod} checkout has tracked modifications")
    miles_root = Path(os.environ.get("RLK_MILES_ROOT", str(R / "miles-v021")))
    rev = git(miles_root, "rev-parse", "HEAD")
    facts["miles"] = {"rev": rev, "path": str(miles_root)}
    if rev != pins.MILES_REVISION:
        problems.append(f"Miles {miles_root} at {rev or '<no git>'} != pin {pins.MILES_REVISION}")
    if git(miles_root, "status", "--porcelain", "-uno"):
        problems.append("Miles checkout has tracked modifications")
    origin = _origin(a, "miles")
    if origin is None or not str(origin).startswith(str(miles_root)):
        problems.append(f"the miles package resolves to {origin}, not {miles_root}")
    cuda_home = os.environ.get("CUDA_HOME", "")
    rc, nvcc = sh([os.path.join(cuda_home, "bin", "nvcc"), "--version"], timeout=60)
    facts["nvcc"] = nvcc.splitlines()[-1] if nvcc else ""
    if rc != 0 or "13.4" not in nvcc:
        problems.append(f"CUDA_HOME={cuda_home!r}: nvcc 13.4 shim required (never the system nvcc)")
    if os.environ.get("SGLANG_RUST_BUILD_MODE") != "never":
        problems.append("SGLANG_RUST_BUILD_MODE must be 'never' (source envs/miles-env/env.sh)")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        problems.append("HF_HUB_OFFLINE != 1 (silent Hub downloads)")
    if os.environ.get("RAY_ADDRESS"):
        problems.append("RAY_ADDRESS is set (the launcher starts its own private Ray head)")
    rep.facts["env"] = facts
    rep.add("P07", "env_pins", "FAIL" if problems else "PASS",
            "; ".join(problems) or (f"torch {facts['torch']}, sglang {facts['sglang']['rev'][:9]}, "
                                    f"torchtitan {facts['torchtitan']['rev'][:9]}, Miles {rev[:9]}, nvcc 13.4"))


def check_tree(rep: Report, a) -> str:
    head = git(REPO, "rev-parse", "HEAD")
    tree = git(REPO, "rev-parse", "HEAD^{tree}")
    dirty = git(REPO, "status", "--porcelain", "-uno")
    tag = git(REPO, "describe", "--tags", "--exact-match", "HEAD")
    rep.facts["tree"] = {"head": head, "tree": tree, "tag": tag or None, "dirty": bool(dirty)}
    if dirty:
        rep.hard_fail("P08", "tree",
                      f"{REPO} has tracked modifications (every strict marker would read +dirty and FAIL)")
    else:
        rep.add("P08", "tree", "PASS", f"HEAD {head[:12]} tree {tree[:12]} tag {tag or '-'}")
    return tree


def check_ext(rep: Report, a) -> None:
    so = sorted(glob.glob(str(REPO / "rl_engine" / "_C*.so")))
    if not so:
        rep.hard_fail(
            "P09",
            "ext",
            f"no rl_engine/_C*.so in {REPO}; build it: (cd {REPO} && CXX=$R/envs/miles-env/cxx20-wrap/g++ "
            f"{a.box.build} $PY setup.py build_ext --inplace)",
        )
        return
    code = r"""
import json, pathlib, re, sys
import torch
from rl_engine import _C
from rl_engine.backends.extension import sm100_build
from rl_engine.ops import muse_overlay
root = pathlib.Path(sys.argv[1]) / "rl_engine"
arch = "sm100" if sys.argv[2] == "10.0" else "sm90"
compiled = sm100_build() if arch == "sm100" else bool(_C.det_gemm_sm90_compiled())
refs = {e for op in muse_overlay.OPS.values() for e in op.entry_points} if arch == "sm100" else set()
for sub in ("models/muse_glimmer", "backends/cuda"):
    for p in (root / sub).rglob("*.py"):
        refs |= {r for r in re.findall(r"\b_C\.([A-Za-z0-9_]+)", p.read_text()) if arch in r}
print(json.dumps({"file": _C.__file__, "arch": arch, "strict_kernels_compiled": compiled,
                  "refs": len(refs), "missing": sorted(r for r in refs if not hasattr(_C, r))}))
"""
    env = py_env(PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="")
    rc, out = sh([a.py, "-s", "-c", code, str(REPO), a.box.cc], env=env, timeout=300, cwd="/tmp")
    try:
        info = json_tail(out)
    except ValueError:
        rep.add("P09", "ext", "FAIL", f"import of rl_engine._C failed rc={rc}: {out[-300:]}")
        return
    info["sha256"] = sha256(Path(so[0]))
    rep.facts["ext"] = info
    problems = []
    if not info["file"].startswith(str(REPO)):
        problems.append(f"_C resolves to {info['file']}, not this tree")
    if not info["strict_kernels_compiled"]:
        problems.append(f"no {info['arch']} strict kernels in _C (build it with {a.box.build})")
    if info["missing"] or not info["refs"]:
        problems.append(f"missing {info['arch']} entry points {info['missing']}")
    rep.add(
        "P09",
        "ext",
        "FAIL" if problems else "PASS",
        "; ".join(problems)
        or f"_C sha256 {info['sha256'][:12]}, {info['refs']} {info['arch']} entry points present",
    )


def _shard_key(model: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(model.glob("*")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}\n".encode())
    return h.hexdigest()[:16]


def check_models(rep: Report, a, variants: list[str]) -> None:
    for v in variants:
        model = Path(a.model) if a.model and len(variants) == 1 else MODELS[v]
        if not (model / "config.json").exists():
            rep.hard_fail("P10", f"model {v}", f"{model}: no checkpoint")
            continue
        hashed = a.hash_shards and not rep.dry_run
        stamp = a.stamp_dir / f"verify-{v}-{_shard_key(model)}-{'hashed' if hashed else 'sizes'}.ok"
        if stamp.exists():
            rep.add("P10", f"model {v}", "PASS", f"{model}: verified before ({stamp.name})")
            continue
        cmd = [a.py, "-s", str(REPO / "tools/validation/models/museglimmer_reference.py"), "--checkpoint", str(model),
               "--variant", "auto", "--check-prompt-identity"] + (["--verify-shard-sha256"] if hashed else [])
        t0 = time.time()
        rc, out = sh(cmd, env=py_env(PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES=""), timeout=1800, cwd="/tmp")
        ok_line = next((ln for ln in out.splitlines() if ln.startswith("checkpoint: OK")), "")
        mid = next((ln for ln in out.splitlines() if ln.startswith("model_id:")), "")
        want = "Muse-Glimmer-1.5" if v == "1.5" else "Muse-Glimmer-30B"
        if rc != 0 or not ok_line or want not in mid or "prompt_identity: OK" not in out:
            rep.add("P10", f"model {v}", "FAIL", f"{model}: verify_checkpoint rc={rc} {mid!r} {out[-300:]!r}")
            continue
        stamp.write_text(out + "\n")
        rep.add("P10", f"model {v}", "PASS" if hashed else "WARN",
                f"{ok_line[len('checkpoint: '):]} prompt identity OK, {mid} ({time.time() - t0:.0f} s)"
                + ("" if hashed else "; shard sha256 NOT hashed (--no-hash-shards or dry-run)"))


def launch_args(a, variant: str) -> list[str]:
    return ["--config", str(CONFIG_8X), "--model", str(Path(a.model) if a.model else MODELS[variant]),
            "--data", str(R / f"data/m2-mix/selected-full/{a.data_set or VTAG[variant]}"),
            "--reward-fn", str(R / "probes/m2/m2_rewards.py") + ":miles_reward",
            "--steps", str(a.steps or 21), "--out", str(a.out / "plan")] + (
        ["--override", json.dumps(REHEARSAL_2X)] if a.layout == "2x" else [])


def check_launch(rep: Report, a, variant: str) -> None:
    env = py_env(PYTHONPATH=str(REPO))
    rc, out = sh([a.py, "-s", "-m", "rl_engine.integrations.orchestrators.miles.muse_glimmer.launch", "plan",
                  *launch_args(a, variant)], env=env, timeout=300, cwd="/tmp")
    try:
        p = json_tail(out)
    except ValueError:
        rep.add("P11", "launch", "FAIL", f"launch plan rc={rc}: {out[-400:]}")
        return
    (a.out / f"plan-{variant}.json").write_text(json.dumps(p, indent=2) + "\n")
    e, argv = p["env"], p["argv"]

    def val(flag: str) -> str | None:
        return argv[argv.index(flag) + 1] if flag in argv else None

    want_env = {"RL_KERNEL_MUSE_STRICT": "1", "RL_KERNEL_MUSE_SGLANG_MODE": "strict", "RL_KERNEL_MUSE_OVERLAY": "1",
                "RL_KERNEL_MUSE_GEN2": "1", "CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8"}
    problems = [f"{k}={e.get(k)!r} (want {v!r})" for k, v in want_env.items() if e.get(k) != v]
    problems += [f"{k} set (op subsets are refused, item 28)" for k in ("RL_KERNEL_MUSE_GEN2_OPS", "RL_KERNEL_MUSE_OVERLAY_OPS")
                 if e.get(k)]
    n = "1" if a.layout == "2x" else "4"
    want_argv = {"--actor-num-gpus-per-node": n, "--rollout-num-gpus": n, "--rollout-num-gpus-per-engine": "1",
                 "--tensor-model-parallel-size": "1", "--seq-length": "16384", "--sglang-context-length": "16384",
                 "--rollout-batch-size": "8", "--n-samples-per-prompt": "8", "--global-batch-size": "64",
                 "--num-steps-per-rollout": "1", "--update-weights-interval": "1", "--lora-rank": "32",
                 "--lora-alpha": "64", "--target-modules": LORA_TARGETS, "--custom-tis-function-path": GATE_PATH,
                 "--update-weight-transfer-mode": "broadcast", "--titan-model-name": "rlk_muse_glimmer"}
    problems += [f"{k} {val(k)!r} (want {v!r})" for k, v in want_argv.items() if val(k) != v]
    if "--colocate" in argv:
        problems.append("--colocate in argv")
    if p.get("gpus") != a.gpus:
        problems.append(f"plan wants {p.get('gpus')} GPUs, not {a.gpus}")
    # plan item 25 (graph track): the strict decode graphs need the server flag gone AND the strict package's switch
    # RL_KERNEL_MUSE_SGLANG_GRAPHS=decode in the gated env (CONTRACTS "Release 8x layout")
    flag_off = "--sglang-disable-decode-cuda-graph" in argv
    switch = e.get("RL_KERNEL_MUSE_SGLANG_GRAPHS")
    graphs = "ON" if (not flag_off and switch == "decode") else (
        f"OFF (--sglang-disable-decode-cuda-graph {'present' if flag_off else 'absent'}, "
        f"RL_KERNEL_MUSE_SGLANG_GRAPHS={switch!r}: plan item 25 not active in this tree)")
    rep.facts.setdefault("decode_cuda_graph", {})[variant] = graphs
    rc2, out2 = sh([a.py, "-s", "-m", "rl_engine.integrations.orchestrators.miles.muse_glimmer.launch", "preflight",
                    *launch_args(a, variant)], env=py_env(PYTHONPATH=str(REPO), **{
                        k: v for k, v in os.environ.items() if k.startswith("RL_KERNEL_MUSE_")}),
                   timeout=300, cwd="/tmp")
    if rc2 != 0:
        problems.append(f"launch preflight rc={rc2}: {out2.splitlines()[-1] if out2 else ''}")
    status = "FAIL" if problems else ("WARN" if graphs != "ON" else "PASS")
    rep.add("P11", f"launch {variant}", status,
            "; ".join(problems) or f"gen 2 both sides, CUBLAS env, {n} x TP1 engines + DP{n}, seq 16384, 1 update/step, "
                                   f"LoRA r32/a64 x7, exact gate; decode CUDA graph {graphs}")


def check_cuts(rep: Report, a) -> None:
    missing_req, missing_opt, ok = [], [], []
    for tag in ("m10", "m15"):
        for n in (1, 4, 16):
            d = R / f"probes/phaseB/bcuts/{tag}-L{n}"
            try:
                prov = json.loads((d / "muse_glimmer_provenance.json").read_text())
                good = prov.get("kind") == "layer_cut" and prov.get("layers") == n and \
                    prov.get("variant") == ("1.0" if tag == "m10" else "1.5")
            except (OSError, ValueError):
                good = False
            (ok if good else (missing_req if n == 4 else missing_opt)).append(f"{tag}-L{n}")
    if missing_req:
        rep.add("P12", "cuts", "FAIL", f"missing/invalid required L4 cuts {missing_req} (make them with "
                "tools/weights/muse_glimmer_layer_cut.py --layers 4 --variant <v>, CPU)")
    else:
        rep.add("P12", "cuts", "WARN" if missing_opt else "PASS",
                f"present {ok}" + (f"; missing (not needed by run_8x.sh) {missing_opt}" if missing_opt else ""))


def check_gate7(rep: Report, a, tree: str) -> None:
    tool = R / "probes/tpgate/gate7_status.py"
    # the release regression records gate 7 at the release tree under out-release/gate7/state (gate7.sh --pre-w10);
    # M1's record (tree c3efb4b4acdb) and the bundle ledger are the fallbacks; a part with no result AT THIS TREE
    # reads pending (record only)
    cands = [os.environ.get("GATE7_STATE_DIR")] + [str(R / d) for d in ("out-release/gate7/state", "out-miles-m1/g7/state", "out-gate7")]
    state = Path(next((c for c in cands if c and Path(c, "gate7_results.jsonl").exists()), cands[-1]))
    if not tool.exists() or not state.is_dir():
        rep.add("P13", "gate7", "FAIL", f"cannot record gate 7: {tool} or {state} missing (copy probes/tpgate + out-gate7)")
        return
    rc, out = sh([sys.executable, "-I", str(tool), "--state-dir", str(state), "record-8x", "--tree", tree,
                  "--out", str(a.out / "gate7_8x.json")], timeout=120)
    try:
        rec = json.loads((a.out / "gate7_8x.json").read_text())
    except (OSError, ValueError):
        rec = {}
    rep.facts["gate7"] = rec
    if rc != 0 or not rec:
        rep.add("P13", "gate7", "FAIL", f"gate7_status.py record-8x rc={rc}: {out[-300:]}")
        return
    rep.add("P13", "gate7", "PASS", f"recorded {a.out / 'gate7_8x.json'} from {state}: {rec.get('heartbeat', '?')} "
            "(record only; gate 7 never blocks the TP1 run)")


def check_bitcheck(rep: Report, a, new_sku: bool) -> None:
    if rep.dry_run:
        rep.add("P14", "bitcheck", "SKIP", "dry-run (GPU job: g2_gate.py E,B,C on m10-L4 + m15-L4, ~45 s)")
        return
    if a.bitcheck == "never" or (a.bitcheck == "sku" and not new_sku):
        rep.add("P14", "bitcheck", "FAIL" if new_sku else "WARN",
                "skipped by --bitcheck " + a.bitcheck + (" on a NEW SKU: refused" if new_sku else ""))
        return
    tool = R / "probes/gen2all/g2_gate.py"
    ref_dir = Path(os.environ.get("RLK_BITCHECK_REF_DIR", str(a.box.refs)))
    env = py_env(
        PYTHONPATH=str(REPO),
        PYTHONDONTWRITEBYTECODE="1",
        RL_KERNEL_REQUIRE_EXT="1",
        RL_KERNEL_MUSE_OVERLAY="1",
        RL_KERNEL_MUSE_GEN2="1",
        CUBLASLT_WORKSPACE_SIZE="1",
        CUBLAS_WORKSPACE_CONFIG=":16:8",
        CUDA_VISIBLE_DEVICES=os.environ.get("RLK_BITCHECK_GPU", "0"),
    )
    results = []
    for tag, var in (("m10", "1.0"), ("m15", "1.5")):
        out_json = a.out / f"bitcheck-{tag}-L4.json"
        cmd = [a.py, str(tool), "--cut", str(R / f"probes/phaseB/bcuts/{tag}-L4"), "--variant", var, "--layers", "4",
               "--out", str(out_json), "--fp64", "0", "--sections", "E,B,C"]
        if a.gpu_run:
            cmd = [a.gpu_run, "--priority", "any1", "300", "env", *[f"{k}={env[k]}" for k in (
                "PYTHONPATH", "RL_KERNEL_REQUIRE_EXT", "RL_KERNEL_MUSE_OVERLAY", "RL_KERNEL_MUSE_GEN2",
                "CUBLASLT_WORKSPACE_SIZE", "CUBLAS_WORKSPACE_CONFIG")], *cmd]
            env.pop("CUDA_VISIBLE_DEVICES", None)  # gpu_run.sh picks the GPU (2nd variant: already popped)
        rc, log = sh(cmd, env=env, timeout=600, cwd="/tmp")
        (a.out / f"bitcheck-{tag}-L4.log").write_text(log + "\n")
        try:
            got = json.loads(out_json.read_text())
        except (OSError, ValueError):
            results.append(f"{tag}: no result JSON (rc={rc})")
            continue
        if rc != 0 or got.get("status") != "PASS" or got.get("fails"):
            results.append(f"{tag}: self-consistency {got.get('status')} fails={(got.get('fails') or [])[:3]}")
            continue
        ref_path = ref_dir / f"{tag}-L4.json"
        if not ref_path.exists():
            results.append(f"{tag}: reference {ref_path} missing")
            continue
        ref = json.loads(ref_path.read_text())["digests"]
        diff = sorted(k for k in set(ref) | set(got["digests"]) if ref.get(k) != got["digests"].get(k))
        if diff:
            results.append(f"{tag}: {len(diff)}/{len(ref)} digests differ from the evidence box (first {diff[:3]})")
        else:
            rep.facts.setdefault("bitcheck", {})[tag] = f"{len(ref)}/{len(ref)} digests equal"
    rep.add("P14", "bitcheck", "FAIL" if results else "PASS",
            "; ".join(results) or f"gen-2 self-consistency PASS and digests == evidence box ({rep.facts['bitcheck']})")


def check_data_reward(rep: Report, a, variants: list[str]) -> None:
    problems, seen = [], []
    for rel, want in DATA_PINS.items():
        p = R / rel
        if not p.exists():
            problems.append(f"{rel} missing")
        elif sha256(p) != want:
            problems.append(f"{rel} sha256 != pinned {want[:12]}")
        else:
            seen.append(rel.split("/")[-2] if rel.endswith("train.jsonl") else "selection")
    code = r"""
import asyncio, json, os, sys, types
sys.path.insert(0, sys.argv[1])
os.environ["M2_REWARD"] = "correct"
os.environ["M2_REWARD_TOKENIZER"] = sys.argv[2]
import m2_rewards
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[2], local_files_only=True)
rows = [json.loads(l) for l in open(sys.argv[3])]
out = {}
for src, fmt in (("gsm8k", "Step by step.\n#### {}"), ("math", "So the answer is $\\boxed{{{}}}$.")):
    row = next(r for r in rows if r["metadata"]["m2_source"] == src)
    for kind, ans in (("right", row["label"]), ("wrong", row["label"] + "9")):
        resp = tok.encode(fmt.format(ans), add_special_tokens=False)
        s = types.SimpleNamespace(metadata=row["metadata"], label=row["label"], tokens=[1, 2, 3] + resp,
                                  response_length=len(resp), status="COMPLETED", response="")
        out[f"{src}.{kind}"] = asyncio.run(m2_rewards.miles_reward(types.SimpleNamespace(hf_checkpoint=None), s))
print(json.dumps(out))
"""
    for v in variants:
        model = Path(a.model) if a.model and len(variants) == 1 else MODELS[v]
        data = R / f"data/m2-mix/selected-full/{a.data_set or VTAG[v]}/train.jsonl"
        if not (model / "tokenizer.json").exists() or not data.exists():
            problems.append(f"reward smoke {v}: tokenizer or {data} missing")
            continue
        rc, out = sh([a.py, "-s", "-c", code, str(R / "probes/m2"), str(model), str(data)],
                     env=py_env(CUDA_VISIBLE_DEVICES=""), timeout=300, cwd="/tmp")
        try:
            got = json_tail(out)
        except ValueError:
            problems.append(f"reward smoke {v} rc={rc}: {out[-300:]}")
            continue
        want = {"gsm8k.right": 1.0, "gsm8k.wrong": 0.0, "math.right": 1.0, "math.wrong": 0.0}
        if got != want:
            problems.append(f"reward smoke {v}: {got} != {want}")
        rep.facts.setdefault("reward_smoke", {})[v] = got
    rep.add("P15", "data_reward", "FAIL" if problems else "PASS",
            "; ".join(problems) or f"pinned sha256 OK {seen}; correctness reward right/wrong = 1/0 (GSM8K, MATH) "
                                   f"for {variants}")


def check_limits(rep: Report, a) -> None:
    """P17: limits that the 2x box never hit but 8 GPU processes (4 engines + 4 trainer ranks + Ray) can: a small
    /dev/shm (container default 64 MiB) breaks NCCL's SHM transport and shrinks the Ray object store; a low
    open-file soft limit (often 1024 on a fresh box) can fail Ray or SGLang mid-run. run_8x.sh raises the soft
    limit to the hard one before preflight, so a FAIL here means the hard limit itself is too low."""
    import resource
    try:
        shm_free = shutil.disk_usage("/dev/shm").free / 2**30
    except OSError:
        shm_free = 0.0
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    big = 1 << 40
    nofile = big if soft == resource.RLIM_INFINITY else soft
    rep.facts["limits"] = {"dev_shm_free_gib": round(shm_free, 1), "nofile_soft": soft, "nofile_hard": hard}
    fail, warn = [], []
    if shm_free < 2:
        fail.append(f"/dev/shm {shm_free:.2f} GiB free (need >= 2 GiB: NCCL SHM transport, Ray object store)")
    elif shm_free < 32:
        warn.append(f"/dev/shm {shm_free:.1f} GiB free (< 32 GiB: Ray spills its object store to /tmp)")
    if nofile < 8192:
        fail.append(f"open-file soft limit {soft} < 8192 (hard {hard}): raise the hard limit (limits.conf) and rerun")
    elif nofile < 65536:
        warn.append(f"open-file soft limit {soft} < 65536 (hard {hard}; Ray recommends >= 65536)")
    if fail:
        rep.hard_fail("P17", "limits", "; ".join(fail + warn))
    else:
        rep.add("P17", "limits", "WARN" if warn else "PASS",
                "; ".join(warn) if warn else f"/dev/shm {shm_free:.0f} GiB free, open files {soft}")


def check_tools(rep: Report, a) -> None:
    need = [R / "probes/m2" / f for f in ("m2_step_report.py", "nc_gate.py", "m2_rewards.py", "reward_fn.py")]
    need += [R / "probes/gen2all/g2_gate.py", R / "probes/tpgate/gate7_status.py"]
    verl_rs = Path(os.path.expanduser(os.environ.get("M2_VERL_REWARD_DIR", str(R / "verl/verl/utils/reward_score"))))
    need += [verl_rs / "gsm8k.py", verl_rs / "math_reward.py"]
    if a.gpu_run:
        need.append(Path(a.gpu_run))
    missing = [str(p) for p in need if not p.exists()]
    rep.add("P16", "tools", "FAIL" if missing else "PASS", f"missing {missing}" if missing else f"{len(need)} files present")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", choices=("1.0", "1.5", "both"), default="both")
    ap.add_argument("--model", default=None, help="checkpoint dir (one variant only; default ~/models/Muse-Glimmer*-30B)")
    ap.add_argument("--data-set", default=None, help="data/m2-mix/selected-full/<set> (default m10 / m15 per variant)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", choices=("8x", "2x"), default="8x",
                    help="2x = runbook rehearsal on the 2x box (1 trainer + 1 engine GPU); never the release run")
    ap.add_argument("--py", default=os.environ.get("PY", sys.executable))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-hash-shards", dest="hash_shards", action="store_false")
    ap.add_argument("--bitcheck", choices=("always", "sku", "never"), default="always")
    ap.add_argument("--gpu-run", default=None, help="path of gpu_run.sh: wrap the P14 GPU job with it")
    a = ap.parse_args()
    a.gpus = 2 if a.layout == "2x" else 8
    a.box = BOXES["9.0"]  # P01 replaces it with the box of the visible GPUs
    a.out = Path(a.out).resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    a.stamp_dir = Path(os.environ.get("RLK_PREFLIGHT_STAMPS", str(R / "out-release/preflight-stamps")))
    a.stamp_dir.mkdir(parents=True, exist_ok=True)
    variants = ["1.0", "1.5"] if a.variant == "both" else [a.variant]
    if a.model and len(variants) != 1:
        ap.error("--model needs one --variant")
    rep = Report(a.dry_run)
    print(f"[preflight] {time.strftime('%FT%TZ', time.gmtime())} tree={REPO} variants={variants} dry_run={a.dry_run}")
    gpus = check_gpus(rep, a)
    check_idle(rep, a)
    new_sku = check_sku(rep, a, gpus)
    check_topology(rep, a)
    check_ram(rep, a)
    check_disk(rep, a)
    check_limits(rep, a)
    check_env(rep, a)
    tree = check_tree(rep, a)
    check_ext(rep, a)
    check_models(rep, a, variants)
    for v in variants:
        check_launch(rep, a, v)
    check_cuts(rep, a)
    check_gate7(rep, a, tree)
    check_tools(rep, a)
    check_data_reward(rep, a, variants)
    if not rep.failed():
        check_bitcheck(rep, a, new_sku)
    else:
        rep.add("P14", "bitcheck", "SKIP", "not run: an earlier check failed")
    failed = rep.failed() + rep.would_fail()
    verdict = ("PASS" if not failed else ("WOULD REFUSE" if a.dry_run else "REFUSE"))
    (a.out / "preflight.json").write_text(json.dumps(
        {"verdict": verdict, "failed": failed, "dry_run": a.dry_run, "variants": variants, "checks": rep.rows,
         "facts": rep.facts, "utc": time.strftime("%FT%TZ", time.gmtime())}, indent=2, default=str) + "\n")
    print(f"[preflight] PREFLIGHT {verdict}" + (f" (failed: {' '.join(failed)})" if failed else "")
          + f" -> {a.out / 'preflight.json'}")
    return 0 if (not failed or a.dry_run) else 1


if __name__ == "__main__":
    sys.exit(main())
