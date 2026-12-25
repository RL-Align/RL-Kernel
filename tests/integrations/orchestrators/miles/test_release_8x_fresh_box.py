# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the 8x fresh-box guards (rel/8x-fixes): failures that only show up on a new 8x box and that the
2x rehearsal could not hit. P17 (/dev/shm, open files), the stale gpu_run.sh DEADLINE refusal in run_8x.sh, and
the Miles checkout the launcher uses following RLK_ROOT like preflight P07 does."""

import importlib.util
import os
import subprocess
import sys
import time
from collections import namedtuple
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
PREFLIGHT = REPO / "scripts/miles_e2e_lora/preflight.py"
RUN_8X = REPO / "scripts/miles_e2e_lora/run_8x.sh"
R = Path(os.environ.get("RLK_ROOT", str(Path.home() / "rlk-muse")))


def _preflight():
    spec = importlib.util.spec_from_file_location("rlk_preflight_8x", PREFLIGHT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Usage = namedtuple("Usage", "total used free")


@pytest.mark.parametrize("shm_gib,nofile,status", [
    (200, 1 << 20, "PASS"),
    (200, 1024, "FAIL"),          # fresh-box default soft limit
    (200, 16384, "WARN"),
    (0.0625, 1 << 20, "FAIL"),    # container default /dev/shm 64 MiB
    (16, 1 << 20, "WARN"),
])
def test_p17_limits(monkeypatch, shm_gib, nofile, status):
    pf = _preflight()
    import resource
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda p: Usage(int(shm_gib * 2**30), 0, int(shm_gib * 2**30)))
    monkeypatch.setattr(resource, "getrlimit", lambda what: (nofile, nofile))
    rep = pf.Report(dry_run=False)
    pf.check_limits(rep, None)
    (row,) = [r for r in rep.rows if r["id"] == "P17"]
    assert row["status"] == status, row
    dry = pf.Report(dry_run=True)
    pf.check_limits(dry, None)
    assert (dry.would_fail() == ["P17"]) == (status == "FAIL")


def test_preflight_main_runs_p17():
    src = PREFLIGHT.read_text()
    assert "    check_disk(rep, a)\n    check_limits(rep, a)\n" in src


def test_launch_miles_root_follows_rlk_root(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "RLK_MILES_ROOT"}
    env.update(RLK_ROOT=str(tmp_path), PYTHONPATH=str(REPO))
    code = "from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch; print(launch.MILES_ROOT)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == str(tmp_path / "miles-v021")
    env["RLK_MILES_ROOT"] = "/pinned/miles"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "/pinned/miles"


needs_box = pytest.mark.skipif(
    not (R / "envs/miles-env/env.sh").exists() or not os.access(R / "kernels/gpu_run.sh", os.X_OK),
    reason="needs the restored miles-env env.sh and kernels/gpu_run.sh")


def _run_8x(tmp_path, deadline, *extra):
    locks = tmp_path / "locks"
    (locks / "PRIORITY.d").mkdir(parents=True, exist_ok=True)
    (locks / "DEADLINE").write_text(f"{deadline}\n")
    env = {k: v for k, v in os.environ.items() if k != "GPU_RUN_IGNORE_DEADLINE"}
    env["GPU_RUN_LOCKDIR"] = str(locks)
    return subprocess.run(["bash", str(RUN_8X), "--variant", "1.0", "--queue", "gpu_run", "--out", str(tmp_path / "o"),
                           *extra], env=env, capture_output=True, text=True, timeout=120)


@needs_box
def test_run_8x_refuses_a_stale_deadline_before_anything_starts(tmp_path):
    p = _run_8x(tmp_path, int(time.time()) - 3600)   # the old box's DEADLINE carried over by the export
    assert p.returncode == 2, p.stdout + p.stderr
    assert "REFUSED: GPU deadline" in p.stdout
    assert "[preflight]" not in p.stdout              # refused before preflight (no GPU job queued)


@needs_box
def test_run_8x_refuses_a_deadline_shorter_than_the_caps(tmp_path):
    # 21 steps: smoke 900 s + main 900 + 180 x 21 s + 900 s margin = 6480 s; one hour is not enough
    p = _run_8x(tmp_path, int(time.time()) + 3600)
    assert p.returncode == 2 and "need 6480s" in p.stdout, p.stdout + p.stderr


def test_run_disables_ray_log_dedup():
    # 4 engines print the same-pattern views-vs-checkpoint line; Ray's dedup would drop / suffix them
    from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch
    import inspect
    assert 'env["RAY_DEDUP_LOGS"] = "0"' in inspect.getsource(launch.run)


def test_views_report_parses_a_ray_dedup_line(tmp_path):
    import json as _json
    from rl_engine.integrations.orchestrators.miles import env as menv
    from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch
    (tmp_path / "run.json").write_text(_json.dumps({"environment": {menv.SGLANG_VERIFY_WEIGHTS: "/m"}}))
    rep = '{"checked": 51, "mismatched": [], "padding": {"rows": 704, "nonzero": 0}}'
    lines = [f"\x1b[36m(CommandActor pid=1)\x1b[0m [t PID2] {launch._VIEWS_LINE}{rep}",
             f"\x1b[36m(CommandActor pid=3)\x1b[0m [t PID4] {launch._VIEWS_LINE}{rep}\x1b[2m [repeated 3x across cluster]"
             " (Ray deduplicates logs by default.)\x1b[0m"]
    (tmp_path / "train.log").write_text("\n".join(lines) + "\n")
    v = launch._weight_views_verified(tmp_path)
    assert v["problems"] == [] and len(v["reports"]) == 2
