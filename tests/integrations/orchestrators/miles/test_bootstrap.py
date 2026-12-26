# SPDX-License-Identifier: Apache-2.0
"""CPU tests of ``bootstrap/sitecustomize.py`` (fresh interpreters with stub Miles modules)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
BOOT = ROOT / "rl_engine/integrations/orchestrators/miles/bootstrap"
HAS_SGLANG_PKG = (ROOT / "rl_engine/integrations/engines/rollout/sglang/models/__init__.py").exists()


def _stub_miles(tmp: Path) -> Path:
    """A stub ``miles.backends.torchtitan_utils.config`` (with _MODEL_PACKAGE_ROOTS) on its own path."""
    d = tmp / "stubs"
    pkg = d / "miles/backends/torchtitan_utils"
    pkg.mkdir(parents=True)
    for p in (d / "miles", d / "miles/backends", pkg):
        (p / "__init__.py").write_text("")
    (pkg / "config.py").write_text(
        textwrap.dedent(
            """
            _MODEL_PACKAGE_ROOTS = ("miles.backends.torchtitan_utils.models", "torchtitan.models")
            def load_hf_config(path):
                return path
            """
        )
    )
    return d


def _run(code: str, env_extra: dict, tmp: Path, *, pin_stub: bool = True) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_KERNEL_MUSE_")}
    env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
    stubs = _stub_miles(tmp)
    env["PYTHONPATH"] = os.pathsep.join([str(BOOT), str(stubs), str(ROOT)])
    env.update(env_extra)
    if pin_stub:
        # point the pin table at the stub file so the hook's sha256 check passes
        code = (
            "import hashlib, rl_engine.integrations.orchestrators.miles.pins as P;"
            f"P.FILES['miles.backends.torchtitan_utils.config'] = hashlib.sha256(open('{stubs}/miles/backends/torchtitan_utils/config.py','rb').read()).hexdigest();"
            + code
        )
    return subprocess.run([sys.executable, "-s", "-c", code], env=env, capture_output=True, text=True, timeout=120)


def _out(proc):
    return next(line.split()[1:] for line in proc.stdout.splitlines() if line.startswith("OUT "))


def test_without_the_switch_nothing_is_patched(tmp_path):
    proc = _run(
        "import miles.backends.torchtitan_utils.config as c, sitecustomize as s, sys;"
        "print('OUT', c._MODEL_PACKAGE_ROOTS[0], len(s.APPLIED), any(type(f).__name__=='MuseHookFinder' for f in sys.meta_path))",
        {},
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert _out(proc) == ["miles.backends.torchtitan_utils.models", "0", "False"]


def test_switch_prepends_the_titan_root(tmp_path):
    mode = "strict" if HAS_SGLANG_PKG else "passthrough"
    proc = _run(
        "import miles.backends.torchtitan_utils.config as c, sitecustomize as s; print('OUT', c._MODEL_PACKAGE_ROOTS[0], len(s.APPLIED))",
        {"RL_KERNEL_MUSE_STRICT": "1", "RL_KERNEL_MUSE_SGLANG_MODE": mode},
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert _out(proc) == ["rl_engine.integrations.engines.train.torchtitan.models", "1"]


def test_pin_mismatch_refuses_to_patch(tmp_path):
    proc = _run(
        "import miles.backends.torchtitan_utils.config as c",
        {"RL_KERNEL_MUSE_STRICT": "1", "RL_KERNEL_MUSE_SGLANG_MODE": "passthrough"},
        tmp_path,
        pin_stub=False,
    )
    assert proc.returncode != 0 and "PinError" in proc.stderr and "sha256" in proc.stderr


@pytest.mark.parametrize("env,match", [
    ({"RL_KERNEL_MUSE_STRICT": "2"}, "expected 0 or 1"),
    ({"RL_KERNEL_MUSE_STRICT": "1", "RL_KERNEL_MUSE_SGLANG_MODE": "native"}, "strict or passthrough"),
    ({"RL_KERNEL_MUSE_STRICT": "1", "RL_KERNEL_MUSE_SGLANG_MODE": "passthrough",
      "SGLANG_EXTERNAL_MODEL_PACKAGE": "some.other.pkg"}, "the strict run needs"),
])
def test_bad_switch_values_end_the_interpreter(tmp_path, env, match):
    proc = _run("print('ran')", env, tmp_path)
    assert proc.returncode == 78 and match in proc.stderr and "ran" not in proc.stdout


@pytest.mark.skipif(HAS_SGLANG_PKG, reason="the strict SGLang package is present in this checkout")
def test_strict_without_the_sglang_package_ends_the_interpreter(tmp_path):
    proc = _run("print('ran')", {"RL_KERNEL_MUSE_STRICT": "1"}, tmp_path)
    assert proc.returncode == 78 and "refusing to serve native SGLang" in proc.stderr


@pytest.mark.skipif(not HAS_SGLANG_PKG, reason="needs the strict SGLang package (merged tree)")
def test_strict_selects_the_sglang_package(tmp_path):
    proc = _run("import os; print(os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'])", {"RL_KERNEL_MUSE_STRICT": "1",
                "RL_KERNEL_MUSE_SGLANG_MODE": "strict"}, tmp_path)
    # rl_engine's logger writes its init lines to stdout in the merged tree: the print is the last line
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1] == "rl_engine.integrations.engines.rollout.sglang.models"
