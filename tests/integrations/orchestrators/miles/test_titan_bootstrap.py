# SPDX-License-Identifier: Apache-2.0
"""INK-56: the sitecustomize seam adds a model root only when asked, in a fresh interpreter."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import rl_engine

BOOTSTRAP = Path(rl_engine.__file__).parent / "integrations/orchestrators/miles/titan_bootstrap"
ROOT = "rl_engine.integrations.orchestrators.miles.titan_models"


def _fake_miles(tmp_path: Path) -> Path:
    pkg = tmp_path / "fake" / "miles" / "backends" / "torchtitan_utils"
    pkg.mkdir(parents=True)
    for d in (pkg.parent.parent, pkg.parent, pkg):
        (d / "__init__.py").write_text("")
    (pkg / "config.py").write_text(
        '_MODEL_PACKAGE_ROOTS = ("miles.backends.torchtitan_utils.models", "torchtitan.models")\n'
    )
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "sitecustomize.py").write_text("import builtins\nbuiltins._RLK_SHADOW_RAN = True\n")
    return tmp_path


def _run(tmp_path: Path, env_root: str | None) -> list[str]:
    base = _fake_miles(tmp_path)
    repo = Path(rl_engine.__file__).parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(BOOTSTRAP), str(repo), str(base / "fake"), str(base / "shadow")]
    )
    env.pop("RLK_MILES_TITAN_MODEL_ROOT", None)
    if env_root is not None:
        env["RLK_MILES_TITAN_MODEL_ROOT"] = env_root
    code = textwrap.dedent(
        """
        import builtins
        import miles.backends.torchtitan_utils.config as c
        print(getattr(builtins, "_RLK_SHADOW_RAN", False))
        print(",".join(c._MODEL_PACKAGE_ROOTS))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    )
    return out.stdout.split()


def test_root_prepended_only_with_env(tmp_path):
    shadow_ran, roots = _run(tmp_path / "on", ROOT)
    assert shadow_ran == "True"
    assert roots.split(",")[0] == ROOT
    assert roots.split(",")[1:] == ["miles.backends.torchtitan_utils.models", "torchtitan.models"]

    shadow_ran, roots = _run(tmp_path / "off", None)
    assert shadow_ran == "True"
    assert roots.split(",") == ["miles.backends.torchtitan_utils.models", "torchtitan.models"]
