# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The L1 model is engine neutral: nothing under rl_engine/models/muse_glimmer imports an
engine or orchestrator, statically or when the model modules are imported."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import rl_engine.models.muse_glimmer as package

ENGINES = ("vllm", "sglang", "torchtitan", "miles", "verl")
ROOT = Path(package.__file__).parent


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            in ("import_module", "__import__")
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            yield str(node.args[0].value)


def test_no_engine_imports_in_source():
    files = sorted(ROOT.rglob("*.py"))
    names = {f.name for f in files}
    assert {"model.py", "paged.py", "head.py", "serving.py", "lora.py"} <= names
    bad = [
        f"{path.relative_to(ROOT)}: {name}"
        for path in files
        for name in _imports(path)
        if name.split(".")[0] in ENGINES
    ]
    assert not bad, bad


def test_importing_the_model_loads_no_engine():
    code = (
        "import sys\n"
        "import rl_engine.models.muse_glimmer.model, rl_engine.models.muse_glimmer.paged\n"
        "import rl_engine.models.muse_glimmer.head, rl_engine.models.muse_glimmer.serving\n"
        "import rl_engine.models.muse_glimmer.lora\n"
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {ENGINES!r}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=300
    )
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout
