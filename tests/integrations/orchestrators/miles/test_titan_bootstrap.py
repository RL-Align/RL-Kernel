# SPDX-License-Identifier: Apache-2.0
"""INK-56: the sitecustomize seam adds a model root only when asked, in a fresh interpreter."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import rl_engine
from rl_engine.integrations.common import inkling2_strict_env as strict_env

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
    cu = tmp_path / "fake" / "miles" / "utils" / "external_utils" / "command_utils"
    cu.mkdir(parents=True)
    for d in (cu.parent.parent, cu.parent, cu):
        (d / "__init__.py").write_text("")
    (cu / "common.py").write_text(
        "def train_env_vars(request, env, *, config=None):\n    return dict(env)\n"
    )
    (cu / "backend.py").write_text("from .common import train_env_vars\n")
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "sitecustomize.py").write_text("import builtins\nbuiltins._RLK_SHADOW_RAN = True\n")
    return tmp_path


def _run(tmp_path: Path, extra_env: dict) -> list[str]:
    base = _fake_miles(tmp_path)
    repo = Path(rl_engine.__file__).parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(BOOTSTRAP), str(repo), str(base / "fake"), str(base / "shadow")]
    )
    for key in list(env):
        if key.startswith(strict_env.PREFIX):
            del env[key]
    env.update(extra_env)
    code = textwrap.dedent(
        """
        import builtins
        import miles.backends.torchtitan_utils.config as c
        from miles.utils.external_utils.command_utils.backend import train_env_vars
        print(getattr(builtins, "_RLK_SHADOW_RAN", False))
        print(",".join(c._MODEL_PACKAGE_ROOTS))
        env = train_env_vars(None, {"A": "1"})
        print(",".join(sorted(env)))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    )
    return out.stdout.split()


NATIVE_ROOTS = ["miles.backends.torchtitan_utils.models", "torchtitan.models"]


@pytest.mark.parametrize(
    "extra_env,patched",
    [
        ({strict_env.STRICT: "1"}, True),
        ({strict_env.TRAIN_MODE: "passthrough"}, True),
        ({"RL_KERNEL_INKLING2_IMAGES": "1"}, True),
        ({}, False),
        ({strict_env.STRICT: "0"}, False),
    ],
)
def test_root_prepended_only_when_requested(tmp_path, extra_env, patched):
    shadow_ran, roots, forwarded = _run(tmp_path, extra_env)
    assert shadow_ran == "True"
    assert roots.split(",") == ([ROOT] if patched else []) + NATIVE_ROOTS
    # the launcher's runtime_env carries the strict variables to Ray workers on every node
    assert forwarded.split(",") == sorted(["A", *(extra_env if patched else ())])


def test_bootstrap_uses_the_shared_contract():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rlk_site", BOOTSTRAP / "sitecustomize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.STRICT_ENV == strict_env.STRICT
    assert module.TRAIN_MODE_ENV == strict_env.TRAIN_MODE
    assert module.MODEL_ROOT == ROOT
    assert strict_env.BOOTSTRAP_DIR == BOOTSTRAP.resolve()


def test_train_mode_resolution():
    assert strict_env.train_mode({}) == "passthrough"
    assert strict_env.train_mode({strict_env.STRICT: "1"}) == "strict"
    assert strict_env.train_mode(
        {strict_env.STRICT: "1", strict_env.TRAIN_MODE: "passthrough"}
    ) == ("passthrough")
    with pytest.raises(ValueError):
        strict_env.strict_enabled({strict_env.STRICT: "yes"})


def _load_bootstrap(tmp_path, with_package: bool):
    """A copy of the bootstrap inside a fake <RLK> tree, with or without the SGLang package."""
    import importlib.util
    import shutil

    rlk = tmp_path / "rlk"
    boot = rlk / "rl_engine/integrations/orchestrators/miles/titan_bootstrap"
    boot.mkdir(parents=True)
    shutil.copy(BOOTSTRAP / "sitecustomize.py", boot / "sitecustomize.py")
    if with_package:
        pkg = rlk / "rl_engine/integrations/engines/rollout/sglang/inkling2_strict"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
    spec = importlib.util.spec_from_file_location("rlk_site_copy", boot / "sitecustomize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "env,with_package,expected",
    [
        (
            {strict_env.STRICT: "1"},
            True,
            "rl_engine.integrations.engines.rollout.sglang.inkling2_strict",
        ),
        ({strict_env.STRICT: "1"}, False, None),
        ({strict_env.TRAIN_MODE: "passthrough"}, True, None),
        (
            {"RL_KERNEL_INKLING2_SGLANG_MODE": "passthrough"},
            True,
            "rl_engine.integrations.engines.rollout.sglang.inkling2_strict",
        ),
        ({}, True, None),
        ({strict_env.STRICT: "1", "SGLANG_EXTERNAL_MODEL_PACKAGE": "mine"}, True, "mine"),
    ],
)
def test_sglang_package_follows_the_switch(tmp_path, env, with_package, expected):
    module = _load_bootstrap(tmp_path, with_package)
    env = dict(env)
    module.select_sglang_package(env)
    assert env.get("SGLANG_EXTERNAL_MODEL_PACKAGE") == expected


def _ws2_tree(tmp_path, with_module: bool) -> dict:
    """Fake <RLK> (bootstrap copy, optional WS2 module) and a fake Miles actor module."""
    import shutil

    rlk = tmp_path / "rlk"
    boot = rlk / "rl_engine/integrations/orchestrators/miles/titan_bootstrap"
    boot.mkdir(parents=True)
    shutil.copy(BOOTSTRAP / "sitecustomize.py", boot / "sitecustomize.py")
    common = rlk / "rl_engine/integrations/common"
    common.mkdir(parents=True)
    for d in (rlk / "rl_engine", rlk / "rl_engine/integrations", common):
        (d / "__init__.py").write_text("")
    if with_module:
        (common / "inkling2_ws2.py").write_text("def patch_actor(m):\n    m.PATCHED = True\n")
    actor = tmp_path / "fake" / "miles" / "backends" / "torchtitan_utils"
    actor.mkdir(parents=True)
    for d in (actor.parent.parent, actor.parent, actor):
        (d / "__init__.py").write_text("")
    (actor / "actor.py").write_text("PATCHED = False\n")
    return {"PYTHONPATH": os.pathsep.join([str(boot), str(rlk), str(tmp_path / "fake")])}


@pytest.mark.parametrize(
    "with_module,extra_env,result",
    [
        (True, {"RL_KERNEL_INKLING2_DETERMINISTIC": "1"}, "True"),
        (True, {strict_env.STRICT: "1"}, "True"),
        (False, {strict_env.STRICT: "1"}, "False"),
        (False, {"RL_KERNEL_INKLING2_WEIGHT_SYNC_CHECK": "record"}, "error"),
        (True, {}, "False"),
    ],
)
def test_ws2_actor_hook(tmp_path, with_module, extra_env, result):
    env = {k: v for k, v in os.environ.items() if not k.startswith(strict_env.PREFIX)}
    env.update(_ws2_tree(tmp_path, with_module), **extra_env)
    # rl_engine itself may resolve to an installed copy, so the WS2 module is registered here;
    # the file in the fake tree is what the bootstrap's existence check sees
    code = (
        "import sys, types\n"
        "m = types.ModuleType('rl_engine.integrations.common.inkling2_ws2')\n"
        "m.patch_actor = lambda a: setattr(a, 'PATCHED', True)\n"
        "sys.modules[m.__name__] = m\n"
        "import miles.backends.torchtitan_utils.actor as a\n"
        "print(a.PATCHED)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if result == "error":
        assert out.returncode != 0 and "asks for WS2" in out.stderr
    else:
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == result


def test_arith_selects_all_backends_together():
    assert strict_env.backend_names({strict_env.ARITH: "v1"}) == {
        "arith": "v1",
        "gemm": "det",
        "attention": "reference",
        "moe": "reference",
        "logprob": "unembed",
        "overrides": [],
    }
    v2 = strict_env.backend_names({strict_env.ARITH: "v2"})
    assert strict_env.backend_names({}) == v2  # the default contract
    assert (v2["gemm"], v2["attention"], v2["moe"], v2["overrides"]) == (
        "tc",
        "triton",
        "triton",
        [],
    )
    assert v2["logprob"] == "unembed"
    # v3 = v2's layer backends + the fused tensor-core LM head logprob
    v3 = strict_env.backend_names({strict_env.ARITH: "v3"})
    assert {k: v3[k] for k in ("gemm", "attention", "moe")} == {
        k: v2[k] for k in ("gemm", "attention", "moe")
    }
    assert v3["logprob"] == "lm_head_tc" and v3["overrides"] == []
    # a diagnostic override is recorded, so it can never pass as a gate run
    mixed = strict_env.backend_names({strict_env.ARITH: "v2", strict_env.GEMM_BACKEND: "det"})
    assert mixed["gemm"] == "det" and mixed["overrides"] == ["gemm=det"]
    same = strict_env.backend_names({strict_env.ARITH: "v2", strict_env.MOE_BACKEND: "triton"})
    assert same["overrides"] == []
    with pytest.raises(ValueError):
        strict_env.arith({strict_env.ARITH: "v9"})
    env = strict_env.strict_launch_env(arith_version="v2")
    assert env[strict_env.ARITH] == "v2"
    assert strict_env.recorded(env) == {strict_env.STRICT: "1", strict_env.ARITH: "v2"}


def _fake_ptxas(tmp_path, release: str) -> str:
    tool = tmp_path / "ptxas"
    tool.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {release}, V{release}.88'\n")
    tool.chmod(0o755)
    return str(tool)


def test_pin_ptxas_follows_flashinfer_rule(tmp_path):
    tool = _fake_ptxas(tmp_path, "13.0")
    env = {"PATH": str(tmp_path)}
    assert strict_env.pin_ptxas(env) == tool
    assert env[strict_env.PTXAS_BLACKWELL] == tool
    assert strict_env.ptxas_record(env)[strict_env.PTXAS_BLACKWELL] == {
        "path": tool,
        "release": "13.0",
    }
    assert strict_env.recorded(env) == {strict_env.PTXAS_BLACKWELL: tool}


def test_pin_ptxas_keeps_explicit_choice_and_old_ptxas(tmp_path):
    explicit = {"PATH": str(tmp_path), strict_env.PTXAS_BLACKWELL: "/some/ptxas"}
    assert strict_env.pin_ptxas(explicit) == "/some/ptxas"
    _fake_ptxas(tmp_path, "12.8")
    old = {"PATH": str(tmp_path)}
    assert strict_env.pin_ptxas(old) is None and strict_env.PTXAS_BLACKWELL not in old
    assert strict_env.pin_ptxas({"PATH": str(tmp_path / "missing")}) is None


@pytest.mark.parametrize(
    "extra_env,patched",
    [({strict_env.STRICT: "1"}, True), ({strict_env.TRAIN_MODE: "passthrough"}, True), ({}, False)],
)
def test_routing_replay_hooks(tmp_path, extra_env, patched):
    """INK-60: the hooks run before Miles' actor binds ``install`` by name."""
    miles = tmp_path / "miles"
    titan, utils = miles / "backends" / "torchtitan_utils", miles / "utils"
    for d in (titan, utils):
        d.mkdir(parents=True)
    for d in (miles, titan.parent, titan, utils):
        (d / "__init__.py").write_text("")
    (titan / "routing_replay.py").write_text(
        "def _part_routers(part):\n    return []\n\ndef install(parts):\n    return 0\n"
    )
    (titan / "actor.py").write_text(
        "from miles.backends.torchtitan_utils.routing_replay import install\n"
    )
    (utils / "arguments.py").write_text("def resolve_fsdp_num_layers(config):\n    return 24\n")
    repo = Path(rl_engine.__file__).parent.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith(strict_env.PREFIX)}
    env["PYTHONPATH"] = os.pathsep.join([str(BOOTSTRAP), str(repo), str(tmp_path)])
    code = (
        "from miles.backends.torchtitan_utils.actor import install\n"
        "from miles.utils.arguments import resolve_fsdp_num_layers\n"
        "print(install.__module__, resolve_fsdp_num_layers.__module__)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env={**env, **extra_env}, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    ours = "rl_engine.integrations.common.inkling2_routing_replay"
    native = ["miles.backends.torchtitan_utils.routing_replay", "miles.utils.arguments"]
    # importing rl_engine may log to stdout first
    assert out.stdout.splitlines()[-1].split() == ([ours] * 2 if patched else native)
