# SPDX-License-Identifier: Apache-2.0
"""Muse strict bootstrap for Miles (plan 6.4, W8): put this directory on ``PYTHONPATH``.

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/orchestrators/miles/titan_bootstrap/sitecustomize.py`` (shadowed
``sitecustomize`` first, a meta-path finder that runs a hook right after its Miles module executes,
``train_env_vars`` forwarding, ``SGLANG_EXTERNAL_MODEL_PACKAGE`` selection). Changes for Muse:

* one switch, ``RL_KERNEL_MUSE_STRICT=1``; without it nothing is patched;
* the hooks live in ``rl_engine.integrations.orchestrators.miles.hooks`` (imported only when a
  hooked Miles module loads, so SGLang schedulers that never import Miles stay light); every hook
  checks its target's sha256 against ``pins.py`` and raises on a missing symbol;
* the SGLang strict package is REQUIRED in strict mode: a checkout without it raises at
  interpreter start instead of leaving the rollout native ([I] ``:173-181`` set it only if present,
  the silent-fallback risk of plan section 9). ``RL_KERNEL_MUSE_SGLANG_MODE=passthrough`` (NC-B)
  loads the package if it exists (its passthrough mode serves the native class) and otherwise runs
  native SGLang, recorded by the launcher.

This file runs at every interpreter start; it imports nothing heavy (no torch, no rl_engine). A
bootstrap error ends the process (exit 78): site.py would otherwise swallow it and run unpatched.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

STRICT_ENV = "RL_KERNEL_MUSE_STRICT"
MODE_ENV = "RL_KERNEL_MUSE_SGLANG_MODE"
SGLANG_PACKAGE_ENV = "SGLANG_EXTERNAL_MODEL_PACKAGE"
SGLANG_PACKAGE = "rl_engine.integrations.engines.rollout.sglang.models"
HOOKS_MODULE = "rl_engine.integrations.orchestrators.miles.hooks"
_HERE = os.path.dirname(os.path.abspath(__file__))
# <RLK>/rl_engine/integrations, found from this file; importing rl_engine would import torch
_INTEGRATIONS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_SGLANG_PACKAGE_INIT = os.path.join(
    _INTEGRATIONS, "engines", "rollout", "sglang", "models", "__init__.py"
)

# Miles module -> name of the function in HOOKS_MODULE that patches it (H1-H6, plan 6.4)
TARGETS = {
    "miles.backends.torchtitan_utils.config": "patch_titan_config",  # H1 (+ H2b hf config)
    "miles.backends.torchtitan_utils.arguments": "patch_titan_arguments",  # H2
    "miles.utils.external_utils.command_utils.common": "patch_train_env_vars",  # H3
    "miles.backends.torchtitan_utils.hf_weight_iterator": "patch_hf_weight_iterator",  # H4
    "miles.backends.training_utils.loss.hub.logit_processors": "patch_logit_processors",  # H5
    "miles.backends.training_utils.loss.hub.response_layout": "patch_response_layout",  # H5
    "miles.backends.torchtitan_utils.actor": "patch_titan_actor",  # H6
}
APPLIED: list = []


def _run_shadowed_sitecustomize() -> None:
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == _HERE:
            continue
        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [entry])
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return


def _hook(name: str):
    def run(module) -> None:
        hooks = importlib.import_module(HOOKS_MODULE)
        getattr(hooks, TARGETS[name])(module)
        APPLIED.append(name)

    return run


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader, hook):
        self._loader = loader
        self._hook = hook

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._hook(module)


class MuseHookFinder(importlib.abc.MetaPathFinder):
    """Wraps the loaders of the ``TARGETS`` modules so each hook runs once its module executed."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, _hook(fullname))
                return spec
        return None


def install() -> None:
    if any(isinstance(f, MuseHookFinder) for f in sys.meta_path):
        return
    for name in TARGETS:
        if name in sys.modules:  # imported before us (e.g. an interactive session): patch now
            _hook(name)(sys.modules[name])
    sys.meta_path.insert(0, MuseHookFinder())


def select_sglang_package(env=os.environ) -> None:
    """Strict mode: SGLang must load the strict package, never silently the native class."""
    mode = env.get(MODE_ENV, "strict")
    if mode not in ("strict", "passthrough"):
        raise RuntimeError(f"{MODE_ENV}={mode!r}: expected strict or passthrough")
    present = os.path.isfile(_SGLANG_PACKAGE_INIT)
    current = env.get(SGLANG_PACKAGE_ENV)
    if current is not None and current != SGLANG_PACKAGE:
        raise RuntimeError(f"{SGLANG_PACKAGE_ENV}={current!r}; the strict run needs {SGLANG_PACKAGE}")
    if mode == "strict":
        if not present:
            raise RuntimeError(
                f"{STRICT_ENV}=1 but the strict SGLang package {SGLANG_PACKAGE} is not in this "
                f"checkout ({_SGLANG_PACKAGE_INIT}); refusing to serve native SGLang"
            )
        env[SGLANG_PACKAGE_ENV] = SGLANG_PACKAGE
    elif present:
        env[SGLANG_PACKAGE_ENV] = SGLANG_PACKAGE


def requested(env=os.environ) -> bool:
    value = env.get(STRICT_ENV, "0")
    if value not in ("0", "1"):
        raise RuntimeError(f"{STRICT_ENV}={value!r}: expected 0 or 1")
    return value == "1"


def _fatal(exc: BaseException) -> None:
    # site.py catches an Exception from sitecustomize, prints one line and lets the interpreter run
    # on unpatched (a silent native fallback): end the process instead.
    sys.stderr.write(f"RLK Muse bootstrap: FATAL {type(exc).__name__}: {exc}\n")
    sys.stderr.flush()
    os._exit(78)


def check_env_names(env=os.environ) -> None:
    """Every ``RL_KERNEL_MUSE_*`` name of this process must be one the integration reads (a typo of a
    control switch must not be ignored). ``orchestrators/miles/env.py`` is loaded by path: importing the
    ``rl_engine`` package would import torch at interpreter start."""
    spec = importlib.util.spec_from_file_location(
        "_rlk_muse_env", os.path.join(_INTEGRATIONS, "orchestrators", "miles", "env.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.check_known(env)


try:
    # inside the try (review lens fallback 11): a shadowed sitecustomize that raises must not leave the
    # strict hooks uninstalled while site.py swallows the error
    _run_shadowed_sitecustomize()
    if requested():
        check_env_names()
        select_sglang_package()
        install()
except BaseException as exc:  # noqa: BLE001 - fail closed at interpreter start
    if os.environ.get(STRICT_ENV, "0") != "0":  # strict requested (or an invalid switch value): end it
        _fatal(exc)
    raise
