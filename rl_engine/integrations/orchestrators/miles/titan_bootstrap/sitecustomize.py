# SPDX-License-Identifier: Apache-2.0
"""INK-56: let Miles' TorchTitan backend find RL-Kernel model packages.

Put this directory on ``PYTHONPATH`` together with a directory that provides
``rl_engine``. Every Python process then runs this file at startup (Miles
forwards ``PYTHONPATH`` to its Ray workers). It does two things only:

* runs the ``sitecustomize`` it shadows, if the image has one;
* when ``RL_KERNEL_INKLING2_STRICT=1`` (or the diagnostic
  ``RL_KERNEL_INKLING2_TRAIN_MODE``) is set, prepends :data:`MODEL_ROOT` to
  ``miles.backends.torchtitan_utils.config._MODEL_PACKAGE_ROOTS`` right after
  Miles imports that module.

``--titan-model-name inkling2`` then resolves to ``<MODEL_ROOT>.inkling2`` while
the launch command and ``scripts/run_inkling2_mini.py`` stay byte-identical to
the native arm. No Miles or TorchTitan file is changed. Without the variables
nothing is patched. This file runs at every interpreter start (SGLang
schedulers included), so it imports nothing heavy; the variable names are the
contract of ``rl_engine.integrations.common.inkling2_strict_env``.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

STRICT_ENV = "RL_KERNEL_INKLING2_STRICT"
TRAIN_MODE_ENV = "RL_KERNEL_INKLING2_TRAIN_MODE"
MODEL_ROOT = "rl_engine.integrations.orchestrators.miles.titan_models"
TARGET = "miles.backends.torchtitan_utils.config"
_HERE = os.path.dirname(os.path.abspath(__file__))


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


def prepend_model_root(config_module, root: str) -> None:
    roots = tuple(config_module._MODEL_PACKAGE_ROOTS)
    if root not in roots:
        config_module._MODEL_PACKAGE_ROOTS = (root, *roots)


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader, root: str):
        self._loader = loader
        self._root = root

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        prepend_model_root(module, self._root)


class ModelRootFinder(importlib.abc.MetaPathFinder):
    """Wraps the loader of ``TARGET`` so the root is added once it is executed."""

    def __init__(self, root: str):
        self.root = root

    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, self.root)
                return spec
        return None


def install(root: str) -> None:
    if any(isinstance(f, ModelRootFinder) for f in sys.meta_path):
        return
    module = sys.modules.get(TARGET)
    if module is not None:
        prepend_model_root(module, root)
        return
    sys.meta_path.insert(0, ModelRootFinder(root))


def requested(env=os.environ) -> bool:
    return env.get(STRICT_ENV, "0") == "1" or bool(env.get(TRAIN_MODE_ENV))


_run_shadowed_sitecustomize()
if requested():
    install(MODEL_ROOT)
