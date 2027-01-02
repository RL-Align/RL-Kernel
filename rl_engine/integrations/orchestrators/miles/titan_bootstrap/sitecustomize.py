# SPDX-License-Identifier: Apache-2.0
"""INK-56: let Miles' TorchTitan backend find RL-Kernel model packages.

Put this directory on ``PYTHONPATH`` together with a directory that provides
``rl_engine``. Every Python process then runs this file at startup (Miles
forwards ``PYTHONPATH`` to its Ray workers). It does two things only:

* runs the ``sitecustomize`` it shadows, if the image has one;
* when ``RL_KERNEL_INKLING2_STRICT=1`` (or the diagnostic
  ``RL_KERNEL_INKLING2_TRAIN_MODE``) is set, prepends :data:`MODEL_ROOT` to
  ``miles.backends.torchtitan_utils.config._MODEL_PACKAGE_ROOTS`` right after
  Miles imports that module, and in the launcher makes Miles copy every
  ``RL_KERNEL_INKLING2_*`` variable into the Ray job's runtime_env, so trainer
  actors on every node see the switch however Ray was started;
* when a WS2 variable is set too (``RL_KERNEL_INKLING2_DETERMINISTIC=1``,
  ``..._STEP_DIGEST_DIR``, ``..._WEIGHT_SYNC_CHECK``; any of them also turns the
  two hooks above on), hands ``miles.backends.torchtitan_utils.actor`` to
  ``rl_engine.integrations.common.inkling2_ws2.patch_actor`` once Miles imports it;
* hands Miles' routing replay (R3) and argument modules to
  ``rl_engine.integrations.common.inkling2_routing_replay``, which gives the looped
  model one replay stream per logical visit; without ``--use-rollout-routing-replay``
  only ``args.num_layers`` differs (48 visits), which Miles then does not use;
* when ``RL_KERNEL_INKLING2_IMAGES=1`` (native or strict; it also turns the first two
  hooks on) hands Miles' processor and TorchTitan trainer modules to
  ``rl_engine.integrations.orchestrators.miles.inkling2_images`` (image prompts);
* when ``RL_KERNEL_INKLING2_STRICT=1`` (not the diagnostic trainer mode alone) or
  ``RL_KERNEL_INKLING2_SGLANG_MODE`` is set, and the checkout has the strict SGLang
  package, sets SGLang's own ``SGLANG_EXTERNAL_MODEL_PACKAGE`` to it (``setdefault``),
  so the rollout side also needs nothing but the switch.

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
from typing import Any, Callable

PREFIX = "RL_KERNEL_INKLING2_"
STRICT_ENV = PREFIX + "STRICT"
TRAIN_MODE_ENV = PREFIX + "TRAIN_MODE"
SGLANG_MODE_ENV = PREFIX + "SGLANG_MODE"
MODEL_ROOT = "rl_engine.integrations.orchestrators.miles.titan_models"
TARGET = "miles.backends.torchtitan_utils.config"
# Miles builds the Ray job's runtime_env from this module's train_env_vars()
ENV_TARGET = "miles.utils.external_utils.command_utils.common"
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


def prepend_model_root(config_module, root: str = MODEL_ROOT) -> None:
    roots = tuple(config_module._MODEL_PACKAGE_ROOTS)
    if root not in roots:
        config_module._MODEL_PACKAGE_ROOTS = (root, *roots)


def forward_strict_env(common_module) -> None:
    """Add the launcher's ``RL_KERNEL_INKLING2_*`` variables to every Ray job's runtime_env.

    Ray workers otherwise inherit only the environment their raylet was started
    with; with ``MILES_SCRIPT_EXTERNAL_RAY=1`` (or a worker node) that is not the
    launcher's. PYTHONPATH already travels this way (Miles adds it itself).
    """
    native = common_module.train_env_vars
    if getattr(native, "_rlk_forwarding", False):
        return

    def train_env_vars(*args, **kwargs):
        env = native(*args, **kwargs)
        strict = {k: v for k, v in os.environ.items() if k.startswith(PREFIX)}
        return {**env, **strict}

    train_env_vars._rlk_forwarding = True  # type: ignore[attr-defined]
    common_module.train_env_vars = train_env_vars


# INK-56 WS2 (deterministic EP/FSDP2, weight-sync checks) patches the Miles trainer actor
WS2_TARGET = "miles.backends.torchtitan_utils.actor"
WS2_MODULE = "rl_engine.integrations.common.inkling2_ws2"
# <RLK>/rl_engine/integrations, found from this file; importing rl_engine would import torch
_INTEGRATIONS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_WS2_FILE = os.path.join(_INTEGRATIONS, "common", "inkling2_ws2.py")


def ws2_requested(env=os.environ) -> bool:
    return (
        env.get(PREFIX + "DETERMINISTIC", "0") == "1"
        or bool(env.get(PREFIX + "STEP_DIGEST_DIR"))
        or env.get(PREFIX + "WEIGHT_SYNC_CHECK", "") in ("enforce", "record")
    )


def patch_ws2_actor(actor_module) -> None:
    """Hand the Miles actor module to the WS2 hooks (a no-op there when no WS2 variable is set).

    A checkout without the WS2 module is fine unless a WS2 variable asks for it: then the
    trainer must not silently run without it.
    """
    if not os.path.isfile(_WS2_FILE):
        if ws2_requested():
            raise RuntimeError(
                f"RL_KERNEL_INKLING2_* asks for WS2 but {WS2_MODULE} is not in this checkout"
            )
        return
    import importlib

    importlib.import_module(WS2_MODULE).patch_actor(actor_module)


# INK-25 / INK-60: one Miles replay stream per logical visit of the looped model
REPLAY_TARGET = "miles.backends.torchtitan_utils.routing_replay"
ARGUMENTS_TARGET = "miles.utils.arguments"
REPLAY_MODULE = "rl_engine.integrations.common.inkling2_routing_replay"


def patch_replay(replay_module) -> None:
    import importlib

    importlib.import_module(REPLAY_MODULE).patch_replay(replay_module)


def patch_arguments(arguments_module) -> None:
    import importlib

    importlib.import_module(REPLAY_MODULE).patch_arguments(arguments_module)


# INK-65: image prompts (frozen vision tower) in Miles' processor and TorchTitan trainer
IMAGES_ENV = PREFIX + "IMAGES"
IMAGES_MODULE = "rl_engine.integrations.orchestrators.miles.inkling2_images"
PROCESSING_TARGET = "miles.utils.processing_utils"
TRAINER_TARGET = "miles.backends.torchtitan_utils.trainer"


def images_requested(env=os.environ) -> bool:
    return env.get(IMAGES_ENV, "0") != "0"  # a bad value is refused by the module itself


def patch_images(module) -> None:
    if not images_requested():
        return
    import importlib

    images = importlib.import_module(IMAGES_MODULE)
    hook = images.patch_processing if module.__name__ == PROCESSING_TARGET else images.patch_trainer
    hook(module)


HOOKS: dict[str, Callable[[Any], None]] = {
    TARGET: prepend_model_root,
    ENV_TARGET: forward_strict_env,
    WS2_TARGET: patch_ws2_actor,
    REPLAY_TARGET: patch_replay,
    ARGUMENTS_TARGET: patch_arguments,
    PROCESSING_TARGET: patch_images,
    TRAINER_TARGET: patch_images,
}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader, hook):
        self._loader = loader
        self._hook = hook

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._hook(module)


class ModelRootFinder(importlib.abc.MetaPathFinder):
    """Wraps the loaders of the ``HOOKS`` modules so each hook runs once its module is executed."""

    def find_spec(self, fullname, path, target=None):
        hook = HOOKS.get(fullname)
        if hook is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, hook)
                return spec
        return None


def install() -> None:
    if any(isinstance(f, ModelRootFinder) for f in sys.meta_path):
        return
    for name, hook in HOOKS.items():
        if name in sys.modules:
            hook(sys.modules[name])
    sys.meta_path.insert(0, ModelRootFinder())


SGLANG_PACKAGE_ENV = "SGLANG_EXTERNAL_MODEL_PACKAGE"
SGLANG_PACKAGE = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict"
_SGLANG_PACKAGE_INIT = os.path.join(
    _INTEGRATIONS, "engines", "rollout", "sglang", "inkling2_strict", "__init__.py"
)


def select_sglang_package(env=os.environ) -> None:
    """With the strict switch or an SGLang mode set, point SGLang's model hook at our package.

    SGLang reads ``SGLANG_EXTERNAL_MODEL_PACKAGE`` when its model registry is first imported, in
    the engine processes, so setting it at interpreter start is early enough. An explicit value
    wins; a checkout without the package leaves SGLang alone (the rollout then stays native).
    """
    wanted = env.get(STRICT_ENV, "0") == "1" or bool(env.get(SGLANG_MODE_ENV))
    if wanted and os.path.isfile(_SGLANG_PACKAGE_INIT):
        env.setdefault(SGLANG_PACKAGE_ENV, SGLANG_PACKAGE)


def requested(env=os.environ) -> bool:
    return (
        env.get(STRICT_ENV, "0") == "1"
        or bool(env.get(TRAIN_MODE_ENV))
        or ws2_requested(env)
        or images_requested(env)
    )


_run_shadowed_sitecustomize()
if requested():
    install()
select_sglang_package()
