# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: bind RL-Kernel into Miles' Kimi-K3.1 Megatron trainer at import time.

Put this directory on ``PYTHONPATH`` together with the RL-Kernel root. Every Python process
then runs this file at startup (Miles forwards ``PYTHONPATH`` to its Ray workers). It:

* runs the ``sitecustomize`` it shadows, if the image has one;
* when ``RL_KERNEL_KIMI_K31_STRICT=1``, ``..._MODE=audit`` or the diagnostic
  ``..._TRAIN_MODE`` is set, wraps the loaders of the Miles / Transformer Engine modules in
  ``rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.binding.TARGETS`` so the
  binding's hook runs right after each module executes, and makes Miles copy every
  ``RL_KERNEL_KIMI_K31_*`` variable into the Ray job's runtime_env (so trainer actors and
  SGLang engines on every node see the switch however Ray was started);
* when ``RL_KERNEL_KIMI_K31_MULTIUPDATE_DIR`` is set (row 54, either arm), wraps the
  Miles trainer / SGLang weight-updater modules of
  ``...kimi_k31_megatron.multiupdate_observer.TARGETS`` so the observer records every
  optimizer step, weight sync and rollout (and forwards the variables the same way);
* when ``RL_KERNEL_KIMI_K31_STRICT=1`` and the checkout has the strict SGLang package
  (item 40), sets SGLang's ``SGLANG_EXTERNAL_MODEL_PACKAGE`` to it (``setdefault``);
* when ``RL_KERNEL_KIMI_K31_PERF_DIR`` is set (row 55, either arm), hooks Miles' timer, the
  driver's weight sync and the rollout metrics with the timing / token probe of
  ``perf_probe`` (no operator changes) and forwards the variables to the Ray job as above.

The launch command and recipe stay byte-identical to the native arm; no Miles file is
changed. Without the variables nothing is patched. This file runs at every interpreter
start, so it imports nothing heavy (no torch); the variable names are the contract of
``rl_engine.integrations.common.kimi_k31_strict_env``.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
from typing import Any, Callable, Optional

PREFIX = "RL_KERNEL_KIMI_K31_"
STRICT_ENV = PREFIX + "STRICT"
MODE_ENV = PREFIX + "MODE"
TRAIN_MODE_ENV = PREFIX + "TRAIN_MODE"
MULTIUPDATE_ENV = PREFIX + "MULTIUPDATE_DIR"
PERF_DIR_ENV = PREFIX + "PERF_DIR"
BINDING = "rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.binding"
OBSERVER = "rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.multiupdate_observer"
# Miles builds the Ray job's runtime_env from this module's train_env_vars()
ENV_TARGET = "miles.utils.external_utils.command_utils.common"
# Mirrors binding.TARGETS (checked by tests); importing binding here would import torch.
BINDING_TARGETS = (
    "miles_plugins.models.kimi_k3.ops",
    "miles_plugins.models.kimi_k3.model",
    "miles_plugins.models.kimi_k3.layers",
    "miles_plugins.mbridge.kimi_k3",
    "miles_plugins.models.linear_attn",
    "miles_plugins.models.kimi_k31.model",
    "miles.backends.training_utils.loss.hub.math_utils",
    "miles.backends.training_utils.loss.hub.score_centering.selected_log_probs",
    "miles.backends.training_utils.loss.hub.score_centering",
    "miles.backends.training_utils.loss.hub.score_centering_loss",
    "miles.backends.training_utils.loss.hub.logit_processors",
    "miles.backends.training_utils.loss.hub.response_layout",
    "miles.backends.training_utils.loss.hub.fused_log_probs",
    "miles.backends.training_utils.loss.hub.row_log_prob",
    "transformer_engine.pytorch.module.rmsnorm",
    "megatron.core.extensions.transformer_engine",
    "megatron.core.tensor_parallel.mappings",
    "megatron.core.transformer.mlp",
    "megatron.core.transformer.moe.moe_layer",
    "megatron.core.transformer.linear_cross_entropy",
    "miles.backends.megatron_utils.lora.native.modules.linear",
)
PERF_PROBE = "rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.perf_probe"
# Mirrors perf_probe.TARGETS (checked by tests).
PERF_TARGETS = (
    "miles.utils.timer",
    "miles.ray.placement_group",
    "miles.ray.rollout.metrics",
)
_HERE = os.path.dirname(os.path.abspath(__file__))
# Mirrors multiupdate_observer.TARGETS (checked by tests).
OBSERVER_TARGETS = (
    "miles.backends.megatron_utils.model",
    "miles.backends.megatron_utils.actor",
    "miles.backends.training_utils.weight_update.updater",
    "sglang.srt.managers.scheduler_components.weight_updater",
)
# <RLK>/rl_engine/integrations, found from this file
_INTEGRATIONS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))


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


def forward_strict_env(common_module: Any) -> None:
    """Add the launcher's ``RL_KERNEL_KIMI_K31_*`` variables to every Ray job's runtime_env."""
    native = common_module.train_env_vars
    if getattr(native, "_rlk_k31_forwarding", False):
        return

    def train_env_vars(*args: Any, **kwargs: Any) -> Any:
        env = native(*args, **kwargs)
        strict = {k: v for k, v in os.environ.items() if k.startswith(PREFIX)}
        return {**env, **strict}

    train_env_vars._rlk_k31_forwarding = True  # type: ignore[attr-defined]
    common_module.train_env_vars = train_env_vars


def _binding_hook(name: str) -> Callable[[Any], None]:
    def hook(module: Any) -> None:
        importlib.import_module(BINDING).on_import(name, module)

    return hook


def _observer_hook(name: str) -> Callable[[Any], None]:
    def hook(module: Any) -> None:
        importlib.import_module(OBSERVER).on_import(name, module)

    return hook


def _perf_hook(name: str) -> Callable[[Any], None]:
    def hook(module: Any) -> None:
        importlib.import_module(PERF_PROBE).on_import(name, module)

    return hook


def _chain(*hooks: Callable[[Any], None]) -> Callable[[Any], None]:
    def hook(module: Any) -> None:
        for h in hooks:
            h(module)

    return hook


def build_hooks(env: Any = os.environ) -> dict:
    """Import hooks for this process: the strict binding, the row-55 perf probe and / or the
    row-54 multi-update observer."""
    hooks: dict = {}
    if requested(env):
        hooks[ENV_TARGET] = forward_strict_env
        hooks.update({name: _binding_hook(name) for name in BINDING_TARGETS})
    if env.get(PERF_DIR_ENV):
        hooks[ENV_TARGET] = forward_strict_env
        for name in PERF_TARGETS:
            perf = _perf_hook(name)
            hooks[name] = _chain(hooks[name], perf) if name in hooks else perf
    if observing(env):
        hooks[ENV_TARGET] = forward_strict_env
        for name in OBSERVER_TARGETS:
            obs = _observer_hook(name)
            hooks[name] = _chain(hooks[name], obs) if name in hooks else obs
    return hooks


HOOKS: dict = {ENV_TARGET: forward_strict_env}
HOOKS.update({name: _binding_hook(name) for name in BINDING_TARGETS})


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, loader: Any, hook: Callable[[Any], None]) -> None:
        self._loader = loader
        self._hook = hook

    def create_module(self, spec: Any) -> Any:
        return self._loader.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self._loader.exec_module(module)
        self._hook(module)


class K31HookFinder(importlib.abc.MetaPathFinder):
    """Wraps the loaders of the ``HOOKS`` modules so each hook runs once its module executed."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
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


def install(hooks: Optional[dict] = None) -> None:
    if hooks is not None:
        HOOKS.clear()
        HOOKS.update(hooks)
    if any(isinstance(f, K31HookFinder) for f in sys.meta_path):
        return
    for name, hook in HOOKS.items():
        if name in sys.modules:
            hook(sys.modules[name])
    sys.meta_path.insert(0, K31HookFinder())


SGLANG_PACKAGE_ENV = "SGLANG_EXTERNAL_MODEL_PACKAGE"
SGLANG_PACKAGE = "rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict"
_SGLANG_PACKAGE_INIT = os.path.join(
    _INTEGRATIONS, "engines", "rollout", "sglang", "kimi_k31_strict", "__init__.py"
)


def select_sglang_package(env: Any = os.environ) -> None:
    """With the strict switch on, point SGLang's external-model hook at the item-40 package."""
    if env.get(STRICT_ENV, "0") == "1" and os.path.isfile(_SGLANG_PACKAGE_INIT):
        env.setdefault(SGLANG_PACKAGE_ENV, SGLANG_PACKAGE)


def requested(env: Any = os.environ) -> bool:
    return (
        env.get(STRICT_ENV, "0") == "1"
        or env.get(MODE_ENV, "off").strip().lower() in ("audit", "strict")
        or bool(env.get(TRAIN_MODE_ENV))
    )


def observing(env: Any = os.environ) -> bool:
    return bool(env.get(MULTIUPDATE_ENV))


_run_shadowed_sitecustomize()
if requested() or observing() or os.environ.get(PERF_DIR_ENV):
    install(build_hooks())
select_sglang_package()
