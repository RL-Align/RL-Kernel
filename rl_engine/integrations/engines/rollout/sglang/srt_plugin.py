# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SGLang runtime (``sglang.srt``) plugin: the Qwen3.6 rollout adapter in every TP worker.

SGLang loads the entry points of group ``sglang.srt.plugins`` in every scheduler / TP-worker
process (``load_plugins()``; ``SGLANG_PLUGINS`` may whitelist names) and then applies the hooks
they registered. RL-Kernel registers :func:`register_sglang_srt_plugin` as
``rl_kernel_qwen3_5_moe`` (``pyproject.toml``). It does nothing, and writes nothing, unless
:data:`MODE_ENV` names a mode. Then it hooks ``TpModelWorker.init_attention_backends`` (AFTER):
the model's weights are loaded and its attention backends exist, and no CUDA graph has been
captured yet. There :func:`install_in_model_runner`

* builds the independent target-logprob capture on the worker's lm_head shard;
* installs the adapter (``qwen3_5_moe.install_qwen3_5_moe_sglang``) on ``model_runner.model``
  with the worker's server settings and TP size; any refusal stops the worker before it serves;
* feeds the capture: the backbone's output (``model.model``) and every ``ModelRunner.sample``;
* guards the model forward: after each one the readback must show every site ran once.

Settings that cannot be read (a misspelled mode, module or flag) stop the worker there too, because
SGLang only logs an entry point that raises.

Configuration crosses process boundaries as environment variables
(:meth:`SGLangRolloutConfig.to_environment`): the orchestrator that starts SGLang engines
(RFC #642 Task 44, miles) sets them in the engine actor's environment. Per-rank reports go to
``<readback dir>/sglang/rank<r>.json`` and the captured logprobs to
``<readback dir>/sglang/rank<r>-target-logprobs.jsonl``; the subdirectory keeps them apart from
the ``<framework>-<target>-<pid>.json`` records of the shared integration readback.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from rl_engine.integrations.engines.rollout.sglang import qwen3_5_moe as adapter
from rl_engine.integrations.engines.rollout.sglang.logprob_capture import TargetLogprobCapture

logger = logging.getLogger(__name__)

PLUGIN_NAME = "rl_kernel_qwen3_5_moe"
MODE_ENV = "RL_KERNEL_SGLANG_ROLLOUT"
READBACK_ENV = "RL_KERNEL_SGLANG_READBACK_DIR"
CAPTURE_ENV = "RL_KERNEL_SGLANG_CAPTURE_LOGPROBS"
SHADOW_ENV = "RL_KERNEL_SGLANG_SHADOW"
UNTESTED_ENV = "RL_KERNEL_SGLANG_ALLOW_UNTESTED"
MODULES_ENV = "RL_KERNEL_SGLANG_MODULES"
SETTINGS_ENV = (MODE_ENV, READBACK_ENV, CAPTURE_ENV, SHADOW_ENV, UNTESTED_ENV, MODULES_ENV)
TARGET = "sglang.srt.managers.tp_worker.TpModelWorker.init_attention_backends"
HANDLE = "rl_kernel_sglang_handle"
_OFF = {"", "0", "off", "false", "no", "none"}
_ON = {"1", "on", "true", "yes"}


def _flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise ValueError(f"{name}={raw!r}: expected one of {sorted(_ON | _OFF - {''})}")


@dataclass(frozen=True)
class SGLangRolloutConfig:
    """What the plugin installs in each SGLang worker."""

    mode: str
    readback_dir: str | None = None
    capture_logprobs: bool = True
    shadow: bool = False
    allow_untested: bool = False
    # ``None`` binds every module; otherwise only these :data:`adapter.MODULE_FAMILIES` modules.
    modules: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.mode not in adapter.MODES:
            raise ValueError(f"mode must be one of {adapter.MODES}, got {self.mode!r}")
        if self.mode == "strict" and self.allow_untested:
            raise ValueError("allow_untested is refused in strict mode")
        if self.modules is not None:
            modules = tuple(sorted({m.strip().lower() for m in self.modules}))
            unknown = sorted(set(modules) - set(adapter.MODULE_FAMILIES))
            if unknown or not modules:
                raise ValueError(
                    f"modules must be a non-empty subset of {sorted(adapter.MODULE_FAMILIES)}, "
                    f"got {list(self.modules)!r}"
                )
            if self.mode == "observe":
                raise ValueError("observe binds no module; modules needs partial or strict")
            if self.mode == "strict" and set(modules) != set(adapter.MODULE_FAMILIES):
                raise ValueError("strict mode binds every module; use partial for a subset")
            object.__setattr__(self, "modules", modules)

    @classmethod
    def from_environment(cls, env: Mapping[str, str] | None = None) -> SGLangRolloutConfig | None:
        """The config, or ``None`` when the adapter is disabled (no hook, no files)."""

        env = os.environ if env is None else env
        mode = env.get(MODE_ENV, "").strip().lower()
        if mode in _OFF:
            return None
        readback = env.get(READBACK_ENV, "").strip() or None
        modules_raw = env.get(MODULES_ENV, "").strip()
        modules = (
            tuple(m for m in (part.strip() for part in modules_raw.split(",")) if m)
            if modules_raw
            else None
        )
        return cls(
            mode=mode,
            readback_dir=readback,
            capture_logprobs=_flag(env, CAPTURE_ENV, True),
            shadow=_flag(env, SHADOW_ENV, False),
            allow_untested=_flag(env, UNTESTED_ENV, False),
            modules=modules,
        )

    def to_environment(self) -> dict[str, str]:
        """Environment for an SGLang engine process (set by the orchestrator, Task 44)."""

        return {
            MODE_ENV: self.mode,
            READBACK_ENV: self.readback_dir or "",
            CAPTURE_ENV: "1" if self.capture_logprobs else "0",
            SHADOW_ENV: "1" if self.shadow else "0",
            UNTESTED_ENV: "1" if self.allow_untested else "0",
            MODULES_ENV: "" if self.modules is None else ",".join(self.modules),
        }

    @classmethod
    def from_miles_config(
        cls,
        config: Any,
        *,
        strict: bool = False,
        capture_logprobs: bool = True,
        shadow: bool = False,
        allow_untested: bool = False,
    ) -> SGLangRolloutConfig | None:
        """The rollout side of a miles integration config (RFC #642 Task 44, ``MilesConfig``).

        * integration disabled: ``None`` (the adapter installs nothing and writes nothing);
        * every module production on the rollout side (``P/P``, ``R/P``): ``observe``, the
          independent target-logprob capture only, SGLang's numerics unchanged;
        * some modules RL-Kernel on the rollout side (``P/R``, ``R/R``): ``partial`` with only
          those modules' families bound;
        * every module RL-Kernel on the rollout side: ``partial``, or ``strict`` when ``strict``.

        A module RL-Kernel on the rollout side is refused here, before any engine starts, while
        the adapter has no operator that would change what SGLang serves for it
        (``adapter.unserved_modules``): today ``ffn`` and ``logp``. ``strict`` with a plan that
        keeps any module production on the rollout side is refused too.
        The readback directory follows the miles config, so an explicitly disabled readback stays
        disabled here.
        """

        from rl_engine.runtime.plan import Implementation

        if not config.enabled:
            return None
        rollout = {
            module: config.plan.implementation_for(module, "rollout")
            for module in adapter.MODULE_FAMILIES
        }
        selected = tuple(m for m, impl in rollout.items() if impl is Implementation.RL_KERNEL)
        if strict and len(selected) < len(adapter.MODULE_FAMILIES):
            native = sorted(set(adapter.MODULE_FAMILIES) - set(selected))
            raise ValueError(
                f"strict rollout needs every module RL-Kernel on the rollout side; production: "
                f"{native}"
            )
        unserved = adapter.unserved_modules(selected, adapter.BOUND_FAMILIES)
        if unserved:
            raise ValueError(
                f"miles plan, rollout side: {adapter.unserved_message(unserved)}; keep the "
                "module(s) production on the rollout side (P/P or R/P)"
            )
        mode = "observe" if not selected else "strict" if strict else "partial"
        readback = None if config.readback_disabled else config.readback_dir
        return cls(
            mode=mode,
            readback_dir=readback,
            capture_logprobs=capture_logprobs,
            shadow=shadow,
            allow_untested=allow_untested,
            modules=selected or None,
        )


def register_sglang_srt_plugin() -> None:
    """``sglang.srt.plugins`` entry point; inactive unless :data:`MODE_ENV` names a mode.

    SGLang's ``load_plugins()`` logs and drops whatever an entry point raises, and the engine then
    serves its own numerics. Settings that cannot be read are therefore refused by the hook, where
    an error stops the worker.
    """

    config, invalid = None, None
    try:
        config = SGLangRolloutConfig.from_environment()
    except ValueError as error:
        invalid = error
        logger.error("Qwen3.6 SGLang rollout: the engine will refuse to start: %s", error)
    if config is None and invalid is None:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def after_init_attention_backends(result, worker, *args, **kwargs):
        if invalid is not None:
            _refuse_settings(worker.model_runner, invalid)
        install_in_model_runner(worker.model_runner, config)
        return result

    HookRegistry.register(TARGET, after_init_attention_backends, HookType.AFTER)


def _refuse_settings(model_runner: Any, error: ValueError) -> None:
    """Stop the worker for settings that cannot be read; the rank report gives the reason."""

    settings = {name: os.environ[name] for name in SETTINGS_ENV if name in os.environ}
    message = f"Qwen3.6 SGLang rollout: invalid RL_KERNEL_SGLANG_* settings: {error}"
    directory = settings.get(READBACK_ENV, "").strip()
    if directory:
        report = {
            "contract": adapter.CONTRACT,
            "mode": settings.get(MODE_ENV),
            "tp": _tp_size(model_runner),
            "refused": message,
            "settings": settings,
            "sglang": adapter.sglang_identity(),
            "engine_config": _engine_config(model_runner),
        }
        path = Path(directory) / "sglang" / f"rank{_rank()}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
        except OSError as failed:
            logger.warning("Qwen3.6 SGLang rollout: refusal not written: %s", failed)
    raise RuntimeError(message) from error


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _engine_config(model_runner: Any) -> dict[str, Any]:
    args = model_runner.server_args
    backend = getattr(model_runner, "attn_backend", None)
    linear = getattr(backend, "linear_attn_backend", None)
    dispatcher = getattr(linear, "kernel_dispatcher", None)
    names = (
        "attention_backend",
        "linear_attn_backend",
        "moe_runner_backend",
        "bf16_gemm_backend",
        "sampling_backend",
        "enable_deterministic_inference",
        "disable_overlap_schedule",
        "mamba_ssm_dtype",
        "tp_size",
    )
    out: dict[str, Any] = {name: _plain(getattr(args, name, None)) for name in names}
    out["attn_backend_class"] = type(backend).__name__ if backend is not None else None
    out["full_attn_backend_class"] = type(getattr(backend, "full_attn_backend", None)).__name__
    out["linear_attn_backend_class"] = type(linear).__name__ if linear is not None else None
    for kind in ("decode_kernel", "extend_kernel"):
        kernel = getattr(dispatcher, kind, None)
        out[f"gdn_{kind}_class"] = type(kernel).__name__ if kernel is not None else None
    return out


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _tp_size(model_runner: Any) -> int:
    return int(getattr(model_runner.server_args, "tp_size", 1) or 1)


def _capture(model: Any, tp: int, directory: Path | None) -> TargetLogprobCapture:
    lm_head = model.lm_head
    vocab = int(getattr(lm_head, "org_vocab_size", None) or model.config.vocab_size)
    group = None
    start = 0
    if tp > 1:
        from sglang.srt.distributed.parallel_state import get_tp_group

        group = get_tp_group().device_group
        start = int(lm_head.shard_indices.org_vocab_start_index)
    path = None if directory is None else directory / f"rank{_rank()}-target-logprobs.jsonl"
    return TargetLogprobCapture(
        lm_head=lm_head,
        vocab_size=vocab,
        tp=tp,
        tp_group=group,
        vocab_start=start,
        path=path,
    )


def install_in_model_runner(model_runner: Any, config: SGLangRolloutConfig | None = None):
    """Install the adapter on one TP worker's model; refusals stop the worker.

    The capture needs a readback directory: its rows go nowhere else. After a successful install
    an ``observe`` run never stops SGLang for a report that cannot be written, nor, at TP 1, for a
    capture error; the capture is dropped and the error reported. At TP > 1 a capture error still
    stops the worker, because the capture merges over the TP group and a rank that dropped out
    would hang the others.
    """

    config = config or SGLangRolloutConfig.from_environment()
    if config is None:
        return None
    model = model_runner.model
    tp = _tp_size(model_runner)
    directory = Path(config.readback_dir) / "sglang" if config.readback_dir else None
    report_path = None if directory is None else directory / f"rank{_rank()}.json"
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    engine = _engine_config(model_runner)
    observing = config.mode == "observe"
    try:
        capture = None
        if config.capture_logprobs and directory is not None:
            capture = _capture(model, tp, directory)
        elif config.capture_logprobs and config.mode == "strict":
            raise RuntimeError(
                "Qwen3.6 SGLang rollout: strict needs a readback directory for the target-logprob "
                f"capture ({READBACK_ENV})"
            )
        handle = adapter.install_qwen3_5_moe_sglang(
            model,
            mode=config.mode,
            tp=tp,
            server_args=model_runner.server_args,
            allow_untested=config.allow_untested,
            capture=capture,
            shadow=config.shadow,
            engine=engine,
            modules=config.modules,
            linear_backend=getattr(
                getattr(model_runner, "attn_backend", None), "linear_attn_backend", None
            ),
        )
    except Exception as error:
        if report_path is not None:
            refused = {
                "contract": adapter.CONTRACT,
                "mode": config.mode,
                "modules": None if config.modules is None else list(config.modules),
                "tp": tp,
                "refused": str(error),
                "sglang": adapter.sglang_identity(),
                "engine_config": engine,
            }
            report_path.write_text(json.dumps(refused, indent=2) + "\n")
        raise

    def write() -> None:
        if report_path is not None:
            report_path.write_text(json.dumps(handle.report(), indent=2) + "\n")

    def write_or_warn() -> None:
        try:
            write()
        except OSError as error:
            logger.warning("Qwen3.6 SGLang rollout: report not written: %s", error)

    def on_forward() -> None:
        if handle.forwards <= 256 or handle.forwards % 64 == 0:
            (write_or_warn if observing else write)()

    def capturing(hook, *args) -> None:
        if handle.capture_error is not None:
            return
        try:
            hook(*args)
        except Exception as error:
            if not observing or tp > 1:
                raise
            handle.capture_error = f"{type(error).__name__}: {error}"
            logger.warning("target-logprob capture stopped: %s", handle.capture_error)

    if config.capture_logprobs and capture is None:
        handle.overrides.append("target-logprob capture: off (no readback directory for its rows)")
    if capture is not None:
        backbone = model.model
        backbone_forward = backbone.forward

        def captured_backbone(*args, **kwargs):
            out = backbone_forward(*args, **kwargs)
            capturing(capture.on_hidden, out)
            return out

        handle._set(backbone, "forward", captured_backbone)
        sample = model_runner.sample

        def captured_sample(logits_output, forward_batch, *args, **kwargs):
            next_ids = sample(logits_output, forward_batch, *args, **kwargs)
            capturing(capture.on_sample, forward_batch, next_ids, logits_output)
            return next_ids

        handle._set(model_runner, "sample", captured_sample)
        handle.overrides.append("model.model.forward + ModelRunner.sample: target-logprob capture")
    adapter.guard_model_forward(handle, model, on_forward=on_forward)
    handle._set(model_runner, HANDLE, handle)
    write()
    atexit.register(write_or_warn)
    return handle
