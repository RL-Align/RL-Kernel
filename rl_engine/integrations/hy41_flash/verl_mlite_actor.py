# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``verl`` + ``mlite_actor`` actor wiring for Hy4.1-flash (RFC #1408 row 24, I2 native).

Strictly wires Hy4.1-flash to NVIDIA ``verl_mlite.engine.mlite_engine.MegatronLiteEngine``
(``strategy="mlite"``, ``model_name="hy41_flash"``, ``impl="lite"``) and refuses any
fallback to ``rl_engine/integrations/dsv4/verl_engine.py`` or ``deepseek_v4``.

Imports cleanly on CPU-only hosts without ``verl`` or ``megatron.lite`` installed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
    Hy41TrainingIntegrationError,
    audit_frozen_base_and_engram,
    validate_lora_target_names,
)

CONTRACT = "hy41-i2-verl-mlite-actor-v1"
HY41_VERL_STRATEGY = "mlite"
HY41_VERL_BACKEND_MODULE = "verl_mlite.engine.mlite_engine"
HY41_MODEL_NAME = "hy41_flash"
HY41_HF_MODEL_TYPE = "hy_v4_flash"
HY41_IMPL = "lite"

_FORBIDDEN_BACKEND_KEYWORDS = ("dsv4", "deepseek", "rlkernel", "verl_engine")


@dataclass(frozen=True)
class Hy41VerlMliteActorConfig:
    """Validated config for launching a Hy4.1-flash actor on ``verl`` + ``mlite_actor``."""

    hf_model_path: str
    lora_targets: tuple[str, ...]
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    clip_grad: float = 1.0
    total_training_steps: int = 10
    strategy: str = HY41_VERL_STRATEGY
    model_name: str = HY41_MODEL_NAME
    impl: str = HY41_IMPL
    custom_backend_module: str = HY41_VERL_BACKEND_MODULE
    freeze_base_and_engram: bool = True
    dtype: str = "bfloat16"
    seed: int = 42
    deterministic_fp32_boundaries: bool = True
    full_determinism: bool = False
    param_offload: bool = False
    optimizer_offload: bool = False
    tp: int = 1
    ep: int = 1
    pp: int = 1
    cp: int = 1
    n_routed_experts: int | None = None
    recompute: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.strategy != HY41_VERL_STRATEGY:
            raise Hy41TrainingIntegrationError(
                f"Hy4.1-flash I2 requires verl strategy={HY41_VERL_STRATEGY!r}; "
                f"refusing fallback strategy={self.strategy!r}."
            )
        mod_lower = self.custom_backend_module.lower()
        if self.custom_backend_module != HY41_VERL_BACKEND_MODULE or any(
            bad in mod_lower for bad in _FORBIDDEN_BACKEND_KEYWORDS
        ):
            raise Hy41TrainingIntegrationError(
                f"Hy4.1-flash I2 must bind to {HY41_VERL_BACKEND_MODULE!r} and never "
                f"to dsv4/verl_engine; got {self.custom_backend_module!r}."
            )
        if self.model_name != HY41_MODEL_NAME:
            raise Hy41TrainingIntegrationError(
                f"Hy4.1-flash I2 requires model_name={HY41_MODEL_NAME!r}; "
                f"refusing {self.model_name!r}."
            )
        if self.impl != HY41_IMPL:
            raise Hy41TrainingIntegrationError(
                f"Hy4.1-flash I2 requires impl={HY41_IMPL!r}; refusing {self.impl!r}."
            )
        if not self.freeze_base_and_engram:
            raise Hy41TrainingIntegrationError(
                "Hy4.1-flash I2 requires freeze_base_and_engram=True (unmerged LoRA-only P0)."
            )
        if (
            isinstance(self.lora_rank, bool)
            or not isinstance(self.lora_rank, int)
            or self.lora_rank <= 0
            or isinstance(self.lora_alpha, bool)
            or not isinstance(self.lora_alpha, (int, float))
            or not math.isfinite(float(self.lora_alpha))
            or float(self.lora_alpha) <= 0.0
        ):
            raise Hy41TrainingIntegrationError(
                f"Invalid LoRA hyperparameters: rank={self.lora_rank!r}, alpha={self.lora_alpha!r}."
            )
        if (
            isinstance(self.lr, bool)
            or not isinstance(self.lr, (int, float))
            or not math.isfinite(float(self.lr))
            or float(self.lr) <= 0.0
        ):
            raise Hy41TrainingIntegrationError(f"lr must be finite > 0, got {self.lr!r}.")
        if (
            isinstance(self.weight_decay, bool)
            or not isinstance(self.weight_decay, (int, float))
            or not math.isfinite(float(self.weight_decay))
            or float(self.weight_decay) < 0.0
        ):
            raise Hy41TrainingIntegrationError(
                f"weight_decay must be finite >= 0, got {self.weight_decay!r}."
            )
        if (
            isinstance(self.clip_grad, bool)
            or not isinstance(self.clip_grad, (int, float))
            or not math.isfinite(float(self.clip_grad))
            or float(self.clip_grad) < 0.0
        ):
            raise Hy41TrainingIntegrationError(
                f"clip_grad must be finite >= 0, got {self.clip_grad!r}."
            )
        if (
            isinstance(self.total_training_steps, bool)
            or not isinstance(self.total_training_steps, int)
            or self.total_training_steps < 1
        ):
            raise Hy41TrainingIntegrationError(
                f"total_training_steps must be an int >= 1, got {self.total_training_steps!r}."
            )
        if self.dtype not in ("bfloat16", "float32"):
            raise Hy41TrainingIntegrationError(f"Unsupported dtype {self.dtype!r}.")
        if any(x != 1 for x in (self.tp, self.ep, self.pp, self.cp)):
            raise NotImplementedError(
                "Hy4.1-flash I2 native training currently supports tp=ep=pp=cp=1; "
                f"got tp={self.tp}, ep={self.ep}, pp={self.pp}, cp={self.cp}."
            )
        validate_lora_target_names(self.lora_targets, n_routed_experts=self.n_routed_experts)

    def to_verl_mlite_impl_cfg(self) -> dict[str, Any]:
        """Return ``impl_cfg`` forwarded into ``MegatronLiteEngineConfig``."""
        cfg: dict[str, Any] = {
            "use_thd": True,
            "optimizer": "adamw",
            "lora_targets": tuple(self.lora_targets),
            "lora_rank": int(self.lora_rank),
            "lora_alpha": float(self.lora_alpha),
            "freeze_base_and_engram": True,
            "dtype": self.dtype,
            "deterministic": bool(self.deterministic_fp32_boundaries or self.full_determinism),
        }
        if self.recompute:
            cfg["recompute"] = tuple(self.recompute)
        return cfg


_Hy41FlashTextHFConfig: type[Any] | None = None
_Hy41FlashHFConfig: type[Any] | None = None


def _ensure_hf_autoconfig_classes() -> type[Any]:
    """Bind module-scoped VL-aware ``PretrainedConfig`` classes (pickle/Ray-safe)."""
    global _Hy41FlashTextHFConfig, _Hy41FlashHFConfig
    if _Hy41FlashHFConfig is not None:
        return _Hy41FlashHFConfig

    from transformers import PretrainedConfig

    class _Hy41FlashTextHFConfigCls(PretrainedConfig):
        """Module-scoped text sub-config for pickle/Ray-safe ``AutoConfig`` registration."""

        model_type = HY41_HF_MODEL_TYPE

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    _Hy41FlashTextHFConfigCls.__name__ = "_Hy41FlashTextHFConfig"
    _Hy41FlashTextHFConfigCls.__qualname__ = "_Hy41FlashTextHFConfig"
    _Hy41FlashTextHFConfigCls.__module__ = __name__

    class _Hy41FlashHFConfigCls(PretrainedConfig):
        """Module-scoped VL-aware config for pickle/Ray-safe ``AutoConfig`` registration."""

        model_type = HY41_HF_MODEL_TYPE
        sub_configs = {"text_config": _Hy41FlashTextHFConfigCls}

        def __init__(self, text_config: Any = None, **kwargs: Any) -> None:
            if isinstance(text_config, Mapping):
                text_config = _Hy41FlashTextHFConfigCls(**dict(text_config))
            self.text_config = text_config
            super().__init__(**kwargs)

    _Hy41FlashHFConfigCls.__name__ = "_Hy41FlashHFConfig"
    _Hy41FlashHFConfigCls.__qualname__ = "_Hy41FlashHFConfig"
    _Hy41FlashHFConfigCls.__module__ = __name__

    _Hy41FlashTextHFConfig = _Hy41FlashTextHFConfigCls
    _Hy41FlashHFConfig = _Hy41FlashHFConfigCls
    return _Hy41FlashHFConfig


try:
    _ensure_hf_autoconfig_classes()
except ImportError:  # pragma: no cover - CPU-only hosts without transformers
    pass


def register_hy41_hf_autoconfig() -> None:
    """Opt-in register ``hy_v4_flash`` with Transformers ``AutoConfig`` for ``verl``.

    ``verl.workers.config.HFModelConfig`` calls ``AutoConfig.from_pretrained()`` and
    ``GenerationConfig.from_model_config()`` on the checkpoint directory. Registering
    module-scoped VL-aware ``PretrainedConfig`` subclasses under ``hy_v4_flash`` wraps
    nested ``text_config`` mappings as ``PretrainedConfig`` while keeping configs pickleable
    and ``deepcopy``-safe for Ray worker dispatch.
    """
    from transformers import AutoConfig

    cfg_cls = _ensure_hf_autoconfig_classes()
    AutoConfig.register(HY41_HF_MODEL_TYPE, cfg_cls, exist_ok=True)


def assert_dsv4_verl_engine_isolated() -> type[Any]:
    """Verify ``verl`` EngineRegistry binds ``mlite`` to ``MegatronLiteEngine``, not ``dsv4``."""
    from verl_mlite.engine.mlite_engine import EngineRegistry, MegatronLiteEngine

    engines_map = getattr(EngineRegistry, "_engines", None)
    if not isinstance(engines_map, Mapping):
        raise Hy41TrainingIntegrationError(
            "verl EngineRegistry no longer exposes mapping '_engines'; "
            "cannot verify dsv4 engine isolation."
        )
    registered = engines_map.get("language_model", {}).get("mlite", {}).get("cuda")
    if registered is not MegatronLiteEngine:
        raise Hy41TrainingIntegrationError(
            f"Expected verl EngineRegistry['language_model']['mlite']['cuda'] to be "
            f"MegatronLiteEngine, got {registered!r}."
        )
    mod_name = getattr(registered, "__module__", "")
    if "dsv4" in mod_name or "verl_engine" in mod_name:
        raise Hy41TrainingIntegrationError(
            f"Isolation breach: mlite engine resolved to {mod_name!r} instead of verl_mlite."
        )
    return registered


def build_verl_mlite_actor_engine(
    actor_cfg: Hy41VerlMliteActorConfig,
    *,
    initialize: bool = True,
) -> Any:
    """Build (and optionally initialize) a real ``verl`` ``MegatronLiteEngine`` for Hy4.1-flash."""
    ckpt = Path(actor_cfg.hf_model_path)
    if not (ckpt / "config.json").is_file():
        raise Hy41TrainingIntegrationError(
            f"Hy4.1-flash checkpoint directory {str(ckpt)!r} is missing config.json."
        )

    try:
        from rl_engine.integrations.hy41_flash.mlite_registry import (
            is_hy41_mlite_registered,
            register_hy41_mlite_model,
            unregister_hy41_mlite_model,
        )
    except ImportError as exc:
        raise Hy41TrainingIntegrationError(
            "Hy4.1-flash I2 requires the I1 Megatron-Lite protocol (RFC #1408 row 23: "
            "rl_engine.integrations.hy41_flash.mlite_registry)."
        ) from exc

    from verl.trainer.config import CheckpointConfig
    from verl.workers.config import HFModelConfig, OptimizerConfig
    from verl_mlite.engine.config import MegatronLiteEngineConfig

    engine_cls = assert_dsv4_verl_engine_isolated()
    was_registered = is_hy41_mlite_registered()
    register_hy41_mlite_model()
    try:
        register_hy41_hf_autoconfig()

        hf_model_cfg = HFModelConfig(
            path=str(ckpt),
            load_tokenizer=False,
            use_remove_padding=True,
        )
        mlite_engine_cfg = MegatronLiteEngineConfig(
            strategy=actor_cfg.strategy,
            custom_backend_module=actor_cfg.custom_backend_module,
            model_name=actor_cfg.model_name,
            impl=actor_cfg.impl,
            tp=actor_cfg.tp,
            ep=actor_cfg.ep,
            pp=actor_cfg.pp,
            cp=actor_cfg.cp,
            attention_backend_override=None,
            router_aux_loss_coef=0.0,
            load_hf_weights=True,
            param_offload=actor_cfg.param_offload,
            optimizer_offload=actor_cfg.optimizer_offload,
            seed=actor_cfg.seed,
            full_determinism=actor_cfg.full_determinism,
            impl_cfg=actor_cfg.to_verl_mlite_impl_cfg(),
        )
        optim_cfg = OptimizerConfig(
            lr=float(actor_cfg.lr),
            weight_decay=float(actor_cfg.weight_decay),
            clip_grad=float(actor_cfg.clip_grad),
            total_training_steps=int(actor_cfg.total_training_steps),
            lr_warmup_steps=0,
            lr_warmup_steps_ratio=0.0,
        )
        ckpt_cfg = CheckpointConfig()

        engine = engine_cls(
            model_config=hf_model_cfg,
            engine_config=mlite_engine_cfg,
            optimizer_config=optim_cfg,
            checkpoint_config=ckpt_cfg,
        )
        if initialize:
            engine.initialize()
            audit_frozen_base_and_engram(
                engine.module,
                engine.handle._optimizer,
                expected_targets=actor_cfg.lora_targets,
            )
        return engine
    except BaseException:
        if not was_registered:
            unregister_hy41_mlite_model()
        raise


__all__ = [
    "CONTRACT",
    "HY41_HF_MODEL_TYPE",
    "HY41_IMPL",
    "HY41_MODEL_NAME",
    "HY41_VERL_BACKEND_MODULE",
    "HY41_VERL_STRATEGY",
    "Hy41VerlMliteActorConfig",
    "assert_dsv4_verl_engine_isolated",
    "build_verl_mlite_actor_engine",
    "register_hy41_hf_autoconfig",
]
