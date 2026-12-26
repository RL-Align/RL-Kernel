# SPDX-License-Identifier: Apache-2.0
"""QW4-07: Non-invasive ``qwen4_moe`` registration & auto-prepared model setup for verl / VeOmni.

Integrates directly with pinned upstream ``ByteDance-Seed/VeOmni`` (``3336c403``) and
``verl-project/verl`` (``64aef647``):
- Registers a module-level, pickleable ``Qwen4MoeConfig`` class (with class attribute
  ``model_type = "qwen4_moe"`` so Transformers 5.16.1 ``AutoConfig.register("qwen4_moe", ...)``
  succeeds natively without swallowing errors) in BOTH VeOmni's ``MODEL_CONFIG_REGISTRY``
  and ``transformers.AutoConfig`` / ``CONFIG_MAPPING``.
- On config instantiation (``AutoConfig.from_pretrained`` or VeOmni ``build_config``),
  adapts outer ``model_type`` to ``"qwen4_exp"`` on the instance (required by upstream
  ``veomni/models/frozen_ple.py:70``), nested ``text_config.model_type`` to
  ``"qwen4_exp_text"``, and ``vision_config.model_type`` to ``"qwen4_exp_vision"`` while
  preserving ``_qw4_07_source_model_type = "qwen4_moe"`` and ``architectures``.
- Transactionally registers ``qwen4_moe`` in ``MODELING_REGISTRY`` and wraps
  ``MODELING_REGISTRY["qwen4_exp"]`` so ``Qwen4MoeForConditionalGeneration`` resolves to a
  module-level, pickleable auto-preparing subclass of ``Qwen4ExpForConditionalGeneration``.
  If any registry or ``AutoConfig`` check fails, all mutations are rolled back cleanly.
- On model instantiation (via ``build_foundation_model`` / ``from_pretrained`` / ``__init__``),
  automatically runs ``prepare_qwen4_veomni_model(model, bringup_config)`` BEFORE
  parallelization and optimizer creation: freezes exact PLE shard tables
  (``ple.ple_embedding.ngram_embedding.shard_<n>.weight``) with ``requires_grad_(False)``
  AND ``param.grad = None``, and wraps every ``veomni_qsa_attn`` with ``QsaKvFp4FakeQuant``.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, MutableMapping

import torch

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair, Profile
from rl_engine.integrations.qwen4.verl_veomni.kv_fp4 import (
    DEFAULT_KV_RECIPE_ID,
    QsaKvFp4FakeQuant,
    attach_qsa_kv_fp4_hooks_to_model,
    validate_ste_mode,
)
from rl_engine.models.qwen4.spec import (
    LAYER_TYPES,
    MTP_PROFILE,
    OFFICIAL_FINGERPRINT,
    TEXT_SEMANTICS,
    VISION_PROFILE,
)

QWEN4_MOE_MODEL_TYPE = "qwen4_moe"
QWEN4_MOE_TEXT_MODEL_TYPE = "qwen4_moe_text"
QWEN4_MOE_VISION_MODEL_TYPE = "qwen4_moe_vision"
QWEN4_EXP_MODEL_TYPE = "qwen4_exp"
QWEN4_EXP_TEXT_MODEL_TYPE = "qwen4_exp_text"
QWEN4_EXP_VISION_MODEL_TYPE = "qwen4_exp_vision"
QWEN4_EXP_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"
QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
QWEN4_CONFIG_CLASS_NAMES = ("Qwen4MoeConfig", "Qwen4MoeTextConfig")
QWEN4_MODEL_CLASS_NAMES = (QWEN4_MOE_ARCHITECTURE, "Qwen4MoeForCausalLM")

# Exact predicate from upstream ByteDance-Seed/VeOmni veomni/models/frozen_ple.py:13-18.
_PLE_TABLE = re.compile(r"(?:^|\.)ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")

_CONFIG_CLASS_CACHE: dict[type, type] = {}
_AUTO_PREPARE_MODEL_CACHE: dict[tuple[type, VeOmniBringupConfig, bool, bool, str], type] = {}
_AUTO_PREPARE_PREFIX = "Qwen4MoeAutoPrepared_"
_ACTIVE_MOE_ADAPTERS: list[Callable[[str], Any]] = []


class VeOmniBringupError(ValueError):
    """Fail-closed error raised on invalid QW4-07 registration, config, or offload setup."""


@dataclass(frozen=True)
class VeOmniBringupConfig:
    """Validated bringup configuration for Qwen4-35B-A3B Path A (verl + VeOmni)."""

    model_type: str = QWEN4_MOE_MODEL_TYPE
    base_modeling: str = QWEN4_EXP_MODEL_TYPE
    enable_fsdp_offload: bool = False
    ple_frozen: bool = True
    kv_fp4_enabled: bool = True
    kv_recipe_id: str | None = DEFAULT_KV_RECIPE_ID
    kv_ste_mode: str = "identity"
    require_cuda_kv_backend: bool = False
    gdn_state_dtype: str = "float32"
    qsa_indexer_dtype: str = "bfloat16"
    ple_storage_dtype: str = "bfloat16"
    checkpoint_format: str = "bf16"
    rollout_expert_dtype: str = "bfloat16"
    backend: str = "cuda"
    monokernel: str = "disabled"
    ep_size: int = 1
    sp_size: int = 1
    ple_parallel_size: int = 1
    trust_remote_code: bool = True

    def __post_init__(self) -> None:
        if self.model_type not in (QWEN4_MOE_MODEL_TYPE, QWEN4_MOE_TEXT_MODEL_TYPE):
            raise VeOmniBringupError(
                f"model_type must be {QWEN4_MOE_MODEL_TYPE!r} or {QWEN4_MOE_TEXT_MODEL_TYPE!r}, "
                f"got {self.model_type!r}."
            )
        if self.base_modeling != QWEN4_EXP_MODEL_TYPE:
            raise VeOmniBringupError(
                f"Path A bringup targets VeOmni {QWEN4_EXP_MODEL_TYPE!r} modeling, "
                f"got {self.base_modeling!r}."
            )
        if type(self.enable_fsdp_offload) is not bool:
            raise VeOmniBringupError("enable_fsdp_offload must be a boolean.")
        if type(self.ple_frozen) is not bool:
            raise VeOmniBringupError("ple_frozen must be a boolean.")
        if not self.ple_frozen:
            raise VeOmniBringupError(
                "ple_frozen must be True for Qwen4-35B-A3B (frozen layer-2 PLE table contract)."
            )
        if self.enable_fsdp_offload and self.ple_frozen:
            raise VeOmniBringupError(
                "enable_fsdp_offload=True is incompatible with frozen PLE tables on pinned "
                "VeOmni/verl (#923 / verl #8825 / VeOmni #1497): VeOmni's freeze helper rejects "
                "qwen4_moe frozen PLE under FSDP CPU offload. Set enable_fsdp_offload=False."
            )
        if type(self.trust_remote_code) is not bool or not self.trust_remote_code:
            raise VeOmniBringupError(
                "trust_remote_code must be True for Qwen4-35B-A3B tokenizer and config."
            )
        if type(self.kv_fp4_enabled) is not bool:
            raise VeOmniBringupError("kv_fp4_enabled must be a boolean.")
        if type(self.require_cuda_kv_backend) is not bool:
            raise VeOmniBringupError("require_cuda_kv_backend must be a boolean.")
        validate_ste_mode(self.kv_ste_mode)
        if self.kv_fp4_enabled and self.kv_recipe_id is None:
            raise VeOmniBringupError("kv_recipe_id must be set when kv_fp4_enabled=True.")
        if not self.kv_fp4_enabled and self.kv_recipe_id is not None:
            raise VeOmniBringupError("kv_recipe_id must be None when kv_fp4_enabled=False.")
        for field_name in ("ep_size", "sp_size", "ple_parallel_size"):
            val = getattr(self, field_name)
            if type(val) is not int or val < 1:
                raise VeOmniBringupError(f"{field_name} must be a positive int, got {val!r}.")

    def to_endpoint(self, *, weight_sha256: str) -> Endpoint:
        """Build a QW4-05 ``Endpoint`` from this bringup configuration."""
        return Endpoint(
            kv_fp4=self.kv_fp4_enabled,
            kv_recipe_id=self.kv_recipe_id,
            gdn_state_dtype=self.gdn_state_dtype,
            qsa_indexer_dtype=self.qsa_indexer_dtype,
            ple_storage_dtype=self.ple_storage_dtype,
            ple_frozen=self.ple_frozen,
            checkpoint_format=self.checkpoint_format,
            weight_sha256=weight_sha256,
        )

    def resolve_precision_pair(
        self,
        *,
        weight_sha256: str,
        rollout_endpoint: Endpoint | None = None,
        strict: bool = False,
        release: bool = False,
    ) -> PrecisionPair:
        """Resolve and gate this bringup config against QW4-05 precision profiles."""
        train_ep = self.to_endpoint(weight_sha256=weight_sha256)
        rollout_ep = train_ep if rollout_endpoint is None else rollout_endpoint
        pair = PrecisionPair(
            train=train_ep,
            rollout=rollout_ep,
            rollout_expert_dtype=self.rollout_expert_dtype,
            backend=self.backend,
            monokernel=self.monokernel,
        )
        pair.check_gate(strict=strict, release=release)
        return pair

    @property
    def expected_profile(self) -> Profile:
        """Return the expected single-endpoint profile (BF16_KV_FP4 vs BF16_KV_FP4_OFF)."""
        dummy_sha = "0" * 64
        pair = self.resolve_precision_pair(weight_sha256=dummy_sha)
        return pair.profile

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def adapt_qwen4_moe_config_dict(config_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt an official ``qwen4_moe`` config dict to ``qwen4_exp`` for VeOmni/Transformers.

    Translates:
    - Outer ``model_type``: ``"qwen4_moe"`` -> ``"qwen4_exp"``
    - Nested ``text_config.model_type``: ``"qwen4_moe_text"`` / ``"qwen4_moe"``
      -> ``"qwen4_exp_text"``
    - Nested ``vision_config.model_type``: ``"qwen4_moe_vision"`` -> ``"qwen4_exp_vision"``
    Preserves ``architectures`` (e.g. ``["Qwen4MoeForConditionalGeneration"]``) and all
    numerical/structural parameters untouched.
    """
    adapted = copy.deepcopy(dict(config_dict))
    if adapted.get("model_type") == QWEN4_MOE_MODEL_TYPE:
        adapted["model_type"] = QWEN4_EXP_MODEL_TYPE
    elif adapted.get("model_type") == QWEN4_MOE_TEXT_MODEL_TYPE:
        adapted["model_type"] = QWEN4_EXP_TEXT_MODEL_TYPE

    text_cfg = adapted.get("text_config")
    if isinstance(text_cfg, dict):
        if text_cfg.get("model_type") in (QWEN4_MOE_TEXT_MODEL_TYPE, QWEN4_MOE_MODEL_TYPE):
            text_cfg["model_type"] = QWEN4_EXP_TEXT_MODEL_TYPE

    vision_cfg = adapted.get("vision_config")
    if isinstance(vision_cfg, dict):
        if vision_cfg.get("model_type") == QWEN4_MOE_VISION_MODEL_TYPE:
            vision_cfg["model_type"] = QWEN4_EXP_VISION_MODEL_TYPE

    return adapted


class _FallbackQwen4ExpConfig:
    """Minimal PretrainedConfig-compatible fallback when ``transformers`` is not installed."""

    model_type = QWEN4_EXP_MODEL_TYPE

    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)
        if not hasattr(self, "model_type"):
            self.model_type = QWEN4_EXP_MODEL_TYPE

    @classmethod
    def from_dict(cls, config_dict: Mapping[str, Any], **kwargs: Any):
        merged = {**dict(config_dict), **kwargs}
        return cls(**merged)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, **kwargs: Any):
        import json
        from pathlib import Path

        path = Path(pretrained_model_name_or_path)
        cfg_file = path / "config.json" if path.is_dir() else path
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        return cls.from_dict(data, **kwargs)


def _resolve_qwen4_exp_config_base(base_config_cls: type | None = None) -> type:
    """Resolve upstream ``Qwen4ExpConfig`` from ``transformers.CONFIG_MAPPING`` if installed."""
    if base_config_cls is not None:
        return base_config_cls
    try:
        cfg_auto = importlib.import_module("transformers.models.auto.configuration_auto")
        config_mapping = getattr(cfg_auto, "CONFIG_MAPPING", None)
        if config_mapping is not None and QWEN4_EXP_MODEL_TYPE in config_mapping:
            return config_mapping[QWEN4_EXP_MODEL_TYPE]
    except Exception:
        pass
    try:
        transformers_mod = importlib.import_module("transformers")
        pretrained_cfg = getattr(transformers_mod, "PretrainedConfig", None)
        if isinstance(pretrained_cfg, type):
            return pretrained_cfg
    except Exception:
        pass
    return _FallbackQwen4ExpConfig


def _find_defining_class(cls: type, marker_attr: str) -> type:
    """Locate the exact adapter class in ``cls.__mro__`` for safe ``super()`` under subclassing."""
    for base in cls.__mro__:
        if base.__dict__.get(marker_attr):
            return base
    return cls


def _qwen4_moe_config_init(self: Any, **kwargs: Any) -> None:
    defining_cls = _find_defining_class(type(self), "_qw4_07_config_adapter")
    source_model_type = kwargs.get("model_type", QWEN4_MOE_MODEL_TYPE)
    source_archs = tuple(kwargs.get("architectures") or ())
    adapted = adapt_qwen4_moe_config_dict(kwargs)
    super(defining_cls, self).__init__(**adapted)
    # Instance model_type is "qwen4_exp" so VeOmni frozen_ple.py:70 and qwen4_exp dispatch match,
    # while class attribute Qwen4MoeConfig.model_type stays "qwen4_moe" for AutoConfig.register.
    self.model_type = QWEN4_EXP_MODEL_TYPE
    self._qw4_07_source_model_type = source_model_type
    self._qw4_07_source_architectures = source_archs


@classmethod  # type: ignore[misc]
def _qwen4_moe_config_from_dict(cls: type, config_dict: Mapping[str, Any], **kwargs: Any) -> Any:
    defining_cls = _find_defining_class(cls, "_qw4_07_config_adapter")
    source_model_type = config_dict.get("model_type", QWEN4_MOE_MODEL_TYPE)
    source_archs = tuple(config_dict.get("architectures") or ())
    adapted = adapt_qwen4_moe_config_dict(config_dict)
    result = super(defining_cls, cls).from_dict(adapted, **kwargs)
    cfg = result[0] if isinstance(result, tuple) else result
    cfg.model_type = QWEN4_EXP_MODEL_TYPE
    cfg._qw4_07_source_model_type = source_model_type
    cfg._qw4_07_source_architectures = source_archs
    return result


def build_qwen4_moe_config_class(base_config_cls: type | None = None) -> type:
    """Build (and cache) a module-level, pickleable ``Qwen4MoeConfig`` class.

    - Class attribute ``model_type == "qwen4_moe"`` satisfies Transformers 5.16.1
      ``AutoConfig.register("qwen4_moe", Qwen4MoeConfig)``.
    - Instance attribute ``cfg.model_type == "qwen4_exp"`` satisfies VeOmni
      ``frozen_ple.py:70`` and ``MODELING_REGISTRY["qwen4_exp"]`` dispatch.
    - Bound into module globals with proper ``__module__`` / ``__qualname__`` so
      ``pickle.dumps(cls)`` and ``pickle.dumps(instance)`` round-trip cleanly across
      Ray / FSDP worker processes.
    """
    resolved_base = _resolve_qwen4_exp_config_base(base_config_cls)
    if resolved_base in _CONFIG_CLASS_CACHE:
        return _CONFIG_CLASS_CACHE[resolved_base]

    if base_config_cls is None and "Qwen4MoeConfig" not in globals():
        cls_name = "Qwen4MoeConfig"
    else:
        cls_name = f"Qwen4MoeConfig_{resolved_base.__name__}"
    existing = globals().get(cls_name)
    if existing is not None:
        raise VeOmniBringupError(
            f"Refusing to overwrite existing config class {cls_name!r} ({existing!r}) "
            f"for base {resolved_base!r}."
        )
    namespace: dict[str, Any] = {
        "__module__": __name__,
        "__qualname__": cls_name,
        "model_type": QWEN4_MOE_MODEL_TYPE,
        "_qw4_07_config_adapter": True,
        "__init__": _qwen4_moe_config_init,
        "from_dict": _qwen4_moe_config_from_dict,
    }
    config_cls = type(cls_name, (resolved_base,), namespace)
    globals()[cls_name] = config_cls
    _CONFIG_CLASS_CACHE[resolved_base] = config_cls
    return config_cls


# Export a module-level Qwen4MoeConfig symbol immediately for pickle & direct import.
Qwen4MoeConfig = build_qwen4_moe_config_class()


def _check_field(actual: Any, expected: Any, path: str) -> None:
    if type(actual) is not type(expected):
        raise VeOmniBringupError(
            f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}"
        )
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise VeOmniBringupError(f"{path}.{key}: missing")
            _check_field(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise VeOmniBringupError(f"{path}: expected {len(expected)} entries, got {len(actual)}")
        for idx, value in enumerate(expected):
            _check_field(actual[idx], value, f"{path}[{idx}]")
    elif actual != expected:
        raise VeOmniBringupError(f"{path}: expected {expected!r}, got {actual!r}")


@dataclass(frozen=True)
class ValidatedQwen4Architecture:
    """Validated summary of a Qwen4-35B-A3B checkpoint config for VeOmni/verl bringup."""

    model_type: str
    architectures: tuple[str, ...]
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    gdn_layer_ids: tuple[int, ...]
    qsa_layer_ids: tuple[int, ...]
    ple_layer_ids: tuple[int, ...]
    hc_count: int
    hc_lowrank: int
    num_experts: int
    num_experts_per_tok: int
    vocab_size: int
    tie_word_embeddings: bool
    head_dim: int
    rotary_dim: int


def validate_qwen4_architecture_config(
    config: Mapping[str, Any],
    *,
    require_multimodal_wrapper: bool = True,
) -> ValidatedQwen4Architecture:
    """Validate a Qwen4-35B-A3B config dict against ``rl_engine.models.qwen4.spec``."""
    if not isinstance(config, Mapping):
        raise VeOmniBringupError(f"config must be a mapping, got {type(config).__name__}.")

    if "text_config" in config:
        _check_field(config.get("model_type"), QWEN4_MOE_MODEL_TYPE, "config.model_type")
        _check_field(
            config.get("architectures"),
            [QWEN4_MOE_ARCHITECTURE],
            "config.architectures",
        )
        _check_field(config.get("tie_word_embeddings"), False, "config.tie_word_embeddings")
        text_cfg = config["text_config"]
        if not isinstance(text_cfg, Mapping):
            raise VeOmniBringupError("config.text_config must be a mapping.")
        if "vision_config" in config:
            _check_field(config["vision_config"], VISION_PROFILE, "config.vision_config")
        elif require_multimodal_wrapper:
            raise VeOmniBringupError("config.vision_config: missing")
        if "mtp" in text_cfg:
            _check_field(text_cfg["mtp"], MTP_PROFILE, "config.text_config.mtp")
        architectures = tuple(config["architectures"])
        top_model_type = str(config["model_type"])
    else:
        if require_multimodal_wrapper:
            raise VeOmniBringupError(
                "config.text_config: missing (set require_multimodal_wrapper=False "
                "for standalone text_config validation)"
            )
        text_cfg = config
        top_model_type = str(text_cfg.get("model_type", ""))
        if top_model_type not in (QWEN4_MOE_TEXT_MODEL_TYPE, QWEN4_MOE_MODEL_TYPE):
            raise VeOmniBringupError(
                f"text_config.model_type: expected {QWEN4_MOE_TEXT_MODEL_TYPE!r} or "
                f"{QWEN4_MOE_MODEL_TYPE!r}, got {top_model_type!r}"
            )
        architectures = tuple(config.get("architectures", ["Qwen4MoeForCausalLM"]))

    expected_text = dict(OFFICIAL_FINGERPRINT)
    if not require_multimodal_wrapper and top_model_type == QWEN4_MOE_MODEL_TYPE:
        expected_text["model_type"] = QWEN4_MOE_MODEL_TYPE
    _check_field(dict(text_cfg), expected_text, "text_config")

    layer_types = tuple(text_cfg["layer_types"])
    if layer_types != LAYER_TYPES:
        raise VeOmniBringupError(
            "text_config.layer_types does not match official 40-layer schedule"
        )

    gdn_ids = tuple(i for i, t in enumerate(layer_types) if t == "linear_attention")
    qsa_ids = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
    head_dim = int(text_cfg["head_dim"])
    rotary_dim = int(round(head_dim * float(text_cfg["partial_rotary_factor"])))
    if rotary_dim != TEXT_SEMANTICS["rotary_dim"]:
        raise VeOmniBringupError(
            f"Derived rotary_dim={rotary_dim} != expected {TEXT_SEMANTICS['rotary_dim']}"
        )

    return ValidatedQwen4Architecture(
        model_type=top_model_type,
        architectures=architectures,
        num_hidden_layers=int(text_cfg["num_hidden_layers"]),
        layer_types=layer_types,
        gdn_layer_ids=gdn_ids,
        qsa_layer_ids=qsa_ids,
        ple_layer_ids=tuple(int(i) for i in text_cfg["ple_layer_ids"]),
        hc_count=int(text_cfg["hc_count"]),
        hc_lowrank=int(text_cfg["hc_lowrank"]),
        num_experts=int(text_cfg["num_experts"]),
        num_experts_per_tok=int(text_cfg["num_experts_per_tok"]),
        vocab_size=int(text_cfg["vocab_size"]),
        tie_word_embeddings=bool(text_cfg["tie_word_embeddings"]),
        head_dim=head_dim,
        rotary_dim=rotary_dim,
    )


def is_ple_table(param_name: str) -> bool:
    """Return whether ``param_name`` identifies a frozen Qwen4 PLE n-gram shard weight.

    Matches pinned upstream ``veomni/models/frozen_ple.py:is_ple_table`` verbatim so
    trainable PLE layers (``key_proj.weight``, ``value_proj.weight``, ``conv1d.weight``)
    are never matched or frozen.
    """
    return _PLE_TABLE.search(param_name) is not None


is_qwen4_frozen_ple_parameter = is_ple_table


def freeze_qwen4_ple_tables(
    model: torch.nn.Module,
    *,
    require_at_least_one: bool = True,
) -> tuple[str, ...]:
    """Freeze exact Qwen4 PLE shard tables and clear any stale ``.grad`` tensors."""
    frozen_ple: list[str] = []
    for name, param in model.named_parameters():
        if is_ple_table(name):
            param.requires_grad_(False)
            param.grad = None
            frozen_ple.append(name)

    if require_at_least_one and not frozen_ple:
        raise VeOmniBringupError(
            "No frozen PLE shard table parameters matching "
            "'ple.ple_embedding.ngram_embedding.shard_<n>.weight' were found in model."
        )
    return tuple(frozen_ple)


@dataclass(frozen=True)
class PreparedModelReceipt:
    """Applied model-level QW4-07 preparation state (frozen PLE tables + QSA NVFP4 hooks)."""

    frozen_ple_params: tuple[str, ...]
    frozen_ple_param_count: int
    attached_qsa_modules: tuple[str, ...]
    hooked_qsa_layer_count: int
    kv_fp4_enabled: bool
    kv_recipe_id: str | None


def prepare_qwen4_veomni_model(
    model: torch.nn.Module,
    bringup_config: VeOmniBringupConfig,
    *,
    require_ple_tables: bool = True,
    require_qsa_modules: bool = True,
    attn_attr: str = "veomni_qsa_attn",
) -> tuple[PreparedModelReceipt, list[tuple[str, QsaKvFp4FakeQuant]]]:
    """Idempotently freeze PLE shard tables (clearing ``.grad``) and wire QSA NVFP4 hooks."""
    if not isinstance(bringup_config, VeOmniBringupConfig):
        raise VeOmniBringupError("bringup_config must be a VeOmniBringupConfig instance.")

    frozen_ple = freeze_qwen4_ple_tables(model, require_at_least_one=require_ple_tables)
    attached = attach_qsa_kv_fp4_hooks_to_model(
        model,
        kv_fp4_enabled=bringup_config.kv_fp4_enabled,
        kv_recipe_id=bringup_config.kv_recipe_id,
        ste_mode=bringup_config.kv_ste_mode,
        require_cuda_backend=bringup_config.require_cuda_kv_backend,
        attn_attr=attn_attr,
        require_at_least_one=require_qsa_modules,
    )
    receipt = PreparedModelReceipt(
        frozen_ple_params=frozen_ple,
        frozen_ple_param_count=len(frozen_ple),
        attached_qsa_modules=tuple(name for name, _ in attached),
        hooked_qsa_layer_count=len(attached),
        kv_fp4_enabled=bringup_config.kv_fp4_enabled,
        kv_recipe_id=bringup_config.kv_recipe_id,
    )
    model._qw4_07_prepared_receipt = receipt  # type: ignore[attr-defined]
    model._qw4_07_qsa_hooks = tuple(attached)  # type: ignore[attr-defined]
    return receipt, attached


def _auto_prepared_model_init(self: Any, *args: Any, **kwargs: Any) -> None:
    defining_cls = _find_defining_class(type(self), "_qw4_07_auto_prepare")
    super(defining_cls, self).__init__(*args, **kwargs)
    prepare_qwen4_veomni_model(
        self,
        defining_cls._qw4_07_bringup_config,
        require_ple_tables=defining_cls._qw4_07_require_ple_tables,
        require_qsa_modules=defining_cls._qw4_07_require_qsa_modules,
        attn_attr=defining_cls._qw4_07_attn_attr,
    )


@classmethod  # type: ignore[misc]
def _auto_prepared_from_pretrained(cls: type, *args: Any, **kwargs: Any) -> Any:
    defining_cls = _find_defining_class(cls, "_qw4_07_auto_prepare")
    model = super(defining_cls, cls).from_pretrained(*args, **kwargs)
    if isinstance(model, torch.nn.Module):
        prepare_qwen4_veomni_model(
            model,
            defining_cls._qw4_07_bringup_config,
            require_ple_tables=defining_cls._qw4_07_require_ple_tables,
            require_qsa_modules=defining_cls._qw4_07_require_qsa_modules,
            attn_attr=defining_cls._qw4_07_attn_attr,
        )
    return model


def _auto_prepare_config_fingerprint(
    bringup_config: VeOmniBringupConfig,
    require_ple_tables: bool,
    require_qsa_modules: bool,
    attn_attr: str,
) -> str:
    """Compute a deterministic 12-hex fingerprint encoding the exact auto-prepare config."""
    payload = json.dumps(
        {
            "bringup_config": bringup_config.to_dict(),
            "require_ple_tables": require_ple_tables,
            "require_qsa_modules": require_qsa_modules,
            "attn_attr": attn_attr,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _wrap_model_class_with_auto_prepare(
    base_model_cls: type,
    bringup_config: VeOmniBringupConfig,
    *,
    require_ple_tables: bool = True,
    require_qsa_modules: bool = True,
    attn_attr: str = "veomni_qsa_attn",
) -> type:
    """Create (and cache) a module-level, pickleable auto-preparing subclass of ``base_model_cls``.

    Encodes a deterministic ``VeOmniBringupConfig`` + adapter-option fingerprint in the class
    name so distinct configs never collide and cross-process unpickling fails closed if the
    exact matching config has not been registered.
    """
    cache_key = (
        base_model_cls,
        bringup_config,
        require_ple_tables,
        require_qsa_modules,
        attn_attr,
    )
    if cache_key in _AUTO_PREPARE_MODEL_CACHE:
        cached = _AUTO_PREPARE_MODEL_CACHE[cache_key]
        globals().setdefault(cached.__name__, cached)
        return cached

    fp = _auto_prepare_config_fingerprint(
        bringup_config, require_ple_tables, require_qsa_modules, attn_attr
    )
    cls_name = f"{_AUTO_PREPARE_PREFIX}{base_model_cls.__name__}__{fp}"
    existing = globals().get(cls_name)
    if existing is not None:
        raise VeOmniBringupError(
            f"Refusing to overwrite existing auto-prepared model class {cls_name!r}."
        )

    namespace: dict[str, Any] = {
        "__module__": __name__,
        "__qualname__": cls_name,
        "_qw4_07_auto_prepare": True,
        "_qw4_07_bringup_config": bringup_config,
        "_qw4_07_require_ple_tables": require_ple_tables,
        "_qw4_07_require_qsa_modules": require_qsa_modules,
        "_qw4_07_attn_attr": attn_attr,
        "__init__": _auto_prepared_model_init,
    }
    if hasattr(base_model_cls, "from_pretrained"):
        namespace["from_pretrained"] = _auto_prepared_from_pretrained

    wrapped_cls = type(cls_name, (base_model_cls,), namespace)
    globals()[cls_name] = wrapped_cls
    _AUTO_PREPARE_MODEL_CACHE[cache_key] = wrapped_cls
    return wrapped_cls


def _registry_has_key(registry: Any, key: str) -> bool:
    """Safely check membership on VeOmni ``Registry`` without triggering ``__getitem__``."""
    valid_keys = getattr(registry, "valid_keys", None)
    if callable(valid_keys):
        return key in valid_keys()
    return key in registry


def _registry_set(registry: Any, key: str, value: Any) -> None:
    """Register into VeOmni ``Registry`` via ``register(key, value)`` or dict assignment."""
    register_fn = getattr(registry, "register", None)
    if callable(register_fn):
        register_fn(key, value)
    else:
        registry[key] = value


def _snapshot_registry(registry: Any) -> dict[str, Any]:
    """Capture exact prior state of a VeOmni ``Registry`` or plain ``MutableMapping``."""
    if hasattr(registry, "_global_mapping") and hasattr(registry, "_local_mapping"):
        return {
            "kind": "veomni",
            "global": dict(registry._global_mapping),
            "local": dict(registry._local_mapping),
        }
    return {"kind": "mapping", "data": dict(registry)}


def _restore_registry(registry: Any, snapshot: dict[str, Any]) -> None:
    """Restore a registry to its exact pre-transaction snapshot on rollback."""
    if snapshot["kind"] == "veomni":
        registry._global_mapping.clear()
        registry._global_mapping.update(snapshot["global"])
        registry._local_mapping.clear()
        registry._local_mapping.update(snapshot["local"])
    else:
        registry.clear()
        registry.update(snapshot["data"])


def _make_qwen4_moe_modeling_adapter(
    base_modeling_fn: Callable[[str], Any],
    bringup_config: VeOmniBringupConfig,
    *,
    require_ple_tables: bool = True,
    require_qsa_modules: bool = True,
    attn_attr: str = "veomni_qsa_attn",
) -> Callable[[str], Any]:
    """Build a VeOmni ``MODELING_REGISTRY`` factory for ``qwen4_moe`` backed by ``qwen4_exp``."""

    def register_qwen4_moe_modeling(architecture: str) -> Any:
        if architecture in (QWEN4_MOE_ARCHITECTURE, QWEN4_EXP_ARCHITECTURE):
            base_cls = base_modeling_fn(QWEN4_EXP_ARCHITECTURE)
            if isinstance(base_cls, type) and issubclass(base_cls, torch.nn.Module):
                return _wrap_model_class_with_auto_prepare(
                    base_cls,
                    bringup_config,
                    require_ple_tables=require_ple_tables,
                    require_qsa_modules=require_qsa_modules,
                    attn_attr=attn_attr,
                )
            return base_cls
        raise NotImplementedError(
            f"QW4-07 Path A qwen4_moe registration supports {QWEN4_MOE_ARCHITECTURE!r} "
            f"(mapped to {QWEN4_EXP_ARCHITECTURE!r}), got unsupported architecture "
            f"{architecture!r}."
        )

    register_qwen4_moe_modeling._qw4_07_base = base_modeling_fn  # type: ignore[attr-defined]
    register_qwen4_moe_modeling._qw4_07_config = bringup_config  # type: ignore[attr-defined]
    register_qwen4_moe_modeling._qw4_07_adapter_options = (  # type: ignore[attr-defined]
        require_ple_tables,
        require_qsa_modules,
        attn_attr,
    )
    return register_qwen4_moe_modeling


def _make_qwen4_exp_dispatch_wrapper(
    base_modeling_fn: Callable[[str], Any],
    moe_adapter: Callable[[str], Any],
) -> Callable[[str], Any]:
    """Wrap ``MODELING_REGISTRY["qwen4_exp"]`` so adapted ``qwen4_moe`` configs auto-prepare."""

    def dispatch_qwen4_exp_or_moe(architecture: str) -> Any:
        if architecture == QWEN4_MOE_ARCHITECTURE:
            return moe_adapter(architecture)
        return base_modeling_fn(architecture)

    dispatch_qwen4_exp_or_moe._qw4_07_base = base_modeling_fn  # type: ignore[attr-defined]
    dispatch_qwen4_exp_or_moe._qw4_07_moe_adapter = moe_adapter  # type: ignore[attr-defined]
    return dispatch_qwen4_exp_or_moe


def _check_entry_conflict(
    registry: Any,
    key: str,
    entry: Any,
    *,
    registry_name: str,
    adapter_base: Any | None = None,
    adapter_config: VeOmniBringupConfig | None = None,
    adapter_options: tuple[bool, bool, str] | None = None,
) -> bool:
    """Validate whether ``key`` can be registered without mutating ``registry``.

    Returns ``True`` if ``key`` needs to be inserted, ``False`` if already identically registered.
    Raises ``VeOmniBringupError`` on any conflicting existing entry.
    """
    if not _registry_has_key(registry, key):
        return True
    existing = registry[key]
    if existing is entry or existing == entry:
        return False
    if (
        adapter_base is not None
        and getattr(existing, "_qw4_07_base", None) is adapter_base
        and getattr(existing, "_qw4_07_config", None) == adapter_config
        and getattr(existing, "_qw4_07_adapter_options", None) == adapter_options
    ):
        return False
    if getattr(existing, "_qw4_07_config_factory", False) and getattr(
        entry, "_qw4_07_config_factory", False
    ):
        if existing() is entry():
            return False
    raise VeOmniBringupError(
        f"Conflicting existing entry for {key!r} in {registry_name}: "
        f"existing={existing!r}, requested={entry!r}."
    )


def _get_autoconfig_mutable_store(config_mapping: Any) -> MutableMapping[str, Any] | None:
    """Return the backing mutable dict written by ``AutoConfig.register`` (if any)."""
    if config_mapping is None:
        return None
    extra = getattr(config_mapping, "_extra_content", None)
    if isinstance(extra, MutableMapping):
        return extra
    if isinstance(config_mapping, MutableMapping):
        return config_mapping
    return None


def _restore_config_class_cache(
    cache_snap: dict[type, type],
    globals_snap: dict[str, Any],
) -> None:
    """Restore ``_CONFIG_CLASS_CACHE`` and any newly bound ``Qwen4MoeConfig*`` module globals."""
    _CONFIG_CLASS_CACHE.clear()
    _CONFIG_CLASS_CACHE.update(cache_snap)
    for key in list(globals()):
        if key.startswith("Qwen4MoeConfig") and key not in globals_snap:
            del globals()[key]
    globals().update(globals_snap)


def _resolve_transformers_autoconfig_target(
    transformers_auto_config: Any | None = None,
) -> tuple[Any | None, Any | None]:
    """Return ``(auto_config_cls, config_mapping)`` if ``transformers`` is available or injected."""
    if transformers_auto_config is not None:
        mapping = getattr(transformers_auto_config, "_mapping", None)
        if mapping is None:
            mapping = getattr(transformers_auto_config, "CONFIG_MAPPING", None)
        return transformers_auto_config, mapping
    if importlib.util.find_spec("transformers") is None:
        return None, None
    transformers_mod = importlib.import_module("transformers")
    auto_cfg = getattr(transformers_mod, "AutoConfig", None)
    cfg_auto = importlib.import_module("transformers.models.auto.configuration_auto")
    config_mapping = getattr(cfg_auto, "CONFIG_MAPPING", None)
    if auto_cfg is None or config_mapping is None:
        raise VeOmniBringupError(
            "transformers is installed but AutoConfig / CONFIG_MAPPING could not be resolved."
        )
    return auto_cfg, config_mapping


@dataclass(frozen=True)
class RegistrationReceipt:
    """Auditable receipt of ``qwen4_moe`` -> ``qwen4_exp`` registration on VeOmni registries.

    Explicitly separates requested bringup settings from model-level applied state
    (recorded in ``PreparedModelReceipt`` once a model is instantiated).
    """

    target: str
    base_modeling: str
    registered_keys: tuple[str, ...]
    already_registered_keys: tuple[str, ...]
    auto_prepare_installed: bool
    transformers_autoconfig_registered: bool
    enable_fsdp_offload: bool
    ple_frozen_requested: bool
    kv_fp4_requested: bool
    kv_recipe_id: str | None


def register_qwen4_moe_in_veomni(
    bringup_config: VeOmniBringupConfig,
    *,
    modeling_registry: MutableMapping[str, Any] | None = None,
    config_registry: MutableMapping[str, Any] | None = None,
    base_config_cls: type | None = None,
    transformers_auto_config: Any | None = None,
    require_ple_tables: bool = True,
    require_qsa_modules: bool = True,
    attn_attr: str = "veomni_qsa_attn",
) -> RegistrationReceipt:
    """Transactionally register ``qwen4_moe`` config & auto-preparing modeling on VeOmni/verl.

    Validates all conflicts across ``MODELING_REGISTRY``, ``MODEL_CONFIG_REGISTRY``, and
    ``transformers.AutoConfig`` BEFORE mutating any registry, and rolls back all mutations if
    any registration step raises. Never silently swallows ``AutoConfig.register`` errors.
    """
    if not isinstance(bringup_config, VeOmniBringupConfig):
        raise VeOmniBringupError("bringup_config must be a VeOmniBringupConfig instance.")

    if modeling_registry is None:
        try:
            veomni_reg = importlib.import_module("veomni.models.registry")
        except ImportError as exc:
            raise VeOmniBringupError(
                "veomni is not installed; install pinned VeOmni (#1497+) or pass "
                "modeling_registry explicitly for offline verification."
            ) from exc
        modeling_registry = getattr(veomni_reg, "MODELING_REGISTRY", None)
        if modeling_registry is None:
            raise VeOmniBringupError("veomni.models.registry does not expose MODELING_REGISTRY.")
        if config_registry is None:
            config_registry = getattr(veomni_reg, "MODEL_CONFIG_REGISTRY", None)

    if not _registry_has_key(modeling_registry, QWEN4_EXP_MODEL_TYPE):
        raise VeOmniBringupError(
            f"VeOmni MODELING_REGISTRY is missing base entry {QWEN4_EXP_MODEL_TYPE!r}. "
            "Import veomni.models.transformers.qwen4_exp (VeOmni PR #1497+) before "
            "registering qwen4_moe."
        )

    existing_exp_fn = modeling_registry[QWEN4_EXP_MODEL_TYPE]
    if not callable(existing_exp_fn):
        raise VeOmniBringupError(
            f"VeOmni MODELING_REGISTRY[{QWEN4_EXP_MODEL_TYPE!r}] must be callable, "
            f"got {type(existing_exp_fn).__name__}."
        )
    base_modeling_fn = getattr(existing_exp_fn, "_qw4_07_base", existing_exp_fn)

    # --- Phase 1: Pre-validate ALL registries & build ALL entries before any mutation ---
    adapter = _make_qwen4_moe_modeling_adapter(
        base_modeling_fn,
        bringup_config,
        require_ple_tables=require_ple_tables,
        require_qsa_modules=require_qsa_modules,
        attn_attr=attn_attr,
    )
    adapter_options = (require_ple_tables, require_qsa_modules, attn_attr)
    need_modeling_moe = _check_entry_conflict(
        modeling_registry,
        QWEN4_MOE_MODEL_TYPE,
        adapter,
        registry_name="veomni.MODELING_REGISTRY",
        adapter_base=base_modeling_fn,
        adapter_config=bringup_config,
        adapter_options=adapter_options,
    )

    if getattr(existing_exp_fn, "_qw4_07_base", None) is base_modeling_fn:
        existing_moe = getattr(existing_exp_fn, "_qw4_07_moe_adapter", None)
        if (
            getattr(existing_moe, "_qw4_07_config", None) != bringup_config
            or getattr(existing_moe, "_qw4_07_adapter_options", None) != adapter_options
        ):
            raise VeOmniBringupError(
                "Conflicting bringup_config or adapter options already wrapped on "
                "MODELING_REGISTRY['qwen4_exp']."
            )
        need_exp_dispatch = False
    else:
        need_exp_dispatch = True

    config_cache_snap = dict(_CONFIG_CLASS_CACHE)
    config_globals_snap = {k: v for k, v in globals().items() if k.startswith("Qwen4MoeConfig")}
    try:
        qwen4_moe_config_cls = build_qwen4_moe_config_class(base_config_cls=base_config_cls)
        need_config_moe = False

        def _get_qwen4_moe_config_cls() -> type:
            return qwen4_moe_config_cls

        _get_qwen4_moe_config_cls._qw4_07_config_factory = True  # type: ignore[attr-defined]
        if config_registry is not None:
            need_config_moe = _check_entry_conflict(
                config_registry,
                QWEN4_MOE_MODEL_TYPE,
                _get_qwen4_moe_config_cls,
                registry_name="veomni.MODEL_CONFIG_REGISTRY",
            )

        auto_cfg, config_mapping = _resolve_transformers_autoconfig_target(transformers_auto_config)
        need_hf_register = False
        if auto_cfg is not None:
            if config_mapping is not None and QWEN4_MOE_MODEL_TYPE in config_mapping:
                existing_hf = config_mapping[QWEN4_MOE_MODEL_TYPE]
                if existing_hf is not qwen4_moe_config_cls:
                    raise VeOmniBringupError(
                        f"Conflicting existing entry for {QWEN4_MOE_MODEL_TYPE!r} in "
                        f"transformers.CONFIG_MAPPING: existing={existing_hf!r}, "
                        f"requested={qwen4_moe_config_cls!r}."
                    )
            else:
                need_hf_register = True
    except Exception:
        _restore_config_class_cache(config_cache_snap, config_globals_snap)
        raise

    # --- Phase 2: Transactional commit with full rollback on any failure ---
    modeling_snap = _snapshot_registry(modeling_registry)
    config_snap = _snapshot_registry(config_registry) if config_registry is not None else None
    auto_cache_snap = dict(_AUTO_PREPARE_MODEL_CACHE)
    adapters_snap = list(_ACTIVE_MOE_ADAPTERS)
    globals_auto_snap = {k: v for k, v in globals().items() if k.startswith(_AUTO_PREPARE_PREFIX)}
    hf_store = _get_autoconfig_mutable_store(config_mapping)
    hf_key_present = hf_store is not None and QWEN4_MOE_MODEL_TYPE in hf_store
    hf_key_prior = (
        hf_store[QWEN4_MOE_MODEL_TYPE] if hf_key_present and hf_store is not None else None
    )
    registered: list[str] = []
    already: list[str] = []

    try:
        if need_modeling_moe:
            _registry_set(modeling_registry, QWEN4_MOE_MODEL_TYPE, adapter)
            registered.append(f"modeling:{QWEN4_MOE_MODEL_TYPE}")
        else:
            already.append(f"modeling:{QWEN4_MOE_MODEL_TYPE}")

        if need_exp_dispatch:
            _registry_set(
                modeling_registry,
                QWEN4_EXP_MODEL_TYPE,
                _make_qwen4_exp_dispatch_wrapper(base_modeling_fn, adapter),
            )
            registered.append(f"modeling:{QWEN4_EXP_MODEL_TYPE}:moe_dispatch")
        else:
            already.append(f"modeling:{QWEN4_EXP_MODEL_TYPE}:moe_dispatch")

        if config_registry is not None:
            if need_config_moe:
                _registry_set(config_registry, QWEN4_MOE_MODEL_TYPE, _get_qwen4_moe_config_cls)
                registered.append(f"config:{QWEN4_MOE_MODEL_TYPE}")
            else:
                already.append(f"config:{QWEN4_MOE_MODEL_TYPE}")

        # Track active adapter and eagerly pre-bind canonical wrapped model class in module
        # globals BEFORE mutating global transformers AutoConfig, while still rolling back
        # AutoConfig in the except handler below if any subsequent step fails.
        if adapter not in _ACTIVE_MOE_ADAPTERS:
            _ACTIVE_MOE_ADAPTERS.append(adapter)
        try:
            adapter(QWEN4_MOE_ARCHITECTURE)
        except (NotImplementedError, ImportError):
            pass

        hf_registered = False
        if auto_cfg is not None:
            if need_hf_register:
                try:
                    auto_cfg.register(QWEN4_MOE_MODEL_TYPE, qwen4_moe_config_cls)
                except Exception as exc:
                    raise VeOmniBringupError(
                        f"Failed to register {QWEN4_MOE_MODEL_TYPE!r} in "
                        f"transformers.AutoConfig: {exc}"
                    ) from exc
                registered.append(f"autoconfig:{QWEN4_MOE_MODEL_TYPE}")
            else:
                already.append(f"autoconfig:{QWEN4_MOE_MODEL_TYPE}")
            hf_registered = True
    except Exception:
        _restore_registry(modeling_registry, modeling_snap)
        if config_registry is not None and config_snap is not None:
            _restore_registry(config_registry, config_snap)
        _AUTO_PREPARE_MODEL_CACHE.clear()
        _AUTO_PREPARE_MODEL_CACHE.update(auto_cache_snap)
        _ACTIVE_MOE_ADAPTERS.clear()
        _ACTIVE_MOE_ADAPTERS.extend(adapters_snap)
        for key in list(globals()):
            if key.startswith(_AUTO_PREPARE_PREFIX) and key not in globals_auto_snap:
                del globals()[key]
        globals().update(globals_auto_snap)
        _restore_config_class_cache(config_cache_snap, config_globals_snap)
        if hf_store is not None:
            if hf_key_present:
                hf_store[QWEN4_MOE_MODEL_TYPE] = hf_key_prior
            else:
                hf_store.pop(QWEN4_MOE_MODEL_TYPE, None)
        raise

    return RegistrationReceipt(
        target="veomni",
        base_modeling=bringup_config.base_modeling,
        registered_keys=tuple(registered),
        already_registered_keys=tuple(already),
        auto_prepare_installed=True,
        transformers_autoconfig_registered=hf_registered,
        enable_fsdp_offload=bringup_config.enable_fsdp_offload,
        ple_frozen_requested=bringup_config.ple_frozen,
        kv_fp4_requested=bringup_config.kv_fp4_enabled,
        kv_recipe_id=bringup_config.kv_recipe_id,
    )


def register_qwen4_verl_veomni(
    bringup_config: VeOmniBringupConfig,
    *,
    modeling_registry: MutableMapping[str, Any] | None = None,
    config_registry: MutableMapping[str, Any] | None = None,
    base_config_cls: type | None = None,
    transformers_auto_config: Any | None = None,
    require_ple_tables: bool = True,
    require_qsa_modules: bool = True,
    attn_attr: str = "veomni_qsa_attn",
) -> RegistrationReceipt:
    """Register ``qwen4_moe`` for verl's VeOmni backend (via VeOmni + AutoConfig registries)."""
    return register_qwen4_moe_in_veomni(
        bringup_config,
        modeling_registry=modeling_registry,
        config_registry=config_registry,
        base_config_cls=base_config_cls,
        transformers_auto_config=transformers_auto_config,
        require_ple_tables=require_ple_tables,
        require_qsa_modules=require_qsa_modules,
        attn_attr=attn_attr,
    )


def __getattr__(name: str) -> Any:
    """PEP 562 fallback for ``Qwen4MoeAutoPrepared_<Base>__<fp>``; fails closed on mismatch."""
    if name.startswith(_AUTO_PREPARE_PREFIX):
        suffix = name[len(_AUTO_PREPARE_PREFIX) :]
        base_name = suffix.split("__", 1)[0]
        for adapter in reversed(_ACTIVE_MOE_ADAPTERS):
            for arch in (QWEN4_MOE_ARCHITECTURE, base_name):
                try:
                    adapter(arch)
                except (NotImplementedError, ImportError):
                    continue
                if name in globals():
                    return globals()[name]

        raise AttributeError(
            f"Cannot reconstruct {name!r} without a matching registered VeOmniBringupConfig; "
            "call register_qwen4_verl_veomni(...) with the matching config before unpickling."
        )

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
