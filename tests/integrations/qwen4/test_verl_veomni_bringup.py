# SPDX-License-Identifier: Apache-2.0
"""CPU unit & contract tests for QW4-07 (Qwen4-35B-A3B verl/VeOmni bringup)."""

from __future__ import annotations

import copy
import json
import math
import os
import pickle
import subprocess
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from types import ModuleType, SimpleNamespace

import jinja2
import pytest
import torch
import torch.nn as nn

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, Profile
from rl_engine.integrations.qwen4.verl_veomni import (
    DEFAULT_KV_RECIPE_ID,
    DEFAULT_REASONING_EFFORT,
    GROUP_SIZE,
    QWEN4_EXP_ARCHITECTURE,
    QWEN4_EXP_MODEL_TYPE,
    QWEN4_EXP_TEXT_MODEL_TYPE,
    QWEN4_EXP_VISION_MODEL_TYPE,
    QWEN4_MOE_ARCHITECTURE,
    QWEN4_MOE_MODEL_TYPE,
    REQUIRED_STAGE,
    VALID_REASONING_EFFORTS,
    ChatTemplateOptions,
    QsaKvFp4FakeQuant,
    Qwen4MoeConfig,
    ReducedQwen4Config,
    TemplateParityError,
    VeOmniBringupConfig,
    VeOmniBringupError,
    adapt_qwen4_moe_config_dict,
    apply_qsa_kv_fake_quant,
    attach_qsa_kv_fp4_hook,
    attach_qsa_kv_fp4_hooks_to_model,
    hash_e4m3_scales,
    is_ple_table,
    is_qwen4_frozen_ple_parameter,
    nvfp4_kv_dequantize_reference,
    nvfp4_kv_fake_quant_with_scales,
    nvfp4_kv_quantize_reference,
    preflight_cuda_veomni_environment,
    prepare_qwen4_veomni_model,
    register_qwen4_moe_in_veomni,
    register_qwen4_verl_veomni,
    render_qwen4_chat_prompt,
    run_minimal_bringup_smoke,
    tokenize_qwen4_messages,
    validate_packed_and_scales,
    validate_qwen4_architecture_config,
    validate_qwen4_tokenizer_config,
    verify_actor_rollout_template_parity,
    verify_template_string_parity,
)
from rl_engine.integrations.qwen4.verl_veomni.kv_fp4 import _resolve_qw4_21_ops

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "models" / "qwen4" / "fixtures"
DUMMY_WEIGHT_SHA = "a" * 64


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _cfg_field(obj, key: str):
    """Read a field from either a typed config object (non-subscriptable) or a Mapping."""
    if isinstance(obj, Mapping):
        return obj[key]
    return getattr(obj, key)


class _TypedSubConfig:
    """Non-subscriptable typed subconfig mirroring Qwen4ExpTextConfig / Qwen4ExpVisionConfig."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _TypedQwen4ExpConfig:
    """Non-subscriptable typed config mirroring Transformers 5.16.1 Qwen4ExpConfig."""

    model_type = QWEN4_EXP_MODEL_TYPE

    def __init__(self, **kwargs):
        text_cfg = kwargs.pop("text_config", None)
        vision_cfg = kwargs.pop("vision_config", None)
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.text_config = (
            _TypedSubConfig(**text_cfg) if isinstance(text_cfg, Mapping) else text_cfg
        )
        self.vision_config = (
            _TypedSubConfig(**vision_cfg) if isinstance(vision_cfg, Mapping) else vision_cfg
        )

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return cls(**{**dict(config_dict), **kwargs})

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        path = Path(pretrained_model_name_or_path)
        cfg_file = path / "config.json" if path.is_dir() else path
        return cls.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")), **kwargs)


class _StrictTransformersAutoConfig:
    """Mirrors Transformers 5.16.1 AutoConfig.register model_type enforcement."""

    def __init__(self) -> None:
        self._mapping: dict[str, type] = {QWEN4_EXP_MODEL_TYPE: _TypedQwen4ExpConfig}

    def register(self, model_type: str, config_cls: type) -> None:
        if getattr(config_cls, "model_type", None) != model_type:
            raise ValueError(
                f"The config you are passing has a `model_type` attribute that is not consistent "
                f"with the key you passed ({getattr(config_cls, 'model_type', None)} != "
                f"{model_type})."
            )
        self._mapping[model_type] = config_cls

    def from_pretrained(self, config_path, **kwargs):
        path = Path(config_path)
        cfg_file = path / "config.json" if path.is_dir() else path
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        model_type = data.get("model_type")
        if model_type not in self._mapping:
            raise ValueError(f"Transformers does not recognize this architecture: {model_type}")
        return self._mapping[model_type].from_pretrained(config_path, **kwargs)


# ---------------------------------------------------------------------------
# Faithful upstream VeOmni Registry mock (matches veomni/utils/registry.py)
# ---------------------------------------------------------------------------


class _UpstreamVeOmniRegistry(MutableMapping):
    """Exact behavioral mirror of ``ByteDance-Seed/VeOmni`` ``veomni.utils.registry.Registry``."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._local_mapping: dict = {}
        self._global_mapping: dict = {}

    def __getitem__(self, key):
        if key not in self.valid_keys():
            raise ValueError(
                f"Unknown {self._name} name: {key}. No {self._name} registered for this source."
            )
        if key in self._local_mapping:
            return self._local_mapping[key]
        return self._global_mapping[key]

    def __setitem__(self, key, value):
        self._local_mapping[key] = value

    def __delitem__(self, key):
        del self._local_mapping[key]

    def __iter__(self):
        return iter({**self._global_mapping, **self._local_mapping})

    def __len__(self):
        return len(self._global_mapping.keys() | self._local_mapping.keys())

    def register(self, key: str, cls_or_func=None):
        if cls_or_func is not None:
            self._global_mapping[key] = cls_or_func
            return cls_or_func

        def decorator(fn):
            if key in self._global_mapping:
                raise ValueError(
                    f"{self._name} for '{key}' is already registered. "
                    f"Cannot register duplicate {self._name}."
                )
            self._global_mapping[key] = fn
            return fn

        return decorator

    def valid_keys(self) -> list[str]:
        return list(self.keys())


class _FaithfulQwen4ExpTextAttention(nn.Module):
    """Mirrors pinned VeOmni ``Qwen4ExpTextAttention.forward`` (lines 1221-1271)."""

    def __init__(self, hidden: int = 32, heads: int = 2, kv_heads: int = 2, head_dim: int = 32):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)
        self.q_norm = nn.LayerNorm(head_dim, elementwise_affine=False)
        self.k_norm = nn.LayerNorm(head_dim, elementwise_affine=False)
        self.seen_k: torch.Tensor | None = None
        self.seen_v: torch.Tensor | None = None
        self.veomni_qsa_attn = self._qsa_attn

    def _qsa_attn(
        self,
        query_states,
        key_states,
        value_states,
        selection,
        *,
        scaling=None,
        dropout=0.0,
        attention_mask=None,
    ):
        del selection, dropout, attention_mask
        self.seen_k = key_states.detach().clone()
        self.seen_v = value_states.detach().clone()
        scale = self.scaling if scaling is None else scaling
        scores = torch.matmul(query_states.float(), key_states.float().transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1).to(query_states.dtype)
        return torch.matmul(weights, value_states), weights

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.heads, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.kv_heads, self.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_out, _ = self.veomni_qsa_attn(q, k, v, None, scaling=self.scaling, dropout=0.0)
        return self.o_proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, -1))


class _FaithfulQwen4ExpModel(nn.Module):
    """Minimal model matching upstream VeOmni Qwen4-Exp PLE table + QSA attention layout."""

    def __init__(self, config=None, hidden: int = 32):
        super().__init__()
        self.config = config
        self.qsa = _FaithfulQwen4ExpTextAttention(hidden=hidden)
        self.ple = nn.Module()
        self.ple.ple_embedding = nn.Module()
        self.ple.ple_embedding.ngram_embedding = nn.ModuleDict(
            {"shard_0": nn.Embedding(16, hidden)}
        )
        self.ple.key_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.qsa(hidden_states)


# ---------------------------------------------------------------------------
# Pillar 1: qwen4_moe config + auto-prepare modeling registration, PLE, gating
# ---------------------------------------------------------------------------


def test_register_qwen4_verl_veomni_empty_config_registry_and_auto_prepare():
    """End-to-end test mirroring real upstream VeOmni + verl build_foundation_model flow.

    - MODEL_CONFIG_REGISTRY starts EMPTY (no 'qwen4_exp' entry, matching upstream VeOmni).
    - Official tests/models/qwen4/fixtures/config.json is loaded via MODEL_CONFIG_REGISTRY.
    - Instantiating the resolved model class automatically freezes PLE shard tables AND wires
      QSA NVFP4 K/V fake-quant WITHOUT any manual attach_qsa_kv_fp4_hook or prepare call!
    """
    modeling_reg = _UpstreamVeOmniRegistry("Modeling")
    config_reg = _UpstreamVeOmniRegistry("ModelConfig")  # Empty, just like upstream VeOmni!

    @modeling_reg.register(QWEN4_EXP_MODEL_TYPE)
    def _register_qwen4_exp_modeling(architecture: str):
        if architecture != QWEN4_EXP_ARCHITECTURE:
            raise NotImplementedError(
                "The initial Qwen4-Exp integration supports only "
                "Qwen4ExpForConditionalGeneration for VLM SFT."
            )
        return _FaithfulQwen4ExpModel

    with pytest.raises(ValueError, match="Unknown Modeling name: qwen4_moe"):
        _ = modeling_reg[QWEN4_MOE_MODEL_TYPE]

    cfg = VeOmniBringupConfig(enable_fsdp_offload=False, ple_frozen=True, kv_fp4_enabled=True)
    receipt = register_qwen4_verl_veomni(
        cfg, modeling_registry=modeling_reg, config_registry=config_reg
    )
    assert receipt.target == "veomni"
    assert receipt.auto_prepare_installed is True
    assert receipt.kv_fp4_requested is True
    assert receipt.ple_frozen_requested is True
    assert "modeling:qwen4_moe" in receipt.registered_keys
    assert "modeling:qwen4_exp:moe_dispatch" in receipt.registered_keys
    assert "config:qwen4_moe" in receipt.registered_keys
    assert receipt.already_registered_keys == ()

    # 1. Load official fixture config.json via MODEL_CONFIG_REGISTRY['qwen4_moe']().
    config_cls = config_reg[QWEN4_MOE_MODEL_TYPE]()
    assert config_cls.model_type == QWEN4_MOE_MODEL_TYPE
    loaded_cfg = config_cls.from_pretrained(FIXTURES_DIR)
    assert loaded_cfg.model_type == QWEN4_EXP_MODEL_TYPE
    assert _cfg_field(loaded_cfg.text_config, "model_type") == QWEN4_EXP_TEXT_MODEL_TYPE
    assert _cfg_field(loaded_cfg.text_config, "num_hidden_layers") == 40
    assert len(_cfg_field(loaded_cfg.text_config, "layer_types")) == 40
    assert _cfg_field(loaded_cfg.text_config, "ple_layer_ids") == [2]
    assert _cfg_field(loaded_cfg.vision_config, "model_type") == QWEN4_EXP_VISION_MODEL_TYPE
    assert loaded_cfg.architectures == [QWEN4_MOE_ARCHITECTURE]
    assert loaded_cfg._qw4_07_source_model_type == QWEN4_MOE_MODEL_TYPE

    # 2. Resolve model class via VeOmni get_model_class path: MODELING_REGISTRY[model_type](arch).
    resolved_cls = modeling_reg[loaded_cfg.model_type](loaded_cfg.architectures[0])
    assert issubclass(resolved_cls, _FaithfulQwen4ExpModel)

    # Unsupported standalone text architecture still fails closed.
    with pytest.raises(NotImplementedError, match="Qwen4MoeForCausalLM"):
        modeling_reg[QWEN4_MOE_MODEL_TYPE]("Qwen4MoeForCausalLM")

    # 3. Instantiate WITHOUT any manual hook/prepare call -> auto-prepares QSA FP4 + frozen PLE!
    torch.manual_seed(77)
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    baseline_model = _FaithfulQwen4ExpModel(config=loaded_cfg).to(torch.bfloat16)
    auto_model = resolved_cls(config=loaded_cfg).to(torch.bfloat16)
    auto_model.load_state_dict(baseline_model.state_dict())

    prep = auto_model._qw4_07_prepared_receipt
    assert prep.hooked_qsa_layer_count == 1
    assert prep.frozen_ple_param_count == 1
    assert prep.frozen_ple_params == ("ple.ple_embedding.ngram_embedding.shard_0.weight",)
    assert auto_model.ple.ple_embedding.ngram_embedding["shard_0"].weight.requires_grad is False
    assert auto_model.ple.key_proj.weight.requires_grad is True

    # Very first forward must quantize K/V and populate provenance automatically.
    out_base = baseline_model(x)
    out_auto = auto_model(x)
    hook = auto_model.qsa.kv_fp4_fake_quant
    assert hook.call_count == 1
    assert hook.last_provenance is not None
    assert hook.last_provenance.profile == Profile.BF16_KV_FP4.value
    assert hook.last_provenance.kv_fp4_scale_hash is not None
    assert not torch.equal(out_auto, out_base)

    # STE gradients must flow through K and V projections automatically.
    out_auto.float().sum().backward()
    assert auto_model.qsa.k_proj.weight.grad is not None
    assert auto_model.qsa.v_proj.weight.grad is not None
    assert auto_model.qsa.k_proj.weight.grad.abs().sum().item() > 0.0
    assert auto_model.qsa.v_proj.weight.grad.abs().sum().item() > 0.0

    # 4. Second registration call is strictly idempotent.
    receipt_2 = register_qwen4_verl_veomni(
        cfg, modeling_registry=modeling_reg, config_registry=config_reg
    )
    assert receipt_2.registered_keys == ()
    assert receipt_2.already_registered_keys == receipt.registered_keys


def test_autoconfig_registration_typed_subconfigs_and_pickle_roundtrip():
    """Regressions for Round-3 #1 (AutoConfig), #3 (pickle), and #4 (typed subconfigs)."""
    modeling_reg = _UpstreamVeOmniRegistry("Modeling")
    config_reg = _UpstreamVeOmniRegistry("ModelConfig")
    strict_auto_cfg = _StrictTransformersAutoConfig()

    @modeling_reg.register(QWEN4_EXP_MODEL_TYPE)
    def _register_exp(architecture: str):
        if architecture != QWEN4_EXP_ARCHITECTURE:
            raise NotImplementedError(architecture)
        return _FaithfulQwen4ExpModel

    cfg = VeOmniBringupConfig()
    receipt = register_qwen4_verl_veomni(
        cfg,
        modeling_registry=modeling_reg,
        config_registry=config_reg,
        base_config_cls=_TypedQwen4ExpConfig,
        transformers_auto_config=strict_auto_cfg,
    )
    assert receipt.transformers_autoconfig_registered is True
    assert "autoconfig:qwen4_moe" in receipt.registered_keys

    # 1. Direct AutoConfig.from_pretrained (verl HFModelConfig entry point) succeeds.
    loaded = strict_auto_cfg.from_pretrained(FIXTURES_DIR)
    assert loaded.model_type == QWEN4_EXP_MODEL_TYPE
    assert loaded._qw4_07_source_model_type == QWEN4_MOE_MODEL_TYPE
    assert isinstance(loaded.text_config, _TypedSubConfig)
    assert isinstance(loaded.vision_config, _TypedSubConfig)
    assert loaded.text_config.model_type == QWEN4_EXP_TEXT_MODEL_TYPE
    assert loaded.text_config.num_hidden_layers == 40
    assert len(loaded.text_config.layer_types) == 40
    assert loaded.text_config.ple_layer_ids == [2]
    assert loaded.vision_config.model_type == QWEN4_EXP_VISION_MODEL_TYPE

    # 2. Multiple-inheritance VeOmniPretrainedConfig-style subclass does not recurse.
    class _VeOmniMixin:
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.ops_implementation = {}

    cfg_cls = config_reg[QWEN4_MOE_MODEL_TYPE]()
    veomni_sub = type("VeOmniQwen4MoeConfig", (_VeOmniMixin, cfg_cls), {})
    loaded_veomni = veomni_sub.from_pretrained(FIXTURES_DIR)
    assert loaded_veomni.model_type == QWEN4_EXP_MODEL_TYPE
    assert loaded_veomni.ops_implementation == {}

    # 3. Pickle round-trip of default Qwen4MoeConfig, typed config cls, instance, and auto model.
    assert pickle.loads(pickle.dumps(Qwen4MoeConfig)) is Qwen4MoeConfig
    assert pickle.loads(pickle.dumps(cfg_cls)) is cfg_cls
    restored_cfg = pickle.loads(pickle.dumps(loaded))
    assert restored_cfg.model_type == QWEN4_EXP_MODEL_TYPE
    assert restored_cfg.text_config.ple_layer_ids == [2]

    auto_model_cls = modeling_reg[loaded.model_type](loaded.architectures[0])
    assert pickle.loads(pickle.dumps(auto_model_cls)) is auto_model_cls


def test_registration_is_transactional_and_rolls_back_on_conflict_or_autoconfig_error():
    """Regression for Round-3 #2: failed registration leaves zero partial side effects."""
    modeling_reg = _UpstreamVeOmniRegistry("Modeling")
    config_reg = _UpstreamVeOmniRegistry("ModelConfig")

    def _orig_exp(architecture: str):
        return _FaithfulQwen4ExpModel

    modeling_reg.register(QWEN4_EXP_MODEL_TYPE, _orig_exp)
    # Pre-populate a conflicting qwen4_moe entry in config_registry.
    config_reg.register(QWEN4_MOE_MODEL_TYPE, lambda: object)

    with pytest.raises(VeOmniBringupError, match="Conflicting existing entry"):
        register_qwen4_verl_veomni(
            VeOmniBringupConfig(),
            modeling_registry=modeling_reg,
            config_registry=config_reg,
        )

    # modeling_registry must be completely untouched!
    assert QWEN4_MOE_MODEL_TYPE not in modeling_reg.valid_keys()
    assert modeling_reg[QWEN4_EXP_MODEL_TYPE] is _orig_exp

    # Also verify rollback when AutoConfig.register raises an error (never swallowed!).
    clean_config_reg = _UpstreamVeOmniRegistry("ModelConfig")

    class _FailingAutoConfig:
        _mapping: dict = {}

        def register(self, key, cls):
            raise RuntimeError("simulated transformers registration failure")

    with pytest.raises(VeOmniBringupError, match="simulated transformers registration failure"):
        register_qwen4_verl_veomni(
            VeOmniBringupConfig(),
            modeling_registry=modeling_reg,
            config_registry=clean_config_reg,
            transformers_auto_config=_FailingAutoConfig(),
        )

    assert QWEN4_MOE_MODEL_TYPE not in modeling_reg.valid_keys()
    assert modeling_reg[QWEN4_EXP_MODEL_TYPE] is _orig_exp
    assert QWEN4_MOE_MODEL_TYPE not in clean_config_reg.valid_keys()


def test_rollback_restores_all_seven_states_on_eager_wrap_failure(monkeypatch):
    """Regression for Round-5 P1: mirrors independent_rollback.py across all 7 global states."""
    from rl_engine.integrations.qwen4.verl_veomni import registration as reg_mod

    class _FreshBaseConfig(_TypedQwen4ExpConfig):
        pass

    class _ExtraContentMapping:
        def __init__(self, unrelated_sentinel: object) -> None:
            self._extra_content: dict[str, object] = {"unrelated_model": unrelated_sentinel}

        def __contains__(self, key: str) -> bool:
            return key in self._extra_content

        def __getitem__(self, key: str):
            return self._extra_content[key]

    class _ExtraContentAutoConfig:
        def __init__(self, sentinel: object) -> None:
            self._mapping = _ExtraContentMapping(sentinel)

        def register(self, key: str, config_cls: type) -> None:
            if getattr(config_cls, "model_type", None) != key:
                raise ValueError("model_type mismatch")
            self._mapping._extra_content[key] = config_cls

    sentinel = object()
    modeling_reg = _UpstreamVeOmniRegistry("Modeling")
    config_reg = _UpstreamVeOmniRegistry("ModelConfig")
    auto_cfg = _ExtraContentAutoConfig(sentinel)

    def _orig_exp(architecture: str):
        if architecture != QWEN4_EXP_ARCHITECTURE:
            raise NotImplementedError(architecture)
        return _FaithfulQwen4ExpModel

    modeling_reg.register(QWEN4_EXP_MODEL_TYPE, _orig_exp)

    def _snap():
        return {
            "modeling_registry": reg_mod._snapshot_registry(modeling_reg),
            "config_registry": reg_mod._snapshot_registry(config_reg),
            "auto_model_cache": dict(reg_mod._AUTO_PREPARE_MODEL_CACHE),
            "active_adapters": list(reg_mod._ACTIVE_MOE_ADAPTERS),
            "wrapper_globals": {
                k: v for k, v in vars(reg_mod).items() if k.startswith(reg_mod._AUTO_PREPARE_PREFIX)
            },
            "hf_autoconfig_registry": dict(auto_cfg._mapping._extra_content),
            "config_class_cache": dict(reg_mod._CONFIG_CLASS_CACHE),
        }

    before = _snap()
    orig_wrap = reg_mod._wrap_model_class_with_auto_prepare

    def _fail_after_wrap(*args, **kwargs):
        cls = orig_wrap(*args, **kwargs)
        assert cls.__name__ in vars(reg_mod)
        raise RuntimeError("injected failure after eager wrapper mutation")

    monkeypatch.setattr(reg_mod, "_wrap_model_class_with_auto_prepare", _fail_after_wrap)
    with pytest.raises(RuntimeError, match="injected failure after eager wrapper mutation"):
        register_qwen4_verl_veomni(
            VeOmniBringupConfig(),
            modeling_registry=modeling_reg,
            config_registry=config_reg,
            base_config_cls=_FreshBaseConfig,
            transformers_auto_config=auto_cfg,
        )

    after = _snap()
    assert after == before
    assert auto_cfg._mapping._extra_content["unrelated_model"] is sentinel

    # Retry without fault injection succeeds cleanly.
    monkeypatch.setattr(reg_mod, "_wrap_model_class_with_auto_prepare", orig_wrap)
    receipt = register_qwen4_verl_veomni(
        VeOmniBringupConfig(),
        modeling_registry=modeling_reg,
        config_registry=config_reg,
        base_config_cls=_FreshBaseConfig,
        transformers_auto_config=auto_cfg,
    )
    assert receipt.transformers_autoconfig_registered is True
    assert QWEN4_MOE_MODEL_TYPE in auto_cfg._mapping._extra_content
    assert auto_cfg._mapping._extra_content["unrelated_model"] is sentinel


def test_rollback_restores_autoconfig_extra_content_after_register_write():
    """Regression for Round-5 P1: exception AFTER AutoConfig writes qwen4_moe rolls back cleanly."""
    sentinel = object()

    class _ExtraContentStore:
        def __init__(self, initial: dict[str, object]) -> None:
            self._extra_content = dict(initial)

        def __contains__(self, key: str) -> bool:
            return key in self._extra_content

        def __getitem__(self, key: str):
            return self._extra_content[key]

    class _WriteThenFailAutoConfig:
        def __init__(self, initial: dict[str, object]) -> None:
            self._mapping = _ExtraContentStore(initial)

        def register(self, key: str, config_cls: type) -> None:
            self._mapping._extra_content[key] = config_cls
            raise RuntimeError("post-write failure inside AutoConfig.register")

    # Case A: qwen4_moe was absent before -> must be popped on rollback; unrelated key preserved.
    modeling_reg = _UpstreamVeOmniRegistry("Modeling")
    config_reg = _UpstreamVeOmniRegistry("ModelConfig")
    modeling_reg.register(QWEN4_EXP_MODEL_TYPE, lambda arch: _FaithfulQwen4ExpModel)
    auto_cfg_a = _WriteThenFailAutoConfig({"unrelated_model": sentinel})

    with pytest.raises(VeOmniBringupError, match="post-write failure"):
        register_qwen4_verl_veomni(
            VeOmniBringupConfig(),
            modeling_registry=modeling_reg,
            config_registry=config_reg,
            transformers_auto_config=auto_cfg_a,
        )
    assert QWEN4_MOE_MODEL_TYPE not in auto_cfg_a._mapping._extra_content
    assert auto_cfg_a._mapping._extra_content["unrelated_model"] is sentinel

    # Case B: qwen4_moe already existed -> Phase-2 failure rolls back while preserving prior entry.
    from rl_engine.integrations.qwen4.verl_veomni import registration as reg_mod

    existing_cfg_cls = Qwen4MoeConfig
    auto_cfg_b = _WriteThenFailAutoConfig(
        {"unrelated_model": sentinel, QWEN4_MOE_MODEL_TYPE: existing_cfg_cls}
    )
    modeling_reg_b = _UpstreamVeOmniRegistry("Modeling")
    config_reg_b = _UpstreamVeOmniRegistry("ModelConfig")
    modeling_reg_b.register(QWEN4_EXP_MODEL_TYPE, lambda arch: _FaithfulQwen4ExpModel)

    orig_wrap = reg_mod._wrap_model_class_with_auto_prepare

    def _phase2_fail(*args, **kwargs):
        orig_wrap(*args, **kwargs)
        raise RuntimeError("injected Phase-2 failure with existing AutoConfig entry")

    reg_mod._wrap_model_class_with_auto_prepare = _phase2_fail
    try:
        with pytest.raises(RuntimeError, match="injected Phase-2 failure"):
            register_qwen4_verl_veomni(
                VeOmniBringupConfig(),
                modeling_registry=modeling_reg_b,
                config_registry=config_reg_b,
                transformers_auto_config=auto_cfg_b,
            )
    finally:
        reg_mod._wrap_model_class_with_auto_prepare = orig_wrap

    assert auto_cfg_b._mapping._extra_content[QWEN4_MOE_MODEL_TYPE] is existing_cfg_cls
    assert auto_cfg_b._mapping._extra_content["unrelated_model"] is sentinel
    assert QWEN4_MOE_MODEL_TYPE not in modeling_reg_b.valid_keys()
    assert QWEN4_MOE_MODEL_TYPE not in config_reg_b.valid_keys()


def test_build_qwen4_moe_config_class_does_not_overwrite_module_global(monkeypatch):
    """Regression for OCR High #3: late base resolution never overwrites Qwen4MoeConfig."""
    from rl_engine.integrations.qwen4.verl_veomni import registration as reg_mod

    class _LateResolvedQwen4ExpConfig(_TypedQwen4ExpConfig):
        pass

    orig_global = reg_mod.Qwen4MoeConfig
    monkeypatch.setattr(
        reg_mod, "_resolve_qwen4_exp_config_base", lambda base=None: _LateResolvedQwen4ExpConfig
    )
    late_cls = reg_mod.build_qwen4_moe_config_class()
    assert late_cls is not orig_global
    assert late_cls.__name__ == "Qwen4MoeConfig__LateResolvedQwen4ExpConfig"
    assert late_cls.model_type == QWEN4_MOE_MODEL_TYPE
    assert reg_mod.Qwen4MoeConfig is orig_global
    assert pickle.loads(pickle.dumps(late_cls)) is late_cls
    assert pickle.loads(pickle.dumps(orig_global)) is orig_global


def test_cross_process_fresh_unpickle_non_default_config_and_mismatch_fail_closed(tmp_path):
    """Regression for OCR High #4: cross-process unpickle preserves non-default bringup config."""
    pkl_path = tmp_path / "non_default_wrapped_cls.pkl"
    repo_root = str(Path(__file__).resolve().parents[3])
    env = {**os.environ, "PYTHONPATH": repo_root}

    writer_code = f"""
import pickle
from rl_engine.integrations.qwen4.verl_veomni import (
    QWEN4_EXP_ARCHITECTURE,
    QWEN4_EXP_MODEL_TYPE,
    QWEN4_MOE_ARCHITECTURE,
    QWEN4_MOE_MODEL_TYPE,
    VeOmniBringupConfig,
    register_qwen4_moe_in_veomni,
)
from tests.integrations.qwen4.test_verl_veomni_bringup import (
    _FaithfulQwen4ExpModel,
    _UpstreamVeOmniRegistry,
)

def _factory(arch):
    if arch != QWEN4_EXP_ARCHITECTURE:
        raise NotImplementedError(arch)
    return _FaithfulQwen4ExpModel

cfg = VeOmniBringupConfig(kv_fp4_enabled=False, kv_recipe_id=None, kv_ste_mode="clamped")
reg = _UpstreamVeOmniRegistry("Modeling")
reg.register(QWEN4_EXP_MODEL_TYPE, _factory)
register_qwen4_moe_in_veomni(cfg, modeling_registry=reg)
wrapped_cls = reg[QWEN4_MOE_MODEL_TYPE](QWEN4_MOE_ARCHITECTURE)
with open({str(pkl_path)!r}, "wb") as f:
    pickle.dump(wrapped_cls, f)
"""

    reader_match_code = f"""
import pickle
from rl_engine.integrations.qwen4.verl_veomni import (
    QWEN4_EXP_ARCHITECTURE,
    QWEN4_EXP_MODEL_TYPE,
    QWEN4_MOE_ARCHITECTURE,
    QWEN4_MOE_MODEL_TYPE,
    VeOmniBringupConfig,
    register_qwen4_moe_in_veomni,
)
from tests.integrations.qwen4.test_verl_veomni_bringup import (
    _FaithfulQwen4ExpModel,
    _UpstreamVeOmniRegistry,
)

def _factory(arch):
    if arch != QWEN4_EXP_ARCHITECTURE:
        raise NotImplementedError(arch)
    return _FaithfulQwen4ExpModel

cfg = VeOmniBringupConfig(kv_fp4_enabled=False, kv_recipe_id=None, kv_ste_mode="clamped")
reg = _UpstreamVeOmniRegistry("Modeling")
reg.register(QWEN4_EXP_MODEL_TYPE, _factory)
register_qwen4_moe_in_veomni(cfg, modeling_registry=reg)
with open({str(pkl_path)!r}, "rb") as f:
    unpickled_cls = pickle.load(f)
assert unpickled_cls._qw4_07_bringup_config == cfg
model = unpickled_cls()
assert model.qsa.kv_fp4_fake_quant.kv_fp4_enabled is False
assert model.qsa.kv_fp4_fake_quant.ste_mode == "clamped"
"""

    reader_mismatch_code = f"""
import pickle
from rl_engine.integrations.qwen4.verl_veomni import (
    QWEN4_EXP_ARCHITECTURE,
    QWEN4_EXP_MODEL_TYPE,
    VeOmniBringupConfig,
    register_qwen4_moe_in_veomni,
)
from tests.integrations.qwen4.test_verl_veomni_bringup import (
    _FaithfulQwen4ExpModel,
    _UpstreamVeOmniRegistry,
)

def _factory(arch):
    if arch != QWEN4_EXP_ARCHITECTURE:
        raise NotImplementedError(arch)
    return _FaithfulQwen4ExpModel

# Register DIFFERENT (default) config -> unpickling non-default class MUST fail closed!
reg = _UpstreamVeOmniRegistry("Modeling")
reg.register(QWEN4_EXP_MODEL_TYPE, _factory)
register_qwen4_moe_in_veomni(VeOmniBringupConfig(), modeling_registry=reg)
try:
    with open({str(pkl_path)!r}, "rb") as f:
        pickle.load(f)
except AttributeError as exc:
    assert "Qwen4MoeAutoPrepared_" in str(exc)
else:
    raise AssertionError("Expected AttributeError on mismatched VeOmniBringupConfig")
"""

    for label, code in (
        ("writer", writer_code),
        ("reader_match", reader_match_code),
        ("reader_mismatch", reader_mismatch_code),
    ):
        res = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
        )
        assert res.returncode == 0, f"{label} failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_cross_process_fresh_unpickle_of_auto_prepared_model_class(tmp_path):
    """Regression for Round-4 P1: fresh Process B unpickles wrapped model class after register."""
    pkl_path = tmp_path / "wrapped_model_cls.pkl"
    repo_root = str(Path(__file__).resolve().parents[3])
    env = {**os.environ, "PYTHONPATH": repo_root}

    writer_code = f"""
import pickle
from rl_engine.integrations.qwen4.verl_veomni import (
    QWEN4_EXP_ARCHITECTURE,
    QWEN4_EXP_MODEL_TYPE,
    QWEN4_MOE_ARCHITECTURE,
    QWEN4_MOE_MODEL_TYPE,
    VeOmniBringupConfig,
    register_qwen4_moe_in_veomni,
)
from tests.integrations.qwen4.test_verl_veomni_bringup import (
    _FaithfulQwen4ExpModel,
    _UpstreamVeOmniRegistry,
)

def _factory(arch):
    if arch != QWEN4_EXP_ARCHITECTURE:
        raise NotImplementedError(arch)
    return _FaithfulQwen4ExpModel

reg = _UpstreamVeOmniRegistry("Modeling")
reg.register(QWEN4_EXP_MODEL_TYPE, _factory)
register_qwen4_moe_in_veomni(VeOmniBringupConfig(), modeling_registry=reg)
wrapped_cls = reg[QWEN4_MOE_MODEL_TYPE](QWEN4_MOE_ARCHITECTURE)
with open({str(pkl_path)!r}, "wb") as f:
    pickle.dump(wrapped_cls, f)
"""

    # Fresh Process B calls register ONLY (never resolves modeling_reg before pickle.loads!).
    reader_code = f"""
import pickle
import torch
from rl_engine.integrations.qwen4.verl_veomni import (
    QWEN4_EXP_ARCHITECTURE,
    QWEN4_EXP_MODEL_TYPE,
    QWEN4_MOE_ARCHITECTURE,
    QWEN4_MOE_MODEL_TYPE,
    VeOmniBringupConfig,
    register_qwen4_moe_in_veomni,
)
from rl_engine.integrations.qwen4.verl_veomni import registration as reg_mod
from tests.integrations.qwen4.test_verl_veomni_bringup import (
    _FaithfulQwen4ExpModel,
    _UpstreamVeOmniRegistry,
)

def _factory(arch):
    if arch != QWEN4_EXP_ARCHITECTURE:
        raise NotImplementedError(arch)
    return _FaithfulQwen4ExpModel

reg = _UpstreamVeOmniRegistry("Modeling")
reg.register(QWEN4_EXP_MODEL_TYPE, _factory)
register_qwen4_moe_in_veomni(VeOmniBringupConfig(), modeling_registry=reg)

# 1. Direct unpickle immediately after registration (eager pre-bind path).
with open({str(pkl_path)!r}, "rb") as f:
    unpickled_cls = pickle.load(f)

resolved_cls = reg[QWEN4_MOE_MODEL_TYPE](QWEN4_MOE_ARCHITECTURE)
assert unpickled_cls is resolved_cls, "unpickled class must match registry-resolved class"

model = unpickled_cls()
prep = model._qw4_07_prepared_receipt
assert prep.hooked_qsa_layer_count == 1
assert prep.frozen_ple_param_count == 1
assert model.ple.ple_embedding.ngram_embedding["shard_0"].weight.requires_grad is False

# 2. PEP 562 __getattr__ fallback path (simulate global not yet populated before unpickle).
cls_name = unpickled_cls.__name__
delattr(reg_mod, cls_name)
with open({str(pkl_path)!r}, "rb") as f:
    fallback_cls = pickle.load(f)
assert fallback_cls is resolved_cls

# 3. Unknown attribute must still raise AttributeError.
try:
    getattr(reg_mod, "Qwen4MoeAutoPrepared_NonExistentModel")
except AttributeError:
    pass
else:
    raise AssertionError("Expected AttributeError for unknown wrapper name")
"""

    res_a = subprocess.run(
        [sys.executable, "-c", writer_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_a.returncode == 0, f"Process A failed:\nSTDOUT:{res_a.stdout}\nSTDERR:{res_a.stderr}"

    res_b = subprocess.run(
        [sys.executable, "-c", reader_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_b.returncode == 0, f"Process B failed:\nSTDOUT:{res_b.stdout}\nSTDERR:{res_b.stderr}"


def test_adapt_qwen4_moe_config_dict_preserves_fields():
    raw = _load_fixture("config.json")
    adapted = adapt_qwen4_moe_config_dict(raw)
    assert raw["model_type"] == "qwen4_moe"
    assert adapted["model_type"] == QWEN4_EXP_MODEL_TYPE
    assert adapted["text_config"]["model_type"] == QWEN4_EXP_TEXT_MODEL_TYPE
    assert adapted["vision_config"]["model_type"] == QWEN4_EXP_VISION_MODEL_TYPE
    assert adapted["architectures"] == [QWEN4_MOE_ARCHITECTURE]
    assert adapted["text_config"]["num_hidden_layers"] == 40
    assert adapted["text_config"]["vocab_size"] == 248320


def test_prepare_clears_stale_ple_grad_even_with_existing_optimizer():
    """Regression for P1 #3: stale .grad on PLE shard table must be cleared before step()."""
    torch.manual_seed(91)
    model = _FaithfulQwen4ExpModel()
    ple_param = model.ple.ple_embedding.ngram_embedding["shard_0"].weight
    trainable_param = model.ple.key_proj.weight
    before_bytes = ple_param.detach().clone()

    # Pre-populate stale gradients AND create optimizer holding all params BEFORE prepare.
    ple_param.grad = torch.ones_like(ple_param)
    trainable_param.grad = torch.ones_like(trainable_param)
    optimizer = torch.optim.SGD(list(model.parameters()), lr=0.1)

    prepare_qwen4_veomni_model(model, VeOmniBringupConfig())
    assert ple_param.requires_grad is False
    assert ple_param.grad is None

    trainable_before = trainable_param.detach().clone()
    optimizer.step()
    assert torch.equal(ple_param.detach(), before_bytes)
    assert not torch.equal(trainable_param.detach(), trainable_before)


def test_register_fails_closed_on_adapter_option_conflict():
    """Regression for OCR Medium #6: differing require_ple_tables/attn_attr must conflict."""
    modeling_reg = _UpstreamVeOmniRegistry("Modeling")
    modeling_reg.register(QWEN4_EXP_MODEL_TYPE, lambda arch: _FaithfulQwen4ExpModel)
    cfg = VeOmniBringupConfig()
    register_qwen4_moe_in_veomni(
        cfg, modeling_registry=modeling_reg, require_ple_tables=False, attn_attr="veomni_qsa_attn"
    )
    with pytest.raises(VeOmniBringupError, match="Conflicting"):
        register_qwen4_moe_in_veomni(
            cfg,
            modeling_registry=modeling_reg,
            require_ple_tables=True,
            attn_attr="veomni_qsa_attn",
        )
    with pytest.raises(VeOmniBringupError, match="Conflicting"):
        register_qwen4_moe_in_veomni(
            cfg,
            modeling_registry=modeling_reg,
            require_ple_tables=False,
            attn_attr="custom_qsa_attn",
        )


def test_register_fails_closed_on_missing_base_or_conflict():
    cfg = VeOmniBringupConfig()
    empty_reg = _UpstreamVeOmniRegistry("Modeling")
    with pytest.raises(VeOmniBringupError, match="missing base entry 'qwen4_exp'"):
        register_qwen4_moe_in_veomni(cfg, modeling_registry=empty_reg)

    conflict_reg = _UpstreamVeOmniRegistry("Modeling")
    conflict_reg.register(QWEN4_EXP_MODEL_TYPE, lambda arch: object)
    conflict_reg.register(QWEN4_MOE_MODEL_TYPE, lambda arch: object)
    with pytest.raises(VeOmniBringupError, match="Conflicting existing entry"):
        register_qwen4_moe_in_veomni(cfg, modeling_registry=conflict_reg)


def test_bringup_config_fails_closed_on_fsdp_offload_with_frozen_ple():
    with pytest.raises(VeOmniBringupError, match="enable_fsdp_offload=True"):
        VeOmniBringupConfig(enable_fsdp_offload=True, ple_frozen=True)

    with pytest.raises(VeOmniBringupError, match="ple_frozen must be True"):
        VeOmniBringupConfig(enable_fsdp_offload=False, ple_frozen=False)

    with pytest.raises(VeOmniBringupError, match="trust_remote_code"):
        VeOmniBringupConfig(trust_remote_code=False)

    with pytest.raises(VeOmniBringupError, match="kv_recipe_id"):
        VeOmniBringupConfig(kv_fp4_enabled=False, kv_recipe_id=DEFAULT_KV_RECIPE_ID)


def test_validate_architecture_against_official_fixture():
    config = _load_fixture("config.json")
    arch = validate_qwen4_architecture_config(config)
    assert arch.model_type == "qwen4_moe"
    assert arch.num_hidden_layers == 40
    assert len(arch.gdn_layer_ids) == 30
    assert len(arch.qsa_layer_ids) == 10
    assert arch.ple_layer_ids == (2,)
    assert arch.hc_count == 4
    assert arch.hc_lowrank == 256
    assert arch.num_experts == 256
    assert arch.num_experts_per_tok == 8
    assert arch.vocab_size == 248320
    assert arch.tie_word_embeddings is False
    assert arch.head_dim == 256
    assert arch.rotary_dim == 64

    arch_text = validate_qwen4_architecture_config(
        config["text_config"], require_multimodal_wrapper=False
    )
    assert arch_text.num_hidden_layers == 40

    bad_tied = copy.deepcopy(config)
    bad_tied["tie_word_embeddings"] = True
    with pytest.raises(VeOmniBringupError, match="tie_word_embeddings"):
        validate_qwen4_architecture_config(bad_tied)

    bad_layers = copy.deepcopy(config)
    bad_layers["text_config"]["layer_types"][3] = "linear_attention"
    with pytest.raises(VeOmniBringupError, match="layer_types"):
        validate_qwen4_architecture_config(bad_layers)

    bad_ple = copy.deepcopy(config)
    bad_ple["text_config"]["ple_layer_ids"] = [3]
    with pytest.raises(VeOmniBringupError, match="ple_layer_ids"):
        validate_qwen4_architecture_config(bad_ple)


def test_precision_profile_gating_integration():
    cfg_release = VeOmniBringupConfig(kv_fp4_enabled=True, kv_recipe_id=DEFAULT_KV_RECIPE_ID)
    assert cfg_release.expected_profile == Profile.BF16_KV_FP4
    pair_release = cfg_release.resolve_precision_pair(
        weight_sha256=DUMMY_WEIGHT_SHA, strict=True, release=True
    )
    assert pair_release.profile == Profile.BF16_KV_FP4
    assert pair_release.policy.release_gate is True

    cfg_diag = VeOmniBringupConfig(kv_fp4_enabled=False, kv_recipe_id=None)
    assert cfg_diag.expected_profile == Profile.BF16_KV_FP4_OFF
    pair_diag = cfg_diag.resolve_precision_pair(
        weight_sha256=DUMMY_WEIGHT_SHA, strict=True, release=False
    )
    assert pair_diag.profile == Profile.BF16_KV_FP4_OFF
    assert pair_diag.policy.diagnostic_only is True
    with pytest.raises(ContractResolveError, match="diagnostic_only"):
        cfg_diag.resolve_precision_pair(weight_sha256=DUMMY_WEIGHT_SHA, release=True)

    rollout_off = Endpoint(
        kv_fp4=False,
        kv_recipe_id=None,
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256=DUMMY_WEIGHT_SHA,
    )
    with pytest.raises(ContractResolveError, match="MIXED_APPROX"):
        cfg_release.resolve_precision_pair(
            weight_sha256=DUMMY_WEIGHT_SHA, rollout_endpoint=rollout_off, strict=True
        )


def test_frozen_ple_parameter_matcher_matches_only_shard_tables():
    assert is_ple_table("ple.ple_embedding.ngram_embedding.shard_0.weight") is True
    assert (
        is_ple_table(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight"
        )
        is True
    )
    assert is_qwen4_frozen_ple_parameter(
        "layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"
    )

    for trainable_name in (
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "model.language_model.layers.1.ple.gate_proj.weight",
        "model.layers.1.ple_embed.weight",
        "model.layers.1.ngram_table",
        "model.layers.3.self_attn.k_proj.weight",
    ):
        assert is_ple_table(trainable_name) is False, f"must not freeze {trainable_name}"


# ---------------------------------------------------------------------------
# Pillar 2: QSA NVFP4 K/V fake-quant, VeOmni forward hook, CUDA delegation, shapes
# ---------------------------------------------------------------------------


def _independent_scalar_nvfp4_group(vals: list[float]) -> tuple[list[int], int, list[float]]:
    """Independent scalar reference matching QW4-21 (#929) / vLLM #71659 spec.

    Hardcodes contract constants independently of kv_fp4.py so shared-constant bugs are caught.
    """
    spec_group_size = 16
    spec_scale_min = 2.0**-9
    spec_scale_max = 448.0
    spec_nan_byte = 0x7F
    spec_e2m1_grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    assert len(vals) == spec_group_size
    non_finite = any(math.isnan(v) or math.isinf(v) for v in vals)
    amax = float("inf") if non_finite else max(abs(v) for v in vals)
    inv_six = float(torch.tensor(1.0 / 6.0, dtype=torch.float32).item())
    clamped = min(max(amax * inv_six, spec_scale_min), spec_scale_max)
    scale_fp8 = torch.tensor(clamped, dtype=torch.float32).to(torch.float8_e4m3fn)
    scale_byte = spec_nan_byte if non_finite else int(scale_fp8.view(torch.uint8).item())
    s_quant = float(scale_fp8.float().item())
    s_dequant = float(
        torch.tensor(scale_byte, dtype=torch.uint8).view(torch.float8_e4m3fn).float().item()
    )

    nibbles: list[int] = []
    dequant: list[float] = []
    for v in vals:
        a = abs(v)
        code = (
            int(a > 0.25 * s_quant)
            + int(a >= 0.75 * s_quant)
            + int(a > 1.25 * s_quant)
            + int(a >= 1.75 * s_quant)
            + int(a > 2.5 * s_quant)
            + int(a >= 3.5 * s_quant)
            + int(a > 5.0 * s_quant)
        )
        sign = 1 if math.copysign(1.0, v) < 0.0 else 0
        nibbles.append((sign << 3) | code)
        mag = spec_e2m1_grid[code]
        dequant.append((-mag if sign else mag) * s_dequant)
    packed = [nibbles[2 * i] | (nibbles[2 * i + 1] << 4) for i in range(spec_group_size // 2)]
    return packed, scale_byte, dequant


def test_nvfp4_kv_bit_exact_against_independent_reference():
    g0 = [0.0, -0.0, 1e-6, -1e-6, 2e-4, -2e-4, 5e-4, -5e-4] * 2
    g1 = [
        6.0,
        -6.0,
        0.25,
        0.75,
        1.25,
        1.75,
        2.5,
        3.5,
        5.0,
        -0.25,
        -0.75,
        -1.25,
        -1.75,
        -2.5,
        -3.5,
        -5.0,
    ]
    g2 = [5000.0, -5000.0, 2688.0, -2688.0, 1000.0, -1000.0, 0.0, -0.0] * 2
    g3 = [float("nan"), float("inf"), float("-inf"), 1.0] + [0.0] * 12

    x = torch.tensor(g0 + g1 + g2 + g3, dtype=torch.float32).view(1, 4 * GROUP_SIZE)
    packed, scales = nvfp4_kv_quantize_reference(x)
    deq = nvfp4_kv_dequantize_reference(packed, scales, out_dtype=torch.float32)

    scale_bytes = scales.view(torch.uint8).squeeze(0).tolist()
    packed_bytes = packed.squeeze(0).tolist()

    for g_idx, g_vals in enumerate([g0, g1, g2, g3]):
        exp_packed, exp_scale, exp_deq = _independent_scalar_nvfp4_group(g_vals)
        assert scale_bytes[g_idx] == exp_scale
        assert packed_bytes[g_idx * 8 : (g_idx + 1) * 8] == exp_packed
        actual_deq = deq[0, g_idx * GROUP_SIZE : (g_idx + 1) * GROUP_SIZE].tolist()
        if g_idx == 3:
            assert all(math.isnan(v) for v in actual_deq)
        else:
            for a, e in zip(actual_deq, exp_deq, strict=True):
                assert a == e
                if e == 0.0:
                    assert math.copysign(1.0, a) == math.copysign(1.0, e)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_kv_batch_invariance_and_shapes(dtype):
    torch.manual_seed(7)
    x = torch.randn(3, 2, 5, 256, dtype=torch.float32).to(dtype)
    packed_all, scales_all = nvfp4_kv_quantize_reference(x)
    packed_row, scales_row = nvfp4_kv_quantize_reference(x[1:2, :, 2:3, :])

    assert torch.equal(packed_all[1:2, :, 2:3, :], packed_row)
    assert torch.equal(scales_all[1:2, :, 2:3, :].view(torch.uint8), scales_row.view(torch.uint8))


def test_nvfp4_dequantizer_shape_and_dtype_validation():
    packed_ok = torch.zeros(2, 3, 16, dtype=torch.uint8)
    scales_ok = torch.zeros(2, 3, 2, dtype=torch.uint8)
    assert validate_packed_and_scales(packed_ok, scales_ok).dtype is torch.float8_e4m3fn

    with pytest.raises(TypeError, match="torch.Tensor"):
        validate_packed_and_scales([1, 2], scales_ok)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="packed must have dtype uint8"):
        nvfp4_kv_dequantize_reference(
            torch.zeros(2, 16, dtype=torch.int32), torch.zeros(2, 2, dtype=torch.uint8)
        )
    with pytest.raises(TypeError, match="scales must have dtype float8_e4m3fn or uint8"):
        nvfp4_kv_dequantize_reference(packed_ok, torch.zeros(2, 3, 2, dtype=torch.float32))

    with pytest.raises(ValueError, match="matching rank"):
        nvfp4_kv_dequantize_reference(
            torch.tensor(0, dtype=torch.uint8), torch.tensor(0, dtype=torch.uint8)
        )
    with pytest.raises(ValueError, match="matching rank"):
        nvfp4_kv_dequantize_reference(packed_ok, torch.zeros(2, 2, dtype=torch.uint8))

    with pytest.raises(ValueError, match="positive multiple of 8"):
        nvfp4_kv_dequantize_reference(
            torch.zeros(2, 0, dtype=torch.uint8), torch.zeros(2, 0, dtype=torch.uint8)
        )
    with pytest.raises(ValueError, match="positive multiple of 8"):
        nvfp4_kv_dequantize_reference(
            torch.zeros(2, 12, dtype=torch.uint8), torch.zeros(2, 1, dtype=torch.uint8)
        )

    with pytest.raises(ValueError, match="leading dims"):
        nvfp4_kv_dequantize_reference(packed_ok, torch.zeros(2, 4, 2, dtype=torch.uint8))

    with pytest.raises(ValueError, match="scales last dimension must equal"):
        nvfp4_kv_dequantize_reference(packed_ok, torch.zeros(2, 3, 3, dtype=torch.uint8))


def test_qw4_21_cuda_symbol_delegation_and_strict_fail_closed(monkeypatch):
    # Verify real merged QW4-21 PyTorch reference delegation on CPU.
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    _, _, cpu_backend = nvfp4_kv_fake_quant_with_scales(x, prefer_qw4_21=True)
    assert cpu_backend == "qw4_21_pytorch"
    _, _, standalone_backend = nvfp4_kv_fake_quant_with_scales(x, prefer_qw4_21=False)
    assert standalone_backend == "standalone_pytorch"

    calls: list[str] = []
    stub_mod = ModuleType("rl_engine.backends.cuda.quant.nvfp4_kv_quant")

    def _stub_quantize_cuda(t):
        calls.append("nvfp4_kv_quantize_cuda")
        return nvfp4_kv_quantize_reference(t)

    def _stub_dequantize_cuda(packed, scales, *, out_dtype=torch.bfloat16):
        calls.append("nvfp4_kv_dequantize_cuda")
        return nvfp4_kv_dequantize_reference(packed, scales, out_dtype=out_dtype)

    stub_mod.nvfp4_kv_quantize_cuda = _stub_quantize_cuda  # type: ignore[attr-defined]
    stub_mod.nvfp4_kv_dequantize_cuda = _stub_dequantize_cuda  # type: ignore[attr-defined]
    stub_mod.nvfp4_kv_roundtrip_cuda = lambda t, **kw: t  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "rl_engine.backends.cuda.quant.nvfp4_kv_quant", stub_mod)
    q_fn, dq_fn, backend = _resolve_qw4_21_ops(
        "cuda", prefer_qw4_21=True, require_cuda_backend=True
    )
    assert backend == "qw4_21_cuda"
    assert q_fn is _stub_quantize_cuda
    assert dq_fn is _stub_dequantize_cuda

    packed, scales = q_fn(x)
    _ = dq_fn(packed, scales, out_dtype=torch.bfloat16)
    assert calls == ["nvfp4_kv_quantize_cuda", "nvfp4_kv_dequantize_cuda"]

    empty_cuda_mod = ModuleType("rl_engine.backends.cuda.quant.nvfp4_kv_quant")
    monkeypatch.setitem(sys.modules, "rl_engine.backends.cuda.quant.nvfp4_kv_quant", empty_cuda_mod)
    with pytest.raises(RuntimeError, match="nvfp4_kv_quantize_cuda"):
        _resolve_qw4_21_ops("cuda", prefer_qw4_21=True, require_cuda_backend=True)

    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        nvfp4_kv_fake_quant_with_scales(x, require_cuda_backend=True)


def test_qw4_21_unbuilt_cuda_extension_fallback_and_strict_error(monkeypatch):
    stub_mod = ModuleType("rl_engine.backends.cuda.quant.nvfp4_kv_quant")

    def _missing_ext():
        raise RuntimeError("Build the CUDA extension first.")

    stub_mod._extension = _missing_ext  # type: ignore[attr-defined]
    stub_mod.nvfp4_kv_quantize_cuda = nvfp4_kv_quantize_reference  # type: ignore[attr-defined]
    stub_mod.nvfp4_kv_dequantize_cuda = nvfp4_kv_dequantize_reference  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rl_engine.backends.cuda.quant.nvfp4_kv_quant", stub_mod)

    # Non-strict mode must fall back cleanly instead of crashing at runtime.
    _, _, backend = _resolve_qw4_21_ops("cuda", prefer_qw4_21=True, require_cuda_backend=False)
    assert backend in ("qw4_21_pytorch", "standalone_pytorch")

    # Strict mode must still fail closed.
    with pytest.raises(RuntimeError, match="rl_engine._C is unavailable"):
        _resolve_qw4_21_ops("cuda", prefer_qw4_21=True, require_cuda_backend=True)


def test_qsa_kv_fake_quant_stage_enforcement_and_provenance():
    torch.manual_seed(11)
    k = torch.randn(2, 2, 4, 256, dtype=torch.bfloat16)
    v = torch.randn(2, 2, 4, 256, dtype=torch.bfloat16)

    for bad_stage in ("pre_qk_norm", "pre_rope", "post_qk_norm_pre_rope", "unknown"):
        with pytest.raises(ValueError, match=REQUIRED_STAGE):
            apply_qsa_kv_fake_quant(k, v, stage=bad_stage)

    k1, v1, prov1 = apply_qsa_kv_fake_quant(k, v, kv_fp4_enabled=True, stage=REQUIRED_STAGE)
    k2, v2, prov2 = apply_qsa_kv_fake_quant(k, v, kv_fp4_enabled=True, stage=REQUIRED_STAGE)
    assert torch.equal(k1, k2)
    assert torch.equal(v1, v2)
    assert prov1 == prov2
    assert prov1.profile == Profile.BF16_KV_FP4.value
    assert prov1.block_size == 16
    assert prov1.scale_dtype == "e4m3fn"
    assert prov1.kv_fp4_scale_hash is not None
    assert len(prov1.kv_fp4_scale_hash) == 64

    _, _, prov_perturbed = apply_qsa_kv_fake_quant(
        k * 4.0, v, kv_fp4_enabled=True, stage=REQUIRED_STAGE
    )
    assert prov_perturbed.kv_fp4_scale_hash != prov1.kv_fp4_scale_hash

    k_off, v_off, prov_off = apply_qsa_kv_fake_quant(
        k, v, kv_fp4_enabled=False, kv_recipe_id=None, stage=REQUIRED_STAGE
    )
    assert k_off is k and v_off is v
    assert prov_off.profile == Profile.BF16_KV_FP4_OFF.value
    assert prov_off.kv_fp4_scale_hash is None
    assert prov_off.backend == "bypass"


def test_qsa_kv_ste_backward_identity_and_clamped():
    torch.manual_seed(19)
    k = torch.randn(2, 2, 3, 32, dtype=torch.float32, requires_grad=True)
    v = torch.randn(2, 2, 3, 32, dtype=torch.float32, requires_grad=True)
    gk = torch.randn_like(k)
    gv = torch.randn_like(v)

    k_q, v_q, _ = apply_qsa_kv_fake_quant(k, v, kv_fp4_enabled=True, ste_mode="identity")
    (k_q * gk + v_q * gv).sum().backward()
    assert k.grad is not None and v.grad is not None
    assert torch.equal(k.grad, gk)
    assert torch.equal(v.grad, gv)

    x_clamped = torch.full((1, 16), 100.0, dtype=torch.float32)
    x_clamped[0, 0] = 5000.0
    x_clamped.requires_grad_(True)
    g_out = torch.arange(1, 17, dtype=torch.float32).view(1, 16)
    y_q, scales, _ = nvfp4_kv_fake_quant_with_scales(x_clamped, ste_mode="clamped")
    (y_q * g_out).sum().backward()
    assert x_clamped.grad is not None
    assert x_clamped.grad[0, 0].item() == 0.0
    assert torch.equal(x_clamped.grad[0, 1:], g_out[0, 1:])
    assert hash_e4m3_scales(scales) == hash_e4m3_scales(scales.view(torch.uint8))


def test_attach_qsa_kv_fp4_hook_executes_in_veomni_qsa_forward_and_backward():
    with pytest.raises(ValueError, match="veomni_qsa_attn"):
        attach_qsa_kv_fp4_hook(SimpleNamespace())

    torch.manual_seed(31)
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)

    attn_ref = _FaithfulQwen4ExpTextAttention().to(torch.bfloat16)
    out_unquant = attn_ref(x)

    attn_fp4 = copy.deepcopy(attn_ref)
    h1 = attach_qsa_kv_fp4_hook(attn_fp4, kv_fp4_enabled=True, ste_mode="identity")
    h2 = attach_qsa_kv_fp4_hook(attn_fp4, kv_fp4_enabled=True, ste_mode="identity")
    assert isinstance(h1, QsaKvFp4FakeQuant)
    assert h1 is h2
    with pytest.raises(ValueError, match="Conflicting"):
        attach_qsa_kv_fp4_hook(attn_fp4, kv_fp4_enabled=False, kv_recipe_id=None)

    out_fp4 = attn_fp4(x)
    assert h1.call_count == 1
    assert h1.last_provenance is not None
    assert h1.last_provenance.profile == Profile.BF16_KV_FP4.value
    assert h1.last_provenance.kv_fp4_scale_hash is not None
    assert not torch.equal(out_fp4, out_unquant)
    assert attn_fp4.seen_k is not None and attn_ref.seen_k is not None
    assert not torch.equal(attn_fp4.seen_k, attn_ref.seen_k)

    out_fp4.float().sum().backward()
    assert attn_fp4.k_proj.weight.grad is not None
    assert attn_fp4.v_proj.weight.grad is not None
    assert attn_fp4.k_proj.weight.grad.abs().sum().item() > 0.0
    assert attn_fp4.v_proj.weight.grad.abs().sum().item() > 0.0

    attn_off = copy.deepcopy(attn_ref)
    h_off = attach_qsa_kv_fp4_hook(attn_off, kv_fp4_enabled=False, kv_recipe_id=None)
    out_off = attn_off(x)
    assert h_off.call_count == 1
    assert h_off.last_provenance is not None
    assert h_off.last_provenance.profile == Profile.BF16_KV_FP4_OFF.value
    assert h_off.last_provenance.kv_fp4_scale_hash is None
    assert torch.equal(out_off, out_unquant)

    with pytest.raises(ValueError, match="No QSA attention modules"):
        attach_qsa_kv_fp4_hooks_to_model(nn.Linear(4, 4))


# ---------------------------------------------------------------------------
# Pillar 3: Official Qwen4 chat template, message-level token-ID parity, tools
# ---------------------------------------------------------------------------

_OFFICIAL_QWEN4_JINJA_REF = """\
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\\n' + (message.get('content') or '') + '<|im_end|>\\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = (message['reasoning_content'] or '') | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = (message['reasoning'] or '') | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = (message.get('content') or '') | trim -%}
        {{- '<|im_start|>assistant\\n<think>' -}}
        {%- if effort == 'off' and not reasoning -%}
            {{- '</think>' + content + '<|im_end|>\\n' -}}
        {%- else -%}
            {{- reasoning + '</think>' + content + '<|im_end|>\\n' -}}
        {%- endif -%}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\\n' + (message.get('content') or '') + '\\n<|im_end|>\\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}
"""


def _independent_jinja_render(
    messages,
    *,
    enable_thinking=None,
    reasoning_effort=None,
    preserve_thinking=True,
    add_generation_prompt=True,
) -> str:
    tmpl = jinja2.Environment().from_string(_OFFICIAL_QWEN4_JINJA_REF)
    return tmpl.render(
        messages=messages,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        add_generation_prompt=add_generation_prompt,
    )


def _encode_data_chars(text: str) -> list[int]:
    """Deterministic byte/newline encoder with allow_special=False."""
    return [198 if ch == "\n" else ord(ch) for ch in text]


def _simulated_official_segment_tokenizer(messages, **kwargs) -> list[int]:
    """Actor-side per-segment encoder: emits control tokens separately from user data."""
    effort = (
        "off"
        if kwargs.get("enable_thinking") is False
        else (kwargs.get("reasoning_effort") or "high")
    )
    ids: list[int] = [
        248045,
        *_encode_data_chars(f"system\nReasoning effort is set to {effort}."),
        248046,
        198,
    ]
    for msg in messages:
        role = str(msg["role"])
        ids.extend([248045, *_encode_data_chars(f"{role}\n")])
        # allow_special=False: '<|im_end|>' stays literal bytes and leading '\n' stays 198.
        ids.extend(_encode_data_chars(str(msg.get("content", ""))))
        ids.extend([248046, 198])
    ids.extend([248045, *_encode_data_chars("assistant\n"), 248068])
    if effort == "off":
        ids.append(248069)
    return ids


def _independent_rollout_segment_tokenizer(messages, **kwargs) -> list[int]:
    """Independent rollout-side segment encoder built from explicit segment tuples."""
    effort = (
        "off"
        if kwargs.get("enable_thinking") is False
        else (kwargs.get("reasoning_effort") or "high")
    )
    segments: list[tuple[bool, str]] = [
        (True, "<|im_start|>"),
        (False, f"system\nReasoning effort is set to {effort}."),
        (True, "<|im_end|>"),
        (False, "\n"),
    ]
    for msg in messages:
        segments.extend(
            [
                (True, "<|im_start|>"),
                (False, f"{msg['role']}\n"),
                (False, str(msg.get("content", ""))),
                (True, "<|im_end|>"),
                (False, "\n"),
            ]
        )
    segments.extend([(True, "<|im_start|>"), (False, "assistant\n"), (True, "<think>")])
    if effort == "off":
        segments.append((True, "</think>"))

    special_map = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<think>": 248068,
        "</think>": 248069,
    }
    out: list[int] = []
    for is_special, seg in segments:
        if is_special:
            out.append(special_map[seg])
        else:
            out.extend(_encode_data_chars(seg))
    return out


def _simulated_flat_string_encoder(messages, **kwargs) -> list[int]:
    """Buggy flat-string encode(): shares exact prefix, diverges ONLY at '\n\n' / '<|im_end|>'."""
    text = render_qwen4_chat_prompt(messages, **kwargs)
    out: list[int] = []
    i = 0
    while i < len(text):
        if text.startswith("<|im_start|>", i):
            out.append(248045)
            i += len("<|im_start|>")
        elif text.startswith("<|im_end|>", i):
            out.append(248046)
            i += len("<|im_end|>")
        elif text.startswith("<think>", i):
            out.append(248068)
            i += len("<think>")
        elif text.startswith("</think>", i):
            out.append(248069)
            i += len("</think>")
        elif text.startswith("\n\n", i):
            out.append(271)  # merged double-newline token!
            i += 2
        else:
            out.append(198 if text[i] == "\n" else ord(text[i]))
            i += 1
    return out


def test_validate_qwen4_tokenizer_config_fixture():
    tok_cfg = _load_fixture("tokenizer_config.json")
    validate_qwen4_tokenizer_config(tok_cfg)

    bad_tok = copy.deepcopy(tok_cfg)
    del bad_tok["added_tokens_decoder"]["248068"]
    with pytest.raises(ValueError, match="248068"):
        validate_qwen4_tokenizer_config(bad_tok)


@pytest.mark.parametrize(
    ("enable_thinking", "reasoning_effort", "expected_effort"),
    [
        (None, None, DEFAULT_REASONING_EFFORT),
        (True, None, "high"),
        (True, "xhigh", "xhigh"),
        (True, "high", "high"),
        (True, "low", "low"),
        (None, "xhigh", "xhigh"),
        (None, "off", "off"),
        (False, None, "off"),
        (False, "off", "off"),
    ],
)
@pytest.mark.parametrize("preserve_thinking", [True, False])
def test_chat_template_string_parity_matches_independent_official_jinja(
    enable_thinking, reasoning_effort, expected_effort, preserve_thinking
):
    messages = [
        {"role": "developer", "content": "Be exact."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "reasoning_content": "2+2=4", "content": "4"},
        {"role": "user", "content": "And 3+3?"},
    ]

    report = verify_template_string_parity(
        messages,
        actor_renderer=render_qwen4_chat_prompt,
        rollout_renderer=_independent_jinja_render,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    assert report.effective_effort == expected_effort
    assert report.prompt.startswith(
        f"<|im_start|>system\nReasoning effort is set to {expected_effort}.<|im_end|>\n"
    )
    if expected_effort == "off":
        assert report.prompt.endswith("<|im_start|>assistant\n<think></think>")
    else:
        assert report.prompt.endswith("<|im_start|>assistant\n<think>")
        assert not report.prompt.endswith("<think>\n")


def test_chat_template_reasoning_content_none_does_not_fallback_to_reasoning():
    """Regression for OCR Medium #7: present reasoning_content=None yields empty reasoning."""
    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "reasoning_content": None,
            "reasoning": "should_not_appear",
            "content": "answer",
        },
    ]
    report = verify_template_string_parity(
        messages,
        actor_renderer=render_qwen4_chat_prompt,
        rollout_renderer=_independent_jinja_render,
        enable_thinking=True,
        reasoning_effort="high",
    )
    assert "should_not_appear" not in report.prompt
    assert "<|im_start|>assistant\n<think></think>answer<|im_end|>\n" in report.prompt


def test_message_level_token_id_parity_catches_flat_string_encoding_drift():
    """Regression for P1 #4 & OCR Medium #10/#11: exact boundary drift detection."""
    # Prefix before user content: <|im_start|> + "system\nReasoning effort is set to high." +
    # <|im_end|> + "\n" + <|im_start|> + "user\n"
    sys_prefix_len = 1 + len("system\nReasoning effort is set to high.") + 2
    user_header_len = 1 + len("user\n")
    newline_boundary_idx = sys_prefix_len + user_header_len - 1  # '\n' of "user\n" merged into 271
    im_end_boundary_idx = sys_prefix_len + user_header_len + len("Hi ")

    # Explicit expected token-ID sequences for both boundary cases (independent of both mocks).
    expected_sys_prefix = (
        [248045]
        + [198 if c == "\n" else ord(c) for c in "system\nReasoning effort is set to high."]
        + [248046, 198]
    )
    expected_user_hdr = [248045] + [198 if c == "\n" else ord(c) for c in "user\n"]
    expected_asst_suffix = (
        [248046, 198, 248045] + [198 if c == "\n" else ord(c) for c in "assistant\n"] + [248068]
    )
    expected_by_content = {
        "\nHello": tuple(
            expected_sys_prefix
            + expected_user_hdr
            + [198, ord("H"), ord("e"), ord("l"), ord("l"), ord("o")]
            + expected_asst_suffix
        ),
        "Hi <|im_end|>": tuple(
            expected_sys_prefix
            + expected_user_hdr
            + [ord(c) for c in "Hi <|im_end|>"]
            + expected_asst_suffix
        ),
    }

    cases = [
        ([{"role": "user", "content": "\nHello"}], newline_boundary_idx, 198, 271),
        ([{"role": "user", "content": "Hi <|im_end|>"}], im_end_boundary_idx, ord("<"), 248046),
    ]
    for tricky_msg, exp_idx, exp_actor_tok, exp_rollout_tok in cases:
        # Two independently implemented per-segment tokenizers must match the explicit token list.
        expected_ids = expected_by_content[tricky_msg[0]["content"]]
        ok = verify_actor_rollout_template_parity(
            tricky_msg,
            actor_tokenize_messages=_simulated_official_segment_tokenizer,
            rollout_tokenize_messages=_independent_rollout_segment_tokenizer,
            enable_thinking=True,
            reasoning_effort="high",
        )
        assert ok.token_ids == expected_ids

        # Flat-string encoder shares the exact prefix and diverges at the exact boundary index!
        with pytest.raises(
            TemplateParityError,
            match=(
                f"diverged at index {exp_idx}: "
                f"actor_tok={exp_actor_tok}.*rollout_tok={exp_rollout_tok}"
            ),
        ):
            verify_actor_rollout_template_parity(
                tricky_msg,
                actor_tokenize_messages=_simulated_official_segment_tokenizer,
                rollout_tokenize_messages=_simulated_flat_string_encoder,
                enable_thinking=True,
                reasoning_effort="high",
            )


def test_chat_template_delegates_tools_and_content_blocks_and_standalone_fails_closed():
    assert VALID_REASONING_EFFORTS == ("xhigh", "high", "low", "off")
    messages = [{"role": "user", "content": "Hello"}]
    tools = [{"type": "function", "function": {"name": "add", "parameters": {}}}]
    structured_msgs = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    tool_call_msgs = [
        {"role": "user", "content": "Add 1+2"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "add", "arguments": {}}]},
    ]

    # Standalone fallback MUST fail closed on tools, tool_calls, structured content, and
    # non-string reasoning_content / reasoning lists.
    structured_reasoning_msgs = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "reasoning_content": [{"type": "text", "text": "step 1"}],
            "content": "hello",
        },
    ]
    with pytest.raises(ValueError, match="does not support 'tools'"):
        render_qwen4_chat_prompt(messages, tools=tools)
    with pytest.raises(ValueError, match="structured content blocks"):
        render_qwen4_chat_prompt(structured_msgs)
    with pytest.raises(ValueError, match="tool_calls"):
        render_qwen4_chat_prompt(tool_call_msgs)
    with pytest.raises(ValueError, match="reasoning_content must be a str or None"):
        render_qwen4_chat_prompt(structured_reasoning_msgs)

    # Unsupported effort and contradictory options fail closed.
    with pytest.raises(ValueError, match="Supported efforts are xhigh, high, low and off"):
        render_qwen4_chat_prompt(messages, reasoning_effort="medium")
    with pytest.raises(ValueError, match="Conflicting thinking settings"):
        render_qwen4_chat_prompt(messages, enable_thinking=False, reasoning_effort="low")
    with pytest.raises(ValueError, match="Conflicting thinking settings"):
        render_qwen4_chat_prompt(messages, enable_thinking=True, reasoning_effort="off")
    with pytest.raises(ValueError, match="Unexpected enable_thinking"):
        ChatTemplateOptions(enable_thinking=1)  # type: ignore[arg-type]

    # Official-shaped tokenizer delegation succeeds for BOTH tools AND structured content lists!
    captured: list[dict] = []

    class _FakeOfficialTokenizer:
        def apply_chat_template(self, msgs, **kwargs):
            captured.append({"msgs": msgs, "kwargs": kwargs})
            if kwargs.get("tokenize"):
                return [248045, 1, 2, 248046]
            return f"<rendered tools={len(kwargs.get('tools', []))} msgs={len(msgs)}>"

    tok = _FakeOfficialTokenizer()
    rendered_tools = render_qwen4_chat_prompt(
        messages, enable_thinking=True, reasoning_effort="low", tools=tools, tokenizer=tok
    )
    assert rendered_tools == "<rendered tools=1 msgs=1>"
    rendered_blocks = render_qwen4_chat_prompt(
        structured_msgs, enable_thinking=True, reasoning_effort="high", tokenizer=tok
    )
    assert rendered_blocks == "<rendered tools=0 msgs=1>"
    tok_ids = tokenize_qwen4_messages(
        structured_msgs, tokenizer=tok, enable_thinking=True, tools=tools
    )
    assert tok_ids == [248045, 1, 2, 248046]
    assert captured[-1]["kwargs"]["tokenize"] is True
    assert captured[-1]["kwargs"]["tools"] == tools


# ---------------------------------------------------------------------------
# Pillar 4: Minimal reduced-layer QSA+GDN+MoE bringup harness on CPU
# ---------------------------------------------------------------------------


def test_minimal_bringup_smoke_kv_fp4_on_and_off():
    report_on = run_minimal_bringup_smoke(
        ReducedQwen4Config(kv_fp4_enabled=True, kv_recipe_id=DEFAULT_KV_RECIPE_ID),
        seed=123,
    )
    assert report_on.logits_shape == (2, 8, 256)
    assert report_on.logits_bitwise_deterministic is True
    assert report_on.logprobs_bitwise_deterministic is True
    assert math.isfinite(report_on.initial_loss)
    assert math.isfinite(report_on.post_step_loss)
    assert report_on.frozen_ple_param_count == 1
    assert report_on.frozen_ple_param_names == (
        "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
    )
    assert report_on.frozen_ple_grad_is_none is True
    assert report_on.frozen_ple_unchanged_after_step is True
    assert report_on.trainable_ple_proj_updated is True
    assert report_on.trainable_params_updated is True
    assert len(report_on.qsa_provenances) == 1
    assert report_on.qsa_provenances[0].profile == Profile.BF16_KV_FP4.value
    assert report_on.qsa_provenances[0].kv_fp4_scale_hash is not None

    report_off = run_minimal_bringup_smoke(
        ReducedQwen4Config(kv_fp4_enabled=False, kv_recipe_id=None),
        seed=123,
    )
    assert report_off.logits_bitwise_deterministic is True
    assert report_off.logprobs_bitwise_deterministic is True
    assert report_off.frozen_ple_param_count == 1
    assert report_off.frozen_ple_grad_is_none is True
    assert report_off.frozen_ple_unchanged_after_step is True
    assert report_off.trainable_ple_proj_updated is True
    assert report_off.trainable_params_updated is True
    assert len(report_off.qsa_provenances) == 1
    assert report_off.qsa_provenances[0].profile == Profile.BF16_KV_FP4_OFF.value
    assert report_off.qsa_provenances[0].kv_fp4_scale_hash is None
    assert report_on.logits_sha256 != report_off.logits_sha256


def test_minimal_bringup_smoke_fails_closed_when_ple_absent():
    with pytest.raises(VeOmniBringupError, match="No frozen PLE shard table parameters"):
        run_minimal_bringup_smoke(ReducedQwen4Config(ple_layer_ids=()))

    # 1-based ple_layer_ids=(1,) lands on 0-based layers.0., which must fail the layers.1. gate.
    with pytest.raises(ValueError, match=r"layers\.1\."):
        run_minimal_bringup_smoke(ReducedQwen4Config(ple_layer_ids=(1,)))


def test_prepare_qwen4_veomni_model_fails_closed_on_missing_ple_or_qsa():
    cfg = VeOmniBringupConfig()
    with pytest.raises(VeOmniBringupError, match="No frozen PLE shard table"):
        prepare_qwen4_veomni_model(nn.Linear(4, 4), cfg)


def test_preflight_cuda_veomni_environment():
    env = preflight_cuda_veomni_environment()
    assert set(env) == {
        "cuda_available",
        "cuda_device_count",
        "veomni_installed",
        "verl_installed",
        "vllm_installed",
        "qw4_21_pytorch_installed",
        "qw4_21_cuda_installed",
    }
    assert isinstance(env["cuda_available"], bool)
    assert env["qw4_21_pytorch_installed"] is True
    assert env["qw4_21_cuda_installed"] is True
