# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Kimi-K3.1-Pro dense and latent MoE geometry and checkpoint keys."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

HIDDEN_SIZE = 7168
LATENT_SIZE = 3584
DENSE_INTERMEDIATE_SIZE = 33792
EXPERT_INTERMEDIATE_SIZE = 3072
SHARED_EXPERTS = 2
SHARED_INTERMEDIATE_SIZE = SHARED_EXPERTS * EXPERT_INTERMEDIATE_SIZE
NUM_EXPERTS = 896
TOP_K = 16
NUM_LAYERS = 93
RMS_NORM_EPS = 1e-5
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
MAX_GLOBAL_TOKEN_ID = (1 << 59) - 1
EP_SIZES = (1, 2, 4, 8, 16, 32)


class LatentMoEContractError(ValueError):
    """An input violates the Kimi-K3.1 latent MoE contract."""


def require_layer(layer_idx: int, *, routed: bool, num_hidden_layers: int = NUM_LAYERS) -> None:
    if type(layer_idx) is not int or not 0 <= layer_idx < num_hidden_layers:
        raise LatentMoEContractError(f"layer_idx must be in [0, {num_hidden_layers})")
    if routed and layer_idx == 0:
        raise LatentMoEContractError("Layer 0 only supports the dense MLP")
    if not routed and layer_idx != 0:
        raise LatentMoEContractError("The dense MLP is only supported on Layer 0")


@dataclass(frozen=True)
class K31LatentMoEContract:
    """Read the latent MoE fields from a release mapping or a KimiK31Config.

    Prefix layer counts support reduced-chain fixtures with full expert geometry.
    """

    hidden_size: int = HIDDEN_SIZE
    routed_expert_hidden_size: int = LATENT_SIZE
    moe_intermediate_size: int = EXPERT_INTERMEDIATE_SIZE
    intermediate_size: int = DENSE_INTERMEDIATE_SIZE
    num_experts: int = NUM_EXPERTS
    num_experts_per_token: int = TOP_K
    num_shared_experts: int = SHARED_EXPERTS
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    num_hidden_layers: int = NUM_LAYERS
    rms_norm_eps: float = RMS_NORM_EPS
    latent_moe_use_norm: bool = True
    hidden_act: str = "situ"
    activation_situ_beta: float = SITU_BETA
    activation_situ_linear_beta: float = SITU_LINEAR_BETA

    def __post_init__(self) -> None:
        for field in fields(self):
            actual, expected = getattr(self, field.name), field.default
            if field.name == "num_hidden_layers":
                if type(actual) is int and 1 <= actual <= NUM_LAYERS:
                    continue
                raise LatentMoEContractError(f"num_hidden_layers must be in [1, {NUM_LAYERS}]")
            if expected.__class__ is float:
                valid_type = type(actual) in (int, float)
            else:
                valid_type = type(actual) is type(expected)
            if not valid_type or actual != expected:
                raise LatentMoEContractError(f"{field.name} must be {expected!r}, got {actual!r}")

    @classmethod
    def from_text_config(cls, text_config: object) -> K31LatentMoEContract:
        values = {}
        for field in fields(cls):
            if isinstance(text_config, Mapping) and field.name in text_config:
                values[field.name] = text_config[field.name]
            elif hasattr(text_config, field.name):
                values[field.name] = getattr(text_config, field.name)
            else:
                raise LatentMoEContractError(f"missing text config field {field.name}")
        return cls(**values)

    @classmethod
    def from_config(cls, config: object) -> K31LatentMoEContract:
        if isinstance(config, cls):
            return config
        if isinstance(config, Mapping):
            return cls.from_text_config(config.get("text_config", config))
        return cls.from_text_config(getattr(config, "text_config", config))


@dataclass(frozen=True)
class K31ExpertOwnershipMap:
    """Contiguous routed experts owned by one EP rank."""

    ep_size: int = 1
    ep_rank: int = 0
    layer_idx: int = 1

    def __post_init__(self) -> None:
        require_layer(self.layer_idx, routed=True)
        if type(self.ep_size) is not int or self.ep_size not in EP_SIZES:
            raise LatentMoEContractError(f"ep_size must be one of {EP_SIZES}")
        if type(self.ep_rank) is not int or not 0 <= self.ep_rank < self.ep_size:
            raise LatentMoEContractError("ep_rank must be in [0, ep_size)")

    @property
    def num_local_experts(self) -> int:
        return NUM_EXPERTS // self.ep_size

    @property
    def lo(self) -> int:
        return self.ep_rank * self.num_local_experts

    @property
    def hi(self) -> int:
        return self.lo + self.num_local_experts

    @property
    def experts(self) -> tuple[int, ...]:
        return tuple(range(self.lo, self.hi))

    def owner(self, expert_id: int) -> int:
        if type(expert_id) is not int or not 0 <= expert_id < NUM_EXPERTS:
            raise LatentMoEContractError("expert_id must identify a routed expert")
        return expert_id // self.num_local_experts


@dataclass(frozen=True)
class K31MLPWeightKeys:
    gate_proj: str
    up_proj: str
    down_proj: str


@dataclass(frozen=True)
class K31MXFP4WeightKeys:
    weight_packed: str
    weight_scale: str


@dataclass(frozen=True)
class K31RoutedExpertWeightKeys:
    w1: K31MXFP4WeightKeys
    w3: K31MXFP4WeightKeys
    w2: K31MXFP4WeightKeys


@dataclass(frozen=True)
class K31LayerWeightMap:
    layer_idx: int
    dense: K31MLPWeightKeys | None = None
    router_weight: str | None = None
    router_bias: str | None = None
    routed_expert_down_proj: str | None = None
    routed_expert_norm: str | None = None
    routed_expert_up_proj: str | None = None
    shared_experts: K31MLPWeightKeys | None = None
    experts: tuple[K31RoutedExpertWeightKeys, ...] = ()

    @classmethod
    def from_config(cls, layer_idx: int, config: object) -> K31LayerWeightMap:
        contract = K31LatentMoEContract.from_config(config)
        require_layer(
            layer_idx, routed=layer_idx != 0, num_hidden_layers=contract.num_hidden_layers
        )
        prefix = f"language_model.model.layers.{layer_idx}."

        def mlp_keys(base: str) -> K31MLPWeightKeys:
            return K31MLPWeightKeys(
                base + ".gate_proj.weight", base + ".up_proj.weight", base + ".down_proj.weight"
            )

        if layer_idx == 0:
            return cls(layer_idx, dense=mlp_keys(prefix + "mlp"))

        moe = prefix + "block_sparse_moe."

        def quantized(base: str) -> K31MXFP4WeightKeys:
            return K31MXFP4WeightKeys(base + ".weight_packed", base + ".weight_scale")

        return cls(
            layer_idx,
            router_weight=moe + "gate.weight",
            router_bias=moe + "gate.e_score_correction_bias",
            routed_expert_down_proj=moe + "routed_expert_down_proj.weight",
            routed_expert_norm=moe + "routed_expert_norm.weight",
            routed_expert_up_proj=moe + "routed_expert_up_proj.weight",
            shared_experts=mlp_keys(moe + "shared_experts"),
            experts=tuple(
                K31RoutedExpertWeightKeys(
                    quantized(f"{moe}experts.{expert}.w1"),
                    quantized(f"{moe}experts.{expert}.w3"),
                    quantized(f"{moe}experts.{expert}.w2"),
                )
                for expert in range(contract.num_experts)
            ),
        )
