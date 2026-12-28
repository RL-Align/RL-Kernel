# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Geometry of the reduced Kimi-K3.1 text chain (RFC #924 item 27).

Every value is copied from the pinned ``moonshotai/Kimi-K3.1-Pro`` text config
(``text_config`` of ``config.json``); the strict-operator contracts are built from this mapping
with the repo's own ``kimi_k31_*_contract`` helpers so the chain cannot drift from #930-#935/#958.
Layer kinds reuse the item-07 fixture constants (1-based official layer numbers).
"""

from __future__ import annotations

from dataclasses import dataclass

from rl_engine.contracts.operators.attn_res import kimi_k31_attn_res_contract
from rl_engine.contracts.operators.dsa_topk import kimi_k31_dsa_topk_contract
from rl_engine.contracts.operators.k31_router import kimi_k31_router_contract
from rl_engine.contracts.operators.kda import kimi_k31_kda_contract
from rl_engine.validation.k31_capacity_fixture.capacity import KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED

PREFIX = "language_model.model."
LM_HEAD = "language_model.lm_head.weight"
EMBED_ROWS = PREFIX + "embed_tokens.weight.rows"

TEXT_CONFIG: dict = {
    "hidden_size": 7168,
    "rms_norm_eps": 1e-5,
    "attn_res_block_size": 12,
    "hidden_act": "situ",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "num_experts": 896,
    "num_experts_per_token": 16,
    "routed_scaling_factor": 1.0,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "topk_method": "noaux_tc",
    "num_expert_group": 1,
    "topk_group": 1,
    "dsa_config": {"index_topk": 2048, "index_topk_freq": 1},
    "linear_attn_config": {
        "num_heads": 96,
        "head_dim": 128,
        "gate_lower_bound": -5.0,
        "short_conv_kernel_size": 4,
    },
}


@dataclass(frozen=True)
class ChainDims:
    """Dimensions used by the chain (all from the pinned config / checkpoint tensor shapes)."""

    hidden: int = 7168
    vocab: int = 163840
    eps: float = 1e-5
    heads: int = 96
    head_dim: int = 128  # KDA q/k/v head dim; MLA v head dim
    conv_width: int = 4
    q_lora: int = 1536
    kv_lora: int = 512
    qk_nope: int = 128
    qk_rope: int = 64  # NoPE: carried un-rotated (mla_use_nope=true)
    v_head: int = 128
    idx_heads: int = 32
    idx_dim: int = 128
    topk: int = 2048
    block: int = 12
    first_dense: int = 1
    experts: int = 896
    top_k: int = 16
    routed_hidden: int = 3584
    moe_inter: int = 3072
    shared_inter: int = 6144
    dense_inter: int = 33792
    situ_beta: float = 4.0
    situ_linear_beta: float = 25.0
    small_norm_eps: float = (
        1e-6  # KimiRMSNorm default (q_a/kv_a layernorm), modeling_kimi_linear:226
    )

    @property
    def q_head(self) -> int:
        return self.qk_nope + self.qk_rope

    @property
    def latent(self) -> int:
        return self.kv_lora + self.qk_rope


DIMS = ChainDims()


def layer_kind(layer: int) -> str:
    """``"dsa"`` or ``"kda"`` for a 0-based layer index (official 1-based DSA list)."""
    return "dsa" if (layer + 1) in KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED else "kda"


def layer_mlp_kind(layer: int) -> str:
    return "dense" if layer < DIMS.first_dense else "moe"


def layer_schedule(num_layers: int) -> tuple[str, ...]:
    return tuple(layer_kind(i) for i in range(num_layers))


def contracts():
    """Strict-operator contracts built from :data:`TEXT_CONFIG`."""
    return {
        "kda": kimi_k31_kda_contract(TEXT_CONFIG),
        "attn_res": kimi_k31_attn_res_contract(TEXT_CONFIG),
        "router": kimi_k31_router_contract(TEXT_CONFIG),
        "dsa": kimi_k31_dsa_topk_contract(TEXT_CONFIG),
    }


#: Default fixture: request 0 is longer than ``index_topk`` so the DSA layer really selects.
DEFAULT_LENGTHS = (2304, 416, 128)
DEFAULT_SEED = 20261207
#: Routed experts kept per MoE layer (the most-hit under the real router).
EXPERT_SUBSET_SIZE = 32
