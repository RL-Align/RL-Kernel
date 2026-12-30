# SPDX-License-Identifier: Apache-2.0
"""INK-56 strict model geometry, read from the checkpoint's ``text_config``."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Visit:
    """One logical layer visit of the fixed three-pass schedule."""

    logical: int
    physical: int
    pass_index: int | None

    @property
    def phase(self) -> str:
        return "core" if self.pass_index is not None else "edge"


@dataclass(frozen=True)
class StrictInkling2Config:
    """Text decoder geometry of Inkling 2 Mini (defaults = released checkpoint)."""

    hidden: int = 2304
    num_layers: int = 24
    vocab_size: int = 201024
    valid_vocab: int = 200058
    n_heads: int = 24
    n_kv_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window: int = 1024
    local_layers: frozenset[int] = field(
        default_factory=lambda: frozenset(range(24)) - frozenset((5, 11, 17, 23))
    )
    sconv_kernel: int = 4
    qk_clip: float = 22.627416997969522
    rel_clip: float = 8.0
    log_n_floor: int = 8192
    log_alpha: float = 0.1
    block_size: int = 6
    num_experts: int = 128
    top_k: int = 8
    moe_hidden: int = 1152
    route_scale: float = 8.0
    gate_cap: float = 4.0
    up_cap: float = 25.0
    logit_softcap: float = 30.0
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_heads % self.n_kv_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        if not 0 <= self.core_start < self.core_end <= self.num_layers:
            raise ValueError("invalid loop core range")
        if self.top_k > self.num_experts:
            raise ValueError("top_k exceeds expert count")

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def num_core(self) -> int:
        return self.core_end - self.core_start

    def is_local(self, layer: int) -> bool:
        return layer in self.local_layers

    def window(self, layer: int) -> int | None:
        """Largest allowed query-key distance; ``None`` means full causal attention."""
        return self.sliding_window - 1 if self.is_local(layer) else None

    def visits(self) -> tuple[Visit, ...]:
        schedule: list[tuple[int, int | None]] = [(i, None) for i in range(self.core_start)]
        for pass_index in range(self.num_passes):
            schedule += [(i, pass_index) for i in range(self.core_start, self.core_end)]
        schedule += [(i, None) for i in range(self.core_end, self.num_layers)]
        return tuple(Visit(j, i, p) for j, (i, p) in enumerate(schedule))

    @property
    def num_visits(self) -> int:
        return self.num_layers + (self.num_passes - 1) * self.num_core

    @classmethod
    def from_hf(cls, source: str | os.PathLike | dict[str, Any]) -> "StrictInkling2Config":
        """Build from a checkpoint directory, a ``config.json`` path or a loaded dict."""
        if isinstance(source, dict):
            config = source
        else:
            path = os.fspath(source)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as handle:
                config = json.load(handle)
        text = config.get("text_config", config)
        failed = [
            reason
            for reason, bad in {
                "n_shared_experts must be 0": text["n_shared_experts"] != 0,
                "use_gate_bias must be on": not text["use_gate_bias"],
                "attn_res_normalize_values must be on": not text["attn_res_normalize_values"],
                "use_value_norm_no_gamma must be on": not text["use_value_norm_no_gamma"],
                "q_bias / o_bias must be off": text["q_bias"] or text["o_bias"],
                "fixed loop_config required": text.get("loop_config", {}).get("is_varloop", True),
                "local and full attention geometry must match": (
                    text["swa_num_attention_heads"] != text["num_attention_heads"]
                    or text["swa_num_key_value_heads"] != text["num_key_value_heads"]
                    or text["swa_head_dim"] != text["head_dim"]
                ),
            }.items()
            if bad
        ]
        if failed:
            raise ValueError("strict Inkling 2 cannot build this checkpoint: " + "; ".join(failed))
        loop = text["loop_config"]
        return cls(
            hidden=text["hidden_size"],
            num_layers=text["num_hidden_layers"],
            vocab_size=text["vocab_size"],
            valid_vocab=text["unpadded_vocab_size"],
            n_heads=text["num_attention_heads"],
            n_kv_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            d_rel=text["d_rel"],
            rel_extent=text["rel_extent"],
            sliding_window=text["sliding_window_size"],
            local_layers=frozenset(text["local_layer_ids"]),
            sconv_kernel=text["sconv_kernel_size"],
            qk_clip=text["qk_l2_clip_threshold"],
            rel_clip=text["rel_l2_clip_threshold"],
            log_n_floor=text["log_scaling_n_floor"],
            log_alpha=text["log_scaling_alpha"],
            block_size=text["n_layers_per_attn_res_block"],
            num_experts=text["n_routed_experts"],
            top_k=text["num_experts_per_tok"],
            moe_hidden=text["intermediate_size"],
            route_scale=text["route_scale"],
            gate_cap=text["mlp_gate_softcap"],
            up_cap=text["mlp_up_softcap"],
            logit_softcap=text["final_logit_softcapping"],
            core_start=loop["core_start"],
            core_end=loop["core_end"],
            num_passes=loop["num_passes"],
            gate_rank=loop["gate_rank"],
            norm_eps=text["rms_norm_eps"],
        )
