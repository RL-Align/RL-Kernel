# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""HF (vendor) tensor name -> SGLang Muse parameter and row range (plan 6.2 "Weight map").

Ported from [I] ae646522b ``inkling2_strict/weights.py:sglang_param_name`` (packed-shard row
views), with the Muse map: the inverse of [SM] ``models/muse_glimmer.py:102-115``
``_VENDOR_TO_SGLANG`` (``self_attn.gate_proj`` <-> ``output_gate_proj``, the shifted norm
names) and the stacked ``qkv_proj`` / ``gate_up_proj`` of ``load_weights`` (:886-947).
Row-parallel ``o_proj`` / ``down_proj`` are whole local parameters (contiguous K slices);
embeddings and ``lm_head`` are cropped to the real vocabulary (padding rows never reach L1).
"""

from __future__ import annotations

from dataclasses import dataclass

HF_PREFIX = "model.language_model."

# HF layer suffix -> SGLang layer suffix (norms renamed by _VENDOR_TO_SGLANG)
_LAYER_DIRECT = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attn_norm.weight",
    "pre_feedforward_layernorm.weight": "post_attention_layernorm.weight",
    "post_feedforward_layernorm.weight": "post_ffn_norm.weight",
    "self_attn.gate_proj.weight": "self_attn.output_gate_proj.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
}
_QKV = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
_GATE_UP = ("mlp.gate_proj.weight", "mlp.up_proj.weight")


@dataclass(frozen=True)
class MuseGeometry:
    """Local (this TP rank's) row counts of the packed projections."""

    q_heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tp: int = 1

    @property
    def q_rows(self) -> int:
        return self.q_heads // self.tp * self.head_dim

    @property
    def kv_rows(self) -> int:
        # SGLang replicates KV heads when tp > kv_heads ([SM] muse_glimmer.py:184)
        return max(1, self.kv_heads // self.tp) * self.head_dim

    @property
    def mlp_rows(self) -> int:
        return self.intermediate // self.tp


@dataclass(frozen=True)
class ParamSlice:
    """``param[start:start + rows]`` of the SGLang parameter ``param`` (``rows=None``: all)."""

    param: str
    start: int = 0
    rows: int | None = None


def sglang_slice(hf_name: str, geo: MuseGeometry) -> ParamSlice:
    """Where the HF tensor ``hf_name`` lives in the SGLang model (``KeyError``: not a text
    weight this map knows)."""
    if hf_name == HF_PREFIX + "embed_tokens.weight":
        return ParamSlice("model.embed_tokens.weight", 0, geo.vocab // geo.tp if geo.tp > 1 else geo.vocab)
    if hf_name == HF_PREFIX + "norm.weight":
        return ParamSlice("model.norm.weight")
    if hf_name == "lm_head.weight":
        return ParamSlice("lm_head.weight", 0, geo.vocab if geo.tp == 1 else None)
    if not hf_name.startswith(HF_PREFIX + "layers."):
        raise KeyError(hf_name)
    rest = hf_name[len(HF_PREFIX + "layers.") :]
    index, _, suffix = rest.partition(".")
    if not index.isdigit():
        raise KeyError(hf_name)
    base = f"model.layers.{int(index)}."
    if suffix in _LAYER_DIRECT:
        return ParamSlice(base + _LAYER_DIRECT[suffix])
    if suffix in _QKV:
        offsets = (0, geo.q_rows, geo.q_rows + geo.kv_rows)
        rows = (geo.q_rows, geo.kv_rows, geo.kv_rows)
        i = _QKV.index(suffix)
        return ParamSlice(base + "self_attn.qkv_proj.weight", offsets[i], rows[i])
    if suffix in _GATE_UP:
        i = _GATE_UP.index(suffix)
        return ParamSlice(base + "mlp.gate_up_proj.weight", i * geo.mlp_rows, geo.mlp_rows)
    raise KeyError(hf_name)
