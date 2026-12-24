# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""HF <-> TorchTitan names for the strict Muse package (plan W7, 0.1 item 3).

Shaped after [MI] Miles 95d7d277 ``miles/backends/torchtitan_utils/models/glm5_next/
state_dict_adapter.py`` (a ``from_hf_map`` over ``model.language_model.layers.{}``), but with NO
fused projections and NO RoPE permute: every HF projection is its own TorchTitan ``Linear``
with the same name, so ``to_hf`` / ``from_hf`` only rename (HF layout end to end). The one
reshape is ``lm_head``: stored ``[padded_vocab, H]``; ``from_hf`` zero-pads the checkpoint's
``[vocab, H]``, ``to_hf`` crops it back (plan 0.1 item 12). DTensors (FSDP2 ``Shard(0)``) are
padded / cropped on their replicated value and redistributed back, as
``torchtitan.models.base.state_dict_adapter.dtensor_safe`` does.

Miles reads the adapter three ways: ``to_hf`` probes per projection for LoRA names
(``miles/backends/torchtitan_utils/lora_names.py:41-45``), the HF checkpoint load
(``components.py:17-39``), and the HF weight export (``hf_weight_iterator.py:175-248``). Unknown
keys raise (no silent drop).
"""

from __future__ import annotations

import re
from typing import Any

import torch
from torchtitan.models.base.state_dict_adapter import StateDictAdapter

__all__ = ["MuseGlimmerStateDictAdapter", "hf_to_titan", "titan_to_hf"]

_HF = "model.language_model."
_GLOBAL = {
    f"{_HF}embed_tokens.weight": "tok_embeddings.weight",
    f"{_HF}norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}
_LAYER_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.gate_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
_HF_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_TT_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")


def hf_to_titan(name: str) -> str:
    if name in _GLOBAL:
        return _GLOBAL[name]
    m = _HF_LAYER.match(name)
    if m and m.group(2) in _LAYER_SUFFIXES:
        return f"layers.{m.group(1)}.{m.group(2)}"
    raise KeyError(f"{name!r} is not a strict Muse text weight")


def titan_to_hf(name: str) -> str:
    for hf, tt in _GLOBAL.items():
        if name == tt:
            return hf
    m = _TT_LAYER.match(name)
    if m and m.group(2) in _LAYER_SUFFIXES:
        return f"{_HF}layers.{m.group(1)}.{m.group(2)}"
    raise KeyError(f"{name!r} is not a strict Muse TorchTitan parameter (adapter keys go "
                   "through lora_names, never to_hf)")


def _rows(t: Any, rows: int) -> Any:
    """``t`` with exactly ``rows`` rows: cropped, or zero-padded at the end (DTensor-safe)."""
    try:
        from torch.distributed.tensor import DTensor, Replicate
    except ImportError:  # pragma: no cover
        DTensor = ()  # type: ignore[assignment]
    if isinstance(t, DTensor):  # type: ignore[arg-type]
        placements, mesh = t.placements, t.device_mesh
        full = t.redistribute(device_mesh=mesh, placements=[Replicate()] * mesh.ndim).to_local()
        local = _rows(full, rows)
        out = DTensor.from_local(local, mesh, [Replicate()] * mesh.ndim, run_check=False)
        return out.redistribute(device_mesh=mesh, placements=placements)
    have = t.shape[0]
    if have == rows:
        return t
    if have > rows:
        return t[:rows]
    pad = torch.zeros((rows - have, *t.shape[1:]), dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=0)


class MuseGlimmerStateDictAdapter(StateDictAdapter):
    """Renames only; ``lm_head`` pads/crops between ``vocab`` and ``padded_vocab`` rows."""

    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.vocab = int(model_config.vocab_size)
        self.padded_vocab = int(model_config.lm_head.out_features)
        if self.padded_vocab < self.vocab:
            raise ValueError("lm_head stores fewer rows than the vocabulary")
        layers = len(model_config.layers)
        self.from_hf_map = {
            **_GLOBAL,
            **{f"{_HF}layers.{{}}.{s}": f"layers.{{}}.{s}" for s in _LAYER_SUFFIXES},
        }
        self._layers = layers

    def _check_layer(self, name: str) -> None:
        m = _TT_LAYER.match(name)
        if m and int(m.group(1)) >= self._layers:
            raise KeyError(f"{name}: layer index beyond the model's {self._layers} layers")

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("Muse Glimmer has no quantized HF layout")
        out = {}
        for name, value in state_dict.items():
            self._check_layer(name)
            hf = titan_to_hf(name)
            out[hf] = _rows(value, self.vocab) if name == "lm_head.weight" else value
        return out

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("Muse Glimmer has no quantized HF layout")
        out = {}
        for name, value in hf_state_dict.items():
            tt = hf_to_titan(name)
            self._check_layer(tt)
            if tt == "lm_head.weight":
                if value.shape[0] != self.vocab:
                    raise ValueError(f"lm_head.weight has {value.shape[0]} rows, vocab {self.vocab}")
                value = _rows(value, self.padded_vocab)
            out[tt] = value
        return out
