# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Provider-neutral Hy4.1-flash shared text assembly (RFC #1408 row 21).

Assembles the exact Hy4.1-flash decoder block order with pluggable operator
provider slots (``eager`` independent FP32 reference vs ``strict`` WS1 provider
binding):
- Token embedding -> 4-stream broadcast
- Per layer ``l``:
  1. 4-stream FP32 iHC pre-mix -> ``input_layernorm`` (``eps=1e-5``) ->
     Sparse MLA (``S``) or SWA-512 MLA (``W``) -> mandatory ``post_proj_norm``
     -> iHC writeback
  2. If ``l`` in ``engram_layers_0based``: masked Engram injection (zeroed
     where ``~ple_mask``)
  3. 4-stream FP32 iHC pre-mix -> ``post_attention_layernorm`` (``eps=1e-5``)
     -> Dense SwiGLU + mandatory ``post_fc2_norm`` (layer 0) OR LatentMoE +
     shared expert + mandatory ``combine_output_norm`` (layers 1+) -> iHC
     writeback
- Tail ``HYV4FlashHyperHead`` FP32 collapse -> final RMSNorm (``eps=1e-5``) ->
  strict FP32 ``lm_head`` (``enable_lm_head_fp32=True``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CONTRACT = "hy41-shared-text-assembly-v1"
HY41_RMS_NORM_EPS = 1e-5
HY41_HC_MULT = 4


@dataclass(frozen=True)
class HYV4FlashProviderSlots:
    """Homogeneous callable operator slots (``eager`` or ``strict``)."""

    provider_mode: str  # "eager" | "strict"
    rmsnorm: Callable[[Tensor, Tensor, float], Tensor]
    ihc_premix: Callable[[Tensor, Tensor], Tensor]
    ihc_writeback: Callable[[Tensor, Tensor, Tensor], Tensor]
    ihc_collapse: Callable[[Tensor, Tensor], Tensor]
    sparse_mla: Callable[[Tensor, Tensor], Tensor]
    swa_mla: Callable[[Tensor, Tensor], Tensor]
    dense_mlp: Callable[[Tensor, Tensor, Tensor], Tensor]
    latent_moe: Callable[[Tensor, Tensor, Tensor], Tensor]
    engram_inject: Callable[[Tensor, Tensor, Tensor], Tensor]
    fp32_lm_head: Callable[[Tensor, Tensor], Tensor]
    slot_modes: dict[str, str] | None = None


def _eager_rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    xf = x.to(torch.float32)
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * weight.to(torch.float32)).to(x.dtype)


def _eager_ihc_premix(streams: Tensor, weights: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=streams.device.type, enabled=False):
        wf = torch.softmax(weights.to(torch.float32), dim=0).view(1, -1, 1)
        return (streams.to(torch.float32) * wf).sum(dim=1)


def _eager_ihc_writeback(streams: Tensor, branch_out: Tensor, gates: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=streams.device.type, enabled=False):
        gf = torch.sigmoid(gates.to(torch.float32)).view(1, -1, 1)
        return streams.to(torch.float32) + gf * branch_out.to(torch.float32).unsqueeze(1)


def _eager_ihc_collapse(streams: Tensor, head_weights: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=streams.device.type, enabled=False):
        wf = torch.softmax(head_weights.to(torch.float32), dim=0).view(1, -1, 1)
        return (streams.to(torch.float32) * wf).sum(dim=1)


def _eager_attn(x: Tensor, proj_w: Tensor) -> Tensor:
    return F.linear(x.to(torch.float32), proj_w.to(torch.float32)).to(x.dtype)


def _eager_mlp(x: Tensor, w_gate_up: Tensor, w_down: Tensor) -> Tensor:
    gu = F.linear(x.to(torch.float32), w_gate_up.to(torch.float32))
    gate, up = gu.chunk(2, dim=-1)
    # Asymmetric Clamp-SwiGLU: gate <= 10, up in [-10, 10].
    act = F.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
    return F.linear(act, w_down.to(torch.float32)).to(x.dtype)


def _eager_engram_inject(streams: Tensor, delta: Tensor, ple_mask: Tensor) -> Tensor:
    mask = ple_mask.bool().view(-1, 1, 1)
    safe = torch.where(mask, delta.to(torch.float32), torch.zeros_like(delta, dtype=torch.float32))
    return streams.to(torch.float32) + safe


def _eager_fp32_lm_head(hidden: Tensor, weight: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
        return F.linear(hidden.to(torch.float32), weight.to(torch.float32))


def build_eager_reference_providers() -> HYV4FlashProviderSlots:
    """Construct pure independent FP32/autocast-off eager reference providers."""
    slot_names = (
        "rmsnorm",
        "ihc_premix",
        "ihc_writeback",
        "ihc_collapse",
        "sparse_mla",
        "swa_mla",
        "dense_mlp",
        "latent_moe",
        "engram_inject",
        "fp32_lm_head",
    )
    return HYV4FlashProviderSlots(
        provider_mode="eager",
        rmsnorm=_eager_rmsnorm,
        ihc_premix=_eager_ihc_premix,
        ihc_writeback=_eager_ihc_writeback,
        ihc_collapse=_eager_ihc_collapse,
        sparse_mla=_eager_attn,
        swa_mla=_eager_attn,
        dense_mlp=_eager_mlp,
        latent_moe=_eager_mlp,
        engram_inject=_eager_engram_inject,
        fp32_lm_head=_eager_fp32_lm_head,
        slot_modes={k: "eager" for k in slot_names},
    )


def build_strict_provider_slots(
    *,
    overrides: dict[str, Callable] | None = None,
    slot_modes: dict[str, str] | None = None,
) -> HYV4FlashProviderSlots:
    """Build Strict provider slot binding (fail closed if any slot mixes modes)."""
    base = build_eager_reference_providers()
    ov = {} if overrides is None else overrides
    modes = {k: "strict" for k in base.slot_modes or {}} if slot_modes is None else dict(slot_modes)
    bad = {k: m for k, m in modes.items() if m != "strict"}
    if bad:
        raise ValueError(
            f"[mixed_provider_mode] Strict provider slots cannot mix non-strict modes: {bad}."
        )
    return HYV4FlashProviderSlots(
        provider_mode="strict",
        rmsnorm=ov.get("rmsnorm", base.rmsnorm),
        ihc_premix=ov.get("ihc_premix", base.ihc_premix),
        ihc_writeback=ov.get("ihc_writeback", base.ihc_writeback),
        ihc_collapse=ov.get("ihc_collapse", base.ihc_collapse),
        sparse_mla=ov.get("sparse_mla", base.sparse_mla),
        swa_mla=ov.get("swa_mla", base.swa_mla),
        dense_mlp=ov.get("dense_mlp", base.dense_mlp),
        latent_moe=ov.get("latent_moe", base.latent_moe),
        engram_inject=ov.get("engram_inject", base.engram_inject),
        fp32_lm_head=ov.get("fp32_lm_head", base.fp32_lm_head),
        slot_modes=modes,
    )


class HYV4FlashTextLayer(nn.Module):
    """Single Hy4.1-flash decoder layer with mandatory sandwich post-norms."""

    def __init__(
        self,
        layer_idx: int,
        kind: str,
        hidden_size: int,
        mlp_dim: int,
        *,
        has_engram: bool = False,
        rms_norm_eps: float = HY41_RMS_NORM_EPS,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.kind = kind  # "S" or "W"
        self.has_engram = has_engram
        self.rms_norm_eps = float(rms_norm_eps)

        self.attn_pre_mix = nn.Parameter(torch.zeros(HY41_HC_MULT, dtype=torch.float32))
        self.attn_write_gate = nn.Parameter(torch.zeros(HY41_HC_MULT, dtype=torch.float32))
        self.input_layernorm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.attn_proj = nn.Parameter(torch.empty(hidden_size, hidden_size, dtype=torch.float32))
        self.post_proj_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

        self.mlp_pre_mix = nn.Parameter(torch.zeros(HY41_HC_MULT, dtype=torch.float32))
        self.mlp_write_gate = nn.Parameter(torch.zeros(HY41_HC_MULT, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.mlp_gate_up = nn.Parameter(torch.empty(2 * mlp_dim, hidden_size, dtype=torch.float32))
        self.mlp_down = nn.Parameter(torch.empty(hidden_size, mlp_dim, dtype=torch.float32))
        if layer_idx == 0:
            self.post_fc2_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
            self.combine_output_norm = None
        else:
            self.post_fc2_norm = None
            self.combine_output_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

    def forward(
        self,
        streams: Tensor,
        providers: HYV4FlashProviderSlots,
        *,
        engram_delta: Tensor | None = None,
        ple_mask: Tensor | None = None,
    ) -> Tensor:
        x = providers.ihc_premix(streams, self.attn_pre_mix)
        x = providers.rmsnorm(x, self.input_layernorm, self.rms_norm_eps)
        attn_out = (
            providers.sparse_mla(x, self.attn_proj)
            if self.kind == "S"
            else providers.swa_mla(x, self.attn_proj)
        )
        attn_out = providers.rmsnorm(attn_out, self.post_proj_norm, self.rms_norm_eps)
        streams = providers.ihc_writeback(streams, attn_out, self.attn_write_gate)

        if self.has_engram and engram_delta is not None and ple_mask is not None:
            streams = providers.engram_inject(streams, engram_delta, ple_mask)

        m = providers.ihc_premix(streams, self.mlp_pre_mix)
        m = providers.rmsnorm(m, self.post_attention_layernorm, self.rms_norm_eps)
        if self.layer_idx == 0:
            mlp_out = providers.dense_mlp(m, self.mlp_gate_up, self.mlp_down)
            mlp_out = providers.rmsnorm(mlp_out, self.post_fc2_norm, self.rms_norm_eps)
        else:
            mlp_out = providers.latent_moe(m, self.mlp_gate_up, self.mlp_down)
            mlp_out = providers.rmsnorm(mlp_out, self.combine_output_norm, self.rms_norm_eps)
        return providers.ihc_writeback(streams, mlp_out, self.mlp_write_gate)


class HYV4FlashTextModel(nn.Module):
    """Provider-neutral Hy4.1-flash text model assembly (F4/F12/Release patterns)."""

    def __init__(
        self,
        *,
        layer_pattern: str,
        vocab_size: int,
        hidden_size: int,
        mlp_dim: int,
        engram_layers_0based: tuple[int, ...] = (),
        providers: HYV4FlashProviderSlots | None = None,
        enable_lm_head_fp32: bool = True,
        rms_norm_eps: float = HY41_RMS_NORM_EPS,
    ) -> None:
        super().__init__()
        if not enable_lm_head_fp32:
            raise ValueError("Hy4.1-flash requires enable_lm_head_fp32=True.")
        self.layer_pattern = layer_pattern
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.rms_norm_eps = float(rms_norm_eps)
        self.providers = build_eager_reference_providers() if providers is None else providers

        self.embed_tokens = nn.Parameter(torch.empty(vocab_size, hidden_size, dtype=torch.float32))
        self.layers = nn.ModuleList(
            [
                HYV4FlashTextLayer(
                    idx,
                    ch,
                    hidden_size,
                    mlp_dim,
                    has_engram=(idx in engram_layers_0based),
                    rms_norm_eps=rms_norm_eps,
                )
                for idx, ch in enumerate(layer_pattern)
            ]
        )
        self.hyper_head_weights = nn.Parameter(torch.zeros(HY41_HC_MULT, dtype=torch.float32))
        self.final_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.lm_head = nn.Parameter(torch.empty(vocab_size, hidden_size, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim >= 2:
                    nn.init.normal_(p, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: Tensor,
        *,
        engram_deltas: dict[int, Tensor] | None = None,
        ple_mask: Tensor | None = None,
    ) -> Tensor:
        validate_assembly_invariants(self)
        h = F.embedding(input_ids, self.embed_tokens)
        streams = h.unsqueeze(1).expand(-1, HY41_HC_MULT, -1).contiguous()
        for layer in self.layers:
            delta = None if engram_deltas is None else engram_deltas.get(layer.layer_idx)
            streams = layer(streams, self.providers, engram_delta=delta, ple_mask=ple_mask)
        collapsed = self.providers.ihc_collapse(streams, self.hyper_head_weights)
        normed = self.providers.rmsnorm(collapsed, self.final_norm, self.rms_norm_eps)
        return self.providers.fp32_lm_head(normed, self.lm_head)


def validate_assembly_invariants(model: HYV4FlashTextModel) -> None:
    """Fail-closed checks for sandwich post-norms, weight aliasing, and provider homogeneity."""
    for layer in model.layers:
        if layer.post_proj_norm is None:
            raise ValueError(f"[missing_post_norm] Layer {layer.layer_idx} missing post_proj_norm.")
        if layer.layer_idx == 0 and layer.post_fc2_norm is None:
            raise ValueError("[missing_post_norm] Layer 0 missing post_fc2_norm.")
        if layer.layer_idx > 0 and layer.combine_output_norm is None:
            raise ValueError(
                f"[missing_post_norm] Layer {layer.layer_idx} missing combine_output_norm."
            )

    seen_storage: dict[tuple[int, int, tuple[int, ...]], str] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        key = (param.untyped_storage().data_ptr(), param.storage_offset(), tuple(param.shape))
        if key in seen_storage:
            raise ValueError(
                f"[unintended_weight_alias] Parameter {name!r} aliases {seen_storage[key]!r}."
            )
        seen_storage[key] = name

    slot_modes = model.providers.slot_modes
    if slot_modes is not None:
        unique = set(slot_modes.values())
        if len(unique) > 1 or (unique and next(iter(unique)) != model.providers.provider_mode):
            raise ValueError(
                f"[mixed_provider_mode] Provider mode {model.providers.provider_mode!r} "
                f"conflicts with slot_modes={slot_modes}."
            )


__all__ = [
    "CONTRACT",
    "HY41_HC_MULT",
    "HY41_RMS_NORM_EPS",
    "HYV4FlashProviderSlots",
    "HYV4FlashTextLayer",
    "HYV4FlashTextModel",
    "build_eager_reference_providers",
    "build_strict_provider_slots",
    "validate_assembly_invariants",
]
