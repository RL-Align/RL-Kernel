# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared Wan attention and FFN block with optional unmerged LoRA (RFC #1352)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from diffusers.models.transformers.transformer_wan import WanAttention, WanTransformerBlock


def _projections(block: WanTransformerBlock) -> tuple[Any, ...]:
    def attention(attn: WanAttention) -> tuple[Any, ...]:
        return attn.to_q, attn.to_k, attn.to_v, attn.to_out[0]

    return (
        *attention(block.attn1),
        *attention(block.attn2),
        block.ffn.net[0].proj,
        block.ffn.net[2],
    )


def _lora_factors(layer: Any) -> tuple[Tensor, Tensor, float] | None:
    active = layer.active_adapters
    if layer.merged or len(active) > 1:
        raise ValueError("Expected at most one active, unmerged LoRA adapter")
    if layer.disable_adapters or not active:
        return None
    name = active[0]
    if (
        name not in layer.lora_A
        or name in layer.lora_variant
        or layer.lora_B[name].bias is not None
    ):
        raise ValueError("Expected standard LoRA without adapter bias")
    dropout = layer.lora_dropout[name]
    if dropout.training and isinstance(dropout, torch.nn.Dropout) and dropout.p:
        raise ValueError("Expected zero LoRA dropout during training")
    return layer.lora_A[name].weight, layer.lora_B[name].weight, layer.scaling[name]


@dataclass(frozen=True)
class WanBlockOps:
    """BF16 Wan operators. Plain and adapted projections can coexist in one block."""

    linear: Callable[..., Tensor]
    rmsnorm: Callable[..., Tensor]
    rotate: Callable[[Tensor, Tensor, Tensor], Tensor]
    attention: Callable[[Tensor, Tensor, Tensor], Tensor]
    layernorm: Callable[..., Tensor]
    modulate: Callable[..., tuple[Tensor, Tensor]]
    residual: Callable[..., Tensor]
    ffn_up: Callable[..., Tensor]
    lora_linear: Callable[..., Tensor] | None = None
    lora_ffn_up: Callable[..., Tensor] | None = None

    @classmethod
    def cuda(
        cls, *, rotate: Callable[[Tensor, Tensor, Tensor], Tensor], lora: bool = False
    ) -> WanBlockOps:
        """Bind the CUDA operators. The caller supplies the RoPE rotation."""
        from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import wan_ffn_up_gelu
        from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear
        from rl_engine.backends.cuda.model_specific.wan import WanAttentionFA4
        from rl_engine.backends.cuda.norm.affine_layernorm import affine_layernorm_cuda
        from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp
        from rl_engine.backends.cuda.norm.wan_adaln_gate import (
            wan_adaln_modulate,
            wan_gated_residual,
        )

        if lora:
            from rl_engine.backends.cuda.gemm.wan_lora_linear import (
                wan_lora_ffn_up_gelu,
                wan_lora_linear,
            )

        return cls(
            linear=wan_token_linear,
            rmsnorm=RMSNormCudaOp(),
            rotate=rotate,
            attention=WanAttentionFA4(),
            layernorm=affine_layernorm_cuda,
            modulate=wan_adaln_modulate,
            residual=wan_gated_residual,
            ffn_up=wan_ffn_up_gelu,
            lora_linear=wan_lora_linear if lora else None,
            lora_ffn_up=wan_lora_ffn_up_gelu if lora else None,
        )

    def bind(self, block: WanTransformerBlock) -> Callable[..., Tensor]:
        """Return a reusable forward. Rebind after replacing modules or changing precision."""
        if block.attn2.add_k_proj is not None:
            raise ValueError("Wan image conditioning is unsupported by the T2V block")
        if isinstance(block.norm2, torch.nn.Identity):
            raise ValueError("Wan requires cross_attn_norm=True")
        factors: set[Any] = set()
        for name, module in block.named_modules():
            if not hasattr(module, "lora_A"):
                continue
            if self.lora_linear is None or self.lora_ffn_up is None:
                raise ValueError(f"{name}: enable LoRA before binding a LoRA wrapper")
            from peft.tuners.lora import Linear as LoraLinear

            if type(module) is not LoraLinear or type(module.base_layer) is not torch.nn.Linear:
                raise TypeError(f"{name}: expected a PEFT Linear wrapping a plain Linear")
            factors.update(a.weight for a in module.lora_A.values())
            factors.update(b.weight for b in module.lora_B.values())
            _lora_factors(module)
        for name, param in block.named_parameters():
            if param.dtype == torch.float32 and param in factors:
                continue
            if param.dtype != torch.bfloat16:
                raise TypeError(f"{name}: expected BF16, got {param.dtype}")
        return partial(self._forward, block, _projections(block))

    def _project(self, x: Tensor, layer: Any, *, gelu: bool = False) -> Tensor:
        if type(layer) is not torch.nn.Linear:
            lora_op = self.lora_ffn_up if gelu else self.lora_linear
            if lora_op is None:
                raise TypeError("Expected plain Linear projections without LoRA wrappers")
            factors = _lora_factors(layer)
            if factors is not None:
                return lora_op(x, layer.weight, *factors, layer.bias)
            layer = layer.base_layer
        op = self.ffn_up if gelu else self.linear
        return op(x, layer.weight, layer.bias)

    def _attention(
        self,
        attn: WanAttention,
        x: Tensor,
        context: Tensor,
        rotary_emb: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        if attn.fused_projections:
            raise ValueError("Wan requires separate Q/K/V projections")
        q = self._project(x, attn.to_q)
        k = self._project(context, attn.to_k)
        v = self._project(context, attn.to_v)

        # Wan normalizes the full projected width before splitting into heads.
        q = self.rmsnorm(q, attn.norm_q.weight, eps=attn.norm_q.eps)
        k = self.rmsnorm(k, attn.norm_k.weight, eps=attn.norm_k.eps)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in (q, k, v))
        if rotary_emb is not None:
            q = self.rotate(q, *rotary_emb)
            k = self.rotate(k, *rotary_emb)
        out = self.attention(q, k, v).flatten(2)
        return self._project(out, attn.to_out[0])

    def _forward(
        self,
        block: WanTransformerBlock,
        projections: tuple[torch.nn.Module, ...],
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        time_proj: Tensor,
        rotary_emb: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Run the Wan core with projected text and [B, 6, H] time_proj.

        The FP32 RoPE tables hold one value per adjacent channel pair.
        The caller handles VACE control projections and hint addition.
        """
        if _projections(block) != projections:
            raise TypeError("Replaced a layer or LoRA wrapper; rebind the block")
        inputs = (hidden_states, encoder_hidden_states, time_proj)
        if any(t.dtype != torch.bfloat16 for t in inputs):
            raise TypeError("Wan hidden states, text and time_proj must be BF16")
        if rotary_emb is None or any(t.dtype != torch.float32 for t in rotary_emb):
            raise ValueError("Wan self-attention requires FP32 RoPE tables")
        table = block.scale_shift_table
        x = hidden_states
        normed, gate = self.modulate(x, time_proj, table, slot=0, eps=block.norm1.eps)
        x = self.residual(x, self._attention(block.attn1, normed, normed, rotary_emb), gate)

        norm = block.norm2
        normed = self.layernorm(x, norm.weight, norm.bias, eps=norm.eps)
        x = x + self._attention(block.attn2, normed, encoder_hidden_states)

        normed, gate = self.modulate(x, time_proj, table, slot=1, eps=block.norm3.eps)
        activated = self._project(normed, block.ffn.net[0].proj, gelu=True)
        return self.residual(x, self._project(activated, block.ffn.net[2]), gate)
