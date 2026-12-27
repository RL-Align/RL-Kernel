# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan 2.1/2.2 text-to-video block assembly (RFC #1352, row 14)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

if TYPE_CHECKING:
    from diffusers.models.transformers.transformer_wan import WanAttention, WanTransformerBlock


@dataclass(frozen=True)
class WanBlockOps:
    """Operators for base BF16 Wan blocks with plain Linear projections."""

    linear: Callable[..., Tensor]
    rmsnorm: Callable[..., Tensor]
    rotate: Callable[[Tensor, Tensor, Tensor], Tensor]
    attention: Callable[[Tensor, Tensor, Tensor], Tensor]
    layernorm: Callable[..., Tensor]
    modulate: Callable[..., tuple[Tensor, Tensor]]
    residual: Callable[..., Tensor]
    ffn_up: Callable[..., Tensor]

    @classmethod
    def cuda(cls, *, rotate: Callable[[Tensor, Tensor, Tensor], Tensor]) -> WanBlockOps:
        """Bind the CUDA operators once. The caller supplies the Row 05 rotation."""
        from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import wan_ffn_up_gelu
        from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear
        from rl_engine.backends.cuda.model_specific.wan import WanAttentionFA4
        from rl_engine.backends.cuda.norm.affine_layernorm import affine_layernorm_cuda
        from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp
        from rl_engine.backends.cuda.norm.wan_adaln_gate import (
            wan_adaln_modulate,
            wan_gated_residual,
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
        )

    def bind(self, block: WanTransformerBlock) -> Callable[..., Tensor]:
        """Return a reusable forward. Rebind after replacing modules or changing precision."""
        if block.attn2.add_k_proj is not None:
            raise ValueError("Wan image conditioning is unsupported by the T2V block")
        if isinstance(block.norm2, torch.nn.Identity):
            raise ValueError("Wan requires cross_attn_norm=True")
        for name, module in block.named_modules():
            if hasattr(module, "lora_A"):
                raise ValueError(f"{name}: remove the LoRA wrapper before binding the Wan block")
        for name, param in block.named_parameters():
            if param.dtype != torch.bfloat16:
                raise TypeError(f"{name}: expected BF16, got {param.dtype}")
        return partial(self._forward, block)

    def _project(self, x: Tensor, layer: torch.nn.Module, *, gelu: bool = False) -> Tensor:
        # Reading raw weights would bypass a wrapper installed after binding.
        if type(layer) is not torch.nn.Linear:
            raise TypeError("Wan requires plain Linear projections without LoRA wrappers")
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
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        time_proj: Tensor,
        rotary_emb: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Run a base Diffusers block with projected text and [B, 6, H] time_proj.

        The two FP32 RoPE tables hold one value per adjacent channel pair.
        """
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
        up = cast(torch.nn.Linear, block.ffn.net[0].proj)
        activated = self._project(normed, up, gelu=True)
        return self.residual(x, self._project(activated, block.ffn.net[2]), gate)
