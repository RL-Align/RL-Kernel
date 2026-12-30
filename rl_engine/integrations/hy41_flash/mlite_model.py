# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native eager Hy4.1-flash text decoder for Megatron-Lite (RFC #1408 row 23, I1).

Implements the full Hy4.1-flash text block architecture matching official release
checkpoint keys and Transformers PR #50903 math:
- Token embedding -> 4-stream FP32 Independent Hyper-Connections (iHC) + ``hc_head``.
- Engram memory layers at 1-based ``engram_layer_ids`` (bigram/trigram 8-head prime
  hash, per-head RMSNorm, 4-stream gated injection with ``ple_mask``).
- Gated MLA with Interleaved MRoPE ``[12, 10, 10]``, elementwise ``linear_gate``,
  FP32 ``learnable_sink_param`` (softmax denominator only), IndexPool 4-token FP32
  ``KeyCompressor`` + Top-511+own sparse mask, and 512-token causal SWA.
- Dense layer-0 SwiGLU + Latent MoE (``routed_expert_{down,up}_proj``, FP32 Sigmoid
  Top-K router with selection-only ``e_score_correction_bias``, asymmetric
  Clamp-SwiGLU ``swiglu_limit=10.0``, shared expert, sandwich post-norms).
- Final RMSNorm + FP32 LM head (``enable_lm_head_fp32=True``).

Also exposes:
- :class:`Hy41ProviderSlots` for Row 21 Strict operator binding (default ``"eager"``;
  fail-closed on unknown or mixed provider modes).
- Explicit unmerged LoRA attachments (:func:`attach_unmerged_lora`,
  :func:`freeze_base_and_engram`, :func:`export_unmerged_lora_tensors`) aligned with
  PR #1470's canonical release target names.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
from torch import Tensor

from rl_engine.integrations.hy41_flash.mlite_config import (
    Hy41FlashConfig,
    Hy41LayerSpec,
    Hy41ModelProtocolError,
)

CONTRACT = "hy41-i1-mlite-model-v1"
HY41_ENGRAM_RMSNORM_EPS: float = float(torch.finfo(torch.float32).eps)
_EXPERT_PROJ_NAMES = ("gate_proj", "down_proj", "up_proj")

# Frozen targets refused for LoRA adaptation (matches #1470 lora_targets.py).
_FROZEN_LORA_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(model\.)?(embed_tokens|lm_head|norm)(\.|$)"), "embedding/head/norm is frozen"),
    (re.compile(r".*\.compressed_indexer(\.|$)"), "IndexPool indexer is frozen"),
    (re.compile(r".*\.mlp\.gate(\.|$)"), "MoE router is frozen"),
    (re.compile(r".*\.engram_layer(\.|$)"), "Engram layer is frozen"),
    (re.compile(r".*(hc_attn_layer|hc_mlp_layer|hc_head)(\.|$)"), "iHC gates are frozen"),
    (re.compile(r"^(model\.)?(vit|visual|vision_tower|dfly_layers|mtp_layers)(\.|$)"), "excluded"),
)


@dataclass(frozen=True)
class Hy41ProviderSlots:
    """Provider hook table reserved for Row 21 Strict operator substitution."""

    mode: str = "eager"
    attention_fn: Callable[..., Tensor] | None = None
    router_fn: Callable[..., tuple[Tensor, Tensor, Tensor]] | None = None
    ihc_fn: Callable[..., Any] | None = None
    engram_fn: Callable[..., Tensor] | None = None
    lora_fn: Callable[..., Tensor] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("eager", "strict"):
            raise Hy41ModelProtocolError(
                f"Unsupported provider mode={self.mode!r}; expected 'eager' or 'strict'"
            )
        has_any_hook = any(
            fn is not None
            for fn in (self.attention_fn, self.router_fn, self.ihc_fn, self.engram_fn, self.lora_fn)
        )
        if self.mode == "eager" and has_any_hook:
            raise Hy41ModelProtocolError(
                "Mixed provider mode forbidden: custom Strict hooks passed with mode='eager'"
            )


class Hy41RMSNorm(nn.Module):
    """FP32-stats RMSNorm matching Hy4.1-flash ``eps = 1e-5``."""

    def __init__(
        self, hidden_size: int, eps: float = 1e-5, *, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rstd).to(x.dtype) * self.weight


@contextlib.contextmanager
def _fp32_exact_context(device_type: str, *, disable_tf32: bool = True):
    """Disable autocast and (on CUDA) cuBLAS/cuDNN TF32, restoring prior flags on exit."""
    with torch.amp.autocast(device_type=device_type, enabled=False):
        if disable_tf32 and device_type == "cuda":
            prev_matmul = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            try:
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul
                torch.backends.cudnn.allow_tf32 = prev_cudnn
        else:
            yield


class _ExactFP32LinearFn(torch.autograd.Function):
    """Autograd-safe FP32 linear that enforces TF32-off in both forward and backward."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None, disable_tf32: bool) -> Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.disable_tf32 = bool(disable_tf32)
        with _fp32_exact_context(x.device.type, disable_tf32=ctx.disable_tf32):
            return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, weight = ctx.saved_tensors
        with _fp32_exact_context(grad_out.device.type, disable_tf32=ctx.disable_tf32):
            grad_x = F.linear(grad_out, weight.t()) if ctx.needs_input_grad[0] else None
            if ctx.needs_input_grad[1]:
                g2 = grad_out.reshape(-1, grad_out.shape[-1])
                x2 = x.reshape(-1, x.shape[-1])
                grad_w = g2.t().matmul(x2)
            else:
                grad_w = None
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0)
            else:
                grad_b = None
        return grad_x, grad_w, grad_b, None


class _ExactFP32MatmulFn(torch.autograd.Function):
    """Autograd-safe FP32 matmul that enforces TF32-off in both forward and backward."""

    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, disable_tf32: bool) -> Tensor:
        ctx.save_for_backward(a, b)
        ctx.disable_tf32 = bool(disable_tf32)
        with _fp32_exact_context(a.device.type, disable_tf32=ctx.disable_tf32):
            return torch.matmul(a, b)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        a, b = ctx.saved_tensors
        with _fp32_exact_context(grad_out.device.type, disable_tf32=ctx.disable_tf32):
            grad_a = (
                torch.matmul(grad_out, b.transpose(-1, -2)) if ctx.needs_input_grad[0] else None
            )
            grad_b = (
                torch.matmul(a.transpose(-1, -2), grad_out) if ctx.needs_input_grad[1] else None
            )
        return grad_a, grad_b, None


def _exact_fp32_linear(
    x: Tensor, weight: Tensor, bias: Tensor | None = None, *, disable_tf32: bool = True
) -> Tensor:
    return _ExactFP32LinearFn.apply(
        x.float(), weight.float(), None if bias is None else bias.float(), disable_tf32
    )


def _exact_fp32_matmul(a: Tensor, b: Tensor, *, disable_tf32: bool = True) -> Tensor:
    return _ExactFP32MatmulFn.apply(a.float(), b.float(), disable_tf32)


def _det_linear(mod: nn.Module, x: Tensor, *, deterministic: bool) -> Tensor:
    """Route FP32 nn.Linear calls through TF32-disabled exact matmul when deterministic=True."""
    if (
        deterministic
        and x.dtype == torch.float32
        and isinstance(mod, nn.Linear)
        and mod.weight.dtype == torch.float32
    ):
        return _exact_fp32_linear(x, mod.weight, mod.bias, disable_tf32=True)
    return mod(x)


def _normalize_seq_lens(seq_lens: Sequence[int] | Tensor, seq_len: int) -> list[int]:
    raw = seq_lens.tolist() if isinstance(seq_lens, Tensor) else list(seq_lens)
    lens = [int(x) for x in raw]
    if any(x < 0 for x in lens):
        raise Hy41ModelProtocolError(f"seq_lens entries must be >= 0, got {lens}")
    if sum(lens) != int(seq_len):
        raise Hy41ModelProtocolError(f"sum(seq_lens)={sum(lens)} != seq_len={seq_len}")
    return lens


class Hy41HyperConnectionPre(nn.Module):
    """Strict autocast-off FP32 4-stream iHC pre/post mix (no Sinkhorn ``comb``)."""

    def __init__(
        self,
        hidden_size: int,
        hc_mult: int,
        hc_magnitude: float,
        hc_eps: float,
        *,
        rms_eps: float = 1e-5,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.hc_mult = int(hc_mult)
        self.hc_magnitude = float(hc_magnitude)
        self.hc_eps = float(hc_eps)
        self.rms_eps = float(rms_eps)
        self.deterministic = bool(deterministic)
        self.hc_fn = nn.Parameter(
            torch.zeros(2 * self.hc_mult, self.hc_mult * hidden_size, dtype=torch.float32)
        )
        self.hc_base = nn.Parameter(torch.zeros(2 * self.hc_mult, dtype=torch.float32))
        self.hc_scale = nn.Parameter(torch.ones(2, dtype=torch.float32))

    def forward(self, hidden_streams: Tensor) -> tuple[Tensor, Tensor]:
        with _fp32_exact_context(hidden_streams.device.type, disable_tf32=self.deterministic):
            flat = hidden_streams.flatten(2).float()
            inv_rms = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
            mixes = _exact_fp32_linear(flat, self.hc_fn, disable_tf32=self.deterministic) * inv_rms
            pre_b, post_b = self.hc_base.float().split(self.hc_mult, dim=-1)
            pre_scale, post_scale = self.hc_scale.float().unbind(0)
            pre_logits, post_logits = mixes.split(self.hc_mult, dim=-1)
            pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + self.hc_eps
            post = (
                self.hc_magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.hc_eps
            )
            out = (pre.unsqueeze(-1) * hidden_streams.float()).sum(dim=2)
        return post, out.to(hidden_streams.dtype)


class Hy41HyperConnectionWrapper(nn.Module):
    """Namespace wrapper giving exact release path ``hc_{attn,mlp}_layer.hc_pre.hc_*``."""

    def __init__(
        self,
        hidden_size: int,
        hc_mult: int,
        hc_magnitude: float,
        hc_eps: float,
        *,
        rms_eps: float = 1e-5,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.hc_pre = Hy41HyperConnectionPre(
            hidden_size,
            hc_mult,
            hc_magnitude,
            hc_eps,
            rms_eps=rms_eps,
            deterministic=deterministic,
        )

    def forward(self, hidden_streams: Tensor) -> tuple[Tensor, Tensor]:
        return self.hc_pre(hidden_streams)


class Hy41HyperHead(nn.Module):
    """Strict autocast-off FP32 final iHC stream collapse before ``model.norm``."""

    def __init__(
        self,
        hidden_size: int,
        hc_mult: int,
        hc_eps: float,
        *,
        rms_eps: float = 1e-5,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.hc_mult = int(hc_mult)
        self.hc_eps = float(hc_eps)
        self.rms_eps = float(rms_eps)
        self.deterministic = bool(deterministic)
        self.hc_head_fn = nn.Parameter(
            torch.zeros(self.hc_mult, self.hc_mult * hidden_size, dtype=torch.float32)
        )
        self.hc_head_base = nn.Parameter(torch.zeros(self.hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(self, hidden_streams: Tensor) -> Tensor:
        with _fp32_exact_context(hidden_streams.device.type, disable_tf32=self.deterministic):
            flat = hidden_streams.flatten(2).float()
            inv_rms = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
            mixes = (
                _exact_fp32_linear(flat, self.hc_head_fn, disable_tf32=self.deterministic) * inv_rms
            )
            pre = torch.sigmoid(mixes * self.hc_head_scale.float() + self.hc_head_base.float())
            pre = pre + self.hc_eps
            out = (pre.unsqueeze(-1) * hidden_streams.float()).sum(dim=2)
        return out.to(hidden_streams.dtype)


class _Hy41EngramTable(nn.Module):
    """Single concatenated embedding table matching ``multi_head_embedding.embedding.weight``."""

    def __init__(self, head_vocab_sizes: Sequence[int], head_dim: int) -> None:
        super().__init__()
        offsets = [0]
        for sz in head_vocab_sizes[:-1]:
            offsets.append(offsets[-1] + int(sz))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False)
        self.embedding = nn.Embedding(sum(int(s) for s in head_vocab_sizes), int(head_dim))

    def forward(self, hash_ids: Tensor) -> Tensor:
        return self.embedding(hash_ids + self.offsets)


class Hy41EngramLayer(nn.Module):
    """Engram n-gram lookup + 4-stream gated residual injection (exact release keys)."""

    def __init__(
        self,
        config: Hy41FlashConfig,
        layer_id_1based: int,
        *,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id_1based)
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.ngram_size = config.engram_max_ngram_size
        self.heads_per_ngram = config.engram_n_head_per_ngram
        self.pad_id = config.engram_pad_id
        self.seed = config.engram_seed
        self.deterministic = bool(deterministic)

        orders = config.engram_layer_head_vocab_sizes[str(self.layer_id)]
        head_vocab_sizes = [int(sz) for order in orders for sz in order]
        self.num_hash_heads = len(head_vocab_sizes)
        head_dim = config.engram_n_embed_per_ngram // self.heads_per_ngram
        engram_size = (self.ngram_size - 1) * config.engram_n_embed_per_ngram
        table_size = int(config.engram_lookup_table_size or config.vocab_size)

        self.register_buffer(
            "head_vocab_sizes", torch.tensor(head_vocab_sizes, dtype=torch.int64), persistent=False
        )
        self.register_buffer("lookup_table", torch.arange(table_size, dtype=torch.int32))
        self.register_buffer(
            "hash_multipliers", self._draw_hash_multipliers(table_size), persistent=False
        )

        self.multi_head_embedding = _Hy41EngramTable(head_vocab_sizes, head_dim)
        self.lookup_per_head_norms = nn.ModuleList(
            [Hy41RMSNorm(head_dim, eps=HY41_ENGRAM_RMSNORM_EPS) for _ in range(self.num_hash_heads)]
        )
        self.value_proj = nn.Linear(engram_size, self.hidden_size, bias=True)
        self.key_projs = nn.ModuleList(
            [nn.Linear(engram_size, self.hidden_size, bias=True) for _ in range(self.hc_mult)]
        )
        self.norm_key = nn.ModuleList(
            [
                Hy41RMSNorm(self.hidden_size, eps=HY41_ENGRAM_RMSNORM_EPS)
                for _ in range(self.hc_mult)
            ]
        )
        self.norm_query = nn.ModuleList(
            [
                Hy41RMSNorm(self.hidden_size, eps=HY41_ENGRAM_RMSNORM_EPS)
                for _ in range(self.hc_mult)
            ]
        )
        self.unified_pre_gamma = nn.Parameter(torch.ones(self.hidden_size))
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.ones(self.hidden_size)) for _ in range(self.hc_mult)]
        )

    def _draw_hash_multipliers(self, compressed_vocab_size: int) -> Tensor:
        half_bound = max(1, np.iinfo(np.int64).max // max(1, compressed_vocab_size) // 2)
        gen = np.random.default_rng(self.seed + 10007 * self.layer_id)
        drawn = gen.integers(0, half_bound, size=self.ngram_size, dtype=np.int64)
        return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)

    def refresh_hash_multipliers(self) -> Tensor:
        """Recompute ``hash_multipliers`` from ``int(lookup_table.max()) + 1``.

        Matches vLLM ``FlashEngramLayout.load_lookup`` so compressed checkpoints
        (where ``lookup_table.max() + 1 < vocab_size``) produce exact hash IDs.
        """
        if self.lookup_table.numel() == 0:
            raise Hy41ModelProtocolError("Engram lookup_table must be non-empty")
        min_val = int(self.lookup_table.min().item())
        max_val = int(self.lookup_table.max().item())
        if min_val < 0:
            raise Hy41ModelProtocolError(
                f"Engram lookup_table contains negative token ID {min_val}"
            )
        compressed_vocab_size = max_val + 1
        mults = self._draw_hash_multipliers(compressed_vocab_size).to(
            device=self.hash_multipliers.device, dtype=self.hash_multipliers.dtype
        )
        self.hash_multipliers.copy_(mults)
        return self.hash_multipliers

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if f"{prefix}lookup_table" in state_dict:
            self.refresh_hash_multipliers()

    def build_ple_input_ids(
        self,
        input_ids: Tensor,
        *,
        position_ids: Tensor | None = None,
        seq_lens: Sequence[int] | Tensor | None = None,
    ) -> Tensor:
        """Build ``[B, S, ngram_size]`` causal shifted n-gram windows isolated at THD boundaries."""
        del position_ids
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if seq_lens is not None:
            lens = _normalize_seq_lens(seq_lens, seq_len)
            parts = [
                torch.arange(length, device=device, dtype=torch.int64)
                for length in lens
                if length > 0
            ]
            local_pos = (
                torch.cat(parts, dim=0).unsqueeze(0).expand(bsz, -1)
                if parts
                else torch.empty((bsz, 0), device=device, dtype=torch.int64)
            )
        else:
            local_pos = (
                torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
            )
        shifts = [input_ids]
        for k in range(1, self.ngram_size):
            pad = torch.full(
                (bsz, k),
                self.pad_id,
                device=device,
                dtype=input_ids.dtype,
            )
            if seq_len > k:
                shifted = torch.cat([pad, input_ids[:, :-k]], dim=1)
            else:
                shifted = pad[:, :seq_len]
            shifted = torch.where(local_pos < k, self.pad_id, shifted)
            shifts.append(shifted)
        return torch.stack(shifts, dim=-1)

    def hash_ngrams(self, ple_input_ids: Tensor) -> Tensor:
        table_size = self.lookup_table.shape[0]
        compressed = self.lookup_table[ple_input_ids.clamp(min=0, max=table_size - 1)]
        valid = (ple_input_ids >= 0) & (ple_input_ids < table_size)
        compressed = torch.where(valid, compressed, self.lookup_table[self.pad_id])
        mixed = compressed.to(torch.int64) * self.hash_multipliers
        out = []
        for order in range(2, self.ngram_size + 1):
            mix = mixed[..., 0]
            for off in range(1, order):
                mix = torch.bitwise_xor(mix, mixed[..., off])
            start = (order - 2) * self.heads_per_ngram
            moduli = self.head_vocab_sizes[start : start + self.heads_per_ngram]
            out.append(mix.unsqueeze(-1) % moduli)
        return torch.cat(out, dim=-1)

    def forward(
        self,
        hidden_streams: Tensor,
        input_ids: Tensor,
        ple_mask: Tensor | None = None,
        *,
        position_ids: Tensor | None = None,
        seq_lens: Sequence[int] | Tensor | None = None,
    ) -> Tensor:
        ple_ids = self.build_ple_input_ids(input_ids, position_ids=position_ids, seq_lens=seq_lens)
        hash_ids = self.hash_ngrams(ple_ids)
        emb = self.multi_head_embedding(hash_ids).to(hidden_streams.dtype)
        emb = torch.stack(
            [norm(emb[:, :, h]) for h, norm in enumerate(self.lookup_per_head_norms)], dim=2
        ).flatten(start_dim=-2)

        gates = []
        scale = self.hidden_size**-0.5
        for s in range(self.hc_mult):
            k = self.norm_key[s](
                _det_linear(self.key_projs[s], emb, deterministic=self.deterministic)
            )
            q = self.norm_query[s](hidden_streams[:, :, s])
            g = (k.float() * q.float()).sum(dim=-1) * scale
            g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
            gates.append(torch.sigmoid(g))
        gates_t = torch.stack(gates, dim=2).unsqueeze(-1)

        val = _det_linear(self.value_proj, emb, deterministic=self.deterministic).float()
        val_norm = val * torch.rsqrt(
            val.pow(2).mean(dim=-1, keepdim=True) + HY41_ENGRAM_RMSNORM_EPS
        )
        main_signal = (val_norm * self.unified_pre_gamma.float()).to(hidden_streams.dtype)
        branch = torch.stack(
            [main_signal.float() * sc.float() for sc in self.unified_per_hc_scales], dim=2
        )
        out = gates_t * main_signal.float().unsqueeze(2) + branch
        valid_tok = (
            (input_ids != self.pad_id) & (input_ids >= 0) & (input_ids < self.lookup_table.shape[0])
        )
        if ple_mask is not None:
            if ple_mask.dtype != torch.bool:
                raise Hy41ModelProtocolError(
                    f"ple_mask must have dtype torch.bool, got {ple_mask.dtype}"
                )
            if tuple(ple_mask.shape) != tuple(hidden_streams.shape[:2]):
                raise Hy41ModelProtocolError(
                    f"ple_mask must have shape {tuple(hidden_streams.shape[:2])}, "
                    f"got {tuple(ple_mask.shape)}"
                )
            valid_tok = valid_tok & ple_mask
        out = out.masked_fill(~valid_tok[:, :, None, None], 0.0)
        return out.to(hidden_streams.dtype)


class Hy41CompressedIndexer(nn.Module):
    """FP32 4-token gated KeyCompressor + MRoPE + per-sample Top-511+own index selector."""

    def __init__(
        self,
        config: Hy41FlashConfig,
        spec: Hy41LayerSpec | None = None,
        *,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.group_size = config.compressed_indexer_compress_ratio
        self.index_topk = config.index_topk
        self.group_topk = config.compressed_indexer_group_topk
        self.rope_dim = spec.qk_rope_head_dim if spec is not None else config.qk_rope_head_dim
        self.rope_theta = spec.rope_theta if spec is not None else config.sparse_rope_theta
        self.mrope_section = spec.mrope_section if spec is not None else config.mrope_section
        self.mrope_interleaved = (
            spec.mrope_interleaved if spec is not None else config.mrope_interleaved
        )
        self.deterministic = bool(deterministic)

        self.query_projection = nn.Linear(
            config.q_lora_rank, self.num_heads * self.head_dim, bias=False
        )
        self.head_weight_projection = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.token_key_projection = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.token_key_norm = Hy41RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.key_value_projection = nn.Linear(
            self.head_dim, self.head_dim, bias=False, dtype=torch.float32
        )
        self.key_gate_projection = nn.Linear(
            self.head_dim, self.head_dim, bias=False, dtype=torch.float32
        )
        self.key_norm = Hy41RMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(
            torch.zeros(self.group_size, self.head_dim, dtype=torch.float32)
        )

    def _apply_indexer_mrope(self, x_bhsd: Tensor, position_ids: Tensor) -> Tensor:
        """Apply Interleaved MRoPE to the trailing rotary channels (last 64 dims in release)."""
        d_total = x_bhsd.shape[-1]
        d_rope = min(self.rope_dim, d_total)
        if d_rope < 2:
            return x_bhsd
        d_rope = (d_rope // 2) * 2
        if d_rope == d_total:
            return _apply_interleaved_mrope(
                x_bhsd,
                position_ids,
                rope_theta=self.rope_theta,
                mrope_section=self.mrope_section,
                mrope_interleaved=self.mrope_interleaved,
            )
        nope = x_bhsd[..., : d_total - d_rope]
        rope = _apply_interleaved_mrope(
            x_bhsd[..., d_total - d_rope :],
            position_ids,
            rope_theta=self.rope_theta,
            mrope_section=self.mrope_section,
            mrope_interleaved=self.mrope_interleaved,
        )
        return torch.cat([nope, rope], dim=-1)

    @torch.no_grad()
    def _select_sample_mask(
        self, hidden_states: Tensor, q_resid: Tensor, position_ids: Tensor
    ) -> Tensor:
        """Select sparse mask ``[B, L, L]`` for a single sample (or dense batch)."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        pos = torch.arange(seq_len, device=device)
        causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # [L, L]
        if seq_len <= self.index_topk:
            return causal.unsqueeze(0).expand(bsz, -1, -1)

        with _fp32_exact_context(device.type, disable_tf32=self.deterministic):
            q = (
                self.query_projection(q_resid)
                .view(bsz, seq_len, self.num_heads, self.head_dim)
                .float()
            )
            # Apply Interleaved MRoPE on last 64 dims of indexer q (matches vLLM indexpool_ops).
            q = self._apply_indexer_mrope(q.transpose(1, 2), position_ids).transpose(1, 2)
            w = self.head_weight_projection(hidden_states).float()  # [B, L, H_idx]
            k_tok = self.token_key_norm(self.token_key_projection(hidden_states)).float()
            num_complete = seq_len // self.group_size
            grouped = k_tok[:, : num_complete * self.group_size].view(
                bsz, num_complete, self.group_size, self.head_dim
            )
            vals = F.linear(grouped, self.key_value_projection.weight.float())
            gates = (
                F.linear(grouped, self.key_gate_projection.weight.float())
                + self.intra_group_ape.float()
            )
            group_keys = self.key_norm((vals * gates.softmax(dim=2)).sum(dim=2)).float()
            # Apply Interleaved MRoPE to pooled group_keys using each group's first-token position
            # (matches vLLM indexpool_prepare.py: first = group * ratio).
            if num_complete > 0:
                group_pos = position_ids[..., 0 : num_complete * self.group_size : self.group_size]
                group_keys = self._apply_indexer_mrope(group_keys.unsqueeze(1), group_pos).squeeze(
                    1
                )

            # Multi-head ReLU weighted group score: [B, L, G] (pure FP32, TF32 disabled).
            head_scores = torch.matmul(
                q.transpose(1, 2), group_keys.unsqueeze(1).transpose(-1, -2)
            ).transpose(1, 2)
            scores = (F.relu(head_scores) * w.unsqueeze(-1)).sum(dim=2)

            q_group = pos // self.group_size  # [L]
            g_idx = torch.arange(num_complete, device=device)  # [G]
            prior_valid = g_idx.unsqueeze(0) < q_group.unsqueeze(1)  # strictly earlier groups
            masked_scores = scores.masked_fill(~prior_valid.unsqueeze(0), float("-inf"))
            prior_budget = max(0, min(self.group_topk - 1, num_complete))
            mask = torch.zeros((bsz, seq_len, seq_len), device=device, dtype=torch.bool)
            if prior_budget > 0:
                top_vals, top_g = masked_scores.sort(dim=-1, descending=True, stable=True)
                top_vals = top_vals[..., :prior_budget]
                top_g = top_g[..., :prior_budget]
                for slot in range(self.group_size):
                    tok_idx = (top_g * self.group_size + slot).clamp(0, seq_len - 1)
                    valid_slot = torch.isfinite(top_vals)
                    mask.scatter_(2, tok_idx, valid_slot | mask.gather(2, tok_idx))
            # Always include causal tokens of the query's sample-relative own group.
            own_group_mask = (pos.unsqueeze(0) // self.group_size == q_group.unsqueeze(1)) & causal
            mask = mask | own_group_mask.unsqueeze(0)
            return mask & causal.unsqueeze(0)

    @torch.no_grad()
    def select_mask(
        self,
        hidden_states: Tensor,
        q_resid: Tensor,
        position_ids: Tensor | None = None,
        *,
        seq_lens: Sequence[int] | Tensor | None = None,
    ) -> Tensor:
        """Return boolean ``[B, S, S]`` sample-isolated causal sparse mask."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        if seq_lens is not None and bsz != 1:
            raise Hy41ModelProtocolError(
                f"Packed seq_lens requires batch size 1, got batch size {bsz}"
            )
        lens = _normalize_seq_lens(seq_lens, seq_len) if seq_lens is not None else None
        if position_ids is None:
            if lens is not None:
                parts = [
                    torch.arange(length, device=device, dtype=torch.int64)
                    for length in lens
                    if length > 0
                ]
                position_ids = (
                    torch.cat(parts, dim=0).unsqueeze(0)
                    if parts
                    else torch.empty((1, 0), device=device, dtype=torch.int64)
                )
            else:
                position_ids = (
                    torch.arange(seq_len, device=device, dtype=torch.int64)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                )

        if lens is None:
            return self._select_sample_mask(hidden_states, q_resid, position_ids)

        if len(lens) == 1:
            return self._select_sample_mask(hidden_states, q_resid, position_ids)

        # Evaluate each packed sample strictly within its own [a, b) boundary so 4-token
        # groups never cross sample boundaries and samples never compete for Top-511 budget.
        full_mask = torch.zeros((bsz, seq_len, seq_len), device=device, dtype=torch.bool)
        offset = 0
        for length in lens:
            if length > 0:
                end = offset + length
                pos_slice = position_ids[..., offset:end]
                full_mask[:, offset:end, offset:end] = self._select_sample_mask(
                    hidden_states[:, offset:end],
                    q_resid[:, offset:end],
                    pos_slice,
                )
                offset = end
        return full_mask


def _apply_interleaved_mrope(
    x: Tensor,
    position_ids: Tensor,
    *,
    rope_theta: float,
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool = True,
) -> Tensor:
    """Apply interleaved paired rotation ``(2i, 2i+1)`` in FP32 to ``[B, H, S, D_rope]``."""
    bsz, _, seq_len, d_rope = x.shape
    half_d = d_rope // 2
    device = x.device
    if position_ids.ndim == 2:
        pos_3d = position_ids.unsqueeze(0).expand(3, -1, -1)
    elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
        pos_3d = position_ids
    else:
        raise Hy41ModelProtocolError(
            f"position_ids must be [B, S] or [3, B, S], got {tuple(position_ids.shape)}"
        )
    if pos_3d.shape[1] not in (1, bsz) or pos_3d.shape[2] != seq_len:
        raise Hy41ModelProtocolError(
            f"position_ids shape {tuple(position_ids.shape)} incompatible with "
            f"(B={bsz}, S={seq_len})"
        )
    if pos_3d.shape[1] == 1 and bsz > 1:
        pos_3d = pos_3d.expand(3, bsz, seq_len)

    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, d_rope, 2, device=device, dtype=torch.float64) / d_rope)
    )
    # Build axis assignment matching Transformers #50903 / vLLM indexpool_ops `[12, 10, 10]`.
    s0, s1, s2 = mrope_section
    axes = []
    if mrope_interleaved:
        c0 = c1 = c2 = 0
        while len(axes) < half_d:
            if c0 < s0:
                axes.append(0)
                c0 += 1
            if len(axes) < half_d and c1 < s1:
                axes.append(1)
                c1 += 1
            if len(axes) < half_d and c2 < s2:
                axes.append(2)
                c2 += 1
            if len(axes) < half_d and c0 >= s0 and c1 >= s1 and c2 >= s2:
                axes.append(0)
    else:
        axes = ([0] * s0 + [1] * s1 + [2] * s2)[:half_d]
        if len(axes) < half_d:
            axes.extend([0] * (half_d - len(axes)))
    axis_t = torch.tensor(axes, device=device, dtype=torch.int64)  # [half_d]
    # Gather per-pair position from pos_3d [3, B, S] -> [B, S, half_d]
    pos_sel = pos_3d[axis_t].permute(1, 2, 0).to(torch.float64)  # [B, S, half_d]
    freqs = (pos_sel * inv_freq.view(1, 1, half_d)).float()
    cos = freqs.cos().unsqueeze(1)  # [B, 1, S, half_d]
    sin = freqs.sin().unsqueeze(1)
    xf = x.float()
    even = xf[..., 0::2]
    odd = xf[..., 1::2]
    out_even = even * cos - odd * sin
    out_odd = odd * cos + even * sin
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(x.dtype)


class Hy41GatedMLA(nn.Module):
    """Hy4.1-flash Gated MLA supporting both IndexPool Sparse and SWA-512 layers."""

    def __init__(
        self,
        config: Hy41FlashConfig,
        spec: Hy41LayerSpec,
        *,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.spec = spec
        self.deterministic = bool(deterministic)
        self.num_heads = spec.num_attention_heads
        self.qk_nope_head_dim = spec.qk_nope_head_dim
        self.qk_rope_head_dim = spec.qk_rope_head_dim
        self.qk_head_dim = spec.qk_head_dim
        self.v_head_dim = spec.v_head_dim
        self.scale = self.qk_head_dim**-0.5

        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_layernorm = Hy41RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, config.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = Hy41RMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.linear_gate = nn.Linear(
            config.hidden_size, self.num_heads * self.v_head_dim, bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)
        self.post_proj_norm = Hy41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.learnable_sink_param = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.compressed_indexer = (
            Hy41CompressedIndexer(config, spec, deterministic=self.deterministic)
            if spec.is_sparse
            else None
        )

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        *,
        sample_mask: Tensor | None = None,
        seq_lens: Sequence[int] | Tensor | None = None,
        providers: Hy41ProviderSlots | None = None,
    ) -> Tensor:
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        gate = _det_linear(self.linear_gate, hidden_states, deterministic=self.deterministic).view(
            bsz, seq_len, self.num_heads, self.v_head_dim
        )
        q_resid = self.q_a_layernorm(
            _det_linear(self.q_a_proj, hidden_states, deterministic=self.deterministic)
        )
        q = (
            _det_linear(self.q_b_proj, q_resid, deterministic=self.deterministic)
            .view(bsz, seq_len, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        kv_a = _det_linear(self.kv_a_proj_with_mqa, hidden_states, deterministic=self.deterministic)
        kv_latent, k_rope = torch.split(
            kv_a, [self.config.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        kv_latent = self.kv_a_layernorm(kv_latent)
        k_rope = k_rope.view(bsz, 1, seq_len, self.qk_rope_head_dim)

        q_rope = _apply_interleaved_mrope(
            q_rope,
            position_ids,
            rope_theta=self.spec.rope_theta,
            mrope_section=self.spec.mrope_section,
            mrope_interleaved=self.spec.mrope_interleaved,
        )
        k_rope = _apply_interleaved_mrope(
            k_rope,
            position_ids,
            rope_theta=self.spec.rope_theta,
            mrope_section=self.spec.mrope_section,
            mrope_interleaved=self.spec.mrope_interleaved,
        )

        kv_b = _det_linear(self.kv_b_proj, kv_latent, deterministic=self.deterministic).view(
            bsz, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        kv_b = kv_b.transpose(1, 2)
        k_nope, v = torch.split(kv_b, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_full = torch.cat([k_nope, k_rope.expand(-1, self.num_heads, -1, -1)], dim=-1)
        q_full = torch.cat([q_nope, q_rope], dim=-1)

        if providers is not None and providers.attention_fn is not None:
            attn_out = providers.attention_fn(
                q_full, k_full, v, self.learnable_sink_param, self.spec, sample_mask
            )
        else:
            pos = torch.arange(seq_len, device=device)
            if self.spec.is_swa:
                w = self.config.sliding_window
                valid = (pos.unsqueeze(0) <= pos.unsqueeze(1)) & (
                    pos.unsqueeze(0) >= (pos.unsqueeze(1) - (w - 1))
                )
                valid_b = valid.unsqueeze(0).expand(bsz, -1, -1)
            else:
                assert self.compressed_indexer is not None
                valid_b = self.compressed_indexer.select_mask(
                    hidden_states, q_resid, position_ids, seq_lens=seq_lens
                )
            if sample_mask is not None:
                valid_b = valid_b & sample_mask

            with _fp32_exact_context(device.type, disable_tf32=self.deterministic):
                scores = (
                    _exact_fp32_matmul(
                        q_full, k_full.transpose(-1, -2), disable_tf32=self.deterministic
                    )
                    * self.scale
                )
                scores = scores.masked_fill(~valid_b.unsqueeze(1), float("-inf"))
                sink_col = (
                    self.learnable_sink_param.float()
                    .view(1, self.num_heads, 1, 1)
                    .expand(bsz, self.num_heads, seq_len, 1)
                )
                aug = torch.cat([scores, sink_col], dim=-1)
                probs = torch.softmax(aug, dim=-1)[..., :-1]
                attn_out = _exact_fp32_matmul(probs, v, disable_tf32=self.deterministic).to(
                    hidden_states.dtype
                )

        attn_out = attn_out.transpose(1, 2)  # [B, S, H, D_v]
        gated = (attn_out.float() * torch.sigmoid(gate.float())).to(hidden_states.dtype)
        proj = _det_linear(
            self.o_proj,
            gated.reshape(bsz, seq_len, self.num_heads * self.v_head_dim),
            deterministic=self.deterministic,
        )
        return self.post_proj_norm(proj)


class Hy41DenseMLP(nn.Module):
    """Plain SwiGLU MLP used for both Dense layer-0 and MoE ``shared_experts``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        with_post_norm: bool,
        rms_norm_eps: float = 1e-5,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.deterministic = bool(deterministic)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.post_fc2_norm = Hy41RMSNorm(hidden_size, eps=rms_norm_eps) if with_post_norm else None

    def forward(self, x: Tensor) -> Tensor:
        gate = _det_linear(self.gate_proj, x, deterministic=self.deterministic)
        up = _det_linear(self.up_proj, x, deterministic=self.deterministic)
        out = _det_linear(self.down_proj, F.silu(gate) * up, deterministic=self.deterministic)
        if self.post_fc2_norm is not None:
            out = self.post_fc2_norm(out)
        return out


class Hy41TopkRouter(nn.Module):
    """FP32 linear + sigmoid + selection-only ``e_score_correction_bias`` Top-K router."""

    def __init__(self, config: Hy41FlashConfig, *, deterministic: bool = True) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.deterministic = bool(deterministic)
        self.weight = nn.Parameter(
            torch.zeros(self.num_experts, config.hidden_size, dtype=torch.float32)
        )
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32)
        )

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        with _fp32_exact_context(hidden_states.device.type, disable_tf32=self.deterministic):
            logits = _exact_fp32_linear(hidden_states, self.weight, disable_tf32=self.deterministic)
            scores = torch.sigmoid(logits)
            biased = scores + self.e_score_correction_bias.float()
            _, order = biased.sort(dim=-1, descending=True, stable=True)
            topk_indices = order[..., : self.top_k]
            topk_weights = scores.gather(-1, topk_indices)
            if self.norm_topk_prob:
                topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
            topk_weights = topk_weights * self.routed_scaling_factor
        return logits, topk_weights, topk_indices


class Hy41RoutedExperts(nn.Module):
    """Packed latent-space routed experts with asymmetric Clamp-SwiGLU & unmerged LoRA hook."""

    def __init__(self, config: Hy41FlashConfig, *, deterministic: bool = True) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.latent_dim = config.routed_expert_hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.swiglu_limit = config.swiglu_limit
        self.deterministic = bool(deterministic)
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.latent_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.latent_dim, self.intermediate_dim)
        )
        nn.init.normal_(self.gate_up_proj, std=0.02)
        nn.init.normal_(self.down_proj, std=0.02)
        self._lora_adapters: dict[tuple[int, str], Hy41LoraDelta] = {}

    def _apply_expert_proj(self, x: Tensor, weight: Tensor, expert: int, leaf: str) -> Tensor:
        if self.deterministic and x.dtype == torch.float32 and weight.dtype == torch.float32:
            base = _exact_fp32_linear(x, weight, disable_tf32=True)
        else:
            base = F.linear(x, weight)
        adapter = self._lora_adapters.get((expert, leaf))
        if adapter is None:
            return base
        return adapter.add_to(x, base)

    def forward(self, hidden: Tensor, topk_indices: Tensor, topk_weights: Tensor) -> Tensor:
        out = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32)
        for e in topk_indices.unique().tolist():
            tok_idx, slot_idx = torch.where(topk_indices == e)
            x = hidden[tok_idx]
            gate_w, up_w = self.gate_up_proj[e].chunk(2, dim=0)
            gate = self._apply_expert_proj(x, gate_w, e, "gate_proj").clamp(max=self.swiglu_limit)
            up = self._apply_expert_proj(x, up_w, e, "up_proj").clamp(
                min=-self.swiglu_limit, max=self.swiglu_limit
            )
            act = F.silu(gate) * up
            y = self._apply_expert_proj(act, self.down_proj[e], e, "down_proj")
            out.index_add_(0, tok_idx, (y.float() * topk_weights[tok_idx, slot_idx, None].float()))
        return out.to(hidden.dtype)


class Hy41LatentMoE(nn.Module):
    """Hy4.1-flash Latent MoE block (exact release submodule names)."""

    def __init__(self, config: Hy41FlashConfig, *, deterministic: bool = True) -> None:
        super().__init__()
        self.deterministic = bool(deterministic)
        self.gate = Hy41TopkRouter(config, deterministic=deterministic)
        self.routed_expert_down_proj = nn.Linear(
            config.hidden_size, config.routed_expert_hidden_size, bias=False
        )
        self.experts = Hy41RoutedExperts(config, deterministic=deterministic)
        self.routed_expert_up_proj = nn.Linear(
            config.routed_expert_hidden_size, config.hidden_size, bias=False
        )
        shared_width = config.moe_intermediate_size * config.n_shared_experts
        self.shared_experts = Hy41DenseMLP(
            config.hidden_size,
            shared_width,
            with_post_norm=False,
            rms_norm_eps=config.rms_norm_eps,
            deterministic=deterministic,
        )
        self.combine_output_norm = Hy41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: Tensor, providers: Hy41ProviderSlots | None = None) -> Tensor:
        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, orig_shape[-1])
        if providers is not None and providers.router_fn is not None:
            _, topk_weights, topk_indices = providers.router_fn(flat, self.gate)
        else:
            _, topk_weights, topk_indices = self.gate(flat)
        latent_in = _det_linear(
            self.routed_expert_down_proj, flat, deterministic=self.deterministic
        )
        routed_latent = self.experts(latent_in, topk_indices, topk_weights)
        routed_out = _det_linear(
            self.routed_expert_up_proj, routed_latent, deterministic=self.deterministic
        )
        combined = routed_out + self.shared_experts(flat)
        return self.combine_output_norm(combined).reshape(*orig_shape)


class Hy41DecoderLayer(nn.Module):
    """Single Hy4.1-flash decoder block operating on 4-stream iHC residual state."""

    def __init__(
        self,
        config: Hy41FlashConfig,
        spec: Hy41LayerSpec,
        *,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.input_layernorm = Hy41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Hy41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hc_attn_layer = Hy41HyperConnectionWrapper(
            config.hidden_size,
            config.hc_mult,
            config.hc_magnitude,
            config.hc_eps,
            rms_eps=config.rms_norm_eps,
            deterministic=deterministic,
        )
        self.hc_mlp_layer = Hy41HyperConnectionWrapper(
            config.hidden_size,
            config.hc_mult,
            config.hc_magnitude,
            config.hc_eps,
            rms_eps=config.rms_norm_eps,
            deterministic=deterministic,
        )
        self.self_attn = Hy41GatedMLA(config, spec, deterministic=deterministic)
        if spec.is_dense_mlp:
            self.mlp: nn.Module = Hy41DenseMLP(
                config.hidden_size,
                config.intermediate_size,
                with_post_norm=True,
                rms_norm_eps=config.rms_norm_eps,
                deterministic=deterministic,
            )
        else:
            self.mlp = Hy41LatentMoE(config, deterministic=deterministic)
        self.engram_layer = (
            Hy41EngramLayer(config, spec.engram_layer_id_1based, deterministic=deterministic)
            if spec.has_engram and spec.engram_layer_id_1based is not None
            else None
        )

    def forward(
        self,
        hidden_streams: Tensor,
        position_ids: Tensor,
        input_ids: Tensor,
        *,
        ple_mask: Tensor | None = None,
        sample_mask: Tensor | None = None,
        seq_lens: Sequence[int] | Tensor | None = None,
        providers: Hy41ProviderSlots | None = None,
    ) -> Tensor:
        dtype = hidden_streams.dtype
        if self.engram_layer is not None:
            hidden_streams = hidden_streams + self.engram_layer(
                hidden_streams,
                input_ids,
                ple_mask=ple_mask,
                position_ids=position_ids,
                seq_lens=seq_lens,
            )

        residual = hidden_streams
        post, attn_in = self.hc_attn_layer(hidden_streams)
        attn_in = self.input_layernorm(attn_in)
        attn_out = self.self_attn(
            attn_in,
            position_ids,
            sample_mask=sample_mask,
            seq_lens=seq_lens,
            providers=providers,
        )
        hidden_streams = (
            post.float().unsqueeze(-1) * attn_out.float().unsqueeze(-2) + residual.float()
        ).to(dtype)

        residual = hidden_streams
        post, mlp_in = self.hc_mlp_layer(hidden_streams)
        mlp_in = self.post_attention_layernorm(mlp_in)
        if isinstance(self.mlp, Hy41LatentMoE):
            mlp_out = self.mlp(mlp_in, providers=providers)
        else:
            mlp_out = self.mlp(mlp_in)
        hidden_streams = (
            post.float().unsqueeze(-1) * mlp_out.float().unsqueeze(-2) + residual.float()
        ).to(dtype)
        return hidden_streams


class _Hy41TextBackbone(nn.Module):
    """Inner ``model.*`` container matching official release ``state_dict`` hierarchy."""

    def __init__(self, config: Hy41FlashConfig, *, deterministic: bool = True) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Hy41DecoderLayer(config, spec, deterministic=deterministic)
                for spec in config.layer_specs
            ]
        )
        self.hc_head = Hy41HyperHead(
            config.hidden_size,
            config.hc_mult,
            config.hc_eps,
            rms_eps=config.rms_norm_eps,
            deterministic=deterministic,
        )
        self.norm = Hy41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Hy41LoraDelta(nn.Module):
    """Unmerged LoRA delta ``base + (alpha / rank) * B(A(x))`` (FP32 accumulation)."""

    def __init__(
        self,
        target_name: str,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise Hy41ModelProtocolError(f"LoRA rank must be >= 1, got {rank}")
        self.target_name = target_name
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.deterministic = bool(deterministic)
        self.lora_a = nn.Parameter(
            torch.empty(self.rank, self.in_features, device=device, dtype=dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.out_features, self.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def add_to(self, x: Tensor, base_out: Tensor) -> Tensor:
        with _fp32_exact_context(x.device.type, disable_tf32=self.deterministic):
            mid = _exact_fp32_linear(x, self.lora_a, disable_tf32=self.deterministic)
            delta = _exact_fp32_linear(mid, self.lora_b, disable_tf32=self.deterministic)
            return (base_out.float() + self.scale * delta).to(base_out.dtype)


class Hy41UnmergedLoraLinear(nn.Module):
    """Wrap an existing ``nn.Linear`` without merging weights (base stays frozen)."""

    def __init__(self, base: nn.Linear, adapter: Hy41LoraDelta) -> None:
        super().__init__()
        self.base = base
        self.adapter = adapter

    @property
    def weight(self) -> nn.Parameter:
        return self.base.weight

    def forward(self, x: Tensor) -> Tensor:
        base_out = _det_linear(self.base, x, deterministic=self.adapter.deterministic)
        return self.adapter.add_to(x, base_out)


def _check_lora_target_allowed(target_name: str) -> None:
    for pat, reason in _FROZEN_LORA_PATTERNS:
        if pat.match(target_name):
            raise Hy41ModelProtocolError(f"LoRA target {target_name!r} is forbidden ({reason})")


def _build_packed_sample_mask(seq_lens: Sequence[int] | Tensor, device: torch.device) -> Tensor:
    lens = [int(x) for x in (seq_lens.tolist() if isinstance(seq_lens, Tensor) else seq_lens)]
    total = sum(lens)
    sample_ids = torch.empty(total, device=device, dtype=torch.int64)
    offset = 0
    for sid, length in enumerate(lens):
        sample_ids[offset : offset + length] = sid
        offset += length
    return (sample_ids.unsqueeze(0) == sample_ids.unsqueeze(1)).unsqueeze(0)  # [1, T, T]


class Hy41FlashModel(nn.Module):
    """Native Megatron-Lite Hy4.1-flash text model (RFC #1408 row 23, I1)."""

    def __init__(
        self,
        config: Hy41FlashConfig,
        *,
        providers: Hy41ProviderSlots | None = None,
        deterministic: bool = True,
        recompute_layers: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.providers = providers or Hy41ProviderSlots(mode="eager")
        self.deterministic = bool(deterministic)
        self.recompute_layers = bool(recompute_layers)
        self.model = _Hy41TextBackbone(config, deterministic=self.deterministic)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self._lora_modules = nn.ModuleDict()
        self._attached_lora_targets: dict[str, Hy41LoraDelta] = {}

    def _init_streams(self, token_emb: Tensor) -> Tensor:
        # Repeat embedded token across hc_mult parallel residual streams: [B, S, hc_mult, H]
        return token_emb.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

    def attach_unmerged_lora(
        self,
        target_names: Sequence[str],
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dtype: torch.dtype = torch.float32,
        init_b_std: float = 0.0,
    ) -> dict[str, Hy41LoraDelta]:
        """Attach unmerged LoRA adapters atomically on canonical release target names."""
        if not target_names:
            raise Hy41ModelProtocolError("target_names must be non-empty")
        expert_re = re.compile(
            r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$"
        )
        # Phase 1: validate and resolve every target BEFORE mutating any submodule.
        seen_batch: set[str] = set()
        planned: list[tuple[str, str, Any]] = []
        for name in target_names:
            _check_lora_target_allowed(name)
            if name in self._attached_lora_targets or name in seen_batch:
                raise Hy41ModelProtocolError(f"Duplicate LoRA target {name!r}")
            seen_batch.add(name)
            em = expert_re.match(name)
            if em is not None:
                layer_idx, exp_idx, leaf = int(em.group(1)), int(em.group(2)), em.group(3)
                if layer_idx < 0 or layer_idx >= len(self.model.layers):
                    raise Hy41ModelProtocolError(
                        f"Layer index {layer_idx} out of range [0, {len(self.model.layers)}) "
                        f"in LoRA target {name!r}"
                    )
                layer = self.model.layers[layer_idx]
                if not isinstance(layer.mlp, Hy41LatentMoE):
                    raise Hy41ModelProtocolError(f"Layer {layer_idx} is dense, not MoE: {name!r}")
                experts = layer.mlp.experts
                if exp_idx < 0 or exp_idx >= experts.num_experts:
                    raise Hy41ModelProtocolError(f"Expert index out of range in {name!r}")
                in_f = experts.intermediate_dim if leaf == "down_proj" else experts.latent_dim
                out_f = experts.latent_dim if leaf == "down_proj" else experts.intermediate_dim
                delta = Hy41LoraDelta(
                    name,
                    in_f,
                    out_f,
                    rank,
                    alpha,
                    device=experts.down_proj.device,
                    dtype=dtype,
                    deterministic=self.deterministic,
                )
                if init_b_std > 0.0:
                    nn.init.normal_(delta.lora_b, std=init_b_std)
                planned.append(("expert", name, (experts, exp_idx, leaf, delta)))
                continue

            parent_path, _, leaf_attr = name.rpartition(".")
            try:
                parent = self.get_submodule(parent_path)
            except AttributeError as exc:
                raise Hy41ModelProtocolError(f"Unknown Hy4.1-flash LoRA target {name!r}") from exc
            mod = getattr(parent, leaf_attr, None)
            if not isinstance(mod, nn.Linear):
                raise Hy41ModelProtocolError(
                    f"LoRA target {name!r} resolved to {type(mod).__name__}, expected nn.Linear"
                )
            delta = Hy41LoraDelta(
                name,
                mod.in_features,
                mod.out_features,
                rank,
                alpha,
                device=mod.weight.device,
                dtype=dtype,
                deterministic=self.deterministic,
            )
            if init_b_std > 0.0:
                nn.init.normal_(delta.lora_b, std=init_b_std)
            planned.append(("linear", name, (parent, leaf_attr, mod, delta)))

        # Phase 2: commit all attachments atomically.
        attached: dict[str, Hy41LoraDelta] = {}
        for kind, name, payload in planned:
            if kind == "expert":
                experts, exp_idx, leaf, delta = payload
                experts._lora_adapters[(exp_idx, leaf)] = delta
                self._lora_modules[name.replace(".", "__")] = delta
                self._attached_lora_targets[name] = delta
                attached[name] = delta
            else:
                parent, leaf_attr, mod, delta = payload
                setattr(parent, leaf_attr, Hy41UnmergedLoraLinear(mod, delta))
                self._attached_lora_targets[name] = delta
                attached[name] = delta
        return attached

    def freeze_base_and_engram(self) -> list[nn.Parameter]:
        """Freeze every base and Engram parameter; return only trainable LoRA parameters."""
        trainable: list[nn.Parameter] = []
        lora_param_ids: set[int] = set()
        for delta in self._attached_lora_targets.values():
            delta.lora_a.requires_grad_(True)
            delta.lora_b.requires_grad_(True)
            lora_param_ids.add(id(delta.lora_a))
            lora_param_ids.add(id(delta.lora_b))
            trainable.extend([delta.lora_a, delta.lora_b])
        for param in self.parameters():
            if id(param) not in lora_param_ids:
                param.requires_grad_(False)
        return trainable

    def export_unmerged_lora_tensors(self, *, cpu: bool = True) -> dict[str, Tensor]:
        """Export PEFT-compatible ``base_model.model.<target>.lora_{A,B}.weight`` tensors."""
        out: dict[str, Tensor] = {}
        for name, delta in sorted(self._attached_lora_targets.items()):
            a = delta.lora_a.detach()
            b = delta.lora_b.detach()
            if cpu:
                a = a.cpu()
                b = b.cpu()
            out[f"base_model.model.{name}.lora_A.weight"] = a.contiguous()
            out[f"base_model.model.{name}.lora_B.weight"] = b.contiguous()
        return out

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor | None = None,
        *,
        labels: Tensor | None = None,
        loss_mask: Tensor | None = None,
        temperature: float = 1.0,
        calculate_entropy: bool = False,
        ple_mask: Tensor | None = None,
        seq_lens: Sequence[int] | Tensor | None = None,
    ) -> dict[str, Any]:
        """Run Hy4.1-flash forward and compute FP32 shifted selected-token log-probs & loss."""
        was_1d = input_ids.ndim == 1
        if was_1d:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2:
            raise Hy41ModelProtocolError(
                f"input_ids must be 1D [T] or 2D [B, S], got {tuple(input_ids.shape)}"
            )
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if position_ids is not None and bsz == 1:
            if position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)
            elif (
                position_ids.ndim == 2
                and position_ids.shape[0] == 3
                and position_ids.shape[1] == seq_len
            ):
                position_ids = position_ids.unsqueeze(1)

        if seq_lens is not None:
            if bsz != 1:
                raise Hy41ModelProtocolError(
                    f"Packed seq_lens requires batch size 1, got batch size {bsz}"
                )
            lens = _normalize_seq_lens(seq_lens, seq_len)
        else:
            lens = None

        if position_ids is None:
            if lens is not None:
                pos_parts = [
                    torch.arange(length, device=device, dtype=torch.int64)
                    for length in lens
                    if length > 0
                ]
                position_ids = (
                    torch.cat(pos_parts, dim=0).unsqueeze(0)
                    if pos_parts
                    else torch.empty((1, 0), device=device, dtype=torch.int64)
                )
            else:
                position_ids = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
                position_ids = position_ids.expand(bsz, -1)

        sample_mask = _build_packed_sample_mask(lens, device) if lens is not None else None
        if ple_mask is None:
            ple_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
        else:
            if was_1d and ple_mask.ndim == 1:
                ple_mask = ple_mask.unsqueeze(0)
            if ple_mask.dtype != torch.bool:
                raise Hy41ModelProtocolError(
                    f"ple_mask must have dtype torch.bool, got {ple_mask.dtype}"
                )
            if tuple(ple_mask.shape) != (bsz, seq_len):
                raise Hy41ModelProtocolError(
                    f"ple_mask must have shape {(bsz, seq_len)}, got {tuple(ple_mask.shape)}"
                )

        hidden = self.model.embed_tokens(input_ids)
        streams = self._init_streams(hidden)
        for layer in self.model.layers:
            if self.recompute_layers and torch.is_grad_enabled():
                streams = torch_checkpoint.checkpoint(
                    lambda s, _layer=layer: _layer(
                        s,
                        position_ids,
                        input_ids,
                        ple_mask=ple_mask,
                        sample_mask=sample_mask,
                        seq_lens=seq_lens,
                        providers=self.providers,
                    ),
                    streams,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                streams = layer(
                    streams,
                    position_ids,
                    input_ids,
                    ple_mask=ple_mask,
                    sample_mask=sample_mask,
                    seq_lens=seq_lens,
                    providers=self.providers,
                )
        collapsed = self.model.hc_head(streams)
        normed = self.model.norm(collapsed)

        # Mandatory FP32 LM head (`enable_lm_head_fp32=True`, TF32 disabled when deterministic).
        with _fp32_exact_context(device.type, disable_tf32=self.deterministic):
            logits = _exact_fp32_linear(
                normed, self.lm_head.weight, disable_tf32=self.deterministic
            )
            if float(temperature) != 1.0:
                logits = logits / float(temperature)

            result: dict[str, Any] = {"logits": logits}
            if labels is not None:
                if labels.ndim == 1:
                    labels = labels.unsqueeze(0)
                safe_labels = labels.clamp(min=0, max=self.config.vocab_size - 1)
                log_sm = F.log_softmax(logits, dim=-1)
                selected = log_sm.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                valid_lbl = labels >= 0
                if loss_mask is not None:
                    mask = loss_mask.reshape_as(selected).float() * valid_lbl.float()
                else:
                    mask = valid_lbl.float()
                log_probs = torch.where(valid_lbl, selected, torch.zeros_like(selected))
                denom = mask.sum().clamp_min(1.0)
                loss = -(log_probs * mask).sum() / denom
                result["log_probs"] = log_probs
                result["loss"] = loss
                if calculate_entropy:
                    probs = log_sm.exp()
                    result["entropy"] = -(probs * log_sm).sum(dim=-1)
        return result


__all__ = [
    "CONTRACT",
    "HY41_ENGRAM_RMSNORM_EPS",
    "Hy41CompressedIndexer",
    "Hy41DecoderLayer",
    "Hy41DenseMLP",
    "Hy41EngramLayer",
    "Hy41FlashModel",
    "Hy41GatedMLA",
    "Hy41HyperConnectionPre",
    "Hy41HyperConnectionWrapper",
    "Hy41HyperHead",
    "Hy41LatentMoE",
    "Hy41LoraDelta",
    "Hy41ProviderSlots",
    "Hy41RMSNorm",
    "Hy41RoutedExperts",
    "Hy41TopkRouter",
    "Hy41UnmergedLoraLinear",
]
