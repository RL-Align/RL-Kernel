# SPDX-License-Identifier: Apache-2.0
"""QW4-07: Minimal reduced-layer Qwen4 bringup harness (CPU + CUDA H20/H200 readiness).

Local CPU verification (macOS / Linux without GPU) validates:
- ``qwen4_moe`` -> ``qwen4_exp`` registration against upstream VeOmni ``Registry`` semantics
  (``MODELING_REGISTRY`` / ``MODEL_CONFIG_REGISTRY``) and fail-closed offload guards
- Official 40-layer Qwen4-35B-A3B config & QW4-05 precision profile gating
- QSA post-QK-norm, post-RoPE NVFP4 K/V fake-quant bit-exactness, ``veomni_qsa_attn``
  execution wrapping, QW4-21 CUDA symbol delegation, and STE gradients
- Exact upstream frozen PLE shard-table matching (``ple.ple_embedding.ngram_embedding.shard_0``)
  leaving trainable PLE projections unfrozen
- Reduced 4-layer (3 GDN + 1 QSA, 4-stream HC, frozen layer-2 PLE, MoE + shared expert,
  untied LM head) forward/backward/1-step optimizer & logits/logprob determinism
- Official Qwen4 ``enable_thinking`` & ``reasoning_effort`` template parity vs Jinja2

CUDA H20/H200 + live verl/VeOmni verification (requires GPU + real checkpoint):
1. Environment prerequisites:
   - PyTorch with CUDA 12.8+, ``verl`` >= PR #8825, ``VeOmni`` >= PR #1497,
     ``vLLM`` >= PR #71659 (or ``vllm/vllm-openai:qwen4`` image)
   - Official ``Qwen/Qwen4-35B-A3B`` checkpoint (HF rev ``849378c8db0d4537b7c6731738147378729d8920``
     or ModelScope rev ``04cbdb17f3178938b2528c7056c7115056fa285c``)
2. Call ``preflight_cuda_veomni_environment()`` on the H20/H200 node to verify
   installed ``torch.cuda``, ``veomni``, ``verl``, and ``vllm`` packages.
3. Register ``qwen4_moe`` on live VeOmni registries with ``enable_fsdp_offload=False``:
   ``register_qwen4_verl_veomni(VeOmniBringupConfig(kv_fp4_enabled=True))``
4. Prepare the built VeOmni model with ``prepare_qwen4_veomni_model(model, bringup_config)``
   to freeze exact PLE shard tables and wrap ``veomni_qsa_attn`` with NVFP4 K/V fake-quant.
5. Run 1-step VeOmni forward/backward/optimizer smoke + ``rollout_logprob_diff.py --backend veomni``
   against vLLM BF16 + NVFP4 KV cache (``BF16_KV_FP4`` release profile) and compare against
   ``BF16_KV_FP4_OFF`` diagnostic baseline.
"""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.integrations.qwen4.verl_veomni.kv_fp4 import DEFAULT_KV_RECIPE_ID, QsaKvProvenance
from rl_engine.integrations.qwen4.verl_veomni.registration import (
    VeOmniBringupConfig,
    is_ple_table,
    prepare_qwen4_veomni_model,
)


@dataclass(frozen=True)
class ReducedQwen4Config:
    """Reduced-scale Qwen4 config preserving the 3:1 GDN:QSA ratio, HC, PLE, and MoE layout.

    Marked ``reduced_smoke=True`` so it can never be confused with full 40-layer Qwen4-35B-A3B.
    """

    vocab_size: int = 256
    hidden_size: int = 64
    num_hidden_layers: int = 4
    layer_types: tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    hc_count: int = 4
    hc_lowrank: int = 16
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_vocab_size: int = 128
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    partial_rotary_factor: float = 0.25
    linear_conv_kernel_dim: int = 4
    num_experts: int = 4
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 32
    shared_expert_intermediate_size: int = 32
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    kv_fp4_enabled: bool = True
    kv_recipe_id: str | None = DEFAULT_KV_RECIPE_ID
    kv_ste_mode: str = "identity"
    reduced_smoke: bool = True

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("len(layer_types) must equal num_hidden_layers.")
        if self.head_dim % 16 != 0:
            raise ValueError(f"head_dim must be a multiple of 16 for NVFP4, got {self.head_dim}.")
        if self.tie_word_embeddings:
            raise ValueError("Qwen4 LM head must be untied (tie_word_embeddings=False).")
        if not self.reduced_smoke:
            raise ValueError("ReducedQwen4Config must keep reduced_smoke=True.")


class _RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(x.dtype) * self.weight


def _apply_partial_rope(x: Tensor, rotary_dim: int) -> Tensor:
    """Apply deterministic partial RoPE to the first ``rotary_dim`` channels of ``[B, H, T, D]``."""
    seq_len = x.shape[2]
    half = rotary_dim // 2
    positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freq_idx = torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (freq_idx / rotary_dim))
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos().view(1, 1, seq_len, half)
    sin = angles.sin().view(1, 1, seq_len, half)

    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)
    return torch.cat((rotated, x_pass), dim=-1)


class _MinimalGdnBlock(nn.Module):
    """Minimal Gated DeltaNet (linear attention) block with causal conv and FP32 state."""

    def __init__(self, cfg: ReducedQwen4Config) -> None:
        super().__init__()
        self.qkv = nn.Linear(cfg.hidden_size, cfg.hidden_size * 3, bias=False)
        self.gate = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.conv = nn.Conv1d(
            cfg.hidden_size,
            cfg.hidden_size,
            kernel_size=cfg.linear_conv_kernel_dim,
            groups=cfg.hidden_size,
            padding=cfg.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, hidden = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        conv_out = self.conv(k.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        k_act = F.silu(conv_out).float()
        q_f32 = F.silu(q).float()
        v_f32 = v.float()
        state = torch.zeros(bsz, hidden, dtype=torch.float32, device=x.device)
        decay = torch.sigmoid(self.gate(x)).float()
        outputs = []
        for t in range(seq_len):
            state = decay[:, t, :] * state + k_act[:, t, :] * v_f32[:, t, :]
            outputs.append(q_f32[:, t, :] * state)
        y = torch.stack(outputs, dim=1).to(x.dtype)
        return self.out_proj(y)


class _MinimalQsaBlock(nn.Module):
    """Minimal QSA attention block matching VeOmni's ``veomni_qsa_attn`` call boundary."""

    def __init__(self, cfg: ReducedQwen4Config) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scaling = self.head_dim**-0.5
        self.rotary_dim = int(round(cfg.head_dim * cfg.partial_rotary_factor))

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.out_gate = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = _RmsNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = _RmsNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.veomni_qsa_attn = self._eager_qsa_attn

    def _eager_qsa_attn(
        self,
        query_states: Tensor,
        key_states: Tensor,
        value_states: Tensor,
        selection: Any = None,
        *,
        scaling: float | None = None,
        dropout: float = 0.0,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        del selection, dropout, attention_mask
        seq_len = query_states.shape[2]
        repeat = self.num_heads // self.num_kv_heads
        k_exp = key_states.repeat_interleave(repeat, dim=1)
        v_exp = value_states.repeat_interleave(repeat, dim=1)
        scale = self.scaling if scaling is None else scaling
        scores = torch.matmul(query_states.float(), k_exp.float().transpose(-2, -1)) * scale
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=query_states.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, v_exp)
        return attn_output, attn_weights

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 1. QK-norm
        q = self.q_norm(q)
        k = self.k_norm(k)
        # 2. Partial RoPE
        q = _apply_partial_rope(q, self.rotary_dim)
        k = _apply_partial_rope(k, self.rotary_dim)
        # 3. veomni_qsa_attn (wrapped by attach_qsa_kv_fp4_hook at post-QK-norm, post-RoPE)
        attn_out, _ = self.veomni_qsa_attn(q, k, v, None, scaling=self.scaling, dropout=0.0)
        ctx = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        gated = ctx * torch.sigmoid(self.out_gate(x))
        return self.o_proj(gated)


class _MinimalPleModule(nn.Module):
    """Minimal PLE module matching upstream ``ple.ple_embedding.ngram_embedding.shard_0.weight``."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.ple_embedding = nn.Module()
        self.ple_embedding.ngram_embedding = nn.ModuleDict(
            {"shard_0": nn.Embedding(vocab_size, hidden_size)}
        )
        self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids: Tensor) -> Tensor:
        shard = self.ple_embedding.ngram_embedding["shard_0"]
        ple_ids = input_ids % shard.num_embeddings
        return self.key_proj(shard(ple_ids))


class _SwiGluExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MinimalMoeBlock(nn.Module):
    """Softmax top-k routed SwiGLU experts + sigmoid-gated SwiGLU shared expert."""

    def __init__(self, cfg: ReducedQwen4Config) -> None:
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.router = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                _SwiGluExpert(cfg.hidden_size, cfg.moe_intermediate_size)
                for _ in range(cfg.num_experts)
            ]
        )
        self.shared_expert = _SwiGluExpert(cfg.hidden_size, cfg.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        probs = torch.softmax(self.router(x).float(), dim=-1)
        top_weights, top_indices = torch.topk(probs, k=self.top_k, dim=-1)
        top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True)).to(x.dtype)

        routed = torch.zeros_like(x)
        for expert_idx, expert in enumerate(self.experts):
            mask = top_indices == expert_idx
            if mask.any():
                weight = (top_weights * mask.to(x.dtype)).sum(dim=-1, keepdim=True)
                routed = routed + expert(x) * weight

        shared = self.shared_expert(x) * torch.sigmoid(self.shared_expert_gate(x))
        return routed + shared


class _MinimalQwen4Layer(nn.Module):
    def __init__(self, cfg: ReducedQwen4Config, layer_idx: int, layer_type: str) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.hc_count = cfg.hc_count
        self.attn_norm = _RmsNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.moe_norm = _RmsNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.hc_attn_mix = nn.Linear(cfg.hc_count, cfg.hc_count, bias=False)
        self.hc_moe_mix = nn.Linear(cfg.hc_count, cfg.hc_count, bias=False)

        self.attn: nn.Module = (
            _MinimalQsaBlock(cfg) if layer_type == "full_attention" else _MinimalGdnBlock(cfg)
        )
        self.moe = _MinimalMoeBlock(cfg)

        # Official Qwen4-35B-A3B config uses 1-based ple_layer_ids=[2] -> 0-based module layers.1.
        self.has_ple = (layer_idx + 1) in cfg.ple_layer_ids
        if self.has_ple:
            self.ple = _MinimalPleModule(cfg.ple_vocab_size, cfg.hidden_size)

    def forward(self, streams: Tensor, input_ids: Tensor) -> Tensor:
        h_attn_in = self.attn_norm(streams.mean(dim=2))
        attn_out = self.attn(h_attn_in)
        if self.has_ple:
            attn_out = attn_out + self.ple(input_ids)
        mixed = self.hc_attn_mix(streams.transpose(-1, -2)).transpose(-1, -2)
        streams = mixed + attn_out.unsqueeze(2)

        h_moe_in = self.moe_norm(streams.mean(dim=2))
        moe_out = self.moe(h_moe_in)
        mixed = self.hc_moe_mix(streams.transpose(-1, -2)).transpose(-1, -2)
        return mixed + moe_out.unsqueeze(2)


class MinimalQwen4BringupModel(nn.Module):
    """Reduced-layer Qwen4 model mirroring HC, GDN, QSA+NVFP4, frozen PLE, MoE, and untied head."""

    def __init__(self, cfg: ReducedQwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [_MinimalQwen4Layer(cfg, idx, ltype) for idx, ltype in enumerate(cfg.layer_types)]
        )
        self.final_rms_norm = _RmsNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: Tensor) -> Tensor:
        x = self.embed_tokens(input_ids)
        streams = x.unsqueeze(2).expand(-1, -1, self.cfg.hc_count, -1).contiguous()
        for layer in self.layers:
            streams = layer(streams, input_ids)
        reduced = streams.mean(dim=2)
        normed = self.final_rms_norm(reduced)
        return self.lm_head(normed)

    def qsa_provenances(self) -> list[QsaKvProvenance]:
        provenances: list[QsaKvProvenance] = []
        for layer in self.layers:
            hook = getattr(layer.attn, "kv_fp4_fake_quant", None)
            if hook is not None and hook.last_provenance is not None:
                provenances.append(hook.last_provenance)
        return provenances


def compute_selected_token_logprobs(logits: Tensor, target_ids: Tensor) -> Tensor:
    """Compute ``gather_log_softmax_over_vocab`` matching ``TEXT_SEMANTICS``."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)


@dataclass(frozen=True)
class BringupSmokeReport:
    """Structured results from ``run_minimal_bringup_smoke``."""

    kv_fp4_enabled: bool
    logits_shape: tuple[int, ...]
    logits_bitwise_deterministic: bool
    logprobs_bitwise_deterministic: bool
    logits_sha256: str
    logprobs_sha256: str
    initial_loss: float
    post_step_loss: float
    frozen_ple_param_count: int
    frozen_ple_param_names: tuple[str, ...]
    frozen_ple_grad_is_none: bool
    frozen_ple_unchanged_after_step: bool
    trainable_ple_proj_updated: bool
    trainable_params_updated: bool
    qsa_provenances: tuple[QsaKvProvenance, ...]


def _tensor_sha256(t: Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def run_minimal_bringup_smoke(
    cfg: ReducedQwen4Config | None = None,
    *,
    batch_size: int = 2,
    seq_len: int = 8,
    seed: int = 42,
    lr: float = 1e-2,
) -> BringupSmokeReport:
    """Run forward determinism, backward, frozen-PLE verification, and 1 optimizer step on CPU.

    Fails closed if no frozen PLE shard-table parameters exist (eliminating vacuous checks)
    or if 1-based layer-2 PLE placement (0-based module path ``layers.1.``) is missing.
    """
    config = ReducedQwen4Config() if cfg is None else cfg
    torch.manual_seed(seed)
    model = MinimalQwen4BringupModel(config)

    bringup_cfg = VeOmniBringupConfig(
        kv_fp4_enabled=config.kv_fp4_enabled,
        kv_recipe_id=config.kv_recipe_id,
        kv_ste_mode=config.kv_ste_mode,
    )
    prepared, _ = prepare_qwen4_veomni_model(
        model,
        bringup_cfg,
        require_ple_tables=True,
        require_qsa_modules=True,
    )
    if not any("layers.1." in name for name in prepared.frozen_ple_params):
        raise ValueError(
            "Expected frozen PLE shard table on 1-based layer 2 (0-based module path 'layers.1.'), "
            f"got {prepared.frozen_ple_params!r}."
        )

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), dtype=torch.long)
    target_ids = torch.roll(input_ids, shifts=-1, dims=-1)

    with torch.no_grad():
        logits_1 = model(input_ids)
        logits_2 = model(input_ids)
        logprobs_1 = compute_selected_token_logprobs(logits_1, target_ids)
        logprobs_2 = compute_selected_token_logprobs(logits_2, target_ids)

    logits_det = bool(torch.equal(logits_1, logits_2))
    logprobs_det = bool(torch.equal(logprobs_1, logprobs_2))

    ple_before = {
        name: p.detach().clone() for name, p in model.named_parameters() if is_ple_table(name)
    }
    ple_proj_before = {
        name: p.detach().clone() for name, p in model.named_parameters() if ".ple.key_proj." in name
    }
    lm_head_before = model.lm_head.weight.detach().clone()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    optimizer.zero_grad()
    logits = model(input_ids)
    selected_logprobs = compute_selected_token_logprobs(logits, target_ids)
    loss = -selected_logprobs.mean()
    loss.backward()

    frozen_ple_grad_none = bool(ple_before) and all(
        p.grad is None for name, p in model.named_parameters() if name in ple_before
    )
    qsa_provs = tuple(model.qsa_provenances())

    optimizer.step()

    with torch.no_grad():
        post_logits = model(input_ids)
        post_loss = float(-compute_selected_token_logprobs(post_logits, target_ids).mean().item())

    frozen_ple_unchanged = bool(ple_before) and all(
        torch.equal(p.detach(), ple_before[name])
        for name, p in model.named_parameters()
        if name in ple_before
    )
    trainable_ple_proj_updated = bool(ple_proj_before) and all(
        not torch.equal(p.detach(), ple_proj_before[name])
        for name, p in model.named_parameters()
        if name in ple_proj_before
    )
    trainable_updated = not torch.equal(model.lm_head.weight.detach(), lm_head_before)

    return BringupSmokeReport(
        kv_fp4_enabled=config.kv_fp4_enabled,
        logits_shape=tuple(logits_1.shape),
        logits_bitwise_deterministic=logits_det,
        logprobs_bitwise_deterministic=logprobs_det,
        logits_sha256=_tensor_sha256(logits_1),
        logprobs_sha256=_tensor_sha256(logprobs_1),
        initial_loss=float(loss.item()),
        post_step_loss=post_loss,
        frozen_ple_param_count=len(ple_before),
        frozen_ple_param_names=prepared.frozen_ple_params,
        frozen_ple_grad_is_none=frozen_ple_grad_none,
        frozen_ple_unchanged_after_step=frozen_ple_unchanged,
        trainable_ple_proj_updated=trainable_ple_proj_updated,
        trainable_params_updated=trainable_updated,
        qsa_provenances=qsa_provs,
    )


def preflight_cuda_veomni_environment() -> dict[str, Any]:
    """Report live CUDA / VeOmni / verl / vLLM availability without importing optional engines."""
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "veomni_installed": importlib.util.find_spec("veomni") is not None,
        "verl_installed": importlib.util.find_spec("verl") is not None,
        "vllm_installed": importlib.util.find_spec("vllm") is not None,
        "qw4_21_pytorch_installed": (
            importlib.util.find_spec("rl_engine.reference.quant.nvfp4_kv_quant") is not None
        ),
        "qw4_21_cuda_installed": (
            importlib.util.find_spec("rl_engine.backends.cuda.quant.nvfp4_kv_quant") is not None
        ),
    }
