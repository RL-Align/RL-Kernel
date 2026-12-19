# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native BF16 baseline and differentiable FP32 and FP64 gated MLA references."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor
from torch.nn import functional as F

from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract, GatedMLAQKV

_DEFAULT_CONTRACT = GatedMLAProjectionContract.kimi_k31()


@contextmanager
def fp32_reference_mode() -> Iterator[None]:
    """Disable TF32. Keep this context active across the FP32 reference VJP."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    accum = x.float() if x.dtype == torch.bfloat16 else x
    return (accum * torch.rsqrt(accum.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


def _qkv(x, w_qa, gamma_q, w_qb, w_kva, gamma_kv, w_kvb, c):
    heads = c.num_attention_heads
    q_lora = _rmsnorm(F.linear(x, w_qa), gamma_q, c.rms_norm_eps)
    q = F.linear(q_lora, w_qb).reshape(x.shape[0], heads, c.q_head_dim)
    q_nope, q_extra = q.split((c.qk_nope_head_dim, c.qk_rope_head_dim), -1)

    kv = F.linear(x, w_kva)
    kv_latent, k_extra = kv.split((c.kv_lora_rank, c.qk_rope_head_dim), -1)
    kv_norm = _rmsnorm(kv_latent, gamma_kv, c.rms_norm_eps)
    w_kc = w_kvb.reshape(heads, -1, c.kv_lora_rank)[:, : c.qk_nope_head_dim]
    q_latent = torch.einsum("thd,hdm->thm", q_nope, w_kc)
    return GatedMLAQKV(
        q_lora, torch.cat((q_latent, q_extra), -1), torch.cat((kv_norm, k_extra), -1)
    )


def _output(x, latent_out, w_kvb, w_g, w_o, c):
    w_vc = w_kvb.reshape(c.num_attention_heads, -1, c.kv_lora_rank)[:, c.qk_nope_head_dim :]
    v_out = torch.einsum("thm,hdm->thd", latent_out, w_vc).flatten(1)
    return F.linear(v_out * F.linear(x, w_g).sigmoid(), w_o)


def gated_mla_qkv_proj_native(
    x: Tensor,
    q_a_proj: Tensor,
    q_a_layernorm: Tensor,
    q_b_proj: Tensor,
    kv_a_proj_with_mqa: Tensor,
    kv_a_layernorm: Tensor,
    kv_b_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> GatedMLAQKV:
    """Native PyTorch BF16 Q and compressed KV baseline."""
    return _qkv(
        x,
        q_a_proj,
        q_a_layernorm,
        q_b_proj,
        kv_a_proj_with_mqa,
        kv_a_layernorm,
        kv_b_proj,
        contract,
    )


def gated_mla_output_gate_proj_native(
    x: Tensor,
    latent_out: Tensor,
    kv_b_proj: Tensor,
    g_proj: Tensor,
    o_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> Tensor:
    """Native PyTorch BF16 baseline using the two rounded gate operations."""
    return _output(x, latent_out.bfloat16(), kv_b_proj, g_proj, o_proj, contract)


def gated_mla_qkv_proj_fp32(
    x: Tensor,
    q_a_proj: Tensor,
    q_a_layernorm: Tensor,
    q_b_proj: Tensor,
    kv_a_proj_with_mqa: Tensor,
    kv_a_layernorm: Tensor,
    kv_b_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> GatedMLAQKV:
    """FP32 QKV reference for WS1. Use fp32_reference_mode around its VJP."""
    with fp32_reference_mode(), torch.autocast(x.device.type, enabled=False):
        return _qkv(
            x.float(),
            q_a_proj.float(),
            q_a_layernorm.float(),
            q_b_proj.float(),
            kv_a_proj_with_mqa.float(),
            kv_a_layernorm.float(),
            kv_b_proj.float(),
            contract,
        )


def gated_mla_output_gate_proj_fp32(
    x: Tensor,
    latent_out: Tensor,
    kv_b_proj: Tensor,
    g_proj: Tensor,
    o_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> Tensor:
    """FP32 output reference for WS1. Use fp32_reference_mode around its VJP."""
    with fp32_reference_mode(), torch.autocast(x.device.type, enabled=False):
        return _output(
            x.float(),
            latent_out.float(),
            kv_b_proj.float(),
            g_proj.float(),
            o_proj.float(),
            contract,
        )


def _rmsnorm_fp64(rows: Tensor, weight: Tensor, eps: float) -> Tensor:
    length_squared = torch.linalg.vector_norm(rows, dim=1, keepdim=True).square()
    return rows / (length_squared / rows.shape[1] + eps).sqrt() * weight.double()


def gated_mla_qkv_proj_fp64(
    x: Tensor,
    q_a_proj: Tensor,
    q_a_layernorm: Tensor,
    q_b_proj: Tensor,
    kv_a_proj_with_mqa: Tensor,
    kv_a_layernorm: Tensor,
    kv_b_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> GatedMLAQKV:
    """FP64 mathematical audit with an independent norm and batched matrix layout."""
    c = contract
    x = x.double()
    q_a = x @ q_a_proj.double().T
    q_lora = _rmsnorm_fp64(q_a, q_a_layernorm, c.rms_norm_eps)
    q = (q_lora @ q_b_proj.double().T).unflatten(-1, (c.num_attention_heads, c.q_head_dim))
    w_kvb = kv_b_proj.double().unflatten(0, (c.num_attention_heads, -1))
    q_latent = torch.bmm(
        q[..., : c.qk_nope_head_dim].transpose(0, 1), w_kvb[:, : c.qk_nope_head_dim]
    ).transpose(0, 1)
    kv = x @ kv_a_proj_with_mqa.double().T
    kv_norm = _rmsnorm_fp64(kv[:, : c.kv_lora_rank], kv_a_layernorm, c.rms_norm_eps)
    return GatedMLAQKV(
        q_lora,
        torch.cat((q_latent, q[..., c.qk_nope_head_dim :]), -1),
        torch.cat((kv_norm, kv[:, c.kv_lora_rank :]), -1),
    )


def gated_mla_output_gate_proj_fp64(
    x: Tensor,
    latent_out: Tensor,
    kv_b_proj: Tensor,
    g_proj: Tensor,
    o_proj: Tensor,
    *,
    contract: GatedMLAProjectionContract = _DEFAULT_CONTRACT,
) -> Tensor:
    """FP64 mathematical audit of the value, sigmoid, and output projections."""
    w_kvb = kv_b_proj.double().unflatten(0, (contract.num_attention_heads, -1))
    w_vc = w_kvb[:, contract.qk_nope_head_dim :].transpose(1, 2)
    values = torch.bmm(latent_out.double().transpose(0, 1), w_vc).transpose(0, 1).flatten(1)
    logits = x.double() @ g_proj.double().T
    return (values * torch.special.expit(logits)) @ o_proj.double().T
