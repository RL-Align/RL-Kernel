# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ablation rows of the strict Qwen3-Next TP4 profile: one strict component at a time.

Each row names one strict component (or, for A11, all of them) that is replaced by the
provider the engine itself would use: vLLM's own kernel in the rollout process, VIME's
(Megatron / FLA / TE / torch) in the replay and training processes. Everything else stays
on the strict path.

Rules (the same as the H3 ``AblationOverlay``):

- ``parse`` accepts exactly one known row name. Unknown names, empty names and
  combinations such as ``"A2,A3"`` are refused.
- A row lives in the run identity (``provider_config["ablation"]``) and is activated from
  it in every process; it is never read from an environment variable, so a stray variable
  cannot change a certified run.
- A process holds at most one row for its lifetime. ``profile.activate_for_identity``
  refuses an ablated identity that carries a scheduler certificate: an ablated run is a
  qualification-mode run (``VLLM_BATCH_INVARIANT=0``) and can never certify anything.
- With no row active, every switch point runs the unchanged strict code.

The stock functions here are imported lazily so that each engine only imports its own
providers; none of them is a fallback for the strict path.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

COMPONENTS = (
    "dense_gemm",
    "tp_reduce",
    "gdn_core",
    "gdn_conv",
    "moe_route",
    "moe_gemm",
    "attention",
    "norm",
    "gated_norm",
    "logprob",
    "rope",
)
ENGINES = ("vllm", "vime")


@dataclass(frozen=True)
class Row:
    name: str
    components: frozenset
    title: str
    strict: str
    rollout: str
    replay: str
    family: str


ROWS = {
    row.name: row
    for row in (
        Row(
            "A1",
            frozenset(),
            "vLLM batch-invariant overrides off",
            "VLLM_BATCH_INVARIANT=1 (aten mm/linear/softmax/log_softmax/mean overrides, "
            "deterministic NCCL settings)",
            "VLLM_BATCH_INVARIANT=0",
            "VLLM_BATCH_INVARIANT=0",
            "environment",
        ),
        Row(
            "A2",
            frozenset({"dense_gemm"}),
            "dense GEMM",
            "vLLM linear_batch_invariant (persistent Triton GEMM) for every dense projection, "
            "the FP32 router and the LM head",
            "torch F.linear (cuBLAS), vLLM's unquantized linear",
            "torch F.linear (cuBLAS), as Megatron/TE linear layers",
            "gemm",
        ),
        Row(
            "A3",
            frozenset({"tp_reduce"}),
            "TP all-reduce",
            "RL-Kernel deterministic all-reduce (collective_for_group)",
            "vLLM tensor_model_parallel_all_reduce (its custom AR / symm-mem / NCCL dispatch)",
            "torch.distributed.all_reduce (NCCL), as Megatron",
            "collective",
        ),
        Row(
            "A4",
            frozenset({"gdn_core"}),
            "GDN convolution + recurrence",
            "vLLM causal_conv1d_update per sequence + one-launch fused_recurrent with decode "
            "gating; backward differentiates the per-token loop",
            "vLLM's GDN core: causal_conv1d_fn + chunk_gated_delta_rule for prefill, "
            "causal_conv1d_update + packed recurrent decode for decode",
            "FLA 0.4.2 causal_conv1d + chunk_gated_delta_rule (with its own backward), "
            "as VIME's Qwen3NextGatedDeltaNet",
            "gdn",
        ),
        Row(
            "A4b",
            frozenset({"gdn_conv"}),
            "GDN convolution only",
            "vLLM causal_conv1d_update per sequence",
            "vLLM causal_conv1d_fn (prefill) / causal_conv1d_update (decode)",
            "FLA 0.4.2 causal_conv1d",
            "gdn",
        ),
        Row(
            "A5",
            frozenset({"moe_route"}),
            "MoE routing + combine",
            "fixed-order FP32 softmax, stable top-10, ordered FP32 ten-route combine",
            "vLLM fused_topk (topk_softmax, renormalised) + per-route weighting and moe_sum",
            "Megatron top-k router (topk on logits, softmax of the top 10) + weighted sum",
            "moe",
        ),
        Row(
            "A6",
            frozenset({"moe_gemm"}),
            "MoE grouped GEMM",
            "vLLM fused_moe Triton kernel with one fixed tile; per-expert backward",
            "vLLM fused_moe Triton kernel with the tile vLLM picks for the token count",
            "torch._grouped_mm over expert-sorted rows (grouped GEMM with its own backward)",
            "moe",
        ),
        Row(
            "A7",
            frozenset({"attention"}),
            "full-attention core",
            "RL-Kernel DeterministicAttentionOp per request (CUSTOM vLLM backend)",
            "vLLM's default attention backend (FlashInfer on B200)",
            "torch scaled_dot_product_attention (cuDNN / flash), the kernel families TE "
            "attention dispatches to",
            "attention",
        ),
        Row(
            "A8a",
            frozenset({"norm"}),
            "zero-centred RMSNorm",
            "RL-Kernel Qwen3NextRMSNormCudaOp (decoder, final, q/k norms)",
            "vLLM GemmaRMSNorm (vllm.ir rms_norm with 1 + w)",
            "HF Qwen3NextRMSNorm arithmetic in torch, as VIME's Qwen3-Next plugin",
            "norm",
        ),
        Row(
            "A8b",
            frozenset({"gated_norm"}),
            "gated RMSNorm",
            "RL-Kernel Qwen3NextRMSNormGatedCudaOp",
            "vLLM RMSNormGated (FLA Triton layernorm_guard)",
            "FLA 0.4.2 FusedRMSNormGated (rms_norm_gated)",
            "norm",
        ),
        Row(
            "A9",
            frozenset({"logprob"}),
            "vocab-parallel logprob",
            "RL-Kernel CUDA vocab-parallel logprob, 64 tiles",
            "full-vocabulary all-gather + FP32 log_softmax, as vLLM's sampler",
            "VIME's own calculate_log_probs_and_entropy on FP32 logits",
            "logprob",
        ),
        Row(
            "A10",
            frozenset({"rope"}),
            "RoPE",
            "FP32 angles, BF16 cos/sin, torch rotate (one function on both sides)",
            "vLLM rotary_emb (the model's own get_rope)",
            "Transformer Engine apply_rotary_pos_emb (fused), as Megatron",
            "attention",
        ),
        Row(
            "A11",
            frozenset(set(COMPONENTS) - {"gdn_conv"}),
            "all components (A2-A10)",
            "every strict component",
            "every row's rollout provider",
            "every row's replay provider",
            "all",
        ),
    )
}

_STATE = {"row": None, "engine": None}


def parse(value):
    """Exactly one known row name."""
    if not isinstance(value, str) or value not in ROWS:
        raise ValueError(f"Unknown Qwen3-Next ablation {value!r}; known rows: {sorted(ROWS)}")
    return value


def label(name):
    return f"ablation({parse(name)})"


def row_of(identity):
    """The identity's row, or None for the strict profile."""
    value = (identity.get("provider_config") or {}).get("ablation")
    return None if value is None else parse(value)


def activate(name, *, engine):
    """Set this process's row once; a second, different row is refused."""
    if engine not in ENGINES:
        raise ValueError(f"Ablation engine must be one of {ENGINES}")
    name = None if name is None else parse(name)
    current = (_STATE["row"], _STATE["engine"])
    if current == (name, engine) or (name is None and current[0] is None):
        return name
    if current[0] is not None or (name is not None and current[1] not in (None, engine)):
        raise ValueError(
            f"This process already runs {current}; it cannot switch to {(name, engine)}"
        )
    _STATE.update(row=name, engine=engine)
    return name


def activate_for_identity(identity, *, engine):
    return activate(row_of(identity), engine=engine)


def current():
    return _STATE["row"]


def engine():
    return _STATE["engine"]


def active(component):
    if component not in COMPONENTS:
        raise ValueError(f"Unknown ablation component {component!r}")
    return _STATE["row"] is not None and component in ROWS[_STATE["row"]].components


def _reset_for_tests():
    _STATE.update(row=None, engine=None)


def _engine_for(component):
    if _STATE["engine"] not in ENGINES:
        raise RuntimeError(f"Ablation {component} is active without an engine")
    return _STATE["engine"]


# ----------------------------------------------------------------- stock providers


def stock_linear(x, weight, bias=None):
    """cuBLAS through torch, as both engines' unquantized linear layers."""
    return F.linear(x, weight, bias)


def stock_reduce(value, group):
    import torch.distributed as dist

    if _engine_for("tp_reduce") == "vllm":
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        if group is tp.device_group:
            return tp.all_reduce(value.contiguous())
    out = value.contiguous().clone()
    dist.all_reduce(out, group=group)
    return out


def stock_rms_norm(x, weight, eps):
    """Zero-centred RMSNorm: ``x / rms(x) * (1 + w)``."""
    if _engine_for("norm") == "vllm":
        from vllm import ir

        return ir.ops.rms_norm(x, weight.float() + 1.0, eps)
    # HF Qwen3NextRMSNorm (the arithmetic of VIME's Qwen3-Next plugin norm).
    values = x.float()
    values = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + eps)
    return (values * (1.0 + weight.float())).to(x.dtype)


def stock_gated_norm(x, weight, gate, eps):
    """``rms(x) * w * silu(gate)`` per 128-wide head."""
    if _engine_for("gated_norm") == "vllm":
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

        return rmsnorm_fn(
            x,
            weight,
            None,
            z=gate,
            eps=eps,
            group_size=None,
            norm_before_gate=True,
            activation="silu",
        )
    from fla.modules.fused_norm_gate import rms_norm_gated

    return rms_norm_gated(x, gate, weight, None, activation="silu", eps=eps)


def stock_attention_replay(q, k, v):
    """SDPA over the whole prefix; the replay side always starts at position zero."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if q.shape[2] != k.shape[2]:
        raise ValueError("Stock replay attention covers whole sequences from position zero")
    k = k.expand(-1, q.shape[1], -1, -1)
    v = v.expand(-1, q.shape[1], -1, -1)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / 16)


def stock_routes(router_logits, top_k=10):
    """(FP32 weights [T, k], int64 indices [T, k]) of the engine's own router."""
    if _engine_for("moe_route") == "vllm":
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

        weights, indices, _ = fused_topk(router_logits, router_logits, top_k, True)
        return weights, indices.long()
    # Megatron TopKRouter, softmax score function, moe_router_pre_softmax=False.
    scores, indices = torch.topk(router_logits, k=top_k, dim=-1)
    return torch.softmax(scores, dim=-1, dtype=torch.float32), indices


def stock_combine(expert_outputs, route_weights):
    """Weighted sum of the ten routes, [T, 10, H] BF16 -> [T, H] BF16."""
    if _engine_for("moe_route") == "vllm":
        from vllm import _custom_ops as ops

        # fused_moe multiplies each route by its weight in the second GEMM's epilogue and
        # stores BF16, then moe_sum adds the routes.
        weighted = (expert_outputs.float() * route_weights[..., None]).to(expert_outputs.dtype)
        out = expert_outputs.new_empty((expert_outputs.shape[0], expert_outputs.shape[2]))
        ops.moe_sum(weighted.contiguous(), out)
        return out
    # Megatron unpermute: probabilities applied in FP32, routes summed, one cast at the end.
    return (expert_outputs.float() * route_weights[..., None]).sum(dim=1).to(expert_outputs.dtype)


def vllm_moe_config(tokens, gate_up, down, top_k=10):
    """The fused_moe tile vLLM itself picks for ``tokens`` rows (BI=0)."""
    from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config

    return try_get_optimal_moe_config(tuple(gate_up.shape), tuple(down.shape), top_k, None, tokens)


def grouped_experts_replay(x, gate_up, down, route_indices, activation):
    """Routed experts as two torch._grouped_mm calls over expert-sorted rows.

    Returns [T, 10, H] in route order, like the strict grouped kernel; differentiable.
    """
    tokens, top_k = route_indices.shape
    flat = route_indices.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=gate_up.shape[0])
    offsets = counts.cumsum(0).to(torch.int32)
    rows = x.index_select(0, order // top_k)
    projected = torch._grouped_mm(rows, gate_up.transpose(1, 2), offs=offsets)
    activated = activation(projected)
    out = torch._grouped_mm(activated, down.transpose(1, 2), offs=offsets)
    result = torch.empty_like(out)
    result = result.index_copy(0, order, out)
    return result.reshape(tokens, top_k, -1)


def stock_logprob_rollout(full_logits, targets):
    """vLLM's sampler: FP32 log_softmax over the gathered vocabulary."""
    logprobs = torch.log_softmax(full_logits, dim=-1, dtype=torch.float32)
    return logprobs.gather(-1, targets.reshape(-1, 1)).reshape(-1)


def stock_logprob_replay(local_logits, targets, group):
    """VIME's own vocab-parallel logprob on the FP32 logits its model wrapper returns."""
    from vime.utils.ppo_utils import calculate_log_probs_and_entropy

    selected, _entropy = calculate_log_probs_and_entropy(
        local_logits.float(), targets, group, with_entropy=True
    )
    return selected.reshape(-1)


def stock_rotate_replay(value, positions, inv_freq):
    """Transformer Engine's fused RoPE over the first 64 channels of each head."""
    try:
        from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb
    except ImportError:
        from transformer_engine.pytorch.attention import apply_rotary_pos_emb

    angles = positions.float()[:, None] * inv_freq[None, :]
    freqs = torch.cat((angles, angles), dim=-1)[:, None, None, :]
    rotated = apply_rotary_pos_emb(value.unsqueeze(1), freqs, tensor_format="sbhd", fused=True)
    return rotated.squeeze(1)


def stock_rotate_rollout(module, value, positions):
    """The vLLM attention module's own rotary embedding, applied to one of q or k."""
    tokens = value.shape[0]
    # The CustomOp dispatch (forward_cuda) rotates in place; rotate a copy.
    flat = value.reshape(tokens, -1).clone()
    rotated, _ = module.rotary_emb(positions, flat, None)
    return rotated.reshape_as(value)
