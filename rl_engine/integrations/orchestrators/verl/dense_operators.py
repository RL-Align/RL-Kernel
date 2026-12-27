# SPDX-License-Identifier: Apache-2.0
"""Eager full-prefix Qwen3 bindings for the single-request Ascend consistency run."""

from functools import cache
from types import MethodType

from rl_engine.integrations.common.ascend_block_norm import bind_rollout, rms
from rl_engine.integrations.common.ascend_qk import bind_rollout_qk


@cache
def _operators():
    from rl_engine.backends.ascend.attention.deterministic_attn import (
        DeterministicAttentionAscendOp,
    )
    from rl_engine.backends.ascend.embedding.lm_head import AscendLMHeadOp
    from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp
    from rl_engine.backends.ascend.rope.rope import RoPEAscendOp

    return (
        DetGemmAscendOp().linear,
        DeterministicAttentionAscendOp(),
        RoPEAscendOp(),
        AscendLMHeadOp(),
    )


def _project(module, x):
    linear, _, _, _ = _operators()
    return linear(x, module.weight), None


def _prefill(module, q, k, v):
    # One unpadded request, no chunked prefill or KV reuse. vLLM passes [T,H*D].
    _, attention, _, _ = _operators()

    def heads(x):
        return x.reshape(1, x.shape[0], -1, 128).transpose(1, 2).contiguous()

    values = attention(heads(q), heads(k), heads(v), causal=True)
    return values.transpose(1, 2).reshape_as(q)


def _rollout_ffn(module, x):
    from rl_engine.backends.ascend.ffn.ffn import qwen3_ffn

    gate, up = module.gate_up_proj.weight.chunk(2, dim=0)
    return qwen3_ffn(x, gate, up, module.down_proj.weight)


def _logits(model, hidden_states):
    _, _, _, head = _operators()
    model.dense_head_calls += 1
    return head.forward_fp32(hidden_states, model.lm_head.weight[: model.config.vocab_size])


def bind_prefill(model):
    """Install on one vLLM instance only, after engine profiling and checkpoint load."""
    bind_rollout(model.model)
    for layer in model.model.layers:
        attn = layer.self_attn
        bind_rollout_qk(attn)
        for proj in (attn.qkv_proj, attn.o_proj):
            proj.forward = MethodType(_project, proj)
        attn.attn.forward = MethodType(_prefill, attn.attn)
        layer.mlp.forward = MethodType(_rollout_ffn, layer.mlp)
    model.dense_head_calls = 0
    model.compute_logits = MethodType(_logits, model)


def replay_logits(model, ids, positions):
    """Independent actor forward over HF tensors with separate Q/K/V and gate/up weights."""
    from rl_engine.backends.ascend.ffn.ffn import qwen3_ffn

    linear, attention, rope, head = _operators()
    hidden = model.model.embed_tokens(ids)
    for layer in model.model.layers:
        attn = layer.self_attn
        x = rms(hidden, layer.input_layernorm.weight, 1e-6)
        q, k, v = [
            linear(x, proj.weight).unflatten(-1, (-1, 128))
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
        ]
        q = rms(q, attn.q_norm.weight, 1e-6).transpose(1, 2).contiguous()
        k = rms(k, attn.k_norm.weight, 1e-6).transpose(1, 2).contiguous()
        q = rope(q, positions, layout="bhsd")
        k = rope(k, positions, layout="bhsd")
        values = attention(q, k, v.transpose(1, 2).contiguous(), causal=True)
        hidden = hidden + linear(values.transpose(1, 2).reshape_as(hidden), attn.o_proj.weight)
        x = rms(hidden, layer.post_attention_layernorm.weight, 1e-6)
        mlp = layer.mlp
        hidden = hidden + qwen3_ffn(
            x, mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        )
    last = rms(hidden[:, -1], model.model.norm.weight, 1e-6)
    return head.forward_fp32(last, model.lm_head.weight)
