# SPDX-License-Identifier: Apache-2.0
"""Bind the Qwen4 HC and projection kernels to one eager vLLM model."""

from functools import partial

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.platforms import current_platform

from rl_engine.backends.cuda.mhc.qwen4_hc import linear_cuda
from rl_engine.models.qwen4.hc import hc_combine_norm
from rl_engine.models.qwen4.spec import LAYER_TYPES
from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_lowrank_mix

from .qsa import install_single_split


def _mix(module, hidden_states):
    _, normalized = hc_combine_norm(
        hidden_states.view(-1, 4, 2048),
        None,
        None,
        module.hc_norm.weight.view(4, 2048),
        eps=module.config.rms_norm_eps,
        provider="fused",
    )
    # Only the final mixer has no injection rows. Read the live weights after
    # every refit, including vLLM's padding after the four injection rows.
    down = (
        module.input_mix_weight_down_block_inject
        if module.use_combine
        else module.input_mix_weight_down
    )
    mixed, injection = qwen4_hc_lowrank_mix(
        normalized.flatten(1), down.weight, module.input_mix_weight_up.weight
    )
    return hidden_states, mixed, injection


def _combine_and_mix(module, hidden_states, prev_block_output, prev_injection):
    # vLLM owns the pending routed/shared MoE tuple and its gate.
    residual = module.combine(hidden_states, prev_block_output, prev_injection)
    return _mix(module, residual)


def _install_mixer(module):
    module.mix = partial(_mix, module)
    module.combine_and_mix = partial(_combine_and_mix, module)


class _FixedOrderLinear(UnquantizedLinearMethod):
    def apply(self, layer, x, bias=None):
        return linear_cuda(x, layer.weight)


def _install_linear(*projections):
    for projection in projections:
        if (
            not isinstance(
                projection.quant_method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
            )
            or projection.bias is not None
            or projection.weight.dtype != torch.bfloat16
        ):
            raise NotImplementedError("expected bias-free BF16 Qwen4 projections")
        # Qwen4's low-latency method overrides apply and can bypass
        # _gemm_impl. Leave the TP layer and its weight loader intact.
        projection.quant_method = _FixedOrderLinear()


def _gated_norm(module, x, z):
    # Match VeOmni's eager Qwen4 rounding before the affine and sigmoid gate.
    values = x.float()
    inv = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + module.eps)
    scaled = module.weight * (values * inv).to(x.dtype)
    return (scaled * torch.sigmoid(z.float())).to(x.dtype)


def install_projections(language_model):
    # A one-row decode and a full teacher-forced batch can round the BF16
    # vocabulary projection differently, before the sampler sees either.
    # Leave explicit FP32 heads to vLLM's logits processor.
    if language_model.logits_processor.head_dtype in (None, torch.bfloat16):
        _install_linear(language_model.lm_head)
    model = language_model.model
    for decoder, kind in zip(model.layers, LAYER_TYPES, strict=True):
        _install_mixer(decoder.attn_hyper_connection)
        _install_mixer(decoder.mlp_hyper_connection)
        mlp = decoder.mlp
        shared = getattr(mlp, "shared_expert", None)
        if shared is None or mlp.gate.out_dtype not in (None, torch.bfloat16):
            raise NotImplementedError("expected a separate shared expert and BF16 router")
        _install_linear(mlp.gate, shared.gate_up_proj, shared.down_proj, mlp.shared_expert_gate)
        if kind == "linear_attention":
            gdn = decoder.linear_attn
            if not gdn.norm.norm_before_gate or gdn.norm.activation != "sigmoid":
                raise NotImplementedError("expected Qwen4 RMSNorm before the sigmoid gate")
            gdn.norm.forward = partial(_gated_norm, gdn.norm)
            _install_linear(gdn.in_proj_qkvz, gdn.in_proj_ba, gdn.out_proj)
        else:
            attn = decoder.self_attn
            _install_linear(attn.qkv_proj, attn.o_proj)
            if not attn.fuse_indexer_projection:
                _install_linear(attn.indexer.index_qk_proj)
            if attn.impl.is_nvfp4 and current_platform.has_device_capability(110):
                install_single_split(attn.impl)
    _install_mixer(model.hyper_connection_mixer)
