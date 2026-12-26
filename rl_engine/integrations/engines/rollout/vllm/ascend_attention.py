# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Instance-local Ascend Qwen3 hooks for strict rollout."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from types import MethodType
from typing import Any

import torch

from rl_engine.backends.ascend.attention.deterministic_attn import DeterministicAttentionAscendOp
from rl_engine.backends.ascend.attention.vllm_paged_dense import paged_dense_attention
from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp
from rl_engine.integrations.common.ascend_qk import bind_rollout_qk
from rl_engine.integrations.common.operators import (
    _is_npu_tensor,
    _strict_attention_projection_provenance,
)

from .adapter import VllmIntegration


@cache
def _projection_gemm(factory):
    # Stateless. Resolve once at install time, before profiling or capture.
    return factory()


@torch.library.custom_op("rl_kernel::ascend_attention_linear", mutates_args=())
def _attention_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Keep the deterministic pybind GEMM opaque to Dynamo during rollout."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]))
    return _projection_gemm(DetGemmAscendOp).linear(x, weight)


@_attention_linear.register_fake
def _attention_linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _capturing():
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if probe is not None and probe():
        return True
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    except ImportError:
        return False
    return bool(_EXTRA_CTX.capturing)


class AscendRolloutAttention:
    backend_id = "rlkernel.ascend.deterministic_attention"

    def __init__(self, kernel: Any):
        self.kernel = kernel
        self.provenance: dict[str, Any] = {}

    def __call__(self, impl, query, key, value, kv_cache, attn_metadata, output):
        # vLLM-Ascend forward() already called reshape_and_cache exactly once.
        del key, value
        capture = torch._dynamo.is_compiling() or _capturing()
        if capture and (
            not getattr(impl, "_rl_decode_graph", False)
            or getattr(getattr(attn_metadata, "attn_state", None), "name", None) != "DecodeOnly"
            or getattr(attn_metadata, "max_query_len", None) != 1
        ):
            raise RuntimeError(
                "only FULL_DECODE_ONLY capture is supported, otherwise use enforce_eager=True"
            )
        if not _is_npu_tensor(query) or query.dtype != torch.bfloat16:
            raise RuntimeError("Ascend Attention R requires BF16 NPU tensors")
        if query.shape[1:] != (impl.num_heads, impl.head_size):
            raise ValueError("unexpected Ascend query head layout")
        if not capture and (attn_metadata is None or attn_metadata.num_actual_tokens == 0):
            self.provenance = {"profile_only": True}
            return output.zero_()
        result = paged_dense_attention(
            self.kernel,
            query,
            kv_cache,
            attn_metadata,
            output,
            num_kv_heads=impl.num_kv_heads,
            scale=float(impl.scale),
            use_bnsd=impl.use_bnsd_kv_cache,
            graph_decode=capture,
        )
        if capture:
            # Capturing a graph is not evidence of a real replay.
            self.provenance = {"profile_only": True, "graph_decode": True}
            return result
        self.provenance = {
            "actual_backend": self.backend_id,
            "runtime_platform": "npu",
            "fallback": False,
            "triton_used": False,
            "tp_world_size": 1,
            "dense_kv_materialized": True,
            "num_actual_tokens": int(attn_metadata.num_actual_tokens),
            "projection": _strict_attention_projection_provenance("npu"),
        }
        return result


def _validate_impl(impl: Any, backend_cls: type) -> None:
    if type(impl) is not backend_cls or not callable(getattr(impl, "forward_impl", None)):
        raise RuntimeError("strict Ascend attention requires the dense AscendAttentionBackendImpl")
    config = getattr(impl, "vllm_config")
    if not config.model_config.enforce_eager:
        mode = getattr(getattr(config, "compilation_config", None), "cudagraph_mode", None)
        if getattr(mode, "name", mode) != "FULL_DECODE_ONLY":
            raise RuntimeError("Ascend Attention R requires FULL_DECODE_ONLY or enforce_eager=True")
    if getattr(config, "kv_transfer_config", None) is not None:
        raise RuntimeError("strict Ascend attention does not support disaggregated KV transfer")
    if getattr(config, "speculative_config", None) is not None:
        raise RuntimeError("strict Ascend attention does not support speculative decoding")
    parallel = config.parallel_config
    if any(
        getattr(parallel, field, 1) != 1
        for field in (
            "tensor_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        )
    ):
        raise RuntimeError("strict Ascend attention requires TP=1, PCP=1 and DCP=1")
    if getattr(impl, "head_size") != 128 or getattr(impl, "kv_cache_dtype") != torch.bfloat16:
        raise RuntimeError("strict Ascend attention requires BF16 KV and head size 128")
    if any(
        getattr(impl, field, None) is not None
        for field in ("sliding_window", "alibi_slopes", "sinks", "kv_sharing_target_layer_name")
    ):
        raise RuntimeError("strict Ascend attention requires standard dense causal GQA")


def _bind_layer(layer, backend_cls, linear_classes, gemm, integration):
    impl = layer.attn.impl
    _validate_impl(impl, backend_cls)
    if getattr(layer, "dual_chunk_attention_config", None) is not None:
        raise RuntimeError("dual chunk attention is unsupported")
    for projection in (layer.qkv_proj, layer.o_proj):
        if (
            type(projection.quant_method) not in linear_classes
            or projection.weight.dtype != torch.bfloat16
        ):
            raise RuntimeError("strict Ascend projections require unquantized BF16 weights")
        if projection.tp_size != 1 or getattr(projection, "skip_bias_add", False):
            raise RuntimeError("strict Ascend projections require TP=1 and inline bias")

    bind_rollout_qk(layer)

    def project(module, x):
        # At TP=1 neither projection needs a collective. OOT layers may bypass
        # quant_method.apply via custom_op, so bind the two modules directly.
        rows = x.reshape(-1, x.shape[-1])
        if torch.compiler.is_compiling():
            y = torch.ops.rl_kernel.ascend_attention_linear(rows, module.weight)
        elif rows.size(0) == 0:
            y = rows.new_empty((0, module.weight.size(0)))
        else:
            y = gemm.linear(rows, module.weight)
        if module.bias is not None:
            y = y + module.bias
        return y.reshape(*x.shape[:-1], module.weight.size(0)), None

    def compute(instance, *args, **kwargs):
        return integration.attention(backend_cls.forward_impl, instance, *args, **kwargs)

    for projection in (layer.qkv_proj, layer.o_proj):
        projection.skip_weight_nz_conversion = True
        projection.forward = MethodType(project, projection)
    impl._rl_decode_graph = not impl.vllm_config.model_config.enforce_eager
    impl.forward_impl = MethodType(compute, impl)


def install_ascend_attention(integration: VllmIntegration) -> Callable[[], None]:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3 import Qwen3Attention
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    original = Qwen3Attention.__init__
    if hasattr(Qwen3Attention, "_rl_kernel_ascend_original_init"):
        raise RuntimeError("Qwen3 Ascend attention already installed")
    gemm = _projection_gemm(DetGemmAscendOp)
    operator = AscendRolloutAttention(DeterministicAttentionAscendOp())
    linear_classes = (UnquantizedLinearMethod, AscendUnquantizedLinearMethod)

    def init(instance, *args, **kwargs):
        original(instance, *args, **kwargs)
        _bind_layer(instance, AscendAttentionBackendImpl, linear_classes, gemm, integration)

    integration.install_operator("attention", operator)
    integration.record_installed_hook("attention", "Qwen3Attention.attn.impl.forward_impl")
    integration.record_installed_hook("attention", "Qwen3Attention.q_norm,k_norm,rotary_emb")
    Qwen3Attention._rl_kernel_ascend_original_init = original
    Qwen3Attention.__init__ = init

    def restore() -> None:
        if Qwen3Attention.__init__ is init:
            Qwen3Attention.__init__ = original
            del Qwen3Attention._rl_kernel_ascend_original_init

    return restore
