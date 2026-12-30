# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Instance-local Ascend Qwen3 hooks and eager paged adapter for strict rollout."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from types import MethodType
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.ascend.attention.deterministic_attn import DeterministicAttentionAscendOp
from rl_engine.backends.ascend.attention.vllm_paged_dense import paged_dense_attention
from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp
from rl_engine.integrations.common.operators import (
    _is_npu_tensor,
    _strict_attention_projection_provenance,
)
from rl_engine.ops.attention.paged import paged_attention_with_lse

from .adapter import VllmIntegration


class AscendPagedAttention:
    """Consume vLLM-Ascend metadata after the engine has written the KV cache.

    Supports unquantized token-major cache planes and packed [T, Hq, D]
    queries. The output excludes any padding for graph replay.
    """

    backend_id = "rlkernel.ascend.paged_attention"
    provenance = {"runtime_platform": "npu", "split_kv": "disabled"}

    def __init__(self) -> None:
        self._attend = DeterministicAttentionAscendOp().forward_with_lse

    @torch.inference_mode()
    def __call__(
        self,
        query: Tensor,
        kv_cache: tuple[Tensor, Tensor],
        metadata: Any,
        *,
        scale: float | None = None,
    ) -> Tensor:
        if not metadata.causal or query.ndim != 3:
            raise ValueError("Ascend paged rollout requires causal [T, Hq, D] queries")
        block_tables = metadata.block_tables
        lengths = metadata.seq_lens_list
        ends = metadata.actual_seq_lengths_q[: len(lengths)]
        if (
            block_tables.ndim != 2
            or block_tables.size(0) < len(lengths)
            or len(ends) != len(lengths)
        ):
            raise ValueError(
                "query boundaries, KV lengths and block tables must cover each request"
            )

        start = 0
        outputs = []
        for pages, end, length in zip(block_tables[: len(lengths)], ends, lengths, strict=True):
            if not start < end <= min(query.size(0), metadata.num_actual_tokens):
                raise ValueError("invalid packed query boundaries")
            q = query[start:end].transpose(0, 1).unsqueeze(0)
            out, _ = paged_attention_with_lse(
                self._attend,
                q,
                *kv_cache,
                pages,
                length,
                scale=scale,
            )
            outputs.append(out.squeeze(0).transpose(0, 1))
            start = end
        if start != metadata.num_actual_tokens:
            raise ValueError("query boundaries do not cover all actual tokens")
        return torch.cat(outputs) if outputs else query[:0]


def install_ascend_paged_attention(integration: VllmIntegration) -> None:
    """Keep the upstream cache writer and replace its eager arithmetic hook."""
    from vllm.v1.attention.backend import AttentionType
    from vllm_ascend.attention.attention_v1 import (
        AscendAttentionBackend,
        AscendAttentionBackendImpl,
    )
    from vllm_ascend.platform import NPUPlatform

    if not hasattr(AscendAttentionBackendImpl, "forward_impl"):
        raise RuntimeError("vLLM-Ascend must expose the attention forward_impl hook")

    operator = AscendPagedAttention()
    native_impl = AscendAttentionBackend.get_impl_cls
    native_select_backend = NPUPlatform.get_attn_backend_cls
    standard_backend = f"{AscendAttentionBackend.__module__}.{AscendAttentionBackend.__name__}"

    class RlKernelAscendAttentionImpl(AscendAttentionBackendImpl):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            config = self.vllm_config
            if not config.model_config.enforce_eager or config.parallel_config.world_size != 1:
                raise ValueError("RL-Kernel Ascend attention requires --enforce-eager and one NPU")
            if (
                config.model_config.runner_type != "generate"
                or self.attn_type != AttentionType.DECODER
                or self.sliding_window is not None
                or self.alibi_slopes is not None
                or self.sinks is not None
                or config.speculative_config is not None
                or config.kv_transfer_config is not None
            ):
                raise ValueError(
                    "RL-Kernel Ascend attention requires standard causal decoder attention"
                )

        def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
            if not attn_metadata.num_actual_tokens:
                return output.zero_()
            if len(kv_cache) != 2 or any(cache.dtype != query.dtype for cache in kv_cache):
                raise ValueError("RL-Kernel Ascend attention requires unquantized K/V cache planes")
            k, v = kv_cache
            if getattr(self, "use_bnsd_kv_cache", False):
                k, v = k.transpose(1, 2), v.transpose(1, 2)
            result = operator(query, (k, v), attn_metadata, scale=self.scale)
            output[: len(result)].view_as(result).copy_(result)
            output[len(result) :].zero_()
            integration.record_execution("attention", operator)
            return output

    def select_impl() -> type:
        if native_impl() is not AscendAttentionBackendImpl:
            raise ValueError("RL-Kernel Ascend attention requires the standard vLLM-Ascend backend")
        return RlKernelAscendAttentionImpl

    def select_backend(_cls, *args: Any, **kwargs: Any) -> str:
        backend = native_select_backend(*args, **kwargs)
        if backend != standard_backend:
            raise ValueError(f"RL-Kernel Ascend attention does not support backend {backend}")
        return backend

    integration.install_operator("attention", operator)
    NPUPlatform.get_attn_backend_cls = classmethod(select_backend)
    AscendAttentionBackend.get_impl_cls = staticmethod(select_impl)
    integration.record_installed_hook(
        "attention", "vllm_ascend.attention.attention_v1.AscendAttentionBackend.get_impl_cls"
    )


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
    return bool(getattr(_EXTRA_CTX, "capturing", False))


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
        cache_info = {}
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
            provenance=None if capture else cache_info,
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
            **cache_info,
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
    Qwen3Attention._rl_kernel_ascend_original_init = original
    Qwen3Attention.__init__ = init

    def restore() -> None:
        if Qwen3Attention.__init__ is init:
            Qwen3Attention.__init__ = original
            del Qwen3Attention._rl_kernel_ascend_original_init

    return restore
