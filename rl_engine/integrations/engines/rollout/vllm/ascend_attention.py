# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Eager vLLM-Ascend rollout adapter for decoder self-attention."""

from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.ascend.attention import DeterministicAttentionAscendOp
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.ops.attention.paged import paged_attention_with_lse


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


def install_ascend_attention(integration: VllmIntegration) -> None:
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
