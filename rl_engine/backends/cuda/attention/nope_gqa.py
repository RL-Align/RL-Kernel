# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA bindings for Nemotron's causal suffix queries."""

from typing import Optional

import torch

from rl_engine.backends.cuda.attention.deterministic_attn import (
    DeterministicAttentionCoreResult,
    DeterministicAttentionOp,
)
from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
from rl_engine.contracts.operators.nope_gqa import NoPEGQAAttentionContract

DEFAULT = NoPEGQAAttentionContract()


def validate_inputs(contract, q, k, v):
    if not isinstance(contract, NoPEGQAAttentionContract):
        raise TypeError("expected a NoPEGQAAttentionContract")
    contract.validate_shapes(q.shape, k.shape, v.shape)
    if torch.version.hip is not None or not q.is_cuda or not q.device == k.device == v.device:
        raise ValueError("NoPE Q/K/V require one NVIDIA CUDA device")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise ValueError("strict NoPE requires bfloat16 Q/K/V")
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError("this CUDA schedule is qualified on SM90 only")


class NoPEGQACudaOp:
    """Run one explicitly selected core for training and the lifetime of a cache."""

    def __init__(self, *, backend: str = "fa4"):
        self.backend = backend
        self.flash: Optional[StrictFlashAttention4Core] = None
        self.materialized: Optional[DeterministicAttentionOp] = None
        if backend == "fa4":
            self.flash = StrictFlashAttention4Core()
        elif backend == "materialized":
            self.materialized = DeterministicAttentionOp()
        else:
            raise ValueError("NoPE backend must be 'fa4' or 'materialized'")

    def __call__(self, q, k, v, *, contract=DEFAULT):
        validate_inputs(contract, q, k, v)
        with torch.cuda.device(q.device):
            if self.flash is not None:
                result = self.flash.forward_trailing_bshd_with_lse(
                    q.transpose(1, 2).contiguous(),
                    k.transpose(1, 2).contiguous(),
                    v.transpose(1, 2).contiguous(),
                    scale=contract.scale,
                )
                out, lse = result.out.transpose(1, 2), result.lse
                details = result.provenance
            elif self.materialized is not None:
                out, lse = self.materialized.forward_with_lse(
                    q, k, v, causal=True, scale=contract.scale
                )
                details = {
                    "strict_core_id": self.materialized.core_id,
                    "strict_schedule": self.materialized.strict_schedule,
                    "attention_backend": self.materialized.backend_id,
                    "num_splits": 1,
                    "reference_only": True,
                    "fallback": False,
                }
            else:
                raise RuntimeError("selected NoPE attention backend unavailable")
        return self._result(out, lse, details, contract)

    def paged_decode(self, q, k_cache, v_cache, page_table, length, *, contract):
        """Read a validated one-token update directly from the caller's cache."""
        if self.flash is None:
            raise RuntimeError("direct paged NoPE decode requires the strict FA4 core")
        with torch.cuda.device(q.device):
            result = self.flash.forward_paged_bshd_with_lse(
                q.transpose(1, 2).contiguous(),
                k_cache,
                v_cache,
                page_table=page_table,
                seqused_k=torch.full((q.size(0),), length, device=q.device, dtype=torch.int32),
                max_seqlen_k=length,
                scale=contract.scale,
            )
        return self._result(result.out.transpose(1, 2), result.lse, result.provenance, contract)

    @staticmethod
    def _result(out, lse, details, contract):
        return DeterministicAttentionCoreResult(
            out=out,
            lse=lse.detach(),
            provenance={
                **details,
                "rope_applied": False,
                "split_kv_mode": "disabled",
                "kv_cache_layout": details.get("kv_layout", "none"),
                "tp_size": contract.tp_size,
                "tp_rank": contract.tp_rank,
                "first_kv_head": contract.first_kv_head,
            },
        )


def build_nope_fa4() -> NoPEGQACudaOp:
    """The registry's FA4 descriptor cannot be rebound to the audit kernel."""
    return NoPEGQACudaOp(backend="fa4")
