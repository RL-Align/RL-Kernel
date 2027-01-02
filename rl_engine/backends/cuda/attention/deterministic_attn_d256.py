# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict causal D256 / GQA-6 attention on CUDA with paged KV (RFC #954 row 14).

Kernels: ``csrc/cuda/attention/deterministic_attention_d256.cu``. ROCm uses the Triton port.
"""

from __future__ import annotations

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.attention_d256 import DeterministicAttentionD256Base, PagedKVLayout

_DKV_KEYS_PER_JOB = 16  # must match kDkvTile


class DeterministicAttentionD256Op(DeterministicAttentionD256Base):
    """CUDA kernel path: the strict D256 core for training and rollout."""

    backend_id = "rlkernel.cuda.deterministic_attention_d256"

    def __init__(self) -> None:
        if not _EXT_AVAILABLE or not hasattr(_C, "deterministic_attention_d256_forward"):
            raise RuntimeError(
                "Strict D256 attention needs the CUDA build of rl_engine._C. "
                "Rebuild the native extension."
            )

    def _forward_impl(self, q, k_pages, v_pages, meta, output_fp32):
        return _C.deterministic_attention_d256_forward(
            q, k_pages, v_pages, meta.page_table, meta.token_req, meta.token_pos, output_fp32
        )

    def _backward_impl(self, grad_out, q, k_pages, v_pages, meta, state):
        return _C.deterministic_attention_d256_backward(
            grad_out,
            q,
            k_pages,
            v_pages,
            meta.page_table,
            meta.token_req,
            meta.token_pos,
            meta.query_start,
            meta.seq_lens,
            meta.jobs(_DKV_KEYS_PER_JOB),
            state,
        )


__all__ = ["DeterministicAttentionD256Op", "PagedKVLayout"]
