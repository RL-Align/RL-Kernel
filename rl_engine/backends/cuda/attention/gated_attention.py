# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA backend of Muse Glimmer ``global_gated_attention`` (RFC #501 F4).

The kernels live in ``csrc/cuda/attention/gated_attention.cu`` and match the Triton kernels of
the same contract bit for bit. Dispatch, validation and autograd are in
``rl_engine.ops.attention.gated_attention``; a missing extension symbol raises there.
"""

from __future__ import annotations


class CudaGlobalGatedAttentionOp:
    """Strict CUDA backend of ``global_gated_attention`` (training layout, autograd)."""

    backend = "cuda"

    def __call__(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return self.forward(q, k, v, gate, cu_seqlens, max_seqlen)

    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        from rl_engine.ops.attention.gated_attention import global_gated_attention

        return global_gated_attention(q, k, v, gate, cu_seqlens, max_seqlen, backend=self.backend)


__all__ = ["CudaGlobalGatedAttentionOp", "CudaLocalGatedAttentionOp"]


class CudaLocalGatedAttentionOp(CudaGlobalGatedAttentionOp):
    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        from rl_engine.ops.attention.local_gated_attention import local_gated_attention

        return local_gated_attention(q, k, v, gate, cu_seqlens, max_seqlen, backend=self.backend)
