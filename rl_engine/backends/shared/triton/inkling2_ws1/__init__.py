# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant Triton kernels for the Inkling 2 Mini WS1 rows (INK-56).

Rows covered: INK-06 token embedding, INK-10 short convolution, INK-16 dynamic
K/V convolution, INK-17 O projection + residual, INK-32/40 softcapped logprob.
The model-facing wrappers live in ``rl_engine.models.inkling2``; this package
holds only the kernels and their launchers.
"""

from __future__ import annotations

__all__ = [
    "conv",
    "embedding",
    "o_residual",
    "softcap_logprob",
]
