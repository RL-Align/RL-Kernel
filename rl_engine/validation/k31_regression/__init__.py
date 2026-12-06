# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 regression harnesses (RFC #924, WS1 closeout).

``batch_chunk_graph`` is the batch / chunk / CUDA-graph regression matrix (item 30). Modules are
imported lazily so that ``reference`` (the bitwise_row_diff golden) has no heavy dependencies.
"""

__all__ = ["batch_chunk_graph", "core", "reference"]
