# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Extension boundary for the strict Hopper DSA indexer."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.extension import _C
from rl_engine.runtime.policy import route_report_enabled

BACKEND_ID = "rlkernel.cuda.sm90.dsa_indexer.v1"


def cuda_op(tensor: Tensor, name: str) -> Callable[..., Any]:
    """Resolve an SM90 symbol, including when the installed extension predates item 15."""
    if (
        torch.version.hip is not None
        or not tensor.is_cuda
        or torch.cuda.get_device_capability(tensor.device) != (9, 0)
    ):
        raise RuntimeError("DSA indexer requires NVIDIA CUDA Hopper SM90")
    op = getattr(_C, f"dsa_indexer_{name}", None)
    if op is None:
        raise RuntimeError(f"rl_engine._C lacks dsa_indexer_{name}; rebuild the CUDA extension")
    return op


def linear_cuda(x: Tensor, weight: Tensor) -> Tensor:
    """Run the indexer's fixed SM90 GEMM independently of ambient GEMM policy."""
    from rl_engine.backends.shared.triton.attention.dsa_indexer import linear_fp32_accum

    with torch.cuda.device(x.device):
        return linear_fp32_accum(x, weight)


@lru_cache(maxsize=2)
def _report_route(profile: str) -> None:
    print(
        f"[RL-Kernel][route] module=dsa_indexer actual={BACKEND_ID} profile={profile}", flush=True
    )


def scores_cuda(
    q: Tensor,
    keys: Tensor,
    weights: Tensor,
    k_scale: Tensor | None,
    starts: Tensor,
    ends: Tensor,
    *,
    width: int,
    profile: str,
    block_table: Tensor | None = None,
    page_size: int = 0,
    out: Tensor | None = None,
) -> Tensor:
    op = cuda_op(q, "scores")
    if route_report_enabled():
        _report_route(profile)
    args = (
        q.contiguous(),
        keys if block_table is not None and keys.dtype == torch.uint8 else keys.contiguous(),
        weights.contiguous(),
        None if k_scale is None else k_scale.contiguous(),
        starts,
        ends,
        width,
        block_table,
        page_size,
    )
    if out is None:
        return op(*args)
    op(*args, out)
    torch.autograd.graph.increment_version(out)
    return out
