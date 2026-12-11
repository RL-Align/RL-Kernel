# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch FP32 and independent FP64 oracles for Kimi-K3.1 latent MoE."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.latent_moe import (
    LATENT_SIZE,
    RMS_NORM_EPS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TOP_K,
    K31ExpertOwnershipMap,
)


@contextmanager
def reference_math(device_type: str = "cuda") -> Iterator[None]:
    """Keep the reference forward and VJP independent of ambient AMP and TF32."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


def reference_situ_glu(packed: Tensor, *, dtype: torch.dtype = torch.float64) -> Tensor:
    gate, up = packed.to(dtype).chunk(2, dim=-1)
    return ((SITU_BETA * (gate / SITU_BETA).tanh()) * gate.sigmoid()) * (
        SITU_LINEAR_BETA * (up / SITU_LINEAR_BETA).tanh()
    )


def reference_rmsnorm(
    x: Tensor, weight: Tensor, *, dtype: torch.dtype = torch.float32, hf: bool = False
) -> Tensor:
    """Float oracle with optional HF BF16-before-scale rounding."""
    rows = x.to(dtype)
    normal = rows * torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + RMS_NORM_EPS)
    if hf:
        return normal.bfloat16() * weight.bfloat16()
    return normal * weight.to(dtype)


def reference_latent_down_proj(
    x: Tensor, weight: Tensor, *, dtype: torch.dtype = torch.float32
) -> Tensor:
    with reference_math(x.device.type):
        return F.linear(x.to(dtype), weight.to(dtype))


def reference_latent_norm_up_proj(
    comb: Tensor,
    gamma: Tensor,
    weight: Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    hf: bool = False,
) -> Tensor:
    with reference_math(comb.device.type):
        norm = reference_rmsnorm(comb, gamma, dtype=dtype, hf=hf)
        return F.linear(norm.to(dtype), weight.to(dtype))


def reference_mlp(
    x: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Independent full-precision oracle for the dense and shared SiTU-GLU MLPs."""
    with reference_math(x.device.type):
        rows = x.to(dtype)
        g = F.linear(rows, w_gate.to(dtype))
        u = F.linear(rows, w_up.to(dtype))
        product = reference_situ_glu(torch.cat((g, u), dim=-1), dtype=dtype)
        return F.linear(product, w_down.to(dtype))


reference_dense_mlp = reference_mlp
reference_shared_experts_mlp = reference_mlp


def reference_dispatch_map(
    ids: Tensor,
    weights: Tensor,
    *,
    ep_size: int = 1,
    ep_rank: int = 0,
    global_token_ids: Tensor | None = None,
    token_base: int = 0,
) -> dict[str, Tensor]:
    """Slow Python tuple-sort oracle for valid CPU or CUDA fixtures."""
    owner = K31ExpertOwnershipMap(ep_size, ep_rank)
    id_rows, weight_rows = ids.tolist(), weights.tolist()
    global_ids = (
        list(range(token_base, token_base + len(id_rows)))
        if global_token_ids is None
        else global_token_ids.tolist()
    )
    routes = sorted(
        (expert, global_ids[row], slot, row, weight_rows[row][slot])
        for row, experts in enumerate(id_rows)
        for slot, expert in enumerate(experts)
        if owner.lo <= expert < owner.hi
    )
    counts = [0] * owner.num_local_experts
    for expert, *_ in routes:
        counts[expert - owner.lo] += 1
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    fields = {
        "expert_offsets": (offsets, torch.int32),
        "local_expert_ids": ([expert - owner.lo for expert, *_ in routes], torch.int32),
        "global_expert_ids": ([expert for expert, *_ in routes], torch.int32),
        "token_indices": ([row for _, _, _, row, _ in routes], torch.int32),
        "global_token_ids": ([token for _, token, *_ in routes], torch.int64),
        "slot_indices": ([slot for _, _, slot, *_ in routes], torch.int32),
        "route_weights": ([weight for *_, weight in routes], torch.float32),
        "global_slot_keys": ([token * TOP_K + slot for _, token, slot, *_ in routes], torch.int64),
        "output_slot": ([row * TOP_K + slot for _, _, slot, row, _ in routes], torch.int32),
    }
    return {
        name: torch.tensor(data, dtype=dtype, device=ids.device)
        for name, (data, dtype) in fields.items()
    }


def reference_gather_latent(rows: Tensor, token_indices: Tensor) -> Tensor:
    selected = [rows[row] for row in token_indices.tolist()]
    return torch.stack(selected) if selected else rows.new_empty((0, LATENT_SIZE))


def reference_scatter_to_slots(rows: Tensor, output_slot: Tensor, tokens: int) -> Tensor:
    result = rows.new_zeros((tokens, TOP_K, LATENT_SIZE))
    for row, index in enumerate(output_slot.tolist()):
        token, slot = divmod(index, TOP_K)
        result[token, slot] = rows[row]
    return result
