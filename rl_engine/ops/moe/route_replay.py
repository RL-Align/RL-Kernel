# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Replay one MoE layer's ordered expert IDs onto the same packed logical tokens."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.moe.contract import tensor_bytes
from rl_engine.reference.moe import route_softmax_topk, route_weights
from rl_engine.reference.packing.pack import NativePackOp

ROUTE_SCHEMA = "moe-route-v1"


@dataclass(frozen=True)
class RouteRecord:
    """A layer's int32 expert IDs and int64 sequence spans and logical positions."""

    layer: int
    ids: Tensor
    cu_seqlens: Tensor
    seq_ids: Tensor
    token_positions: Tensor

    def _validate_layout(self) -> None:
        if self.ids.ndim != 2:
            raise ValueError("record ids must be a matrix")
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        for name in ("cu_seqlens", "seq_ids", "token_positions"):
            vector = getattr(self, name)
            if vector.ndim != 1 or vector.dtype != torch.int64:
                raise ValueError(f"{name} must be an int64 vector")

        tokens = self.ids.shape[0]
        cu = self.cu_seqlens
        if cu.numel() != self.seq_ids.numel() + 1:
            raise ValueError("seq_ids must name one sequence per cu_seqlens span")
        if int(cu[0]) != 0 or int(cu[-1]) != tokens or bool((cu[1:] < cu[:-1]).any()):
            raise ValueError("cu_seqlens must be nondecreasing from 0 to the number of tokens")
        if self.seq_ids.unique().numel() != self.seq_ids.numel():
            raise ValueError("seq_ids must be distinct")
        pos = self.token_positions
        if pos.shape != (tokens,) or bool((pos < 0).any()):
            raise ValueError("token_positions must name one nonnegative position per token")
        boundaries = pos.new_zeros(tokens + 1, dtype=torch.bool)
        boundaries.index_fill_(0, cu.to(pos.device), True)
        if bool(((pos[1:] <= pos[:-1]) & ~boundaries[1:tokens]).any()):
            raise ValueError("token_positions must increase within each sequence")

    def validate(self, contract: MoERoutingContract) -> None:
        contract.validate_ids(self.ids)
        self._validate_layout()


def record_routes(
    dense_ids: Tensor,
    mask: Tensor,
    seq_ids: Tensor,
    layer: int,
    contract: MoERoutingContract,
    *,
    token_positions: Tensor,
) -> RouteRecord:
    """Pack IDs and logical positions using the same mask; ignore inactive entries."""
    if dense_ids.ndim != 3 or dense_ids.shape[2] != contract.top_k:
        raise ValueError(f"dense_ids must have shape [B, S, {contract.top_k}]")
    if dense_ids.dtype != torch.int32:
        raise ValueError("dense_ids must be int32")
    if mask.shape != dense_ids.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("mask must be bool [B, S]")
    if token_positions.shape != mask.shape or token_positions.dtype != torch.int64:
        raise ValueError("token_positions must be int64 [B, S]")
    if not (dense_ids.device == mask.device == token_positions.device):
        raise ValueError("dense_ids, mask and token_positions must be on the same device")
    if mask.shape[0] == 0:
        # NativePackOp's reshape(0, -1) cannot infer the second dimension.
        ids = dense_ids.reshape(0, contract.top_k)
        cu = dense_ids.new_zeros(1, dtype=torch.int64)
    else:
        ids, cu = NativePackOp()(dense_ids, mask)
    record = RouteRecord(layer, ids, cu, seq_ids.clone(), token_positions[mask])
    record.validate(contract)
    return record


def route_hash(record: RouteRecord, contract: MoERoutingContract) -> str:
    """Digest of expert sets in packed logical token order, not of expert slots."""
    record.validate(contract)
    header = (
        f"{ROUTE_SCHEMA}|layer={record.layer}|E={contract.num_experts}|k={contract.top_k}"
        f"|B={record.seq_ids.numel()}|T={record.ids.shape[0]}|"
    )
    h = hashlib.sha256(header.encode())
    for data in (
        record.seq_ids,
        record.cu_seqlens,
        record.token_positions,
        record.ids.sort(dim=1).values,
    ):
        h.update(tensor_bytes(data))
    return h.hexdigest()


def route(
    logits: Tensor,
    contract: MoERoutingContract,
    record: RouteRecord | None = None,
    *,
    seq_ids: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    token_positions: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Replay IDs only when the trainer independently supplied identical layout metadata."""
    if record is None:
        return route_softmax_topk(logits, contract)
    record._validate_layout()
    for name, actual, expected in (
        ("seq_ids", seq_ids, record.seq_ids),
        ("cu_seqlens", cu_seqlens, record.cu_seqlens),
        ("token_positions", token_positions, record.token_positions),
    ):
        if (
            actual is None
            or actual.dtype != expected.dtype
            or not torch.equal(actual.cpu(), expected.cpu())
        ):
            raise ValueError(f"trainer {name} must match the packed route record")
    return route_weights(logits, record.ids, contract), record.ids
