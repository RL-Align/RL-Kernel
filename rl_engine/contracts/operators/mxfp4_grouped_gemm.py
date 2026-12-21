# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Static ownership, arithmetic choices and dynamic routing for K3.1 experts."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.contracts.operators.latent_moe import NUM_EXPERTS, TOP_K, K31ExpertOwnershipMap
from rl_engine.contracts.operators.mxfp4_weight import (
    K31MXFP4WeightContract,
    MXFP4ContractError,
    ValidatedK31MXFP4Weight,
    _fp32_scalar,
)
from rl_engine.moe.mx_format import MX_BLOCK

W4A16 = "k31-mxfp4-w4a16-grouped-v2"
W4A8 = "k31-mxfp4-w4a8-grouped-v2"
MAX_ROWS = torch.iinfo(torch.int32).max


def check(condition: Tensor, message: str) -> None:
    """Device assertions are replayed, including on buffers changed after capture."""
    if condition.is_cuda:
        with torch.cuda.device(condition.device):
            if torch.cuda.is_current_stream_capturing():
                torch._assert_async(condition, message)
                return
    if not bool(condition):
        raise MXFP4ContractError(message)


def tensor(
    x: Tensor, dtype: torch.dtype, shape: tuple[int, ...], device: torch.device, name: str
) -> None:
    if (
        not isinstance(x, Tensor)
        or x.dtype != dtype
        or x.shape != shape
        or x.device != device
        or x.layout != torch.strided
    ):
        raise MXFP4ContractError(f"expected {name} {dtype} {shape} on {device}")


def finite(x: Tensor, name: str) -> None:
    if x.numel() == 0:
        return
    # aminmax propagates NaN and detects both infinities. Reduce before
    # checking finiteness so even a large activation needs no full-size mask.
    lo, hi = torch.aminmax(x.detach())
    # Strict comparisons also reject NaNs. Keep both comparisons on device.
    valid = (lo > -torch.inf) & (hi < torch.inf)
    if x.is_cuda:
        with torch.cuda.device(x.device):
            torch._assert_async(valid, f"non-finite {name}")
    else:
        check(valid, f"non-finite {name}")


def check_placement(placement: str) -> None:
    if placement != "situ_glu":
        raise MXFP4ContractError("K31 requires route_weight_placement='situ_glu'")


def check_p(
    p: Tensor | None, shape: tuple[int, ...], device: torch.device, *, required: bool
) -> None:
    if (p is not None) != required:
        raise MXFP4ContractError("routing weights must be supplied exactly at the chosen placement")
    if p is not None:
        tensor(p, torch.float32, shape, device, "routing weights")
        finite(p, "routing weights")


def check_keys(q: Tensor, rows: int, device: torch.device, active: Tensor | None = None) -> None:
    tensor(q, torch.int64, (rows,), device, "global_slot_keys")
    check((q >= 0).all(), "negative transport key")
    ordered = (q if active is None else q.masked_fill(~active, -1)).sort().values
    check(((ordered[1:] < 0) | (ordered[1:] != ordered[:-1])).all(), "duplicate owner key")


def inverse_slots(inv: Tensor, rows: int, device: torch.device) -> Tensor:
    if (
        inv.dtype not in (torch.int32, torch.int64)
        or inv.shape not in ((rows,), (rows // TOP_K, TOP_K))
        or rows % TOP_K
        or inv.device != device
    ):
        raise MXFP4ContractError(f"inverse slot map must be integer [T,{TOP_K}] or [{TOP_K}*T]")
    flat = inv.reshape(-1).long().resolve_neg()
    check(
        (flat.sort().values == torch.arange(rows, device=device)).all(),
        "duplicate, missing or out-of-range return slot",
    )
    return flat


def ids_from_offsets(offsets: Tensor, rows: int, experts: int, device: torch.device) -> Tensor:
    if not 0 <= rows <= MAX_ROWS:
        raise MXFP4ContractError("row count exceeds int32")
    tensor(offsets, torch.int32, (experts + 1,), device, "expert_offsets")
    check(
        (offsets[0] == 0) & (offsets[-1] == rows) & (offsets[1:] >= offsets[:-1]).all(),
        "invalid expert_offsets",
    )
    return torch.searchsorted(
        offsets[1:].contiguous(),
        torch.arange(rows, device=device, dtype=torch.int32),
        right=True,
        out_int32=True,
    )


@dataclass(frozen=True)
class K31MXFP4GroupedGemmContract:
    layer_idx: int = 1
    ep_size: int = 1
    ep_rank: int = 0
    profile: str = W4A16
    route_weight_placement: str = "situ_glu"
    shared_grad_scope: str = "global"

    def __post_init__(self) -> None:
        _ = self.owner
        if self.profile not in (W4A16, W4A8):
            raise MXFP4ContractError("unsupported K31 grouped GEMM profile")
        check_placement(self.route_weight_placement)
        if self.shared_grad_scope not in ("global", "rank_local"):
            raise MXFP4ContractError("expected global or rank_local adapter gradients")

    @property
    def owner(self) -> K31ExpertOwnershipMap:
        return K31ExpertOwnershipMap(self.ep_size, self.ep_rank, self.layer_idx)


DEFAULT_CONTRACT = K31MXFP4GroupedGemmContract()


def check_decode(weight: ValidatedK31MXFP4Weight) -> None:
    # Codes below 253 are finite for every E2M1 value. Bound scratch even
    # when the entire bank is filled with exceptional scales.
    scales = weight._scales.reshape(-1)
    if not bool(scales.amax() >= 253):
        return
    packed = weight._packed.view(-1, MX_BLOCK // 2)
    for start in range(0, scales.numel(), 1 << 20):
        s = scales[start : start + (1 << 20)]
        b = packed[start : start + s.numel()]
        mag = torch.maximum(b & 7, (b >> 4) & 7).amax(dim=1)
        check(
            ~(((s == 253) & (mag >= 6)) | ((s == 254) & (mag >= 4)) | (s == 255)).any(),
            "non-finite decoded MXFP4 weight",
        )


@dataclass(frozen=True, eq=False)
class K31GroupedWeight:
    """Attach the checkpoint identity to an owned item 10 snapshot once, before capture."""

    weight: ValidatedK31MXFP4Weight
    projection: str
    layer_idx: int
    expert_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.weight, ValidatedK31MXFP4Weight):
            raise MXFP4ContractError("a validated packed MXFP4 weight is required")
        if self.projection not in ("w13", "w2"):
            raise MXFP4ContractError("projection must be w13 or w2")
        count = len(self.expert_ids)
        if not count or NUM_EXPERTS % count or any(type(i) is not int for i in self.expert_ids):
            raise MXFP4ContractError("invalid expert bank")
        owner = K31ExpertOwnershipMap(
            NUM_EXPERTS // count, self.expert_ids[0] // count, self.layer_idx
        )
        if self.expert_ids != owner.experts:
            raise MXFP4ContractError("global expert IDs must follow contiguous owner order")
        shape = K31MXFP4WeightContract().logical_shape(self.projection)
        if self.weight.shape != (count, *shape):
            raise MXFP4ContractError("invalid packed projection shape")
        check_decode(self.weight)

    def require(
        self, contract: K31MXFP4GroupedGemmContract, projection: str, device: torch.device
    ) -> None:
        if (
            self.layer_idx != contract.layer_idx
            or self.projection != projection
            or self.expert_ids != contract.owner.experts
            or self.weight.device != device
        ):
            raise MXFP4ContractError("layer, projection, expert ownership or device mismatch")


@dataclass(frozen=True, eq=False)
class K31ExpertLoRASpec:
    """Unmerged BF16 adapter. A leading singleton selects a shared adapter."""

    a: Tensor
    b: Tensor
    alpha: float
    version: str = "k31-lora-v1"

    def __post_init__(self) -> None:
        if self.a.ndim != 3 or self.b.ndim != 3 or self.a.shape[1] <= 0:
            raise MXFP4ContractError("expected rank-positive adapter banks")
        if (
            self.a.dtype != torch.bfloat16
            or self.b.dtype != torch.bfloat16
            or self.a.device != self.b.device
            or self.a.shape[:2] != self.b.shape[::2]
        ):
            raise MXFP4ContractError("expected BF16 A[P,r,K], B[P,N,r] on one device")
        if not isinstance(self.alpha, (float, int)) or isinstance(self.alpha, bool):
            raise MXFP4ContractError("expected numeric LoRA alpha")
        if not isinstance(self.version, str) or not self.version:
            raise MXFP4ContractError("expected a nonempty adapter version")
        _ = self.scale

    @property
    def scale(self) -> float:
        return _fp32_scalar(self.alpha / self.a.shape[1], "LoRA scale")

    @property
    def shared(self) -> bool:
        return self.a.shape[0] == 1

    def require(self, bank: K31GroupedWeight, contract: K31MXFP4GroupedGemmContract) -> None:
        count, n, k = bank.weight.shape
        if self.shared:
            if (
                torch.is_grad_enabled()
                and (self.a.requires_grad or self.b.requires_grad)
                and count != NUM_EXPERTS
                and contract.shared_grad_scope != "rank_local"
            ):
                raise MXFP4ContractError("global shared gradients require a cross-rank reducer")
            count = 1
        r = self.a.shape[1]
        tensor(self.a, torch.bfloat16, (count, r, k), bank.weight.device, "LoRA A")
        tensor(self.b, torch.bfloat16, (count, n, r), bank.weight.device, "LoRA B")
        finite(self.a, "LoRA A")
        finite(self.b, "LoRA B")
