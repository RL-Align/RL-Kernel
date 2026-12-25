# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash routed experts over expert parallelism (RFC #1408 slice 30a).

512 routed experts, Top-16, on the 1536-wide latent, EP size 1/2/4/8/16/32::

    x_lat [T, D], ids / weights [T, 16]                         home rank
      -> build_route, dispatch_tokens, dispatch_slots           rl_engine.distributed.ep
      -> experts on the owner, rows in (expert, global token, slot) order
      -> return_outputs: one row per (token, slot), no summation on the way
      -> slot_fanin: FP32, ascending slot                       home rank, slice 17c

Global token ids are rank-major, so the row order on an owner is the EP1 order. Nothing that
rounds depends on the EP size as long as the expert kernel is row-local.

The backward uses the saved forward route: ``dout`` goes to the owners as token rows, and
``dx`` and ``dp_s`` come back one row per slot. ``dx`` takes the same slot-order FP32 fan-in.

The input is the latent after ``pre_expert_proj`` and the output is the FP32 input of
``post_expert_proj``. The router, both projections, the shared expert and the norm are other
RFC rows.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.distributed.ep import (
    EpCombineMapping,
    EpExchange,
    EpIdentity,
    EpPlacement,
    EpRoute,
    TorchAllToAll,
)
from rl_engine.kernels.ops.pytorch.moe.hy41_route_plan import (
    NUM_EXPERTS,
    TOP_K,
    build_plan,
    check_ids_layout,
    check_ids_values,
    combine_backward,
    dispatch,
    inverse_from_keys,
    slot_fanin,
    weights_backward,
)
from rl_engine.models.hy41_flash.reference_experts import Hy41ExpertCompute, Hy41ExpertRows

SUPPORTED_EP_SIZES = (1, 2, 4, 8, 16, 32)
OWNERSHIP_VERSION = "hy41-ep-contiguous-v1"


class Hy41EPError(ValueError):
    """An expert-parallel setup or input that is refused; ``code`` names the reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


# --------------------------------------------------------------------------- ownership


def _require_ep_size(ep_size: int) -> None:
    if type(ep_size) is not int or ep_size not in SUPPORTED_EP_SIZES:
        raise Hy41EPError(
            "unsupported_ep_size", f"EP size {ep_size!r}; supported: {SUPPORTED_EP_SIZES}"
        )


def contiguous_placement(ep_size: int) -> EpPlacement:
    """Expert ``e`` lives on rank ``e // (512 / ep_size)``."""
    _require_ep_size(ep_size)
    per = NUM_EXPERTS // ep_size
    return EpPlacement.from_owners([e // per for e in range(NUM_EXPERTS)], ep_size)


def placement_from_rank_experts(rank_experts: Sequence[Sequence[int]]) -> EpPlacement:
    """Placement from the experts each rank claims. Every expert needs exactly one owner."""
    _require_ep_size(len(rank_experts))
    owner = [-1] * NUM_EXPERTS
    for rank, experts in enumerate(rank_experts):
        for e in map(int, experts):
            if not 0 <= e < NUM_EXPERTS:
                raise Hy41EPError("invalid_expert_id", f"expert {e} outside [0, {NUM_EXPERTS})")
            if owner[e] >= 0:
                raise Hy41EPError(
                    "duplicate_owner", f"expert {e} claimed by ranks {owner[e]} and {rank}"
                )
            owner[e] = rank
    missing = [e for e, rank in enumerate(owner) if rank < 0]
    if missing:
        raise Hy41EPError(
            "missing_owner", f"{len(missing)} experts have no owner, first {missing[0]}"
        )
    return EpPlacement.from_owners(owner, len(rank_experts))


def _fingerprint64(placement: EpPlacement) -> int:
    return int(placement.fingerprint.rsplit(":", 1)[1][:15], 16)


def check_group_ownership(transport: Any, placement: EpPlacement, held: Sequence[int]) -> None:
    """Compare every rank's ownership table and the experts it really holds.

    All ranks gather the same table and apply the same rules, so either every rank returns or
    every rank raises the same code. A rank with an unusable map reports it here instead of
    raising alone and leaving its peers in the next collective.
    """
    held = [int(e) for e in held]
    valid = placement.expert_owner.numel() == NUM_EXPERTS and all(
        0 <= e < NUM_EXPERTS for e in held
    )
    counts = torch.bincount(
        torch.tensor(held if valid else [], dtype=torch.int64), minlength=NUM_EXPERTS
    )
    head = torch.tensor([valid, placement.num_ranks, _fingerprint64(placement)], dtype=torch.int64)
    table = transport.gather_signature(torch.cat((head, counts)).to(transport.device)).cpu()

    bad = torch.nonzero(table[:, 0] == 0).reshape(-1).tolist()
    if bad:
        raise Hy41EPError("invalid_map", f"ranks {bad}: map or held experts not in the 512 range")
    sizes = table[:, 1].tolist()
    if any(size != transport.size for size in sizes):
        raise Hy41EPError(
            "ep_size_mismatch", f"ranks declare EP sizes {sizes} in a group of {transport.size}"
        )
    if transport.size not in SUPPORTED_EP_SIZES:
        raise Hy41EPError("unsupported_ep_size", f"group of {transport.size} ranks")
    if not bool((table[:, 2] == table[0, 2]).all()):
        differ = torch.nonzero(table[:, 2] != table[0, 2]).reshape(-1).tolist()
        raise Hy41EPError("ownership_mismatch", f"ranks {differ} disagree with rank 0's map")
    holders = table[:, 3:]
    total = holders.sum(0)
    for code, wrong in (("missing_owner", total == 0), ("duplicate_owner", total > 1)):
        if bool(wrong.any()):
            first = int(torch.nonzero(wrong)[0])
            ranks = torch.nonzero(holders[:, first]).reshape(-1).tolist()
            raise Hy41EPError(
                code, f"{int(wrong.sum())} experts, first {first}, held by ranks {ranks}"
            )
    misplaced = torch.nonzero(holders.argmax(0) != placement.expert_owner).reshape(-1)
    if misplaced.numel():
        raise Hy41EPError("holder_is_not_owner", f"expert {int(misplaced[0])} is on another rank")


# --------------------------------------------------------------------------- transport


class Hy41AllToAll(TorchAllToAll):
    """The shared all-to-all on CUDA NCCL, or on CPU gloo for reference runs."""

    def __init__(self, group=None) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            raise Hy41EPError("no_process_group", "expert parallelism needs a process group")
        backend = str(dist.get_backend(group)).lower()
        if backend == "nccl" and torch.version.cuda:
            self.device = torch.device("cuda", torch.cuda.current_device())
        elif backend == "gloo":
            self.device = torch.device("cpu")
        else:
            raise Hy41EPError("unsupported_backend", f"{backend!r}; use CUDA NCCL or CPU gloo")
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)

    def gather_signature(self, signature: Tensor) -> Tensor:
        # gloo accepts only the concatenated output layout, NCCL accepts both.
        output = signature.new_empty(self.size * signature.numel())
        dist.all_gather_into_tensor(output, signature, group=self.group)
        return output.view(self.size, -1)


# --------------------------------------------------------------------------- the layer


def _fanin(rows: Tensor, inv: Tensor) -> Tensor:
    """Slice 17c: FP32 output, ascending slot."""
    if rows.device.type == "cuda":
        from rl_engine.kernels.ops.cuda.moe.hy41_route_plan import slot_fanin_cuda

        return slot_fanin_cuda(rows, inv, torch.float32)
    return slot_fanin(rows, inv, torch.float32)


def _require_expert_major(local_experts: Tensor, offsets: Tensor) -> None:
    """Grouped kernels read one segment per expert, so token-major rows would silently reach
    the wrong expert."""
    segments = torch.repeat_interleave(
        torch.arange(offsets.numel() - 1, device=offsets.device), offsets[1:] - offsets[:-1]
    )
    if not torch.equal(local_experts, segments):
        raise Hy41EPError("rows_not_expert_major", "expert rows do not match the expert offsets")


def _check_inputs(x_lat: Tensor, ids: Tensor, weights: Tensor, latent: int) -> None:
    check_ids_layout(ids)
    if x_lat.dtype != torch.bfloat16 or x_lat.shape != (ids.shape[0], latent):
        raise Hy41EPError("bad_input", f"x_lat must be BF16 [{ids.shape[0]}, {latent}]")
    if weights.dtype != torch.float32 or weights.shape != ids.shape:
        raise Hy41EPError("bad_input", "weights must be FP32 with the shape of ids")
    check_ids_values(ids, NUM_EXPERTS)


def _check_rows(name: str, rows: Tensor, shape: tuple[int, ...]) -> None:
    if tuple(rows.shape) != shape or rows.dtype not in (torch.bfloat16, torch.float32):
        raise Hy41EPError(
            "bad_expert_output", f"{name} is {rows.dtype} {tuple(rows.shape)}, expected {shape}"
        )


@dataclass(eq=False)
class Hy41EPContext:
    """One forward call, consumed by exactly one backward."""

    layer: Hy41LatentMoEEP
    route: EpRoute
    inv: Tensor  # int64 [T, 16], returned row of each (token, slot)
    expert_state: Any
    used: bool = False

    def owner_rows(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``(expert, source rank, source token, slot)`` of the rows computed here, in order."""
        recv = self.route.recv
        order = recv.to_expert
        return recv.experts[order], recv.sources[order], recv.tokens[order], recv.slots[order]


class Hy41LatentMoEEP:
    """Routed experts of one Hy4.1-flash MoE layer on an expert-parallel group.

    ``strict`` echoes the row identities on every return trip, which also catches a row lost
    together with its count. It costs one more all-to-all and one more handshake per return.
    """

    def __init__(
        self,
        placement: EpPlacement,
        experts: Hy41ExpertCompute,
        group=None,
        *,
        model_version: str,
        strict: bool = True,
        transport: Any = None,
    ) -> None:
        self.transport = Hy41AllToAll(group) if transport is None else transport
        check_group_ownership(self.transport, placement, experts.expert_ids)
        self.experts = experts
        self.model_version = model_version
        self.exchange = EpExchange(group, placement, strict=strict, transport=self.transport)
        self._calls = 0

    def _inverse(self, home: EpCombineMapping, num_tokens: int) -> Tensor:
        return inverse_from_keys(home.token_indices * TOP_K + home.slot_indices, num_tokens)

    @torch.no_grad()
    def forward(
        self, x_lat: Tensor, ids: Tensor, weights: Tensor, *, run_id: str
    ) -> tuple[Tensor, Hy41EPContext]:
        """FP32 ``[T, D]`` routed output of this rank's tokens. Every rank must call it."""
        ex = self.exchange
        with ex.guard():
            _check_inputs(x_lat, ids, weights, self.experts.latent)
        self._calls += 1
        identity = EpIdentity(f"{run_id}#{self._calls}", self.model_version, OWNERSHIP_VERSION)
        route = ex.build_route(ids, identity)
        x_rows = ex.dispatch_tokens(route, x_lat)
        p_s = ex.dispatch_slots(route, weights)
        with ex.guard():
            recv = route.recv
            _require_expert_major(recv.local_experts[recv.to_expert], recv.expert_offsets)
            rows = Hy41ExpertRows(x_rows, p_s, recv.expert_offsets.to(torch.int32))
            y, state = self.experts.forward(rows)
            _check_rows("y", y, (recv.num_rows, self.experts.latent))
        home = ex.return_outputs(route, y)
        with ex.guard():
            inv = self._inverse(home, ids.shape[0])
            return _fanin(home.rows, inv), Hy41EPContext(self, route, inv, state)

    @torch.no_grad()
    def backward(self, dout: Tensor, ctx: Hy41EPContext) -> tuple[Tensor, Tensor]:
        """``(dL/dx_lat FP32 [T, D], dL/dweights FP32 [T, 16])`` from ``dL/d(output)``."""
        ex, latent = self.exchange, self.experts.latent
        with ex.guard():
            if ctx.layer is not self or ctx.used:
                raise Hy41EPError("stale_context", "the context was used or is another layer's")
            _check_rows("dout", dout, (ctx.inv.shape[0], latent))
            ctx.used = True
        # The exchange closes a route after one return. The backward needs two more returns on
        # the same saved plan, so it opens copies of the route instead of routing again.
        dx_route, dp_route = (dataclasses.replace(ctx.route, returned=False) for _ in range(2))
        dy = ex.dispatch_tokens(dx_route, dout)
        with ex.guard():
            dx, dp_s = self.experts.backward(ctx.expert_state, dy.float())
            _check_rows("dx", dx, (ctx.route.recv.num_rows, latent))
            _check_rows("dp_s", dp_s, (ctx.route.recv.num_rows,))
        dx_home = ex.return_outputs(dx_route, dx)
        dp_home = ex.return_outputs(dp_route, dp_s.float())
        with ex.guard():
            return _fanin(dx_home.rows, ctx.inv), dp_home.rows[ctx.inv]


@torch.no_grad()
def hy41_moe_ep1(
    x_lat: Tensor,
    ids: Tensor,
    weights: Tensor,
    experts: Hy41ExpertCompute,
    dout: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """``(output, dx_lat, dweights)`` on one rank with the 17b plan and no exchange.

    This is the EP1 baseline: it shares the experts and the fan-in with
    :class:`Hy41LatentMoEEP`, but none of the routing or transport code.
    """
    _check_inputs(x_lat, ids, weights, experts.latent)
    if tuple(experts.expert_ids) != tuple(range(NUM_EXPERTS)):
        raise Hy41EPError("missing_owner", "EP1 needs all 512 experts")
    if ids.device.type == "cuda":
        from rl_engine.kernels.ops.cuda.moe.hy41_route_plan import build_plan_cuda

        plan = build_plan_cuda(ids, NUM_EXPERTS)
    else:
        plan = build_plan(ids, NUM_EXPERTS)
    x_rows, p_s = dispatch(x_lat, weights, plan)
    y, state = experts.forward(Hy41ExpertRows(x_rows, p_s, plan.expert_offsets))
    out = _fanin(y, plan.inv)
    if dout is None:
        return out, None, None
    dx, dp_s = experts.backward(state, combine_backward(dout, plan))
    return out, _fanin(dx, plan.inv), weights_backward(dp_s, plan)


__all__ = [
    "SUPPORTED_EP_SIZES",
    "Hy41AllToAll",
    "Hy41EPContext",
    "Hy41EPError",
    "Hy41LatentMoEEP",
    "check_group_ownership",
    "contiguous_placement",
    "hy41_moe_ep1",
    "placement_from_rank_experts",
]
