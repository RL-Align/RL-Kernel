# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper kernels and canonical adapter VJPs for Kimi K3.1."""
from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

import torch
from torch import Tensor

from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.mxfp4_grouped_gemm import (
    DEFAULT_CONTRACT,
    MAX_ROWS,
    W4A8,
    K31ExpertLoRASpec,
    K31GroupedWeight,
    K31MXFP4GroupedGemmContract,
    check,
    check_keys,
    check_p,
    check_placement,
    finite,
    ids_from_offsets,
    inverse_slots,
    tensor,
)
from rl_engine.contracts.operators.mxfp4_weight import MXFP4ContractError
from rl_engine.ops.autograd.canonical_backward import (
    CanonicalBackwardSession,
    CanonicalRowOrder,
    active_session,
)

KERNEL_ID = "k31-mxfp4-tile16x128-sm90-v2"
_SYMBOLS = (
    "grouped_gemm_fwd",
    "grouped_gemm_bwd_dx",
    "ep_combine_fwd",
    "ep_combine_bwd",
    "lora_linear",
    "lora_grad",
    "situ",
    "epilogue",
)


def _extension(device: torch.device) -> ModuleType:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise MXFP4ContractError("K31 grouped experts require NVIDIA Hopper SM90")
    if (
        _C is None
        or getattr(_C, "k31_mxfp4_grouped_gemm_kernel_id", None) != KERNEL_ID
        or not all(hasattr(_C, "k31_mxfp4_" + s) for s in _SYMBOLS)
    ):
        raise RuntimeError("rebuild rl_engine._C with K31 MXFP4 grouped experts")
    return _C


def _dense(x: Tensor) -> Tensor:
    return x.resolve_neg().contiguous()


def _identity(param: Tensor, projection: str, side: str) -> str:
    leaf = param if param.is_leaf or param._base is None else param._base
    view = (param.storage_offset(), tuple(param.shape), param.stride(), param.is_neg())
    return f"k31_grouped.{projection}.{side}:{id(leaf)}:{view}"


@dataclass
class _Reduction:
    keys: Tensor
    banks: int
    fixed: bool
    session: CanonicalBackwardSession | None
    name: str
    slot: int | None = None

    def submit(self, x: Tensor, d: Tensor, param: Tensor) -> Tensor | None:
        session = self.session
        if self.slot is None and session is not None:
            return None if session.uses.get(self.name) else torch.zeros_like(param)

        def reduce(rows: Tensor, grads: Tensor) -> Tensor:
            keys = (
                self.keys
                if session is None
                else torch.cat([entry.keys for entry in session.uses[self.name]])
            )
            if len(keys) > MAX_ROWS:
                raise MXFP4ContractError("too many rows in canonical reduction")
            if self.banks == 1:
                end = (keys[:, 0] >= 0).sum(dtype=torch.int32)
                offsets = torch.stack((torch.zeros_like(end), end))
            else:
                # submit_linear has sorted operands by (expert, token, slot).
                # Count the same segments without moving metadata to the CPU.
                first = keys[:, 0]
                groups = first.masked_fill(first < 0, self.banks).sort().values
                offsets = torch.searchsorted(
                    groups, torch.arange(self.banks + 1, device=x.device), out_int32=True
                )
            return _C.k31_mxfp4_lora_grad(rows, grads, offsets)

        if session is None:
            if not self.fixed and not bool((self.keys[:, 0] >= 0).any()):
                return torch.zeros_like(param)
            order = CanonicalRowOrder.from_keys(self.keys, fixed_size=self.fixed)
            return reduce(order.select(x), order.select(d))
        assert self.slot is not None
        return session.submit_linear(self.name, self.slot, x, d, reduce, fixed_size=self.fixed)


def _plans(
    ids: Tensor,
    q: Tensor | None,
    active: Tensor | None,
    adapters: tuple[tuple[str, K31ExpertLoRASpec | None], ...],
) -> dict[tuple[str, str], _Reduction]:
    session = active_session()
    if session is not None and q is None:
        raise MXFP4ContractError("global_slot_keys required in a canonical session")
    if active is not None:
        tensor(active, torch.bool, (len(ids),), ids.device, "active_mask")
    if q is not None:
        check_keys(q, len(ids), ids.device, active)
    if not torch.is_grad_enabled() or all(spec is None for _, spec in adapters):
        return {}
    with torch.cuda.device(ids.device):
        fixed = torch.cuda.is_current_stream_capturing()
    if session is not None:
        if session.backward_started:
            raise MXFP4ContractError("cannot register after backward started")
        if session.__dict__.setdefault("_k31_fixed_size", fixed) != fixed:
            raise MXFP4ContractError("cannot mix captured and eager calls")
    if q is None:
        q = torch.arange(len(ids), device=ids.device)
    # stack snapshots the key values even when a caller reuses its transport buffers.
    pair = torch.stack((q // 16, q % 16), dim=1)
    if active is not None:
        pair.masked_fill_(~active[:, None], -1)
    plans = {}
    for projection, spec in adapters:
        if spec is None:
            continue
        keys = pair
        if not spec.shared:
            first = ids.long().masked_fill(pair[:, 0] < 0, -1)
            keys = torch.cat((first[:, None], pair), dim=1)
        for side, param in (("a", spec.a), ("b", spec.b)):
            if not param.requires_grad:
                continue
            name = _identity(param, projection, side)
            if session is not None and name in session.uses:
                previous = [e.keys[:, -2:] for e in session.uses[name]]
                joined = torch.cat([*previous, pair])
                valid = joined[:, 0] >= 0
                # All padding sorts before zero. Avoid a sentinel collision at INT64_MAX.
                packed = (joined[:, 0] * 16 + joined[:, 1]).masked_fill(~valid, -1).sort().values
                check(
                    ((packed[1:] < 0) | (packed[1:] != packed[:-1])).all(),
                    "duplicate active key across chunks",
                )
            plans[projection, side] = _Reduction(keys, len(param), fixed, session, name)
    # Validate both projections before registering any use.
    if session is not None and len(ids) and (fixed or active is None or bool(active.any())):
        for plan in plans.values():
            plan.slot = session.register(plan.name, plan.keys)
    return plans


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scales, ids, a, b, scale, mx, plan_a, plan_b):
        ctx.set_materialize_grads(False)
        acc = _C.k31_mxfp4_grouped_gemm_fwd(x, codes, scales, ids, mx)
        u = None
        if a is None:
            out = acc.bfloat16()
        else:
            u = _C.k31_mxfp4_lora_linear(x, a, ids, True, False).bfloat16()
            delta = _C.k31_mxfp4_lora_linear(u, b, ids, False, False)
            out = _C.k31_mxfp4_epilogue(acc, None, None, delta, scale, None, 1.0, False, None)
        ctx.save_for_backward(x, codes, scales, ids, a, b, u)
        ctx.scale, ctx.plan_a, ctx.plan_b = scale, plan_a, plan_b
        return out

    @staticmethod
    def backward(ctx, g):
        x, codes, scales, ids, a, b, u = ctx.saved_tensors
        g = _dense(g)
        finite(g, "projection gradient")
        dx = da = db = None
        if ctx.needs_input_grad[0]:
            dx = _C.k31_mxfp4_grouped_gemm_bwd_dx(g, codes, scales, ids)
        if a is not None:
            d = g.float() * ctx.scale
            du = _C.k31_mxfp4_lora_linear(d, b, ids, False, True)
            if dx is not None:
                dx = dx + _C.k31_mxfp4_lora_linear(du, a, ids, False, True)
            if ctx.plan_a is not None:
                da = ctx.plan_a.submit(x, du, a)
            if ctx.plan_b is not None:
                db = ctx.plan_b.submit(u, d, b)
        return (
            None if dx is None else dx.bfloat16(),
            None,
            None,
            None,
            da,
            db,
            None,
            None,
            None,
            None,
        )


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, p):
        ctx.save_for_backward(z, p)
        return _C.k31_mxfp4_situ(z, p, None)[0]

    @staticmethod
    def backward(ctx, dh):
        z, p = ctx.saved_tensors
        dz, dp = _C.k31_mxfp4_situ(z, p, _dense(dh))
        return dz, None if p is None else dp


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, p, inv):
        ordered = rows if inv is None else rows.index_select(0, inv)
        ctx.save_for_backward(ordered, p, inv)
        return _C.k31_mxfp4_ep_combine_fwd(ordered, p)

    @staticmethod
    def backward(ctx, g):
        ordered, p, inv = ctx.saved_tensors
        finite(g, "home gradient")
        dy, dp = _C.k31_mxfp4_ep_combine_bwd(ordered, p, _dense(g))
        if inv is not None:
            dy = torch.empty_like(dy).index_copy_(0, inv, dy)
        return dy, None if p is None else dp, None


def _project(
    x: Tensor,
    bank: K31GroupedWeight,
    ids: Tensor,
    spec: K31ExpertLoRASpec | None,
    contract: K31MXFP4GroupedGemmContract,
    plans: dict[tuple[str, str], _Reduction],
) -> Tensor:
    a = b = None
    scale = 1.0
    if spec is not None:
        a, b, scale = _dense(spec.a), _dense(spec.b), spec.scale
    key = bank.projection
    return _Projection.apply(
        _dense(x),
        bank.weight._packed,
        bank.weight._scales,
        ids,
        a,
        b,
        scale,
        contract.profile == W4A8,
        plans.get((key, "a")),
        plans.get((key, "b")),
    )


def _prepare(
    x: Tensor,
    offsets: Tensor,
    contract: K31MXFP4GroupedGemmContract,
    width: int,
    active: Tensor | None,
) -> tuple[Tensor, Tensor]:
    _extension(x.device)
    tensor(x, torch.bfloat16, (len(x), width), x.device, "expert rows")
    ids = ids_from_offsets(offsets, len(x), contract.owner.num_local_experts, x.device)
    if active is not None:
        tensor(active, torch.bool, (len(x),), x.device, "active_mask")
        x = x.masked_fill(~active[:, None], 0)
    finite(x, "expert rows")
    return x, ids


def k31_mxfp4_grouped_gemm(
    x: Tensor,
    weight: K31GroupedWeight,
    expert_offsets: Tensor,
    *,
    contract: K31MXFP4GroupedGemmContract = DEFAULT_CONTRACT,
    lora: K31ExpertLoRASpec | None = None,
    global_slot_keys: Tensor | None = None,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Apply one frozen packed projection and its optional joint BF16 LoRA epilogue."""
    if not isinstance(weight, K31GroupedWeight):
        raise MXFP4ContractError("expected a grouped packed weight")
    weight.require(contract, weight.projection, x.device)
    x, ids = _prepare(x, expert_offsets, contract, weight.weight.shape[-1], active_mask)
    if lora is not None:
        lora.require(weight, contract)
    plans = _plans(ids, global_slot_keys, active_mask, ((weight.projection, lora),))
    y = _project(x, weight, ids, lora, contract, plans)
    return y if active_mask is None else y.masked_fill(~active_mask[:, None], 0)


def k31_mxfp4_routed_expert_mlp(
    x_rows: Tensor,
    w13: K31GroupedWeight,
    w2: K31GroupedWeight,
    expert_offsets: Tensor,
    *,
    contract: K31MXFP4GroupedGemmContract = DEFAULT_CONTRACT,
    p_s: Tensor | None = None,
    global_slot_keys: Tensor | None = None,
    lora13: K31ExpertLoRASpec | None = None,
    lora2: K31ExpertLoRASpec | None = None,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Compute owned rows. Pass p_s only when SiTU-GLU owns the routing derivative."""
    if not isinstance(w13, K31GroupedWeight) or not isinstance(w2, K31GroupedWeight):
        raise MXFP4ContractError("expected grouped packed weights")
    w13.require(contract, "w13", x_rows.device)
    w2.require(contract, "w2", x_rows.device)
    x, ids = _prepare(x_rows, expert_offsets, contract, 3584, active_mask)
    check_p(p_s, (len(x),), x.device, required=contract.route_weight_placement == "situ_glu")
    if lora13 is not None:
        lora13.require(w13, contract)
    if lora2 is not None:
        lora2.require(w2, contract)
    plans = _plans(ids, global_slot_keys, active_mask, (("w13", lora13), ("w2", lora2)))
    z = _project(x, w13, ids, lora13, contract, plans)
    finite(z, "FC1 output")
    h = _SiTU.apply(z, None if p_s is None else _dense(p_s))
    finite(h, "SiTU output")
    y = _project(h, w2, ids, lora2, contract, plans)
    return y if active_mask is None else y.masked_fill(~active_mask[:, None], 0)


def k31_mxfp4_ep_combine(
    y_rows: Tensor,
    topk_weights: Tensor | None = None,
    *,
    inv: Tensor | None = None,
    route_weight_placement: str = "combine",
) -> Tensor:
    """Fold complete home slots. inv[t,s] addresses a returned row in plan order."""
    check_placement(route_weight_placement)
    _extension(y_rows.device)
    if y_rows.ndim == 3:
        if inv is not None or y_rows.shape[1:] != (16, 3584):
            raise MXFP4ContractError("ordered pairs require [T,16,3584] and no inverse map")
        y_rows = y_rows.reshape(-1, 3584)
    rows = len(y_rows)
    tensor(y_rows, torch.bfloat16, (rows, 3584), y_rows.device, "returned rows")
    if rows % 16 or rows > MAX_ROWS:
        raise MXFP4ContractError("expected complete sets of 16 returned rows")
    finite(y_rows, "returned rows")
    check_p(
        topk_weights, (rows // 16, 16), y_rows.device, required=route_weight_placement == "combine"
    )
    if inv is not None:
        inv = inverse_slots(inv, rows, y_rows.device)
    p = None if topk_weights is None else _dense(topk_weights)
    return _Combine.apply(_dense(y_rows), p, inv)


class K31MXFP4ExpertCompute:
    """Explicit frozen-parameter payload for the item 32 dispatcher under no_grad."""

    def __init__(
        self,
        w13: K31GroupedWeight,
        w2: K31GroupedWeight,
        *,
        contract: K31MXFP4GroupedGemmContract,
        lora13: K31ExpertLoRASpec | None = None,
        lora2: K31ExpertLoRASpec | None = None,
    ):
        if contract.route_weight_placement != "situ_glu":
            raise MXFP4ContractError("the explicit item 32 payload requires situ_glu placement")
        w13.require(contract, "w13", w13.weight.device)
        w2.require(contract, "w2", w13.weight.device)
        self.w13, self.w2 = w13, w2
        self.contract = contract
        self.lora13, self.lora2 = lora13, lora2
        self.experts = contract.owner.experts
        self.kernel_id = f"{KERNEL_ID}/{contract.profile}/situ_glu"
        self._require_frozen()

    def _require_frozen(self) -> None:
        for spec in (self.lora13, self.lora2):
            if spec is not None and (spec.a.requires_grad or spec.b.requires_grad):
                raise MXFP4ContractError("use the autograd MLP for trainable adapters")

    def forward(
        self,
        x_rows: Tensor,
        local_ids: Tensor,
        p_s: Tensor,
        *,
        global_slot_keys: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        self._require_frozen()
        if active_session() is not None and global_slot_keys is None:
            raise MXFP4ContractError("global_slot_keys required in a canonical session")
        m = len(x_rows)
        if m > MAX_ROWS:
            raise MXFP4ContractError("row count exceeds int32")
        tensor(local_ids, torch.int32, (m,), x_rows.device, "local_ids")
        n = len(self.experts)
        check(
            ((local_ids >= 0) & (local_ids < n)).all() & (local_ids[1:] >= local_ids[:-1]).all(),
            "invalid grouped local_ids",
        )
        if global_slot_keys is not None:
            check_keys(global_slot_keys, m, x_rows.device)
            check(
                (
                    (local_ids[1:] != local_ids[:-1])
                    | (global_slot_keys[1:] > global_slot_keys[:-1])
                ).all(),
                "global_slot_keys must increase within each expert",
            )
        offsets = torch.searchsorted(
            local_ids.contiguous(),
            torch.arange(n + 1, device=x_rows.device, dtype=torch.int32),
            out_int32=True,
        )
        with torch.enable_grad():
            x = x_rows.detach().requires_grad_()
            p = p_s.detach().requires_grad_()
            y = k31_mxfp4_routed_expert_mlp(
                x,
                self.w13,
                self.w2,
                offsets,
                contract=self.contract,
                p_s=p,
                global_slot_keys=global_slot_keys,
                lora13=self.lora13,
                lora2=self.lora2,
            )
        return y.detach(), (y, x, p)

    def backward(self, ctx: tuple[Tensor, ...], dy_rows: Tensor) -> tuple[Tensor, Tensor]:
        y, x, p = ctx
        tensor(dy_rows, torch.bfloat16, tuple(y.shape), y.device, "dy_rows")
        dx, dp = torch.autograd.grad(y, (x, p), dy_rows)
        return dx, dp
