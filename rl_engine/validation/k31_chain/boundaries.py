# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Op-boundary store, trace emission (#966) and first-drift localisation for the item-27 chain.

Every operator boundary of every layer is written into a token-indexed buffer (``[total_tokens,
...]``; train and rollout fill the same canonical rows however they batch). The GPU row
fingerprint kernel of #966 (``k31_row_fingerprint``) hashes each row; two stores are compared by
fingerprint on device, and only the first mismatching boundary is expanded to a (layer, op, token,
element) report together with the drift growth over all later boundaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from rl_engine.ops.validation.k31_row_fingerprint import k31_row_fingerprint
from rl_engine.runtime.k31_trace import K31OperatorTracer

Key = Tuple[int, str, str]  # (layer, op_group, op_name); layer -1 = global


@dataclass(frozen=True)
class BoundaryMeta:
    impl_id: str
    profile: str
    split_order: str = "canonical"


class BoundaryStore:
    """Token-indexed capture of op-boundary tensors for one run."""

    def __init__(
        self, total: int, device: str = "cuda", role: str = "train", offload: bool = False
    ):
        self.total, self.device, self.role = int(total), device, role
        #: keep the boundary tensors in host memory and only the row fingerprints on the device
        #: (a 13-layer store is ~30 GB). The fingerprint of a row is a pure function of the row,
        #: so fingerprinting at ``put`` time equals fingerprinting the filled buffer.
        self.offload = bool(offload)
        self.order: List[Key] = []
        self.buf: Dict[Key, torch.Tensor] = {}
        self.filled: Dict[Key, torch.Tensor] = {}
        self.meta: Dict[Key, BoundaryMeta] = {}
        self._fp: Dict[Key, torch.Tensor] = {}

    def put(
        self,
        layer: int,
        group: str,
        name: str,
        t: torch.Tensor,
        pos: torch.Tensor,
        meta: Optional[BoundaryMeta] = None,
    ) -> None:
        key = (layer, group, name)
        t = t.detach()
        if key not in self.buf:
            self.buf[key] = torch.zeros(
                (self.total,) + tuple(t.shape[1:]),
                dtype=t.dtype,
                device="cpu" if self.offload else self.device,
            )
            self.filled[key] = torch.zeros(self.total, dtype=torch.bool, device=self.device)
            self.order.append(key)
            self.meta[key] = meta or BoundaryMeta("unspecified", "unspecified")
        if self.offload:
            fp = k31_row_fingerprint(t.contiguous(), allow_fallback=False)
            if key not in self._fp:
                self._fp[key] = torch.zeros(self.total, dtype=fp.dtype, device=self.device)
            self._fp[key][pos] = fp
            self.buf[key][pos.cpu()] = t.cpu()
            self.filled[key][pos] = True
            return
        self.buf[key][pos] = t
        self.filled[key][pos] = True
        self._fp.pop(key, None)

    def rows(self, key: Key, mask: torch.Tensor) -> torch.Tensor:
        """Boundary rows selected by a device bool mask, returned on the store device."""
        if self.offload:
            return self.buf[key][mask.cpu()].to(self.device)
        return self.buf[key][mask]

    def full(self, key: Key) -> torch.Tensor:
        return self.buf[key].to(self.device)

    def row(self, key: Key, row: int) -> torch.Tensor:
        return self.buf[key][row].to(self.device)

    def fingerprints(self, key: Key) -> torch.Tensor:
        if key not in self._fp:
            self._fp[key] = k31_row_fingerprint(self.buf[key].contiguous(), allow_fallback=False)
        return self._fp[key]

    def nbytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buf.values())


def _bits(t: torch.Tensor) -> torch.Tensor:
    size = t.element_size()
    dt = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]
    return t.contiguous().view(dt)


@dataclass
class Drift:
    layer: int
    group: str
    name: str
    row: int  # canonical token row
    request: int
    pos_in_request: int
    element: Tuple[int, ...]
    value_a: float
    value_b: float
    abs_diff: float
    mismatch_rows: int
    valid_rows: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DriftReport:
    first: Optional[Drift]
    growth: List[dict] = field(default_factory=list)
    compared: int = 0
    identical: int = 0

    @property
    def bitwise_zero(self) -> bool:
        return self.first is None

    def to_dict(self) -> dict:
        return {
            "bitwise_zero": self.bitwise_zero,
            "compared_boundaries": self.compared,
            "identical_boundaries": self.identical,
            "first_drift": None if self.first is None else self.first.to_dict(),
            "growth": self.growth,
        }


def locate_row(cu: Sequence[int], row: int) -> Tuple[int, int]:
    """Canonical row -> (request index, position inside the request)."""
    for r in range(len(cu) - 1):
        if cu[r] <= row < cu[r + 1]:
            return r, row - cu[r]
    raise ValueError(f"row {row} outside the fixture")


def compare_stores(
    a: BoundaryStore,
    b: BoundaryStore,
    cu: Sequence[int],
    rows: Optional[torch.Tensor] = None,
    *,
    ignore: Sequence[str] = (),
) -> DriftReport:
    """First-drift report of ``a`` vs ``b`` over rows present in both (and in ``rows``).

    Boundaries are visited in ``a``'s (program) order; the first one whose fingerprints differ is
    expanded to the first divergent token and element; every later mismatching boundary is listed
    in ``growth`` with its mismatching-row count and max |a - b|.
    """
    rep = DriftReport(first=None)
    for key in a.order:
        if key not in b.buf or key[2] in ignore:
            continue
        valid = a.filled[key] & b.filled[key]
        if rows is not None:
            valid = valid & rows
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        rep.compared += 1
        fa, fb = a.fingerprints(key), b.fingerprints(key)
        bad = valid & (fa != fb)
        n_bad = int(bad.sum())
        if n_bad == 0:
            rep.identical += 1
            continue
        ta, tb = a.rows(key, bad), b.rows(key, bad)
        diff = (ta.float() - tb.float()).abs()
        max_abs = float(torch.nan_to_num(diff, nan=float("inf")).max())
        scale = float(tb.float().abs().max())
        entry = {
            "layer": key[0],
            "group": key[1],
            "name": key[2],
            "mismatch_rows": n_bad,
            "valid_rows": n_valid,
            "max_abs": max_abs,
            "max_rel_to_boundary_amax": max_abs / scale if scale > 0 else float("inf"),
        }
        rep.growth.append(entry)
        if rep.first is None:
            row = int(torch.nonzero(bad, as_tuple=False)[0])
            ra, rb = a.row(key, row), b.row(key, row)
            ne = (_bits(ra) != _bits(rb)).reshape(-1)
            flat = int(torch.nonzero(ne, as_tuple=False)[0])
            elem = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), ra.shape))
            req, pos = locate_row(cu, row)
            rep.first = Drift(
                layer=key[0],
                group=key[1],
                name=key[2],
                row=row,
                request=req,
                pos_in_request=pos,
                element=elem,
                value_a=float(ra.reshape(-1)[flat].float()),
                value_b=float(rb.reshape(-1)[flat].float()),
                abs_diff=abs(
                    float(ra.reshape(-1)[flat].float()) - float(rb.reshape(-1)[flat].float())
                ),
                mismatch_rows=n_bad,
                valid_rows=n_valid,
            )
    return rep


def emit_trace(
    store: BoundaryStore, schedule: Sequence[str], *, role: str, policy_version: str = "item27"
) -> K31OperatorTracer:
    """Replay a store into a #966 :class:`K31OperatorTracer` (row fingerprints on the GPU)."""
    tracer = K31OperatorTracer(
        role=role,
        policy_version=policy_version,
        layer_schedule=schedule,
        allow_reduced_fixture=True,
        require_cuda_fingerprint=True,
        per_token=True,
        platform="cuda-h20",
    )
    skip = set()
    for key in store.order:
        if key in skip:
            continue
        layer, group, name = key
        meta = store.meta[key]
        t = store.full(key)
        if name == "dsa_topk":
            tracer.record_dsa_topk(
                layer_idx=layer,
                selected_indices=t,
                impl_id=meta.impl_id,
                numeric_profile=meta.profile,
                universe_size=store.total,
            )
        elif name == "moe_ids":
            wkey = (layer, group, "moe_weights")
            tracer.record_moe_routing(
                layer_idx=layer,
                expert_ids=t,
                expert_weights=store.full(wkey),
                impl_id=meta.impl_id,
                numeric_profile=meta.profile,
            )
            skip.add(wkey)
        else:
            tracer.record(
                layer_idx=layer,
                op_group=group,
                op_name=name,
                tensor=t,
                impl_id=meta.impl_id,
                numeric_profile=meta.profile,
                split_order=meta.split_order,
            )
    return tracer
