# SPDX-License-Identifier: Apache-2.0
"""Global name ownership, distinguishing dense DP copies from routed EP shards."""

import re

import torch
import torch.distributed as dist

from .weight_protocol import descriptor

_EXPERT = re.compile(r"^layers\.\d+\.ffn\.experts\.(\d+)\.")


def plan_exports(records, *, pp_size, dense_dp, ep_size, experts=256):
    """Validate all rank coordinates and choose one source for each original name."""
    if min(pp_size, dense_dp, ep_size) < 1 or dense_dp % ep_size or experts % ep_size:
        raise ValueError("invalid PP/DP/EP geometry")
    expected = {(p, d) for p in range(pp_size) for d in range(dense_dp)}
    coordinates = [(r["pp"], r["dp"]) for r in records]
    if len(records) != len(expected) or set(coordinates) != expected:
        raise ValueError("missing or duplicate PP/DP rank")
    if sorted(r["rank"] for r in records) != list(range(len(records))):
        raise ValueError("missing or duplicate global rank")
    if len({r["version"] for r in records}) != 1 or any(
        type(r["version"]) is not int or r["version"] < 0 for r in records
    ):
        raise ValueError("ranks disagree on weight version")
    names = {}
    for r in records:
        if r["ep"] != r["dp"] % ep_size or r["expert_dp"] != r["dp"] // ep_size:
            raise ValueError("actual expert rank mapping differs from native DP order")
        for name, item in r["manifest"].items():
            names.setdefault(name, []).append((r, item))
    if not names:
        raise ValueError("empty distributed export")
    owners, manifest = {}, {}
    for name, copies in sorted(names.items()):
        stages = {r["pp"] for r, _ in copies}
        if len(stages) != 1:
            raise ValueError(f"duplicate PP ownership: {name}")
        match = _EXPERT.match(name)
        if match:
            expert = int(match[1])
            if expert >= experts:
                raise ValueError(f"invalid expert ID: {name}")
            owner_ep = expert // (experts // ep_size)
            expected_dp = set(range(owner_ep, dense_dp, ep_size))
        else:
            expected_dp = set(range(dense_dp))
        if {r["dp"] for r, _ in copies} != expected_dp:
            raise ValueError(f"missing or incorrect DP/EP ownership: {name}")
        first = copies[0][1]
        if any(item != first for _, item in copies):
            raise ValueError(f"replicated tensor bytes/shape/dtype disagree: {name}")
        owners[name] = min(r["rank"] for r, _ in copies)
        manifest[name] = first
    return owners, manifest


def distributed_export(local_state, *, pp, dp, ep, expert_dp, pp_size, dense_dp, ep_size, version):
    """Gather metadata only, then broadcast one original-dtype tensor at a time.

    TP=CP=1 is required by the native packed engine. Every actor rank consumes
    this stream, including ranks that are not the colocated IPC source.
    """
    if not local_state:
        raise ValueError("empty local stage export")
    device = next(iter(local_state.values())).device
    record = dict(
        rank=dist.get_rank(),
        pp=pp,
        dp=dp,
        ep=ep,
        expert_dp=expert_dp,
        version=version,
        manifest={n: descriptor(v) for n, v in local_state.items()},
    )
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, record)
    owners, manifest = plan_exports(records, pp_size=pp_size, dense_dp=dense_dp, ep_size=ep_size)

    def tensors():
        for name, owner in owners.items():
            item = manifest[name]
            if dist.get_rank() == owner:
                value = local_state[name].detach().contiguous().clone()
            else:
                value = torch.empty(
                    item["shape"],
                    dtype=getattr(torch, item["dtype"].removeprefix("torch.")),
                    device=device,
                )
            dist.broadcast(value, src=owner)
            if descriptor(value) != item:
                raise RuntimeError(f"distributed export changed tensor bytes: {name}")
            yield name, value

    return tensors(), manifest
