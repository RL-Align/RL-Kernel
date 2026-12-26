# SPDX-License-Identifier: Apache-2.0
"""Independent actor and rollout observations for the QW4-04 initial-load audit."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from rl_engine.models.qwen4 import checkpoint as ck


def _expert_range(rank: int, size: int) -> range:
    count = ck.OFFICIAL_FINGERPRINT["num_experts"]
    if type(size) is not int or size <= 0 or count % size:
        raise ValueError(f"EP size must evenly divide {count} experts")
    if type(rank) is not int or not 0 <= rank < size:
        raise ValueError(f"invalid EP rank {rank} for size {size}")
    width = count // size
    return range(rank * width, (rank + 1) * width)


@torch.no_grad()
def capture_actor_rank(
    model: torch.nn.Module, *, revision: str, ep_rank: int, ep_size: int
) -> dict:
    """Run on every mesh rank, separately from the frozen-skip export.

    VeOmni exposes one contiguous block of routed experts per EP rank. Unshard
    FSDP/PLE one tensor at a time. Only names, shapes, dtypes and digests survive.
    """
    owned = _expert_range(ep_rank, ep_size)
    capture = ck.WeightCapture("actor", revision=revision)
    for name, param in model.named_parameters():
        first = 0
        if name.startswith("model.language_model.") and ".mlp.experts." in name:
            if param.ndim != 3 or param.size(0) != len(owned):
                raise ValueError(f"{name}: expected {len(owned)} local experts on rank {ep_rank}")
            first = owned.start
        capture.record(name, param, first_expert=first, gather_actor=True)
    for name, buffer in model.named_buffers():
        if name in ck._BUFFERS:
            capture.record(name, buffer, gather_actor=True)
    return {**capture.to_dict(), "ep_rank": ep_rank, "ep_size": ep_size}


def merge_actor_ranks(reports: Iterable[dict], *, revision: str, ep_size: int) -> dict:
    """Combine one report per EP rank. Every rank must agree on every replica."""
    _expert_range(0, ep_size)
    capture = ck.WeightCapture("actor", revision=revision)
    seen = set()
    replicas = None
    for report in reports:
        rank = report["ep_rank"]
        owned = _expert_range(rank, ep_size)
        if report["role"] != "actor" or report["revision"] != revision:
            raise ValueError(f"actor rank {rank}: source or revision mismatch")
        if report["ep_size"] != ep_size or rank in seen:
            raise ValueError(f"inconsistent EP size or duplicate rank {rank}")
        seen.add(rank)
        shared = {}
        for name, record in report["tensors"].items():
            _, marker, suffix = name.partition(".mlp.experts.")
            if marker:
                expert = int(suffix.split(".", 1)[0])
                if expert not in owned:
                    raise ValueError(f"actor rank {rank} does not own {name}")
                capture.tensors[name] = record
            else:
                shared[name] = record
        if replicas is None:
            replicas = shared
        elif shared != replicas:
            for name in sorted(shared.keys() | replicas.keys()):
                if name not in shared or name not in replicas or shared[name] != replicas[name]:
                    raise ValueError(f"actor rank {rank}: missing or divergent replica {name}")
    if missing := set(range(ep_size)) - seen:
        raise ValueError(f"missing actor EP ranks {sorted(missing)}")
    capture.tensors.update(replicas)
    return capture.to_dict()


@torch.no_grad()
def capture_rollout_tp1(
    model: torch.nn.Module, *, revision: str, moe_backend: str, fp32_a_log: bool = False
) -> dict:
    """Read the loaded unquantized TP1/EP1 model after both transfer paths finish.

    Supply the actual expert backend. Other backends can permute the same shapes.
    """
    if moe_backend != "triton":
        raise ValueError("readback requires unquantized Triton experts in global order")
    capture = ck.WeightCapture("rollout", revision=revision, fp32_a_log=fp32_a_log)
    for name, param in model.named_parameters():
        if ".mlp.experts.routed_experts." in name:
            name, param = ck.triton_expert_view(name, param)
        capture.record(name, param)
    for name, buffer in model.named_buffers():
        if ck._rollout_name(name) in ck._BUFFERS:
            capture.record(name, buffer)
    return capture.to_dict()
