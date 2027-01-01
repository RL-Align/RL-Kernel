# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Validate execution evidence for dense Vime logprob invocations."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    LogprobOutputSpec,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)

_RANK_FIELDS = {"tp_rank", "cp_rank"}
_LOCAL_BOUNDS = {"local_vocab_start", "local_vocab_end"}
_LOCAL_FIELDS = _RANK_FIELDS | _LOCAL_BOUNDS
_ACTIVE_ROWS = b"\x01" * 65536


def _without_fields(payload: dict[str, Any], fields: set[str]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in fields}


def _object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("provider evidence must contain JSON objects")
    return value


def _matches_ints(payload: dict[str, Any], **expected: int) -> bool:
    return all(
        type(payload.get(key)) is int and payload[key] == value for key, value in expected.items()
    )


def _all_active_digest(rows: int) -> str:
    blocks, remainder = divmod(rows, len(_ACTIVE_ROWS))
    digest = hashlib.sha256()
    for _ in range(blocks):
        digest.update(_ACTIVE_ROWS)
    digest.update(_ACTIVE_ROWS[:remainder])
    return digest.hexdigest()


def _contract_metadata(
    payload: dict[str, Any], tp: int, cp: int, vocab: int
) -> tuple[ShardingSpec, int, dict[str, Any]]:
    sharding = _object(payload["sharding"])
    mask = _object(payload["mask"])
    reduction = _object(payload["reduction"])
    spec = ShardingSpec(**_without_fields(sharding, _LOCAL_BOUNDS))
    if (spec.tp_world_size, spec.cp_world_size, spec.padded_vocab_size) != (tp, cp, vocab):
        raise ValueError("contract disagrees with the configured topology or vocabulary")
    width = vocab // tp
    if spec.vocab_shard_bounds != tuple((t * width, (t + 1) * width) for t in range(tp)):
        raise ValueError("contract vocabulary is not evenly partitioned by TP rank")

    rows = mask["num_tokens"]
    mask_digest = mask["active_mask_sha256"]
    if (
        type(rows) is not int
        or rows <= 0
        or not isinstance(mask_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", mask_digest) is None
    ):
        raise ValueError("contract must describe a positive number of masked rows")

    contract = LogprobContract(
        role=payload["role"],
        dtype=payload["dtype"],
        mask=MaskSpec(num_tokens=1, active_mask=(True,), ignore_index=mask["ignore_index"]),
        sharding=spec,
        reduction=ReductionSpec(**_without_fields(reduction, {"cp_is_merge_axis"})),
        output=LogprobOutputSpec(**_object(payload["output"])),
    )
    canonical = contract.to_dict()
    static = {
        **canonical,
        "sharding": _without_fields(canonical["sharding"], _LOCAL_FIELDS),
        "mask": {"ignore_index": contract.mask.ignore_index},
    }
    canonical["mask"].update(
        num_tokens=rows, active_token_count=rows, active_mask_sha256=mask_digest
    )
    if json.dumps(payload, sort_keys=True) != json.dumps(canonical, sort_keys=True):
        raise ValueError("provider did not emit a complete, canonical all-active contract")
    return spec, rows, static


def _request_metadata(request: dict[str, Any], spec: ShardingSpec, rows: int) -> dict[str, Any]:
    if not _matches_ints(
        request,
        tp_rank=spec.tp_rank,
        cp_rank=spec.cp_rank,
        tp_world_size=spec.tp_world_size,
        cp_world_size=spec.cp_world_size,
        real_vocab_size=spec.real_vocab_size,
        padded_vocab_size=spec.padded_vocab_size,
    ):
        raise ValueError("request disagrees with the vocabulary or rank in its contract")
    shapes = [field for field in ("hidden_shape", "logits_shape") if field in request]
    target = request["target_shape"]
    if len(shapes) != 1 or target != [rows] or type(target[0]) is not int:
        raise ValueError("request must describe aligned score and target rows")
    shape = request[shapes[0]]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(dim) is not int or dim <= 0 for dim in shape)
        or shape[0] != rows
        or (shapes[0] == "logits_shape" and shape[1] != spec.local_vocab_size)
    ):
        raise ValueError("request score shape disagrees with its contract")
    return _without_fields(request, _RANK_FIELDS)


@dataclass
class _Invocation:
    contract_id: str
    request: dict[str, Any]
    ranks: set[tuple[int, int]] = field(default_factory=set)


def provider_execution_matches(
    records: list[dict[str, Any]],
    path: str,
    mode: str,
    backend_id: str,
    *,
    tp: int,
    cp: int | None,
    dp_size: int | None,
    padded_vocab_size: int | None = None,
) -> bool:
    if (
        not records
        or type(tp) is not int
        or type(cp) is not int
        or type(padded_vocab_size) is not int
        or type(dp_size) is not int
        or min(tp, cp, dp_size, padded_vocab_size) <= 0
        or padded_vocab_size % tp
    ):
        return False
    invocations: dict[tuple[int, str], _Invocation] = {}
    run_metadata: dict[str, Any] | None = None
    masks_by_row_count: dict[int, str] = {}
    header = f"linear_logp:tp={tp}:cp={cp}:vocab={padded_vocab_size}:sha256="

    try:
        for record in records:
            provenance = _object(record["provenance"])
            contract_id = record["contract_id"]
            if not (
                record["path"] == provenance["provider"] == path
                and record["mode"] == provenance["mode"] == mode
                and record["backend_id"] == provenance["actual_backend"] == backend_id
                and provenance["contract_id"] == contract_id
            ):
                return False
            invocation = _object(provenance["invocation"])
            replica = invocation["data_parallel_rank"]
            invocation_id = invocation["invocation_id"]
            if (
                type(replica) is not int
                or not 0 <= replica < dp_size
                or not isinstance(invocation_id, str)
                or not invocation_id.strip()
            ):
                return False

            payload = _object(provenance["contract"])
            spec, rows, metadata = _contract_metadata(payload, tp, cp, padded_vocab_size)
            if run_metadata is None:
                run_metadata = metadata
            if run_metadata != metadata:
                return False
            mask_digest = payload["mask"]["active_mask_sha256"]
            if rows not in masks_by_row_count:
                masks_by_row_count[rows] = _all_active_digest(rows)
            if masks_by_row_count[rows] != mask_digest:
                return False
            if contract_id != header + LogprobContract.cross_rank_fingerprint_from_dict(payload):
                return False

            request = _request_metadata(_object(provenance["request"]), spec, rows)
            group = invocations.setdefault(
                (replica, invocation_id), _Invocation(contract_id, request)
            )
            rank = (spec.tp_rank, spec.cp_rank)
            if group.contract_id != contract_id or group.request != request or rank in group.ranks:
                return False
            group.ranks.add(rank)
    except (KeyError, TypeError, ValueError, RecursionError):
        return False

    replicas = {replica for replica, _ in invocations}
    return replicas == set(range(dp_size)) and all(
        len(group.ranks) == tp * cp for group in invocations.values()
    )
