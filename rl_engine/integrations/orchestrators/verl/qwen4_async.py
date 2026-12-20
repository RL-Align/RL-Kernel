# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-68 hooks for the pinned verl V1 colocate_async trainer and TransferQueue."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.qwen4_async_trainer import active_mask, profile_async_batch
from rl_engine.integrations.engines.rollout.qwen4_async import ResponseTrace

_VERSIONS = "qw4_policy_versions"
_TAG = "qw4_response_digest"


def _digest(key, ids, versions):
    # Bind the control-plane key to the generated IDs and version boundaries.
    # A mask check alone cannot detect swapped rows with the same length and mask.
    data = json.dumps([key, ids, versions], separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def attach_policy_versions(trace: ResponseTrace, key: str, field: dict, tag: dict) -> None:
    """Attach one version vector to the same queue row as its response."""
    ids = field["responses"].tolist()
    sample = trace.to_sample(ids, field["response_mask"].tolist())
    if sample["sample_id"] != key:
        raise ContractResolveError("trace belongs to a different trajectory")
    versions = [-1 if v is None else v for v in sample["token_policy_versions"]]
    if any(v > torch.iinfo(torch.int64).max for v in versions):
        raise ContractResolveError("policy version exceeds int64 queue storage")
    field[_VERSIONS] = torch.tensor(versions, dtype=torch.int64)
    tag[_TAG] = _digest(key, ids, versions)


def _read_rows(tq, batch):
    # verl's DP padding copies a real row (including any extra fields and tags).
    # Select by key after rebalancing, before reading any of those copied fields.
    if len(batch.keys) != len(batch.tags):
        raise ContractResolveError("queue keys and tags must have equal length")
    rows = []
    for key, tag in zip(batch.keys, batch.tags, strict=True):
        # V1 can also store prompt and session status in the train partition.
        # Only trajectory rows belong in the actor batch. Never drop a bad key
        # silently, as that would change the alignment with the scoring rows.
        if tag.get("is_prompt") or tag.get("is_session"):
            raise ContractResolveError(f"{key}: queue status marker in actor batch")
        padding = tag.get("is_padding", False)
        if type(padding) is not bool:
            raise ContractResolveError("is_padding must be boolean")
        if not padding:
            rows.append((key, tag))
    if not rows or batch.partition_id != "train":
        raise ContractResolveError("expected a non-empty training batch")
    keys = [key for key, _ in rows]
    fields = ["responses", "response_mask", "loss_mask", _VERSIONS]
    data = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=fields)
    if any(name not in data.keys() or len(data[name]) != len(rows) for name in fields):
        raise ContractResolveError("incomplete queue response or missing policy versions")

    samples, masks = [], []
    for i, (key, tag) in enumerate(rows):
        # Index before converting. TransferQueue returns jagged tensors for unequal lengths.
        ids, mask, loss_mask, versions = (data[name][i].tolist() for name in fields)
        if _digest(key, ids, versions) != tag.get(_TAG):
            raise ContractResolveError(f"{key}: response or policy versions changed in transit")
        if active_mask(mask) != active_mask(loss_mask):
            raise ContractResolveError(f"{key}: response_mask and loss_mask disagree")
        samples.append(
            {
                "sample_id": key,
                "token_policy_versions": versions,
                "active_mask": [version != -1 for version in versions],
            }
        )
        masks.append(mask)
    return keys, masks, samples


class AsyncTrainerProfile:
    """One acknowledged publication per PPO step, checked before actor scoring."""

    def __init__(self, v1, parameter_sync_step: int):
        if (
            v1["trainer_mode"] != "colocate_async"
            or type(parameter_sync_step) is not int
            or parameter_sync_step != 1
        ):
            raise ContractResolveError("expected colocate_async with parameter_sync_step=1")
        settings = v1["qw4_68"]
        if not isinstance(settings, Mapping) or not settings.get("report_dir"):
            raise ContractResolveError("qw4_68 requires a report_dir")
        if set(settings) - {"report_dir", "mode", "max_staleness"}:
            raise ContractResolveError("unexpected qw4_68 option")
        self.mode = settings.get("mode", "colocate_async")
        if self.mode not in ("colocate_async", "off_policy"):
            raise ContractResolveError("expected colocate_async or off_policy")
        self.max_staleness = settings.get("max_staleness")
        if self.max_staleness is not None and (
            type(self.max_staleness) is not int or self.max_staleness < 0
        ):
            raise ContractResolveError("max_staleness must be a non-negative integer")
        self.report_dir = Path(settings["report_dir"])
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._installed = None

    def publish(self, manager, version: int) -> None:
        """Publication may return before the rollout replicas commit the update."""
        self._installed = None
        if type(version) is not int or version < 0:
            raise ContractResolveError("expected a non-negative publication version")
        manager.update_weights(version)
        manager.wait_for_weight_update()
        self._installed = version

    def before_scoring(self, tq, batch, actor_version: int, metrics: dict) -> dict:
        if self._installed is None or self._installed != actor_version:
            raise ContractResolveError("no acknowledged refit for the consuming actor")
        keys, masks, samples = _read_rows(tq, batch)
        report = profile_async_batch(
            {
                "mode": self.mode,
                "backend": "cuda",
                "actor_weight_version": actor_version,
                "rollout_weight_version": self._installed,
                "refit_acked": True,
                "samples": samples,
            },
            actor_weight_version=actor_version,
            sample_ids=keys,
            response_mask=masks,
            max_staleness=self.max_staleness,
        )
        path = self.report_dir / f"step-{actor_version:08d}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, separators=(",", ":"))
            stream.write("\n")
        for name in ("active_tokens", "stale_tokens", "mixed_version_samples"):
            metrics[f"qw4_68/{name}"] = report[name]
        metrics["qw4_68/max_token_staleness"] = report["trainer"]["max_token_staleness"]
        return report
