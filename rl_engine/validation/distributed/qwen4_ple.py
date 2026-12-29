# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Offline WS2 check of frozen VeOmni slices against the vLLM ETP=1 host weight."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.distributed.algorithms.qwen4_ple import PLELayout, PLEParallelTable


@dataclass(frozen=True)
class PLEProvenance:
    checkpoint_revision: str
    ple_sha256: str
    layout: PLELayout
    backend: str


def _digest(parts: Iterable[Tensor]) -> bytes:
    digest = sha256()
    for part in parts:
        # Bound host scratch space even with a strided device view. Preserve BF16 bits.
        if part.numel():
            for block in part.detach().split(32768):
                digest.update(block.contiguous().view(torch.int16).cpu().numpy())
    return digest.digest()


def _manifest_hash(parts: tuple[Tensor, ...]) -> bytes:
    """QW4-04's ple_sha256 over the HF-space tensor records, independent of topology."""
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    records = {
        f"{prefix}shard_{i}.weight": {
            "dtype": str(part.dtype),
            "shape": list(part.shape),
            "sha256": _digest([part]).hex(),
        }
        for i, part in enumerate(parts)
    }
    return sha256(json.dumps(records, sort_keys=True).encode()).digest()


def verify_ple_placement(
    table: PLEParallelTable,
    host: Tensor | None,
    *,
    checkpoint_revision: str,
    expected_ple_sha256: str | None = None,
) -> PLEProvenance:
    """Check every stored checkpoint byte once at load/refit, outside the hot path.

    Group rank zero supplies the frozen CPU host weight. Other ranks may pass None
    to avoid replicating it. Include checkpoint tail rows, exclude per-shard
    runtime padding. Exchange only digests and status, never full actor weights.
    """
    layout = table.layout
    valid = (
        table.has_frozen_shards()
        and isinstance(checkpoint_revision, str)
        and bool(checkpoint_revision.strip())
    )
    if host is None:
        valid = valid and table.rank != 0
    else:
        valid = valid and (
            isinstance(host, Tensor)
            and host.layout == torch.strided
            and host.device.type == "cpu"
            and host.dtype == torch.bfloat16
            and host.shape == (layout.checkpoint_rows, layout.head_dim)
            and host.is_contiguous()
            and not host.requires_grad
        )

    # Send one fixed-size record from group rank zero, even on a bad host input.
    # The first two digests bind the source and the placement-independent weight.
    record = torch.zeros((2 + layout.size, 32), dtype=torch.uint8, device=table.device)
    if table.rank == 0 and valid and host is not None:
        parts = host.split(layout.rows_per_shard)
        hashes = [sha256(checkpoint_revision.encode()).digest(), _manifest_hash(parts)]
        for rank in range(layout.size):
            rectangle = layout.checkpoint_slice(rank)
            hashes.append(_digest(part[rectangle] for part in parts))
        record.copy_(torch.tensor([list(h) for h in hashes], dtype=torch.uint8))
    if layout.size > 1:
        root = dist.get_global_rank(table.group, 0)
        dist.broadcast(record, src=root, group=table.group)

    hashes = [bytes(row) for row in record.cpu().tolist()]
    ple_hash = hashes[1].hex()
    if valid:
        rows, _ = layout.checkpoint_slice(table.rank)
        actual = _digest(shard[: rows.stop - rows.start] for shard in table.shards)
        valid = (
            hashes[0] == sha256(checkpoint_revision.encode()).digest()
            and hashes[2 + table.rank] == actual
            and (expected_ple_sha256 is None or ple_hash == expected_ple_sha256)
            and (
                table.rank == 0
                or host is None
                or _manifest_hash(host.split(layout.rows_per_shard)) == hashes[1]
            )
        )
    # Report the first failing group rank to all participants.
    failure = torch.tensor(layout.size if valid else table.rank, device=table.device)
    if layout.size > 1:
        dist.all_reduce(failure, op=dist.ReduceOp.MIN, group=table.group)
    if failure.item() != layout.size:
        raise ValueError(f"frozen PLE weight or revision mismatch on group rank {failure.item()}")
    backend = dist.get_backend(table.group) if table.group is not None else "local"
    return PLEProvenance(checkpoint_revision, ple_hash, layout, backend)


def verify_ple_lookup(table: PLEParallelTable, indices: Tensor, rollout_rows: Tensor | None) -> int:
    """Replay one batch against independent [T, heads * dim] vLLM lookup output.

    All ranks receive the global number of checked head IDs or the same first
    failure. An idle rank is legal, but an entirely empty check proves nothing.
    """
    actor = table.lookup(indices)
    width = table.layout.head_dim
    # Do not raise on a missing capture until peers have exchanged their summaries.
    if (
        not isinstance(rollout_rows, Tensor)
        or rollout_rows.layout != torch.strided
        or rollout_rows.device.type not in ("cpu", "cuda")
        or rollout_rows.shape != actor.shape
        or rollout_rows.dtype != torch.bfloat16
    ):
        summary = [-1, -1, -1, -1]
    else:
        expected = rollout_rows.detach().contiguous().to(table.device)
        mismatched = actor.view(torch.int16) != expected.view(torch.int16)
        summary = [indices.numel(), -1, -1, -1]
        if mismatched.any():
            first = int(mismatched.flatten().to(torch.int32).argmax())
            token, offset = divmod(first, actor.shape[1])
            head, channel = divmod(offset, width)
            summary = [indices.numel(), token, head, channel]
    local = torch.tensor(summary, device=table.device)
    peers = [local]
    if table.layout.size > 1:
        peers = [torch.empty_like(local) for _ in range(table.layout.size)]
        dist.all_gather(peers, local, group=table.group)
    checked = 0
    for rank, (count, token, head, channel) in enumerate(torch.stack(peers).tolist()):
        if count < 0:
            raise ValueError(f"group rank {rank}: expected flattened BF16 rollout rows")
        if token >= 0:
            raise ValueError(
                f"PLE mismatch on group rank {rank}, token {token}, head {head}, channel {channel}"
            )
        checked += count
    if checked == 0:
        raise ValueError("empty PLE lookup comparison")
    return checked
