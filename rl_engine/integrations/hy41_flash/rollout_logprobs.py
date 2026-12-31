# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Selected-token log-probs the rollout itself computed, as FP32 bytes with their origin.

vLLM reports the sampled token's log-prob from the FP32 logits it sampled from
(``enable_lm_head_fp32``). A record is only evidence for the rollout if nothing else could
have written it, and in a strict run the actor's scores may equal it bit for bit, so values
alone cannot show the origin. The worker therefore keeps its own copy at the sampler and
gives every request a random capture id:

1. :func:`enable`, once after the engine is built, turns the workers' ledger on;
2. :func:`collect` builds the records from vLLM's outputs and that ledger;
3. :func:`check_source` compares a record with the ledger: capture id, tokens, FP32 bytes,
   adapter. Scores copied from the actor carry no capture id, or fail the byte comparison.

Steps 2 and 3 refuse NaN and infinite log-probs, also when the sampler itself produced them.

The ledger grows until it is read with ``drop=True`` or cleared.
"""

from __future__ import annotations

import math
import struct
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

WORKER_EXTENSION = "rl_engine.integrations.hy41_flash.vllm_worker.Hy41FlashWorkerExtension"


class LogprobSourceError(ValueError):
    """A log-prob record does not come from the rollout worker's sampler."""


@dataclass(frozen=True)
class LedgerEntry:
    """What one worker sampled for one request, in order."""

    capture_id: str
    token_ids: tuple[int, ...]
    logprobs: bytes  # little-endian FP32
    adapter_id: int  # 0 = base weights


@dataclass(frozen=True)
class RolloutLogprobs:
    """One response's selected-token log-probs, as sent to training."""

    request_id: str
    token_ids: tuple[int, ...]
    logprobs: bytes  # little-endian FP32
    logprobs_mode: str  # vLLM's: raw_logprobs or processed_logprobs
    adapter_id: int
    capture_id: str

    def values(self) -> list[float]:
        return [v for (v,) in struct.iter_unpack("<f", self.logprobs)]


def fp32_bytes(values: Iterable[float]) -> bytes:
    """FP32 bytes of log-probs that are already finite FP32 values; refuses any that are not."""
    values = list(values)
    data = struct.pack(f"<{len(values)}f", *values)
    unpacked = struct.iter_unpack("<f", data)
    if any(not math.isfinite(a) or a != b for a, (b,) in zip(values, unpacked)):
        raise ValueError("rollout log-probs must be finite FP32 values")
    return data


class LogprobLedger:
    """Worker-side copy of every sampled token's log-prob, taken at the sampler."""

    def __init__(self) -> None:
        self._steps: list[tuple[list[str], list[int], Any, Any, Any]] = []
        self._entries: dict[str, tuple[str, int, list[int], bytearray]] = {}

    def append(self, request_ids, adapter_ids, token_ids, logprobs, num_sampled) -> None:
        """One sampler step; the tensors are cloned and read back in :meth:`entries`."""
        self._steps.append(
            (
                list(request_ids),
                list(adapter_ids),
                token_ids.detach().clone(),
                logprobs.detach().clone(),
                num_sampled.detach().clone(),
            )
        )

    def _flush(self) -> None:
        for request_ids, adapter_ids, tokens, logprobs, num_sampled in self._steps:
            columns = (tokens.tolist(), logprobs.tolist(), num_sampled.tolist())
            for name, adapter, token, logp, n in zip(request_ids, adapter_ids, *columns):
                if not n:  # a prefill chunk that has not reached the prompt's end
                    continue
                entry = self._entries.setdefault(name, (uuid.uuid4().hex, adapter, [], bytearray()))
                if entry[1] != adapter:
                    raise RuntimeError(f"request {name} changed adapter while running")
                entry[2].append(token)
                entry[3].extend(struct.pack("<f", logp))
        self._steps.clear()

    def entries(self, request_ids: Iterable[str], drop: bool = False) -> dict[str, LedgerEntry]:
        """Entries by the caller's request id (vLLM appends ``-<8 hex>`` to it)."""
        self._flush()
        wanted, out = set(request_ids), {}
        for name in list(self._entries):
            external = name if name in wanted else name.rpartition("-")[0]
            if external not in wanted:
                continue
            if external in out:
                raise LogprobSourceError(f"request id {external!r} was used more than once")
            capture_id, adapter, tokens, logprobs = self._entries[name]
            out[external] = LedgerEntry(capture_id, tuple(tokens), bytes(logprobs), adapter)
            if drop:
                del self._entries[name]
        return out

    def clear(self) -> None:
        self._steps.clear()
        self._entries.clear()


def check_source(record: RolloutLogprobs, ledger: Mapping[str, LedgerEntry]) -> None:
    """Raise :class:`LogprobSourceError` unless ``record`` is what the worker sampled."""
    entry = ledger.get(record.request_id)
    n = len(record.token_ids)
    if entry is None:
        problem = "the worker has no capture of this request"
    elif record.capture_id != entry.capture_id:
        problem = "the capture id is not the worker's (scores echoed from elsewhere?)"
    elif record.adapter_id != entry.adapter_id:
        problem = f"sampled with adapter {entry.adapter_id}, recorded as {record.adapter_id}"
    elif not n or record.token_ids != entry.token_ids[:n]:
        # Async scheduling may sample past a stop token, so the worker can hold more.
        problem = "the tokens are not the sampled ones"
    elif record.logprobs != entry.logprobs[: 4 * n]:
        problem = "the FP32 bytes differ from the sampler's"
    elif not all(map(math.isfinite, record.values())):
        problem = "the sampler's log-probs are not finite"
    else:
        return
    raise LogprobSourceError(f"request {record.request_id}: {problem}")


def enable(llm: Any) -> None:
    """Start the workers' ledger (needs the plugin and :data:`WORKER_EXTENSION`)."""
    if not any(llm.collective_rpc("rlk_enable_ledger")):
        raise RuntimeError("no worker samples tokens, so none can keep a log-prob ledger")


def read_ledger(llm: Any, request_ids: Iterable[str], *, drop: bool) -> dict[str, LedgerEntry]:
    """What the workers sampled for these requests."""
    ledger: dict[str, LedgerEntry] = {}
    # Only the last pipeline stage samples; tensor-parallel ranks hold equal copies.
    for part in llm.collective_rpc("rlk_logprob_ledger", args=(list(request_ids), drop)):
        for name, (capture_id, token_ids, logprobs, adapter_id) in part.items():
            entry = LedgerEntry(capture_id, tuple(token_ids), bytes(logprobs), adapter_id)
            ledger.setdefault(name, entry)
    return ledger


def collect(llm: Any, outputs: Iterable[Any], *, drop: bool = True) -> list[RolloutLogprobs]:
    """Records of finished ``RequestOutput``s, each checked against the workers' ledger.

    Needs :func:`enable` before the requests ran, and ``SamplingParams(logprobs=...)``.
    """
    outputs = list(outputs)
    for out in outputs:
        if len(out.outputs) != 1:
            raise NotImplementedError("rollout log-prob records need n=1")
        if out.outputs[0].logprobs is None:
            raise ValueError(f"request {out.request_id} ran without SamplingParams(logprobs=...)")
    ledger = read_ledger(llm, [out.request_id for out in outputs], drop=drop)
    mode = str(getattr(llm.llm_engine.model_config, "logprobs_mode", "raw_logprobs"))
    records = []
    for out in outputs:
        completion = out.outputs[0]
        tokens = tuple(completion.token_ids)
        steps = zip(tokens, completion.logprobs, strict=True)
        entry = ledger.get(out.request_id)
        record = RolloutLogprobs(
            request_id=out.request_id,
            token_ids=tokens,
            logprobs=fp32_bytes(step[token].logprob for token, step in steps),
            logprobs_mode=mode,
            adapter_id=out.lora_request.lora_int_id if out.lora_request else 0,
            capture_id=entry.capture_id if entry else "",
        )
        check_source(record, ledger)
        records.append(record)
    return records
