# SPDX-License-Identifier: Apache-2.0
"""In-loop exact logprob gate of the strict Muse Miles run (plan 6.5, W9; items 16, 21, 22).

Used as ``--get-mismatch-metrics --custom-tis-function-path
rl_engine.integrations.orchestrators.miles.gate.exact_gate``: Miles calls it once per training
microbatch with the trainer's no-grad scoring (``train_log_probs``, the actor's ``log_probs``) and
the rollout's FP32 ``rollout_log_probs`` per sample ([MI] 95d7d277
``miles/backends/training_utils/loss/hub/losses.py:258-289``). It returns ``pg_loss`` and the
masks unchanged, counts ``int32`` mismatches with the shared comparator
(``rl_engine.integrations.common.logprob_gate.compare_logprobs``: nonfinite = mismatch, exact FP64
k3), and writes one record per microbatch to ``<RL_KERNEL_MUSE_GATE_DIR>/gate-rank<r>.jsonl``.

New for Muse; the record/verdict shape follows [I] ae646522b
``rl_engine/validation/models/inkling2/miles_strict_parity.py`` (per-step counts, first
difference as hex). Compared positions are the response tokens under the loss mask; the prompt
(and so prompt position 0, item 16) never enters. NC-C (``RL_KERNEL_MUSE_GATE_SELFTEST=k``) flips
the lowest mantissa bit of the trainer value at k seeded compared positions, never a sample's
response position 0, so the record must show exactly k mismatches.

``RL_KERNEL_MUSE_GATE_MODE=enforce`` (default) raises on the first failing microbatch, which
stops the Miles job; ``observe`` records and lets the launcher fail the run at the end.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import torch

from rl_engine.integrations.common.logprob_gate import compare_logprobs
from rl_engine.integrations.orchestrators.miles import env as menv

SCHEMA = "rlk.muse.miles_gate.v1"
MAX_POSITIONS = 256
_COUNTER: dict[Any, int] = {}


class GateViolation(RuntimeError):
    """The trainer and rollout FP32 logprobs differ (or a gate input is invalid)."""


def _rank_info(parallel_state: Any) -> tuple[int, int, int]:
    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = int(torch.distributed.get_rank())
    if parallel_state is None:
        raise GateViolation("exact_gate needs Miles' parallel_state (TP size is checked, never assumed)")
    tp = parallel_state.tp
    tp_rank = int(tp.rank)
    tp_size = int(tp.size)
    return rank, tp_rank, tp_size


def _hex(v: torch.Tensor) -> str:
    return f"0x{int(v.view(torch.int32)) & 0xFFFFFFFF:08x}"


def selftest_positions(lens: list[int], mask: list[torch.Tensor], k: int, seed: str) -> list[int]:
    """k distinct flattened indices among compared positions, never a sample's position 0."""
    candidates = []
    offset = 0
    for n, m in zip(lens, mask, strict=True):
        keep = (m.reshape(-1).cpu() != 0).nonzero().flatten().tolist()
        candidates.extend(offset + i for i in keep if i != 0)
        offset += n
    # a short microbatch flips every candidate it has (the record carries the actual count; the verdict
    # requires one microbatch with the full k)
    g = torch.Generator().manual_seed(int(hashlib.sha256(seed.encode()).hexdigest()[:15], 16))
    pick = torch.randperm(len(candidates), generator=g)[: min(k, len(candidates))].tolist()
    return sorted(candidates[i] for i in pick)


def _flip_lsb(t: torch.Tensor, positions: list[int]) -> torch.Tensor:
    flat = t.detach().reshape(-1).cpu().clone()
    bits = flat.view(torch.int32)
    for p in positions:
        bits[p] ^= 1
    return flat


def _locate(index: int, lens: list[int]) -> tuple[int, int]:
    for s, n in enumerate(lens):
        if index < n:
            return s, index
        index -= n
    raise IndexError(index)


def rollout_adapter_ack() -> dict[str, Any] | None:
    """The latest strict SGLang adapter install (track S ``kind: lora_install`` readback line)."""
    out = os.environ.get(menv.READBACK_DIR)
    if not out:
        return None
    import glob

    last = None
    for path in glob.glob(os.path.join(out, "sglang-gpu*.jsonl")):
        with open(path) as fh:
            for line in fh:
                if '"lora_install"' in line:
                    rec = json.loads(line)
                    if rec.get("kind") == "lora_install" and (last is None or rec.get("t", 0) >= last.get("t", 0)):
                        last = rec
    return last


def exact_gate(
    args: Any,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor] | None,
    rollout_log_probs: list[torch.Tensor] | None,
    loss_masks: list[torch.Tensor],
    total_lengths: Any = None,
    response_lengths: Any = None,
    parallel_state: Any = None,
    max_seq_lens: Any = None,
    **_: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    if train_log_probs is None or rollout_log_probs is None:
        raise GateViolation("exact_gate needs both the trainer-scored and the rollout logprobs")
    if len(train_log_probs) != len(rollout_log_probs) or len(train_log_probs) != len(loss_masks):
        raise GateViolation(
            f"sample counts differ: train {len(train_log_probs)}, rollout {len(rollout_log_probs)}, masks {len(loss_masks)}"
        )
    for side, values in (("train", train_log_probs), ("rollout", rollout_log_probs)):
        for t in values:
            if t.dtype != torch.float32:
                raise GateViolation(f"{side} logprobs must be FP32, got {t.dtype}")
    lens = [int(t.numel()) for t in train_log_probs]
    if [int(t.numel()) for t in rollout_log_probs] != lens or [int(m.numel()) for m in loss_masks] != lens:
        raise GateViolation("per-sample lengths differ between train, rollout and loss mask (CP must be 1)")
    rank, tp_rank, tp_size = _rank_info(parallel_state)
    if tp_size != 1:
        raise RuntimeError(f"exact_gate: {menv.TP_F_ERROR}")

    from rl_engine.integrations.orchestrators.miles import hooks

    rollout_id = hooks.STATE.get("rollout_id")
    key = (rollout_id, rank)
    microbatch = _COUNTER.get(key, 0)
    _COUNTER[key] = microbatch + 1

    train_flat = torch.cat([t.detach().reshape(-1).cpu() for t in train_log_probs])
    k = menv.selftest_k()
    flipped: list[int] = []
    if k:
        flipped = selftest_positions(lens, loss_masks, k, f"{rollout_id}:{rank}:{microbatch}")
        train_flat = _flip_lsb(train_flat, flipped)
    rollout_flat = torch.cat([t.detach().reshape(-1).cpu() for t in rollout_log_probs])
    mask_flat = torch.cat([m.detach().reshape(-1).cpu() for m in loss_masks])
    result = compare_logprobs(train_flat, rollout_flat, mask_flat)

    # M2 referee (probes/m2/nc_gate.py NC-C): the flattened indices of every differing compared position
    # (capped; the count is ``mismatches``) with the per-sample lengths that map them to (sample, position)
    t32_, r32_ = train_flat.view(torch.int32), rollout_flat.view(torch.int32)
    fin_ = torch.isfinite(train_flat) & torch.isfinite(rollout_flat)
    diff_idx = (((t32_ != r32_) | ~fin_) & (mask_flat != 0)).nonzero().flatten()[:MAX_POSITIONS].tolist()

    first = None
    if result.first_difference is not None:
        s, pos = _locate(int(result.first_difference["token_index"]), lens)
        first = dict(
            sample=s,
            pos=pos,
            train_hex=result.first_difference["train_bits"],
            rollout_hex=result.first_difference["rollout_bits"],
        )
    export = hooks.last_export()
    ack = rollout_adapter_ack()
    # plan gate 5: the adapter SGLang installed for this rollout is the trainer's last export; missing
    # evidence on either side is a failed ack (False), never a pass
    ack_ok = (
        ack is not None and export is not None
        and ack.get("slot_sha256") == export["sha256"] == ack.get("streamed_sha256")
        and bool(ack.get("installed"))
    )
    record = dict(
        schema=SCHEMA,
        rollout_id=rollout_id,
        rank=rank,
        tp_rank=tp_rank,
        microbatch=microbatch,
        samples=len(lens),
        tokens=result.tokens,
        response_tokens=int(sum(lens)),
        mismatches=result.mismatches,
        nonfinite=result.nonfinite,
        k3_sum=result.k3_sum,
        first_diff=first,
        adapter_sha256=None if export is None else export["sha256"],
        adapter_export_index=None if export is None else export["export_index"],
        selftest_k=k,
        selftest_positions=flipped,
        mismatch_positions=diff_idx,
        sample_lengths=lens,
        rollout_slot_sha256=None if ack is None else ack.get("slot_sha256"),
        adapter_ack=ack_ok,
        passed=result.passed and ack_ok,
    )
    gate_dir = os.environ.get(menv.GATE_DIR)
    if gate_dir and tp_rank == 0:
        os.makedirs(gate_dir, exist_ok=True)
        with open(os.path.join(gate_dir, f"gate-rank{rank}.jsonl"), "a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    if not record["passed"] and menv.gate_mode() == "enforce":
        raise GateViolation(f"strict gate FAILED: {json.dumps(record, sort_keys=True)}")

    # per-row metrics (Miles reduces each with sum_of_sample_mean over the pre-RS masks)
    t32 = train_flat.view(torch.int32)
    r32 = rollout_flat.view(torch.int32)
    finite = torch.isfinite(train_flat) & torch.isfinite(rollout_flat)
    differ = ((t32 != r32) | ~finite).to(torch.float32)
    d = torch.where(finite, train_flat.double() - rollout_flat.double(), torch.zeros((), dtype=torch.float64))
    k3 = (torch.expm1(d) - d).to(torch.float32)
    device = pg_loss.device
    metrics = {
        "rlk_mismatch_frac": differ.to(device),
        "rlk_k3": k3.to(device),
    }
    return pg_loss, loss_masks, metrics
