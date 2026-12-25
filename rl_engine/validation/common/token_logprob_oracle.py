# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bitwise comparison of rollout and actor logprobs, joined by logical token (RFC #1388 row 06)."""

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch

from rl_engine.integrations.common.response_bitwise import compare_fp32_bytes


class Policy(NamedTuple):
    """What has to be the same on both sides before their scores can be compared."""

    base: str  # revision of the base checkpoint
    adapter: str  # version of the adapter
    temperature: float
    processing: str  # any other change to the logits


class ScoredTokens(NamedTuple):
    """Consecutive response tokens of one sequence, as one side scored them."""

    sample: int
    sequence: int  # among the sequences of this sample
    start: int  # position of the first token in the sequence
    tokens: Sequence[int]
    mask: Sequence[bool]  # tokens that count
    policy: Policy
    scores: torch.Tensor  # logprobs [tokens], on the CPU, in the dtype this side computed


def _join(side: Sequence[ScoredTokens]) -> tuple[dict, dict]:
    """The identity of each token and the scores that count, by sample, sequence and position."""
    rows, scores = {}, {}
    for part in side:
        columns = zip(part.tokens, part.mask, part.scores.detach(), strict=True)
        for position, (token, counts, score) in enumerate(columns, part.start):
            key = part.sample, part.sequence, position
            if key in rows:
                raise ValueError(f"sample, sequence, position {key} is scored twice")
            rows[key] = token, counts, score.dtype, part.policy
            if counts:
                scores[key] = score
    return rows, scores


def compare_scores(
    rollout: Sequence[ScoredTokens], actor: Sequence[ScoredTokens], expected_tokens: int
) -> dict[str, Any]:
    """Compare the bits of every score that counts, and name the first token that differs.

    ``expected_tokens``, the number of tokens that count, must come from the run and not from the
    scores. It is the only sign of a token that both sides lost.
    """
    (rollout_rows, rollout_scores), (actor_rows, actor_scores) = _join(rollout), _join(actor)
    for key in sorted({*rollout_rows, *actor_rows}):
        row, other = rollout_rows.get(key), actor_rows.get(key)
        if row != other:
            raise ValueError(f"sample, sequence, position {key}: {row} and {other}")
    valid = sorted(rollout_scores)
    if not valid or len(valid) != expected_tokens:
        raise ValueError(f"{len(valid)} tokens count, {expected_tokens} were expected")
    left, right = (
        torch.stack([side[key] for key in valid]) for side in (rollout_scores, actor_scores)
    )
    if left.dtype == torch.float32:
        report = compare_fp32_bytes(left.numpy().tobytes(), right.numpy().tobytes(), len(valid))
    else:  # the same report for the bits of any other dtype
        drift = (left.double() - right.double()).abs()
        if not drift.isfinite().all():
            raise ValueError("nonfinite response logprob")
        raw = [side[:, None].view(torch.uint8) for side in (left, right)]
        differing = (raw[0] != raw[1]).any(1).nonzero()
        first = None
        if len(differing):
            index = differing[0].item()
            first = dict(
                token_index=index,
                left=left[index].item(),
                right=right[index].item(),
                left_bits="0x" + bytes(raw[0][index].tolist()[::-1]).hex(),
                right_bits="0x" + bytes(raw[1][index].tolist()[::-1]).hex(),
            )
        report = dict(
            status="FAIL" if first else "PASS",
            expected_tokens=len(valid),
            compared_tokens=len(valid),
            mismatch_count=len(differing),
            mean_abs_diff=drift.mean().item(),
            max_abs_diff=drift.max().item(),
            finite=True,
            first_difference=first,
        )
    if first := report["first_difference"]:
        key = valid[first["token_index"]]
        first.update(zip(("sample", "sequence", "position"), key), token=rollout_rows[key][0])
    return report
