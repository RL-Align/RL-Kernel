# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU oracle for mixed-version continuation (async RL, offpolicyness >= 1).

A trajectory interrupted by a weight update carries tokens sampled under
version ``v`` followed by tokens sampled under ``v + 1``. The trainer
recomputes the whole sequence once, with the actor's current weights. Whether
a ``v + 1`` token's rollout logp can equal that recompute bit for bit depends
on the *KV history* the rollout engine attended to:

* re-prefill (AReaL + vLLM: pause aborts in-flight requests, clears the prefix
  cache, and the client resubmits prompt + partial output): every KV row the
  ``v + 1`` token sees was written by ``W_{v+1}``, so it is comparable;
* KV kept across the update (prefix cache not reset, or an in-place pause):
  the prefix KV was written by ``W_v`` and no single-weights recompute matches.

The model is one attention layer computed position by position, so decode
equals prefill by construction and the only variable is which weights wrote
each cached K/V row. The tests pin down the token classification a harness
needs: a token is same-version comparable only if its own version *and* the
version of every KV row it attended to equal the actor version. A per-token
``kv_min_version`` (the oldest weights in its attention history) is the
missing field; generation versions alone cannot tell the two cases apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_VOCAB, _HIDDEN = 32, 16


@dataclass(frozen=True)
class TinyWeights:
    embed: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    head: torch.Tensor


def _weights(seed: int) -> TinyWeights:
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float64) * 0.3

    return TinyWeights(
        rand(_VOCAB, _HIDDEN),
        rand(_HIDDEN, _HIDDEN),
        rand(_HIDDEN, _HIDDEN),
        rand(_HIDDEN, _HIDDEN),
        rand(_HIDDEN, _HIDDEN),
        rand(_VOCAB, _HIDDEN),
    )


def _kv_row(weights: TinyWeights, token: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = weights.embed[token]
    return weights.k @ x, weights.v @ x


def _next_logp(
    weights: TinyWeights,
    token: int,
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    target: int,
) -> float:
    """Log-probability of ``target`` after ``token``, attending to cached KV."""

    x = weights.embed[token]
    query = weights.q @ x
    scores = torch.stack([query @ key for key in keys]) / _HIDDEN**0.5
    mixed = torch.softmax(scores, dim=0) @ torch.stack(values)
    hidden = x + weights.o @ mixed
    return float(torch.log_softmax(weights.head @ hidden, dim=0)[target])


def recompute_logp(weights: TinyWeights, tokens: list[int]) -> list[float]:
    """Trainer: one set of weights for every position (prefill)."""

    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    out = []
    for position in range(len(tokens) - 1):
        key, value = _kv_row(weights, tokens[position])
        keys.append(key)
        values.append(value)
        out.append(_next_logp(weights, tokens[position], keys, values, tokens[position + 1]))
    return out


def rollout_logp(
    by_version: dict[int, TinyWeights],
    tokens: list[int],
    prompt_len: int,
    switch_at: int,
    *,
    reprefill: bool,
) -> tuple[list[float], list[int], list[int]]:
    """Rollout engine: version 0 until ``switch_at``, then version 1.

    Returns (logp of each generated token, its generation version, the oldest
    weights version in its attention history), for targets
    ``tokens[prompt_len:]``.
    """

    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    kv_versions: list[int] = []
    logp, versions, kv_min = [], [], []
    for position in range(len(tokens) - 1):
        version = 0 if position + 1 < switch_at else 1
        weights = by_version[version]
        if version == 1 and reprefill and kv_versions and min(kv_versions) == 0:
            # Abort + clear cache + resubmit prompt and partial output.
            rebuilt = [_kv_row(weights, token) for token in tokens[:position]]
            keys = [key for key, _ in rebuilt]
            values = [value for _, value in rebuilt]
            kv_versions = [1] * position
        key, value = _kv_row(weights, tokens[position])
        keys.append(key)
        values.append(value)
        kv_versions.append(version)
        if position + 1 >= prompt_len:
            logp.append(_next_logp(weights, tokens[position], keys, values, tokens[position + 1]))
            versions.append(version)
            kv_min.append(min(kv_versions))
    return logp, versions, kv_min


def comparable_mask(versions: list[int], kv_min: list[int], actor_version: int) -> list[bool]:
    """Proposed rule: same-version token *and* same-version attention history."""

    return [v == actor_version and k == actor_version for v, k in zip(versions, kv_min)]


_TOKENS = [3, 17, 5, 9, 28, 1, 14, 22, 7, 11, 30, 2]
_PROMPT, _SWITCH = 4, 8
_ACTOR = 1


def _setup() -> tuple[dict[int, TinyWeights], list[float]]:
    by_version = {0: _weights(0), 1: _weights(1)}
    trainer = recompute_logp(by_version[_ACTOR], _TOKENS)[_PROMPT - 1 :]
    return by_version, trainer


def test_decode_equals_prefill_without_a_weight_update() -> None:
    weights = _weights(0)
    logp, _, _ = rollout_logp({0: weights, 1: weights}, _TOKENS, _PROMPT, _SWITCH, reprefill=False)
    assert logp == recompute_logp(weights, _TOKENS)[_PROMPT - 1 :]


def test_reprefill_makes_new_version_tokens_bitwise_comparable() -> None:
    by_version, trainer = _setup()
    logp, versions, kv_min = rollout_logp(by_version, _TOKENS, _PROMPT, _SWITCH, reprefill=True)
    mask = comparable_mask(versions, kv_min, _ACTOR)
    assert any(mask) and not all(mask)
    for rollout, train, comparable, version in zip(logp, trainer, mask, versions):
        if comparable:
            assert rollout == train
        else:
            assert version != _ACTOR and rollout != train  # stale: policy lag, not error


def test_kept_kv_breaks_same_version_tokens() -> None:
    by_version, trainer = _setup()
    logp, versions, kv_min = rollout_logp(by_version, _TOKENS, _PROMPT, _SWITCH, reprefill=False)
    same_version = [v == _ACTOR for v in versions]
    assert any(same_version)
    # A version-only split would count these as same-version and report a
    # "numerical" mismatch that is really old-KV history.
    assert all(
        rollout != train for rollout, train, same in zip(logp, trainer, same_version) if same
    )
    assert not any(comparable_mask(versions, kv_min, _ACTOR))
