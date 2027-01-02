# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record of a LLaDA3.0-Live rollout and the first difference of two (RFC #1793 row 03).

The token fields have the names of AReaL's ``ModelResponse``. Tensors are kept on the CPU.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.validation.common.batch_invariance import bits_equal

CHUNK_SAMPLES = 6400  # 400 ms at 16 kHz
DENSE_LAYERS = 1  # layer 0 has no experts
MOE_LAYERS = 23
EXPERTS_PER_TOKEN = 8
STATES = ("listen", "silence", "response", "backchannel", "invalid")


def _keep(record: object, name: str, dtype: torch.dtype, *shapes: tuple[int, ...]) -> None:
    """Replace a field by a CPU copy, after a check of its dtype and shape."""
    tensor = getattr(record, name)
    if tensor.dtype != dtype or tuple(tensor.shape) not in shapes:
        raise ValueError(
            f"{name} must be {dtype} with a shape of {shapes}, "
            f"got {tensor.dtype} {tuple(tensor.shape)}"
        )
    object.__setattr__(record, name, tensor.detach().to("cpu", copy=True))


@dataclass(frozen=True, eq=False, kw_only=True)
class DraftRound:
    """One self-speculative round. It emits the accepted tokens and one token of the verify pass.

    ``proposal_probs`` holds the probability of each drafted token. ``random_numbers`` are in the
    order of use: one per draft, one per acceptance and one for the last token. Both are empty in a
    greedy round.
    """

    draft: Tensor  # [D] int64, without the token that the round starts from
    proposal_probs: Tensor  # [D] or [0] float32
    random_numbers: Tensor  # [2 D + 1] or [0] float32
    accepted: int

    def __post_init__(self) -> None:
        drafted = self.draft.numel()
        _keep(self, "draft", torch.int64, (drafted,))
        if self.random_numbers.numel():
            _keep(self, "proposal_probs", torch.float32, (drafted,))
            _keep(self, "random_numbers", torch.float32, (2 * drafted + 1,))
        else:
            _keep(self, "proposal_probs", torch.float32, (0,))
            _keep(self, "random_numbers", torch.float32, (0,))
        object.__setattr__(self, "accepted", int(self.accepted))


@dataclass(frozen=True, eq=False, kw_only=True)
class DuplexChunk:
    """400 ms of audio and the tokens that answer it. A text request is one chunk without audio.

    The first output token comes from the prefill, the others from ``rounds`` or, without rounds,
    from one decode step each. A token that is forced or taken greedily has probability 1.
    """

    pcm: Tensor  # [6400] int16, or [0] for text
    input_tokens: Tensor  # [I] int64, the protocol tokens with the audio placeholders
    state: str | None  # None for text
    output_tokens: Tensor  # [O] int64
    output_logprobs: Tensor  # [O] float32
    output_versions: Tensor  # [O] int64, the weight version that computed each token
    sampled: Tensor  # [O] bool, False if forced or greedy
    rounds: tuple[DraftRound, ...] = ()

    def __post_init__(self) -> None:
        emitted = self.output_tokens.numel()
        _keep(self, "pcm", torch.int16, (CHUNK_SAMPLES,), (0,))
        _keep(self, "input_tokens", torch.int64, (self.input_tokens.numel(),))
        _keep(self, "output_tokens", torch.int64, (emitted,))
        _keep(self, "output_logprobs", torch.float32, (emitted,))
        _keep(self, "output_versions", torch.int64, (emitted,))
        _keep(self, "sampled", torch.bool, (emitted,))
        if self.state not in (STATES if self.pcm.numel() else (None,)):
            raise ValueError(f"state {self.state!r} does not fit {self.pcm.numel()} samples")
        if self.output_logprobs[~self.sampled].any():
            raise ValueError("a token that was not sampled must have log-probability 0")
        object.__setattr__(self, "rounds", tuple(self.rounds))
        start = 1
        for index, draft_round in enumerate(self.rounds):
            accepted = draft_round.accepted
            if not torch.equal(
                draft_round.draft[:accepted], self.output_tokens[start : start + accepted]
            ):
                raise ValueError(f"the accepted draft of round {index} is not in output_tokens")
            start += accepted + 1
        if self.rounds and start != emitted:
            raise ValueError(f"the rounds emit {start} tokens, output_tokens has {emitted}")


class DuplexMismatch(NamedTuple):
    """``token`` counts from the start of the session, ``chunk`` is None in the system prompt."""

    field: str
    chunk: int | None = None
    token: int | None = None
    layer: int | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class DuplexSession:
    """A whole session: what identifies the run, the system prompt and the chunks.

    ``sampling`` holds the settings and the seed of the session's random stream. The last token
    never enters the model, so ``routed_experts`` has one row less than the session has tokens, as
    SGLang returns it.
    """

    profile_id: str
    platform: str  # "cuda" or "rocm"
    layout: str
    sampling: dict[str, float]
    prompt_tokens: Tensor  # [P] int64
    chunks: tuple[DuplexChunk, ...]
    routed_experts: Tensor  # [tokens - 1, 23, 8] int32, in the order of the router

    def __post_init__(self) -> None:
        object.__setattr__(self, "sampling", dict(self.sampling))
        object.__setattr__(self, "chunks", tuple(self.chunks))
        _keep(self, "prompt_tokens", torch.int64, (self.prompt_tokens.numel(),))
        tokens = self.prompt_tokens.numel() + sum(
            chunk.input_tokens.numel() + chunk.output_tokens.numel() for chunk in self.chunks
        )
        _keep(self, "routed_experts", torch.int32, (tokens - 1, MOE_LAYERS, EXPERTS_PER_TOKEN))

    def save(self, path: str | Path) -> None:
        torch.save(asdict(self), path)

    @classmethod
    def load(cls, path: str | Path) -> DuplexSession:
        values = torch.load(path, map_location="cpu", weights_only=True)
        for chunk in values["chunks"]:
            chunk["rounds"] = tuple(DraftRound(**kwargs) for kwargs in chunk["rounds"])
        values["chunks"] = tuple(DuplexChunk(**kwargs) for kwargs in values["chunks"])
        return cls(**values)

    def _observations(self) -> Iterator[tuple[DuplexMismatch, object]]:
        """Every recorded value with its place, in the order in which the engine produces it."""
        token = 0
        experts = [*self.routed_experts, None]  # the last token has none
        for value in self.prompt_tokens:
            yield DuplexMismatch("prompt_tokens", None, token), value
            yield DuplexMismatch("routed_experts", None, token), experts[token]
            token += 1
        for index, chunk in enumerate(self.chunks):
            yield DuplexMismatch("pcm", index), chunk.pcm
            for value in chunk.input_tokens:
                yield DuplexMismatch("input_tokens", index, token), value
                yield DuplexMismatch("routed_experts", index, token), experts[token]
                token += 1
            yield DuplexMismatch("state", index, token), chunk.state
            rounds, next_round = iter(chunk.rounds), 1
            for step in range(chunk.output_tokens.numel()):
                for name in ("output_tokens", "sampled", "output_versions", "output_logprobs"):
                    yield DuplexMismatch(name, index, token), getattr(chunk, name)[step]
                # The round after this token drafts first, then routes this token in its verify.
                if step + 1 == next_round and (draft_round := next(rounds, None)):
                    for name in ("random_numbers", "draft", "proposal_probs", "accepted"):
                        place = DuplexMismatch(name, index, token + 1)
                        yield place, getattr(draft_round, name)
                    next_round += draft_round.accepted + 1
                yield DuplexMismatch("routed_experts", index, token), experts[token]
                token += 1


def compare_sessions(expected: DuplexSession, actual: DuplexSession) -> DuplexMismatch | None:
    """The first difference in the order of the run. Sessions of two setups are rejected."""
    for field in fields(DuplexSession)[:4]:
        lhs, rhs = getattr(expected, field.name), getattr(actual, field.name)
        if lhs != rhs:
            raise ValueError(f"{field.name} differs: {lhs!r} and {rhs!r}")
    for left, right in zip_longest(expected._observations(), actual._observations()):
        if left is None or right is None:
            return (left or right)[0]
        (place, lhs), (other, rhs) = left, right
        if place != other:  # one chunk has more tokens, rounds or samples
            return min(place, other, key=lambda p: -1 if p.chunk is None else p.chunk)
        if not (isinstance(lhs, Tensor) and isinstance(rhs, Tensor)):
            if lhs is not rhs and lhs != rhs:
                return place
        elif not bits_equal(lhs, rhs):
            if place.field == "routed_experts":
                layer = int((lhs != rhs).any(-1).nonzero()[0])
                return place._replace(layer=DENSE_LAYERS + layer)
            return place
    return None
