# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record of a LLaDA3.0-Live rollout and the first difference of two (RFC #1793 row 03).

The token fields have the names of AReaL's ``ModelResponse``. Tensors are kept on the CPU.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields
from functools import partial
from itertools import zip_longest
from operator import attrgetter
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.validation.common.batch_invariance import bits_equal

CHUNK_SAMPLES = 6400  # 400 ms at 16 kHz
DENSE_LAYERS = 1  # layer 0 has no experts
EXPERT_LAYERS = 23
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

    ``proposal_probabilities`` holds the probability of each drafted token. ``random_numbers`` are
    in the order of use: one per draft, one per acceptance and one for the last token. Both are
    empty in a greedy round.
    """

    draft: Tensor  # [D] int64, without the token that the round starts from
    proposal_probabilities: Tensor  # [D] or [0] float32
    random_numbers: Tensor  # [2 D + 1] or [0] float32
    accepted: int

    def __post_init__(self) -> None:
        drafted = self.draft.numel()
        sampled = self.random_numbers.numel() > 0
        _keep(self, "draft", torch.int64, (drafted,))
        _keep(self, "proposal_probabilities", torch.float32, (drafted if sampled else 0,))
        _keep(self, "random_numbers", torch.float32, (2 * drafted + 1 if sampled else 0,))


# A decode step emits one token, like a round without a draft. Dtype and device are explicit because
# an engine may import this module while it builds its model under other defaults.
_DECODE = DraftRound(
    draft=torch.empty(0, dtype=torch.int64, device="cpu"),
    proposal_probabilities=torch.empty(0, dtype=torch.float32, device="cpu"),
    random_numbers=torch.empty(0, dtype=torch.float32, device="cpu"),
    accepted=0,
)


@dataclass(frozen=True, eq=False, kw_only=True)
class DuplexChunk:
    """400 ms of audio and the tokens that answer it.

    A text request is one chunk without audio, in a session without a system prompt.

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
    """``token`` counts from the start of the session, ``chunk`` is None in the system prompt.

    For ``random_numbers`` and ``accepted`` it is the first token of the round.
    """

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
        _keep(self, "prompt_tokens", torch.int64, (self.prompt_tokens.numel(),))
        object.__setattr__(self, "sampling", dict(self.sampling))
        tokens = self.prompt_tokens.numel() + sum(
            chunk.input_tokens.numel() + chunk.output_tokens.numel() for chunk in self.chunks
        )
        _keep(self, "routed_experts", torch.int32, (tokens - 1, EXPERT_LAYERS, EXPERTS_PER_TOKEN))

    def save(self, path: str | Path) -> None:
        chunks = [
            {**vars(chunk), "rounds": [vars(draft_round) for draft_round in chunk.rounds]}
            for chunk in self.chunks
        ]
        torch.save({**vars(self), "chunks": chunks}, path)

    @classmethod
    def load(cls, path: str | Path) -> DuplexSession:
        values = torch.load(path, map_location="cpu", weights_only=True)
        for chunk in values["chunks"]:
            chunk["rounds"] = tuple(DraftRound(**kwargs) for kwargs in chunk["rounds"])
        values["chunks"] = tuple(DuplexChunk(**kwargs) for kwargs in values["chunks"])
        return cls(**values)


def _token_difference(
    name: str, chunk: int | None, start: int, lhs: Tensor, rhs: Tensor
) -> Iterator[DuplexMismatch]:
    """The first token whose value differs in its bits, or that only one side has."""
    if lhs.is_floating_point():
        lhs, rhs = lhs.view(torch.int32), rhs.view(torch.int32)
    common = min(len(lhs), len(rhs))
    different = (lhs[:common] != rhs[:common]).nonzero()
    if len(different):
        yield DuplexMismatch(name, chunk, start + int(different[0]))
    elif len(lhs) != len(rhs):
        yield DuplexMismatch(name, chunk, start + common)


def _output_difference(
    chunk: int, token: int, left: DuplexChunk, right: DuplexChunk, start: int, end: int, *names: str
) -> Iterator[DuplexMismatch]:
    """Compare the output tokens ``start`` to ``end`` of a chunk whose first one is ``token``."""
    for name in names:
        lhs, rhs = (getattr(side, name)[start:end] for side in (left, right))
        yield from _token_difference(name, chunk, token + start, lhs, rhs)


def _draft_difference(
    chunk: int, start: int, left: DraftRound, right: DraftRound
) -> Iterator[DuplexMismatch]:
    """Compare what the draft pass leaves behind, token by token after the random numbers."""
    if not bits_equal(left.random_numbers, right.random_numbers):
        yield DuplexMismatch("random_numbers", chunk, start)
    differences = [
        mismatch
        for name in ("draft", "proposal_probabilities")
        for mismatch in _token_difference(
            name, chunk, start, getattr(left, name), getattr(right, name)
        )
    ]
    yield from sorted(differences, key=attrgetter("token"))  # a tie goes to the draft


def _differences(expected: DuplexSession, actual: DuplexSession) -> Iterator[DuplexMismatch]:
    """Differences, causes before effects. Only the first is valid, the caller stops there.

    A layer depends only on lower layers, so the lowest layer that differs comes first, however the
    engine splits a prefill. The system prompt and the last token of each chunk count to the prefill
    of the next chunk, whose weight version is recorded.
    """

    def expert_difference(chunk: int | None, start: int, end: int) -> Iterator[DuplexMismatch]:
        lhs, rhs = (side.routed_experts[start:end] for side in (expected, actual))
        for layer, token in (lhs != rhs).any(-1).T.nonzero().tolist():
            token += start
            part = None if token < expected.prompt_tokens.numel() else chunk
            yield DuplexMismatch("routed_experts", part, token, DENSE_LAYERS + layer)

    yield from _token_difference(
        "prompt_tokens", None, 0, expected.prompt_tokens, actual.prompt_tokens
    )
    token = expected.prompt_tokens.numel()
    for chunk, (left, right) in enumerate(zip_longest(expected.chunks, actual.chunks)):
        if left is None or right is None or not torch.equal(left.pcm, right.pcm):
            yield DuplexMismatch("pcm", chunk)
        yield from _token_difference(
            "input_tokens", chunk, token, left.input_tokens, right.input_tokens
        )
        routed = token - 1 if chunk else 0
        token += left.input_tokens.numel()
        outputs = partial(_output_difference, chunk, token, left, right)
        yield from outputs(0, 1, "output_versions")
        yield from expert_difference(chunk, routed, token)
        yield from outputs(0, 1, "sampled", "output_tokens", "output_logprobs")
        if left.state != right.state:
            yield DuplexMismatch("state", chunk, token)
        emitted = 1
        steps = (
            side.rounds or (_DECODE,) * (side.output_tokens.numel() - 1) for side in (left, right)
        )
        for lhs, rhs in zip_longest(*steps):
            start = token + emitted
            if lhs is None or rhs is None:
                yield DuplexMismatch("output_tokens", chunk, start)
            common = min(lhs.accepted, rhs.accepted)
            end = emitted + common + 1
            yield from outputs(emitted, end, "output_versions")
            yield from _draft_difference(chunk, start, lhs, rhs)
            yield from expert_difference(chunk, start - 1, start + common)
            yield from outputs(emitted, end, "sampled")
            if lhs.accepted != rhs.accepted:
                yield DuplexMismatch("accepted", chunk, start)
            yield from outputs(emitted, end, "output_tokens", "output_logprobs")
            emitted = end
        token += emitted
    if not expected.chunks:
        yield from expert_difference(None, 0, token)


def compare_sessions(expected: DuplexSession, actual: DuplexSession) -> DuplexMismatch | None:
    """The first difference, causes before effects. Sessions of two setups are rejected."""
    for field in fields(DuplexSession)[:4]:
        lhs, rhs = getattr(expected, field.name), getattr(actual, field.name)
        if lhs != rhs:
            raise ValueError(f"{field.name} differs: {lhs!r} and {rhs!r}")
    return next(_differences(expected, actual), None)
