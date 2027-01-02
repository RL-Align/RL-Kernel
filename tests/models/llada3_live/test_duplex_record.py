# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace
from typing import Any

import pytest
import torch

from rl_engine.models.llada3_live.duplex_record import (
    DraftRound,
    DuplexChunk,
    DuplexMismatch,
    DuplexSession,
    compare_sessions,
)

PROMPT, INPUT = 3, 16
WORDS = [11, 12, 13, 14, 15]
RESPONSE, SILENCE, IM_END = 1, 2, 9


def _silence() -> DuplexChunk:
    return DuplexChunk(
        pcm=torch.arange(6400, dtype=torch.int16),
        input_tokens=torch.arange(INPUT),
        state="silence",
        output_tokens=torch.tensor([SILENCE, IM_END]),
        output_logprobs=torch.zeros(2),
        output_versions=torch.tensor([4, 4]),
        sampled=torch.tensor([False, False]),
    )


def _response() -> DuplexChunk:
    """A state, then two rounds. They emit 3 of 3 drafts plus one, and 1 of 3 plus one."""
    return DuplexChunk(
        pcm=torch.arange(6400, dtype=torch.int16).flip(0),
        input_tokens=torch.arange(INPUT + 1),
        state="response",
        output_tokens=torch.tensor([RESPONSE, *WORDS, IM_END]),
        output_logprobs=torch.tensor([0, -0.5, -1.25, -0.75, -2, -0.25, 0]),
        output_versions=torch.tensor([4, 4, 4, 4, 5, 5, 5]),
        sampled=torch.tensor([False, True, True, True, True, True, False]),
        rounds=(_round(WORDS[:3], 3), _round([WORDS[4], 21, 22], 1)),
    )


def _round(draft: list[int], accepted: int) -> DraftRound:
    return DraftRound(
        draft=torch.tensor(draft),
        proposal_probs=torch.tensor([0.5, 0.25, 0.125]),
        random_numbers=torch.arange(7) / 8,
        accepted=accepted,
    )


def _session(*chunks: DuplexChunk) -> DuplexSession:
    tokens = PROMPT + sum(c.input_tokens.numel() + c.output_tokens.numel() for c in chunks)
    return DuplexSession(
        profile_id="llada3-live-strict",
        platform="cuda",
        layout="tp1",
        sampling={"temperature": 1.0, "seed": 7},
        prompt_tokens=torch.arange(PROMPT),
        chunks=chunks,
        routed_experts=torch.arange((tokens - 1) * 23 * 8, dtype=torch.int32).view(-1, 23, 8),
    )


SESSION = _session(_silence(), _response())
SPOKEN = PROMPT + INPUT + 2 + INPUT + 1  # position of the state token of the second chunk


def _changed(tensor: torch.Tensor, *index: int) -> torch.Tensor:
    tensor = tensor.clone()
    tensor[index] = ~tensor[index] if tensor.dtype == torch.bool else tensor[index] + 1
    return tensor


def _change_response(**changes: Any) -> DuplexSession:
    return replace(SESSION, chunks=(SESSION.chunks[0], replace(SESSION.chunks[1], **changes)))


def _change_round(**changes: Any) -> DuplexSession:
    first, second = SESSION.chunks[1].rounds
    return _change_response(rounds=(first, replace(second, **changes)))


@pytest.mark.parametrize(
    "actual, mismatch",
    [
        (
            replace(SESSION, prompt_tokens=_changed(SESSION.prompt_tokens, 1)),
            DuplexMismatch("prompt_tokens", None, 1),
        ),
        (
            replace(SESSION, routed_experts=_changed(SESSION.routed_experts, 1, 22, 7)),
            DuplexMismatch("routed_experts", None, 1, 23),
        ),
        (
            replace(SESSION, routed_experts=_changed(SESSION.routed_experts, PROMPT + 4, 0, 0)),
            DuplexMismatch("routed_experts", 0, PROMPT + 4, 1),
        ),
        (
            replace(SESSION, routed_experts=_changed(SESSION.routed_experts, SPOKEN + 2, 5, 3)),
            DuplexMismatch("routed_experts", 1, SPOKEN + 2, 6),
        ),
        (_change_response(pcm=_changed(SESSION.chunks[1].pcm, 6399)), DuplexMismatch("pcm", 1)),
        (
            _change_response(input_tokens=_changed(SESSION.chunks[1].input_tokens, 16)),
            DuplexMismatch("input_tokens", 1, SPOKEN - 1),
        ),
        (_change_response(state="backchannel"), DuplexMismatch("state", 1, SPOKEN)),
        (
            _change_response(output_tokens=_changed(SESSION.chunks[1].output_tokens, 4)),
            DuplexMismatch("output_tokens", 1, SPOKEN + 4),
        ),
        (
            _change_response(sampled=_changed(SESSION.chunks[1].sampled, 6)),
            DuplexMismatch("sampled", 1, SPOKEN + 6),
        ),
        (
            _change_response(output_versions=_changed(SESSION.chunks[1].output_versions, 3)),
            DuplexMismatch("output_versions", 1, SPOKEN + 3),
        ),
        (
            _change_response(output_logprobs=_changed(SESSION.chunks[1].output_logprobs, 3)),
            DuplexMismatch("output_logprobs", 1, SPOKEN + 3),
        ),
        (
            _change_response(output_logprobs=SESSION.chunks[1].output_logprobs * 1.0000001),
            DuplexMismatch("output_logprobs", 1, SPOKEN + 1),
        ),
        (
            _change_response(
                output_logprobs=torch.tensor([-0.0, -0.5, -1.25, -0.75, -2, -0.25, 0])
            ),
            DuplexMismatch("output_logprobs", 1, SPOKEN),
        ),
        (
            _change_round(random_numbers=_changed(SESSION.chunks[1].rounds[1].random_numbers, 6)),
            DuplexMismatch("random_numbers", 1, SPOKEN + 5),
        ),
        (
            _change_round(draft=_changed(SESSION.chunks[1].rounds[1].draft, 2)),
            DuplexMismatch("draft", 1, SPOKEN + 5),
        ),
        (
            _change_round(proposal_probs=_changed(SESSION.chunks[1].rounds[1].proposal_probs, 0)),
            DuplexMismatch("proposal_probs", 1, SPOKEN + 5),
        ),
    ],
)
def test_first_difference(actual: DuplexSession, mismatch: DuplexMismatch) -> None:
    assert compare_sessions(SESSION, actual) == mismatch
    assert compare_sessions(actual, SESSION) == mismatch


def test_earliest_difference() -> None:
    """The draft comes before the experts of the token it starts from and before its own tokens."""
    changed = _change_response(
        rounds=(replace(SESSION.chunks[1].rounds[0], accepted=3), _round([WORDS[4], 21, 23], 1)),
        output_versions=_changed(SESSION.chunks[1].output_versions, 5),
    )
    changed = replace(changed, routed_experts=_changed(SESSION.routed_experts, SPOKEN + 4, 0, 0))
    assert compare_sessions(SESSION, changed) == DuplexMismatch("draft", 1, SPOKEN + 5)


def test_other_round_split() -> None:
    first, second = _round(WORDS[:3], 2), _round([WORDS[3], WORDS[4], 22], 2)
    other = _change_response(rounds=(first, second))
    assert compare_sessions(SESSION, other) == DuplexMismatch("accepted", 1, SPOKEN + 1)
    decoded = _change_response(rounds=())
    mismatch = DuplexMismatch("random_numbers", 1, SPOKEN + 1)
    assert compare_sessions(SESSION, decoded) == mismatch


def test_extra_chunk() -> None:
    """The first value that only one of them has."""
    for longer, mismatch in (
        (_session(_silence(), _response(), _silence()), ("routed_experts", 1, SPOKEN + 6)),
        (_session(_response(), _response()), ("pcm", 0)),
    ):
        assert compare_sessions(SESSION, longer) == DuplexMismatch(*mismatch)
        assert compare_sessions(longer, SESSION) == DuplexMismatch(*mismatch)


def test_extra_token() -> None:
    short = _session(_silence(), _silence())
    chunk = _silence()
    longer = replace(
        chunk,
        output_tokens=torch.tensor([SILENCE, IM_END, IM_END]),
        output_logprobs=torch.zeros(3),
        output_versions=torch.tensor([4, 4, 4]),
        sampled=torch.zeros(3, dtype=torch.bool),
    )
    mismatch = DuplexMismatch("output_tokens", 0, PROMPT + INPUT + 2)
    assert compare_sessions(short, _session(longer, chunk)) == mismatch
    assert compare_sessions(_session(longer, chunk), short) == mismatch


@pytest.mark.parametrize(
    "changes",
    [
        {"profile_id": "native"},
        {"platform": "rocm"},
        {"layout": "tp2"},
        {"sampling": {"temperature": 0.8, "seed": 7}},
    ],
)
def test_different_setup(changes: dict[str, Any]) -> None:
    other = replace(SESSION, **changes, prompt_tokens=_changed(SESSION.prompt_tokens, 0))
    with pytest.raises(ValueError, match=f"{next(iter(changes))} differs"):
        compare_sessions(SESSION, other)


def test_save_load(tmp_path) -> None:
    greedy = DraftRound(
        draft=torch.tensor(WORDS[:3]),
        proposal_probs=torch.empty(0),
        random_numbers=torch.empty(0),
        accepted=1,
    )
    text = DuplexChunk(
        pcm=torch.empty(0, dtype=torch.int16),
        input_tokens=torch.arange(INPUT),
        state=None,
        output_tokens=torch.tensor([RESPONSE, WORDS[0], IM_END]),
        output_logprobs=torch.zeros(3),
        output_versions=torch.tensor([4, 4, 4]),
        sampled=torch.zeros(3, dtype=torch.bool),
        rounds=(greedy,),
    )
    for name, session in (("spoken", SESSION), ("text", _session(text))):
        session.save(tmp_path / name)
        assert compare_sessions(session, DuplexSession.load(tmp_path / name)) is None


def test_tensor_copies() -> None:
    logprobs = torch.tensor([0.0, -1.0], requires_grad=True)
    chunk = replace(_silence(), output_logprobs=logprobs, sampled=torch.tensor([False, True]))
    with torch.no_grad():
        logprobs[1] = -3
    assert chunk.output_logprobs.tolist() == [0, -1] and not chunk.output_logprobs.requires_grad


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"pcm": torch.zeros(6400)}, "pcm must be torch.int16"),
        ({"pcm": torch.zeros(6399, dtype=torch.int16)}, "pcm must be"),
        ({"output_logprobs": torch.zeros(7, dtype=torch.bfloat16)}, "output_logprobs must be"),
        ({"output_versions": torch.zeros(6, dtype=torch.int64)}, "output_versions must be"),
        ({"output_logprobs": torch.full((7,), -1.0)}, "was not sampled"),
        ({"state": "speaking"}, "state 'speaking'"),
        ({"state": None}, "state None"),
        ({"rounds": (_round([11, 12, 21], 3), _round([15, 21, 22], 1))}, "draft of round 0"),
        ({"rounds": (_round(WORDS[:3], 3),)}, "the rounds emit 5 tokens"),
    ],
)
def test_inconsistent_chunk(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_response(), **changes)


def test_wrong_shapes() -> None:
    with pytest.raises(ValueError, match="routed_experts must be"):
        replace(SESSION, routed_experts=SESSION.routed_experts[:-1])
    with pytest.raises(ValueError, match="random_numbers must be"):
        replace(_round(WORDS[:3], 3), random_numbers=torch.zeros(6))
    with pytest.raises(ValueError, match="proposal_probs must be"):
        replace(_round(WORDS[:3], 3), random_numbers=torch.empty(0))
