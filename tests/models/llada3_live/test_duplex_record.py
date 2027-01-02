# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import runpy
from dataclasses import replace
from typing import Any

import pytest
import torch

from rl_engine.models.llada3_live import duplex_record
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


def _make_silence() -> DuplexChunk:
    return DuplexChunk(
        pcm=torch.arange(6400, dtype=torch.int16),
        input_tokens=torch.arange(INPUT),
        state="silence",
        output_tokens=torch.tensor([SILENCE, IM_END]),
        output_logprobs=torch.zeros(2),
        output_versions=torch.tensor([4, 4]),
        sampled=torch.tensor([False, False]),
        rounds=(_make_round([21, 22, 23], 0),),
    )


def _make_response() -> DuplexChunk:
    """A state, then two rounds. They emit 3 of 3 drafts plus one, and 1 of 3 plus one."""
    return DuplexChunk(
        pcm=torch.arange(6400, dtype=torch.int16).flip(0),
        input_tokens=torch.arange(INPUT + 1),
        state="response",
        output_tokens=torch.tensor([RESPONSE, *WORDS, IM_END]),
        output_logprobs=torch.tensor([0, -0.5, -1.25, -0.75, -2, -0.25, 0]),
        output_versions=torch.tensor([4, 4, 4, 4, 5, 5, 5]),
        sampled=torch.tensor([False, True, True, True, True, True, False]),
        rounds=(_make_round(WORDS[:3], 3), _make_round([WORDS[4], 21, 22], 1)),
    )


def _make_round(draft: list[int], accepted: int) -> DraftRound:
    return DraftRound(
        draft=torch.tensor(draft),
        proposal_probabilities=torch.tensor([0.5, 0.25, 0.125]),
        random_numbers=torch.arange(7) / 8,
        accepted=accepted,
    )


def _make_session(*chunks: DuplexChunk) -> DuplexSession:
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


SESSION = _make_session(_make_silence(), _make_response())
CHUNK = SESSION.chunks[1]
ROUTED_EXPERTS = SESSION.routed_experts
SPOKEN = PROMPT + INPUT + 2 + INPUT + 1  # position of the state token of the second chunk


def _make_variant(tensor: torch.Tensor, *index: int) -> torch.Tensor:
    tensor = tensor.clone()
    tensor[index] = ~tensor[index] if tensor.dtype == torch.bool else tensor[index] + 1
    return tensor


def _make_response_change(**changes: Any) -> DuplexSession:
    return replace(SESSION, chunks=(SESSION.chunks[0], replace(CHUNK, **changes)))


def _make_round_change(**changes: Any) -> DuplexSession:
    first, second = CHUNK.rounds
    return _make_response_change(rounds=(first, replace(second, **changes)))


# The same tokens as in CHUNK, with one draft less accepted in the first round.
OTHER_SPLIT = (_make_round(WORDS[:3], 2), _make_round([WORDS[3], WORDS[4], 22], 2))


@pytest.mark.parametrize(
    "actual, mismatch",
    [
        (
            replace(SESSION, prompt_tokens=_make_variant(SESSION.prompt_tokens, 1)),
            DuplexMismatch("prompt_tokens", None, 1),
        ),
        (
            replace(SESSION, routed_experts=_make_variant(ROUTED_EXPERTS, 1, 22, 7)),
            DuplexMismatch("routed_experts", None, 1, 23),
        ),
        (
            replace(SESSION, routed_experts=_make_variant(ROUTED_EXPERTS, SPOKEN + 2, 5, 3)),
            DuplexMismatch("routed_experts", 1, SPOKEN + 2, 6),
        ),
        (_make_response_change(pcm=_make_variant(CHUNK.pcm, 6399)), DuplexMismatch("pcm", 1)),
        (
            _make_response_change(input_tokens=_make_variant(CHUNK.input_tokens, 16)),
            DuplexMismatch("input_tokens", 1, SPOKEN - 1),
        ),
        (_make_response_change(state="backchannel"), DuplexMismatch("state", 1, SPOKEN)),
        (
            _make_response_change(output_tokens=_make_variant(CHUNK.output_tokens, 4)),
            DuplexMismatch("output_tokens", 1, SPOKEN + 4),
        ),
        (
            _make_response_change(sampled=_make_variant(CHUNK.sampled, 6)),
            DuplexMismatch("sampled", 1, SPOKEN + 6),
        ),
        (
            _make_response_change(output_versions=_make_variant(CHUNK.output_versions, 3)),
            DuplexMismatch("output_versions", 1, SPOKEN + 3),
        ),
        (
            _make_response_change(output_logprobs=_make_variant(CHUNK.output_logprobs, 3)),
            DuplexMismatch("output_logprobs", 1, SPOKEN + 3),
        ),
        (
            _make_response_change(output_logprobs=CHUNK.output_logprobs * 1.0000001),
            DuplexMismatch("output_logprobs", 1, SPOKEN + 1),
        ),
        (
            _make_response_change(
                output_logprobs=torch.tensor([-0.0, -0.5, -1.25, -0.75, -2, -0.25, 0])
            ),
            DuplexMismatch("output_logprobs", 1, SPOKEN),
        ),
        (
            _make_round_change(
                random_numbers=torch.tensor([-0.0, *CHUNK.rounds[1].random_numbers[1:]])
            ),
            DuplexMismatch("random_numbers", 1, SPOKEN + 5),
        ),
        (
            _make_round_change(
                proposal_probabilities=_make_variant(CHUNK.rounds[1].proposal_probabilities, 2)
            ),
            DuplexMismatch("proposal_probabilities", 1, SPOKEN + 7),
        ),
        # Layer 2 of a later token cannot follow from layer 23 of an earlier one.
        (
            replace(
                SESSION,
                routed_experts=_make_variant(_make_variant(ROUTED_EXPERTS, 3, 22, 0), 4, 1, 0),
            ),
            DuplexMismatch("routed_experts", 0, 4, 2),
        ),
        # The last token of the prompt and of chunk 0 is routed in the next prefill, after the
        # audio of that chunk.
        (
            replace(
                SESSION,
                chunks=(replace(SESSION.chunks[0], pcm=CHUNK.pcm), CHUNK),
                routed_experts=_make_variant(ROUTED_EXPERTS, PROMPT - 1, 0, 0),
            ),
            DuplexMismatch("pcm", 0),
        ),
        (
            replace(
                _make_response_change(pcm=_make_variant(CHUNK.pcm, 0)),
                routed_experts=_make_variant(ROUTED_EXPERTS, PROMPT + INPUT + 1, 0, 0),
            ),
            DuplexMismatch("pcm", 1),
        ),
        (
            replace(
                SESSION, routed_experts=_make_variant(ROUTED_EXPERTS, PROMPT + INPUT + 1, 0, 0)
            ),
            DuplexMismatch("routed_experts", 1, PROMPT + INPUT + 1, 1),
        ),
        # The weight version comes before what the weights compute, the system prompt included.
        (
            replace(
                SESSION,
                chunks=(
                    replace(SESSION.chunks[0], output_versions=torch.tensor([5, 4])),
                    CHUNK,
                ),
                routed_experts=_make_variant(ROUTED_EXPERTS, 0, 0, 0),
            ),
            DuplexMismatch("output_versions", 0, PROMPT + INPUT),
        ),
        # A round that accepts no draft emits one token.
        (
            replace(
                SESSION,
                chunks=(
                    replace(SESSION.chunks[0], output_versions=torch.tensor([4, 5])),
                    CHUNK,
                ),
            ),
            DuplexMismatch("output_versions", 0, PROMPT + INPUT + 1),
        ),
        (
            replace(
                SESSION,
                chunks=(replace(_make_silence(), rounds=(_make_round([21, 22, 24], 0),)), CHUNK),
            ),
            DuplexMismatch("draft", 0, PROMPT + INPUT + 3),
        ),
        (
            replace(
                SESSION,
                chunks=(_make_silence(), CHUNK),
                routed_experts=_make_variant(ROUTED_EXPERTS, PROMPT + INPUT, 0, 0),
            ),
            DuplexMismatch("routed_experts", 0, PROMPT + INPUT, 1),
        ),
        (
            replace(
                _make_response_change(output_versions=_make_variant(CHUNK.output_versions, 0)),
                routed_experts=_make_variant(ROUTED_EXPERTS, SPOKEN - 1, 0, 0),
            ),
            DuplexMismatch("output_versions", 1, SPOKEN),
        ),
        (
            _make_response_change(
                output_versions=_make_variant(CHUNK.output_versions, 5),
                rounds=(CHUNK.rounds[0], _make_round([WORDS[4], 31, 32], 1)),
            ),
            DuplexMismatch("output_versions", 1, SPOKEN + 5),
        ),
        # The experts of the prefill come before its output.
        (
            replace(
                _make_response_change(output_tokens=_make_variant(CHUNK.output_tokens, 0)),
                routed_experts=_make_variant(ROUTED_EXPERTS, SPOKEN - 1, 0, 0),
            ),
            DuplexMismatch("routed_experts", 1, SPOKEN - 1, 1),
        ),
        # The state follows from the first token.
        (
            _make_response_change(
                state="backchannel", output_tokens=_make_variant(CHUNK.output_tokens, 0)
            ),
            DuplexMismatch("output_tokens", 1, SPOKEN),
        ),
        # Within a draft the first changed token counts, its identity before its probability.
        (
            _make_round_change(
                draft=_make_variant(CHUNK.rounds[1].draft, 2),
                proposal_probabilities=_make_variant(CHUNK.rounds[1].proposal_probabilities, 1),
            ),
            DuplexMismatch("proposal_probabilities", 1, SPOKEN + 6),
        ),
        (
            _make_round_change(
                draft=_make_variant(CHUNK.rounds[1].draft, 2),
                proposal_probabilities=_make_variant(CHUNK.rounds[1].proposal_probabilities, 2),
            ),
            DuplexMismatch("draft", 1, SPOKEN + 7),
        ),
        # A round drafts, verifies, accepts and then emits. A forced token is known before.
        (
            _make_response_change(
                rounds=OTHER_SPLIT,
                sampled=torch.tensor([False, False, True, True, True, True, False]),
                output_logprobs=torch.tensor([0, 0, -1.25, -0.75, -2, -0.25, 0]),
            ),
            DuplexMismatch("sampled", 1, SPOKEN + 1),
        ),
        (
            replace(
                _make_round_change(draft=_make_variant(CHUNK.rounds[1].draft, 1)),
                routed_experts=_make_variant(ROUTED_EXPERTS, SPOKEN + 4, 0, 0),
            ),
            DuplexMismatch("draft", 1, SPOKEN + 6),
        ),
        (
            replace(
                _make_response_change(rounds=OTHER_SPLIT),
                routed_experts=_make_variant(ROUTED_EXPERTS, SPOKEN + 2, 0, 0),
            ),
            DuplexMismatch("routed_experts", 1, SPOKEN + 2, 1),
        ),
        # After a rejection the token differs too, and the experts of a token that only one side
        # accepted are not compared.
        (
            replace(
                _make_response_change(
                    output_tokens=torch.tensor([RESPONSE, 11, 12, 99, 14, 15, IM_END]),
                    rounds=OTHER_SPLIT,
                ),
                routed_experts=_make_variant(ROUTED_EXPERTS, SPOKEN + 3, 0, 0),
            ),
            DuplexMismatch("accepted", 1, SPOKEN + 1),
        ),
        (_make_response_change(rounds=()), DuplexMismatch("random_numbers", 1, SPOKEN + 1)),
        # An extra chunk starts with its audio.
        (
            _make_session(_make_silence(), _make_response(), _make_silence()),
            DuplexMismatch("pcm", 2),
        ),
        (_make_session(_make_response(), _make_response()), DuplexMismatch("pcm", 0)),
    ],
)
def test_first_difference(actual: DuplexSession, mismatch: DuplexMismatch) -> None:
    """The place of one difference, and of two the one that the other cannot have caused."""
    found = compare_sessions(SESSION, actual)
    assert found == mismatch
    assert json.loads(json.dumps(found)) == list(mismatch)
    assert compare_sessions(actual, SESSION) == mismatch


GREEDY: dict[str, Any] = {
    "proposal_probabilities": torch.empty(0),
    "random_numbers": torch.empty(0),
}


def test_greedy_rounds() -> None:
    first, second = (replace(draft_round, **GREEDY) for draft_round in CHUNK.rounds)
    greedy = _make_response_change(rounds=(first, second))
    other = replace(second, draft=_make_variant(second.draft, 2))
    mismatch = DuplexMismatch("draft", 1, SPOKEN + 7)
    assert compare_sessions(greedy, _make_response_change(rounds=(first, other))) == mismatch


def test_decode_steps() -> None:
    """Without rounds each step routed_experts the last token and emits one."""
    decoded = _make_response_change(rounds=())
    assert compare_sessions(decoded, decoded) is None
    changed = _make_response_change(
        rounds=(), output_logprobs=_make_variant(CHUNK.output_logprobs, 3)
    )
    for token, mismatch in (
        (SPOKEN + 2, DuplexMismatch("routed_experts", 1, SPOKEN + 2, 1)),
        (SPOKEN + 3, DuplexMismatch("output_logprobs", 1, SPOKEN + 3)),
    ):
        routed_experts = _make_variant(ROUTED_EXPERTS, token, 0, 0)
        assert (
            compare_sessions(decoded, replace(changed, routed_experts=routed_experts)) == mismatch
        )


def _make_text(length: int, sampled: bool = False) -> DuplexSession:
    chunk = DuplexChunk(
        pcm=torch.empty(0, dtype=torch.int16),
        input_tokens=torch.arange(length),
        state=None,
        output_tokens=torch.tensor([RESPONSE, WORDS[0], IM_END]),
        output_logprobs=torch.zeros(3),
        output_versions=torch.tensor([4, 4, 4]),
        sampled=torch.tensor([sampled, False, False]),
        rounds=(replace(CHUNK.rounds[0], accepted=1, **GREEDY),),
    )
    routed_experts = torch.zeros(length + 2, 23, 8, dtype=torch.int32)
    return replace(
        SESSION, prompt_tokens=torch.arange(0), chunks=(chunk,), routed_experts=routed_experts
    )


def test_text() -> None:
    text = _make_text(600)
    for other, mismatch in (
        (_make_text(590), DuplexMismatch("input_tokens", 0, 590)),
        (_make_text(600, sampled=True), DuplexMismatch("sampled", 0, 600)),
        (
            replace(
                text,
                routed_experts=_make_variant(
                    _make_variant(text.routed_experts, 35, 22, 0), 520, 0, 0
                ),
            ),
            DuplexMismatch("routed_experts", 0, 520, 1),
        ),
    ):
        assert compare_sessions(text, other) == mismatch
        assert compare_sessions(other, text) == mismatch


def test_prompt() -> None:
    """A session that ended before its first chunk."""
    prompt = _make_session()
    other = replace(prompt, routed_experts=_make_variant(prompt.routed_experts, 1, 22, 7))
    assert compare_sessions(prompt, other) == DuplexMismatch("routed_experts", None, 1, 23)


def test_extra_token() -> None:
    chunk = replace(_make_silence(), rounds=())
    short = _make_session(chunk, chunk)
    longer = replace(
        chunk,
        output_tokens=torch.tensor([SILENCE, IM_END, IM_END]),
        output_logprobs=torch.zeros(3),
        output_versions=torch.tensor([4, 4, 4]),
        sampled=torch.zeros(3, dtype=torch.bool),
    )
    mismatch = DuplexMismatch("output_tokens", 0, PROMPT + INPUT + 2)
    assert compare_sessions(short, _make_session(longer, chunk)) == mismatch
    assert compare_sessions(_make_session(longer, chunk), short) == mismatch
    wider = replace(chunk, input_tokens=torch.arange(INPUT + 1))
    mismatch = DuplexMismatch("input_tokens", 0, PROMPT + INPUT)
    assert compare_sessions(short, _make_session(wider, chunk)) == mismatch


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
    other = replace(SESSION, **changes, prompt_tokens=_make_variant(SESSION.prompt_tokens, 0))
    with pytest.raises(ValueError, match=f"{next(iter(changes))} differs"):
        compare_sessions(SESSION, other)
    with pytest.raises(ValueError, match=f"{next(iter(changes))} differs"):
        compare_sessions(other, SESSION)


def test_save_load(tmp_path) -> None:
    for name, session in (("spoken", SESSION), ("text", _make_text(INPUT))):
        session.save(tmp_path / name)
        assert compare_sessions(session, DuplexSession.load(tmp_path / name)) is None


def test_copies() -> None:
    sampling = {"temperature": 1.0}
    session = replace(SESSION, sampling=sampling)
    sampling["temperature"] = 0.5
    assert session.sampling == {"temperature": 1.0}
    logprobs = torch.tensor([0.0, -1.0], requires_grad=True)
    chunk = replace(_make_silence(), output_logprobs=logprobs, sampled=torch.tensor([False, True]))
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
        (
            {"rounds": (_make_round([11, 12, 21], 3), _make_round([15, 21, 22], 1))},
            "draft of round 0",
        ),
        ({"rounds": (_make_round(WORDS[:3], 3),)}, "the rounds emit 5 tokens"),
    ],
)
def test_inconsistent_chunk(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_make_response(), **changes)


@pytest.mark.parametrize(
    "record, name",
    [
        (SESSION, "prompt_tokens"),
        (SESSION, "routed_experts"),
        *((CHUNK, name) for name in ("pcm", "input_tokens", "output_tokens", "output_logprobs")),
        *((CHUNK, name) for name in ("output_versions", "sampled")),
        *((CHUNK.rounds[0], name) for name in ("draft", "proposal_probabilities")),
        (CHUNK.rounds[0], "random_numbers"),
    ],
)
def test_wrong_tensors(record: Any, name: str) -> None:
    tensor = getattr(record, name)
    for wrong in (tensor.to(torch.float64), tensor[None]):
        with pytest.raises(ValueError, match=f"{name} must be"):
            replace(record, **{name: wrong})


@pytest.mark.parametrize("state", ["listen", "silence", "response", "backchannel", "invalid"])
def test_states(state: str) -> None:
    assert replace(CHUNK, state=state).state == state


def test_wrong_lengths() -> None:
    with pytest.raises(ValueError, match="routed_experts must be"):
        replace(SESSION, routed_experts=ROUTED_EXPERTS[:-1])
    with pytest.raises(ValueError, match="random_numbers must be"):
        replace(CHUNK.rounds[0], random_numbers=torch.zeros(6))
    with pytest.raises(ValueError, match="proposal_probabilities must be"):
        replace(CHUNK.rounds[0], random_numbers=torch.empty(0))
    with pytest.raises(ValueError, match="proposal_probabilities must be"):
        replace(CHUNK.rounds[0], proposal_probabilities=torch.zeros(2))


@pytest.mark.parametrize("dtype, device", [(torch.bfloat16, "cpu"), (torch.float64, "meta")])
def test_import_defaults(dtype: torch.dtype, device: str) -> None:
    """An engine may import the module while it builds its model."""
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            runpy.run_path(duplex_record.__file__)
    finally:
        torch.set_default_dtype(default)
