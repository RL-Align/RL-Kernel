# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests of the logprob comparison by logical token (RFC #1388 row 06)."""

import json

import pytest
import torch

from rl_engine.validation.common.token_logprob_oracle import Policy, ScoredTokens, compare_scores

NAN = float("nan")


def make_part(sample, sequence, start, scores, dtype, mask=None):
    tokens = [100 * sample + 10 * sequence + start + index for index in range(len(scores))]
    policy = Policy("a546af7b", "v0", 1.0, "none")
    scores = torch.tensor(scores, dtype=dtype)
    return ScoredTokens(
        sample, sequence, start, tokens, mask or [True] * len(tokens), policy, scores
    )


def make_sides(dtype=torch.float32):
    """Six tokens on both sides, five of which count. The actor scored them in other parts."""
    rollout = [
        make_part(1, 0, 4, [-0.4, NAN], dtype, [True, False]),
        make_part(0, 0, 5, [-0.1, -0.2, 0.0], dtype),
        make_part(1, 1, 4, [0.0], dtype),
    ]
    actor = [
        make_part(1, 1, 4, [0.0], dtype),
        make_part(0, 0, 7, [0.0], dtype),
        make_part(1, 0, 4, [-0.4, 0.0], dtype, [True, False]),
        make_part(0, 0, 5, [-0.1, -0.2], dtype),
    ]
    return rollout, actor


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_reordered_parts(dtype):
    rollout, actor = make_sides(dtype)
    actor[0].scores.requires_grad_()
    assert compare_scores(rollout, actor, 5) == dict(
        status="PASS",
        expected_tokens=5,
        compared_tokens=5,
        mismatch_count=0,
        mean_abs_diff=0.0,
        max_abs_diff=0.0,
        finite=True,
        first_difference=None,
    )


@pytest.mark.parametrize(
    ("dtype", "byte", "bits"),
    [
        (torch.float32, 4, ("0xbe4ccccd", "0xbe4ccccc")),
        (torch.bfloat16, 3, ("0xbe4d", "0xbf4d")),  # their difference is no BF16 number
        (torch.float64, 9, ("0xbfc999999999999a", "0xbfc999999999989a")),
        (torch.float8_e4m3fn, 1, ("0xa5", "0xa4")),
    ],
)
def test_one_bit(dtype, byte, bits):
    rollout, actor = make_sides(dtype)
    actor[3].scores.view(torch.uint8)[byte] ^= 1
    left, right = rollout[1].scores[1].item(), actor[3].scores[1].item()
    report = compare_scores(rollout, actor, 5)
    json.dumps(report)  # no tensor inside
    assert (report["status"], report["mismatch_count"]) == ("FAIL", 1)
    assert report["max_abs_diff"] == abs(left - right) == 5 * report["mean_abs_diff"]
    assert report["first_difference"] == dict(
        token_index=1,
        left=left,
        right=right,
        left_bits=bits[0],
        right_bits=bits[1],
        sample=0,
        sequence=0,
        position=6,
        token=6,
    )


@pytest.mark.parametrize(
    ("dtype", "bits"), [(torch.float32, "0x00000000"), (torch.bfloat16, "0x0000")]
)
def test_signed_zeros(dtype, bits):
    rollout, actor = make_sides(dtype)
    for part in actor[:2]:
        part.scores.neg_()
    report = compare_scores(rollout, actor, 5)
    assert (report["mismatch_count"], report["max_abs_diff"]) == (2, 0.0)
    first = report["first_difference"]
    assert (first["sample"], first["position"], first["left_bits"]) == (0, 7, bits)


def test_rejected_rows():
    rollout, actor = make_sides()
    last, part, other, first = actor
    policy = part.policy
    for changed, message in (
        (first, r"\(0, 0, 5\) is scored twice"),
        (part._replace(start=8, tokens=[8]), r"\(0, 0, 7\): .* and None"),
        (part._replace(start=4, tokens=[4]), r"\(0, 0, 4\): None and "),
        (part._replace(tokens=[8]), r"\(0, 0, 7\): \(7, .* and \(8, "),
        (part._replace(mask=[False]), r"\(0, 0, 7\): .*True.*False"),
        (part._replace(scores=part.scores.double()), r"\(0, 0, 7\): .*float32.*float64"),
        (part._replace(policy=policy._replace(base="4c1d")), r"\(0, 0, 7\): .*a546af7b.*4c1d"),
        (part._replace(policy=policy._replace(temperature=0.6)), r"\(0, 0, 7\): .*1.0.*0.6"),
        (part._replace(policy=policy._replace(processing="top_p")), r"\(0, 0, 7\): .*none.*top_p"),
    ):
        with pytest.raises(ValueError, match="sample, sequence, position " + message):
            compare_scores(rollout, [last, changed, other, first], 5)
    stale = [part._replace(policy=policy._replace(adapter="v1")) for part in actor]
    with pytest.raises(ValueError, match=r"position \(0, 0, 5\): .*v0.*v1"):  # the first of all
        compare_scores(rollout, stale, 5)


def test_token_count():
    rollout, actor = make_sides()
    for sides, expected, message in (
        ((rollout[::2], actor[::2]), 5, "2 tokens count, 5 were expected"),
        ((rollout[:1], actor[2:3]), 0, "1 tokens count, 0 "),
        (([actor[1]._replace(mask=[False])],) * 2, 0, "0 tokens count, 0 were expected"),
        (([actor[1]._replace(scores=torch.zeros(2))],) * 2, 1, "argument 3 is longer"),
    ):
        with pytest.raises(ValueError, match=message):
            compare_scores(*sides, expected)


@pytest.mark.parametrize(
    ("dtype", "message"),
    [
        (torch.float32, "logprob at logical token 1"),  # the message of compare_fp32_bytes
        (torch.bfloat16, "nonfinite response logprob"),
    ],
)
@pytest.mark.parametrize("value", [NAN, float("-inf")])
def test_nonfinite_score(dtype, message, value):
    part = [make_part(0, 0, 5, [-0.1, value], dtype)]
    with pytest.raises(ValueError, match=message):
        compare_scores(part, part, 2)
