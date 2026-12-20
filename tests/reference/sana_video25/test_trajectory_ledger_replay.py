# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 20 tests on synthetic fixtures with a stub denoiser. No network, no GPU."""

import pytest
import torch

from rl_engine.reference.sana_video25 import trajectory_ledger_replay as ref
from rl_engine.reference.sana_video25.base_schedule_rng import initial_noise

pytestmark = pytest.mark.unit
STEPS = 5
HEADER = {"checkpoint": "base@fixture", "steps": STEPS, "eta": 0.5}
ALL_CALLS = [(0, False), (0, True), (1, False), (2, False), (3, False), (3, True), (4, False)]


class Stub:
    """Denoiser with power-of-two coefficients; ``calls`` lists ``(step, null)`` in call order."""

    def __init__(self, scale=0.5):
        self.scale, self.calls = scale, []

    def __call__(self, video, audio, sigma_v, sigma_a, step, null):
        self.calls.append((step, null))
        k = self.scale * (0.25 if null else 1.0)
        v = k * video - 0.25 * video.flip(-1) + 0.125 * sigma_v.view(-1, 1, 1, 1, 1)
        return v, k * audio.roll(1, dims=1) + 0.25 * sigma_a.view(-1, 1, 1)


def make_guide(*steps):
    def guide(step, sigma_v, sigma_a, conditional, call_null):
        if step not in steps:
            return conditional
        # In place, as a real guide may: 2 * conditional - null, written into the null video.
        return call_null()[0].mul_(-1.0).add_(conditional[0], alpha=2.0), conditional[1]

    return guide


GUIDE = make_guide(0, 3)


@pytest.fixture
def ledger():
    video, audio = initial_noise((2, 2, 1, 2, 2), (2, 3, 2), 7)
    return ref.record(Stub(), video, audio, 7, guide=GUIDE, **HEADER)


def expect_reject(ledger, message, calls=0, stub=None, guide=GUIDE, **header):
    """Replay must raise ``message`` after exactly the first ``calls`` denoiser calls."""
    stub = stub or Stub()
    with pytest.raises(ValueError, match=message):
        ref.replay(stub, ledger, guide=guide, **HEADER | header)
    assert stub.calls == ALL_CALLS[:calls]


def test_ledger_layout(ledger):
    assert (HEADER | {"version": 1, "shifts": (12.0, 3.0)}).items() <= ledger.items()
    assert [r["null"] is not None for r in ledger["records"]] == [True, False, False, True, False]
    assert [d[:2] for d in ledger["draws"]] == [
        (i, s) for i in range(STEPS - 1) for s in ("video", "audio")
    ]


def test_replay_matches(ledger):
    stub = Stub()
    video, audio = ref.replay(stub, ledger, guide=GUIDE, **HEADER)
    assert torch.equal(video, ledger["final"][0]) and torch.equal(audio, ledger["final"][1])
    assert stub.calls == ALL_CALLS


def test_record_copies(ledger):
    # The guide overwrites the null video with the guided one, so a ledger that stored
    # references would hold the guided value twice.
    first = ledger["records"][0]
    assert torch.equal(first["guided"][0], 2.0 * first["conditional"][0] - first["null"][0])
    assert not torch.equal(first["guided"][0], first["null"][0])


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d.pop(2), r"draw 2: expected \(1, 'video'\), found \(1, 'audio'\)"),
        (lambda d: d.pop(), r"draw 7: expected \(3, 'audio'\), found nothing"),
        (lambda d: d.append(d[-1]), r"draw 8: expected nothing, found \(3, 'audio'\)"),
        # RFC ablation A02: video and audio swapped within one update.
        (lambda d: d.insert(4, d.pop(5)), r"draw 4: expected \(2, 'video'\), found \(2, 'audio'\)"),
    ],
    ids=["missing", "short", "surplus", "swapped"],
)
def test_draw_order(ledger, edit, message):
    edit(ledger["draws"])
    expect_reject(ledger, message)


@pytest.mark.parametrize(
    ("edit", "expect", "message"),
    [
        ({}, {"checkpoint": "other"}, "ledger checkpoint is 'base@fixture', not 'other'"),
        ({}, {"steps": STEPS + 1}, "ledger steps is 5, not 6"),
        ({}, {"eta": 0.5000001}, "ledger eta is 0.5, not 0.5000001"),
        ({"version": 2}, {}, "ledger version is 2, not 1"),
        ({"shifts": (12.0, 4.0)}, {}, "ledger shifts is"),
    ],
    ids=["checkpoint", "steps", "eta", "version", "shifts"],
)
def test_header_mismatch(ledger, edit, expect, message):
    expect_reject(ledger | edit, message, **expect)


def test_guidance_flag(ledger):
    expect_reject(ledger, "step 3: guidance flag", 5, guide=make_guide(0))  # call missing
    # A null call the ledger does not have is refused before it reaches the denoiser.
    expect_reject(ledger, "step 1: guidance flag", 3, guide=make_guide(0, 1, 3))


def test_denoiser_change(ledger):
    expect_reject(ledger, "step 0: video conditional", 1, stub=Stub(1.0))


@pytest.mark.parametrize(
    ("tensor", "message", "calls"),
    [
        # Changed latents are caught before the denoiser call of their step.
        (lambda x: x["records"][2]["latents"][1], "step 2: audio latents", 3),
        (lambda x: x["records"][1]["conditional"][0], "step 1: video conditional", 3),
        (lambda x: x["records"][3]["null"][1], "step 3: audio null", 6),
        (lambda x: x["records"][3]["guided"][0], "step 3: video guided", 6),
        (lambda x: x["draws"][3][2], "step 2: audio latents", 3),  # the audio noise of step 1
        (lambda x: x["final"][1], "after the last step: audio latents", 7),
    ],
    ids=["latents", "conditional", "null", "guided", "noise", "final"],
)
def test_tensor_change(ledger, tensor, message, calls):
    tensor(ledger).view(-1)[0] += 1.0
    expect_reject(ledger, message, calls)


@pytest.mark.parametrize("other", [torch.float32, torch.int32], ids=["signed_zero", "dtype"])
def test_byte_compare(other):
    zero = torch.zeros(1, dtype=torch.float32)
    other = -torch.zeros(1, dtype=other)  # -0.0 has equal value, int32 0 has equal bytes
    with pytest.raises(ValueError, match="here: video x differs"):
        ref._match("here", "x", (zero, zero), (other, zero))
