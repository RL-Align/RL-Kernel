# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 20 tests for the ledger order check. No network, no GPU."""

import pytest

from rl_engine.reference.sana_video25 import trajectory_ledger_replay as ref

pytestmark = pytest.mark.unit
# Video then audio at each nonterminal update, as in the pinned sampler.
ORDER = [(step, stream) for step in range(3) for stream in ("video", "audio")]


def test_order_accepted():
    ref.check_order(iter(ORDER), ORDER)


@pytest.mark.parametrize(
    ("found", "message"),
    [
        (ORDER[:3] + ORDER[4:], r"draw 3: expected \(1, 'audio'\), found \(2, 'video'\)"),
        (ORDER[:-1], r"draw 5: expected \(2, 'audio'\), found nothing"),
        (ORDER + [(3, "video")], r"draw 6: expected nothing, found \(3, 'video'\)"),
        (ORDER + [None], r"draw 6: expected nothing, found None"),
        # RFC ablation A02: video and audio swapped within one update.
        (ORDER[:2] + [ORDER[3], ORDER[2]] + ORDER[4:], r"draw 2: expected \(1, 'video'\)"),
    ],
    ids=["missing", "short", "surplus", "surplus_none", "swapped"],
)
def test_first_bad_record(found, message):
    with pytest.raises(ValueError, match=message):
        ref.check_order(found, ORDER)
