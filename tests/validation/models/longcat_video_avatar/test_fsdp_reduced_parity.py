# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.validation.models.longcat_video_avatar.fsdp_reduced_parity import (
    SAMPLES,
    check_assignment,
    compare,
    digest,
    fixture,
    step,
)


def test_rank_map():
    check_assignment([(0, 2), (1, 3)], 2)
    with pytest.raises(ValueError, match="sample-to-rank"):
        check_assignment([(1, 3), (0, 2)], 2)


@torch.random.fork_rng(devices=[])
def test_synthetic_update():
    samples = fixture("cpu")
    reference = step(samples, SAMPLES)
    assert digest(reference) == digest(step(samples, SAMPLES))
    assert reference["norm"] > 1
    clipped = [v.flatten() for k, v in reference.items() if k.startswith("clipped/")]
    torch.testing.assert_close(torch.cat(clipped).norm(), torch.tensor(1.0))
    compare(reference, reference)
    incomplete = {k: v for k, v in reference.items() if k != "grad/1.b"}
    with pytest.raises(ValueError, match="missing"):
        compare(incomplete, incomplete)

    # The gradient gate must catch corrupt sample use even if the declared map was right.
    for ids in ((0, 1, 2, 2), (0, 1, 2)):
        with pytest.raises(AssertionError, match="grad/"):
            compare(step(samples, ids), reference)

    for key in ("grad/0.a", "clipped/0.b", "norm", "update/1.b"):
        with pytest.raises(AssertionError, match=key):
            compare(reference | {key: reference[key] * 2}, reference)
