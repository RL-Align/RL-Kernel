# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 23 tests against values NVIDIA's pinned training step produced when executed as-is on CPU
(``make_objective_fixture.py``). No network, no Sana checkout, no media codec, no GPU."""

import json

import pytest

from rl_engine.reference.sana_video25 import latent_flow_objective as ref
from tests.reference.sana_video25.make_objective_fixture import (
    BLOBS,
    CASES,
    COMMIT,
    FIXTURE,
    describe,
    sealed_case,
)

pytestmark = pytest.mark.unit
FX = json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_source():
    assert FX["upstream"] == {"commit": COMMIT, "blobs": BLOBS}


@pytest.mark.parametrize("k", range(len(CASES)), ids=["kept", "one of two dropped"])
def test_training_step_parity(k):
    (inputs, preds), case = sealed_case(k), FX["cases"][k]
    assert [describe(t) for t in ref.denoiser_inputs(**inputs)] == case["denoiser_inputs"]
    latents = [inputs[name] for name in ("video", "audio", "noise_v", "noise_a")]
    losses = ref.flow_loss(*preds, *latents)
    losses[2].backward()
    assert [describe(loss) for loss in losses] == case["losses"]
    assert [describe(p.grad) for p in preds] == case["gradients"]
