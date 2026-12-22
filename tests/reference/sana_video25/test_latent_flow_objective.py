# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 23 tests against values that NVIDIA's pinned training step produced on CPU
(``make_objective_fixture.py``). No network, no Sana checkout, no media codec, no GPU."""

import json

import pytest

from rl_engine.reference.sana_video25 import latent_flow_objective as ref
from tests.reference.sana_video25 import make_objective_fixture as gen

pytestmark = pytest.mark.unit
FX = json.loads(gen.FIXTURE.read_text(encoding="utf-8"))


def test_fixture_source():
    assert FX["upstream"] == {"commit": gen.COMMIT, "blobs": gen.BLOBS}


@pytest.mark.parametrize("k", range(len(gen.CASES)), ids=["kept", "one of two dropped"])
def test_training_step_parity(k):
    (latents, cond, preds), case = gen.sealed_case(k), FX["cases"][k]
    assert gen.describe(ref.denoiser_inputs(**latents, **cond)) == case["denoiser_inputs"]
    losses = ref.flow_loss(*preds, **latents)
    losses[2].backward()
    assert gen.describe(losses) == case["losses"]
    assert gen.describe(p.grad for p in preds) == case["gradients"]
