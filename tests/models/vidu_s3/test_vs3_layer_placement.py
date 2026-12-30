# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 54: per-layer device placement of the Pro streaming fixture (CPU plumbing)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S


def _pair(layers: int = 2):
    cfg = S.tiny_config("avatar-pro", layers)
    base = S.random_fixture(cfg, seed=4, device="cpu")
    blocks = [dict(w) for w in base.blocks]
    placed = S.build_fixture(
        cfg,
        blocks,
        base.globals,
        layer_ids=base.layer_ids,
        device="cpu",
        layer_devices=["cpu"] * layers,
    )
    return base, placed


def test_placement_records_one_device_per_block():
    base, placed = _pair(3)
    assert base.layer_devices is None
    assert placed.layer_devices == (torch.device("cpu"),) * 3
    assert placed.trainable().layer_devices == placed.layer_devices


def test_wrong_number_of_devices_is_refused():
    cfg = S.tiny_config("avatar-pro", 2)
    base = S.random_fixture(cfg, seed=4, device="cpu")
    with pytest.raises(ValueError, match="layer devices"):
        S.build_fixture(
            cfg, list(base.blocks), base.globals, layer_ids=base.layer_ids, layer_devices=["cpu"]
        )


def test_placed_fixture_rollout_and_replay_equal_the_unplaced_one_bitwise():
    base, placed = _pair(2)
    inputs = S.random_inputs(base.cfg, chunks=3, grid=(2, 3), seed=6, device="cpu")
    with S.deterministic_algorithms():
        ro_a = S.rollout(base, inputs, keep=True)
        ro_b = S.rollout(placed, inputs, keep=True)
        rp_b = S.replay(placed.trainable(), inputs, ro_b.trace, (1, 2), keep=True)
    assert all(torch.equal(a, b) for a, b in zip(ro_a.latents, ro_b.latents))
    assert ro_a.ledger.entries == ro_b.ledger.entries and ro_a.ledger.entries
    assert ro_a.ledger.noise == ro_b.ledger.noise
    assert S.parity_report(ro_b.ledger, rp_b.ledger, (1, 2))["pass"]
