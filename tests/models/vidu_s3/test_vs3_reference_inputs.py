# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Input contracts of the Vidu S3 golden block: reference ids and modulation-table devices."""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.vidu_s3.block import (
    avatar_positions,
    modulation_tables,
    random_block_weights,
)

from .test_vs3_reference import tiny

BF = torch.bfloat16
POS = dict(frames=1, grid=(2, 3), past_frames=0, past_audio=0, audio_tokens=4)


def _tables(cfg, w):
    g = torch.Generator().manual_seed(9)
    emb = tuple(torch.randn(1, cfg.hidden_size, generator=g).to(BF) for _ in range(3))
    return modulation_tables(cfg, w, emb, last=False)


def test_avatar_positions_refuses_more_references_than_r_embed_rows():
    cfg = tiny("avatar-pro")  # r_embed has 8 rows; row 0 is the identity
    pos = avatar_positions(cfg, reference_grids=((1, 1, 1),) * 7, **POS)
    assert int(pos.reference_ids.max()) == 7
    with pytest.raises(ValueError, match="r_embed has 8 rows"):
        avatar_positions(cfg, reference_grids=((1, 1, 1),) * 8, **POS)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_modulation_tables_accept_device_weights_and_build_on_cpu():
    cfg = tiny("avatar-pro")
    w = random_block_weights(cfg, 0, seed=4)
    ref = _tables(cfg, w)
    got = _tables(cfg, {k: v.cuda() for k, v in w.items()})
    assert all(t.device.type == "cpu" for t in got.values())
    assert all(torch.equal(got[k], ref[k]) for k in ref)
