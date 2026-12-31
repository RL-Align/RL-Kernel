# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 50 ablation: chunk length and denoising-step table (CPU, tiny fixtures)."""

from __future__ import annotations

import torch

from benchmarks.vidu_s3 import _ablation as A
from benchmarks.vidu_s3 import _ablation_stream as AS
from benchmarks.vidu_s3 import abl_chunk_and_steps as C
from rl_engine.models.vidu_s3 import streaming as S


def test_tables_are_valid_and_uniform_helper():
    assert C.uniform(4) == (0.0, 0.25, 0.5, 0.75, 1.0)
    for name, table in C.TABLES.items():
        AS.make_cfg("avatar-pro", 2, timesteps=table)  # validated by check_supported
    assert len(C.AVATAR_3) - 1 == 3 and len(C.EDITING_2) - 1 == 2


def test_inputs_are_chunking_independent():
    cfg = AS.make_cfg("avatar-pro", 2)
    a = AS.make_inputs(cfg, body_frames=6, chunk=3, seed=1)
    b = AS.make_inputs(cfg, body_frames=6, chunk=1, seed=1)
    assert torch.equal(a.noise, b.noise) and torch.equal(a.inputs.head, b.inputs.head)
    assert torch.equal(torch.cat(a.inputs.audio), torch.cat(b.inputs.audio))
    assert a.inputs.num_chunks == 3 and b.inputs.num_chunks == 7


def _stream(table, chunk=3, frames=6, variant="avatar-pro"):
    sink, cache = AS.geometry_for_chunk(chunk)
    cfg = AS.make_cfg(variant, 2, sink=sink, cache=cache, chunk=chunk, timesteps=table)
    fx = S.random_fixture(cfg, seed=2)
    return AS.stream(
        fx, AS.make_inputs(cfg, body_frames=frames, chunk=chunk, seed=1), kv_mode="released"
    )


def test_first_evaluation_velocity_is_table_independent_and_noise_is_shared():
    ref = _stream(C.AVATAR_3)
    for table in (C.EDITING_2, (0.0, 1.0)):
        got = _stream(table)
        # chunk 1 starts from the same head KV (t=0) and the same noise at t=1
        assert torch.equal(AS.first_velocity(got, 1), AS.first_velocity(ref, 1))
        assert got.ledger.noise == ref.ledger.noise
        assert not torch.equal(got.latents[1], ref.latents[1])


def test_more_steps_move_toward_the_fine_table():
    fine = _stream(C.uniform(8))
    errs = {n: A.rel_l2(_stream(C.uniform(n)).latents[1], fine.latents[1]) for n in (1, 2, 4)}
    assert errs[4] < errs[2] < errs[1]


def test_chunk_length_arm_geometry_and_determinism():
    a, b = _stream(None, chunk=1, frames=6), _stream(None, chunk=1, frames=6)
    assert A.rel_l2(a.body_latent(), b.body_latent()) == 0
    assert len(a.latents) == 7 and len(_stream(None, chunk=3, frames=6).latents) == 3
