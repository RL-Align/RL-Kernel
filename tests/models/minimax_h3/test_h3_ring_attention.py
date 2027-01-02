# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #420 ``cp_full_attention`` (ring): every rank equals the unsharded H3 attention bitwise.

The multi-process cases run the ring on real NCCL groups and compare each rank's rows of the
output and of dQ / dK / dV with the unsharded op computed in the same process. They need the
strict H3 CUDA extension (``RL_KERNEL_H3_STRICT=1`` build) and one GPU per rank.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from tests.models.minimax_h3._grid import (
    check_block_on_grid,
    check_equal_to_unsharded,
    compare_with_unsharded,
    gpus,
    needs_gpu,
    strict_extension,
    world,
)


def _ring_target(collective, dummy, *, length, heads, chunk_rows, mode):
    """One rank of the ring / Ulysses check against the unsharded attention."""
    from rl_engine.backends.cuda.model_specific.minimax_h3 import ring_attention as ring

    del collective, dummy

    def local(q, k, v):
        return ring.local_attention(q, k, v, chunk_rows)

    def sharded(q, k, v, shard, group):
        if mode == "ring":
            return ring.ring_attention(q, k, v, shard, group, chunk_rows)
        # Ulysses, for the layouts it can express
        return par.ulysses_attention(q, k, v, local, shard, group)

    return compare_with_unsharded(local, sharded, length=length, heads=heads)


def _check_ring(cp, *, length, heads, chunk_rows=128, mode="ring"):
    strict_extension()
    check_equal_to_unsharded(
        world(cp, _ring_target, length=length, heads=heads, chunk_rows=chunk_rows, mode=mode)
    )


@needs_gpu
class TestSharding:
    def test_ring_validates_its_inputs(self):
        """Refuses non-BF16 inputs, wrong local rows, unequal shapes and a bad ``chunk_rows``."""
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ring_attention as ring

        shard = par.SeqShard(4, 1, 0)
        q = torch.zeros(1, 4, 7, 128, dtype=torch.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="BF16"):
            ring.ring_attention(q.float(), q.float(), q.float(), shard)
        with pytest.raises(ValueError, match="local rows"):
            ring.ring_attention(q, q, q, par.SeqShard(5, 1, 0))
        with pytest.raises(ValueError, match="equal"):
            ring.ring_attention(q, q[:, :, :3], q, shard)
        with pytest.raises(ValueError, match="chunk_rows"):
            ring.ring_attention(q, q, q, shard, chunk_rows=0)


@needs_gpu
@pytest.mark.parametrize("cp", [2, 3, 4, 5, 8])
@pytest.mark.parametrize("length", [1, 2, 7, 130, 261])
def test_ring_equals_unsharded_attention(cp, length):
    """Ring attention on ``cp`` ranks equals the unsharded op bitwise."""
    if torch.cuda.device_count() < cp:
        pytest.skip(f"needs {cp} GPUs")
    _check_ring(cp, length=length, heads=7)


@needs_gpu
@gpus(3)
@pytest.mark.parametrize("chunk_rows", [1, 5, 33])
def test_ring_is_independent_of_the_chunk_boundaries(chunk_rows):
    """Shard edges rarely fall on chunk edges; the dK/dV chain must not care."""

    _check_ring(3, length=130, heads=7, chunk_rows=chunk_rows)


@needs_gpu
@gpus(2)
def test_ring_handles_the_full_head_count_and_a_rank_with_no_rows():
    _check_ring(2, length=1, heads=56)


@needs_gpu
@gpus(2)
def test_ring_and_ulysses_agree_where_ulysses_applies():
    """Where Ulysses applies, ring and Ulysses both equal the unsharded op."""
    for mode in ("ring", "ulysses"):
        _check_ring(2, length=261, heads=14, mode=mode)


@needs_gpu
@gpus(3)
def test_ulysses_cannot_express_cp3_but_the_ring_can():
    """56 heads (and 7 per TP8 rank) do not split over 3: only the ring covers CP3."""
    strict_extension()  # the unsharded reference runs the H3 kernels before Ulysses refuses
    with pytest.raises(Exception, match="heads"):
        world(3, _ring_target, length=9, heads=7, chunk_rows=128, mode="ulysses")


# --- The whole block (block 0) with the H3 attention kernels and a ring or Ulysses CP -------------


BLOCK_GRIDS = [
    pytest.param(1, 2, False, "ring", 261, id="cp2_ring_len261", marks=gpus(2)),
    pytest.param(1, 3, False, "ring", 261, id="cp3_ring_len261", marks=gpus(3)),
    pytest.param(1, 4, False, "ring", 263, id="cp4_ring_len263", marks=gpus(4)),
    pytest.param(2, 2, False, "ring", 261, id="tp2_cp2_ring", marks=gpus(4)),
    pytest.param(2, 2, True, "ring", 0, id="tp2_cp2_sp_ring", marks=gpus(4)),
    pytest.param(1, 2, False, "ulysses", 261, id="cp2_ulysses_h3", marks=gpus(2)),
    pytest.param(2, 3, False, "ring", 261, id="tp2_cp3_ring", marks=gpus(6)),
    pytest.param(4, 2, False, "ring", 0, id="tp4_cp2_ring", marks=gpus(8)),
    pytest.param(4, 2, True, "ring", 0, id="tp4_cp2_sp_ring", marks=gpus(8)),
    pytest.param(1, 7, False, "ring", 261, id="cp7_ring", marks=gpus(7)),
]


@needs_gpu
@pytest.mark.parametrize(("tp", "cp", "sp", "mode", "length"), BLOCK_GRIDS)
def test_block_with_h3_attention_equals_single_gpu_bitwise(tp, cp, sp, mode, length):
    """A block on TP / CP / SP with the H3 attention equals the single-GPU block bitwise."""
    pytest.importorskip("triton")
    strict_extension()
    from rl_engine.validation.models.h3_weights import load_h3_block_weights

    check_block_on_grid(
        tp,
        cp,
        load_h3_block_weights("cuda"),
        sp=sp,
        seq_len=length,
        attention="h3_full",
        cp_mode=mode,
    )
