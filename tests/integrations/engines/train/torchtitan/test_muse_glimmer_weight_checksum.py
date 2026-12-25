# SPDX-License-Identifier: Apache-2.0
"""The one-pass item-27 weight checksum equals its four-pass definition, bit for bit."""

import pytest
import torch

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.weight_checksum import (
    weight_sums,
    weight_sums_reference,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton kernel)")


def _named(shapes, seed=0, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i, shape in enumerate(shapes):
        bits = torch.randint(-(2**15), 2**15, shape, generator=g, dtype=torch.int32).to(torch.int16)
        out.append((f"t{i}", bits.view(torch.bfloat16).to(device)))
    return out


@cuda
def test_equals_reference_layer_shapes():
    # a Muse layer's mix: norm vectors, thin and wide projections, sizes off the block multiple
    named = _named([(6656,), (6656,), (4096, 6656), (256, 6656), (256, 6656), (32, 6656), (6656, 4096),
                    (19968, 128), (128, 19968), (3, 4098), (2,)])
    got, ref = weight_sums(named), weight_sums_reference(named)
    assert got.dtype == ref.dtype == torch.int64
    assert torch.equal(got, ref)


@cuda
def test_extreme_words():
    t = torch.tensor([-(2**15), 2**15 - 1, -1, 0, 1, -(2**15), -(2**15), -(2**15)], dtype=torch.int16)
    named = [("x", t.repeat(100003 * 2).view(torch.bfloat16).cuda())]
    assert torch.equal(weight_sums(named), weight_sums_reference(named))


@cuda
def test_single_bit_flip_detected():
    named = _named([(512, 6656), (6656,)], seed=3)
    before = weight_sums(named)
    w = named[0][1]
    w.view(torch.int16).view(-1)[123457] ^= 1
    after = weight_sums(named)
    assert not torch.equal(before, after)
    assert torch.equal(after, weight_sums_reference(named))


def test_ineligible_inputs_use_the_definition():
    # CPU and odd element counts take the reference path (same values by construction)
    named = _named([(7,), (4, 6)], device="cpu")
    assert torch.equal(weight_sums(named), weight_sums_reference(named))
