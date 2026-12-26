# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Group-relative advantages: native, distributed and Triton agree to the bit.

``NativeGRPOLossOp.group_advantages`` and the distributed reference both run
``group_advantages_fixed_order``, and the Triton group kernel spells out the same IEEE operations.
These tests compare raw bits (``torch.equal``), not tolerances, across group sizes and ragged
groups, pin the exact-zero and shared-offset cases, check the result against an independent numpy
float32 model of the documented sequence, and include a negative control showing that a
differently ordered sum does change the bits, so the equality checks are not vacuous. Only the
last test needs Triton and a CUDA device; the rest run anywhere.
"""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_engine.contracts.operators.loss import AdvantageNormalizer, AdvantageSpec, ObjectiveSpec
from rl_engine.reference.loss.distributed_grpo_loss import _group_advantages
from rl_engine.reference.loss.group_advantages import (
    adjacent_pair_sum,
    group_advantages_fixed_order,
    sqrt_rn,
)
from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp

_STD = AdvantageNormalizer.MEAN_STD_POPULATION
_MEAN_ONLY = AdvantageNormalizer.MEAN_ONLY
_SIZES = (2, 3, 5, 8, 9, 31, 32, 33, 100, 1024)


def _distributed(rewards, bounds, normalizer=_STD, std_eps=1e-6):
    """The distributed reference's advantages, through its own entry point."""

    objective = ObjectiveSpec(advantage=AdvantageSpec(normalizer=normalizer, std_eps=std_eps))
    sharding = SimpleNamespace(group_boundaries=tuple(bounds))
    return _group_advantages(rewards, SimpleNamespace(objective=objective, sharding=sharding))


def _rewards(count, seed, *, scale=1.0, offset=0.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, generator=generator) * scale + offset


@pytest.mark.parametrize("size", _SIZES)
@pytest.mark.parametrize("offset", [0.0, 1000.0])
def test_native_and_distributed_agree_to_the_bit(size, offset):
    num_groups = 4
    bounds = [group * size for group in range(num_groups + 1)]
    for seed in range(5):
        rewards = _rewards(num_groups * size, seed, scale=3.0, offset=offset)
        native = NativeGRPOLossOp().group_advantages(rewards, group_boundaries=bounds)
        assert torch.equal(native, _distributed(rewards, bounds))


@pytest.mark.parametrize("seed", range(8))
def test_ragged_groups_agree_to_the_bit(seed):
    generator = torch.Generator().manual_seed(100 + seed)
    sizes = torch.randint(1, 60, (9,), generator=generator).tolist()
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    rewards = _rewards(bounds[-1], seed, scale=2.0, offset=50.0 * (seed % 2))
    native = NativeGRPOLossOp().group_advantages(rewards, group_boundaries=bounds)
    assert torch.equal(native, _distributed(rewards, bounds))


def test_uniform_spec_and_explicit_boundaries_agree_to_the_bit():
    rewards = _rewards(48, seed=3, scale=5.0)
    op = NativeGRPOLossOp()
    by_size = op.group_advantages(rewards, samples_per_prompt=8)
    by_bounds = op.group_advantages(rewards, group_boundaries=list(range(0, 49, 8)))
    assert torch.equal(by_size, by_bounds)


@pytest.mark.parametrize("bounds", [[1, 3, 5], [-1, 1, 3]])
def test_native_rejects_shifted_group_boundaries(bounds):
    # Both groups have the right size, but the offsets do not cover the rewards.
    with pytest.raises(ValueError, match="group_boundaries must start at 0"):
        NativeGRPOLossOp().group_advantages(torch.arange(4.0), group_boundaries=bounds)


def test_native_rejects_incomplete_group_coverage():
    with pytest.raises(ValueError, match="group sizes sum to 3"):
        NativeGRPOLossOp().group_advantages(torch.arange(4.0), group_boundaries=[0, 2, 3])


@pytest.mark.parametrize("value", [100.1, 0.1, 3.3, -7.7])
@pytest.mark.parametrize("size", [2, 7, 10, 33])
def test_constant_group_has_exactly_zero_advantage(value, size):
    rewards = torch.full((size,), value)
    bounds = [0, size]
    native = NativeGRPOLossOp().group_advantages(rewards, group_boundaries=bounds)
    zeros = torch.zeros(size)
    assert torch.equal(native, zeros)
    assert torch.equal(_distributed(rewards, bounds), zeros)
    assert torch.equal(_distributed(rewards, bounds, normalizer=_MEAN_ONLY), zeros)


def test_a_large_shared_offset_does_not_blur_the_advantages():
    rewards = torch.tensor([1e8, 1e8 + 8.0])
    expected = torch.tensor([-1.0, 1.0])
    native = NativeGRPOLossOp().group_advantages(rewards, group_boundaries=[0, 2])
    assert torch.equal(native, expected)
    assert torch.equal(_distributed(rewards, [0, 2]), expected)


def test_a_group_does_not_depend_on_its_neighbours_or_the_padding_width():
    small = _rewards(5, seed=1, scale=4.0, offset=10.0)
    large = _rewards(64, seed=2)
    alone = group_advantages_fixed_order(small, [0, 5], std_eps=1e-6)
    batched = group_advantages_fixed_order(torch.cat([small, large]), [0, 5, 69], std_eps=1e-6)
    assert torch.equal(alone, batched[:5])


def test_mean_only_is_the_centred_reward():
    rewards = _rewards(24, seed=4, scale=2.0, offset=-5.0)
    bounds = [0, 8, 24]
    got = _distributed(rewards, bounds, normalizer=_MEAN_ONLY)
    centred = [rewards[a:b] - rewards[a:b].double().mean().float() for a, b in pairwise(bounds)]
    expected = torch.cat(centred)
    assert torch.allclose(got, expected, atol=1e-6)


def test_adjacent_pair_order_is_pinned():
    # Left to right this sums to 1.0; the adjacent-pair tree rounds each pair first.
    row = torch.tensor([[1e8, 1.0, -1e8, 1.0]])
    left_to_right = torch.zeros(())
    for value in row[0]:
        left_to_right = left_to_right + value
    assert left_to_right.item() == 1.0
    assert adjacent_pair_sum(row).item() == 0.0


def test_negative_control_another_summation_order_changes_the_bits():
    """A plain ``.sum()`` version of the same formula differs: the checks above can fail."""

    differing = 0
    for seed in range(20):
        group = _rewards(100, seed, scale=3.0, offset=10.0)
        centered = group - group.sum() / 100.0
        naive = centered / ((centered * centered).sum() / 100.0).clamp_min(1e-12).sqrt()
        fixed = group_advantages_fixed_order(group, [0, 100], std_eps=1e-6)
        differing += int(not torch.equal(naive, fixed))
    assert differing > 0


def _numpy_tree(lanes):
    while lanes.size > 1:
        lanes = lanes[0::2] + lanes[1::2]
    return lanes[0]


def _numpy_model(rewards, bounds, eps=1e-6):
    """The documented sequence, one group at a time, in numpy float32 scalar arithmetic.

    No torch op is involved, and each group is padded only to its own power of two, so this also
    checks that the batch's widest group does not change a narrower group's bits.
    """

    values = rewards.numpy().astype(np.float32)
    floor = np.float32(eps**2)
    out = np.empty_like(values)
    for start, stop in pairwise(bounds):
        count = np.float32(stop - start)
        width = 1 << max(stop - start - 1, 0).bit_length()

        def tree(lanes, width=width):
            padded = np.zeros(width, dtype=np.float32)
            padded[: lanes.size] = lanes
            return _numpy_tree(padded)

        shifted = values[start:stop] - values[start]
        centered = shifted - tree(shifted) / count
        variance = tree(centered * centered) / count
        out[start:stop] = centered / np.sqrt(np.maximum(variance, floor))
    return torch.from_numpy(out)


@pytest.mark.parametrize("offset", [0.0, 1000.0])
@pytest.mark.parametrize("seed", range(4))
def test_matches_the_numpy_float32_model_to_the_bit(seed, offset):
    generator = torch.Generator().manual_seed(200 + seed)
    sizes = [1, 2, 3, 7, 8, 9, 31, 33, 100] + torch.randint(
        1, 40, (60,), generator=generator
    ).tolist()
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    rewards = _rewards(bounds[-1], seed, scale=3.0, offset=offset)
    expected = _numpy_model(rewards, bounds)
    assert torch.equal(group_advantages_fixed_order(rewards, bounds, std_eps=1e-6), expected)
    assert torch.equal(
        NativeGRPOLossOp().group_advantages(rewards, group_boundaries=bounds), expected
    )
    assert torch.equal(_distributed(rewards, bounds), expected)


# All three are positive in float32, but their squares are subnormal or zero there.
_TINY_EPS = (1e-19, 1e-23, 1e-30)


@pytest.mark.parametrize("std_eps", _TINY_EPS)
def test_tiny_std_eps_keeps_a_zero_variance_group_at_zero(std_eps):
    rewards = torch.full((3,), 1000.1, requires_grad=True)
    zeros = torch.zeros(3)
    advantages = group_advantages_fixed_order(rewards, [0, 3], std_eps=std_eps)
    advantages.sum().backward()
    assert torch.equal(advantages, zeros)
    assert torch.isfinite(rewards.grad).all()
    assert torch.equal(
        NativeGRPOLossOp().group_advantages(rewards, group_boundaries=[0, 3], eps=std_eps), zeros
    )
    assert torch.equal(_distributed(rewards, [0, 3], std_eps=std_eps), zeros)


@pytest.mark.parametrize("std_eps", _TINY_EPS)
def test_triton_tiny_std_eps_keeps_a_zero_variance_group_at_zero(std_eps):
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("the Triton group kernel needs a CUDA device")
    from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

    rewards = torch.full((3,), 1000.1, device="cuda")
    out = TritonGRPOLossOp().group_advantages(rewards, group_boundaries=[0, 3], eps=std_eps)
    assert torch.equal(out, torch.zeros_like(rewards))


def test_sqrt_rn_is_the_correctly_rounded_float32_root():
    # 0x3FEDF2DD is an input for which float32 torch.sqrt (x86 CPU with MKL) is 1 ulp low.
    pinned = np.array([0x3FEDF2DD], dtype=np.uint32).view(np.float32)
    random = (np.random.default_rng(0).random(50_000, dtype=np.float32) * 20 + 1e-3).astype(
        np.float32
    )
    values = np.concatenate([pinned, random])
    assert np.array_equal(sqrt_rn(torch.from_numpy(values)).numpy(), np.sqrt(values))


def _triton_cases():
    generator = torch.Generator().manual_seed(7)
    ragged = [1, 2, 3, 5, 8, 9, 31, 33, 100]
    return {
        "uniform": (_rewards(48, 0, scale=3.0), list(range(0, 49, 8))),
        "ragged": (_rewards(sum(ragged), 1, scale=2.0, offset=50.0), [0, *np.cumsum(ragged)]),
        "constant": (
            torch.cat([torch.full((7,), 100.1), torch.full((10,), 0.1), _rewards(8, 2)]),
            [0, 7, 17, 25],
        ),
        "offset": (torch.tensor([1e8, 1e8 + 8.0]), [0, 2]),
        "wide_neighbour": (
            torch.cat([_rewards(3, 3, offset=47.0), torch.randn(1000, generator=generator)]),
            [0, 3, 1003],
        ),
    }


@pytest.mark.parametrize("name", sorted(_triton_cases()))
def test_triton_kernel_agrees_with_native_and_distributed_to_the_bit(name):
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("the Triton group kernel needs a CUDA device")
    from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

    rewards, bounds = _triton_cases()[name]
    bounds = [int(b) for b in bounds]
    rewards = rewards.cuda()
    triton_out = TritonGRPOLossOp().group_advantages(rewards, group_boundaries=bounds)
    native = NativeGRPOLossOp().group_advantages(rewards, group_boundaries=bounds)
    assert torch.equal(triton_out, native)
    assert torch.equal(native, _distributed(rewards, bounds))
