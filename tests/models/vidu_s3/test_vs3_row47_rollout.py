# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 47: the lockstep worker's state, tap and counters on a toy backbone (CPU)."""

from __future__ import annotations

import types

import pytest
import torch

from benchmarks.vidu_s3 import row47_quant_rollout as R


class Block:
    def __init__(self, scale):
        self.scale = scale

    def forward(self, video, step):
        return video * self.scale + step, "kv"


class Toy:
    """Three evaluations of two blocks per chunk, a history and a noise generator."""

    KIND, task = "mini", "avatar"

    def __init__(self, scale):
        self.vidu_blocks = [Block(scale), Block(scale)]
        self.generator = None
        self.history, self.chunk_index = [], 0
        self.prompt = scale

    def forward(self, video, step):
        for b in self.vidu_blocks:
            video, _ = b.forward(video, step)
        return video + sum(self.history), None

    def infer(self):
        if self.generator is None:
            self.generator = torch.Generator().manual_seed(1)
        x = torch.randn(4, generator=self.generator)
        for step in (3, 2, 1):
            x = x - 0.1 * self.forward(x, step)[0]
        self.history = [*self.history, float(x.sum())]
        self.chunk_index += 1
        return x


def nmse(sums):
    return [[float(d / r) for d, r in row] for row in sums]


def test_state_round_trip_replays_a_chunk_bitwise():
    m = Toy(0.5)
    m.infer()
    state = R.get_state(m)
    first = m.infer()
    assert m.chunk_index == 2
    R.set_state(m, state, state)
    assert m.chunk_index == 1 and torch.equal(m.infer(), first)


def test_forced_history_keeps_the_arms_own_conditions():
    ref, arm = Toy(0.5), Toy(0.6)
    ref.infer()
    arm.infer()
    R.set_state(arm, R.get_state(ref), R.get_state(arm))
    assert arm.history == ref.history and arm.prompt == 0.6
    assert torch.equal(arm.generator.get_state(), ref.generator.get_state())


def test_state_before_prefill_has_no_generator():
    m = Toy(0.5)
    state = R.get_state(m)
    first = m.infer()
    R.set_state(m, state, state)
    assert m.generator is None and torch.equal(m.infer(), first)


@pytest.fixture
def pair():
    tap, ref, arm = R.Tap(), Toy(0.5), Toy(0.6)
    R.attach(ref, tap)
    R.attach(arm, tap)
    tap.start("record")
    ref.infer()
    tap.stop()
    return tap, ref, arm


def test_a_model_has_no_distance_from_itself(pair):
    tap, ref, _ = pair
    ref.history, ref.generator = [], None
    tap.start("compare")
    ref.infer()
    assert tap.first_input_equal is True
    sums = tap.stop()
    assert len(sums) == 3 and all(len(row) == 3 for row in sums)  # velocity and two blocks
    assert all(v == 0 for row in nmse(sums) for v in row)


def test_each_forcing_removes_the_error_carried_from_before(pair):
    tap, _, arm = pair
    errors = {}
    for mode in ("chunk", "step", "layer"):
        arm.history, arm.generator = [], None
        tap.start("compare", force_step=mode != "chunk", force_layer=mode == "layer")
        arm.infer()
        errors[mode] = nmse(tap.stop())
    # the first evaluation has the same input either way; later ones only when forced
    assert errors["chunk"][0] == errors["step"][0]
    assert errors["chunk"][1] != errors["step"][1]
    # block 0 sees the same input under both forcings, block 1 only with the layer forced
    assert errors["step"][1][1] == errors["layer"][1][1]
    assert errors["step"][1][2] != errors["layer"][1][2]


def test_other_noise_and_other_steps_are_noticed(pair):
    tap, _, arm = pair
    arm.generator = torch.Generator().manual_seed(2)
    tap.start("compare")
    arm.infer()
    assert tap.first_input_equal is False
    tap.start("compare")
    with pytest.raises(RuntimeError, match="is step 2, not 3"):
        arm.forward(torch.zeros(4), 2)


def test_distances_of_rank_slices_add_up():
    x, y = torch.randn(8, 3), torch.randn(8, 3)
    whole = R.distance(x, y)
    parts = R.distance(x[:5], y[:5]) + R.distance(x[5:], y[5:])
    assert torch.allclose(whole, parts, rtol=1e-12)
    assert float(whole[0]) == pytest.approx(float((x.double() - y.double()).square().sum()))


def test_kernel_count_names_the_layers_it_served():
    module = types.SimpleNamespace(gemm=lambda x, w: x @ w)
    count = R.KernelCount()
    count.wrap(module, "gemm", "int8", 1)
    model = torch.nn.Module()
    model.register_buffer("table", torch.ones(2, 2, dtype=torch.int8))  # not a weight
    used, idle = torch.nn.Module(), torch.nn.Module()
    used.register_buffer("weight", torch.ones(2, 2, dtype=torch.int8))
    idle.register_buffer("weight", torch.ones(2, 2, dtype=torch.uint8))
    model.used, model.idle = used, idle
    layers = R.quantized_layers(model)
    assert sorted(layers.values()) == ["idle", "used"]
    module.gemm(torch.ones(1, 2, dtype=torch.int8), used.weight)
    assert {layers[p] for p in count.served} == {"used"}
    assert count.take() == {"int8": 1} and count.take() == {}


def test_repeat_check_ignores_only_the_timing():
    rows = [{"d2": 1.0, "seconds": 0.1}]
    assert R.digests(rows) == R.digests([{"d2": 1.0, "seconds": 0.2}])
    assert R.digests(rows) != R.digests([{"d2": 1.5, "seconds": 0.1}])


def test_every_model_names_its_released_backend():
    assert {m: v[2] for m, v in R.MODELS.items()} == {
        "avatar-mini": "int8",
        "editing-mini": "int8",
        "avatar-pro": "w4a8",
        "editing-pro": "w4a8",
    }
