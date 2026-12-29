# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from collections import OrderedDict
from dataclasses import replace

import pytest
import torch
from torch.utils._pytree import tree_map_only, tree_map_only_

from rl_engine.models.pi05.trajectory import Mismatch, TrajectoryRecord, first_mismatch

pytestmark = pytest.mark.unit
SLOTS = "base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"
INPUTS = [f"{field}.{slot}" for field in ("image", "image_mask") for slot in SLOTS]
INPUTS += ["tokenized_prompt", "tokenized_prompt_mask", "noise", "prev_values"]
STEPS = "timesteps", "step_noise", "velocity", "chains", "denoise_inds"


@pytest.fixture
def record():
    """The sizes of ``pi05-spatial`` with small images: two samples and three steps."""
    generator = torch.Generator().manual_seed(0)
    chains = torch.randn(2, 4, 10, 32, generator=generator)
    valid = torch.ones(2, dtype=torch.bool)
    return TrajectoryRecord(
        weight_version=7,
        profile_id="strict",
        image={
            slot: torch.full((2, 4, 6, 3), i, dtype=torch.uint8) for i, slot in enumerate(SLOTS)
        },
        image_mask=dict(zip(SLOTS, (valid, valid, ~valid))),
        tokenized_prompt=torch.arange(400).view(2, 200),
        tokenized_prompt_mask=torch.arange(400).view(2, 200) % 200 < 20,
        noise=chains[:, 0],
        timesteps=torch.tensor([1, 2 / 3, 1 / 3, 0]),
        step_noise=torch.randn(2, 3, 10, 32, generator=generator),
        velocity=torch.randn(2, 3, 10, 32, generator=generator),
        chains=chains,
        denoise_inds=torch.full((2, 3), 1),
        prev_logprobs=torch.randn(2, 5, 7, generator=generator),
        prev_values=torch.randn(2, 1, generator=generator),
    )


def make_change(record, name, *index):
    """A copy with the lowest bit of the indexed elements flipped."""
    field, _, slot = name.partition(".")
    value = getattr(record, field)
    tensor = (value[slot] if slot else value).clone()
    bits = tensor[..., None].view(torch.uint8)
    bits[(*index, *(0,) * (bits.dim() - len(index)))] ^= 1
    updates = {field: value | {slot: tensor} if slot else tensor}
    if name == "noise":
        updates["chains"] = torch.cat([tensor[:, None], record.chains[:, 1:]], 1)
    return replace(record, **updates)


def test_round_trip(record, tmp_path):
    record.save(tmp_path / "record.pt")
    assert first_mismatch(record, TrajectoryRecord.load(tmp_path / "record.pt")) is None


def test_other_schema(record, tmp_path):
    path = tmp_path / "record.pt"
    record.save(path)
    torch.save(torch.load(path, weights_only=True) | {"schema": "flow-policy-trajectory-v0"}, path)
    with pytest.raises(ValueError) as error:
        TrajectoryRecord.load(path)
    assert str(error.value) == (
        "schema: flow-policy-trajectory-v0, expected flow-policy-trajectory-v1"
    )


def test_mismatch_order(record):
    """A changed bit is found in every tensor, and the earliest is named, also if a record has its
    cameras in another order."""
    changes = [(Mismatch(name, None, 1), (name, 1)) for name in INPUTS]
    changes.append((Mismatch("denoise_inds", None, 0), ("denoise_inds", slice(None), slice(None))))
    changes += [(Mismatch("timesteps", step), ("timesteps", step)) for step in range(4)]
    for step in range(3):
        for name in ("velocity", "step_noise"):
            changes.append((Mismatch(name, step, 1), (name, 1, step)))
        changes.append((Mismatch("chains", step, 1), ("chains", 1, step + 1)))
    changes += [(Mismatch("prev_logprobs", None, i), ("prev_logprobs", i)) for i in range(2)]
    changed = replace(record, image=dict(reversed(record.image.items())))
    for mismatch, (name, *index) in reversed(changes):
        found = first_mismatch(record, make_change(record, name, *index))
        assert (found.field, found.step, found.sample) == mismatch
        changed = make_change(changed, name, *index)
        assert first_mismatch(record, changed) == mismatch
    for updates in ({"profile_id": "native"}, {"weight_version": 6}):
        changed = replace(changed, **updates)
        assert first_mismatch(record, changed) == Mismatch(*updates)


def test_reused_buffers(record):
    """Buffers that are filled again change neither the record nor the comparison with it."""
    fields = tree_map_only(torch.Tensor, torch.clone, vars(record))
    for name in ("image", "image_mask"):
        fields[name] = OrderedDict(fields[name])
    first, second = (TrajectoryRecord(**fields) for _ in range(2))
    tree_map_only_(torch.Tensor, torch.Tensor.logical_not_, fields)
    for name in ("image", "image_mask"):
        assert type(getattr(first, name)) is dict
        fields[name].popitem(last=False)
    assert first_mismatch(record, first) is None
    second.velocity[1, 2] += 1
    assert first_mismatch(first, second) == Mismatch("velocity", 2, 1)


def test_empty_axes(record):
    no_samples = tree_map_only(
        torch.Tensor, lambda x: x if x is record.timesteps else x[:0], vars(record)
    )
    no_steps = {"timesteps": record.timesteps[:1], "chains": record.chains[:, :1]}
    no_steps |= {name: getattr(record, name)[:, :0] for name in STEPS if name not in no_steps}
    for updates, message in (
        (no_samples, "chains: torch.float32[0, 4, 10, 32], expected torch.float32 BTHD"),
        (no_steps, "step_noise: torch.float32[2, 0, 10, 32], expected torch.float32 BNHD"),
    ):
        with pytest.raises(ValueError) as error:
            replace(record, **updates)
        assert str(error.value) == message


def test_strided_velocity(record):
    changed = make_change(record, "velocity", 1, 2)
    velocity = changed.velocity.transpose(1, 3).contiguous().transpose(1, 3)
    assert not velocity.is_contiguous()
    strided = replace(record, velocity=velocity)
    assert first_mismatch(changed, strided) is None
    assert first_mismatch(record, strided) == Mismatch("velocity", 2, 1)


def test_wrong_step(record):
    for steps in ([[3] * 3] * 2, [[-1] * 3] * 2, [[1] * 3, [2] * 3], [[0, 1, 2]] * 2):
        with pytest.raises(ValueError) as error:
            replace(record, denoise_inds=torch.tensor(steps))
        assert str(error.value) == f"denoise_inds: {steps}, expected one step"


def test_rounded_chain(record):
    """A chain in BF16 is refused, and one that passed through BF16 differs."""
    rounded = record.chains.bfloat16()
    with pytest.raises(ValueError) as error:
        replace(record, chains=rounded)
    assert str(error.value) == ("chains: torch.bfloat16[2, 4, 10, 32], expected torch.float32 BTHD")
    chains = torch.cat([record.chains[:, :1], rounded[:, 1:].float()], 1)
    assert first_mismatch(record, replace(record, chains=chains)) == Mismatch("chains", 0, 0)


@pytest.mark.parametrize("sample", [0, 1])
def test_shifted_chain(record, sample):
    chains = record.chains.clone()
    chains[sample] = chains[sample].roll(1, 0)
    with pytest.raises(ValueError, match=f"^chains: sample {sample} does not start from noise$"):
        replace(record, chains=chains)


def test_signed_zero(record):
    values = torch.zeros(2, 1)
    zero, negative = (replace(record, prev_values=x) for x in (values, -values))
    assert first_mismatch(zero, negative) == Mismatch("prev_values", None, 0)


@pytest.mark.parametrize("name", [*INPUTS, *STEPS, "prev_logprobs"])
def test_layouts(record, name):
    """Every axis of every field is checked, and its dtype."""
    field, _, slot = name.partition(".")
    value = getattr(record, field)
    tensor = value[slot] if slot else value
    wrong = [tensor.half() if tensor.is_floating_point() else tensor.float(), tensor[..., None]]
    wrong += [torch.cat([tensor, tensor], axis) for axis in range(tensor.dim())]
    for changed in wrong:
        updates = {field: value | {slot: changed} if slot else changed}
        if changed.shape in ((2, 10, 7), (2, 5, 14)):
            # No other field has the number of actions and dimensions of the log-probability.
            assert first_mismatch(record, replace(record, **updates)) == Mismatch(name)
        else:
            with pytest.raises(ValueError, match=r"^[a-z_0-9.]+: torch\.\w+\[.*\], expected "):
                replace(record, **updates)


def test_time_count(record):
    """Three steps have four times."""
    chains = torch.cat([record.chains, record.chains[:, :1]], 1)
    with pytest.raises(ValueError) as error:
        replace(record, chains=chains, timesteps=torch.zeros(5))
    assert str(error.value) == (
        "step_noise: torch.float32[2, 3, 10, 32], expected torch.float32 BNHD"
    )


def test_step_count(record):
    parts = {name: getattr(record, name) for name in STEPS}
    parts = {name: x[1:] if name == "timesteps" else x[:, :-1] for name, x in parts.items()}
    fewer = replace(record, **parts)
    assert first_mismatch(record, fewer) == Mismatch("denoise_inds")
    assert first_mismatch(record, make_change(fewer, "noise", 1)) == Mismatch("noise", None, 1)


def test_image_sizes(record):
    """The size of the images is free, and three channels are not."""
    larger = replace(record, image={slot: x.repeat(1, 2, 2, 1) for slot, x in record.image.items()})
    assert first_mismatch(record, larger) == Mismatch("image.base_0_rgb")
    changed = make_change(larger, "image_mask.base_0_rgb", 1)
    assert first_mismatch(record, changed) == Mismatch("image.base_0_rgb")
    with pytest.raises(ValueError) as error:
        replace(record, image={slot: x[..., :1] for slot, x in record.image.items()})
    assert str(error.value) == (
        "image.base_0_rgb: torch.uint8[2, 4, 6, 1], expected torch.uint8 BYX3"
    )
    masks = record.image_mask | {SLOTS[0]: torch.ones(3, dtype=torch.bool)}
    with pytest.raises(ValueError) as error:
        replace(record, image_mask=masks)
    assert str(error.value) == "image_mask.base_0_rgb: torch.bool[3], expected torch.bool B"


def test_image_slots(record):
    images = {slot: record.image[slot] for slot in SLOTS[:2]}
    with pytest.raises(ValueError) as error:
        replace(record, image=images)
    assert str(error.value) == f"image_mask: {list(SLOTS)}, expected {list(SLOTS[:2])}"
    masks = {slot: record.image_mask[slot] for slot in SLOTS[:2]}
    fewer = replace(record, image=images, image_mask=masks)
    assert first_mismatch(record, fewer) == Mismatch("image")
