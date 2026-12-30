# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One rollout prediction of a flow policy, RFC #1538 row 02.

``image`` to ``tokenized_prompt_mask`` are named as in RLinf's input transform, ``chains`` to
``prev_values`` as in its ``_predict_train``.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch

SCHEMA = "flow-policy-trajectory-v1"
# B samples, N steps between T = N + 1 times, L text tokens, H actions of D dimensions, of which
# the log-probability covers C actions and E dimensions.
LAYOUTS = {
    "chains": (torch.float32, "BTHD"),
    "tokenized_prompt": (torch.int64, "BL"),
    "tokenized_prompt_mask": (torch.bool, "BL"),
    "noise": (torch.float32, "BHD"),
    "timesteps": (torch.float32, "T"),
    "step_noise": (torch.float32, "BNHD"),
    "velocity": (torch.float32, "BNHD"),
    "denoise_inds": (torch.int64, "BN"),
    "prev_logprobs": (torch.float32, "BCE"),
    "prev_values": (torch.float32, "B1"),
}


@dataclass(frozen=True, eq=False, kw_only=True)
class TrajectoryRecord:
    """The batch-first inputs, noise, steps and results of one prediction, with no empty axis.

    The record copies its tensors and dictionaries, so a buffer that the caller fills again does not
    change it.
    ``step_noise`` has the draw of every step, also where the step is deterministic.
    ``denoise_inds`` repeats the index of the one stochastic step of the batch.
    """

    weight_version: int
    profile_id: str
    image: dict[str, torch.Tensor]
    image_mask: dict[str, torch.Tensor]
    tokenized_prompt: torch.Tensor
    tokenized_prompt_mask: torch.Tensor
    noise: torch.Tensor
    timesteps: torch.Tensor
    step_noise: torch.Tensor
    velocity: torch.Tensor
    chains: torch.Tensor
    denoise_inds: torch.Tensor
    prev_logprobs: torch.Tensor
    prev_values: torch.Tensor

    def __post_init__(self) -> None:
        sizes = {"1": 1, "3": 3, "N": len(self.timesteps) - 1}

        def check(name: str, x: torch.Tensor, dtype: torch.dtype, layout: str) -> None:
            fits = x.dtype == dtype and x.dim() == len(layout) and x.numel()
            # The first tensor with an axis sets its size, if it has none yet.
            if not fits or any(sizes.setdefault(axis, n) != n for axis, n in zip(layout, x.shape)):
                raise ValueError(f"{name}: {x.dtype}{list(x.shape)}, expected {dtype} {layout}")

        for name, (dtype, layout) in LAYOUTS.items():
            check(name, getattr(self, name), dtype, layout)
        if self.image.keys() != self.image_mask.keys():
            raise ValueError(f"image_mask: {list(self.image_mask)}, expected {list(self.image)}")
        for slot, image in self.image.items():
            check(f"image.{slot}", image, torch.uint8, "BYX3")
            check(f"image_mask.{slot}", self.image_mask[slot], torch.bool, "B")
        index = self.denoise_inds[0, 0]
        if not 0 <= index < sizes["N"] or (self.denoise_inds != index).any():
            raise ValueError(f"denoise_inds: {self.denoise_inds.tolist()}, expected one step")
        if (sample := changed_sample(self.chains[:, 0], self.noise)) is not None:
            raise ValueError(f"chains: sample {sample} does not start from noise")
        fields = vars(self)
        fields.update({name: fields[name].clone() for name in LAYOUTS})
        for name in ("image", "image_mask"):
            fields[name] = {slot: x.clone() for slot, x in fields[name].items()}

    def save(self, path: Path) -> None:
        torch.save({"schema": SCHEMA, **vars(self)}, path)

    @classmethod
    def load(cls, path: Path) -> "TrajectoryRecord":
        fields = torch.load(path, weights_only=True)
        if (schema := fields.pop("schema")) != SCHEMA:
            raise ValueError(f"schema: {schema}, expected {SCHEMA}")
        return cls(**fields)


class Mismatch(NamedTuple):
    """First field that differs, with the step and the sample where it has them."""

    field: str
    step: int | None = None
    sample: int | None = None


def changed_sample(expected: torch.Tensor, actual: torch.Tensor) -> int | None:
    """First index of the leading axis at which two tensors of one shape differ in any bit."""
    left, right = (x[..., None].view(torch.uint8).flatten(1) for x in (expected, actual))
    changed = (left != right).any(1).nonzero()
    return int(changed[0]) if len(changed) else None


def ordered_tensors(record: TrajectoryRecord) -> Iterator[tuple[str, int | None, torch.Tensor]]:
    """Name, step and tensor, in the order in which RLinf computes them."""
    for field in ("image", "image_mask"):
        # The order of RLinf's cameras is alphabetical.
        for slot, tensor in sorted(getattr(record, field).items()):
            yield f"{field}.{slot}", None, tensor
    for name in (
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "noise",
        "prev_values",
        "denoise_inds",
        "timesteps",
    ):
        yield name, None, getattr(record, name)
    for step in range(record.velocity.shape[1]):
        for name, index in (("velocity", step), ("step_noise", step), ("chains", step + 1)):
            yield name, step, getattr(record, name)[:, index]
    yield "prev_logprobs", None, record.prev_logprobs


def first_mismatch(expected: TrajectoryRecord, actual: TrajectoryRecord) -> Mismatch | None:
    """The first field with another shape or with a different bit."""
    for field in ("weight_version", "profile_id"):
        if getattr(expected, field) != getattr(actual, field):
            return Mismatch(field)
    if expected.image.keys() != actual.image.keys():
        return Mismatch("image")
    for (name, step, left), (*_, right) in zip(ordered_tensors(expected), ordered_tensors(actual)):
        if left.shape != right.shape:
            return Mismatch(name)
        if (index := changed_sample(left, right)) is not None:
            return Mismatch(name, index) if name == "timesteps" else Mismatch(name, step, index)
    return None
