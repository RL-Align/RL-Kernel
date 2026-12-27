# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One rollout prediction of a flow policy, RFC #1538 row 02.

``image`` to ``tokenized_prompt_mask`` are named as in RLinf's input transform, ``chains`` to
``prev_values`` as in its ``_predict_train``.
"""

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
    """The batch-first inputs, noise, steps and results of one prediction.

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
        sizes = {"1": 1, "3": 3}

        def check(name: str, x: torch.Tensor, dtype: torch.dtype, layout: str) -> None:
            fits = x.dtype == dtype and x.dim() == len(layout)
            # The first tensor with an axis sets its size.
            if not fits or any(sizes.setdefault(axis, n) != n for axis, n in zip(layout, x.shape)):
                raise ValueError(f"{name}: {x.dtype}{list(x.shape)}, expected {dtype} {layout}")

        for name, (dtype, layout) in LAYOUTS.items():
            check(name, getattr(self, name), dtype, layout)
            if name == "chains":
                sizes["N"] = sizes["T"] - 1
        if self.image.keys() != self.image_mask.keys():
            raise ValueError(f"image_mask: {list(self.image_mask)}, expected {list(self.image)}")
        for slot, image in self.image.items():
            check(f"image.{slot}", image, torch.uint8, "BYX3")
            check(f"image_mask.{slot}", self.image_mask[slot], torch.bool, "B")
        index = int(self.denoise_inds[0, 0])
        if not 0 <= index < sizes["N"] or (self.denoise_inds != index).any():
            raise ValueError(f"denoise_inds: {self.denoise_inds.tolist()}, expected one step")
        if (sample := find_sample(self.chains[:, 0], self.noise)) is not None:
            raise ValueError(f"chains: sample {sample} does not start from noise")

    def save(self, path: Path) -> None:
        torch.save({"schema": SCHEMA, **vars(self)}, path)

    @classmethod
    def load(cls, path: Path) -> "TrajectoryRecord":
        fields = torch.load(path, map_location="cpu", weights_only=True)
        if (schema := fields.pop("schema")) != SCHEMA:
            raise ValueError(f"schema: {schema}, expected {SCHEMA}")
        return cls(**fields)


class Mismatch(NamedTuple):
    """First field that differs, with the step and the sample where it has them."""

    field: str
    step: int | None = None
    sample: int | None = None


def find_sample(expected: torch.Tensor, actual: torch.Tensor) -> int | None:
    """First index of the leading axis at which two tensors of one shape differ in any bit."""
    left, right = (
        x.contiguous()[..., None].view(torch.uint8).flatten(1) for x in (expected, actual)
    )
    changed = (left != right).any(1).nonzero()
    return int(changed[0]) if len(changed) else None


def find_mismatch(expected: TrajectoryRecord, actual: TrajectoryRecord) -> Mismatch | None:
    """Compare every bit, in the order in which a prediction produces the fields."""
    for field in ("weight_version", "profile_id"):
        if getattr(expected, field) != getattr(actual, field):
            return Mismatch(field)
    if expected.image.keys() != actual.image.keys():
        return Mismatch("image")
    pairs = {name: (getattr(expected, name), getattr(actual, name)) for name in LAYOUTS}
    inputs = {
        f"{field}.{slot}": (x, getattr(actual, field)[slot])
        for field in ("image", "image_mask")
        for slot, x in getattr(expected, field).items()
    }
    for name, (left, right) in (inputs | pairs).items():
        if left.shape != right.shape:
            return Mismatch(name)
    for name in (
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "prev_values",
        "denoise_inds",
        "noise",
    ):
        inputs[name] = pairs[name]
    for name, (left, right) in inputs.items():
        if (sample := find_sample(left, right)) is not None:
            return Mismatch(name, None, sample)
    if (step := find_sample(*pairs["timesteps"])) is not None:
        return Mismatch("timesteps", step)
    for step in range(expected.velocity.shape[1]):
        for name, index in (("velocity", step), ("step_noise", step), ("chains", step + 1)):
            if (sample := find_sample(*(x[:, index] for x in pairs[name]))) is not None:
                return Mismatch(name, step, sample)
    if (sample := find_sample(*pairs["prev_logprobs"])) is not None:
        return Mismatch("prev_logprobs", None, sample)
    return None
