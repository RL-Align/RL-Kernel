# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict loading of the LTX-2.5 components from the four release files (RFC #1208 row 08).

``tensor_inventory.json`` puts every tensor of a file into one component. Braces in a name stand for
several names, ``{0:48}`` for a range and ``{to_k,to_v}`` for a choice.
"""

import re
from itertools import product
from pathlib import Path

import torch
from safetensors import safe_open

from rl_engine.models.ltx.checkpoint_identity import verify_file
from rl_engine.validation.cross_config._json import strict_json_loads

INVENTORY = strict_json_loads(Path(__file__).with_name("tensor_inventory.json").read_text())


def component_tensors(component: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Stored dtype and shape of every tensor of a component, by its name without the prefix."""
    tensors = {}
    for pattern, (dtype, shape) in INVENTORY[component]["tensors"].items():
        choices = [
            range(*map(int, part.split(":"))) if ":" in part else part.split(",")
            for part in re.split("[{}]", pattern)
        ]
        for parts in product(*choices):
            tensors["".join(map(str, parts))] = (dtype, tuple(shape))
    return tensors


def load_component(
    component: str, path: Path, dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """Load one component on the CPU, by default with the stored dtypes.

    The whole file is checked first: name, dtype and shape of every tensor against the inventory,
    then its SHA-256 against the pin of row 01. ``dtype`` converts the floating-point tensors.
    Tensors in their stored dtype are memory-mapped, so the file must not change while in use.
    """
    prefix, role = INVENTORY[component]["prefix"], INVENTORY[component]["role"]
    stored = {key: component_tensors(key) for key in INVENTORY if INVENTORY[key]["role"] == role}
    expected = {
        INVENTORY[key]["prefix"] + name: entry
        for key, entries in stored.items()
        for name, entry in entries.items()
    }
    with safe_open(path, framework="pt") as file:
        slices = {name: file.get_slice(name) for name in file.keys()}
        found = {name: (x.get_dtype(), tuple(x.get_shape())) for name, x in slices.items()}
        if found != expected:
            missing = sorted(expected.items() - found.items())[:3]
            unexpected = sorted(found.items() - expected.items())[:3]
            raise ValueError(f"{role}: missing {missing}, unexpected {unexpected}")
        verify_file(role, path)
        tensors = {name: file.get_tensor(prefix + name) for name in stored[component]}
    return {
        name: tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor
        for name, tensor in tensors.items()
    }
