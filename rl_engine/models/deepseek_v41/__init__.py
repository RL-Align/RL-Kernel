# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 text contracts, kept distinct from the V4 execution profile."""

from .config import REDUCED_PROFILES, DeepSeekV41Config, LayerPlan, ReducedProfile

__all__ = [
    "DeepSeekV41Config",
    "LayerPlan",
    "ReducedProfile",
    "REDUCED_PROFILES",
    "DeepSeekV41TextModel",
]


def __getattr__(name):
    # Keep configuration/checkpoint tooling usable without importing GPU kernels.
    if name == "DeepSeekV41TextModel":
        from .model import DeepSeekV41TextModel

        return DeepSeekV41TextModel
    raise AttributeError(name)
