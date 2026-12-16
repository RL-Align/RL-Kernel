# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared metadata for GDN cache lifecycle references and engine adapters."""

from dataclasses import dataclass

from torch import Tensor

from rl_engine.contracts.operators.gdn import GDNContract


@dataclass(frozen=True)
class CacheIdentity:
    """Caller-supplied identity; context includes all state-affecting inputs.

    Context must distinguish positions/masks, adapters, multimodal inputs,
    topology and arithmetic backend when relevant. It is not authenticated.
    Weight versions must never be reused for different weights.
    """

    layer_id: int
    weight_version: str
    context: str


@dataclass(frozen=True)
class StateSnapshot:
    """Logical state; tensor contents remain mutable despite frozen metadata."""

    identity: CacheIdentity
    contract: GDNContract
    tokens: tuple[int, ...]
    recurrent: Tensor  # [HV,V,K]
    convolution: Tensor  # [q|k|v channels,W-1], oldest first


@dataclass(frozen=True)
class RequestSlot:
    request_id: str
    slot: int
    generation: int
