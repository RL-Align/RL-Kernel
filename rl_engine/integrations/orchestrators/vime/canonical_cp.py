# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Lazy Vime targets for canonical CP boundary installation."""

from __future__ import annotations

from typing import Any


def resolve_targets() -> tuple[tuple[Any, Any], tuple[Any, Any]]:
    """Return the model/loss and model/data owners patched by canonical CP."""
    from vime.backends.megatron_utils import data
    from vime.backends.megatron_utils import loss as loss_module
    from vime.backends.megatron_utils import model

    return (model, loss_module), (model, data)


__all__ = ["resolve_targets"]
