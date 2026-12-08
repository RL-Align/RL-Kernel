# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Consumer interface for eager SGLang GDN."""

from collections.abc import Callable

from . import gdn_state, processed_length
from .gdn_state import GDNForwardState
from .processed_length import GDNProcessedLength

__all__ = ["GDNForwardState", "GDNProcessedLength", "set_gdn_consumers"]


def set_gdn_consumers(
    *,
    on_state: Callable[[GDNForwardState], None] | None = None,
    on_processed_length: Callable[[GDNProcessedLength], None] | None = None,
) -> None:
    """Set per-process GDN consumers during plugin initialization.

    Each call replaces both consumers. None disables the corresponding consumer.
    State is borrowed read-only during the callback. Completion records may be retained.
    Return values are ignored. Ordinary callback exceptions are logged and suppressed.
    """
    gdn_state._state_consumer = on_state
    processed_length._processed_length_consumer = on_processed_length
