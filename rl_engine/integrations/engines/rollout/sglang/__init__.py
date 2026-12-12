# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Consumer interface for eager SGLang GDN."""

from collections.abc import Callable

from . import gdn_state, processed_length
from .gdn_state import GDNForwardState
from .processed_length import GDNProcessedLength

__all__ = ["GDNForwardState", "GDNProcessedLength", "install_gdn_state_adapter"]


def install_gdn_state_adapter(
    *,
    on_state: Callable[[GDNForwardState], None] | None = None,
    on_processed_length: Callable[[GDNProcessedLength], None] | None = None,
) -> None:
    """Install the requested hooks from a consumer's SGLang plugin entry point.

    Pass both callbacks together if needed. Repeating the same installation
    is safe. An empty call does nothing, including after installation.
    State is borrowed read-only during the callback. Completion records may be retained.
    """
    if on_state is None and on_processed_length is None:
        return

    state = gdn_state._state_consumer
    length = processed_length._processed_length_consumer
    if state is not None or length is not None:
        if state is on_state and length is on_processed_length:
            return
        raise RuntimeError("GDN state adapter already installed with different consumers")

    # SGLang v0.5.23 sets this only while running each plugin's registration
    # callback. Hooks registered later miss the single apply_hooks() pass.
    from sglang.srt.plugins.hook_registry import _current_plugin_source

    if _current_plugin_source.get() is None:
        raise RuntimeError("Install the GDN state adapter during SGLang plugin registration")

    if on_state is not None:
        gdn_state._register_state_hooks()
    if on_processed_length is not None:
        processed_length._register_processed_length_hook()

    gdn_state._state_consumer = on_state
    processed_length._processed_length_consumer = on_processed_length
