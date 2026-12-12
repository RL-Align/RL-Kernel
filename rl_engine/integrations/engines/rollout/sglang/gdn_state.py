# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Borrow native SGLang GDN state during eager forward."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import partial
from threading import local
from typing import TYPE_CHECKING, NamedTuple

from torch import Tensor

from .processed_length import register_processed_length_hook

if TYPE_CHECKING:
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, MambaPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


_GDN_BACKEND = "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend"
_LAYER_CACHE = "sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.mamba2_layer_cache"
_LOGGER = logging.getLogger(__name__)


# --- State and context -----------------------------------------------------


class GDNForwardState(NamedTuple):
    """Native GDN state borrowed read-only during the callback.

    Row i uses physical slot cache_indices[i] in both state tensors.
    Slot 0 is padding, even with a nonempty input slice.
    Inputs span [query_start_loc[i], query_start_loc[i + 1]).

    Do not retain tensors or views after the callback.
    Enqueue CUDA reads on the current SGLang forward stream.
    """

    layer_id: int
    conv_states: Tensor
    ssm_states: Tensor
    cache_indices: Tensor
    query_start_loc: Tensor


class _ForwardContext(NamedTuple):
    pool: HybridReqToTokenPool
    layer_id: int
    metadata: ForwardMetadata


_state_consumer: Callable[[GDNForwardState], None] | None = None
# Both hooks run synchronously on the same thread.
_FORWARD_SCOPE = local()


# --- Hook registration -----------------------------------------------------


def register_state_adapter() -> None:
    """Install the opt-in SGLang hooks for ordinary eager GDN."""
    # Older editable installs may still point directly to this function.
    if os.getenv("RL_KERNEL_SGLANG_GDN_STATE_ADAPTER") != "1":
        return

    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        f"{_GDN_BACKEND}.forward_decode",
        partial(_with_gdn_forward, ForwardMode.DECODE, get_is_capture_mode),
        HookType.AROUND,
    )
    HookRegistry.register(
        f"{_GDN_BACKEND}.forward_extend",
        partial(_with_gdn_forward, ForwardMode.EXTEND, get_is_capture_mode),
        HookType.AROUND,
    )
    HookRegistry.register(_LAYER_CACHE, _after_layer_cache, HookType.AFTER)
    register_processed_length_hook()


# --- Forward hooks ---------------------------------------------------------


def _with_gdn_forward(
    mode: ForwardMode,
    in_capture: Callable[[], bool],
    native_forward: Callable[..., Tensor | tuple[Tensor, Tensor]],
    backend: GDNAttnBackend,
    layer: RadixLinearAttention,
    forward_batch: ForwardBatch,
    *args,
    **kwargs,
) -> Tensor | tuple[Tensor, Tensor]:
    context = None
    if (
        _state_consumer is not None
        and forward_batch.logical_forward_mode == mode
        and backend.mis_metadata is None
        and not in_capture()
        and backend.forward_metadata.replayssm_write_pos is None
    ):
        context = _ForwardContext(
            backend.req_to_token_pool, layer.layer_id, backend.forward_metadata
        )

    # Hide the outer context even when the nested forward is not observed.
    previous = getattr(_FORWARD_SCOPE, "current", None)
    _FORWARD_SCOPE.current = context
    try:
        return native_forward(backend, layer, forward_batch, *args, **kwargs)
    finally:
        _FORWARD_SCOPE.current = previous


def _after_layer_cache(
    layer_cache: MambaPool.State, pool: HybridReqToTokenPool, layer_id: int
) -> None:
    consumer = _state_consumer
    context: _ForwardContext | None = getattr(_FORWARD_SCOPE, "current", None)
    if (
        consumer is None
        or context is None
        or pool is not context.pool
        or layer_id != context.layer_id
    ):
        return

    # Consume the match before the callback can re-enter the same cache lookup.
    _FORWARD_SCOPE.current = None
    state = GDNForwardState(
        layer_id,
        layer_cache.conv[0],
        layer_cache.temporal,
        context.metadata.mamba_cache_indices,
        context.metadata.query_start_loc,
    )
    try:
        consumer(state)
    except Exception as exc:
        # Log without a traceback to avoid retaining borrowed tensors.
        _LOGGER.error(
            "SGLang GDN state consumer failed at layer %d (%s)", layer_id, type(exc).__name__
        )
    # Returning None from an AFTER hook preserves the native result.
