# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Borrow native SGLang GDN state during eager forward."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from threading import local
from typing import TYPE_CHECKING, NamedTuple

from torch import Tensor

if TYPE_CHECKING:
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, MambaPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.plugins.hook_registry import HookType


_GDN_BACKEND = "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend"
_LAYER_CACHE = "sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.mamba2_layer_cache"
_LOGGER = logging.getLogger(__name__)


# --- State and context -----------------------------------------------------


class GDNForwardState(NamedTuple):
    """Read-only native GDN state borrowed during the callback.

    Row i uses slot cache_indices[i] and input range
    [query_start_loc[i], query_start_loc[i + 1]).
    Only positive slots belong to live requests, even for nonempty ranges.

    Use the current forward stream and do not retain tensors or views.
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


def _state_hooks() -> list[tuple[str, Callable, HookType]]:
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.plugins.hook_registry import HookType

    decode = partial(_with_gdn_forward, ForwardMode.DECODE, get_is_capture_mode)
    extend = partial(_with_gdn_forward, ForwardMode.EXTEND, get_is_capture_mode)
    return [
        (f"{_GDN_BACKEND}.forward_decode", decode, HookType.AROUND),
        (f"{_GDN_BACKEND}.forward_extend", extend, HookType.AROUND),
        (_LAYER_CACHE, _after_layer_cache, HookType.AFTER),
    ]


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
    try:
        if (
            _state_consumer is not None
            and forward_batch.forward_mode == mode
            and backend.mis_metadata is None
            and not in_capture()
            and backend.forward_metadata.replayssm_write_pos is None
        ):
            context = _ForwardContext(
                backend.req_to_token_pool, layer.layer_id, backend.forward_metadata
            )
    except Exception as exc:
        _LOGGER.error("SGLang GDN state setup failed (%s)", type(exc).__name__)

    # Unobserved nested forwards must also hide the outer context.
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

    # Prevent duplicate delivery on reentrant cache lookups.
    _FORWARD_SCOPE.current = None
    try:
        state = GDNForwardState(
            layer_id=layer_id,
            conv_states=layer_cache.conv[0],
            ssm_states=layer_cache.temporal,
            cache_indices=context.metadata.mamba_cache_indices,
            query_start_loc=context.metadata.query_start_loc,
        )
        consumer(state)
    except Exception as exc:
        # Avoid retaining borrowed tensors through tracebacks.
        _LOGGER.error(
            "SGLang GDN state delivery failed at layer %d (%s)", layer_id, type(exc).__name__
        )
