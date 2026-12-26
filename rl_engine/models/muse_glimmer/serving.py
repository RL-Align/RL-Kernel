# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict serving options for Muse Glimmer rollout, checked before an engine starts.

A rollout engine reports its settings as a :class:`StrictServingConfig`;
:func:`check_strict_serving` refuses every setting under which the rollout's selected-token
log-probabilities could differ from the trainer's: page size other than 16, a KV cache other
than BF16, prefix/radix caching, speculative decoding, mixed prefill/decode chunks, CUDA-graph
decode (the strict paged step reads the host on every layer, so it runs eager until a
graph-safe step exists), non-text inputs, temperature other than 1 and any logits processor
(top-k, top-p, min-p, penalties, logit bias, grammar). Engine adapters translate their own
option names into this record (vLLM's ``enforce_eager=False``, its default, is
``cuda_graph=True``); nothing here imports an engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rl_engine.contracts.operators.gated_attention import MAX_CONTEXT, PAGE_SIZE
from rl_engine.models.muse_glimmer.workload import (
    MuseGlimmerVariant,
    MuseGlimmerWorkloadError,
    get_variant,
)

__all__ = [
    "StrictServingConfig",
    "StrictServingError",
    "certified_context_length",
    "check_context_length",
    "check_strict_serving",
]


class StrictServingError(MuseGlimmerWorkloadError):
    """A rollout setting that strict Muse Glimmer serving does not support."""


@dataclass(frozen=True)
class StrictServingConfig:
    """An engine's rollout settings, in engine-neutral names (defaults are the strict ones).

    ``variant`` has no default: the adapter names the checkpoint it serves. ``top_k`` of 0 or
    -1, ``top_p`` of 1 and ``min_p`` of 0 mean disabled, as in the engines. ``context_length``
    is the engine's maximum sequence length (``None``: not set).
    """

    variant: MuseGlimmerVariant | str
    page_size: int = PAGE_SIZE
    kv_cache_dtype: str = "bfloat16"
    prefix_cache: bool = False
    radix_cache: bool = False
    speculative_decoding: bool = False
    mixed_chunk: bool = False
    cuda_graph: bool = False
    # plan item 25: full CUDA graphs for pure-decode batches over the graph-safe strict decode
    # path (static buffers, upper-bound geometry, device error flags); prefill stays eager
    decode_cuda_graph: bool = False
    modalities: tuple[str, ...] = ("text",)
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: Mapping[Any, float] | None = None
    grammar: str | None = None
    context_length: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


def certified_context_length(variant: MuseGlimmerVariant | str) -> int:
    """The longest sequence the strict kernels certify for ``variant`` (131072 for both)."""
    return min(get_variant(variant).max_position_embeddings, MAX_CONTEXT)


def check_context_length(variant: MuseGlimmerVariant | str, requested: int | None = None) -> int:
    """Return the certified context; refuse a ``requested`` length beyond it."""
    certified = certified_context_length(variant)
    if requested is not None and not 1 <= int(requested) <= certified:
        raise StrictServingError(
            f"context length {requested} exceeds the certified {certified} tokens for "
            f"{get_variant(variant).display_name}"
        )
    return certified


def check_strict_serving(config: StrictServingConfig) -> None:
    """Raise :class:`StrictServingError` naming every non-strict setting."""
    problems = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    need(config.page_size == PAGE_SIZE, f"page size must be {PAGE_SIZE}, got {config.page_size}")
    need(
        str(config.kv_cache_dtype).removeprefix("torch.") in ("bfloat16", "bf16"),
        f"KV cache must be BF16, got {config.kv_cache_dtype!r}",
    )
    need(not config.prefix_cache, "prefix caching must be disabled")
    need(not config.radix_cache, "radix caching must be disabled")
    need(not config.speculative_decoding, "speculative decoding is not supported")
    need(not config.mixed_chunk, "mixed prefill/decode chunks must be disabled")
    need(not config.cuda_graph, "CUDA graphs other than the graph-safe strict decode graphs are refused; run eager")
    need(tuple(config.modalities) == ("text",), f"text only, got {tuple(config.modalities)}")
    need(float(config.temperature) == 1.0, f"temperature must be 1, got {config.temperature}")
    need(int(config.top_k) in (0, -1), f"top-k must be disabled, got {config.top_k}")
    need(float(config.top_p) == 1.0, f"top-p must be disabled, got {config.top_p}")
    need(float(config.min_p) == 0.0, f"min-p must be disabled, got {config.min_p}")
    need(float(config.repetition_penalty) == 1.0, "repetition penalty must be disabled")
    need(float(config.presence_penalty) == 0.0, "presence penalty must be disabled")
    need(float(config.frequency_penalty) == 0.0, "frequency penalty must be disabled")
    need(not config.logit_bias, "logit bias must be empty")
    need(not config.grammar, "grammar-constrained decoding is not supported")
    need(not config.extra, f"unknown settings {sorted(config.extra)}")
    try:
        check_context_length(config.variant, config.context_length)
    except MuseGlimmerWorkloadError as exc:
        problems.append(str(exc))
    if problems:
        raise StrictServingError("strict serving refused: " + "; ".join(problems))
