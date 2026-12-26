# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict serving refusals and the certified context length of both variants."""

from __future__ import annotations

import dataclasses

import pytest

from rl_engine.models.muse_glimmer.serving import (
    StrictServingConfig,
    StrictServingError,
    certified_context_length,
    check_context_length,
    check_strict_serving,
)


def test_strict_defaults_pass():
    check_strict_serving(StrictServingConfig("1.0"))
    check_strict_serving(StrictServingConfig(variant="1.5", context_length=131072, top_k=0))


def test_variant_is_required():
    with pytest.raises(TypeError, match="variant"):
        StrictServingConfig()  # type: ignore[call-arg]
    with pytest.raises(StrictServingError, match="variant"):
        check_strict_serving(StrictServingConfig("2.0"))


@pytest.mark.parametrize(
    "change,message",
    [
        ({"page_size": 32}, "page size"),
        ({"kv_cache_dtype": "fp8_e4m3"}, "KV cache"),
        ({"kv_cache_dtype": "auto"}, "KV cache"),
        ({"prefix_cache": True}, "prefix"),
        ({"radix_cache": True}, "radix"),
        ({"speculative_decoding": True}, "speculative"),
        ({"mixed_chunk": True}, "mixed"),
        ({"cuda_graph": True}, "CUDA graphs other than the graph-safe strict decode graphs"),
        ({"modalities": ("text", "image")}, "text only"),
        ({"temperature": 0.7}, "temperature"),
        ({"top_k": 50}, "top-k"),
        ({"top_p": 0.9}, "top-p"),
        ({"min_p": 0.05}, "min-p"),
        ({"repetition_penalty": 1.1}, "repetition"),
        ({"presence_penalty": 0.5}, "presence"),
        ({"frequency_penalty": 0.5}, "frequency"),
        ({"logit_bias": {7: 1.0}}, "logit bias"),
        ({"grammar": "json"}, "grammar"),
        ({"context_length": 131073}, "context length"),
        ({"extra": {"enable_lora_cache": True}}, "unknown settings"),
    ],
)
def test_each_non_strict_setting_is_refused(change, message):
    with pytest.raises(StrictServingError, match=message):
        check_strict_serving(dataclasses.replace(StrictServingConfig("1.5"), **change))


def test_every_problem_is_reported_at_once():
    config = StrictServingConfig("1.0", page_size=64, top_p=0.5, radix_cache=True)
    with pytest.raises(StrictServingError) as info:
        check_strict_serving(config)
    assert all(word in str(info.value) for word in ("page size", "top-p", "radix"))


@pytest.mark.parametrize("variant", ["1.0", "1.5"])
def test_certified_context(variant):
    assert certified_context_length(variant) == 131072
    assert check_context_length(variant) == 131072
    assert check_context_length(variant, 4096) == 131072
    with pytest.raises(StrictServingError, match="certified"):
        check_context_length(variant, 131073)
    with pytest.raises(Exception, match="variant"):
        check_context_length("2.0")
