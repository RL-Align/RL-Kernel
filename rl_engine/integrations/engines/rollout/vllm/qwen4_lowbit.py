# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-67 teacher-forced prompt scores from an offline vLLM sampler."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import torch

from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair
from rl_engine.integrations.engines.rollout.vllm.qwen4_qsa_capture import observe_qsa
from rl_engine.integrations.engines.rollout.vllm.sampler import VLLMSharedPrefixSampler
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT
from rl_engine.validation.models.qwen4_lowbit_rollout import RolloutCapture, validate_qsa_layer


def capture_qwen4_prompt(
    sampler: VLLMSharedPrefixSampler,
    token_ids: Sequence[int],
    precision: PrecisionPair,
    *,
    source_weight_sha256: str | None = None,
    ple_sha256: str | None = None,
    qsa_layer: int | None = None,
) -> RolloutCapture:
    """Score a fixed token sequence, including any replayed completion, as one prompt.

    Supply the observed QW4-05 settings. The engine must return raw scores.
    Optionally observe one QSA layer and verify its indexer KV precision.
    """
    ids = list(token_ids)
    vocab_size = OFFICIAL_FINGERPRINT["vocab_size"]
    if len(ids) < 2 or any(type(t) is not int or not 0 <= t < vocab_size for t in ids):
        raise ValueError("expected at least two valid Qwen4 token IDs")
    if precision.backend != "cuda":
        raise ValueError("QW4-67 expects a CUDA rollout profile")
    if qsa_layer is not None:
        validate_qsa_layer(qsa_layer)
    # Inspect the effective configuration, including when the engine was injected.
    model_config = sampler.engine.llm_engine.model_config
    if getattr(model_config, "logprobs_mode", None) != "raw_logprobs":
        raise ValueError("configure vLLM with logprobs_mode='raw_logprobs'")
    # vLLM's generation runner reserves at least one position beyond the prompt.
    max_len = getattr(model_config, "max_model_len", None)
    if max_len is not None and len(ids) >= max_len:
        raise ValueError("max_model_len must cover the prompt plus one generated token")

    observer = (
        nullcontext(None)
        if qsa_layer is None
        else observe_qsa(sampler.engine, qsa_layer, len(ids), precision.rollout)
    )
    with observer as blocks:
        result = sampler.generate(
            {"prompt_token_ids": ids.copy()},
            num_generations=1,
            sampling_params={
                "n": 1,
                "min_tokens": 0,
                "max_tokens": 1,
                "temperature": 0.0,
                "detokenize": False,
                # Clear incompatible decode settings inherited from the sampler.
                "stop": None,
                "trace_decode_token_ids": None,
                "logprobs": None,
                "logprob_token_ids": None,
                "prompt_logprob_token_ids": None,
                "prompt_logprobs": 0,  # Actual token only, no top-k alternatives.
                "prompt_logprob_start": 0,
                "skip_reading_prefix_cache": True,
            },
        )
    # The normalized candidate contains completion scores. Only the original
    # RequestOutput has the next-token scores of the fixed input sequence.
    output = result["outputs"][0][0]
    if (
        output.finished is not True
        or len(output.outputs) != 1
        or output.outputs[0].finish_reason not in ("length", "stop")
    ):
        raise ValueError("expected one successfully finished vLLM request")
    if output.num_cached_tokens not in (0, None):
        raise ValueError("unexpected cached prompt tokens")
    if output.prompt_token_ids != ids:
        raise ValueError("vLLM returned different prompt token IDs")
    rows = output.prompt_logprobs
    if rows is None or len(rows) != len(ids):
        raise ValueError("expected one vLLM prompt logprob row per token")
    # The first token has no preceding context. FlatLogprobs materializes
    # the initial None as an empty dict when indexed.
    if rows[0] not in (None, {}):
        raise ValueError("the first prompt token must be unscored")

    scores = []
    min_score = torch.finfo(torch.float32).min
    for position, token in enumerate(ids[1:], start=1):
        row = rows[position]
        if not isinstance(row, Mapping) or token not in row:
            raise ValueError(f"missing prompt token logprob at position {position}")
        value = getattr(row[token], "logprob", None)
        if not isinstance(value, float) or not min_score <= value <= 0:
            raise ValueError(f"invalid FP32 prompt logprob at position {position}")
        scores.append(value)

    return RolloutCapture(
        precision=precision,
        token_ids=torch.tensor(ids, dtype=torch.long, device="cpu"),
        logprobs=torch.tensor(scores, dtype=torch.float32, device="cpu"),
        qsa_blocks=blocks,
        source_weight_sha256=source_weight_sha256,
        ple_sha256=ple_sha256,
    )
