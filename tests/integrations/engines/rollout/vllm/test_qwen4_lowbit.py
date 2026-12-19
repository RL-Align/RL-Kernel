# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair
from rl_engine.integrations.engines.rollout.vllm.qwen4_lowbit import capture_qwen4_prompt
from rl_engine.integrations.engines.rollout.vllm.sampler import (
    VLLMSamplerConfig,
    VLLMSharedPrefixSampler,
)
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT
from rl_engine.validation.models.qwen4_lowbit_rollout import compare_lowbit_rollout

BASE = Endpoint(True, "e4m3-per16/v1", "float32", "bfloat16", "bfloat16", True, "bf16", "a" * 64)
BF16 = PrecisionPair(BASE, BASE, "bfloat16", "cuda", "disabled")
IDS = [11, 7, 29, 7]


class FakeLLM:
    def __init__(self):
        self.llm_engine = SimpleNamespace(
            model_config=SimpleNamespace(logprobs_mode="raw_logprobs")
        )
        self.calls = []
        self.output = SimpleNamespace(
            finished=True,
            num_cached_tokens=0,
            prompt_token_ids=IDS.copy(),
            prompt_logprobs=[
                None,
                {7: SimpleNamespace(logprob=-1.0)},
                {
                    7: SimpleNamespace(logprob=-0.5, rank=1),
                    29: SimpleNamespace(logprob=-2.0, rank=5),
                },
                {7: SimpleNamespace(logprob=-3.0)},
            ],
            outputs=[
                SimpleNamespace(
                    finish_reason="length",
                    token_ids=[7],
                    logprobs=[{7: SimpleNamespace(logprob=-9.0)}],
                )
            ],
        )

    def generate(self, prompts, params):
        self.calls.append((prompts, params))
        return [self.output]


@pytest.fixture
def sampler():
    config = VLLMSamplerConfig(
        num_generations=3,
        sampling_params={
            "n": 2,
            "prompt_logprob_start": 1,
            "max_tokens": 8,
            "logprobs": 4,
            "stop": ["\n"],
            "trace_decode_token_ids": [7, 8],
            "prompt_logprob_token_ids": [[29]],
            "logprob_token_ids": [7],
        },
        engine_kwargs={"logprobs_mode": "raw_logprobs"},
    )
    return VLLMSharedPrefixSampler(
        config, engine=FakeLLM(), llm_cls=FakeLLM, sampling_params_cls=SimpleNamespace
    )


def test_score_one_uncached_prompt_without_changing_sampler_defaults(sampler):
    capture = capture_qwen4_prompt(sampler, IDS, BF16)
    [(prompts, params)] = sampler.engine.calls
    assert prompts == [{"prompt_token_ids": IDS}]
    assert params.n == params.max_tokens == 1
    assert params.prompt_logprob_start == params.prompt_logprobs == 0
    assert params.skip_reading_prefix_cache and not params.detokenize
    assert params.logprobs is params.logprob_token_ids is params.prompt_logprob_token_ids is None
    assert params.stop is params.trace_decode_token_ids is None
    assert sampler.config.sampling_params["stop"] == ["\n"]
    assert sampler.config.num_generations == 3 and sampler.config.sampling_params["max_tokens"] == 8
    assert capture.precision == BF16 and capture.qsa_blocks is None
    torch.testing.assert_close(capture.token_ids, torch.tensor(IDS))
    torch.testing.assert_close(capture.logprobs, torch.tensor([-1.0, -2.0, -3.0]))


def test_compare_snapshots_by_target_position_with_flat_first_row(sampler):
    first = capture_qwen4_prompt(sampler, IDS, BF16, ple_sha256="e" * 64)
    rows = sampler.engine.output.prompt_logprobs
    rows[0] = {}  # FlatLogprobs represents the unscored first position as an empty dict.
    rows[1][7].logprob = -8.0
    rows[2][29].logprob = -2.25
    trial = replace(BF16, rollout=replace(BASE, checkpoint_format="fp8", weight_sha256="b" * 64))
    sampler.engine.output.outputs[0].finish_reason = "stop"
    other = capture_qwen4_prompt(
        sampler, IDS, trial, source_weight_sha256=BASE.weight_sha256, ple_sha256="e" * 64
    )
    report = compare_lowbit_rollout(first, other, mask=torch.tensor([False, True, True]))
    assert report["logprobs"]["first_changed_token"] == 2
    assert report["logprobs"]["max_abs"] == 0.25
    assert report["ple_sha256"] == "e" * 64
    assert report["comparison_only"] and not report["release_gate"]


@pytest.mark.parametrize(
    "ids", [[], [7], [0, -1], [0, True], [0, OFFICIAL_FINGERPRINT["vocab_size"]]]
)
def test_invalid_prompt_rejected_before_engine_construction(ids):
    sampler = VLLMSharedPrefixSampler(VLLMSamplerConfig())
    with pytest.raises(ValueError, match="token IDs"):
        capture_qwen4_prompt(sampler, ids, BF16)


@pytest.mark.parametrize("mode", ["raw_logits", "processed_logits", "processed_logprobs", None])
def test_check_effective_score_mode_before_generation(sampler, mode):
    sampler.engine.llm_engine.model_config.logprobs_mode = mode
    with pytest.raises(ValueError, match="raw_logprobs"):
        capture_qwen4_prompt(sampler, IDS, BF16)
    assert not sampler.engine.calls


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("finished", False, "finished"),
        ("outputs", [], "finished"),
        ("outputs", [SimpleNamespace(finish_reason="abort")], "finished"),
        ("outputs", [SimpleNamespace(finish_reason="error")], "finished"),
        ("num_cached_tokens", 1, "cached"),
        ("prompt_token_ids", [15, *IDS[1:]], "different prompt"),
        ("prompt_logprobs", None, "row per token"),
        ("prompt_logprobs", [None, {}, {}], "row per token"),
        ("prompt_logprobs", [{11: SimpleNamespace(logprob=-1.0)}, {}, {}, {}], "unscored"),
        ("prompt_logprobs", [None, None, {}, {}], "position 1"),
        ("prompt_logprobs", [None, {1: SimpleNamespace(logprob=-1.0)}, {}, {}], "position 1"),
    ],
)
def test_reject_incomplete_or_misaligned_output(sampler, field, value, error):
    setattr(sampler.engine.output, field, value)
    with pytest.raises(ValueError, match=error):
        capture_qwen4_prompt(sampler, IDS, BF16)


@pytest.mark.parametrize("score", [float("nan"), -float("inf"), -1e40, 0.25, None, False])
def test_reject_invalid_selected_score_even_if_top_ranked_alternative_is_valid(sampler, score):
    sampler.engine.output.prompt_logprobs[2][29].logprob = score
    with pytest.raises(ValueError, match="FP32 prompt logprob at position 2"):
        capture_qwen4_prompt(sampler, IDS, BF16)
