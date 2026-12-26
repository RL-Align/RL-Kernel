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
from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.validation.models.qwen4_lowbit_rollout import compare_lowbit_rollout

BASE = Endpoint(True, "e4m3-per16/v1", "float32", "bfloat16", "bfloat16", True, "bf16", "a" * 64)
BF16 = PrecisionPair(BASE, BASE, "bfloat16", "cuda", "disabled")
IDS = [11, 7, 29, 7]


class FakeLLM:
    def __init__(self):
        self.llm_engine = SimpleNamespace(
            model_config=SimpleNamespace(logprobs_mode="raw_logprobs", max_model_len=len(IDS) + 1)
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
    sampler.engine.apply_model = lambda fn: pytest.fail("unexpected QSA callback")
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


def test_leave_room_for_the_discarded_generation_token(sampler):
    sampler.engine.llm_engine.model_config.max_model_len = len(IDS)
    with pytest.raises(ValueError, match="max_model_len"):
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


class Indexer(torch.nn.Module):
    indexer_kv_dtype = "bf16"
    skip_topk = False

    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.raw = SimpleNamespace(
            num_actual_tokens=4,
            logical_positions=torch.tensor([0, 1, 2, 3, -1]),
            token_to_req=torch.tensor([0, 0, 0, 0, -1], dtype=torch.int32),
        )
        self.compressed = SimpleNamespace(num_decode_tokens=0)
        self.scratch = torch.full((4, 512), -1, dtype=torch.int32)

    def _metadata(self):
        return self.raw, self.compressed

    def forward(self):
        self.scratch[3, 0] = 0
        return self.scratch, None


@pytest.fixture
def qsa(sampler):
    engine = sampler.engine
    layers = {
        i: SimpleNamespace(self_attn=SimpleNamespace(indexer=Indexer(i), kv_cache_dtype="nvfp4"))
        for i, kind in enumerate(LAYER_TYPES)
        if kind == "full_attention"
    }
    indexer = layers[3].self_attn.indexer
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    engine.apply_model = lambda fn: [fn(model)]
    engine.layers = layers
    engine.get_world_size = lambda: 1
    engine.llm_engine.has_unfinished_requests = lambda: False
    engine.llm_engine.model_config.enforce_eager = True
    engine.llm_engine.vllm_config = SimpleNamespace(
        speculative_config=None, scheduler_config=SimpleNamespace(max_num_batched_tokens=4)
    )
    generate = engine.generate

    def prefill(*args):
        selected, _ = indexer()
        selected.fill_(-1)  # The next layer reuses the same storage.
        return generate(*args)

    engine.generate = prefill
    yield indexer
    assert not indexer._forward_hooks
    assert not hasattr(model, "_qw4_67_capture")


def test_observe_one_layer_before_vllm_reuses_the_selection_buffer(sampler, qsa):
    reference = capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    for layer in sampler.engine.layers.values():
        layer.self_attn.indexer.indexer_kv_dtype = "fp8"
    trial = replace(BF16, rollout=replace(BASE, qsa_indexer_dtype="fp8"))
    candidate = capture_qwen4_prompt(sampler, IDS, trial, qsa_layer=3)
    assert candidate.qsa_blocks[3][3, 0] == 0 and qsa.scratch[3, 0] == -1
    report = compare_lowbit_rollout(reference, candidate)
    assert report["qsa_by_layer"]["3"]["changed_set"] == 0


@pytest.mark.parametrize("layer,dtype", [(3, "fp8"), (7, "auto"), (39, "bfloat16")])
def test_reject_main_cache_overrides_even_outside_observed_layer(sampler, qsa, layer, dtype):
    # vLLM can resolve a layer to auto even with global kv_cache_dtype="nvfp4".
    sampler.engine.layers[layer].self_attn.kv_cache_dtype = dtype
    with pytest.raises(ValueError, match=f"main KV.*layer {layer}"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not sampler.engine.calls


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "nvfp4", "fp8_e4m3"])
def test_kv_fp4_off_requires_bf16_main_cache(sampler, qsa, dtype):
    endpoint = replace(BASE, kv_fp4=False, kv_recipe_id=None)
    precision = replace(BF16, train=endpoint, rollout=endpoint)
    for layer in sampler.engine.layers.values():
        layer.self_attn.kv_cache_dtype = dtype
    if dtype in ("auto", "bfloat16"):
        capture_qwen4_prompt(sampler, IDS, precision, qsa_layer=3)
        assert len(sampler.engine.calls) == 1
    else:
        with pytest.raises(ValueError, match="main KV"):
            capture_qwen4_prompt(sampler, IDS, precision, qsa_layer=3)
        assert not sampler.engine.calls


def test_check_other_indexers_even_when_only_layer_three_is_copied(sampler, qsa):
    sampler.engine.layers[7].self_attn.indexer.indexer_kv_dtype = "fp8"
    with pytest.raises(ValueError, match="indexer KV dtype.*layer 7"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not sampler.engine.calls


@pytest.mark.parametrize("limits", [{}, {"max_num_batched_tokens": None}])
def test_unset_batch_limit_still_checks_scheduled_tokens(sampler, qsa, limits):
    scheduler = SimpleNamespace(**limits, max_num_scheduled_tokens=len(IDS))
    sampler.engine.llm_engine.vllm_config.scheduler_config = scheduler
    captured = capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert captured.qsa_blocks[3][3, 0] == 0
    scheduler.max_num_scheduled_tokens -= 1
    with pytest.raises(ValueError, match="prefill"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert len(sampler.engine.calls) == 1


def test_scheduling_budget_can_be_smaller_than_batch_capacity(sampler, qsa):
    config = sampler.engine.llm_engine.vllm_config.scheduler_config
    config.max_num_scheduled_tokens = len(IDS) - 1
    sampler.engine.apply_model = lambda fn: pytest.fail("unexpected worker call")
    with pytest.raises(ValueError, match="prefill"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not sampler.engine.calls


def test_callback_rejection_explains_in_process_mode(sampler, qsa):
    def rejected(fn):
        raise TypeError("Object of type <class 'function'> is not serializable")

    sampler.engine.apply_model = rejected
    with pytest.raises(RuntimeError, match="VLLM_ENABLE_V1_MULTIPROCESSING=0") as exc:
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert isinstance(exc.value.__cause__, TypeError)
    assert not sampler.engine.calls


def test_unrelated_worker_type_error_propagates(sampler, qsa):
    def broken(fn):
        raise TypeError("different worker error")

    sampler.engine.apply_model = broken
    with pytest.raises(TypeError, match="different worker error"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not sampler.engine.calls


def test_reject_mislabeled_indexer_before_scoring(sampler, qsa):
    qsa.indexer_kv_dtype = "fp8"
    with pytest.raises(ValueError, match="indexer KV dtype"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not sampler.engine.calls


def test_reject_other_worker_layout_without_starting_generation(sampler, qsa):
    sampler.engine.apply_model = lambda fn: [fn(torch.nn.Identity())]
    with pytest.raises(ValueError, match="NVIDIA Qwen4Exp"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not sampler.engine.calls


def test_unreachable_worker_does_not_hide_the_generation_failure(sampler, qsa):
    original = sampler.engine.apply_model

    def disconnected(fn):
        original(fn)
        raise OSError("cleanup disconnected")

    def fail(*args):
        sampler.engine.apply_model = disconnected
        raise RuntimeError("generation failed")

    sampler.engine.generate = fail
    with pytest.raises(RuntimeError, match="generation failed") as error:
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert isinstance(error.value.__cause__, OSError)


@pytest.mark.parametrize("case", ["busy", "graph", "mtp", "batch", "parallel"])
def test_require_isolated_eager_worker(sampler, qsa, case):
    engine = sampler.engine
    config = engine.llm_engine.vllm_config
    if case == "busy":
        engine.llm_engine.has_unfinished_requests = lambda: True
    elif case == "graph":
        engine.llm_engine.model_config.enforce_eager = False
    elif case == "mtp":
        config.speculative_config = object()
    elif case == "batch":
        config.scheduler_config.max_num_batched_tokens = 3
    else:
        engine.get_world_size = lambda: 2
    with pytest.raises(ValueError, match="idle eager"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert not engine.calls


@pytest.mark.parametrize("case", ["decode", "chunk", "positions", "requests", "reuse", "dummy"])
def test_reject_unmatched_qsa_rows_outside_the_forward_hook(sampler, qsa, case):
    if case == "decode":
        qsa.compressed.num_decode_tokens = 1
    elif case == "chunk":
        qsa.raw.num_actual_tokens = 3
    elif case == "positions":
        qsa.raw.logical_positions[2] = 1
    elif case == "requests":
        qsa.raw.token_to_req[1] = 1
    elif case == "reuse":
        qsa.skip_topk = True
    else:
        qsa._metadata = lambda: None
    with pytest.raises(ValueError, match="QSA capture failed"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
    assert len(sampler.engine.calls) == 1


@pytest.mark.parametrize("count", [0, 2])
def test_require_one_indexer_invocation(sampler, qsa, count):
    def generate(*args):
        for _ in range(count):
            qsa()
        return [sampler.engine.output]

    sampler.engine.generate = generate
    with pytest.raises(ValueError, match="QSA indexer"):
        capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)


def test_remove_only_our_hook_when_generation_fails(sampler, qsa):
    calls = []
    existing = qsa.register_forward_hook(lambda *args: calls.append(True))

    def fail(*args):
        raise RuntimeError("generation failed")

    sampler.engine.generate = fail
    try:
        with pytest.raises(RuntimeError, match="generation failed"):
            capture_qwen4_prompt(sampler, IDS, BF16, qsa_layer=3)
        qsa()
        assert calls == [True]
    finally:
        existing.remove()
