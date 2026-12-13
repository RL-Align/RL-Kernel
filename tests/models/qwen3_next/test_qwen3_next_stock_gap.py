# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks of the stock train-rollout logprob gap: inputs, packing, merging and metrics."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.models.qwen3_next import qwen3_next_stock_gap as gap
from benchmarks.models.qwen3_next import stock_gap_cases as cases
from benchmarks.models.qwen3_next.e2e_bench_cases import synthetic_row


def _row(**values):
    return {token: SimpleNamespace(logprob=value) for token, value in values.items()}


def test_workloads_fit_their_engine_length():
    synthetic = cases.GAP_WORKLOADS["synthetic"]
    assert synthetic["prompt_length"] + synthetic["max_tokens"] <= synthetic["max_model_len"]
    assert [count for _, count in synthetic["groups"]] == [1, 16, 64]
    assert cases.GAP_WORKLOADS["gsm8k"]["groups"] == [("gsm8k-64", 64)]
    assert not cases.GAP_WORKLOADS["gsm8k"]["ignore_eos"]


def test_synthetic_prompts_are_the_speed_tests_long_prompts():
    rows = cases.synthetic_prompts(16, 512)
    assert rows[0] == cases.synthetic_prompts(1, 512)[0] == synthetic_row(512, 0)
    assert len(set(map(tuple, rows))) == 16 and all(len(row) == 512 for row in rows)


def test_gsm8k_questions_take_the_first_indices_in_order():
    lines = [json.dumps({"index": i, "question": f"q{i}"}) for i in (2, 0, 1, 3)]
    assert cases.gsm8k_questions(lines, 3) == ["q0", "q1", "q2"]
    with pytest.raises(ValueError, match="in order"):
        cases.gsm8k_questions(lines[:2], 3)


class _Tokenizer:
    def __init__(self, result):
        self.result, self.seen = result, None

    def apply_chat_template(self, messages, **kwargs):
        self.seen = (messages, kwargs)
        return self.result


@pytest.mark.parametrize("result", [[1, 2, 3], {"input_ids": [1, 2, 3]}])
def test_chat_prompt_is_one_user_turn_with_the_reasoning_suffix(result):
    tokenizer = _Tokenizer(result)
    assert cases.chat_prompt_ids(tokenizer, "How many?") == [1, 2, 3]
    messages, kwargs = tokenizer.seen
    assert messages == [{"role": "user", "content": "How many?" + cases.GSM8K_SUFFIX}]
    assert kwargs == {"add_generation_prompt": True, "tokenize": True}


def test_sampled_logprobs_take_the_sampled_token_of_each_step():
    rows = [_row(**{"5": -0.5}), _row(**{"7": -1.25})]
    rows = [{int(k): v for k, v in row.items()} for row in rows]
    assert cases.sampled_logprobs([5, 7], rows) == [-0.5, -1.25]
    with pytest.raises(ValueError, match="sampled token"):
        cases.sampled_logprobs([5, 8], rows)
    with pytest.raises(ValueError, match="per generated token"):
        cases.sampled_logprobs([5], rows)


def test_prompt_logprobs_skip_the_prompt_and_keep_the_response():
    # vLLM's first prompt row is None; row i scores token i of prompt + response.
    rows = [
        None,
        {11: SimpleNamespace(logprob=-9.0)},
        {5: SimpleNamespace(logprob=-0.75)},
        {7: SimpleNamespace(logprob=-2.0)},
    ]
    assert cases.prompt_logprobs_of_response(2, [5, 7], rows) == [-0.75, -2.0]
    with pytest.raises(ValueError, match="its own token"):
        cases.prompt_logprobs_of_response(2, [5, 8], rows)
    with pytest.raises(ValueError, match="per prompt token"):
        cases.prompt_logprobs_of_response(1, [5, 7], rows)


def test_micro_batches_give_every_rank_the_same_number_of_forwards():
    plan = cases.micro_batches(list(range(5)), 4, 2)
    assert plan == [[[0, 2], [1, 3]], [[4], None]]
    assert cases.micro_batches([0], 16, 1) == [[[0]]]
    seen = sorted(i for forward in plan for part in forward if part for i in part)
    assert seen == list(range(5))


def test_packed_positions_predict_each_response_token():
    positions, spans = cases.packed_positions([3, 2], [5, 4])
    # Sequence 0 occupies rows 0-4 (prompt 0-2), sequence 1 rows 5-8 (prompt 5-6).
    assert positions == [2, 3, 6, 7]
    assert spans == [(0, 2), (2, 4)]
    with pytest.raises(ValueError, match="response token"):
        cases.packed_positions([4], [4])


def test_pair_metrics_of_identical_sides_are_zero():
    rows = [[-0.5, -1.0], [-2.0]]
    result = cases.pair_metrics(rows, [list(row) for row in rows])
    assert result["tokens"] == 3 and result["bitwise_equal_fraction"] == 1.0
    assert result["abs_delta"]["max"] == 0.0 and result["kl_k1"] == 0.0 == result["kl_k3"]
    assert result["sequence_ratio_outside_band_fraction"] == 0.0


def test_pair_metrics_measure_delta_b_minus_a():
    a = [[math.log(0.5), math.log(0.5)]]
    b = [[math.log(0.25), math.log(0.5)]]
    result = cases.pair_metrics(a, b)
    delta = math.log(0.5)
    assert result["bitwise_equal_fraction"] == 0.5
    assert result["abs_delta"]["max"] == pytest.approx(-delta)
    assert result["abs_delta"]["p50"] == 0.0
    assert result["kl_k1"] == pytest.approx(-delta / 2)
    assert result["kl_k3"] == pytest.approx((math.expm1(delta) - delta) / 2)
    assert result["abs_prob_delta_mean"] == pytest.approx(0.125)
    assert result["prob_delta_over_threshold_fraction"] == 0.5
    # A ratio of exactly 1/2 is inside the band; the sequence ratio is 1/2 as well.
    assert result["token_ratio_outside_band_fraction"] == 0.0
    assert result["sequence_ratio_outside_band_fraction"] == 0.0
    assert result["by_position"] == [
        {
            "start": 0,
            "tokens": 2,
            "abs_delta_mean": pytest.approx(-delta / 2),
            "abs_delta_max": pytest.approx(-delta),
        }
    ]


def test_pair_metrics_bucket_by_response_position():
    a = [[0.0] * 130]
    b = [[0.0] * 64 + [-0.1] * 66]
    buckets = cases.pair_metrics(a, b)["by_position"]
    assert [bucket["start"] for bucket in buckets] == [0, 64, 128]
    assert buckets[0]["abs_delta_max"] == 0.0 and buckets[2]["tokens"] == 2
    assert buckets[1]["abs_delta_mean"] == pytest.approx(0.1)


def test_pair_metrics_refuse_different_tokens():
    with pytest.raises(ValueError, match="same tokens"):
        cases.pair_metrics([[0.0, 0.0]], [[0.0]])


def test_repeat_compares_logprobs_over_the_common_prefix_only():
    result = cases.repeat_metrics(
        [[1, 2, 3], [4, 5]],
        [[-0.1, -0.2, -0.3], [-1.0, -2.0]],
        [[1, 2, 3], [4, 6]],
        [[-0.1, -0.2, -0.3], [-1.5, -9.0]],
    )
    assert result["identical_token_sequences"] == 1
    assert result["first_divergence_positions"] == [1]
    # The second sequence contributes its first token only (-1.0 vs -1.5).
    assert result["common_prefix"]["tokens"] == 4
    assert result["common_prefix"]["abs_delta"]["max"] == pytest.approx(0.5)


def _tokens(responses):
    return {"groups": {"g": {"prompts": [[1]] * len(responses), "responses": responses}}}


def test_merge_takes_each_sequence_once_from_the_data_parallel_owners():
    data = _tokens([[5, 6], [7], [8]])
    records = [
        {"provider": "p.f", "groups": {"g": {"0": [-1.0, -2.0], "2": [-3.0]}}},
        {"provider": "p.f", "groups": {"g": {"1": [-4.0]}}},
    ]
    provider, merged = gap.merge_rank_scores(records, data)
    assert provider == "p.f" and merged == {"g": [[-1.0, -2.0], [-4.0], [-3.0]]}


@pytest.mark.parametrize(
    "records, message",
    [
        (
            [
                {"provider": "a", "groups": {"g": {"0": [-1.0]}}},
                {"provider": "b", "groups": {"g": {"1": [-1.0]}}},
            ],
            "different logprob providers",
        ),
        ([{"provider": "a", "groups": {"g": {"0": [-1.0]}}}], "scored 1 of 2"),
        (
            [{"provider": "a", "groups": {"g": {"0": [-1.0], "1": [-1.0, -2.0]}}}],
            "wrong number of logprobs",
        ),
        (
            [
                {"provider": "a", "groups": {"g": {"0": [-1.0], "1": [-2.0]}}},
                {"provider": "a", "groups": {"g": {"1": [-2.5]}}},
            ],
            "differently",
        ),
    ],
)
def test_merge_refuses_missing_extra_or_conflicting_scores(records, message):
    with pytest.raises(RuntimeError, match=message):
        gap.merge_rank_scores(records, _tokens([[5], [7]]))


def test_steps_run_stock_rollouts_stock_and_strict_replay():
    assert gap.STEPS == {
        "rollout-primary": ("rollout", "native_graph"),
        "rollout-repeat": ("rollout", "native_graph"),
        "replay-native": ("replay", "native"),
        "replay-strict": ("replay", "strict"),
    }


def test_each_step_gets_its_own_vllm_compile_cache(tmp_path):
    base = {"PATH": "/bin", "VLLM_CACHE_ROOT": "/home/shared"}
    first = gap.step_environment(base, tmp_path, "rollout-primary", "synthetic")
    second = gap.step_environment(base, tmp_path, "rollout-repeat", "synthetic")
    assert first["VLLM_CACHE_ROOT"] != second["VLLM_CACHE_ROOT"]
    assert first["VLLM_CACHE_ROOT"].startswith(str(tmp_path))
    assert base["VLLM_CACHE_ROOT"] == "/home/shared"


def test_only_rollout_steps_turn_off_the_static_launcher_and_aot_compile(tmp_path):
    base = {"PATH": "/bin"}
    for step in ("rollout-primary", "rollout-repeat"):
        env = gap.step_environment(base, tmp_path, step, "gsm8k")
        assert env["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] == "0"
        assert env["VLLM_USE_AOT_COMPILE"] == "0"
    env = gap.step_environment(base, tmp_path, "replay-native", "gsm8k")
    assert "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER" not in env
    assert "VLLM_USE_AOT_COMPILE" not in env


def test_vllm_cache_option_is_optional():
    assert gap.parse_args(["--run", "r", "--out", "o"]).vllm_cache is None
    args = gap.parse_args(["--run", "r", "--out", "o", "--vllm-cache", "/tmp/x"])
    assert args.vllm_cache == Path("/tmp/x")


def test_engine_is_the_speed_tests_stock_graph_engine_at_this_length():
    manifest = {"checkpoint": "/ckpt", "topology": {"ep": 1}}
    arguments = gap.engine_arguments(manifest, "gsm8k")
    assert arguments["enforce_eager"] is False and arguments["tensor_parallel_size"] == 4
    assert arguments["max_model_len"] == 2048 and arguments["enable_prefix_caching"] is False
    assert arguments["generation_config"] == "vllm"


def test_analyze_reports_every_pair_per_group_and_pooled():
    prompts = {"g": [[1, 2], [3]]}
    primary = {
        "groups": {
            "g": {
                "responses": [[5, 6], [7]],
                "finish_reasons": ["stop", "length"],
                "vllm_decode": [[-0.5, -1.0], [-2.0]],
                "vllm_prefill": [[-0.5, -1.0], [-2.5]],
            }
        }
    }
    repeat = {"groups": {"g": {"responses": [[5, 6], [7]], "vllm_decode": [[-0.5, -1.0], [-2.0]]}}}
    native = {"groups": {"g": [[-0.5, -1.25], [-2.0]]}}
    strict = {"groups": {"g": [[-0.5, -1.0], [-2.0]]}}
    report = gap.analyze(primary, repeat, native, strict, prompts)
    group = report["groups"]["g"]
    assert set(group["pairs"]) == {name for name, _, _ in cases.PAIRS} == set(report["all"])
    assert group["finish_reasons"] == {"length": 1, "stop": 1}
    assert group["response_tokens"] == [2, 1]
    assert group["pairs"]["rollout_vs_strict"]["bitwise_equal_fraction"] == 1.0
    assert group["pairs"]["rollout_vs_stock_trainer"]["abs_delta"]["max"] == 0.25
    assert group["rollout_repeat"]["identical_token_sequences"] == 2


def test_cli_needs_run_and_out_or_a_complete_step():
    with pytest.raises(SystemExit):
        gap.parse_args(["--out", "x"])
    with pytest.raises(SystemExit):
        gap.parse_args(["--step", "replay-native", "--workload", "gsm8k"])
    args = gap.parse_args(["--run", "r", "--out", "o"])
    assert args.workloads == ["synthetic", "gsm8k"] and args.micro_batch == 16
