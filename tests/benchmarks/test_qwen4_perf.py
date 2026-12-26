# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.e2e.qwen4_perf import compare, measure_step


def run_pair():
    endpoint = dict(
        kv_fp4=True,
        kv_recipe_id="e4m3-per16/test",
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256="a" * 64,
    )
    precision = dict(
        train=endpoint,
        rollout=endpoint,
        backend="cuda",
        rollout_expert_dtype="bfloat16",
        monokernel="disabled",
    )
    config = dict(
        gpus=["gpu0", "gpu1"],
        layout={"tp": 2},
        vllm=[
            dict(
                max_num_seqs=1,
                max_num_batched_tokens=2400,
                chunked_prefill=True,
                enforce_eager=True,
                graph_mode="NONE",
                kv_cache_dtype="nvfp4",
                kv_cache_dtype_skip_layers=[],
                prefix_caching=True,
                tp=2,
                pp=1,
                dp=1,
            )
        ],
        nvml_poll_ms=20,
        sampling={"temperature": 1.0},
        grpo={"seed": 1},
        environment={"torch": "test"},
        revisions={"verl": "test"},
        precision=precision,
        r3=True,
        mtp=False,
    )
    request = SimpleNamespace(
        finished=True,
        prompt_token_ids=[11, 12],
        outputs=[SimpleNamespace(token_ids=[5, 4, 3])],
        metrics=SimpleNamespace(
            scheduled_ts=10,
            first_token_ts=10.25,
            last_token_ts=10.75,
            num_preemptions=0,
            is_corrupted=False,
            arrival_time=1700000000,
        ),
    )
    steps = [
        measure_step(
            i,
            {"perf/total_num_tokens": 5, "perf/time_per_step": seconds},
            [request],
            [2**30, peak * 2**30],
            device_bytes=[4 * 2**30, 8 * 2**30],
            concurrency=[1],
        )
        for i, (seconds, peak) in enumerate([(99, 19), (1, 2), (4, 3)])
    ]
    native = dict(
        engine="veomni",
        config=config,
        steps=steps,
        actor_settings=dict(
            fsdp_size=-1,
            ulysses_parallel_size=1,
            expert_parallel_size=1,
            ple_parallel_size=1,
            param_offload=False,
            optimizer_offload=False,
            mixed_precision=False,
            freeze_ple_embeddings=True,
            frozen_ple_dtype="bfloat16",
            enable_fsdp_offload=False,
            enable_async_activation_offload=False,
            router_replay="R3",
        ),
    )
    return native, dict(deepcopy(native), engine="rlkernel")


def test_duration_weighted_rate_and_core_timings():
    native, rlk = run_pair()
    rlk["steps"][2]["seconds"] = 9
    rlk["steps"][1]["peak_bytes"][0] = 5 * 2**30
    report = compare(native, rlk, warmup=1, repeat_native=deepcopy(native))
    assert report["veomni"] == dict(
        steps=2,
        tokens_per_s=2,
        grpo_steps_per_s=0.4,
        median_step_s=2.5,
        step_seconds=[1, 4],
        step_tokens_per_s=[5, 1.25],
        sampled_device_peak_gib=8,
        median_prefill_ms=250,
        median_decode_ms=500,
        median_decode_ms_per_token=250,
        peak_allocated_gib=3,
    )
    assert report["throughput_ratio"] == report["throughput_ratio_vs_repeat"] == 0.5
    assert report["sampled_device_peak_delta_gib"] == 0
    assert report["actor_peak_delta_gib"] == 2


@pytest.mark.parametrize("field", ["layout", "sampling", "gpus", "revisions", "precision", "vllm"])
def test_unmatched_runs(field):
    native, rlk = run_pair()
    rlk["config"][field] = "different"
    with pytest.raises(ValueError, match="configuration"):
        compare(native, rlk)


def test_matching_runs_must_also_match_the_precision_profile():
    native, rlk = run_pair()
    for run in (native, rlk):
        run["config"]["vllm"][0]["kv_cache_dtype"] = "auto"
    with pytest.raises(ValueError, match="NVFP4"):
        compare(native, rlk)

    for run in (native, rlk):
        run["config"]["vllm"][0].update(kv_cache_dtype="nvfp4", kv_cache_dtype_skip_layers=["3"])
    with pytest.raises(ValueError, match="NVFP4"):
        compare(native, rlk)

    for run in (native, rlk):
        run["config"]["vllm"][0]["kv_cache_dtype_skip_layers"] = ["0"]
        run["actor_settings"]["freeze_ple_embeddings"] = False
    with pytest.raises(ValueError, match="PLE"):
        compare(native, rlk)


def test_invalid_timings_and_unpaired_work():
    native, rlk = run_pair()
    step = rlk["steps"][0]
    step["requests"][0]["decode_s"] = float("nan")
    with pytest.raises(ValueError, match="decode"):
        compare(native, rlk)
    step["requests"][0].update(decode_s=1, prompt_sha256="b" * 64)
    with pytest.raises(ValueError, match="workload"):
        compare(native, rlk, warmup=1)
    with pytest.raises(ValueError, match="warmup"):
        compare(native, native | {"engine": "rlkernel"}, warmup=3)


def test_reject_unequal_concurrency_and_actor_layout():
    native, rlk = run_pair()
    rlk["steps"][0]["concurrency"] = [2]
    with pytest.raises(ValueError, match="workload"):
        compare(native, rlk)
    rlk["actor_settings"]["expert_parallel_size"] = 2
    with pytest.raises(ValueError, match="expert_parallel_size"):
        compare(native, rlk)

    for run in (native, rlk):
        del run["config"]["vllm"][0]["graph_mode"]
    with pytest.raises(ValueError, match="live vLLM"):
        compare(native, rlk)
