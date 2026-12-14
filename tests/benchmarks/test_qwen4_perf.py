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
        )
        for i, (seconds, peak) in enumerate([(99, 19), (1, 2), (4, 3)])
    ]
    native = dict(engine="veomni", config=config, steps=steps)
    return native, dict(deepcopy(native), engine="rlkernel")


def test_duration_weighted_rate_and_core_timings():
    native, rlk = run_pair()
    rlk["steps"][2]["seconds"] = 9
    rlk["steps"][1]["peak_bytes"][0] = 5 * 2**30
    report = compare(native, rlk, warmup=1)
    assert report["veomni"] == dict(
        steps=2,
        tokens_per_s=2,
        grpo_steps_per_s=0.4,
        median_step_s=2.5,
        median_prefill_ms=250,
        median_decode_ms=500,
        median_decode_ms_per_token=250,
        peak_allocated_gib=3,
    )
    assert report["throughput_ratio"] == 0.5
    assert report["peak_delta_gib"] == 2


@pytest.mark.parametrize("field", ["layout", "sampling", "gpus", "revisions", "precision"])
def test_unmatched_runs(field):
    native, rlk = run_pair()
    rlk["config"][field] = "different"
    with pytest.raises(ValueError, match="configuration"):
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
