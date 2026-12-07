"""CPU tests for timing and memory aggregation."""

import pytest

from tools.validation.kimi_k31_perf_report import summarize


def row(step, seconds, tokens):
    return dict(schema="kimi-k31.perf-step.v1", run_id="n", step=step,
                clock="synchronized_wall", step_s=seconds,
                rollout_s=seconds / 2, train_s=seconds / 3, logprob_s=1, sync_s=1,
                generated_tokens=tokens, optimized_tokens=tokens,
                peak_hbm_bytes_by_rank=[2**30, 2 * 2**30],
                peak_host_bytes_by_node=[3 * 2**30])


def test_weighted_throughput():
    result = summarize([row(0, 100, 1), row(1, 10, 100), row(2, 30, 900)], "n", 2, 1, 1)
    assert result["generated_tokens_per_e2e_s"] == 25
    assert result["median_step_s"] == 20
    assert result["peak_hbm_gib_per_rank"] == 2
    assert result["measured_gpu_hours"] == pytest.approx(80 / 3600)


@pytest.mark.parametrize("change", [
    {"step_s": float("nan")}, {"peak_hbm_bytes_by_rank": [1]},
    {"run_id": "other"}, {"generated_tokens": 0}, {"clock": "unsynced"},
    {"step": False}, {"peak_host_bytes_by_node": [1.5]},
])
def test_invalid_record(change):
    with pytest.raises(ValueError):
        summarize([row(0, 10, 100) | change], "n", 2, 1, 0)


def test_empty_measured_window():
    with pytest.raises(ValueError):
        summarize([row(0, 10, 100)], "n", 2, 1, 1)
