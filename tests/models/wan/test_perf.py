# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.models.wan import fixture_fingerprint, require_fixture
from rl_engine.validation.models.wan_perf import Arm, compare, compare_modes, paired_report

NAMES = ("native", "aligned", "strict")


def build(mode, events, digest="a" * 64):
    def bind(name):
        def step():
            events.append((mode, name))

        return Arm(digest, mode, step, step, step, step)

    return {name: bind(name) for name in NAMES}


@pytest.mark.parametrize("fixture", ["wan13-short", "wan13-long", "wan5-recipe"])
def test_protocol(monkeypatch, fixture):
    checkpoint = "wan2.2-ti2v-5b" if fixture == "wan5-recipe" else "wan2.1-t2v-1.3b"
    digest = fixture_fingerprint(require_fixture(fixture, checkpoint))
    events = []
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 10)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 30)
    ticks = iter(range(10000))
    monkeypatch.setattr(
        "rl_engine.validation.models.native_reference.perf_counter", lambda: next(ticks)
    )
    report = compare_modes(fixture, "strict", lambda mode: build(mode, events, digest))
    json.dumps(report, allow_nan=False)
    expected = []
    for mode in ("eager", "compile"):
        expected.extend((mode, name) for name in NAMES)
        stats = report[mode]["measurements"]
        assert stats["first_request"]["step_ms"]["native"] == [1000]
        for field in ("denoise", "train", "optimizer"):
            for order in (NAMES, NAMES[::-1], NAMES):
                expected.extend((mode, name) for name in order for _ in range(25))
            assert stats[field]["peak_extra_bytes"]["aligned"] == 20
            assert stats[field]["ratio_to_native"]["strict"] == 1
            assert len(stats[field]["step_ms"]["native"]) == 60
    assert events == expected


@pytest.mark.parametrize("fault", ["arm", "mode", "digest"])
def test_refuse_mixed_comparison(fault):
    arms = build("eager", [])
    if fault == "arm":
        del arms["aligned"]
    elif fault == "mode":
        arms["native"] = replace(arms["native"], compile_mode="compile")
    else:
        arms["strict"] = replace(arms["strict"], inputs_sha256="b" * 64)
    with pytest.raises(ValueError):
        compare("wan13-short", "strict", "eager", arms)


@pytest.mark.parametrize("fault", [None, "seed", "count", "order", "digest", "nan", "plan"])
def test_signoff(fault):
    def run(name, seed, n):
        rows = [dict(step=i, reward=-1.0, seconds=1.0) for i in range(n)]
        for row in rows:
            row["rollout_corr/logprob_abs_diff_max"] = 0.125
        result = dict(seed=seed, inputs_sha256="a" * 64, updates=rows)
        if name == "strict":
            if fault == "seed":
                result["seed"] += 1
            if fault == "count":
                rows.pop()
            if fault == "order":
                rows.reverse()
            if fault == "digest":
                result["inputs_sha256"] = "b" * 64
            if fault == "nan":
                rows[0]["reward"] = float("nan")
        return result

    if fault:
        with pytest.raises(ValueError):
            paired_report([1, 2, 2 if fault == "plan" else 3], 4, run)
    else:
        report = paired_report([1, 2, 3], 4, run)
        assert [x["seed"] for x in report["results"]] == [1, 2, 3]
        assert report["results"][2]["observations"]["strict"][-1]["reward"] == -1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA timing smoke test")
def test_cuda_comparison():
    x = torch.ones(32, device="cuda", requires_grad=True)

    def bind(mode):
        def denoise(x):
            return x.square()

        fn = torch.compile(denoise) if mode == "compile" else denoise

        def step():
            fn(x)

        def train():
            torch.autograd.grad(fn(x).sum(), x)

        state = torch.zeros_like(x)
        return {
            name: Arm("a" * 64, mode, step, step, train, lambda: state.add_(1)) for name in NAMES
        }

    report = compare_modes("synthetic", "smoke", bind)
    for result in report.values():
        assert result["measurements"]["train"]["peak_extra_bytes"]["strict"] > 0


def test_ratio_and_mode_identity(monkeypatch):
    def measure(steps, **kwargs):
        times = dict(native=2.0, aligned=1.0, strict=3.0)
        return dict(
            median_ms=times,
            step_ms={k: [v] for k, v in times.items()},
            peak_allocated_bytes=dict(native=8, aligned=12, strict=4),
        )

    monkeypatch.setattr("rl_engine.validation.models.wan_perf.measure_steps", measure)
    stats = compare("wan13-short", "strict", "eager", build("eager", []))["measurements"]["train"]
    assert stats["ratio_to_native"]["strict"] == 1.5
    assert stats["peak_ratio_to_native"]["strict"] == 0.5
    with pytest.raises(ValueError, match="between modes"):
        compare_modes("wan13-short", "strict", lambda mode: build(mode, [], mode[0] * 64))
