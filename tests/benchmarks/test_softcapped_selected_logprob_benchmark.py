# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark timing boundaries, correctness gates and report completeness."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.operators.logprob import benchmark_softcapped_selected_logprob as benchmark
from benchmarks.operators.logprob.benchmark_softcapped_selected_logprob import (
    _check_accuracy,
    _make_workload,
    build_arg_parser,
    run_benchmark,
)
from rl_engine.reference.logprob.softcapped_selected_logprob import (
    NativeSoftcappedSelectedLogprobOp,
)


@pytest.mark.parametrize("mode", ("forward", "backward", "forward_backward"))
@pytest.mark.parametrize("softcap", (1.0, 30.0))
def test_workload_timing_and_random_upstream(mode, softcap):
    logits = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    ids = torch.tensor([2, 0])
    upstream = torch.tensor([0.5, -2.0])
    native = NativeSoftcappedSelectedLogprobOp()
    gold_leaf = logits.clone().requires_grad_(True)
    expected = torch.autograd.grad(
        native(gold_leaf, ids, softcap=softcap), gold_leaf, grad_outputs=upstream
    )[0]
    calls, gradients, received_caps = [], [], []

    def observed(leaf, token_ids, *, softcap):
        calls.append(torch.is_grad_enabled())
        received_caps.append(softcap)
        if torch.is_grad_enabled() and len(calls) == 1:
            leaf.register_hook(lambda grad: gradients.append(grad.clone()))
        return native(leaf, token_ids, softcap=softcap)

    fn = _make_workload(observed, logits, ids, upstream, mode, softcap=softcap)
    assert len(calls) == (1 if mode == "backward" else 0)
    assert fn() is None and fn() is None
    assert len(calls) == (1 if mode == "backward" else 2)
    assert received_caps == [softcap] * len(calls)
    if mode == "forward":
        assert calls == [False, False] and not gradients
    else:
        assert len(gradients) == 2
        for grad in gradients:
            torch.testing.assert_close(grad, expected)
    assert logits.grad is None and not logits.requires_grad


def test_eager_baseline_does_not_use_the_ordered_reduction(monkeypatch):
    """Preserve an independent comparison for both ordered implementations."""

    from rl_engine.reference.logprob import softcapped_selected_logprob as reference

    def forbidden(*args, **kwargs):
        raise AssertionError("eager accuracy reference called the fixed-order reference")

    monkeypatch.setattr(reference.ordered, "sum", forbidden)
    monkeypatch.setattr(reference, "ordered_exp_sum", forbidden)
    monkeypatch.setattr(reference, "ordered_forward", forbidden)
    logits = torch.tensor([[1.5, -2.0, 0.5]], requires_grad=True)
    ids = torch.tensor([2])
    actual = benchmark._original_logprob(logits, ids, softcap=30.0)
    divisor = torch.tensor(30.0)
    expected = torch.log_softmax(30.0 * torch.tanh(logits / divisor), dim=-1)[:, 2]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grad = torch.autograd.grad(actual.sum(), logits)[0]
    expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_benchmark_rejects_cpu():
    args = build_arg_parser().parse_args(["--device", "cpu", "--softcap", "30"])
    with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA or AMD ROCm GPU"):
        run_benchmark(args)


def test_accuracy_gate_rejects_incorrect_output():
    """A correct gradient must not hide an output error against the FP32 reference."""
    reference = NativeSoftcappedSelectedLogprobOp()
    logits = torch.tensor([[1.0, -2.0, 3.0]])
    ids, upstream = torch.tensor([0]), torch.tensor([0.5])

    def wrong_output(x, tokens, *, softcap):
        return reference(x, tokens, softcap=softcap) + 0.1

    with pytest.raises(AssertionError):
        _check_accuracy(reference, wrong_output, logits, ids, upstream, softcap=50.0)


@pytest.mark.parametrize("mismatch", (None, "output", "gradient"))
def test_strategy_gate_checks_all_gradient_bytes(mismatch):
    """Cross-strategy checks cannot stop at identical forward values."""
    native = NativeSoftcappedSelectedLogprobOp()
    logits = torch.tensor([[1.0, -2.0, 3.0]])
    ids, upstream = torch.tensor([0]), torch.tensor([0.5])

    def alternative(x, tokens, *, softcap):
        output = native(x, tokens, softcap=softcap)
        if mismatch == "output":
            return output + 0.1
        if mismatch == "gradient":
            return output.detach() + 0.5 * (output - output.detach())
        return output

    def check():
        return _check_accuracy(
            native,
            native,
            logits,
            ids,
            upstream,
            softcap=50.0,
            strategy_candidates=(("alternative", alternative),),
        )

    if mismatch is None:
        check()
    else:
        with pytest.raises(AssertionError, match=f"Bitwise mismatch: alternative {mismatch}"):
            check()


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_accuracy_reference_keeps_fp32_gradients_and_quantized_inputs(dtype):
    """The untimed reference must not round its gradient to the candidate dtype."""
    logits = torch.tensor([[0.1, -1.3, 2.7]], dtype=dtype)
    ids, upstream = torch.tensor([0]), torch.tensor([0.5])
    native = NativeSoftcappedSelectedLogprobOp()
    seen = {}

    def observed_reference(x, tokens, *, softcap):
        seen["reference_dtype"] = x.dtype
        torch.testing.assert_close(x, logits.float(), atol=0, rtol=0)
        x.register_hook(lambda gradient: seen.update(gradient_dtype=gradient.dtype))
        return native(x, tokens, softcap=softcap)

    def observed_candidate(x, tokens, *, softcap):
        seen["candidate_dtype"] = x.dtype
        return native(x, tokens, softcap=softcap)

    _check_accuracy(observed_reference, observed_candidate, logits, ids, upstream, softcap=30.0)
    assert seen == {
        "reference_dtype": torch.float32,
        "gradient_dtype": torch.float32,
        "candidate_dtype": dtype,
    }


@pytest.mark.parametrize("deviation", (None, 0.1))
def test_forward_comparison_rotates_providers_and_keeps_round_samples(monkeypatch, deviation):
    """Every provider takes each timing position once, even for one-sample timing."""
    order = []
    received_caps = []

    def workload(op, logits, ids, upstream, mode, *, softcap):
        assert mode == "forward"
        received_caps.append(softcap)
        return op

    def measure(profiler, op):
        order.append(op)
        return {"median_ms": float(len(order)), "std_ms": deviation, "peak_extra_mib": 2.0}

    monkeypatch.setattr(benchmark, "_make_workload", workload)
    monkeypatch.setattr(benchmark, "_measure", measure)
    names = ["original", "native", "triton", "row", "parallel"]
    providers = [(name, name) for name in names]
    result = benchmark._measure_providers(
        None, providers, None, None, None, softcap=20.0, mode="forward", rounds=5
    )
    for i in range(5):
        assert order[5 * i : 5 * (i + 1)] == names[i:] + names[:i]
    assert received_caps == [20.0] * 25
    # Native is timed at positions 2, 6, 15, 19 and 23 across the five rounds.
    assert result["native"]["median_ms"] == 15.0
    for measurement in result.values():
        assert len(measurement["rounds"]) == 5
        assert measurement["std_ms"] == deviation

    order.clear()
    single = benchmark._measure_providers(
        None, providers[:3], None, None, None, softcap=20.0, mode="forward"
    )
    assert order == ["original", "native", "triton"]
    assert single["triton"] == {"median_ms": 3.0, "std_ms": deviation, "peak_extra_mib": 2.0}


def test_wide_plan_spans_the_dispatch_boundary_and_large_inputs():
    plan = benchmark._case_plan(build_arg_parser().parse_args(["--softcap", "30", "--wide"]))
    rows = [1, 16, 128, 512, 1024, 1025, 2048, 4096, 8192, 16384, 32768, 65536]
    assert plan["shapes"] == [[1, 1025]] + [[n, 262144] for n in rows]
    assert plan["case_count"] == 39
    assert plan["measurement_count"] == 117
    assert plan["provider_measurement_count"] == 351


def test_validation_covers_every_row_and_keeps_the_worst_error(monkeypatch):
    seen = []

    def check(reference, op, logits, ids, upstream, **options):
        seen.append(ids.tolist())
        assert torch.equal(logits[:, 0], ids) and torch.equal(ids, upstream)
        return {"output": {"max_abs_error": (2, 3, 1)[len(seen) - 1]}}

    monkeypatch.setattr(benchmark, "CHECK_ELEMENTS", 6)
    monkeypatch.setattr(benchmark, "_check_batch", check)
    rows = torch.arange(5)
    errors = _check_accuracy(None, None, rows[:, None].expand(5, 3), rows, rows, softcap=30)
    assert seen == [[0, 1], [2, 3], [4]]
    assert errors["output"]["max_abs_error"] == 3


@pytest.mark.parametrize("rounds", (None, 2))
def test_provider_oom_does_not_hide_other_measurements_or_errors(monkeypatch, rounds):
    def workload(op, *args, **kwargs):
        if op == "setup":
            raise torch.cuda.OutOfMemoryError
        return op

    def measure(profiler, op):
        if op == "timing":
            raise torch.cuda.OutOfMemoryError
        if op == "wrong":
            raise RuntimeError("kernel error")
        return {"median_ms": 1.0, "std_ms": None, "peak_extra_mib": 2.0}

    def run(*names):
        return benchmark._measure_providers(
            None,
            [(name, name) for name in names],
            None,
            None,
            None,
            softcap=30,
            mode="backward",
            rounds=rounds,
        )

    monkeypatch.setattr(benchmark, "_make_workload", workload)
    monkeypatch.setattr(benchmark, "_measure", measure)
    result = run("setup", "timing", "triton")
    assert result["setup"] == result["timing"] == {"status": "oom"}
    assert result["triton"]["median_ms"] == 1.0
    assert benchmark._ratio(result["setup"], result["triton"]) is None
    assert benchmark._ratio(result["triton"], result["timing"]) is None
    with pytest.raises(RuntimeError, match="kernel error"):
        run("wrong")


def test_benchmark_entry_point_runs_outside_checkout(tmp_path):
    """The relocated script must find the shared profiler and canonical reference."""
    root = Path(__file__).resolve().parents[2]
    script = root / "benchmarks/operators/logprob/benchmark_softcapped_selected_logprob.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["RL_KERNEL_LOG_STREAM"] = "stderr"
    result = subprocess.run(
        [sys.executable, str(script), "--softcap", "30", "--list-cases"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["softcap"] == 30.0
    assert plan["case_count"] == 15
    assert plan["measurement_count"] == 45
    assert not plan["compare_forward_strategies"]
    assert plan["forward_timing_rounds"] == 1
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("softcap", (1.0, 30.0))
def test_accuracy_gate_rejects_incorrect_gradient(softcap):
    class WrongGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, token_ids, softcap):
            ctx.shape = logits.shape
            return NativeSoftcappedSelectedLogprobOp()(logits, token_ids, softcap=softcap)

        @staticmethod
        def backward(ctx, grad_output):
            return torch.ones(ctx.shape, device=grad_output.device), None, None

    def candidate(logits, token_ids, *, softcap):
        return WrongGradient.apply(logits, token_ids, softcap)

    with pytest.raises(AssertionError):
        _check_accuracy(
            NativeSoftcappedSelectedLogprobOp(),
            candidate,
            torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]),
            torch.tensor([2, 0]),
            torch.tensor([0.5, -2.0]),
            softcap=softcap,
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--shapes", "0x10"],
        ["--shapes", "2x3x4"],
        ["--repeat", "0"],
        ["--rounds", "0"],
        ["--softcap", "0"],
        ["--softcap", "-1"],
        ["--softcap", "nan"],
        ["--softcap", "inf"],
    ],
)
def test_benchmark_rejects_invalid_measurements(arguments):
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--softcap", "30", *arguments])


def test_benchmark_requires_explicit_softcap():
    """Listing cases must not silently select a model's cap either."""
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--list-cases"])


def test_list_cases_needs_no_gpu_or_report_files(monkeypatch, capsys, tmp_path):
    output_dir = tmp_path / "reports"
    argv = (
        "benchmark --list-cases --compare-strategies --softcap 50 --dtypes bf16 "
        "--shapes 1x1025 16x262144 --modes forward --output-dir"
    ).split()
    monkeypatch.setattr(sys, "argv", [*argv, str(output_dir)])

    def unexpected_gpu_run(args):
        pytest.fail("--list-cases must not enter the GPU benchmark")

    monkeypatch.setattr(benchmark, "run_benchmark", unexpected_gpu_run)
    benchmark.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["softcap"] == 50.0
    assert plan["shapes"] == [[1, 1025], [16, 262144]]
    assert plan["case_count"] == plan["measurement_count"] == 2
    assert plan["modes"] == ["forward"]
    assert plan["compare_forward_strategies"]
    assert plan["forward_timing_rounds"] == 5
    assert plan["comparison_providers"] == ["original", "native", "triton", "row", "parallel"]
    assert plan["provider_measurement_count"] == 10
    assert not output_dir.exists()


@pytest.mark.parametrize("compare_strategies", (False, True))
def test_report_preserves_incomplete_status_and_slowdowns(tmp_path, compare_strategies):
    measurement = {
        "median_ms": 2.0,
        "std_ms": 0.1,
        "peak_extra_mib": 1.0,
        "round_spread_ratio": 1.1,
    }
    report = {
        "environment": {
            "gpu": "test GPU",
            "torch": "test",
            "triton": "test",
            "backend": "cuda",
            "runtime": "test",
            "warmup": 10,
            "repeat": 50,
            "seed": 415,
            "softcap": 50.0,
        },
        "case_plan": {"measurement_count": 2},
        "complete": False,
        "results": [
            {
                "dtype": "bf16",
                "shape": [1, 1025],
                "mode": "forward",
                "triton_strategy": "row",
                "original": dict(measurement, median_ms=1.0),
                "native": dict(measurement, median_ms=3.0),
                "triton": measurement,
                "speedup": 0.5,
            }
        ],
    }
    if compare_strategies:
        report["results"][0]["strategy_comparison"] = {
            "providers": {"row": measurement, "parallel": dict(measurement, median_ms=1.0)},
            "best_explicit": "parallel",
            "auto_over_best_explicit": 2.0,
        }
    benchmark._write_report(report, tmp_path)
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved == report
    markdown = (tmp_path / "report.md").read_text()
    assert "Status: incomplete; 1/2 measurements" in markdown
    assert "0.50x" in markdown and "| row |" in markdown
    assert "Softcap: 50.0" in markdown
    assert "automatic strategy selection" in markdown
    assert "no torch.compile or CUDA Graph capture" in markdown
    assert "Original ms | Native ms | Triton ms" in markdown
    assert "Speedup = Original / Triton" in markdown
    assert "FP32 device-tensor divisor" in markdown
    assert "FP32 log_softmax" in markdown
    assert "ordered sums and explicit backward" in markdown
    if compare_strategies:
        assert "Forward schedule tuning" in markdown
        assert "2.000x" in markdown
    else:
        assert "Forward schedule tuning" not in markdown
    report["results"][0].update(original={"status": "oom"}, speedup=None)
    benchmark._write_report(report, tmp_path)
    assert "| OOM | 3.000000 | 2.000000 | N/A |" in (tmp_path / "report.md").read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A CUDA or ROCm GPU is required")
@pytest.mark.parametrize("dtype", ("fp16", "bf16", "fp32"))
@pytest.mark.parametrize("softcap", (30.0, 50.0))
def test_public_auto_benchmark_gpu_smoke(tmp_path, dtype, softcap):
    options = f"--softcap {softcap} --dtypes {dtype} --shapes 3x1025 --warmup 1 --repeat 2".split()
    args = build_arg_parser().parse_args([*options, "--output-dir", str(tmp_path)])
    report = run_benchmark(args)
    assert report["environment"]["softcap"] == softcap
    assert report["environment"]["baseline"] == (
        "Original PyTorch with FP32 device-tensor division and FP32 log_softmax"
    )
    assert report["case_plan"]["softcap"] == softcap
    assert report["complete"]
    assert json.loads((tmp_path / "results.json").read_text()) == report
    assert {row["mode"] for row in report["results"]} == set(benchmark.MODES)
    assert report["environment"]["operator"] == "softcapped_selected_logprob"
    for row in report["results"]:
        assert row["triton_strategy"] == "row"
        assert row["train_inference_bitwise"]
        assert set(row["strategy_bitwise"]) == {"row", "parallel"}
        assert row["speedup"] == row["original"]["median_ms"] / row["triton"]["median_ms"]
        assert row["original"]["std_ms"] is not None
        assert set(row["native_accuracy"]) == {"output", "gradient"}
        assert row["native"]["std_ms"] is not None
        assert row["triton"]["std_ms"] is not None
        assert set(row["accuracy"]) == {"output", "gradient"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A CUDA or ROCm GPU is required")
@pytest.mark.parametrize("dtype", ("fp16", "bf16", "fp32"))
def test_forward_strategy_comparison_gpu_smoke(tmp_path, dtype):
    options = (
        f"--compare-strategies --softcap 20 --dtypes {dtype} --shapes 2x48129 --warmup 1 --repeat 1"
    ).split()
    args = build_arg_parser().parse_args([*options, "--output-dir", str(tmp_path)])
    report = run_benchmark(args)
    assert report["complete"] and len(report["results"]) == 3
    for row in report["results"]:
        assert row["triton_strategy"] == "parallel"
        if row["mode"] == "backward":
            assert "strategy_comparison" not in row
            continue
        comparison = row["strategy_comparison"]
        assert comparison["auto_over_best_explicit"] > 0
        names = {"row", "parallel"}
        assert set(comparison["providers"]) == names
        assert row["saved_statistics_bitwise"]
        for name in names:
            assert len(comparison["providers"][name]["rounds"]) == 5
            assert comparison["providers"][name]["std_ms"] is None
        for name in ("original", "native", "triton"):
            assert len(row[name]["rounds"]) == 5
    assert json.loads((tmp_path / "results.json").read_text()) == report


def test_comparison_times_the_shared_backward_only_once():
    args = build_arg_parser().parse_args(
        "--softcap 30 --compare-strategies --dtypes bf16 --shapes 2x1025 --rounds 7".split()
    )
    plan = benchmark._case_plan(args)
    assert plan["comparison_providers"] == ["original", "native", "triton", "row", "parallel"]
    assert plan["measurement_count"] == 3
    assert plan["provider_measurement_count"] == 5 + 3 + 5
    assert plan["forward_timing_rounds"] == 7

    args.modes = ["backward"]
    plan = benchmark._case_plan(args)
    assert plan["comparison_providers"] == ["original", "native", "triton"]
    assert plan["provider_measurement_count"] == 3


@pytest.mark.parametrize("statistic_delta", (0.0, 1.0))
def test_accuracy_gate_checks_saved_statistics_even_when_outputs_and_gradients_match(
    statistic_delta,
):
    """A hidden saved-state mismatch cannot pass just because this gradient ignores it."""

    class SavedStatistics(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, ids, delta):
            maximum = logits.max(dim=-1).values + delta
            ctx.save_for_backward(logits, ids, maximum, torch.zeros_like(maximum))
            return logits[:, 0].clone()

        @staticmethod
        def backward(ctx, upstream):
            gradient = torch.zeros_like(ctx.saved_tensors[0])
            gradient[:, 0] = upstream
            return gradient, None, None

    def reference(logits, ids, *, softcap):
        return logits[:, 0]

    def candidate(logits, ids, *, softcap):
        return SavedStatistics.apply(logits, ids, 0.0)

    def alternative(logits, ids, *, softcap):
        return SavedStatistics.apply(logits, ids, statistic_delta)

    def check():
        return _check_accuracy(
            reference,
            candidate,
            torch.tensor([[1.0, 2.0]]),
            torch.tensor([0]),
            torch.tensor([0.5]),
            softcap=30,
            strategy_candidates=[("alternative", alternative)],
            check_saved_statistics=True,
        )

    if statistic_delta:
        with pytest.raises(AssertionError, match="alternative row_max"):
            check()
    else:
        check()
