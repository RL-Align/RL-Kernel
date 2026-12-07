# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import gc
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tools.validation.operators.check_lm_head_softcap_logprob import (
    CAP,
    MULTIPLIER,
    check_platform,
    error_metrics,
    fp64_vjp,
    inspect_junit,
    main,
)


@pytest.mark.parametrize("profile,capability", [("h100", (9, 0)), ("a100", (8, 0))])
def test_accepts_declared_platform(profile, capability):
    check_platform(profile, True, None, capability)


@pytest.mark.parametrize(
    "available,hip,capability",
    [
        (False, None, ()),
        (True, "6.0", (9, 0)),
        (True, None, (8, 0)),
    ],
)
def test_h100_gate_rejects_missing_or_wrong_hardware(available, hip, capability):
    with pytest.raises(RuntimeError):
        check_platform("h100", available, hip, capability)


def _junit(tmp_path, extra=""):
    path = tmp_path / "results.xml"
    path.write_text(
        "<testsuites><testsuite>"
        + "".join(
            f'<testcase name="test_triton_forward_matches_fp64_and_backward[{i}]"/>'
            for i in range(4)
        )
        + '<testcase name="test_partials_and_autograd_reject_out_of_range_targets[cuda]"/>'
        + '<testcase name="test_triton_jit_smoke"/>'
        + '<testcase name="test_triton_shared_backward_direct_empty_and_mismatched_rows"/>'
        + '<testcase name="test_triton_launches_on_input_device"/>'
        + "".join(
            f'<testcase name="test_triton_concentrated_target_gradient[{i}]"/>' for i in range(5)
        )
        + '<testcase name="test_triton_batch_invariance"/>'
        + '<testcase name="test_triton_autocast_noncontiguous_and_empty_backward"/>'
        + '<testcase name="test_gpu_model_facing_registry_entry"/>'
        + '<testcase name="test_triton_backward_reprojection_matches_forward_on_cancellation"/>'
        + "".join(
            f'<testcase name="test_triton_backward_batch_position_invariance[{i}]"/>'
            for i in range(4)
        )
        + "".join(
            f'<testcase name="test_gpu_shared_backward_crosses_row_and_vocab_tiles[{i}]"/>'
            for i in range(4)
        )
        + extra
        + "</testsuite></testsuites>"
    )
    return path


def test_missing_triton_cannot_pass(tmp_path):
    path = tmp_path / "results.xml"
    path.write_text('<testsuites><testsuite><testcase name="test_cpu"/></testsuite></testsuites>')
    with pytest.raises(RuntimeError, match="Missing required GPU tests"):
        inspect_junit(path, "h100")


def test_only_a100_profile_allows_sm90_skips(tmp_path):
    path = _junit(
        tmp_path,
        '<testcase name="test_cuda_parity"><skipped '
        'message="CUDA softcap kernel requires an SM90 device"/></testcase>',
    )
    assert inspect_junit(path, "a100")["passed"] == 25
    with pytest.raises(RuntimeError, match="Unexpected skipped"):
        inspect_junit(path, "h100")


def test_filtered_suite_cannot_substitute_parameter_count_for_coverage(tmp_path):
    path = tmp_path / "filtered.xml"
    path.write_text(
        "<testsuites><testsuite>"
        + "".join(
            f'<testcase name="test_triton_forward_matches_fp64_and_backward[{i}]"/>'
            for i in range(4)
        )
        + "</testsuite></testsuites>"
    )
    with pytest.raises(RuntimeError, match="test_triton_jit_smoke"):
        inspect_junit(path, "h100")


def test_h100_requires_cuda_tests_even_when_triton_passes(tmp_path):
    with pytest.raises(RuntimeError, match="test_cuda_triton_strict_equal"):
        inspect_junit(_junit(tmp_path), "h100")


def _cuda_junit_cases():
    cuda = "".join(
        f'<testcase name="test_cuda_triton_strict_equal_and_batch_invariance[{i}]"/>'
        for i in range(10)
    )
    cuda += "".join(
        f'<testcase name="test_cuda_{name}"/>'
        for name in (
            "forward_matches_reference",
            "rejects_ragged_d",
            "wrapper_preserves_target_range_error",
            "rejects_missing_backward_backend",
            "non_default_stream_ordering",
            "binding_rejects_target_before_int32_narrowing",
            "accepts_contiguous_unaligned_views",
            "binding_rejects_invalid_scalars",
            "backward_reprojection_matches_forward_on_cancellation",
        )
    )
    cuda += "".join(
        f'<testcase name="test_cuda_backward_batch_position_invariance[{i}]"/>' for i in range(4)
    )
    cuda += "".join(
        f'<testcase name="test_cuda_concentrated_target_gradient[{i}]"/>' for i in range(5)
    )
    return cuda


def test_complete_h100_suite_passes(tmp_path):
    assert inspect_junit(_junit(tmp_path, _cuda_junit_cases()), "h100")["passed"] == 53


@pytest.mark.parametrize(
    "profile,backend", [("a100", "triton"), ("h100", "triton"), ("h100", "cuda")]
)
@pytest.mark.parametrize("missing_count", [1, 4])
def test_missing_backward_invariance_cases_fail_acceptance(
    tmp_path, profile, backend, missing_count
):
    path = _junit(tmp_path, _cuda_junit_cases() if profile == "h100" else "")
    content = path.read_text()
    family = f"test_{backend}_backward_batch_position_invariance"
    for i in range(missing_count):
        content = content.replace(f'<testcase name="{family}[{i}]"/>', "")
    path.write_text(content)
    with pytest.raises(RuntimeError, match=family):
        inspect_junit(path, profile)


@pytest.mark.parametrize(
    "profile,family",
    [
        ("a100", "test_gpu_model_facing_registry_entry"),
        ("h100", "test_gpu_model_facing_registry_entry"),
        ("a100", "test_triton_backward_reprojection_matches_forward_on_cancellation"),
        ("h100", "test_triton_backward_reprojection_matches_forward_on_cancellation"),
        ("a100", "test_triton_launches_on_input_device"),
        ("h100", "test_cuda_binding_rejects_invalid_scalars"),
        ("h100", "test_cuda_backward_reprojection_matches_forward_on_cancellation"),
    ],
)
def test_missing_required_gpu_case_fails_acceptance(tmp_path, profile, family):
    path = _junit(tmp_path, _cuda_junit_cases() if profile == "h100" else "")
    path.write_text(path.read_text().replace(f'<testcase name="{family}"/>', ""))
    with pytest.raises(RuntimeError, match=family):
        inspect_junit(path, profile)


@pytest.mark.parametrize(
    "extra",
    [
        '<testcase name="test_triton_missing"><skipped message="triton unavailable"/></testcase>',
        '<testcase name="test_cuda_parity"><failure message="mismatch"/></testcase>',
    ],
)
def test_missing_backend_or_failure_is_not_acceptance(tmp_path, extra):
    with pytest.raises(RuntimeError):
        inspect_junit(_junit(tmp_path, extra), "a100")


def test_empty_suite_rejected(tmp_path):
    path = tmp_path / "results.xml"
    path.write_text("<testsuites/>")
    with pytest.raises(RuntimeError, match="no test cases"):
        inspect_junit(path, "h100")


def test_metrics_detect_error_and_nonfinite():
    expected = torch.tensor([1.0, -2.0, 3.0])
    with pytest.raises(RuntimeError, match="Invalid metric inputs"):
        error_metrics(expected.unsqueeze(0), expected)
    assert error_metrics(expected, expected) == {"max_abs": 0.0, "normalized_rms": 0.0}
    assert error_metrics(expected + 1, expected)["max_abs"] == 1
    with pytest.raises(RuntimeError, match="Nonfinite"):
        error_metrics(torch.full((3,), float("nan")), expected)


def _dense_fp64_vjp(hidden, weight, target, upstream, preserve_bf16_stores):
    h = hidden.detach().double().requires_grad_()
    w = weight.detach().double().requires_grad_()
    projected = h @ w.T
    if preserve_bf16_stores:
        projected = projected.bfloat16()
    scores = (CAP * torch.tanh((projected * MULTIPLIER) / CAP)).double()
    selected = scores.gather(1, target[:, None]).squeeze(1)
    if scores.size(1) == 1:
        out = selected * 0
    else:
        others = scores.scatter(1, target[:, None], float("-inf"))
        odds = torch.logsumexp(others, dim=1) - selected
        out = -torch.logaddexp(torch.zeros_like(odds), odds)
    return out.detach(), *torch.autograd.grad(out, (h, w), upstream.double())


@pytest.mark.parametrize("preserve_bf16_stores", [True, False])
@pytest.mark.parametrize("vocab,chunk", [(1, 4), (11, 1), (11, 4), (11, 16)])
def test_chunked_fp64_vjp_matches_dense(vocab, chunk, preserve_bf16_stores):
    rng = torch.Generator().manual_seed(937)
    h = torch.randn(3, 7, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(7, vocab, generator=rng, dtype=torch.bfloat16).T
    target = torch.tensor([0, vocab // 2, vocab - 1])
    upstream = torch.tensor([-0.75, 0.25, 1.0])
    actual = fp64_vjp(
        h, w, target, upstream, preserve_bf16_stores=preserve_bf16_stores, vocab_chunk=chunk
    )
    expected = _dense_fp64_vjp(h, w, target, upstream, preserve_bf16_stores)
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == torch.float64
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)


def test_fp64_oracle_bounds_weight_promotions():
    h = torch.ones(3, 7, dtype=torch.bfloat16)
    w = torch.ones(13, 7, dtype=torch.bfloat16)
    rows_promoted = []

    class TrackWeightCasts(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.ops.aten._to_copy.default and kwargs.get("dtype") == torch.float64:
                source = args[0]
                if source.untyped_storage().data_ptr() == w.untyped_storage().data_ptr():
                    rows_promoted.append(source.size(0))
            return func(*args, **kwargs)

    with TrackWeightCasts():
        fp64_vjp(h, w, torch.tensor([0, 6, 12]), torch.ones(3), vocab_chunk=4)
    assert rows_promoted and max(rows_promoted) <= 4


def test_model_semantic_and_unrounded_oracles_are_distinct():
    h = torch.tensor([[20.0]], dtype=torch.bfloat16)
    w = torch.tensor([[14.0], [15.0], [16.0]], dtype=torch.bfloat16)
    target = torch.tensor([2])
    semantic = fp64_vjp(h, w, target, torch.ones(1))
    mathematical = fp64_vjp(h, w, target, torch.ones(1), preserve_bf16_stores=False)
    assert (semantic[0] - mathematical[0]).abs().max() > 1e-3
    assert not torch.equal(semantic[1], mathematical[1])
    assert all(torch.isfinite(x).all() for x in (*semantic, *mathematical))


def test_a100_runner_loads_triton_without_importing_sm90(tmp_path, monkeypatch):
    from tools.validation.operators import check_lm_head_softcap_logprob as runner

    monkeypatch.setitem(sys.modules, "rl_engine.backends.cuda.logprob.softcap_linear_logp", None)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="test"))
    monkeypatch.setitem(
        sys.modules,
        "rl_engine.backends.shared.triton.logprob.softcap_linear_logp",
        SimpleNamespace(TritonSoftcapLinearLogpOp=object),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "A100")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=40 << 30)
    )
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(runner, "source_identity", lambda: {})
    monkeypatch.delenv("KERNEL_ALIGN_USE_FAST_MATH", raising=False)

    def stop_at_pytest(command, **kwargs):
        assert command[1:3] == ["-m", "pytest"]
        raise KeyboardInterrupt

    monkeypatch.setattr(runner.subprocess, "run", stop_at_pytest)
    output = tmp_path / "a100"
    assert runner.main(["--profile", "a100", "--output", str(output)]) == 130
    report = json.loads((output / "report.json").read_text())
    assert report["stage"] == "pytest" and "extension" not in report["environment"]


def test_cli_records_failed_preflight_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "run"
    assert main(["--profile", "h100", "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert "NVIDIA CUDA device" in report["error"]
    markdown = (output / "report.md").read_text()
    assert "failed" in markdown and "NVIDIA CUDA device" in markdown
    assert "Not measured" in markdown
    assert markdown.splitlines()[0] == "# LM-head softcap logprob validation"
    with pytest.raises(FileExistsError):
        main(["--output", str(output)])


def test_failed_run_preserves_completed_measurements(tmp_path, monkeypatch):
    from tools.validation.operators import check_lm_head_softcap_logprob as runner

    def fail_midway(args, report):
        report["stage"] = "benchmarks"
        report["benchmarks"] = [_benchmark_row("triton", 2.0)]
        raise RuntimeError("synthetic benchmark failure")

    monkeypatch.setattr(runner, "run", fail_midway)
    output = tmp_path / "partial"
    assert runner.main(["--output", str(output)]) == 1
    saved = json.loads((output / "report.json").read_text())
    assert saved["status"] == "failed" and len(saved["benchmarks"]) == 1
    md = (output / "report.md").read_text()
    assert "synthetic benchmark failure" in md
    assert "triton" in md and "2.000" in md
    assert "n/a" in md  # Missing baseline must not become a made-up speedup.


def _benchmark_row(backend, gpu_ms):
    return {
        "backend": backend,
        "N": 1,
        "mode": "forward",
        "gpu_ms_median": gpu_ms,
        "wall_ms_median": gpu_ms * 2,
        "gpu_round_median_min": gpu_ms * 0.9,
        "gpu_round_median_max": gpu_ms * 1.1,
        "extra_peak_allocated_bytes": 2**20,
        "samples": 6,
    }


@pytest.mark.parametrize(
    "profile,gpu,capability,backends,expected",
    [
        ("h100", "NVIDIA H800 PCIe", (9, 0), ("cuda", "triton"), "passed_sm90_dual_backend"),
        ("a100", "NVIDIA A800", (8, 0), ("triton",), "passed_sm80_triton_only"),
    ],
)
def test_report_names_measured_device_and_backend_scope(
    profile, gpu, capability, backends, expected
):
    from tools.validation.operators.check_lm_head_softcap_logprob import (
        _passed_status,
        render_report,
    )

    status = _passed_status(capability, backends)
    report = {
        "status": status,
        "profile": profile,
        "environment": {"gpu": gpu, "capability": capability},
    }
    assert status == expected
    md = render_report(report)
    assert md.splitlines()[0].endswith(f"{gpu} (SM{capability[0]}{capability[1]})")
    assert f"Status: **{expected}**" in md
    assert f"CLI profile: `{profile}`" in md
    assert f"on this {profile.upper()} run" not in md


def test_rendering_legacy_h800_run_preserves_archived_status():
    from tools.validation.operators.check_lm_head_softcap_logprob import render_report

    report = {
        "status": "passed_h100_dual_backend",
        "profile": "h100",
        "environment": {"gpu": "NVIDIA H800 PCIe", "capability": [9, 0]},
        "traces": {
            backend: {"forward": backend, "backward": "shared"} for backend in ("triton", "cuda")
        },
    }
    md = render_report(report)
    assert "NVIDIA H800 PCIe (SM90)" in md.splitlines()[0]
    assert "passed_sm90_dual_backend" in md and "passed_h100" not in md
    assert report["status"] == "passed_h100_dual_backend"


def test_markdown_reports_fair_baseline_and_separate_accuracy_oracles():
    from tools.validation.operators.check_lm_head_softcap_logprob import render_report

    metrics = {"max_abs": 0.001, "normalized_rms": 0.002}
    report = {
        "status": "passed_sm80_triton_only",
        "profile": "a100",
        "correctness": {
            "triton": {
                "forward": metrics,
                "dhidden": metrics,
                "dweight": metrics,
                "unrounded_fp64_diagnostic": {"forward": metrics},
            }
        },
        "benchmarks": [
            _benchmark_row("triton", 4),
            _benchmark_row("native_bf16", 2),
            _benchmark_row("native_fp32", 8),
        ],
        "pytest": {
            "passed": 10,
            "skipped_sm90": ["test_cuda_only"],
            "passed_families": {"test_triton_backward_batch_position_invariance": 4},
        },
    }
    md = render_report(report)
    assert "0.500x" in md and "2.000x" in md
    assert "Model-semantic" in md and "Unrounded FP64" in md
    assert "test_triton_backward_batch_position_invariance: 4" in md
    assert "test_cuda_only" in md and "not evaluated" in md


def test_markdown_omits_ratio_for_zero_gpu_time():
    from tools.validation.operators.check_lm_head_softcap_logprob import render_report

    report = {
        "profile": "h100",
        "status": "failed",
        "benchmarks": [_benchmark_row("native_bf16", 2), _benchmark_row("triton", 0)],
    }
    row = next(line for line in render_report(report).splitlines() if line.startswith("| triton |"))
    assert "| n/a | n/a |" in row


def test_timing_summary_retains_rounds_and_detects_invalid_samples():
    from tools.validation.operators.check_lm_head_softcap_logprob import summarize_timings

    rounds = [
        {
            "gpu_ms": [1.0, 3.0],
            "wall_ms": [2.0, 6.0],
            "extra_peak_bytes": [10, 20],
            "peak_bytes": [100, 120],
        },
        {
            "gpu_ms": [3.0, 5.0],
            "wall_ms": [6.0, 10.0],
            "extra_peak_bytes": [30, 40],
            "peak_bytes": [130, 140],
        },
    ]
    summary = summarize_timings(rounds)
    assert summary["gpu_ms_median"] == 3
    assert summary["gpu_round_median_min"] == 2 and summary["gpu_round_median_max"] == 4
    assert summary["extra_peak_allocated_bytes"] == 40 and summary["samples"] == 4
    assert summary["rounds"] == rounds
    rounds[0]["gpu_ms"][0] = float("nan")
    with pytest.raises(RuntimeError, match="Invalid"):
        summarize_timings(rounds)


def test_interruption_writes_failed_report(tmp_path, monkeypatch):
    from tools.validation.operators import check_lm_head_softcap_logprob as runner

    def interrupt(args, report):
        report["stage"] = "correctness"
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "run", interrupt)
    output = tmp_path / "interrupted"
    assert runner.main(["--output", str(output)]) == 130
    assert json.loads((output / "report.json").read_text())["status"] == "failed"
    assert "Interrupted" in (output / "report.md").read_text()


@pytest.mark.parametrize("mode", ["forward", "backward", "forward_backward"])
def test_benchmark_modes_and_samples_with_fake_cuda_timers(monkeypatch, mode):
    from tools.validation.operators import check_lm_head_softcap_logprob as runner

    # CPU tensors exercise the real autograd path; these timer values are synthetic.
    state = {"events": 0, "timing": False, "calls": 0}

    class Event:
        def __init__(self, **kwargs):
            self.start = state["events"] % 2 == 0
            state["events"] += 1

        def record(self):
            state["timing"] = self.start

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 1.5

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 100)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 120)
    monkeypatch.setattr(runner, "BENCHMARK_ROUNDS", 2)
    monkeypatch.setattr(runner, "BENCHMARK_SAMPLES", 3)
    monkeypatch.setattr(runner, "BENCHMARK_WARMUP_SECONDS", 0)

    def op(h, w, t, **kwargs):
        assert state["timing"] == (mode != "backward")
        state["calls"] += 1
        return (h @ w.T).gather(1, t[:, None]).squeeze(1)

    before = gc.isenabled()
    h, w, t = torch.ones(2, 2), torch.ones(3, 2), torch.tensor([0, 1])
    summary = runner.benchmark(op, h, w, t, mode)
    assert summary["samples"] == 6 and state["calls"] == 6
    assert summary["gpu_ms_median"] == 1.5 and summary["extra_peak_allocated_bytes"] == 20
    assert gc.isenabled() == before

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic operator failure")

    with pytest.raises(RuntimeError, match="synthetic operator"):
        runner.benchmark(fail, h, w, t, mode)
    assert gc.isenabled() == before


def test_missing_cross_tile_regression_fails_acceptance(tmp_path):
    path = _junit(tmp_path)
    family = "test_gpu_shared_backward_crosses_row_and_vocab_tiles"
    path.write_text(path.read_text().replace(f'<testcase name="{family}[3]"/>', ""))
    with pytest.raises(RuntimeError, match=family):
        inspect_junit(path, "a100")


def test_cpu_target_range_case_cannot_substitute_for_gpu(tmp_path):
    path = _junit(tmp_path)
    path.write_text(path.read_text().replace("range_targets[cuda]", "range_targets[cpu]"))
    with pytest.raises(RuntimeError, match="GPU target-range"):
        inspect_junit(path, "a100")
