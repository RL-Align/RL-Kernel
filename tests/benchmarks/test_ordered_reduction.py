# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check reproducible workloads, case discovery and timing dispatch on CPU."""

from enum import Enum
from functools import partial
from unittest.mock import Mock, call

import pytest
import torch

from benchmarks.operators.reduction import benchmark_ordered_reduction as benchmark
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

pytestmark = pytest.mark.unit


class _ExampleOrdering(str, Enum):
    """Two test-only orderings with distinct values for tracing provider calls."""

    FIRST = "first"
    SECOND = "second"


def test_list_inputs_covers_full_matrix(capsys, monkeypatch):
    """Enumerate every timed shape without generating large random batches."""
    monkeypatch.setattr(torch, "randn", Mock(side_effect=AssertionError("unexpected allocation")))
    benchmark.main(["--list-inputs"])
    header, *cases = capsys.readouterr().out.splitlines()
    assert header == "rows source_length padded_width dtype column_stride"
    lengths = (16, 32, 64, 128, 255, 256, 257, 512, 513, 1024, 2048, 4096, 8192, 16384, 32768)
    expected = {
        f"{rows} {length} {1 << (length - 1).bit_length()} {dtype} {stride}"
        for length in lengths
        for rows in (1, 8, 32, 128, 512, 2048)
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
        for stride in (1, 2)
    }
    assert len(cases) == len(expected) == 540
    assert set(cases) == expected


@pytest.mark.parametrize(("operation", "padding"), [("sum", 0), ("add", 0), ("mul", 1), ("sub", 0)])
def test_benchmark_inputs_share_values_across_layouts(operation, padding, monkeypatch):
    """Check the seeded values, casts and padding on a small set of real tensors."""
    widths = [(16, 16), (255, 256), (256, 256), (257, 512), (513, 1024), (4096, 4096)]
    monkeypatch.setattr(benchmark, "_LENGTHS", tuple(length for length, _ in widths))
    monkeypatch.setattr(benchmark, "_ROW_COUNTS", (1, 8, 32))
    inputs = {
        (length, x.shape[0], x.dtype, x.stride(-1)): x
        for length, x in benchmark.benchmark_inputs(operation)
    }
    assert len(inputs) == len(widths) * 3 * 3 * 2  # Row counts, dtypes and column strides.
    generator = torch.Generator(device="cpu").manual_seed(0)
    for length, width in widths:
        source = torch.randn(32, length, generator=generator, dtype=torch.float32, device="cpu")
        if operation == "mul":
            source = 1 + source.clamp(-1, 1) / 128
        for rows in (1, 8, 32):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                expected = source[:rows].to(dtype)
                for stride in (1, 2):
                    x = inputs[length, rows, dtype, stride]
                    assert x.shape == (rows, width)
                    assert torch.equal(x[:, :length], expected)
                    assert (x[:, length:] == padding).all()


@pytest.mark.parametrize("operation", ["sum", "add"])
def test_empty_orderings_list_native_baselines(operation):
    """Keep each native addition baseline available once with an empty ordering selection."""
    assert list(benchmark.benchmark_cases(operation, ())) == [("tl.sum", None), ("torch.sum", None)]


@pytest.mark.parametrize("operation", ["mul", "sub"])
def test_benchmark_rejects_empty_case_list(operation):
    """Report an empty selection when the operation also has no native baseline."""
    with pytest.raises(ValueError, match=f"No benchmark cases for '{operation}'"):
        benchmark.run_benchmark(operation, {}, synchronize=Mock(), orderings=iter(()))


def test_cli_labels_native_baselines(monkeypatch, capsys):
    """Keep the native-only notice on stderr so stdout contains just the provider rows."""
    monkeypatch.setattr(
        benchmark, "benchmark_cases", partial(benchmark.benchmark_cases, orderings=())
    )
    benchmark.main(["--operation", "sum"])
    output = capsys.readouterr()
    assert output.out.splitlines() == ["tl.sum -", "torch.sum -"]
    assert "native baselines only" in output.err


@pytest.mark.parametrize("mode", [[], ["--list-inputs"]], ids=["cases", "inputs"])
def test_cli_rejects_unknown_operation(mode, capsys):
    """Reject an invalid operation before printing either inputs or providers."""
    with pytest.raises(SystemExit) as error:
        benchmark.main([*mode, "--operation", "unknown"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == "" and "invalid choice" in output.err


@pytest.mark.parametrize("operation", ["sum", "add", "mul", "sub"])
@pytest.mark.parametrize(
    ("options", "expected_orders"),
    [
        pytest.param(
            {},
            ReductionOrdering,
            marks=pytest.mark.skipif(
                len(ReductionOrdering) == 0, reason="No registered strategies"
            ),
        ),
        ({"orderings": _ExampleOrdering}, _ExampleOrdering),
    ],
    ids=["registered", "injected"],
)
def test_benchmark_visits_both_backends_for_each_strategy(operation, options, expected_orders):
    """Verify provider arguments, sample counts and completion barriers for every case."""
    providers = {name: Mock() for name in ("tl.sum", "torch.sum", "triton", "pytorch")}
    barrier = Mock()
    samples = benchmark.run_benchmark(
        operation, providers, synchronize=barrier, warmup=1, repeats=2, **options
    )

    for name in ("tl.sum", "torch.sum"):
        if operation in ("sum", "add"):
            assert providers[name].call_args_list == [call()] * 3
            assert len(samples[name, None]) == 2
        else:
            providers[name].assert_not_called()
            assert (name, None) not in samples

    for name in ("triton", "pytorch"):
        expected = [order for order in expected_orders for _ in range(3)]
        actual = providers[name].call_args_list
        for invocation, order in zip(actual, expected, strict=True):
            assert invocation.kwargs["reduction_ordering"] is order
        for order in expected_orders:
            assert len(samples[name, order.value]) == 2
    assert barrier.call_count == len(samples) * 3
