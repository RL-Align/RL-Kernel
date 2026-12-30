# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU regressions for benchmark ordering and backward timing boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.validation.models import h3_report


@pytest.fixture
def cuda_clock(monkeypatch):
    clock = SimpleNamespace(time=0.0, active=False, log=[], allocated=0, peak=0, events=0)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            self.start = clock.events % 2 == 0
            clock.events += 1

        def record(self):
            clock.active = self.start
            clock.log.append("start" if self.start else "end")
            self.time = clock.time

        def synchronize(self):
            assert not clock.active

        def elapsed_time(self, end):
            return end.time - self.time

    def reset_peak():
        clock.log.append("reset_peak")
        clock.peak = clock.allocated

    def allocated():
        clock.log.append("memory_baseline")
        return clock.allocated

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: clock.log.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_peak)
    monkeypatch.setattr(torch.cuda, "memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: clock.peak)
    return clock


def test_setup_is_outside_backward_events_and_memory_baseline(cuda_clock):
    states = []

    def setup():
        assert not cuda_clock.active
        cuda_clock.log.append("setup")
        cuda_clock.time += 50.0
        cuda_clock.allocated += 64 * 2**20
        return object()

    def backward(state):
        states.append(state)
        cuda_clock.log.append("backward")
        cuda_clock.time += 2.0
        cuda_clock.allocated += 3 * 2**20
        cuda_clock.peak = cuda_clock.allocated

    assert h3_report.time_us(backward, warmup=1, iters=2, setup=setup) == 2000.0
    assert len({id(state) for state in states}) == 3
    assert cuda_clock.log.count("start") == 2
    for index, entry in enumerate(cuda_clock.log):
        if entry == "start":
            assert cuda_clock.log[index - 1] == "setup"
            assert cuda_clock.log[index + 1 : index + 3] == ["backward", "end"]

    cuda_clock.log.clear()
    assert h3_report.peak_mib(backward, setup=setup) == 3.0
    assert cuda_clock.log == [
        "setup",
        "synchronize",
        "reset_peak",
        "memory_baseline",
        "backward",
        "synchronize",
    ]


@pytest.mark.parametrize("keys", [("candidate", "provider"), h3_report.TIMED_KEYS])
def test_measure_interleaves_and_records_both_orders(cuda_clock, keys):
    calls = []
    extra_ms = (100, 0, 8, 1, 3, 0)  # warmup, four samples (median 2, mean 3), memory call
    case = {"op": "test", "case": "tiny", "backend": "cpu", "bytes": 4096}
    for position, key in enumerate(keys, start=1):

        def run(key=key, position=position):
            cuda_clock.time += position + extra_ms[calls.count(key)]
            calls.append(key)

        case[key] = run

    row = h3_report.measure(case, warmup=1, iters=4)
    first, second = list(keys), list(reversed(keys))
    # warmup, samples (they start with ``first`` again), then memory calls
    assert calls == first + (first + second) * 2 + first
    assert row["execution_order"] == {
        "policy": "alternating",
        "iteration_0": first,
        "iteration_1": second,
    }
    assert row["timing_order"] == [first, second] * 2
    for position, key in enumerate(keys, start=1):
        assert row["timing_samples_us"][key] == [(position + x) * 1000.0 for x in extra_ms[1:5]]
        assert row[f"{key}_us"] == (position + 2) * 1000.0
        assert row[f"{key}_gbps"] == pytest.approx(4096 / ((position + 2) * 1e-3) / 1e9)
        assert row[f"{key}_peak_mib"] == 0.0
    assert not any(key.endswith("_setup") for key in row)


def _packed_index(seq):
    return torch.arange(seq) % 3


# operator: provider, the candidate's argument order in the provider's, and the shapes of the
# floating-point inputs that the report's own input helper would make on the GPU for S rows.
_PERF_INPUTS = {
    "norm": ("norm_modulate", range(5), lambda s: [(1, s, 4), (4,), (3, 4), (3, 4)]),
    "gate": ("gate_residual", (0, 2, 3, 1), lambda s: [(3, 24), (1, s, 4), (1, s, 4)]),
    "final": ("final_adaln_out", range(6), lambda s: [(1, s, 4), (4,), (3, 2), (8, 2), (8,)]),
    "gather": ("adaln_row_gather", range(3), None),
}


@pytest.mark.parametrize("operator", _PERF_INPUTS)
def test_backward_perf_cases_prepare_fresh_cpu_graphs_before_events(
    monkeypatch, cuda_clock, operator
):
    prepared_leaves = []
    name, order, shapes = _PERF_INPUTS[operator]
    provider = getattr(h3_report, f"provider_{name}")

    def advance(milliseconds):
        cuda_clock.time += milliseconds

    def timed_provider(*args):
        """The provider on the fake clock: 1 ms forward, 2 ms backward; keeps the graph's leaves."""
        leaves = [t for arg in args for t in (arg if isinstance(arg, tuple) else (arg,))]
        leaves = [t if t.is_leaf else t._base for t in leaves if t.requires_grad]
        advance(1.0)
        outputs = provider(*args)
        if leaves:
            assert not cuda_clock.active
            prepared_leaves.append(leaves)
            tensors = outputs if isinstance(outputs, tuple) else (outputs,)
            for tensor in tensors:
                tensor.register_hook(lambda grad: advance(2.0 / len(tensors)))
        return outputs

    def candidate(*args, **kwargs):
        if operator == "gather":
            args = (args[0].chunk(6, dim=-1), *args[1:])
        return timed_provider(*(args[position] for position in order))

    monkeypatch.setattr(h3_report, f"provider_{name}", timed_provider)
    monkeypatch.setattr(h3_report, "NORM_SEQ_LENS", (2, 3))
    monkeypatch.setattr(h3_report, "GATHER_SEQ_LENS", (2, 3))
    randn, generator = torch.randn, torch.Generator
    if operator == "gather":  # it makes its inputs in place
        monkeypatch.setattr(torch, "randn", lambda *a, **k: randn(*a, **(k | {"device": "cpu"})))
        monkeypatch.setattr(torch, "Generator", lambda device: generator())
        monkeypatch.setattr(
            h3_report, "h3_packed_layout", lambda s, n, seed: (_packed_index(s), _packed_index(s))
        )
    else:
        monkeypatch.setattr(
            h3_report,
            f"_{operator}_inputs",
            lambda s: (*(randn(shape) for shape in shapes(s)), _packed_index(s)),
        )
    op = candidate
    if operator != "final":
        op = SimpleNamespace(forward=candidate, forward_modulated=candidate)

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        registry = SimpleNamespace(get_op=lambda *args, **kwargs: op)
        for case in getattr(h3_report, f"_{operator}_perf")(registry):
            row = h3_report.measure(case, warmup=1, iters=2)
            assert row["backward_timing_scope"] == "backward_only"
            assert row["candidate_backward_us"] == pytest.approx(2000.0)
            assert row["provider_backward_us"] == pytest.approx(2000.0)
    finally:
        torch.set_num_threads(previous_threads)

    assert prepared_leaves
    assert len({id(leaves[0]) for leaves in prepared_leaves}) == len(prepared_leaves)
    assert all(leaf.grad is not None for leaves in prepared_leaves for leaf in leaves)
