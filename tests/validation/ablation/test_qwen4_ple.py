# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import sys

import pytest
import torch

from rl_engine.validation.ablation import qwen4_ple as ple


@pytest.mark.unit
def test_bitwise_comparison_finds_signed_zero_in_history_only():
    lookup = torch.ones(2, 16, 4, dtype=torch.bfloat16)
    history = torch.zeros(2, 9, 4, 16, dtype=torch.bfloat16)
    clean = ple.Observation(lookup, lookup.reshape(2, 4, 16), history)
    corrupt = clean._replace(history=history.clone())
    corrupt.history[1, 7, 2, 5] = -0.0
    assert torch.equal(clean.history, corrupt.history)
    with pytest.raises(AssertionError, match="resume.history"):
        ple._compare("resume", clean, corrupt)
    diff = ple._difference(clean.history, corrupt.history)
    assert diff["first_index"] == [1, 7, 2, 5]
    assert diff["mismatches"] == 1
    assert diff["max_abs"] == 0
    with pytest.raises(AssertionError, match="stale.history"):
        ple._compare("stale", clean, corrupt, drift=("history",))


@pytest.mark.unit
def test_fp32_reference_catches_one_bad_element():
    reference = torch.ones(8192, dtype=torch.float32)
    actual = reference.bfloat16()
    assert ple._accuracy(actual, reference)["max_abs"] == 0
    actual[4096] = 1.25
    with pytest.raises(AssertionError, match="4096"):
        ple._accuracy(actual, reference)


@pytest.mark.unit
def test_rejects_invalid_evidence():
    valid = torch.ones(2, dtype=torch.bfloat16)
    for invalid in (valid[:1], valid.float(), valid * torch.nan, valid * torch.inf):
        with pytest.raises(ValueError):
            ple._difference(valid, invalid)
    with pytest.raises(ValueError):
        ple._difference(valid[:0], valid[:0])


@pytest.mark.unit
def test_repeated_ngram_is_not_an_isolated_collision():
    ids = torch.arange(32).reshape(2, 16)
    with pytest.raises(AssertionError):
        ple._check_collision(ids, 0)
    ids[1, 0] = 0
    ple._check_collision(ids, 0)
    with pytest.raises(AssertionError):
        ple._check_collision(ids[[0, 0]], 0)


@pytest.mark.unit
def test_explicit_cuda_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        ple.run_ablation("cuda")


@pytest.mark.unit
@pytest.mark.parametrize("width", [0, -16, 31, 64.0])
def test_invalid_width_is_rejected_before_allocating(width):
    with pytest.raises(ValueError, match="width"):
        ple.run_ablation(width=width)


@pytest.mark.unit
@pytest.mark.parametrize("requests,chunks", [(2, (3, 4, 3)), (2, (9, 1)), (1, (9, 1))])
def test_chunk_replay_preserves_packed_order_and_per_request_state(requests, chunks):
    # An integer running sum makes loss or exchange of either history observable.
    ids = torch.arange(20 * requests).reshape(-1, 2)[:, ::2]
    hidden = ids + 1

    def evaluate(table, indices, x, lengths, state):
        cumulative = x.reshape(requests, -1).cumsum(1)
        if state is not None:
            cumulative += state
        return ple.Observation(indices, cumulative.reshape(-1, 1), cumulative[:, -1:])

    replay = ple._chunked(evaluate, None, ids, hidden, chunks)
    expected = hidden.reshape(requests, 10).cumsum(1)
    assert torch.equal(replay.lookup, ids)
    assert torch.equal(replay.residual, expected.reshape(-1, 1))
    assert torch.equal(replay.history, expected[:, -1:])


@pytest.mark.unit
@pytest.mark.parametrize(
    "missing",
    ["rl_engine.kernels.ops.pytorch.engram", "rl_engine.kernels.ops.pytorch.engram.qwen4_ple"],
)
def test_missing_operator_or_parent(monkeypatch, missing):
    monkeypatch.delitem(
        sys.modules, "rl_engine.kernels.ops.pytorch.engram.qwen4_ple", raising=False
    )
    monkeypatch.setitem(sys.modules, missing, None)
    assert ple._missing_operator("cpu") == missing
    with pytest.raises(RuntimeError, match="QW4-45 needs QW4-10 and QW4-11"):
        ple.run_ablation()


@pytest.mark.unit
def test_unrelated_import_failure_is_not_an_optional_operator(monkeypatch):
    def broken_parent(module):
        raise ModuleNotFoundError(name="unrelated_dependency")

    monkeypatch.setattr(ple, "find_spec", broken_parent)
    with pytest.raises(ModuleNotFoundError) as exc:
        ple.run_ablation()
    assert exc.value.name == "unrelated_dependency"


@pytest.fixture
def operators(request):
    device = "cuda" if request.node.get_closest_marker("cuda_only") else "cpu"
    if missing := ple._missing_operator(device):
        pytest.skip(f"missing {missing} (see reports/experiments/qwen4-ple.md)")


@pytest.mark.unit
def test_padded_shards_cross_logical_boundaries_and_preserve_order(operators):
    table = torch.arange(2206, dtype=torch.float32).bfloat16()[:, None]
    table[0] = -0.0
    shards = ple._padded_shards(table)
    assert shards.rows_per_shard == 20
    indices = torch.tensor([[20, 19, 20], [2205, 0, 21]])
    actual = shards.lookup(indices, device=table.device)
    assert ple._difference(table[indices].flatten(1), actual)["mismatches"] == 0
    with pytest.raises(ValueError):
        shards.lookup(torch.tensor([[2206]]), device=table.device)


@pytest.mark.unit
def test_cpu_ple_controls(operators):
    rng = torch.random.get_rng_state()
    report = ple.run_ablation(width=64)
    assert torch.equal(rng, torch.random.get_rng_state())
    json.dumps(report, allow_nan=False)
    assert report["passed"] and report["backend"] == "ple_forward"
    assert report["logical_rows"] == 2206
    assert report["cpu_split_batch_diagnostic"]["lookup"]["mismatches"] == 0
    cases = report["controls"]
    assert "host" not in cases
    assert cases["dealias"]["lookup"]["first_index"][:2] == [1, 0]
    assert cases["fp8_roundtrip"]["lookup"]["mismatches"] > 0
    for case in ("repeat", "isolation", "empty_packed", "shards", "fp8_restored_shards", "resume"):
        assert all(diff["mismatches"] == 0 for diff in cases[case].values())
    assert cases["reset"]["residual"]["first_index"][0] == 19
    assert cases["stale"]["residual"]["mismatches"] == 0
    assert cases["stale"]["history"]["first_index"][:2] == [1, 7]


@pytest.mark.unit
@pytest.mark.parametrize("fault", ["mutation", "wrong_shift", "wrong_row"])
def test_injected_fault_cannot_pass(operators, monkeypatch, fault):
    from rl_engine.kernels.ops.pytorch.engram import qwen4_ple as ops

    forward, lookup = ops.ple_forward, ops.lookup_rows

    def broken_forward(*args, state=None):
        out, history = forward(*args, state=state)
        if state is not None:
            if fault == "mutation":
                state.fill_(42)
            # A corrupt implementation might report drift at just the right
            # slot while writing unrelated data there.
            if fault == "wrong_shift" and not state[3, 8].any():
                history[3, 7].fill_(42)
        return out, history

    def broken_lookup(table, indices, **kwargs):
        if fault == "wrong_row" and indices.shape == (2, 16) and indices[1, 0] == 62:
            indices = indices.clone()
            indices[1, 0] = 63
        return lookup(table, indices, **kwargs)

    monkeypatch.setattr(ops, "ple_forward", broken_forward)
    monkeypatch.setattr(ops, "lookup_rows", broken_lookup)
    messages = {"mutation": "mutated", "wrong_shift": "shift", "wrong_row": "direct table"}
    with pytest.raises(AssertionError, match=messages[fault]):
        ple.run_ablation(width=64)


@pytest.mark.ws1
@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs NVIDIA CUDA")
def test_cuda_ple_controls(operators):
    report = ple.run_ablation("cuda")
    assert report["passed"] and report["backend"] == "ple_forward_cuda"
    assert report["wide"] and set(report["fp32_reference"]) == {"residual", "history"}
    for case in ("host", "shards", "resume", "split_batch", "singleton", "chunks"):
        assert all(diff["mismatches"] == 0 for diff in report["controls"][case].values())
