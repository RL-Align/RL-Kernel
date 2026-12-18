# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the comparison harness. These do not qualify GPU arithmetic."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts import benchmark_qwen4_gdn_backward as bench
from scripts import compare_qwen4_gdn_rollout as rollout


def test_byte_comparison():
    x = torch.tensor([1.0, 0.0, 2.0])
    assert rollout.differences(x, x)["different_bytes"] == 0
    assert rollout.differences(x, torch.tensor([1.0, -0.0, 2.0]))["first_element"] == 1
    with pytest.raises(ValueError):
        rollout.differences(x, x.double())


def test_decode_restores_packed_rows(monkeypatch):
    def step(x, a, b, al, bias, bank, ids, **kwargs):
        bank[ids] += x
        return bank[ids]

    monkeypatch.setattr(rollout.linear_attn, "gated_delta_rule_decode_", step, raising=False)
    monkeypatch.setattr(rollout, "C", SimpleNamespace(num_v_heads=1, value_dim=1))
    x = torch.arange(1.0, 7.0).reshape(6, 1, 1)
    bank = torch.zeros(3, 1, 1)
    out, final = rollout.decode(
        x, [None] * 3 + [x, x, None, None, bank], torch.tensor([2, 0, 1]), (2, 0, 4)
    )
    assert out.flatten().tolist() == [1, 3, 3, 7, 12, 18]
    assert final.flatten().tolist() == [0, 18, 3]
    assert not bank.count_nonzero()


def test_remap_exposes_only_physical_order(monkeypatch):
    def train(args, slots, bounds):
        x, w, h, a, b, al, bias, state = args
        row = x + w + a + b + bias + h[slots] + state[slots]
        # Same logical values, intentionally reduce the shared gradient in slot order.
        return row + al.expand_as(row)[slots], h, state

    monkeypatch.setattr(rollout, "training", train)
    x = torch.arange(3.0)
    args = [x, x, x, x, x, torch.ones(()), x, x]
    seeds = [torch.tensor([1e8, -1e8, 1.0]), x, x]
    result = rollout.remap_checks(args, seeds, (1, 1, 1))
    assert all(not v["different_bytes"] for k, v in result.items() if k != "remap_dA_log")
    assert result["remap_dA_log"]["different_bytes"]


def test_fla_chain_boundaries(monkeypatch):
    def conv(x, w, h, slots, bounds, *, activation):
        assert x.dtype == w.dtype == h.dtype == torch.float32
        assert activation == "silu"
        return x * w[:, 0, 0] + h[0, :, 0], h + 1

    def chunk(**kw):
        assert all(kw[k].dtype == torch.bfloat16 for k in ("q", "k", "v"))
        assert kw["cu_seqlens"].tolist() == [0, 2]
        assert kw["initial_state"].is_contiguous()
        assert torch.equal(kw["initial_state"], args[-1].transpose(-1, -2))
        v = kw["v"]
        extra = sum(kw[k].float().sum() for k in ("q", "k", "g", "beta"))
        return (v + extra).bfloat16(), kw["initial_state"] * 2

    monkeypatch.setattr(rollout.linear_attn, "causal_conv1d_sequence", conv, raising=False)
    args, seeds = bench.chain_inputs(*bench.inputs((2,), torch.float32, "cpu"))
    cu = torch.tensor([0, 2])
    out = bench.fla_chain(args, torch.tensor([0]), cu, cu, chunk)
    grads = torch.autograd.grad(out, args, seeds)
    assert len(grads) == 8
    assert torch.equal(grads[-1], seeds[-1] * 2)
    assert all(g.isfinite().all() for g in grads)


@pytest.mark.parametrize("failed_index", [1, 2])
def test_optional_fla_oom(monkeypatch, capsys, failed_index):
    calls = []

    def measure(*args):
        calls.append(1)
        if len(calls) - 1 == failed_index:
            raise torch.cuda.OutOfMemoryError()
        return {"wall_ms": 1.0}, [torch.ones(1)] * 8

    monkeypatch.setattr(bench, "inputs", lambda *args: ([torch.ones(1)], None))
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    arange = torch.arange
    monkeypatch.setattr(bench.torch, "arange", lambda n, device: arange(n))
    opts = SimpleNamespace(chain=False, warmups=1, repeats=1)
    assert bench.benchmark((1,), opts, object()) == (failed_index == 2)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 4
    assert rows[failed_index]["optional_baseline"] == (failed_index == 1)
    assert ("fla" in rows[-1]["speedup_vs"]) == (failed_index == 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("lengths", [(1, 0, 5), (17, 32, 65), (3, 0, 2)])
def test_cuda_slot_remap(lengths):
    if not hasattr(rollout.linear_attn, "causal_conv1d_sequence"):
        pytest.skip("requires #1022 or #1023")
    args, seeds = bench.chain_inputs(*bench.inputs(lengths, torch.float32, "cuda"))
    checks = rollout.remap_checks(args, seeds, lengths)
    assert all(not x["different_bytes"] for x in checks.values()), checks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_cuda_parameter_cancellation():
    from rl_engine.backends.shared.triton.linear_attn.qwen4_gdn_backward import _sum_parameters

    x = torch.tensor([[1e8, -1e8], [1.0, 3.0], [-1e8, 1e8]], device="cuda")
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        assert torch.equal(_sum_parameters(x[order]), x[1])
    assert torch.equal(_sum_parameters(x[:1]), x[0])
    assert torch.equal(_sum_parameters(x[[0, 2]]), torch.zeros_like(x[0]))
