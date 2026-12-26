# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.integrations.engines.rollout.vllm.gdn_cache import EagerGDNCacheAdapter
from rl_engine.reference.linear_attn.cache_boundary import GDNCacheBoundary

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    ),
]


def assert_bytes(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert torch.equal(
        left.cpu().contiguous().view(torch.uint8), right.cpu().contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adapter_matches_independent_cpu_reference(device, layout, dtype):
    contract = GDNContract(1, 2, 3, 2, scale=3**-0.5)
    recurrent = torch.arange(60).reshape(5, 2, 2, 3).to(dtype)
    conv = torch.arange(150).reshape(5, 10, 3).bfloat16()
    if layout == "SD":
        conv = conv.transpose(1, 2).contiguous()
    oracle = GDNCacheBoundary(
        recurrent.clone(), conv.clone(), contract=contract, conv_layout=layout
    )
    adapter = EagerGDNCacheAdapter(
        recurrent.to(device).clone(), conv.to(device).clone(), contract=contract, conv_layout=layout
    )
    indices = torch.tensor([3, 99, 0, 99, 1, 99])[::2]
    rows, ref_r, ref_c = oracle.read(indices)
    actual_rows, actual_r, actual_c = adapter.read(indices)
    assert torch.equal(rows, actual_rows)
    assert_bytes(actual_r, ref_r)
    assert_bytes(actual_c, ref_c)
    ref_r.fill_(-0.0)
    ref_c.fill_(float("nan"))
    oracle.write(indices, ref_r, ref_c)
    adapter.write(indices, ref_r.to(device), ref_c.to(device))
    assert_bytes(adapter.recurrent, oracle.recurrent)
    assert_bytes(adapter.convolution, oracle.convolution)

    # Overlapping source/destination sets require copy-before-write semantics.
    source, destination = torch.tensor([3, 0, 2]), torch.tensor([2, 0, 3])
    _, saved_r, saved_c = oracle.read(source)
    oracle.write(destination, saved_r, saved_c)
    adapter.fork(source, destination)
    assert_bytes(adapter.recurrent, oracle.recurrent)
    assert_bytes(adapter.convolution, oracle.convolution)
    # Reset active slots only; preserve null block and unrelated slots.
    adapter.reset(torch.tensor([0, 2, 3, 0]))
    oracle.recurrent[[2, 3]] = 0
    oracle.convolution[[2, 3]] = 0
    assert_bytes(adapter.recurrent, oracle.recurrent)
    assert_bytes(adapter.convolution, oracle.convolution)
    for empty in (torch.tensor([], dtype=torch.int64), torch.tensor([0, 0])):
        adapter.reset(empty)
        adapter.fork(empty, empty)
    assert_bytes(adapter.recurrent, oracle.recurrent)
    assert_bytes(adapter.convolution, oracle.convolution)


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_operations_do_not_modify_either_bank(device):
    recurrent = torch.ones(4, 2, 2, 3, device=device)
    conv = torch.ones(4, 3, 10, dtype=torch.bfloat16, device=device)
    adapter = EagerGDNCacheAdapter(
        recurrent,
        conv,
        contract=GDNContract(1, 2, 3, 2, scale=3**-0.5),
        conv_layout="SD",
    )
    before_r, before_c = recurrent.clone(), conv.clone()
    for invalid in ([-1], [4], [1, 1]):
        with pytest.raises(ValueError):
            adapter.reset(torch.tensor(invalid))
    with pytest.raises(ValueError, match="active rows"):
        adapter.fork(torch.tensor([1, 0]), torch.tensor([0, 2]))
    _, r, c = adapter.read(torch.tensor([1]))
    with pytest.raises(ValueError, match="state shape"):
        adapter.write(torch.tensor([1]), r + 5, c.float())
    assert_bytes(recurrent, before_r)
    assert_bytes(conv, before_c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen4_geometry_with_explicit_stream_handoff(layout, dtype):
    # Real TP1 GDN geometry; tests state movement, not model arithmetic.
    contract = GDNContract(16, 32, 128, 128, scale=128**-0.5)
    recurrent = torch.zeros(4, 32, 128, 128, dtype=dtype, device="cuda")
    shape = (4, 3, 8192) if layout == "SD" else (4, 8192, 3)
    conv = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    adapter = EagerGDNCacheAdapter(recurrent, conv, contract=contract, conv_layout=layout)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        recurrent[1].fill_(0.125)
        conv[1].fill_(-0.25)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        adapter.fork(torch.tensor([1, 0]), torch.tensor([2, 0]))
        adapter.reset(torch.tensor([1]))
        _, r, c = adapter.read(torch.tensor([2]))
    torch.cuda.current_stream().wait_stream(consumer)
    assert bool((r == 0.125).all())
    assert bool((c == -0.25).all())
    assert not bool(recurrent[[0, 1, 3]].any())
    assert not bool(conv[[0, 1, 3]].any())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_eager_adapter_rejects_cuda_graph_capture():
    adapter = EagerGDNCacheAdapter(
        torch.zeros(3, 2, 2, 3, device="cuda"),
        torch.zeros(3, 3, 10, device="cuda", dtype=torch.bfloat16),
        contract=GDNContract(1, 2, 3, 2, scale=3**-0.5),
        conv_layout="SD",
    )
    indices = torch.tensor([1])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(RuntimeError, match="does not support graph capture"):
            adapter.reset(indices)
