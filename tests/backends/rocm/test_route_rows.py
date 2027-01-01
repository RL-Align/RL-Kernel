# SPDX-License-Identifier: Apache-2.0
"""The one-launch routing rows against a stable sort of the slots by expert."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm GPU"
)


def test_rows_match_a_stable_sort():
    from rl_engine.backends.rocm.moe.route_rows import route_rows

    tokens = 500  # 3,000 slots: two full blocks of the kernel and a part of a third
    g = torch.Generator().manual_seed(0)
    ids = torch.rand(tokens, 256, generator=g).topk(6).indices.int()
    weights = torch.rand(tokens, 6, generator=g)
    # Slots without an expert count as expert 0 with weight zero.
    ids[torch.rand(tokens, 6, generator=g) < 0.2] = -1
    experts, order = ids.flatten().clamp(min=0).long().sort(stable=True)
    owner = order // 6
    offsets = torch.searchsorted(experts, torch.arange(257))
    gammas = torch.where(ids.flatten()[order] < 0, 0.0, weights.flatten()[order])
    rows = (owner * 256 + experts).argsort(stable=True).view(tokens, 6)
    got = route_rows(ids.cuda(), weights.cuda(), 256)
    for value, want in zip(got, (owner, experts, gammas, offsets, rows), strict=True):
        assert value.dtype == want.dtype and torch.equal(value.cpu(), want)


def test_a_replayed_graph_accepts_only_minus_one_as_padding(monkeypatch):
    from rl_engine.backends.rocm.moe.route_rows import route_rows

    checks = []
    monkeypatch.setattr(torch, "_assert_async", lambda valid, message: checks.append(valid))
    ids = torch.arange(6, dtype=torch.int32).repeat(4, 1).cuda()
    weights = torch.ones(4, 6).cuda()
    route_rows(ids, weights, 256)  # compiles outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route_rows(ids, weights, 256)
    for value, valid in ((-1, True), (-2, False), (256, False)):
        ids[1, 2] = value
        graph.replay()
        assert checks[-1].item() is valid
