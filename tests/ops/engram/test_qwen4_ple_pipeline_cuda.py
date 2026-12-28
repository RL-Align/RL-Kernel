# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Full PLE placement equality, streaming history and frozen-table gradients."""

from dataclasses import replace

import pytest
import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _forward, ple_forward_cuda
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLECheckpointTable,
    PLEWeights,
    ple_forward,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required"
)


def fixture(tokens=11, width=13, heads=2, head_dim=7):
    gen = torch.Generator().manual_seed(92313)

    def rand(*shape):
        return (torch.randn(shape, generator=gen) * 0.1).to("cuda", torch.bfloat16).requires_grad_()

    table = rand(19, head_dim)
    weights = PLEWeights(
        table,
        rand(4 * width, heads * head_dim),
        rand(width, heads * head_dim),
        rand(4, width),
        rand(4, width),
        rand(4, width),
        rand(4, width, 4),
    )
    hidden = rand(tokens, 4, width)
    indices = torch.randint(0, 19, (tokens, heads), generator=gen).cuda()
    return hidden, indices, weights


def bytes_equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a).all()
    assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("width,heads,head_dim", [(13, 2, 7), (2048, 16, 128)])
def test_full_cuda_pipeline_placement_equality(width, heads, head_dim, wide):
    hidden, indices, weights = fixture(tokens=3, width=width, heads=heads, head_dim=head_dim)
    baseline = _forward(hidden, indices, weights, (1, 0, 2), wide=wide)
    host = weights.table.detach().cpu()
    shards = []
    for start in range(0, 20, 5):
        shard = torch.full((8, head_dim), float("nan"), dtype=torch.bfloat16)
        rows = host[start : start + 5]
        shard[: len(rows)] = rows
        shards.append(shard)
    for table in (
        host,
        PLECheckpointTable(tuple(shards), 5, 19),
        PLECheckpointTable(tuple(s.cuda() for s in shards), 5, 19),
    ):
        actual = _forward(
            hidden, indices.cpu(), replace(weights, table=table), (1, 0, 2), wide=wide
        )
        for a, b in zip(actual, baseline, strict=True):
            bytes_equal(a, b)


def test_full_cuda_pipeline_prefill_decode_mask_and_backward():
    hidden, indices, weights = fixture()
    mask = torch.tensor(
        [True, True, False, True, False, True, True, True, False, True, True], device="cuda"
    )
    whole, final = ple_forward_cuda(hidden, indices, weights, (11,), mask=mask)
    pieces, state = [], None
    for start, end in ((0, 2), (2, 3), (3, 7), (7, 11)):
        out, state = ple_forward_cuda(
            hidden[start:end],
            indices[start:end],
            weights,
            (end - start,),
            mask=mask[start:end],
            state=state,
        )
        pieces.append(out)
    bytes_equal(torch.cat(pieces), whole)
    bytes_equal(state, final)
    # The semantic reference has native projections/reductions: diagnostic tolerance only.
    native, native_state = ple_forward(hidden, indices, weights, (11,), mask=mask)
    torch.testing.assert_close(whole, native, rtol=0.04, atol=0.04)
    torch.testing.assert_close(final, native_state, rtol=0.04, atol=0.04)
    parameters = (
        hidden,
        weights.key,
        weights.value,
        weights.norm_key,
        weights.norm_query,
        weights.norm_conv,
        weights.conv,
        weights.table,
    )
    gradients = []
    for _ in range(2):
        y, s = ple_forward_cuda(hidden, indices, weights, (11,), mask=mask)
        gradients.append(
            torch.autograd.grad(
                (y, s), parameters, (torch.ones_like(y), torch.ones_like(s)), allow_unused=True
            )
        )
    assert gradients[0][-1] is None
    for a, b in zip(gradients[0][:-1], gradients[1][:-1], strict=True):
        assert a is not None and torch.isfinite(a).all()
        bytes_equal(a, b)


def test_full_cuda_empty_requests_and_state_gradient():
    hidden, indices, weights = fixture(tokens=0)
    state = torch.randn((2, 9, 4, 13), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output, history = ple_forward_cuda(hidden, indices, weights, (0, 0), state=state)
    assert output.shape == hidden.shape
    bytes_equal(history, state)
    grad = torch.autograd.grad(history.sum(), state)[0]
    assert torch.equal(grad, torch.ones_like(state))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("width", [13, 2048])
def test_training_vs_decode_and_unrelated_request_gradients(width, wide):
    x, ids, w = fixture(tokens=7, width=width)
    state = torch.randn((2, 9, 4, width), device="cuda", dtype=x.dtype, requires_grad=True)
    y, h = _forward(x, ids, w, (4, 3), state=state, wide=wide)
    dy, dh = torch.randn_like(y), torch.randn_like(h)
    dx, ds = torch.autograd.grad((y, h), (x, state), (dy, dh))
    # Replace the batch by the selected request. Shared parameter gradients
    # intentionally include contributions from the other request.
    one = x[4:].detach().requires_grad_()
    prefix = state[1:].detach().requires_grad_()
    a, b = _forward(one, ids[4:], w, (3,), state=prefix, wide=wide)
    da, db = torch.autograd.grad((a, b), (one, prefix), (dy[4:], dh[1:]))
    for actual, expected in ((a, y[4:]), (b, h[1:]), (da, dx[4:]), (db, ds[1:])):
        assert torch.isfinite(actual).all()
        bytes_equal(actual, expected)
    with torch.no_grad():
        cache = prefix
        for i in range(3):
            step, cache = _forward(
                one[i : i + 1], ids[4 + i : 5 + i], w, (1,), state=cache, wide=wide
            )
            bytes_equal(step, a[i : i + 1])
        bytes_equal(cache, b)


def test_key_gradient_grid_boundary():
    from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _project_frozen

    embed = torch.randn((128, 2048), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((8192, 2048), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = _project_frozen(embed, key)
    with torch.no_grad():
        bytes_equal(out, deterministic_gemm_triton(embed, key.t()))
    dy = torch.randn_like(out)
    (grad,) = torch.autograd.grad(out, key, dy)
    for part, actual in zip(dy.split(2048, dim=1), grad.split(2048), strict=True):
        bytes_equal(actual, deterministic_gemm_triton(embed.t(), part).t())


def test_default_matches_wide_across_tile_and_padding_boundary():
    x, ids, w = fixture(tokens=65)
    mask = torch.arange(65, device="cuda") < 63
    y, h = ple_forward_cuda(x, ids, w, (63, 2), mask=mask)
    dy = torch.randn_like(y[:63])
    (dx,) = torch.autograd.grad(y[:63], x, dy)
    one = x[:63].detach().requires_grad_()
    a, b = ple_forward_cuda(one, ids[:63], w, (63,))
    (da,) = torch.autograd.grad(a, one, dy)
    bytes_equal(y[:63], a)
    bytes_equal(h[:1], b)
    bytes_equal(dx[:63], da)
    with torch.inference_mode():
        out, cache = ple_forward_cuda(one, ids[:63], w, (63,))
        bytes_equal(out, a)
        bytes_equal(cache, b)


@pytest.mark.parametrize("tokens", [1, 15, 16, 17])
def test_short_projection_matches_original_fp32_bytes(tokens):
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _wide_project

    rng = torch.Generator(device="cuda").manual_seed(92311)
    x = torch.randn(tokens, 2048, device="cuda", generator=rng).bfloat16()
    for n in (2048, 8192):
        w = torch.randn(n, 2048, device="cuda", generator=rng).bfloat16()
        reference = _triton_gemm_fp32(x, w.t())
        actual = _wide_project(x, w)
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))


def _capture_decode(plan, x, ids, cache, mask):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            plan(x, ids, state=cache, mask=mask)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = plan(x, ids, state=cache, mask=mask)
    return graph, outputs


@pytest.mark.parametrize("placement", ["cuda", "pinned", "sharded"])
def test_graph_decode_replay_changes_ids_mask_and_cache(placement):
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import PLEDecodePlan

    x, ids, w = fixture(tokens=5)
    lengths = (2, 0, 3)
    table = w.table.detach()
    if placement == "pinned":
        table = table.cpu().pin_memory()
    elif placement == "sharded":
        shards = tuple(
            torch.nn.functional.pad(t.cpu(), (0, 0, 0, 12 - len(t))).pin_memory()
            for t in table.split(10)
        )
        table = PLECheckpointTable(shards, 10, 19)
    cache = torch.randn(3, 9, 4, 13, device="cuda", dtype=x.dtype)
    mask = torch.ones(5, device="cuda", dtype=torch.bool)
    plan = PLEDecodePlan(replace(w, table=table), lengths, 2)
    graph, (out, history, invalid) = _capture_decode(plan, x, ids, cache, mask)
    for i in range(3):
        ids.copy_((ids + 7) % 19)
        ids[0, 0] = 9
        ids[0, 1] = 10
        mask[i] = False
        y, h = ple_forward_cuda(x, ids, w, lengths, state=cache, mask=mask)
        graph.replay()
        assert not invalid.any()
        bytes_equal(out, y)
        bytes_equal(history, h)
        cache.copy_(history)
    ids[0, 0] = -1
    ids[1, 1] = 19
    graph.replay()
    assert torch.equal(invalid, (ids < 0) | (ids >= 19))
    ids.zero_()
    graph.replay()
    assert not invalid.any()


@pytest.mark.parametrize("chunks", [(1, 16, 1, 15), (17, 1, 15), (8, 8, 8, 9)])
def test_prefill_to_cached_chunks_across_projection_tiles(chunks):
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import PLEDecodePlan

    x, ids, w = fixture(sum(chunks), 2048, 16, 128)
    cache = torch.randn(1, 9, 4, 2048, device="cuda", dtype=x.dtype)
    mask = torch.arange(len(x), device="cuda") % 7 != 3
    y, h = ple_forward_cuda(x, ids, w, (len(x),), state=cache, mask=mask)
    start = 0
    for count in chunks:
        end = start + count
        plan = PLEDecodePlan(w, (count,), 16)
        z, cache, bad = plan(x[start:end], ids[start:end], state=cache, mask=mask[start:end])
        assert not bad.any()
        bytes_equal(z, y[start:end])
        start = end
    bytes_equal(cache, h)


@pytest.mark.parametrize("chunk", [1, 15, 16, 17])
def test_graph_replay_matches_full_prefill_across_tiles(chunk):
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import PLEDecodePlan

    # Keep prefill on the large tile even for single-token decode. Replay
    # long enough to replace all nine initial history rows with actual inputs.
    tokens = max(18, 2 * chunk)
    x, ids, w = fixture(tokens, 2048, 16, 128)
    mask = torch.arange(tokens, device="cuda") % 7 != 1
    cache = torch.randn(1, 9, 4, 2048, device="cuda", dtype=x.dtype)
    expected, final = ple_forward_cuda(x, ids, w, (tokens,), state=cache, mask=mask)

    plan = PLEDecodePlan(w, (chunk,), 16)
    static_x = x[:chunk].detach().clone()
    static_ids = ids[:chunk].clone()
    static_mask = mask[:chunk].clone()
    graph, (out, history, invalid) = _capture_decode(plan, static_x, static_ids, cache, static_mask)

    for start in range(0, tokens, chunk):
        rows = slice(start, start + chunk)
        static_x.copy_(x[rows].detach())
        static_ids.copy_(ids[rows])
        static_mask.copy_(mask[rows])
        graph.replay()
        assert not invalid.any()
        bytes_equal(out, expected[rows])
        cache.copy_(history)
    bytes_equal(cache, final)


def test_variable_packing_reuses_backward_kernels():
    from rl_engine.backends.shared.triton.embedding import qwen4_ple_gate as gate
    from rl_engine.backends.shared.triton.embedding import qwen4_ple_conv as conv

    def cache_sizes():
        device = torch.cuda.current_device()
        kernels = (gate._fold_norm, gate._fold_value, conv._weight_backward, conv._silu_backward)
        return {fn.__name__: len(fn.device_caches[device][0]) for fn in kernels}

    # 52 elements per token exercises both sides of the 256-element SiLU
    # block boundary and changes divisibility by 16 without changing dtype.
    for count in (2, 3, 5, 7, 16, 1):
        x, ids, w = fixture(tokens=count)
        y, _ = ple_forward_cuda(x, ids, w, (1,) * count)
        torch.autograd.grad(y.sum(), (w.norm_key, w.conv, w.value))
        if count == 2:
            warm = cache_sizes()
            assert min(warm.values()) > 0
        else:
            assert cache_sizes() == warm
