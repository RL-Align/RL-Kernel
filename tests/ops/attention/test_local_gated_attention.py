# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""F3 window edges, gradients, packing and bounded cache eviction."""

import pytest
import torch

from rl_engine.contracts.operators.gated_attention import LOCAL_WINDOW, TAU
from rl_engine.ops.attention.gated_attention import (
    global_gated_attention_paged,
    paged_attention_step,
)
from rl_engine.ops.attention.local_gated_attention import (
    LocalKVCache,
    local_gated_attention,
    local_gated_attention_paged,
)
from rl_engine.reference.attention.gated_attention import gated_attention_fp64, judge_tensor
from tests.ops.attention.test_global_gated_attention_gpu import HEADS, _inputs, _paged_setup, _same


def test_local_window_includes_self_and_drops_token_zero():
    n = LOCAL_WINDOW + 1
    q = torch.zeros(n, 1, 1)
    v = torch.zeros_like(q)
    v[0] = 1
    v[-1] = 2
    cu = torch.tensor([0, n], dtype=torch.int32)
    y = gated_attention_fp64(q, q, v, q.flatten(1), cu, window=LOCAL_WINDOW)
    assert y[-2].item() == 0.5 / LOCAL_WINDOW
    assert y[-1].item() == 1.0 / LOCAL_WINDOW


def _train(backend, xs, max_len):
    q, k, v, gate, dy, cu = xs
    leaves = [t.clone().requires_grad_() for t in (q, k, v, gate)]
    if backend == "fp64":
        leaves = [t.detach().double().requires_grad_() for t in leaves]
        y = gated_attention_fp64(*leaves, cu, window=LOCAL_WINDOW)
    else:
        y = local_gated_attention(*leaves, cu, max_len, backend=backend)
    grads = torch.autograd.grad(y, leaves, dy.to(y.dtype))
    return dict(zip(("y", "dq", "dk", "dv", "dgate"), (y.detach(), *grads), strict=True))


gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA GPU"
)


@gpu
@pytest.mark.parametrize(
    "lengths", [[1], [2, 3], [65, 127, 0, 1], [2047], [2048], [2049], [3, 0, 2577]]
)
def test_local_training(lengths):
    xs = _inputs(lengths, seed=2)
    a, b, want = (_train(be, xs, max(lengths)) for be in ("cuda", "triton", "fp64"))
    for name, heads in HEADS.items():
        assert _same(a[name], b[name]), name
        verdict = judge_tensor(name, a[name], want[name], xs[-1], heads, TAU[name])
        assert verdict.ok, verdict
    if len(lengths) > 1:
        n = lengths[-1]
        alone = _train("cuda", [*[t[-n:] for t in xs[:-1]], xs[-1].new_tensor([0, n])], n)
        for name in a:
            assert _same(a[name][-n:], alone[name]), name


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_local_eviction_and_split_invariance(backend):
    n = 4611
    q, k, v, g, _, cu = _inputs([n], seed=7)
    train = local_gated_attention(q, k, v, g, cu, n, backend=backend)
    cache = LocalKVCache(device=q.device, backend=backend, max_append=383)
    rows = []
    # Cross the first eviction, a chunk boundary and a physical ring wrap.
    for stop in [
        383,
        766,
        1149,
        1532,
        1915,
        2047,
        2048,
        2049,
        2400,
        2559,
        2560,
        2561,
        2900,
        3221,
        3600,
        3983,
        4096,
        4097,
        4321,
        n,
    ]:
        start = cache.length
        rows.append(cache.append(*(t[start:stop] for t in (q, k, v, g))))
        assert cache.retained == min(stop, LOCAL_WINDOW - 1)
        assert cache.k.shape[0] == 152
    assert _same(torch.cat(rows), train)
    with pytest.raises(ValueError, match="append"):
        cache.append(q[:384], k[:384], v[:384], g[:384])
    assert cache.length == n


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_evicted_key_receives_no_gradient(backend):
    n = 2049
    q, k, v, gate, dy, cu = _inputs([n], seed=9)
    dy[:-1].zero_()
    grads = _train(backend, [q, k, v, gate, dy, cu], n)
    for name in ("dk", "dv"):
        assert not grads[name][0].any()
        assert grads[name][1:].any()


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_local_single_token_ring(backend):
    n = LOCAL_WINDOW + 70
    q, k, v, gate, _, cu = _inputs([n], seed=10)
    cache = LocalKVCache(device=q.device, backend=backend)
    with pytest.raises(ValueError, match="overlap"):
        cache.append(cache.k[0].view_as(q[:1]), k[:1], v[:1], gate[:1])
    assert cache.length == 0
    expected = local_gated_attention(q, k, v, gate, cu, n, backend=backend)
    cache.k.view(-1, 2, 128).copy_(k[:LOCAL_WINDOW])
    cache.v.view(-1, 2, 128).copy_(v[:LOCAL_WINDOW])
    cache.length = LOCAL_WINDOW
    for i in range(LOCAL_WINDOW, n):
        got = cache.append(*(t[i : i + 1] for t in (q, k, v, gate)))
        assert _same(got, expected[i : i + 1])
    assert cache.k.numel() == LOCAL_WINDOW * 2 * 128


@gpu
@pytest.mark.parametrize("seed", [49, 67, 91])
def test_local_short_gradient_precision(seed):
    # All keys are inside the window. Check the F4 dO residual on both paths.
    xs = _inputs([2], seed=seed)
    a, b, want = (_train(be, xs, 2) for be in ("cuda", "triton", "fp64"))
    for name, heads in HEADS.items():
        assert _same(a[name], b[name]), name
        verdict = judge_tensor(name, a[name], want[name], xs[-1], heads, TAU[name])
        assert verdict.ok, verdict


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_local_decode_compact_partials(backend):
    # Keep the full logical table and mix rows whose windows start in different chunks.
    # The two rows of length 0 and 3072 have no new query.
    lengths = [1, 2047, 2048, 2049, 0, 2559, 2560, 2561, 3072, 4611, 8193]
    n = max(lengths)
    q, k, v, g, _, cu = _inputs([n], seed=18)
    train = local_gated_attention(q, k, v, g, cu, n, backend=backend)
    kc, vc, table = _paged_setup(backend, k, v, n, seed=5)
    live = [int(i not in (0, 3072)) for i in lengths]
    rows = [i - 1 for i, used in zip(lengths, live, strict=True) if used]
    cu_q = torch.tensor([0, *live], device=q.device).cumsum(0, dtype=torch.int32)
    for schedule in ("split", "monolithic"):
        out = local_gated_attention_paged(
            q[rows],
            g[rows],
            kc,
            vc,
            cu_seqlens_q=cu_q,
            block_table=table.expand(len(lengths), -1).contiguous(),
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device=q.device),
            max_seqlen_q=1,
            backend=backend,
            schedule=schedule,
        )
        assert _same(out, train[rows]), schedule


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_local_backward_reuses_workspace_across_key_tiles(backend):
    # An empty sequence forces the packed full-workspace path for the same input.
    n = 16384 + 65
    xs = _inputs([n], seed=5)
    striped = _train(backend, xs, n)
    packed = _train(backend, [*xs[:-1], xs[-1].new_tensor([0, n, n])], n)
    for name in striped:
        assert _same(striped[name], packed[name]), name


def test_local_rejects_wrong_layer_before_dispatch():
    q = torch.empty(0)
    with pytest.raises(ValueError, match="sliding_attention"):
        local_gated_attention(q, q, q, q, q, 0, backend="cuda", layer_kind="full_attention")
    with pytest.raises(ValueError, match="sliding_attention"):
        local_gated_attention_paged(
            q,
            q,
            q,
            q,
            cu_seqlens_q=q,
            block_table=q,
            seq_lens=q,
            max_seqlen_q=0,
            backend="cuda",
            layer_kind="unknown",
        )


@pytest.mark.parametrize(
    "origin,end,error",
    [
        (511, 2560, "multiple"),
        (-512, 2048, "nonnegative"),
        (512, 2559, "earliest"),
        (512, 131073, "absolute"),
        (1 << 30, -(1 << 31), "cover"),
        (0, 2561, "cover"),
    ],
)
def test_invalid_origin_before_dispatch(origin, end, error):
    # Use CPU metadata to check that all guards precede attention dispatch.
    q = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
    cache = torch.zeros((160, 16, 2, 128), dtype=q.dtype)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    width = 8192 if end > 131072 else 160
    with pytest.raises(ValueError, match=error):
        local_gated_attention_paged(
            q,
            q.flatten(1),
            cache,
            cache,
            cu_seqlens_q=cu,
            block_table=cu.new_zeros((1, width)),
            seq_lens=cu.new_tensor([end]),
            kv_origin=cu.new_tensor([origin]),
            max_seqlen_q=1,
            backend="cuda",
        )


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_local_paged_origin_and_earliest_query(backend):
    n = 2561
    q, k, v, g, _, cu = _inputs([n], seed=9)
    # The first visible key of query 2559 contributes to exactly one tail row.
    q[:, 0].zero_()
    g[:, :128].zero_()
    v[:, 0].zero_()
    v[512, 0].fill_(1)
    y = local_gated_attention(q, k, v, g, cu, n, backend=backend)
    assert y[-2, 0].item() == 0.5 / 2048 and y[-1, 0].item() == 0
    kc, vc, table = _paged_setup(backend, k, v, n, seed=5)

    def run(offsets, ends, origins, pages, schedule="auto"):
        rows = slice(ends[-1] - offsets[-1], ends[-1])
        return local_gated_attention_paged(
            q[rows],
            g[rows],
            kc,
            vc,
            cu_seqlens_q=cu.new_tensor(offsets),
            block_table=pages,
            seq_lens=cu.new_tensor(ends),
            kv_origin=origins,
            max_seqlen_q=max(b - a for a, b in zip(offsets, offsets[1:], strict=False)),
            backend=backend,
            schedule=schedule,
        )

    origin = cu.new_tensor([512])
    # Crop to the exact number of live pages, including the one-token tail.
    cropped = table[:, 32:161]
    prefill = run([0, 2], [n], origin, cropped)
    assert _same(prefill, y[-2:])
    assert _same(run([0, 2], [n], None, table), prefill)
    assert _same(run([0, 1], [n], origin, cropped, "split"), prefill[-1:])
    assert _same(run([0, 1], [n - 1], origin, cropped[:, :128]), y[-2:-1])
    # One fewer cached token makes 512 too late for the first of two queries.
    with pytest.raises(ValueError, match="earliest"):
        run([0, 2], [n - 1], origin, cropped)
    with pytest.raises(ValueError, match="multiple"):
        run([0, 1], [n - 1], cu.new_tensor([511]), cropped)
    mixed = torch.cat([table, table.roll(-32, 1)])
    assert _same(run([0, 1, 2], [n - 1, n], cu.new_tensor([0, 512]), mixed), y[-2:])
    with pytest.raises(ValueError, match="earliest"):
        run([0, 1, 2], [n - 1, n], cu.new_tensor([0, 1024]), mixed)
    for invalid in (origin.long(), origin.cpu(), origin.view(1, 1), cu):
        with pytest.raises(ValueError, match="kv_origin"):
            run([0, 1], [n], invalid, cropped)


@gpu
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_local_step_reuses_full_table_but_keeps_cropped_metadata_local(backend):
    n = 2561
    q, k, v, g, _, cu = _inputs([n], seed=9)
    kc, vc, table = _paged_setup(backend, k, v, n, seed=5)
    args = q[-2:], g[-2:], kc, vc
    raw = dict(
        cu_seqlens_q=cu.new_tensor([0, 2]),
        seq_lens=cu[1:],
        block_table=table,
        max_seqlen_q=2,
        backend=backend,
    )
    local = local_gated_attention_paged(*args, **raw)
    full = global_gated_attention_paged(*args, **raw)
    with paged_attention_step(num_pages=len(kc), **raw) as step:
        assert _same(local_gated_attention_paged(*args, backend=backend, metadata=step), local)
        assert _same(global_gated_attention_paged(*args, backend=backend, metadata=step), full)
    raw.update(block_table=table[:, 32:], kv_origin=cu.new_tensor([512]))
    with paged_attention_step(num_pages=len(kc), **raw) as step:
        assert _same(local_gated_attention_paged(*args, backend=backend, metadata=step), local)
        with pytest.raises(ValueError, match="local"):
            global_gated_attention_paged(*args, backend=backend, metadata=step)
    cu[1] -= 1
    with (
        pytest.raises(ValueError, match="earliest"),
        paged_attention_step(num_pages=len(kc), **raw),
    ):
        pass
