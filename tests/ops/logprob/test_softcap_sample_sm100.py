# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One-pass LM head of a sampled step (SM100): ``softcap_sample`` + ``softcap_sampled_logp`` give
the bits of the one-shot ``softcap_linear_logp`` forward, and the sampling logits are its softcapped
projection."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.logprob import softcap_linear_logp as cuda_softcap
from rl_engine.backends.extension import _C, sm100_build
from rl_engine.ops import muse_overlay
from rl_engine.ops.logprob.softcap_linear_logp import softcap_linear_logp, softcap_logits

CAP = 20.0
MULTS = (0.15384615384615385, 1.0)
FULL = 202048

pytestmark = pytest.mark.skipif(
    not (
        sm100_build() and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
    ),
    reason="needs an SM100 device and a KERNEL_ALIGN_SM100=1 build",
)


@pytest.fixture(autouse=True)
def _overlay(monkeypatch):
    monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")
    monkeypatch.delenv(muse_overlay.OVERLAY_OPS_ENV, raising=False)


def _bits(x):
    return x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int16)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _bf16(*shape, seed=0, scale=1.0):
    g = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=g) * scale).to(torch.bfloat16)


def _one_shot(h, w, ids, mult):
    return softcap_linear_logp(h, w, ids, cap=CAP, multiplier=mult, backend="cuda")


def _sample(h, w, mult, **kw):
    return cuda_softcap.softcap_sample(h, w, cap=CAP, multiplier=mult, **kw)


def _edge_ids(vocab):
    """Every class of target position: canonical-tile and subtile edges, first and last tile."""
    at = {0, 1, 63, 64, 65, 127, 128, 129, 191, 192, vocab // 2, vocab - 1}
    last = (vocab - 1) // 128 * 128
    at |= {last - 1, last, last + 1, last + 63, last + 64, vocab - 65, vocab - 64, vocab - 63}
    return sorted(i for i in at if 0 <= i < vocab)


@pytest.mark.parametrize("mult", MULTS)
@pytest.mark.parametrize(
    "rows,vocab,dim,scale",
    [
        (1, 1000, 128, 0.05),
        (7, 2048, 256, 3.0),
        (64, 333, 96, 0.05),
        (65, 192, 64, 3.0),
        (129, 4100, 512, 0.05),
        (321, 1216, 6656, 0.05),
        (513, 640, 1024, 3.0),
        (1, FULL, 6656, 0.02),
        (5, FULL, 6656, 0.02),
        (64, FULL, 6656, 0.02),
    ],
)
def test_one_pass_is_the_one_shot_forward(rows, vocab, dim, scale, mult):
    h, w = _bf16(rows, dim, seed=rows), _bf16(vocab, dim, seed=vocab, scale=scale)
    sample = _sample(h, w, mult)
    projection = torch.empty(rows, vocab, dtype=torch.bfloat16, device="cuda")
    _C.softcap_projection_sm100(h, w, projection)
    expected = softcap_logits(projection, cap=CAP, multiplier=mult)
    assert _same(sample.logits, expected) and _same(sample.z, expected.to(torch.bfloat16))
    sample.logits.fill_(float("nan"))  # the sampler works in place
    edges = torch.tensor(_edge_ids(vocab), device="cuda")
    greedy = sample.z.float().argmax(-1)
    batches = [greedy, torch.randint(0, vocab, (rows,), device="cuda")]
    batches += [edges.roll(-s).repeat(rows // len(edges) + 1)[:rows] for s in range(len(edges))]
    for ids in batches:
        assert _same(cuda_softcap.softcap_sampled_logp(sample, ids), _one_shot(h, w, ids, mult))
    ids = batches[1].int()
    assert _same(cuda_softcap.softcap_sampled_logp(sample, ids), _one_shot(h, w, ids, mult))


def test_device_status_reports_ids_outside_the_vocabulary():
    h, w = _bf16(6, 6656, seed=1), _bf16(FULL, 6656, seed=2, scale=0.02)
    sample = _sample(h, w, MULTS[0])
    ids = torch.tensor([0, FULL, 7, -1, FULL - 1, 2**40], device="cuda")
    good = ids.clamp(0, FULL - 1)
    for value in (0, 5):
        flag = torch.tensor([value], dtype=torch.int32, device="cuda")
        logp, status = cuda_softcap.softcap_sampled_logp(sample, ids, flag, 32)
        assert status.tolist() == [value, value | 32, value, value | 32, value, value | 32]
        assert int(flag) == value
        rows = [0, 2, 4]
        assert _same(logp[rows], _one_shot(h, w, good, MULTS[0])[rows])
    with pytest.raises(ValueError, match="out of range"):
        cuda_softcap.softcap_sampled_logp(sample, ids)


def test_leading_rows_of_a_padded_batch():
    h, w = _bf16(64, 6656, seed=1), _bf16(FULL, 6656, seed=2, scale=0.02)
    h[41:] = 0
    sample = _sample(h, w, MULTS[0])
    ids = torch.randint(0, FULL, (64,), device="cuda")
    for n in (1, 2, 17, 41, 64):
        part = sample.rows(n)
        alone = _sample(h[:n], w, MULTS[0])
        assert _same(part.logits, alone.logits) and _same(part.partials, alone.partials)
        logp = cuda_softcap.softcap_sampled_logp(part, ids[:n])
        assert _same(logp, _one_shot(h[:n], w, ids[:n], MULTS[0]))


def test_near_one_and_saturated_probabilities():
    """The target-excluded sum matters when one id holds almost all the mass."""
    vocab, dim = 4096, 128
    w = _bf16(vocab, dim, seed=3, scale=0.01)
    h = _bf16(vocab // 64, dim, seed=4, scale=0.1)
    ids = torch.arange(0, vocab, 64, device="cuda")
    w[ids, 0] = 4.0
    h[:, 0] = torch.linspace(-8, 8, len(ids), device="cuda").to(torch.bfloat16)
    for mult in MULTS:
        got = cuda_softcap.softcap_sampled_logp(_sample(h, w, mult), ids)
        assert _same(got, _one_shot(h, w, ids, mult))


def test_non_finite_rows_match_and_stay_in_their_row():
    h, w = _bf16(40, 256, seed=5), _bf16(3000, 256, seed=6)
    ids = torch.randint(0, 3000, (40,), device="cuda")
    clean = cuda_softcap.softcap_sampled_logp(_sample(h, w, 1.0), ids)
    h[3, 0], h[20, 7], h[35, 9] = float("inf"), float("nan"), -float("inf")
    got = cuda_softcap.softcap_sampled_logp(_sample(h, w, 1.0), ids)
    ref = _one_shot(h, w, ids, 1.0)
    keep = torch.ones(40, dtype=torch.bool, device="cuda")
    keep[[3, 20, 35]] = False
    assert _same(got[keep], clean[keep]) and _same(got[keep], ref[keep])
    assert torch.equal(got.nan_to_num(7.0, 8.0, -8.0), ref.nan_to_num(7.0, 8.0, -8.0))


def test_leftover_shared_memory_does_not_matter():
    """Short batches leave tile rows unloaded: a previous NaN batch must not change a bit."""
    h, w = _bf16(100, 6656, seed=7), _bf16(148 * 256, 6656, seed=8, scale=0.02)
    nan = torch.full((64, 6656), float("nan"), device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, w.size(0), (100,), device="cuda")
    for n in (1, 2, 9, 31, 33, 40, 65, 100):
        got = []
        for before in (h[:64], nan):
            _sample(before, w, MULTS[0])
            sample = _sample(h[:n], w, MULTS[0])
            got.append((*sample, cuda_softcap.softcap_sampled_logp(sample, ids[:n])))
        assert all(_same(a, b) for a, b in zip(*got, strict=True))


def test_target_range_is_checked():
    sample = _sample(_bf16(3, 64), _bf16(500, 64), 1.0)
    for bad in (-1, 500, 2**32):
        with pytest.raises(ValueError, match="target_ids out of range"):
            cuda_softcap.softcap_sampled_logp(sample, torch.tensor([0, bad, 1], device="cuda"))
    with pytest.raises(ValueError, match="ids for 3 sampled rows"):
        cuda_softcap.softcap_sampled_logp(sample, torch.tensor([0, 1], device="cuda"))


def test_empty_batch():
    sample = _sample(_bf16(0, 64), _bf16(500, 64), 1.0)
    ids = torch.empty(0, dtype=torch.long, device="cuda")
    assert sample.logits.shape == (0, 500)
    assert cuda_softcap.softcap_sampled_logp(sample, ids).shape == (0,)


def test_graph_replay_over_shared_buffers():
    """Several batch sizes captured over one set of buffers; the ids are narrowed on the device."""
    w = _bf16(FULL, 6656, seed=7, scale=0.02)
    buffers = cuda_softcap.SoftcapSampleBuffers(64, FULL, "cuda")
    pool, graphs = None, {}
    _sample(_bf16(64, 6656), w, MULTS[0], buffers=buffers)
    for rows in (64, 8, 1):
        static = _bf16(rows, 6656)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            out = _sample(static, w, MULTS[0], buffers=buffers)
        pool = graph.pool()
        assert out.z.data_ptr() == buffers.z.data_ptr()
        assert out.partials.data_ptr() == buffers.partials.data_ptr()
        graphs[rows] = (graph, static, out)
    for seed, rows in enumerate((8, 64, 1, 64, 8), 20):
        graph, static, out = graphs[rows]
        h = _bf16(rows, 6656, seed=seed)
        static.copy_(h)
        graph.replay()
        live = max(1, rows - 3)
        ids = torch.randint(0, FULL, (live,), device="cuda")
        assert _same(out.logits, _sample(h, w, MULTS[0]).logits)
        out.logits.zero_()
        _C.softcap_sm100_set_device_targets(True)
        try:
            got = cuda_softcap.softcap_sampled_logp(out.rows(live), ids)
            ids[0] = FULL  # the caller flags it; here it must neither raise nor touch another row
            bad = cuda_softcap.softcap_sampled_logp(out.rows(live), ids)
        finally:
            _C.softcap_sm100_set_device_targets(False)
        ids[0] = 0
        ref = _one_shot(h[:live], w, ids, MULTS[0])
        assert _same(got[1:], ref[1:]) and _same(bad[1:], ref[1:])


def test_out_of_scope_calls_are_refused(monkeypatch):
    h, w = _bf16(2, 64), _bf16(500, 64)
    with pytest.raises(RuntimeError, match="refusing any other path"):
        cuda_softcap.softcap_sample(h, w, cap=10.0, multiplier=1.0)
    with pytest.raises(RuntimeError, match="refusing any other path"):
        _sample(_bf16(2, 48), _bf16(500, 48), 1.0)
    monkeypatch.setenv(muse_overlay.OVERLAY_OPS_ENV, "lmhead_logp.forward,lmhead_logp.backward")
    assert not cuda_softcap.softcap_sample_active()
    with pytest.raises(RuntimeError, match="refusing any other path"):
        _sample(h, w, 1.0)
