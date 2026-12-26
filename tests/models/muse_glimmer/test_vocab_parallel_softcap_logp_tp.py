# SPDX-License-Identifier: Apache-2.0
"""TP2/4/8 vocabulary-parallel softcapped log probabilities are bitwise TP1, on CPU.

This automates the byte comparison of ``tools/validation/models/museglimmer_vocab_tp.py``
with one Gloo process per rank and the production ``torch_distributed_balanced_tree``
collective. The shard layout, statistics gather, carried dHidden accumulators and root fold
are the real code. CPU stand-ins replace the GPU kernels: the WS1 reference tile partials
and merge, an FP32 GEMM that walks K in index order, and the ordered FP32 root fold. The
vocabulary is reduced but keeps the full-size structure. The torchrun script on GPUs
remains the hardware evidence.
"""

from __future__ import annotations

import socket
import sys
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp as vpsl
import rl_engine.reference.logprob.softcap_linear_logp as reference
from rl_engine.distributed import TorchDistributedDeterministicCollective
from rl_engine.models.muse_glimmer.workload import padded_vocab_size

# Full size pads 202048 to 202752 rows (5.5 tiles) with 16384-column dHidden blocks.
# Here 4928 rows pad to 5120 (1.5 tiles) with 3-tile blocks. Every TP size bisects a
# block, TP4/8 also cut on a block boundary, and the short last shard ends in a half tile.
_VOCAB = 4928
_PADDED = padded_vocab_size(_VOCAB)
_VOCAB_TILE = 3 * vpsl.CANONICAL_VOCAB_TILE
_FORWARD = "rl_engine.backends.shared.triton.logprob.softcap_linear_logp"
_BACKWARD = "rl_engine.backends.shared.triton.logprob.softcap_backward"
# Finished FP32 dHidden roots per row block, in WS1 order, recorded by the fold.
_ROOTS: list[torch.Tensor] = []


@contextmanager
def _reduced_vocab():
    with patch.multiple(vpsl, VOCAB=_VOCAB, PADDED=_PADDED, VOCAB_TILE=_VOCAB_TILE):
        vpsl._layout.cache_clear()
        try:
            yield
        finally:
            vpsl._layout.cache_clear()


def _partials(x, weight, target, *, cap, multiplier, _shard_targets, _projections):
    # A target owned by another rank is -1, so it is neither selected nor excluded.
    assert _shard_targets and _projections is None
    unchecked = partial(reference._validate_shapes, check_target_range=False)
    with patch.object(reference, "_validate_shapes", unchecked):
        return reference.softcap_linear_logp_tile_partials(
            x, weight, target, cap=cap, multiplier=multiplier
        )


def _gemm(a, b, out=None, *, initial=None, accumulate=False, hidden_root=False):
    """FP32 GEMM that walks K in index order, so it resumes exactly from ``initial``."""
    if initial is None:
        acc = a.new_zeros((a.size(0), b.size(1)), dtype=torch.float32)
    else:
        assert out is None and initial.dtype == torch.float32 and initial.is_contiguous()
        acc = initial.clone()
    a, b = a.float(), b.float()
    for k in range(a.size(1)):
        acc += a[:, k, None] * b[k]  # BF16 products are exact in FP32
    if out is None:
        return acc
    # dW adds each completed row-block product.
    return out.add_(acc) if accumulate else out.copy_(acc)


def _split_gemm(a, b, out=None, *, initial=None, **kwargs):
    """Negative control: add the carried accumulator to a separately rounded product."""
    if initial is None:
        return _gemm(a, b, out, **kwargs)
    return initial + _gemm(a, b)


def _fold(roots, dst, order):
    """Add finished FP32 roots in global block order, then round once to BF16."""
    finished = roots.reshape(-1, dst.numel())[list(order)]
    _ROOTS.append(finished)
    acc = torch.zeros(dst.numel())
    for root in finished:
        acc += root
    dst.copy_(acc.view(dst.shape))


def _sm90_projection_cache(*args):
    raise AssertionError("the projection cache is SM90-only")


_KERNELS = {
    _FORWARD: SimpleNamespace(
        triton_softcap_linear_logp_partials=_partials,
        triton_merge_softcap_partials=reference.merge_softcap_tile_partials,
    ),
    _BACKWARD: SimpleNamespace(
        _bf16_gemm=_gemm, _cached_dw=_sm90_projection_cache, _fold_hidden=_fold
    ),
}


def _logp(hidden, weight, ids, comm):
    # The public entry rejects non-CUDA inputs, so its header and target checks are
    # left to the torchrun script.
    return vpsl._ParallelLogP.apply(hidden, weight, ids, comm, "triton", False)


def _check(a, b, name):
    assert a.shape == b.shape and a.dtype == b.dtype, name
    different = (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum()
    assert not different and a.isfinite().all(), f"{name}: {int(different)} byte mismatches"


def _run(comm, n, d, negative=False):
    tp, rank = comm.world_size, comm.rank
    width = _PADDED // tp
    lo, hi = rank * width, min(_VOCAB, (rank + 1) * width)
    torch.manual_seed(501 + n)
    h = torch.randn(n, d, dtype=torch.bfloat16)
    w = (torch.randn(_VOCAB, d) / d**0.5).bfloat16()
    cuts = [r * (_PADDED // 8) + i for r in range(1, 8) for i in (-1, 0)]
    edge = [0, _VOCAB - 1, _VOCAB_TILE - 1, _VOCAB_TILE] + cuts
    ids = torch.tensor((edge * (1 + n // len(edge)))[:n])
    dy = torch.randn(n)
    if negative:
        # Every score is negative, so a zero-filled padding tile (max 0, not -inf)
        # would win the merge if the last rank's padded packet tiles were kept.
        h, w = h.abs(), -w.abs()
        assert (h.float() @ w.float().t()).max() < 0
    # Padded rows are NaN, so reading one would poison the result.
    full = torch.full((_PADDED, d), float("nan"), dtype=torch.bfloat16)
    full[:_VOCAB] = w
    local = full[rank * width : (rank + 1) * width].clone().requires_grad_()
    full.requires_grad_()
    h.requires_grad_()

    _ROOTS.clear()
    want = _logp(h, full, ids, None)
    gh, gw = torch.autograd.grad(want, (h, full), dy)
    roots = _ROOTS[:]
    unpadded = reference.softcap_linear_logp(h.detach(), w, ids, cap=vpsl.CAP, multiplier=vpsl.MULT)
    _check(want, unpadded, "TP1 logp vs WS1 reference")
    assert torch.count_nonzero(gw[_VOCAB:]) == 0

    _ROOTS.clear()
    got = _logp(h, local, ids, comm)
    dx, dw = torch.autograd.grad(got, (h, local), dy)
    for got_roots, want_roots in zip(_ROOTS, roots, strict=True):
        _check(got_roots, want_roots, "FP32 dHidden roots")
    _check(got, want, "logp")
    _check(dx, gh, "dHidden")
    _check(dw[: hi - lo], gw[lo:hi], "dWeight")
    assert torch.count_nonzero(dw[hi - lo :]) == 0
    _check(torch.autograd.grad(_logp(h, local.detach(), ids, comm), h, dy)[0], gh, "frozen head")
    _check(torch.autograd.grad(_logp(h.detach(), local, ids, comm), local, dy)[0], dw, "frozen h")

    _ROOTS.clear()
    with patch.object(_KERNELS[_BACKWARD], "_bf16_gemm", _split_gemm):
        torch.autograd.grad(_logp(h, local, ids, comm), h, dy)
    split = [torch.equal(a, b) for a, b in zip(_ROOTS, roots, strict=True)]
    assert not all(split), "two products summed at a cut went undetected"


def _worker(rank, tp, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=Path(rendezvous).as_uri(),
        world_size=tp,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        comm = TorchDistributedDeterministicCollective(device="cpu")
        # The autograd function enters a CUDA device context, which CPU tensors cannot use.
        with (
            _reduced_vocab(),
            patch.dict(sys.modules, _KERNELS),
            patch("torch.cuda.device", lambda device: nullcontext()),
        ):
            for n, d, negative in ((19, 64, True), (19, 64, False), (257, 32, False)):
                _run(comm, n, d, negative)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_vocab_parallel_matches_tp1_bitwise(tmp_path, tp):
    with _reduced_vocab():
        layout = vpsl._layout(tp)
    assert any(shard.start % _VOCAB_TILE for shard in layout)
    assert 0 < layout[-1].end - layout[-1].start < _PADDED // tp
    if not dist.is_gloo_available():
        pytest.skip("requires the Gloo backend")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            pass
    except PermissionError:
        pytest.skip("Gloo requires IPv4 sockets, which are blocked in this environment")
    mp.spawn(_worker, nprocs=tp, args=(tp, str(tmp_path / "gloo-rendezvous")))
