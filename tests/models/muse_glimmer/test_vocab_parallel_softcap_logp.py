# SPDX-License-Identifier: Apache-2.0
"""Check the exact global iteration order at every physical TP cut."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp import (
    CANONICAL_VOCAB_TILE,
    PADDED,
    VOCAB,
    VOCAB_TILE,
    _forward_step,
    _layout,
    _pack_partials,
)


@pytest.mark.parametrize("rows", [1, 256, 257, 320, 321, 513])
def test_fused_row_schedule_requires_capacity(rows):
    size = 198 * 3 * rows * 4
    comm = SimpleNamespace(
        world_size=8, backend_id="cuda_ipc_fixed_tree", group=None, max_size_bytes=size
    )
    with patch("torch.distributed.get_backend", return_value="nccl"):
        assert _forward_step(rows, 6656, comm) == (rows if 256 < rows <= 320 else 256)
        assert _forward_step(rows, 32, comm) == 256
        comm.max_size_bytes -= 1
        assert _forward_step(rows, 6656, comm) == 256
    comm.max_size_bytes = size
    with patch("torch.distributed.get_backend", return_value="gloo"):
        assert _forward_step(rows, 6656, comm) == 256


@pytest.mark.parametrize("n", [1, 4, 8, 13, 14, 16])
@pytest.mark.parametrize("capacity", [32768, 65536])
def test_ipc_packet_preserves_real_lanes(n, capacity):
    comm = SimpleNamespace(world_size=8, backend_id="cuda_ipc_fixed_tree", max_size_bytes=capacity)
    parts = torch.randn(193, 3, n).unbind(1)
    packet = _pack_partials(parts, 198, comm)
    padded = n < 14 and capacity >= 198 * 3 * 16 * 4
    assert packet.shape == (198, 3, 16 if padded else n)
    assert packet.is_contiguous()
    for i, source in enumerate(parts):
        assert torch.equal(source, packet[:193, i, :n])
    assert torch.isfinite(packet).all()


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_exact_partition(tp):
    assert (VOCAB, PADDED) == (202048, 202752)
    spans = []
    pending = None
    for rank, shard in enumerate(_layout(tp)):
        assert shard.start == rank * (PADDED // tp)
        assert shard.start % CANONICAL_VOCAB_TILE == 0
        cursor = shard.start
        for lo, hi in shard.blocks:
            assert cursor == lo < hi <= shard.end
            if pending is not None:
                assert pending[1] == lo
                lo = pending[0]
                pending = None
            spans.append((lo, hi))
            cursor = hi
        assert cursor == shard.cut
        if cursor < shard.end:
            assert pending is None and shard.end % 32 == 0
            pending = (cursor, shard.end)
    assert pending is None
    assert spans == [(b, min(b + VOCAB_TILE, VOCAB)) for b in range(0, VOCAB, VOCAB_TILE)]


@pytest.mark.parametrize("tp", [0, 3, 16])
def test_invalid_tp(tp):
    with pytest.raises(ValueError):
        _layout(tp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("n", [1, 32, 256, 257, 320, 321])
def test_tile_stride_preserves_ws1_merge(n):
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        triton_merge_softcap_partials,
    )

    merges = [triton_merge_softcap_partials]
    if not torch.version.hip and torch.cuda.get_device_capability()[0] == 9:
        from rl_engine.backends.extension import _C

        merges.append(_C.merge_softcap_linear_logp_sm90)
    parts = torch.rand(1579, 3, n, device="cuda").unbind(1)
    planar = tuple(t.contiguous() for t in parts)
    for merge in merges:
        expected = merge(*planar)
        actual = merge(*parts)
        for a, b in zip(expected, actual, strict=True):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        with pytest.raises((ValueError, RuntimeError)):
            merge(planar[0], parts[1], parts[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("tail", [1, 31, 32, 33, 256])
def test_dw_adds_only_completed_products(tail):
    from rl_engine.backends.shared.triton.logprob.softcap_backward import _bf16_gemm

    gen = torch.Generator(device="cuda").manual_seed(501)
    opts = dict(device="cuda", generator=gen)
    a = torch.randn(tail, 193, **opts).bfloat16().t()
    b = torch.randn(tail, 96, **opts).bfloat16()
    dst = torch.randn(193, 96, **opts)
    expected = dst + _bf16_gemm(a, b)
    actual = _bf16_gemm(a, b, out=dst, accumulate=True)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_hidden_fold_skips_padding_and_keeps_linear_order(tp):
    from rl_engine.backends.shared.triton.logprob.softcap_backward import _fold_hidden

    layout = _layout(tp)
    slots = max(len(spec.blocks) for spec in layout)
    order = tuple(r * slots + i for r, shard in enumerate(layout) for i in range(len(shard.blocks)))
    roots = torch.full((tp * slots, 513), float("nan"), device="cuda")
    roots[list(order)] = 0.0
    # Pairing terms would lose 1. Rounding the roots to BF16 would lose 2**-10.
    for idx, value in zip(order[:5], (2**26, 0, -(2**26), 1, -(1 - 2**-10)), strict=True):
        roots[idx] = value
    dst = torch.empty(513, device="cuda", dtype=torch.bfloat16)
    _fold_hidden(roots, dst, order)
    assert torch.equal(dst, torch.full_like(dst, 2**-10))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("n,d,width", [(3, 32, 33), (65, 96, 129), (33, 6656, 193)])
def test_saved_projection_matches_recomputation(n, d, width):
    from rl_engine.backends.shared.triton.logprob.softcap_backward import _bf16_gemm
    from rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp import _partial_forward

    if torch.version.hip or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("projection cache requires SM90")
    gen = torch.Generator(device="cuda").manual_seed(501)
    opts = dict(device="cuda", generator=gen, dtype=torch.bfloat16)
    x = torch.randn(n, d, **opts)
    weight = torch.randn(width, d, **opts)
    ids = torch.arange(n, device="cuda") % width
    ref = _bf16_gemm(x, weight.t()).bfloat16()
    for backend in ("cuda", "triton"):
        saved = []
        parts = _partial_forward(x, weight, ids, backend, saved)
        assert len(saved) == 1
        assert torch.equal(saved[0].view(torch.int16), ref.view(torch.int16))
        plain = _partial_forward(x, weight, ids, backend)
        for a, b in zip(parts, plain, strict=True):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("n", [1, 32, 255, 256, 257, 271, 288, 330, 512])
def test_cached_dw_preserves_exact_row_boundaries(n):
    from rl_engine.backends.shared.triton.logprob.softcap_backward import _bf16_gemm, _cached_dw

    if torch.version.hip or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("SM90 only")
    gen = torch.Generator(device="cuda").manual_seed(904)
    opts = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    dx = torch.randn(n, 193, **opts)
    x = torch.randn(n, 160, **opts)
    expected = _bf16_gemm(dx[:256].t(), x[:256])
    if n > 256:
        expected.add_(_bf16_gemm(dx[256:].t(), x[256:]))
    actual = _cached_dw(dx, x, torch.empty_like(expected, dtype=x.dtype))
    assert torch.equal(actual.view(torch.int16), expected.bfloat16().view(torch.int16))
