# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The explicit ``backend="reference"`` F3/F4 path: layout invariance and kernel-equal
metadata rules, on CPU."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.attention.gated_attention import (
    global_gated_attention,
    global_gated_attention_paged,
    paged_attention_step,
    write_kv_cache,
)
from rl_engine.ops.attention.local_gated_attention import (
    local_gated_attention,
    local_gated_attention_paged,
)
from rl_engine.reference.attention.gated_attention import gated_attention_fp64

R = "reference"


def _inputs(n, hq=4, hk=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(n, h, 128, generator=g).bfloat16() for h in (hq, hk, hk))
    gate = torch.randn(n, hq * 128, generator=g).bfloat16()
    return q, k, v, gate


def _cu(*lens):
    return torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)


def _lane_sensitive_bmm(monkeypatch):
    """Make every bmm row depend on its lane, as a BLAS whose row results depend on the row's
    place in the tile would. Only tiles anchored at absolute position 0 keep a token's lane."""
    real = torch.bmm

    def bmm(a, b):
        out = real(a, b)
        lane = torch.arange(out.shape[-2], dtype=out.dtype, device=out.device)
        return out + out * (lane[:, None] * 2.0**-18)

    monkeypatch.setattr(torch, "bmm", bmm)


@pytest.mark.parametrize("lane_sensitive", [False, True])
@pytest.mark.parametrize("local", [True, False])
def test_chunked_paged_equals_packed(local, lane_sensitive, monkeypatch):
    n = 2600
    q, k, v, gate = _inputs(n)
    attend = local_gated_attention if local else global_gated_attention
    plain = attend(q, k, v, gate, _cu(n), n, backend=R)
    if lane_sensitive:
        _lane_sensitive_bmm(monkeypatch)
    want = attend(q, k, v, gate, _cu(n), n, backend=R)
    assert torch.equal(want, plain) != lane_sensitive  # the stand-in BLAS changes bits
    pages = 256
    cache = [torch.zeros(pages, 16, 2, 128, dtype=torch.bfloat16) for _ in range(2)]
    paged = local_gated_attention_paged if local else global_gated_attention_paged
    rows, start, origin = [], 0, 0
    for chunk in (700, 1347, 1, 1, 520, 31):
        stop = start + chunk
        if local:
            origin = max(start - 2047, 0) // 512 * 512
        # Logical page p of this row holds absolute positions origin + 16 p onward.
        table = torch.arange(pages, dtype=torch.int32)[None] + origin // 16
        table %= pages
        slots = (table[0].long()[(torch.arange(start, stop) - origin) // 16] * 16) + (
            torch.arange(start, stop) - origin
        ) % 16
        write_kv_cache(k[start:stop], v[start:stop], *cache, slots, backend=R)
        extra = {"kv_origin": torch.tensor([origin], dtype=torch.int32)} if local else {}
        with paged_attention_step(
            cu_seqlens_q=_cu(chunk),
            block_table=table[:, : -(-(stop - origin) // 16)].contiguous(),
            seq_lens=torch.tensor([stop], dtype=torch.int32),
            max_seqlen_q=chunk,
            num_pages=pages,
            backend=R,
            **extra,
        ) as step:
            rows.append(paged(q[start:stop], gate[start:stop], *cache, backend=R, metadata=step))
        start = stop
    assert origin == 512 or not local
    assert torch.equal(torch.cat(rows), want)


def test_packing_invariance_and_accuracy():
    lens = (65, 1, 130)
    q, k, v, gate = _inputs(sum(lens), seed=3)
    for local in (True, False):
        attend = local_gated_attention if local else global_gated_attention
        packed = attend(q, k, v, gate, _cu(*lens), max(lens), backend=R)
        a = lens[0] + lens[1]
        alone = attend(q[a:], k[a:], v[a:], gate[a:], _cu(lens[2]), lens[2], backend=R)
        assert torch.equal(packed[a:], alone)
        want = gated_attention_fp64(
            q.double(),
            k.double(),
            v.double(),
            gate.double(),
            _cu(*lens),
            window=2048 if local else None,
        )
        assert (packed.double() - want).abs().max() < 2e-2


def test_training_gradients_are_finite():
    q, k, v, gate = (t.requires_grad_() for t in _inputs(70, seed=4))
    y = local_gated_attention(q, k, v, gate, _cu(3, 67), 67, backend=R)
    grads = torch.autograd.grad(y.float().square().sum(), (q, k, v, gate))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def _step(**change):
    args = dict(
        cu_seqlens_q=_cu(1),
        block_table=torch.zeros(1, 200, dtype=torch.int32),
        seq_lens=torch.tensor([3000], dtype=torch.int32),
        max_seqlen_q=1,
        num_pages=200,
        backend=R,
        kv_origin=torch.tensor([512], dtype=torch.int32),
    )
    args.update(change)
    with paged_attention_step(**args):
        pass


@pytest.mark.parametrize(
    "change,message",
    [
        ({"kv_origin": torch.tensor([500], dtype=torch.int32)}, "multiple of 512"),
        ({"kv_origin": torch.tensor([1024], dtype=torch.int32)}, "drops keys"),
        (
            {"num_pages": 100, "block_table": torch.full((1, 200), 150, dtype=torch.int32)},
            "outside",
        ),
        ({"seq_lens": torch.tensor([3000], dtype=torch.int64)}, "int32"),
        ({"block_table": torch.zeros(1, 10, dtype=torch.int32)}, "block table"),
    ],
)
def test_paged_metadata_rules(change, message):
    _step()
    with pytest.raises(ValueError, match=message):
        _step(**change)


def test_kv_write_and_backend_rules():
    k = torch.zeros(3, 2, 128, dtype=torch.bfloat16)
    cache = [torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16) for _ in range(2)]
    with pytest.raises(ValueError, match="duplicate"):
        write_kv_cache(k, k, *cache, torch.tensor([1, 1, -1]), backend=R)
    with pytest.raises(ValueError, match="outside"):
        write_kv_cache(k, k, *cache, torch.tensor([0, 16, -1]), backend=R)
    write_kv_cache(k + 1, k + 2, *cache, torch.tensor([4, -1, 0]), backend=R)
    assert cache[0][0, 4].eq(1).all() and cache[1][0, 0].eq(2).all() and cache[0][0, 1].eq(0).all()
    q, _, _, gate = _inputs(1)
    meta = dict(
        cu_seqlens_q=_cu(1),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_seqlen_q=1,
    )
    origin = torch.tensor([0], dtype=torch.int32)
    with paged_attention_step(**meta, num_pages=1, backend=R, kv_origin=origin) as step:
        with pytest.raises(ValueError, match="local attention only"):
            global_gated_attention_paged(q, gate, *cache, backend=R, metadata=step)
        with pytest.raises(ValueError, match="cannot mix"):
            local_gated_attention_paged(q, gate, *cache, backend=R, metadata=step, **meta)
        local_gated_attention_paged(q, gate, *cache, backend=R, metadata=step)
    with pytest.raises(ValueError, match="active reference"):
        local_gated_attention_paged(q, gate, *cache, backend=R, metadata=step)
    for bad in ("cpu", "pytorch", "auto"):
        with pytest.raises(ValueError, match="backend"):
            write_kv_cache(k, k, *cache, torch.tensor([0, 1, 2]), backend=bad)
