# SPDX-License-Identifier: Apache-2.0
"""INK-56: strict model modes agree bitwise past the 8192 log-scaling floor and past the
1024-token window / bias extent (tiny random config, one GPU).

``test_strict_model.py`` stops at 150 tokens, with a 40-token window: it never reaches full-layer
key tiles beyond the 1024-wide relative-bias extent, the real 1024 window, or a position where
``tau > 1`` (position >= 8192). These cases do.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + Triton")

FLOOR = 8192


def _config(**overrides):
    from rl_engine.models.inkling2.strict import StrictInkling2Config

    base = dict(
        hidden=256,
        vocab_size=512,
        valid_vocab=500,
        n_heads=4,
        n_kv_heads=2,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=40,
        num_experts=16,
        moe_hidden=128,
        gate_rank=64,
    )
    return StrictInkling2Config(**{**base, **overrides})


def _model(config):
    from rl_engine.models.inkling2.strict import StrictInkling2Model, random_weights

    return StrictInkling2Model(random_weights(config, device="cuda", seed=3))


def _doc(seed: int, length: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 500, (length,), generator=gen).cuda()


def _targets(doc: torch.Tensor) -> torch.Tensor:
    return torch.cat((doc[1:], doc.new_full((1,), -100)))


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32)


def _full(model, doc):
    with torch.no_grad():
        return model.forward_full(
            doc, torch.arange(len(doc), device="cuda"), targets=_targets(doc)
        ).logprob


def _incremental(model, doc, *, first: int, chunk: int, tail_decode: int = 0):
    """Prefill ``first`` rows, ``chunk``-row prefills, then ``tail_decode`` decode rows."""
    from rl_engine.models.inkling2.strict import StrictKVPool

    pool = StrictKVPool(model.config, num_pages=-(-len(doc) // 128) + 1, page_size=128)
    state = model.new_sequence(pool)
    targets = _targets(doc)
    stop_prefill = len(doc) - tail_decode
    rows = [model.prefill_chunk([state], [doc[:first]], targets=[targets[:first]]).logprob]
    start = first
    while start < stop_prefill:
        stop = min(start + chunk, stop_prefill)
        out = model.prefill_chunk([state], [doc[start:stop]], targets=[targets[start:stop]])
        rows.append(out.logprob)
        start = stop
    for i in range(stop_prefill, len(doc)):
        rows.append(model.decode_step([state], doc[i : i + 1], targets=targets[i]).logprob)
    state.release()
    return torch.cat(rows)


def test_modes_agree_with_tau_above_one_small_floor():
    """Cheap proxy: floor 64, so ``tau > 1`` for most of a 300-token document."""
    model = _model(_config(log_n_floor=64))
    doc = _doc(0, 300)
    full = _full(model, doc)
    for first, chunk, tail in (
        (300, 300, 0),
        (63, 64, 0),
        (64, 65, 0),
        (200, 37, 40),
        (100, 1, 0),
    ):
        got = _incremental(model, doc, first=first, chunk=chunk, tail_decode=tail)
        assert torch.equal(_bits(got), _bits(full)), (first, chunk, tail)


def test_tau_actually_changes_rows_past_the_floor():
    """The floor is live: rows below it match a no-scaling model, rows at/above it do not."""
    doc = _doc(1, 200)
    scaled = _full(_model(_config(log_n_floor=64)), doc)
    plain = _full(_model(_config(log_n_floor=1 << 30)), doc)
    assert torch.equal(_bits(scaled[:63]), _bits(plain[:63]))
    assert not torch.equal(_bits(scaled[64:]), _bits(plain[64:]))


def test_modes_agree_beyond_window_and_bias_extent():
    """Real window 1024 and a 2400-token document: key tiles past the 1024 bias extent."""
    model = _model(_config(sliding_window=1024))
    doc = _doc(2, 2400)
    full = _full(model, doc)
    for first, chunk, tail in (
        (2400, 2400, 0),
        (1000, 333, 0),
        (1024, 1024, 8),
        (1500, 64, 16),
    ):
        got = _incremental(model, doc, first=first, chunk=chunk, tail_decode=tail)
        assert torch.equal(_bits(got), _bits(full)), (first, chunk, tail)


@pytest.mark.parametrize("length", [FLOOR, FLOOR + 1, FLOOR + 40])
def test_modes_agree_across_the_real_floor(length):
    """Positions 8191 | 8192 with the released floor: full == chunked == decode, bitwise."""
    model = _model(_config(sliding_window=1024))
    doc = _doc(3, length)
    full = _full(model, doc)
    assert not bool(torch.isnan(full).any())
    for first, chunk, tail in (
        (length, length, 0),  # one prefill
        (FLOOR - 1, 5000, 0),  # chunk boundary exactly at 8191 | 8192
        (FLOOR, 4096, 0),
        (4000, 4096, 0),  # the second chunk straddles the floor
        (length - 24, 64, 24),  # decode across the floor
    ):
        first = min(first, length)
        got = _incremental(
            model, doc, first=first, chunk=chunk, tail_decode=min(tail, length - first)
        )
        assert torch.equal(_bits(got), _bits(full)), (length, first, chunk, tail)


def test_prefix_rows_do_not_depend_on_later_tokens_past_the_floor():
    """Causality at length: the first 8200 rows of a 9000-token run equal the 8200-token run."""
    model = _model(_config(sliding_window=1024))
    doc = _doc(4, 9000)
    long = _full(model, doc)
    short = _full(model, doc[:8200])
    # The last short row scores a target of -100, so compare the rows with a real target.
    assert torch.equal(_bits(long[:8199]), _bits(short[:8199]))
