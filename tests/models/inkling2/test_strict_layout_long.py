# SPDX-License-Identifier: Apache-2.0
"""INK-56: strict layouts around the 8192-token log-scaling floor (CPU, no GPU needed).

The strict model was validated below 8192 tokens per document, where the full-attention
``tau = 1 + alpha * log(max((pos + 1) / 8192, 1))`` is exactly 1. Position 8191 is the last
row with ``tau == 1``; position 8192 is the first with ``tau > 1``. These tests pin that the
three layouts (training ``full_layout``, chunked ``cached_layout``, ``decode_layout``) agree
bitwise on ``tau`` and on the short-conv history rows for any split of a long document.
"""

import pytest
import torch

from rl_engine.models.inkling2.log_scaling import LOG_SCALING_FLOOR, full_attention_tau
from rl_engine.models.inkling2.strict import StrictInkling2Config
from rl_engine.models.inkling2.strict.layout import (
    cached_layout,
    conv_history,
    decode_layout,
    full_layout,
)

FLOOR = 8192


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32)


def test_floor_constants_agree():
    assert LOG_SCALING_FLOOR == FLOOR
    assert StrictInkling2Config().log_n_floor == FLOOR
    triton = pytest.importorskip("rl_engine.backends.shared.triton.inkling2.norm_clip")
    assert triton.LOG_SCALING_FLOOR == FLOOR


def test_tau_is_one_up_to_8191_and_above_one_from_8192():
    tau = full_layout(torch.arange(FLOOR + 3)).tau
    assert bool((tau[:FLOOR] == 1.0).all())  # positions 0 .. 8191
    assert bool((tau[FLOOR:] > 1.0).all())  # positions 8192 ..
    assert bool((tau[1:] >= tau[:-1]).all())
    assert torch.equal(_bits(tau), _bits(full_attention_tau(torch.arange(FLOOR + 3))))


@pytest.mark.parametrize("length", [FLOOR - 1, FLOOR, FLOOR + 1, 2 * FLOOR, 4 * FLOOR])
def test_tau_matches_reference_for_every_layout(length):
    positions = torch.arange(length)
    want = full_attention_tau(positions)
    assert torch.equal(_bits(full_layout(positions).tau), _bits(want))
    # Chunked prefill at any split, including chunks that straddle 8191 | 8192.
    for chunk in (1, 7, 4096, FLOOR - 1, FLOOR, FLOOR + 1):
        rows, start = [], 0
        while start < length:
            stop = min(start + chunk, length)
            rows.append(cached_layout([(0, stop - start, start)], device="cpu").tau)
            start = stop
        assert torch.equal(_bits(torch.cat(rows)), _bits(want)), chunk
    # Decode: one row per sequence at its own prefix length.
    assert torch.equal(_bits(decode_layout(positions).tau), _bits(want))


def test_packed_documents_restart_tau_at_every_document():
    # Document 0 crosses the floor; document 1 (packed behind it) must restart at tau == 1.
    lengths = (FLOOR + 5, 40, FLOOR - 1)
    positions = torch.cat([torch.arange(n) for n in lengths])
    tau = full_layout(positions).tau
    first, second, third = tau.split(lengths)
    assert bool((first[FLOOR:] > 1.0).all()) and bool((first[:FLOOR] == 1.0).all())
    assert bool((second == 1.0).all()) and bool((third == 1.0).all())


@pytest.mark.parametrize("split", [FLOOR - 2, FLOOR - 1, FLOOR, FLOOR + 1])
def test_conv_history_continues_across_the_floor(split):
    # Rows split in two prefill chunks: the short-conv state of chunk 1 feeds chunk 2.
    length, channels = FLOOR + 6, 3
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(length, channels, generator=gen).bfloat16()
    full_hist, _ = conv_history(x, full_layout(torch.arange(length)))
    first = cached_layout([(0, split, 0)], device="cpu")
    hist_a, state = conv_history(x[:split], first)
    second = cached_layout([(0, length - split, split)], device="cpu")
    hist_b, _ = conv_history(x[split:], second, state)
    got = torch.cat((hist_a, hist_b))
    assert torch.equal(_bits(got.float()), _bits(full_hist.float()))


def test_decode_layout_history_matches_one_row_chunk_at_the_floor():
    for position in (FLOOR - 1, FLOOR, FLOOR + 1):
        x = torch.randn(1, 5).bfloat16()
        state = torch.randn(1, 3, 5).bfloat16()
        hist_d, next_d = conv_history(x, decode_layout(torch.tensor([position])), state)
        chunk = cached_layout([(0, 1, position)], device="cpu")
        hist_c, next_c = conv_history(x, chunk, state)
        assert torch.equal(hist_d, hist_c) and torch.equal(next_d, next_c)


def test_layout_offsets_fit_int32_in_the_8191_to_32k_range():
    n = 4 * FLOOR  # 32768 rows
    layout = full_layout(torch.arange(n))
    assert layout.cu_seqlens.dtype == torch.int32
    assert layout.block_table is not None and layout.block_table.dtype == torch.int32
    assert int(layout.block_table.max()) == n - 1
    assert int(layout.cu_seqlens[-1]) == n
    # Flat element offsets of the widest row tensors at 32K rows stay below 2**31.
    cfg = StrictInkling2Config()
    assert n * cfg.hidden < 2**31
    assert n * cfg.q_dim < 2**31
    assert n * cfg.top_k * 2 * cfg.moe_hidden < 2**31  # routed gate/up rows
