# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace
from itertools import accumulate, chain

import pytest
import torch

from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash

_SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59)
_PUBLISHED_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
_PUBLISHED_PRIMES = (
    10000019,
    10000079,
    10000103,
    10000121,
    10000139,
    10000141,
    10000169,
    10000189,
    10000223,
    10000229,
    10000247,
    10000253,
    10000261,
    10000271,
    10000303,
    10000339,
)
_EOS = 248044
_IMAGE = 248056
_VIDEO = 248057


@pytest.fixture(
    scope="module",
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA/HIP device unavailable"
            ),
        ),
    ],
)
def device(request):
    return torch.device(request.param)


@pytest.fixture(scope="module")
def layout(device):
    return PleHashLayout.from_config(
        vocab_size=248320,
        eos_token_id=_EOS,
        ngram_vocab_size_base=10_000_000,
        ple_layer_index=0,
        device=device,
    )


def test_nonzero_dense_layer_layout(device):
    layout = PleHashLayout.from_config(
        vocab_size=248320,
        eos_token_id=_EOS,
        ngram_vocab_size_base=10_000_000,
        ple_layer_index=1,
        device=device,
    )
    # Golden from Transformers 8b604ad7f5d4 using the release config at dense layer 1.
    primes = [
        10000349,
        10000357,
        10000363,
        10000379,
        10000439,
        10000451,
        10000453,
        10000457,
        10000481,
        10000511,
        10000537,
        10000583,
        10000591,
        10000609,
        10000643,
        10000651,
    ]
    assert layout.multipliers.tolist() == [3352040966061, 19752442147475, 10742103100073]
    assert layout.primes.tolist() == primes
    assert layout.offsets.tolist() == list(accumulate(primes[:-1], initial=0))
    # Logical shard sizes depend on the layer's table, even with the same physical stride.
    logical_rows = (layout.offsets[-1] + layout.primes[-1]).item()
    assert ((logical_rows + 511) // 512) * 512 // 128 == 1_250_064


def test_published_layout_and_rows(device, layout):
    assert tuple(layout.multipliers.tolist()) == _PUBLISHED_MULTIPLIERS
    assert tuple(layout.primes.tolist()) == _PUBLISHED_PRIMES
    assert layout.offsets.tolist() == list(accumulate(_PUBLISHED_PRIMES[:-1], initial=0))
    assert (layout.offsets[-1] + layout.primes[-1]).item() == 160_003_086

    rows = ple_ngram_hash(
        torch.tensor([13], device=device),
        torch.tensor([0, 1], device=device),
        torch.tensor([[_EOS, _EOS]], device=device),
        layout,
    )
    expected = torch.tensor(
        [
            [
                9613572,
                14832036,
                23479735,
                30175231,
                49193319,
                55523927,
                66050423,
                77168126,
                87517070,
                93316918,
                100133216,
                115544615,
                123719425,
                131194846,
                144634229,
                155196166,
            ]
        ],
        device=device,
    )
    torch.testing.assert_close(rows, expected, rtol=0, atol=0)


def _oracle_rows(windows, multipliers, primes):
    """Scalar Python oracle over explicit (current, previous, older) windows."""
    rows = []
    for window in windows:
        current, previous, older = [
            (token * multiplier) & ((1 << 64) - 1)
            for token, multiplier in zip(window, multipliers, strict=True)
        ]
        bigram = current ^ previous
        trigram = bigram ^ older
        offset = 0
        row = []
        for head, prime in enumerate(primes):
            mixed = bigram if head < 8 else trigram
            signed = mixed - (1 << 64) if mixed >= 1 << 63 else mixed
            row.append(offset + signed % prime)
            offset += prime
        rows.append(row)
    return rows


def _small_layout(device, multipliers, eos_token_id):
    return PleHashLayout(
        torch.tensor(multipliers, device=device),
        torch.tensor(_SMALL_PRIMES, device=device),
        torch.tensor(list(accumulate(_SMALL_PRIMES[:-1], initial=0)), device=device),
        eos_token_id,
    )


def test_signed_wrap_and_nonnegative_remainder(device):
    multipliers = ((1 << 62) + 1, 3, (1 << 62) + 3)
    layout = _small_layout(device, multipliers, _EOS)
    ids = torch.tensor([7, 1, 1], device=device)
    result = ple_ngram_hash(
        ids, torch.tensor([0, 3], device=device), torch.tensor([[0, 0]], device=device), layout
    )
    # The first bigram and the last trigram have their sign bit set after wrapping.
    expected = torch.tensor(
        _oracle_rows([(7, 0, 0), (1, 7, 0), (1, 1, 7)], multipliers, _SMALL_PRIMES), device=device
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_eos_caps_history_and_current_eos_can_see_previous_tokens(device, layout):
    ids = torch.tensor([13, _EOS, 17, _EOS, _EOS, 19], device=device)
    result = ple_ngram_hash(
        ids, torch.tensor([0, 6], device=device), torch.tensor([[7, 11]], device=device), layout
    )
    windows = [
        (13, 11, 7),
        (_EOS, 13, 11),
        (17, _EOS, _EOS),
        (_EOS, 17, _EOS),
        (_EOS, _EOS, _EOS),
        (19, _EOS, _EOS),
    ]
    expected = torch.tensor(
        _oracle_rows(windows, _PUBLISHED_MULTIPLIERS, _PUBLISHED_PRIMES), device=device
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_empty_packed_segments_own_no_rows(device, layout):
    result = ple_ngram_hash(
        torch.tensor([13, 17, 19], device=device),
        torch.tensor([0, 0, 1, 1, 3, 3], device=device),
        torch.tensor([[1, 2], [3, 5], [101, 102], [7, 11], [103, 104]], device=device),
        layout,
    )
    windows = [(13, 5, 3), (17, 11, 7), (19, 17, 11)]
    expected = torch.tensor(
        _oracle_rows(windows, _PUBLISHED_MULTIPLIERS, _PUBLISHED_PRIMES), device=device
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    empty_ids = torch.empty(0, dtype=torch.int64, device=device)
    for request_count in (0, 2):
        rows = ple_ngram_hash(
            empty_ids,
            torch.zeros(request_count + 1, dtype=torch.int64, device=device),
            torch.full((request_count, 2), _EOS, device=device),
            layout,
        )
        assert rows.shape == (0, 16)
        assert rows.dtype == torch.int64
        assert rows.is_contiguous()


def test_raw_image_and_video_ids_cross_chunk_boundaries(device, layout):
    result = ple_ngram_hash(
        torch.tensor([_IMAGE, _VIDEO, 29], device=device),
        torch.tensor([0, 3], device=device),
        torch.tensor([[248319, _IMAGE]], device=device),
        layout,
    )
    windows = [(_IMAGE, _IMAGE, 248319), (_VIDEO, _IMAGE, _IMAGE), (29, _VIDEO, _IMAGE)]
    expected = torch.tensor(
        _oracle_rows(windows, _PUBLISHED_MULTIPLIERS, _PUBLISHED_PRIMES), device=device
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_prefix_history_keeps_the_last_two_raw_ids(device, layout):
    result = ple_ngram_hash(
        torch.tensor([31, 37, 41, 43], device=device),
        torch.tensor([0, 1, 2, 3, 4], device=device),
        torch.tensor([[_EOS, _EOS], [_EOS, 11], [7, 11], [7, _EOS]], device=device),
        layout,
    )
    windows = [(31, _EOS, _EOS), (37, 11, _EOS), (41, 11, 7), (43, _EOS, _EOS)]
    expected = torch.tensor(
        _oracle_rows(windows, _PUBLISHED_MULTIPLIERS, _PUBLISHED_PRIMES), device=device
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_packed_history_matches_decode(device, layout):
    requests = [(13, _IMAGE, _IMAGE, 17, _EOS, 19, 23), (), (248319, _VIDEO, 29), (37,)]
    windows = [
        (13, _EOS, _EOS),
        (_IMAGE, 13, _EOS),
        (_IMAGE, _IMAGE, 13),
        (17, _IMAGE, _IMAGE),
        (_EOS, 17, _IMAGE),
        (19, _EOS, _EOS),
        (23, 19, _EOS),
        (248319, _EOS, _EOS),
        (_VIDEO, 248319, _EOS),
        (29, _VIDEO, 248319),
        (37, _EOS, _EOS),
    ]
    expected = torch.tensor(
        _oracle_rows(windows, _PUBLISHED_MULTIPLIERS, _PUBLISHED_PRIMES), device=device
    )

    def hash_chunks(chunks, histories):
        ids = torch.tensor(list(chain.from_iterable(chunks)), dtype=torch.int64, device=device)
        offsets = torch.tensor(list(accumulate(map(len, chunks), initial=0)), device=device)
        return ple_ngram_hash(ids, offsets, torch.tensor(histories, device=device), layout)

    lengths = list(map(len, requests))
    initial = [(_EOS, _EOS)] * len(requests)
    prefill = hash_chunks(requests, initial)
    torch.testing.assert_close(prefill, expected, rtol=0, atol=0)
    expected_requests = expected.split(lengths)
    for step in (1, 2, 3):
        parts = [[] for _ in requests]
        for start in range(0, max(lengths), step):
            chunks = [request[start : start + step] for request in requests]
            histories = [((_EOS, _EOS) + request[:start])[-2:] for request in requests]
            rows = hash_chunks(chunks, histories)
            for collected, chunk_rows in zip(
                parts, rows.split(list(map(len, chunks))), strict=True
            ):
                collected.append(chunk_rows)
        torch.testing.assert_close(
            torch.cat([torch.cat(chunks) for chunks in parts]), prefill, rtol=0, atol=0
        )

    # One packed call can finish chunks of different lengths at different prefix depths.
    spans = (slice(4, 7), slice(0, 0), slice(1, 3), slice(0, 1))
    chunks = [request[span] for request, span in zip(requests, spans, strict=True)]
    histories = [
        ((_EOS, _EOS) + request[: span.start])[-2:]
        for request, span in zip(requests, spans, strict=True)
    ]
    torch.testing.assert_close(
        hash_chunks(chunks, histories),
        torch.cat([rows[span] for rows, span in zip(expected_requests, spans, strict=True)]),
        rtol=0,
        atol=0,
    )

    order = (3, 1, 0, 2)
    reordered = hash_chunks([requests[index] for index in order], initial)
    torch.testing.assert_close(
        reordered, torch.cat([expected_requests[index] for index in order]), rtol=0, atol=0
    )


def test_rejects_invalid_tensor_metadata(device, layout):
    ids = torch.tensor([13], device=device)
    offsets = torch.tensor([0, 1], device=device)
    history = torch.tensor([[_EOS, _EOS]], device=device)
    invalid = [
        ("input_ids", ids.view(1, 1), offsets, history, layout),
        ("input_ids", ids.int(), offsets, history, layout),
        ("query_offsets", ids[:0], offsets[:0], history[:0], layout),
        ("query_offsets", ids, offsets.view(1, 2), history, layout),
        ("query_offsets", ids, offsets.int(), history, layout),
        ("query_offsets", ids, offsets.to("meta"), history, layout),
        ("previous2", ids, offsets, history[:, :1], layout),
        ("previous2", ids, offsets, history[:0], layout),
        ("previous2", ids, offsets, history.float(), layout),
        ("multipliers", ids, offsets, history, replace(layout, multipliers=layout.multipliers[:2])),
        ("primes", ids, offsets, history, replace(layout, primes=layout.primes.int())),
        ("offsets", ids, offsets, history, replace(layout, offsets=layout.offsets.to("meta"))),
    ]
    for name, tokens, boundaries, previous2, config in invalid:
        with pytest.raises(ValueError, match=name):
            ple_ngram_hash(tokens, boundaries, previous2, config)


def test_shard_rows_match_unsharded_head_columns(device, layout):
    multipliers = (1, 1, 1)
    small_layout = _small_layout(device, multipliers, 0)
    result = ple_ngram_hash(
        torch.tensor([3, 4, 7], device=device),
        torch.tensor([0, 1, 2, 3], device=device),
        torch.tensor([[0, 0], [0, 0], [2, 5]], device=device),
        small_layout,
    )
    expected = torch.tensor(
        _oracle_rows([(3, 0, 0), (4, 0, 0), (7, 5, 2)], multipliers, _SMALL_PRIMES), device=device
    )
    assert result.shape == (3, 16)
    assert result.dtype == torch.int64
    assert result.is_contiguous()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    # Each populated physical row stores the corresponding global logical row ID.
    shard_rows, physical_stride = 7, 11
    logical_rows = sum(_SMALL_PRIMES)
    shards = (logical_rows + shard_rows - 1) // shard_rows
    logical = torch.arange(shards * shard_rows, device=device).reshape(shards, shard_rows)
    table = torch.full((shards, physical_stride), -1, dtype=torch.int64, device=device)
    table[:, :shard_rows] = logical.masked_fill(logical >= logical_rows, -1)
    shard = result // shard_rows
    local = result % shard_rows
    torch.testing.assert_close(result[:2, 1], torch.tensor([6, 7], device=device), rtol=0, atol=0)
    torch.testing.assert_close(table[shard, local], expected, rtol=0, atol=0)

    # The published dense layer 0 crosses the first shard's padding and ends in shard 127.
    published = ple_ngram_hash(
        torch.tensor([228178, 226340, 17545], device=device),
        torch.tensor([0, 1, 2, 3], device=device),
        torch.tensor([[_EOS, 22], [_EOS, 59], [_EOS, 42]], device=device),
        layout,
    )
    rows = published[(0, 1, 2), (0, 0, 15)]
    shard_rows, physical_stride = 1_250_028, 1_250_304
    shard = rows // shard_rows
    local = rows % shard_rows
    physical_rows = shard * physical_stride + local
    expected = torch.tensor(
        [
            [1_250_027, 0, 1_250_027, 1_250_027],
            [1_250_028, 1, 0, 1_250_304],
            [160_003_085, 127, 1_249_529, 160_038_137],
        ],
        device=device,
    )
    torch.testing.assert_close(
        torch.stack((rows, shard, local, physical_rows), dim=1), expected, rtol=0, atol=0
    )
