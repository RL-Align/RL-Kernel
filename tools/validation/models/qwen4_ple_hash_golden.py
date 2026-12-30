# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent scalar oracle and published packed case for Qwen4 PLE hashing."""

from itertools import accumulate, chain

import torch

PUBLISHED_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
PUBLISHED_PRIMES = (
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
EOS = 248044
IMAGE = 248056
VIDEO = 248057

PUBLISHED_REQUESTS = ((13, IMAGE, IMAGE, 17, EOS, 19, 23), (), (248319, VIDEO, 29), (37,))
# Each window is (current, previous, older), with EOS history spelled out.
PUBLISHED_WINDOWS = (
    (13, EOS, EOS),
    (IMAGE, 13, EOS),
    (IMAGE, IMAGE, 13),
    (17, IMAGE, IMAGE),
    (EOS, 17, IMAGE),
    (19, EOS, EOS),
    (23, 19, EOS),
    (248319, EOS, EOS),
    (VIDEO, 248319, EOS),
    (29, VIDEO, 248319),
    (37, EOS, EOS),
)


def oracle_rows(windows, multipliers, primes):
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


def packed_inputs(chunks, histories, device):
    ids = torch.tensor(list(chain.from_iterable(chunks)), dtype=torch.int64, device=device)
    offsets = torch.tensor(list(accumulate(map(len, chunks), initial=0)), device=device)
    previous2 = torch.tensor(histories, dtype=torch.int64, device=device)
    return ids, offsets, previous2
