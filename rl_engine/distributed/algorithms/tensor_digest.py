# SPDX-License-Identifier: Apache-2.0
"""Exact, device-side tensor fingerprints for reproducibility and weight-sync checks.

:func:`tensor_digest` hashes the raw bytes of a tensor where it lives (GPU or
CPU) and moves only a few integers to the host. The arithmetic is integer only
and never overflows int64, and the per-element terms are combined with a sum,
so the value does not depend on the device, the reduction order or the chunk
size: a CPU and a GPU copy of the same bytes give the same digest.

Construction (per lane ``j`` of :data:`_LANES`, prime ``p_j < 2**31``): split
the bytes into little-endian 16-bit limbs ``v_i``; weight each limb by
``w_i = ((i * a_j + b_j) mod p_j)**2 mod p_j`` and sum ``(v_i * w_i) mod p_j``.
A changed limb moves the lane sum unless ``w_i`` vanishes, so a single-limb
change goes unnoticed with probability about ``1/p`` per lane; four lanes give
about 124 bits. This detects corruption and reordering; it is not a
cryptographic hash and is not meant to resist chosen collisions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import torch

_LANES = (
    (2147483647, 1103515245, 12345),
    (2147483629, 22695477, 1),
    (2147483587, 134775813, 7),
    (2147483563, 69069, 362437),
)
_CHUNK_LIMBS = 1 << 24
DIGEST_ID = "rlk-limb16-quadmod-v1"


def _limbs(tensor: torch.Tensor) -> torch.Tensor:
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    if raw.numel() % 2:
        raw = torch.cat([raw, raw.new_zeros(1)])
    pairs = raw.view(-1, 2).to(torch.int64)
    return pairs[:, 0] | (pairs[:, 1] << 8)


def tensor_lanes(tensor: torch.Tensor) -> tuple[int, ...]:
    """The four lane sums of ``tensor``'s bytes (host ints, exact)."""
    limbs = _limbs(tensor)
    totals = [limbs.new_zeros(()) for _ in _LANES]
    for start in range(0, limbs.numel(), _CHUNK_LIMBS):
        chunk = limbs[start : start + _CHUNK_LIMBS]
        index = torch.arange(start, start + chunk.numel(), device=chunk.device, dtype=torch.int64)
        for lane, (prime, mul, add) in enumerate(_LANES):
            weight = (index * mul + add) % prime
            weight = weight * weight % prime
            totals[lane] = totals[lane] + (chunk * weight % prime).sum()
    return tuple(int(total.item()) % prime for total, (prime, _, _) in zip(totals, _LANES))


def tensor_digest(tensor: torch.Tensor) -> str:
    """32-hex fingerprint of dtype, shape and bytes (see module docstring)."""
    header = json.dumps([str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
    lanes = tensor_lanes(tensor)
    body = hashlib.sha256(header.encode() + b"\0" + json.dumps(lanes).encode()).hexdigest()
    return body[:32]


def combine_digests(digests: Mapping[str, str]) -> str:
    """Order-independent sha256 over ``name -> digest`` (sorted by name)."""
    if not digests:
        raise ValueError("no digests to combine")
    total = hashlib.sha256(DIGEST_ID.encode() + b"\0")
    for name in sorted(digests):
        total.update(name.encode() + b"\0" + digests[name].encode() + b"\n")
    return total.hexdigest()


def named_digests(tensors: Mapping[str, torch.Tensor]) -> dict[str, str]:
    return {name: tensor_digest(value) for name, value in tensors.items()}
