# SPDX-License-Identifier: Apache-2.0
"""position_digests (one Triton launch) == the reference position_digest definition, bit for bit (CUDA only)."""

import pytest
import torch

from rl_engine.integrations.common import muse_strict as ms

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def _rnd(shape, dtype, g):
    n = 1
    for d in shape:
        n *= d
    if dtype == torch.bfloat16:
        return torch.randint(-32768, 32768, (n,), generator=g, dtype=torch.int32).to(torch.int16).view(dtype).reshape(shape)
    return torch.randint(-2**31, 2**31 - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32).view(dtype).reshape(shape)


def test_triton_digest_equals_reference():
    g = torch.Generator().manual_seed(0)
    shapes = [((4096,), torch.bfloat16), ((1,), torch.float32), ((3,), torch.float32), ((5, 7), torch.float32),
              ((32, 4096), torch.bfloat16), ((12288, 32), torch.bfloat16), ((6, 3), torch.bfloat16),
              ((7, 2), torch.bfloat16), ((3, 5, 4), torch.bfloat16), ((2048, 1024), torch.bfloat16),
              ((1000, 1001), torch.float32), ((2, 4097), torch.bfloat16)]
    cpu = [_rnd(s, d, g) for s, d in shapes]
    ref = torch.stack([ms._position_digest_ref(t) for t in cpu])
    gpu = [t.cuda() for t in cpu]
    assert torch.equal(ms.position_digests(gpu).cpu(), ref)
    assert torch.equal(torch.stack([ms.position_digest(t) for t in gpu]).cpu(), ref)
    t = gpu[9].clone()
    a = ms.position_digests([t]).item()
    t[[0, 1]] = t[[1, 0]]
    assert ms.position_digests([t]).item() != a
