# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

if not torch.cuda.is_available() or not torch.version.hip:
    pytest.skip("needs an AMD ROCm GPU", allow_module_level=True)

from rl_engine.backends.rocm.attention import v41_index_mxfp4 as mx  # noqa: E402
from rl_engine.backends.rocm.attention.v41_transforms import fp4_roundtrip  # noqa: E402

DEV = "cuda"


def sample(*shape, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(*shape, generator=g, device=DEV) * torch.exp2(
        torch.randint(-12, 12, (*shape[:-1], 4, 1), generator=g, device=DEV).float()
    ).repeat_interleave(32, -2).reshape(*shape[:-1], -1)
    x = x.bfloat16()
    x[..., :7] = 0
    return x


def weights(t, h, seed):
    return torch.randn(t, h, device=DEV, generator=torch.Generator(DEV).manual_seed(seed))


def reference_logits(q, k, w):
    """The contract, spelled out: exact block dots, blocks then heads added in order."""
    t, h, _ = q.shape
    qv = mx.decode(q).double().view(t, h, 4, 32).cpu()
    kv = mx.decode(k[:, : mx.ROW_BYTES].contiguous()).double().view(-1, 4, 32).cpu()
    blocks = torch.einsum("thbd,nbd->thbn", qv, kv).float()
    head = blocks[:, :, 0]
    for b in range(1, 4):
        head = head + blocks[:, :, b]
    acc = torch.zeros(t, kv.shape[0])
    w = w.cpu()
    for i in range(h):
        acc = acc + head[:, i].clamp_min(0) * w[:, i, None]
    return acc


def test_codes_match_fp4_roundtrip_bitwise():
    x = sample(257, 128)
    x[3] = 0
    x[4, :32] = torch.tensor([6.0, -6.0, 5.0, 2.5, 0.25, 0.75, 1.25, 1.75] * 4)
    packed = mx.encode(x)
    assert packed.shape == (257, 68)
    assert torch.equal(mx.decode(packed).view(torch.int16), fp4_roundtrip(x).view(torch.int16))


def test_known_layout():
    x = torch.zeros(1, 128, dtype=torch.bfloat16, device=DEV)
    x[0, :4] = torch.tensor([6.0, -0.5, 1.5, -6.0])
    packed = mx.encode(x)[0]
    assert packed[64].item() == 127
    assert packed[0].item() == 0x7 | (0x9 << 4)
    assert packed[1].item() == 0x3 | (0xF << 4)


@pytest.mark.parametrize("t,n,h", [(1, 1, 1), (17, 33, 4), (64, 513, 32)])
def test_logits_equal_the_contract_bitwise(t, n, h):
    q = mx.encode(sample(t, h, 128, seed=1))
    k = mx.encode(sample(n, 128, seed=2))
    w = weights(t, h, 3)
    got = mx.index_logits(q, k, w).cpu()
    assert torch.equal(got.view(torch.int32), reference_logits(q, k, w).view(torch.int32))


def test_keys_in_wider_slots():
    q = mx.encode(sample(9, 8, 128, seed=7))
    k = mx.encode(sample(40, 128, seed=8))
    slots = torch.full((40, 132), 0xAB, dtype=torch.uint8, device=DEV)
    slots[:, :68] = k
    w = weights(9, 8, 9)
    assert torch.equal(mx.index_logits(q, slots, w), mx.index_logits(q, k, w))


def test_rows_do_not_depend_on_batch_or_tile():
    t, n, h = 37, 300, 32
    q = mx.encode(sample(t, h, 128, seed=4))
    k = mx.encode(sample(n, 128, seed=5))
    w = weights(t, h, 6)
    full = mx.index_logits(q, k, w)
    for tile in ((16, 16), (64, 128)):
        assert torch.equal(mx.index_logits(q, k, w, tile=tile), full)
    for row in (0, 17, 36):
        assert torch.equal(
            mx.index_logits(q[row : row + 1], k, w[row : row + 1]), full[row : row + 1]
        )
    assert torch.equal(mx.index_logits(q, k[:129], w), full[:, :129])


def test_empty_inputs():
    q = mx.encode(torch.empty(0, 4, 128, dtype=torch.bfloat16, device=DEV))
    k = mx.encode(sample(5, 128))
    assert mx.index_logits(q, k, torch.empty(0, 4, device=DEV)).shape == (0, 5)
    assert mx.index_logits(mx.encode(sample(2, 4, 128)), k[:0], weights(2, 4, 1)).shape == (2, 0)


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        mx.encode(torch.zeros(2, 64, dtype=torch.bfloat16, device=DEV))
    q = mx.encode(sample(2, 4, 128))
    k = mx.encode(sample(3, 128))
    with pytest.raises(ValueError):
        mx.index_logits(q, k, torch.zeros(2, 4, device=DEV, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        mx.index_logits(q, k[:, :64], weights(2, 4, 1))
