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


def reference_logits(qc, qs, kc, ks, w):
    """The contract, spelled out: exact block dots, blocks then heads added in order."""
    t, h, _ = qc.shape
    q = mx.decode(qc, qs).double().view(t, h, 4, 32).cpu()
    k = mx.decode(kc, ks).double().view(-1, 4, 32).cpu()
    blocks = torch.einsum("thbd,nbd->thbn", q, k).float()
    head = blocks[:, :, 0]
    for b in range(1, 4):
        head = head + blocks[:, :, b]
    acc = torch.zeros(t, k.shape[0])
    w = w.cpu()
    for i in range(h):
        acc = acc + head[:, i].clamp_min(0) * w[:, i, None]
    return acc


def test_codes_match_fp4_roundtrip_bitwise():
    x = sample(257, 128)
    x[3] = 0
    x[4, :32] = torch.tensor([6.0, -6.0, 5.0, 2.5, 0.25, 0.75, 1.25, 1.75] * 4)
    codes, scales = mx.encode(x)
    assert codes.shape == (257, 64) and scales.shape == (257, 4)
    assert torch.equal(
        mx.decode(codes, scales).view(torch.int16), fp4_roundtrip(x).view(torch.int16)
    )


def test_known_nibbles():
    x = torch.zeros(1, 128, dtype=torch.bfloat16, device=DEV)
    x[0, :4] = torch.tensor([6.0, -0.5, 1.5, -6.0])
    codes, scales = mx.encode(x)
    assert scales[0, 0].item() == 127
    assert codes[0, 0].item() == 0x7 | (0x9 << 4)
    assert codes[0, 1].item() == 0x3 | (0xF << 4)


@pytest.mark.parametrize("t,n,h", [(1, 1, 1), (17, 33, 4), (64, 513, 32)])
def test_logits_equal_the_contract_bitwise(t, n, h):
    qc, qs = mx.encode(sample(t, h, 128, seed=1))
    kc, ks = mx.encode(sample(n, 128, seed=2))
    w = torch.randn(t, h, device=DEV, generator=torch.Generator(DEV).manual_seed(3))
    got = mx.index_logits(qc, qs, kc, ks, w).cpu()
    assert torch.equal(got.view(torch.int32), reference_logits(qc, qs, kc, ks, w).view(torch.int32))


def test_rows_do_not_depend_on_batch_or_tile():
    t, n, h = 37, 300, 32
    qc, qs = mx.encode(sample(t, h, 128, seed=4))
    kc, ks = mx.encode(sample(n, 128, seed=5))
    w = torch.randn(t, h, device=DEV, generator=torch.Generator(DEV).manual_seed(6))
    full = mx.index_logits(qc, qs, kc, ks, w)
    for tile in ((16, 16), (64, 128)):
        assert torch.equal(mx.index_logits(qc, qs, kc, ks, w, tile=tile), full)
    for row in (0, 17, 36):
        one = mx.index_logits(qc[row : row + 1], qs[row : row + 1], kc, ks, w[row : row + 1])
        assert torch.equal(one, full[row : row + 1])
    prefix = mx.index_logits(qc, qs, kc[:129], ks[:129], w)
    assert torch.equal(prefix, full[:, :129])


def test_empty_inputs():
    qc, qs = mx.encode(torch.empty(0, 4, 128, dtype=torch.bfloat16, device=DEV))
    kc, ks = mx.encode(sample(5, 128))
    w = torch.empty(0, 4, device=DEV)
    assert mx.index_logits(qc, qs, kc, ks, w).shape == (0, 5)


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        mx.encode(torch.zeros(2, 64, dtype=torch.bfloat16, device=DEV))
    qc, qs = mx.encode(sample(2, 4, 128))
    kc, ks = mx.encode(sample(3, 128))
    with pytest.raises(ValueError):
        mx.index_logits(qc, qs, kc, ks, torch.zeros(2, 4, device=DEV, dtype=torch.bfloat16))
