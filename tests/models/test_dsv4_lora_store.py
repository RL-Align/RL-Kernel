# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA store")


@pytest.mark.parametrize("width", [1, 127, 256, 513, 4096])
def test_bf16_writeback(width):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_store import store_delta

    base = torch.randn(7, width + 6, dtype=torch.bfloat16, device="cuda")
    dst = torch.full_like(base, 42.0)
    delta = torch.randn(7, width, dtype=torch.float32, device="cuda")
    scale = 1.0 + 2**-13
    base[0, 3] = -1
    delta[0, 0] = 1.0 - 2**-13
    expected = dst.clone()
    expected[:, 3:-3] = (base[:, 3:-3].float() + delta * scale).bfloat16()
    # FMA would give -2**-26 instead of zero.
    assert expected[0, 3].item() == 0
    store_delta(base[:, 3:-3], delta, scale, dst[:, 3:-3])
    assert torch.equal(dst.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("m,n0,n1", [(0, 1024, 512), (1, 1024, 512), (17, 129, 513)])
def test_paired_writeback(m, n0, n1):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_store import store_pair

    x = torch.randn(m, n0 + n1 + 8, dtype=torch.bfloat16, device="cuda")
    d0, d1 = (torch.randn(m, n, device="cuda") for n in (n0, n1))
    dst = torch.full_like(x, 42)
    a, b = 1 + 2**-13, -(1 + 2**-13)
    if m:
        x[0, 4] = x[0, 4 + n0] = -1
        d0[0, 0], d1[0, 0] = 1 - 2**-13, -(1 - 2**-13)
    expected = dst.clone()
    expected[:, 4:-4] = (x[:, 4:-4].float() + torch.cat([d0 * a, d1 * b], dim=1)).bfloat16()
    store_pair(x[:, 4:-4], d0, a, d1, b, dst[:, 4:-4])
    assert torch.equal(expected.view(torch.uint8), dst.view(torch.uint8))


@pytest.mark.parametrize("tokens,rank", [(1, 16), (8, 64), (64, 16), (129, 65)])
@pytest.mark.parametrize("pair", [True, False])
@torch.no_grad()
def test_rollout_projection_bytes(monkeypatch, tokens, rank, pair):
    """Check the input and output of both GEMMs, including the BF16 conversion."""
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available
    from rl_engine.models.deepseek_v4 import lora

    if torch.cuda.get_device_capability() != (9, 0) or not deepgemm_available():
        pytest.skip("pinned DeepGEMM required")
    x = torch.randn(tokens, 4096, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(tokens, 1536, device="cuda", dtype=torch.bfloat16)
    slices = [("wq_a", 0, 1024), ("wkv", 1024, 1536)]
    weights = {
        name: lora.LoraAdapter.init(
            4096, hi - lo, rank, 19.75 if name == "wq_a" else 7.5, seed=lo, zero_b=False
        )
        for name, lo, hi in slices
        if pair or lo != 0
    }
    prepared = {k: lora.reserve_padded(v) for k, v in weights.items()}
    gemm = lora._gemm_nt
    seen = []

    def capture(arg, weight):
        result = gemm(arg, weight)
        seen.extend((arg.clone(), result.clone()))
        return result

    monkeypatch.setattr(lora, "_gemm_nt", capture)
    monkeypatch.delenv("RLK_LORA_FUSED_EPILOGUE", raising=False)
    expected = base.clone()
    for key, lo, hi in slices:
        if key in weights:
            expected[:, lo:hi] = lora.lora_apply(base[:, lo:hi], x, weights[key])
    reference = seen.copy()
    seen.clear()
    monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", "1")
    from unittest.mock import patch

    from rl_engine.backends.shared.triton.gemm import dsv4_lora_store as stores

    name = "store_pair" if pair else "store_delta"
    with patch.object(stores, name, wraps=getattr(stores, name)) as write:
        actual = lora.lora_apply(base, x, prepared, slices=slices)
    write.assert_called_once()
    args = write.call_args.args
    start = 0 if pair else slices[1][1]
    assert args[0].is_set_to(base[:, start:])
    assert args[-1].is_set_to(actual[:, start:])
    if pair:
        assert args[2] == weights["wq_a"].scale
        assert args[4] == weights["wkv"].scale
    else:
        assert args[2] == weights["wkv"].scale
    assert len(reference) == 4 * len(weights)
    for a, b in zip([*reference, expected], [*seen, actual], strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.isfinite(a).all()
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("paired", [False, True])
def test_writeback_large_strided_base_and_destination(paired):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_store import store_delta, store_pair

    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("requires 6 GiB free for the strided BF16 allocation")
    m, n0, n1 = 3, 129, 257
    width = n0 + n1
    # Use disjoint source and destination slices of one allocation. Only the
    # logical rows are touched, including the row after the 2**31 element boundary.
    backing = torch.empty_strided(
        (m, 2 * width + 3), ((1 << 30) + 32, 1), device="cuda", dtype=torch.bfloat16
    )
    base = backing[:, :width]
    out = backing[:, width + 1 : 2 * width + 1]
    base.copy_(torch.randn_like(base))
    base_before = base.clone()
    out.fill_(99)
    backing[:, width].fill_(17)
    backing[:, 2 * width + 1 :].fill_(19)
    d0, d1 = (torch.randn(m, n, device="cuda", dtype=torch.float32) for n in (n0, n1))
    a0, a1 = 0.37, -0.625
    expected = torch.full_like(out, 99)
    expected[:, :n0] = (base[:, :n0].float() + d0 * a0).bfloat16()
    if paired:
        expected[:, n0:] = (base[:, n0:].float() + d1 * a1).bfloat16()
        store_pair(base, d0, a0, d1, a1, out)
    else:
        store_delta(base[:, :n0], d0, a0, out[:, :n0])
    assert torch.equal(out.contiguous().view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(base.contiguous().view(torch.uint8), base_before.view(torch.uint8))
    assert torch.all(backing[:, width] == 17)
    assert torch.all(backing[:, 2 * width + 1 :] == 19)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_store_uses_operand_device(monkeypatch):
    from rl_engine.backends.shared.triton.gemm import dsv4_lora_store as stores

    current = torch.cuda.current_device()
    other = 1 if current == 0 else 0
    base = torch.ones(3, 12, dtype=torch.bfloat16, device=f"cuda:{other}")
    delta = torch.ones_like(base, dtype=torch.float32)
    out = torch.empty_like(base)

    class CheckedLaunch:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            assert torch.cuda.current_device() == other
            return self.kernel[grid]

    for name in ("_store", "_pair"):
        monkeypatch.setattr(stores, name, CheckedLaunch(getattr(stores, name)))
    stores.store_delta(base, delta, 2.0, out)
    assert torch.cuda.current_device() == current
    assert torch.all(out == 3)
    d = delta[:, :6].contiguous()
    stores.store_pair(base, d, 1.0, d, -1.0, out)
    assert torch.cuda.current_device() == current
    assert torch.all(out[:, :6] == 2) and torch.all(out[:, 6:] == 0)
