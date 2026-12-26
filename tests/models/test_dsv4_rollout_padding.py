# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from rl_engine.models.deepseek_v4.lora import LoraAdapter, _padded, reserve_padded


@pytest.mark.parametrize("rank", [1, 16, 63, 64, 65])
def test_update_preserves_capture_storage(rank):
    def make(seed):
        return LoraAdapter.init(24, 27, rank, 32, device="cpu", seed=seed, zero_b=seed == 0)

    slot = reserve_padded(make(0))
    assert reserve_padded(slot) is slot
    buf = _padded(slot)
    for seed in (1, 2, 1):
        new = make(seed)
        expected = _padded(new)
        # Without sync, the old adapter must fail the comparison.
        assert not torch.equal(buf[1], expected[1])
        slot.a.copy_(new.a)
        slot.b.copy_(new.b)
        for x, y, z in zip(buf, _padded(slot), expected, strict=True):
            assert x.data_ptr() == y.data_ptr()
            assert y.is_contiguous()
            assert torch.equal(y.view(torch.uint8), z.view(torch.uint8))


@pytest.mark.parametrize("rank", [1, 16, 63, 64, 65])
@pytest.mark.parametrize("reserved", [False, True])
def test_split_padding_reads_current_weight(monkeypatch, rank, reserved):
    from rl_engine.models.deepseek_v4 import lora

    ad = LoraAdapter.init(24, 27, rank, 32, device="cpu", seed=1, zero_b=False)
    if reserved:
        ad = reserve_padded(ad)
    x = torch.randn(7, 24, dtype=torch.bfloat16)
    base = torch.randn(7, 27, dtype=torch.bfloat16)
    rp = ((rank + 63) // 64) * 64

    def unused(*args):
        pytest.fail("prepared the unused side of the projection")

    for seed in (2, 3, 1):
        new = LoraAdapter.init(24, 27, rank, 32, device="cpu", seed=seed, zero_b=False)
        ad.a.copy_(new.a)
        ad.b.copy_(new.b)
        a = torch.nn.functional.pad(new.a, (0, 0, 0, rp - rank))
        b = torch.nn.functional.pad(new.b, (0, rp - rank))
        h = (x.float() @ a.float().T).bfloat16()
        expected = (h.float() @ b.float().T) * ad.scale
        with monkeypatch.context() as m:
            m.setattr(lora, "_padded_b", unused)
            hidden = lora.lora_hidden(x, ad)
        with monkeypatch.context() as m:
            m.setattr(lora, "_padded_a", unused)
            out = lora.lora_up(hidden, ad)
        assert hidden.is_contiguous()
        assert torch.equal(hidden, h[:, :rank])
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(lora.lora_delta(x, ad).view(torch.uint8), expected.view(torch.uint8))
        ref_y = (base.float() + expected).bfloat16()
        assert torch.equal(lora.lora_apply(base, x, ad).view(torch.uint8), ref_y.view(torch.uint8))
        for got, ref in zip(lora._padded(ad), (a, b), strict=True):
            assert got.is_contiguous()
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))


def test_prepare_skips_empty_slots():
    from rl_engine.models.deepseek_v4.lora import prepare_rollout_adapters

    ad = LoraAdapter.init(24, 27, 16, 32, device="cpu", seed=7, zero_b=False)
    slots = {"wq_a": None, "wkv": ad}
    prepare_rollout_adapters([(slots, None)])
    assert slots["wq_a"] is None
    assert slots["wkv"] is not ad
    assert torch.equal(slots["wkv"].b, ad.b)


def test_graph_replay_reads_updated_storage():
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available
    from rl_engine.models.deepseek_v4.lora import lora_apply

    if not (torch.cuda.is_available() and deepgemm_available()):
        pytest.skip("SM90 + DeepGEMM")

    def make(seed):
        return LoraAdapter.init(4096, 1024, 16, 32, seed=seed, zero_b=False)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
        y = torch.zeros(8, 1024, device="cuda", dtype=torch.bfloat16)
        slot = reserve_padded(make(1))
        for _ in range(3):
            lora_apply(y, x, slot)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = lora_apply(y, x, slot)
        for seed in (2, 3, 1):
            new = make(seed)
            expected = lora_apply(y, x, new)
            graph.replay()
            assert not torch.equal(out, expected)
            slot.a.copy_(new.a)
            slot.b.copy_(new.b)
            graph.replay()
            assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
