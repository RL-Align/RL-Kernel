# SPDX-License-Identifier: Apache-2.0
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.models.deepseek_v4.lora import LoraAdapter, MoeLora, _padded, reserve_padded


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
    reserved = reserve_padded(ad)
    slots["wo_b"] = reserved
    [(prepared, moe)] = prepare_rollout_adapters([(slots, None)])
    assert moe is None and prepared["wq_a"] is None
    assert prepared["wo_b"] is reserved
    assert slots["wkv"] is ad and prepared["wkv"] is not ad
    assert torch.equal(prepared["wkv"].b, ad.b)


@pytest.fixture
def rollout_model(monkeypatch):
    # Load the real installer without importing vLLM or its FlashMLA extension on CPU.
    vm = SimpleNamespace(
        DeepseekV4DecoderLayer=object, DeepseekV4Model=object, DeepseekV4ForCausalLM=object
    )
    ds = SimpleNamespace(nvidia=SimpleNamespace(model=vm))
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(models=SimpleNamespace(deepseek_v4=ds))
    )
    monkeypatch.setitem(sys.modules, "vllm._flashmla_C", SimpleNamespace(rlk_alias=True))
    monkeypatch.setitem(sys.modules, "vllm.models.deepseek_v4.nvidia.model", vm)
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v4.quant_config",
        SimpleNamespace(DeepseekV4FP8Config=object),
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.sampler", SimpleNamespace(Sampler=object))
    model_cls = runpy.run_module("rl_engine.integrations.dsv4.vllm_model")["RlkDeepseekV4Model"]
    model = model_cls.__new__(model_cls)
    layer = SimpleNamespace(
        attn=SimpleNamespace(fused_wqa_wkv=SimpleNamespace(), wq_b=SimpleNamespace()),
        ffn=SimpleNamespace(moe=SimpleNamespace()),
    )
    model.rlk_layers = lambda: [layer]
    model.hc_head_fn = SimpleNamespace(device=torch.device("cpu"))
    return model, layer


@pytest.mark.parametrize("cache", [None, "0", "1"])
def test_rlk_set_lora(monkeypatch, rollout_model, cache):
    model, layer = rollout_model
    if cache is None:
        monkeypatch.delenv("RL_KERNEL_DSV4_LORA_CACHE", raising=False)
    else:
        monkeypatch.setenv("RL_KERNEL_DSV4_LORA_CACHE", cache)
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)

    def make(seed, rank=16):
        return LoraAdapter.init(24, 27, rank, 32, device="cpu", seed=seed, zero_b=False)

    q, fc, aligned = make(1), make(2), make(3, 64)
    attn = {"wq_a": q, "wkv": None}
    moe = MoeLora(fc1=fc, shared_fc2=aligned)
    model.rlk_set_lora([(attn, moe)])
    [(installed, experts)] = model.rlk_lora
    cached = cache == "1"
    assert attn["wq_a"] is q and moe.fc1 is fc
    assert (installed is not attn) == cached
    assert (experts is not moe) == cached
    assert experts.shared_fc2 is aligned and experts.fc2 is None
    assert layer.ffn.moe.lora is experts
    fused = layer.attn.fused_wqa_wkv.rlk_adapters
    assert fused["wkv"] is None and fused["wq_a"] is installed["wq_a"]
    assert stream.synchronize.call_count == int(cached)
    slots = (installed["wq_a"], experts.fc1)
    captured = [_padded(slot) for slot in slots]
    for slot, source, (a, b) in zip(slots, (q, fc), captured, strict=True):
        assert (slot is not source) == cached
        assert torch.equal(slot.a, source.a) and torch.equal(slot.b, source.b)
        if cached:
            assert slot.a.data_ptr() == a.data_ptr() and slot.b.data_ptr() == b.data_ptr()
            assert slot.b.stride() == b.stride()

    model.rlk_lora_reserved = True
    for step, seed in enumerate((4, 7, 1), 2):
        new_q, new_fc, new_aligned = make(seed), make(seed + 1), make(seed + 2, 64)
        model.rlk_set_lora(
            [({"wq_a": new_q, "wkv": None}, MoeLora(fc1=new_fc, shared_fc2=new_aligned))]
        )
        assert stream.synchronize.call_count == step * int(cached)
        assert fused["wq_a"] is slots[0] and layer.ffn.moe.lora.fc1 is slots[1]
        assert experts.shared_fc2 is aligned and torch.equal(aligned.b, new_aligned.b)
        for slot, new, buffers in zip(slots, (new_q, new_fc), captured, strict=True):
            assert torch.equal(slot.a, new.a) and torch.equal(slot.b, new.b)
            if cached:
                for buf, current, expected in zip(
                    buffers, _padded(slot), _padded(new), strict=True
                ):
                    assert buf.data_ptr() == current.data_ptr()
                    assert torch.equal(buf, expected)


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
