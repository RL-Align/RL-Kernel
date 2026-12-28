# SPDX-License-Identifier: Apache-2.0
"""The vLLM LoRA wrapper must preserve the portable and SM12x dispatch."""

import pytest
import torch

from rl_engine.models.deepseek_v4 import lora


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize(
    "capability,flag",
    [((9, 0), None), ((9, 0), "0"), ((9, 0), "1"), ((12, 0), "0"), ((12, 0), "1")],
)
@torch.no_grad()
def test_vllm_uses_shared_lora_dispatch(monkeypatch, capability, flag):
    pytest.importorskip("vllm")
    from rl_engine.integrations.dsv4.vllm_model import add_lora

    class Linear(torch.nn.Module):
        def forward(self, x):
            self.last_output = (x.clone(), "metadata")
            return self.last_output

    module = Linear()
    # The old setting must have no effect, even if the shared switch is unset.
    monkeypatch.setenv("RL_KERNEL_DSV4_LORA_STORE", "1")
    if flag is None:
        monkeypatch.delenv("RLK_LORA_FUSED_EPILOGUE", raising=False)
    else:
        monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", flag)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    add_lora(module, [("wq_a", 0, 2), ("wkv", 2, 4)])
    adapter = object()
    module.rlk_adapters.update(wq_a=adapter, wkv=None)
    calls = []

    def portable(y, x, ad, *, fused):
        assert fused == (flag == "1")
        assert ad is adapter and x.shape[-1] == 4
        calls.append("portable")
        return y + 1

    def rollout(y, x, active):
        assert active == [(0, 2, adapter)] and x.shape[-1] == 4
        calls.append("rollout")
        y[:, :2] += 1
        return y

    monkeypatch.setattr(lora, "_lora_apply_dense", portable)
    monkeypatch.setattr(lora, "_apply_sm90_slices", rollout)
    result, metadata = module(torch.zeros(3, 4, device="cuda", dtype=torch.bfloat16))
    assert calls == ["rollout" if flag == "1" and capability == (9, 0) else "portable"]
    assert metadata == "metadata"
    assert torch.all(result[:, :2] == 1)
    assert torch.all(result[:, 2:] == 0)
    module.rlk_adapters["wq_a"] = None
    calls.clear()
    assert module(torch.zeros(3, 4, device="cuda", dtype=torch.bfloat16)) is module.last_output
    assert calls == []


@pytest.mark.parametrize("flag", [None, "1"])
def test_lora_apply_skips_none_slices(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("RLK_LORA_FUSED_EPILOGUE", raising=False)
    else:
        monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", flag)
    base = torch.ones(3, 8, dtype=torch.bfloat16)
    x = torch.ones(3, 4, dtype=torch.bfloat16)
    slices = [("a", 0, 2), ("b", 2, 5), ("c", 5, 8)]
    adapter = lora.LoraAdapter.init(4, 3, 16, 7.5, device="cpu", seed=5, zero_b=False)
    ref = base.clone()
    ref[:, 2:5] = lora.lora_apply(base[:, 2:5], x, adapter)
    out = lora.lora_apply(base, x, {"a": None, "b": adapter, "c": None}, slices=slices)
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    assert lora.lora_apply(base, x, {"a": None, "c": None}, slices=slices) is base


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@torch.no_grad()
def test_sm90_pair_shared_flag_and_single_launch(monkeypatch):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 required")
    from rl_engine.backends.shared.triton.gemm import dsv4_lora_sm90 as sm90
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available

    if not deepgemm_available():
        pytest.skip("pinned DeepGEMM required")
    monkeypatch.delenv("RLK_LORA_FUSED_EPILOGUE", raising=False)
    slices = [("wq_a", 0, 128), ("wkv", 128, 192)]
    source = {
        name: lora.LoraAdapter.init(512, hi - lo, 16, 7.5, seed=lo + 1, zero_b=False)
        for name, lo, hi in slices
    }
    x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(8, 192, device="cuda", dtype=torch.bfloat16)
    base_before = base.clone()
    [(adapters, _)] = lora.prepare_rollout_adapters([(source, None)])
    assert not hasattr(adapters["wq_a"], "joint_a")
    ref = torch.cat(
        [lora.lora_apply(base[:, lo:hi], x, adapters[name]) for name, lo, hi in slices], dim=1
    )
    assert torch.equal(
        lora.lora_apply(base, x, adapters, slices=slices).view(torch.uint8), ref.view(torch.uint8)
    )
    monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", "1")
    # Reusing reserved slots must preserve the addresses of already captured projections.
    ptrs = [ad.a.data_ptr() for ad in adapters.values()]
    [(reused, _)] = lora.prepare_rollout_adapters([(adapters, None)])
    assert [ad.a.data_ptr() for ad in reused.values()] == ptrs
    [(adapters, _)] = lora.prepare_rollout_adapters([(source, None)])
    assert all(adapters[name] is not source[name] for name in source)
    count = []
    up = sm90.up

    def traced(y, h, b, scale, *, second=None):
        assert y is base and second is not None and h.shape == (8, 128)
        count.append(1)
        return up(y, h, b, scale, second=second)

    monkeypatch.setattr(sm90, "up", traced)
    out = lora.lora_apply(base, x, adapters, slices=slices)
    assert count == [1]
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(base.view(torch.uint8), base_before.view(torch.uint8))


def test_dispatch_rejects_mismatched_adapter_forms():
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    ad = lora.LoraAdapter.init(4, 4, 16, 32, device="cpu")
    with pytest.raises(TypeError, match="dense projection"):
        lora.lora_apply(x, x, {"q": ad})
    with pytest.raises(TypeError, match="mapping"):
        lora.lora_apply(x, x, ad, slices=[("q", 0, 4)])


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_portable_projection_large_output_offsets():
    from rl_engine.backends.shared.triton.gemm.det_gemm import _det_gemm_fp32_kernel

    # Touch only three rows while exercising a store beyond INT32_MAX.
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires 10 GiB free for the strided FP32 output")
    a = torch.ones(3, 65, dtype=torch.bfloat16, device="cuda")
    b = torch.ones(65, 7, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_strided((3, 7), (2**30 + 32, 1), dtype=torch.float32, device="cuda")
    out.fill_(-1)
    _det_gemm_fp32_kernel[(1, 1)](
        a,
        b,
        out,
        3,
        7,
        65,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=32,
        PROMOTE_INPUTS=True,
    )
    assert torch.all(out == 65)
