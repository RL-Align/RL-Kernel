# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise both bound projections through Dynamo, before ACL graph capture."""

from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm import ascend_attention as hooks


class Backend:
    head_size = 128
    kv_cache_dtype = torch.bfloat16
    vllm_config = NS(
        model_config=NS(enforce_eager=False),
        parallel_config=NS(),
        compilation_config=NS(cudagraph_mode="FULL_DECODE_ONLY"),
    )

    def forward_impl(self):
        raise AssertionError("projection-only test")


class Projection(torch.nn.Linear):
    tp_size = 1
    quant_method = object()


@pytest.mark.parametrize("device", ["cpu", "npu"])
@torch.inference_mode()
def test_ascend_attention_projection_fullgraph(monkeypatch, device):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires an Ascend device")
    else:

        class StubGemm:
            @torch.compiler.disable
            def linear(self, x, weight):
                assert x.size(0) > 0
                return torch.nn.functional.linear(x, weight)

        monkeypatch.setattr(hooks, "DetGemmAscendOp", StubGemm)

    gemm = hooks.DetGemmAscendOp()
    opts = dict(device=device, dtype=torch.bfloat16)
    layer = NS(
        attn=NS(impl=Backend()),
        qkv_proj=Projection(128, 384, bias=True, **opts),
        o_proj=Projection(128, 128, bias=False, **opts),
    )
    if hasattr(hooks, "bind_rollout_qk"):
        monkeypatch.setattr(hooks, "bind_rollout_qk", lambda layer: None)
    hooks._bind_layer(layer, Backend, (object,), gemm, None)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def forward(x):
        qkv, _ = layer.qkv_proj(x)
        return layer.o_proj(qkv[..., :128])[0]

    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=True)
    for size in (4, 7, 1, 0):
        x = torch.randn(2, size, 128, **opts)
        expected = forward(x)
        assert torch.equal(compiled(x), expected)
        layer.qkv_proj.weight.mul_(-1)
        assert torch.equal(compiled(x), forward(x))
    assert graphs
    for graph in graphs:
        assert (
            sum("rl_kernel.ascend_attention_linear" in str(n.target) for n in graph.graph.nodes)
            == 2
        )
