# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One-GPU checks of the ablation rows' stock providers against the strict ones.

    python -m pytest tests/models/qwen3_next/check_qwen3_next_ablation.py

Each stock provider must compute the same function as the strict one it replaces (close,
not equal), keep the strict layouts (state banks, route order), and differentiate where
VIME trains through it. Needs a CUDA GPU, the built ``rl_engine._C``, vLLM 0.30.0, FLA,
Transformer Engine and VIME (the Qwen3-Next training environment).
"""

import pytest
import torch

from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture(autouse=True)
def clean_state():
    ablation._reset_for_tests()
    torch.manual_seed(0)
    yield
    ablation._reset_for_tests()


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def gdn_inputs(lengths=(5, 17, 64), blocks=5, device="cuda"):
    from rl_engine.integrations.engines.train.vllm.qwen3_next_provider import GDNState

    tokens = sum(lengths)
    qkv = (torch.randn(tokens, 2048, device=device) * 0.5).to(torch.bfloat16)
    a = torch.randn(tokens, 8, device=device).to(torch.bfloat16)
    b = torch.randn(tokens, 8, device=device).to(torch.bfloat16)
    A_log = torch.rand(8, device=device).log().to(torch.bfloat16).float()
    dt_bias = torch.randn(8, device=device).to(torch.bfloat16).float()
    conv = (torch.randn(2048, 4, device=device) * 0.3).to(torch.bfloat16)
    state = GDNState(
        torch.zeros(blocks, 2048, 3, device=device, dtype=torch.bfloat16),
        torch.zeros(blocks, 8, 128, 128, device=device, dtype=torch.float32),
    )
    indices = torch.arange(1, len(lengths) + 1, device=device, dtype=torch.int32)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return qkv, a, b, A_log, dt_bias, conv, state, indices, cu


def strict_core(qkv, a, b, A_log, dt_bias, conv, state, indices, cu):
    from rl_engine.integrations.engines.train.vllm.qwen3_next_conv import causal_conv_sequence
    from rl_engine.integrations.engines.train.vllm.qwen3_next_gdn import packed_recurrent_sequence

    convolved, conv_state = causal_conv_sequence(qkv, state.convolution, conv, indices, cu)
    out, recurrent = packed_recurrent_sequence(
        convolved, a, b, A_log, dt_bias, state.recurrent, indices, cu, num_k_heads=4
    )
    return convolved, out, conv_state, recurrent


@pytest.mark.parametrize("native_recurrence", [False, True])
def test_fla_replay_core_matches_the_strict_core(native_recurrence):
    from rl_engine.models.qwen3_next.qwen3_next_ablation_gdn import replay_gdn_core

    inputs = gdn_inputs()
    _, strict_out, strict_conv, strict_state = strict_core(*inputs)
    out, state = replay_gdn_core(*inputs, num_k_heads=4, native_recurrence=native_recurrence)
    assert out.shape == strict_out.shape and out.dtype == strict_out.dtype
    assert rel(out, strict_out) < 2e-2
    # Same bank layouts: conv [blocks, 2048, 3] (last three inputs), recurrent [N, HV, V, K].
    assert rel(state.convolution, strict_conv) < 1e-6
    assert rel(state.recurrent, strict_state) < 2e-2
    assert not state.recurrent[0].any() and not state.recurrent[4].any()


def test_fla_replay_core_differentiates_and_refuses_continuations():
    from rl_engine.models.qwen3_next.qwen3_next_ablation_gdn import replay_gdn_core

    qkv, a, b, A_log, dt_bias, conv, state, indices, cu = gdn_inputs()
    qkv.requires_grad_(True)
    A_log.requires_grad_(True)
    out, _ = replay_gdn_core(
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        conv,
        state,
        indices,
        cu,
        num_k_heads=4,
        native_recurrence=True,
    )
    out.float().square().sum().backward()
    assert qkv.grad is not None and torch.isfinite(qkv.grad).all() and qkv.grad.abs().sum() > 0
    assert A_log.grad is not None and torch.isfinite(A_log.grad).all()
    state.recurrent[1].fill_(1)
    with pytest.raises(ValueError, match="position zero"):
        replay_gdn_core(
            qkv,
            a,
            b,
            A_log,
            dt_bias,
            conv,
            state,
            indices,
            cu,
            num_k_heads=4,
            native_recurrence=True,
        )


def moe_inputs(tokens=37):
    x = (torch.randn(tokens, 2048, device="cuda") * 0.5).to(torch.bfloat16)
    gate_up = (torch.randn(512, 256, 2048, device="cuda") * 0.02).to(torch.bfloat16)
    down = (torch.randn(512, 2048, 128, device="cuda") * 0.02).to(torch.bfloat16)
    router = (torch.randn(512, 2048, device="cuda") * 0.02).to(torch.bfloat16)
    return x, router, gate_up, down


@pytest.mark.parametrize("engine", ["vllm", "vime"])
def test_stock_moe_gemm_matches_the_strict_grouped_kernel(engine):
    from rl_engine.models.qwen3_next.qwen3_next_forward import shared_moe

    x, router, gate_up, down = moe_inputs()
    strict, strict_routes = shared_moe(x, router, gate_up, down)
    ablation.activate("A6", engine=engine)
    stock, routes = shared_moe(x, router, gate_up, down)
    assert torch.equal(routes.indices, strict_routes.indices)
    assert rel(stock, strict) < 1e-2


def test_replay_grouped_gemm_differentiates():
    from rl_engine.models.qwen3_next.qwen3_next_forward import shared_moe

    x, router, gate_up, down = moe_inputs()
    x.requires_grad_(True)
    gate_up.requires_grad_(True)
    ablation.activate("A6", engine="vime")
    out, _ = shared_moe(x, router, gate_up, down)
    out.float().square().sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert torch.isfinite(gate_up.grad).all() and gate_up.grad.abs().sum() > 0


@pytest.mark.parametrize("engine", ["vllm", "vime"])
def test_stock_routing_and_combine_match_the_strict_ones(engine):
    from rl_engine.models.qwen3_next.qwen3_next_forward import shared_moe

    x, router, gate_up, down = moe_inputs()
    strict, strict_routes = shared_moe(x, router, gate_up, down)
    ablation.activate("A5", engine=engine)
    stock, routes = shared_moe(x, router, gate_up, down)
    agree = (routes.indices.sort(-1).values == strict_routes.indices.sort(-1).values).float()
    assert agree.mean() > 0.99
    assert rel(stock, strict) < 2e-2


def test_stock_replay_attention_matches_the_strict_kernel():
    from rl_engine.models.qwen3_next.qwen3_next_forward import shared_attention

    q = torch.randn(1, 4, 300, 256, device="cuda").to(torch.bfloat16)
    k = torch.randn(1, 1, 300, 256, device="cuda").to(torch.bfloat16)
    v = torch.randn(1, 1, 300, 256, device="cuda").to(torch.bfloat16)
    strict = shared_attention(q, k, v)
    ablation.activate("A7", engine="vime")
    stock = shared_attention(q, k, v)
    assert stock.shape == strict.shape and rel(stock, strict) < 1e-2


def test_te_rope_matches_the_strict_rotation():
    from rl_engine.models.qwen3_next.qwen3_next_tp_blocks import TP4FullAttention

    module = type("M", (), {"rope_theta": 10000000.0})()
    value = torch.randn(50, 4, 256, device="cuda").to(torch.bfloat16)
    positions = torch.arange(100, 150, device="cuda")
    strict = TP4FullAttention._rotate(module, value, positions)
    ablation.activate("A10", engine="vime")
    stock = TP4FullAttention._rotate(module, value, positions)
    assert torch.equal(stock[..., 64:], value[..., 64:])
    assert rel(stock, strict) < 1e-2


@pytest.mark.parametrize("engine", ["vllm", "vime"])
def test_stock_norms_match_the_strict_ones(engine):
    from rl_engine.backends.cuda.norm.rmsnorm import (
        Qwen3NextRMSNormCudaOp,
        Qwen3NextRMSNormGatedCudaOp,
    )

    x = torch.randn(64, 2048, device="cuda").to(torch.bfloat16)
    w = (torch.randn(2048, device="cuda") * 0.1).to(torch.bfloat16)
    strict = Qwen3NextRMSNormCudaOp()(x, w, eps=1e-6)
    ablation.activate("A11", engine=engine)
    assert rel(ablation.stock_rms_norm(x, w, 1e-6), strict) < 1e-2
    h = torch.randn(64 * 8, 128, device="cuda").to(torch.bfloat16)
    z = torch.randn(64 * 8, 128, device="cuda").to(torch.bfloat16)
    g = (1 + torch.randn(128, device="cuda") * 0.1).to(torch.bfloat16)
    strict = Qwen3NextRMSNormGatedCudaOp()(h, g, z, eps=1e-6)
    assert rel(ablation.stock_gated_norm(h, g, z, 1e-6), strict) < 1e-2


def test_vime_stock_logprob_matches_the_strict_provider(tmp_path):
    import torch.distributed as dist

    from rl_engine.models.qwen3_next.qwen3_next_forward import shared_logprob
    from rl_engine.models.qwen3_next.qwen3_next_logprob import qwen_logprob_contract

    if not dist.is_initialized():
        dist.init_process_group(
            "nccl", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
        )
    group = dist.new_group([0])
    logits = (torch.randn(24, 151936, device="cuda") * 3).to(torch.bfloat16)
    targets = torch.randint(0, 151936, (24,), device="cuda")
    strict, _, _ = shared_logprob(
        logits,
        targets,
        contract=qwen_logprob_contract(logits, rank=0, world_size=1),
        tp_group=group,
    )
    stock = ablation.stock_logprob_replay(logits, targets, group)
    torch.testing.assert_close(stock, strict, atol=1e-4, rtol=1e-4)
    rollout = ablation.stock_logprob_rollout(logits, targets)
    torch.testing.assert_close(rollout, strict, atol=1e-4, rtol=1e-4)


def test_stock_dense_gemm_is_cublas_linear():
    from rl_engine.models.qwen3_next.qwen3_next_forward import shared_linear

    x = torch.randn(9, 2048, device="cuda").to(torch.bfloat16)
    w = torch.randn(512, 2048, device="cuda").to(torch.bfloat16)
    strict = shared_linear(x, w)
    ablation.activate("A2", engine="vime")
    stock = shared_linear(x, w)
    assert torch.equal(stock, torch.nn.functional.linear(x, w))
    assert rel(stock, strict) < 1e-2
