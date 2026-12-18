# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict MoE layer (G6 + G7) shared by rollout and training, and its vLLM binding."""

import enum
import types

import pytest
import torch

from rl_engine.backends.cuda.moe import grouped_expert_gemm as gg
from rl_engine.backends.cuda.moe import strict_moe as sm
from rl_engine.contracts.moe_hybrid import (
    RouterSpec,
    reference_combine,
    reference_gates,
    reference_route,
)

H, F, E, K = 64, 32, 8, 3
SPEC = RouterSpec(num_experts=E, top_k=K)


def _randn(*shape, seed, device="cpu", scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=gen) * scale).bfloat16().to(device)


def _layer(device="cpu", seed=0):
    return (
        _randn(E, H, seed=seed, device=device, scale=H**-0.5),
        _randn(E, 2 * F, H, seed=seed + 1, device=device, scale=H**-0.5),
        _randn(E, H, F, seed=seed + 2, device=device, scale=F**-0.5),
    )


def _bits(t):
    return t.detach().contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and torch.equal(_bits(a), _bits(b))


@pytest.fixture
def cpu_backend(monkeypatch):
    # CPU: torch's per-group fallback stands in for CUTLASS, and the router contract
    # (SM90 + cuBLASLt process env) is not checkable; this tests the wiring only.
    monkeypatch.setattr(gg, "_require_supported", lambda device: None)
    monkeypatch.setattr(sm, "_require_router_contract", lambda device: None)


def _looped_reference(hidden, router, w13, w2, spec):
    """Per-token, per-slot FP32 math: the layer's definition, no grouping."""
    logits = hidden.float() @ router.float().t()
    ids, gates = reference_route(logits, spec)
    outs = torch.empty(hidden.shape[0], spec.top_k, hidden.shape[1])
    for t in range(hidden.shape[0]):
        for s in range(spec.top_k):
            e = int(ids[t, s])
            gate, up = (hidden[t].float() @ w13[e].float().t()).split(F)
            act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            outs[t, s] = act @ w2[e].float().t()
    return ids, gates, reference_combine(outs, gates, torch.float32)


# ---------------------------------------------------------------- contract helpers


def test_reference_gates_equal_route_gates_bitwise():
    logits = torch.randn(50, E, generator=torch.Generator().manual_seed(3))
    ids, gates = reference_route(logits, SPEC)
    assert torch.equal(
        reference_gates(logits, ids, SPEC).view(torch.int32), gates.view(torch.int32)
    )


def test_expert_row_order_and_counts():
    ids = torch.tensor([[2, 0], [0, 1], [2, 1]])
    order, counts = sm.expert_row_order(ids, 4)
    assert counts.tolist() == [2, 2, 2, 0]
    # rows (token, slot) flattened: 0:(0,0)=2 1:(0,1)=0 2:(1,0)=0 3:(1,1)=1 4:(2,0)=2 5:(2,1)=1
    assert order.tolist() == [1, 2, 3, 5, 0, 4]


def test_router_contract_fails_closed_on_cpu():
    with pytest.raises(RuntimeError, match="CUDA"):
        sm.strict_router_logits(torch.zeros(2, H), torch.zeros(E, H))


def test_dry_run_is_visible_in_provenance(monkeypatch):
    monkeypatch.delenv(sm.DRY_RUN_ENV, raising=False)
    prov = sm.strict_moe_provenance()
    assert prov["router_contract"] == "sm90_cublaslt_fixed_chunk"
    assert prov["router_projection"] == "rlkernel.router_projection.cublaslt_fixed_chunk_fp32.v1"
    monkeypatch.setenv(sm.DRY_RUN_ENV, "1")
    assert sm.strict_moe_provenance()["router_contract"] == "dry_run_unvalidated"


# ---------------------------------------------------------------- layer wiring (CPU)


def test_forward_matches_looped_reference(cpu_backend):
    router, w13, w2 = _layer()
    hidden = _randn(20, H, seed=9)
    out = sm.strict_moe_forward(hidden, router, w13, w2, SPEC)
    ids, gates, ref = _looped_reference(hidden, router, w13, w2, SPEC)
    assert torch.equal(out.topk_ids, ids)
    assert torch.equal(out.gate_weights, gates)
    torch.testing.assert_close(out.hidden.float(), ref, rtol=2e-2, atol=2e-2)


def test_replayed_ids_give_the_same_layer(cpu_backend):
    router, w13, w2 = _layer()
    hidden = _randn(20, H, seed=10)
    fresh = sm.strict_moe_forward(hidden, router, w13, w2, SPEC)
    replay = sm.strict_moe_forward(hidden, router, w13, w2, SPEC, replay_ids=fresh.topk_ids)
    assert _same(fresh.hidden, replay.hidden) and torch.equal(
        fresh.gate_weights, replay.gate_weights
    )


def test_dispatch_backward_sums_slots_in_ascending_order(cpu_backend):
    hidden = _randn(6, H, seed=11).requires_grad_(True)
    ids = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]])
    order, _ = sm.expert_row_order(ids, 2)
    inverse = torch.argsort(order)
    rows = sm._OrderedDispatch.apply(hidden, order // 2, inverse, 2)
    grad_rows = _randn(12, H, seed=12)
    rows.backward(grad_rows)
    per_slot = grad_rows[inverse].view(6, 2, H).float()
    expected = (per_slot[:, 0] + per_slot[:, 1]).bfloat16()
    assert _same(hidden.grad, expected)
    assert _same(rows, hidden.detach()[order // 2])


def test_training_gradients_flow_to_every_input(cpu_backend):
    router, w13, w2 = (t.clone().requires_grad_(True) for t in _layer())
    hidden = _randn(16, H, seed=13).requires_grad_(True)
    out = sm.strict_moe_forward(hidden, router, w13, w2, SPEC)
    out.hidden.float().pow(2).sum().backward()
    for t in (hidden, router, w13, w2):
        assert t.grad is not None and torch.isfinite(t.grad.float()).all()
        assert torch.count_nonzero(t.grad) > 0


# ---------------------------------------------------------------- vLLM binding (CPU fakes)

vllm_moe = pytest.importorskip("rl_engine.integrations.engines.rollout.vllm.moe")


class _Backend(enum.Enum):
    TRITON = "TRITON"
    FLASHINFER_CUTLASS = "FlashInfer CUTLASS"


class UnquantizedFusedMoEMethod:  # name matters: the binding checks the class name
    def __init__(self, backend):
        self.unquantized_backend = backend


def _fake_block(backend=_Backend.TRITON, **overrides):
    router, w13, w2 = _layer()
    owner = torch.nn.Module()
    owner.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
    owner.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
    owner.quant_method = UnquantizedFusedMoEMethod(backend)
    experts = torch.nn.Module()
    experts.inner = owner
    block = types.SimpleNamespace(
        tp_size=1,
        ep_size=1,
        is_sequence_parallel=False,
        enable_eplb=False,
        shared_expert=None,
        gate=types.SimpleNamespace(weight=torch.nn.Parameter(router, requires_grad=False)),
        experts=experts,
    )
    for key, value in overrides.items():
        setattr(block, key, value)
    return block


CONFIG = types.SimpleNamespace(
    num_experts=E,
    num_experts_per_tok=K,
    norm_topk_prob=True,
    moe_intermediate_size=F,
    hidden_size=H,
)


def test_binding_runs_the_shared_layer(cpu_backend):
    block = _fake_block()
    operator = vllm_moe.VllmStrictMoeOperator()
    operator.bind(block, CONFIG)
    hidden = _randn(9, H, seed=14)
    got = operator(block, hidden)
    owner = block.experts.inner
    expected = sm.strict_moe_forward(
        hidden, block.gate.weight, owner.w13_weight, owner.w2_weight, SPEC
    ).hidden
    assert _same(got, expected)
    assert _same(operator(block, hidden[0]), expected[0])  # 1-D input
    assert operator.provenance["bound_layers"] == 1
    assert operator.provenance["expert_gemm"] == gg.GROUPED_GEMM_BACKEND_ID


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"tp_size": 2}, "tensor parallel"),
        ({"ep_size": 2}, "expert parallel"),
        ({"is_sequence_parallel": True}, "sequence-parallel"),
        ({"enable_eplb": True}, "EPLB"),
        ({"shared_expert": object()}, "shared expert"),
    ],
)
def test_binding_refuses_unsupported_topologies(overrides, match):
    with pytest.raises(RuntimeError, match=match):
        vllm_moe.VllmStrictMoeOperator().bind(_fake_block(**overrides), CONFIG)


def test_binding_refuses_rewritten_weight_layouts():
    with pytest.raises(RuntimeError, match="Triton unquantized"):
        vllm_moe.VllmStrictMoeOperator().bind(_fake_block(_Backend.FLASHINFER_CUTLASS), CONFIG)
    block = _fake_block()
    block.experts.inner.quant_method = types.SimpleNamespace()
    with pytest.raises(RuntimeError, match="unquantized BF16"):
        vllm_moe.VllmStrictMoeOperator().bind(block, CONFIG)


def test_binding_refuses_wrong_shapes():
    config = types.SimpleNamespace(**{**vars(CONFIG), "moe_intermediate_size": F * 2})
    with pytest.raises(RuntimeError, match="expected w13"):
        vllm_moe.VllmStrictMoeOperator().bind(_fake_block(), config)


class _Router:
    """Stands in for a vLLM router: vLLM sets ``capture_fn`` after the model is built."""

    def __init__(self):
        self.capture_fn = None


def test_binding_hands_strict_routes_to_the_vllm_capturer(cpu_backend):
    block = _fake_block()
    block.experts.router = _Router()
    operator = vllm_moe.VllmStrictMoeOperator()
    operator.bind(block, CONFIG)
    assert operator.provenance["route_capture_layers"] == 1
    hidden = _randn(9, H, seed=15)
    operator(block, hidden)  # capture off: nothing to call
    captured = []
    block.experts.router.capture_fn = captured.append  # what enable_return_routed_experts does
    operator(block, hidden)
    owner = block.experts.inner
    ids = sm.strict_moe_forward(hidden, block.gate.weight, owner.w13_weight, owner.w2_weight, SPEC)
    assert len(captured) == 1
    assert captured[0].dtype == torch.int32
    assert torch.equal(captured[0], ids.topk_ids.to(torch.int32))


def test_binding_without_a_router_runs_and_reports_no_capture(cpu_backend):
    block = _fake_block()
    operator = vllm_moe.VllmStrictMoeOperator()
    operator.bind(block, CONFIG)
    assert operator.provenance["route_capture_layers"] == 0
    assert operator(block, _randn(3, H, seed=16)).shape == (3, H)


def test_patch_and_unpatch_qwen3_moe_block():
    qwen3_moe = pytest.importorskip("vllm.model_executor.models.qwen3_moe")
    cls = qwen3_moe.Qwen3MoeSparseMoeBlock
    init, forward = cls.__init__, cls.forward
    try:
        op = vllm_moe.patch_qwen3_moe_strict()
        assert vllm_moe.patch_qwen3_moe_strict() is op
        assert cls.forward is not forward and cls.__init__ is not init
    finally:
        vllm_moe.unpatch_qwen3_moe_strict()
    assert cls.forward is forward and cls.__init__ is init


# ---------------------------------------------------------------- GPU

_GPU = torch.cuda.is_available() and gg.grouped_gemm_unsupported_reason() is None
gpu = pytest.mark.skipif(not _GPU, reason="grouped backend needs SM90/SM100")
sm90 = pytest.mark.skipif(
    not _GPU or torch.cuda.get_device_capability()[0] != 9, reason="router contract is SM90"
)


@pytest.fixture
def gpu_router(monkeypatch):
    # Off Hopper, run the router as a dry run; on Hopper the real contract applies.
    if torch.cuda.get_device_capability()[0] != 9:
        monkeypatch.setenv(sm.DRY_RUN_ENV, "1")


@gpu
def test_custom_op_eager_compiled_and_graph_captured_agree(gpu_router):
    router, w13, w2 = _layer("cuda", seed=20)
    hidden = _randn(40, H, seed=21, device="cuda")
    ref = sm.strict_moe_forward(hidden, router, w13, w2, SPEC).hidden

    def op(x):
        return torch.ops.rl_kernel.strict_moe_rollout(x, router, w13, w2, E, K, True)

    assert _same(op(hidden), ref)
    assert _same(torch.compile(op, fullgraph=True)(hidden), ref)
    static = hidden.clone()
    op(static)  # warm up allocations before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(static)
    graph.replay()
    torch.cuda.synchronize()
    assert _same(captured, ref)


@gpu
def test_route_capture_under_compile_and_cuda_graph(gpu_router):
    router, w13, w2 = _layer("cuda", seed=22)
    hidden = _randn(40, H, seed=23, device="cuda")
    ids = sm.strict_moe_forward(hidden, router, w13, w2, SPEC).topk_ids.to(torch.int32)
    buffer = torch.full_like(ids, -1)
    vllm_router = _Router()
    vllm_router.capture_fn = lambda topk_ids: buffer[: topk_ids.shape[0]].copy_(topk_ids)
    key = "test_route_capture"
    vllm_moe._CAPTURE_ROUTERS[key] = vllm_router
    try:

        def op(x):
            return torch.ops.rl_kernel.strict_moe_rollout(x, router, w13, w2, E, K, True, key)

        for run in (op, torch.compile(op, fullgraph=True)):
            buffer.fill_(-1)
            run(hidden)
            assert torch.equal(buffer, ids)
        static = hidden.clone()
        op(static)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op(static)
        buffer.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(buffer, ids)  # the copy into vLLM's buffer is part of the graph
    finally:
        del vllm_moe._CAPTURE_ROUTERS[key]


@gpu
def test_training_gradients_are_run_to_run_bitwise(gpu_router):
    def grads():
        router, w13, w2 = (t.clone().requires_grad_(True) for t in _layer("cuda", seed=30))
        hidden = _randn(256, H, seed=31, device="cuda").requires_grad_(True)
        out = sm.strict_moe_forward(hidden, router, w13, w2, SPEC).hidden
        out.backward(_randn(256, H, seed=32, device="cuda"))
        return [t.grad for t in (hidden, router, w13, w2)]

    first, second = grads(), grads()
    assert all(_same(a, b) for a, b in zip(first, second))


@sm90
@pytest.mark.parametrize("before", [1000, 1020, 2047, 4090])  # not multiples of 1,024; 1,020 and
# 4,090 put the 16 probe rows across a 1,024-row chunk boundary of the router
def test_layer_rows_do_not_depend_on_the_batch(before):
    import os

    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8"
        or os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1"
    ):
        pytest.skip("needs the cuBLASLt process-start environment")
    router, w13, w2 = _layer("cuda", seed=40)
    probe = _randn(16, H, seed=41, device="cuda")
    alone = sm.strict_moe_forward(probe, router, w13, w2, SPEC)
    other = _randn(before, H, seed=42, device="cuda")
    batch = sm.strict_moe_forward(torch.cat([other, probe]), router, w13, w2, SPEC)
    assert torch.equal(batch.topk_ids[before:], alone.topk_ids)
    assert _same(batch.router_logits[before:], alone.router_logits)
    assert _same(batch.gate_weights[before:], alone.gate_weights)
    assert _same(batch.hidden[before:], alone.hidden)


def _router_dry_run_gpu(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if torch.cuda.get_device_capability()[0] != 9:
        monkeypatch.setenv(sm.DRY_RUN_ENV, "1")  # the router path itself, off SM90
    torch.backends.cuda.matmul.allow_tf32 = False


@pytest.mark.parametrize("hidden, experts", [(64, 8), (2048, 128), (7168, 256)])
def test_strict_router_rows_do_not_depend_on_the_batch(monkeypatch, hidden, experts):
    _router_dry_run_gpu(monkeypatch)
    w = _randn(experts, hidden, seed=60, device="cuda", scale=hidden**-0.5)
    pool = _randn(4096 + 16, hidden, seed=61, device="cuda")
    probe = pool[-16:].contiguous()
    alone = sm.strict_router_logits(probe, w)
    for before in (1, 7, 1000, 1016, 1020, 2047, 3000, 4096):
        inside = sm.strict_router_logits(pool[-(before + 16) :].contiguous(), w)
        assert _same(inside[-16:], alone), before


def test_strict_router_under_compile_and_cuda_graph(monkeypatch):
    _router_dry_run_gpu(monkeypatch)
    w = _randn(128, 2048, seed=62, device="cuda", scale=2048**-0.5)
    x = _randn(1016, 2048, seed=63, device="cuda")
    eager = sm.strict_router_logits(x, w)
    compiled = torch.compile(lambda a, b: sm.strict_router_logits(a, b) * 1.0, dynamic=True)
    assert _same(compiled(x, w), eager)
    assert _same(
        compiled(x[:300].contiguous(), w), sm.strict_router_logits(x[:300].contiguous(), w)
    )
    static_x = x.clone()
    sm.strict_router_logits(static_x, w)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = sm.strict_router_logits(static_x, w)
    graph.replay()
    torch.cuda.synchronize()
    assert _same(static_out, eager)


def test_strict_router_gradients_match_mm(monkeypatch):
    _router_dry_run_gpu(monkeypatch)
    w = _randn(128, 2048, seed=64, device="cuda", scale=2048**-0.5)
    x = _randn(300, 2048, seed=65, device="cuda")
    grad = torch.randn(300, 128, generator=torch.Generator().manual_seed(66)).cuda()
    xa, wa = x.clone().requires_grad_(), w.clone().requires_grad_()
    sm.strict_router_logits(xa, wa).backward(grad)
    xb, wb = x.clone().requires_grad_(), w.clone().requires_grad_()
    torch.mm(xb.float(), wb.float().t()).backward(grad)
    assert _same(xa.grad, xb.grad)
    assert _same(wa.grad, wb.grad)
