# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen3.6 shared branch, including the learned gate and its two input paths."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.shared_expert import (
    BACKEND_ID,
    FP32_BACKEND_ID,
    validate_shared_expert,
)
from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.ops.moe.shared_expert import shared_expert
from rl_engine.reference.moe.shared_expert import shared_expert_reference
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.runtime.semantic_registry import OperatorRequirements, OperatorResolutionError

H, INTERMEDIATE = 2048, 512
BF = torch.bfloat16
ROWS = (0, 1, 2, 31, 32, 33, 127, 128, 129, 1024)
HOPPER = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (9, 0)
)
hopper = pytest.mark.skipif(not HOPPER, reason="requires NVIDIA Hopper")


def _resolve(session, backend_id, target="training", device="cuda", dtype="bfloat16", tp=1):
    return session.resolve(
        semantic_op="shared_expert",
        requested_backend=backend_id,
        target=target,
        requirements=OperatorRequirements(
            device=device,
            dtype=dtype,
            topology={"world_size": 1, "tensor_parallel_size": tp},
            alignment_properties={"deterministic": True, "batch_invariant": True},
        ),
    )


def test_registry_rejects_unsupported_dispatch(monkeypatch):
    registry = KernelRegistry()
    session = registry.semantic.session()
    assert BACKEND_ID != FP32_BACKEND_ID
    for backend_id in (BACKEND_ID, FP32_BACKEND_ID):
        for target in ("training", "rollout"):
            descriptor = _resolve(session, backend_id, target).descriptor
            assert descriptor.backend_id == descriptor.version_or_build_fingerprint == backend_id
        for kw in ({"device": "cpu"}, {"device": "rocm"}, {"dtype": "float32"}, {"tp": 2}):
            with pytest.raises(OperatorResolutionError):
                _resolve(session, backend_id, **kw)
    with pytest.raises(OperatorResolutionError):
        _resolve(session, "unknown")
    with pytest.raises(RuntimeError, match="shared_expert"):
        shared_expert(*(torch.empty(0, 4) for _ in range(5)))
    monkeypatch.setattr(registry, "_load_backend", lambda _: None)
    with pytest.raises(RuntimeError, match="shared_expert"):
        registry.get_op("shared_expert", "cuda")


@pytest.mark.parametrize("rows", [0, 1, 7])
def test_reference_against_analytical_vjp_and_single_add(rows):
    rng = torch.Generator().manual_seed(64233)
    x, wg, wu, wd, wq, routed, dy = [
        torch.randn(shape, dtype=torch.float64, generator=rng, requires_grad=True)
        for shape in ((rows, 4), (3, 4), (3, 4), (4, 3), (1, 4), (rows, 4), (rows, 4))
    ]
    s = shared_expert_reference(x, wg, wu, wd, wq)
    grad = torch.autograd.grad(routed + s, (x, wg, wu, wd, wq, routed), dy)
    g, u = x @ wg.T, x @ wu.T
    q = g.sigmoid()
    a = (g * q) * u
    b = a @ wd.T
    p = (x @ wq.T).sigmoid()
    db = dy * p
    dz = (dy * b).sum(dim=1, keepdim=True) * p * (1 - p)
    da = db @ wd
    dg = da * u * q * (1 + g * (1 - q))
    du = da * g * q
    dx = dg @ wg + du @ wu + dz @ wq
    expected = b * p, dx, dg.T @ x, du.T @ x, db.T @ a, dz.T @ x, dy
    for actual, ref in zip((s, *grad), expected, strict=True):
        torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
    if rows:
        assert not torch.equal(s, b) and grad[4].count_nonzero()
    else:
        assert all(t.count_nonzero() == 0 for t in grad)


@pytest.mark.parametrize(
    "index, replacement, error",
    [
        (0, None, TypeError),
        (0, torch.empty(0, 1, 4), ValueError),
        (0, torch.empty(0, 0), ValueError),
        (1, torch.empty(0, 4), ValueError),
        (1, torch.empty(3, 5), ValueError),
        (2, torch.empty(4, 3), ValueError),
        (3, torch.empty(3, 4), ValueError),
        (3, torch.zeros(4, 3).to_sparse(), ValueError),
        (4, torch.empty(4), ValueError),
        (4, torch.empty(4, 1), ValueError),
        (4, torch.empty(256, 4), ValueError),
        (4, torch.empty(1, 4, dtype=BF), TypeError),
        (4, torch.empty(1, 4, device="meta"), ValueError),
    ],
)
def test_invalid_tensor_rejected_even_when_empty(index, replacement, error):
    values = [torch.empty(shape) for shape in ((0, 4), (3, 4), (3, 4), (4, 3), (1, 4))]
    values[index] = replacement
    with pytest.raises(error):
        validate_shared_expert(*values)


@pytest.fixture
def fp32_oracle():
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def _inputs(n, *, seed=642133, scale=1.0):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def rand(m, k, std):
        return (torch.randn(m, k, device="cuda", generator=rng) * std).bfloat16()

    return (
        rand(n, H, 1),
        rand(INTERMEDIATE, H, 0.02),
        rand(INTERMEDIATE, H, 0.02),
        rand(H, INTERMEDIATE, 0.02),
        rand(1, H, 0.02),
        rand(n, H, scale),
    )


def _run(args, *, reference=False, needs=(True,) * 5):
    op = shared_expert_reference if reference else shared_expert
    values = [
        (a.float() if reference else a).detach().requires_grad_(flag)
        for a, flag in zip(args[:-1], needs, strict=True)
    ]
    y = op(*values)
    grads = torch.autograd.grad(y, [v for v in values if v.requires_grad], args[-1].to(y.dtype))
    return (y.detach(), *grads)


def _bits(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        bits = {
            torch.bfloat16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }[a.dtype]
        assert torch.equal(a.view(bits), b.view(bits))


def _accuracy(outputs, args):
    contract = load_contract()
    ref = _run(args, reference=True)
    names = ("S", "dX", "dWg", "dWu", "dWd", "dWq")
    for index, (actual, target) in enumerate(zip(outputs, ref, strict=True)):
        cell = resolve_tolerance(
            contract,
            judgment="gradient_accuracy" if index else "forward_accuracy",
            op_class="reduction",
            dtype=BF,
            arch_key="sm90",
            backend_profile="cuda_bf16",
        )
        assert actual.dtype == BF and torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual.float(),
            target,
            rtol=cell.rtol,
            atol=cell.atol,
            msg=lambda detail, i=index: f"{names[i]} {detail}",
        )


@hopper
@pytest.mark.ws1
@pytest.mark.parametrize("n", ROWS)
@pytest.mark.parametrize("scale", [0.02, 1.0])
def test_full_width_forward_and_all_gradients(n, scale, fp32_oracle):
    x, wg, wu, wd, wq, dy = _inputs(1024, scale=scale)
    args = (x[:n], wg, wu, wd, wq, dy[:n])
    out = _run(args)
    _accuracy(out, args)
    _bits(out, _run(args))
    with torch.no_grad():
        _bits(out[:1], (shared_expert(*args[:-1]),))
    if n == 0:
        assert all(t.count_nonzero() == 0 for t in out)
    else:
        record = snapshot_backward_runtime()["shared_expert"]
        assert record["impl"] == BACKEND_ID
        assert "_shared_gate_bwd" in record["kernel_ids"]
        assert "_shared_input_grad" in record["kernel_ids"]


@hopper
@pytest.mark.parametrize("n", [64, 65, 128, 129, 256, 257, 511, 512, 513])
def test_projection_tiles_preserve_fixed_fp32_order(n):
    from rl_engine.backends.cuda.moe.shared_expert import _mlp_forward, _project
    from rl_engine.backends.extension import _C
    from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp

    x, wg, wu, wd, _, dy = _inputs(n)
    fixed = TritonDetGemmOp().forward_fp32
    gu = fixed(x, torch.cat((wg.T, wu.T), dim=1))
    a = _C.swiglu_packed_forward(gu)
    _bits(_mlp_forward(x, wg, wu, wd, backend_id=FP32_BACKEND_ID), (gu, a, fixed(a, wd.T)))

    # The weight VJPs read transposed FP32 views and only round at the store.
    db = dy.float()
    _bits((_project(db, wd),), (fixed(db, wd),))
    for left, right in ((db.T, a), (gu.T, x), (gu[:, :1].contiguous().T, x)):
        _bits((_project(left, right, BF),), (fixed(left, right).bfloat16(),))


@hopper
@pytest.mark.parametrize("n", [1, 511, 512, 513, 1023, 1024, 1025, 4096])
def test_bf16_gate_up_matches_fixed_tile_and_keeps_fp32_intermediates(n):
    from rl_engine.backends.cuda.moe.shared_expert import _mlp_forward
    from rl_engine.backends.extension import _C
    from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp, det_gemm

    x, wg, wu, wd, *_ = _inputs(n)
    packed = torch.cat((wg.T, wu.T), dim=1).contiguous()
    width = packed.size(1)
    gu = x.new_empty((n, width), dtype=torch.float32)
    # Use a fixed 64x64 reference tile across both output tile transitions.
    det_gemm._det_gemm_fp32_kernel[((n + 63) // 64, width // 64)](
        x,
        packed,
        gu,
        n,
        width,
        H,
        *x.stride(),
        *packed.stride(),
        *gu.stride(),
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=64,
        PROMOTE_INPUTS=False,
        num_warps=4,
    )
    a = _C.swiglu_packed_forward(gu)
    down = TritonDetGemmOp().forward_fp32(a, wd.T)
    _bits(_mlp_forward(x, wg, wu, wd, backend_id=BACKEND_ID), (gu, a, down))


@hopper
@pytest.mark.parametrize("backend_id", [BACKEND_ID, FP32_BACKEND_ID])
def test_training_and_rollout_resolve_the_same_arithmetic(backend_id):
    session = KernelRegistry().semantic.session()
    train = session.instantiate(_resolve(session, backend_id, "training"))
    rollout = session.instantiate(_resolve(session, backend_id, "rollout"))
    assert train.backend_id == rollout.backend_id == backend_id
    args = _inputs(1025)
    *inputs, dy = args
    leaves = [t.detach().requires_grad_() for t in inputs]
    y = train(*leaves)
    out = (y.detach(), *torch.autograd.grad(y, leaves, dy))
    assert snapshot_backward_runtime()["shared_expert"]["impl"] == backend_id
    _accuracy(out, args)
    with torch.inference_mode():
        x, *weights = inputs
        chunks = [rollout(part, *weights) for part in x.split(512)]
        _bits((torch.cat(chunks),), out[:1])
        # Replay single-token decode with changing input rows and fixed weights.
        token = x[:1].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                rollout(token, *weights)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = rollout(token, *weights)
        for i in (0, 512, 1024):
            token.copy_(x[i : i + 1])
            graph.replay()
            _bits((captured,), (out[0][i : i + 1],))
        default = shared_expert(*inputs)
        if backend_id == BACKEND_ID:
            _bits((default,), out[:1])
        else:
            # This fixture distinguishes the two profiles after the BF16 store.
            assert not torch.equal(default, out[0])


@hopper
@pytest.mark.parametrize("n", [0, 1, 33])
def test_partial_gradients_strides_and_parameter_views(n):
    args = _inputs(n)
    full = _run(args)
    for mask in (1, 2, 4, 8, 16, 14, 17, 30):
        needs = tuple(bool(mask & (1 << i)) for i in range(5))
        expected = (full[0], *(v for v, keep in zip(full[1:], needs, strict=True) if keep))
        _bits(_run(args, needs=needs), expected)
    strided = tuple(torch.stack((t, -t), dim=-1)[..., 0] for t in args)
    _bits(_run(strided), full)
    x, wg, wu, wd, wq, dy = args
    packed = torch.stack((wg, wu)).requires_grad_()
    s = shared_expert(x, packed[0], packed[1], wd, wq)
    (packed_grad,) = torch.autograd.grad(s, packed, dy)
    _bits(tuple(packed_grad.unbind()), full[2:4])


@hopper
@pytest.mark.parametrize("n", [1, 31, 33, 128, 129, 1024])
def test_batch_composition_padding_permutation_and_chunks(n):
    x, *weights, dy = _inputs(n)
    if n > 1:
        x[-1].copy_(x[0])
    full = _run((x, *weights, dy))
    order = torch.arange(n - 1, -1, -1, device=x.device)
    padded = torch.cat((x[order], torch.zeros_like(x[:1])))
    upstream = torch.cat((dy[order], torch.zeros_like(dy[:1])))
    permuted = _run((padded, *weights, upstream))
    _bits((permuted[0][order], permuted[1][order]), full[:2])
    # Weight gradients reduce the original ordered valid rows, once.
    _bits(_run((padded[order], *weights, upstream[order])), full)
    chunks = [
        _run((a, *weights, b), needs=(True, False, False, False, False))
        for a, b in zip(x.split(31), dy.split(31), strict=True)
    ]
    _bits(tuple(torch.cat(parts) for parts in zip(*chunks, strict=True)), full[:2])
    _bits(_run((x[:1], *weights, dy[:1]))[:2], tuple(t[:1] for t in full[:2]))


def _one_hot(logit=0.0):
    args = tuple(torch.zeros_like(t) for t in _inputs(1))
    x, wg, wu, wd, wq, dy = args
    x[0, :2] = 1
    wg[0, 0] = wu[0, 0] = 1
    wd[:, 0] = 1
    wq[0, 1] = logit
    dy.fill_(1)
    return args


@hopper
@pytest.mark.parametrize("logit", [0.0, 6.25])
def test_gate_reads_original_input_and_retains_fp32_probability(logit, fp32_oracle):
    args = _one_hot(logit)
    s, dx, *_, dwq = out = _run(args)
    _accuracy(out, args)
    assert dwq[0, 0] == dwq[0, 1] > 0
    assert dwq[:, 2:].count_nonzero() == 0
    if logit == 0:
        assert dx[0, 1] == 0 and (s == 0.365234375).all()
    else:
        # A saved BF16 sigmoid would be 1 and erase this branch of dX.
        assert torch.tensor(logit).sigmoid().bfloat16().item() == 1
        assert dwq[0, 1] == 2.875 and dx[0, 1] == 18
        assert (s == 0.73046875).all()


@hopper
def test_zero_down_weight_preserves_its_gradient():
    args = _one_hot(1.0)
    args[3].zero_()
    s, dx, dwg, dwu, dwd, dwq = _run(args)
    assert all(t.count_nonzero() == 0 for t in (s, dx, dwg, dwu, dwq))
    assert dwd.count_nonzero() == H


@hopper
def test_projection_cancellation(fp32_oracle):
    x, wg, wu, wd, wq, dy = args = _one_hot()
    x[0, 32] = x[0, 64] = 1
    wg[0, 0], wg[0, 32], wg[0, 64] = 256, 1, -256
    dy[:, 1:] = 0
    out = _run(args)
    _accuracy(out, args)
    assert out[0][0, 0] == 0.365234375


@hopper
def test_input_gradient_adds_scalar_branch_last_before_rounding():
    x, wg, wu, wd, wq, dy = args = _one_hot()
    x[0, 1] = 0
    wg[0, :3] = x.new_tensor([32, -(2**30), 2**13])
    wu[0, :3] = x.new_tensor([1, 2**25, 1])
    wd[:, 0] = 1 / 16
    wq[0, :3] = x.new_tensor([0, 2, -512])
    dy[:, 1:] = 0
    # G=32, U=1, p=1/2, dG=1/32, dU=1 and dz=1/2 in FP32.
    # Channel 1 computes (-2**25 + 2**25) + 1. Adding 1 first loses it.
    # Channel 2 computes (256 + 1) - 256. A BF16 partial sum loses the 1.
    s, dx = _run(args, needs=(True, False, False, False, False))
    expected = torch.zeros_like(x)
    expected[0, :3] = x.new_tensor([2, 1, 1])
    _bits((s, dx), (torch.ones_like(s), expected))


@hopper
def test_input_gradient_rounds_scalar_product_before_addition():
    from rl_engine.backends.cuda.moe.shared_expert_gate import input_gradient

    # The FP32 product rounds away 2**-30. A fused multiply-add would
    # preserve that term when the MLP contribution cancels the product.
    dz = torch.full((1, 1), 1 + 2**-23, dtype=torch.float32, device="cuda")
    wq = torch.full((1, H), 1 + 2**-7, dtype=BF, device="cuda")
    dg = -(dz * wq)
    dx = input_gradient(dg, torch.zeros_like(dg), dz, wq)
    _bits((dx,), (torch.zeros_like(wq),))


@hopper
def test_channel_tree_and_gate_broadcast():
    from rl_engine.backends.cuda.moe.shared_expert_gate import gate_backward, gate_forward

    x = torch.zeros((6, H), dtype=BF, device="cuda")
    w = torch.zeros_like(x[:1])
    w[0, 0] = 1
    x[:, 0] = x.new_tensor([-80, -2, 0, 2, 6.25, 80])
    b = torch.ones_like(x, dtype=torch.float32)
    b[:, 1] = -1
    s, p = gate_forward(x, w, b)
    torch.testing.assert_close(p, x[:, :1].float().sigmoid(), atol=1e-7, rtol=1e-6)
    _bits((s,), ((p * b).bfloat16(),))
    b.fill_(1)
    dy = torch.zeros_like(x)
    dy[:, :4] = x.new_tensor([2**24, 1, -(2**24), 1])
    db, dz = gate_backward(dy, b, p, need_branch=True, need_logit=True)
    # Adjacent FP32 pairs give 1, versus 2 in FP64. No other channel contributes.
    _bits((db, dz), (dy.float() * p, p * (1 - p)))
    assert dz[2, 0] == 0.25


@hopper
def test_routed_add_once_and_decoder_residual():
    x, wg, wu, wd, wq, dy = _one_hot(1.0)
    s = shared_expert(x, wg, wu, wd, wq.requires_grad_())
    r = torch.full_like(s, 0.25, requires_grad=True)
    residual = torch.full_like(s, -0.125)
    p = torch.tensor(1.0).sigmoid().item()
    expected = torch.full_like(s, p * p)
    y = r + s
    _bits((s, y, residual + y), (expected, r + expected, residual + (r + expected)))
    for wrong in (r, r + 2 * s, r + s * p, (r + s) * p):
        assert not torch.equal(y, wrong)
    dr, dwq = torch.autograd.grad(y, (r, wq), dy)
    _bits((dr,), (dy,))
    assert dwq[0, 1] != 0


@hopper
def test_reject_unsupported_profile_and_missing_kernels(monkeypatch):
    from rl_engine.backends.cuda.moe import shared_expert as backend

    x, wg, wu, wd, wq, _ = _inputs(0)
    with pytest.raises(ValueError, match="Unknown shared_expert backend"):
        backend._mlp_forward(x, wg, wu, wd, backend_id="unknown")
    with pytest.raises(TypeError, match="BF16"):
        shared_expert(*(t.float() for t in (x, wg, wu, wd, wq)))
    with pytest.raises(ValueError, match="width"):
        shared_expert(x, wg[:2], wu[:2], wd[:, :2], wq)
    with pytest.raises(ValueError, match="device"):
        shared_expert(x, wg, wu, wd, wq.cpu())
    with pytest.raises(ValueError, match="indexing"):
        shared_expert(wq.expand(2**20, -1), wg, wu, wd, wq)
    with monkeypatch.context() as patch:
        patch.setattr(backend._C, "swiglu_packed_forward", None)
        with pytest.raises(RuntimeError, match="swiglu_packed_forward"):
            shared_expert(x, wg, wu, wd, wq)
    monkeypatch.delattr(backend.det_gemm, "_det_gemm_fp32_kernel")
    with pytest.raises(RuntimeError, match="Triton FP32 GEMM"):
        shared_expert(x, wg, wu, wd, wq)


@hopper
def test_no_kernels_for_empty_rows(monkeypatch):
    from rl_engine.backends.cuda.moe import shared_expert as backend

    def fail(*args, **kwargs):
        pytest.fail("unexpected kernel for empty input")

    op = KernelRegistry().get_op("shared_expert", device="cuda")
    monkeypatch.setattr(backend, "_mlp_forward", fail)
    monkeypatch.setattr(backend, "_project", fail)
    monkeypatch.setattr(backend, "gate_forward", fail)
    monkeypatch.setattr(backend, "gate_backward", fail)
    monkeypatch.setattr(backend, "input_gradient", fail)
    *inputs, dy = _inputs(0)
    y = op(*(v.requires_grad_() for v in inputs))
    assert y.shape == (0, H)
    dx, *dw = torch.autograd.grad(y, inputs, dy)
    assert dx.shape == y.shape and all(w.count_nonzero() == 0 for w in dw)


@hopper
def test_stream_amp_and_graph_replay_refresh_weights():
    args = _inputs(33)
    expected = _run(args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.autocast("cuda", dtype=BF):
        _bits(_run(args), expected)
        for _ in range(3):
            _run(args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = _run(args)
    for index in (4, 1, 2, 3, 0):
        args[index].neg_()
        graph.replay()
        fresh = _run(args)
        _bits(captured, fresh)
        assert not torch.equal(fresh[0], expected[0])
        expected = fresh


@hopper
def test_no_bf16_rounding_between_down_projection_and_gate():
    args = _one_hot(4.25)
    output = shared_expert(*args[:-1])
    # Rounding either sigmoid(1) or sigmoid(4.25) before multiplying
    # gives 0.71875. Only a single final BF16 cast gives 0.72265625.
    assert (output == 0.72265625).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=hopper)])
def test_transformers_block_adds_one_shared_contribution(device, fp32_oracle):
    # The model is constructed locally. No checkpoint or network is required.
    model = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    h, width = (H, INTERMEDIATE) if device == "cuda" else (16, 8)
    dtype = torch.float32 if device == "cuda" else torch.float64
    cfg = model.Qwen3_5MoeTextConfig(
        hidden_size=h,
        moe_intermediate_size=width,
        shared_expert_intermediate_size=width,
        num_experts=8,
        num_experts_per_tok=8,
    )
    cfg._experts_implementation = "eager"
    rng = torch.Generator().manual_seed(642)
    with torch.random.fork_rng(devices=[]):
        block = model.Qwen3_5MoeSparseMoeBlock(cfg).requires_grad_(False)
    for param in block.parameters():
        param.normal_(std=0.5 / h**0.5, generator=rng)
    block = block.bfloat16().to(device=device, dtype=dtype)
    x, dy = [
        torch.randn(3, h, generator=rng).bfloat16().to(device=device, dtype=dtype) for _ in range(2)
    ]
    mlp = block.shared_expert
    weights = (
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        block.shared_expert_gate.weight,
    )
    for w in weights:
        w.requires_grad_()
    _, scores, ids = block.gate(x)
    routed = block.experts(x, ids, scores)
    y = block(x.unsqueeze(0))[0]
    shared = shared_expert_reference(x, *weights)
    torch.testing.assert_close(y, routed + shared, atol=0, rtol=0)
    assert not torch.equal(y, routed) and not torch.equal(y, routed + 2 * shared)
    gradients = torch.autograd.grad(y, weights, dy)
    expected = torch.autograd.grad(shared, weights, dy)
    _bits(gradients, expected)
    if device == "cuda":
        args = tuple(v.detach().bfloat16() for v in (x, *weights, dy))
        values = _run(args)
        _accuracy(values, args)
        actual = routed.bfloat16() + values[0]
        rule = resolve_tolerance(
            load_contract(),
            judgment="forward_accuracy",
            op_class="reduction",
            dtype=BF,
            arch_key="sm90",
            backend_profile="cuda_bf16",
        )
        torch.testing.assert_close(actual.float(), y, atol=rule.atol, rtol=rule.rtol)
