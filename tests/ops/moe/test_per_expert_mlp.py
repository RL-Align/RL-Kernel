# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""WS1 coverage for one expert, including empty slices and full packed gradients."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.per_expert_mlp import BACKEND_ID, validate_per_expert_mlp
from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.ops.moe import per_expert_mlp
from rl_engine.reference.moe.per_expert_mlp import per_expert_mlp_reference
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.runtime.semantic_registry import OperatorRequirements, OperatorResolutionError

H, INTERMEDIATE = 2048, 512
ROWS = (0, 1, 2, 31, 32, 33, 127, 128, 129, 1024)
BF = torch.bfloat16
HOPPER = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (9, 0)
)
requires_hopper = pytest.mark.skipif(not HOPPER, reason="requires NVIDIA Hopper")


def _resolve(registry, target="training", device="cuda", dtype="bfloat16", tp=1):
    return registry.semantic.session().resolve(
        semantic_op="per_expert_mlp",
        requested_backend=BACKEND_ID,
        target=target,
        requirements=OperatorRequirements(
            device=device,
            dtype=dtype,
            topology={"world_size": 1, "tensor_parallel_size": tp},
            alignment_properties={"deterministic": True, "batch_invariant": True},
        ),
    )


def test_dispatch_is_local_bf16_only(monkeypatch):
    registry = KernelRegistry()
    for target in ("training", "rollout"):
        assert _resolve(registry, target).descriptor.backend_id == BACKEND_ID
    for kw in ({"device": "cpu"}, {"device": "rocm"}, {"dtype": "float32"}, {"tp": 2}):
        with pytest.raises(OperatorResolutionError):
            _resolve(registry, **kw)
    with pytest.raises(RuntimeError, match="per_expert_mlp"):
        per_expert_mlp(torch.empty(0, 4), torch.empty(6, 4), torch.empty(4, 3))
    monkeypatch.setattr(registry, "_load_backend", lambda _: None)
    with pytest.raises(RuntimeError, match="per_expert_mlp"):
        registry.get_op("per_expert_mlp", "cuda")


@pytest.mark.parametrize("n", [0, 1, 5])
def test_reference_formula_and_gradients(n):
    rng = torch.Generator().manual_seed(31)
    x, w, d, dy = [
        torch.randn(shape, dtype=torch.float64, generator=rng, requires_grad=True)
        for shape in ((n, 4), (6, 4), (4, 3), (n, 4))
    ]
    y = per_expert_mlp_reference(x, w, d)
    dx, dw, dd = torch.autograd.grad(y, (x, w, d), dy)
    g, u = (x @ w.T).chunk(2, dim=-1)
    q = g.sigmoid()
    a = g * q * u
    da = dy @ d
    dg = da * u * q * (1 + g * (1 - q))
    du = da * g * q
    dp = torch.cat((dg, du), dim=1)
    for actual, expected in zip(
        (y, dx, dw, dd), (a @ d.T, dp @ w, dp.T @ x, dy.T @ a), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "index, replacement, error",
    [
        (0, None, TypeError),
        (0, torch.empty(0, 1, 4), ValueError),
        (0, torch.empty(0, 5), ValueError),
        (1, torch.empty(4, 6), ValueError),
        (1, torch.empty(5, 4), ValueError),
        (1, torch.empty(6, 4, dtype=BF), TypeError),
        (2, torch.empty(3, 4), ValueError),
        (2, torch.empty(4, 0), ValueError),
        (2, torch.empty(4, 3, device="meta"), ValueError),
        (2, torch.zeros(4, 3).to_sparse(), ValueError),
    ],
)
def test_validate_before_empty_return(index, replacement, error):
    args = [torch.empty(0, 4), torch.empty(6, 4), torch.empty(4, 3)]
    args[index] = replacement
    with pytest.raises(error):
        validate_per_expert_mlp(*args)


def _inputs(n, h=H, i=INTERMEDIATE, seed=642130, scale=1.0):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def rand(rows, cols, std):
        return (torch.randn(rows, cols, generator=rng, device="cuda") * std).bfloat16()

    x, dy = rand(n, h, 1.0), rand(n, h, scale)
    return x, rand(2 * i, h, 0.02), rand(h, i, 0.02), dy


def _run(args, *, reference=False, needs=(True, True, True)):
    op = per_expert_mlp_reference if reference else per_expert_mlp
    *values, dy = args
    leaves = [
        (v.float() if reference else v).detach().requires_grad_(flag)
        for v, flag in zip(values, needs, strict=True)
    ]
    y = op(*leaves)
    targets = [v for v in leaves if v.requires_grad]
    grads = torch.autograd.grad(y, targets, dy.to(y.dtype)) if targets else ()
    return (y.detach(), *grads)


def _bits(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == BF
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(
            a.contiguous().view(torch.int16), b.contiguous().view(torch.int16), atol=0, rtol=0
        )


def _accuracy(outputs, args):
    ref = _run(args, reference=True)
    assert len(outputs) == len(ref) == 4
    contract = load_contract()
    for k, (actual, expected) in enumerate(zip(outputs, ref, strict=True)):
        rule = resolve_tolerance(
            contract,
            judgment="gradient_accuracy" if k else "forward_accuracy",
            op_class="reduction",
            dtype=BF,
            arch_key="sm90",
            backend_profile="cuda_bf16",
        )
        assert actual.dtype == BF and torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual.float(),
            expected,
            rtol=rule.rtol,
            atol=rule.atol,
            msg=lambda detail, k=k: f"{('Y', 'dX', 'dWgu', 'dWd')[k]} {detail}",
        )


@pytest.fixture
def fp32_oracle():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@requires_hopper
@pytest.mark.ws1
@pytest.mark.parametrize("n", ROWS)
@pytest.mark.parametrize("scale", [0.02, 1.0])
def test_accuracy_repeat_and_inference(n, scale, fp32_oracle):
    x, w, d, dy = _inputs(1024, scale=scale)
    args = x[:n], w, d, dy[:n]
    out = _run(args)
    _accuracy(out, args)
    _bits(_run(args), out)
    with torch.inference_mode():
        _bits((per_expert_mlp(*args[:3]),), out[:1])
    if n == 0:
        assert all(t.count_nonzero() == 0 for t in out)
    else:
        record = snapshot_backward_runtime()["per_expert_mlp"]
        assert record["impl"] == BACKEND_ID
        assert "_C.swiglu_packed_backward" in record["kernel_ids"]


@requires_hopper
@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 127, 128, 129, 256, 257, 1024])
def test_logical_rows_and_canonical_gradients(n):
    x, w, d, dy = _inputs(n)
    baseline = _run((x, w, d, dy))
    order = torch.arange(n - 1, -1, -1, device=x.device)
    xp, dp = x[order], dy[order]
    rev = _run((xp, w, d, dp))
    _bits(tuple(t[order] for t in rev[:2]), baseline[:2])
    # Restore both operands before reducing the full weight gradients.
    _bits(_run((xp[order], w, d, dp[order]))[2:], baseline[2:])
    other, _, _, other_dy = _inputs(3, seed=312)
    batch = _run((torch.cat((other, x)), w, d, torch.cat((other_dy, dy))))
    _bits(tuple(t[3:] for t in batch[:2]), baseline[:2])
    padded = _run((torch.cat((other * 0, x)), w, d, torch.cat((other_dy * 0, dy))))
    _bits(tuple(t[3:] for t in padded[:2]), baseline[:2])
    pieces = [_run((a, w, d, b)) for a, b in zip(x.chunk(2), dy.chunk(2), strict=True)]
    _bits(
        tuple(torch.cat(group) for group in zip(*(p[:2] for p in pieces), strict=True)),
        baseline[:2],
    )


@requires_hopper
@pytest.mark.parametrize("n", [0, 1, 33])
def test_partial_gradients_and_strides(n):
    args = _inputs(n)
    expected = _run(args)
    for needs in (
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (False, True, True),
    ):
        _bits(
            _run(args, needs=needs),
            (expected[0], *(v for v, flag in zip(expected[1:], needs, strict=True) if flag)),
        )
    views = tuple(torch.stack((v, -v), -1)[..., 0] for v in args)
    _bits(_run(views), expected)


@requires_hopper
def test_tile_cancellation(fp32_oracle):
    x, w, d, dy = args = tuple(torch.zeros_like(v) for v in _inputs(1))
    x[0, [0, 32, 64]] = 1
    w[0, 0], w[0, 32], w[0, 64] = 256, 1, -256
    w[INTERMEDIATE, 0] = d[0, 0] = dy[0, 0] = 1
    out = _run(args)
    assert out[0][0, 0] == 0.73046875
    _accuracy(out, args)


@requires_hopper
def test_reject_bad_inputs_and_missing_kernel(monkeypatch):
    from rl_engine.backends.cuda.moe import per_expert_mlp as backend

    x, w, d, _ = _inputs(0)
    with pytest.raises(ValueError, match="gate_up_weight"):
        per_expert_mlp(x, w.T, d)
    with pytest.raises(ValueError, match="device"):
        per_expert_mlp(x, w, d.cpu())
    with pytest.raises(TypeError, match="BF16"):
        per_expert_mlp(x.float(), w.float(), d.float())
    with pytest.raises(ValueError, match="indexing"):
        per_expert_mlp(w[:1].expand(2**20, -1), w, d)
    monkeypatch.setattr(backend._C, "swiglu_packed_backward", None)
    with pytest.raises(RuntimeError, match="swiglu_packed_backward"):
        per_expert_mlp(x, w, d)


@requires_hopper
def test_expert_parameter_views_and_existing_gradients(fp32_oracle):
    # Non-tile widths also exercise the masked tails of every projection.
    x, w, d, dy = _inputs(5, h=65, i=17)
    packed = torch.stack((-w, w, w * 2)).requires_grad_()
    downs = torch.stack((-d, d, d * 2)).requires_grad_()
    before = (packed.detach().clone(), downs.detach().clone())
    packed.grad = torch.full_like(packed, 0.001)
    downs.grad = torch.full_like(downs, -0.001)
    expected = (packed.grad.clone(), downs.grad.clone())
    result = _run((x, w, d, dy))
    _accuracy(result, (x, w, d, dy))
    expected[0][1].add_(result[2])
    expected[1][1].add_(result[3])
    y = per_expert_mlp(x.requires_grad_(), packed[1], downs[1])
    y.backward(dy)
    _bits((y, x.grad), result[:2])
    _bits((packed.grad, downs.grad), expected)
    _bits((packed, downs), before)


@requires_hopper
def test_top8_expert_slices_and_repeated_rows(fp32_oracle):
    # Synthetic Task 30 assignments. Identities stay in the caller.
    tokens, _, _, _ = _inputs(33)
    tokens[1].copy_(tokens[0])
    ids = torch.arange(8, device="cuda").expand(33, -1).clone()
    ids[0, 7] = 255
    ids[1:3, 6] = 200
    counts = torch.bincount(ids.flatten(), minlength=256)
    assert counts.sum() == 264 and (counts == 0).sum() == 246
    for expert in [17, *counts.nonzero().flatten().tolist()]:
        token, slot = torch.where(ids == expert)
        _, w, d, dy = _inputs(len(token), seed=31 + expert)
        args = tokens[token], w, d, dy
        outputs = _run(args)
        _accuracy(outputs, args)
        if expert == 0:
            assert slot[0] == slot[1] and not torch.equal(dy[0], dy[1])
            _bits((outputs[0][0],), (outputs[0][1],))
            dropped = _run((args[0][1:], w, d, dy[1:]))
            assert not torch.equal(dropped[2], outputs[2])
            assert not torch.equal(dropped[3], outputs[3])
            swapped = torch.cat(w.chunk(2)[::-1])
            assert not torch.equal(per_expert_mlp(args[0], swapped, d), outputs[0])
            assert not torch.equal(per_expert_mlp(args[0], w, -d), outputs[0])
            assert not torch.equal(outputs[0] * 0.25, outputs[0])


@requires_hopper
def test_singleton_outer_products_and_refresh():
    x, w, d, dy = _inputs(1, h=64, i=32)
    x.zero_()
    x[0, 0] = 1
    w.zero_()
    w[32, 0] = 2
    d.fill_(1)
    dy.fill_(1)
    y, dx, dw, dd = _run((x, w, d, dy))
    # At gate=0, SiLU'=1/2. Only the nonzero up channel contributes.
    expected = torch.zeros_like(w)
    expected[0, 0] = 64
    _bits((dw,), (expected,))
    assert y.count_nonzero() == dx.count_nonzero() == dd.count_nonzero() == 0
    w[0, 0] = 1
    updated = per_expert_mlp(x, w, d)
    assert (updated == 1.4609375).all()
    d.neg_()
    _bits((per_expert_mlp(x, w, d),), (-updated,))


@requires_hopper
@pytest.mark.parametrize("n", [1, 16, 33, 128, 255, 256, 257, 1024])
def test_bitwise_against_materialized_fp32_projections(n):
    """Pin the pre-optimization transposes, FP32 stores and final BF16 casts."""
    from rl_engine.backends.extension import _C
    from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp

    x, w, d, dy = args = _inputs(n, seed=314159)
    mm = TritonDetGemmOp().forward_fp32
    gu = mm(x, w.T.contiguous())
    activation = _C.swiglu_packed_forward(gu)
    y = mm(activation, d.T.contiguous())
    dd = mm(dy.T.contiguous(), activation)
    dg, du = _C.swiglu_packed_backward(mm(dy, d), gu)
    dw = mm(torch.cat((dg, du), dim=1).T.contiguous(), x)
    gate, up = w.chunk(2)
    dx = mm(dg, gate) + mm(du, up)
    _bits(_run(args), tuple(t.bfloat16() for t in (y, dx, dw, dd)))


@requires_hopper
def test_no_projection_for_empty_expert(monkeypatch):
    from rl_engine.backends.cuda.moe import per_expert_mlp as backend

    def fail(*args):
        pytest.fail("empty expert attempted GEMM")

    monkeypatch.setattr(backend, "_project", fail)
    y, dx, dw, dd = _run(_inputs(0))
    assert y.shape == dx.shape == (0, H)
    assert dw.count_nonzero() == dd.count_nonzero() == 0


@requires_hopper
def test_missing_triton_projection(monkeypatch):
    from rl_engine.backends.shared.triton.gemm import det_gemm

    monkeypatch.delattr(det_gemm, "_det_gemm_fp32_kernel")
    with pytest.raises(RuntimeError, match="Triton FP32 GEMM"):
        per_expert_mlp(*_inputs(1)[:3])


@requires_hopper
def test_registered_operator_and_amp_on_current_stream():
    registry = KernelRegistry()
    session = registry.semantic.session()
    op = session.instantiate(_resolve(registry))
    inputs = _inputs(33)
    expected = _run(inputs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.autocast("cuda", dtype=BF):
        _bits((op(*inputs[:3]),), expected[:1])
        _bits(_run(inputs), expected)
    torch.cuda.current_stream().wait_stream(stream)


@requires_hopper
def test_graph_replay_uses_current_rows_and_weights():
    args = _inputs(33)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run(args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = _run(args)
    for seed in (31, 32):
        fresh = _inputs(33, seed=seed)
        for dest, value in zip(args, fresh, strict=True):
            dest.copy_(value)
        graph.replay()
        _bits(captured, _run(fresh))
