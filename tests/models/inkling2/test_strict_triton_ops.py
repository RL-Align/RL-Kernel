# SPDX-License-Identifier: Apache-2.0
"""INK-56 strict Triton bindings: reference parity, batch invariance,
deterministic backward and CUDA graph capture, at Inkling 2 Mini shapes."""

import pytest
import torch

from rl_engine.models.inkling2.attn_res_mix import (
    block_attention_residual,
    block_attention_residual_multi_strict,
    block_attention_residual_strict,
)
from rl_engine.models.inkling2.expert_merge import (
    merge_expert_rows,
    merge_expert_rows_strict,
    update_block_residual,
    update_block_residual_strict,
)
from rl_engine.models.inkling2.log_scaling import (
    apply_full_attention_log_scaling,
    apply_full_attention_log_scaling_strict,
    full_attention_tau,
)
from rl_engine.models.inkling2.message_gates import (
    GateWeights,
    blend_cross_pass_message,
    blend_cross_pass_message_rmsnorm_strict,
    blend_cross_pass_message_strict,
)
from rl_engine.models.inkling2.norm_clip import (
    QK_THRESHOLD,
    REL_THRESHOLD,
    inkling_l2_clip,
    inkling_l2_clip_strict,
    inkling_rmsnorm_tree_reference,
    inkling_rmsnorm_tree_strict,
)
from rl_engine.models.inkling2.relative_bias import (
    project_relative_logits,
    project_relative_logits_strict,
)
from rl_engine.models.inkling2.sink_gate import (
    apply_attention_sink_gate,
    apply_attention_sink_gate_strict,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA device required",
)

HIDDEN = 2304
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
D_REL = 16
EXTENT = 1024
# Row counts that straddle every fixed tile size used by the kernels.
TOKEN_COUNTS = (1, 3, 64, 65, 333)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(1234)


def _dev():
    return torch.device("cuda")


def _rows_invariant(fn, inputs_full, slicer, counts=TOKEN_COUNTS):
    """fn on the first n rows equals the first n rows of fn on all rows."""
    full = fn(*inputs_full)
    for n in counts:
        part = fn(*slicer(inputs_full, 0, n))
        assert torch.equal(part, full[:n]), f"rows differ at n={n}"
    # An interior window: rows are not position-dependent within the call.
    lo, hi = 70, 140
    part = fn(*slicer(inputs_full, lo, hi))
    assert torch.equal(part, full[lo:hi])
    return full


def _grads(fn, inputs, grad_out):
    leaves = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    out = fn(*leaves)
    targets = [t for t in leaves if t.requires_grad]
    return torch.autograd.grad(out, targets, grad_out)


def _assert_deterministic(fn, inputs, grad_out):
    first = _grads(fn, inputs, grad_out)
    second = _grads(fn, inputs, grad_out)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    return first


def _assert_close_grads(actual, expected, *, rtol, atol):
    # Token-reduced gradients differ from autograd only by FP32 summation
    # order, whose error scales with the largest magnitude in the tensor.
    for a, b in zip(actual, expected, strict=True):
        scale = b.float().abs().max().item()
        torch.testing.assert_close(a.float(), b.float(), rtol=rtol, atol=max(atol, 2e-6 * scale))


# ---------------------------------------------------------------- INK-08


def _attn_res_inputs(n_sources, tokens, addend, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    srcs = [
        (torch.randn(tokens, HIDDEN, device=_dev(), generator=g) * (1 + i)).bfloat16()
        for i in range(n_sources)
    ]
    q = torch.randn(HIDDEN, device=_dev(), generator=g)
    add = torch.randn(tokens, HIDDEN, device=_dev(), generator=g).bfloat16() if addend else None
    return srcs, q, add


@pytest.mark.parametrize("n_sources", [1, 2, 3, 4, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("addend", [False, True])
def test_attn_res_forward_bitwise_and_invariant(n_sources, addend):
    srcs, q, add = _attn_res_inputs(n_sources, 400, addend)

    def strict(*xs):
        *ss, a = xs
        return block_attention_residual_strict(ss[:-1], ss[-1], q, partial_addend=a)

    def ref(*xs):
        *ss, a = xs
        return block_attention_residual(ss[:-1], ss[-1], q, partial_addend=a)

    inputs = (*srcs, add)

    def slicer(xs, lo, hi):
        return tuple(None if x is None else x[lo:hi] for x in xs)

    full = _rows_invariant(strict, inputs, slicer)
    assert torch.equal(full, ref(*inputs))


@pytest.mark.parametrize("n_sources", [1, 3, 6])
def test_attn_res_backward(n_sources):
    srcs, q, add = _attn_res_inputs(n_sources, 257, True, seed=1)
    srcs = [s.float() for s in srcs]
    add = add.float()
    for t in (*srcs, add):
        t.requires_grad_(True)
    q.requires_grad_(True)
    grad = torch.randn(257, HIDDEN, device=_dev())

    def strict(*xs):
        *ss, a, qq = xs
        return block_attention_residual_strict(ss[:-1], ss[-1], qq, partial_addend=a)

    def ref(*xs):
        *ss, a, qq = xs
        return block_attention_residual(ss[:-1], ss[-1], qq, partial_addend=a)

    inputs = (*srcs, add, q)
    if n_sources == 1:
        q.requires_grad_(False)
    actual = _assert_deterministic(strict, inputs, grad)
    expected = _grads(ref, inputs, grad)
    _assert_close_grads(actual, expected, rtol=1e-3, atol=1e-4)
    # Per-row source gradients do not depend on the other rows.
    sub = _grads(strict, tuple(x[:65] if x.ndim == 2 else x for x in inputs), grad[:65])
    for a, b in zip(sub[: n_sources + 1], actual[: n_sources + 1], strict=True):
        assert torch.equal(a, b[:65])


# ---------------------------------------------------------------- INK-20


def _gate_inputs(tokens, seed=0, weight_dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dest = torch.randn(tokens, HIDDEN, device=_dev(), generator=g)
    msg = torch.randn(tokens, HIDDEN, device=_dev(), generator=g) * 3
    down = (torch.randn(64, 2 * HIDDEN, device=_dev(), generator=g) * 0.02).to(weight_dtype)
    gain = (torch.randn(HIDDEN, 64, device=_dev(), generator=g) * 0.1).to(weight_dtype)
    forget = (torch.randn(HIDDEN, 64, device=_dev(), generator=g) * 0.1).to(weight_dtype)
    return dest, msg, down, gain, forget


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bf16_destination", [False, True])
def test_message_gate_forward_close_and_invariant(weight_dtype, bf16_destination):
    dest, msg, down, gain, forget = _gate_inputs(400, weight_dtype=weight_dtype)
    if bf16_destination:
        # Miles feeds the BF16 partial as destination when no block exists yet.
        dest = dest.bfloat16()

    def strict(d, m):
        return blend_cross_pass_message_strict(d, m, GateWeights(down, gain, forget))

    def slicer(xs, lo, hi):
        return tuple(x[lo:hi] for x in xs)

    full = _rows_invariant(strict, (dest, msg), slicer)
    ref = blend_cross_pass_message(dest, msg, GateWeights(down, gain, forget))
    # Same BF16 projection boundaries; only GEMM accumulation order differs.
    torch.testing.assert_close(full, ref, rtol=2e-2, atol=2e-2)
    assert (full - ref).abs().mean() < 2e-3


def test_message_gate_backward():
    dest, msg, down, gain, forget = _gate_inputs(300, seed=2)
    inputs = tuple(t.requires_grad_(True) for t in (dest, msg, down, gain, forget))
    grad = torch.randn(300, HIDDEN, device=_dev())

    def strict(d, m, w0, w1, w2):
        return blend_cross_pass_message_strict(d, m, GateWeights(w0, w1, w2))

    def ref(d, m, w0, w1, w2):
        return blend_cross_pass_message(d, m, GateWeights(w0, w1, w2))

    actual = _assert_deterministic(strict, inputs, grad)
    expected = _grads(ref, inputs, grad)
    for a, b in zip(actual, expected, strict=True):
        scale = b.abs().max().item()
        assert (a - b).abs().max().item() <= 3e-2 * scale + 1e-4
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        assert cos > 0.999
    sub = _grads(strict, (dest[:65], msg[:65], down, gain, forget), grad[:65])
    assert torch.equal(sub[0], actual[0][:65])
    assert torch.equal(sub[1], actual[1][:65])


# ---------------------------------------------------------------- INK-13


@pytest.mark.parametrize("flat_gate", [False, True])
def test_sink_gate_bitwise_invariant_and_backward(flat_gate):
    tokens = 333
    g = torch.Generator(device="cuda").manual_seed(5)
    ctx = torch.randn(tokens, HEADS, HEAD_DIM, device=_dev(), generator=g).bfloat16()
    lse = torch.randn(tokens, HEADS, device=_dev(), generator=g) * 4
    sink = torch.randn(tokens, HEADS, device=_dev(), generator=g).bfloat16()
    gate = torch.randn(tokens, HEADS, HEAD_DIM, device=_dev(), generator=g).bfloat16()
    if flat_gate:
        gate = gate.reshape(tokens, -1)

    def slicer(xs, lo, hi):
        return tuple(x[lo:hi] for x in xs)

    full = _rows_invariant(apply_attention_sink_gate_strict, (ctx, lse, sink, gate), slicer)
    assert torch.equal(full, apply_attention_sink_gate(ctx, lse, sink, gate))

    inputs = tuple(t.float().requires_grad_(True) for t in (ctx, lse, sink, gate))
    grad = torch.randn(tokens, HEADS, HEAD_DIM, device=_dev())
    actual = _assert_deterministic(apply_attention_sink_gate_strict, inputs, grad)
    expected = _grads(apply_attention_sink_gate, inputs, grad)
    _assert_close_grads(actual, expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- INK-11


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_relative_projection(dtype):
    tokens = 333
    g = torch.Generator(device="cuda").manual_seed(6)
    rel = torch.randn(tokens, HEADS, D_REL, device=_dev(), generator=g).to(dtype)
    weight = torch.randn(D_REL, EXTENT, device=_dev(), generator=g)

    def slicer(xs, lo, hi):
        return (xs[0][lo:hi], xs[1])

    full = _rows_invariant(project_relative_logits_strict, (rel, weight), slicer)
    reference = project_relative_logits(rel, weight)
    assert torch.equal(full, reference)

    def fast(r, w):
        return project_relative_logits_strict(r, w, exact=False)

    # Tensor-core variant: batch invariant, close to (not equal to) the fold.
    fast_full = _rows_invariant(fast, (rel, weight), slicer)
    torch.testing.assert_close(fast_full.float(), reference.float(), rtol=1e-2, atol=1e-2)

    inputs = (rel.requires_grad_(True), weight.requires_grad_(True))
    grad = torch.randn(tokens, HEADS, EXTENT, device=_dev()).to(dtype)
    actual = _assert_deterministic(project_relative_logits_strict, inputs, grad)
    expected = _grads(project_relative_logits, inputs, grad)
    # The weight gradient sums T*H = 7992 rows (|dW| ~ 90): FP32 reordering only.
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    _assert_close_grads(actual, expected, rtol=tol, atol=max(tol, 1e-3))


# ---------------------------------------------------------------- INK-07 / INK-12


def _positions(tokens):
    # Two packed documents; the second crosses the 8192 log-scaling floor.
    first = torch.arange(tokens // 3, device=_dev())
    second = torch.arange(tokens - tokens // 3, device=_dev()) + 8000
    return torch.cat([first, second])


@pytest.mark.parametrize(
    "heads,dim,threshold,learnable,full_layer",
    [
        (HEADS, HEAD_DIM, QK_THRESHOLD, True, True),  # q, full layer
        (HEADS, HEAD_DIM, QK_THRESHOLD, True, False),  # q, local layer
        (KV_HEADS, HEAD_DIM, QK_THRESHOLD, False, False),  # k
        (HEADS, D_REL, REL_THRESHOLD, True, True),  # rel, full layer
    ],
)
def test_l2_clip_bitwise_invariant_and_backward(heads, dim, threshold, learnable, full_layer):
    tokens = 333
    g = torch.Generator(device="cuda").manual_seed(7)
    # Mix of rows below and above the threshold, plus one zero row.
    x = torch.randn(tokens, heads, dim, device=_dev(), generator=g)
    x = x * torch.rand(tokens, heads, 1, device=_dev(), generator=g) * (3 * threshold / dim**0.5)
    x[5] = 0
    x = x.bfloat16()
    scale = (1 + 0.1 * torch.randn(heads, dim, device=_dev(), generator=g)) if learnable else None
    pos = _positions(tokens) if full_layer else None

    def strict(xx, pp):
        return inkling_l2_clip_strict(xx, threshold=threshold, scale=scale, positions=pp)

    def slicer(xs, lo, hi):
        return (xs[0][lo:hi], None if xs[1] is None else xs[1][lo:hi])

    full = _rows_invariant(strict, (x, pos), slicer)
    tau = full_attention_tau(pos) if full_layer else None
    expected = inkling_l2_clip(x, threshold=threshold, scale=scale, output_scale=tau)
    assert torch.equal(full, expected)

    xf = x.float().requires_grad_(True)
    inputs = (xf,) + ((scale.requires_grad_(True),) if learnable else ())
    grad = torch.randn(tokens, heads, dim, device=_dev())

    def strict_g(xx, *s):
        return inkling_l2_clip_strict(
            xx, threshold=threshold, scale=s[0] if s else None, positions=pos
        )

    def ref_g(xx, *s):
        return inkling_l2_clip(xx, threshold=threshold, scale=s[0] if s else None, output_scale=tau)

    actual = _assert_deterministic(strict_g, inputs, grad)
    expected_g = _grads(ref_g, inputs, grad)
    _assert_close_grads(actual, expected_g, rtol=1e-4, atol=1e-5)


def test_log_scaling_bitwise():
    tokens = 333
    q = torch.randn(tokens, HEADS, HEAD_DIM, device=_dev()).bfloat16()
    r = torch.randn(tokens, HEADS, D_REL, device=_dev()).bfloat16()
    pos = _positions(tokens)
    for local in (False, True):
        a = apply_full_attention_log_scaling_strict(q, r, pos, is_local=local)
        b = apply_full_attention_log_scaling(q, r, pos, is_local=local)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    qf = q.float().requires_grad_(True)
    out, _ = apply_full_attention_log_scaling_strict(qf, r.float(), pos, is_local=False)
    (gq,) = torch.autograd.grad(out, qf, torch.ones_like(out))
    tau = full_attention_tau(pos)
    assert torch.equal(gq, tau.view(-1, 1, 1).expand_as(gq))


# ---------------------------------------------------------------- INK-28


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_expert_merge(weighted, out_dtype):
    tokens = 333
    g = torch.Generator(device="cuda").manual_seed(8)
    rows = torch.randn(tokens * 8, HIDDEN, device=_dev(), generator=g).bfloat16()
    mapping = torch.randperm(tokens * 8, device=_dev(), generator=g).view(tokens, 8)
    weights = torch.rand(tokens, 8, device=_dev(), generator=g) if weighted else None

    out = merge_expert_rows_strict(rows, mapping, route_weights=weights, out_dtype=out_dtype)
    assert torch.equal(
        out, merge_expert_rows(rows, mapping, route_weights=weights, out_dtype=out_dtype)
    )
    # Per-token rows do not depend on which other tokens are merged.
    for lo, hi in ((0, 1), (0, 65), (70, 140)):
        sub_map = mapping[lo:hi]
        flat = sub_map.reshape(-1)
        sub_rows = rows[flat]
        local = torch.arange(flat.numel(), device=_dev()).view(-1, 8)
        sub = merge_expert_rows_strict(
            sub_rows,
            local,
            route_weights=None if weights is None else weights[lo:hi],
            out_dtype=out_dtype,
        )
        assert torch.equal(sub, out[lo:hi])

    rows_f = rows.float().requires_grad_(True)
    inputs = (rows_f,) + ((weights.requires_grad_(True),) if weighted else ())
    grad = torch.randn(tokens, HIDDEN, device=_dev())

    def strict(r, *w):
        return merge_expert_rows_strict(
            r,
            mapping,
            route_weights=w[0] if w else None,
            out_dtype=torch.float32,
            validate_permutation=False,
        )

    def ref(r, *w):
        return merge_expert_rows(
            r, mapping, route_weights=w[0] if w else None, out_dtype=torch.float32
        )

    actual = _assert_deterministic(strict, inputs, grad)
    expected = _grads(ref, inputs, grad)
    _assert_close_grads(actual, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("boundary", [False, True])
def test_block_residual_update(boundary):
    p, a, m = (torch.randn(333, HIDDEN, device=_dev()).bfloat16() for _ in range(3))
    assert torch.equal(
        update_block_residual_strict(p, a, m, block_boundary=boundary),
        update_block_residual(p, a, m, block_boundary=boundary),
    )


# ---------------------------------------------------------------- CUDA graphs


def test_forward_ops_capture_in_cuda_graph():
    tokens = 96
    srcs, q, add = _attn_res_inputs(4, tokens, True, seed=9)
    dest, msg, down, gain, forget = _gate_inputs(tokens, seed=9)
    w = GateWeights(down, gain, forget)
    ctx = torch.randn(tokens, HEADS, HEAD_DIM, device=_dev()).bfloat16()
    lse = torch.randn(tokens, HEADS, device=_dev())
    sink = torch.randn(tokens, HEADS, device=_dev())
    gate = torch.randn(tokens, HEADS * HEAD_DIM, device=_dev()).bfloat16()
    rel = torch.randn(tokens, HEADS, D_REL, device=_dev()).bfloat16()
    rel_w = torch.randn(D_REL, EXTENT, device=_dev())
    qx = torch.randn(tokens, HEADS, HEAD_DIM, device=_dev()).bfloat16() * 4
    qscale = torch.ones(HEADS, HEAD_DIM, device=_dev())
    pos = _positions(tokens)
    rows = torch.randn(tokens * 8, HIDDEN, device=_dev()).bfloat16()
    mapping = torch.randperm(tokens * 8, device=_dev()).view(tokens, 8)
    rw = torch.rand(tokens, 8, device=_dev())

    def run():
        return (
            block_attention_residual_strict(srcs[:-1], srcs[-1], q, partial_addend=add),
            blend_cross_pass_message_strict(dest, msg, w),
            apply_attention_sink_gate_strict(ctx, lse, sink, gate),
            project_relative_logits_strict(rel, rel_w),
            inkling_l2_clip_strict(qx, threshold=QK_THRESHOLD, scale=qscale, positions=pos),
            merge_expert_rows_strict(rows, mapping, route_weights=rw, validate_permutation=False),
        )

    eager = run()  # also compiles every kernel before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(captured, eager, strict=True):
        assert torch.equal(a, b)


# ---------------------------------------------------------------- INK-56 O3


def _tree_norm(x, w, out_dtype=torch.bfloat16):
    return inkling_rmsnorm_tree_reference(x, w, eps=1e-6, out_dtype=out_dtype)


@pytest.mark.parametrize("n_sources", [1, 2, 3, 4, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("n_queries", [1, 3, 4])
@pytest.mark.parametrize("addend", [False, True])
def test_attn_res_multi_query_bitwise(n_sources, n_queries, addend):
    srcs, _, add = _attn_res_inputs(n_sources, 400, addend, seed=11)
    g = torch.Generator(device="cuda").manual_seed(12)
    queries = [torch.randn(HIDDEN, device=_dev(), generator=g) for _ in range(n_queries)]

    def multi(*xs):
        *ss, a = xs
        outs = block_attention_residual_multi_strict(ss[:-1], ss[-1], queries, partial_addend=a)
        return torch.stack(outs, dim=1)  # [T, Q, H]: rows stay leading

    def slicer(xs, lo, hi):
        return tuple(None if x is None else x[lo:hi] for x in xs)

    full = _rows_invariant(multi, (*srcs, add), slicer)
    for j, q in enumerate(queries):
        single = block_attention_residual_strict(srcs[:-1], srcs[-1], q, partial_addend=add)
        reference = block_attention_residual(srcs[:-1], srcs[-1], q, partial_addend=add)
        assert torch.equal(full[:, j], single)
        assert torch.equal(single, reference)


@pytest.mark.parametrize("hidden", [17, 128, 2048, 3072])
def test_attn_res_lane_split_any_hidden(hidden):
    g = torch.Generator(device="cuda").manual_seed(13)
    srcs = [torch.randn(65, hidden, device=_dev(), generator=g).bfloat16() for _ in range(3)]
    srcs[1][7] = -0.0  # an all -0 row in one source
    qs = [torch.randn(hidden, device=_dev(), generator=g) for _ in range(2)]
    outs = block_attention_residual_multi_strict(srcs[:-1], srcs[-1], qs)
    for q, out in zip(qs, outs, strict=True):
        assert torch.equal(out, block_attention_residual(srcs[:-1], srcs[-1], q))
    w = torch.randn(hidden, device=_dev(), generator=g)
    normed = block_attention_residual_multi_strict(
        srcs[:-1], srcs[-1], qs, rmsnorm=True, rmsnorm_weights=[w, w]
    )
    for out, y in zip(outs, normed, strict=True):
        assert torch.equal(y, _tree_norm(out, w))


@pytest.mark.parametrize("n_sources", [1, 4])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_attn_res_fused_rmsnorm_bitwise(n_sources, weighted, out_dtype):
    srcs, _, add = _attn_res_inputs(n_sources, 333, True, seed=14)
    g = torch.Generator(device="cuda").manual_seed(15)
    queries = [torch.randn(HIDDEN, device=_dev(), generator=g) for _ in range(3)]
    weights = (
        [1 + 0.1 * torch.randn(HIDDEN, device=_dev(), generator=g) for _ in range(3)]
        if weighted
        else None
    )

    def fused(*xs):
        *ss, a = xs
        outs = block_attention_residual_multi_strict(
            ss[:-1], ss[-1], queries, partial_addend=a, rmsnorm=True,
            rmsnorm_weights=weights, out_dtype=out_dtype,
        )  # fmt: skip
        return torch.stack(outs, dim=1)

    def slicer(xs, lo, hi):
        return tuple(x[lo:hi] for x in xs)

    full = _rows_invariant(fused, (*srcs, add), slicer)
    assert full.dtype == out_dtype
    for j, q in enumerate(queries):
        mix = block_attention_residual(srcs[:-1], srcs[-1], q, partial_addend=add)
        expected = _tree_norm(mix, weights[j] if weighted else None, out_dtype)
        assert torch.equal(full[:, j], expected)


@pytest.mark.parametrize("n_sources", [1, 4])
@pytest.mark.parametrize("rmsnorm", [False, True])
def test_attn_res_multi_backward(n_sources, rmsnorm):
    srcs, _, add = _attn_res_inputs(n_sources, 257, True, seed=16)
    srcs = [s.float().requires_grad_(True) for s in srcs]
    add = add.float().requires_grad_(True)
    g = torch.Generator(device="cuda").manual_seed(17)
    qs = [torch.randn(HIDDEN, device=_dev(), generator=g).requires_grad_(True) for _ in range(3)]
    ws = [(1 + 0.1 * torch.randn(HIDDEN, device=_dev(), generator=g)).requires_grad_(True)
          for _ in range(3)]  # fmt: skip
    grad = torch.randn(257, 3, HIDDEN, device=_dev())
    nq = 3

    def strict(*xs):
        ss, a, q3, w3 = (
            xs[:n_sources],
            xs[n_sources],
            xs[n_sources + 1 : n_sources + 1 + nq],
            xs[-nq:],
        )
        outs = block_attention_residual_multi_strict(
            ss[:-1], ss[-1], list(q3), partial_addend=a, rmsnorm=rmsnorm,
            rmsnorm_weights=list(w3) if rmsnorm else None, out_dtype=torch.float32,
        )  # fmt: skip
        return torch.stack(outs, dim=1)

    def ref(*xs):
        ss, a, q3, w3 = (
            xs[:n_sources],
            xs[n_sources],
            xs[n_sources + 1 : n_sources + 1 + nq],
            xs[-nq:],
        )
        outs = [block_attention_residual(ss[:-1], ss[-1], q, partial_addend=a) for q in q3]
        if rmsnorm:
            outs = [_tree_norm(o, w, torch.float32) for o, w in zip(outs, w3, strict=True)]
        return torch.stack(outs, dim=1)

    if n_sources == 1:
        for q in qs:
            q.requires_grad_(False)
    if not rmsnorm:
        for w in ws:
            w.requires_grad_(False)
    inputs = (*srcs, add, *qs, *ws)
    actual = _assert_deterministic(strict, inputs, grad)
    expected = _grads(ref, inputs, grad)
    _assert_close_grads(actual, expected, rtol=1e-3, atol=1e-4)
    sub = _grads(strict, tuple(x[:65] if x.ndim == 2 else x for x in inputs), grad[:65])
    for a, b in zip(sub[: n_sources + 1], actual[: n_sources + 1], strict=True):
        assert torch.equal(a, b[:65])


@pytest.mark.parametrize("hidden", [2304, 128, 17, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weighted", [False, True])
def test_rmsnorm_tree_strict(hidden, dtype, weighted):
    g = torch.Generator(device="cuda").manual_seed(18)
    x = (torch.randn(333, hidden, device=_dev(), generator=g) * 3).to(dtype)
    x[4] = -0.0
    w = (1 + 0.1 * torch.randn(hidden, device=_dev(), generator=g)) if weighted else None

    def strict(xx):
        return inkling_rmsnorm_tree_strict(xx, w)

    full = _rows_invariant(strict, (x,), lambda xs, lo, hi: (xs[0][lo:hi],))
    assert torch.equal(full, _tree_norm(x, w))
    inputs = (x.float().requires_grad_(True),) + ((w.requires_grad_(True),) if weighted else ())
    grad = torch.randn(333, hidden, device=_dev())

    def strict_g(xx, *ww):
        return inkling_rmsnorm_tree_strict(xx, ww[0] if ww else None, out_dtype=torch.float32)

    def ref_g(xx, *ww):
        return _tree_norm(xx, ww[0] if ww else None, torch.float32)

    actual = _assert_deterministic(strict_g, inputs, grad)
    _assert_close_grads(actual, _grads(ref_g, inputs, grad), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bf16_destination", [False, True])
def test_message_gate_fused_rmsnorm(weighted, bf16_destination):
    dest, msg, down, gain, forget = _gate_inputs(400, seed=19)
    if bf16_destination:
        dest = dest.bfloat16()
    gw = GateWeights(down, gain, forget)
    g = torch.Generator(device="cuda").manual_seed(20)
    w = (1 + 0.1 * torch.randn(HIDDEN, device=_dev(), generator=g)) if weighted else None

    def fused(d, m):
        return blend_cross_pass_message_rmsnorm_strict(d, m, gw, w)

    full = _rows_invariant(fused, (dest, msg), lambda xs, lo, hi: tuple(x[lo:hi] for x in xs))
    assert full.dtype == torch.bfloat16
    assert torch.equal(full, _tree_norm(blend_cross_pass_message_strict(dest, msg, gw), w))

    inputs = tuple(t.float().requires_grad_(True) for t in (dest, msg, down, gain, forget))
    if weighted:
        inputs = inputs + (w.requires_grad_(True),)
    grad = torch.randn(400, HIDDEN, device=_dev())

    def strict_g(d, m, a, b, c, *ww):
        return blend_cross_pass_message_rmsnorm_strict(
            d, m, GateWeights(a, b, c), ww[0] if ww else None, out_dtype=torch.float32
        )

    def ref_g(d, m, a, b, c, *ww):
        blended = blend_cross_pass_message_strict(d, m, GateWeights(a, b, c))
        return _tree_norm(blended, ww[0] if ww else None, torch.float32)

    actual = _assert_deterministic(strict_g, inputs, grad)
    # Same blend kernel on both sides; the norm VJPs differ only by FP32 order,
    # but the gate backward rounds dg/df to BF16 (as Miles does), so a few
    # roundings flip: use the message-gate backward criterion.
    for a, b in zip(actual, _grads(ref_g, inputs, grad), strict=True):
        assert (a - b).abs().max().item() <= 3e-2 * b.abs().max().item() + 1e-4
        assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > 0.999
    sub = _grads(strict_g, (inputs[0][:65], inputs[1][:65], *inputs[2:]), grad[:65])
    assert torch.equal(sub[0], actual[0][:65]) and torch.equal(sub[1], actual[1][:65])


def test_o3_fused_ops_capture_in_cuda_graph():
    srcs, _, add = _attn_res_inputs(4, 96, True, seed=21)
    g = torch.Generator(device="cuda").manual_seed(22)
    qs = [torch.randn(HIDDEN, device=_dev(), generator=g) for _ in range(4)]
    ws = [torch.randn(HIDDEN, device=_dev(), generator=g) for _ in range(3)]
    dest, msg, down, gain, forget = _gate_inputs(96, seed=23)
    gw = GateWeights(down, gain, forget)
    x = torch.randn(96, HIDDEN, device=_dev(), generator=g).bfloat16()

    def run():
        return (
            *block_attention_residual_multi_strict(srcs[:-1], srcs[-1], qs),
            *block_attention_residual_multi_strict(
                srcs[:-1],
                srcs[-1],
                qs[:3],
                partial_addend=add,
                rmsnorm=True,
                rmsnorm_weights=ws,
            ),  # fmt: skip
            blend_cross_pass_message_rmsnorm_strict(dest, msg, gw, ws[0]),
            inkling_rmsnorm_tree_strict(x, ws[1]),
        )

    eager = run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(captured, eager, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("layout", ["param_views", "mixed_dtype"])
def test_attn_res_query_layouts(layout):
    srcs, _, add = _attn_res_inputs(4, 129, True, seed=24)
    g = torch.Generator(device="cuda").manual_seed(25)
    if layout == "param_views":
        # Strict model: lw.attn_query[i] are rows of one [3, H] parameter.
        param = torch.randn(3, HIDDEN, device=_dev(), generator=g)
        queries = [param[i] for i in range(3)]
    else:
        queries = [
            torch.randn(HIDDEN, device=_dev(), generator=g).bfloat16(),
            torch.randn(HIDDEN, device=_dev(), generator=g),
        ]
    weights = [torch.randn(HIDDEN, device=_dev(), generator=g) for _ in queries]
    outs = block_attention_residual_multi_strict(srcs[:-1], srcs[-1], queries, partial_addend=add)
    normed = block_attention_residual_multi_strict(
        srcs[:-1], srcs[-1], queries, partial_addend=add, rmsnorm=True, rmsnorm_weights=weights
    )
    for q, w, out, y in zip(queries, weights, outs, normed, strict=True):
        single = block_attention_residual_strict(srcs[:-1], srcs[-1], q, partial_addend=add)
        assert torch.equal(out, single)
        assert torch.equal(y, _tree_norm(single, w))


@pytest.mark.parametrize("n_sources", [1, 2, 3, 4, 5, 6, 7, 8])
def test_attn_res_hard_data_bitwise(n_sources):
    """Real width, odd token count, deep-residual magnitudes, peaked softmax."""
    tokens = 1031
    g = torch.Generator(device="cuda").manual_seed(26 + n_sources)

    def rows(dtype=torch.bfloat16):
        x = torch.randn(tokens, HIDDEN, device=_dev(), generator=g)
        scale = torch.empty(tokens, 1, device=_dev()).uniform_(-7, 7, generator=g).exp()
        x = x * scale
        x[::11] = 0
        return x.to(dtype)

    blocks = [rows() for _ in range(n_sources - 1)]
    partial = rows(torch.float32)
    add = rows(torch.float32)
    queries = [torch.randn(HIDDEN, device=_dev(), generator=g) * s for s in (1.0, 30.0, 300.0)]
    outs = block_attention_residual_multi_strict(blocks, partial, queries, partial_addend=add)
    for q, out in zip(queries, outs, strict=True):
        expected = block_attention_residual(blocks, partial, q, partial_addend=add)
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
        single = block_attention_residual_strict(blocks, partial, q, partial_addend=add)
        assert torch.equal(single.view(torch.int32), expected.view(torch.int32))
