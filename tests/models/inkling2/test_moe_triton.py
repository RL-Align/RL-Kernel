# SPDX-License-Identifier: Apache-2.0
"""INK-56 Triton MoE kernels: row independence, determinism and accuracy."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

if torch.cuda.is_available():
    from rl_engine.models.inkling2 import moe_triton as moe
    from rl_engine.models.inkling2.expert_merge import merge_expert_rows

DEV = "cuda"
REAL = dict(experts=128, hidden=2304, inter=1152, top_k=8)
ODD = dict(experts=5, hidden=200, inter=72, top_k=3)


def _make(experts, hidden, inter, top_k, tokens, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(tokens, hidden, device=DEV, generator=gen) * 0.5).bfloat16()
    w13 = (torch.randn(experts, 2, inter, hidden, device=DEV, generator=gen) * 0.03).bfloat16()
    w2 = (torch.randn(experts, hidden, inter, device=DEV, generator=gen) * 0.03).bfloat16()
    scores = torch.rand(tokens, experts, device=DEV, generator=gen)
    ids = scores.topk(top_k, dim=-1).indices
    return x, w13, w2, ids


def _reference_rows(x, ids, w13, w2):
    """FP32 reference with the native BF16 rounding points (gate/up, act, down)."""
    experts, _, inter, _ = w13.shape
    tokens, top_k = ids.shape
    out = torch.empty(tokens, top_k, x.shape[1], device=DEV, dtype=torch.float32)
    for e in range(experts):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        xe = x[tok].float()
        g = (xe @ w13[e, 0].float().T).bfloat16().float()
        u = (xe @ w13[e, 1].float().T).bfloat16().float()
        h = (4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))).bfloat16()
        out[tok, slot] = h.float() @ w2[e].float().T
    return out


def _source_order(rows, plan):
    return rows.index_select(0, plan.source_to_routed.reshape(-1)).view(
        *plan.source_to_routed.shape, -1
    )


def test_plan_routes_is_stable_expert_sort():
    ids = torch.tensor([[2, 0], [0, 1], [2, 1]], device=DEV)
    plan = moe.plan_routes(ids, 4)
    assert plan.expert_offsets.tolist() == [0, 2, 4, 6, 6]
    assert plan.row_token.tolist() == [0, 1, 1, 2, 0, 2]
    flat = ids.reshape(-1)
    assert torch.equal(flat[plan.source_to_routed.reshape(-1)].sort().values, flat.sort().values)
    sched = plan.schedule
    blocks = (sched.numel() - 1) // 3
    assert int(sched[-1]) == 3
    assert sched[:blocks].tolist()[:3] == [0, 1, 2]
    assert sched[blocks : 2 * blocks].tolist()[:3] == [0, 2, 4]
    assert sched[2 * blocks : 3 * blocks].tolist()[:3] == [2, 4, 6]


@pytest.mark.parametrize("shape", [REAL, ODD], ids=["real", "odd"])
def test_routed_expert_mlp_matches_reference(shape):
    x, w13, w2, ids = _make(
        **{k: shape[k] for k in ("experts", "hidden", "inter", "top_k")}, tokens=96
    )
    rows, plan = moe.routed_expert_mlp(x, ids, w13, w2)
    got = _source_order(rows, plan).float()
    ref = _reference_rows(x, ids, w13, w2)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("shape", [REAL, ODD], ids=["real", "odd"])
def test_rows_are_batch_and_position_invariant(shape):
    dims = {k: shape[k] for k in ("experts", "hidden", "inter", "top_k")}
    x, w13, w2, ids = _make(**dims, tokens=700, seed=3)
    rows, plan = moe.routed_expert_mlp(x, ids, w13, w2)
    full = _source_order(rows, plan)

    # 1) single tokens and odd sub-batches
    for subset in (torch.tensor([5], device=DEV), torch.arange(0, 700, 13, device=DEV)):
        sub_rows, sub_plan = moe.routed_expert_mlp(x[subset], ids[subset], w13, w2)
        assert torch.equal(_source_order(sub_rows, sub_plan), full[subset])

    # 2) permuted batch
    perm = torch.randperm(700, device=DEV)
    p_rows, p_plan = moe.routed_expert_mlp(x[perm], ids[perm], w13, w2)
    assert torch.equal(_source_order(p_rows, p_plan), full[perm])

    # 3) the same tokens surrounded by many extra rows on the same experts
    crowd = torch.randint(0, 700, (3000,), device=DEV)
    crowd_x = torch.cat([x[crowd], x[:50]])
    crowd_ids = torch.cat([ids[:1].expand(3000, -1), ids[:50]])
    c_rows, c_plan = moe.routed_expert_mlp(crowd_x, crowd_ids, w13, w2)
    assert torch.equal(_source_order(c_rows, c_plan)[3000:], full[:50])


def test_stacked_and_interleaved_layouts_agree():
    x, w13, w2, ids = _make(**REAL, tokens=200)
    experts, _, inter, hidden = w13.shape
    interleaved = w13.permute(0, 2, 1, 3).reshape(experts, 2 * inter, hidden).contiguous()
    a, plan = moe.routed_expert_mlp(x, ids, w13, w2, w13_layout="stacked")
    b, _ = moe.routed_expert_mlp(x, ids, interleaved, w2, w13_layout="interleaved", plan=plan)
    assert torch.equal(a, b)


def test_ep_shards_match_ep1_bitwise():
    """EP8: each rank owns 16 experts and only sees its rows; results must match EP1."""
    x, w13, w2, ids = _make(**REAL, tokens=512, seed=5)
    rows, plan = moe.routed_expert_mlp(x, ids, w13, w2)
    offsets = plan.expert_offsets.long()
    xs = x[plan.row_token.long()]
    for rank in range(8):
        lo, hi = rank * 16, (rank + 1) * 16
        r0, r1 = int(offsets[lo]), int(offsets[hi])
        local_offsets = offsets[lo : hi + 1] - r0
        h = moe.grouped_gate_up_act(xs[r0:r1], w13[lo:hi].contiguous(), local_offsets)
        y = moe.grouped_down(h, w2[lo:hi].contiguous(), local_offsets)
        assert torch.equal(y, rows[r0:r1])


def _run_backward(x, ids, w13, w2, weights):
    x = x.detach().requires_grad_()
    w13 = w13.detach().requires_grad_()
    w2 = w2.detach().requires_grad_()
    rows, plan = moe.routed_expert_mlp(x, ids, w13, w2)
    if ids.shape[1] == 8:
        out = merge_expert_rows(rows, plan.source_to_routed, route_weights=weights)
    else:  # same left fold as INK-28 for other top-k
        slots = _source_order(rows, plan).float() * weights[..., None]
        out = slots[:, 0]
        for s in range(1, ids.shape[1]):
            out = out + slots[:, s]
        out = out.bfloat16()
    grad = torch.linspace(-1, 1, out.numel(), device=DEV).view_as(out).bfloat16()
    out.backward(grad)
    return out.detach(), x.grad, w13.grad, w2.grad


@pytest.mark.parametrize("shape", [REAL, ODD], ids=["real", "odd"])
def test_backward_is_bitwise_reproducible(shape):
    dims = {k: shape[k] for k in ("experts", "hidden", "inter", "top_k")}
    x, w13, w2, ids = _make(**dims, tokens=640, seed=11)
    weights = torch.rand(ids.shape, device=DEV)
    first = _run_backward(x, ids, w13, w2, weights)
    for _ in range(2):
        again = _run_backward(x, ids, w13, w2, weights)
        for a, b in zip(first, again, strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize(
    "shape,tokens,hot",
    [(REAL, 1024, False), (REAL, 3000, True), (ODD, 640, False)],
    ids=["real", "real-hot-expert", "odd"],
)
def test_grouped_mm_reuse_matches_triton_kernels(monkeypatch, shape, tokens, hot):
    """The BF16 expert GEMMs run on torch._grouped_mm; forward, dX, dW13 and dW2
    must equal the INK-56 Triton kernels bit for bit (also with one expert
    holding every token, past the 2048-row expert size)."""
    dims = {k: shape[k] for k in ("experts", "hidden", "inter", "top_k")}
    x, w13, w2, ids = _make(**dims, tokens=tokens, seed=5)
    if hot:  # expert 0 in every token's first slot
        ids = torch.where(ids == 0, ids[:, :1], ids)
        ids[:, 0] = 0
    weights = torch.rand(ids.shape, device=DEV)
    reuse = _run_backward(x, ids, w13, w2, weights)
    monkeypatch.setattr(moe, "_use_grouped_mm", lambda *tensors: False)
    triton = _run_backward(x, ids, w13, w2, weights)
    for name, a, b in zip(("out", "dx", "dw13", "dw2"), reuse, triton, strict=True):
        assert torch.equal(a, b), name


@pytest.mark.parametrize("shape", [REAL, ODD], ids=["real", "odd"])
def test_backward_matches_autograd_reference(shape):
    dims = {k: shape[k] for k in ("experts", "hidden", "inter", "top_k")}
    x, w13, w2, ids = _make(**dims, tokens=64, seed=13)
    weights = torch.rand(ids.shape, device=DEV)
    _, dx, dw13, dw2 = _run_backward(x, ids, w13, w2, weights)

    xr = x.float().requires_grad_()
    w13r = w13.float().requires_grad_()
    w2r = w2.float().requires_grad_()
    out = torch.zeros(x.shape, device=DEV)
    for e in range(dims["experts"]):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        g = xr[tok] @ w13r[e, 0].T
        u = xr[tok] @ w13r[e, 1].T
        h = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
        out = out.index_add(0, tok, (h @ w2r[e].T) * weights[tok, slot, None])
    grad = torch.linspace(-1, 1, out.numel(), device=DEV).view_as(out).bfloat16().float()
    out.backward(grad)

    def rel(a, b):
        return ((a.float() - b).norm() / b.norm()).item()

    assert rel(dx, xr.grad) < 2e-2
    assert rel(dw13, w13r.grad) < 2e-2
    assert rel(dw2, w2r.grad) < 2e-2


def test_router_logits_row_invariant_and_accurate():
    gen = torch.Generator(device=DEV).manual_seed(2)
    x = torch.randn(1500, 2304, device=DEV, generator=gen).bfloat16()
    w = (torch.randn(128, 2304, device=DEV, generator=gen) * 0.02).bfloat16()
    logits = moe.router_gate_logits(x, w)
    assert logits.dtype == torch.float32
    torch.testing.assert_close(
        logits, x.double() @ w.double().T, atol=1e-4, rtol=1e-4, check_dtype=False
    )
    for subset in (torch.tensor([3], device=DEV), torch.randperm(1500, device=DEV)[:333]):
        assert torch.equal(moe.router_gate_logits(x[subset], w), logits[subset])


def test_router_backward_deterministic_and_close():
    gen = torch.Generator(device=DEV).manual_seed(4)
    x0 = torch.randn(777, 2304, device=DEV, generator=gen).bfloat16()
    w0 = (torch.randn(128, 2304, device=DEV, generator=gen) * 0.02).bfloat16()
    d = torch.randn(777, 128, device=DEV, generator=gen)

    def run():
        x = x0.clone().requires_grad_()
        w = w0.clone().requires_grad_()  # autograd casts the FP32 d_weight to BF16
        moe.router_gate_logits(x, w).backward(d)
        return x.grad, w.grad

    dx1, dw1 = run()
    dx2, dw2 = run()
    assert torch.equal(dx1, dx2) and torch.equal(dw1, dw2)
    ref_dx = d.double() @ w0.double()
    ref_dw = d.double().T @ x0.double()
    torch.testing.assert_close(dx1.double(), ref_dx, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(dw1.double(), ref_dw, atol=1e-3, rtol=8e-3)


def test_route_tokens_uses_ink24_selection():
    gen = torch.Generator(device=DEV).manual_seed(6)
    x = torch.randn(40, 2304, device=DEV, generator=gen).bfloat16()
    w = (torch.randn(128, 2304, device=DEV, generator=gen) * 0.02).bfloat16()
    bias = torch.randn(128, device=DEV, generator=gen) * 0.01
    result = moe.route_tokens(x, w, bias)
    assert result.expert_indices.shape == (40, 8)
    torch.testing.assert_close(result.weights.sum(-1), torch.full((40,), 8.0, device=DEV))


def test_grouped_expert_gemm_triton_drop_in():
    from rl_engine.models.inkling2.grouped_gemm import grouped_expert_gemm

    gen = torch.Generator(device=DEV).manual_seed(8)
    tokens = torch.randn(300, 256, device=DEV, generator=gen).bfloat16()
    weights = (torch.randn(6, 192, 256, device=DEV, generator=gen) * 0.05).bfloat16()
    experts = torch.randint(0, 6, (300,), device=DEV, generator=gen)
    got = moe.grouped_expert_gemm_triton(tokens, experts, weights)
    ref = grouped_expert_gemm(tokens.float(), experts, weights.float())
    torch.testing.assert_close(got.float(), ref, atol=2e-2, rtol=2e-2)
    perm = torch.randperm(300, device=DEV)
    assert torch.equal(
        moe.grouped_expert_gemm_triton(tokens[perm], experts[perm], weights), got[perm]
    )


def test_grouped_expert_gemm_triton_vs_native_c():
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not _EXT_AVAILABLE or not hasattr(_C, "inkling2_grouped_gemm_forward"):
        pytest.skip("rl_engine._C with the INK-27 kernels is not built")
    from rl_engine.models.inkling2.grouped_gemm import grouped_expert_gemm_cuda

    gen = torch.Generator(device=DEV).manual_seed(9)
    tokens = torch.randn(64, 2304, device=DEV, generator=gen).bfloat16()
    weights = (torch.randn(4, 1152, 2304, device=DEV, generator=gen) * 0.02).bfloat16()
    experts = torch.randint(0, 4, (64,), device=DEV, generator=gen)
    got = moe.grouped_expert_gemm_triton(tokens, experts, weights)
    native = grouped_expert_gemm_cuda(tokens, experts, weights)
    torch.testing.assert_close(got.float(), native.float(), atol=2e-2, rtol=2e-2)


def test_wgrad_gather_and_materialized_rows_agree():
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels

    x, w13, _, ids = _make(**REAL, tokens=300, seed=21)
    plan = moe.plan_routes(ids, REAL["experts"])
    d_pre = torch.randn(plan.num_rows, 2 * REAL["inter"], device=DEV).bfloat16()
    gathered = kernels.grouped_wgrad(d_pre, x, plan.expert_offsets, row_index=plan.row_token)
    materialized = kernels.grouped_wgrad(
        d_pre, x.index_select(0, plan.row_token), plan.expert_offsets
    )
    assert torch.equal(gathered, materialized)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="tile-shape invariance is a measured SM100 (B200) property",
)
@pytest.mark.parametrize("block_n,block_k", [(128, 64), (256, 32), (128, 128)])
def test_tile_shape_does_not_change_bits_on_sm100(block_n, block_k):
    """The pinned tile is a contract; this records that SM100 MMA accumulates
    K sequentially, so other tiles (and cuBLAS/CUTLASS without split-K) agree."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels

    x, w13, _, ids = _make(**REAL, tokens=512, seed=23)
    plan = moe.plan_routes(ids, REAL["experts"])
    w = w13.view(REAL["experts"], 2 * REAL["inter"], REAL["hidden"])
    pinned = kernels.grouped_gemm(x, w, plan.schedule, plan.num_rows, row_index=plan.row_token)
    out = torch.empty_like(pinned)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    x_desc = TensorDescriptor.from_tensor(x, [1, block_k])
    kernels._grouped_gemm_kernel[(sms,)](
        x_desc,
        x_desc,
        x_desc,
        plan.row_token,
        TensorDescriptor.from_tensor(w, [1, block_n, block_k]),
        out,
        plan.schedule,
        (plan.schedule.numel() - 1) // 3,
        plan.num_rows,
        w.shape[1],
        w.shape[2],
        out.stride(0),
        DENSE=False,
        HAS_ROW_IDX=True,
        B_NK=True,
        SPLIT_A=False,
        WARP_SPEC=True,
        NUM_SMS=sms,
        BLOCK_M=kernels.BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=kernels.GROUP_M,
        num_warps=4,
        num_stages=3,
    )
    assert torch.equal(out, pinned)


def test_sm90_code_path_gives_the_same_bits(monkeypatch):
    """Run the SM90 branch (index_select gather, 8 warps, no warp specialisation)
    on this GPU; forward and backward must match the default branch bit for bit."""
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels

    monkeypatch.setattr(moe, "_use_grouped_mm", lambda *tensors: False)  # Triton GEMMs too
    x, w13, w2, ids = _make(**REAL, tokens=384, seed=29)
    weights = torch.rand(ids.shape, device=DEV)
    gate = w13[0, 0, :128].contiguous()
    default = _run_backward(x, ids, w13, w2, weights)
    logits = moe.router_gate_logits(x, gate)
    monkeypatch.setattr(kernels, "_arch_major", lambda device_index: 9)
    sm90 = _run_backward(x, ids, w13, w2, weights)
    for a, b in zip(default, sm90, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(moe.router_gate_logits(x, gate), logits)


@pytest.mark.parametrize("tokens", [1024, 5000, 70001])
def test_router_wgrad_chunked_reduction(tokens):
    """The dense dW cuts rows into fixed chunks and sums them in order."""
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels

    gen = torch.Generator(device=DEV).manual_seed(31)
    x = torch.randn(tokens, 2304, device=DEV, generator=gen).bfloat16()
    d = torch.randn(tokens, 128, device=DEV, generator=gen)
    first = kernels.grouped_wgrad(d, x, None)
    assert torch.equal(first, kernels.grouped_wgrad(d, x, None))
    ref = d.double().T @ x.double()
    assert ((first[0].double() - ref).norm() / ref.norm()).item() < 1e-5


def test_kernels_launch_from_a_thread_without_cuda_context():
    """Regression: an autograd worker thread may have no current context when
    the backward kernels were already loaded by another thread."""
    import threading

    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels

    x = torch.randn(300, 2304, device=DEV).bfloat16()
    w = (torch.randn(128, 2304, device=DEV) * 0.02).bfloat16()
    d = torch.randn(300, 128, device=DEV)
    expected = (
        kernels.grouped_gemm(d, w.unsqueeze(0), None, 300, weight_layout="kn"),
        kernels.grouped_wgrad(d, x, None),
    )
    torch.cuda.synchronize()
    result: dict = {}

    def worker():
        try:
            result["out"] = (
                kernels.grouped_gemm(d, w.unsqueeze(0), None, 300, weight_layout="kn"),
                kernels.grouped_wgrad(d, x, None),
            )
            torch.cuda.synchronize()
        except Exception as exc:  # reported below
            result["error"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert "error" not in result, result.get("error")
    for a, b in zip(result["out"], expected, strict=True):
        assert torch.equal(a, b)
