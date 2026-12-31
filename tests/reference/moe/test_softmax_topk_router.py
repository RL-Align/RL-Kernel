# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-26 router golden: vLLM lane arithmetic, ties / NaN, renormalize, backward.

These run on CPU. They pin the golden's own contract: the reduction tree is
replayed by a scalar, lane-by-lane port of vLLM's ``topkGating`` and must
match bit for bit; the analytic backward is checked against float64 autograd.
Byte equality with the CUDA kernel is the kernel PR's test, on a GPU.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp
from rl_engine.reference.moe import (
    QWEN4_NUM_EXPERTS,
    QWEN4_TOP_K,
    lane_layout,
    route_backward_dx,
    route_backward_logits,
    route_softmax,
    route_topk,
)

E = QWEN4_NUM_EXPERTS
K = QWEN4_TOP_K
DTYPES = [torch.float32, torch.bfloat16]


def _logits(t: int, e: int = E, *, seed: int = 0, dtype=torch.float32, spread: float = 3.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(t, e, generator=g) * spread).to(dtype)


def _f32(v: float) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.float32)


def _vllm_row(row: torch.Tensor, k: int, renormalize: bool, c: float):
    """Scalar port of vLLM ``topkGating`` (softmax, no bias) for one row."""
    layout = lane_layout(row.numel(), row.dtype)
    x = row.to(torch.float32)
    slots = layout.experts().tolist()
    lanes = layout.lanes

    vals = [[x[ex] for ex in slots[lane]] for lane in range(lanes)]
    thread_max = []
    for lane in range(lanes):
        mx = vals[lane][0]
        for v in vals[lane][1:]:
            mx = torch.fmax(mx, v)
        thread_max.append(mx)
    mask = lanes // 2
    while mask:
        thread_max = [torch.fmax(thread_max[ln], thread_max[ln ^ mask]) for ln in range(lanes)]
        mask //= 2

    row_sum, chunk = [], []
    for lane in range(lanes):
        acc = _f32(0.0)
        ex = []
        for v in vals[lane]:
            ev = torch.exp(v - thread_max[lane])
            ex.append(ev)
            acc = acc + ev
        row_sum.append(acc)
        chunk.append(ex)
    mask = lanes // 2
    while mask:
        row_sum = [row_sum[ln] + row_sum[ln ^ mask] for ln in range(lanes)]
        mask //= 2

    probs = {}
    for lane in range(lanes):
        recip = _f32(1.0) / row_sum[lane]
        for ex, ev in zip(slots[lane], chunk[lane], strict=True):
            p = ev * recip
            probs[ex] = p if torch.isfinite(p) else _f32(0.0)

    # vLLM's argmax: each lane scans its slots in increasing expert order and
    # keeps a strictly larger value; across lanes, ties go to the lower expert.
    alive = dict(probs)
    ids, picked = [], []
    selected_sum = _f32(0.0)
    for _ in range(k):
        best_ex, best_p = None, None
        for ex in sorted(alive):
            if best_p is None or alive[ex] > best_p:
                best_ex, best_p = ex, alive[ex]
        ids.append(best_ex)
        picked.append(probs[best_ex])
        selected_sum = selected_sum + probs[best_ex]
        alive[best_ex] = _f32(-10000.0)
    scale = _f32(c)
    if renormalize:
        scale = scale / (selected_sum if selected_sum > 0 else _f32(1.0))
    weights = torch.stack([p * scale for p in picked])
    return (
        weights,
        torch.tensor(ids, dtype=torch.int32),
        torch.stack([probs[i] for i in range(row.numel())]),
    )


# --------------------------------------------------------------------------- layout


@pytest.mark.parametrize(
    "dtype, elts, vecs, lanes",
    [(torch.bfloat16, 8, 1, 32), (torch.float32, 4, 2, 32)],
)
def test_qwen4_lane_layout(dtype, elts, vecs, lanes):
    layout = lane_layout(E, dtype)
    assert (layout.elts, layout.vecs, layout.lanes, layout.vpt) == (elts, vecs, lanes, 8)
    experts = layout.experts()
    assert sorted(experts.reshape(-1).tolist()) == list(range(E))
    if dtype is torch.bfloat16:
        assert experts[1].tolist() == list(range(8, 16))
    else:
        assert experts[1].tolist() == [4, 5, 6, 7, 132, 133, 134, 135]


def test_lane_layout_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        lane_layout(96, torch.bfloat16)


# --------------------------------------------------------------------------- forward


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("renormalize", [True, False])
def test_forward_matches_scalar_vllm_port_bitwise(dtype, renormalize):
    x = _logits(6, seed=1, dtype=dtype)
    x[1, :] = x[1, 0]  # all-equal row: ids must be 0..7
    x[2, 17] = x[2, 200] = x[2].max() + 1  # exact tie at the top
    weights, ids = route_topk(x, renormalize=renormalize, routed_scaling_factor=1.0)
    probs = route_softmax(x)
    for t in range(x.shape[0]):
        w_ref, ids_ref, p_ref = _vllm_row(x[t], K, renormalize, 1.0)
        assert torch.equal(probs[t], p_ref)
        assert torch.equal(ids[t], ids_ref)
        assert torch.equal(weights[t], w_ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_close_to_torch_softmax(dtype):
    x = _logits(64, seed=2, dtype=dtype)
    weights, ids = route_topk(x)
    ref = torch.softmax(x.double(), dim=-1)
    torch.testing.assert_close(route_softmax(x).double(), ref, rtol=1e-6, atol=1e-9)
    # BF16 logits tie often; torch.topk leaves the tie order unspecified.
    ref_w, ref_ids = torch.sort(ref, dim=-1, descending=True, stable=True)
    ref_w, ref_ids = ref_w[:, :K], ref_ids[:, :K]
    assert torch.equal(ids.long(), ref_ids)
    torch.testing.assert_close(
        weights.double(), ref_w / ref_w.sum(-1, keepdim=True), rtol=1e-6, atol=1e-9
    )


def test_ties_go_to_the_smaller_expert():
    x = torch.zeros(1, E)
    for ex in (250, 9, 130, 3):
        x[0, ex] = 2.0
    _, ids = route_topk(x)
    assert ids[0, :4].tolist() == [3, 9, 130, 250]
    assert ids[0, 4:].tolist() == [0, 1, 2, 4]


def test_all_equal_row_picks_first_experts():
    weights, ids = route_topk(torch.full((1, E), -1.5))
    assert ids[0].tolist() == list(range(K))
    assert torch.equal(weights[0], torch.full((K,), 0.125))


def test_nan_row_routes_to_first_experts_with_zero_weight():
    x = _logits(2, seed=3)
    x[0, 5] = float("nan")
    weights, ids = route_topk(x)
    # One NaN poisons the row sum, so every probability is clamped to 0.
    assert ids[0].tolist() == list(range(K))
    assert torch.equal(weights[0], torch.zeros(K))
    assert torch.isfinite(weights[1]).all() and weights[1].sum() > 0


def test_inf_logit_gives_finite_weights():
    x = _logits(1, seed=4)
    x[0, 77] = float("inf")
    weights, ids = route_topk(x)
    assert torch.isfinite(weights).all()
    assert ids[0].tolist() == list(range(K))


def test_neg_inf_logits_are_never_selected_before_finite_ones():
    x = _logits(1, seed=5)
    x[0, :200] = float("-inf")
    weights, ids = route_topk(x)
    assert (ids[0] >= 200).all()
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0), rtol=1e-6, atol=0)


def test_renormalize_off_and_scaling_factor():
    x = _logits(4, seed=6)
    probs = route_softmax(x)
    weights, ids = route_topk(x, renormalize=False, routed_scaling_factor=2.5)
    assert torch.equal(weights, probs.gather(1, ids.long()) * torch.tensor(2.5))


@pytest.mark.parametrize("dtype", DTYPES)
def test_rows_are_batch_and_position_invariant(dtype):
    base = _logits(1, seed=7, dtype=dtype)[0]
    w1, i1 = route_topk(base[None])
    for t in (2, 5, 33):
        x = _logits(t, seed=100 + t, dtype=dtype)
        pos = t // 2
        x[pos] = base
        wt, it = route_topk(x)
        assert torch.equal(wt[pos], w1[0])
        assert torch.equal(it[pos], i1[0])


def test_rejects_bad_inputs():
    with pytest.raises(TypeError):
        route_topk(torch.zeros(2, E, dtype=torch.float16))
    with pytest.raises(ValueError):
        route_topk(torch.zeros(E))
    with pytest.raises(ValueError):
        route_topk(torch.zeros(2, E), top_k=0)


# --------------------------------------------------------------------------- backward


def _autograd_dlogits(x, ids, d, renormalize, c):
    xx = x.double().requires_grad_(True)
    p = torch.softmax(xx, dim=-1)
    sel = p.gather(1, ids.long())
    out = sel * c / sel.sum(-1, keepdim=True) if renormalize else sel * c
    out.backward(d.double())
    return xx.grad


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("renormalize", [True, False])
def test_backward_logits_matches_autograd(dtype, renormalize):
    x = _logits(16, seed=8, dtype=dtype)
    _, ids = route_topk(x, renormalize=renormalize, routed_scaling_factor=1.5)
    d = torch.randn(16, K, generator=torch.Generator().manual_seed(9))
    got = route_backward_logits(x, ids, d, renormalize=renormalize, routed_scaling_factor=1.5)
    ref = _autograd_dlogits(x, ids, d, renormalize, 1.5)
    assert got.dtype == torch.float32 and got.shape == x.shape
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-7)


def _unselected(g, ids):
    return torch.ones_like(g, dtype=torch.bool).scatter(1, ids.long(), False)


def test_renormalized_backward_is_exactly_zero_off_the_selection():
    x = _logits(8, seed=10)
    _, ids = route_topk(x, routed_scaling_factor=1.5)
    d = torch.randn(8, K, generator=torch.Generator().manual_seed(11))
    g = route_backward_logits(x, ids, d, routed_scaling_factor=1.5)
    assert torch.equal(g[_unselected(g, ids)], torch.zeros(8 * (E - K)))
    assert (g.gather(1, ids.long()) != 0).all()


def test_plain_backward_is_dense_and_sums_to_zero():
    x = _logits(8, seed=10)
    _, ids = route_topk(x, renormalize=False)
    d = torch.randn(8, K, generator=torch.Generator().manual_seed(11))
    g = route_backward_logits(x, ids, d, renormalize=False)
    assert (g[_unselected(g, ids)] != 0).all()
    # Softmax gradients are orthogonal to the all-ones direction.
    torch.testing.assert_close(
        g.double().sum(-1), torch.zeros(8, dtype=torch.float64), atol=1e-6, rtol=0
    )


# --------------------------------------------------------------------------- R3 replay


@pytest.mark.parametrize("dtype", DTYPES)
def test_replaying_own_ids_is_bitwise_equal(dtype):
    x = _logits(16, seed=20, dtype=dtype)
    w, ids = route_topk(x)
    w_r, ids_r = route_topk(x, replay_ids=ids)
    assert torch.equal(ids_r, ids)
    assert torch.equal(w_r, w)


def test_replay_uses_supplied_ids_in_order():
    x = _logits(4, seed=21)
    probs = route_softmax(x)
    supplied = torch.stack(
        [torch.randperm(E, generator=torch.Generator().manual_seed(t))[:K] for t in range(4)]
    )
    w, ids = route_topk(x, replay_ids=supplied)
    assert torch.equal(ids, supplied.to(torch.int32))
    sel = probs.gather(1, supplied)
    total = torch.zeros(4)
    for k in range(K):
        total = total + sel[:, k]
    assert torch.equal(w, sel * (torch.ones(4) / total)[:, None])


def test_replay_rejects_bad_ids():
    x = _logits(2, seed=22)
    good = route_topk(x)[1]
    with pytest.raises(ValueError):
        route_topk(x, replay_ids=good[:, :4])
    with pytest.raises(ValueError):
        route_topk(x, replay_ids=torch.full((2, K), E))
    dup = good.clone()
    dup[0, 1] = dup[0, 0]
    with pytest.raises(ValueError):
        route_topk(x, replay_ids=dup)
    with pytest.raises(TypeError):
        route_topk(x, replay_ids=good.float())


def test_backward_rows_are_independent():
    x = _logits(5, seed=12)
    _, ids = route_topk(x)
    d = torch.randn(5, K, generator=torch.Generator().manual_seed(13))
    full = route_backward_logits(x, ids, d)
    for t in range(5):
        one = route_backward_logits(x[t : t + 1], ids[t : t + 1], d[t : t + 1])
        assert torch.equal(one[0], full[t])


def test_backward_nan_row_is_zero():
    x = _logits(1, seed=14)
    x[0, 3] = float("nan")
    _, ids = route_topk(x)
    g = route_backward_logits(x, ids, torch.ones(1, K))
    assert torch.equal(g, torch.zeros_like(g))


def test_backward_dx_is_the_det_gemm_of_dlogits():
    t, h = 4, 64
    x = _logits(t, seed=15, dtype=torch.bfloat16)
    w = (torch.randn(E, h, generator=torch.Generator().manual_seed(16)) * 0.02).to(torch.bfloat16)
    _, ids = route_topk(x)
    d = torch.randn(t, K, generator=torch.Generator().manual_seed(17))
    dx = route_backward_dx(x, ids, d, w)
    dlogit = route_backward_logits(x, ids, d)
    assert dx.dtype == torch.bfloat16 and dx.shape == (t, h)
    assert torch.equal(dx, DetGemmTreeReferenceOp()(dlogit.to(torch.bfloat16), w))
    torch.testing.assert_close(dx.float(), dlogit @ w.float(), rtol=2e-2, atol=2e-3)
