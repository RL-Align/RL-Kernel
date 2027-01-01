# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 router (896 experts, sigmoid, top-16): golden, CUDA bytes, ties, batch invariance.

Golden = ``rl_engine.kernels.ops.pytorch.router.k31_router``; the CUDA kernel is the
K3.1 instantiation of the DSv4 router kernel and must match it byte for byte.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.k31_router import K31RouterContract
from rl_engine.kernels.ops.pytorch.router import (
    k31_route_backward_dx,
    k31_route_backward_logits,
    k31_route_topk,
    sigmoid_score,
)

E, K, H = 896, 16, 7168
SCALE = 1.0


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "k31_router_topk") and hasattr(ext, "k31_gate_gemm")


pytestmark = pytest.mark.skipif(not _ready(), reason="CUDA rl_engine._C with the K3.1 router")


def _cuda():
    from rl_engine.kernels.ops.cuda.router import k31_route_backward_dx_cuda, k31_route_topk_cuda

    return k31_route_topk_cuda, k31_route_backward_dx_cuda


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _logits(t, seed, spread=2.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(t, E, generator=g, device="cuda") * spread
    if t:  # saturation on both sides, signed zeros
        x[0, :8] = torch.tensor([25.0, 20.0, 19.9, -30.0, -90.0, 0.0, -0.0, 88.0])
    return x


def _bias(seed, mag=5e-3):
    g = torch.Generator(device="cuda").manual_seed(seed + 1000)
    return torch.randn(E, generator=g, device="cuda") * mag


def _gate(seed, dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed + 2000)
    return (torch.randn(E, H, generator=g, device="cuda") * 0.02).to(dtype)


def _check_selection(x, bias, ids):
    """ids are the 16 largest keys: descending, ties by smaller id, none unselected beats them."""
    s = sigmoid_score(x)
    key = s + bias
    key = torch.where(torch.isnan(key), torch.full_like(key, -1e30), key)
    sel = key.gather(1, ids.long())
    assert (sel[:, :-1] >= sel[:, 1:]).all()
    tie = sel[:, :-1] == sel[:, 1:]
    assert (ids[:, :-1][tie] < ids[:, 1:][tie]).all()
    mask = torch.ones_like(key, dtype=torch.bool).scatter_(1, ids.long(), False)
    rest = torch.where(mask, key, torch.full_like(key, float("-inf")))
    best_rest, best_idx = rest.max(dim=1)  # first max = smallest id among equals
    last = sel[:, -1]
    assert (best_rest <= last).all()
    eq = best_rest == last
    assert (best_idx[eq] > ids[:, -1][eq]).all()


# --------------------------------------------------------------------------- golden


def test_golden_matches_float64_nemo_formula():
    x = _logits(512, 0)
    bias = _bias(0)
    w, ids = k31_route_topk(x, bias, SCALE)
    s64 = torch.sigmoid(x.double())
    key64 = s64 + bias.double()
    top = torch.topk(key64, K + 1, dim=-1)
    gap = top.values[:, K - 1] - top.values[:, K]  # cutoff gap
    inner = (top.values[:, : K - 1] - top.values[:, 1:K]).min(dim=1).values
    safe = (gap > 1e-6) & (inner > 1e-6)
    assert safe.sum() > 400
    assert torch.equal(ids[safe].long(), top.indices[safe, :K])
    # the set matches wherever the cutoff is not a near-tie, even if inner order is
    assert torch.equal(
        ids[gap > 1e-6].long().sort(dim=1).values, top.indices[gap > 1e-6, :K].sort(dim=1).values
    )
    sel = s64.gather(1, ids.long())
    ref = sel / (sel.sum(-1, keepdim=True) + 1e-20) * SCALE
    torch.testing.assert_close(w.double(), ref, rtol=2e-6, atol=0)


def test_golden_backward_matches_float64_autograd():
    x = _logits(64, 3)
    bias = _bias(3)
    _, ids = k31_route_topk(x, bias, 1.7)
    g = torch.Generator(device="cuda").manual_seed(4)
    d = torch.randn(64, K, generator=g, device="cuda", dtype=torch.float64)
    xs = x.double().gather(1, ids.long()).requires_grad_(True)
    s = torch.sigmoid(xs)
    out = s / (s.sum(-1, keepdim=True) + 1e-20) * 1.7
    (out * d).sum().backward()
    got = k31_route_backward_logits(x, ids, d.float(), 1.7)
    torch.testing.assert_close(got.double(), xs.grad, rtol=1e-4, atol=2e-8)


def test_selection_is_stable_for_every_row():
    x = _logits(256, 9)
    bias = _bias(9)
    _, ids = k31_route_topk(x, bias, SCALE)
    _check_selection(x, bias, ids)


# --------------------------------------------------------------------------- CUDA bytes


@pytest.mark.parametrize("tokens", [0, 1, 7, 4096])
@pytest.mark.parametrize("seed", [0, 1])
def test_cuda_topk_byte_equal(tokens, seed):
    topk, _ = _cuda()
    x = _logits(tokens, seed)
    bias = _bias(seed)
    w_ref, ids_ref = k31_route_topk(x, bias, SCALE)
    w, ids = topk(x, bias, SCALE)
    assert ids.dtype == torch.int32 and ids.shape == (tokens, K)
    assert torch.equal(ids, ids_ref)
    assert _same(w, w_ref)


@pytest.mark.parametrize("scale", [0.5, 2.5])
def test_cuda_topk_scale_byte_equal(scale):
    topk, _ = _cuda()
    x = _logits(300, 5)
    bias = _bias(5)
    w_ref, ids_ref = k31_route_topk(x, bias, scale)
    w, ids = topk(x, bias, scale)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)


def test_cuda_topk_all_equal_scores_pick_smallest_ids():
    topk, _ = _cuda()
    x = torch.zeros(5, E, device="cuda")
    bias = torch.zeros(E, device="cuda")
    w, ids = topk(x, bias, SCALE)
    assert (ids == torch.arange(K, device="cuda", dtype=torch.int32)).all()
    assert _same(w, k31_route_topk(x, bias, SCALE)[0])
    torch.testing.assert_close(w, torch.full_like(w, 1 / K))


def test_cuda_topk_exact_equal_keys_at_the_cutoff():
    topk, _ = _cuda()
    x = torch.full((4, E), -2.0, device="cuda")
    bias = torch.zeros(E, device="cuda")
    # eleven strictly better experts, then 40 equal ones straddling the 16/17 boundary
    better = torch.arange(E - 11, E, device="cuda")
    x[:, better] = 1.0 + torch.arange(11, device="cuda").float() * 0.01
    tied = torch.tensor([13, 700, 5, 400, 880, 2, 301, 17, 650], device="cuda")
    x[:, tied] = 0.25  # same bits -> same key: the five smallest ids win the cutoff
    w, ids = topk(x, bias, SCALE)
    assert torch.equal(ids, k31_route_topk(x, bias, SCALE)[1])
    assert ids[0, 11:].tolist() == sorted(tied.tolist())[:5]


def test_cuda_topk_quantized_logits_many_ties():
    topk, _ = _cuda()
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randint(-3, 4, (2048, E), generator=g, device="cuda").float()
    bias = torch.zeros(E, device="cuda")
    w_ref, ids_ref = k31_route_topk(x, bias, SCALE)
    w, ids = topk(x, bias, SCALE)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)
    _check_selection(x, bias, ids)


def test_cuda_topk_near_ties_one_ulp_apart():
    topk, _ = _cuda()
    # s = 0.5 for every expert; 64 experts get a bias of j * 2^-24, so their keys are 0.5 + j ulp
    # (j = -32..31): neighbouring FP32 values. The other experts sit at key 0.5 (= the j = 0 tie).
    bias = torch.zeros(E, device="cuda")
    spots = torch.randperm(E, generator=torch.Generator().manual_seed(1))[:64].cuda()
    bias[spots] = torch.arange(-32, 32, device="cuda").float() * 2.0**-24
    x = torch.zeros(8, E, device="cuda")
    w_ref, ids_ref = k31_route_topk(x, bias, SCALE)
    w, ids = topk(x, bias, SCALE)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)
    _check_selection(x, bias, ids)
    assert torch.equal(ids[0].long(), spots[48:].flip(0))  # j = 31 ... 16, one ulp apart


def test_cuda_topk_near_tie_scores():
    topk, _ = _cuda()
    # Logits one ulp apart around 0.3: scores differ by at most an ulp or round to the same value.
    x = torch.full((64, E), 0.3, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(2)
    steps = torch.randint(-3, 4, (64, E), generator=g, device="cuda").int()
    x = (x.view(torch.int32) + steps).view(torch.float32)
    bias = torch.zeros(E, device="cuda")
    w_ref, ids_ref = k31_route_topk(x, bias, SCALE)
    w, ids = topk(x, bias, SCALE)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)
    _check_selection(x, bias, ids)


def test_cuda_topk_nan_and_inf_logits():
    topk, _ = _cuda()
    x = _logits(6, 11)
    x[1, :40] = float("nan")
    x[2, 5] = float("inf")
    x[2, 6] = float("-inf")
    x[3, :] = float("nan")
    x[4, 100:200] = float("inf")  # 100 tied saturated scores of exactly 1.0
    x[5, :] = float("-inf")
    bias = _bias(11)
    w_ref, ids_ref = k31_route_topk(x, bias, SCALE)
    w, ids = topk(x, bias, SCALE)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)
    assert torch.isfinite(w).all()
    assert not torch.isin(ids[1], torch.arange(40, device="cuda").int()).any()  # NaN never wins
    assert 5 in ids[2].tolist() and 6 not in ids[2].tolist()
    assert (w[3] == 0).all()  # every score NaN: weights are 0, not NaN
    _check_selection(x, bias, ids)  # incl. the 100 tied +inf scores and the all-NaN row
    d = torch.randn(6, K, device="cuda")
    gate = _gate(11)
    _, bwd = _cuda()
    dx = bwd(x, ids, d, gate, SCALE)
    assert _same(dx, k31_route_backward_dx(x, ids, d, gate, SCALE))
    assert torch.isfinite(dx).all()


def test_bias_changes_selection_but_not_the_weights_source():
    topk, _ = _cuda()
    x = _logits(64, 21, spread=1.0)
    x[:, 0] = -4.0  # lowest raw score ...
    bias = torch.zeros(E, device="cuda")
    bias[0] = 5.0  # ... is chosen only because of the bias
    w, ids = topk(x, bias, SCALE)
    raw = torch.topk(sigmoid_score(x), K, dim=-1).indices
    assert (ids[:, 0] == 0).all() and not (raw == 0).any()
    assert not torch.equal(ids.sort(dim=1).values, raw.int().sort(dim=1).values)
    s = sigmoid_score(x).gather(1, ids.long())  # weights come from the scores, never the keys
    torch.testing.assert_close(w, s / (s.sum(-1, keepdim=True) + 1e-20), rtol=2e-6, atol=0)
    assert w[:, 0].max() < 0.05


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [0, 1, 7, 300])
def test_cuda_backward_dx_byte_equal(out_dtype, gate_dtype, tokens):
    topk, bwd = _cuda()
    x = _logits(tokens, 13)
    bias = _bias(13)
    _, ids = k31_route_topk(x, bias, 1.3)
    g = torch.Generator(device="cuda").manual_seed(14)
    d = torch.randn(tokens, K, generator=g, device="cuda")
    gate = _gate(13, gate_dtype)
    ref = k31_route_backward_dx(x, ids, d, gate, 1.3, out_dtype=out_dtype)
    got = bwd(x, ids, d, gate, 1.3, out_dtype=out_dtype)
    assert got.dtype == out_dtype and _same(got, ref)
    if tokens:  # equals the dense dgrad of the gate GEMM up to FP32 rounding
        dsel = k31_route_backward_logits(x, ids, d, 1.3)
        dense = torch.zeros(tokens, E, device="cuda").scatter(1, ids.long(), dsel)
        torch.testing.assert_close(
            got.float(), (dense.double() @ gate.double()).float(), rtol=2e-2, atol=1e-6
        )


def test_cuda_backward_dx_ties_and_saturation_byte_equal():
    topk, bwd = _cuda()
    g = torch.Generator(device="cuda").manual_seed(8)
    x = torch.randint(-30, 31, (512, E), generator=g, device="cuda").float() * 2.0
    bias = torch.zeros(E, device="cuda")
    _, ids = topk(x, bias, SCALE)
    d = torch.randn(512, K, generator=g, device="cuda")
    gate = _gate(8)
    assert _same(bwd(x, ids, d, gate, SCALE), k31_route_backward_dx(x, ids, d, gate, SCALE))


def test_kernel_fails_closed_on_bad_inputs():
    topk, bwd = _cuda()
    bias = _bias(0)
    with pytest.raises(RuntimeError):
        topk(torch.zeros(2, 256, device="cuda"), torch.zeros(256, device="cuda"), SCALE)
    with pytest.raises(RuntimeError):
        topk(torch.zeros(2, E, device="cuda", dtype=torch.bfloat16), bias, SCALE)
    with pytest.raises(RuntimeError):
        topk(torch.zeros(2, E, device="cuda"), bias.bfloat16(), SCALE)
    with pytest.raises(RuntimeError):
        bwd(
            torch.zeros(2, E, device="cuda"),
            torch.zeros(2, K, dtype=torch.int32, device="cuda"),
            torch.zeros(2, K, device="cuda"),
            torch.zeros(E, H, device="cuda", dtype=torch.float16),
            SCALE,
        )


# --------------------------------------------------------------------------- strict pipeline


@pytest.fixture(scope="module")
def pipeline():
    from rl_engine.ops.router import k31_router_backward_dx, k31_router_forward

    return K31RouterContract(), k31_router_forward, k31_router_backward_dx


def _hidden(t, seed):
    g = torch.Generator(device="cuda").manual_seed(seed + 3000)
    return torch.randn(t, H, generator=g, device="cuda")


@pytest.mark.parametrize("tokens", [1, 7, 4096])
def test_pipeline_matches_float64_reference(pipeline, tokens):
    contract, fwd, bwd = pipeline
    w, b = _gate(1), _bias(1)
    h = _hidden(tokens, 1)
    weights, ids, logits = fwd(h, w, b, contract)
    ref = h.double() @ w.double().T
    assert ((logits.double() - ref).abs().max() / ref.abs().max()).item() < 1e-5
    s64 = torch.sigmoid(ref)
    top = torch.topk(s64 + b.double(), K + 1, dim=-1)
    gap = top.values[:, K - 1] - top.values[:, K]
    ok = gap > 1e-6  # no near-tie at the cutoff: same expert set as the FP64 NeMo formula
    assert tokens < 512 or ok.sum() >= 0.8 * tokens
    assert torch.equal(ids[ok].long().sort(dim=1).values, top.indices[ok, :K].sort(dim=1).values)
    sel = s64.gather(1, ids.long())
    torch.testing.assert_close(
        weights.double(), sel / (sel.sum(-1, keepdim=True) + 1e-20), rtol=1e-4, atol=0
    )


def test_pipeline_backward_matches_float64_autograd(pipeline):
    contract, fwd, bwd = pipeline
    w, b = _gate(2), _bias(2)
    h = _hidden(64, 2)
    weights, ids, logits = fwd(h, w, b, contract)
    d = torch.randn(64, K, device="cuda", generator=torch.Generator("cuda").manual_seed(5))
    dx = bwd(logits, ids, d, w, contract)
    h64 = h.double().requires_grad_(True)
    x64 = h64 @ w.double().T
    s = torch.sigmoid(x64).gather(1, ids.long())
    out = s / (s.sum(-1, keepdim=True) + 1e-20)
    (out * d.double()).sum().backward()
    rel = ((dx.double() - h64.grad).norm() / h64.grad.norm()).item()
    assert rel < 1e-4


@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16])
def test_pipeline_is_batch_invariant_including_the_gemm(pipeline, gate_dtype):
    contract, fwd, bwd = pipeline
    w, b = _gate(3, gate_dtype), _bias(3)
    h = _hidden(777, 3)
    d = torch.randn(777, K, device="cuda", generator=torch.Generator("cuda").manual_seed(6))
    weights, ids, logits = fwd(h, w, b, contract)
    dx = bwd(logits, ids, d, w, contract)
    for lo, hi in ((0, 1), (5, 6), (100, 357), (770, 777), (0, 777)):
        w2, ids2, logits2 = fwd(h[lo:hi].clone(), w, b, contract)
        assert _same(logits2, logits[lo:hi])  # the GEMM is batch invariant too
        assert torch.equal(ids2, ids[lo:hi]) and _same(w2, weights[lo:hi])
        assert _same(bwd(logits2, ids2, d[lo:hi].clone(), w, contract), dx[lo:hi])
    perm = torch.randperm(777, generator=torch.Generator().manual_seed(0)).cuda()
    w3, ids3, logits3 = fwd(h[perm], w, b, contract)
    assert torch.equal(ids3, ids[perm]) and _same(w3, weights[perm])
    assert _same(bwd(logits3, ids3, d[perm], w, contract), dx[perm])


def test_pipeline_run_to_run_determinism(pipeline):
    contract, fwd, bwd = pipeline
    w, b = _gate(4), _bias(4)
    h = _hidden(1024, 4)
    d = torch.randn(1024, K, device="cuda", generator=torch.Generator("cuda").manual_seed(7))
    first = None
    for _ in range(3):
        weights, ids, logits = fwd(h, w, b, contract)
        dx = bwd(logits, ids, d, w, contract)
        cur = (logits, ids, weights, dx)
        if first is None:
            first = cur
        else:
            assert all(_same(a, c) for a, c in zip(first, cur, strict=True))


def test_autograd_entry_matches_explicit_backward(pipeline):
    from rl_engine.ops.router import k31_router

    contract, fwd, bwd = pipeline
    w, b = _gate(5), _bias(5)
    h = _hidden(33, 5).requires_grad_(True)
    weights, ids = k31_router(h, w, b, contract)
    assert ids.dtype == torch.int32 and not ids.requires_grad
    d = torch.randn_like(weights)
    (weights * d).sum().backward()
    _, ids_ref, logits = fwd(h.detach(), w, b, contract)
    assert torch.equal(ids, ids_ref)
    assert _same(h.grad, bwd(logits, ids_ref, d, w, contract))


def test_pipeline_rejects_trainable_or_misshapen_gate(pipeline):
    contract, fwd, _ = pipeline
    w, b = _gate(6), _bias(6)
    h = _hidden(2, 6)
    with pytest.raises(ValueError, match="frozen"):
        fwd(h, w.clone().requires_grad_(True), b, contract)
    with pytest.raises(ValueError):
        fwd(h[:, :-8], w, b, contract)
    with pytest.raises(ValueError):
        fwd(h, w[:, :-8], b, contract)
    with pytest.raises(ValueError):
        fwd(h.double(), w, b, contract)


# --------------------------------------------------------------------------- selection edge cases


@pytest.mark.parametrize("tokens", [1, 3, 64, 1500])
def test_topk_ties_across_expert_ranges_are_byte_equal_to_the_golden(tokens):
    topk, _ = _cuda()
    x = _logits(tokens, 41)
    x[:, 300:340] = x[:, 300:301]  # tied scores spanning many lanes and registers
    bias = _bias(41)
    bias[300:340] = 0.0
    w_ref, ids_ref = k31_route_topk(x, bias, 1.4)
    w, ids = topk(x, bias, 1.4)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)


def test_topk_signed_zero_keys_and_nan():
    topk, _ = _cuda()
    x = torch.full((4, E), float("-inf"), device="cuda")  # score 0 everywhere
    bias = torch.zeros(E, device="cuda")
    bias[5] = -0.0  # key -0.0 + 0.0 == +0.0: ties with every other expert, smallest id wins
    x[1, 7] = float("nan")
    x[2, :] = float("nan")
    x[3, 100:120] = 40.0
    w_ref, ids_ref = k31_route_topk(x, bias, SCALE)
    w, ids = topk(x, bias, SCALE)
    assert torch.equal(ids, ids_ref) and _same(w, w_ref)
    assert ids_ref[0].tolist() == list(range(K))


# --------------------------------------------------------------------------- gate GEMM

CONFIGS = (0, 1, 2, 3)


@pytest.mark.parametrize("tokens", [1, 7, 16, 17, 130, 600])
@pytest.mark.parametrize("hidden_dtype", [torch.float32, torch.bfloat16])
def test_gate_gemm_all_tile_configs_give_identical_bits(tokens, hidden_dtype):
    from rl_engine.ops.router import k31_gate_logits

    h = _hidden(tokens, 31).to(hidden_dtype)
    w = _gate(31)
    outs = [k31_gate_logits(h, w, config=c) for c in CONFIGS]
    assert all(_same(o, outs[0]) for o in outs[1:]) and _same(k31_gate_logits(h, w), outs[0])
    ref = h.double() @ w.double().T
    assert ((outs[0].double() - ref).abs().max() / ref.abs().max()).item() < 2e-6


def test_gate_gemm_bf16_hidden_equals_the_same_values_as_fp32():
    from rl_engine.ops.router import k31_gate_logits

    h = _hidden(40, 35).bfloat16()
    w = _gate(35)
    assert _same(k31_gate_logits(h, w), k31_gate_logits(h.float(), w))


def test_gate_gemm_matches_a_model_of_its_arithmetic():
    """Chunks of 224 added in ascending order; the model sums each chunk in FP64."""
    from rl_engine.ops.router import k31_gate_logits

    t, chunks, clen = 3, 32, H // 32
    h = _hidden(t, 32)
    w = _gate(32)
    prods = (h[:, None, :].double() * w[None, :8, :].double()).view(t, 8, chunks, clen)
    ref = prods.sum(-1).float().sum(-1)
    torch.testing.assert_close(k31_gate_logits(h, w)[:, :8], ref, rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize("config", [-1, *CONFIGS])
def test_gate_gemm_is_batch_invariant(config):
    from rl_engine._C import k31_gate_gemm

    h = _hidden(777, 33)
    w = _gate(33)
    full = k31_gate_gemm(h, w, config)
    for lo, hi in ((0, 1), (5, 6), (100, 357), (770, 777)):
        assert _same(k31_gate_gemm(h[lo:hi].clone(), w, config), full[lo:hi])
    # ... also across tilings: a token's bits never depend on how the batch was tiled
    for other in (-1, *CONFIGS):
        assert _same(k31_gate_gemm(h[:300], w, other)[:1], full[:1])


def test_gate_gemm_fails_closed():
    from rl_engine.ops.router import k31_gate_logits

    h = _hidden(4, 34)
    w = _gate(34)
    with pytest.raises(RuntimeError):
        k31_gate_logits(h[:, :7000], w)
    with pytest.raises(RuntimeError):
        k31_gate_logits(h, w[:800])
    with pytest.raises(RuntimeError):
        k31_gate_logits(h, w, config=9)
    with pytest.raises(ValueError):
        k31_gate_logits(h, w, gemm="cublas")


def test_pipeline_is_batch_invariant_through_the_gemm(pipeline):
    contract, fwd, _ = pipeline
    w, b = _gate(36), _bias(36)
    h = _hidden(129, 36)
    full = fwd(h, w, b, contract)
    one = fwd(h[100:101].clone(), w, b, contract)
    assert _same(one[2], full[2][100:101]) and torch.equal(one[1], full[1][100:101])
    assert _same(one[0], full[0][100:101])


def test_pipeline_validate_false_matches_validated(pipeline):
    contract, fwd, _ = pipeline
    w, b = _gate(7), _bias(7)
    h = _hidden(9, 7)
    ref = fwd(h, w, b, contract)
    got = fwd(h, w, b, contract, validate=False)
    assert all(_same(a, c) for a, c in zip(ref, got, strict=True))


def test_rowwise_det_gemm_option_still_works(pipeline):
    contract, fwd, _ = pipeline
    import rl_engine._C as ext

    if not hasattr(ext, "lm_head_sm90_forward_fp32"):
        pytest.skip("needs the SM90 build")
    w, b = _gate(8), _bias(8)
    h = _hidden(5, 8)
    a = fwd(h, w, b, contract, gemm="rowwise")
    c = fwd(h[:1], w, b, contract, gemm="rowwise")
    assert _same(a[2][:1], c[2])


@pytest.mark.parametrize("arg", [1, 3, 4])
def test_topk_rejects_foreign_buffers(arg):
    import rl_engine._C as ext

    args = [
        torch.zeros(1, E, device="cuda"),
        torch.zeros(E, device="cuda"),
        SCALE,
        torch.empty(1, K, device="cuda"),
        torch.empty(1, K, dtype=torch.int32, device="cuda"),
    ]
    args[arg] = args[arg].cpu()
    with pytest.raises(RuntimeError, match="logits device"):
        ext.k31_router_topk(*args)


@pytest.mark.parametrize("arg", [1, 2, 3, 5])
def test_backward_rejects_foreign_buffers(arg):
    import rl_engine._C as ext

    args = [
        torch.zeros(1, E, device="cuda"),
        torch.zeros(1, K, dtype=torch.int32, device="cuda"),
        torch.ones(1, K, device="cuda"),
        torch.zeros(E, 128, device="cuda"),
        SCALE,
        torch.empty(1, 128, device="cuda"),
    ]
    args[arg] = args[arg].cpu()
    with pytest.raises(RuntimeError, match="logits device"):
        ext.k31_router_backward_dx(*args)


def test_fp16_hidden_gradient():
    from rl_engine.ops.router.k31_router import k31_router

    hidden = torch.randn(1, H, device="cuda", dtype=torch.float16, requires_grad=True)
    gate = torch.randn(E, H, device="cuda") * 0.01
    bias = torch.zeros(E, device="cuda")
    grad = []
    for x in (hidden, hidden.detach().float().requires_grad_()):
        weights, _ = k31_router(x, gate, bias, K31RouterContract())
        grad.append(torch.autograd.grad(weights[0, 0], x)[0])
    assert torch.equal(grad[0], grad[1].half())
