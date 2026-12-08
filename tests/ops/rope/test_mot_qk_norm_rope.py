# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BAGEL routed Q/K RMSNorm + NeoX RoPE: accuracy, invariance and fail-closed checks."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.mot_qk_norm_rope import (
    BAGEL_KEY_HEADS,
    BAGEL_QUERY_HEADS,
    HEAD_DIM,
    bagel_rope_tables,
    validate_mot_qk_norm_rope,
)
from rl_engine.reference.rope.mot_qk_norm_rope import (
    MotQkNormRopeReferenceOp,
    NativeMotQkNormRopeOp,
)

_CONTRACT = load_contract()


def _cuda_op():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires an NVIDIA CUDA device")
    from rl_engine.backends.cuda.rope import mot_qk_norm_rope as backend

    try:
        return backend.MotQkNormRopeCudaOp()
    except RuntimeError as error:
        pytest.skip(str(error))


def _tolerance(judgment: str, op_class: str):
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class=op_class, dtype=torch.bfloat16)
    return {"atol": spec.atol, "rtol": spec.rtol}


# --------------------------------------------------------------------------- #
# Packed BAGEL-style requests
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Request:
    """A request is a list of (kind, rows) segments; kind is "text" or "image"."""

    seed: int
    segments: tuple[tuple[str, int], ...]

    @property
    def rows(self) -> int:
        return sum(rows for _, rows in self.segments)


def _request_rows(request: Request, device):
    """Per-request q, k, route (0 und / 1 gen) and positions; data depends only on the seed."""
    generator = torch.Generator().manual_seed(request.seed)
    rows = request.rows
    query = torch.randn(rows, BAGEL_QUERY_HEADS, HEAD_DIM, generator=generator) * 2.0
    key = torch.randn(rows, BAGEL_KEY_HEADS, HEAD_DIM, generator=generator) * 2.0
    route, positions, position = [], [], 0
    for kind, count in request.segments:
        if kind == "text":
            route += [0] * count
            positions += list(range(position, position + count))
            position += count
        else:  # every latent row of one image shares one position id
            route += [1] * count
            positions += [position] * count
            position += 1
    return (
        query.to(device=device, dtype=torch.bfloat16),
        key.to(device=device, dtype=torch.bfloat16),
        torch.tensor(route, device=device),
        torch.tensor(positions, device=device, dtype=torch.int64),
    )


def _pack(requests, order, device, pad_between: int = 0, pad_seed: int = 999):
    """Pack requests in ``order``; optional und padding rows go before each request."""
    parts, spans, start = [], {}, 0
    pad = Request(pad_seed, (("text", pad_between),)) if pad_between else None
    for index in order:
        if pad is not None:
            parts.append(_request_rows(pad, device))
            start += pad.rows
        parts.append(_request_rows(requests[index], device))
        spans[index] = (start, start + requests[index].rows)
        start += requests[index].rows
    query = torch.cat([p[0] for p in parts])
    key = torch.cat([p[1] for p in parts])
    route = torch.cat([p[2] for p in parts])
    positions = torch.cat([p[3] for p in parts])
    rows = torch.arange(route.numel(), device=device)
    return query, key, positions, rows[route == 0], rows[route == 1], spans


def _weights(device, seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    values = [1.0 + 0.5 * torch.randn(HEAD_DIM, generator=generator) for _ in range(4)]
    return [value.to(device=device, dtype=torch.bfloat16) for value in values]


REQUESTS = (
    Request(1, (("text", 37), ("image", 64), ("text", 11))),
    Request(2, (("text", 5),)),
    Request(3, (("text", 9), ("image", 16), ("text", 3), ("image", 16), ("text", 2))),
    Request(4, (("image", 33), ("text", 7))),
)


def _bf16_grads(query, key, seed: int = 11):
    generator = torch.Generator().manual_seed(seed)
    grad_query = torch.randn(query.shape, generator=generator).to(query.device, torch.bfloat16)
    grad_key = torch.randn(key.shape, generator=generator).to(query.device, torch.bfloat16)
    return grad_query, grad_key


def _run(op, query, key, weights, positions, und, gen, grads=None):
    """Forward (and backward when ``grads`` is given) on fresh leaves."""
    query = query.detach().clone().requires_grad_(grads is not None)
    key = key.detach().clone().requires_grad_(grads is not None)
    weights = [w.detach().clone().requires_grad_(grads is not None) for w in weights]
    out_query, out_key = op(query, key, *weights, positions, und, gen)
    if grads is None:
        return out_query.detach(), out_key.detach()
    torch.autograd.backward((out_query, out_key), grads)
    return (
        out_query.detach(),
        out_key.detach(),
        query.grad,
        key.grad,
        *[w.grad for w in weights],
    )


# --------------------------------------------------------------------------- #
# CPU checks: contract and references
# --------------------------------------------------------------------------- #


def _cpu_case():
    query, key, positions, und, gen, _ = _pack(REQUESTS, range(len(REQUESTS)), "cpu")
    return query, key, _weights("cpu"), positions, und, gen


@pytest.mark.parametrize(
    "mutate, error",
    [
        (lambda c: c.update(query=c["query"][..., :64]), ValueError),
        (lambda c: c.update(query=c["query"].float()), TypeError),
        (lambda c: c.update(key=c["key"][:-1]), ValueError),
        (lambda c: c.update(und_query_weight=c["und_query_weight"][:64]), ValueError),
        (lambda c: c.update(positions=c["positions"].float()), TypeError),
        (lambda c: c.update(positions=-c["positions"] - 1), ValueError),
        (lambda c: c.update(gen_indices=c["gen_indices"][:-1]), ValueError),
        (
            lambda c: c.update(
                gen_indices=torch.cat((c["gen_indices"][:-1], c["und_indices"][:1]))
            ),
            ValueError,
        ),
        (lambda c: c.update(und_indices=c["und_indices"].float()), TypeError),
        (lambda c: c.update(eps=0.0), ValueError),
        (lambda c: c.update(theta=float("nan")), ValueError),
    ],
)
def test_contract_rejects_invalid_inputs(mutate, error):
    query, key, weights, positions, und, gen = _cpu_case()
    case = {
        "query": query,
        "key": key,
        "und_query_weight": weights[0],
        "gen_query_weight": weights[1],
        "und_key_weight": weights[2],
        "gen_key_weight": weights[3],
        "positions": positions,
        "und_indices": und,
        "gen_indices": gen,
        "eps": 1e-6,
        "theta": 1e6,
    }
    mutate(case)
    with pytest.raises(error):
        validate_mot_qk_norm_rope(**case)


def test_rope_tables_follow_qwen2_rotary_embedding():
    positions = torch.tensor([0, 1, 7, 7, 7, 4095], dtype=torch.int64)
    cos, sin = bagel_rope_tables(positions, 1e6)
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.int64).float() / HEAD_DIM))
    freqs = (inv_freq[None, :, None] @ positions[None, None, :].float()).transpose(1, 2)[0]
    assert cos.dtype == sin.dtype == torch.bfloat16
    assert torch.equal(cos, freqs.cos().to(torch.bfloat16))
    assert torch.equal(sin, freqs.sin().to(torch.bfloat16))


def test_declared_cast_reference_matches_bagel_eager_on_cpu():
    query, key, weights, positions, und, gen = _cpu_case()
    gold = MotQkNormRopeReferenceOp()(query, key, *weights, positions, und, gen)
    native = NativeMotQkNormRopeOp()(query, key, *weights, positions, und, gen)
    tolerance = _tolerance("forward_accuracy", "elementwise")
    for actual, expected in zip(native, gold, strict=True):
        torch.testing.assert_close(actual.double(), expected, **tolerance)


# --------------------------------------------------------------------------- #
# CUDA checks
# --------------------------------------------------------------------------- #


def _cuda_case(mode: str):
    query, key, positions, und, gen, _ = _pack(REQUESTS, range(len(REQUESTS)), "cuda")
    if mode == "und":  # BAGEL und mode: every row uses the und weights
        und = torch.arange(query.shape[0], device="cuda")
        gen = und[:0]
    return query, key, _weights("cuda"), positions, und, gen


@pytest.mark.parametrize("mode", ["gen", "und"])
def test_ws1_accuracy(mode):
    op = _cuda_op()
    query, key, weights, positions, und, gen = _cuda_case(mode)
    grads = _bf16_grads(query, key)
    actual = _run(op, query, key, weights, positions, und, gen, grads)

    gold_inputs = [query.double(), key.double(), *[w.double() for w in weights]]
    gold_inputs = [t.requires_grad_() for t in gold_inputs]
    gold = MotQkNormRopeReferenceOp()(*gold_inputs[:2], *gold_inputs[2:], positions, und, gen)
    torch.autograd.backward(gold, [g.double() for g in grads])
    expected = [*gold, *[t.grad for t in gold_inputs]]

    forward = _tolerance("forward_accuracy", "elementwise")
    backward = _tolerance("gradient_accuracy", "elementwise")
    weight = _tolerance("gradient_accuracy", "reduction")
    names = [
        "query",
        "key",
        "dquery",
        "dkey",
        "dwq_und",
        "dwq_gen",
        "dwk_und",
        "dwk_gen",
    ]
    for index, (name, got, want) in enumerate(zip(names, actual, expected, strict=True)):
        tolerance = forward if index < 2 else backward if index < 4 else weight
        if mode == "und" and name.endswith("_gen"):
            assert torch.count_nonzero(got) == 0, name
            continue
        torch.testing.assert_close(got.double(), want, **tolerance, msg=name)


def test_matches_bagel_eager_forward():
    op = _cuda_op()
    query, key, weights, positions, und, gen = _cuda_case("gen")
    actual = op(query, key, *weights, positions, und, gen)
    native = NativeMotQkNormRopeOp()(query, key, *weights, positions, und, gen)
    tolerance = _tolerance("forward_accuracy", "elementwise")
    for got, want in zip(actual, native, strict=True):
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got, want, **tolerance)


def test_run_to_run_bitwise():
    op = _cuda_op()
    query, key, weights, positions, und, gen = _cuda_case("gen")
    grads = _bf16_grads(query, key)
    first = _run(op, query, key, weights, positions, und, gen, grads)
    for _ in range(3):
        again = _run(op, query, key, weights, positions, und, gen, grads)
        for a, b in zip(first, again, strict=True):
            assert torch.equal(a, b)


_ORDERS = {
    "prefix": ((0,), (0, 1, 2, 3)),
    "interleaved": ((0, 1, 2, 3), (2, 0, 3, 1)),
    "suffix-reversed": ((3,), (3, 2, 1, 0)),
}


@pytest.mark.parametrize("layout", list(_ORDERS))
def test_batch_and_packing_invariance(layout):
    """Same request bytes under request count, pack position and padding."""
    op = _cuda_op()
    weights = _weights("cuda")
    canonical_order, transformed_order = _ORDERS[layout]
    canonical = _pack(REQUESTS, canonical_order, "cuda")
    transformed = _pack(REQUESTS, transformed_order, "cuda", pad_between=3)

    def outputs(packed):
        query, key, positions, und, gen, spans = packed
        grads = _bf16_grads(query, key)
        # Gradients are drawn per packing, so give each request its own upstream bytes.
        grads = [g.clone() for g in grads]
        for index, (start, end) in spans.items():
            request_grads = _bf16_grads(*_request_rows(REQUESTS[index], "cuda")[:2], seed=index)
            grads[0][start:end] = request_grads[0]
            grads[1][start:end] = request_grads[1]
        result = _run(op, query, key, weights, positions, und, gen, grads)
        return result[:4], spans

    canonical_out, canonical_spans = outputs(canonical)
    transformed_out, transformed_spans = outputs(transformed)
    for index in canonical_order:
        c0, c1 = canonical_spans[index]
        t0, t1 = transformed_spans[index]
        for a, b in zip(canonical_out, transformed_out, strict=True):
            assert torch.equal(a[c0:c1], b[t0:t1]), (layout, index)


def test_modality_mix_invariance():
    """Rows of one modality keep their bytes while the other modality's row count varies."""
    op = _cuda_op()
    weights = _weights("cuda")

    # Appending a second image adds gen rows after the first 58 rows.
    query, key, positions, und, gen, _ = _pack(
        (Request(5, (("text", 20), ("image", 32), ("text", 6), ("image", 48))),),
        (0,),
        "cuda",
    )
    full = _run(op, query, key, weights, positions, und, gen)
    head = torch.arange(58, device="cuda")
    base = _run(op, query[:58], key[:58], weights, positions[:58], und[und < 58], gen[gen < 58])
    assert all(torch.equal(a[head], b) for a, b in zip(full, base, strict=True))

    # Prepending text shifts the latent rows; compare the latent block itself.
    # Request data is drawn per request, so build the variants from one tensor.
    query, key, positions, und, gen, _ = _pack(
        (Request(6, (("text", 40), ("image", 32))),), (0,), "cuda"
    )
    full = _run(op, query, key, weights, positions, und, gen)
    latent = slice(40, 72)
    for text_rows in (0, 1, 17):
        keep = torch.cat((torch.arange(40 - text_rows, 40), torch.arange(40, 72))).cuda()
        rows = torch.arange(keep.numel(), device="cuda")
        is_gen = rows >= text_rows
        sub = _run(
            op,
            query[keep],
            key[keep],
            weights,
            positions[keep],
            rows[~is_gen],
            rows[is_gen],
        )
        for a, b in zip(full, sub, strict=True):
            assert torch.equal(a[latent], b[text_rows:])


def test_both_weight_sets_are_used():
    op = _cuda_op()
    query, key, weights, positions, und, gen = _cuda_case("gen")
    base = _run(op, query, key, weights, positions, und, gen)
    for changed, rows_changed, rows_same in (
        (0, und, gen),
        (1, gen, und),
        (2, und, gen),
        (3, gen, und),
    ):
        perturbed = list(weights)
        perturbed[changed] = (weights[changed].float() * 1.25).to(torch.bfloat16)
        out = _run(op, query, key, perturbed, positions, und, gen)
        tensor = 0 if changed < 2 else 1
        assert torch.equal(out[1 - tensor], base[1 - tensor])
        assert torch.equal(out[tensor][rows_same], base[tensor][rows_same])
        assert not torch.equal(out[tensor][rows_changed], base[tensor][rows_changed])


def test_raw_route_nonzero_selects_gen_weights():
    """A raw ``_C`` caller passing route 2 gets the gen weights, not an out-of-bounds read."""
    _cuda_op()
    from rl_engine.backends.cuda.rope import mot_qk_norm_rope as backend

    query, key, weights, positions, und, gen = _cuda_case("gen")
    route = torch.zeros(query.shape[0], device="cuda", dtype=torch.uint8)
    route[gen] = 1
    cos, sin = bagel_rope_tables(positions, backend.BAGEL_ROPE_THETA)
    q_weight = torch.stack((weights[0], weights[1])).contiguous()
    k_weight = torch.stack((weights[2], weights[3])).contiguous()
    grads = _bf16_grads(query, key)
    results = []
    for raw in (route, route * 2):
        args = (query, key, q_weight, k_weight, raw, cos, sin)
        forward = backend._C.mot_qk_norm_rope_forward(*args, backend.BAGEL_RMS_EPS)
        backward = backend._C.mot_qk_norm_rope_backward(*grads, *args, backend.BAGEL_RMS_EPS)
        results.append([*forward, *backward])
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)


def test_non_contiguous_query_matches_contiguous():
    op = _cuda_op()
    query, key, weights, positions, und, gen = _cuda_case("gen")
    fused = torch.cat((query.flatten(1), key.flatten(1)), dim=1)
    q_view = fused[:, : query[0].numel()].view_as(query)
    assert not q_view.is_contiguous()
    for a, b in zip(
        op(q_view, key, *weights, positions, und, gen),
        op(query, key, *weights, positions, und, gen),
        strict=True,
    ):
        assert torch.equal(a, b)


def test_empty_batch():
    op = _cuda_op()
    query = torch.empty(0, BAGEL_QUERY_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    key = torch.empty(0, BAGEL_KEY_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    empty = torch.empty(0, device="cuda", dtype=torch.int64)
    out = _run(op, query, key, _weights("cuda"), empty, empty, empty, (query, key))
    assert out[0].shape == query.shape and out[1].shape == key.shape
    assert all(torch.count_nonzero(g) == 0 for g in out[4:])


def test_missing_extension_symbol_fails_closed(monkeypatch):
    from rl_engine.backends.cuda.rope import mot_qk_norm_rope as backend

    monkeypatch.setattr(backend, "_C", object())
    monkeypatch.setattr(backend, "_EXT_AVAILABLE", True)
    with pytest.raises(RuntimeError, match="not compiled"):
        backend.MotQkNormRopeCudaOp()
