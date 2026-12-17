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
    validate_mot_qk_norm_rope_tables,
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


def test_precomputed_tables_match_default_bitwise_on_cpu(monkeypatch):
    from rl_engine.reference.rope import mot_qk_norm_rope as ref_module

    query, key, weights, positions, und, gen = _cpu_case()
    cos_bf16, sin_bf16 = bagel_rope_tables(positions, 1e6)

    native_default = NativeMotQkNormRopeOp()(query, key, *weights, positions, und, gen)
    monkeypatch.setattr(
        ref_module,
        "bagel_rope_tables",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not rebuild")),
    )
    native_precomputed = NativeMotQkNormRopeOp()(
        query, key, *weights, positions, und, gen, cos=cos_bf16, sin=sin_bf16
    )
    for got, want in zip(native_precomputed, native_default, strict=True):
        assert torch.equal(got, want)

    exponent = torch.arange(0, HEAD_DIM, 2, dtype=torch.float64)
    angle = positions.to(torch.float64).unsqueeze(-1) * (1.0 / (1e6 ** (exponent / HEAD_DIM)))
    cos_f64, sin_f64 = angle.cos(), angle.sin()
    gold_default = MotQkNormRopeReferenceOp()(query, key, *weights, positions, und, gen)
    gold_precomputed = MotQkNormRopeReferenceOp()(
        query, key, *weights, positions, und, gen, cos=cos_f64, sin=sin_f64
    )
    for got, want in zip(gold_precomputed, gold_default, strict=True):
        assert torch.equal(got, want)

    # Uncast FP64 gold rejects lower-precision precomputed tables.
    with pytest.raises(TypeError):
        MotQkNormRopeReferenceOp(declared_casts=False)(
            query, key, *weights, positions, und, gen, cos=cos_bf16, sin=sin_bf16
        )


@pytest.mark.parametrize(
    "make_tables, error",
    [
        (lambda t: (torch.zeros(t, 64, dtype=torch.bfloat16), None), ValueError),
        (lambda t: (None, torch.zeros(t, 64, dtype=torch.bfloat16)), ValueError),
        (
            lambda t: (
                torch.zeros(t + 1, 64, dtype=torch.bfloat16),
                torch.zeros(t + 1, 64, dtype=torch.bfloat16),
            ),
            ValueError,
        ),
        (
            lambda t: (
                torch.zeros(t, 32, dtype=torch.bfloat16),
                torch.zeros(t, 32, dtype=torch.bfloat16),
            ),
            ValueError,
        ),
        (
            lambda t: (
                torch.zeros(t, 64, dtype=torch.float32),
                torch.zeros(t, 64, dtype=torch.float32),
            ),
            TypeError,
        ),
        (lambda t: ("not-a-tensor", torch.zeros(t, 64, dtype=torch.bfloat16)), TypeError),
    ],
)
def test_precomputed_tables_reject_invalid_inputs(make_tables, error):
    cos, sin = make_tables(8)
    with pytest.raises(error):
        validate_mot_qk_norm_rope_tables(cos, sin, 8, torch.device("cpu"))


def test_as_stacked_weight_zero_copy_and_fallback():
    from rl_engine.backends.cuda.rope.mot_qk_norm_rope import _as_stacked_weight

    packed = torch.randn(4, HEAD_DIM, dtype=torch.bfloat16)
    view = _as_stacked_weight(packed[1], packed[2])
    assert view.is_contiguous()
    assert view.data_ptr() == packed[1].data_ptr()
    assert torch.equal(view[0], packed[1]) and torch.equal(view[1], packed[2])

    # Reversed rows are not adjacent in ascending order, so fall back to stack.
    reversed_stack = _as_stacked_weight(packed[2], packed[1])
    assert reversed_stack.data_ptr() != packed[2].data_ptr()
    assert torch.equal(reversed_stack[0], packed[2]) and torch.equal(reversed_stack[1], packed[1])

    # Separate tensors fall back cleanly.
    und = torch.randn(HEAD_DIM, dtype=torch.bfloat16)
    gen = torch.randn(HEAD_DIM, dtype=torch.bfloat16)
    stacked = _as_stacked_weight(und, gen)
    assert torch.equal(stacked[0], und) and torch.equal(stacked[1], gen)

    # Meta and FakeTensor inputs fall back to stack without touching data_ptr.
    meta_a = torch.empty(HEAD_DIM, dtype=torch.bfloat16, device="meta")
    meta_b = torch.empty(HEAD_DIM, dtype=torch.bfloat16, device="meta")
    assert _as_stacked_weight(meta_a, meta_b).shape == (2, HEAD_DIM)

    import warnings

    from torch._subclasses.fake_tensor import FakeTensorMode

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with FakeTensorMode():
            fake_a = torch.empty(HEAD_DIM, dtype=torch.bfloat16)
            fake_b = torch.empty(HEAD_DIM, dtype=torch.bfloat16)
            assert _as_stacked_weight(fake_a, fake_b).shape == (2, HEAD_DIM)


def test_autograd_once_differentiable_needs_input_grad_and_zero_copy(monkeypatch):
    from types import SimpleNamespace

    from rl_engine.backends.cuda.rope import mot_qk_norm_rope as backend

    calls = {"fwd_qw_ptrs": [], "bwd": 0}

    def fake_fwd(query, key, q_weight, k_weight, route, cos, sin, eps):
        calls["fwd_qw_ptrs"].append(q_weight.data_ptr())
        qw = q_weight[route.long()].unsqueeze(1)
        kw = k_weight[route.long()].unsqueeze(1)
        return (query * qw).to(torch.bfloat16), (key * kw).to(torch.bfloat16)

    def fake_bwd(grad_q, grad_k, query, key, q_weight, k_weight, route, cos, sin, eps):
        calls["bwd"] += 1
        qw = q_weight[route.long()].unsqueeze(1)
        kw = k_weight[route.long()].unsqueeze(1)
        dquery = (grad_q * qw).to(torch.bfloat16)
        dkey = (grad_k * kw).to(torch.bfloat16)
        dw = torch.zeros(2, 2, HEAD_DIM, dtype=torch.float32)
        for idx, mask in ((0, route == 0), (1, route != 0)):
            if mask.any():
                dw[0, idx] = (grad_q[mask].float() * query[mask].float()).sum(dim=(0, 1))
                dw[1, idx] = (grad_k[mask].float() * key[mask].float()).sum(dim=(0, 1))
        return dquery, dkey, dw

    monkeypatch.setattr(
        backend,
        "_C",
        SimpleNamespace(mot_qk_norm_rope_forward=fake_fwd, mot_qk_norm_rope_backward=fake_bwd),
    )
    monkeypatch.setattr(backend, "_EXT_AVAILABLE", True)

    query, key, weights, positions, und, gen = _cpu_case()
    route = torch.zeros(query.shape[0], dtype=torch.uint8)
    route[gen] = 1
    cos, sin = bagel_rope_tables(positions, backend.BAGEL_ROPE_THETA)

    # 1. @once_differentiable rejects double backward (create_graph=True).
    q1 = query.clone().requires_grad_(True)
    k1 = key.clone().requires_grad_(True)
    oq, ok = backend._MotQkNormRopeFunction.apply(
        q1, k1, *weights, route, cos, sin, backend.BAGEL_RMS_EPS
    )
    (dq,) = torch.autograd.grad(oq.sum(), (q1,), create_graph=True)
    assert not dq.requires_grad

    # 2. Short-circuit: when only out_key is differentiated and only query requires grad,
    #    backward must not invoke _C.mot_qk_norm_rope_backward at all.
    calls["bwd"] = 0
    q2 = query.clone().requires_grad_(True)
    k2 = key.clone().requires_grad_(False)
    oq, ok = backend._MotQkNormRopeFunction.apply(
        q2, k2, *weights, route, cos, sin, backend.BAGEL_RMS_EPS
    )
    ok.sum().backward()
    assert calls["bwd"] == 0
    assert q2.grad is None

    # 3. Partial needs_input_grad (freeze_und: und weights frozen, gen weights trainable) +
    #    zero-copy stacked weights via packed [2, 128] buffers.
    calls["bwd"] = 0
    calls["fwd_qw_ptrs"].clear()
    q_packed = torch.stack((weights[0], weights[1])).contiguous()
    k_packed = torch.stack((weights[2], weights[3])).contiguous()
    q3 = query.clone().requires_grad_(True)
    k3 = key.clone().requires_grad_(True)
    uq3 = q_packed[0].detach()
    gq3 = q_packed[1].detach().requires_grad_(True)
    uk3 = k_packed[0].detach()
    gk3 = k_packed[1].detach().requires_grad_(True)
    oq, ok = backend._MotQkNormRopeFunction.apply(
        q3, k3, uq3, gq3, uk3, gk3, route, cos, sin, backend.BAGEL_RMS_EPS
    )
    assert calls["fwd_qw_ptrs"] == [q_packed.data_ptr()]
    (oq.sum() + ok.sum()).backward()
    assert calls["bwd"] == 1
    assert uq3.grad is None and uk3.grad is None
    assert q3.grad is not None and k3.grad is not None
    assert gq3.grad is not None and gk3.grad is not None

    # 4. LoRA mode: only query/key require grad (all four norm weights frozen).
    q_lora = query.clone().requires_grad_(True)
    k_lora = key.clone().requires_grad_(True)
    w_frozen = [w.detach().clone().requires_grad_(False) for w in weights]
    oq, ok = backend._MotQkNormRopeFunction.apply(
        q_lora, k_lora, *w_frozen, route, cos, sin, backend.BAGEL_RMS_EPS
    )
    (oq.sum() + ok.sum()).backward()
    assert q_lora.grad is not None and k_lora.grad is not None
    assert all(w.grad is None for w in w_frozen)

    # 5. Single-output loss (out_query only) leaves key and key-weight grads as None.
    q4 = query.clone().requires_grad_(True)
    k4 = key.clone().requires_grad_(True)
    w4 = [w.clone().requires_grad_(True) for w in weights]
    oq, _ = backend._MotQkNormRopeFunction.apply(
        q4, k4, *w4, route, cos, sin, backend.BAGEL_RMS_EPS
    )
    oq.sum().backward()
    assert q4.grad is not None and w4[0].grad is not None and w4[1].grad is not None
    assert k4.grad is None and w4[2].grad is None and w4[3].grad is None


def test_strict_only_cuda_sources_fast_math_gate(monkeypatch):
    from torch.utils import cpp_extension

    from build_tools import extensions

    monkeypatch.setattr(cpp_extension, "CUDAExtension", lambda **kwargs: kwargs)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.delenv("TORCH_MUSA_ARCH_LIST", raising=False)
    monkeypatch.delenv("FORCE_MUSA", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_FORCE_SM90", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_DET_GEMM_SM90", raising=False)
    if hasattr(torch, "musa"):
        monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))

    monkeypatch.setenv("KERNEL_ALIGN_USE_FAST_MATH", "0")
    ext_strict = extensions.get_extensions()[0]
    assert "csrc/cuda/rope/mot_qk_norm_rope.cu" in ext_strict["sources"]
    assert "-DKERNEL_ALIGN_WITH_MOT_QK_NORM_ROPE" in ext_strict["extra_compile_args"]["cxx"]
    assert "--use_fast_math" not in ext_strict["extra_compile_args"]["nvcc"]

    monkeypatch.setenv("KERNEL_ALIGN_USE_FAST_MATH", "1")
    with pytest.warns(RuntimeWarning, match="Skipping strict-only CUDA sources"):
        ext_fast = extensions.get_extensions()[0]
    assert "csrc/cuda/rope/mot_qk_norm_rope.cu" not in ext_fast["sources"]
    assert "-DKERNEL_ALIGN_WITH_MOT_QK_NORM_ROPE" not in ext_fast["extra_compile_args"]["cxx"]
    assert "--use_fast_math" in ext_fast["extra_compile_args"]["nvcc"]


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


def test_precomputed_tables_and_packed_weights_match_cuda():
    op = _cuda_op()
    query, key, weights, positions, und, gen = _cuda_case("gen")
    cos, sin = bagel_rope_tables(positions, 1e6)
    q_packed = torch.stack((weights[0], weights[1])).contiguous()
    k_packed = torch.stack((weights[2], weights[3])).contiguous()
    base = op(query, key, *weights, positions, und, gen)
    reused = op(
        query,
        key,
        q_packed[0],
        q_packed[1],
        k_packed[0],
        k_packed[1],
        positions,
        und,
        gen,
        cos=cos,
        sin=sin,
    )
    for a, b in zip(base, reused, strict=True):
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
