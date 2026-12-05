# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.cuda.attention import deterministic_attn
from rl_engine.backends.cuda.attention.gen_joint_attention import (
    GenJointAttentionOp,
    GenJointAttentionSm90Op,
    _load_fa4_varlen,
)
from rl_engine.contracts.operators.gen_joint_attention import (
    JointAttentionInputs,
    validate_gen_joint_attention,
)
from rl_engine.ops.attention import (
    gen_joint_attention,
    pack_bagel_joint_branches,
    unpad_bagel_joint_attention,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.attention.gen_joint_attention import gen_joint_attention_fp64
from rl_engine.runtime.registry import kernel_registry

_PROFILE = json.loads(
    (
        Path(__file__).resolve().parents[3] / "rl_engine/contracts/profiles/precision/ws1.json"
    ).read_text()
)
_TRITON = "triton_det_varlen"
_CUDA_REF = "cuda_det_varlen_ref"
_FA4 = "fa4_cute_varlen"
_CUDA = torch.cuda.is_available() and torch.version.hip is None
_CC = torch.cuda.get_device_capability()[0] if _CUDA else 0
_SM80 = pytest.mark.skipif(_CC < 8, reason="requires SM80+ CUDA")
_SM90 = pytest.mark.skipif(_CC != 9, reason="requires Hopper SM90")
_BACKENDS = [_TRITON, pytest.param(_CUDA_REF, marks=_SM90), pytest.param(_FA4, marks=_SM90)]


def _kwargs(backend):
    return {"backend": backend, "allow_fa4_fastmath": backend == _FA4}


def _cu(length):
    return torch.tensor([0, length], dtype=torch.int32, device="cpu")


def _inputs(sq, skv, heads=(28, 4), device="cuda", seed=41):
    generator = torch.Generator(device=device).manual_seed(seed)
    hq, hkv = heads
    q, k, v = (
        torch.randn((length, num_heads, 128), generator=generator, device=device).bfloat16()
        for length, num_heads in [(sq, hq), (skv, hkv), (skv, hkv)]
    )
    return JointAttentionInputs(q, k, v, _cu(sq), _cu(skv))


def _dy(x, tokens):
    generator = torch.Generator(device=x.device).manual_seed(539)
    return (torch.randn(x.shape, device=x.device, generator=generator) / tokens).bfloat16()


def _run(inputs, backend, *, grad_out=None, causal=False, **kwargs):
    q, k, v, cu_q, cu_k = inputs
    if grad_out is not None:
        q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    out, lse = gen_joint_attention(
        q, k, v, cu_q, cu_k, causal=causal, return_lse=True, **_kwargs(backend), **kwargs
    )
    assert out.dtype == torch.bfloat16
    assert lse.dtype == torch.float32
    assert lse.shape == (q.size(1), q.size(0))
    assert not lse.requires_grad and lse.grad_fn is None
    if grad_out is None:
        return out, lse
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    assert all(grad.dtype == torch.bfloat16 for grad in grads)
    return (out, lse, *grads)


def _check_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    bits = {torch.bfloat16: torch.uint16, torch.float32: torch.uint32, torch.float64: torch.uint64}
    dtype = bits[actual.dtype]
    differences = (actual.contiguous().view(dtype) != expected.contiguous().view(dtype)).sum()
    assert differences.item() == 0


def _check_accuracy(candidate, gold, judgment):
    dtype = str(candidate.dtype).removeprefix("torch.")
    contract = _PROFILE["judgments"][judgment]["by_op_class"]["attention"][dtype]
    torch.testing.assert_close(
        candidate.double(), gold, atol=contract["atol"], rtol=contract["rtol"]
    )


def test_reference_bottom_right_cpu():
    inputs = _inputs(2, 6, heads=(1, 1), device="cpu")
    q, k, v = (t.double().requires_grad_() for t in inputs[:3])
    out, lse = gen_joint_attention_fp64(q, k, v, *inputs[3:], causal=True, return_lse=True)
    expected = (q[0] @ k[:5, 0].T * 128**-0.5).softmax(dim=-1) @ v[:5, 0]
    torch.testing.assert_close(out[0], expected)
    assert not lse.requires_grad
    assert all(torch.isfinite(grad).all() for grad in torch.autograd.grad(out.sum(), (q, k, v)))


@pytest.mark.parametrize(
    "cu_q,cu_k",
    [
        ([1, 4], [0, 6]),
        ([0, 3], [0, 6]),
        ([0, 4], [0, 5]),
        ([0, 3, 2, 4], [0, 2, 4, 6]),
        ([0, 0, 4], [0, 2, 6]),
        ([0, 2, 4], [0, 0, 6]),
        ([0, 4], [0, 1, 6]),
        ([0], [0, 6]),
        ([0, 3, 4], [0, 2, 6]),
        ([[0, 4]], [0, 6]),
    ],
)
def test_invalid_offsets_cpu(cu_q, cu_k):
    inputs = _inputs(4, 6, device="cpu")
    with pytest.raises(ValueError):
        validate_gen_joint_attention(
            *inputs[:3],
            torch.tensor(cu_q, dtype=torch.int32),
            torch.tensor(cu_k, dtype=torch.int32),
            None,
        )


def test_invalid_dtype_offsets_and_cpu_dispatch():
    inputs = _inputs(4, 6, device="cpu")
    with pytest.raises(ValueError, match="1-D int32"):
        validate_gen_joint_attention(*inputs[:4], inputs.cu_seqlens_k.long(), None)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        gen_joint_attention(*inputs)
    with pytest.raises(RuntimeError, match="No functional backend"):
        kernel_registry.get_op("gen_joint_attention", "cpu")


def test_pack_and_unpad_cpu():
    q, k, v, *_ = _inputs(3, 6, device="cpu")
    branches = [(k[:3], v[:3], q, k[3:], v[3:]), (None, None, q, k[:3], v[:3])]
    packed = pack_bagel_joint_branches(branches)
    assert packed.cu_seqlens_q.tolist() == [0, 3, 6]
    assert packed.cu_seqlens_k.tolist() == [0, 6, 9]
    keep = torch.tensor([[True] * 6, [False] * 3 + [True] * 3])
    padded = unpad_bagel_joint_attention(
        torch.stack((q, q)).transpose(1, 2),
        torch.stack((k, torch.cat((k[3:], k[:3])))).transpose(1, 2),
        torch.stack((v, torch.cat((v[3:], v[:3])))).transpose(1, 2),
        keep,
    )
    for actual, expected in zip(padded[:3], packed[:3], strict=True):
        _check_bits(actual, expected)
    keep[0, 1] = False
    with pytest.raises(ValueError, match="contiguous"):
        unpad_bagel_joint_attention(
            torch.stack((q, q)).transpose(1, 2),
            torch.stack((k, k)).transpose(1, 2),
            torch.stack((v, v)).transpose(1, 2),
            keep,
        )


def test_fa4_missing_controls_cpu(monkeypatch):
    _load_fa4_varlen.cache_clear()
    fake = SimpleNamespace(flash_attn_varlen_func=lambda q, k, v, **kwargs: None)
    monkeypatch.setattr(
        "rl_engine.backends.cuda.attention.gen_joint_attention.importlib.import_module",
        lambda name: fake,
    )
    with pytest.raises(RuntimeError, match="missing varlen controls"):
        _load_fa4_varlen()


@_SM80
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads", [(28, 4), (14, 2), (7, 1), (6, 2)])
def test_ws1_accuracy(backend, causal, heads):
    inputs = _inputs(9, 41, heads)
    dy = _dy(inputs.q, inputs.q.size(0))
    scale = 0.1 if heads == (6, 2) else None
    actual = _run(inputs, backend, causal=causal, grad_out=dy, softmax_scale=scale)
    leaves = tuple(t.double().requires_grad_() for t in inputs[:3])
    out, lse = gen_joint_attention_fp64(
        *leaves, *inputs[3:], causal=causal, return_lse=True, softmax_scale=scale
    )
    for candidate, gold in zip(actual[:2], (out, lse), strict=True):
        _check_accuracy(candidate, gold, "forward_accuracy")
    grads = torch.autograd.grad(out, leaves, dy.double())
    for candidate, gold in zip(actual[2:], grads, strict=True):
        _check_accuracy(candidate, gold, "gradient_accuracy")
    if causal:
        top_left_first = inputs.v[0].repeat_interleave(heads[0] // heads[1], dim=0)
        assert (actual[0][0] - top_left_first).abs().max() > 1.0


@_SM80
@pytest.mark.parametrize(
    "backend,sq",
    [(_TRITON, 257), pytest.param(_CUDA_REF, 257, marks=_SM90)]
    + [pytest.param(_FA4, sq, marks=_SM90) for sq in (1026, 4098)],
)
def test_cfg_branch_and_reordering(backend, sq):
    prompts = [128, 32, 0]
    branches = []
    for index, prompt in enumerate(prompts):
        q, k, v, *_ = _inputs(sq, sq + prompt, seed=79 + index)
        branches.append((k[:prompt], v[:prompt], q, k[prompt:], v[prompt:]))
    packed = pack_bagel_joint_branches(branches)
    dy = _dy(packed.q, packed.q.size(0)).split(sq)
    expected = [
        _run(pack_bagel_joint_branches([branch]), backend, grad_out=dy[index])
        for index, branch in enumerate(branches)
    ]
    for order in [(0, 1, 2), (2, 0, 1)]:
        values = _run(
            pack_bagel_joint_branches([branches[i] for i in order]),
            backend,
            grad_out=torch.cat([dy[i] for i in order]),
        )
        for tensor_index, tensor in enumerate(values):
            dim = 1 if tensor_index == 1 else 0
            parts = tensor.split([sq if tensor_index < 3 else sq + prompts[i] for i in order], dim)
            for index, part in zip(order, parts, strict=True):
                _check_bits(part, expected[index][tensor_index])


@_SM80
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "length,cuts", [(257, [1, 129]), (769, [225, 542]), (1025, [333, 687]), (2051, [682, 1413])]
)
def test_causal_cached_prefill(backend, length, cuts):
    inputs = _inputs(length, length)
    expected = _run(inputs, backend, causal=True)
    branches = []
    for start, end in zip([0, *cuts], [*cuts, length], strict=True):
        branches.append(
            (
                inputs.k[:start],
                inputs.v[:start],
                inputs.q[start:end],
                inputs.k[start:end],
                inputs.v[start:end],
            )
        )
    chunks = [_run(pack_bagel_joint_branches([b]), backend, causal=True) for b in branches]
    packed = _run(pack_bagel_joint_branches(branches), backend, causal=True)
    for dim, (full, batched, singles) in enumerate(
        zip(expected, packed, zip(*chunks, strict=True), strict=True)
    ):
        _check_bits(batched, full)
        _check_bits(torch.cat(singles, dim=dim), full)


@_SM80
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("left_pad", [False, True])
def test_strip_key_padding(backend, left_pad):
    a, b = _inputs(17, 33), _inputs(17, 21, seed=7)
    pad = (12, 0) if left_pad else (0, 12)
    q = torch.stack((a.q, b.q)).transpose(1, 2)
    kv = [
        torch.stack((x, torch.nn.functional.pad(y, (0, 0, 0, 0, *pad)))).transpose(1, 2)
        for x, y in [(a.k, b.k), (a.v, b.v)]
    ]
    keep = torch.ones((2, 33), device=q.device, dtype=torch.bool)
    keep[1, :12] = not left_pad
    keep[1, -12:] = left_pad
    packed = unpad_bagel_joint_attention(q, *kv, keep)
    dy = _dy(packed.q, packed.q.size(0))
    actual = _run(packed, backend, causal=True, grad_out=dy)
    singles = [
        _run(inputs, backend, causal=True, grad_out=grad)
        for inputs, grad in zip((a, b), dy.chunk(2), strict=True)
    ]
    for index, (candidate, pieces) in enumerate(
        zip(actual, zip(*singles, strict=True), strict=True)
    ):
        _check_bits(candidate, torch.cat(pieces, dim=1 if index == 1 else 0))


@_SM80
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("degree", [2, 4])
def test_local_head_shards(backend, degree):
    inputs = _inputs(137, 257)
    dy = _dy(inputs.q, inputs.q.size(0))
    expected = _run(inputs, backend, causal=True, grad_out=dy)
    shards = [
        _run(JointAttentionInputs(q, k, v, *inputs[3:]), backend, causal=True, grad_out=g)
        for q, k, v, g in zip(*(t.chunk(degree, dim=1) for t in (*inputs[:3], dy)), strict=True)
    ]
    for index, (gold, pieces) in enumerate(zip(expected, zip(*shards, strict=True), strict=True)):
        _check_bits(torch.cat(pieces, dim=0 if index == 1 else 1), gold)


@_SM80
@pytest.mark.parametrize("backend", _BACKENDS)
def test_provenance_autocast_and_telemetry(backend, monkeypatch):
    if backend == _TRITON:
        monkeypatch.setattr(deterministic_attn, "_C", None)
    reset_backward_runtime()
    inputs = _inputs(5, 12)
    q = inputs.q.detach().requires_grad_()
    with torch.autocast("cuda", dtype=torch.float16):
        out, lse, provenance = GenJointAttentionOp().forward_with_provenance(
            q, *inputs[1:], **_kwargs(backend)
        )
        assert snapshot_backward_runtime() == {}
        assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
        assert not lse.requires_grad
        (dq,) = torch.autograd.grad(out, (q,), _dy(q, q.size(0)), retain_graph=True)
        (second,) = torch.autograd.grad(out, (q,), _dy(q, q.size(0)))
    _check_bits(dq, second)
    assert provenance == {
        "backend": backend,
        "uses_fastmath": backend == _FA4,
        "fastmath_ops": ("exp2", "rcp_approx", "log2") if backend == _FA4 else (),
        "split_kv": False,
        "deterministic_backward": True,
    }
    event = snapshot_backward_runtime()["gen_joint_attention"]
    assert event["impl"] == backend
    assert event["family"] == ("triton" if backend == _TRITON else "cuda")
    assert event["execution_count"] == 2
    reset_backward_runtime()


@_SM80
def test_auto_selection_and_hopper_guard():
    inputs = _inputs(5, 12)
    # Exercise device-resident offsets as well as the host offsets used by the adapters.
    inputs = JointAttentionInputs(*inputs[:3], *(s.cuda() for s in inputs[3:]))
    _, _, provenance = GenJointAttentionOp().forward_with_provenance(*inputs)
    assert provenance["backend"] == (_CUDA_REF if _CC == 9 else _TRITON)
    guard = GenJointAttentionSm90Op()
    with pytest.raises(RuntimeError, match="Hopper"):
        guard(*inputs, backend=_TRITON)
    if _CC != 9:
        with pytest.raises(RuntimeError, match="Hopper"):
            guard(*inputs)
        for backend in (_CUDA_REF, _FA4):
            with pytest.raises(RuntimeError, match="Hopper"):
                gen_joint_attention(*inputs, **_kwargs(backend))
    else:
        assert guard(*inputs).dtype == torch.bfloat16


@_SM90
def test_missing_cuda_symbols(monkeypatch):
    monkeypatch.setattr(deterministic_attn, "_C", SimpleNamespace())
    with pytest.raises(RuntimeError, match="unavailable"):
        gen_joint_attention(*_inputs(5, 12))


@_SM80
@pytest.mark.parametrize("causal", [False, True])
def test_fail_closed(causal, monkeypatch):
    inputs = _inputs(5, 12)
    for kws, message in [
        ({"num_splits": 2}, "num_splits"),
        ({"backend": "bad"}, "unknown"),
        ({"backend": _FA4}, "allow_fa4_fastmath"),
        *[
            ({"softmax_scale": value}, "softmax_scale")
            for value in [0.0, -1.0, float("nan"), float("inf")]
        ],
    ]:
        with pytest.raises(ValueError, match=message):
            gen_joint_attention(*inputs, causal=causal, **kws)
    for new_q, message in [
        (inputs.q.float(), "BF16"),
        (inputs.q[..., :64], "D=128"),
        (inputs.q[:, :5], "divisible"),
        (inputs.q[:, :0], "positive"),
        (inputs.q[0], "shape"),
    ]:
        with pytest.raises(ValueError, match=message):
            gen_joint_attention(new_q, *inputs[1:], causal=causal)
    with pytest.raises(ValueError, match="Skv >= Sq"):
        gen_joint_attention(*_inputs(8, 7), causal=causal)
    for bad_flag in ("False", "True", 1, 0):
        with pytest.raises(TypeError, match="allow_fa4_fastmath must be a bool"):
            gen_joint_attention(*inputs, causal=causal, backend=_FA4, allow_fa4_fastmath=bad_flag)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    with pytest.raises(RuntimeError, match="SM80"):
        gen_joint_attention(*inputs, causal=causal)


@_SM90
def test_cuda_ref_backward_rejects_skv_exceeding_grid_y_limit(monkeypatch):
    from rl_engine.backends.cuda.attention import gen_joint_attention as cuda_attn

    inputs = _inputs(5, 12)
    monkeypatch.setattr(cuda_attn, "_CUDA_REF_MAX_BWD_SKV", 8)
    # Forward-only remains allowed; training path fails closed with a clear limit error.
    with torch.no_grad():
        out = gen_joint_attention(*inputs, backend=_CUDA_REF)
        assert out.shape == inputs.q.shape
    q_grad = inputs.q.detach().clone().requires_grad_()
    with pytest.raises(ValueError, match="backward supports branch Skv <="):
        gen_joint_attention(q_grad, *inputs[1:], backend=_CUDA_REF)


@_SM80
@pytest.mark.parametrize("backend", [_TRITON, pytest.param(_CUDA_REF, marks=_SM90)])
def test_materializing_backends_reject_hq_exceeding_grid_z_limit(backend, monkeypatch):
    from rl_engine.backends.cuda.attention import gen_joint_attention as cuda_attn

    monkeypatch.setattr(cuda_attn, "_MATERIALIZING_MAX_HQ", 4)
    at_limit = _inputs(4, 8, heads=(4, 2))
    out = gen_joint_attention(*at_limit, backend=backend)
    assert out.shape == at_limit.q.shape
    over_limit = _inputs(4, 8, heads=(6, 2))
    with pytest.raises(ValueError, match="supports Hq <="):
        gen_joint_attention(*over_limit, backend=backend)


@pytest.mark.skipif(not _CUDA or torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_cuda_device_guard():
    with torch.cuda.device(1):
        inputs = _inputs(5, 12, device="cuda:0")
        _run(inputs, _TRITON, grad_out=_dy(inputs.q, inputs.q.size(0)))
        assert torch.cuda.current_device() == 1
