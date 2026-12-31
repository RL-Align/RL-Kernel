# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import argparse
import importlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.ffn import MotSwiGLUMLPCudaOp
from rl_engine.backends.cuda.ffn.mot_swiglu_mlp import mot_swiglu_mlp_backend
from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.mot_swiglu_mlp import (
    BAGEL_HIDDEN_SIZE,
    BAGEL_INTERMEDIATE_SIZE,
    validate_mot_swiglu_mlp_inputs,
)
from rl_engine.ops.ffn import MotRoutes, mot_swiglu_mlp
from rl_engine.reference.ffn import mot_swiglu_mlp_fp64
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.validation.operators.operator_specs import make_candidate, make_operator_case

BF16 = torch.bfloat16
H = BAGEL_HIDDEN_SIZE
CUDA_BF16 = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8,
    reason="requires NVIDIA CUDA SM80+",
)
HOPPER = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 9,
    reason="requires NVIDIA Hopper",
)
PROFILE = Path(__file__).resolve().parents[3] / "rl_engine/contracts/profiles/precision/ws1.json"


def _sample(shape, generator, scale=1.0):
    return (
        torch.randn(shape, device=generator.device, generator=generator, dtype=torch.float32)
        .mul_(scale)
        .to(BF16)
    )


def _weights(hidden, intermediate, generator):
    return (
        _sample((2 * intermediate, hidden), generator, hidden**-0.5),
        _sample((hidden, intermediate), generator, intermediate**-0.5),
        _sample((2 * intermediate, hidden), generator, hidden**-0.5),
        _sample((hidden, intermediate), generator, intermediate**-0.5),
    )


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    word_dtype = {torch.bfloat16: torch.uint16, torch.float32: torch.uint32}[actual.dtype]
    lhs = actual.contiguous().view(word_dtype)
    rhs = expected.contiguous().view(word_dtype)
    differing = (lhs != rhs).sum().item()
    assert differing == 0, f"{differing}/{lhs.numel()} differing {word_dtype} words"


def _validate(operands, tokens):
    rows = torch.arange(len(operands[0]), device=operands[0].device)
    return validate_mot_swiglu_mlp_inputs(*operands, rows[:tokens].int(), rows[tokens:])


@pytest.fixture
def small_operands():
    generator = torch.Generator().manual_seed(435)
    return (_sample((3, 4), generator), *_weights(4, 3, generator))


def test_contract_normalizes_unsorted_mixed_indices(small_operands):
    und = torch.tensor([2, 0], dtype=torch.int32)
    gen = torch.tensor([1], dtype=torch.int64)
    und64, gen64 = validate_mot_swiglu_mlp_inputs(*small_operands, und, gen)
    assert und64.dtype == gen64.dtype == torch.int64
    assert und64.tolist() == [2, 0]
    assert gen64.tolist() == [1]


def test_prevalidated_routes_snapshot_and_reuse(small_operands, monkeypatch):
    with torch.inference_mode():
        und = torch.tensor([2, 0], dtype=torch.int32)
        gen = torch.tensor([1])
        routes = MotRoutes(und, gen)
        expected = mot_swiglu_mlp_fp64(*small_operands, und, gen)
        und.zero_()
        gen.zero_()

    def unexpected_validation(*args, **kwargs):
        pytest.fail("reusing routes must not repeat partition validation")

    monkeypatch.setattr(
        "rl_engine.contracts.operators.mot_routes._validate_partition", unexpected_validation
    )
    for _ in range(2):
        actual = mot_swiglu_mlp_fp64(*small_operands, routes=routes)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rows, _ = routes.indices_for(small_operands[0])
    rows.zero_()
    with pytest.raises(ValueError, match="modified in place"):
        mot_swiglu_mlp_fp64(*small_operands, routes=routes)


def test_prevalidated_routes_reject_invalid_or_ambiguous_inputs(small_operands):
    und, gen = torch.tensor([0]), torch.tensor([2, 1])
    with pytest.raises(ValueError, match="disjoint partition"):
        MotRoutes(und, torch.tensor([0, 2]))
    routes = MotRoutes(und, gen)
    with pytest.raises(ValueError, match="either"):
        validate_mot_swiglu_mlp_inputs(*small_operands, und, gen, routes=routes)
    with pytest.raises(ValueError, match="both"):
        validate_mot_swiglu_mlp_inputs(*small_operands, und)
    for x in (small_operands[0][:2], small_operands[0].to("meta")):
        with pytest.raises(ValueError, match="device and token count"):
            routes.indices_for(x)


@pytest.mark.parametrize("arg", range(5))
def test_contract_rejects_bad_operand_rank_and_dtype(small_operands, arg):
    operands = list(small_operands)
    operands[arg] = operands[arg].unsqueeze(0)
    with pytest.raises(ValueError, match="2-D"):
        _validate(operands, 1)
    operands[arg] = small_operands[arg].float()
    with pytest.raises(TypeError, match="bfloat16"):
        _validate(operands, 1)


@pytest.mark.parametrize(
    "shapes",
    [
        ((5, 4), (4, 3), (5, 4), (4, 3)),
        ((6, 4), (4, 3), (8, 4), (4, 3)),
        ((6, 4), (4, 3), (6, 4), (4, 2)),
        ((6, 5), (4, 3), (6, 5), (4, 3)),
        ((6, 4), (5, 3), (6, 4), (5, 3)),
        ((6, 4), (4, 2), (6, 4), (4, 2)),
        ((0, 4), (4, 0), (0, 4), (4, 0)),
    ],
)
def test_contract_rejects_bad_weight_shapes(small_operands, shapes):
    operands = (small_operands[0], *(torch.empty(shape, dtype=BF16) for shape in shapes))
    with pytest.raises(ValueError, match="shape|positive|even"):
        _validate(operands, 1)


@pytest.mark.parametrize(
    ("und", "gen", "error", "match"),
    [
        ([[0]], [1, 2], ValueError, "1-D"),
        ([0.0], [1, 2], TypeError, "int32 or torch.int64"),
        ([0], [1], ValueError, "cover every token"),
        ([-1], [1, 2], ValueError, "disjoint partition"),
        ([3], [1, 2], ValueError, "disjoint partition"),
        ([0, 0], [2], ValueError, "disjoint partition"),
        ([0, 1], [1], ValueError, "disjoint partition"),
    ],
)
def test_contract_rejects_invalid_partition(small_operands, und, gen, error, match):
    with pytest.raises(error, match=match):
        validate_mot_swiglu_mlp_inputs(*small_operands, torch.tensor(und), torch.tensor(gen))


@pytest.mark.parametrize("arg", [1, 6])
def test_contract_rejects_device_mismatch(small_operands, arg):
    operands = [*small_operands, torch.tensor([0]), torch.tensor([2, 1])]
    operands[arg] = torch.empty_like(operands[arg], device="meta")
    with pytest.raises(ValueError, match="must be on cpu"):
        validate_mot_swiglu_mlp_inputs(*operands)


def test_public_cuda_operator_and_registry_reject_cpu(small_operands):
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        mot_swiglu_mlp(*small_operands, torch.tensor([0]), torch.tensor([1, 2]))
    with pytest.raises(RuntimeError, match="No functional backend.*mot_swiglu_mlp"):
        KernelRegistry().get_op("mot_swiglu_mlp", "cpu")


def test_split_k_guard_refuses_to_run_if_permission_stays_enabled(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    mlp = importlib.import_module("rl_engine.backends.cuda.ffn.mot_swiglu_mlp")
    monkeypatch.setattr(mlp.gemm, "DetGemmOp", object)
    monkeypatch.setattr(
        torch.backends.cuda,
        "matmul",
        SimpleNamespace(allow_bf16_reduced_precision_reduction_split_k=True),
    )
    with pytest.raises(RuntimeError, match="requires BF16 Split-K disabled"):
        mlp._prepare_gemm("cublaslt_nosplitk", torch.device("cuda:0"))


def test_fp64_reference_forward_and_vjp():
    x = torch.tensor([[2.0], [-1.0], [3.0]], dtype=torch.float64, requires_grad=True)
    weights = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in ([[0.5], [2.0]], [[3.0]], [[-1.0], [0.5]], [[-2.0]])
    )
    und = torch.tensor([2, 0], dtype=torch.int32)
    gen = torch.tensor([1], dtype=torch.int64)
    y = mot_swiglu_mlp_fp64(x, *weights, und, gen)

    und_x = x[[2, 0]]
    und_gate = und_x / 2
    expected = torch.empty_like(x)
    expected[[2, 0]] = 6 * und_x * und_gate * und_gate.sigmoid()
    expected[1] = x[1].square() * (-x[1]).sigmoid()
    torch.testing.assert_close(y, expected, atol=1e-14, rtol=1e-14)
    assert torch.autograd.gradcheck(
        lambda *operands: mot_swiglu_mlp_fp64(*operands, und, gen), (x, *weights)
    )


def test_fp64_reference_empty_expert_gradients(small_operands):
    x, *weights = (tensor.double().requires_grad_() for tensor in small_operands)
    y = mot_swiglu_mlp_fp64(x, *weights, torch.arange(3), torch.empty(0, dtype=torch.int64))
    for grad, weight in zip(torch.autograd.grad(y.sum(), weights)[2:], weights[2:], strict=True):
        torch.testing.assert_close(grad, torch.zeros_like(weight), atol=0, rtol=0)


@pytest.mark.parametrize(
    ("und", "gen", "error", "match"),
    [
        ([0], [1], ValueError, "cover every token"),
        ([0, 0], [2], ValueError, "disjoint partition"),
        ([0, 1], [1], ValueError, "disjoint partition"),
        ([0.75], [1, 2], TypeError, "int32 or torch.int64"),
    ],
)
def test_fp64_reference_rejects_invalid_routing(small_operands, und, gen, error, match):
    x, *weights = (tensor.double() for tensor in small_operands)
    with pytest.raises(error, match=match):
        mot_swiglu_mlp_fp64(x, *weights, torch.tensor(und), torch.tensor(gen))


def test_operator_validation_entry():
    args = argparse.Namespace(
        op="mot_swiglu_mlp",
        candidate="pytorch",
        arch_key=None,
        hidden_size=4,
        intermediate_size=3,
    )
    case = make_operator_case(args, BF16, torch.device("cpu"))
    assert case.name.endswith("32x4x3")
    assert case.op_class == "reduction"
    assert case.gold_fn(**case.inputs).dtype == torch.float64
    assert make_candidate(args).fn(**case.inputs).dtype == BF16


@pytest.mark.cuda_only
@CUDA_BF16
def test_swiglu_single_cast_operation_order_and_double_rounding():
    gate = torch.tensor([[0.78515625, 0.5, -15.0]], dtype=BF16, device="cuda")
    up = torch.tensor([[1.7421875, 0.75, 1.3671875]], dtype=BF16, device="cuda")
    packed = torch.cat((gate, up), dim=-1)
    explicit = ((gate.float() * (1.0 / (1.0 + (-gate.float()).exp()))) * up.float()).to(BF16)
    expected = torch.tensor(
        [[0.9375, 0.2333984375, -6.258487701416016e-06]], dtype=BF16, device="cuda"
    )
    if mot_swiglu_mlp_backend() != "triton":
        _assert_same_bits(_C.swiglu_packed_forward(packed), explicit)
    _assert_same_bits(explicit, expected)
    assert (F.silu(gate.float()) * up.float()).to(BF16)[0, 0].item() == 0.94140625
    assert (F.silu(gate) * up)[0, 1].item() == 0.232421875

    # The first input column supplies the three gate/up pairs, and identity down
    # weights expose the actual activation through the public operator.
    x = torch.tensor([[1.0, 0.0, 0.0]], dtype=BF16, device="cuda")
    gate_up = torch.cat((packed.t(), torch.zeros((6, 2), dtype=BF16, device="cuda")), dim=1)
    down = torch.eye(3, dtype=BF16, device="cuda")
    und = torch.tensor([0], device="cuda")
    gen = und[:0]
    op = KernelRegistry().get_op("mot_swiglu_mlp", x.device)
    assert isinstance(op, MotSwiGLUMLPCudaOp)
    _assert_same_bits(op(x, gate_up, down, gate_up, down, und, gen), expected)


@pytest.mark.cuda_only
@CUDA_BF16
def test_prevalidated_routes_preserve_output_and_all_gradients(small_operands):
    operands = tuple(t.cuda().requires_grad_() for t in small_operands)
    und = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    gen = torch.tensor([1], device="cuda")
    routes = MotRoutes(und, gen)
    expected = mot_swiglu_mlp(*operands, und, gen)
    dy = torch.ones_like(expected)
    expected_grads = torch.autograd.grad(expected, operands, dy)
    for _ in range(2):
        y = mot_swiglu_mlp(*operands, routes=routes)
        _assert_same_bits(y, expected)
        for actual, ref in zip(torch.autograd.grad(y, operands, dy), expected_grads, strict=True):
            _assert_same_bits(actual, ref)


@pytest.mark.cuda_only
@HOPPER
@pytest.mark.parametrize("rows,width", [(0, 7), (5, 257)])
def test_packed_backward_matches_separate_outputs_bitwise(rows, width):
    if mot_swiglu_mlp_backend() == "triton":
        pytest.skip("comparison requires the compiled CUDA extension")
    mlp = importlib.import_module("rl_engine.backends.cuda.ffn.mot_swiglu_mlp")
    rng = torch.Generator(device="cuda").manual_seed(943)
    gate_up = _sample((rows, width * 2), rng)
    dy = _sample((rows, width), rng)
    expected = torch.cat(_C.swiglu_packed_backward(dy, gate_up), dim=1)
    actual = mlp._swiglu_packed_backward(dy, gate_up, mot_swiglu_mlp_backend())
    assert actual.is_contiguous()
    _assert_same_bits(actual, expected)
    if mlp._TRITON_AVAILABLE:
        _assert_same_bits(mlp._swiglu_packed_backward(dy, gate_up, "triton"), expected)


@pytest.fixture(scope="module")
def bagel_weights():
    generator = torch.Generator(device="cuda").manual_seed(435)
    return _weights(H, BAGEL_INTERMEDIATE_SIZE, generator)


@pytest.mark.cuda_only
@pytest.mark.ws1
@CUDA_BF16
@pytest.mark.parametrize("t_und", [0, 19], ids=["single-expert", "mixed"])
def test_bagel_fp64_accuracy(bagel_weights, t_und):
    tokens = t_und + 1024
    generator = torch.Generator(device="cuda").manual_seed(435)
    x = _sample((tokens, H), generator)
    g = torch.randn(x.shape, device=x.device, generator=generator, dtype=torch.float32)
    dy = (g.float() / tokens).to(BF16)
    rows = torch.randperm(tokens, device=x.device, generator=generator)
    indices = rows[:t_und], rows[t_und:]
    values = (x, *bagel_weights)
    candidate = tuple(value.detach().requires_grad_() for value in values)
    reference = tuple(value.double().requires_grad_() for value in values)
    actual = mot_swiglu_mlp(*candidate, *indices)
    expected = mot_swiglu_mlp_fp64(*reference, *indices)
    profile = json.loads(PROFILE.read_text())
    assert profile["version"] == "ws1-c1-v2"

    def compare(label, actual, expected, judgment):
        tolerance = profile["judgments"][judgment]["by_op_class"]["reduction"]["bfloat16"]
        max_abs = 0.0
        for lhs, rhs in zip(actual.split(512), expected.split(512), strict=True):
            lhs = lhs.double()
            torch.testing.assert_close(
                lhs, rhs, atol=tolerance["atol"], rtol=tolerance["rtol"], msg=label
            )
            max_abs = max(max_abs, (lhs - rhs).abs().max().item())
        print(f"T_loss={tokens} {label}: 0/{actual.numel()} outside, max_abs={max_abs:.8g}")

    compare("y", actual.detach(), expected.detach(), "forward_accuracy")
    actual_grads = torch.autograd.grad(actual, candidate, dy)
    expected_grads = torch.autograd.grad(expected, reference, dy.double())
    for label, lhs, rhs in zip(
        ("dx", "und gate/up", "und down", "gen gate/up", "gen down"),
        actual_grads,
        expected_grads,
        strict=True,
    ):
        if label.endswith("gate/up"):
            for block, lhs_part, rhs_part in zip(
                ("gate", "up"), lhs.chunk(2), rhs.chunk(2), strict=True
            ):
                compare(f"{label.split()[0]} {block}", lhs_part, rhs_part, "gradient_accuracy")
        else:
            compare(label, lhs, rhs, "gradient_accuracy")


def _forward_dx(x, weights, indices, dy):
    x = x.detach().requires_grad_()
    y = mot_swiglu_mlp(x, *weights, *indices)
    return y.detach(), torch.autograd.grad(y, x, dy)[0]


@pytest.mark.cuda_only
@pytest.mark.ws1
@CUDA_BF16
def test_bagel_batch_and_packing_invariance(bagel_weights):
    generator = torch.Generator(device="cuda").manual_seed(435)
    x, dy = (_sample((1024, H), generator) for _ in range(2))
    rows = torch.arange(len(x), device=x.device)
    # For rowwise parity the compared rows must receive the same upstream BF16 bits.
    dy = (dy.float() / len(x)).to(BF16)
    expected = _forward_dx(x[:2], bagel_weights, (rows[:0], rows[:2]), dy[:2])
    for tokens in (17, 1024):
        for perm in (rows[:tokens], torch.randperm(tokens, device=x.device, generator=generator)):
            unpack = perm.argsort()
            actual = _forward_dx(x[perm], bagel_weights, (rows[:0], rows[:tokens]), dy[perm])
            routed = _forward_dx(x[:tokens], bagel_weights, (rows[:0], perm), dy[:tokens])
            for lhs, reordered, rhs in zip(actual, routed, expected, strict=True):
                _assert_same_bits(lhs[unpack[:2]], rhs)
                _assert_same_bits(reordered[:2], rhs)


@pytest.mark.cuda_only
@pytest.mark.ws1
@CUDA_BF16
@pytest.mark.parametrize("vary_und", [True, False], ids=["fixed-gen", "fixed-und"])
def test_bagel_modality_mix_invariance(bagel_weights, vary_und):
    generator = torch.Generator(device="cuda").manual_seed(435)
    counts = (0, 2, 19, 128) if vary_und else (0, 16, 256, 1024)
    fixed_rows = 16 if vary_und else 2
    x = _sample((fixed_rows + counts[-1], H), generator)
    dy = (_sample(x.shape, generator).float() / len(x)).to(BF16)
    expected = None
    for other_rows in counts:
        tokens = fixed_rows + other_rows
        perm = torch.randperm(tokens, device=x.device, generator=generator)
        fixed, other = perm.argsort().split((fixed_rows, other_rows))
        indices = (other, fixed) if vary_und else (fixed, other)
        y, dx = _forward_dx(x[perm], bagel_weights, indices, dy[perm])
        actual = y[fixed], dx[fixed]
        if expected is None:
            expected = actual
        else:
            for lhs, rhs in zip(actual, expected, strict=True):
                _assert_same_bits(lhs, rhs)


@pytest.mark.cuda_only
@pytest.mark.ws1
@CUDA_BF16
def test_bagel_frozen_und_and_int32_parity(bagel_weights):
    generator = torch.Generator(device="cuda").manual_seed(435)
    x = _sample((18, H), generator).requires_grad_()
    dy = (_sample(x.shape, generator).float() / len(x)).to(BF16)
    rows = torch.randperm(len(x), device=x.device, generator=generator)
    und, gen = rows.split((2, 16))
    trainable = tuple(weight.detach().requires_grad_() for weight in bagel_weights)
    full = mot_swiglu_mlp(x, *trainable, und, gen)
    full_grads = torch.autograd.grad(full, (x, *trainable), dy)

    frozen = (*bagel_weights[:2], *trainable[2:])
    y = mot_swiglu_mlp(x, *frozen, und, gen)
    frozen_grads = torch.autograd.grad(y, (x, *frozen[2:]), dy)
    _assert_same_bits(y, full)
    _assert_same_bits(frozen_grads[0][und], full_grads[0][und])
    for lhs, rhs in zip(frozen_grads, (full_grads[0], *full_grads[3:]), strict=True):
        _assert_same_bits(lhs, rhs)

    int32 = mot_swiglu_mlp(x, *trainable, und.int(), gen.int())
    _assert_same_bits(int32, full)
    int32_grads = torch.autograd.grad(int32, (x, *trainable), dy)
    for lhs, rhs in zip(int32_grads, full_grads, strict=True):
        _assert_same_bits(lhs, rhs)


@pytest.mark.cuda_only
@CUDA_BF16
@pytest.mark.parametrize("t_und,t_gen", [(0, 3), (3, 0), (0, 0)])
def test_empty_experts_and_noncontiguous_operands(t_und, t_gen):
    generator = torch.Generator(device="cuda").manual_seed(435)
    x = _sample((4, t_und + t_gen), generator).t().requires_grad_()
    weights = tuple(
        weight.t().contiguous().t().requires_grad_() for weight in _weights(4, 3, generator)
    )
    indices = torch.arange(len(x), device=x.device).split((t_und, t_gen))
    y = mot_swiglu_mlp(x, *weights, *indices)
    dy = _sample((4, len(x)), generator).t()
    grads = torch.autograd.grad(y, (x, *weights), dy)
    assert y.shape == x.shape
    assert grads[0].shape == x.shape
    for tokens, gate_up, down in ((t_und, grads[1], grads[2]), (t_gen, grads[3], grads[4])):
        if tokens == 0:
            _assert_same_bits(gate_up, torch.zeros_like(gate_up))
            _assert_same_bits(down, torch.zeros_like(down))


@pytest.mark.cuda_only
@HOPPER
@pytest.mark.parametrize(
    "symbol",
    [
        "det_gemm_fwd",
        "det_gemm_fwd_rhs_transposed",
        "det_gemm_db_transposed",
        "swiglu_packed_forward",
        "swiglu_packed_backward_concat",
    ],
)
def test_missing_extension_symbol_fails_closed(small_operands, monkeypatch, symbol):
    if mot_swiglu_mlp_backend() == "triton":
        pytest.skip("extension symbol check applies to SM90 backends")
    operands = tuple(tensor.cuda() for tensor in small_operands)
    und, gen = torch.arange(3, device="cuda").split((1, 2))
    monkeypatch.delattr(_C, symbol)
    with pytest.raises(RuntimeError, match=symbol):
        mot_swiglu_mlp(*operands, und, gen)


@pytest.mark.cuda_only
@CUDA_BF16
def test_backend_switch_between_forward_and_backward_fails_closed(small_operands, monkeypatch):
    operands = [tensor.cuda().requires_grad_() for tensor in small_operands]
    und, gen = torch.arange(3, device="cuda").split((1, 2))
    y = mot_swiglu_mlp(*operands, und, gen)
    active = mot_swiglu_mlp_backend()
    if active == "triton":
        monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    else:
        monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
        monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="same GEMM backend|requires SM90"):
        y.sum().backward()


@pytest.mark.cuda_only
@CUDA_BF16
@pytest.mark.parametrize("requested", ["sm90", "cublaslt_nosplitk"])
def test_non_sm90_rejects_hopper_backends(small_operands, monkeypatch, requested):
    operands = tuple(tensor.cuda() for tensor in small_operands)
    und, gen = torch.arange(3, device="cuda").split((1, 2))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (8, 0))
    monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", requested)
    with pytest.raises(RuntimeError, match="requires SM90"):
        mot_swiglu_mlp(*operands, und, gen)


@pytest.mark.cuda_only
@CUDA_BF16
def test_explicit_triton_backend_and_shared_env_isolation(small_operands, monkeypatch):
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend
    from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime

    monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="RL_KERNEL_BAGEL_GEMM_BACKEND=triton"):
        mot_swiglu_mlp_backend()

    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    assert mot_swiglu_mlp_backend() == "triton"
    assert det_gemm_backend() in {"sm90", "cublaslt_nosplitk"}

    operands = tuple(tensor.cuda().requires_grad_() for tensor in small_operands)
    und, gen = torch.arange(3, device="cuda").split((1, 2))
    y = mot_swiglu_mlp(*operands, und, gen)
    dy = (torch.ones_like(y).float() / y.shape[0]).to(BF16)
    grads = torch.autograd.grad(y, operands, dy)
    snap = snapshot_backward_runtime()["mot_swiglu_mlp"]
    assert snap["family"] == "triton"
    assert snap["impl"] == "triton_mot_swiglu_mlp"
    assert "triton.swiglu_packed_backward" in snap["kernel_ids"]
    ref_ops = tuple(t.detach().double().requires_grad_() for t in operands)
    y_ref = mot_swiglu_mlp_fp64(*ref_ops, und, gen)
    ref_grads = torch.autograd.grad(y_ref, ref_ops, dy.double())
    torch.testing.assert_close(y.double(), y_ref, atol=5e-2, rtol=2e-2)
    for lhs, rhs in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(lhs.double(), rhs, atol=1e-1, rtol=2e-2)


@pytest.mark.cuda_only
@CUDA_BF16
def test_down_only_backward_telemetry_omits_unexecuted_swiglu(small_operands):
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )

    operands = [tensor.cuda().detach() for tensor in small_operands]
    operands[2] = operands[2].requires_grad_()
    und, gen = torch.arange(3, device="cuda").split((1, 2))
    y = mot_swiglu_mlp(*operands, und, gen)
    reset_backward_runtime()
    torch.autograd.grad(y, (operands[2],), torch.ones_like(y))
    snap = snapshot_backward_runtime()["mot_swiglu_mlp"]
    assert "swiglu" not in snap["kernel_id"]
    family = "triton" if mot_swiglu_mlp_backend() == "triton" else "cuda"
    assert snap["family"] == family
    assert snap["impl"] == f"{family}_mot_swiglu_mlp"


@pytest.mark.cuda_only
@CUDA_BF16
def test_sm90_candidate_rejects_non_sm90_and_triton(small_operands, monkeypatch):
    args = argparse.Namespace(op="mot_swiglu_mlp", candidate="cuda-sm90", arch_key="sm90")
    candidate = make_candidate(args)
    operands = tuple(tensor.cuda() for tensor in small_operands)
    und, gen = torch.arange(3, device="cuda").split((1, 2))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (8, 0))
    with pytest.raises(RuntimeError, match="requires an NVIDIA Hopper"):
        candidate.fn(*operands, und, gen)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (9, 0))
    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="refuses the Triton backend"):
        candidate.fn(*operands, und, gen)


@pytest.mark.cuda_only
@HOPPER
def test_cublaslt_split_k_is_disabled_on_first_gemm_in_fresh_process():
    if mot_swiglu_mlp_backend() != "cublaslt_nosplitk":
        pytest.skip("cold-start test applies to the cuBLASLt profile")
    if not hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction_split_k"):
        pytest.skip("PyTorch lacks Split-K controls")
    script = """
        import importlib
        import torch

        gemm = importlib.import_module("rl_engine.backends.cuda.gemm.det_gemm")
        mlp = importlib.import_module("rl_engine.backends.cuda.ffn.mot_swiglu_mlp")
        mm = mlp.gemm.det_gemm_linear
        matmul = torch.backends.cuda.matmul
        matmul.allow_bf16_reduced_precision_reduction = (False, True)
        assert not gemm._CUBLASLT_CONFIGURED
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is True

        calls = []
        def checked_mm(*args):
            assert gemm._CUBLASLT_CONFIGURED
            assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
            result = mm(*args)
            assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
            calls.append(result.shape)
            return result

        mlp.gemm.det_gemm_linear = checked_mm
        x = torch.ones((2, 4), dtype=torch.bfloat16, device="cuda", requires_grad=True)
        gate_up = torch.ones((8, 4), dtype=x.dtype, device=x.device)
        down = torch.eye(4, dtype=x.dtype, device=x.device)
        und = torch.arange(2, device=x.device, dtype=torch.int32)
        gen = und[:0]
        y = mlp.mot_swiglu_mlp(x, gate_up, down, gate_up, down, und, gen)
        assert calls == [torch.Size([2, 8]), torch.Size([2, 4])]
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
        y.sum().backward()
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
    """
    env = {
        **os.environ,
        "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk",
        "CUBLAS_WORKSPACE_CONFIG": ":16:8",
        "CUBLASLT_WORKSPACE_SIZE": "1",
    }
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr


@CUDA_BF16
def test_frozen_weights_skip_saving_unused_expert_activations():
    m, h, inter = 4096, 3584, 18944
    torch.manual_seed(435)
    x_frozen = torch.randn((m, h), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    x_train = x_frozen.detach().clone().requires_grad_(True)
    gu = (torch.randn((2 * inter, h), dtype=torch.float32, device="cuda") / (h**0.5)).to(
        torch.bfloat16
    )
    dn = (torch.randn((h, inter), dtype=torch.float32, device="cuda") / (inter**0.5)).to(
        torch.bfloat16
    )
    gu_train = gu.detach().clone().requires_grad_(True)
    dn_train = dn.detach().clone().requires_grad_(True)
    gen = torch.arange(m, device="cuda", dtype=torch.int64)
    und = gen[:0]
    dy = (torch.randn((m, h), dtype=torch.float32, device="cuda") / m).to(torch.bfloat16)

    saved_shapes: list[tuple[int, ...]] = []

    def pack_hook(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
        y_frozen = mot_swiglu_mlp(x_frozen, gu, dn, gu, dn, und, gen)
    (dx_frozen,) = torch.autograd.grad(y_frozen, (x_frozen,), grad_outputs=dy)

    assert (m, h) not in saved_shapes
    assert (m, inter) not in saved_shapes
    assert (m, 2 * inter) in saved_shapes

    y_train = mot_swiglu_mlp(x_train, gu, dn, gu_train, dn_train, und, gen)
    (dx_train,) = torch.autograd.grad(y_train, (x_train,), grad_outputs=dy)
    _assert_same_bits(dx_frozen, dx_train)


@pytest.mark.cuda_only
@CUDA_BF16
@pytest.mark.parametrize("intermediate", [2_097_120, 2_097_121])
def test_triton_wide_intermediate_exceeding_grid_y_limit(monkeypatch, intermediate):
    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    x = torch.zeros((1, 1), device="cuda", dtype=BF16)
    gate_up = x.new_zeros((2 * intermediate, 1))
    down = x.new_zeros((1, intermediate))
    rows = torch.arange(1, device=x.device)
    out = mot_swiglu_mlp(x, gate_up, down, gate_up, down, rows, rows[:0])
    _assert_same_bits(out, x)
