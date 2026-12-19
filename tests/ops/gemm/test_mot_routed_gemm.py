# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""WS1 acceptance for the strict BAGEL routed projection profiles."""

import json
import os
import subprocess
import sys
import textwrap
from argparse import Namespace
from importlib.resources import files

import pytest
import torch

from rl_engine.backends.cuda.gemm import bagel_strict_gemm as gemm
from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp
from rl_engine.backends.cuda.gemm.mot_routed_gemm import mot_routed_gemm_backend
from rl_engine.contracts.operators.mot_routed_gemm import validate_mot_routed_gemm
from rl_engine.ops.gemm import mot_routed_gemm
from rl_engine.reference.gemm import MotRoutedGemmReferenceOp, NativeMotRoutedGemmOp
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.validation.operators.operator_specs import make_candidate, make_operator_case

BF16 = torch.bfloat16
FLOAT_INPUTS = ("x", "und_weight", "gen_weight", "und_bias", "gen_bias", "gen_lora_a", "gen_lora_b")
requires_cuda_bf16 = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8,
    reason="mot_routed_gemm requires NVIDIA CUDA SM80+",
)
requires_hopper = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 9,
    reason="test requires CUDA SM90",
)


def assert_bitwise_equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    int_dtype = {BF16: torch.uint16, torch.float32: torch.uint32, torch.float64: torch.uint64}
    bits = int_dtype[a.dtype]
    diffs = (a.contiguous().view(bits) != b.contiguous().view(bits)).sum().item()
    assert diffs == 0, f"expected 0 differing bit patterns, got {diffs}"


def _cpu_example():
    def bf16(values):
        return torch.tensor(values, dtype=BF16)

    return {
        "x": bf16([[1, 2], [3, 4], [5, 6]]),
        "und_weight": bf16([[2, -1]]),
        "gen_weight": bf16([[-1, 3]]),
        "und_indices": torch.tensor([2, 0], dtype=torch.int32),
        "gen_indices": torch.tensor([1]),
        "und_bias": bf16([1]),
        "gen_bias": bf16([2]),
        "gen_lora_a": bf16([[1, -1]]),
        "gen_lora_b": bf16([[2]]),
        "gen_lora_scale": 0.25,
    }


@pytest.mark.unit
def test_reference_forward_vjp_and_native_baseline():
    inputs = _cpu_example()
    gold = {**inputs, **{key: inputs[key].double().requires_grad_() for key in FLOAT_INPUTS}}
    y = MotRoutedGemmReferenceOp()(**gold)
    expected = torch.tensor([[1], [10.5], [5]], dtype=torch.float64)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    dy = torch.tensor([[2], [3], [-1]], dtype=torch.float64)
    grads = torch.autograd.grad(y, [gold[key] for key in FLOAT_INPUTS], dy)
    for grad, values in zip(
        grads,
        ([[4, -2], [-1.5, 7.5], [-2, 1]], [[-3, -2]], [[9, 12]], [1], [3], [[4.5, 6]], [[-0.75]]),
        strict=True,
    ):
        torch.testing.assert_close(grad, torch.tensor(values, dtype=torch.float64), rtol=0, atol=0)
    assert_bitwise_equal(NativeMotRoutedGemmOp()(**inputs), expected.to(BF16))


@pytest.mark.unit
def test_normalizes_mixed_routes_without_reordering():
    und, gen = validate_mot_routed_gemm(**_cpu_example())
    assert und.dtype == gen.dtype == torch.int64
    assert und.tolist() == [2, 0]
    assert gen.tolist() == [1]


@pytest.mark.unit
def test_cuda_operator_rejects_cpu():
    with pytest.raises(ValueError, match="requires an NVIDIA CUDA tensor"):
        mot_routed_gemm(**_cpu_example())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "transform", "error", "match"),
    [
        ("x", lambda t: t.flatten(), ValueError, "2-D"),
        ("und_weight", lambda t: t.flatten(), ValueError, "2-D"),
        ("gen_weight", lambda t: t.flatten(), ValueError, "2-D"),
        ("gen_weight", lambda t: t[:, :1], ValueError, "weights"),
        ("x", lambda t: t[:, :1], ValueError, "weights"),
        ("und_bias", lambda t: None, ValueError, "provided together"),
        ("gen_bias", lambda t: t.repeat(2), ValueError, "shape"),
        ("gen_lora_b", lambda t: None, ValueError, "provided together"),
        ("gen_lora_a", lambda t: t[:0], ValueError, "positive rank"),
        ("gen_lora_a", lambda t: t.flatten(), ValueError, "positive rank"),
        ("gen_lora_a", lambda t: t[:, :1], ValueError, "shapes"),
        ("gen_lora_b", lambda t: t.repeat(1, 2), ValueError, "shapes"),
        ("und_indices", lambda t: [2, 0], TypeError, "tensor"),
        ("und_indices", lambda t: t.float(), TypeError, "int32 or int64"),
        ("gen_indices", lambda t: t[None], ValueError, "1-D"),
        ("gen_indices", lambda t: t.to("meta"), ValueError, "x.device"),
        ("gen_weight", lambda t: t.to("meta"), ValueError, "x.device"),
        ("gen_indices", lambda t: t[:0], ValueError, "add up to T"),
        ("gen_indices", lambda t: t - 2, ValueError, "partition"),
        ("gen_indices", lambda t: t + 2, ValueError, "partition"),
        ("gen_indices", lambda t: t - 1, ValueError, "partition"),
        ("und_indices", lambda t: t[0].repeat(2), ValueError, "partition"),
        ("x", lambda t: t.float(), TypeError, "bfloat16"),
        ("gen_lora_b", lambda t: t.half(), TypeError, "bfloat16"),
        ("gen_lora_scale", lambda _: float("nan"), ValueError, "finite"),
        ("gen_lora_scale", lambda _: float("inf"), ValueError, "finite"),
    ],
)
def test_contract_rejects_invalid_inputs(key, transform, error, match):
    inputs = _cpu_example()
    inputs[key] = transform(inputs[key])
    with pytest.raises(error, match=match):
        validate_mot_routed_gemm(**inputs)


def _random_inputs(t_und, t_gen, k=128, n=128, *, bias=True, rank=32, seed=435):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def normal(shape, fan_in=1):
        return (torch.randn(shape, generator=generator, device="cuda") / fan_in**0.5).to(BF16)

    route = torch.randperm(t_und + t_gen, generator=generator, device="cuda")
    return {
        "x": normal((t_und + t_gen, k)),
        "und_weight": normal((n, k), k),
        "gen_weight": normal((n, k), k),
        "und_indices": route[:t_und],
        "gen_indices": route[t_und:],
        "und_bias": normal((n,), k) if bias else None,
        "gen_bias": normal((n,), k) if bias else None,
        "gen_lora_a": normal((rank, k), k) if rank else None,
        "gen_lora_b": normal((n, rank), rank) if rank else None,
        "gen_lora_scale": 0.37,
    }


def _vjp(inputs, dy, *, op=mot_routed_gemm, names=FLOAT_INPUTS, dtype=BF16):
    leaves = {
        name: inputs[name].detach().to(dtype).requires_grad_()
        for name in names
        if inputs[name] is not None
    }
    y = op(**{**inputs, **leaves})
    return y.detach(), dict(
        zip(leaves, torch.autograd.grad(y, tuple(leaves.values()), dy), strict=True)
    )


def _tolerance(judgment):
    profile = files("rl_engine").joinpath("contracts/profiles/precision/ws1.json")
    data = json.loads(profile.read_text())
    assert data["version"] == "ws1-c1-v2"
    policy = data["judgments"][judgment]["by_op_class"]["reduction"]["bfloat16"]
    return {key: policy[key] for key in ("atol", "rtol")}


@pytest.mark.ws1
@requires_cuda_bf16
@pytest.mark.parametrize(
    ("t_und", "t_gen", "n", "bias", "rank"),
    [
        (128, 0, 3584, False, 0),
        (0, 1024, 4608, True, 32),
        (2, 1024, 4608, True, 32),
        (2, 4096, 3584, False, 0),
    ],
)
def test_ws1_accuracy(t_und, t_gen, n, bias, rank):
    inputs = _random_inputs(t_und, t_gen, 3584, n, bias=bias, rank=rank)
    generator = torch.Generator(device="cuda").manual_seed(436)
    g = torch.randn((t_und + t_gen, n), device="cuda", generator=generator)
    t_loss = t_und + t_gen
    dy = (g.float() / t_loss).to(BF16)
    actual, grads = _vjp(inputs, dy)
    expected, gold_grads = _vjp(
        inputs, dy.double(), op=MotRoutedGemmReferenceOp(), dtype=torch.float64
    )

    def check(name, candidate, gold, tolerance, *, gradient=False):
        assert candidate.dtype == BF16
        promoted = candidate.double()
        diffs = (
            ((promoted - gold).abs() > tolerance["atol"] + tolerance["rtol"] * gold.abs())
            .sum()
            .item()
        )
        print(
            f"{mot_routed_gemm_backend()} T_loss={t_loss} {name}: "
            f"{diffs}/{gold.numel()} outside gate"
        )
        torch.testing.assert_close(promoted, gold, **tolerance)
        if gradient and gold.numel():
            # A token-mean gradient can fit entirely below the absolute tolerance.
            norm = torch.linalg.vector_norm(gold)
            if norm > 0:
                relative_l2 = torch.linalg.vector_norm(promoted - gold) / norm
                assert relative_l2 <= tolerance["rtol"], (name, relative_l2.item())

    check("y", actual, expected, _tolerance("forward_accuracy"))
    grad_tolerance = _tolerance("gradient_accuracy")
    for name in grads:
        check(f"d({name})", grads[name], gold_grads[name], grad_tolerance, gradient=True)


@pytest.mark.ws1
@requires_cuda_bf16
def test_token_mean_gradients_exact_for_both_experts():
    # Powers of two give exact BF16 sums on every reduction tree. Each expert
    # receives half the rows, with a different input, weight and upstream.
    tokens, width = 2048, 64
    rows = torch.arange(tokens, device="cuda")
    x = torch.ones((tokens, width), device="cuda", dtype=BF16)
    x[1::2] = 2
    eye = torch.eye(width, device=x.device, dtype=BF16)
    inputs = dict(
        x=x,
        und_indices=rows[::2],
        gen_indices=rows[1::2],
        und_weight=eye,
        gen_weight=eye * 2,
        und_bias=x.new_zeros(width),
        gen_bias=x.new_zeros(width),
    )
    dy = torch.full_like(x, 1 / tokens)
    dy[1::2] = -2 / tokens
    _, grads = _vjp(inputs, dy, names=("x", "und_weight", "gen_weight", "und_bias", "gen_bias"))
    dx = dy.clone()
    dx[1::2] *= 2
    assert_bitwise_equal(grads["x"], dx)
    for name, value in (
        ("und_weight", 0.5),
        ("gen_weight", -2.0),
        ("und_bias", 0.5),
        ("gen_bias", -1.0),
    ):
        assert_bitwise_equal(grads[name], torch.full_like(inputs[name], value))


@pytest.mark.ws1
@requires_cuda_bf16
def test_backend_separation_cancellation():
    x = torch.ones((1, 64), device="cuda", dtype=BF16)
    weight = torch.zeros((3584, 64), device="cuda", dtype=BF16)
    weight[:, 0], weight[:, 1], weight[:, 32] = 256, 1, -256
    bias = torch.ones(3584, device="cuda", dtype=BF16)
    und = torch.arange(1, device="cuda")
    args = (x, weight, weight, und, und[:0])
    active = mot_routed_gemm_backend()
    # SM90 rounds each K=32 tile to BF16 before merging: 257 -> 256, then
    # 256 + (-256) = 0. Full-K FP32 accumulation retains the low bit.
    expected = {"sm90": 0.0, "cublaslt_nosplitk": 1.0, "triton": 1.0}[active]
    raw = mot_routed_gemm(*args)
    biased = mot_routed_gemm(*args, bias, bias)
    assert_bitwise_equal(raw, torch.full_like(raw, expected))
    assert_bitwise_equal(biased, torch.full_like(raw, expected + 1.0))
    print(f"{active} cancellation: {raw[0, 0].item()} -> {biased[0, 0].item()} with bias")


@pytest.mark.ws1
@requires_hopper
def test_cublaslt_split_k_cold_start():
    if not hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction_split_k"):
        pytest.skip("PyTorch lacks Split-K controls, covered by the unsupported-version test")
    code = textwrap.dedent(
        """
        import importlib
        import torch

        from rl_engine.ops.gemm import mot_routed_gemm

        shared = importlib.import_module("rl_engine.backends.cuda.gemm.bagel_strict_gemm")
        base = importlib.import_module("rl_engine.backends.cuda.gemm.det_gemm")
        assert not base._CUBLASLT_CONFIGURED
        matmul = torch.backends.cuda.matmul
        matmul.allow_bf16_reduced_precision_reduction = (False, True)
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is True

        constructor = shared.DetGemmOp
        setups = []

        def counted_setup():
            setups.append(1)
            return constructor()

        shared.DetGemmOp = counted_setup
        original = shared.det_gemm_linear
        calls = []

        def checked_linear(*args):
            assert base._CUBLASLT_CONFIGURED
            assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
            out = original(*args)
            assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
            calls.append(1)
            return out

        shared.det_gemm_linear = checked_linear
        x = torch.ones((2, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones((128, 64), device=x.device, dtype=x.dtype)
        y = mot_routed_gemm(x, w, w, torch.arange(2, device=x.device),
                            torch.arange(0, device=x.device))
        assert y[0, 0].item() == 64
        assert calls == [1]
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is False

        # A different operator can re-enable Split-K between the two passes.
        matmul.allow_bf16_reduced_precision_reduction = (False, True)
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is True
        y.sum().backward()
        assert x.grad[0, 0].item() == 128
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
        assert setups == [1]
        print("CuBLASLt Split-K disabled at cold start and restored on cached backward")
    """
    )
    env = dict(
        os.environ,
        RL_KERNEL_DET_GEMM_BACKEND="cublaslt_nosplitk",
        CUBLAS_WORKSPACE_CONFIG=":16:8",
        CUBLASLT_WORKSPACE_SIZE="1",
    )
    env.pop("RL_KERNEL_BAGEL_GEMM_BACKEND", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout, end="")


@pytest.mark.ws1
@requires_cuda_bf16
def test_bias_reduction_follows_expert_index_order():
    inputs = _random_inputs(3, 3, rank=0)
    inputs["und_indices"] = torch.tensor([5, 1, 3], device="cuda")
    inputs["gen_indices"] = torch.tensor([4, 2, 0], device="cuda")
    dy = torch.tensor([1, 1, -(2**25), -(2**25), 2**25, 2**25], device="cuda", dtype=BF16)
    _, grads = _vjp(inputs, dy[:, None].expand(-1, 128), names=("und_bias", "gen_bias"))
    assert_bitwise_equal(grads["und_bias"], torch.zeros_like(grads["und_bias"]))
    assert_bitwise_equal(grads["gen_bias"], torch.ones_like(grads["gen_bias"]))


@pytest.mark.ws1
@requires_cuda_bf16
def test_lora_early_scaled_vjp():
    inputs = _random_inputs(2, 17, k=128, n=96)
    dy = torch.randn((96, 19), device="cuda", dtype=BF16).t()
    active = mot_routed_gemm_backend()

    if active == "triton":

        class _TritonLinearFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, w):
                ctx.save_for_backward(a, w)
                return gemm._triton_bf16_mm(a, w.t())

            @staticmethod
            def backward(ctx, grad_out):
                a, w = ctx.saved_tensors
                da = gemm._triton_bf16_mm(grad_out, w) if ctx.needs_input_grad[0] else None
                dw = gemm._triton_bf16_mm(grad_out.t(), a) if ctx.needs_input_grad[1] else None
                return da, dw

        linear_fn = _TritonLinearFn.apply
    else:
        linear_fn = DetGemmOp().linear

    def declared_forward(
        x,
        und_weight,
        gen_weight,
        und_indices,
        gen_indices,
        und_bias,
        gen_bias,
        gen_lora_a,
        gen_lora_b,
        gen_lora_scale,
    ):
        x_und, x_gen = x[und_indices], x[gen_indices]
        und = (linear_fn(x_und, und_weight).float() + und_bias.float()).to(BF16)
        gen = (linear_fn(x_gen, gen_weight).float() + gen_bias.float()).to(BF16)
        delta = linear_fn(linear_fn(x_gen, gen_lora_a), gen_lora_b)
        gen = (gen.float() + gen_lora_scale * delta.float()).to(BF16)
        y = x.new_empty((x.shape[0], und_weight.shape[0]))
        y[und_indices], y[gen_indices] = und, gen
        return y

    names = ("x", "gen_lora_a", "gen_lora_b")
    actual, grads = _vjp(inputs, dy, names=names)
    expected, gold = _vjp(inputs, dy, op=declared_forward, names=names)
    assert_bitwise_equal(actual, expected)
    for name in grads:
        assert_bitwise_equal(grads[name], gold[name])
    print("LoRA scale=0.37: 0 differing bit patterns in y, dX, dA and dB")


@pytest.mark.ws1
@requires_cuda_bf16
def test_routing_dtype_parity_and_frozen_und_dx():
    inputs = _random_inputs(17, 32)
    dy = torch.randn((49, 128), device="cuda", dtype=BF16)
    y64, grads64 = _vjp(inputs, dy)
    y32, grads32 = _vjp(
        {**inputs, **{key: inputs[key].int() for key in ("und_indices", "gen_indices")}}, dy
    )
    assert_bitwise_equal(y32, y64)
    for name in grads64:
        assert_bitwise_equal(grads32[name], grads64[name])

    names = tuple(name for name in FLOAT_INPUTS if name not in ("und_weight", "und_bias"))
    _, frozen = _vjp(inputs, dy, names=names)
    idx = inputs["und_indices"]
    assert torch.count_nonzero(frozen["x"][idx]).item() > 0
    assert_bitwise_equal(frozen["x"][idx], grads64["x"][idx])


@pytest.mark.ws1
@requires_cuda_bf16
@pytest.mark.parametrize("position", ["prefix", "interleaved", "suffix-reversed"])
def test_batch_and_packing_invariance(position):
    inputs = _random_inputs(2, 17, k=3584, n=4608)
    dy = torch.randn((19, 4608), device="cuda", dtype=BF16)
    y, grads = _vjp(inputs, dy, names=("x",))
    indices = torch.arange(19, device="cuda")
    positions = {
        "prefix": indices,
        "interleaved": indices * 3,
        "suffix-reversed": 81 - indices,
    }[position]
    appended = torch.ones(82, device="cuda", dtype=torch.bool)
    appended[positions] = False
    extra = appended.nonzero().flatten()
    x_pack = torch.randn((82, 3584), device="cuda", dtype=BF16)
    dy_pack = torch.randn((82, 4608), device="cuda", dtype=BF16)
    x_pack[positions], dy_pack[positions] = inputs["x"], dy
    extended = {
        **inputs,
        "x": x_pack,
        "und_indices": torch.cat((extra[:7], positions[inputs["und_indices"]])),
        "gen_indices": torch.cat((extra[7:], positions[inputs["gen_indices"]].flip(0))),
    }
    packed, packed_grads = _vjp(extended, dy_pack, names=("x",))
    assert_bitwise_equal(packed[positions], y)
    assert_bitwise_equal(packed_grads["x"][positions], grads["x"])


@pytest.mark.ws1
@requires_cuda_bf16
@pytest.mark.parametrize(
    ("fixed", "other_count"),
    [("gen", t) for t in (0, 1, 2, 17, 128)] + [("und", t) for t in (0, 16, 256, 1024)],
)
def test_modality_mix_invariance(fixed, other_count):
    other = "und" if fixed == "gen" else "gen"
    rows = 17
    inputs = _random_inputs(rows if fixed == "und" else 0, rows if fixed == "gen" else 0)
    dy = torch.randn((rows, 128), device="cuda", dtype=BF16)
    y, grads = _vjp(inputs, dy, names=("x",))
    permutation = torch.randperm(rows + other_count, device="cuda")
    fixed_pos, other_pos = permutation[:rows], permutation[rows:]
    x_mixed = torch.randn((rows + other_count, 128), device="cuda", dtype=BF16)
    dy_mixed = torch.randn_like(x_mixed)
    x_mixed[fixed_pos], dy_mixed[fixed_pos] = inputs["x"], dy
    mixed = {
        **inputs,
        "x": x_mixed,
        f"{fixed}_indices": fixed_pos[inputs[f"{fixed}_indices"]],
        f"{other}_indices": other_pos,
    }
    mixed_y, mixed_grads = _vjp(mixed, dy_mixed, names=("x",))
    assert_bitwise_equal(mixed_y[fixed_pos], y)
    assert_bitwise_equal(mixed_grads["x"][fixed_pos], grads["x"])


@pytest.mark.ws1
@requires_cuda_bf16
@pytest.mark.parametrize(("t_und", "t_gen"), [(3, 0), (0, 3), (0, 0)])
def test_empty_expert_gradients_and_gemm_launches(monkeypatch, t_und, t_gen):
    for name in (
        "det_gemm_linear",
        "det_gemm_linear_input_gradient",
        "det_gemm_linear_weight_gradient",
        "_triton_bf16_mm",
    ):
        original = getattr(gemm, name)

        def nonempty(a, b, fn=original):
            assert a.numel() and b.numel()
            return fn(a, b)

        monkeypatch.setattr(gemm, name, nonempty)
    inputs = _random_inputs(t_und, t_gen)
    if t_und + t_gen == 0:
        inputs["und_indices"] = inputs["und_indices"].int()
        inputs["gen_indices"] = inputs["gen_indices"].int()
    y, grads = _vjp(inputs, torch.ones((t_und + t_gen, 128), device="cuda", dtype=BF16))
    assert y.shape == (t_und + t_gen, 128)
    for expert, count in (("und", t_und), ("gen", t_gen)):
        if count == 0:
            names = [f"{expert}_weight", f"{expert}_bias"]
            if expert == "gen":
                names += ["gen_lora_a", "gen_lora_b"]
            for name in names:
                assert_bitwise_equal(grads[name], torch.zeros_like(inputs[name]))


@pytest.mark.ws1
@requires_hopper
@pytest.mark.parametrize("symbol", ["det_gemm_fwd_rhs_transposed", "reduce_rows_fp32_left_fold"])
def test_missing_extension_symbol_fails_closed(monkeypatch, symbol):
    if mot_routed_gemm_backend() == "triton":
        pytest.skip("extension symbol check applies to SM90 backends")
    monkeypatch.delattr(gemm._C, symbol)
    with pytest.raises(RuntimeError, match=symbol):
        mot_routed_gemm(**_random_inputs(1, 2))


@pytest.mark.unit
def test_split_k_guard_fails_closed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(gemm, "DetGemmOp", lambda: None)

    class MatmulFlags:
        allow_bf16_reduced_precision_reduction_split_k = True

    monkeypatch.setattr(torch.backends.cuda, "matmul", MatmulFlags())
    with pytest.raises(RuntimeError, match="requires BF16 Split-K disabled"):
        gemm.configure_strict_backend("cublaslt_nosplitk")


@pytest.mark.ws1
@requires_cuda_bf16
@pytest.mark.parametrize("requested", ["sm90", "cublaslt_nosplitk"])
def test_non_sm90_rejects_hopper_backends(monkeypatch, requested):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (8, 0))
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "auto")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", requested)
    with pytest.raises(RuntimeError, match="requires SM90"):
        mot_routed_gemm(**_random_inputs(1, 2))


@pytest.mark.ws1
@requires_cuda_bf16
def test_explicit_triton_backend_and_shared_env_isolation(monkeypatch):
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )

    monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="RL_KERNEL_BAGEL_GEMM_BACKEND=triton"):
        mot_routed_gemm_backend()

    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    assert mot_routed_gemm_backend() == "triton"
    # Shared det_gemm resolver stays unaffected when BAGEL uses its dedicated env var.
    assert det_gemm_backend() in {"sm90", "cublaslt_nosplitk"}

    inputs = _random_inputs(2, 17, k=128, n=96)
    dy = (torch.randn((19, 96), device="cuda") / 19).to(BF16)
    reset_backward_runtime()
    actual, grads = _vjp(inputs, dy)
    snap = snapshot_backward_runtime()["mot_routed_gemm"]
    assert snap["family"] == "triton"
    assert snap["impl"] == "triton_mot_routed_gemm"
    expected, gold_grads = _vjp(
        inputs, dy.double(), op=MotRoutedGemmReferenceOp(), dtype=torch.float64
    )
    torch.testing.assert_close(actual.double(), expected, **_tolerance("forward_accuracy"))
    for name in grads:
        torch.testing.assert_close(
            grads[name].double(), gold_grads[name], **_tolerance("gradient_accuracy")
        )


@pytest.mark.ws1
@requires_cuda_bf16
def test_bias_only_backward_telemetry_omits_unexecuted_gemm():
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )

    x = torch.ones((3, 4), device="cuda", dtype=BF16)
    w = torch.ones((4, 4), device="cuda", dtype=BF16)
    b = torch.ones((4,), device="cuda", dtype=BF16, requires_grad=True)
    idx = torch.arange(3, device="cuda")
    y = mot_routed_gemm(x, w, w, idx, idx[:0], b, b.detach())
    reset_backward_runtime()
    (db,) = torch.autograd.grad(y, (b,), torch.ones_like(y))
    assert_bitwise_equal(db, torch.full_like(b, 3.0))
    snap = snapshot_backward_runtime()["mot_routed_gemm"]
    assert "det_gemm" not in snap["kernel_id"]
    assert "reduce_rows_fp32_left_fold" in snap["kernel_id"]
    expected_family = "triton" if mot_routed_gemm_backend() == "triton" else "cuda"
    assert snap["family"] == expected_family
    assert snap["impl"] == f"{expected_family}_mot_routed_gemm"

    # Output width N=0 launches neither GEMM nor bias reduction.
    w_empty = torch.empty((0, 4), device="cuda", dtype=BF16)
    b_empty = torch.empty((0,), device="cuda", dtype=BF16, requires_grad=True)
    y_empty = mot_routed_gemm(x, w_empty, w_empty, idx, idx[:0], b_empty, b_empty.detach())
    reset_backward_runtime()
    (db_empty,) = torch.autograd.grad(y_empty, (b_empty,), torch.empty_like(y_empty))
    assert db_empty.shape == (0,)
    assert "mot_routed_gemm" not in snapshot_backward_runtime()


@pytest.mark.unit
def test_op_checks_preserves_fp64_gold_gradient_precision():
    from rl_engine.validation.operators.op_checks import _clone_inputs_for_backward, _compare_output

    two = torch.tensor([[1.0], [1.0 / 256.0]], dtype=BF16)
    args = {
        "x": torch.ones((1, 1), dtype=BF16),
        "und_weight": torch.zeros_like(two),
        "gen_weight": two,
        "und_indices": torch.empty(0, dtype=torch.int64),
        "gen_indices": torch.tensor([0], dtype=torch.int64),
    }
    gold_inputs = _clone_inputs_for_backward(args, ("x",), grad_dtype=torch.float64)
    y = MotRoutedGemmReferenceOp()(**gold_inputs)
    (dx,) = torch.autograd.grad(y, (gold_inputs["x"],), torch.ones_like(y))
    assert dx.dtype == torch.float64
    assert dx.item() == 1.00390625
    bad = torch.full_like(args["x"], 0.8828125)
    verdict = _compare_output(bad, dx, output_index=0, atol=0.1, rtol=0.02)
    assert not verdict.passed


@pytest.mark.unit
def test_registry_has_no_cpu_fallback():
    with pytest.raises(RuntimeError, match="requires CUDA/Hopper"):
        KernelRegistry().get_op("mot_routed_gemm", "cpu")


@pytest.mark.unit
def test_operator_validation_registration():
    args = Namespace(
        op="mot_routed_gemm",
        candidate="pytorch",
        arch_key=None,
        batch=1,
        seq=4,
        k_dim=64,
        n_dim=128,
    )
    case = make_operator_case(args, BF16, torch.device("cpu"))
    candidate = make_candidate(args)
    assert case.op_class == "reduction"
    gold = case.gold_fn(**case.inputs)
    assert gold.shape == (4, 128) and gold.dtype == torch.float64
    torch.testing.assert_close(
        candidate.fn(**case.inputs).double(), gold, **_tolerance("forward_accuracy")
    )


@pytest.mark.unit
@pytest.mark.parametrize("op_cls", [MotRoutedGemmReferenceOp, NativeMotRoutedGemmOp])
def test_reference_and_native_validate_routes_and_preserve_fp64(op_cls):
    op = op_cls()
    x = torch.ones((3, 4), dtype=BF16)
    w = torch.ones((2, 4), dtype=BF16)

    # Missing row
    with pytest.raises(ValueError, match="route lengths must add up to T"):
        op(x, w, w, torch.tensor([0, 1]), torch.empty(0, dtype=torch.int64))
    # Duplicate within one expert
    with pytest.raises(ValueError, match="partition"):
        op(x, w, w, torch.tensor([0, 0]), torch.tensor([1]))
    # Cross-expert overlap leaving row 2 unwritten
    with pytest.raises(ValueError, match="partition"):
        op(x, w, w, torch.tensor([0, 1]), torch.tensor([1]))
    # Floating-point indices must be rejected rather than truncated by .long()
    with pytest.raises(TypeError, match="int32 or int64"):
        op(x, w, w, torch.tensor([0.75, 1.0]), torch.tensor([2]))

    # Valid FP64 inputs remain supported for FP64 autograd verification.
    if op_cls is MotRoutedGemmReferenceOp:
        x64 = torch.ones((2, 4), dtype=torch.float64, requires_grad=True)
        w64 = torch.full((2, 4), 0.5, dtype=torch.float64)
        out64 = op(x64, w64, w64, torch.tensor([0]), torch.tensor([1]))
        assert out64.dtype == torch.float64
        (dx64,) = torch.autograd.grad(out64.sum(), (x64,))
        assert dx64.dtype == torch.float64


@pytest.mark.ws1
@requires_cuda_bf16
@pytest.mark.parametrize("n_width", [4_194_240, 4_194_241])
def test_triton_wide_output_exceeds_grid_y_limit(monkeypatch, n_width):
    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    x = torch.ones((1, 1), device="cuda", dtype=BF16)
    w = torch.ones((n_width, 1), device="cuda", dtype=BF16)
    und = torch.tensor([0], device="cuda", dtype=torch.int64)
    gen = torch.empty(0, device="cuda", dtype=torch.int64)
    out = mot_routed_gemm(x, w, w, und, gen)
    assert out.shape == (1, n_width)
    assert out[0, 0].item() == 1.0 and out[0, -1].item() == 1.0


@pytest.mark.ws1
@requires_cuda_bf16
def test_cuda_registry_matches_public_entrypoint():
    op = KernelRegistry().get_op("mot_routed_gemm", "cuda")
    inputs = _random_inputs(1, 2)
    assert_bitwise_equal(op(**inputs), mot_routed_gemm(**inputs))


@pytest.mark.unit
@pytest.mark.parametrize(
    "shared,bagel",
    [
        ("sm90", "triton"),
        ("cublaslt_nosplitk", "triton"),
        ("cuda", "cublaslt"),
        ("cublaslt", "sm90"),
    ],
)
def test_conflicting_backend_pins_rejected(monkeypatch, shared, bagel):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", shared)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", bagel)
    with pytest.raises(RuntimeError, match="conflicts with RL_KERNEL_DET_GEMM_BACKEND"):
        mot_routed_gemm_backend()


@pytest.mark.unit
def test_split_k_unsupported_pytorch_rejected_before_setup(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda, "matmul", object())
    monkeypatch.setattr(gemm, "DetGemmOp", lambda: pytest.fail("unexpected BLAS setup"))
    with pytest.raises(RuntimeError, match="requires PyTorch.*Split-K"):
        gemm.configure_strict_backend("cublaslt_nosplitk")


@pytest.mark.unit
@pytest.mark.parametrize("exception", [TypeError, RuntimeError])
def test_split_k_rejects_scalar_only_setter(monkeypatch, exception):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class ScalarOnly:
        allow_bf16_reduced_precision_reduction_split_k = False

        def __setattr__(self, name, value):
            if not isinstance(value, bool):
                raise exception("expected bool")

    monkeypatch.setattr(torch.backends.cuda, "matmul", ScalarOnly())
    monkeypatch.setattr(gemm, "DetGemmOp", object)
    with pytest.raises(RuntimeError, match="requires PyTorch.*Split-K"):
        gemm.configure_strict_backend("cublaslt_nosplitk")


@pytest.mark.ws1
@requires_hopper
def test_backend_change_between_passes_fails_closed(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
    inputs = _random_inputs(1, 2)
    inputs["x"].requires_grad_()
    y = mot_routed_gemm(**inputs)
    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND")
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="same GEMM backend"):
        y.sum().backward()


@pytest.mark.unit
@pytest.mark.parametrize("factor", [0.0, 0.5])
def test_token_mean_detects_broken_small_gradients(factor):
    from rl_engine.validation.operators.op_checks import CandidateSpec, run_operator_suite

    args = Namespace(op="mot_routed_gemm", batch=2, seq=1024, k_dim=128, n_dim=96, seed=123)
    case = make_operator_case(args, BF16, torch.device("cpu"))

    def bad_backward(**inputs):
        y = case.gold_fn(**inputs).to(BF16)
        y.register_hook(lambda dy: dy * factor)
        return y

    report = run_operator_suite(
        "mot_routed_gemm",
        candidates=[CandidateSpec("bad_backward", bad_backward)],
        cases=[case],
        check_grad=True,
        grad_seed=436,
    )
    forward, *grads = report.candidates[0].cases[0].outputs
    assert forward.passed and len(grads) == 5
    for check in grads:
        assert check.max_abs_error < check.atol
        assert not check.passed and "relative_l2" in check.message


@pytest.mark.unit
def test_rocm_binding_reports_unsupported_without_cuda_import(monkeypatch):
    import runpy

    monkeypatch.setattr(torch.version, "hip", "test")
    binding = runpy.run_path(str(files("rl_engine").joinpath("ops/gemm/mot_routed_gemm.py")))
    with pytest.raises(NotImplementedError, match="ROCm is unsupported"):
        binding["mot_routed_gemm"](**_cpu_example())
