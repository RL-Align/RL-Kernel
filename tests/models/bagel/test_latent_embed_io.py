# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math
import os
import subprocess
import sys
from argparse import Namespace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.bagel_latent_embed_io import FREQ_DIM, HIDDEN_SIZE, PATCH_DIM
from rl_engine.ops.packing.bagel_latent_io import (
    bagel_latent_backend_id,
    bagel_latent_embed_in,
    bagel_latent_embed_out,
    bagel_latent_pack,
    bagel_latent_pack_varlen,
    bagel_latent_pos_embed,
    bagel_latent_unpack,
    bagel_latent_unpack_varlen,
    bagel_timestep_embed,
    bagel_timestep_features,
    build_bagel_position_ids,
)
from rl_engine.reference.model_specific.bagel.latent_embed_io import (
    BagelLatentEmbedIOReference,
    linear_reference,
    pack_reference,
    timestep_embed_reference,
    timestep_features_reference,
    unpack_reference,
)
from rl_engine.runtime.registry import OpBackend, kernel_registry
from rl_engine.validation.operators.operator_specs import make_candidate, make_operator_case

BF16 = torch.bfloat16
FP32 = torch.float32
INPUT_GRADS = (
    "packed_latent",
    "vae2llm_weight",
    "vae2llm_bias",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
)
CUDA_BF16 = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 8
)
HOPPER = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 9
)
requires_cuda_bf16 = pytest.mark.skipif(not CUDA_BF16, reason="requires an NVIDIA CUDA SM80+ GPU")
requires_hopper = pytest.mark.skipif(not HOPPER, reason="requires an NVIDIA Hopper GPU")


def _bit_diffs(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    bits_dtype = {BF16: torch.uint16, FP32: torch.uint32}[actual.dtype]
    a = actual.contiguous().view(bits_dtype)
    b = expected.contiguous().view(bits_dtype)
    return (a != b).count_nonzero().item()


@pytest.fixture(scope="module")
def ws1():
    profile = load_contract()
    assert profile["version"] == "ws1-c1-v2"
    return profile


def _check_accuracy(actual, expected, profile, *, grad=False, op_class="reduction"):
    assert expected.dtype == torch.float64
    tolerance = resolve_tolerance(
        profile,
        judgment="gradient_accuracy" if grad else "forward_accuracy",
        op_class=op_class,
        dtype=actual.dtype,
        arch_key=None,
    )
    torch.testing.assert_close(actual.double(), expected, atol=tolerance.atol, rtol=tolerance.rtol)


def _sample(generator, shape, fan_in=1):
    return (
        torch.randn(shape, generator=generator, device=generator.device, dtype=FP32)
        / math.sqrt(fan_in)
    ).to(BF16)


def _upstream(generator, output):
    g = torch.randn(output.shape, device=generator.device, generator=generator, dtype=FP32)
    return (g.float() / output.shape[0]).to(BF16)


def _input_args(grids, generator):
    count = sum(h * w for h, w in grids)
    return {
        "packed_latent": _sample(generator, (count, PATCH_DIM)),
        "timesteps": torch.linspace(0, 1, count, dtype=FP32, device=generator.device),
        "vae2llm_weight": _sample(generator, (HIDDEN_SIZE, PATCH_DIM), PATCH_DIM),
        "vae2llm_bias": _sample(generator, (HIDDEN_SIZE,), PATCH_DIM),
        "fc1_weight": _sample(generator, (HIDDEN_SIZE, FREQ_DIM), FREQ_DIM),
        "fc1_bias": _sample(generator, (HIDDEN_SIZE,), FREQ_DIM),
        "fc2_weight": _sample(generator, (HIDDEN_SIZE, HIDDEN_SIZE), HIDDEN_SIZE),
        "fc2_bias": _sample(generator, (HIDDEN_SIZE,), HIDDEN_SIZE),
        "pos_embed_table": _sample(generator, (4096, HIDDEN_SIZE)),
        "grid_shapes": grids,
    }


def _zero_input_args(side=1):
    args = _input_args([(side, side)], torch.Generator(device="cuda").manual_seed(435))
    for value in args.values():
        if torch.is_tensor(value):
            value.zero_()
    return args


@pytest.fixture
def cpu_args():
    # The validation paths only need shapes and dtypes for weights.
    result = {
        "packed_latent": torch.zeros((1024, PATCH_DIM), dtype=BF16),
        "timesteps": torch.zeros(1024, dtype=FP32),
        "pos_embed_table": torch.empty(4096, HIDDEN_SIZE, dtype=BF16),
        "grid_shapes": [(32, 32)],
    }
    for name, width in (("vae2llm", PATCH_DIM), ("fc1", FREQ_DIM), ("fc2", HIDDEN_SIZE)):
        result[f"{name}_weight"] = torch.empty(HIDDEN_SIZE, width, dtype=BF16)
        result[f"{name}_bias"] = torch.empty(HIDDEN_SIZE, dtype=BF16)
    return result


@pytest.mark.parametrize("patch", [0, -2, 3])
def test_pack_rejects_invalid_patch(patch):
    with pytest.raises(ValueError, match="patch_size"):
        bagel_latent_pack(torch.empty(1, 16, 4, 4, dtype=BF16), patch)


def test_pack_rejects_wrong_rank():
    with pytest.raises(ValueError, match="4D"):
        bagel_latent_pack(torch.empty(16, 4, 4, dtype=BF16))


@pytest.mark.parametrize("shape", [(1, 4, 63), (1, 3, 64), (4, 64)])
def test_unpack_rejects_wrong_shape(shape):
    with pytest.raises(ValueError, match="unpack requires"):
        bagel_latent_unpack(torch.empty(shape, dtype=BF16), 2, 2)


def test_cuda_entry_points_reject_cpu(cpu_args):
    with pytest.raises(ValueError, match="CUDA"):
        bagel_latent_pack(torch.empty(1, 16, 4, 4, dtype=BF16))
    with pytest.raises(ValueError, match="CUDA"):
        bagel_latent_unpack(torch.empty(1, 4, 64, dtype=BF16), 2, 2)
    with pytest.raises(ValueError, match="CUDA"):
        bagel_latent_embed_in(**cpu_args)
    with pytest.raises(ValueError, match="CUDA"):
        bagel_latent_embed_out(
            torch.empty(1, HIDDEN_SIZE, dtype=BF16),
            torch.empty(PATCH_DIM, HIDDEN_SIZE, dtype=BF16),
            torch.empty(PATCH_DIM, dtype=BF16),
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_time_rejects_non_fp32(dtype, cpu_args):
    steps = cpu_args["timesteps"].to(dtype)
    with pytest.raises(TypeError, match="float32"):
        bagel_timestep_features(steps)
    with pytest.raises(TypeError, match="float32"):
        bagel_latent_embed_in(**(cpu_args | {"timesteps": steps}))


@pytest.mark.parametrize("invalid", [-0.01, 1.01, math.nan, math.inf, -math.inf])
def test_time_rejects_out_of_range(invalid, cpu_args):
    cpu_args["timesteps"][0] = invalid
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        bagel_latent_embed_in(**cpu_args)


@pytest.mark.parametrize("shape", [(1024, 1), (1023,)])
def test_time_rejects_wrong_shape(shape, cpu_args):
    with pytest.raises(ValueError, match=r"shape \[T\]"):
        bagel_latent_embed_in(**(cpu_args | {"timesteps": torch.zeros(shape)}))


@pytest.mark.parametrize("freq_dim", [-2, 0, 255])
def test_time_rejects_invalid_frequency_width(freq_dim):
    with pytest.raises(ValueError, match="positive even"):
        bagel_timestep_features(torch.zeros(3), freq_dim)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda_bf16)])
def test_timestep_features_match_unscaled_cos_then_sin(device, ws1):
    steps = torch.tensor([0.0, 1e-4, 0.5, 1.0], device=device, dtype=FP32)
    actual = bagel_timestep_features(steps)
    assert actual.dtype == FP32 and actual.shape == (4, 256)
    _check_accuracy(actual, timestep_features_reference(steps), ws1, op_class="elementwise")
    assert _bit_diffs(actual[0, :128], torch.ones_like(actual[0, :128])) == 0
    assert _bit_diffs(actual[0, 128:], torch.zeros_like(actual[0, 128:])) == 0
    torch.testing.assert_close(actual[1:, 0], steps[1:].cos())
    torch.testing.assert_close(actual[1:, 128], steps[1:].sin())


def test_position_ids_use_table_stride(cpu_args):
    ids = build_bagel_position_ids([(32, 32)], 64)
    assert ids[32].item() == 64
    table = torch.arange(4096, dtype=FP32).view(-1, 1).requires_grad_()
    result = bagel_latent_pos_embed(table, ids)
    assert result[32, 0].item() == 64
    assert not result.requires_grad
    with pytest.raises(ValueError, match="table side 64"):
        bagel_latent_embed_in(**cpu_args, max_latent_size=32)
    wrong_ids = build_bagel_position_ids([(32, 32)], 32)
    with pytest.raises(ValueError, match="table stride"):
        bagel_latent_embed_in(**cpu_args, position_ids=wrong_ids)
    with pytest.raises(ValueError, match="every packed"):
        bagel_latent_embed_in(**(cpu_args | {"grid_shapes": [(32, 31)]}))


@pytest.mark.parametrize("shape, match", [((4096,), "2D"), ((4095, 1), "perfect-square")])
def test_bad_position_table(shape, match):
    with pytest.raises(ValueError, match=match):
        bagel_latent_pos_embed(torch.empty(shape), torch.tensor([0]))


@pytest.mark.parametrize("idx", [-1, 4096])
def test_position_lookup_rejects_out_of_bounds(idx):
    with pytest.raises(ValueError, match="position_ids must be in"):
        bagel_latent_pos_embed(torch.empty(4096, 1), torch.tensor([idx]))


@pytest.mark.parametrize("grid", [(65, 1), (1, 65), (0, 1)])
def test_position_ids_reject_invalid_grid(grid):
    with pytest.raises(ValueError, match="must fit"):
        build_bagel_position_ids([grid], 64)


@pytest.mark.parametrize("grids", [[], [(0, 1)], [(1, -1)], [(True, 2)], [(1, 2.0)], [(1,)]])
def test_embedding_rejects_invalid_grid_metadata(cpu_args, grids):
    with pytest.raises(ValueError, match="grid"):
        bagel_latent_embed_in(**(cpu_args | {"grid_shapes": grids}))


def test_embedding_rejects_invalid_table_and_ids(cpu_args):
    with pytest.raises(ValueError, match="columns"):
        bagel_latent_embed_in(**(cpu_args | {"pos_embed_table": torch.empty(4096, 1)}))
    with pytest.raises(TypeError, match="pos_embed_table"):
        bagel_latent_embed_in(
            **(cpu_args | {"pos_embed_table": cpu_args["pos_embed_table"].half()})
        )
    with pytest.raises(TypeError, match="int32 or torch.int64"):
        bagel_latent_embed_in(**cpu_args, position_ids=torch.zeros(1024))
    with pytest.raises(ValueError, match="1D"):
        bagel_latent_embed_in(**cpu_args, position_ids=torch.zeros(32, 32, dtype=torch.int64))
    with pytest.raises(ValueError, match="same device"):
        bagel_latent_embed_in(
            **cpu_args, position_ids=torch.empty(1024, dtype=torch.int64, device="meta")
        )


@pytest.mark.parametrize("name", ["packed_latent", "vae2llm_weight", "fc1_bias", "fc2_weight"])
def test_embedding_rejects_invalid_matrix_shape(name, cpu_args):
    x = cpu_args[name]
    wrong_shape = x[..., :-1] if name == "packed_latent" else x[:-1]
    with pytest.raises(ValueError, match=name):
        bagel_latent_embed_in(**(cpu_args | {name: wrong_shape}))


def test_embedding_rejects_non_bf16_weight_and_activations(cpu_args):
    for name in ("packed_latent", "vae2llm_weight"):
        with pytest.raises(TypeError, match=name):
            bagel_latent_embed_in(**(cpu_args | {name: cpu_args[name].float()}))
    with pytest.raises(ValueError, match="llm2vae_bias"):
        bagel_latent_embed_out(
            torch.empty(1, HIDDEN_SIZE, dtype=BF16),
            torch.empty(PATCH_DIM, HIDDEN_SIZE, dtype=BF16),
            torch.empty(PATCH_DIM - 1, dtype=BF16),
        )


def test_independent_fp64_reference_autograd():
    x = torch.tensor([[2.0]], dtype=torch.float64, requires_grad=True)
    weight = torch.tensor([[3.0]], dtype=torch.float64, requires_grad=True)
    bias = torch.tensor([5.0], dtype=torch.float64, requires_grad=True)
    assert linear_reference(x, weight, bias).item() == 11.0
    assert tuple(
        p.item() for p in torch.autograd.grad(linear_reference(x, weight, bias), (x, weight, bias))
    ) == (3.0, 2.0, 1.0)
    t = torch.tensor([0.0])
    fc1 = torch.zeros(1, 256)
    fc1[0, 0] = 2.0
    actual = timestep_embed_reference(t, fc1, bias, weight, bias)
    assert actual.dtype == torch.float64
    assert actual.item() == pytest.approx(3.0 * (7.0 / (1 + math.exp(-7.0))) + 5.0)


def test_operator_registration():
    from rl_engine.backends.cuda.model_specific.bagel.latent_embed_io import (
        BagelLatentEmbedIOSm90Op,
    )

    args = Namespace(
        op="bagel_latent_embed_io",
        candidate="cuda",
        arch_key=None,
        seed=435,
        batch=1,
        seq=64,
    )
    case = make_operator_case(args, BF16, torch.device("cpu"))
    candidate = make_candidate(args)
    registered = kernel_registry.get_op(args.op, "cuda")
    assert type(registered) is type(candidate.fn)
    sm90_candidate = make_candidate(
        Namespace(op="bagel_latent_embed_io", candidate="cuda-sm90", arch_key="sm90")
    )
    assert isinstance(sm90_candidate.fn, BagelLatentEmbedIOSm90Op)
    assert OpBackend.CUDA_BAGEL_LATENT_EMBED_IO.name == "CUDA_BAGEL_LATENT_EMBED_IO"
    assert case.inputs["packed_latent"].shape == (64, PATCH_DIM)
    assert case.inputs["timesteps"].dtype == FP32
    assert case.grad_input_names == INPUT_GRADS
    assert case.grad_output_mode == "token_mean"
    assert case.gold_grad_dtype == torch.float64
    with pytest.raises(RuntimeError, match="No functional backend"):
        kernel_registry.get_op(args.op, "cpu")


@requires_cuda_bf16
@pytest.mark.parametrize("dtype", [BF16, FP32])
def test_pack_layout_and_inverse_autograd(dtype):
    generator = torch.Generator(device="cuda").manual_seed(435)
    x = torch.randn((2, 16, 10, 6), device="cuda", generator=generator).to(dtype)
    x[0, 0, 0, :4] = torch.tensor([0.0, -0.0, float("nan"), float("inf")], device=x.device)
    x = x.transpose(-1, -2).requires_grad_()
    batch, channels, height, width = x.shape
    h, w = height // 2, width // 2
    packed = bagel_latent_pack(x)
    expect = pack_reference(x)
    assert _bit_diffs(packed, expect) == 0
    qwen = torch.einsum("bchpwq->bhwcpq", x.reshape(batch, channels, h, 2, w, 2))
    assert _bit_diffs(packed, qwen.reshape_as(packed)) > 0
    assert _bit_diffs(bagel_latent_unpack(packed, h, w), x) == 0
    assert _bit_diffs(bagel_latent_unpack(expect, h, w), unpack_reference(expect, h, w)) == 0

    dy = torch.randn(packed.shape, device="cuda", generator=generator).to(dtype)
    (dx,) = torch.autograd.grad(packed, x, dy)
    assert _bit_diffs(dx, unpack_reference(dy, h, w)) == 0
    patch_rows = expect.detach().transpose(0, 1).contiguous().transpose(0, 1).requires_grad_()
    unpacked = bagel_latent_unpack(patch_rows, h, w)
    (dtokens,) = torch.autograd.grad(unpacked, patch_rows, x.detach())
    assert _bit_diffs(dtokens, pack_reference(x)) == 0


@requires_cuda_bf16
def test_varlen_permutation_and_grad():
    inputs = [
        torch.randn(16, h * 2, w * 2, dtype=BF16, device="cuda", requires_grad=True)
        for h, w in ((3, 5), (4, 3), (1, 9))
    ]
    grids = [(3, 5), (4, 3), (1, 9)]
    packed = bagel_latent_pack_varlen(inputs)
    expected = torch.cat([pack_reference(x[None])[0] for x in inputs])
    assert _bit_diffs(packed, expected) == 0
    unpacked = bagel_latent_unpack_varlen(packed, grids)
    grads = torch.autograd.grad(unpacked, inputs, grad_outputs=inputs)
    for actual, expected_image, grad in zip(unpacked, inputs, grads, strict=True):
        assert _bit_diffs(actual, expected_image) == 0
        assert _bit_diffs(grad, expected_image) == 0


def _compare_vjp(output, reference, strict_inputs, fp64_inputs, dy, ws1):
    strict_grads = torch.autograd.grad(output, strict_inputs, grad_outputs=dy, retain_graph=True)
    repeated = torch.autograd.grad(output, strict_inputs, grad_outputs=dy)
    fp64_grads = torch.autograd.grad(reference, fp64_inputs, grad_outputs=dy.double())
    for actual, repeat, expected in zip(strict_grads, repeated, fp64_grads, strict=True):
        assert actual.dtype == BF16
        assert _bit_diffs(actual, repeat) == 0
        _check_accuracy(actual, expected, ws1, grad=True)


@requires_cuda_bf16
@pytest.mark.parametrize("side", [32, 64], ids=["512px", "1024px"])
def test_input_and_output_fp64_accuracy_and_backward(side, ws1):
    generator = torch.Generator(device="cuda").manual_seed(435)
    args = _input_args([(side, side)], generator)
    strict_vars = [args[name].requires_grad_() for name in INPUT_GRADS]
    fp64_vars = [x.detach().double().requires_grad_() for x in strict_vars]
    ref_args = args | dict(zip(INPUT_GRADS, fp64_vars, strict=True))
    args["pos_embed_table"].requires_grad_()
    actual = bagel_latent_embed_in(**args)
    expected = BagelLatentEmbedIOReference().forward(**ref_args)
    assert actual.dtype == BF16
    _check_accuracy(actual, expected, ws1)
    _compare_vjp(actual, expected, strict_vars, fp64_vars, _upstream(generator, actual), ws1)
    assert args["pos_embed_table"].grad is None
    assert torch.autograd.grad(
        bagel_latent_embed_in(**args).sum(), args["pos_embed_table"], allow_unused=True
    ) == (None,)

    strict_vars = [
        _sample(generator, (side**2, HIDDEN_SIZE)).requires_grad_(),
        _sample(generator, (PATCH_DIM, HIDDEN_SIZE), HIDDEN_SIZE).requires_grad_(),
        _sample(generator, (PATCH_DIM,), HIDDEN_SIZE).requires_grad_(),
    ]
    fp64_vars = [x.detach().double().requires_grad_() for x in strict_vars]
    actual = bagel_latent_embed_out(*strict_vars)
    expected = linear_reference(*fp64_vars)
    _check_accuracy(actual, expected, ws1)
    _compare_vjp(actual, expected, strict_vars, fp64_vars, _upstream(generator, actual), ws1)


@requires_cuda_bf16
def test_standalone_timestep_embedding_accuracy(ws1):
    generator = torch.Generator(device="cuda").manual_seed(435)
    args = _input_args([(32, 32)], generator)
    steps = args["timesteps"]
    params = [
        args[x].requires_grad_() for x in ("fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias")
    ]
    reference_params = [x.detach().double().requires_grad_() for x in params]
    actual = bagel_timestep_embed(steps, *params)
    expected = timestep_embed_reference(steps, *reference_params)
    _check_accuracy(actual, expected, ws1)
    _compare_vjp(actual, expected, params, reference_params, _upstream(generator, actual), ws1)


@requires_cuda_bf16
def test_strict_left_associated_sum():
    args = _zero_input_args()
    # Column 0 detects intermediate BF16 rounding. Column 1 detects reassociation.
    args["vae2llm_bias"][0] = 1
    args["fc2_bias"][0] = 2**-8
    args["pos_embed_table"][0, 0] = -1
    args["vae2llm_bias"][1] = 2**24
    args["fc2_bias"][1] = 1
    args["pos_embed_table"][0, 1] = -(2**24)
    actual = bagel_latent_embed_in(**args)
    expected = torch.zeros_like(actual)
    expected[0, 0] = 0.00390625
    assert _bit_diffs(actual, expected) == 0
    native_sum = (args["vae2llm_bias"] + args["fc2_bias"]) + args["pos_embed_table"][0]
    assert native_sum[0].item() == 0.0
    right = args["vae2llm_bias"].float() + (
        args["fc2_bias"].float() + args["pos_embed_table"][0].float()
    )
    assert right[1].item() == 1.0


@requires_cuda_bf16
def test_gemm_rounds_to_bf16_before_bias():
    # The exact dot product is halfway between adjacent BF16 values at 1.
    # Rounding first gives 1 - 1 = 0. A fused bias would leave 2**-8.
    args = _zero_input_args()
    args["packed_latent"][0, :2] = 1
    args["vae2llm_weight"][0, 0] = 1
    args["vae2llm_weight"][0, 1] = 2**-8
    args["vae2llm_bias"][0] = -1
    actual = bagel_latent_embed_in(**args)
    assert _bit_diffs(actual, torch.zeros_like(actual)) == 0


@requires_cuda_bf16
def test_fp32_positions_keep_precision_through_sum():
    args = _zero_input_args()
    args["pos_embed_table"] = args["pos_embed_table"].float()
    args["pos_embed_table"][0, 0] = 1 + 2**-8
    args["vae2llm_bias"][0] = -1
    actual = bagel_latent_embed_in(**args)
    expected = torch.zeros_like(actual)
    expected[0, 0] = 2**-8
    assert _bit_diffs(actual, expected) == 0


@requires_cuda_bf16
def test_cancellation_separates_gemm_profiles():
    from rl_engine.backends.cuda.model_specific.bagel.latent_embed_io import bagel_latent_backend

    args = _zero_input_args()
    args["packed_latent"].fill_(1)
    args["vae2llm_weight"][:, 0] = 256
    args["vae2llm_weight"][:, 1] = 1
    args["vae2llm_weight"][:, 32] = -256
    prebias = 0 if bagel_latent_backend() == "sm90" else 1
    without_bias = bagel_latent_embed_in(**args)
    assert _bit_diffs(without_bias, torch.full_like(without_bias, prebias)) == 0
    args["vae2llm_bias"].fill_(1)
    with_bias = bagel_latent_embed_in(**args)
    assert _bit_diffs(with_bias, torch.full_like(with_bias, prebias + 1)) == 0


@requires_cuda_bf16
@pytest.mark.parametrize("side", [32, 64])
def test_input_structured_vjp(side):
    # A token-mean random VJP can fit entirely below the WS1 absolute tolerance.
    # Use a single active cotangent and check every gradient element exactly.
    args = _zero_input_args(side)
    args["packed_latent"][-1, 0] = 2
    args["vae2llm_weight"][0, 0] = 3
    args["fc1_weight"][0, 0] = 1
    args["fc1_bias"][0] = -1  # cos(0) - 1 = 0, SiLU'(0) = 1/2
    args["fc1_bias"][1] = 1
    args["fc2_weight"][0, 0] = 4
    inputs = [args[name].requires_grad_() for name in INPUT_GRADS]
    y = bagel_latent_embed_in(**args)
    dy = torch.zeros_like(y)
    dy[-1, 0] = 1
    grads = torch.autograd.grad(y, inputs, dy)

    expected = {name: torch.zeros_like(args[name]) for name in INPUT_GRADS}
    expected["packed_latent"][-1, 0] = 3
    expected["vae2llm_weight"][0, 0] = 2
    expected["vae2llm_bias"][0] = 1
    expected["fc1_weight"][0, : FREQ_DIM // 2] = 2
    expected["fc1_bias"][0] = 2
    expected["fc2_weight"][0, 1] = 0.73046875  # BF16 round(SiLU(1))
    expected["fc2_bias"][0] = 1
    for name, actual in zip(INPUT_GRADS, grads, strict=True):
        assert _bit_diffs(actual, expected[name]) == 0, name


@requires_cuda_bf16
@pytest.mark.parametrize("rows", [4, 1024, 4096])
def test_output_head_structured_vjp_and_bias_left_fold(rows):
    def zeros(*shape):
        return torch.zeros(shape, dtype=BF16, device="cuda")

    x, w, b = zeros(rows, HIDDEN_SIZE), zeros(PATCH_DIM, HIDDEN_SIZE), zeros(PATCH_DIM)
    x[-1, 0], w[0, 0] = 2, 3
    for tensor in (x, w, b):
        tensor.requires_grad_()
    dy = zeros(rows, PATCH_DIM)
    dy[-4:, 0] = torch.tensor([2**24, 1, -(2**24), 1], dtype=BF16, device="cuda")
    actual = bagel_latent_embed_out(x, w, b)
    dx, dw, db = torch.autograd.grad(actual, (x, w, b), dy)
    expected_dx, expected_dw, expected_db = zeros(*x.shape), zeros(*w.shape), zeros(*b.shape)
    expected_dx[:, 0] = dy[:, 0] * 3
    expected_dw[0, 0], expected_db[0] = 2, 1
    assert _bit_diffs(dx, expected_dx) == 0
    assert _bit_diffs(dw, expected_dw) == 0
    assert _bit_diffs(db, expected_db) == 0


@requires_cuda_bf16
def test_batch_cfg_and_varlen_invariance():
    generator = torch.Generator(device="cuda").manual_seed(435)
    args = _input_args([(32, 32)], generator)
    common = {
        k: v for k, v in args.items() if k not in ("packed_latent", "timesteps", "grid_shapes")
    }
    out_w = _sample(generator, (PATCH_DIM, HIDDEN_SIZE), HIDDEN_SIZE)
    out_b = _sample(generator, (PATCH_DIM,), HIDDEN_SIZE)
    shapes = [(32, 32), (32, 32), (32, 32), (19, 23)]
    images = [_sample(generator, (16, 2 * h, 2 * w)) for h, w in shapes]
    times = [args["timesteps"]] * 3 + [torch.linspace(0, 1, 19 * 23, device="cuda", dtype=FP32)]
    # Hold the cotangent fixed as the batch changes. Its loss denominator
    # belongs to the caller and includes the same 1024 selected tokens.
    g_in = _upstream(generator, _sample(generator, (1024, HIDDEN_SIZE)))
    g_out = _upstream(generator, _sample(generator, (1024, PATCH_DIM)))
    hidden = [_sample(generator, (t.numel(), HIDDEN_SIZE)) for t in times]

    def run(order, *, uniform=False, id_dtype=None, padded=False):
        grids = [shapes[i] for i in order]
        batch = [images[i] for i in order]
        if padded:
            # The caller strips spatial padding before packing. Retain the padded strides.
            batch = [torch.nn.functional.pad(x, (1, 3), value=math.nan)[..., 1:-3] for x in batch]
        if uniform:
            packed = bagel_latent_pack(torch.stack(batch)).flatten(0, 1)
        else:
            packed = bagel_latent_pack_varlen(batch)
        steps = torch.cat([times[i] for i in order])
        decoder_rows = torch.cat([hidden[i] for i in order]).requires_grad_()
        external_ids = None
        if id_dtype is not None:
            external_ids = build_bagel_position_ids(grids, 64, device="cuda").to(id_dtype)
        start = sum(times[i].numel() for i in order[: order.index(0)])
        target = slice(start, start + times[0].numel())
        packed.requires_grad_()
        embedded = bagel_latent_embed_in(
            packed, steps, **common, grid_shapes=grids, position_ids=external_ids
        )[target]
        projected = bagel_latent_embed_out(decoder_rows, out_w, out_b)[target]
        d_packed, d_hidden = torch.autograd.grad(
            (embedded, projected), (packed, decoder_rows), (g_in, g_out)
        )
        return embedded, projected, d_packed[target], d_hidden[target]

    one = run([0], uniform=True)
    labels = ("embed in", "embed out", "dPacked", "dHidden")
    for order, options in (
        ([0, 1, 2], dict(uniform=True, id_dtype=torch.int32)),
        ([2, 0, 1], dict(uniform=True)),
        ([1, 2, 0], dict(uniform=True)),
        ([0, 3, 1], {}),
        ([3, 0, 1], dict(padded=True, id_dtype=torch.int64)),
        ([1, 3, 0], {}),
    ):
        for label, expected, actual in zip(labels, one, run(order, **options), strict=True):
            assert _bit_diffs(actual, expected) == 0, (order, label)
    unpacked = bagel_latent_embed_out(hidden[0], out_w, out_b, grid_shape=(32, 32))
    assert _bit_diffs(unpacked, unpack_reference(one[1][None], 32, 32)) == 0


@requires_hopper
def test_cublaslt_cold_start_split_k_guard():
    if not hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction_split_k"):
        pytest.skip("PyTorch lacks Split-K controls")
    code = """
import torch
from rl_engine.backends.cuda.gemm import det_gemm
from rl_engine.ops.packing.bagel_latent_io import bagel_latent_embed_out

assert det_gemm.det_gemm_backend() == "cublaslt_nosplitk"
assert not det_gemm._CUBLASLT_CONFIGURED
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k is True
x = torch.zeros(1, 3584, dtype=torch.bfloat16, device="cuda")
w = torch.zeros(64, 3584, dtype=x.dtype, device=x.device)
b = torch.ones(64, dtype=x.dtype, device=x.device)
observed = []
mm = torch.mm

def checked_mm(*args, **kwargs):
    observed.append(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    return mm(*args, **kwargs)

torch.mm = checked_mm
result = bagel_latent_embed_out(x, w, b)
assert observed == [False]
assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k is False
assert torch.equal(result.contiguous().view(torch.uint16), b[None].view(torch.uint16))
"""
    env = os.environ | {
        "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk",
        "CUBLAS_WORKSPACE_CONFIG": ":16:8",
        "CUBLASLT_WORKSPACE_SIZE": "1",
    }
    env.pop("RL_KERNEL_BAGEL_GEMM_BACKEND", None)
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr


@requires_cuda_bf16
def test_linear_with_bias_scopes_device_for_backend_and_gemm(monkeypatch):
    from rl_engine.backends.cuda.model_specific.bagel import latent_embed_io as cuda_io

    active_devices: list[torch.device] = []
    observed: dict[str, list[torch.device | None]] = {
        "backend": [],
        "fwd": [],
        "dx": [],
        "dw": [],
    }
    real_device_cls = torch.cuda.device

    class TrackedDevice(real_device_cls):
        def __init__(self, dev):
            super().__init__(dev)
            self._tracked_dev = torch.device(dev)

        def __enter__(self):
            active_devices.append(self._tracked_dev)
            return super().__enter__()

        def __exit__(self, *args):
            try:
                return super().__exit__(*args)
            finally:
                active_devices.pop()

    def wrap(key, fn):
        def inner(*args, **kwargs):
            observed[key].append(active_devices[-1] if active_devices else None)
            return fn(*args, **kwargs)

        return inner

    monkeypatch.setattr(torch.cuda, "device", TrackedDevice)
    monkeypatch.setattr(
        cuda_io, "bagel_latent_backend", wrap("backend", cuda_io.bagel_latent_backend)
    )
    monkeypatch.setattr(cuda_io.gemm, "linear", wrap("fwd", cuda_io.gemm.linear))
    monkeypatch.setattr(cuda_io.gemm, "input_gradient", wrap("dx", cuda_io.gemm.input_gradient))
    monkeypatch.setattr(cuda_io.gemm, "weight_gradient", wrap("dw", cuda_io.gemm.weight_gradient))

    x = torch.randn(4, 3584, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.randn(64, 3584, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    b = torch.randn(64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    y = bagel_latent_embed_out(x, w, b)
    y.sum().backward()

    expected = x.device
    assert observed["backend"] == [expected, expected]
    assert observed["fwd"] == [expected]
    assert observed["dx"] == [expected]
    assert observed["dw"] == [expected]


@requires_cuda_bf16
@pytest.mark.parametrize("requested", ["sm90", "cublaslt_nosplitk"])
def test_non_sm90_rejects_hopper_backends(monkeypatch, requested):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (8, 0))
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "auto")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", requested)
    x = torch.zeros(1, HIDDEN_SIZE, dtype=BF16, device="cuda")
    w = torch.zeros(PATCH_DIM, HIDDEN_SIZE, dtype=BF16, device="cuda")
    b = torch.zeros(PATCH_DIM, dtype=BF16, device="cuda")
    with pytest.raises(RuntimeError, match="requires SM90"):
        bagel_latent_embed_out(x, w, b)


@pytest.mark.parametrize(
    "shared,bagel",
    [
        ("sm90", "triton"),
        ("cublaslt_nosplitk", "triton"),
        ("cuda", "cublaslt"),
        ("cublaslt", "sm90"),
    ],
)
def test_conflicting_backend_pins_fail_closed(monkeypatch, shared, bagel):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", shared)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", bagel)
    with pytest.raises(RuntimeError, match="conflicts with RL_KERNEL_DET_GEMM_BACKEND"):
        bagel_latent_backend_id()


@requires_hopper
@pytest.mark.parametrize(
    "shared,bagel,expected",
    [
        ("sm90", "auto", "rlkernel.det_gemm.sm90.v1"),
        ("cuda", "sm90", "rlkernel.det_gemm.sm90.v1"),
        ("cublaslt_nosplitk", "cublaslt", "rlkernel.det_gemm.cublaslt_nosplitk.v1"),
        ("auto", "triton", "rlkernel.det_gemm.triton_nosplitk_cuda.v1"),
    ],
)
def test_backend_id_matches_pins(monkeypatch, shared, bagel, expected):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", shared)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", bagel)
    assert bagel_latent_backend_id(torch.device("cuda")) == expected


@requires_hopper
def test_backend_change_between_passes_fails_closed(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
    x = torch.zeros(1, HIDDEN_SIZE, dtype=BF16, device="cuda", requires_grad=True)
    w = torch.zeros(PATCH_DIM, HIDDEN_SIZE, dtype=BF16, device="cuda")
    b = torch.zeros(PATCH_DIM, dtype=BF16, device="cuda")
    y = bagel_latent_embed_out(x, w, b)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "auto")
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="backend changed between passes"):
        y.sum().backward()


@requires_cuda_bf16
def test_explicit_triton_backend_and_shared_env_isolation(monkeypatch, ws1):
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend
    from rl_engine.backends.cuda.model_specific.bagel.latent_embed_io import bagel_latent_backend

    monkeypatch.delenv("RL_KERNEL_BAGEL_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="RL_KERNEL_BAGEL_GEMM_BACKEND=triton"):
        bagel_latent_backend()

    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    assert bagel_latent_backend() == "triton"
    assert det_gemm_backend() in {"sm90", "cublaslt_nosplitk"}

    generator = torch.Generator(device="cuda").manual_seed(435)
    args = _input_args([(8, 8)], generator)
    strict_vars = [args[name].requires_grad_() for name in INPUT_GRADS]
    fp64_vars = [x.detach().double().requires_grad_() for x in strict_vars]
    ref_args = args | dict(zip(INPUT_GRADS, fp64_vars, strict=True))
    actual = bagel_latent_embed_in(**args)
    expected = BagelLatentEmbedIOReference().forward(**ref_args)
    _check_accuracy(actual, expected, ws1)
    _compare_vjp(actual, expected, strict_vars, fp64_vars, _upstream(generator, actual), ws1)


@requires_cuda_bf16
def test_timestep_silu_backward_matches_cuda_multiply_order():
    w1 = torch.zeros((HIDDEN_SIZE, FREQ_DIM), device="cuda", dtype=BF16)
    b1 = torch.zeros((HIDDEN_SIZE,), device="cuda", dtype=BF16)
    b1[0] = 0.0078125
    b1.requires_grad_()
    w2 = torch.zeros((HIDDEN_SIZE, HIDDEN_SIZE), device="cuda", dtype=BF16)
    w2[0, 0] = 1.0
    b2 = torch.zeros((HIDDEN_SIZE,), device="cuda", dtype=BF16)
    y = bagel_timestep_embed(torch.zeros((1,), device="cuda", dtype=FP32), w1, b1, w2, b2)
    dy = torch.zeros_like(y)
    dy[0, 0] = 1.5
    (db1,) = torch.autograd.grad(y, (b1,), dy)
    assert db1[0].item() == 0.7578125


@requires_cuda_bf16
def test_sm90_candidate_rejects_non_sm90_and_triton(monkeypatch):
    args = Namespace(op="bagel_latent_embed_io", candidate="cuda-sm90", arch_key="sm90")
    candidate = make_candidate(args)
    generator = torch.Generator(device="cuda").manual_seed(435)
    inputs = _input_args([(2, 2)], generator)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (8, 0))
    with pytest.raises(RuntimeError, match="requires an NVIDIA Hopper"):
        candidate.fn(**inputs)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: (9, 0))
    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "triton")
    with pytest.raises(RuntimeError, match="refuses the Triton backend"):
        candidate.fn(**inputs)


def test_reference_rejects_mismatched_timesteps_and_grid_token_counts():
    ref = BagelLatentEmbedIOReference()
    args = {
        "packed_latent": torch.ones((2, PATCH_DIM), dtype=torch.float64, requires_grad=True),
        "timesteps": torch.tensor([0.25, 0.75], dtype=FP32),
        "vae2llm_weight": torch.zeros((HIDDEN_SIZE, PATCH_DIM), dtype=torch.float64),
        "vae2llm_bias": torch.zeros((HIDDEN_SIZE,), dtype=torch.float64),
        "fc1_weight": torch.zeros((HIDDEN_SIZE, FREQ_DIM), dtype=torch.float64),
        "fc1_bias": torch.zeros((HIDDEN_SIZE,), dtype=torch.float64),
        "fc2_weight": torch.zeros((HIDDEN_SIZE, HIDDEN_SIZE), dtype=torch.float64),
        "fc2_bias": torch.zeros((HIDDEN_SIZE,), dtype=torch.float64),
        "pos_embed_table": torch.zeros((16, HIDDEN_SIZE), dtype=BF16),
        "grid_shapes": [(1, 2)],
    }
    # Valid FP64 inputs succeed and preserve FP64 gradients.
    out = ref.forward(**args)
    assert out.shape == (2, HIDDEN_SIZE) and out.dtype == torch.float64
    (d_packed,) = torch.autograd.grad(out.sum(), (args["packed_latent"],))
    assert d_packed.dtype == torch.float64

    # Single timestep must not broadcast onto two packed tokens.
    with pytest.raises(ValueError, match="one value per latent token"):
        ref.forward(**(args | {"timesteps": torch.tensor([0.5], dtype=FP32)}))

    # Single-position grid must not broadcast onto two packed tokens.
    with pytest.raises(ValueError, match="grid_shapes describe 1 tokens, expected 2"):
        ref.forward(**(args | {"grid_shapes": [(1, 1)]}))

    # Out-of-bounds grid against the 4x4 table must fail closed.
    with pytest.raises(ValueError, match="must fit within a 4 x 4 table"):
        ref.forward(**(args | {"grid_shapes": [(5, 1)]}))

    # Single-column pos_embed_table must not broadcast across HIDDEN_SIZE.
    with pytest.raises(ValueError, match=f"pos_embed_table must have {HIDDEN_SIZE} columns"):
        ref.forward(**(args | {"pos_embed_table": torch.zeros((4, 1), dtype=BF16)}))

    # Linear bias/weight/input widths must match the BAGEL contract instead of broadcasting.
    with pytest.raises(ValueError, match="vae2llm_bias must have shape"):
        ref.forward(**(args | {"vae2llm_bias": torch.ones((1,), dtype=torch.float64)}))
    with pytest.raises(ValueError, match="packed_latent must have shape"):
        ref.forward(
            **(
                args
                | {
                    "packed_latent": torch.ones((2, 1), dtype=torch.float64),
                    "vae2llm_weight": torch.zeros((HIDDEN_SIZE, 1), dtype=torch.float64),
                }
            )
        )
    with pytest.raises(ValueError, match="fc1_weight must have shape"):
        ref.forward(
            **(
                args
                | {
                    "fc1_weight": torch.zeros((1, FREQ_DIM), dtype=torch.float64),
                    "fc1_bias": torch.zeros((1,), dtype=torch.float64),
                    "fc2_weight": torch.zeros((HIDDEN_SIZE, 1), dtype=torch.float64),
                }
            )
        )


@requires_cuda_bf16
def test_pack_unpack_triton_kernel_widens_program_id_before_multiply():
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.model_specific.bagel.latent_pack_unpack import (
        _permute_latents,
    )

    x = torch.randn((1, 16, 4, 4), device="cuda", dtype=BF16)
    y = torch.empty((1, 4, 64), device="cuda", dtype=BF16)
    compiled = _permute_latents[(1,)](x, y, x.numel(), 2, 2, 2, 16, False, 256)
    ttir = compiled.asm["ttir"]
    pid_line = next(line for line in ttir.splitlines() if "tt.get_program_id x" in line)
    pid_var = pid_line.split("=")[0].strip()
    ext_line = next(
        line for line in ttir.splitlines() if f"arith.extsi {pid_var} : i32 to i64" in line
    )
    ext_var = ext_line.split("=")[0].strip()
    assert any(f"arith.muli {ext_var}," in line and ": i64" in line for line in ttir.splitlines())
