# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Public interfaces: native CPU checks and Triton GPU checks."""

import importlib

import pytest
import torch

from rl_engine.reference.norm.fused_add_rmsnorm import NativeFusedAddRMSNormOp
from tests.helpers.tensor_checks import assert_bitwise

# Each case specifies (x dtype, residual dtype, weight dtype).
_DTYPES = [
    (torch.float32, torch.float32, torch.float32),
    (torch.float16, torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16, torch.float32),
    (torch.bfloat16, torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.bfloat16, torch.float32),
    (torch.float32, torch.float16, torch.float16),
]


@pytest.fixture(scope="module")
def triton_module():
    if not torch.cuda.is_available():
        pytest.skip("A CUDA or ROCm GPU is required")
    triton = pytest.importorskip("triton")
    if not hasattr(triton, "jit"):
        pytest.skip("A working Triton runtime is required; type stubs are insufficient")
    return importlib.import_module("rl_engine.backends.shared.triton.norm.fused_add_rmsnorm")


@pytest.fixture(params=["native", "triton"])
def implementation(request):
    if request.param == "native":
        return NativeFusedAddRMSNormOp(), "cpu"
    module = request.getfixturevalue("triton_module")
    return module.TritonFusedAddRMSNormOp(), "cuda"


def _rand(shape, seed, *, device="cpu", dtype=torch.float32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(
        device=device, dtype=dtype
    )


def _inputs(shape, dtypes, device, *, noncontiguous=False):
    inputs = []
    for seed, (tensor_shape, dtype) in enumerate(
        zip((shape, shape, (shape[-1],)), dtypes, strict=True), start=100
    ):
        if noncontiguous:
            padded_shape = (*tensor_shape[:-1], 2 * tensor_shape[-1])
            value = _rand(padded_shape, seed, device=device, dtype=dtype)[..., ::2]
        else:
            value = _rand(tensor_shape, seed, device=device, dtype=dtype)
        inputs.append(value.requires_grad_(True))
    return tuple(inputs)


def _fp64_reference(x, residual, weight, eps):
    # Compute RMSNorm in FP64 while preserving both model rounding points.
    updated = (x.double() + residual.double()).to(torch.result_type(x, residual))
    values = updated.double()
    denominator = (values.square().mean(dim=-1, keepdim=True) + eps).sqrt()
    return ((values / denominator) * weight.double()).to(updated.dtype), updated


def _backward(outputs, inputs, upstream, branch, **kwargs):
    y, updated_residual = outputs
    grad_y, grad_updated_residual = upstream
    match branch:
        case "both":
            selected_outputs = (y, updated_residual)
            selected_upstream = (grad_y, grad_updated_residual)
        case "y_only":
            selected_outputs = (y,)
            selected_upstream = (grad_y,)
        case "residual_only":
            selected_outputs = (updated_residual,)
            selected_upstream = (grad_updated_residual,)
        case _:
            raise ValueError(f"Unknown output branch: {branch}")
    gradients = torch.autograd.grad(
        outputs=selected_outputs,
        inputs=inputs,
        grad_outputs=selected_upstream,
        allow_unused=True,
        **kwargs,
    )
    return tuple(
        torch.zeros_like(value) if gradient is None else gradient
        for value, gradient in zip(inputs, gradients, strict=True)
    )


def _assert_close(actual, expected):
    tolerance = {torch.float32: 2e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}[actual.dtype]
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("shape", [(7,), (3, 7), (33, 129), (2, 3, 2688), (2, 0, 7)])
@pytest.mark.parametrize("dtypes", _DTYPES)
@pytest.mark.parametrize("branch", ["both", "y_only", "residual_only"])
def test_public_forward_backward_against_fp64(implementation, shape, dtypes, branch):
    op, device = implementation
    inputs = _inputs(shape, dtypes, device)
    upstream = tuple(_rand(shape, seed, device=device) for seed in (110, 111))
    actual = op(*inputs, eps=1e-5)
    expected = _fp64_reference(*inputs, eps=1e-5)
    for output, reference in zip(actual, expected, strict=True):
        assert output.shape == shape
        assert output.dtype == torch.result_type(inputs[0], inputs[1])
        _assert_close(output, reference)
    actual_gradients = _backward(actual, inputs, upstream, branch)
    expected_gradients = _backward(expected, inputs, upstream, branch)
    for value, gradient, reference in zip(
        inputs, actual_gradients, expected_gradients, strict=True
    ):
        assert gradient.shape == value.shape
        assert gradient.dtype == value.dtype
        _assert_close(gradient, reference)
    if branch == "residual_only":
        assert torch.equal(actual_gradients[0], upstream[1].to(inputs[0].dtype))
        assert torch.equal(actual_gradients[1], upstream[1].to(inputs[1].dtype))
        assert torch.equal(actual_gradients[2], torch.zeros_like(inputs[2]))


@pytest.mark.parametrize("dtypes", _DTYPES)
@pytest.mark.parametrize("branch", ["both", "y_only", "residual_only"])
def test_native_and_triton_match_from_independent_forward_passes(triton_module, dtypes, branch):
    """Check both saved statistics and all five public results on the same device."""
    shape = (2, 3, 2688)
    inputs = _inputs(shape, dtypes, "cuda", noncontiguous=True)
    with torch.no_grad():
        # The exact sum 911 * 0.75**2 separates FP32 division by 2688 from
        # multiplication by its rounded reciprocal, even after BF16 output rounding.
        x, residual, weight = inputs
        x[0, 0].zero_()
        x[0, 0, :911] = 0.75
        residual[0, 0].zero_()
        weight[0] = 1.1484375
    upstream = tuple(_rand(shape, seed, device="cuda") for seed in (112, 113))
    native = NativeFusedAddRMSNormOp()(*inputs)
    triton = triton_module.TritonFusedAddRMSNormOp()(*inputs)
    assert_bitwise(
        triton[0].grad_fn.saved_tensors[1], native[0].grad_fn.saved_tensors[1], "inverse_rms"
    )
    expected = native + _backward(native, inputs, upstream, branch)
    actual = triton + _backward(triton, inputs, upstream, branch)
    names = ("y", "updated_residual", "grad_x", "grad_residual", "grad_weight")
    for name, value, reference in zip(names, actual, expected, strict=True):
        assert_bitwise(value, reference, name)


@pytest.mark.parametrize("dtypes", _DTYPES)
def test_noncontiguous_inputs_and_upstream_gradients(implementation, dtypes):
    op, device = implementation
    shape = (3, 7)
    inputs = _inputs(shape, dtypes, device, noncontiguous=True)
    assert all(not value.is_contiguous() for value in inputs)
    upstream = tuple(_rand((3, 14), seed, device=device)[:, ::2] for seed in (120, 121))
    actual = op(*inputs)
    expected = _fp64_reference(*inputs, eps=1e-5)
    for output, reference in zip(actual, expected, strict=True):
        _assert_close(output, reference)
    for gradient, reference in zip(
        _backward(actual, inputs, upstream, "both"),
        _backward(expected, inputs, upstream, "both"),
        strict=True,
    ):
        _assert_close(gradient, reference)


@pytest.mark.parametrize("trainable", [0, 1, 2])
def test_only_one_input_requires_grad(implementation, trainable):
    op, device = implementation
    inputs = _inputs((3, 7), _DTYPES[0], device)
    for index, value in enumerate(inputs):
        value.requires_grad_(index == trainable)
    outputs = op(*inputs)
    (outputs[0].sum() + outputs[1].sum()).backward()
    assert inputs[trainable].grad is not None
    for index, value in enumerate(inputs):
        if index != trainable:
            assert value.grad is None


def test_backward_is_first_order_only(implementation):
    """The explicit VJP must reject a second derivative on both backends."""
    op, device = implementation
    x, residual, weight = _inputs((3, 7), _DTYPES[0], device)
    y, _ = op(x, residual, weight)
    upstream = torch.ones_like(y, requires_grad=True)
    (grad_x,) = torch.autograd.grad(y, x, upstream, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad_x.sum().backward()


@pytest.mark.parametrize("eps", [0.0, -1e-5, float("nan"), float("inf")])
def test_invalid_epsilon(implementation, eps):
    op, device = implementation
    with pytest.raises(ValueError, match="eps"):
        op(*_inputs((3, 7), _DTYPES[0], device), eps=eps)


@pytest.mark.parametrize("invalid_input", [0, 1, 2])
def test_unsupported_input_dtype(implementation, invalid_input):
    op, device = implementation
    inputs = list(_inputs((3, 7), _DTYPES[0], device))
    inputs[invalid_input] = inputs[invalid_input].detach().to(torch.int64)
    with pytest.raises(TypeError, match="dtype"):
        op(*inputs)


@pytest.mark.parametrize(
    "shapes,match",
    [
        (((), (), (1,)), "D > 0"),
        (((2, 0), (2, 0), (0,)), "D > 0"),
        (((2, 7), (1, 7), (7,)), "residual"),
        (((2, 7), (2, 7), (1, 7)), "weight"),
        (((2, 7), (2, 7), (8,)), "weight"),
    ],
)
def test_invalid_shapes(implementation, shapes, match):
    op, device = implementation
    inputs = tuple(torch.zeros(shape, device=device) for shape in shapes)
    with pytest.raises(ValueError, match=match):
        op(*inputs)


def test_native_rejects_mismatched_devices():
    x = torch.zeros(2, 7)
    with pytest.raises(ValueError, match="same device"):
        NativeFusedAddRMSNormOp()(x, torch.empty_like(x, device="meta"), torch.ones(7))


@pytest.mark.parametrize("dtypes", _DTYPES)
def test_forward_reuses_residual_output_and_saves_fp32_row_statistics(triton_module, dtypes):
    inputs = _inputs((2, 3, 2688), dtypes, "cuda", noncontiguous=True)
    outputs = triton_module.TritonFusedAddRMSNormOp()(*inputs)
    saved_residual, inverse_rms, saved_weight = outputs[0].grad_fn.saved_tensors

    # Save the residual output itself, without retaining or copying the two inputs.
    assert saved_residual.data_ptr() == outputs[1].data_ptr()
    assert saved_residual.shape == inputs[0].shape
    expected_sum = inputs[0] + inputs[1]
    assert saved_residual.dtype == expected_sum.dtype
    assert torch.equal(saved_residual, expected_sum)
    assert inverse_rms.shape == (6,)
    assert inverse_rms.dtype == torch.float32
    assert inverse_rms.device == inputs[0].device
    assert torch.equal(saved_weight, inputs[2])

    # Independent FP64 statistics check also covers non-power-of-two row widths.
    updated_fp64 = expected_sum.double()
    expected = (updated_fp64.square().mean(dim=-1) + 1e-5).rsqrt().reshape(-1)
    torch.testing.assert_close(inverse_rms.double(), expected, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize(
    "residual_dtype,expected_sum,expected_y",
    [(torch.bfloat16, 256.0, 12.5625), (torch.float32, 257.0, 12.5)],
)
def test_residual_precision_controls_normalization(
    implementation, residual_dtype, expected_sum, expected_y
):
    """At D=2688 the first feature's rounding changes the second feature's output."""
    op, device = implementation
    x = torch.zeros((1, 2688), device=device, dtype=torch.bfloat16)
    x[0, 0], x[0, 1] = 256, 64
    residual = torch.zeros_like(x, dtype=residual_dtype)
    residual[0, 0] = 1
    weight = torch.ones(2688, device=device, dtype=torch.float32)

    y, updated = op(x, residual, weight)
    assert y.dtype == updated.dtype == residual_dtype
    assert updated[0, 0].item() == expected_sum
    assert y[0, 1].to(torch.bfloat16).item() == expected_y


@pytest.mark.parametrize(
    "residual_dtype,expected_grad", [(torch.bfloat16, 0.0), (torch.float32, 2**-8)]
)
def test_norm_gradient_rounds_before_residual_gradient(
    implementation, residual_dtype, expected_grad
):
    """The norm path gives 1 + 2**-8, which rounds to 1 in BF16 before adding -1."""
    op, device = implementation
    x = torch.zeros((1, 2), device=device, dtype=torch.bfloat16, requires_grad=True)
    residual = torch.zeros_like(x, dtype=residual_dtype, requires_grad=True)
    weight = torch.full((2,), 1 + 2**-8, device=device, dtype=torch.float32)
    y, updated = op(x, residual, weight, eps=1.0)
    gradients = torch.autograd.grad(
        (y, updated), (x, residual), (torch.ones_like(y), -torch.ones_like(updated))
    )
    for gradient in gradients:
        assert torch.equal(gradient, torch.full_like(gradient, expected_grad))


def test_modifying_saved_residual_output_is_detected(implementation):
    op, device = implementation
    inputs = _inputs((3, 7), _DTYPES[0], device)
    y, updated_residual = op(*inputs)
    with torch.no_grad():
        updated_residual.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


@pytest.mark.parametrize("eps", [1e-5, 1e-3])
def test_repeated_backward_preserves_saved_tensors(triton_module, eps):
    inputs = _inputs((65, 129), _DTYPES[0], "cuda", noncontiguous=True)
    op = triton_module.TritonFusedAddRMSNormOp()
    outputs = op(*inputs, eps=eps)
    saved = outputs[0].grad_fn.saved_tensors
    before = tuple(value.clone() for value in saved)
    upstream = tuple(_rand((65, 129), seed, device="cuda") for seed in (130, 131))
    first = _backward(outputs, inputs, upstream, "both", retain_graph=True)
    second = _backward(outputs, inputs, upstream, "both")
    for lhs, rhs in zip(first, second, strict=True):
        assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))
    for lhs, rhs in zip(saved, before, strict=True):
        assert torch.equal(lhs.contiguous().view(torch.uint8), rhs.contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_train_inference_and_row_invariance(triton_module, dtype):
    op = triton_module.TritonFusedAddRMSNormOp()
    inputs = _inputs((7, 2688), (dtype, dtype, torch.float32), "cuda")
    outputs = op(*inputs)
    inverse_rms = outputs[0].grad_fn.saved_tensors[1]
    for context in (torch.no_grad(), torch.inference_mode()):
        with context:
            inference_outputs = op(*inputs)
        for training, inference in zip(outputs, inference_outputs, strict=True):
            assert not inference.requires_grad
            assert torch.equal(training.view(torch.uint8), inference.view(torch.uint8))

    upstream = tuple(_rand((7, 2688), seed, device="cuda") for seed in (140, 141))
    full_gradients = _backward(outputs, inputs, upstream, "both")
    order = torch.tensor([5, 2, 0], device="cuda")
    subset_inputs = tuple(value[order].detach().requires_grad_(True) for value in inputs[:2])
    subset_inputs += (inputs[2].detach().requires_grad_(True),)
    subset_outputs = op(*subset_inputs)
    subset_inverse_rms = subset_outputs[0].grad_fn.saved_tensors[1]
    assert torch.equal(inverse_rms[order].view(torch.uint8), subset_inverse_rms.view(torch.uint8))
    subset_gradients = _backward(
        subset_outputs, subset_inputs, tuple(value[order] for value in upstream), "both"
    )
    for full, subset in zip(outputs, subset_outputs, strict=True):
        assert torch.equal(full[order].view(torch.uint8), subset.view(torch.uint8))
    # Weight gradients sum different logical rows; compare only the per-row input gradients.
    for full, subset in zip(full_gradients[:2], subset_gradients[:2], strict=True):
        assert torch.equal(full[order].view(torch.uint8), subset.view(torch.uint8))


def test_launches_use_input_device_and_restore_current_device(triton_module):
    if torch.cuda.device_count() < 2:
        pytest.skip("Two GPUs are required to check a noncurrent input device")
    with torch.cuda.device(0):
        inputs = _inputs((3, 2688), _DTYPES[2], "cuda:1")
        upstream = tuple(_rand((3, 2688), seed, device="cuda:1") for seed in (150, 151))
        expected = _fp64_reference(*inputs, 1e-5)

        op = triton_module.TritonFusedAddRMSNormOp()
        outputs = op(*inputs)
        assert torch.cuda.current_device() == 0
        gradients = _backward(outputs, inputs, upstream, "both")
        assert torch.cuda.current_device() == 0
        expected_gradients = _backward(expected, inputs, upstream, "both")
        for actual, reference in zip(
            outputs + gradients, expected + expected_gradients, strict=True
        ):
            assert actual.device == torch.device("cuda:1")
            _assert_close(actual, reference)


def test_triton_rejects_cpu_inputs(triton_module):
    with pytest.raises(ValueError, match="device"):
        triton_module.TritonFusedAddRMSNormOp()(*_inputs((3, 7), _DTYPES[0], "cpu"))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [8, 9, 32, 33, 16383, 16384, 16385])
def test_flattened_rows_match_native_and_preserve_consistency(triton_module, dtype, rows):
    shape = (1, rows, 2688)
    inputs = _inputs(shape, (dtype, dtype, torch.float32), "cuda")
    upstream = tuple(_rand(shape, seed, device="cuda") for seed in (190, 191))
    op = triton_module.TritonFusedAddRMSNormOp()
    actual = op(*inputs)
    gradients = _backward(actual, inputs, upstream, "both", retain_graph=True)
    direct_gradients = triton_module._launch_fused_add_rmsnorm_bwd(
        *actual[0].grad_fn.saved_tensors,
        *upstream,
        x_dtype=dtype,
        residual_dtype=dtype,
    )
    for lhs, rhs in zip(gradients, direct_gradients, strict=True):
        assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))

    expected = NativeFusedAddRMSNormOp()(*inputs)
    expected_gradients = _backward(expected, inputs, upstream, "both")
    for lhs, rhs in zip(actual + gradients[:2], expected + expected_gradients[:2], strict=True):
        _assert_close(lhs, rhs)
    torch.testing.assert_close(
        gradients[2], expected_gradients[2], rtol=2e-5, atol=2e-5 * rows**0.5
    )
    for context in (torch.no_grad(), torch.inference_mode()):
        with context:
            inferred = op(*inputs)
        for lhs, rhs in zip(actual, inferred, strict=True):
            assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))

    # A smaller microbatch preserves per-row arithmetic; its weight sum covers fewer rows.
    subset_inputs = tuple(t[:, :3].detach().requires_grad_(True) for t in inputs[:2]) + (inputs[2],)
    subset = op(*subset_inputs)
    subset_gradients = _backward(subset, subset_inputs, tuple(g[:, :3] for g in upstream), "both")
    for full, part in zip(actual + gradients[:2], subset + subset_gradients[:2], strict=True):
        assert torch.equal(full[:, :3].contiguous().view(torch.uint8), part.view(torch.uint8))

    repeated = _backward(actual, inputs, upstream, "both")
    for lhs, rhs in zip(gradients, repeated, strict=True):
        assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reusing_op_preserves_saved_tensors_and_row_results(triton_module, dtype):
    inputs = _inputs((257, 129), (dtype, dtype, torch.float32), "cuda")
    upstream = tuple(_rand((257, 129), seed, device="cuda") for seed in (180, 181))
    op = triton_module.TritonFusedAddRMSNormOp()
    outputs = op(*inputs)
    saved_before = tuple(t.clone() for t in outputs[0].grad_fn.saved_tensors)
    first = _backward(outputs, inputs, upstream, "both", retain_graph=True)
    reference = _fp64_reference(*inputs, eps=1e-5)
    gradients = _backward(reference, inputs, upstream, "both")
    for actual, expected in zip(outputs + first[:2], reference + gradients[:2], strict=True):
        _assert_close(actual, expected)
    torch.testing.assert_close(first[2], gradients[2].float(), rtol=2e-5, atol=2e-5 * 257**0.5)

    for context in (torch.no_grad(), torch.inference_mode()):
        with context:
            inference = op(*inputs)
        for training, inferred in zip(outputs, inference, strict=True):
            assert torch.equal(training.view(torch.uint8), inferred.view(torch.uint8))
    order = torch.tensor([256, 128, 1], device="cuda")
    subset_inputs = tuple(t[order].detach().requires_grad_(True) for t in inputs[:2]) + (inputs[2],)
    subset = op(*subset_inputs)
    for original, selected in zip(outputs, subset, strict=True):
        assert torch.equal(original[order].view(torch.uint8), selected.view(torch.uint8))
    subset_grads = _backward(subset, subset_inputs, tuple(t[order] for t in upstream), "both")
    for original, selected in zip(first[:2], subset_grads[:2], strict=True):
        assert torch.equal(original[order].view(torch.uint8), selected.view(torch.uint8))

    second = _backward(outputs, inputs, upstream, "both", retain_graph=True)
    for original, repeated in zip(first, second, strict=True):
        assert torch.equal(original.view(torch.uint8), repeated.view(torch.uint8))
    for before, after in zip(saved_before, outputs[0].grad_fn.saved_tensors, strict=True):
        assert torch.equal(before.view(torch.uint8), after.view(torch.uint8))


@pytest.mark.filterwarnings("error:.*AccumulateGrad.*:UserWarning")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(16384, 2688), (65, 129)])
@pytest.mark.parametrize("mode", ["backward", "forward_backward"])
def test_public_graph_replay_matches_eager_without_mutating_live_graph(
    triton_module, dtype, shape, mode
):
    op = triton_module.TritonFusedAddRMSNormOp()
    inputs = _inputs(shape, (dtype, dtype, torch.float32), "cuda")
    upstream = tuple(_rand(shape, seed, device="cuda") for seed in (190, 191))
    eager_outputs = op(*inputs)
    eager_grads = torch.autograd.grad(eager_outputs, inputs, upstream, retain_graph=True)
    expected = eager_grads if mode == "backward" else eager_outputs + eager_grads

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Fresh leaves isolate AccumulateGrad stream metadata from the live eager graph.
        leaves = tuple(value.detach().requires_grad_(True) for value in inputs)
        prebuilt = op(*leaves) if mode == "backward" else None

        def call():
            outputs = prebuilt if prebuilt is not None else op(*leaves)
            gradients = torch.autograd.grad(
                outputs, leaves, upstream, retain_graph=prebuilt is not None
            )
            return gradients if mode == "backward" else outputs + gradients

        for _ in range(3):
            call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = call()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference in zip(captured, expected, strict=True):
            assert actual.shape == reference.shape and actual.dtype == reference.dtype
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))

    repeated = torch.autograd.grad(eager_outputs, inputs, upstream)
    for actual, reference in zip(repeated, eager_grads, strict=True):
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
