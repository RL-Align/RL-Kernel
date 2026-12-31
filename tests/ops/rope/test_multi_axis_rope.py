# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Accuracy is independent FP64 complex algebra; invariance compares raw bytes."""

import gc

import pytest
import torch

from rl_engine.ops.rope.multi_axis_rope import (
    build_multi_axis_cos_sin,
    get_multi_axis_rope_op,
    multi_axis_rope,
    multi_axis_rope_readback,
)

AXES_DIMS = (16, 56, 56)
THETA = 10000
MIN_POSITION = -1024
MAX_POSITION = 8191


def build_tables(
    positions,
    *,
    axes_dims=AXES_DIMS,
    theta=THETA,
    min_position=MIN_POSITION,
    max_position=MAX_POSITION,
    device=None,
):
    return build_multi_axis_cos_sin(
        positions,
        axes_dims=axes_dims,
        theta=theta,
        min_position=min_position,
        max_position=max_position,
        device=device,
    )


def assert_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def complex_reference(x, cos, sin, *, transpose=False):
    half = x.shape[-1] // 2
    pairs = x.double().reshape(*x.shape[:-1], half, 2)
    z = torch.view_as_complex(pairs.contiguous())
    phase = torch.complex(cos.double(), sin.double()).unsqueeze(-2)
    if transpose:
        phase = phase.conj()
    return torch.view_as_real(z * phase).flatten(-2)


def _require_gpu_backends(*backends):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA required")
    if "cuda" in backends:
        from rl_engine.backends.cuda.rope.multi_axis_rope import native_available

        if not native_available():
            pytest.skip("native CUDA multi_axis_rope extension required")
    if "triton" in backends:
        pytest.importorskip("triton")


@pytest.fixture(params=["reference", "cuda", "triton"])
def implementation(request):
    backend = request.param
    device = "cpu" if backend == "reference" else "cuda"
    if device == "cuda":
        _require_gpu_backends(backend)
    return get_multi_axis_rope_op(backend, device=device), device


def inputs(device, dtype=torch.float32, *, batch=2, seq=7, heads=3, batched=False, dim=128):
    generator = torch.Generator().manual_seed(386)
    x = torch.randn(batch, seq, heads, dim, generator=generator).to(device, dtype)
    shape = (batch, seq, 3) if batched else (seq, 3)
    pos = torch.randint(-42, 53, shape, generator=generator)
    cos, sin = build_tables(pos, device=device)
    return x, cos, sin


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batched", [False, True])
def test_forward_backward_accuracy(implementation, dtype, batched):
    op, device = implementation
    x, cos, sin = inputs(device, dtype, batched=batched)
    x.requires_grad_()
    grad = torch.randn_like(x)
    result = op(x, cos, sin)
    dx = torch.autograd.grad(result, x, grad)[0]
    tolerance = {torch.float32: 8e-7, torch.float16: 0.002, torch.bfloat16: 0.02}[dtype]
    c = cos if batched else cos.unsqueeze(0).expand(x.shape[0], -1, -1)
    s = sin if batched else sin.unsqueeze(0).expand(x.shape[0], -1, -1)
    torch.testing.assert_close(
        result.double(), complex_reference(x, c, s), atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        dx.double(),
        complex_reference(grad, c, s, transpose=True),
        atol=tolerance,
        rtol=tolerance,
    )


def test_adjacent_pair_layout_not_rotate_half(implementation):
    op, device = implementation
    x = torch.arange(128, dtype=torch.float32, device=device).reshape(1, 1, 1, 128)
    cos = torch.zeros(1, 64, device=device)
    sin = torch.ones_like(cos)
    y = op(x, cos, sin)
    assert_bits(y[..., 0::2], -x[..., 1::2])
    assert_bits(y[..., 1::2], x[..., 0::2])


def test_general_even_head_width_on_reference():
    positions = torch.zeros(5, 3, dtype=torch.int64)
    cos, sin = build_tables(positions, axes_dims=(16, 16, 32))
    assert cos.shape == sin.shape == (5, 32)
    x = torch.randn(1, 5, 2, 64)
    op = get_multi_axis_rope_op("reference")
    y = op(x, cos, sin)
    torch.testing.assert_close(y.double(), complex_reference(x, cos, sin), atol=8e-7, rtol=8e-7)


def test_table_builder_matches_independent_upstream_reference():
    axes_dims = (8, 12, 16)
    positions = torch.tensor(
        [
            [0, 0, 0],
            [1, -1, -2],
            [-1024, 4096, 8191],
            [-17, 53, -42],
        ],
        dtype=torch.int64,
    )
    cos, sin = build_tables(positions, axes_dims=axes_dims)
    cos_parts = []
    sin_parts = []
    for axis, dim in enumerate(axes_dims):
        inv_freq = 1.0 / torch.pow(
            torch.tensor(float(THETA)),
            torch.arange(0, dim, 2, dtype=torch.float32).div(dim),
        )
        freqs = torch.outer(positions[:, axis].to(torch.float32), inv_freq)
        cis = torch.polar(torch.ones_like(freqs), freqs)
        cos_parts.append(cis.real)
        sin_parts.append(cis.imag)
    assert_bits(cos, torch.cat(cos_parts, dim=-1))
    assert_bits(sin, torch.cat(sin_parts, dim=-1))
    assert cos[0].tolist() == [1.0] * (sum(axes_dims) // 2)
    assert sin[0].tolist() == [0.0] * (sum(axes_dims) // 2)


def test_trace_keeps_requested_and_actual_architecture_distinct():
    op = get_multi_axis_rope_op("reference")
    trace = op.trace(architecture="sm90")
    assert trace["requested_architecture"] == "sm90"
    assert trace["actual_architecture"] == "cpu"
    assert trace["architecture"] == "cpu"


def test_explicit_auto_uses_bound_fallback_resolution():
    bound = get_multi_axis_rope_op("reference").bind_resolution(
        requested_backend="auto", primary_backend="cuda", fallback=True
    )
    for kwargs in ({}, {"requested_backend": "auto"}):
        trace = bound.trace(**kwargs)
        assert trace["requested_backend"] == "auto"
        assert trace["fallback"] is True
        assert "unavailable" in trace["fallback_reason"]


def test_shared_table_builder_requires_model_parameters():
    positions = torch.zeros((5, 3), dtype=torch.int64)
    with pytest.raises(TypeError):
        build_multi_axis_cos_sin(positions)
    x = torch.randn(1, 5, 2, 128)
    build_tables(positions)
    trace = multi_axis_rope_readback(x, backend="reference")
    assert "table_revision" not in trace
    trace = multi_axis_rope_readback(
        x, backend="reference", table_revision="caller-supplied-revision"
    )
    assert trace["table_revision"] == "caller-supplied-revision"
    assert trace["working_dtype"] == "float32"


def test_batch_position_padding_and_chunk_invariance(implementation):
    op, device = implementation
    x, cos, sin = inputs(device, batched=True, batch=3, seq=19)
    x.requires_grad_()
    grad = torch.randn_like(x)
    y = op(x, cos, sin)
    dx = torch.autograd.grad(y, x, grad)[0]
    permutation = torch.tensor([2, 0, 1], device=device)
    assert_bits(op(x[permutation], cos[permutation], sin[permutation]), y[permutation])
    for b in range(3):
        for lo, hi in [(0, 1), (1, 8), (8, 19)]:
            xx = x[b : b + 1, lo:hi].detach().requires_grad_()
            yy = op(xx, cos[b, lo:hi], sin[b, lo:hi])
            dd = torch.autograd.grad(yy, xx, grad[b : b + 1, lo:hi])[0]
            assert_bits(yy, y[b : b + 1, lo:hi])
            assert_bits(dd, dx[b : b + 1, lo:hi])
    padded = torch.cat((x.detach(), torch.randn(3, 5, 3, 128, device=device)), dim=1)
    pc = torch.cat((cos, torch.ones(3, 5, 64, device=device)), dim=1)
    ps = torch.cat((sin, torch.zeros(3, 5, 64, device=device)), dim=1)
    assert_bits(op(padded, pc, ps)[:, :19], y)


def test_noncontiguous_input_tables_and_gradient(implementation):
    op, device = implementation
    base, cos, sin = inputs(device, batched=True, seq=14, heads=4)
    x = base[:, ::2, ::2].detach().requires_grad_()
    c, s = cos[:, ::2], sin[:, ::2]
    grad = torch.randn_like(base)[:, ::2, ::2]
    result = op(x, c, s)
    dx = torch.autograd.grad(result, x, grad)[0]
    xx = x.detach().contiguous().requires_grad_()
    yy = op(xx, c.contiguous(), s.contiguous())
    dd = torch.autograd.grad(yy, xx, grad.contiguous())[0]
    assert_bits(result, yy)
    assert_bits(dx, dd)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["head_dim_stride_2", "head_dim_outermost"])
def test_arbitrary_head_dimension_stride_and_gradient(implementation, dtype, layout):
    op, device = implementation
    _, cos, sin = inputs(device, dtype)
    if layout == "head_dim_stride_2":
        x = torch.randn(2, 7, 3, 256, device=device, dtype=dtype)[..., ::2]
        assert x.stride(-1) == 2
    else:
        x = torch.randn(128, 2, 7, 3, device=device, dtype=dtype).permute(1, 2, 3, 0)
        assert x.stride(-1) > max(x.stride()[:-1])
    x.requires_grad_()
    grad = torch.randn(2, 7, 3, 256, device=device, dtype=dtype)[..., ::2]
    result = op(x, cos, sin)
    dx = torch.autograd.grad(result, x, grad)[0]
    tolerance = {torch.float32: 8e-7, torch.float16: 0.002, torch.bfloat16: 0.02}[dtype]
    torch.testing.assert_close(
        result.double(), complex_reference(x, cos, sin), atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        dx.double(),
        complex_reference(grad, cos, sin, transpose=True),
        atol=tolerance,
        rtol=tolerance,
    )


@pytest.mark.parametrize("implementation", ["cuda", "triton"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("negative_sine_zero", [False, True])
def test_backward_preserves_signed_zero(implementation, dtype, negative_sine_zero):
    op, device = implementation
    x = torch.zeros(2, 1, 1, 128, device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones(1, 64, device=device)
    sin = torch.full((1, 64), -0.0 if negative_sine_zero else 0.0, device=device)
    grad = torch.zeros_like(x)
    grad[0, ..., 0::2] = 1.0
    grad[..., 1::2] = -0.0
    dx = torch.autograd.grad(op(x, cos, sin), x, grad)[0]
    reference = get_multi_axis_rope_op("reference")
    expected = reference(grad.cpu(), cos.cpu(), -sin.cpu())
    assert torch.all(torch.signbit(expected[..., 1::2]) == (not negative_sine_zero))
    assert_bits(dx, expected.to(device))


@pytest.mark.parametrize("implementation", ["cuda", "triton"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("subnormal_input", [False, True])
def test_subnormal_values_are_not_flushed(implementation, dtype, subnormal_input):
    op, device = implementation
    normal_bits = {torch.float32: 1 << 23, torch.float16: 1 << 10, torch.bfloat16: 1 << 7}[dtype]
    integer = torch.int32 if dtype == torch.float32 else torch.int16
    bits = normal_bits // 2 if subnormal_input else normal_bits
    x = torch.full((1, 1, 1, 128), bits, device=device, dtype=integer).view(dtype)
    x.requires_grad_()
    cos = torch.full((1, 64), 1.0 if subnormal_input else 0.5, device=device)
    sin = torch.zeros_like(cos)
    expected = torch.full(x.shape, normal_bits // 2, device=device, dtype=integer).view(dtype)
    result = op(x, cos, sin)
    dx = torch.autograd.grad(result, x, x.detach())[0]
    assert_bits(result, expected)
    assert_bits(dx, expected)


@pytest.mark.parametrize("batch,seq", [(0, 7), (2, 0), (0, 0)])
def test_empty_forward_backward(implementation, batch, seq):
    op, device = implementation
    x, cos, sin = inputs(device, batch=batch, seq=seq)
    x.requires_grad_()
    result = op(x, cos, sin)
    result.sum().backward()
    assert result.shape == x.shape and x.grad.shape == x.shape


def test_second_derivative(implementation):
    op, device = implementation
    x, cos, sin = inputs(device, batch=1, seq=2)
    x.requires_grad_()
    y = op(x, cos, sin)
    first = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x)[0]
    expected = (
        (2 * (cos.double().square() + sin.double().square()))
        .repeat_interleave(2, -1)[None, :, None, :]
        .expand_as(x)
    )
    torch.testing.assert_close(second.double(), expected, atol=8e-7, rtol=8e-7)


@pytest.mark.parametrize(
    "problem", ["shape", "dtype", "table_shape", "table_dtype", "table_grad", "device"]
)
def test_reject_invalid_inputs(implementation, problem):
    op, device = implementation
    x, cos, sin = inputs(device)
    if problem == "shape":
        x = x[..., :64]
    elif problem == "dtype":
        x = x.double()
    elif problem == "table_shape":
        sin = sin[:-1]
    elif problem == "table_dtype":
        cos = cos.half()
    elif problem == "table_grad":
        cos.requires_grad_()
    elif problem == "device":
        sin = torch.empty_like(sin, device="meta")
    with pytest.raises((ValueError, TypeError)):
        op(x, cos, sin)


def test_explicit_backend_and_reference_dispatch(monkeypatch):
    from rl_engine.backends.cuda.rope import multi_axis_rope as cuda_module
    from rl_engine.runtime.registry import KernelRegistry

    op = KernelRegistry().get_op("multi_axis_rope", device="cpu")
    assert op.trace()["actual_backend"].startswith("rlkernel.reference.")
    assert op.trace()["operator"] == "rope" and op.trace()["fallback"] is False
    monkeypatch.setattr(cuda_module, "native_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        get_multi_axis_rope_op("cuda")
    with pytest.raises(ValueError, match="unknown"):
        get_multi_axis_rope_op("typo")
    x, cos, sin = inputs("cpu")
    assert_bits(multi_axis_rope(x, cos, sin), op(x, cos, sin))


@pytest.mark.parametrize("platform", ["cpu", "npu", "rocm", "musa"])
def test_non_cuda_registry_keeps_multi_axis_reference(platform, monkeypatch):
    from rl_engine.runtime.registry import KernelRegistry, OpBackend

    registry = KernelRegistry()
    assert registry._priority_map[platform]["multi_axis_rope"] == [
        OpBackend.PYTORCH_MULTI_AXIS_ROPE
    ]
    monkeypatch.setattr(registry, "_platform", lambda: platform)
    op = registry.get_op("multi_axis_rope")
    assert op.trace()["actual_backend"] == "rlkernel.reference.multi_axis_rope.v1"
    x, cos, sin = inputs("cpu")
    assert_bits(op(x, cos, sin), get_multi_axis_rope_op("reference")(x, cos, sin))


def test_cuda_registry_uses_native_when_present():
    from rl_engine.runtime.registry import KernelRegistry

    _require_gpu_backends("cuda")
    op = KernelRegistry().get_op("multi_axis_rope", device="cuda")
    assert op.trace()["actual_backend"] == "rlkernel.cuda.multi_axis_rope.v1"
    assert op.trace()["fallback"] is False
    x, cos, sin = inputs("cuda")
    torch.testing.assert_close(
        op(x, cos, sin).double(), complex_reference(x, cos, sin), atol=8e-7, rtol=8e-7
    )


def test_cuda_registry_falls_back_to_triton(monkeypatch):
    from rl_engine.backends.cuda.rope import multi_axis_rope as cuda_module
    from rl_engine.runtime.registry import KernelRegistry

    _require_gpu_backends("triton")
    monkeypatch.setattr(cuda_module, "native_available", lambda: False)
    op = KernelRegistry().get_op("multi_axis_rope", device="cuda")
    trace = op.trace()
    assert trace["actual_backend"] == "rlkernel.triton.multi_axis_rope.v1"
    assert trace["requested_backend"] == "auto"
    assert trace["fallback"] is True
    assert trace["fallback_reason"] and "unavailable" in trace["fallback_reason"]
    x, cos, sin = inputs("cuda")
    torch.testing.assert_close(
        op(x, cos, sin).double(), complex_reference(x, cos, sin), atol=8e-7, rtol=8e-7
    )


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(2, 4, dtype=torch.int64),
        torch.zeros(2, 3, dtype=torch.float32),
        torch.full((2, 3), 8192, dtype=torch.int64),
        torch.full((2, 3), -1025, dtype=torch.int64),
    ],
)
def test_reject_invalid_positions(bad):
    with pytest.raises((TypeError, ValueError)):
        build_tables(bad)


@pytest.mark.parametrize("theta", [0.0, -1.0, float("inf"), float("nan")])
def test_reject_invalid_theta(theta):
    positions = torch.zeros((2, 3), dtype=torch.int64)
    with pytest.raises(ValueError, match="theta"):
        build_tables(positions, theta=theta)


@pytest.mark.parametrize("dim,axes", [(96, (16, 16, 64)), (192, (16, 48, 128))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("implementation", ["cuda", "triton"], indirect=True)
def test_non_power_of_two_head_width(implementation, dtype, dim, axes):
    op, device = implementation
    generator = torch.Generator().manual_seed(1475)
    x = torch.randn(2, 5, 3, dim, generator=generator).to(device=device, dtype=dtype)
    x.requires_grad_()
    grad = torch.randn_like(x)
    positions = torch.randint(-42, 53, (5, 3), generator=generator)
    cos, sin = build_tables(positions, axes_dims=axes, device=device)
    result = op(x, cos, sin)
    dx = torch.autograd.grad(result, x, grad)[0]
    tolerance = {torch.float32: 8e-7, torch.float16: 0.002, torch.bfloat16: 0.02}[dtype]
    torch.testing.assert_close(
        result.double(), complex_reference(x, cos, sin), atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        dx.double(),
        complex_reference(grad, cos, sin, transpose=True),
        atol=tolerance,
        rtol=tolerance,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_triton_byte_parity_and_graph(dtype):
    _require_gpu_backends("cuda", "triton")
    cuda, triton = get_multi_axis_rope_op("cuda"), get_multi_axis_rope_op("triton")
    x, cos, sin = inputs("cuda", dtype, batched=True, seq=17, heads=24)
    x.requires_grad_()
    grad = torch.randn_like(x)
    yc, yt = cuda(x, cos, sin), triton(x, cos, sin)
    dc = torch.autograd.grad(yc, x, grad)[0]
    dt = torch.autograd.grad(yt, x, grad)[0]
    assert_bits(yc, yt)
    assert_bits(dc, dt)
    reference = get_multi_axis_rope_op("reference")
    yr = reference(x, cos, sin)
    dr = torch.autograd.grad(yr, x, grad)[0]
    assert_bits(yc, yr)
    assert_bits(dc, dr)
    for op in (cuda, triton):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            static_x = x.detach().clone().requires_grad_()
            static_grad = grad.clone()
            for _ in range(3):
                torch.autograd.grad(op(static_x, cos, sin), static_x, static_grad)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = op(static_x, cos, sin)
                derivative = torch.autograd.grad(result, static_x, static_grad)[0]
        finally:
            if was_enabled:
                gc.enable()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert_bits(result, yc)
        assert_bits(derivative, dc)
        with torch.no_grad():
            static_x.copy_(x * 2)
            static_grad.copy_(grad * 0.5)
        graph.replay()
        torch.cuda.synchronize()
        expected = op(static_x, cos, sin)
        expected_dx = torch.autograd.grad(expected, static_x, static_grad)[0]
        assert_bits(result, expected)
        assert_bits(derivative, expected_dx)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("seq", [0, 7])
def test_native_entrypoint_requires_autograd_wrapper(dtype, transpose, seq):
    _require_gpu_backends("cuda")
    x, cos, sin = inputs("cuda", dtype, seq=seq)
    x.requires_grad_()
    native = torch.ops.rl_kernel_native.multi_axis_rope
    with pytest.raises(RuntimeError, match="get_multi_axis_rope_op"):
        native(x, cos, sin, transpose)
    reference = get_multi_axis_rope_op("reference")
    expected = reference(x.detach(), cos, -sin if transpose else sin)
    for context in (torch.no_grad(), torch.inference_mode()):
        with context:
            result = native(x, cos, sin, transpose)
        assert not result.requires_grad
        assert_bits(result, expected)


def test_native_entrypoint_checks_and_nondefault_stream():
    _require_gpu_backends("cuda")
    x, cos, sin = inputs("cuda")
    native = torch.ops.rl_kernel_native.multi_axis_rope
    for c, s in [(cos.half(), sin), (cos, sin[:-1]), (cos.cpu(), sin)]:
        with pytest.raises(RuntimeError):
            native(x, c, s, False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        xx = x * 3
        y = native(xx, cos, sin, False)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(y.double(), complex_reference(xx, cos, sin), atol=2e-6, rtol=2e-6)


def test_device_guard():
    if torch.cuda.device_count() < 2 or torch.version.hip is not None:
        pytest.skip("requires two NVIDIA GPUs")
    _require_gpu_backends("cuda")
    with torch.cuda.device(0):
        x, cos, sin = inputs("cuda:1")
        for backend in ("cuda", "triton"):
            y = get_multi_axis_rope_op(backend)(x, cos, sin)
            assert y.device == x.device
            assert torch.cuda.current_device() == 0
            torch.testing.assert_close(
                y.double(), complex_reference(x, cos, sin), atol=8e-7, rtol=8e-7
            )


def test_packed_qkv_and_independent_table_strides(implementation):
    op, device = implementation
    packed = torch.randn(2, 17, 3, 3, 256, device=device)
    x = packed[:, :, 0, :, ::2].detach().requires_grad_()
    cos_base = torch.randn(2, 17, 128, device=device)
    cos = cos_base[..., ::2]
    sin = torch.randn(17, 2, 64, device=device).transpose(0, 1)
    grad = torch.randn_like(x)
    result = op(x, cos, sin)
    dx = torch.autograd.grad(result, x, grad)[0]
    assert result.is_contiguous()
    torch.testing.assert_close(
        result.double(), complex_reference(x, cos, sin), atol=2e-6, rtol=2e-6
    )
    torch.testing.assert_close(
        dx.double(), complex_reference(grad, cos, sin, transpose=True), atol=2e-6, rtol=2e-6
    )
    if device == "cuda":
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            op(x, cos, sin)
        copies = {event.key for event in profile.key_averages()} & {
            "aten::contiguous",
            "aten::clone",
            "aten::copy_",
        }
        assert not copies, f"RoPE materialized its strided inputs: {copies}"


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_dispatcher_fake_autograd_and_fullgraph_compile(backend):
    _require_gpu_backends(backend)
    if backend == "cuda":
        from rl_engine.backends.cuda.rope.multi_axis_rope import _rotation
    else:
        from rl_engine.backends.shared.triton.rope.multi_axis_rope import _rotation
    op = get_multi_axis_rope_op(backend)
    x, cos, sin = inputs("cuda", batched=True, seq=5, heads=2)
    x.requires_grad_()
    checks = torch.library.opcheck(_rotation, (x, cos, sin, False))
    assert all(value == "SUCCESS" for value in checks.values())
    compiled = torch.compile(op, fullgraph=True)
    grad = torch.randn_like(x)
    expected = op(x, cos, sin)
    expected_dx = torch.autograd.grad(expected, x, grad)[0]
    result = compiled(x, cos, sin)
    dx = torch.autograd.grad(result, x, grad)[0]
    assert_bits(result, expected)
    assert_bits(dx, expected_dx)
