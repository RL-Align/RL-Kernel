# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU contract/orchestration checks and separate full-width SM90 checks.

One suite for the gate/up, attention-output and FFN down projections. A property that holds for
one kind only is marked with ``projections_only`` or ``ffn_down_only``.
"""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

import rl_engine.ops.gemm.h3_ffn_down as ffn_down
import rl_engine.ops.gemm.h3_projections as projections
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.reference.gemm.h3_projections import reference_projection
from rl_engine.validation.operators.h3_projection_validation import (
    comparison,
    logical_keys,
    raw_equal,
    training_projection,
)

FFN_DOWN = "h3_ffn_down_gemm"
# kind: (input dimension, output dimension, declared row limit)
CONTRACT = {
    "h3_ffn_gate_up_gemm": (5376, 28672, 131072),
    "h3_attention_o_gemm": (7168, 5376, 131072),
    FFN_DOWN: (14336, 5376, 32768),
}
projections_only = pytest.mark.parametrize("kind", tuple(projections.SPECS), indirect=True)
ffn_down_only = pytest.mark.parametrize("kind", [FFN_DOWN], indirect=True)


@pytest.fixture(params=tuple(CONTRACT))
def kind(request):
    return request.param


def _module(kind):
    return ffn_down if kind == FFN_DOWN else projections


def _op(kind):
    return ffn_down.H3FFNDownGemmOp() if kind == FFN_DOWN else projections.H3ProjectionOp(kind)


def test_dimensions_and_checkpoint_are_pinned(kind):
    module = _module(kind)
    dims = (
        (module.H3_FFN_DIM, module.H3_HIDDEN_DIM) if kind == FFN_DOWN else projections.SPECS[kind]
    )
    assert (*dims, module.H3_MAX_ROWS) == CONTRACT[kind]
    assert module.H3_CHECKPOINT_REVISION == "42ed227ee7df40d41602854ae760620d6eb651fe"


def test_contract_and_rejections(kind):
    k, n, max_rows = CONTRACT[kind]
    op = _op(kind)
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
    for shape in [(k,), (2, 7), (1, 1, 1, k), (0, k), (max_rows + 1, k)]:
        with pytest.raises(ValueError):
            op(torch.empty(shape, dtype=torch.bfloat16, device="meta"), w)
    x = torch.empty((1, k), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="native shape"):
        op(x, w.t())
    with pytest.raises(TypeError, match="bfloat16"):
        op(x.float(), w)
    for device in ("meta", "cpu"):
        # Expanded storage avoids allocating the full weight for a rejection test.
        x, w = (torch.zeros((), dtype=torch.bfloat16, device=device).expand(m, k) for m in (1, n))
        with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
            op(x, w)


def test_hardware_and_backend_fail_closed(monkeypatch, set_matmul_flag, kind):
    from rl_engine.backends.shared.triton.gemm import det_gemm

    module, backend = _module(kind), _op(kind).backend
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    with pytest.raises(RuntimeError, match="SM90"):
        module._require_backend(torch.device("cuda"), backend)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    set_matmul_flag("allow_tf32", True)
    with pytest.raises(RuntimeError, match="TF32"):
        module._require_backend(torch.device("cuda"), backend)
    set_matmul_flag("allow_tf32", False)
    monkeypatch.setattr(det_gemm, "_TRITON_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="fallback is forbidden"):
        module._require_backend(torch.device("cuda"), backend)
    with pytest.raises(ValueError, match="unsupported"):
        module._require_backend(torch.device("cuda"), "unknown")


def test_unknown_kind_and_backend_are_rejected():
    with pytest.raises(ValueError, match="unsupported"):
        projections.H3ProjectionOp("unknown")
    with pytest.raises(ValueError, match="unsupported"):
        ffn_down.H3FFNDownGemmOp(backend="unknown")


def test_h3_ffn_down_legacy_backend_fails_closed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    with pytest.raises(RuntimeError, match="supports SM90 only"):
        ffn_down._require_native(torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(ffn_down.base, "_EXT_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="fallback is forbidden"):
        ffn_down._require_native(torch.device("cuda"))


def test_raw_bytes_and_nonfinite_policy():
    positive = torch.tensor([0.0], dtype=torch.bfloat16)
    negative = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert torch.equal(positive, negative)
    assert not raw_equal(positive, negative)
    assert not comparison(positive, negative, "forward_invariance")["passed"]
    nan = torch.tensor([float("nan")], dtype=torch.bfloat16)
    assert raw_equal(nan, nan)
    assert not comparison(nan, nan, "forward_invariance")["passed"]


class _CPUOrchestrationOnlyExtension:
    """Surrogate for testing session flow; does NOT emulate CUDA arithmetic."""

    def __init__(self):
        self.weight_reduction_inputs = []
        self.forward_calls = 0
        self.input_gradient_calls = 0

    def det_gemm_fwd_rhs_transposed(self, x, w):
        self.forward_calls += 1
        return (x.float() @ w.float().t()).bfloat16()

    def det_gemm_fwd(self, x, w):
        self.input_gradient_calls += 1
        return (x.float() @ w.float()).bfloat16()

    def det_gemm_db_transposed(self, x, dy):
        self.weight_reduction_inputs.append((x.clone(), dy.clone()))
        return (dy.float().t() @ x.float()).bfloat16()


@pytest.fixture
def cpu_orchestration(monkeypatch, kind):
    extension = _CPUOrchestrationOnlyExtension()
    if kind == FFN_DOWN:
        monkeypatch.setattr(ffn_down, "H3_FFN_DIM", 4)
        monkeypatch.setattr(ffn_down, "H3_HIDDEN_DIM", 3)
    else:
        monkeypatch.setitem(projections.SPECS, kind, (4, 3))
    monkeypatch.setattr(_module(kind), "_validate_inputs", lambda *args: None)
    monkeypatch.setattr(_module(kind), "_require_backend", lambda device, backend: extension)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    return extension


def test_canonical_chunk_permutation_and_padding_orchestration(cpu_orchestration, kind):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(7, 4, generator=generator).bfloat16()
    w = torch.randn(3, 4, generator=generator).bfloat16()
    dy = torch.randn(7, 3, generator=generator).bfloat16()
    keys = logical_keys(7, "cpu")
    op = _op(kind)
    canonical, _ = training_projection(op, x, w, dy, keys)
    chunked, traces = training_projection(op, x, w, dy, keys, chunk_size=2)
    assert all(raw_equal(a, b) for a, b in zip(canonical, chunked, strict=True))
    assert sum(trace["weight_gradient_executed"] for trace in traces) == 1
    if kind == FFN_DOWN:
        assert sum(trace["weight_gradient_kernel"] is not None for trace in traces) == 1
        assert all(trace["input_gradient_kernel"] is not None for trace in traces)
    order = torch.tensor([6, 1, 3, 0, 5, 2, 4])
    permuted, _ = training_projection(op, x[order], w, dy[order], keys[order])
    assert raw_equal(canonical[2], permuted[2])
    torch.testing.assert_close(permuted[0], canonical[0][order], atol=0, rtol=0)
    torch.testing.assert_close(permuted[1], canonical[1][order], atol=0, rtol=0)
    padded_x = torch.cat((x, torch.ones(2, 4).bfloat16()))
    padded_dy = torch.cat((dy, torch.zeros(2, 3).bfloat16()))
    padded_keys = torch.cat((keys, torch.full((2, 2), -1, dtype=torch.int64)))
    padded, _ = training_projection(op, padded_x, w, padded_dy, padded_keys)
    assert raw_equal(padded[2], canonical[2])
    for rows, grads in cpu_orchestration.weight_reduction_inputs:
        assert rows.shape[0] == grads.shape[0] == 32
        assert raw_equal(rows[:7], x)
        assert torch.count_nonzero(rows[7:]) == torch.count_nonzero(grads[7:]) == 0


def test_training_requires_session_and_unique_stable_keys(cpu_orchestration, kind):
    x, w = torch.ones(2, 4).bfloat16(), torch.ones(3, 4).bfloat16().requires_grad_(True)
    op = _op(kind)
    with pytest.raises(RuntimeError, match="active canonical"):
        op(x, w)
    with canonical_backward_session():
        keys = logical_keys(2, "cpu")
        op(x, w, logical_keys=keys)
        with pytest.raises(ValueError, match="unique"):
            op(x, w, logical_keys=keys)
        with pytest.raises(ValueError, match="another weight"):
            op(x, w.detach().clone().requires_grad_(True), logical_keys=keys + 10)
        with pytest.raises(ValueError, match="one parameter_id"):
            op(x, w, logical_keys=keys + 10, parameter_id="other")


# The FFN down operator registers its rows before the forward runs and rejects a session of
# padding rows only, so it does not have the properties marked projections_only.
@projections_only
@pytest.mark.parametrize("failure", ["gemm", "saved_tensor_hook"])
def test_failed_forward_does_not_leave_pending_rows(cpu_orchestration, kind, failure, monkeypatch):
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    w = torch.ones(3, 4, dtype=torch.bfloat16).requires_grad_(True)
    keys = logical_keys(2, "cpu")
    op = _op(kind)

    def fail(*args):
        raise RuntimeError("injected forward failure")

    with canonical_backward_session() as session:
        first = op(x[:1], w, logical_keys=keys[:1])
        with monkeypatch.context() as patch:
            hooks = nullcontext()
            if failure == "gemm":
                patch.setattr(cpu_orchestration, "det_gemm_fwd_rhs_transposed", fail)
            else:
                hooks = torch.autograd.graph.saved_tensors_hooks(fail, lambda value: value)
            with hooks, pytest.raises(RuntimeError, match="injected forward failure"):
                op(x[1:], w, logical_keys=keys[1:])

        assert len(session.uses[f"{kind}.weight"]) == 1
        retry = op(x[1:], w, logical_keys=keys[1:])
        torch.autograd.backward((first, retry), (torch.ones_like(first), torch.ones_like(retry)))
        session.validate_complete()

    assert raw_equal(w.grad, torch.full_like(w, 2))
    assert len(cpu_orchestration.weight_reduction_inputs) == 1


@projections_only
@pytest.mark.parametrize("duplicate", [True, False], ids=["duplicate", "disjoint"])
def test_forward_rechecks_keys_after_reentrant_registration(cpu_orchestration, kind, duplicate):
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    w = torch.ones(3, 4, dtype=torch.bfloat16).requires_grad_(True)
    keys = logical_keys(1, "cpu")
    op = _op(kind)
    inner_calls = []
    inner_keys = keys if duplicate else keys + 1

    def identity(value):
        return value

    def pack(value):
        if not inner_calls:
            outer_trace = op.last_execution
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(identity, identity):
                inner = op(x, w, logical_keys=inner_keys)
            inner_calls.append((inner, outer_trace, op.last_execution))
        return value

    with canonical_backward_session() as session:
        outer = None
        expectation = (
            pytest.raises(ValueError, match="active logical keys must be unique")
            if duplicate
            else nullcontext()
        )
        with torch.autograd.graph.saved_tensors_hooks(pack, identity):
            with expectation:
                outer = op(x, w, logical_keys=keys)
        ((inner, outer_trace, inner_trace),) = inner_calls
        assert outer_trace is not inner_trace
        if duplicate:
            outputs = (inner,)
        else:
            assert outer is not None
            assert op.last_execution is outer_trace
            outputs = (inner, outer)
        torch.autograd.backward(outputs, tuple(torch.ones_like(output) for output in outputs))
        session.validate_complete()

    assert raw_equal(w.grad, torch.full_like(w, len(outputs)))


def test_keys_are_snapshotted_and_incomplete_backward_is_detected(cpu_orchestration, kind):
    x = torch.ones(2, 4).bfloat16().requires_grad_(True)
    w = torch.ones(3, 4).bfloat16().requires_grad_(True)
    keys = logical_keys(2, "cpu")
    with canonical_backward_session() as session:
        y = _op(kind)(x, w, logical_keys=keys)
        keys.fill_(-1)
        with pytest.raises(RuntimeError, match="incomplete"):
            session.validate_complete()
        y.backward(torch.ones_like(y))
        session.validate_complete()
    assert w.grad is not None


def test_padding_only_first_chunk_and_3d_gradient_shape(cpu_orchestration, kind):
    x = torch.ones(2, 4).bfloat16().requires_grad_(True)
    w = torch.ones(3, 4).bfloat16().requires_grad_(True)
    op = _op(kind)
    with canonical_backward_session() as session:
        padding = op(x[:1], w, logical_keys=torch.full((1, 2), -1, dtype=torch.int64))
        active = op(x[1:].reshape(1, 1, 4), w, logical_keys=logical_keys(1, "cpu"))
        torch.autograd.backward(
            (padding, active), (torch.zeros_like(padding), torch.ones_like(active))
        )
        session.validate_complete()
    assert x.grad.shape == (2, 4)
    assert torch.count_nonzero(x.grad[0]) == 0
    assert raw_equal(w.grad, torch.ones_like(w))


@projections_only
@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("train_x", [False, True])
def test_all_padding_session_returns_zero_gradients(cpu_orchestration, kind, chunks, train_x):
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).requires_grad_(train_x)
    w = torch.ones(3, 4).bfloat16().requires_grad_(True)
    keys = torch.full((3, 2), -1, dtype=torch.int64)
    outputs, traces = [], []
    with canonical_backward_session() as session:
        for rows, row_keys in zip(x.chunk(chunks), keys.chunk(chunks), strict=True):
            op = _op(kind)
            outputs.append(op(rows, w, logical_keys=row_keys))
            traces.append(op.last_execution)
        torch.autograd.backward(outputs, [torch.zeros_like(y) for y in outputs])
        session.validate_complete()
    assert raw_equal(w.grad, torch.zeros_like(w))
    if train_x:
        assert raw_equal(x.grad, torch.zeros_like(x))
    else:
        assert x.grad is None
    assert cpu_orchestration.weight_reduction_inputs == []
    assert sum(trace["weight_gradient_zero"] for trace in traces) == 1
    assert not any(trace["weight_gradient_executed"] for trace in traces)
    assert not any("weight_gradient_launch" in trace for trace in traces)


def test_empty_linear_reduction_remains_opt_in():
    with canonical_backward_session() as session:
        slot = session.register("other.weight", torch.full((1, 2), -1, dtype=torch.int64))
        with pytest.raises(RuntimeError, match="no active logical rows"):
            session.submit_linear(
                "other.weight",
                slot,
                torch.ones(1, 4),
                torch.zeros(1, 3),
                lambda rows, grads: pytest.fail("default must reject empty reductions"),
            )


@pytest.mark.parametrize("mutated", ["x", "weight"])
def test_strided_inputs_keep_autograd_version_checks(cpu_orchestration, mutated, kind):
    x = torch.ones(4, 2).bfloat16().t().requires_grad_(True)
    w = torch.ones(4, 3).bfloat16().t().requires_grad_(True)
    assert not x.is_contiguous() and not w.is_contiguous()
    with canonical_backward_session():
        y = _op(kind)(x, w, logical_keys=logical_keys(2, "cpu"))
        with torch.no_grad():
            (x if mutated == "x" else w).add_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace"):
            y.backward(torch.ones_like(y))


def test_candidate_registration_cannot_enter_default_strict_resolution(kind):
    from rl_engine.runtime.registry import _default_semantic_descriptors
    from rl_engine.runtime.semantic_registry import (
        OperatorRequirements,
        OperatorResolutionError,
        OperatorResolutionPolicy,
        SemanticOperatorCatalog,
    )

    catalog = SemanticOperatorCatalog(_default_semantic_descriptors())
    request = dict(
        semantic_op=kind,
        requested_backend=_op(kind).backend,
        target="training",
        requirements=OperatorRequirements(
            device="cuda",
            dtype="bfloat16",
            topology={"world_size": 1, "tensor_parallel_size": 1},
            # The FFN down descriptor declares neither property.
            alignment_properties={} if kind == FFN_DOWN else {"cuda_sm": 90, "tf32": False},
        ),
    )
    with pytest.raises(OperatorResolutionError):
        catalog.session().resolve(**request)
    session = catalog.session(OperatorResolutionPolicy(allow_test_backends=True))
    resolved = session.resolve(**request)
    instance = session.instantiate(resolved)
    assert isinstance(instance, type(_op(kind)))
    assert instance.last_execution == {}
    assert not resolved.descriptor.determinism_or_alignment_properties["gpu_qualified"]
    for incompatible in ({"cuda_sm": 80}, {"tf32": True}):
        unsupported = replace(request["requirements"], alignment_properties=incompatible)
        with pytest.raises(OperatorResolutionError, match="alignment_properties"):
            session.resolve(**(request | {"requirements": unsupported}))


@pytest.mark.parametrize("padding_gradient", [1.0, float("nan"), float("inf")])
def test_padding_validation_uses_forward_snapshot(cpu_orchestration, kind, padding_gradient):
    x, w = torch.ones(2, 4).bfloat16(), torch.ones(3, 4).bfloat16().requires_grad_(True)
    keys = torch.tensor([[0, 0], [-1, -1]])
    with canonical_backward_session():
        y = _op(kind)(x, w, logical_keys=keys)
        keys[1] = torch.tensor([1, 1])
        gradient = torch.ones_like(y)
        gradient[1] = padding_gradient
        with pytest.raises(ValueError, match="zero upstream"):
            y.backward(gradient)
    assert not cpu_orchestration.weight_reduction_inputs


@ffn_down_only
def test_backend_is_resolved_once_per_forward_and_retained_for_backward(
    cpu_orchestration, monkeypatch
):
    resolutions = []

    def resolve(device, backend):
        extension = _CPUOrchestrationOnlyExtension()
        resolutions.append(extension)
        return extension

    monkeypatch.setattr(ffn_down, "_require_backend", resolve)
    op = ffn_down.H3FFNDownGemmOp()
    x = torch.ones(2, 4).bfloat16().requires_grad_(True)
    w = torch.ones(3, 4).bfloat16().requires_grad_(True)
    with canonical_backward_session() as session:
        first = op(x[:1], w, logical_keys=logical_keys(1, "cpu"))
        second = op(x[1:], w, logical_keys=logical_keys(1, "cpu") + 1)
        assert len(resolutions) == 2
        torch.autograd.backward((first, second), (torch.ones_like(first), torch.ones_like(second)))
        session.validate_complete()
    assert len(resolutions) == 2
    assert sum(len(ext.weight_reduction_inputs) for ext in resolutions) == 1


@ffn_down_only
def test_unpadded_backward_needs_no_padding_scalar_readback(cpu_orchestration, monkeypatch):
    x = torch.ones(2, 4).bfloat16().requires_grad_(True)
    w = torch.ones(3, 4).bfloat16().requires_grad_(True)
    with canonical_backward_session() as session:
        y = ffn_down.h3_ffn_down_gemm(x, w, logical_keys=logical_keys(2, "cpu"))

        def unexpected_item(self, *args, **kwargs):
            raise AssertionError("unpadded backward must not read a validation scalar")

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "item", unexpected_item)
            y.backward(torch.ones_like(y))
            session.validate_complete()
    assert x.grad is not None and w.grad is not None


@ffn_down_only
@pytest.mark.parametrize("input_grad,weight_grad", [(True, False), (False, True), (True, True)])
def test_gradient_kernel_roles_and_runtime_ids(
    cpu_orchestration, monkeypatch, input_grad, weight_grad
):
    kernel_id = "test.shared_gemm_kernel"
    monkeypatch.setattr(cpu_orchestration, "h3_kernel_id", kernel_id, raising=False)
    events = []
    monkeypatch.setattr(ffn_down, "record_backward", lambda kind, **event: events.append(event))
    x = torch.ones(2, 4).bfloat16().requires_grad_(input_grad)
    w = torch.ones(3, 4).bfloat16().requires_grad_(weight_grad)
    op = ffn_down.H3FFNDownGemmOp()
    with canonical_backward_session() as session:
        y = op(x, w, logical_keys=logical_keys(2, "cpu"))
        y.backward(torch.ones_like(y))
        session.validate_complete()
    assert op.last_execution["input_gradient_kernel"] == (kernel_id if input_grad else None)
    assert op.last_execution["weight_gradient_kernel"] == (kernel_id if weight_grad else None)
    assert len(events) == 1 and events[0]["kernel_id"] == kernel_id
    assert cpu_orchestration.forward_calls == 1
    assert cpu_orchestration.input_gradient_calls == int(input_grad)
    assert len(cpu_orchestration.weight_reduction_inputs) == int(weight_grad)


requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires SM90; a missing requested backend on SM90 is a failure",
)


@pytest.mark.cuda_only
@requires_sm90
@pytest.mark.parametrize(
    "kind,rows",
    [(kind, rows) for kind in CONTRACT for rows in (1, 33, 129)] + [(FFN_DOWN, 4097)],
)
def test_full_h3_accuracy_and_four_judgments_on_gpu(rows, kind, set_matmul_flag):
    set_matmul_flag("allow_tf32", False)
    generator = torch.Generator(device="cuda").manual_seed(420)
    input_dim, output_dim, _ = CONTRACT[kind]
    x = torch.randn(rows, input_dim, device="cuda", generator=generator).bfloat16()
    w = (
        torch.randn(output_dim, input_dim, device="cuda", generator=generator) / input_dim**0.5
    ).bfloat16()
    dy = (torch.randn(rows, output_dim, device="cuda", generator=generator) * 0.1).bfloat16()
    keys = logical_keys(rows, "cuda")
    op = _op(kind)
    actual, traces = training_projection(op, x, w, dy, keys)
    if kind == FFN_DOWN:
        (trace,) = traces
        assert trace["actual_backend"] == ffn_down.H3_DOWN_BACKEND
        assert trace["forward_executed"] and trace["weight_gradient_executed"]
        assert (
            trace["input_gradient_kernel"] == trace["weight_gradient_kernel"] == trace["kernel_id"]
        )
        assert trace["forward_launch"]["cubin_sha256"]
    expected = reference_projection(x, w, dy)
    # The projection contract is exactly (forward, input gradient, weight gradient).
    assert len(actual) == len(expected) == 3
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        judgment = "forward_accuracy" if index == 0 else "gradient_accuracy"
        result = comparison(left, right, judgment)
        assert result["passed"], result
    chunked, _ = training_projection(op, x, w, dy, keys, chunk_size=31 if rows < 4096 else 2048)
    for index, (left, right) in enumerate(zip(chunked, actual, strict=True)):
        judgment = "forward_invariance" if index == 0 else "gradient_invariance"
        result = comparison(left, right, judgment)
        assert result["passed"], result
    if rows >= 4096:
        # Exercise both the CUDA canonical-order reuse and the sorting/filtering
        # paths after the shared reducer changed. Keep the logical row set fixed.
        order = torch.randperm(rows, device="cuda", generator=generator)
        permuted, _ = training_projection(op, x[order], w, dy[order], keys[order])
        assert raw_equal(permuted[0], actual[0][order])
        assert raw_equal(permuted[1], actual[1][order])
        assert raw_equal(permuted[2], actual[2])
        padded_x = torch.cat((x, torch.ones_like(x[:3])))
        padded_dy = torch.cat((dy, torch.zeros_like(dy[:3])))
        padded_keys = torch.cat((keys, torch.full_like(keys[:3], -1)))
        padded, _ = training_projection(op, padded_x, w, padded_dy, padded_keys)
        assert raw_equal(padded[0][:rows], actual[0])
        assert raw_equal(padded[1][:rows], actual[1])
        assert torch.count_nonzero(padded[1][rows:]) == 0
        assert raw_equal(padded[2], actual[2])


@pytest.mark.parametrize("train_x,train_w", [(True, False), (False, True), (True, True)])
def test_partial_gradients_and_native_output_order(cpu_orchestration, kind, train_x, train_w):
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.bfloat16).requires_grad_(train_x)
    w = torch.tensor(
        [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]], dtype=torch.bfloat16
    ).requires_grad_(train_w)
    with canonical_backward_session() as session:
        y = _op(kind)(x, w, logical_keys=logical_keys(1, "cpu"))
        assert raw_equal(y, torch.tensor([[1, 4, 9]], dtype=torch.bfloat16))
        y.backward(torch.ones_like(y))
        session.validate_complete()
    if train_x:
        assert raw_equal(x.grad, torch.tensor([[1, 2, 3, 0]], dtype=torch.bfloat16))
    else:
        assert x.grad is None
    if train_w:
        assert raw_equal(w.grad, x.detach().expand(3, 4))
    else:
        assert w.grad is None


@pytest.mark.parametrize("operand", ["x", "weight"])
def test_mixed_device_inputs_fail_before_launch(kind, operand):
    k, n, _ = CONTRACT[kind]
    x = torch.empty((1, k), dtype=torch.bfloat16, device="meta")
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
    # Expanded CPU storage avoids allocating the full weight for a rejection test.
    if operand == "x":
        x = torch.zeros((), dtype=torch.bfloat16).expand(1, k)
    else:
        w = torch.zeros((), dtype=torch.bfloat16).expand(n, k)
    with pytest.raises(ValueError, match="share one device"):
        _op(kind)(x, w)


@pytest.mark.parametrize("invalid", ["dtype", "rank", "count", "width", "device", "duplicate"])
def test_invalid_logical_keys(cpu_orchestration, kind, invalid):
    x = torch.ones(2, 4).bfloat16()
    w = torch.ones(3, 4).bfloat16().requires_grad_(True)
    keys = logical_keys(2, "cpu")
    variants = {
        "dtype": keys.int(),
        "rank": keys.flatten(),
        "count": keys[:1],
        "width": keys[:, :1],
        "device": keys.to("meta"),
        "duplicate": keys[:1].expand(2, 2),
    }
    with canonical_backward_session():
        with pytest.raises((TypeError, ValueError)):
            _op(kind)(x, w, logical_keys=variants[invalid])


@pytest.mark.parametrize(
    "topology",
    [
        {"world_size": 2, "tensor_parallel_size": 1},
        {"world_size": 2, "tensor_parallel_size": 2},
        {"world_size": 1, "tensor_parallel_size": 2},
    ],
)
def test_unsupported_topology_is_rejected_by_registry(kind, topology):
    from rl_engine.runtime.registry import _default_semantic_descriptors
    from rl_engine.runtime.semantic_registry import (
        OperatorRequirements,
        OperatorResolutionError,
        OperatorResolutionPolicy,
        SemanticOperatorCatalog,
    )

    session = SemanticOperatorCatalog(_default_semantic_descriptors()).session(
        OperatorResolutionPolicy(allow_test_backends=True)
    )
    with pytest.raises(OperatorResolutionError):
        session.resolve(
            semantic_op=kind,
            requested_backend=_op(kind).backend,
            target="training",
            requirements=OperatorRequirements(device="cuda", dtype="bfloat16", topology=topology),
        )


def test_expanded_row_boundary(kind):
    k, n, max_rows = CONTRACT[kind]
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
    for rows in (rows for rows in (37296, 106238, max_rows) if rows <= max_rows):
        with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
            _op(kind)(torch.empty((rows, k), dtype=torch.bfloat16, device="meta"), w)


def test_session_row_limit(cpu_orchestration, monkeypatch, kind):
    monkeypatch.setattr(_module(kind), "H3_MAX_ROWS", 3)
    x, w = torch.ones(2, 4).bfloat16(), torch.ones(3, 4).bfloat16().requires_grad_(True)
    keys = logical_keys(2, "cpu")
    with canonical_backward_session():
        _op(kind)(x, w, logical_keys=keys)
        with pytest.raises(ValueError, match="row limit"):
            _op(kind)(x, w, logical_keys=keys + 10)


def test_byte_mismatch_count_crosses_comparison_chunk_boundary():
    lhs = torch.zeros((1 << 19) + 2, dtype=torch.bfloat16)
    rhs = lhs.clone()
    rhs[-1] = -0.0
    result = comparison(lhs, rhs, "forward_invariance")
    assert not result["passed"] and result["mismatched_bytes"] == 1


@pytest.mark.cuda_only
@requires_sm90
@projections_only
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_full_width_all_padding_gradients_on_gpu(kind, chunk_size, set_matmul_flag):
    set_matmul_flag("allow_tf32", False)
    k, n, _ = CONTRACT[kind]
    x = torch.ones(3, k, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    w = torch.ones(n, k, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    keys = torch.full((3, 2), -1, device="cuda", dtype=torch.int64)
    outputs, traces = [], []
    with canonical_backward_session() as session:
        for rows, row_keys in zip(x.split(chunk_size), keys.split(chunk_size), strict=True):
            op = _op(kind)
            outputs.append(op(rows, w, logical_keys=row_keys))
            traces.append(op.last_execution)
        torch.autograd.backward(outputs, [torch.zeros_like(y) for y in outputs])
        session.validate_complete()
    assert raw_equal(x.grad, torch.zeros_like(x))
    assert raw_equal(w.grad, torch.zeros_like(w))
    assert sum(trace["weight_gradient_zero"] for trace in traces) == 1
    assert not any(trace["weight_gradient_executed"] for trace in traces)
    assert all(trace["input_gradient_executed"] for trace in traces)
