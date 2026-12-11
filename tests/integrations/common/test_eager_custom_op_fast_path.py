# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Eager strict ops skip torch.library dispatch only when that is equivalent."""

from __future__ import annotations

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

import rl_engine.backends.cuda.ffn.ffn as cuda_ffn
import rl_engine.distributed.algorithms.collectives as collectives
from rl_engine.reference.norm import rms_norm
from rl_engine.utils import eager_dispatch
from rl_engine.utils.eager_dispatch import direct_call_allowed


class _PassThroughMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def test_direct_call_allowed_only_in_inference_mode_outside_tracing():
    value = torch.ones(2)
    with torch.inference_mode():
        assert direct_call_allowed(value)
        assert direct_call_allowed(
            value, None, torch.nn.Parameter(torch.ones(2), requires_grad=False)
        )
        with FakeTensorMode():
            assert not direct_call_allowed()
        with _PassThroughMode():
            assert not direct_call_allowed(value)
    # Outside inference mode the op keeps its autograd and version-counter
    # contract, with or without grad mode.
    assert not direct_call_allowed(value)
    with torch.no_grad():
        assert not direct_call_allowed(value)

    seen = []

    @torch.compile(backend="eager", fullgraph=True)
    def traced(x):
        seen.append(direct_call_allowed(x))
        return x + 1

    with torch.inference_mode():
        traced(value)
    assert seen == [False]


def test_direct_call_allowed_falls_back_for_grad_inputs():
    leaf = torch.ones(2, requires_grad=True)
    with torch.inference_mode():
        assert not direct_call_allowed(torch.ones(2), leaf)
        assert not direct_call_allowed(torch.nn.Parameter(torch.ones(2)))


class _TorchFunctionSubclass(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return super().__torch_function__(func, types, args, kwargs or {})


class _TorchDispatchSubclass(torch.Tensor):
    @staticmethod
    def __new__(cls, elem):
        return torch.Tensor._make_wrapper_subclass(cls, elem.shape, dtype=elem.dtype)

    def __init__(self, elem):
        self.elem = elem

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        unwrap = lambda t: t.elem if isinstance(t, cls) else t  # noqa: E731
        return func(*[unwrap(a) for a in args], **(kwargs or {}))


class _PlainSubclass(torch.Tensor):
    pass


def test_direct_call_allowed_falls_back_for_tensor_subclasses():
    with torch.inference_mode():
        base = torch.ones(2)
        assert not direct_call_allowed(base.as_subclass(_TorchFunctionSubclass))
        assert not direct_call_allowed(_TorchDispatchSubclass(base))
        # Even a subclass without overrides is not assumed transparent.
        assert not direct_call_allowed(base, base.as_subclass(_PlainSubclass))


def test_direct_call_allowed_falls_back_under_forward_mode_ad():
    with fwAD.dual_level():
        dual = fwAD.make_dual(torch.ones(2), torch.ones(2))
        with torch.inference_mode():
            assert not direct_call_allowed(torch.ones(2))
            assert not direct_call_allowed(dual)
    with torch.inference_mode():
        assert direct_call_allowed(torch.ones(2))


def test_strict_rms_norm_routes_subclass_and_forward_ad_inputs_to_the_op(monkeypatch):
    calls = []
    body = rms_norm._strict_rms_norm_impl

    def counting(*args):
        calls.append("body")
        return body(*args)

    monkeypatch.setattr(rms_norm, "_strict_rms_norm_impl", counting)
    x = torch.randn(3, 8)
    weight = torch.ones(8)
    with torch.inference_mode():
        sub = rms_norm.strict_rms_norm(x.as_subclass(_TorchFunctionSubclass), weight, eps=1e-6)
        plain = rms_norm.strict_rms_norm(x, weight, eps=1e-6)
    assert calls == ["body"]
    assert torch.equal(sub.as_subclass(torch.Tensor), plain)
    with fwAD.dual_level():
        dual = fwAD.make_dual(x, torch.ones_like(x))
        with torch.inference_mode():
            rms_norm.strict_rms_norm(dual, weight, eps=1e-6)
    assert calls == ["body"]


# A stand-in for the CUDA extension: writes through ``.data``, which, like a
# raw pointer write from C++, does not bump the mutated tensor's version.
def _raw_add_one(tensor: torch.Tensor, *rest) -> None:
    tensor.data.add_(1)


def _raw_add_one_body(x: torch.Tensor) -> None:
    _raw_add_one(x)


# The dispatcher's contract for a mutating custom op, on a CPU-only probe op.
_probe_op = torch.library.custom_op(
    "rl_kernel_test::raw_add_one_", _raw_add_one_body, mutates_args={"x"}
)


def _versions_after(fn, make):
    tensor = make()
    with torch.inference_mode():
        if tensor.is_inference():
            fn(tensor)
            return None
        before = tensor._version
        fn(tensor)
        return tensor._version - before


def _normal():
    return torch.zeros(4)


def _view_of_normal():
    base = torch.zeros(8)
    with torch.inference_mode():
        return base[:4]


def _inference():
    with torch.inference_mode():
        return torch.zeros(4)


def _wrapper_calls(monkeypatch):
    """Public mutating wrappers, each with its body replaced by a raw write."""

    monkeypatch.setattr(collectives, "_deterministic_all_reduce_impl", _raw_add_one)
    monkeypatch.setattr(collectives, "_deterministic_staging_reserve_impl", _raw_add_one)
    monkeypatch.setattr(
        cuda_ffn,
        "_qwen3_ffn_packed_inference_to_staging_impl",
        lambda a, b, c, output: _raw_add_one(output),
    )
    weight = torch.ones(2, 2)
    return {
        "all_reduce": lambda t: collectives.deterministic_all_reduce_inplace(
            t, collective_handle=1
        ),
        "staging_reserve": lambda t: collectives.deterministic_staging_reserve(
            t, collective_handle=1
        ),
        "ffn_to_staging": lambda t: cuda_ffn._qwen3_ffn_packed_inference_to_staging(
            weight, weight, weight, t
        ),
    }


@pytest.mark.parametrize("make", [_normal, _view_of_normal, _inference])
@pytest.mark.parametrize("wrapper", ["all_reduce", "staging_reserve", "ffn_to_staging"])
def test_mutating_fast_path_bumps_versions_like_the_dispatcher(monkeypatch, make, wrapper):
    expected = _versions_after(_probe_op, make)
    assert expected in (None, 1)
    assert _versions_after(_wrapper_calls(monkeypatch)[wrapper], make) == expected


@pytest.mark.parametrize("wrapper", ["all_reduce", "staging_reserve", "ffn_to_staging"])
def test_mutating_fast_path_keeps_saved_tensor_check(monkeypatch, wrapper):
    call = _wrapper_calls(monkeypatch)[wrapper]
    for fn in (_probe_op, call):
        scale = torch.ones(4, requires_grad=True)
        saved = torch.ones(4)
        loss = (scale * saved).sum()  # saves ``saved`` for backward
        with torch.inference_mode():
            fn(saved)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()


def _bumping_add_one_body(x: torch.Tensor) -> None:
    x.add_(1)


# A body that bumps the version by itself, like the staging FFN's cuBLASLt
# ``mm(out=...)``. How often the dispatcher then bumps depends on the torch
# version: up to 2.12 the body runs below ADInplaceOrView and only the op's own
# bump counts (one); from 2.13 the body's bump counts too (two).
_bumping_probe_op = torch.library.custom_op(
    "rl_kernel_test::bumping_add_one_", _bumping_add_one_body, mutates_args={"x"}
)


def test_mutating_fast_path_with_a_bumping_body_still_changes_the_version(monkeypatch):
    monkeypatch.setattr(
        cuda_ffn,
        "_qwen3_ffn_packed_inference_to_staging_impl",
        lambda a, b, c, output: output.add_(1),
    )
    weight = torch.ones(2, 2)

    def fast(t):
        cuda_ffn._qwen3_ffn_packed_inference_to_staging(weight, weight, weight, t)

    deltas = {}
    for name, fn in (("op", _bumping_probe_op), ("fast", fast)):
        tensor = torch.zeros(4)
        before = tensor._version
        with torch.inference_mode():
            fn(tensor)
        deltas[name] = tensor._version - before
        # Same values either way.
        assert torch.equal(tensor, torch.ones(4))
        # Same consequence either way: a saved tensor written afterwards fails backward.
        scale = torch.ones(4, requires_grad=True)
        saved = torch.ones(4)
        loss = (scale * saved).sum()
        with torch.inference_mode():
            fn(saved)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()
    # The fast path never bumps less than the dispatcher: the body's own bump
    # plus the op's.
    assert deltas["op"] >= 1 and deltas["fast"] >= deltas["op"]


def test_strict_rms_norm_eager_path_matches_custom_op_bitwise():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(5, 64, generator=generator).to(torch.bfloat16)
    residual = torch.randn(5, 64, generator=generator).to(torch.bfloat16)
    weight = torch.randn(64, generator=generator).to(torch.bfloat16)
    with torch.inference_mode():
        assert torch.equal(
            rms_norm.strict_rms_norm(x, weight, eps=1e-6),
            torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6),
        )
        fast = rms_norm.strict_add_rms_norm(x, residual, weight, eps=1e-6)
        dispatched = torch.ops.rl_kernel.strict_add_rms_norm(x, residual, weight, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(fast, dispatched, strict=True))


def test_strict_rms_norm_routes_eager_calls_to_the_body(monkeypatch):
    calls = []
    body = rms_norm._strict_rms_norm_impl

    def counting(*args):
        calls.append("body")
        return body(*args)

    monkeypatch.setattr(rms_norm, "_strict_rms_norm_impl", counting)
    x = torch.randn(3, 8)
    weight = torch.ones(8)
    with torch.inference_mode():
        rms_norm.strict_rms_norm(x, weight, eps=1e-6)
    assert calls == ["body"]
    # Autograd inputs keep the registered op (and its autograd contract).
    rms_norm.strict_rms_norm(x, torch.ones(8, requires_grad=True), eps=1e-6)
    assert calls == ["body"]


def test_strict_rms_norm_stays_one_custom_op_under_torch_compile():
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm

    @torch.compile(backend=backend, fullgraph=True)
    def norm(x, weight):
        return rms_norm.strict_rms_norm(x, weight, eps=1e-6)

    x = torch.randn(3, 8)
    weight = torch.ones(8)
    assert torch.equal(norm(x, weight), torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6))
    targets = [str(node.target) for node in graphs[0].graph.nodes if node.op == "call_function"]
    assert any("rl_kernel.strict_rms_norm" in target for target in targets)


def test_deterministic_all_reduce_routes_eager_calls_to_the_body(monkeypatch):
    calls = []
    monkeypatch.setattr(
        collectives,
        "_deterministic_all_reduce_impl",
        lambda tensor, handle: calls.append(("body", handle)),
    )
    monkeypatch.setattr(
        collectives,
        "_deterministic_all_reduce_",
        lambda tensor, handle: calls.append(("op", handle)),
    )
    value = torch.ones(4)
    with torch.inference_mode():
        assert collectives.deterministic_all_reduce_inplace(value, collective_handle=3) is value
        with FakeTensorMode():
            collectives.deterministic_all_reduce_inplace(torch.empty(4), collective_handle=4)
    # Outside inference mode the registered op runs.
    collectives.deterministic_all_reduce_inplace(value, collective_handle=5)
    assert calls == [("body", 3), ("op", 4), ("op", 5)]


@pytest.mark.parametrize(
    "name,args",
    [
        ("_qwen3_ffn_packed_inference", 3),
        ("_qwen3_ffn_packed_inference_to_staging", 4),
    ],
)
def test_packed_ffn_routes_eager_calls_to_the_body(monkeypatch, name, args):
    calls = []
    monkeypatch.setattr(cuda_ffn, f"{name}_impl", lambda *a: calls.append("body"))
    monkeypatch.setattr(cuda_ffn, f"{name}_op", lambda *a: calls.append("op"))
    tensors = [torch.ones(2, 2) for _ in range(args)]
    with torch.inference_mode():
        getattr(cuda_ffn, name)(*tensors)
    getattr(cuda_ffn, name)(*tensors)
    tensors[0] = torch.ones(2, 2, requires_grad=True)
    with torch.inference_mode():
        getattr(cuda_ffn, name)(*tensors)
    assert calls == ["body", "op", "op"]


@pytest.fixture
def fresh_transparent_registry(monkeypatch):
    monkeypatch.setattr(eager_dispatch, "_TRANSPARENT_ROOTS", [])
    monkeypatch.setattr(
        eager_dispatch, "_TYPE_ALLOWED", {torch.Tensor: True, torch.nn.Parameter: True}
    )


class _ForwardingParameter(torch.nn.Parameter):
    """Shaped like vLLM's BasevLLMParameter: forwards to Parameter's disabled impl."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return super().__torch_function__(func, types, args, kwargs or {})


class _ForwardingChild(_ForwardingParameter):
    pass


class _ReOverridingChild(_ForwardingParameter):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return super().__torch_function__(func, types, args, kwargs or {})


class _ArgumentChangingParameter(torch.nn.Parameter):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return super().__torch_function__(func, types, tuple(reversed(args)), kwargs or {})


class _ResultWrappingParameter(torch.nn.Parameter):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        out = super().__torch_function__(func, types, args, kwargs or {})
        return out.as_subclass(cls) if isinstance(out, torch.Tensor) else out


def _parameter(cls, value):
    return torch.Tensor._make_subclass(cls, value, False)


def test_registered_forwarding_subclass_takes_the_fast_path(fresh_transparent_registry):
    weight = _parameter(_ForwardingParameter, torch.ones(8))
    with torch.inference_mode():
        assert not direct_call_allowed(weight)
    assert eager_dispatch.register_dispatch_transparent_type(_ForwardingParameter)
    with torch.inference_mode():
        assert direct_call_allowed(weight)
        assert direct_call_allowed(_parameter(_ForwardingChild, torch.ones(8)))
        # A subclass that overrides again is not covered by the registration.
        assert not direct_call_allowed(_parameter(_ReOverridingChild, torch.ones(8)))
    assert not direct_call_allowed(weight)  # still inference mode only


@pytest.mark.parametrize(
    "cls",
    [
        _TorchFunctionSubclass,  # Tensor.__torch_function__ re-wraps results
        _PlainSubclass,
        _TorchDispatchSubclass,
        _ArgumentChangingParameter,
        _ResultWrappingParameter,
    ],
)
def test_registration_rejects_subclasses_that_change_the_call(fresh_transparent_registry, cls):
    assert not eager_dispatch.register_dispatch_transparent_type(cls)
    assert eager_dispatch._TRANSPARENT_ROOTS == []


def test_registered_subclass_weight_matches_the_op_bitwise(fresh_transparent_registry, monkeypatch):
    assert eager_dispatch.register_dispatch_transparent_type(_ForwardingParameter)
    calls = []
    body = rms_norm._strict_rms_norm_impl

    def counting(*args):
        calls.append("body")
        return body(*args)

    monkeypatch.setattr(rms_norm, "_strict_rms_norm_impl", counting)
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(5, 64, generator=generator).to(torch.bfloat16)
    plain = torch.randn(64, generator=generator).to(torch.bfloat16)
    weight = _parameter(_ForwardingParameter, plain.clone())
    with torch.inference_mode():
        fast = rms_norm.strict_rms_norm(x, weight, eps=1e-6)
        via_op_subclass = torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6)
        via_op_plain = torch.ops.rl_kernel.strict_rms_norm(x, plain, 1e-6)
    assert calls == ["body"]
    assert type(fast) is type(via_op_subclass) is type(via_op_plain) is torch.Tensor
    assert torch.equal(fast, via_op_subclass) and torch.equal(fast, via_op_plain)


class _NoOpFunctionMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def test_direct_call_allowed_falls_back_under_a_torch_function_mode():
    with torch.inference_mode():
        assert direct_call_allowed(torch.ones(2))
        with _NoOpFunctionMode():
            assert not direct_call_allowed(torch.ones(2))


class _CountingForwardingParameter(torch.nn.Parameter):
    calls = 0

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls += 1
        return super().__torch_function__(func, types, args, kwargs or {})


def test_body_runs_like_the_op_with_subclass_handling_disabled(fresh_transparent_registry):
    """The op path calls the override once and runs the op with subclass
    handling disabled; the fast path skips that one call and runs the body
    under the same guard, so no op inside the body reaches the override."""

    assert eager_dispatch.register_dispatch_transparent_type(_CountingForwardingParameter)
    x = torch.randn(3, 8)
    plain = torch.randn(8)
    weight = _parameter(_CountingForwardingParameter, plain.clone())
    with torch.inference_mode():
        _CountingForwardingParameter.calls = 0
        via_op = torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6)
        assert _CountingForwardingParameter.calls == 1
        _CountingForwardingParameter.calls = 0
        fast = rms_norm.strict_rms_norm(x, weight, eps=1e-6)
        assert _CountingForwardingParameter.calls == 0
        with eager_dispatch.eager_body():
            assert torch.equal(x + 0, x)  # plain tensors are unaffected
    assert torch.equal(fast, via_op)
    assert type(fast) is type(via_op) is torch.Tensor
