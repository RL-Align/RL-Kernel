# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strategy selection checks, including on CPU hosts without a Triton runtime."""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.contracts.operators.softcapped_selected_logprob import (
    REDUCTION_CONFIG,
    SUPPORTED_DTYPES,
    TRITON_SUPPORTED_DEVICES,
    SoftcappedLogprobReductionConfig,
)


def _host_validation_and_dispatch_module():
    """Load production policy, validation and host dispatch when Triton is unavailable.

    Skip the GPU imports and JIT kernels. The tests use the same Python
    validation, dispatch and autograd code on hosts without a GPU.
    """
    path = (
        Path(__file__).resolve().parents[5]
        / "rl_engine/backends/shared/triton/logprob/softcapped_selected_logprob.py"
    )
    source = ast.parse(path.read_text(), filename=str(path))
    body = []
    for node in source.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(decorator, ast.Attribute)
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id == "triton"
            and decorator.attr == "jit"
            for decorator in node.decorator_list
        ):
            continue
        if isinstance(node, ast.Import):
            node.names = [name for name in node.names if name.name.split(".")[0] != "triton"]
            if not node.names:
                continue
        elif isinstance(node, ast.ImportFrom) and (
            (node.module or "").split(".")[0] == "triton"
            or (node.module or "").startswith("rl_engine.backends.shared.triton.reduction")
        ):
            continue
        body.append(node)
    module = ModuleType("_softcapped_logprob_host_validation_and_dispatch")
    sys.modules[module.__name__] = module
    try:
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), vars(module))
    except Exception:
        sys.modules.pop(module.__name__, None)
        raise
    return module


@pytest.fixture(scope="module")
def core():
    if not torch.cuda.is_available():
        try:
            import triton
        except ImportError:
            triton = None
        if triton is None or not hasattr(triton, "jit"):
            module = _host_validation_and_dispatch_module()
            try:
                yield module
            finally:
                sys.modules.pop(module.__name__, None)
            return
    # A GPU host must fail, not skip, if its Triton backend cannot be imported.
    from rl_engine.backends.shared.triton.logprob import softcapped_selected_logprob

    yield softcapped_selected_logprob


@pytest.mark.parametrize("invalid", ("shape", "ids_shape", "ids_dtype", "softcap"))
def test_public_input_errors_precede_dispatch(core, monkeypatch, invalid):
    """Reject malformed metadata before choosing a schedule or entering autograd."""
    monkeypatch.setattr(core, "TRITON_SUPPORTED_DEVICES", ("cpu",))

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid inputs reached dispatch")

    monkeypatch.setattr(core, "_use_parallel", forbidden)
    monkeypatch.setattr(
        core,
        "_SoftcappedSelectedLogprobTritonFunction",
        SimpleNamespace(apply=forbidden),
        raising=False,
    )
    logits, ids, cap = torch.zeros((1, 4)), torch.tensor([0]), 30.0
    if invalid == "shape":
        logits = logits[0]
    elif invalid == "ids_shape":
        ids = ids.repeat(2)
    elif invalid == "ids_dtype":
        ids = ids.float()
    else:
        cap = 0.0
    op = core.TritonSoftcappedSelectedLogprobOp()
    error = TypeError if invalid == "ids_dtype" else ValueError
    message = {"shape": "shape", "ids_shape": "shape", "ids_dtype": "int64", "softcap": "softcap"}
    with pytest.raises(error, match=message[invalid]):
        op(logits, ids, softcap=cap)


def test_autograd_saves_prepared_inputs_for_each_graph(core, monkeypatch):
    """Save the launcher's contiguous inputs once and retain each call's state for backward.

    A simple linear CPU launcher isolates autograd ownership from GPU arithmetic,
    which is covered by the operator's accuracy and bitwise consistency tests.
    """
    monkeypatch.setattr(core, "TRITON_SUPPORTED_DEVICES", ("cpu",))
    states = {}

    def launch(logits, token_ids, softcap, *, parallel):
        assert not parallel
        assert not logits.is_contiguous() and not token_ids.is_contiguous()
        prepared = logits.contiguous()
        result = core._ForwardResult(
            logits=prepared,
            token_ids=token_ids.contiguous(),
            selected_logprob=prepared[:, 0] * softcap,
            row_max=torch.zeros(prepared.shape[0]),
            log_sum_exp_shifted=torch.ones(prepared.shape[0]),
        )
        states[softcap] = result
        return result

    def backward(logits, token_ids, upstream, row_max, log_sum_exp_shifted, softcap):
        state = states[softcap]
        assert logits is state.logits and token_ids is state.token_ids
        assert row_max is state.row_max and log_sum_exp_shifted is state.log_sum_exp_shifted
        gradient = torch.zeros_like(logits)
        gradient[:, 0] = upstream * softcap
        return gradient

    monkeypatch.setattr(core, "_launch_softcapped_selected_logprob_fwd", launch)
    monkeypatch.setattr(core, "_launch_softcapped_selected_logprob_bwd", backward)
    op = core.TritonSoftcappedSelectedLogprobOp()
    base = torch.arange(16.0).reshape(2, 8).requires_grad_(True)
    logits, ids = base[:, ::2], torch.tensor([0, 0, 1, 0])[::2]
    outputs = {cap: op(logits, ids, softcap=cap) for cap in (17.3, 30.0)}
    # PyTorch rejects a malformed upstream before calling our backward launcher.
    with pytest.raises(RuntimeError, match="Mismatch in shape"):
        torch.autograd.grad(outputs[17.3], base, torch.ones(3))
    for cap in (30.0, 17.3, 30.0):
        output = outputs[cap]
        torch.testing.assert_close(output, logits[:, 0] * cap, rtol=0, atol=0)
        upstream = torch.tensor([0.25, 0.0, -2.0, 0.0])[::2]
        (gradient,) = torch.autograd.grad(output, base, upstream, retain_graph=True)
        expected = torch.zeros_like(base)
        expected[:, 0] = upstream * cap
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


@pytest.mark.parametrize("softcap", (0.0, -1.0, float("nan"), float("inf"), 1e-50, 100.0))
def test_softcap_rejects_unsafe_values(core, softcap):
    with pytest.raises(ValueError, match="softcap"):
        core._validate_softcap(softcap, 1)


def test_softcap_range_depends_on_vocabulary(core):
    for cap in (1.0, 17.3, 20.0, 30.0, 50.0):
        core._validate_softcap(cap, 262144)
    core._validate_softcap(80.0, 1)
    with pytest.raises(ValueError, match="V=32768.*FP32 exp/sum range"):
        core._validate_softcap(80.0, 32768)


def test_backend_uses_shared_input_and_reduction_contract(core):
    """The backend does not maintain a second copy of reference metadata."""
    assert core.REDUCTION_CONFIG is REDUCTION_CONFIG
    assert core.SUPPORTED_DTYPES is SUPPORTED_DTYPES
    assert core.TRITON_SUPPORTED_DEVICES is TRITON_SUPPORTED_DEVICES


@pytest.mark.parametrize(
    "device,hip_version,expected",
    (
        ("cuda", None, {"enable_fp_fusion": False, "enable_reflect_ftz": False}),
        ("cuda", "test-rocm", {"enable_fp_fusion": False, "allow_flush_denorm": False}),
        ("cpu", "test-rocm", {"enable_fp_fusion": False}),
        ("xpu", None, {"enable_fp_fusion": False}),
    ),
)
def test_math_options_preserve_subnormals_without_foreign_backend_flags(
    core, monkeypatch, device, hip_version, expected
):
    """Both GPU builds use CUDA devices; a ROCm build alone does not select GPU flags."""
    compiler = ModuleType("triton.backends.nvidia.compiler")

    class CUDAOptions:
        enable_reflect_ftz = True

    compiler.CUDAOptions = CUDAOptions
    monkeypatch.setitem(sys.modules, compiler.__name__, compiler)
    monkeypatch.setattr(torch.version, "hip", hip_version)
    assert core._math_launch_options(torch.device(device)) == expected


def test_older_cuda_backend_cannot_silently_ignore_subnormal_preservation(core, monkeypatch):
    """Older compilers must report the missing capability before launching kernels."""
    compiler = ModuleType("triton.backends.nvidia.compiler")
    compiler.CUDAOptions = type("CUDAOptions", (), {})
    monkeypatch.setitem(sys.modules, compiler.__name__, compiler)
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="enable_reflect_ftz.*Upgrade Triton"):
        core._math_launch_options(torch.device("cuda"))


@pytest.mark.parametrize("tile_size", (16, 512, 1024, 2048))
def test_selector_counts_tiles_using_the_shared_config(core, monkeypatch, tile_size):
    """The first element of the 32nd tile is enough to switch schedules."""
    monkeypatch.setattr(
        core, "REDUCTION_CONFIG", SoftcappedLogprobReductionConfig(tile_size=tile_size)
    )
    assert not core._use_parallel(1, 31 * tile_size)
    assert core._use_parallel(1, 31 * tile_size + 1)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize(
    "rows,vocab,parallel",
    [
        (0, 262144, False),
        (1, 1025, False),
        (1, 31744, False),
        (1, 31745, True),
        (16, 262144, True),
        (4096, 32768, True),
        (4097, 32768, False),
        (1, 2097153, True),
    ],
)
def test_public_dispatch_uses_only_shape(core, monkeypatch, dtype, rows, vocab, parallel):
    """Check real shape boundaries without allocating large tensors or launching a kernel."""
    monkeypatch.setattr(core, "TRITON_SUPPORTED_DEVICES", ("meta",))
    logits = torch.empty((rows, vocab), dtype=dtype, device="meta")
    ids = torch.empty(rows, dtype=torch.int64, device="meta")

    def launch(logits, token_ids, softcap, *, parallel):
        calls.append(parallel)
        output = logits.new_empty(rows, dtype=torch.float32)
        return core._ForwardResult(logits, token_ids, output, output, output)

    calls = []
    monkeypatch.setattr(core, "_launch_softcapped_selected_logprob_fwd", launch)
    op = core.TritonSoftcappedSelectedLogprobOp()
    op(logits.requires_grad_(), ids, softcap=30.0)
    with torch.inference_mode():
        op(logits, ids, softcap=30.0)
    assert calls == [parallel, parallel]
