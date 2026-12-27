# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strategy selection checks, including on CPU hosts without a Triton runtime."""

import sys
from importlib.util import find_spec, module_from_spec
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch

from rl_engine.contracts.operators.softcapped_selected_logprob import (
    SUPPORTED_DTYPES,
    TILE_SIZE,
    validate_inputs,
)


@pytest.fixture(scope="module")
def core():
    """Run the real host code even when a CPU installation lacks Triton."""
    try:
        import triton
    except ImportError:
        triton = None
    if torch.cuda.is_available() or hasattr(triton, "jit"):
        from rl_engine.backends.shared.triton.logprob import softcapped_selected_logprob

        return softcapped_selected_logprob

    spec = find_spec("rl_engine.backends.shared.triton.logprob.softcapped_selected_logprob")
    module = module_from_spec(spec)
    dependencies = (
        "triton",
        "triton.language",
        "triton.language.extra",
        "rl_engine.backends.shared.triton.reduction",
    )
    with patch.dict(sys.modules, {name: MagicMock() for name in dependencies}):
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "shape,ids,cap,error,message",
    [
        ((4,), [0], 30.0, ValueError, "shape"),
        ((1, 4), [0, 0], 30.0, ValueError, "shape"),
        ((1, 4), [0.0], 30.0, TypeError, "int64"),
        ((1, 4), [0], 0.0, ValueError, "softcap"),
    ],
)
def test_public_input_errors_precede_dispatch(core, monkeypatch, shape, ids, cap, error, message):
    """Reject malformed metadata before choosing a schedule or allocating outputs."""
    monkeypatch.setattr(core, "_SUPPORTED_DEVICES", ("cpu",))

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid inputs reached dispatch")

    monkeypatch.setattr(core, "_use_parallel", forbidden)
    monkeypatch.setattr(torch.Tensor, "new_empty", forbidden)
    op = core.TritonSoftcappedSelectedLogprobOp()
    with pytest.raises(error, match=message):
        op(torch.zeros(shape), torch.tensor(ids), softcap=cap)


def test_autograd_saves_prepared_inputs_for_each_graph(core, monkeypatch):
    """Backward must read the same contiguous inputs and statistics as its own forward."""
    states = {}

    def launch(logits, token_ids, softcap, *, parallel):
        assert parallel is None
        assert logits.is_contiguous() and token_ids.is_contiguous()
        row_max, log_sum = torch.zeros(logits.shape[0]), torch.ones(logits.shape[0])
        states[softcap] = logits, token_ids, row_max, log_sum
        return logits[:, 0] * softcap, row_max, log_sum

    def backward(logits, token_ids, upstream, row_max, log_sum, softcap):
        saved = logits, token_ids, row_max, log_sum
        assert all(a is b for a, b in zip(saved, states[softcap], strict=True))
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


def test_backend_uses_shared_input_and_reduction_contract(core):
    """The backend does not maintain a second copy of reference metadata."""
    assert core.TILE_SIZE == TILE_SIZE
    assert core.validate_inputs is validate_inputs


def test_triton_supported_devices(core):
    """The Triton backend rejects CPU inputs before dispatch."""
    assert core._SUPPORTED_DEVICES == ("cuda", "hip", "xpu", "musa")
    op = core.TritonSoftcappedSelectedLogprobOp()
    with pytest.raises(RuntimeError, match="Triton requires a GPU tensor"):
        op(torch.zeros((1, 4)), torch.tensor([0]), softcap=30.0)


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
    """The first element of the 40th tile is enough to switch schedules."""
    monkeypatch.setattr(core, "TILE_SIZE", tile_size)
    assert not core._use_parallel(1, 39 * tile_size)
    assert core._use_parallel(1, 39 * tile_size + 1)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize(
    "rows,vocab,parallel",
    [
        (0, 262144, False),
        (1, 1025, False),
        (1, 31744, False),
        (1, 31745, False),
        (1, 39936, False),
        (1, 39937, True),
        (1, 48128, True),
        (1, 48129, True),
        (16, 262144, True),
        (1024, 48129, True),
        (1025, 48129, True),
        (4096, 39937, True),
        (4097, 39937, False),
        (65536, 262144, False),
        (4096, 32768, False),
        (4097, 32768, False),
        (1, 2097153, True),
    ],
)
def test_pinned_schedule_leaves_auto_dispatch_unchanged(
    core, monkeypatch, dtype, rows, vocab, parallel
):
    """Exercise the real launcher on meta tensors and record which kernels it launches."""
    monkeypatch.setattr(core, "_SUPPORTED_DEVICES", ("meta",))
    monkeypatch.setattr(torch, "get_device_module", MagicMock())
    monkeypatch.setattr(core.triton, "cdiv", lambda n, d: (n + d - 1) // d)
    logits = torch.empty((rows, vocab), dtype=dtype, device="meta")
    ids = torch.empty(rows, dtype=torch.int64, device="meta")

    row = ["kernel"]
    split = ["max_partial_kernel", "max_merge_kernel", "partial_kernel", "merge_kernel"]
    calls = []
    for name in row + split:
        kernel = MagicMock()
        kernel.__getitem__.return_value.side_effect = (
            lambda *args, stage=name, **kwargs: calls.append((stage, kwargs["num_warps"]))
        )
        monkeypatch.setattr(core, f"_softcapped_selected_logprob_fwd_{name}", kernel)

    op = core.TritonSoftcappedSelectedLogprobOp()
    op(logits.requires_grad_(), ids, softcap=30.0)
    with torch.inference_mode():
        for forced in (False, True):
            core._SoftcappedSelectedLogprobTritonFunction.apply(logits, ids, 30.0, forced)
        op(logits, ids, softcap=30.0)
    row_calls = [("kernel", 2 if rows > 4096 else 4)]
    split_calls = [(stage, 2) for stage in split]
    auto = split_calls if parallel else row_calls
    assert calls == (auto + row_calls + split_calls + auto if rows else [])
