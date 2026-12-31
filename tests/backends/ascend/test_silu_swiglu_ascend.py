# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend SiLU/SwiGLU forward/backward contract verification.

Covers logical intermediate 512 and expert token counts 0/1/7/128, empty and
unaligned tails, BF16 finite extremes, fused-vs-separate cast/rounding,
determinism and batch/chunk/layout invariance, raw-bit kernel path provenance,
and native fallback behavior.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from rl_engine.backends.ascend.activation import silu as silu_backend
from rl_engine.backends.ascend.activation import swiglu as swiglu_backend
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.platforms.device import device_ctx
from rl_engine.reference.activation.swiglu import NativeSiLUOp, NativeSwiGLUOp
from rl_engine.runtime.registry import KernelRegistry

_CONTRACT = load_contract()
_WIDTH = 512
_BF16 = torch.bfloat16
_BF16_MAX = float(torch.finfo(torch.bfloat16).max)
_TAIL_COUNTS = (1, 7, 15, 31, 33, 513, 2047, 2049, 4097, 65539)


def _tol(dtype: torch.dtype, judgment: str) -> tuple[float, float]:
    spec = resolve_tolerance(
        _CONTRACT,
        judgment=judgment,
        op_class="elementwise",
        dtype=dtype,
        backend_profile="ascend_bf16",
    )
    return spec.atol, spec.rtol


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine import _C_npu
    except Exception:
        return False
    names = (
        "silu_forward",
        "silu_backward",
        "silu_autograd",
        "swiglu_forward",
        "swiglu_backward",
        "swiglu_autograd",
    )
    return _C_npu is not None and all(hasattr(_C_npu, name) for name in names)


requires_npu = pytest.mark.skipif(not _npu_available(), reason="Ascend NPU required.")


@pytest.fixture
def _ascend_kernel_required() -> None:
    if not _npu_available():
        pytest.skip("Ascend NPU required.")
    if not _ascend_kernel_available():
        pytest.fail(
            "Ascend activation kernels are not compiled/exported on this NPU host; "
            "rebuild with KERNEL_ALIGN_FORCE_ASCEND=1 python3 setup.py build_ext --inplace."
        )


requires_kernel = pytest.mark.usefixtures("_ascend_kernel_required")


def _cpu_randn(shape: tuple[int, ...], seed: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)


def _ref_silu_fp32(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * torch.sigmoid(xf)


def _ref_silu_grad_fp32(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    dyf = dy.float()
    s = torch.sigmoid(xf)
    return dyf * (s + xf * s * (1.0 - s))


def _ref_swiglu_fp32(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gf = gate.float()
    return (gf * torch.sigmoid(gf)) * up.float()


def _ref_swiglu_grad_fp32(
    gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    gf, uf, dyf = gate.float(), up.float(), dy.float()
    s = torch.sigmoid(gf)
    silu = gf * s
    d_up = dyf * silu
    d_gate = (dyf * uf) * (s + gf * s * (1.0 - s))
    return d_gate, d_up


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return tensor.view(torch.int16)
    if tensor.dtype is torch.float32:
        return tensor.view(torch.int32)
    raise TypeError(f"unsupported bit-view dtype: {tensor.dtype}")


def _unravel(shape: tuple[int, ...], flat_index: int | None) -> tuple[int, ...] | None:
    if flat_index is None:
        return None
    if not shape:
        return ()
    remaining = flat_index
    coords: list[int] = []
    for dim in reversed(shape):
        coords.append(remaining % dim)
        remaining //= dim
    coords.reverse()
    return tuple(coords)


def _bit_compare(lhs: torch.Tensor, rhs: torch.Tensor) -> dict[str, Any]:
    left, right = _raw_bits(lhs), _raw_bits(rhs)
    assert left.shape == right.shape, (tuple(left.shape), tuple(right.shape))
    mismatch = left != right
    total = int(left.numel())
    count = int(mismatch.sum().item())
    first = None
    if count:
        first = _unravel(tuple(left.shape), int(mismatch.reshape(-1).nonzero()[0].item()))
    max_abs = 0.0
    if count:
        diff = (lhs.detach().cpu().float() - rhs.detach().cpu().float()).abs()
        finite = diff[torch.isfinite(diff)]
        max_abs = float(finite.max().item()) if finite.numel() else float("inf")
    return {
        "total": total,
        "bit_mismatch": count,
        "max_abs": max_abs,
        "first_mismatch": first,
    }


def _compare_metrics(
    candidate: torch.Tensor,
    reference_fp32: torch.Tensor,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    cand = candidate.detach().cpu().float()
    ref = reference_fp32.detach().cpu().float()
    assert cand.shape == ref.shape, (tuple(cand.shape), tuple(ref.shape))
    total = int(cand.numel())
    if total == 0:
        return {"total": 0, "max_abs": 0.0, "max_rel": 0.0, "failing": 0, "passed": True}
    finite_pair = torch.isfinite(cand) & torch.isfinite(ref)
    inf_pair = torch.isinf(cand) & torch.isinf(ref) & (torch.signbit(cand) == torch.signbit(ref))
    nan_pair = torch.isnan(cand) & torch.isnan(ref)
    close = torch.zeros_like(finite_pair)
    if finite_pair.any():
        close[finite_pair] = torch.isclose(
            cand[finite_pair], ref[finite_pair], atol=atol, rtol=rtol
        )
    ok = (finite_pair & close) | inf_pair | nan_pair
    failing = int((~ok).sum().item())
    if finite_pair.any():
        abs_err = (cand[finite_pair] - ref[finite_pair]).abs()
        max_abs = float(abs_err.max().item())
        max_rel = float((abs_err / ref[finite_pair].abs().clamp_min(1e-12)).max().item())
    else:
        max_abs = 0.0
        max_rel = 0.0
    return {
        "total": total,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "failing": failing,
        "passed": failing == 0,
    }


def _assert_close(
    label: str,
    candidate: torch.Tensor,
    reference_fp32: torch.Tensor,
    dtype: torch.dtype,
    judgment: str,
) -> dict[str, Any]:
    atol, rtol = _tol(dtype, judgment)
    metrics = _compare_metrics(candidate, reference_fp32, atol, rtol)
    assert metrics["passed"], (
        f"{label}: failing={metrics['failing']}/{metrics['total']} "
        f"max_abs={metrics['max_abs']:.6e} max_rel={metrics['max_rel']:.6e} "
        f"atol={atol:g} rtol={rtol:g}"
    )
    return metrics


def _run_silu_backward(
    x_cpu: torch.Tensor, dy_cpu: torch.Tensor, *, fp32_output: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x_cpu.to("npu").requires_grad_(True)
    op = silu_backend.SiLUAscendOp()
    out = op.forward_fp32(x) if fp32_output else op.forward(x)
    (d_x,) = torch.autograd.grad(out, (x,), dy_cpu.to("npu").to(out.dtype))
    return out, d_x


def _run_swiglu_backward(
    gate_cpu: torch.Tensor, up_cpu: torch.Tensor, dy_cpu: torch.Tensor, *, fp32_output: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gate = gate_cpu.to("npu").requires_grad_(True)
    up = up_cpu.to("npu").requires_grad_(True)
    op = swiglu_backend.SwiGLUAscendOp()
    out = op.forward_fp32(gate, up) if fp32_output else op.forward(gate, up)
    d_gate, d_up = torch.autograd.grad(out, (gate, up), dy_cpu.to("npu").to(out.dtype))
    return out, d_gate, d_up


def _mode_inputs(mode: str, shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "normal":
        return _cpu_randn(shape, seed), _cpu_randn(shape, seed + 1)
    if mode == "zeros":
        return torch.zeros(shape, dtype=_BF16), torch.zeros(shape, dtype=_BF16)
    if mode == "large_pos":
        return torch.full(shape, 1000.0, dtype=_BF16), torch.full(shape, 1000.0, dtype=_BF16)
    if mode == "large_neg":
        return torch.full(shape, -1000.0, dtype=_BF16), torch.full(shape, -1000.0, dtype=_BF16)
    raise ValueError(mode)


class _RecordingCModule:
    """Proxy real _C_npu symbols to prove the native path actually ran."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._real, name)
        if name in (
            "silu_forward",
            "silu_backward",
            "silu_autograd",
            "swiglu_forward",
            "swiglu_backward",
            "swiglu_autograd",
        ):

            def _recorded(*args: Any, **kwargs: Any) -> Any:
                self.calls.append(name)
                return attr(*args, **kwargs)

            return _recorded
        return attr


@requires_kernel
class TestContractAccuracy:
    @pytest.mark.parametrize("shape", [(1, _WIDTH), (7, _WIDTH), (128, _WIDTH)])
    @pytest.mark.parametrize("mode", ["normal", "zeros", "large_pos", "large_neg"])
    def test_silu_forward_and_dx_contract(self, shape, mode):
        x_cpu = _mode_inputs(mode, shape, seed=101)[0]
        dy_cpu = _cpu_randn(shape, seed=201)
        out, d_x = _run_silu_backward(x_cpu, dy_cpu)
        assert out.dtype is _BF16 and out.shape == shape
        assert d_x.dtype is _BF16 and d_x.shape == shape
        _assert_close("silu forward", out, _ref_silu_fp32(x_cpu), _BF16, "forward_accuracy")
        _assert_close(
            "silu dX", d_x, _ref_silu_grad_fp32(x_cpu, dy_cpu), _BF16, "gradient_accuracy"
        )

    @pytest.mark.parametrize("shape", [(1, _WIDTH), (7, _WIDTH), (128, _WIDTH)])
    @pytest.mark.parametrize("mode", ["normal", "zeros", "large_pos", "large_neg"])
    def test_swiglu_forward_and_grads_contract(self, shape, mode):
        gate_cpu, up_cpu = _mode_inputs(mode, shape, seed=301)
        dy_cpu = _cpu_randn(shape, seed=401)
        out, d_gate, d_up = _run_swiglu_backward(gate_cpu, up_cpu, dy_cpu)
        assert out.dtype is _BF16 and out.shape == shape
        assert d_gate.dtype is _BF16 and d_up.dtype is _BF16
        _assert_close(
            "swiglu forward", out, _ref_swiglu_fp32(gate_cpu, up_cpu), _BF16, "forward_accuracy"
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(gate_cpu, up_cpu, dy_cpu)
        _assert_close("swiglu dGate", d_gate, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("swiglu dUp", d_up, ref_up, _BF16, "gradient_accuracy")

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_dtype_round_trip_and_cast_position(self, dtype):
        shape = (7, _WIDTH)
        x_cpu = _cpu_randn(shape, seed=501, dtype=dtype)
        up_cpu = _cpu_randn(shape, seed=502, dtype=dtype)
        dy_cpu = _cpu_randn(shape, seed=503, dtype=dtype)
        out_s, d_x = _run_silu_backward(x_cpu, dy_cpu)
        out_g, d_gate, d_up = _run_swiglu_backward(x_cpu, up_cpu, dy_cpu)
        for out, d_out in ((out_s, d_x), (out_g, d_gate), (out_g, d_up)):
            assert out.dtype is dtype
            assert d_out.dtype is dtype
        _assert_close("silu dtype forward", out_s, _ref_silu_fp32(x_cpu), dtype, "forward_accuracy")
        _assert_close(
            "silu dtype dX", d_x, _ref_silu_grad_fp32(x_cpu, dy_cpu), dtype, "gradient_accuracy"
        )
        _assert_close(
            "swiglu dtype forward",
            out_g,
            _ref_swiglu_fp32(x_cpu, up_cpu),
            dtype,
            "forward_accuracy",
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(x_cpu, up_cpu, dy_cpu)
        _assert_close("swiglu dtype dGate", d_gate, ref_gate, dtype, "gradient_accuracy")
        _assert_close("swiglu dtype dUp", d_up, ref_up, dtype, "gradient_accuracy")
        # forward() must equal a single final cast of the FP32-intermediate path.
        silu_fp32 = silu_backend.SiLUAscendOp().forward_fp32(x_cpu.to("npu"))
        swiglu_fp32 = swiglu_backend.SwiGLUAscendOp().forward_fp32(
            x_cpu.to("npu"), up_cpu.to("npu")
        )
        expected_s = silu_fp32.cpu().to(dtype)
        expected_g = swiglu_fp32.cpu().to(dtype)
        assert _bit_compare(out_s, expected_s)["bit_mismatch"] == 0
        assert _bit_compare(out_g, expected_g)["bit_mismatch"] == 0

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_fp32_path_and_dtype_gradient_paths(self, dtype):
        shape = (7, _WIDTH)
        x_cpu = _cpu_randn(shape, seed=601, dtype=dtype)
        up_cpu = _cpu_randn(shape, seed=602, dtype=dtype)
        dy_cpu = _cpu_randn(shape, seed=603, dtype=dtype)
        out_s, d_x = _run_silu_backward(x_cpu, dy_cpu, fp32_output=True)
        out_g, d_gate, d_up = _run_swiglu_backward(x_cpu, up_cpu, dy_cpu, fp32_output=True)
        assert out_s.dtype is torch.float32 and out_g.dtype is torch.float32
        _assert_close(
            "silu forward_fp32", out_s, _ref_silu_fp32(x_cpu), torch.float32, "forward_accuracy"
        )
        _assert_close(
            "swiglu forward_fp32",
            out_g,
            _ref_swiglu_fp32(x_cpu, up_cpu),
            torch.float32,
            "forward_accuracy",
        )
        # backward through x.float() returns grads in the original input dtype.
        assert d_x.dtype is dtype and d_gate.dtype is dtype and d_up.dtype is dtype
        _assert_close(
            "silu forward_fp32 dX",
            d_x,
            _ref_silu_grad_fp32(x_cpu, dy_cpu),
            dtype,
            "gradient_accuracy",
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(x_cpu, up_cpu, dy_cpu)
        _assert_close("swiglu fp32 dGate", d_gate, ref_gate, dtype, "gradient_accuracy")
        _assert_close("swiglu fp32 dUp", d_up, ref_up, dtype, "gradient_accuracy")


@requires_kernel
class TestEmptyAndBoundaries:
    @pytest.mark.parametrize("shape", [(0,), (0, _WIDTH), (_WIDTH, 0)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_empty_forward_backward_all_dtypes(self, shape, dtype):
        x_cpu = torch.empty(shape, dtype=dtype)
        out_s, d_x = _run_silu_backward(x_cpu, x_cpu)
        assert out_s.shape == shape and out_s.dtype is dtype and out_s.numel() == 0
        assert d_x.shape == shape and d_x.dtype is dtype and d_x.numel() == 0
        out_g, d_gate, d_up = _run_swiglu_backward(x_cpu, x_cpu, x_cpu)
        for tensor in (out_g, d_gate, d_up):
            assert tensor.shape == shape and tensor.dtype is dtype
            assert tensor.numel() == 0
        with torch.no_grad():
            assert silu_backend.SiLUAscendOp().forward_fp32(x_cpu.to("npu")).dtype is torch.float32
            swiglu_out = swiglu_backend.SwiGLUAscendOp().forward_fp32(
                x_cpu.to("npu"), x_cpu.to("npu")
            )
            assert swiglu_out.dtype is torch.float32 and swiglu_out.numel() == 0

    def test_scalar_shape_contract(self):
        x_cpu = torch.tensor(0.75, dtype=_BF16)
        dy_cpu = torch.tensor(-1.25, dtype=_BF16)
        out_s, d_x = _run_silu_backward(x_cpu, dy_cpu)
        assert out_s.shape == () and d_x.shape == ()
        _assert_close("silu scalar", out_s, _ref_silu_fp32(x_cpu), _BF16, "forward_accuracy")
        _assert_close(
            "silu scalar dX", d_x, _ref_silu_grad_fp32(x_cpu, dy_cpu), _BF16, "gradient_accuracy"
        )
        out_g, d_gate, d_up = _run_swiglu_backward(x_cpu, x_cpu, dy_cpu)
        assert out_g.shape == () and d_gate.shape == () and d_up.shape == ()
        _assert_close(
            "swiglu scalar", out_g, _ref_swiglu_fp32(x_cpu, x_cpu), _BF16, "forward_accuracy"
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(x_cpu, x_cpu, dy_cpu)
        _assert_close("swiglu scalar dGate", d_gate, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("swiglu scalar dUp", d_up, ref_up, _BF16, "gradient_accuracy")

    def test_raw_entry_accepts_empty_tensors(self):
        from rl_engine import _C_npu

        for shape in [(0,), (0, _WIDTH)]:
            x = torch.empty(shape, dtype=_BF16, device="npu")
            out_s = _C_npu.silu_forward(x)
            dx_s = _C_npu.silu_backward(x, x)
            out_g = _C_npu.swiglu_forward(x, x)
            dg, du = _C_npu.swiglu_backward(x, x, x)
            for tensor in (out_s, dx_s, out_g, dg, du):
                assert tensor.shape == shape and tensor.dtype is _BF16
                assert tensor.numel() == 0

    @pytest.mark.parametrize("n", _TAIL_COUNTS)
    def test_unaligned_tail_counts_silu(self, n):
        x_cpu = _cpu_randn((n,), seed=700 + n)
        dy_cpu = _cpu_randn((n,), seed=900 + n)
        out, d_x = _run_silu_backward(x_cpu, dy_cpu)
        _assert_close("silu tail forward", out, _ref_silu_fp32(x_cpu), _BF16, "forward_accuracy")
        _assert_close(
            "silu tail dX", d_x, _ref_silu_grad_fp32(x_cpu, dy_cpu), _BF16, "gradient_accuracy"
        )
        # Explicit final element check: the tail must not be dropped or padded.
        _assert_close(
            "silu last element", out[-1:], _ref_silu_fp32(x_cpu[-1:]), _BF16, "forward_accuracy"
        )

    @pytest.mark.parametrize("n", _TAIL_COUNTS)
    def test_unaligned_tail_counts_swiglu(self, n):
        gate_cpu = _cpu_randn((n,), seed=1100 + n)
        up_cpu = _cpu_randn((n,), seed=1300 + n)
        dy_cpu = _cpu_randn((n,), seed=1500 + n)
        out, d_gate, d_up = _run_swiglu_backward(gate_cpu, up_cpu, dy_cpu)
        _assert_close(
            "swiglu tail forward",
            out,
            _ref_swiglu_fp32(gate_cpu, up_cpu),
            _BF16,
            "forward_accuracy",
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(gate_cpu, up_cpu, dy_cpu)
        _assert_close("swiglu tail dGate", d_gate, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("swiglu tail dUp", d_up, ref_up, _BF16, "gradient_accuracy")
        _assert_close(
            "swiglu last element",
            out[-1:],
            _ref_swiglu_fp32(gate_cpu[-1:], up_cpu[-1:]),
            _BF16,
            "forward_accuracy",
        )

    def _edge_vector(self, n: int = 4096) -> torch.Tensor:
        values = torch.tensor(
            [
                0.0,
                -0.0,
                1e-40,
                -1e-40,
                1e-38,
                -1e-38,
                1e-30,
                -1e-30,
                0.5,
                -0.5,
                1.0,
                -1.0,
                88.0,
                -88.0,
                89.0,
                -89.0,
                100.0,
                -100.0,
                1e10,
                -1e10,
                1e30,
                -1e30,
                _BF16_MAX,
                -_BF16_MAX,
            ],
            dtype=torch.float32,
        ).to(_BF16)
        injected = _cpu_randn((n,), seed=1701)
        positions = [0, 1, 2, 7, 31, 32, 33, 511, 512, 513, 1023, 2047, 2048, 2049]
        positions += list(range(2050, 2050 + 10))
        for index, value in zip(positions, values, strict=True):
            injected[index] = value
        return injected

    def test_silu_finite_extremes_and_signed_zero(self):
        x_cpu = self._edge_vector()
        dy_cpu = torch.ones_like(x_cpu)
        out, d_x = _run_silu_backward(x_cpu, dy_cpu)
        _assert_close("silu edge forward", out, _ref_silu_fp32(x_cpu), _BF16, "forward_accuracy")
        _assert_close(
            "silu edge dX", d_x, _ref_silu_grad_fp32(x_cpu, dy_cpu), _BF16, "gradient_accuracy"
        )
        assert not torch.isnan(out).any() and not torch.isnan(d_x).any()
        # Signed zero at the exact zero inputs in forward output.
        zero_bits = _raw_bits(out[:2]).tolist()
        ref_zero_bits = _raw_bits(_ref_silu_fp32(x_cpu[:2]).to(_BF16)).tolist()
        assert zero_bits == ref_zero_bits
        # forward_fp32 must stay finite-matching / overflow-matching in FP32.
        out_fp32 = silu_backend.SiLUAscendOp().forward_fp32(x_cpu.to("npu"))
        _assert_close(
            "silu edge forward_fp32",
            out_fp32,
            _ref_silu_fp32(x_cpu),
            torch.float32,
            "forward_accuracy",
        )

    def test_swiglu_finite_extremes_overflow_and_signed_zero(self):
        pairs = torch.tensor(
            [
                [0.0, 1.0],
                [-0.0, 1.0],
                [0.0, -1.0],
                [-0.0, -1.0],
                [_BF16_MAX, 1.0],
                [-_BF16_MAX, 1.0],
                [_BF16_MAX, _BF16_MAX],
                [_BF16_MAX, -_BF16_MAX],
                [-_BF16_MAX, _BF16_MAX],
                [-_BF16_MAX, -_BF16_MAX],
                [1e-40, _BF16_MAX],
                [-1e-40, _BF16_MAX],
                [_BF16_MAX, 1e-40],
                [1e10, 1e10],
                [-1e10, 1e10],
                [100.0, 100.0],
                [-100.0, 100.0],
                [-100.0, -100.0],
                [1e-30, 1e30],
                [-1e-30, 1e30],
                [88.0, 1.0],
                [-88.0, 1.0],
                [89.0, 1.0],
                [-89.0, 1.0],
            ],
            dtype=torch.float32,
        ).to(_BF16)
        gate_cpu = _cpu_randn((4096,), seed=1801)
        up_cpu = _cpu_randn((4096,), seed=1802)
        positions = [0, 1, 2, 3, 7, 31, 32, 33, 2047, 2048, 2049, 3000]
        positions += list(range(3010, 3022))
        for index, pair in zip(positions, pairs, strict=True):
            gate_cpu[index] = pair[0]
            up_cpu[index] = pair[1]
        dy_cpu = torch.ones_like(gate_cpu)
        out, d_gate, d_up = _run_swiglu_backward(gate_cpu, up_cpu, dy_cpu)
        _assert_close(
            "swiglu edge forward",
            out,
            _ref_swiglu_fp32(gate_cpu, up_cpu),
            _BF16,
            "forward_accuracy",
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(gate_cpu, up_cpu, dy_cpu)
        _assert_close("swiglu edge dGate", d_gate, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("swiglu edge dUp", d_up, ref_up, _BF16, "gradient_accuracy")
        # Overflow pairs must produce signed infinities, never NaN.
        assert torch.isposinf(out[positions[6] : positions[6] + 1]).all()
        assert torch.isneginf(out[positions[7] : positions[7] + 1]).all()
        assert not torch.isnan(out).any()
        # Exact signed-zero forward behavior for the first four pairs.
        for offset in range(4):
            expected = _ref_swiglu_fp32(gate_cpu[offset : offset + 1], up_cpu[offset : offset + 1])
            assert (
                _raw_bits(out[offset : offset + 1]).tolist()
                == _raw_bits(expected.to(_BF16)).tolist()
            )
        # FP32 overflow behavior must also agree with the FP32 reference.
        out_fp32 = swiglu_backend.SwiGLUAscendOp().forward_fp32(
            gate_cpu.to("npu"), up_cpu.to("npu")
        )
        _assert_close(
            "swiglu edge forward_fp32",
            out_fp32,
            _ref_swiglu_fp32(gate_cpu, up_cpu),
            torch.float32,
            "forward_accuracy",
        )

    def test_swiglu_gradient_overflow_is_signed_inf(self):
        gate_cpu = torch.full((_WIDTH,), _BF16_MAX, dtype=_BF16)
        up_cpu = torch.full((_WIDTH,), _BF16_MAX, dtype=_BF16)
        dy_pos = torch.full((_WIDTH,), _BF16_MAX, dtype=_BF16)
        out, d_gate, d_up = _run_swiglu_backward(gate_cpu, up_cpu, dy_pos)
        assert torch.isposinf(out).all()
        assert torch.isposinf(d_gate).all() and torch.isposinf(d_up).all()
        dy_neg = -dy_pos
        out_neg, d_gate_neg, d_up_neg = _run_swiglu_backward(gate_cpu, up_cpu, dy_neg)
        assert torch.isposinf(out_neg).all()
        assert torch.isneginf(d_gate_neg).all() and torch.isneginf(d_up_neg).all()

    def test_storage_offset_slices_and_input_immutability(self):
        n = 7 * _WIDTH
        base_s_cpu = _cpu_randn((n + 17,), seed=1901)
        base_s = base_s_cpu.to("npu")
        base_s_before = base_s.detach().clone()
        x = base_s[3 : 3 + n]
        assert x.is_contiguous() and x.storage_offset() == 3
        out = silu_backend.SiLUAscendOp().forward(x)
        ref_out = silu_backend.SiLUAscendOp().forward(x.detach().clone())
        assert _bit_compare(out, ref_out)["bit_mismatch"] == 0
        assert _bit_compare(base_s, base_s_before)["bit_mismatch"] == 0

        base_g_cpu = _cpu_randn((n + 23,), seed=1902)
        base_u_cpu = _cpu_randn((n + 29,), seed=1903)
        base_g, base_u = base_g_cpu.to("npu"), base_u_cpu.to("npu")
        base_g_before, base_u_before = base_g.detach().clone(), base_u.detach().clone()
        gate, up = base_g[5 : 5 + n], base_u[7 : 7 + n]
        assert gate.is_contiguous() and up.is_contiguous()
        out_g = swiglu_backend.SwiGLUAscendOp().forward(gate, up)
        ref_g = swiglu_backend.SwiGLUAscendOp().forward(gate.detach().clone(), up.detach().clone())
        assert _bit_compare(out_g, ref_g)["bit_mismatch"] == 0
        assert _bit_compare(base_g, base_g_before)["bit_mismatch"] == 0
        assert _bit_compare(base_u, base_u_before)["bit_mismatch"] == 0


@requires_kernel
class TestFusedVsSeparate:
    @pytest.mark.parametrize("shape", [(7, _WIDTH), (128, _WIDTH)])
    def test_silu_equals_swiglu_unit_up_bits(self, shape):
        x_cpu = _cpu_randn(shape, seed=2101)
        dy_cpu = _cpu_randn(shape, seed=2102)
        silu_op = silu_backend.SiLUAscendOp()
        swiglu_op = swiglu_backend.SwiGLUAscendOp()
        x = x_cpu.to("npu").requires_grad_(True)
        ones = torch.ones(shape, dtype=_BF16, device="npu")
        silu_out = silu_op.forward(x)
        swiglu_out = swiglu_op.forward(x, ones)
        assert _bit_compare(silu_out, swiglu_out)["bit_mismatch"] == 0
        d_silu = torch.autograd.grad(silu_out, (x,), dy_cpu.to("npu"))[0]
        d_swiglu = torch.autograd.grad(swiglu_out, (x,), dy_cpu.to("npu"))[0]
        assert _bit_compare(d_silu, d_swiglu)["bit_mismatch"] == 0
        fp32_silu = silu_op.forward_fp32(x_cpu.to("npu"))
        fp32_swiglu = swiglu_op.forward_fp32(x_cpu.to("npu"), ones)
        assert _bit_compare(fp32_silu, fp32_swiglu)["bit_mismatch"] == 0

    @pytest.mark.parametrize("shape", [(7, _WIDTH), (128, _WIDTH)])
    def test_fused_vs_separate_both_contract_paths(self, shape):
        gate_cpu = _cpu_randn(shape, seed=2201)
        up_cpu = _cpu_randn(shape, seed=2202)
        dy_cpu = _cpu_randn(shape, seed=2203)
        out_fused, dg_fused, du_fused = _run_swiglu_backward(gate_cpu, up_cpu, dy_cpu)
        ref = _ref_swiglu_fp32(gate_cpu, up_cpu)
        ref_gate, ref_up = _ref_swiglu_grad_fp32(gate_cpu, up_cpu, dy_cpu)
        _assert_close("fused forward", out_fused, ref, _BF16, "forward_accuracy")
        _assert_close("fused dGate", dg_fused, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("fused dUp", du_fused, ref_up, _BF16, "gradient_accuracy")

        # Separate path with the declared FP32 intermediate and one final cast.
        gate = gate_cpu.to("npu").requires_grad_(True)
        up = up_cpu.to("npu").requires_grad_(True)
        silu_fp32 = silu_backend.SiLUAscendOp().forward_fp32(gate)
        out_sep_fp32 = silu_fp32 * up.float()
        out_sep = out_sep_fp32.to(_BF16)
        dg_sep, du_sep = torch.autograd.grad(out_sep, (gate, up), dy_cpu.to("npu"))
        _assert_close("separate fp32 forward", out_sep, ref, _BF16, "forward_accuracy")
        _assert_close("separate fp32 dGate", dg_sep, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("separate fp32 dUp", du_sep, ref_up, _BF16, "gradient_accuracy")
        assert _bit_compare(out_fused, out_sep)["bit_mismatch"] == 0
        assert _bit_compare(dg_fused, dg_sep)["bit_mismatch"] == 0
        assert _bit_compare(du_fused, du_sep)["bit_mismatch"] == 0

        # Naive BF16 separate path: intermediate SiLU cast to BF16 before mul.
        gate2 = gate_cpu.to("npu").requires_grad_(True)
        up2 = up_cpu.to("npu").requires_grad_(True)
        out_naive = silu_backend.SiLUAscendOp().forward(gate2) * up2
        dg_naive, du_naive = torch.autograd.grad(out_naive, (gate2, up2), dy_cpu.to("npu"))
        _assert_close("naive bf16 forward", out_naive, ref, _BF16, "forward_accuracy")
        _assert_close("naive bf16 dGate", dg_naive, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("naive bf16 dUp", du_naive, ref_up, _BF16, "gradient_accuracy")
        naive_forward_diff = _bit_compare(out_fused, out_naive)
        naive_dgate_diff = _bit_compare(dg_fused, dg_naive)
        naive_dup_diff = _bit_compare(du_fused, du_naive)
        # Double rounding is a distinct cast position; it must differ bitwise.
        assert naive_forward_diff["bit_mismatch"] > 0
        assert naive_dgate_diff["bit_mismatch"] > 0
        assert naive_dup_diff["bit_mismatch"] > 0

    @pytest.mark.parametrize("shape", [(1, _WIDTH), (7, _WIDTH), (128, _WIDTH)])
    def test_packed_gate_up_chunk_layout(self, shape):
        tokens = shape[0]
        base_cpu = _cpu_randn((tokens, 2 * _WIDTH), seed=2301)
        dy_cpu = _cpu_randn((tokens, _WIDTH), seed=2302)
        packed = base_cpu.to("npu").requires_grad_(True)
        gate, up = packed.chunk(2, dim=-1)
        if tokens > 1:
            assert not gate.is_contiguous() and not up.is_contiguous()
        out = swiglu_backend.SwiGLUAscendOp().forward(gate, up)
        d_gate, d_up = torch.autograd.grad(out, (gate, up), dy_cpu.to("npu"))
        ref_gate_cpu = base_cpu[:, :_WIDTH].contiguous()
        ref_up_cpu = base_cpu[:, _WIDTH:].contiguous()
        ref_out = swiglu_backend.SwiGLUAscendOp().forward(
            ref_gate_cpu.to("npu"), ref_up_cpu.to("npu")
        )
        assert _bit_compare(out, ref_out)["bit_mismatch"] == 0
        expected_packed_grad = torch.cat([d_gate, d_up], dim=-1)
        packed2 = base_cpu.to("npu").requires_grad_(True)
        g2, u2 = packed2.chunk(2, dim=-1)
        out2 = swiglu_backend.SwiGLUAscendOp().forward(g2, u2)
        out2.backward(dy_cpu.to("npu"))
        assert packed2.grad is not None
        assert _bit_compare(packed2.grad, expected_packed_grad)["bit_mismatch"] == 0


@requires_kernel
class TestDeterminismAndInvariance:
    def _canonical_silu(self, tokens: int):
        x_cpu = _cpu_randn((tokens, _WIDTH), seed=2401)
        dy_cpu = _cpu_randn((tokens, _WIDTH), seed=2402)
        out, d_x = _run_silu_backward(x_cpu, dy_cpu)
        return x_cpu, dy_cpu, out, d_x

    def _canonical_swiglu(self, tokens: int):
        gate_cpu = _cpu_randn((tokens, _WIDTH), seed=2501)
        up_cpu = _cpu_randn((tokens, _WIDTH), seed=2502)
        dy_cpu = _cpu_randn((tokens, _WIDTH), seed=2503)
        out, d_gate, d_up = _run_swiglu_backward(gate_cpu, up_cpu, dy_cpu)
        return gate_cpu, up_cpu, dy_cpu, out, d_gate, d_up

    @pytest.mark.parametrize("tokens", [7, 128])
    @pytest.mark.parametrize(
        "op,component",
        [
            ("silu", "out"),
            ("silu", "dx"),
            ("swiglu", "out"),
            ("swiglu", "dgate"),
            ("swiglu", "dup"),
        ],
    )
    def test_repeated_runs_raw_bits(self, tokens, op, component):
        if op == "silu":
            run = _run_silu_backward
            inputs = self._canonical_silu(tokens)
            index = ("out", "dx").index(component)
            args, expected = inputs[:2], inputs[2:]
        else:
            run = _run_swiglu_backward
            inputs = self._canonical_swiglu(tokens)
            index = ("out", "dgate", "dup").index(component)
            args, expected = inputs[:3], inputs[3:]
        for iteration in range(2, 11):
            metrics = _bit_compare(run(*args)[index], expected[index])
            assert metrics["bit_mismatch"] == 0, (iteration, metrics)

    @pytest.mark.parametrize("op", ["silu", "swiglu"])
    def test_expert_counts_chunked_with_empty_chunk_and_path_provenance(self, monkeypatch, op):
        counts = (0, 1, 7, 128)
        backend = silu_backend if op == "silu" else swiglu_backend
        recorder = _RecordingCModule(backend._C_npu)
        monkeypatch.setattr(backend, "_C_npu", recorder)
        run = _run_silu_backward if op == "silu" else _run_swiglu_backward
        inputs = [
            _cpu_randn((sum(counts), _WIDTH), seed=2401 + i)
            for i in range(2 if op == "silu" else 3)
        ]

        def checked_run(start, count):
            recorder.calls.clear()
            results = run(*(x[start : start + count] for x in inputs))
            assert recorder.calls == [f"{op}_autograd"], (start, count, recorder.calls)
            return results

        full = checked_run(0, sum(counts))
        chunks = []
        start = 0
        for count in counts:
            chunks.append(checked_run(start, count))
            start += count
        for index, expected in enumerate(full):
            actual = torch.cat([chunk[index] for chunk in chunks], dim=0)
            metrics = _bit_compare(actual, expected)
            assert metrics["bit_mismatch"] == 0, (index, metrics)

    def test_permuted_rows_restore_raw_bits(self):
        tokens = 128
        x_cpu, dy_cpu, out_full, dx_full = self._canonical_silu(tokens)
        gate_cpu, up_cpu, g_dy, outg_full, dg_full, du_full = self._canonical_swiglu(tokens)
        generator = torch.Generator().manual_seed(2601)
        perm = torch.randperm(tokens, generator=generator)
        out_perm, dx_perm = _run_silu_backward(x_cpu[perm], dy_cpu[perm])
        restored_out = torch.empty_like(out_full.cpu())
        restored_dx = torch.empty_like(dx_full.cpu())
        restored_out[perm] = out_perm.cpu()
        restored_dx[perm] = dx_perm.cpu()
        assert _bit_compare(restored_out, out_full)["bit_mismatch"] == 0
        assert _bit_compare(restored_dx, dx_full)["bit_mismatch"] == 0
        outg_perm, dg_perm, du_perm = _run_swiglu_backward(gate_cpu[perm], up_cpu[perm], g_dy[perm])
        restored_outg = torch.empty_like(outg_full.cpu())
        restored_dg = torch.empty_like(dg_full.cpu())
        restored_du = torch.empty_like(du_full.cpu())
        restored_outg[perm] = outg_perm.cpu()
        restored_dg[perm] = dg_perm.cpu()
        restored_du[perm] = du_perm.cpu()
        assert _bit_compare(restored_outg, outg_full)["bit_mismatch"] == 0
        assert _bit_compare(restored_dg, dg_full)["bit_mismatch"] == 0
        assert _bit_compare(restored_du, du_full)["bit_mismatch"] == 0

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_padding_rows_restore_raw_bits(self, side):
        tokens, pad = 128, 5
        x_cpu, dy_cpu, out_full, dx_full = self._canonical_silu(tokens)
        gate_cpu, up_cpu, g_dy, outg_full, dg_full, du_full = self._canonical_swiglu(tokens)
        pad_x = _cpu_randn((pad, _WIDTH), seed=2701)
        pad_dy = _cpu_randn((pad, _WIDTH), seed=2702)
        pad_g = _cpu_randn((pad, _WIDTH), seed=2703)
        pad_u = _cpu_randn((pad, _WIDTH), seed=2704)
        pad_gdy = _cpu_randn((pad, _WIDTH), seed=2705)
        if side == "left":
            x_all = torch.cat([pad_x, x_cpu], dim=0)
            dy_all = torch.cat([pad_dy, dy_cpu], dim=0)
            gate_all = torch.cat([pad_g, gate_cpu], dim=0)
            up_all = torch.cat([pad_u, up_cpu], dim=0)
            gdy_all = torch.cat([pad_gdy, g_dy], dim=0)
            offset = pad
        else:
            x_all = torch.cat([x_cpu, pad_x], dim=0)
            dy_all = torch.cat([dy_cpu, pad_dy], dim=0)
            gate_all = torch.cat([gate_cpu, pad_g], dim=0)
            up_all = torch.cat([up_cpu, pad_u], dim=0)
            gdy_all = torch.cat([g_dy, pad_gdy], dim=0)
            offset = 0
        out, dx = _run_silu_backward(x_all, dy_all)
        assert _bit_compare(out[offset : offset + tokens], out_full)["bit_mismatch"] == 0
        assert _bit_compare(dx[offset : offset + tokens], dx_full)["bit_mismatch"] == 0
        outg, dg, du = _run_swiglu_backward(gate_all, up_all, gdy_all)
        assert _bit_compare(outg[offset : offset + tokens], outg_full)["bit_mismatch"] == 0
        assert _bit_compare(dg[offset : offset + tokens], dg_full)["bit_mismatch"] == 0
        assert _bit_compare(du[offset : offset + tokens], du_full)["bit_mismatch"] == 0

    @pytest.mark.parametrize("tokens", [7, 128])
    def test_single_rows_and_positions_raw_bits(self, tokens):
        x_cpu, dy_cpu, out_full, dx_full = self._canonical_silu(tokens)
        gate_cpu, up_cpu, g_dy, outg_full, dg_full, du_full = self._canonical_swiglu(tokens)
        positions = sorted({0, tokens // 2, tokens - 1})
        for row in positions:
            out, dx = _run_silu_backward(x_cpu[row : row + 1], dy_cpu[row : row + 1])
            assert _bit_compare(out, out_full[row : row + 1])["bit_mismatch"] == 0
            assert _bit_compare(dx, dx_full[row : row + 1])["bit_mismatch"] == 0
            outg, dg, du = _run_swiglu_backward(
                gate_cpu[row : row + 1], up_cpu[row : row + 1], g_dy[row : row + 1]
            )
            assert _bit_compare(outg, outg_full[row : row + 1])["bit_mismatch"] == 0
            assert _bit_compare(dg, dg_full[row : row + 1])["bit_mismatch"] == 0
            assert _bit_compare(du, du_full[row : row + 1])["bit_mismatch"] == 0

    def test_strided_views_raw_bits_and_grad_restore(self):
        tokens = 128
        base_cpu = _cpu_randn((tokens, 2 * _WIDTH), seed=2801)
        dy_base_cpu = _cpu_randn((tokens, 2 * _WIDTH), seed=2802)
        x_view_cpu = base_cpu[:, ::2]
        dy_view_cpu = dy_base_cpu[:, ::2]
        assert not x_view_cpu.is_contiguous()
        base = base_cpu.to("npu").requires_grad_(True)
        x_view = base[:, ::2]
        ref_x = x_view_cpu.contiguous().to("npu").requires_grad_(True)
        assert not x_view.is_contiguous() and ref_x.is_contiguous()
        dy = dy_view_cpu.to("npu")
        op = silu_backend.SiLUAscendOp()
        out = op.forward(x_view)
        dx = torch.autograd.grad(out, base, dy)[0]
        ref_out = op.forward(ref_x)
        ref_dx = torch.autograd.grad(ref_out, ref_x, dy)[0]
        assert _bit_compare(out, ref_out)["bit_mismatch"] == 0
        assert _bit_compare(dx[:, ::2], ref_dx)["bit_mismatch"] == 0
        assert _bit_compare(dx[:, 1::2], torch.zeros_like(dx[:, 1::2]))["bit_mismatch"] == 0

        gpack_cpu = _cpu_randn((tokens, 2 * _WIDTH), seed=2803)
        upack_cpu = _cpu_randn((tokens, 2 * _WIDTH), seed=2804)
        gdy_cpu = _cpu_randn((tokens, _WIDTH), seed=2805)
        gpack = gpack_cpu.to("npu").requires_grad_(True)
        upack = upack_cpu.to("npu").requires_grad_(True)
        gate, up = gpack[:, :_WIDTH], upack[:, _WIDTH:]
        assert not gate.is_contiguous() and not up.is_contiguous()
        outg = swiglu_backend.SwiGLUAscendOp().forward(gate, up)
        dg, du = torch.autograd.grad(outg, (gate, up), gdy_cpu.to("npu"))
        ref_gate = gpack_cpu[:, :_WIDTH].contiguous().to("npu").requires_grad_(True)
        ref_up = upack_cpu[:, _WIDTH:].contiguous().to("npu").requires_grad_(True)
        ref_outg = swiglu_backend.SwiGLUAscendOp().forward(ref_gate, ref_up)
        ref_dg, ref_du = torch.autograd.grad(ref_outg, (ref_gate, ref_up), gdy_cpu.to("npu"))
        assert _bit_compare(outg.cpu(), ref_outg.cpu())["bit_mismatch"] == 0
        assert _bit_compare(dg.cpu(), ref_dg.cpu())["bit_mismatch"] == 0
        assert _bit_compare(du.cpu(), ref_du.cpu())["bit_mismatch"] == 0

    def test_fp32_invariance_chunked_and_permuted(self):
        tokens = 7
        base = _cpu_randn((tokens, _WIDTH), seed=2901, dtype=torch.float32)
        dy = _cpu_randn((tokens, _WIDTH), seed=2902, dtype=torch.float32)
        up = _cpu_randn((tokens, _WIDTH), seed=2903, dtype=torch.float32)
        op_s = silu_backend.SiLUAscendOp()
        op_g = swiglu_backend.SwiGLUAscendOp()
        x_full = base.to("npu").requires_grad_(True)
        out_full = op_s.forward(x_full)
        dx_full = torch.autograd.grad(out_full, (x_full,), dy.to("npu"))[0]
        outs, dxs = [], []
        for row in range(tokens):
            x = base[row : row + 1].to("npu").requires_grad_(True)
            out = op_s.forward(x)
            dx = torch.autograd.grad(out, (x,), dy[row : row + 1].to("npu"))[0]
            outs.append(out.cpu())
            dxs.append(dx.cpu())
        assert _bit_compare(torch.cat(outs), out_full.cpu())["bit_mismatch"] == 0
        assert _bit_compare(torch.cat(dxs), dx_full.cpu())["bit_mismatch"] == 0

        gate_full = base.to("npu").requires_grad_(True)
        up_full = up.to("npu").requires_grad_(True)
        outg_full = op_g.forward(gate_full, up_full)
        dg_full, du_full = torch.autograd.grad(outg_full, (gate_full, up_full), dy.to("npu"))
        perm = torch.tensor([4, 0, 6, 2, 1, 5, 3])
        gate_p = base[perm].to("npu").requires_grad_(True)
        up_p = up[perm].to("npu").requires_grad_(True)
        outg_p = op_g.forward(gate_p, up_p)
        dg_p, du_p = torch.autograd.grad(outg_p, (gate_p, up_p), dy[perm].to("npu"))
        restored_out = torch.empty_like(outg_full.cpu())
        restored_dg = torch.empty_like(dg_full.cpu())
        restored_du = torch.empty_like(du_full.cpu())
        restored_out[perm] = outg_p.cpu()
        restored_dg[perm] = dg_p.cpu()
        restored_du[perm] = du_p.cpu()
        assert _bit_compare(restored_out, outg_full.cpu())["bit_mismatch"] == 0
        assert _bit_compare(restored_dg, dg_full.cpu())["bit_mismatch"] == 0
        assert _bit_compare(restored_du, du_full.cpu())["bit_mismatch"] == 0


@requires_kernel
class TestPathAndFallback:
    def test_raw_entry_matches_wrapper_and_registry_selects_ascend(self, monkeypatch):
        from rl_engine import _C_npu

        x_cpu = _cpu_randn((8, _WIDTH), seed=3001)
        dy_cpu = _cpu_randn((8, _WIDTH), seed=3004)
        x = x_cpu.to("npu")
        op = silu_backend.SiLUAscendOp()
        assert _bit_compare(op.forward(x), _C_npu.silu_forward(x))["bit_mismatch"] == 0
        gate_cpu, up_cpu = _cpu_randn((8, _WIDTH), seed=3002), _cpu_randn((8, _WIDTH), seed=3003)
        g, u = gate_cpu.to("npu"), up_cpu.to("npu")
        op_g = swiglu_backend.SwiGLUAscendOp()
        assert _bit_compare(op_g.forward(g, u), _C_npu.swiglu_forward(g, u))["bit_mismatch"] == 0
        # Autograd entrypoints exist and produce the same raw kernel results.
        assert hasattr(_C_npu, "silu_autograd") and hasattr(_C_npu, "swiglu_autograd")
        recorder = _RecordingCModule(_C_npu)
        monkeypatch.setattr(silu_backend, "_C_npu", recorder)
        x_req = x_cpu.to("npu").requires_grad_(True)
        out = silu_backend.SiLUAscendOp().forward(x_req)
        (d_x,) = torch.autograd.grad(out, (x_req,), dy_cpu.to("npu"))
        assert recorder.calls == ["silu_autograd"]
        assert _bit_compare(out, _C_npu.silu_forward(x_cpu.to("npu")))["bit_mismatch"] == 0
        assert (
            _bit_compare(d_x, _C_npu.silu_backward(dy_cpu.to("npu"), x_cpu.to("npu")))[
                "bit_mismatch"
            ]
            == 0
        )
        recorder_g = _RecordingCModule(_C_npu)
        monkeypatch.setattr(swiglu_backend, "_C_npu", recorder_g)
        g_req = gate_cpu.to("npu").requires_grad_(True)
        u_req = up_cpu.to("npu").requires_grad_(True)
        out_g = swiglu_backend.SwiGLUAscendOp().forward(g_req, u_req)
        dg, du = torch.autograd.grad(out_g, (g_req, u_req), dy_cpu.to("npu"))
        assert recorder_g.calls == ["swiglu_autograd"]
        raw_dg, raw_du = _C_npu.swiglu_backward(
            dy_cpu.to("npu"), gate_cpu.to("npu"), up_cpu.to("npu")
        )
        assert _bit_compare(dg, raw_dg)["bit_mismatch"] == 0
        assert _bit_compare(du, raw_du)["bit_mismatch"] == 0
        monkeypatch.setattr(silu_backend, "_C_npu", _C_npu)
        monkeypatch.setattr(swiglu_backend, "_C_npu", _C_npu)
        monkeypatch.setattr(device_ctx, "device_type", "npu")
        registry = KernelRegistry()
        assert isinstance(registry.get_op("silu"), silu_backend.SiLUAscendOp)
        assert isinstance(registry.get_op("swiglu"), swiglu_backend.SwiGLUAscendOp)

    def test_partial_requires_grad_paths(self):
        shape = (7, _WIDTH)
        gate_cpu = _cpu_randn(shape, seed=3301)
        up_cpu = _cpu_randn(shape, seed=3302)
        dy_cpu = _cpu_randn(shape, seed=3303)
        ref_gate, ref_up = _ref_swiglu_grad_fp32(gate_cpu, up_cpu, dy_cpu)
        gate = gate_cpu.to("npu").requires_grad_(True)
        up = up_cpu.to("npu")
        out = swiglu_backend.SwiGLUAscendOp().forward(gate, up)
        (d_gate,) = torch.autograd.grad(out, (gate,), dy_cpu.to("npu"))
        _assert_close("swiglu gate-only dGate", d_gate, ref_gate, _BF16, "gradient_accuracy")
        gate2 = gate_cpu.to("npu")
        up2 = up_cpu.to("npu").requires_grad_(True)
        out2 = swiglu_backend.SwiGLUAscendOp().forward(gate2, up2)
        (d_up,) = torch.autograd.grad(out2, (up2,), dy_cpu.to("npu"))
        _assert_close("swiglu up-only dUp", d_up, ref_up, _BF16, "gradient_accuracy")

    def test_raw_entry_validation_and_no_input_mutation(self):
        from rl_engine import _C_npu

        x_cpu = _cpu_randn((7, _WIDTH), seed=3101)
        x = x_cpu.to("npu")
        x_before = x.detach().clone()
        with pytest.raises(RuntimeError, match="contiguous"):
            _C_npu.silu_forward(x[:, ::2])
        with pytest.raises(RuntimeError, match="contiguous"):
            _C_npu.swiglu_forward(x[:, ::2], x[:, ::2])
        with pytest.raises(RuntimeError, match="share shape"):
            _C_npu.swiglu_backward(x[:3], x, x)
        with pytest.raises(RuntimeError, match="share dtype"):
            _C_npu.swiglu_forward(x, x.half())
        with pytest.raises(RuntimeError, match="NPU"):
            silu_backend.SiLUAscendOp().forward(x_cpu)
        with pytest.raises(RuntimeError, match="NPU"):
            swiglu_backend.SwiGLUAscendOp().forward(x_cpu, x_cpu)
        with pytest.raises(TypeError, match="fp16, bf16, or fp32"):
            silu_backend.SiLUAscendOp().forward(x.int())
        with pytest.raises(ValueError, match="share shape"):
            swiglu_backend.SwiGLUAscendOp().forward(x, x[:3])
        with pytest.raises(TypeError, match="share dtype"):
            swiglu_backend.SwiGLUAscendOp().forward(x, x.half())
        with pytest.raises(TypeError, match="fp16, bf16, or fp32"):
            swiglu_backend.SwiGLUAscendOp().forward(x.int(), x.int())
        _ = silu_backend.SiLUAscendOp().forward(x)
        _ = swiglu_backend.SwiGLUAscendOp().forward(x, x)
        assert _bit_compare(x, x_before)["bit_mismatch"] == 0

    @pytest.mark.parametrize(
        "symbols",
        [
            (),
            ("silu_forward",),
            ("silu_backward",),
            ("silu_forward", "silu_backward"),
            ("swiglu_forward",),
            ("swiglu_backward",),
            ("swiglu_forward", "swiglu_backward"),
        ],
    )
    def test_missing_symbols_raise_actionable_error_without_extension(self, monkeypatch, symbols):
        fake = SimpleNamespace(**dict.fromkeys(symbols))
        monkeypatch.setattr(silu_backend, "_C_npu", fake)
        monkeypatch.setattr(swiglu_backend, "_C_npu", fake)
        with pytest.raises(RuntimeError, match="KERNEL_ALIGN_FORCE_ASCEND=1"):
            silu_backend.SiLUAscendOp()
        with pytest.raises(RuntimeError, match="KERNEL_ALIGN_FORCE_ASCEND=1"):
            swiglu_backend.SwiGLUAscendOp()

    def test_registry_falls_back_to_pytorch_native_without_extension(self, monkeypatch):
        monkeypatch.setattr(silu_backend, "_C_npu", None)
        monkeypatch.setattr(swiglu_backend, "_C_npu", None)
        monkeypatch.setattr(device_ctx, "device_type", "npu")
        registry = KernelRegistry()
        assert isinstance(registry.get_op("silu"), NativeSiLUOp)
        assert isinstance(registry.get_op("swiglu"), NativeSwiGLUOp)
        assert isinstance(registry.get_op("silu", device="cpu"), NativeSiLUOp)
        assert isinstance(registry.get_op("swiglu", device="cpu"), NativeSwiGLUOp)

    @requires_npu
    def test_native_fallback_npu_numerics_and_empty(self):
        shape = (7, _WIDTH)
        x_cpu = _cpu_randn(shape, seed=3201)
        up_cpu = _cpu_randn(shape, seed=3202)
        dy_cpu = _cpu_randn(shape, seed=3203)
        x = x_cpu.to("npu").requires_grad_(True)
        up = up_cpu.to("npu").requires_grad_(True)
        out_s = NativeSiLUOp()(x)
        out_g = NativeSwiGLUOp()(gate=x, up=up)
        assert out_s.dtype is _BF16 and out_g.dtype is _BF16
        _assert_close("native npu silu", out_s, _ref_silu_fp32(x_cpu), _BF16, "forward_accuracy")
        _assert_close(
            "native npu swiglu", out_g, _ref_swiglu_fp32(x_cpu, up_cpu), _BF16, "forward_accuracy"
        )
        dy = dy_cpu.to("npu")
        d_s = torch.autograd.grad(out_s, (x,), dy)[0]
        d_g, d_u = torch.autograd.grad(out_g, (x, up), dy)
        _assert_close(
            "native npu silu dX",
            d_s,
            _ref_silu_grad_fp32(x_cpu, dy_cpu),
            _BF16,
            "gradient_accuracy",
        )
        ref_gate, ref_up = _ref_swiglu_grad_fp32(x_cpu, up_cpu, dy_cpu)
        _assert_close("native npu swiglu dGate", d_g, ref_gate, _BF16, "gradient_accuracy")
        _assert_close("native npu swiglu dUp", d_u, ref_up, _BF16, "gradient_accuracy")
        empty = torch.empty((0, _WIDTH), dtype=_BF16, device="npu", requires_grad=True)
        empty_up = torch.empty_like(empty, requires_grad=True)
        empty_s = NativeSiLUOp()(empty)
        empty_g = NativeSwiGLUOp()(gate=empty, up=empty_up)
        assert empty_s.shape == empty.shape and empty_g.shape == empty.shape
        d_empty_s = torch.autograd.grad(empty_s, (empty,), torch.empty_like(empty_s))[0]
        d_empty_g, d_empty_u = torch.autograd.grad(
            empty_g, (empty, empty_up), torch.empty_like(empty_g)
        )
        for tensor in (d_empty_s, d_empty_g, d_empty_u):
            assert tensor.shape == empty.shape and tensor.dtype == _BF16
            assert tensor.numel() == 0


@requires_kernel
class TestHigherOrderAutograd:
    @pytest.mark.parametrize("method", ["forward", "forward_fp32"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_silu_create_graph_keeps_x_and_dy_dependencies(self, method, dtype):
        shape = (7, _WIDTH)
        x_cpu = _cpu_randn(shape, 4001, dtype=dtype)
        dy_cpu = _cpu_randn(shape, 4002, dtype=dtype)
        w_cpu = _cpu_randn(shape, 4003, dtype=torch.float32)
        x = x_cpu.to("npu").requires_grad_(True)
        dy = dy_cpu.to("npu").requires_grad_(True)
        out = getattr(silu_backend.SiLUAscendOp(), method)(x)
        (d_x,) = torch.autograd.grad(out, (x,), dy, create_graph=True)
        assert d_x.requires_grad and d_x.grad_fn is not None
        assert d_x.dtype is dtype
        _assert_close(
            "silu create_graph dX",
            d_x,
            _ref_silu_grad_fp32(x_cpu, dy_cpu),
            dtype,
            "gradient_accuracy",
        )
        w = w_cpu.to("npu")
        d2_x, d_dy = torch.autograd.grad(d_x, (x, dy), grad_outputs=w)
        xr = x_cpu.double().requires_grad_(True)
        dyr = dy_cpu.double().requires_grad_(True)
        sr = torch.sigmoid(xr)
        dxr = dyr * (sr * (1 + xr * (1 - sr)))
        ref_d2_x, ref_d_dy = torch.autograd.grad(dxr, (xr, dyr), grad_outputs=w_cpu.double())
        assert d2_x.dtype is dtype and d_dy.dtype is dtype
        _assert_close("silu second d2X", d2_x, ref_d2_x, dtype, "gradient_accuracy")
        _assert_close("silu second d(dy)", d_dy, ref_d_dy, dtype, "gradient_accuracy")

    @pytest.mark.parametrize("method", ["forward", "forward_fp32"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_swiglu_create_graph_keeps_inputs_and_dy_dependencies(self, method, dtype):
        shape = (7, _WIDTH)
        gate_cpu = _cpu_randn(shape, 4101, dtype=dtype)
        up_cpu = _cpu_randn(shape, 4102, dtype=dtype)
        dy_cpu = _cpu_randn(shape, 4103, dtype=dtype)
        w_cpu = _cpu_randn(shape, 4104, dtype=torch.float32)
        gate = gate_cpu.to("npu").requires_grad_(True)
        up = up_cpu.to("npu").requires_grad_(True)
        dy = dy_cpu.to("npu").requires_grad_(True)
        out = getattr(swiglu_backend.SwiGLUAscendOp(), method)(gate, up)
        d_gate, d_up = torch.autograd.grad(out, (gate, up), dy, create_graph=True)
        for d_out in (d_gate, d_up):
            assert d_out.requires_grad and d_out.grad_fn is not None
            assert d_out.dtype is dtype
        ref_gate, ref_up = _ref_swiglu_grad_fp32(gate_cpu, up_cpu, dy_cpu)
        _assert_close("swiglu create_graph dGate", d_gate, ref_gate, dtype, "gradient_accuracy")
        _assert_close("swiglu create_graph dUp", d_up, ref_up, dtype, "gradient_accuracy")
        w = w_cpu.to("npu")
        loss = (d_gate * w).sum() + (d_up * w).sum()
        d2_gate, d2_up, d_dy = torch.autograd.grad(loss, (gate, up, dy))
        gr = gate_cpu.double().requires_grad_(True)
        ur = up_cpu.double().requires_grad_(True)
        dyr = dy_cpu.double().requires_grad_(True)
        sr = torch.sigmoid(gr)
        ref_loss = (((dyr * ur) * (sr + gr * sr * (1 - sr))) * w_cpu.double()).sum() + (
            (dyr * (gr * sr)) * w_cpu.double()
        ).sum()
        ref_d2_gate, ref_d2_up, ref_d_dy = torch.autograd.grad(ref_loss, (gr, ur, dyr))
        for name, actual, expected in (
            ("second d2Gate", d2_gate, ref_d2_gate),
            ("second d2Up", d2_up, ref_d2_up),
            ("second d(dy)", d_dy, ref_d_dy),
        ):
            assert actual.dtype is dtype
            _assert_close(name, actual, expected, dtype, "gradient_accuracy")


@requires_kernel
class TestAutogradEntryKeywordBinding:
    def test_autograd_entries_accept_pyi_keyword_names(self):
        from rl_engine import _C_npu

        shape = (7, _WIDTH)
        x_cpu = _cpu_randn(shape, 4201)
        up_cpu = _cpu_randn(shape, 4202)
        dy_cpu = _cpu_randn(shape, 4203)
        dy = dy_cpu.to("npu")
        x = x_cpu.to("npu").requires_grad_(True)
        out_kw = _C_npu.silu_autograd(x=x)
        out_pos = _C_npu.silu_autograd(x)
        assert _bit_compare(out_kw, out_pos)["bit_mismatch"] == 0
        (d_x,) = torch.autograd.grad(out_kw, (x,), dy)
        assert _bit_compare(d_x, _C_npu.silu_backward(dy, x.detach()))["bit_mismatch"] == 0
        gate = x_cpu.to("npu").requires_grad_(True)
        up = up_cpu.to("npu").requires_grad_(True)
        out_g_kw = _C_npu.swiglu_autograd(gate=gate, up=up)
        out_g_pos = _C_npu.swiglu_autograd(gate, up)
        assert _bit_compare(out_g_kw, out_g_pos)["bit_mismatch"] == 0
        d_gate, d_up = torch.autograd.grad(out_g_kw, (gate, up), dy)
        raw_gate, raw_up = _C_npu.swiglu_backward(dy, gate.detach(), up.detach())
        assert _bit_compare(d_gate, raw_gate)["bit_mismatch"] == 0
        assert _bit_compare(d_up, raw_up)["bit_mismatch"] == 0


class TestSiLUWrapperRouting:
    def test_no_grad_calls_forward_and_grad_calls_autograd(self, monkeypatch):
        calls = []

        def forward(x):
            assert x.is_contiguous()
            calls.append(("forward", x.dtype))
            return x.clone()

        def autograd(x):
            calls.append(("autograd", x.dtype))
            return x.clone()

        monkeypatch.setattr(
            silu_backend,
            "_C_npu",
            SimpleNamespace(silu_forward=forward, silu_backward=object(), silu_autograd=autograd),
        )
        monkeypatch.setattr(silu_backend, "_validate_inputs", lambda x: None)
        base = torch.randn(7, 5, dtype=_BF16).t()
        op = silu_backend.SiLUAscendOp()
        with torch.no_grad():
            with_grad_input = base.clone().requires_grad_(True)
            assert op.forward(with_grad_input).dtype is _BF16
            assert op.forward_fp32(with_grad_input).dtype is torch.float32
        assert op.forward(base).dtype is _BF16
        assert op.forward_fp32(base).dtype is torch.float32
        grad_input = base.clone().requires_grad_(True)
        assert op.forward(grad_input).dtype is _BF16
        assert op.forward_fp32(grad_input).dtype is torch.float32
        assert calls == [
            ("forward", _BF16),
            ("forward", torch.float32),
            ("forward", _BF16),
            ("forward", torch.float32),
            ("autograd", _BF16),
            ("autograd", torch.float32),
        ]
