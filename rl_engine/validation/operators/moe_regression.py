# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free Qwen3.6 MoE operator regressions for issue #563."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.qwen3_moe.spec import HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, NUM_EXPERTS
from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp


@contextmanager
def regression_case(
    name: str,
    inputs: dict[str, Tensor],
    *,
    directory: Path = Path("artifacts/moe_regression"),
) -> Iterator[None]:
    """Retain original CPU inputs even if the candidate mutates them or raises."""
    snapshot = {key: value.detach().cpu().clone() for key, value in inputs.items()}
    try:
        yield
    except Exception as exc:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, suffix=".pt", delete=False) as file:
            torch.save({"case": name, "inputs": snapshot, "error": str(exc)}, file)
        raise AssertionError(f"{name}: {exc} (replay inputs: {file.name})") from exc


def check_tensor(
    name: str,
    actual: Tensor,
    *,
    accuracy: Tensor,
    fixed: Tensor,
    gradient: bool = False,
    op_class: str = "reduction",
) -> None:
    """Report both verdicts, including when only one fails. Compare signed zeros by bytes."""
    if actual.shape != fixed.shape or actual.shape != accuracy.shape or actual.dtype != fixed.dtype:
        raise AssertionError(
            f"{name}: got {actual.shape} {actual.dtype}, expected {fixed.shape} {fixed.dtype}"
        )
    tol = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=op_class,
        dtype=fixed.dtype,
    )
    value = actual.detach().cpu().resolve_neg().contiguous()
    target = accuracy.detach().cpu().double()
    expected = fixed.detach().cpu().resolve_neg().contiguous()
    inaccurate = ~torch.isclose(value.double(), target, atol=tol.atol, rtol=tol.rtol)
    inaccurate |= ~torch.isfinite(value) | ~torch.isfinite(target)
    raw = value.reshape(-1).view(torch.uint8) != expected.reshape(-1).view(torch.uint8)
    different = raw.reshape(*value.shape, value.element_size()).any(-1)
    if inaccurate.any() or different.any():
        first = (inaccurate | different).nonzero()[0].tolist()
        raise AssertionError(
            f"{name}: accuracy_mismatches={int(inaccurate.sum())}, "
            f"bit_mismatches={int(different.sum())}, first={first}"
        )


PROJECTIONS = {
    "router": (HIDDEN_SIZE, NUM_EXPERTS),
    "gate_up": (HIDDEN_SIZE, 2 * MOE_INTERMEDIATE_SIZE),
    "down": (MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
}


def check_projection(linear: Callable, device: str, projection: str) -> None:
    """Check a native [out,in] weight, including the independent dX and dW trees."""
    width, out = PROJECTIONS[projection]
    rng = torch.Generator().manual_seed(56362)

    def sample(*shape: int) -> Tensor:
        # Dyadic operands make FP32 leaf products and sums exact across devices.
        return torch.randint(-4, 5, shape, generator=rng).bfloat16() / 32

    x, w, dy = sample(3, width), sample(out, width), sample(3, out)
    x[-1] = x[0]
    with regression_case(f"{device}.{projection}", {"x": x, "w": w, "dy": dy}):
        a, b = (v.to(device, copy=True).requires_grad_() for v in (x, w))
        y = linear(a, b)
        if y.device != a.device:
            raise AssertionError(f"projection returned {y.device}, expected {a.device}")
        dx, dw = torch.autograd.grad(y, (a, b), dy.to(device))
        tree = DetGemmTreeReferenceOp()
        for name, result, left, right in (
            ("output", y, x, w.T),
            ("dx", dx, dy, w),
            ("dw", dw, dy.T, x),
        ):
            check_tensor(
                name,
                result,
                accuracy=left.double() @ right.double(),
                fixed=tree(left, right),
                gradient=name != "output",
            )


def check_expert_swiglu(op: Callable, device: str, tokens: int) -> None:
    """Compare one expert with FP64 and the same rows inside a larger launch."""
    rng = torch.Generator().manual_seed(62)
    gate, up, dy = torch.randn(3, tokens, MOE_INTERMEDIATE_SIZE, generator=rng).bfloat16()
    with regression_case(f"{device}.swiglu.{tokens}", {"gate": gate, "up": up, "dy": dy}):

        def run(pad: int) -> tuple[Tensor, Tensor, Tensor]:
            def padded(t: Tensor) -> Tensor:
                return torch.nn.functional.pad(t, (0, 0, pad, pad)).to(device)

            g, u = (padded(t).requires_grad_() for t in (gate, up))
            y = op(gate=g, up=u)
            if y.device != g.device or y.shape != g.shape:
                raise AssertionError(f"unexpected SwiGLU output: {y.device}, {y.shape}")
            dg, du = torch.autograd.grad(y, (g, u), padded(dy))
            rows = slice(pad, pad + tokens)
            return y[rows], dg[rows], du[rows]

        actual, padded = run(0), run(3)
        g, u, d = gate.double(), up.double(), dy.double()
        s = g.sigmoid()
        gold = (g * s * u, d * u * s * (1 + g * (1 - s)), d * g * s)
        for name, result, high, baseline in zip(
            ("output", "dgate", "dup"), actual, gold, padded, strict=True
        ):
            if result.dtype != gate.dtype or baseline.dtype != gate.dtype:
                raise AssertionError(f"{name}: expected BF16")
            check_tensor(
                name,
                result,
                accuracy=high,
                fixed=baseline,
                gradient=name != "output",
                op_class="elementwise",
            )
