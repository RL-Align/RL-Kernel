# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Report CPU gated RMSNorm numerical evidence and check established assertions."""

from argparse import Namespace
from dataclasses import dataclass
from decimal import Decimal, localcontext

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.linear_attn import gdn_gated_rmsnorm
from rl_engine.validation.operators.operator_specs import make_operator_case


@dataclass
class ProbeCase:
    name: str
    classification: str
    x: torch.Tensor
    z: torch.Tensor
    weight: torch.Tensor
    dy: torch.Tensor
    eps: float
    gradient: str | None = "dx"
    require_gold: bool = False
    required_oracle_tolerance: tuple[float, float] | None = None  # (atol, rtol)
    sample_lanes: tuple[int, ...] = (0,)


def _uniform(name, classification, value, upstream, *, weight=1, z=0, eps=1e-6, **checks):
    return ProbeCase(
        name,
        classification,
        torch.full((1, 1, 128), value, dtype=torch.float32),
        torch.full((1, 1, 128), z, dtype=torch.float32),
        torch.full((128,), weight, dtype=torch.float32),
        torch.full((1, 1, 128), upstream, dtype=torch.float32),
        eps,
        **checks,
    )


def _cases():
    yield _uniform(
        "cancellation",
        "qualification",
        0.0625,
        1024,
        require_gold=True,
        required_oracle_tolerance=(1e-6, 0.005),
    )
    yield _uniform("uniform-one", "qualification", 1, 1024, require_gold=True)
    yield _uniform("uniform-one-hi", "qualification", 1, 16384, require_gold=True)
    yield _uniform("extreme-radial", "diagnostic", 1e6, 1e30)
    for name, eps, magnitude in (
        ("cotangent-overflow", 1e-6, 1e20),
        ("cotangent-overflow-custom-eps", 1e-3, 1e20),
        ("finite-cancellation", 1e-6, 1e19),
    ):
        yield _uniform(
            name,
            "qualification",
            1,
            magnitude,
            weight=magnitude,
            eps=eps,
            required_oracle_tolerance=(0, 1e-4),
        )
    yield _uniform(
        "scale-underflow",
        "qualification",
        0,
        3e38,
        weight=1e-20,
        z=-58,
        required_oracle_tolerance=(0, 1e-4),
    )
    projection = _uniform(
        "projection-range",
        "qualification",
        1e10,
        -3e38,
        weight=2,
        required_oracle_tolerance=(0, 1e-4),
        sample_lanes=(0, 1),
    )
    projection.dy[..., 0] = 3e38
    yield projection
    yield _uniform(
        "positive-tail",
        "qualification",
        1,
        1e23,
        weight=1e20,
        z=105,
        eps=3,
        gradient="dz",
        required_oracle_tolerance=(0, 1e-4),
    )
    yield _uniform("positive-tail-dx", "diagnostic", 1, 1e23, weight=1e20, z=105, eps=3)
    yield _uniform("negative-tail", "contract-undetermined", 1, 1e38, z=-90, eps=3, gradient="dz")
    yield _uniform(
        "negative-tail-forward",
        "contract-undetermined",
        1,
        0,
        weight=3e38,
        z=-90,
        eps=3,
        gradient=None,
    )
    for gradient in ("dx", "dw"):
        sparse = _uniform(
            f"negative-tail-{gradient}",
            "contract-undetermined",
            1,
            0,
            z=-90,
            eps=3,
            gradient=gradient,
        )
        sparse.dy[..., 0] = 1e38
        yield sparse
    mixed = _uniform(
        "mixed-exponent", "contract-undetermined", 0, 2.0**-120, eps=1, sample_lanes=(0, 1)
    )
    mixed.dy[..., 0] = 2.0**125
    yield mixed
    projected = _uniform(
        "mixed-exponent-projection", "contract-undetermined", 0, 0, sample_lanes=(0, 1, 2)
    )
    projected.x[..., :2] = 2.0**33
    projected.weight[:2] = 1e30
    projected.dy[..., :2] = 1e30
    projected.dy[..., 2] = 2.0**30
    yield projected


def _oracle(case):
    # Precision for the extreme radial case, where FP64 loses eps in mean(x²) + eps.
    with localcontext() as context:
        context.prec = 90
        weights = list(map(Decimal, case.weight.tolist()))
        inputs = (t.flatten(0, -2).tolist() for t in (case.x, case.z, case.dy))
        output = []
        weight_grad = [Decimal(0)] * len(weights)
        for x_row, z_row, dy_row in zip(*inputs, strict=True):
            x = list(map(Decimal, x_row))
            dy = list(map(Decimal, dy_row))
            denominator = sum(v * v for v in x) / len(x) + Decimal(str(case.eps))
            inverse_rms = 1 / denominator.sqrt()
            tails = [Decimal(-abs(z)).exp() for z in z_row]
            if case.gradient == "dz":
                output.extend(
                    float(g * v * inverse_rms * w * t / (1 + t) ** 2)
                    for g, v, w, t in zip(dy, x, weights, tails, strict=True)
                )
            else:
                sigma = [(t if z < 0 else 1) / (1 + t) for z, t in zip(z_row, tails, strict=True)]
                if case.gradient is None:
                    output.extend(
                        float(v * inverse_rms * w * s)
                        for v, w, s in zip(x, weights, sigma, strict=True)
                    )
                elif case.gradient == "dw":
                    for i, (g, v, s) in enumerate(zip(dy, x, sigma, strict=True)):
                        weight_grad[i] += g * v * inverse_rms * s
                else:
                    grad = [g * w * s for g, w, s in zip(dy, weights, sigma, strict=True)]
                    projection = (
                        sum(v * g for v, g in zip(x, grad, strict=True)) / len(x) / denominator
                    )
                    output.extend(
                        float((g - v * projection) * inverse_rms)
                        for g, v in zip(grad, x, strict=True)
                    )
    if case.gradient == "dw":
        return torch.tensor([float(value) for value in weight_grad], dtype=torch.float64)
    return torch.tensor(output, dtype=torch.float64).reshape_as(case.x)


def _evaluate(fn, case):
    if case.gradient is None:
        return fn(case.x, case.z, case.weight, eps=case.eps)
    x = case.x.detach().requires_grad_(case.gradient == "dx")
    z = case.z.detach().requires_grad_(case.gradient == "dz")
    weight = case.weight.detach().requires_grad_(case.gradient == "dw")
    variable = {"dx": x, "dz": z, "dw": weight}[case.gradient]
    return torch.autograd.grad(fn(x, z, weight, eps=case.eps), variable, case.dy)[0]


def _max_abs(actual, expected):
    error = (actual.double() - expected).abs()
    error = torch.where(actual == expected, 0, error)
    return error.nan_to_num(nan=float("inf"), posinf=float("inf")).max().item()


def _sample(tensor, lanes):
    flat = tensor.flatten()
    return ",".join(f"{flat[i].item():.9e}" for i in lanes)


def main() -> int:
    op = "gdn_gated_rmsnorm"
    spec_case = make_operator_case(
        Namespace(op=op, batch=1, seq=1, n_heads=1, head_dim=128, eps=1e-6),
        torch.float32,
        torch.device("cpu"),
    )
    contract = load_contract()
    tolerances = {
        judgment: resolve_tolerance(
            contract, judgment=judgment, op_class=spec_case.op_class, dtype=torch.float32
        )
        for judgment in ("forward_accuracy", "gradient_accuracy")
    }
    failed_cases = 0
    for case in _cases():
        candidate = _evaluate(gdn_gated_rmsnorm, case)
        gold = _evaluate(spec_case.gold_fn, case)
        oracle = _oracle(case)
        tol = tolerances["forward_accuracy" if case.gradient is None else "gradient_accuracy"]
        oracle_atol, oracle_rtol = case.required_oracle_tolerance or (tol.atol, tol.rtol)
        gold_pass = torch.allclose(candidate, gold, atol=tol.atol, rtol=tol.rtol)
        oracle_pass = torch.allclose(candidate.double(), oracle, atol=oracle_atol, rtol=oracle_rtol)
        formal_failure = (case.require_gold and not gold_pass) or (
            case.required_oracle_tolerance is not None and not oracle_pass
        )
        failed_cases += formal_failure
        formal_status = "excluded"
        if case.classification == "qualification":
            formal_status = "failed" if formal_failure else "passed"

        lanes = case.sample_lanes

        print(
            f"case={case.name} classification={case.classification}"
            f" gradient={case.gradient or 'none'}"
            f" formal_status={formal_status} formal_failure={formal_failure}"
            f" gold_required={case.require_gold}"
            f" oracle_required={case.required_oracle_tolerance is not None}"
            f" gold_atol={tol.atol:g} gold_rtol={tol.rtol:g} gold_pass={gold_pass}"
            f" oracle_atol={oracle_atol:g} oracle_rtol={oracle_rtol:g} oracle_pass={oracle_pass}"
            f" candidate={_sample(candidate, lanes)} registered_gold={_sample(gold, lanes)}"
            f" math_oracle={_sample(oracle, lanes)}"
            f" gold_max_abs={_max_abs(candidate, gold):.9e}"
            f" oracle_max_abs={_max_abs(candidate, oracle):.9e}"
        )

    print(f"qualification_failed_cases={failed_cases}")
    return int(failed_cases != 0)


if __name__ == "__main__":
    raise SystemExit(main())
