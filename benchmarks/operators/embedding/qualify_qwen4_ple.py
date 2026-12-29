# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Same-source accuracy and native drift. CPU mode only exercises the harness."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.kernels.ops.cuda.engram.qwen4_ple import (
    ple_conv_cuda,
    _forward,
    ple_forward_cuda,
    ple_gate_cuda,
    ple_lookup_cuda,
)
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLEWeights,
    dilated_conv,
    lookup_rows,
    ple_forward,
    ple_gate_reference,
)


@contextmanager
def controlled(device):
    old = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device_type=device, enabled=False):
            if torch.backends.cuda.matmul.allow_tf32:
                raise RuntimeError("TF32 enabled")
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.set_float32_matmul_precision(old)


def measure(contract, name, actual, ref, gradient=False):
    if actual.shape != ref.shape or actual.dtype != torch.bfloat16 or ref.dtype != torch.float32:
        raise ValueError("expected matching BF16 candidate and FP32 reference shapes")
    kind = "gradient_accuracy" if gradient else "forward_accuracy"
    stage = name.split(".")[0].removeprefix("wide_")
    cls = "elementwise" if stage == "lookup" else "reduction"
    spec = resolve_tolerance(
        contract, judgment=kind, op_class=cls, dtype="bfloat16", backend_profile="triton_cuda_bf16"
    )
    x, y = actual.detach().float(), ref.detach()
    error = (x - y).abs()
    finite = torch.isfinite(x) & torch.isfinite(y)
    bad = (~finite) | (error > spec.atol + spec.rtol * y.abs())
    count = int(bad.sum())
    exact = int((x.view(torch.int32) != y.view(torch.int32)).sum())
    valid = bool(finite.all())
    return dict(
        name=name,
        judgment=kind,
        op_class=cls,
        atol=spec.atol,
        rtol=spec.rtol,
        proposed_class=stage not in ("lookup", "key", "value"),
        elements=x.numel(),
        fp32_bit_mismatches=exact,
        outside_tolerance=count,
        nonfinite=int((~finite).sum()),
        max_abs=float(error.max()) if valid else None,
        max_rel=float((error / y.abs().clamp_min(1e-12)).max()) if valid else None,
        passed=count == 0 and (stage != "lookup" or exact == 0),
    )


def fixture(device, tokens, width, seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(device, torch.bfloat16)

    h = width
    table = rand(256, 128)
    ids = torch.randint(256, (tokens, 16), generator=rng).to(device)
    args = (
        rand(tokens, 4, h),
        rand(4 * h, 2048, scale=2048**-0.5),
        rand(h, 2048, scale=2048**-0.5),
        rand(4, h),
        rand(4, h),
        rand(4, h),
        rand(4, h, 4),
        rand(1, 9, 4, h),
    )
    return table, ids, args


def qualify(device, tokens, width, seed, compare_tree=False):
    cuda = device == "cuda"
    contract = load_contract()
    table, ids, args = fixture(device, tokens, width, seed)
    x, wk, wv, nk, nq, nc, w, state = args
    lengths = (tokens,)
    mask = torch.arange(tokens, device=device) % 5 != 3

    def native_lookup():
        return lookup_rows(table, ids, device=x.device)

    gather = ple_lookup_cuda(table, ids) if cuda else native_lookup()
    if cuda:
        from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton

    def project(a, b):
        return deterministic_gemm_triton(a, b.t()) if cuda else F.linear(a, b)

    gate = ple_gate_cuda if cuda else ple_gate_reference
    conv = ple_conv_cuda if cuda else dilated_conv
    tree = partial(_forward, wide=False) if cuda else ple_forward
    digests = {}

    def record(name, tensor):
        raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        digests[name] = hashlib.sha256(raw).hexdigest()

    record("lookup", gather)
    rows = [measure(contract, "lookup.rows", gather, native_lookup().float())]
    rng = torch.Generator().manual_seed(seed + 1)

    def check(stage, names, inputs, candidate, reference, output_names):
        a = tuple(t.detach().requires_grad_(True) for t in inputs)
        b = tuple(t.detach().float().requires_grad_(True) for t in inputs)
        outputs = candidate(*a)
        refs = reference(*b)
        dys = tuple(torch.randn(t.shape, generator=rng).to(device, torch.bfloat16) for t in outputs)
        da = torch.autograd.grad(outputs, a, dys)
        db = torch.autograd.grad(refs, b, tuple(t.float() for t in dys))
        for name, u, v in zip(output_names, outputs, refs, strict=True):
            record(stage + "." + name, u)
            rows.append(measure(contract, stage + "." + name, u, v))
        for name, u, v in zip(names, da, db, strict=True):
            record(stage + ".d_" + name, u)
            rows.append(measure(contract, stage + ".d_" + name, u, v, True))
        return tuple(t.detach() for t in outputs)

    def linear(weight, fn):
        return (fn(gather.to(weight.dtype), weight),)

    if compare_tree or not cuda:
        for label, weight in (("key", wk), ("value", wv)):
            check(
                label,
                ["weight"],
                (weight,),
                lambda b: linear(b, project),
                lambda b: linear(b, F.linear),
                ["out"],
            )
    k = project(gather, wk).reshape_as(x)
    v = project(gather, wv)
    if compare_tree or not cuda:
        check(
            "gate",
            ["key", "value", "hidden", "nk", "nq", "nc"],
            (k, v, x, nk, nq, nc),
            gate,
            ple_gate_reference,
            ["gated", "normalized"],
        )
    g, n = gate(k, v, x, nk, nq, nc)
    if compare_tree or not cuda:
        check(
            "conv",
            ["input", "weight", "history"],
            (n, w, state),
            lambda a, b, c: conv(a, b, lengths, state=c),
            lambda a, b, c: dilated_conv(a, b, lengths, state=c),
            ["out", "state"],
        )

    def run(fn, hidden, *params):
        return fn(
            hidden,
            ids,
            PLEWeights(table.to(hidden.dtype), *params[:-1]),
            lengths,
            state=params[-1],
            mask=mask,
        )

    if compare_tree or not cuda:
        pipeline_out, pipeline_state = check(
            "pipeline",
            ["hidden", "key", "value", "nk", "nq", "nc", "conv", "history"],
            args,
            lambda *a: run(tree, *a),
            lambda *a: run(ple_forward, *a),
            ["out", "state"],
        )

    if cuda:
        # Reuse exactly the same upstream gradients as the tree profile.
        rng.manual_seed(seed + 1)
        from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _WideProjection

        def wide_gate(*values):
            return tuple(z.bfloat16() for z in gate(*(t.float() for t in values)))

        for label, weight in (("key", wk), ("value", wv)):
            check(
                "wide_" + label,
                ["weight"],
                (weight,),
                lambda b: (_WideProjection.apply(gather, b).bfloat16(),),
                lambda b: linear(b, F.linear),
                ["out"],
            )
        check(
            "wide_gate",
            ["key", "value", "hidden", "nk", "nq", "nc"],
            (k, v, x, nk, nq, nc),
            wide_gate,
            ple_gate_reference,
            ["gated", "normalized"],
        )

        def wide_conv(a, b, c):
            return tuple(z.bfloat16() for z in conv(a.float(), b.float(), lengths, state=c.float()))

        check(
            "wide_conv",
            ["input", "weight", "history"],
            (n, w, state),
            wide_conv,
            lambda a, b, c: dilated_conv(a, b, lengths, state=c),
            ["out", "state"],
        )
        pipeline_out, pipeline_state = check(
            "wide_pipeline",
            ["hidden", "key", "value", "nk", "nq", "nc", "conv", "history"],
            args,
            lambda *a: run(ple_forward_cuda, *a),
            lambda *a: run(ple_forward, *a),
            ["out", "state"],
        )

    def trace(embedding, proj, gate_fn, conv_fn):
        key = proj(embedding, wk).reshape_as(x)
        val = proj(embedding, wv)
        gated, norm = gate_fn(key, val, x, nk, nq, nc)
        y, hist = conv_fn(norm * mask[:, None, None], w, lengths, state=state)
        branch = gated * mask[:, None, None] + y
        return dict(
            lookup=embedding,
            key=key,
            value=val,
            gated=gated,
            normalized=norm,
            conv=y,
            state=hist,
            branch=branch,
            residual=x + branch,
        )

    def diff(a, b):
        return {
            name: dict(
                bits=int((t.view(torch.int16) != b[name].view(torch.int16)).sum()),
                elements=t.numel(),
                max_abs=float((t.float() - b[name].float()).abs().max()),
            )
            for name, t in a.items()
        }

    candidate = trace(gather, project, gate, conv)
    eager = trace(native_lookup(), F.linear, ple_gate_reference, dilated_conv)
    matched = trace(native_lookup(), project, ple_gate_reference, dilated_conv)
    # Hold the eager operands fixed to isolate just the branch rounding.
    once = x.float() + (eager["gated"].float() * mask[:, None, None] + eager["conv"].float())
    for name, tensor in candidate.items():
        record("trace." + name, tensor)
    return dict(
        profiles=(["tree", "wide"] if compare_tree else ["wide"]) if cuda else ["cpu"],
        trace_profile="tree" if cuda else "cpu",
        digests=digests,
        device=torch.cuda.get_device_name() if cuda else "CPU harness only",
        torch=torch.__version__,
        contract=contract["version"],
        tokens=tokens,
        width=width,
        seed=seed,
        rows=rows,
        default_vs_eager=diff(dict(residual=pipeline_out, state=pipeline_state), eager),
        residual_rounding=diff(dict(residual=once.bfloat16()), eager)["residual"],
        native=diff(candidate, eager),
        shared_projection=diff(candidate, matched),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", type=Path, help="Prior revision report from this same runner and device"
    )
    parser.add_argument(
        "--compare-tree",
        "--wide",
        action="store_true",
        help="Require both legacy tree and default profiles to pass",
    )
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.compare:
        if options.output.exists() and options.output.samefile(options.compare):
            parser.error("--output must be different from the --compare baseline")
        # Read before writing, including when the requested baseline is missing.
        old = json.loads(options.compare.read_text())
    device = "cpu" if options.cpu_smoke else "cuda"
    with controlled(device):
        results = [
            qualify(device, t, h, 92311, compare_tree=options.compare_tree)
            for t, h in ([(8, 16)] if options.cpu_smoke else [(8, 16), (1, 2048), (16, 2048)])
        ]
    options.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for case in results:
        print(
            case["device"],
            case["tokens"],
            case["width"],
            "outside gate:",
            [r["name"] for r in case["rows"] if not r["passed"]],
        )
    if options.compare:
        for a, b in zip(old, results, strict=True):
            if any(
                a[k] != b[k] for k in ("device", "torch", "contract", "tokens", "width", "seed")
            ):
                raise ValueError("incompatible comparison report")
            changes = [
                k
                for k in a["digests"].keys() | b["digests"].keys()
                if a["digests"].get(k) != b["digests"].get(k)
            ]
            if changes:
                raise RuntimeError(f"changed BF16 bytes at {changes}")
        print("All recorded BF16 digests match the comparison revision")
    if not options.cpu_smoke and any(not r["passed"] for c in results for r in c["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
