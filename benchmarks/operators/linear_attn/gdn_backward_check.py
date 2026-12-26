# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 25 evidence: GDN backward and state gradients on one CUDA device.

Writes one JSON report covering what the unit tests cannot: real weights and cost. The
oracle, bitwise-determinism, packing, split-call and edge-case checks live in
``tests/ops/linear_attn/test_gdn_backward.py``.

* ``layers`` (with ``--weights``, a ``must_hold`` flag each): real Qwen3.6 GDN layer
  weights, projection GEMM -> causal conv -> gates -> recurrence, gradients of the hidden
  states, every parameter and both state banks against the same chain in FP64;
* ``perf``: forward-only and forward+backward time and peak memory.

    python benchmarks/operators/linear_attn/gdn_backward_check.py --out report.json \
        [--weights <dir with config.json, index and shards> --layers 0 1]

Exit code 0 unless a ``must_hold`` flag is false.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import causal_conv1d_sequence, gated_delta_rule_recurrent
from rl_engine.reference.linear_attn.fp64_autograd import gated_delta_rule_fp64_autograd

GEOM = (16, 32, 128, 128)  # Qwen3.6-35B-A3B: key heads, value heads, K, V
LAYER_TOL = 1e-3


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().double().cpu(), ref.detach().double().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


def within(errors: dict[str, float], tol: float) -> bool:
    """Every error finite and below ``tol`` (``max`` can hide a NaN)."""
    return all(math.isfinite(e) and e < tol for e in errors.values())


def make_case(lengths, *, dtype=torch.float32, param_dtype=torch.float32, seed=0, blocks=None):
    h, hv, k, v = GEOM
    g = torch.Generator().manual_seed(seed)
    contract = GDNContract(h, hv, k, v, scale=k**-0.5)
    tokens, blocks = sum(lengths), blocks or len(lengths) + 2
    width = 2 * h * k + hv * v
    args = [
        torch.randn(tokens, width, generator=g).to(dtype),
        torch.randn(tokens, hv, generator=g).to(dtype),
        torch.randn(tokens, hv, generator=g).to(dtype),
        torch.empty(hv).uniform_(0, 2.7, generator=g).to(param_dtype),
        torch.randn(hv, generator=g).to(param_dtype),
        (torch.randn(blocks, hv, v, k, generator=g) * 0.1),
        torch.randperm(blocks, generator=g)[: len(lengths)],
        torch.tensor([0, *torch.tensor(lengths, dtype=torch.int64).cumsum(0).tolist()]),
    ]
    weights = (
        torch.randn(tokens, hv, v, generator=g).to(dtype),
        torch.randn(blocks, hv, v, k, generator=g),
    )
    dev = torch.device("cuda")
    return (
        contract,
        [t.to(dev) if i != 7 else t for i, t in enumerate(args)],
        [w.to(dev) for w in weights],
    )


def kernel_grads(contract, args, weights, interval=32):
    leaves = [t.clone().requires_grad_(True) for t in args[:6]]
    out, bank = gated_delta_rule_recurrent(
        *leaves, *args[6:], contract=contract, checkpoint_interval=interval
    )
    loss = (out.double() * weights[0].double()).sum() + (bank.double() * weights[1].double()).sum()
    return torch.autograd.grad(loss, leaves), out.detach(), bank.detach()


def load_layer(weights: Path, layer: int) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.linear_attn."
    out = {}
    for name in sorted(n for n in index if n.startswith(prefix)):
        with safe_open(str(weights / index[name]), framework="pt") as f:
            out[name[len(prefix) :]] = f.get_tensor(name)
    return out


def check_layer(weights: Path, layer: int, device):
    """Real-weight chain: in_proj -> conv(+SiLU) -> gates -> recurrence, FP32 vs FP64."""
    w = load_layer(weights, layer)
    h, hv, k, v = GEOM
    contract = GDNContract(h, hv, k, v, scale=k**-0.5)
    g = torch.Generator().manual_seed(100 + layer)
    lengths = [96, 1, 31]
    tokens, hidden_dim = sum(lengths), w["in_proj_qkv.weight"].shape[1]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    slots = torch.tensor([2, 0, 1])
    leaves32 = {
        "hidden": torch.randn(tokens, hidden_dim, generator=g),
        "in_proj_qkv": w["in_proj_qkv.weight"].float(),
        "in_proj_a": w["in_proj_a.weight"].float(),
        "in_proj_b": w["in_proj_b.weight"].float(),
        "conv_w": w["conv1d.weight"][:, 0].float(),
        "A_log": w["A_log"].float(),
        "dt_bias": w["dt_bias"].float(),
        "conv_state": torch.randn(3, w["conv1d.weight"].shape[0], 3, generator=g),
        "state": torch.randn(3, hv, v, k, generator=g) * 0.1,
    }
    wo = torch.randn(tokens, hv, v, generator=g)
    ws = torch.randn(3, hv, v, k, generator=g)
    wc = torch.randn(3, w["conv1d.weight"].shape[0], 3, generator=g)

    def chain(t, dev, use_kernels):
        y_in = F.linear(t["hidden"], t["in_proj_qkv"])
        a, b = F.linear(t["hidden"], t["in_proj_a"]), F.linear(t["hidden"], t["in_proj_b"])
        if use_kernels:
            y, conv_bank = causal_conv1d_sequence(
                y_in, t["conv_w"], t["conv_state"], slots.to(dev), cu
            )
            out, bank = gated_delta_rule_recurrent(
                y, a, b, t["A_log"], t["dt_bias"], t["state"], slots.to(dev), cu, contract=contract
            )
        else:
            ys, conv_list = [], list(t["conv_state"].unbind(0))
            for seq in range(len(lengths)):
                lo, hi = int(cu[seq]), int(cu[seq + 1])
                window = torch.cat([conv_list[int(slots[seq])].T, y_in[lo:hi]])
                acc = sum(window[j : j + hi - lo] * t["conv_w"][:, j] for j in range(4))
                ys.append(acc * torch.sigmoid(acc))
                conv_list[int(slots[seq])] = window[-3:].T
            conv_bank = torch.stack(conv_list)
            out, bank = gated_delta_rule_fp64_autograd(
                torch.cat(ys), a, b, t["A_log"], t["dt_bias"], t["state"], slots.to(dev), cu,
                contract=contract,
            )  # fmt: skip
        return (
            (out * wo.to(dev).to(out.dtype)).sum()
            + (bank * ws.to(dev).to(bank.dtype)).sum()
            + (conv_bank * wc.to(dev).to(conv_bank.dtype)).sum()
        )

    cuda = {k_: t.to("cuda").requires_grad_(True) for k_, t in leaves32.items()}
    got = torch.autograd.grad(chain(cuda, "cuda", True), list(cuda.values()))
    ref_t = {k_: t.to(device).double().requires_grad_(True) for k_, t in leaves32.items()}
    ref = torch.autograd.grad(chain(ref_t, device, False), list(ref_t.values()))
    errs = {n: rel(g_, r_) for n, g_, r_ in zip(cuda, got, ref, strict=True)}
    return {
        "layer": layer,
        "tokens": tokens,
        "weight_sha256": {n: sha(w[n]) for n in ("A_log", "dt_bias", "conv1d.weight")},
        "rel_err": errs,
        "tolerance": LAYER_TOL,
        "must_hold": within(errs, LAYER_TOL),
    }


def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def check_perf(long: bool):
    res = {}
    shapes = [("1x2048", [2048]), ("4x512", [512] * 4)]
    if long:
        shapes += [("1x16384", [16384]), ("4x4096", [4096] * 4)]
    for label, lengths in shapes:
        contract, args, weights = make_case(lengths, seed=6)

        def fwd(contract=contract, args=args):
            with torch.no_grad():
                gated_delta_rule_recurrent(*args, contract=contract)

        def fwd_bwd(interval, contract=contract, args=args, weights=weights):
            kernel_grads(contract, args, weights, interval)

        res[label] = {"forward_ms": timed(fwd)}
        for interval in (8, 32, 128):
            torch.cuda.reset_peak_memory_stats()
            res[label][f"fwd_bwd_ms_C{interval}"] = timed(lambda i=interval: fwd_bwd(i), 2, 5)
            res[label][f"peak_alloc_gib_C{interval}"] = torch.cuda.max_memory_allocated() / 2**30
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--weights", type=Path, help="checkpoint dir with config.json, index, shards"
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--oracle-device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--skip-perf", action="store_true")
    parser.add_argument("--long", action="store_true", help="also time 1x16384 and 4x4096 tokens")
    ns = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    sha_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent
    ).stdout.strip()
    import triton

    report = {
        "code_sha": sha_head,
        "env": {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "python": platform.python_version(),
            "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
        },
    }
    t0 = time.time()
    if ns.weights is not None:
        report["layers"] = [check_layer(ns.weights, i, ns.oracle_device) for i in ns.layers]
        for item in report["layers"]:
            print(
                "layer", item["layer"], "must_hold", item["must_hold"], item["rel_err"], flush=True
            )
    if not ns.skip_perf:
        report["perf"] = check_perf(ns.long)
    flags = [item["must_hold"] for item in report.get("layers", [])]
    report["all_must_hold"] = all(flags) if flags else None  # None: no weights were given
    report["seconds"] = round(time.time() - t0, 1)
    ns.out.write_text(json.dumps(report, indent=2) + "\n")
    print("all_must_hold", report["all_must_hold"], "seconds", report["seconds"])
    return 1 if report["all_must_hold"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
