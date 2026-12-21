# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 25 evidence: GDN backward and state gradients on one CUDA device.

Writes one JSON report (``must_hold`` flags and measurements) covering:

* ``oracle``: gradients of ``mixed_qkv``, ``a``, ``b``, ``A_log``, ``dt_bias`` and the
  state bank against the FP64 autograd oracle at the Qwen3.6 geometry, FP32 and BF16;
* ``determinism``: repeated runs, checkpoint-interval independence, packing
  independence, split-call state handoff, forward-with-checkpoints equal to the
  plain forward (all bitwise);
* ``edges``: zero-length sequences, unused slots, a zero-token call;
* ``layers`` (with ``--weights``): real Qwen3.6 GDN layer weights, projection GEMM ->
  causal conv -> gates -> recurrence, gradients of the hidden states, every
  parameter and both state banks against the same chain in FP64;
* ``perf``: forward-only and forward+backward time and peak memory.

    python benchmarks/operators/linear_attn/gdn_backward_check.py --out report.json \
        [--weights <dir with config.json, index and shards> --layers 0 1]

Exit code 0 iff every ``must_hold`` flag is true.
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
NAMES = ("dmixed_qkv", "da", "db", "dA_log", "ddt_bias", "dstate")
ORACLE_TOL = 2e-4
BF16_TOL = 1.5e-2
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


def same(x: torch.Tensor, y: torch.Tensor) -> bool:
    return bool(torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))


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


def oracle_grads(contract, args, weights, device):
    leaves = [t.detach().to(device).double().requires_grad_(True) for t in args[:6]]
    out, bank = gated_delta_rule_fp64_autograd(
        *leaves, args[6].to(device), args[7], contract=contract
    )
    loss = (out * weights[0].to(device).double()).sum() + (
        bank * weights[1].to(device).double()
    ).sum()
    return torch.autograd.grad(loss, leaves), out.detach(), bank.detach()


def check_oracle(device):
    res = {}
    for label, dtype, tol in (
        ("fp32", torch.float32, ORACLE_TOL),
        ("bf16", torch.bfloat16, BF16_TOL),
    ):
        contract, args, weights = make_case(
            [160, 1, 47, 24], dtype=dtype, param_dtype=dtype, seed=1
        )
        got, out, bank = kernel_grads(contract, args, weights, 32)
        ref, out_ref, bank_ref = oracle_grads(contract, args, weights, device)
        errs = {n: rel(g, r) for n, g, r in zip(NAMES, got, ref, strict=True)}
        res[label] = {
            "tokens": int(args[0].shape[0]),
            "rel_err": errs,
            "rel_err_out": rel(out, out_ref),
            "rel_err_bank": rel(bank, bank_ref),
            "tolerance": tol,
            "must_hold": within(errs, tol),
        }
    res["must_hold"] = all(v["must_hold"] for v in res.values())
    return res


def check_determinism():
    res = {}
    contract, args, weights = make_case([96, 1, 40, 17], seed=2)
    base, out0, bank0 = kernel_grads(contract, args, weights, 32)
    res["grad_sha256"] = {n: sha(g) for n, g in zip(NAMES, base, strict=True)}
    res["out_sha256"], res["bank_sha256"] = sha(out0), sha(bank0)

    repeats = []
    for _ in range(5):
        again, _, _ = kernel_grads(contract, args, weights, 32)
        repeats.append(all(same(g, r) for g, r in zip(again, base, strict=True)))
    res["repeat_5x_bitwise"] = all(repeats)

    intervals = {}
    for interval in (1, 7, 64, 4096):
        got, out, bank = kernel_grads(contract, args, weights, interval)
        intervals[str(interval)] = (
            same(out, out0)
            and same(bank, bank0)
            and all(same(g, r) for g, r in zip(got, base, strict=True))
        )
    res["checkpoint_interval_bitwise"] = intervals

    with torch.no_grad():
        plain_out, plain_bank = gated_delta_rule_recurrent(*args, contract=contract)
    res["forward_with_checkpoints_equals_plain"] = same(plain_out, out0) and same(plain_bank, bank0)

    qkv, a, b, A_log, dt_bias, state, slots, cu = args
    lo, hi = 96, 97  # the one-token sequence packed in the middle
    solo_args = [qkv[lo:hi], a[lo:hi], b[lo:hi], A_log, dt_bias, state, slots[1:2]]
    solo_args.append(torch.tensor([0, 1]))
    keep = torch.zeros_like(weights[1])
    keep[slots[1]] = weights[1][slots[1]]
    solo, _, _ = kernel_grads(contract, solo_args, (weights[0][lo:hi], keep), 32)
    slot = int(slots[1])
    res["packing_independent_bitwise"] = all(
        same(base[i][lo:hi], solo[i]) for i in range(3)
    ) and same(base[5][slot], solo[5][slot])

    # Split calls with state handoff against one call: a single 232-token sequence.
    contract, args, weights = make_case([232], seed=3)
    whole, out_whole, bank_whole = kernel_grads(contract, args, weights, 32)
    leaves = [t.clone().requires_grad_(True) for t in args[:6]]
    bank, pos, outs = leaves[5], 0, []
    for n in (1, 100, 131):
        sl = slice(pos, pos + n)
        o, bank = gated_delta_rule_recurrent(
            leaves[0][sl], leaves[1][sl], leaves[2][sl], leaves[3], leaves[4], bank, args[6],
            torch.tensor([0, n]), contract=contract, checkpoint_interval=16,
        )  # fmt: skip
        outs.append(o)
        pos += n
    out = torch.cat(outs)
    loss = (out.double() * weights[0].double()).sum() + (bank.double() * weights[1].double()).sum()
    split = torch.autograd.grad(loss, leaves)
    res["split_handoff"] = {
        "forward_bitwise": same(out, out_whole) and same(bank.detach(), bank_whole),
        "input_and_state_grads_bitwise": all(same(split[i], whole[i]) for i in (0, 1, 2, 5)),
        "param_grads_rel_diff": {
            "dA_log": rel(split[3], whole[3]),
            "ddt_bias": rel(split[4], whole[4]),
        },
    }
    res["must_hold"] = bool(
        res["repeat_5x_bitwise"]
        and all(intervals.values())
        and res["forward_with_checkpoints_equals_plain"]
        and res["packing_independent_bitwise"]
        and res["split_handoff"]["forward_bitwise"]
        and res["split_handoff"]["input_and_state_grads_bitwise"]
        and within(res["split_handoff"]["param_grads_rel_diff"], 1e-5)
    )
    return res


def check_edges():
    contract, args, weights = make_case([6, 0, 4, 0], blocks=9, seed=4)
    got, _, _ = kernel_grads(contract, args, weights, 4)
    slots = args[6].tolist()
    used_empty = [slots[1], slots[3]]
    unused = [s for s in range(9) if s not in slots]
    passthrough = all(same(got[5][s], weights[1][s]) for s in used_empty + unused)
    contract0, args0, weights0 = make_case([0, 0], seed=5)
    got0, out0, _ = kernel_grads(contract0, args0, weights0, 4)
    zero_ok = (
        out0.shape[0] == 0
        and same(got0[5], weights0[1])
        and not any(bool(g.any()) for g in got0[:5])
    )
    return {
        "empty_and_unused_slots_pass_gradient_through": passthrough,
        "zero_token_call": zero_ok,
        "must_hold": bool(passthrough and zero_ok),
    }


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
    for name, fn in (
        ("oracle", lambda: check_oracle(ns.oracle_device)),
        ("determinism", check_determinism),
        ("edges", check_edges),
    ):
        report[name] = fn()
        print(name, "must_hold", report[name]["must_hold"], flush=True)
    if ns.weights is not None:
        report["layers"] = [check_layer(ns.weights, i, ns.oracle_device) for i in ns.layers]
        for item in report["layers"]:
            print(
                "layer", item["layer"], "must_hold", item["must_hold"], item["rel_err"], flush=True
            )
    if not ns.skip_perf:
        report["perf"] = check_perf(ns.long)
    flags = [report[k]["must_hold"] for k in ("oracle", "determinism", "edges")]
    flags += [item["must_hold"] for item in report.get("layers", [])]
    report["all_must_hold"] = bool(all(flags))
    report["seconds"] = round(time.time() - t0, 1)
    ns.out.write_text(json.dumps(report, indent=2) + "\n")
    print("all_must_hold", report["all_must_hold"], "seconds", report["seconds"])
    return 0 if report["all_must_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
