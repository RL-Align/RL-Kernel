# SPDX-License-Identifier: Apache-2.0
"""Strict, diagnostic comparisons against the #1023 overlay. Run from the repo root."""

import argparse
import json

import torch

from rl_engine.ops import linear_attn
from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn, qwen4_gdn_conv_training
from scripts.benchmark_qwen4_gdn_backward import C, chain_inputs, inputs


def differences(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("compare like shapes and dtypes only")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("nonfinite comparison")
    mask = x.contiguous().reshape(-1).view(torch.uint8) != y.contiguous().reshape(-1).view(
        torch.uint8
    )
    count = int(mask.sum())
    return dict(
        different_bytes=count,
        total_bytes=mask.numel(),
        first_element=int(mask.nonzero()[0].item()) // x.element_size() if count else None,
    )


def training(args, slots, bounds, interval=32):
    return qwen4_gdn_conv_training(
        *args, slots, bounds, contract=C, gradient_policy=POLICY, checkpoint_interval=interval
    )


def decode(mixed, args, slots, lengths):
    """Run one active row per request per step, restoring original packed order."""
    a, b, al, bias, state = args[3:]
    bank = state.clone()
    starts = torch.tensor([0, *lengths]).cumsum(0).tolist()
    out = mixed.new_empty((sum(lengths), C.num_v_heads, C.value_dim))
    for step in range(max(lengths)):
        live = [i for i, length in enumerate(lengths) if step < length]
        rows = [starts[i] + step for i in live]
        out[rows] = linear_attn.gated_delta_rule_decode_(
            mixed[rows],
            a[rows],
            b[rows],
            al,
            bias,
            bank,
            slots[live],
            contract=C,
            check_indices=True,
        )
    return out, bank


def cache_steps(args, slots, lengths, cache_dtype):
    """Model #1121 gather, FP32 widening and writeback for continuing requests."""
    x, w, history, a, b, al, bias, state = args
    history, state = history.to(cache_dtype).clone(), state.clone()
    starts = torch.tensor([0, *lengths]).cumsum(0).tolist()
    out = x.new_empty((sum(lengths), C.num_v_heads, C.value_dim))
    for step in range(max(lengths)):
        live = [i for i, length in enumerate(lengths) if step < length]
        rows = [starts[i] + step for i in live]
        ids = slots[live]
        local = (x[rows], w, history[ids].float(), a[rows], b[rows], al, bias, state[ids])
        y, window, updated = training(
            local, torch.arange(len(ids), device=x.device), torch.arange(len(ids) + 1), 64
        )
        out[rows] = y
        history[ids] = window.to(cache_dtype)
        state[ids] = updated
    return out, history.float(), state


@torch.no_grad()
def forward_checks(args, slots, lengths):
    bounds = torch.tensor([0, *lengths]).cumsum(0)
    x, w, history, a, b, al, bias, state = args
    # Inputs and initial history are BF16-representable in both paths.
    native, window = linear_attn.causal_conv1d_sequence(
        x, w, history, slots, bounds, activation="silu"
    )
    widened, _ = linear_attn.causal_conv1d_sequence(
        x.float(), w.float(), history.float(), slots, bounds, activation="silu"
    )
    ref, bank = linear_attn.gated_delta_rule_recurrent(
        native, a, b, al, bias, state.clone(), slots, bounds, contract=C
    )
    step, step_bank = decode(native, args, slots, lengths)
    actual = training(args, slots, bounds)
    # Hold the convolution and its precision fixed to isolate recurrence differences.
    wide_ref, wide_bank = linear_attn.gated_delta_rule_recurrent(
        widened, a.float(), b.float(), al, bias, state.clone(), slots, bounds, contract=C
    )
    # Same BF16 recurrence inputs on both sides, bypassing convolution entirely.
    direct, direct_bank = qwen4_gdn(
        native, a, b, al, bias, state.clone(), slots, bounds, contract=C, gradient_policy=POLICY
    )
    checks = {
        "same_bf16_conv_tokens": differences(direct, step),
        "same_bf16_conv_state": differences(direct_bank, step_bank),
        "control_prefill_vs_decode_tokens": differences(ref, step),
        "control_prefill_vs_decode_state": differences(bank, step_bank),
        "conv_after_cast": differences(widened.to(native.dtype), native),
        "same_fp32_conv_tokens_after_cast": differences(actual[0], wide_ref.to(x.dtype)),
        "same_fp32_conv_state": differences(actual[2], wide_bank),
        "training_vs_decode_tokens": differences(actual[0], step),
        "training_vs_decode_state": differences(actual[2], step_bank),
        "training_vs_native_history": differences(actual[1], window.float()),
    }
    for dtype in (torch.float32, torch.bfloat16):
        cached = cache_steps(args, slots, lengths, dtype)
        for name, got, expected in zip(("tokens", "history", "state"), cached, actual, strict=True):
            checks[f"cache_model_{dtype}_{name}"] = differences(got, expected)
    return checks


def remap_checks(args, seeds, lengths):
    """Permute physical bank slots and their cotangents, holding logical rows fixed."""
    bounds = torch.tensor([0, *lengths]).cumsum(0)
    ids = torch.arange(len(lengths), device=args[0].device)

    def run(slots):
        inverse = slots.argsort()
        leaves = [
            (x[inverse] if i in (2, 7) else x).detach().requires_grad_() for i, x in enumerate(args)
        ]
        y, history, bank = training(leaves, slots, bounds)
        outputs = (y, history[slots], bank[slots])
        grads = torch.autograd.grad(outputs, leaves, seeds)
        return (*outputs, *(g[slots] if i in (2, 7) else g for i, g in enumerate(grads)))

    names = (
        "tokens",
        "history",
        "state",
        "dx",
        "dw",
        "dhistory",
        "da",
        "db",
        "dA_log",
        "ddt_bias",
        "dstate",
    )
    return {
        f"remap_{n}": differences(x, y)
        for n, x, y in zip(names, run(ids), run(ids.flip(0)), strict=True)
    }


@torch.no_grad()
def softplus_probe():
    # Isolate decay. Zero Q/K/V makes the state update exactly previous * decay.
    args, _ = inputs((1,), torch.float32, "cuda")
    x, a, b, al, bias, state = args
    x.zero_()
    a.fill_(-18)
    b.zero_()
    al.fill_(18)
    bias.zero_()
    state.fill_(1)
    slots = torch.tensor([0], device=x.device)
    _, bank = qwen4_gdn(*args, slots, torch.tensor([0, 1]), contract=C, gradient_policy=POLICY)
    ref = state.clone()
    linear_attn.gated_delta_rule_decode_(
        x, a, b, al, bias, ref, slots, contract=C, check_indices=True
    )
    return dict(
        training=bank.flatten()[0].item(), decode=ref.flatten()[0].item(), **differences(bank, ref)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remap-only", action="store_true")
    opts = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("NVIDIA CUDA required")
    if not hasattr(linear_attn, "causal_conv1d_sequence") or (
        not opts.remap_only and not hasattr(linear_attn, "gated_delta_rule_decode_")
    ):
        parser.error("install the pinned #1023 overlay")
    failed = False
    if not opts.remap_only:
        probe = softplus_probe()
        print(json.dumps(dict(softplus=probe)), flush=True)
        failed |= bool(probe["different_bytes"])
    for lengths in ((1,), (1, 0, 5), (17, 32, 65), (128, 384, 512, 1024)):
        args, seeds = chain_inputs(*inputs(lengths, torch.float32, "cuda"))
        args[2] = args[2].detach().bfloat16()
        slots = torch.arange(len(lengths), device="cuda")
        checks = {}
        if not opts.remap_only:
            # Keep the long case for slot reductions without thousands of host launches.
            if sum(lengths) <= 128:
                checks.update(forward_checks(args, slots, lengths))
        if len(lengths) > 1:
            checks.update(remap_checks(args, seeds, lengths))
        if checks:
            print(json.dumps(dict(lengths=lengths, checks=checks)), flush=True)
            failed |= any(m["different_bytes"] for m in checks.values())
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
