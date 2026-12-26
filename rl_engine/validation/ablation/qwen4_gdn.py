# SPDX-License-Identifier: Apache-2.0
"""QW4-43: compare recurrent GDN state precision and bank handoff."""

import argparse
import json
from functools import partial
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT as SPEC
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp, GatedDeltaRuleRecurrentStepOp

_HEAD = SPEC["linear_key_head_dim"]
QWEN4 = GDNContract(
    SPEC["linear_num_key_heads"],
    SPEC["linear_num_value_heads"],
    _HEAD,
    SPEC["linear_value_head_dim"],
    scale=_HEAD**-0.5,
)


class Trace(NamedTuple):
    output: Tensor
    conv: Tensor
    recurrent: Tensor


def _advance(data, params, banks, slots, contract, *, triton, decode):
    """Torch always uses rectangular token steps. Only Triton switches to a decode kernel."""
    x, a, b = data
    weight, log_a, bias = params
    conv, state = banks
    batch, length = x.shape[:2]
    if triton:
        try:
            from rl_engine.ops.linear_attn import (
                causal_conv1d_sequence,
                gated_delta_rule_decode_,
                gated_delta_rule_recurrent,
            )
        except ImportError as exc:
            raise ImportError(
                "--triton requires the QW4-14 and QW4-17 operators from #1023"
            ) from exc

        cu = torch.arange(batch + 1, dtype=torch.int32, device="cpu") * length
        qkv, conv = causal_conv1d_sequence(x.flatten(0, 1), weight, conv, slots, cu)
        args = (qkv, a.flatten(0, 1), b.flatten(0, 1), log_a, bias, state, slots)
        if decode:
            out = gated_delta_rule_decode_(*args, contract=contract)
        else:
            out, state = gated_delta_rule_recurrent(*args, cu, contract=contract)
        return Trace(out.unflatten(0, (batch, length)), conv, state)

    # The shared reference reserves slot zero. Use positive IDs on both backends.
    update, step = CausalConv1dUpdateOp(), GatedDeltaRuleRecurrentStepOp()
    outputs = []
    for t in range(length):
        qkv, conv = update(x[:, t], conv, weight, slots)
        out, state = step(
            qkv,
            a[:, t],
            b[:, t],
            log_a,
            bias,
            state,
            slots,
            scale=contract.scale,
            num_k_heads=contract.num_k_heads,
            use_qk_l2norm=contract.use_qk_l2norm,
        )
        outputs.append(out)
    return Trace(torch.cat(outputs, dim=1), conv, state)


def _run(data, params, contract, dtype, *, triton, segment, handoff=None, drop=None):
    x = data[0]
    batch, length, width = x.shape
    if segment <= 0 or (handoff is not None and not 0 < handoff < length):
        raise ValueError("expected a positive segment and an interior handoff")
    slots = torch.arange(batch, 0, -1, device=x.device)
    conv = x.new_zeros(batch + 1, width, params[0].shape[-1] - 1)
    state = x.new_zeros(
        batch + 1, contract.num_v_heads, contract.value_dim, contract.key_dim, dtype=dtype
    )
    outputs = []
    start = 0
    while start < length:
        decode = handoff is not None and start >= handoff
        if start == handoff:
            # Move both banks into fresh storage. Drop one only in the negative controls.
            conv = torch.zeros_like(conv) if drop == "conv" else conv.clone()
            state = torch.zeros_like(state) if drop == "recurrent" else state.clone()
        stop = start + 1 if decode else min(start + segment, handoff or length)
        part = tuple(t[:, start:stop] for t in data)
        out, conv, state = _advance(
            part, params, (conv, state), slots, contract, triton=triton, decode=decode
        )
        outputs.append(out)
        start = stop
    return Trace(torch.cat(outputs, dim=1), conv[slots], state[slots])


def _verify(expected: Trace, actual: Trace, case: str) -> None:
    for name, ref, got in zip(Trace._fields, expected, actual, strict=True):
        if ref.shape != got.shape or ref.dtype != got.dtype:
            raise AssertionError(f"{case}: {name} shape or dtype changed")
        changed = ref.contiguous().view(torch.uint8) != got.contiguous().view(torch.uint8)
        if changed.any():
            first = changed.nonzero()[0].tolist()
            raise AssertionError(f"{case}: {name} differs at byte index {first}")


def _drift(ref: Trace, other: Trace) -> dict:
    changed = ref.output.view(torch.int16) != other.output.view(torch.int16)
    tokens = changed.flatten(2).any(-1).T.nonzero()
    return {
        "first_sample_token": tokens[0].flip(0).tolist() if len(tokens) else None,
        "output_mismatches": int(changed.sum()),
        "state_max_abs": (ref.recurrent.float() - other.recurrent.float()).abs().max().item(),
    }


def _compare_reference(ref: Trace, actual: Trace) -> dict:
    """Bound backend arithmetic differences separately from schedule invariance."""
    if not torch.equal(ref.conv.view(torch.int16), actual.conv.view(torch.int16)):
        raise AssertionError("Triton changed the stored convolution history")
    errors = {}
    for name in ("output", "recurrent"):
        expected = getattr(ref, name).float()
        error = (getattr(actual, name).float() - expected).norm() / expected.norm()
        if not error <= 1e-3:
            raise AssertionError(f"{name} relative L2 vs torch: {error.item()}")
        errors[name] = error.item()
    return errors


@torch.no_grad()
def run(device: str, *, triton=False, contract=QWEN4) -> dict:
    """Keep inputs and BF16 convolution history fixed across both recurrent profiles."""
    rng = torch.Generator().manual_seed(43)
    length, boundary = 17, 9
    hv = contract.num_v_heads
    width = 2 * contract.num_k_heads * contract.key_dim + hv * contract.value_dim

    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device)

    data = tuple(rand(2, length, n).bfloat16() for n in (width, hv, hv))
    params = ((rand(width, SPEC["linear_conv_kernel_dim"]) * 0.25).bfloat16(), rand(hv), rand(hv))
    # Only Triton changes the length of a kernel call. Neither arm runs QW4-16.
    segments = (1, 4, length) if triton else (length,)
    handoff_case = "recurrent_to_decode" if triton else "copy_banks_between_steps"
    profiles = {}
    report = {}
    for dtype in (torch.float32, torch.bfloat16):
        execute = partial(
            _run, params=params, contract=contract, dtype=dtype, triton=triton, segment=length
        )
        full = execute(data)
        if not all(torch.isfinite(t).all() for t in full):
            raise ValueError(f"non-finite {dtype} reference")
        profiles[dtype] = full
        for segment in segments[:-1]:
            _verify(full, execute(data, segment=segment), f"{dtype} segment={segment}")
        _verify(full, execute(data, handoff=boundary), f"{dtype} {handoff_case}")
        # Each request alone starts in a fresh bank, independent of the other slot.
        for i in range(2):
            alone = execute(tuple(t[i : i + 1] for t in data))
            _verify(Trace(*(t[i : i + 1] for t in full)), alone, f"{dtype} sample={i}")

        controls = {}
        for name in ("conv", "recurrent"):
            drift = _drift(full, execute(data, handoff=boundary, drop=name))
            if not drift["first_sample_token"] or drift["first_sample_token"][1] != boundary:
                raise AssertionError(f"expected {name} reset to be visible at the handoff")
            controls[name] = drift
        report[str(dtype)] = {"drop_at_handoff": controls}
        if triton:
            report[str(dtype)]["relative_l2_vs_torch"] = _compare_reference(
                execute(data, triton=False), full
            )

    return {
        "device": device,
        "backend": "triton" if triton else "torch",
        "tokens_per_sample": length,
        "prefill": "packed_recurrent" if triton else "rectangular_token_steps",
        "handoff_case": handoff_case,
        "recurrent_call_lengths": list(segments) if triton else [1],
        "handoff": boundary,
        "profiles": report,
        "bf16_vs_fp32": _drift(profiles[torch.float32], profiles[torch.bfloat16]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--triton", action="store_true", help="use QW4-14/17 packed and decode ops")
    args = parser.parse_args()
    if args.triton and args.device != "cuda":
        parser.error("--triton requires CUDA")
    print(json.dumps(run(args.device, triton=args.triton), indent=2, allow_nan=False))
