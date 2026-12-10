# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed-input Gemma-4 logit-softcap negative controls.

This is a diagnostic reference, not a strict train/rollout parity gate.  It
keeps the same selected tokens and PyTorch logprob reduction for each arm.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Any

import torch

from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp
from rl_engine.validation.common.logprob_drift import summarize_logprob_drift

_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_ARMS = ("control", "disabled", "bf16_arithmetic", "after_logprob")


def _compare(
    candidate: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor
) -> dict[str, Any]:
    """Compare FP32 values, including raw-bit differences such as signed zero."""
    if not torch.isfinite(candidate[mask]).all():
        raise ValueError("diagnostic produced non-finite values in an active position")
    candidate_bits = candidate.contiguous().view(torch.int32)
    reference_bits = reference.contiguous().view(torch.int32)
    mismatch = (candidate_bits != reference_bits) & mask
    positions = mismatch.nonzero(as_tuple=False)
    drift = asdict(summarize_logprob_drift(candidate, reference, mask=mask))
    drift.update(
        bitwise_mismatch_count=int(mismatch.sum().item()),
        first_mismatch_index=positions[0].tolist() if positions.numel() else None,
    )
    return drift


@torch.no_grad()
def run_softcap_ablation(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compare three one-at-a-time faults against the FP32 softcap reference.

    ``logits`` has shape [*rows, vocab], and ``target_ids`` and optional boolean
    ``active_mask`` have shape [*rows]. Inactive target IDs are ignored. The
    returned indices are coordinates in those logical shapes, not byte offsets.
    """
    if logits.ndim < 2 or not all(logits.shape):
        raise ValueError("logits must have non-empty shape [*rows, vocab]")
    if logits.dtype not in _INPUT_DTYPES:
        raise ValueError("logits must be float16, bfloat16, or float32")
    if target_ids.shape != logits.shape[:-1] or target_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("target_ids must be int32/int64 with the logits leading shape")
    if target_ids.device != logits.device:
        raise ValueError("target_ids and logits must be on the same device")
    if active_mask is None:
        active_mask = torch.ones_like(target_ids, dtype=torch.bool)
    if (
        active_mask.shape != target_ids.shape
        or active_mask.dtype != torch.bool
        or active_mask.device != logits.device
    ):
        raise ValueError("active_mask must be boolean, on the logits device, and match target_ids")
    if not bool(active_mask.any().item()):
        raise ValueError("at least one target must be active")
    active_targets = target_ids[active_mask]
    if bool(((active_targets < 0) | (active_targets >= logits.shape[-1])).any().item()):
        raise ValueError("active target_ids must be within the vocabulary")
    if not bool(torch.isfinite(logits).all().item()):
        raise ValueError("logits must be finite")

    # The reference op uses -100 for ignored rows. Never mutate the caller's IDs.
    targets = target_ids.to(dtype=torch.long).masked_fill(~active_mask, -100)
    softcap = NativeFinalLogitSoftcapOp()
    logprob = NativeBatchInvariantLogpOp()
    raw = logits.float()
    capped = softcap(logits)
    baseline = logprob(capped, targets)
    pre_lse_mask = active_mask.unsqueeze(-1).expand_as(logits)
    if not bool(torch.isfinite(baseline[active_mask]).all().item()):
        raise ValueError("reference produced non-finite values in an active position")

    with torch.no_grad():
        results = {}
        for arm in _ARMS:
            if arm == "control":
                pre_lse = softcap(logits)
            elif arm == "bf16_arithmetic":
                low = logits.to(torch.bfloat16)
                pre_lse = (30.0 * torch.tanh(low / 30.0)).float()
            else:
                pre_lse = raw
            score = logprob(pre_lse, targets)
            if arm == "after_logprob":
                # Deliberately wrong: this score is not a normalized logprob.
                score = softcap(score)
            pre_lse_drift = _compare(pre_lse, capped, pre_lse_mask)
            score_drift = _compare(score, baseline, active_mask)
            results[arm] = {
                "pre_lse_logits": pre_lse_drift,
                "selected_score": score_drift,
                "first_drift_stage": (
                    "pre_lse_logits"
                    if pre_lse_drift["bitwise_mismatch_count"]
                    else "selected_score" if score_drift["bitwise_mismatch_count"] else None
                ),
            }

    device = logits.device
    return {
        "schema_version": "rlkernel.gemma4.softcap_ablation.v1",
        "scope": "synthetic_or_caller_supplied_single_device_diagnostic",
        "baseline": "fp32_softcap_before_pytorch_logprob",
        "reference_implementations": {
            "softcap": "NativeFinalLogitSoftcapOp",
            "logprob": "NativeBatchInvariantLogpOp",
        },
        "provenance": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_capability": (
                list(torch.cuda.get_device_capability(device))
                if device.type == "cuda" and torch.version.cuda is not None
                else None
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "hip_version": torch.version.hip,
            "input_dtype": str(logits.dtype),
            "shape": list(logits.shape),
            "active_rows": int(active_mask.sum().item()),
            "cap": 30.0,
        },
        "arms": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=257)
    parser.add_argument("--scale", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=415)
    args = parser.parse_args()
    if args.rows < 1 or args.vocab < 1:
        parser.error("rows and vocab must be positive")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    logits = (torch.randn(args.rows, args.vocab, generator=generator) * args.scale).to(
        device=args.device, dtype=dtype
    )
    targets = torch.randint(args.vocab, (args.rows,), generator=generator).to(args.device)
    report = run_softcap_ablation(logits, targets)
    report["provenance"].update(seed=args.seed, input_scale=args.scale, input_source="synthetic")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
