# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed-input Gemma-4 logit-softcap fault experiments.

This is a diagnostic, not a strict train/rollout parity gate. It keeps the
same selected tokens and logprob implementation for each arm.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch

from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp
from rl_engine.validation.common.logprob_drift import summarize_logprob_drift

_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_ARMS = ("control", "disabled", "bf16_arithmetic", "after_logprob")


def _validate_inputs(
    logits: torch.Tensor, target_ids: torch.Tensor, active_mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(logits, torch.Tensor) or logits.ndim < 2 or not all(logits.shape):
        raise ValueError("logits must have non-empty shape [*rows, vocab]")
    if logits.dtype not in _INPUT_DTYPES:
        raise ValueError("logits must be float16, bfloat16, or float32")
    if (
        not isinstance(target_ids, torch.Tensor)
        or target_ids.shape != logits.shape[:-1]
        or target_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("target_ids must be int32/int64 with the logits leading shape")
    if target_ids.device != logits.device:
        raise ValueError("target_ids and logits must be on the same device")
    if active_mask is None:
        active_mask = torch.ones_like(target_ids, dtype=torch.bool)
    if (
        not isinstance(active_mask, torch.Tensor)
        or active_mask.shape != target_ids.shape
        or active_mask.dtype != torch.bool
        or active_mask.device != logits.device
    ):
        raise ValueError("active_mask must be boolean, on the logits device, and match target_ids")
    if not bool(active_mask.any().item()):
        raise ValueError("at least one target must be active")
    active_targets = target_ids[active_mask]
    if bool(((active_targets < 0) | (active_targets >= logits.shape[-1])).any().item()):
        raise ValueError("active target_ids must be within the vocabulary")
    if not bool(torch.isfinite(logits[active_mask]).all().item()):
        raise ValueError("active logits must be finite")
    # The reference op uses -100 for ignored rows. Never mutate the caller's IDs.
    return active_mask, target_ids.to(dtype=torch.long).masked_fill(~active_mask, -100)


def _compare(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor,
    *,
    percentiles: bool = True,
) -> dict[str, Any]:
    """Compare floating tensors by value and raw bytes, including signed zero."""
    if (
        candidate.shape != reference.shape
        or candidate.dtype != reference.dtype
        or candidate.device != reference.device
        or mask.shape != candidate.shape
        or mask.dtype != torch.bool
        or mask.device != candidate.device
    ):
        raise ValueError(
            "comparison tensors and mask must have matching shapes, dtypes, and devices"
        )
    if not bool(torch.isfinite(candidate[mask]).all() and torch.isfinite(reference[mask]).all()):
        raise ValueError("diagnostic produced non-finite values in an active position")
    byte_shape = (*candidate.shape, candidate.element_size())
    candidate_bytes = candidate.contiguous().view(torch.uint8).reshape(byte_shape)
    reference_bytes = reference.contiguous().view(torch.uint8).reshape(byte_shape)
    mismatch = (candidate_bytes != reference_bytes).any(dim=-1) & mask
    mismatch_count = int(mismatch.sum().item())
    first_index = None
    if mismatch_count:
        linear_index = int(mismatch.reshape(-1).to(torch.int32).argmax().item())
        first_index = []
        for size in reversed(candidate.shape):
            linear_index, coordinate = divmod(linear_index, size)
            first_index.append(coordinate)
        first_index.reverse()
    values = (candidate.float() - reference.float()).abs()[mask]
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("active FP32 differences must be finite")
    if percentiles:
        drift = asdict(summarize_logprob_drift(candidate, reference, mask=mask))
    else:
        drift = {
            "active_count": int(values.numel()),
            "max_abs": float(values.max().item()),
            "mean_abs": float(values.double().mean().item()),
        }
    drift.update(
        bitwise_mismatch_count=mismatch_count,
        first_mismatch_index=first_index,
    )
    return drift


@torch.no_grad()
def run_logit_softcap_ablation(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    use_registry: bool = False,
) -> dict[str, Any]:
    """Compare softcap placement, arithmetic dtype, and on/off on fixed inputs.

    The reference applies FP32 ``30 * tanh(logits / 30)`` before logprob. Each
    arm reports bitwise mismatches and absolute drift at the pre-LSE and selected
    score boundaries.

    Logits have shape [*rows, vocab]; target IDs and the optional boolean mask
    have shape [*rows]. The BF16 arm compares arithmetic on the same quantized
    input, using PyTorch on both sides to isolate the dtype change. Set
    ``use_registry`` to use RL-Kernel's selected softcap and logprob operators
    for the other paths. The report names the actual operators selected.
    Applying softcap after logprob yields an unnormalized score. Mismatch indices
    are coordinates in the logical tensor shapes, not byte offsets.
    """
    active_mask, targets = _validate_inputs(logits, target_ids, active_mask)
    native_softcap = NativeFinalLogitSoftcapOp()
    softcap = native_softcap
    logprob = NativeBatchInvariantLogpOp()
    if use_registry:
        from rl_engine.runtime.registry import kernel_registry

        softcap = kernel_registry.get_op("final_logit_softcap", device=logits.device)
        logprob = kernel_registry.get_op("batch_invariant_logp", device=logits.device)
    raw = logits.float()
    capped = softcap(logits)
    baseline = logprob(capped, targets)
    pre_lse_mask = active_mask.unsqueeze(-1).expand_as(logits)
    if not bool(torch.isfinite(baseline[active_mask]).all().item()):
        raise ValueError("reference produced non-finite values in an active position")

    results = {}
    for arm in _ARMS:
        comparison_input = logits
        reference_logits, reference_score = capped, baseline
        if arm == "control":
            pre_lse = softcap(logits)
        elif arm == "bf16_arithmetic":
            comparison_input = logits.to(torch.bfloat16)
            # Use the same PyTorch implementation and quantized input on both sides.
            reference_logits = native_softcap(comparison_input)
            reference_score = logprob(reference_logits, targets)
            pre_lse = (30.0 * torch.tanh(comparison_input / 30.0)).float()
        else:
            pre_lse = raw
        score = logprob(pre_lse, targets)
        if arm == "after_logprob":
            # Deliberately wrong: this score is not a normalized logprob.
            score = softcap(score)
        pre_lse_drift = _compare(pre_lse, reference_logits, pre_lse_mask, percentiles=False)
        score_drift = _compare(score, reference_score, active_mask)
        results[arm] = {
            "comparison_input_dtype": str(comparison_input.dtype),
            "input_quantized_for_comparison": comparison_input.dtype != logits.dtype,
            "score_semantics": (
                "unnormalized_score" if arm == "after_logprob" else "selected_logprob"
            ),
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
        "baseline": "fp32_softcap_before_logprob",
        "reference_implementations": {
            "softcap": type(softcap).__name__,
            "logprob": type(logprob).__name__,
            "bf16_arithmetic_softcap": type(native_softcap).__name__,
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
            "requested_backend": "registry" if use_registry else "pytorch",
            "actual_backend": {
                "softcap": type(softcap).__name__,
                "logprob": type(logprob).__name__,
            },
            "fallback": None if use_registry else False,
        },
        "arms": results,
    }
