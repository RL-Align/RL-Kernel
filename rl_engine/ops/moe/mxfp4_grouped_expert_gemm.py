# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Public Kimi K3.1 routed expert projections, owner MLP and home combine."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.cuda.moe import k31_grouped_matmul as gemm
from rl_engine.backends.cuda.moe.mxfp4_grouped_expert_gemm import (
    KERNEL_ID,
    K31MXFP4ExpertCompute,
    k31_mxfp4_ep_combine,
    k31_mxfp4_grouped_gemm,
    k31_mxfp4_routed_expert_mlp,
    resolve_grouped_kernel,
)
from rl_engine.contracts.operators.latent_moe import TOP_K
from rl_engine.contracts.operators.mxfp4_grouped_gemm import (
    DEFAULT_CONTRACT,
    W4A8,
    W4A16,
    K31ExpertLoRASpec,
    K31GroupedWeight,
    K31MXFP4GroupedGemmContract,
)
from rl_engine.contracts.operators.mxfp4_weight import K31MXFP4WeightContract, MXFP4ContractError
from rl_engine.ops.activation.situ_glu import SITU_PROFILES
from rl_engine.ops.moe.latent_expert_mapping import (
    build_k31_expert_dispatch_map,
    validate_k31_ep_token_ranges,
)
from rl_engine.ops.moe.mxfp4_weight_dequant import stack_k31_expert_mxfp4_weights

__all__ = [
    "W4A16",
    "W4A8",
    "K31ExpertLoRASpec",
    "K31GroupedWeight",
    "K31MXFP4ExpertCompute",
    "K31MXFP4GroupedGemmContract",
    "k31_mxfp4_ep_combine",
    "k31_mxfp4_grouped_gemm",
    "k31_mxfp4_grouped_gemm_provenance",
    "k31_mxfp4_routed_expert_mlp",
    "load_k31_grouped_weight",
    "require_k31_grouped_compatibility",
    "validate_k31_dispatcher_ranges",
]


def load_k31_grouped_weight(
    experts: Sequence[Mapping[str, Tensor]],
    projection: str,
    *,
    contract: K31MXFP4GroupedGemmContract,
) -> K31GroupedWeight:
    """Load layer-qualified checkpoint entries in contiguous owner order."""
    schema = K31MXFP4WeightContract()
    ids = contract.owner.experts
    if len(experts) != len(ids) or projection not in ("w13", "w2"):
        raise MXFP4ContractError("invalid expert count or projection")
    for expert, entry in zip(ids, experts, strict=True):
        if not entry:
            raise MXFP4ContractError("missing checkpoint expert")
        for key in entry:
            layer, idx, _ = schema.parse_checkpoint_key(key)
            if layer != contract.layer_idx or idx != expert:
                raise MXFP4ContractError("checkpoint layer or expert order mismatch")
    weight = stack_k31_expert_mxfp4_weights(
        experts, projection=projection, layer=contract.layer_idx
    )
    return K31GroupedWeight(weight, projection, contract.layer_idx, ids)


def validate_k31_dispatcher_ranges(ranges: Sequence[tuple[int, int]]) -> None:
    """Check the rank-ordered source ranges required by the item 32 dispatcher."""
    validate_k31_ep_token_ranges(ranges)
    starts = [base for base, count in ranges if count]
    if starts != sorted(starts):
        raise MXFP4ContractError("nonempty token ranges must increase in rank order")


def _digest(x: Tensor) -> str:
    return hashlib.sha256(
        x.detach().resolve_neg().contiguous().cpu().view(torch.uint8).numpy()
    ).hexdigest()


def k31_mxfp4_grouped_gemm_provenance(
    contract: K31MXFP4GroupedGemmContract = DEFAULT_CONTRACT,
    *,
    weights: Sequence[K31GroupedWeight] = (),
    lora13: K31ExpertLoRASpec | None = None,
    lora2: K31ExpertLoRASpec | None = None,
    topk_ids: Tensor | None = None,
    topk_weights: Tensor | None = None,
    global_token_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Snapshot kernel availability and logical inputs outside capture, without executing GEMM."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise MXFP4ContractError("provenance must be collected outside capture")
    devices = {bank.weight.device for bank in weights}
    devices.update(spec.a.device for spec in (lora13, lora2) if spec is not None)
    if len(devices) > 1:
        raise MXFP4ContractError("grouped weights and adapters must share a device")
    # Logical routes can be hashed on the host even when the banks live on CUDA.
    default_device = topk_ids.device if topk_ids is not None else torch.device("cuda")
    device = next(iter(devices), default_device)
    actual_kernel, arch = resolve_grouped_kernel(device)
    owner = contract.owner
    info: dict[str, Any] = {
        "requested_kernel": KERNEL_ID,
        "actual_kernel": actual_kernel,
        "fallback": False if actual_kernel is not None else None,
        "arch": arch,
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "math": "bf16-tensor-core,fp32-accumulator,no-split-k",
        "triton": getattr(gemm.triton, "__version__", None),
        "launch": [gemm.WARPS, gemm.STAGES],
        "tile_mnk": [gemm.BLOCK_M, gemm.BLOCK_N, gemm.BLOCK_K],
        "decode_window": gemm.WINDOW,
        "profile": contract.profile,
        "route_weight_placement": contract.route_weight_placement,
        "quantizer": "mx-e4m3-block32-ste" if contract.profile == W4A8 else None,
        "situ": SITU_PROFILES["cuda"],
        "route_gradient": "256x8/128..1",
        "gemm": "e2m1-e8m0-exact-bf16,ascending-k-tiles",
        "dx": "same-decoded-weights,ascending-n-tiles",
        "combine": f"slot0,1..{TOP_K - 1},fp32,bf16",
        "epilogue": "fp32-base+fp32-scaled-delta,bf16-rne",
        "layer": contract.layer_idx,
        "ownership": [owner.ep_size, owner.ep_rank, owner.lo, owner.hi],
        "shared_grad_scope": contract.shared_grad_scope,
    }
    for bank in weights:
        bank.require(contract, bank.projection, bank.weight.device)
        if bank.projection in info:
            raise MXFP4ContractError("duplicate projection")
        info[bank.projection] = bank.weight.fingerprint
    for name, spec in (("lora13", lora13), ("lora2", lora2)):
        if spec is not None:
            info[name] = dict(
                version=spec.version,
                shared=spec.shared,
                rank=spec.a.shape[1],
                scale=spec.scale,
                a=_digest(spec.a),
                b=_digest(spec.b),
            )
    if topk_ids is not None or topk_weights is not None or global_token_ids is not None:
        if topk_ids is None or topk_weights is None:
            raise MXFP4ContractError("both router tensors are required")
        plan = build_k31_expert_dispatch_map(
            topk_ids, topk_weights, global_token_ids=global_token_ids
        )
        order = plan.global_slot_keys.argsort()
        info["routes"] = [
            _digest(x.index_select(0, order))
            for x in (plan.global_slot_keys, plan.global_expert_ids, plan.route_weights)
        ]
    return info


def require_k31_grouped_compatibility(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> None:
    """Reject a replay using a different routing, placement, adapter or packed bank."""
    if expected != actual:
        keys = sorted(
            k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)
        )
        raise MXFP4ContractError(f"incompatible K31 grouped provenance: {keys}")
