# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict profile of the LLaDA3.0-Live Thinker (RFC #1793 row 04).

A binding reports every operator call to a ``StrictReadback``, which rejects a call that the profile
does not approve and names the module. The engine and the trainer use the same profile.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch

from rl_engine.contracts.operators.embedding_norm import EMBEDDING_NORM_PROFILE
from rl_engine.reference.norm.k31_rmsnorm import K31_RMSNORM_PROFILE
from rl_engine.runtime.provenance.environment import extension, read_platform, versions
from rl_engine.runtime.provenance.readback import Readback, load

# Input dtype and approved shapes of each operator, for the embedding the dtype of its table. Row
# counts are not listed, because a token gets the same bits for any number of rows.
OPERATORS: dict[str, tuple[torch.dtype, set[tuple[int, ...]]]] = {
    "embedding": (torch.bfloat16, {(157248, 1536)}),
    "rms_norm": (torch.bfloat16, {(1536,), (256,), (512,)}),
    # In and out features: KDA, MLA, dense and shared MLP, head, audio encoder, projector. Engines
    # also pack the projections of one input: all six of KDA, two of MLA, gate and up of an MLP.
    "linear": (
        torch.bfloat16,
        {(1536, 2048), (1536, 16), (1536, 10256), (2048, 1536)}
        | {(1536, 256), (256, 3072), (1536, 576), (1536, 832)}
        | {(1536, 4608), (1536, 9216), (4608, 1536), (1536, 512), (1536, 1024), (512, 1536)}
        | {(1536, 157248)}
        | {(7680, 1280), (1280, 1280), (1280, 5120), (5120, 1280)}
        | {(1280, 1536)},
    ),
    "short_conv": (torch.bfloat16, {(2048, 4), (6144, 4)}),
    "kda_scan": (torch.bfloat16, {(16, 128)}),
    "gated_rms_norm": (torch.bfloat16, {(128,)}),
    # The draft pass only.
    "right_conv": (torch.bfloat16, {(2048, 3), (6144, 3)}),
    "backward_kda_scan": (torch.bfloat16, {(16, 128)}),
    "rope": (torch.bfloat16, {(64,)}),
    # Heads, in and out features: the key and the value half of ``kv_b_proj``, absorbed.
    "head_linear": (torch.bfloat16, {(16, 128, 512), (16, 512, 128)}),
    # Absorbed form: heads, query and key width with the rotated 64, latent value width.
    "mla_attention": (torch.bfloat16, {(16, 576, 512)}),
    "head_gate": (torch.bfloat16, {(16,)}),
    # Width, experts, groups and chosen experts.
    "grouped_router": (torch.bfloat16, {(1536, 128, 8, 8)}),
    "routed_experts": (torch.bfloat16, {(128, 1536, 512)}),
    "swiglu": (torch.bfloat16, {(512,), (4608,)}),
    "expert_sum": (torch.bfloat16, {(8, 1536)}),
    "log_softmax": (torch.bfloat16, {(157248,)}),
    "token_draw": (torch.float32, {(157248,)}),
    "rejection_accept": (torch.float32, {(157248,)}),
    "greedy_accept": (torch.bfloat16, {(157248,)}),
    "whisper_features": (torch.int16, {(6400,)}),
    "conv2d": (torch.bfloat16, {(1, 480), (480, 480)}),
    # Exact form, after the convolutions, in the encoder MLP and in the projector.
    "gelu": (torch.bfloat16, {(480,), (5120,), (1280,)}),
    "layer_norm": (torch.bfloat16, {(1280,)}),
    "audio_attention": (torch.bfloat16, {(20, 64)}),
}

# The form of the released model where an operator has no strict kernel yet.
KERNELS: dict[str, str] = {
    **dict.fromkeys(OPERATORS, "pytorch-eager"),
    # PyTorch's lookup and the fold kernel for the gradient, ``dw_impl="fold"``.
    "embedding": f"{EMBEDDING_NORM_PROFILE}:torch:fold",
    # The weight product in FP32 and one rounding.
    "rms_norm": f"{K31_RMSNORM_PROFILE}:fp32_epilogue",
}

# PyTorch for ROCm may bring Triton under its own name.
PACKAGES = ("torch", "triton", "pytorch-triton-rocm", "transformers")


@dataclass(frozen=True)
class StrictProfile:
    """``layouts`` holds one layout for ``rollout`` and one for ``trainer``, which can differ."""

    profile_id: str
    platform: str
    versions: dict[str, str | None]
    layouts: dict[str, str]
    kernels: dict[str, str]


class StrictReadback(Readback):
    """Counts the calls of one process. Another platform, version or layout is rejected at once."""

    def __init__(
        self,
        profile: StrictProfile,
        side: str,
        layout: str,
        out_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if missing := OPERATORS.keys() ^ profile.kernels.keys():
            raise ValueError(f"{profile.profile_id} must name a kernel of each operator: {missing}")
        for name, approved, found in (
            ("platform", profile.platform, read_platform()),
            ("versions", profile.versions, versions(PACKAGES)),
            ("layout", profile.layouts.get(side), layout),
        ):
            if found != approved:
                raise ValueError(f"{side}: {name} is {found}, {profile.profile_id} has {approved}")
        super().__init__(
            side,
            requested=profile.kernels,
            header={"profile": asdict(profile), "extension": extension()},
            out_dir=out_dir,
        )

    def record_call(
        self, module: str, operator: str, kernel: str, dtype: torch.dtype, shape: tuple[int, ...]
    ) -> None:
        """Count a call, or raise if it is a fallback, another kernel or an unlisted case."""
        if operator not in OPERATORS:
            raise ValueError(f"{module}: {operator!r} is not an approved operator")
        approved, shapes = OPERATORS[operator]
        if kernel != self.requested[operator]:
            raise ValueError(
                f"{module}: {operator} ran {kernel!r}, approved {self.requested[operator]!r}"
            )
        if dtype != approved:
            raise ValueError(f"{module}: {operator} got {dtype}, approved {approved}")
        if shape not in shapes:
            raise ValueError(f"{module}: {operator} got shape {shape}, approved {shapes}")
        self.visit(operator, kernel, entry=module)


def check_runs(
    directory: str | os.PathLike[str], operators: Mapping[str, Collection[str]]
) -> dict[str, Any]:
    """Check the files of all processes and return their profile.

    ``operators`` names for each side what its run uses, such as no draft pass in the trainer.
    """
    records = load(directory)
    if sides := operators.keys() ^ {record["side"] for record in records}:
        raise ValueError(f"no readback, or an unexpected one, of {sorted(sides)}")
    for record in records:
        where = f"{record['side']} rank {record['rank']}"
        if record["profile"] != records[0]["profile"]:
            raise ValueError(f"{where} ran another profile than {records[0]['side']}")
        for name, state in record["ops"].items():
            approved = record["profile"]["kernels"][name]
            for module, counts in state["entries"].items():
                if counts.keys() != {approved}:
                    raise ValueError(f"{where}: {module} ran {name} on {sorted(counts)}")
        visited = {name for name, state in record["ops"].items() if state["entries"]}
        if missing := set(operators[record["side"]]) - visited:
            raise ValueError(f"{where} did not run {sorted(missing)}")
    return records[0]["profile"]
