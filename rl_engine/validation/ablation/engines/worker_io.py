# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pure subprocess worker I/O, batch contract preflight, and readback helpers."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from rl_engine.validation.ablation._common import (
    BATCH_TENSOR_KEYS,
    freeze_json_value,
    parse_score_dtype,
    read_json_object,
    score_dtype_name,
)
from rl_engine.validation.ablation.dumper import verify_checkpoint_weights
from rl_engine.validation.ablation.fixed_input import (
    FixedInputManifest,
    fixed_input_manifest_from_dict,
)
from rl_engine.validation.ablation.selection import (
    GroupSelection,
    group_selection_from_dict,
    selection_from_environment,
)
from rl_engine.validation.cross_config.schema import CanonicalScoringBatch

__all__ = [
    "SequenceSlice",
    "WorkerInputs",
    "build_base_worker_parser",
    "extract_sequence_slices",
    "load_worker_inputs",
    "observe_worker_environment",
    "parse_score_dtype",
    "persist_integration_readback",
    "reverify_checkpoint_weights",
    "save_worker_output",
    "score_dtype_name",
    "validate_worker_batch_contract",
]

_REQUIRED_BATCH_TENSORS = tuple(key for key in BATCH_TENSOR_KEYS if key != "position_ids")


@dataclass(frozen=True)
class SequenceSlice:
    """Unpadded prefix of one batch row ready for causal scoring."""

    batch_index: int
    valid_length: int
    input_ids: torch.Tensor
    selected_token_ids: torch.Tensor
    active_mask: torch.Tensor
    position_ids: torch.Tensor


@dataclass(frozen=True)
class WorkerInputs:
    """Loaded fixed-input request, canonical batch, and output coordinates."""

    manifest: FixedInputManifest
    batch: CanonicalScoringBatch
    request_payload: Mapping[str, Any]
    output_path: Path
    readback_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_payload", freeze_json_value(self.request_payload))
        object.__setattr__(self, "output_path", Path(self.output_path))
        object.__setattr__(self, "readback_dir", Path(self.readback_dir))

    @property
    def selection(self) -> GroupSelection:
        return group_selection_from_dict(self.request_payload["selection"])

    @property
    def side(self) -> str:
        return str(self.request_payload.get("side", ""))


def build_base_worker_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--request", required=True, help="Path to worker_request.json")
    parser.add_argument("--batch", required=False, default=None, help="Path to worker_batch.pt")
    parser.add_argument("--output", required=False, default=None, help="Path to worker_output.pt")
    return parser


def _resolve_path_arg(
    explicit: Optional[str | Path],
    payload: Mapping[str, Any],
    key: str,
) -> Path:
    raw = explicit if explicit is not None else payload.get(key)
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise ValueError(f"worker request is missing {key!r}")
    return Path(raw)


def load_worker_inputs(
    request_path: str | Path,
    *,
    batch_path: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
) -> WorkerInputs:
    """Load and validate worker request, canonical batch, and output coordinates."""

    request_payload = read_json_object(Path(request_path), error_cls=ValueError)
    manifest = fixed_input_manifest_from_dict(request_payload["manifest"])
    group_selection_from_dict(request_payload["selection"])

    resolved_batch_path = _resolve_path_arg(batch_path, request_payload, "batch_path")
    resolved_output_path = _resolve_path_arg(output_path, request_payload, "output_path")
    raw_readback = request_payload.get("readback_dir") or os.environ.get(
        "RL_KERNEL_READBACK_DIR", ""
    )
    if not isinstance(raw_readback, (str, Path)) or not str(raw_readback).strip():
        raise ValueError("worker request is missing readback_dir")
    readback_dir = Path(raw_readback)

    raw_tensors = torch.load(resolved_batch_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_tensors, Mapping):
        raise ValueError(f"worker batch must be a mapping of tensors: {resolved_batch_path}")
    tensors = {str(key): value for key, value in raw_tensors.items()}
    missing = [key for key in _REQUIRED_BATCH_TENSORS if key not in tensors]
    if missing:
        raise ValueError(f"worker batch is missing required tensors: {missing}")

    batch = CanonicalScoringBatch.from_tensor_dict(manifest.identity, tensors)
    return WorkerInputs(
        manifest=manifest,
        batch=batch,
        request_payload=request_payload,
        output_path=resolved_output_path,
        readback_dir=readback_dir,
    )


def validate_worker_batch_contract(
    batch: CanonicalScoringBatch,
    *,
    require_contiguous_zero_positions: bool = False,
    require_causal_shift: bool = False,
) -> None:
    """Validate worker-side batch masks, positions, and causal shift invariants."""

    if batch.input_ids.ndim != 2 or batch.input_ids.shape[0] < 1:
        raise ValueError(
            f"batch.input_ids must be non-empty 2-D [B, S], got {tuple(batch.input_ids.shape)}"
        )
    active_mask = batch.active_mask.bool()
    attention_mask = batch.attention_mask.bool()
    if bool((active_mask & ~attention_mask).any().item()):
        raise ValueError("active_mask cannot contain True positions where attention_mask is False")
    if not bool(active_mask.any().item()):
        raise ValueError("batch must contain at least one active token")

    batch_size, seq_len = batch.input_ids.shape
    for idx in range(batch_size):
        row_attn = attention_mask[idx]
        valid_len = int(row_attn.sum().item())
        if valid_len == 0:
            # Fail closed on all-padding rows so validation and
            # extract_sequence_slices agree on the same batch contract.
            raise ValueError(
                f"sample {idx} has zero valid tokens in attention_mask "
                "(all-padding rows are rejected)"
            )
        if not bool(row_attn[:valid_len].all().item()) or (
            valid_len < seq_len and bool(row_attn[valid_len:].any().item())
        ):
            raise ValueError(
                f"sample {idx} attention_mask must be a contiguous leading prefix 1..1, 0..0"
            )
        if require_contiguous_zero_positions:
            if batch.position_ids is None:
                raise ValueError(
                    f"sample {idx} requires position_ids for contiguous 0..L-1 verification"
                )
            expected_positions = torch.arange(
                valid_len,
                dtype=batch.position_ids.dtype,
                device=batch.position_ids.device,
            )
            if not torch.equal(batch.position_ids[idx, :valid_len], expected_positions):
                raise ValueError(
                    f"sample {idx} position_ids[:{valid_len}] must equal 0..{valid_len - 1}"
                )
        if require_causal_shift and valid_len > 1:
            if not torch.equal(
                batch.selected_token_ids[idx, : valid_len - 1],
                batch.input_ids[idx, 1:valid_len],
            ):
                raise ValueError(
                    f"sample {idx} violates causal next-token shift "
                    "(selected_token_ids[i] != input_ids[i + 1])"
                )


def extract_sequence_slices(
    batch_or_tensors: CanonicalScoringBatch | Mapping[str, torch.Tensor],
) -> list[SequenceSlice]:
    tensors = (
        batch_or_tensors.to_tensor_dict()
        if isinstance(batch_or_tensors, CanonicalScoringBatch)
        else batch_or_tensors
    )
    input_ids = tensors["input_ids"]
    selected_token_ids = tensors["selected_token_ids"]
    active_mask = tensors["active_mask"]
    attention_mask = tensors["attention_mask"].to(dtype=torch.bool)
    position_ids = tensors.get("position_ids")

    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2-D [B, S], got {tuple(input_ids.shape)}")
    expected_shape = input_ids.shape
    for name in ("selected_token_ids", "active_mask", "attention_mask"):
        if tensors[name].shape != expected_shape:
            raise ValueError(
                f"{name} shape {tuple(tensors[name].shape)} does not match {tuple(expected_shape)}"
            )
    if position_ids is not None and position_ids.shape != expected_shape:
        raise ValueError(
            f"position_ids shape {tuple(position_ids.shape)} does not match {tuple(expected_shape)}"
        )

    batch_size, seq_len = expected_shape
    slices: list[SequenceSlice] = []
    for idx in range(batch_size):
        row_mask = attention_mask[idx]
        valid_len = int(row_mask.sum().item())
        if valid_len <= 0:
            raise ValueError(f"sample {idx} has zero valid tokens in attention_mask")
        if not bool(row_mask[:valid_len].all().item()) or (
            valid_len < seq_len and bool(row_mask[valid_len:].any().item())
        ):
            raise ValueError(f"sample {idx} attention_mask must be a contiguous leading prefix")
        row_pos = (
            position_ids[idx, :valid_len]
            if position_ids is not None
            else torch.arange(valid_len, dtype=torch.long)
        )
        slices.append(
            SequenceSlice(
                batch_index=idx,
                valid_length=valid_len,
                input_ids=input_ids[idx, :valid_len],
                selected_token_ids=selected_token_ids[idx, :valid_len],
                active_mask=active_mask[idx, :valid_len].to(dtype=torch.bool),
                position_ids=row_pos,
            )
        )
    return slices


def persist_integration_readback(integration: Any) -> bool:
    """Persist runtime readback via public API first, falling back to private hook."""

    if integration is None:
        return False
    for method_name in ("persist_readback", "flush_readback", "_persist_readback"):
        hook = getattr(integration, method_name, None)
        if callable(hook):
            hook()
            return True
    return False


def observe_worker_environment(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Reconstruct the selection actually observed inside the worker environment."""

    source = os.environ if env is None else env
    selection = selection_from_environment(source)
    env_keys_present = sorted(
        key
        for key in source
        if key.startswith(("RL_KERNEL_", "VIME_RL_KERNEL_"))
        and key != "RL_KERNEL_ABLATION_RUN_TOKEN"
    )
    return {
        "selection": selection.to_dict(),
        "env_keys_present": env_keys_present,
    }


def reverify_checkpoint_weights(
    manifest: FixedInputManifest,
    pre_verification: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-verify checkpoint weights after model loading and fail closed on drift."""

    post_verification = verify_checkpoint_weights(manifest)
    if post_verification.get("checkpoint_digest") != pre_verification.get(
        "checkpoint_digest"
    ) or post_verification.get("files") != pre_verification.get("files"):
        raise RuntimeError("checkpoint weights changed on disk during model loading")
    return {
        "verified": True,
        "digest_mode": str(post_verification["digest_mode"]),
        "resolved_checkpoint_path": str(post_verification["checkpoint_path"]),
        "checkpoint_digest": str(post_verification["checkpoint_digest"]),
        "num_files": len(post_verification.get("files", ())),
    }


def save_worker_output(
    output_path: str | Path,
    *,
    selected_logprobs: torch.Tensor,
    active_mask: torch.Tensor,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    torch.save(
        {
            "selected_logprobs": selected_logprobs.detach().cpu(),
            "active_mask": active_mask.detach().cpu().to(dtype=torch.bool),
            "metadata": dict(metadata or {}),
        },
        tmp_path,
    )
    tmp_path.replace(target)
