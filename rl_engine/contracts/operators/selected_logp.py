# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 LM-head selected-token logp contract; see docs/contracts/selected_logp.md.

One numeric profile (``k31-selected-logp-v1``) for the trainer recompute and the rollout:

    z      = hidden @ W.T           BF16 operands, FP32 accumulator, never rounded to BF16
                                    (SM90 fused kernel: K in 32-wide slabs, ascending)
    z'     = z * fp32(1 / T)        per row, only when a temperature is given
    tiles  : 64 columns; splits: 64 fixed splits of V / 64 columns (2560 for K3.1)
    per (row, split): online fold over the split's tiles in ascending order
    per row: ascending fold over the 64 splits -> lse = M + log(S)
    logp   = min(z'_target - lse, 0)

The split decomposition depends on the vocabulary only. Under vocab-parallel TP each rank
computes the partials of the splits its shard covers, the partials are all-gathered
(transport only) and folded in global split order, so the bytes do not depend on the TP
degree or the batch.

The contract also records where a logp came from. The native Miles K3.1 recipe trains on
the rollout's logprobs (``--use-rollout-logprobs``); a strict train/rollout comparison must
compare an *independent* trainer recompute against the rollout, never a copy of it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch

SELECTED_LOGP_PROFILE = "k31-selected-logp-v1"
# Frozen reduction contract of the SM90 kernel this profile runs (see
# csrc/cuda/logprob/fused_linear_logp_sm90.cu); the K3.1 profile adds the TP split rule.
KERNEL_CONTRACT = "cuda-fused-linear-logp-sm90-contract-v1"

K31_CHECKPOINT = "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
SGLANG_REFERENCE = (
    "sgl-project/sglang@9e29fd260f8b:python/sglang/srt/layers/logits_processor.py, sampler.py"
)
MILES_REFERENCE = (
    "radixark/miles@e48b55133a96 (PR #4667):"
    "miles/backends/training_utils/loss/hub/score_centering/selected_log_probs.py"
)
K31_TEXT_PREFIX = "language_model."

TILE_WIDTH = 64  # vocab columns per tile (BN of the kernel)
NUM_SPLITS = 64  # N_SPLIT_CONTRACT of the kernel
HIDDEN_SLAB = 32  # K slab of the kernel (BK)
BACKWARD_ROW_CHUNK = 256  # rows per backward GEMM; every chunk is padded to this size

# Config keys that would scale or cap the logits. K3.1 has none; SGLang reads
# ``logit_scale`` with default 1.0 and the LogitsProcessor applies
# ``final_logit_softcapping`` when set.
_LOGIT_TRANSFORM_KEYS = ("logit_scale", "final_logit_softcapping", "logit_softcapping")


def k31_pinned_config() -> dict:
    """A fresh copy of the ``config.json`` fields of ``K31_CHECKPOINT`` that item 26 reads."""
    return {
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
        "ignore_index": -100,
        "pad_token_id": 163839,
        "text_config": {
            "dtype": "bfloat16",
            "hidden_size": 7168,
            "vocab_size": 163840,
            "pad_token_id": 163839,
            "tie_word_embeddings": False,
        },
    }


class SelectedLogpContractError(ValueError):
    """The request does not match the qualified K3.1 selected-logp contract."""


class LogpSource(str, Enum):
    """Where a selected-token logp came from."""

    INDEPENDENT_RECOMPUTE = "independent_recompute"
    ROLLOUT_REUSED = "rollout_reused"


class LogpRole(str, Enum):
    TRAIN = "train"
    ROLLOUT = "rollout"


@dataclass(frozen=True)
class K31SelectedLogpContract:
    """Selected-token logp over the K3.1 LM head, built from the pinned config."""

    hidden_size: int
    vocab_size: int
    ignore_index: int
    pad_token_id: int
    lm_head_key: str = K31_TEXT_PREFIX + "lm_head.weight"
    profile: str = SELECTED_LOGP_PROFILE
    kernel_contract: str = KERNEL_CONTRACT
    weight_dtype: torch.dtype = torch.bfloat16
    tile_width: int = TILE_WIDTH
    num_splits: int = NUM_SPLITS
    backward_row_chunk: int = BACKWARD_ROW_CHUNK

    def __post_init__(self) -> None:
        for name in ("hidden_size", "vocab_size", "pad_token_id"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise SelectedLogpContractError(f"{name} must be a positive integer, got {value!r}")
        if self.hidden_size % HIDDEN_SLAB:
            raise SelectedLogpContractError(
                f"hidden_size={self.hidden_size} is not a multiple of the {HIDDEN_SLAB}-wide slab"
            )
        if self.vocab_size % (self.num_splits * self.tile_width):
            raise SelectedLogpContractError(
                f"vocab_size={self.vocab_size} does not split into {self.num_splits} splits of "
                f"whole {self.tile_width}-column tiles"
            )
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise SelectedLogpContractError("pad_token_id must be a vocabulary id")
        if 0 <= self.ignore_index < self.vocab_size:
            raise SelectedLogpContractError(
                f"ignore_index={self.ignore_index} collides with the vocabulary"
            )

    @property
    def split_width(self) -> int:
        return self.vocab_size // self.num_splits

    @property
    def tiles_per_split(self) -> int:
        return self.split_width // self.tile_width

    @property
    def supported_tp_sizes(self) -> tuple[int, ...]:
        """TP degrees whose vocab shards are whole splits (shard = splits_per_rank splits)."""
        return tuple(tp for tp in range(1, self.num_splits + 1) if self.num_splits % tp == 0)

    def splits_per_rank(self, tp_size: int) -> int:
        if tp_size not in self.supported_tp_sizes:
            raise SelectedLogpContractError(
                f"TP={tp_size} does not shard the {self.num_splits} vocab splits evenly; "
                f"supported: {self.supported_tp_sizes}"
            )
        return self.num_splits // tp_size

    def shard_bounds(self, tp_size: int, tp_rank: int) -> tuple[int, int]:
        """Half-open global vocab range of ``tp_rank`` (Megatron's even vocab split)."""
        self.splits_per_rank(tp_size)
        if isinstance(tp_rank, bool) or not isinstance(tp_rank, int) or not 0 <= tp_rank < tp_size:
            raise SelectedLogpContractError(f"tp_rank={tp_rank!r} outside [0, {tp_size})")
        width = self.vocab_size // tp_size
        return tp_rank * width, (tp_rank + 1) * width

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "kernel_contract": self.kernel_contract,
            "checkpoint": K31_CHECKPOINT,
            "lm_head_key": self.lm_head_key,
            "shape": [self.vocab_size, self.hidden_size],
            "weight_dtype": "bf16",
            "logits_dtype": "fp32",
            "tile_width": self.tile_width,
            "num_splits": self.num_splits,
            "split_width": self.split_width,
            "supported_tp_sizes": list(self.supported_tp_sizes),
            "temperature": "z * fp32(1/T) per row, before the softmax statistics",
            "output": "logp = min(z_t - lse, 0) and lse, fp32",
            "ignore_index": self.ignore_index,
            "pad_token_id": self.pad_token_id,
            "forward_determinism": "batch- and TP-invariant (cross_tp_bitwise)",
            "backward": (
                f"dz = bf16(g * (onehot - p) [* 1/T]); dh = bf16(dz @ W) over "
                f"{self.backward_row_chunk}-row padded chunks; TP partials summed in rank order"
            ),
            "backward_determinism": "batch-invariant per TP degree (fixed_topology)",
        }


def _int(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SelectedLogpContractError(f"config.{key} must be an integer, got {value!r}")
    return value


def kimi_k31_selected_logp_contract(config: Mapping[str, Any]) -> K31SelectedLogpContract:
    """Build the contract from a K3.1 ``config.json``; fail closed on anything unqualified."""

    if not isinstance(config, Mapping):
        raise SelectedLogpContractError("config must be a mapping")
    text = config.get("text_config", config)
    if not isinstance(text, Mapping):
        raise SelectedLogpContractError("config.text_config must be a mapping")
    for scope in (config, text):
        if scope.get("tie_word_embeddings", False) is not False:
            raise SelectedLogpContractError(
                "tied embeddings are unqualified: K3.1 has an independent lm_head"
            )
        for key in _LOGIT_TRANSFORM_KEYS:
            value = scope.get(key)
            if value is None:
                continue
            if key == "logit_scale" and not isinstance(value, bool) and value == 1:
                continue
            raise SelectedLogpContractError(f"config.{key}={value!r} is not qualified")
    for scope in (config, text):
        dtype = scope.get("dtype", scope.get("torch_dtype"))
        if dtype is not None and dtype != "bfloat16":
            raise SelectedLogpContractError(f"dtype {dtype!r} is not qualified (bfloat16 only)")
    ignore_index = config.get("ignore_index", -100)
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise SelectedLogpContractError(
            f"config.ignore_index must be an integer, got {ignore_index!r}"
        )
    pad = text.get("pad_token_id", config.get("pad_token_id"))
    if isinstance(pad, bool) or not isinstance(pad, int):
        raise SelectedLogpContractError(f"pad_token_id must be an integer, got {pad!r}")
    return K31SelectedLogpContract(
        hidden_size=_int(text, "hidden_size"),
        vocab_size=_int(text, "vocab_size"),
        ignore_index=ignore_index,
        pad_token_id=pad,
    )


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Digest of a tensor's bytes, shape and dtype (for provenance records)."""
    t = tensor.detach().contiguous().cpu()
    h = hashlib.sha256()
    h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


@dataclass(frozen=True)
class SelectedLogpRecord:
    """Provenance of one selected-logp tensor."""

    role: LogpRole
    source: LogpSource
    profile: str
    policy_version: int
    token_ids_sha256: str
    logp_sha256: str
    num_tokens: int
    tp_size: int = 1

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "role", LogpRole(self.role))
            object.__setattr__(self, "source", LogpSource(self.source))
        except ValueError as exc:
            raise SelectedLogpContractError(str(exc)) from exc
        for name in ("policy_version", "num_tokens", "tp_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SelectedLogpContractError(f"{name} must be a non-negative integer")
        if self.role is LogpRole.ROLLOUT and self.source is not LogpSource.INDEPENDENT_RECOMPUTE:
            raise SelectedLogpContractError("a rollout logp is computed by the rollout itself")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "source": self.source.value,
            "profile": self.profile,
            "policy_version": self.policy_version,
            "token_ids_sha256": self.token_ids_sha256,
            "logp_sha256": self.logp_sha256,
            "num_tokens": self.num_tokens,
            "tp_size": self.tp_size,
        }


def selected_logp_record(
    logp: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    role: LogpRole | str,
    source: LogpSource | str,
    policy_version: int,
    profile: str = SELECTED_LOGP_PROFILE,
    tp_size: int = 1,
) -> SelectedLogpRecord:
    if logp.shape != token_ids.shape:
        raise SelectedLogpContractError(
            f"logp {tuple(logp.shape)} and token ids {tuple(token_ids.shape)} differ in shape"
        )
    return SelectedLogpRecord(
        role=role,
        source=source,
        profile=profile,
        policy_version=policy_version,
        token_ids_sha256=tensor_sha256(token_ids.to(torch.int64)),
        logp_sha256=tensor_sha256(logp),
        num_tokens=int(token_ids.numel()),
        tp_size=tp_size,
    )


def check_strict_comparison(train: SelectedLogpRecord, rollout: SelectedLogpRecord) -> None:
    """Fail closed unless ``train`` is an independent K3.1 recompute of ``rollout``'s tokens."""

    if train.role is not LogpRole.TRAIN or rollout.role is not LogpRole.ROLLOUT:
        raise SelectedLogpContractError("compare one train record against one rollout record")
    if train.source is not LogpSource.INDEPENDENT_RECOMPUTE:
        raise SelectedLogpContractError(
            "the train logp is the rollout's logp reused, not an independent recompute; "
            "a consistency claim needs the trainer to recompute it"
        )
    for record in (train, rollout):
        if record.profile != SELECTED_LOGP_PROFILE:
            raise SelectedLogpContractError(
                f"{record.role.value} logp used profile {record.profile!r}, "
                f"not {SELECTED_LOGP_PROFILE!r}"
            )
    if train.policy_version != rollout.policy_version:
        raise SelectedLogpContractError(
            f"policy versions differ: train {train.policy_version}, "
            f"rollout {rollout.policy_version}"
        )
    if (train.token_ids_sha256, train.num_tokens) != (rollout.token_ids_sha256, rollout.num_tokens):
        raise SelectedLogpContractError("train and rollout scored different token ids")


def miles_train_logp_source(args: Mapping[str, Any]) -> LogpSource:
    """Source of the logp a Miles run trains on.

    ``--use-rollout-logprobs`` (the native K3.1 recipe) trains on the rollout's logp.
    """

    if "use_rollout_logprobs" not in args:
        raise SelectedLogpContractError("use_rollout_logprobs is not recorded in the Miles args")
    value = args["use_rollout_logprobs"]
    if not isinstance(value, bool):
        raise SelectedLogpContractError(f"use_rollout_logprobs must be a bool, got {value!r}")
    return LogpSource.ROLLOUT_REUSED if value else LogpSource.INDEPENDENT_RECOMPUTE


__all__ = [
    "BACKWARD_ROW_CHUNK",
    "K31SelectedLogpContract",
    "LogpRole",
    "LogpSource",
    "NUM_SPLITS",
    "SELECTED_LOGP_PROFILE",
    "SelectedLogpContractError",
    "SelectedLogpRecord",
    "TILE_WIDTH",
    "check_strict_comparison",
    "k31_pinned_config",
    "kimi_k31_selected_logp_contract",
    "miles_train_logp_source",
    "selected_logp_record",
    "tensor_sha256",
]
