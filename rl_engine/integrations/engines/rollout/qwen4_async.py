# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Capture the generating policy of each Qwen4 response token before partial rollouts merge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.qwen4_async_trainer import active_mask


def _tokens(values: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray, memoryview)):
        raise ContractResolveError("expected a sequence of token IDs")
    ids = tuple(values)
    if any(type(token) is not int or token < 0 for token in ids):
        raise ContractResolveError("token IDs must be non-negative integers")
    return ids


class ResponseTrace:
    """One trajectory. Record only newly generated tokens, in generation order."""

    def __init__(self, sample_id: str):
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ContractResolveError("expected a non-empty sample_id")
        self._sample_id = sample_id
        self._ids: list[int] = []
        self._versions: list[int] = []
        self._resume_offsets: list[int] = []

    def record_chunk(self, token_ids: Sequence[int], *, policy_version: int | None) -> None:
        """Snapshot one decode attempt under a single observed weight version."""
        ids = _tokens(token_ids)
        if not ids:  # An aborted attempt can emit nothing.
            return
        if type(policy_version) is not int or policy_version < 0:
            raise ContractResolveError(f"{self._sample_id}: missing or invalid policy_version")
        self._ids.extend(ids)
        self._versions.extend([policy_version] * len(ids))

    def record_verl_output(self, output: Any) -> None:
        """Observe the raw RPC reply before LLMServerClient adds min/max fields."""
        fields = getattr(output, "extra_fields", None)
        if not isinstance(fields, Mapping):
            raise ContractResolveError("expected TokenOutput.extra_fields")
        if "min_global_steps" in fields or "max_global_steps" in fields:
            raise ContractResolveError("merged output cannot identify per-token policy versions")
        self.record_chunk(
            getattr(output, "token_ids", None), policy_version=fields.get("global_steps")
        )

    def record_resume(self, new_tokens: int) -> None:
        """Mark the first active token appended to a nonempty prefix in this generate call."""
        if type(new_tokens) is not int or not 0 < new_tokens < len(self._ids):
            raise ContractResolveError("resume requires a retained prefix and new tokens")
        offset = len(self._ids) - new_tokens
        if self._resume_offsets and offset <= self._resume_offsets[-1]:
            raise ContractResolveError("resume offsets must increase")
        self._resume_offsets.append(offset)

    @property
    def resume_offsets(self) -> list[int]:
        """Zero-based positions in generated tokens, excluding observations and padding."""
        return self._resume_offsets.copy()

    def to_sample(
        self, response_ids: Sequence[int], response_mask: Sequence[bool | int]
    ) -> dict[str, Any]:
        """Align to the retained response, including tool observations and padding."""
        ids = _tokens(response_ids)
        mask = active_mask(response_mask)
        if len(ids) != len(mask):
            raise ContractResolveError("response IDs and mask must have the same length")
        versions: list[int | None] = []
        cursor = 0
        for pos, (token, active) in enumerate(zip(ids, mask, strict=True)):
            if not active:
                versions.append(None)
                continue
            if cursor >= len(self._ids) or self._ids[cursor] != token:
                raise ContractResolveError(f"{self._sample_id}: token mismatch at position {pos}")
            versions.append(self._versions[cursor])
            cursor += 1
        if not cursor or cursor != len(self._ids):
            raise ContractResolveError(
                f"{self._sample_id}: {cursor} active tokens for {len(self._ids)} generated tokens"
            )
        return {
            "sample_id": self._sample_id,
            "token_policy_versions": versions,
            "active_mask": list(mask),
        }
