# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Runtime trace recorder for Kimi-K3.1-Pro (RFC #924 item 06).

Records per-layer, per-token operator boundary provenance for both training and
rollout paths, keeping row hashes on CUDA until host access or export. Only the
scalar digest is read eagerly. Strict mode fails closed on silent fallback
or stale K3 architecture schedules.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Sequence

import torch

from rl_engine.moe.trace import ExpertTrace
from rl_engine.ops.validation.k31_row_fingerprint import k31_row_fingerprint, tensor_digest_64
from rl_engine.runtime.k31_trace.schema import (
    K31_INDEX_TOPK,
    K31_MODEL_ID,
    K31_NUM_EXPERTS_PER_TOK,
    K31_NUM_ROUTED_EXPERTS,
    VALID_OP_GROUPS,
    VALID_ROLES,
    CacheProvenance,
    FallbackProvenance,
    K31TraceEnvelope,
    K31TraceError,
    OperatorTraceEvent,
    QuantProvenance,
    RoutingProvenance,
    default_k31_layer_schedule,
    validate_k31_layer_schedule,
)
from rl_engine.runtime.provenance.identity import stable_operator_path


def _dtype_str(t: torch.Tensor) -> str:
    return str(t.dtype).removeprefix("torch.")


class _DeferredRows(Sequence[int]):
    """Keep row hashes on device until serialization, CPU comparison or release."""

    def __init__(self, rows: torch.Tensor) -> None:
        self.device_rows: torch.Tensor | None = rows
        self._host: tuple[int, ...] = ()

    def release(self) -> None:
        if self.device_rows is not None:
            self._host = tuple(self.device_rows.tolist())
            self.device_rows = None

    def __len__(self) -> int:
        return self.device_rows.numel() if self.device_rows is not None else len(self._host)

    def __getitem__(self, index: Any) -> Any:
        self.release()
        return self._host[index]


def _tensor_row_hashes(
    t: torch.Tensor,
    *,
    per_token: bool,
    allow_fallback: bool,
) -> tuple[str, Sequence[int]]:
    digest = tensor_digest_64(t, allow_fallback=allow_fallback)
    if not per_token or t.dim() < 1 or t.size(0) == 0:
        return digest, ()
    row_fp = k31_row_fingerprint(t, allow_fallback=allow_fallback)
    return digest, _DeferredRows(row_fp) if row_fp.is_cuda else tuple(row_fp.tolist())


class K31OperatorTracer:
    """Per-layer / per-token runtime trace collector for Kimi-K3.1-Pro."""

    def __init__(
        self,
        *,
        role: Literal["train", "rollout"],
        policy_version: str = "v0",
        model_id: str = K31_MODEL_ID,
        platform: str = "cuda",
        strict_mode: bool = True,
        per_token: bool = True,
        require_cuda_fingerprint: bool = False,
        layer_schedule: Sequence[str] | None = None,
        allow_reduced_fixture: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if role not in VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(VALID_ROLES)}, got {role!r}")
        sched = (
            default_k31_layer_schedule()
            if layer_schedule is None
            else validate_k31_layer_schedule(
                layer_schedule,
                allow_reduced_fixture=allow_reduced_fixture,
            )
        )
        self.strict_mode = strict_mode
        self.per_token = per_token
        self.allow_fp_fallback = not (strict_mode or require_cuda_fingerprint)
        self.envelope = K31TraceEnvelope(
            role=role,
            policy_version=policy_version,
            model_id=model_id,
            platform=platform,
            strict_mode=strict_mode,
            layer_schedule=sched,
            metadata=dict(metadata or {}),
        )

    def __enter__(self) -> "K31OperatorTracer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def _resolve_layer_kind(self, layer_idx: int) -> str:
        if layer_idx == -1:
            return "global"
        if layer_idx < 0 or layer_idx >= len(self.envelope.layer_schedule):
            raise K31TraceError(
                f"layer_idx={layer_idx} out of range for schedule of length "
                f"{len(self.envelope.layer_schedule)}"
            )
        return self.envelope.layer_schedule[layer_idx]

    def record(
        self,
        *,
        layer_idx: int,
        op_group: str,
        op_name: str,
        tensor: torch.Tensor,
        impl_id: str,
        numeric_profile: str,
        split_order: str = "canonical",
        requested_impl: str | None = None,
        fallback_reason: str = "",
        quant: QuantProvenance | None = None,
        cache: CacheProvenance | None = None,
        routing: RoutingProvenance | None = None,
        operator_obj: Any | None = None,
        per_token: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> OperatorTraceEvent:
        """Record one operator boundary with full numerical and provenance metadata."""
        if op_group not in VALID_OP_GROUPS:
            raise K31TraceError(
                f"Unknown op_group {op_group!r}; valid #872 groups: {sorted(VALID_OP_GROUPS)}"
            )
        layer_kind = self._resolve_layer_kind(layer_idx)
        req = impl_id if requested_impl is None else requested_impl
        fb = FallbackProvenance(
            requested_impl=req,
            actual_impl=impl_id,
            fallback_occurred=(req != impl_id) or bool(fallback_reason),
            fallback_reason=fallback_reason,
            strict_mode=self.strict_mode,
        )
        fb.validate()

        use_per_token = self.per_token if per_token is None else per_token
        digest, row_hashes = _tensor_row_hashes(
            tensor,
            per_token=use_per_token,
            allow_fallback=self.allow_fp_fallback,
        )
        if routing is not None:
            if routing.selection_kind == "moe_top16" and not routing.weights_digest:
                routing = replace(routing, weights_digest=digest)
            elif routing.selection_kind == "dsa_top2048" and not routing.indices_digest:
                routing = replace(routing, indices_digest=digest, per_token_indices_hash=row_hashes)
        meta_extra = dict(extra or {})
        if operator_obj is not None:
            meta_extra.setdefault("stable_operator_path", stable_operator_path(operator_obj))

        seq_idx = len(self.envelope.events)
        event = OperatorTraceEvent(
            seq_idx=seq_idx,
            layer_idx=layer_idx,
            layer_kind=layer_kind,
            op_group=op_group,
            op_name=op_name,
            role=self.envelope.role,
            impl_id=impl_id,
            numeric_profile=numeric_profile,
            dtype=_dtype_str(tensor),
            shape=tuple(int(s) for s in tensor.shape),
            split_order=split_order,
            tensor_digest=digest,
            row_fingerprints=row_hashes,
            quant=quant or QuantProvenance(),
            cache=cache or CacheProvenance(),
            routing=routing or RoutingProvenance(),
            fallback=fb,
            extra=meta_extra,
        )
        self.envelope.events.append(event)
        return event

    def record_moe_routing(
        self,
        *,
        layer_idx: int,
        expert_ids: torch.Tensor,
        expert_weights: torch.Tensor,
        impl_id: str,
        numeric_profile: str = "k31-router-top16-v1",
        requested_impl: str | None = None,
        fallback_reason: str = "",
        replay_mode: str = "none",
        tie_break_order: str = "score_desc_id_asc",
        top_k: int = K31_NUM_EXPERTS_PER_TOK,
        num_experts: int = K31_NUM_ROUTED_EXPERTS,
    ) -> OperatorTraceEvent:
        """Record K3.1 MoE top-16 / 896-expert selection provenance."""
        ids_digest, ids_rows = _tensor_row_hashes(
            expert_ids,
            per_token=self.per_token,
            allow_fallback=self.allow_fp_fallback,
        )
        routing = RoutingProvenance(
            selection_kind="moe_top16",
            top_k=top_k,
            universe_size=num_experts,
            tie_break_order=tie_break_order,
            replay_mode=replay_mode,
            indices_digest=ids_digest,
            per_token_indices_hash=ids_rows,
        )
        return self.record(
            layer_idx=layer_idx,
            op_group="router",
            op_name="moe_router_top16",
            tensor=expert_weights,
            impl_id=impl_id,
            numeric_profile=numeric_profile,
            split_order="fixed_expert_id_asc",
            requested_impl=requested_impl,
            fallback_reason=fallback_reason,
            routing=routing,
        )

    def record_dsa_topk(
        self,
        *,
        layer_idx: int,
        selected_indices: torch.Tensor,
        selected_scores: torch.Tensor | None = None,
        impl_id: str,
        numeric_profile: str = "k31-dsa-topk-2048-v1",
        requested_impl: str | None = None,
        fallback_reason: str = "",
        cache: CacheProvenance | None = None,
        universe_size: int = 0,
        top_k: int = K31_INDEX_TOPK,
        tie_break_order: str = "score_desc_id_asc",
    ) -> OperatorTraceEvent:
        """Record Gated DSA top-2048 index selection and cache provenance."""
        w_digest = (
            ""
            if selected_scores is None
            else tensor_digest_64(selected_scores, allow_fallback=self.allow_fp_fallback)
        )
        routing = RoutingProvenance(
            selection_kind="dsa_top2048",
            top_k=top_k,
            universe_size=universe_size,
            tie_break_order=tie_break_order,
            replay_mode="none",
            weights_digest=w_digest,
        )
        return self.record(
            layer_idx=layer_idx,
            op_group="indexer_topk",
            op_name="dsa_topk_2048",
            tensor=selected_indices,
            impl_id=impl_id,
            numeric_profile=numeric_profile,
            split_order="stable_radix_desc_id_asc",
            requested_impl=requested_impl,
            fallback_reason=fallback_reason,
            cache=cache,
            routing=routing,
        )

    def device_row_hashes(self, seq_idx: int) -> torch.Tensor | None:
        """Return cached on-device int64 row fingerprints for ``seq_idx``, if any."""
        if not 0 <= seq_idx < len(self.envelope.events):
            return None
        rows = self.envelope.events[seq_idx].row_fingerprints
        return rows.device_rows if isinstance(rows, _DeferredRows) else None

    def release_device_hashes(self) -> None:
        """Offload retained row hashes to host without losing token-level attribution."""
        for event in self.envelope.events:
            for rows in (event.row_fingerprints, event.routing.per_token_indices_hash):
                if isinstance(rows, _DeferredRows):
                    rows.release()

    def to_expert_trace(self, numeric_profile: str = "k31-operator-trace-v1") -> ExpertTrace:
        """Bridge to the existing P5 :class:`rl_engine.moe.trace.ExpertTrace` format."""
        from rl_engine.moe.trace import BoundaryRecord

        et = ExpertTrace(numeric_profile=numeric_profile)
        et.note("role", self.envelope.role)
        et.note("policy_version", self.envelope.policy_version)
        et.note("model_id", self.envelope.model_id)
        for ev in self.envelope.events:
            name = f"L{ev.layer_idx:02d}.{ev.op_group}.{ev.op_name}"
            et.records.append(
                BoundaryRecord(
                    name=name,
                    dtype=ev.dtype,
                    shape=ev.shape,
                    sha256=ev.tensor_digest,
                )
            )
        return et

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.envelope.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(
        cls, path: str | Path, *, allow_reduced_fixture: bool = False
    ) -> K31TraceEnvelope:
        return K31TraceEnvelope.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8")),
            allow_reduced_fixture=allow_reduced_fixture,
        )
