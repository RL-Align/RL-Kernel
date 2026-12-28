# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 Miles runtime mode switch (Off/Native, Audit, Strict) & independent
selected-token logp comparator (RFC #924 item 42).

Integrates directly with `rl_engine.runtime.policy.RLKernelMode` to provide:
  - Opt-in Off/Native, Audit, and Strict modes with structured provenance
  - Zero-regression passthrough for existing non-Kimi-K3.1 model paths
  - Fail-closed rejection of aliased/reused rollout logp pointers when independent
    recomputation is required
  - Single-pass batch-invariant GPU selected-token logp recompute & drift audit
"""

from __future__ import annotations

import os
import struct
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator

import torch

from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode

MILES_MODE_SWITCH_SCHEMA_VERSION = "rlkernel.k31.miles_mode_switch.v1"
K31_VOCAB_SIZE = 163840

K31_MODEL_IDENTIFIERS = frozenset(
    {
        "kimi_k31",
        "kimi-k3.1",
        "kimi-k3.1-pro",
        "moonshotai/kimi-k3.1-pro",
        "kimi_k3",
    }
)


class MilesModeSwitchError(ValueError):
    """Fail-closed exception for strict Miles K3.1 mode violations."""


class MilesK31Mode(str, Enum):
    OFF = "off"
    AUDIT = "audit"
    STRICT = "strict"


def _bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0])


def _load_c_ext():
    from rl_engine import _C

    return _C


def has_cuda_kernels() -> bool:
    try:
        ext = _load_c_ext()
        return (
            torch.cuda.is_available()
            and hasattr(ext, "k31_miles_independent_selected_logp")
            and hasattr(ext, "k31_miles_logp_audit_compare")
        )
    except Exception:
        return False


def is_k31_model_family(model_name: str) -> bool:
    """Return True iff model_name belongs to the Kimi-K3.1 family."""
    if not model_name:
        return False
    norm = model_name.strip().lower()
    if norm in K31_MODEL_IDENTIFIERS:
        return True
    return norm.rsplit("/", 1)[-1] in K31_MODEL_IDENTIFIERS


def resolve_miles_k31_mode(value: str | MilesK31Mode | RLKernelMode | None = None) -> MilesK31Mode:
    """Resolve explicit or env (`RL_KERNEL_MILES_K31_MODE` / `RL_KERNEL_MODE`) mode.

    Defaults to `OFF` (opt-in!) when neither env var is explicitly set, ensuring
    zero regression for existing Miles model paths.
    """
    if isinstance(value, MilesK31Mode):
        return value
    if isinstance(value, RLKernelMode):
        if value == RLKernelMode.STRICT:
            return MilesK31Mode.STRICT
        if value == RLKernelMode.AUDIT:
            return MilesK31Mode.AUDIT
        return MilesK31Mode.OFF

    raw = value
    if raw is None:
        raw = os.getenv("RL_KERNEL_MILES_K31_MODE")
    if raw is None:
        env_global = os.getenv("RL_KERNEL_MODE")
        if env_global is None:
            return MilesK31Mode.OFF
        return resolve_miles_k31_mode(rl_kernel_mode(env_global))

    norm = str(raw).strip().lower()
    if norm in {"off", "native", "disabled", "0", "false"}:
        return MilesK31Mode.OFF
    if norm == "audit":
        return MilesK31Mode.AUDIT
    if norm == "strict":
        return MilesK31Mode.STRICT
    raise MilesModeSwitchError(
        f"Unsupported Miles K3.1 mode {raw!r}; expected one of off/native, audit, strict"
    )


# ---------------------------------------------------------------------------
# Independent Selected-Token Logp Recompute & Drift Comparator (CUDA + Ref)
# ---------------------------------------------------------------------------


def independent_selected_logp_ref(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 reference for independent selected-token log-probability recomputation."""
    if logits.dim() != 2 or token_ids.dim() != 1 or logits.size(0) != token_ids.size(0):
        raise MilesModeSwitchError("logits must be [T, V] and token_ids must be [T]")
    if logits.size(1) == 0:
        raise MilesModeSwitchError("vocabulary cannot be empty")
    token_ids = token_ids.to(device=logits.device, dtype=torch.int64)
    x = logits.to(torch.float32)
    lse = torch.logsumexp(x, dim=-1)
    vocab = int(logits.size(1))
    valid = (token_ids >= 0) & (token_ids < vocab)
    safe_ids = token_ids.clamp(0, max(vocab - 1, 0))
    gathered = x.gather(1, safe_ids.unsqueeze(-1)).squeeze(-1)
    logp = torch.where(valid, gathered - lse, torch.zeros_like(lse))
    return logp, lse


def independent_selected_logp(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    use_cuda_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute batch-invariant deterministic selected-token logp & LSE on GPU."""
    if use_cuda_kernel and logits.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        logp, lse = ext.k31_miles_independent_selected_logp(
            logits.contiguous(),
            token_ids.to(device=logits.device, dtype=torch.int64).contiguous(),
        )
        return logp, lse
    return independent_selected_logp_ref(logits, token_ids)


@dataclass(frozen=True)
class LogpAuditComparison:
    """Comparison stats between independently recomputed trainer logp and rollout logp."""

    active_tokens: int
    bitwise_mismatches: int
    first_bad_token: int
    max_abs_diff: float
    mean_abs_diff: float
    max_kl_proxy: float
    non_finite_count: int
    independent_storage_verified: bool

    @property
    def is_bit_exact(self) -> bool:
        return self.bitwise_mismatches == 0 and self.non_finite_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_tokens": self.active_tokens,
            "bitwise_mismatches": self.bitwise_mismatches,
            "first_bad_token": self.first_bad_token,
            "max_abs_diff": self.max_abs_diff,
            "mean_abs_diff": self.mean_abs_diff,
            "max_kl_proxy": self.max_kl_proxy,
            "non_finite_count": self.non_finite_count,
            "independent_storage_verified": self.independent_storage_verified,
            "is_bit_exact": self.is_bit_exact,
        }


def compare_independent_logprobs_ref(
    trainer_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    active_mask: torch.Tensor | None = None,
    *,
    require_independent_storage: bool = True,
) -> LogpAuditComparison:
    """Exact PyTorch reference for trainer vs rollout independent logp audit."""
    if trainer_logp.dim() != 1 or rollout_logp.dim() != 1:
        raise MilesModeSwitchError("trainer_logp and rollout_logp must be 1D [T]")
    if trainer_logp.shape != rollout_logp.shape:
        raise MilesModeSwitchError("trainer_logp and rollout_logp lengths must match")

    if trainer_logp.device != rollout_logp.device:
        raise MilesModeSwitchError("logp tensors must share a device")
    if active_mask is not None and active_mask.shape != trainer_logp.shape:
        raise MilesModeSwitchError("active_mask must be [T]")
    independent = (
        trainer_logp.untyped_storage().data_ptr() != rollout_logp.untyped_storage().data_ptr()
    )
    if require_independent_storage and not independent and trainer_logp.numel() > 0:
        raise MilesModeSwitchError(
            "trainer_logp aliases rollout_logp storage (reused rollout logp is forbidden "
            "under independent recomputation contract)"
        )

    t_f32 = trainer_logp.detach().to(torch.float32)
    r_f32 = rollout_logp.detach().to(torch.float32)
    if active_mask is not None:
        mask = active_mask.to(device=t_f32.device, dtype=torch.bool)
    else:
        mask = torch.ones_like(t_f32, dtype=torch.bool)

    active = int(mask.sum().item())
    if active == 0:
        return LogpAuditComparison(0, 0, -1, 0.0, 0.0, 0.0, 0, independent)

    nf_mask = mask & (~torch.isfinite(t_f32) | ~torch.isfinite(r_f32))
    nf_cnt = int(nf_mask.sum().item())
    bt = t_f32.contiguous().view(torch.int32)
    br = r_f32.contiguous().view(torch.int32)
    mis_mask = mask & ((bt != br) | nf_mask)
    mis_cnt = int(mis_mask.sum().item())
    if mis_cnt == 0:
        return LogpAuditComparison(active, 0, -1, 0.0, 0.0, 0.0, 0, independent)

    first_bad = int(torch.nonzero(mis_mask, as_tuple=False)[0, 0].item())
    fin_mis = mis_mask & (~nf_mask)
    if int(fin_mis.sum().item()) > 0:
        diff = (t_f32[fin_mis] - r_f32[fin_mis]).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.sum().item()) / float(active)
        delta = (r_f32[fin_mis] - t_f32[fin_mis]).clamp(-20.0, 20.0)
        max_kl = float((torch.expm1(delta) - delta).abs().max().item())
    else:
        max_abs, mean_abs, max_kl = 0.0, 0.0, 0.0
    return LogpAuditComparison(
        active_tokens=active,
        bitwise_mismatches=mis_cnt,
        first_bad_token=first_bad,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_kl_proxy=max_kl,
        non_finite_count=nf_cnt,
        independent_storage_verified=independent,
    )


def compare_independent_logprobs(
    trainer_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    active_mask: torch.Tensor | None = None,
    *,
    require_independent_storage: bool = True,
    use_cuda_kernel: bool = True,
) -> LogpAuditComparison:
    """Compare independently recomputed trainer logp against rollout logp on GPU."""
    if trainer_logp.dim() != 1 or rollout_logp.dim() != 1:
        raise MilesModeSwitchError("trainer_logp and rollout_logp must be 1D [T]")
    if trainer_logp.shape != rollout_logp.shape:
        raise MilesModeSwitchError("trainer_logp and rollout_logp lengths must match")

    if trainer_logp.device != rollout_logp.device:
        raise MilesModeSwitchError("logp tensors must share a device")
    if active_mask is not None and active_mask.shape != trainer_logp.shape:
        raise MilesModeSwitchError("active_mask must be [T]")
    independent = (
        trainer_logp.untyped_storage().data_ptr() != rollout_logp.untyped_storage().data_ptr()
    )
    if require_independent_storage and not independent and trainer_logp.numel() > 0:
        raise MilesModeSwitchError(
            "trainer_logp aliases rollout_logp storage (reused rollout logp is forbidden "
            "under independent recomputation contract)"
        )

    if use_cuda_kernel and trainer_logp.is_cuda and rollout_logp.is_cuda and has_cuda_kernels():
        ext = _load_c_ext()
        mask_arg = (
            active_mask.bool().to(device=trainer_logp.device, dtype=torch.uint8).contiguous()
            if active_mask is not None
            else None
        )
        stats = ext.k31_miles_logp_audit_compare(
            trainer_logp.to(torch.float32).contiguous(),
            rollout_logp.to(torch.float32).contiguous(),
            mask_arg,
        )
        vals = stats.cpu().tolist()
        active = int(vals[0])
        sum_abs = _bits_to_f32(vals[4])
        mean_abs = sum_abs / float(active) if active > 0 else 0.0
        return LogpAuditComparison(
            active_tokens=active,
            bitwise_mismatches=int(vals[1]),
            first_bad_token=int(vals[2]),
            max_abs_diff=_bits_to_f32(vals[3]),
            mean_abs_diff=mean_abs,
            max_kl_proxy=_bits_to_f32(vals[5]),
            non_finite_count=int(vals[6]),
            independent_storage_verified=independent,
        )
    return compare_independent_logprobs_ref(
        trainer_logp,
        rollout_logp,
        active_mask,
        require_independent_storage=require_independent_storage,
    )


# ---------------------------------------------------------------------------
# Runtime Mode Switch & Provenance Context (Zero Regression for Non-K3.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MilesModeProvenance:
    """Structured provenance record emitted by MilesK31ModeSwitch."""

    schema_version: str
    mode: str
    model_name: str
    k31_active: bool
    passthrough: bool
    dispatch_backend: str
    fallback_events: int
    strict_gate_passed: bool
    logp_audit: dict[str, Any] | None = None


@dataclass
class MilesK31ModeSwitch:
    """Opt-in Off/Native, Audit, and Strict runtime switch for Miles Kimi-K3.1."""

    mode: MilesK31Mode
    model_name: str
    strict_require_zero_bit_diff: bool = True
    fallback_events: list[str] = field(default_factory=list)

    @property
    def k31_active(self) -> bool:
        return self.mode != MilesK31Mode.OFF and is_k31_model_family(self.model_name)

    @property
    def passthrough(self) -> bool:
        """True for OFF mode or any non-K3.1 model (zero-regression guarantee)."""
        return not self.k31_active

    @property
    def dispatch_backend(self) -> str:
        if self.passthrough:
            return "miles_native_passthrough"
        if self.mode == MilesK31Mode.STRICT:
            return "rl_kernel_k31_strict"
        return "rl_kernel_k31_audit"

    def record_fallback(self, op_name: str, reason: str) -> None:
        """Record a fallback event; fail closed immediately in STRICT mode."""
        if self.passthrough:
            return
        entry = f"{op_name}: {reason}"
        self.fallback_events.append(entry)
        if self.mode == MilesK31Mode.STRICT:
            raise MilesModeSwitchError(f"STRICT mode forbids kernel fallback ({entry})")

    def audit_step_logprobs(
        self,
        *,
        trainer_logits: torch.Tensor,
        token_ids: torch.Tensor,
        rollout_logp: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> MilesModeProvenance:
        """Independently recompute trainer selected logprobs and audit vs rollout."""
        if self.passthrough:
            return MilesModeProvenance(
                schema_version=MILES_MODE_SWITCH_SCHEMA_VERSION,
                mode=self.mode.value,
                model_name=self.model_name,
                k31_active=False,
                passthrough=True,
                dispatch_backend=self.dispatch_backend,
                fallback_events=0,
                strict_gate_passed=True,
                logp_audit=None,
            )

        if self.mode == MilesK31Mode.STRICT and trainer_logits.is_cuda and not has_cuda_kernels():
            raise MilesModeSwitchError("STRICT mode requires native CUDA logp kernels")
        recomputed_logp, _ = independent_selected_logp(trainer_logits, token_ids)
        cmp = compare_independent_logprobs(
            recomputed_logp,
            rollout_logp,
            active_mask,
            require_independent_storage=True,
        )

        gate_ok = (
            cmp.is_bit_exact if self.strict_require_zero_bit_diff else cmp.non_finite_count == 0
        )
        if self.mode == MilesK31Mode.STRICT and not gate_ok:
            raise MilesModeSwitchError(
                f"STRICT mode logp parity violation: bitwise_mismatches={cmp.bitwise_mismatches}, "
                f"first_bad_token={cmp.first_bad_token}, max_abs_diff={cmp.max_abs_diff:.3e}"
            )

        return MilesModeProvenance(
            schema_version=MILES_MODE_SWITCH_SCHEMA_VERSION,
            mode=self.mode.value,
            model_name=self.model_name,
            k31_active=True,
            passthrough=False,
            dispatch_backend=self.dispatch_backend,
            fallback_events=len(self.fallback_events),
            strict_gate_passed=gate_ok,
            logp_audit=cmp.to_dict(),
        )


_ACTIVE_SWITCH: ContextVar[MilesK31ModeSwitch | None] = ContextVar(
    "rl_kernel_miles_k31_mode_switch", default=None
)


def current_miles_k31_switch() -> MilesK31ModeSwitch | None:
    return _ACTIVE_SWITCH.get()


@contextmanager
def miles_k31_mode_context(
    mode: str | MilesK31Mode | RLKernelMode | None,
    model_name: str,
    *,
    strict_require_zero_bit_diff: bool = True,
) -> Iterator[MilesK31ModeSwitch]:
    """Scoped runtime mode switch context manager for Miles Kimi-K3.1."""
    sw = MilesK31ModeSwitch(
        mode=resolve_miles_k31_mode(mode),
        model_name=model_name,
        strict_require_zero_bit_diff=strict_require_zero_bit_diff,
    )
    tok = _ACTIVE_SWITCH.set(sw)
    try:
        yield sw
    finally:
        _ACTIVE_SWITCH.reset(tok)


__all__ = [
    "K31_MODEL_IDENTIFIERS",
    "K31_VOCAB_SIZE",
    "LogpAuditComparison",
    "MILES_MODE_SWITCH_SCHEMA_VERSION",
    "MilesK31Mode",
    "MilesK31ModeSwitch",
    "MilesModeProvenance",
    "MilesModeSwitchError",
    "compare_independent_logprobs",
    "compare_independent_logprobs_ref",
    "current_miles_k31_switch",
    "has_cuda_kernels",
    "independent_selected_logp",
    "independent_selected_logp_ref",
    "is_k31_model_family",
    "miles_k31_mode_context",
    "resolve_miles_k31_mode",
]
