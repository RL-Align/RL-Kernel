# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview mHC Sinkhorn strict backend profile adapter (RFC #1114 row 11).

Row 05 owns the strict backend profile and readback contract in
``strict_backend_profile.py``. This module binds row 11's operator to that contract:

- ``mhc_sinkhorn`` is declared with native and Triton approved backends per
  platform (``{cuda,rocm}.magi2.mhc_sinkhorn`` and
  ``{cuda,rocm}.magi2.mhc_sinkhorn.triton``) and allows ``bfloat16`` and
  ``float32`` output dtypes.
- ``mhc_sinkhorn_request`` builds the canonical ``OperatorRequest`` from a
  ``StrictBackendProfile`` (or a platform/profile-ID lookup); pass
  ``backend="triton"`` to select the Triton implementation explicitly.
- ``mhc_sinkhorn_readback`` builds the ``OperatorReadback`` that the execution
  path must return after launching the operator; callers pass the observed
  backend id, dtype, and fallback state.
- The returned readback is verified with
  ``strict_backend_profile.verify_strict_readback`` before evidence comparison,
  which fails closed on backend drift, dtype drift, silent switches, and
  unapproved fallbacks.

Native and Triton FP32 kernels can differ in the last bits, so rollout and
training must use the same backend ID. Use
``validate_mhc_sinkhorn_backend_consistency`` to reject mixed backend IDs in
cross-run request/readback evidence.

The CPU golden in ``rl_engine.kernels.ops.pytorch.mhc.magi2_mhc`` is the numeric
reference, not an approved backend. Its tests use the profile's injected
provider to validate the row 11 request/readback contract before GPU execution is
wired.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from rl_engine.models.magi2.strict_backend_profile import (
    OperatorReadback,
    OperatorRequest,
    StrictBackendProfile,
    StrictBackendProfileError,
    get_strict_backend_profile,
    normalize_dtype_name,
)

MHC_SINKHORN_OPERATOR = "mhc_sinkhorn"
MHC_SINKHORN_NATIVE_CUDA_BACKEND_ID = "cuda.magi2.mhc_sinkhorn"
MHC_SINKHORN_NATIVE_ROCM_BACKEND_ID = "rocm.magi2.mhc_sinkhorn"
MHC_SINKHORN_TRITON_CUDA_BACKEND_ID = "cuda.magi2.mhc_sinkhorn.triton"
MHC_SINKHORN_TRITON_ROCM_BACKEND_ID = "rocm.magi2.mhc_sinkhorn.triton"


def _resolve_profile(profile_or_platform: StrictBackendProfile | str) -> StrictBackendProfile:
    profile = (
        profile_or_platform
        if isinstance(profile_or_platform, StrictBackendProfile)
        else get_strict_backend_profile(profile_or_platform)
    )
    if MHC_SINKHORN_OPERATOR not in profile.approved_backends:
        raise StrictBackendProfileError(
            f"profile {profile.profile_id!r} does not declare operator "
            f"{MHC_SINKHORN_OPERATOR!r}"
        )
    return profile


def mhc_sinkhorn_backend_id(
    profile_or_platform: StrictBackendProfile | str = "cuda",
    *,
    backend: str | None = None,
) -> str:
    """Return the profile's canonical backend ID for ``mhc_sinkhorn``.

    ``backend=None``/``"native"`` selects the profile's primary CUDA/ROCm
    kernel ID. ``backend="triton"`` selects the portable Triton backend ID.
    An explicit approved backend ID is also accepted.
    """
    profile = _resolve_profile(profile_or_platform)
    return _select_backend_id(profile, backend)


def validate_mhc_sinkhorn_backend_consistency(
    entries: Sequence[OperatorRequest | OperatorReadback],
    *,
    expected_backend_id: str | None = None,
) -> str:
    """Return the single backend ID used by row 11 entries, failing on mixed IDs.

    ``OperatorRequest`` entries contribute ``requested_backend_id``;
    ``OperatorReadback`` entries contribute ``actual_backend_id``. Entries for
    other operators are ignored. Native and Triton FP32 kernels may differ in
    the last bits, so rollout and training must keep this ID identical.
    """
    backend_ids: list[str] = []
    for entry in entries:
        if not isinstance(entry, (OperatorRequest, OperatorReadback)):
            raise StrictBackendProfileError(
                "mhc_sinkhorn backend consistency entries must be "
                "OperatorRequest or OperatorReadback"
            )
        if entry.operator != MHC_SINKHORN_OPERATOR:
            continue
        backend_ids.append(
            entry.actual_backend_id
            if isinstance(entry, OperatorReadback)
            else entry.requested_backend_id
        )
    if not backend_ids:
        raise StrictBackendProfileError(
            f"no {MHC_SINKHORN_OPERATOR!r} entries found for backend consistency check"
        )
    unique = sorted(set(backend_ids))
    if len(unique) > 1:
        raise StrictBackendProfileError(f"mixed {MHC_SINKHORN_OPERATOR!r} backend IDs: {unique}")
    backend = unique[0]
    if expected_backend_id is not None and backend != expected_backend_id:
        raise StrictBackendProfileError(
            f"{MHC_SINKHORN_OPERATOR!r} backend ID {backend!r} != expected "
            f"{expected_backend_id!r}"
        )
    return backend


def _select_backend_id(profile: StrictBackendProfile, backend: str | None) -> str:
    approved = profile.approved_backends[MHC_SINKHORN_OPERATOR]
    if backend is None or backend in ("native", "default"):
        return approved[0]
    if backend == "triton":
        triton_ids = [bid for bid in approved if bid.endswith(".triton")]
        if not triton_ids:
            raise StrictBackendProfileError(
                f"profile {profile.profile_id!r} does not declare a Triton backend "
                f"for operator {MHC_SINKHORN_OPERATOR!r}"
            )
        return triton_ids[0]
    if backend in approved:
        return backend
    raise StrictBackendProfileError(
        f"operator {MHC_SINKHORN_OPERATOR!r}: backend {backend!r} is not in "
        f"approved backends {approved}"
    )


def mhc_sinkhorn_request(
    profile_or_platform: StrictBackendProfile | str = "cuda",
    *,
    backend: str | None = None,
    requested_dtype: str | torch.dtype = "bfloat16",
    input_dtype: str | torch.dtype | None = None,
    compute_dtype: str | torch.dtype | None = None,
    layer: int | None = None,
) -> OperatorRequest:
    """Build the strict ``OperatorRequest`` for row 11's ``mhc_sinkhorn`` operator."""
    profile = _resolve_profile(profile_or_platform)
    dtype = normalize_dtype_name(requested_dtype)
    allowed_dtypes = profile.approved_dtypes_for(MHC_SINKHORN_OPERATOR)
    if dtype not in allowed_dtypes:
        raise StrictBackendProfileError(
            f"operator {MHC_SINKHORN_OPERATOR!r}: requested dtype {dtype!r} "
            f"is not in approved dtypes {allowed_dtypes}"
        )
    normalized_input = None if input_dtype is None else normalize_dtype_name(input_dtype)
    if normalized_input is not None and normalized_input not in allowed_dtypes:
        raise StrictBackendProfileError(
            f"operator {MHC_SINKHORN_OPERATOR!r}: input_dtype {normalized_input!r} "
            f"is not in approved dtypes {allowed_dtypes}"
        )
    normalized_compute = None if compute_dtype is None else normalize_dtype_name(compute_dtype)
    if normalized_compute is not None:
        allowed_compute = profile.approved_compute_dtypes_for(MHC_SINKHORN_OPERATOR)
        if normalized_compute not in allowed_compute:
            raise StrictBackendProfileError(
                f"operator {MHC_SINKHORN_OPERATOR!r}: compute_dtype "
                f"{normalized_compute!r} is not in approved compute dtypes {allowed_compute}"
            )
    return OperatorRequest(
        operator=MHC_SINKHORN_OPERATOR,
        requested_backend_id=_select_backend_id(profile, backend),
        requested_dtype=dtype,
        input_dtype=normalized_input,
        compute_dtype=normalized_compute,
        layer=layer,
    )


def mhc_sinkhorn_readback_from_execution(
    request: OperatorRequest,
    output: torch.Tensor,
    *,
    actual_backend_id: str | None = None,
    fallback_triggered: bool = False,
    fallback_approved: bool = False,
    fallback_reason: str | None = None,
) -> OperatorReadback:
    """Build a readback from an actual row 11 output tensor.

    The observed output dtype and explicit backend ID are recorded as the
    actual execution state; validation against the requested profile remains
    the responsibility of ``verify_strict_readback``.
    """
    if not isinstance(output, torch.Tensor):
        raise StrictBackendProfileError("mhc_sinkhorn execution output must be a torch.Tensor")
    return mhc_sinkhorn_readback(
        request,
        actual_backend_id=actual_backend_id,
        actual_dtype=normalize_dtype_name(output.dtype),
        fallback_triggered=fallback_triggered,
        fallback_approved=fallback_approved,
        fallback_reason=fallback_reason,
    )


def mhc_sinkhorn_readback(
    request: OperatorRequest,
    *,
    actual_backend_id: str | None = None,
    actual_dtype: str | torch.dtype | None = None,
    fallback_triggered: bool = False,
    fallback_approved: bool = False,
    fallback_reason: str | None = None,
) -> OperatorReadback:
    """Build the observed ``OperatorReadback`` for a row 11 request.

    ``actual_backend_id`` and ``actual_dtype`` default to the requested values.
    Validation against the profile is performed by ``verify_strict_readback`` so
    drift and unapproved fallbacks fail closed at the gate.
    """
    if request.operator != MHC_SINKHORN_OPERATOR:
        raise StrictBackendProfileError(
            f"mhc_sinkhorn_readback requires operator {MHC_SINKHORN_OPERATOR!r}, "
            f"got {request.operator!r}"
        )
    return OperatorReadback(
        operator=request.operator,
        requested_backend_id=request.requested_backend_id,
        actual_backend_id=(
            request.requested_backend_id if actual_backend_id is None else actual_backend_id
        ),
        requested_dtype=request.requested_dtype,
        actual_dtype=(
            request.requested_dtype if actual_dtype is None else normalize_dtype_name(actual_dtype)
        ),
        fallback_triggered=fallback_triggered,
        fallback_approved=fallback_approved,
        fallback_reason=fallback_reason,
        input_dtype=request.input_dtype,
        compute_dtype=request.compute_dtype,
        layer=request.layer,
    )


__all__ = [
    "MHC_SINKHORN_OPERATOR",
    "MHC_SINKHORN_NATIVE_CUDA_BACKEND_ID",
    "MHC_SINKHORN_NATIVE_ROCM_BACKEND_ID",
    "MHC_SINKHORN_TRITON_CUDA_BACKEND_ID",
    "MHC_SINKHORN_TRITON_ROCM_BACKEND_ID",
    "mhc_sinkhorn_backend_id",
    "mhc_sinkhorn_readback",
    "mhc_sinkhorn_readback_from_execution",
    "mhc_sinkhorn_request",
    "validate_mhc_sinkhorn_backend_consistency",
]
