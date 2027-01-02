# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stochastic rounding for FP32 optimizer masters.

Training keeps FP32 master weights, but the model and rollout consume BF16 (or
FP16) parameters. Round-to-nearest can leave the low-precision parameter
unchanged for many optimizer steps when the update is below one destination
ulp. :func:`copy_stochastic_` chooses between the two destination-format values
that bracket the FP32 input with probability proportional to their distance,
which is unbiased and lets the update accumulate.

The seed is derived from ``(run_seed, step, parameter_index)`` by the caller, so
runs are reproducible and replicated parameters can share a stream. The
parameter's cumulative element offset in the flat adapter stream is recorded in
the update manifest returned by :func:`copy_parameter_masters_`: the Triton path
adds it to the per-element RNG counter (``idx + param_offset``), while the
fallback folds it into the per-parameter generator seed via ``_mix_seed`` and
starts a fresh generator at the start of the parameter. PyTorch's CPU generator
only consumes 32 seed bits, so ``_mix_seed`` maps ``(seed, offset)`` bijectively
onto 32 bits for a fixed seed, keeping streams disjoint through distinct mixed
seeds rather than counter ranges. ``param_offset`` is
validated in ``[0, 2**31)``; out-of-range values are rejected instead of being
silently truncated. The manifest also records each parameter's rounding
route/reason and, when checksums are requested, its checksum and the aggregate
adapter checksum.
This module only changes the FP32 to BF16/FP16 write; it is not part of any
forward or backward numerical contract.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from rl_engine.backends.shared.triton.optim.stochastic_round import (
    triton_stochastic_round_,
    triton_stochastic_round_reason,
)
from rl_engine.utils.logger import logger

__all__ = [
    "UPDATE_MANIFEST_SCHEMA",
    "adapter_checksum",
    "copy_parameter_masters_",
    "copy_stochastic_",
    "derive_seed",
    "parameter_offsets",
    "rounding_route",
    "stochastic_round",
]

UPDATE_MANIFEST_SCHEMA = "rlkernel.optimizer_update_manifest.v1"

_ROUNDING_STOCHASTIC = "stochastic"
_ROUNDING_RNE = "rne"
_ROUTE_TRITON = "triton"
_ROUTE_FALLBACK = "fallback"
_ROUTE_RNE = "rne"
_ROUTE_NONE = "none"
_ROUTE_MIXED = "mixed"

_FALLBACK_CHUNK_ELEMENTS = 1 << 22
_FALLBACK_WARNED = False
_PARAM_OFFSET_LIMIT = 1 << 31
_MIX_SEED_MASK = (1 << 32) - 1


def derive_seed(run_seed: int, step: int, parameter_index: int) -> int:
    """Stable 31-bit RNG seed for one parameter at one optimizer step.

    Python's ``hash`` is salted per process and must not be used here. The
    splitmix32 finalizer keeps nearby indices from sharing a stream.
    """

    value = (
        int(run_seed) ^ (int(step) * 0x9E3779B1) ^ (int(parameter_index) * 0x85EBCA6B)
    ) & 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return (value & 0x7FFFFFFF) or 1


def _mix_seed(seed: int, offset: int) -> int:
    """Mix ``seed`` and ``offset`` into a 32-bit CPU generator seed.

    PyTorch's CPU generator keeps only the low 32 seed bits, so a 63-bit mixer
    can alias distinct offsets. Every step here is a bijection on 32-bit values
    (odd multiplication and xor-shift right), so for a fixed seed distinct
    accepted offsets map to distinct generator seeds.
    """

    value = (int(seed) ^ (int(offset) * 0x9E3779B1)) & _MIX_SEED_MASK
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & _MIX_SEED_MASK
    value = ((value ^ (value >> 15)) * 0x846CA68B) & _MIX_SEED_MASK
    value ^= value >> 16
    return value & _MIX_SEED_MASK


def _is_low_precision(dtype: torch.dtype) -> bool:
    return dtype in {torch.bfloat16, torch.float16}


def _validate_round_pair(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.shape != src.shape:
        raise ValueError(f"stochastic round shape mismatch: {dst.shape} vs {src.shape}")
    if dst.device != src.device:
        raise ValueError(f"stochastic round device mismatch: {dst.device} vs {src.device}")


def _validated_param_offset(param_offset: int) -> int:
    offset = int(param_offset)
    if offset < 0:
        raise ValueError(f"param_offset must be non-negative: {offset}")
    if offset >= _PARAM_OFFSET_LIMIT:
        raise ValueError(
            f"param_offset {offset} exceeds the supported 31-bit range "
            f"(must be < {_PARAM_OFFSET_LIMIT})"
        )
    return offset


def rounding_route(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> str:
    """Rounding route this host selects for a tensor of ``dtype`` on ``device``.

    Returns ``"triton"`` when the Triton kernel can run, ``"fallback"`` for the
    deterministic reference, or ``"rne"`` when the destination is not BF16/FP16.
    """

    if not _is_low_precision(dtype):
        return _ROUTE_RNE
    dst = torch.empty(1, dtype=dtype, device=device)
    src = torch.empty(1, dtype=torch.float32, device=device)
    ok, _ = triton_stochastic_round_reason(dst, src)
    return _ROUTE_TRITON if ok else _ROUTE_FALLBACK


def _record_provenance(provenance: dict[str, str] | None, route: str, reason: str) -> None:
    if provenance is not None:
        provenance.clear()
        provenance.update(route=route, reason=reason)


def _record_rounding(
    provenance: dict[str, str] | None,
    route: str,
    fallback_reason: str,
    triton_reason: str,
) -> None:
    if route == _ROUTE_FALLBACK:
        _record_provenance(provenance, route, f"triton path unavailable: {triton_reason}")
    else:
        _record_provenance(
            provenance,
            route,
            f"{fallback_reason}; triton path unavailable: {triton_reason}",
        )


def _warn_fallback_once(device: torch.device) -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        logger.warning("stochastic rounding fell back to round-to-nearest on %s", device)
        _FALLBACK_WARNED = True


def _fallback_stochastic_round(
    src: torch.Tensor,
    dtype: torch.dtype,
    *,
    seed: int,
    param_offset: int,
) -> tuple[torch.Tensor, str, str]:
    """Deterministic neighbour rounding for hosts without the Triton kernel.

    Returns ``(result, route, reason)``: ``route`` is ``"fallback"`` for the
    seeded reference, or ``"rne"`` when the reference itself is unavailable and
    the write fell back to round-to-nearest.
    """

    flat = src.reshape(-1)
    out = torch.empty_like(flat, dtype=dtype)
    try:
        generator = torch.Generator(device=src.device)
        generator.manual_seed(_mix_seed(seed, param_offset))
    except (RuntimeError, TypeError, ValueError) as error:
        _warn_fallback_once(src.device)
        out.copy_(flat.to(dtype))
        return out.view(src.shape), _ROUTE_RNE, f"fallback generator unavailable: {error}"

    try:
        for start in range(0, flat.numel(), _FALLBACK_CHUNK_ELEMENTS):
            stop = min(flat.numel(), start + _FALLBACK_CHUNK_ELEMENTS)
            chunk = flat[start:stop]
            nearest = chunk.to(dtype)
            nearest_fp32 = nearest.to(torch.float32)
            upper = torch.nextafter(nearest, torch.full_like(nearest, float("inf")))
            lower = torch.nextafter(nearest, torch.full_like(nearest, float("-inf")))
            lower_value = torch.where(nearest_fp32 > chunk, lower, nearest)
            upper_value = torch.where(nearest_fp32 < chunk, upper, nearest)
            span = upper_value.to(torch.float32) - lower_value.to(torch.float32)
            fraction = torch.where(
                span > 0,
                (chunk - lower_value.to(torch.float32)) / span,
                torch.zeros_like(chunk),
            )
            random = torch.rand(
                chunk.shape,
                generator=generator,
                device=src.device,
                dtype=torch.float32,
            )
            rounded = torch.where(random < fraction, upper_value, lower_value)
            # A finite value beyond the destination's max magnitude has one infinite
            # bracket (span = inf, fraction = NaN). Saturate to the finite bracket, as
            # the Triton kernel clamps to the largest finite value.
            finite_bracket = torch.where(
                torch.isfinite(lower_value.to(torch.float32)), lower_value, upper_value
            )
            rounded = torch.where(torch.isfinite(span), rounded, finite_bracket)
            rounded = torch.where(torch.isfinite(chunk), rounded, chunk.to(dtype))
            out[start:stop].copy_(rounded)
    except (RuntimeError, TypeError, NotImplementedError) as error:
        _warn_fallback_once(src.device)
        out.copy_(flat.to(dtype))
        return out.view(src.shape), _ROUTE_RNE, f"fallback rounding failed: {error}"
    return out.view(src.shape), _ROUTE_FALLBACK, ""


def _round_low_precision(
    source: torch.Tensor,
    dtype: torch.dtype,
    *,
    seed: int,
    param_offset: int,
    provenance: dict[str, str] | None = None,
) -> torch.Tensor:
    """Round contiguous FP32 ``source`` into a fresh ``dtype`` tensor."""

    out = torch.empty_like(source, dtype=dtype)
    if source.numel() == 0:
        _record_provenance(provenance, _ROUTE_NONE, "empty tensor")
        return out
    triton_ok, triton_reason = triton_stochastic_round_reason(out, source, param_offset)
    if triton_ok and triton_stochastic_round_(out, source, seed, param_offset):
        _record_provenance(provenance, _ROUTE_TRITON, "")
        return out
    if triton_ok:
        triton_reason = "triton kernel did not execute"
    rounded, route, fallback_reason = _fallback_stochastic_round(
        source, dtype, seed=seed, param_offset=param_offset
    )
    _record_rounding(provenance, route, fallback_reason, triton_reason)
    return rounded


def stochastic_round(
    src: torch.Tensor,
    dtype: torch.dtype,
    *,
    seed: int,
    param_offset: int = 0,
    provenance: dict[str, str] | None = None,
) -> torch.Tensor:
    """Return ``src`` rounded to ``dtype`` with stochastic rounding.

    When ``provenance`` is given, it is filled with ``route`` and ``reason``:
    ``triton``, ``fallback`` (deterministic seeded reference), ``rne`` (exact
    copy, or a recorded fallback to round-to-nearest), or ``none`` (empty input).
    ``param_offset`` must be in ``[0, 2**31)``; other values raise ``ValueError``
    instead of being truncated.
    """

    param_offset = _validated_param_offset(param_offset)
    if not _is_low_precision(dtype):
        _record_provenance(
            provenance,
            _ROUTE_RNE,
            f"destination dtype {dtype} is not bfloat16 or float16",
        )
        return src.to(dtype)
    source = src.detach().to(torch.float32)
    if not source.is_contiguous():
        source = source.contiguous()
    return _round_low_precision(
        source, dtype, seed=seed, param_offset=param_offset, provenance=provenance
    )


def copy_stochastic_(
    dst: torch.Tensor,
    src: torch.Tensor,
    *,
    seed: int,
    param_offset: int = 0,
    provenance: dict[str, str] | None = None,
) -> torch.Tensor:
    """Copy FP32 ``src`` into ``dst``, rounding stochastically when needed.

    ``dst`` is usually a BF16 model parameter used by both the training forward
    and the rollout export. Returns ``dst`` for convenience. ``provenance`` is
    filled with the applied ``route`` and ``reason`` like :func:`stochastic_round`.
    ``param_offset`` must be in ``[0, 2**31)``.
    """

    param_offset = _validated_param_offset(param_offset)
    _validate_round_pair(dst, src)

    with torch.no_grad():
        if dst.numel() == 0:
            _record_provenance(provenance, _ROUTE_NONE, "empty destination")
            return dst
        if not _is_low_precision(dst.dtype):
            dst.copy_(src.to(dst.dtype))
            _record_provenance(
                provenance,
                _ROUTE_RNE,
                f"destination dtype {dst.dtype} is not bfloat16 or float16",
            )
            return dst

        source = src.detach().to(torch.float32)
        if not source.is_contiguous():
            source = source.contiguous()
        if dst.is_contiguous():
            triton_ok, triton_reason = triton_stochastic_round_reason(dst, source, param_offset)
            if triton_ok and triton_stochastic_round_(dst, source, seed, param_offset):
                _record_provenance(provenance, _ROUTE_TRITON, "")
                return dst
            if triton_ok:
                triton_reason = "triton kernel did not execute"
            rounded, route, fallback_reason = _fallback_stochastic_round(
                source, dst.dtype, seed=seed, param_offset=param_offset
            )
            dst.copy_(rounded)
            _record_rounding(provenance, route, fallback_reason, triton_reason)
            return dst
        rounded = _round_low_precision(
            source, dst.dtype, seed=seed, param_offset=param_offset, provenance=provenance
        )
        dst.copy_(rounded)
        return dst


def parameter_offsets(parameters: list[torch.Tensor]) -> list[int]:
    """Cumulative element offset of each parameter in the flat adapter stream."""

    offsets = []
    offset = 0
    for parameter in parameters:
        offsets.append(offset)
        offset += int(parameter.numel())
    return offsets


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    snapshot = tensor.detach().to(device="cpu", copy=True).contiguous()
    return snapshot.reshape(-1).view(torch.uint8).numpy().tobytes()


def _parameter_checksums(parameters: list[torch.Tensor]) -> tuple[list[str], str]:
    checksums = []
    for parameter in parameters:
        checksums.append(hashlib.sha256(_tensor_bytes(parameter)).hexdigest())
    aggregate = hashlib.sha256()
    for checksum in checksums:
        aggregate.update(bytes.fromhex(checksum))
    return checksums, aggregate.hexdigest()


def adapter_checksum(parameters: list[torch.Tensor]) -> str:
    """SHA-256 over the ordered per-parameter SHA-256 digests of the adapters."""

    return _parameter_checksums(parameters)[1]


def _validated_offsets(parameters: list[torch.Tensor], param_offsets: list[int]) -> list[int]:
    if len(param_offsets) != len(parameters):
        raise ValueError(
            f"parameter offset count mismatch: {len(param_offsets)} vs {len(parameters)}"
        )
    ranges = []
    for index, (parameter, value) in enumerate(zip(parameters, param_offsets, strict=True)):
        offset = _validated_param_offset(value)
        numel = int(parameter.numel())
        if numel:
            ranges.append((offset, offset + numel, index))
    ranges.sort()
    for (_start, end, index), (next_start, _, next_index) in zip(ranges, ranges[1:], strict=False):
        if next_start < end:
            raise ValueError(
                f"parameter offsets overlap between parameter {index} and {next_index}"
            )
    return [int(value) for value in param_offsets]


def copy_parameter_masters_(
    parameters: list[torch.Tensor],
    masters: list[torch.Tensor],
    *,
    enabled: bool,
    base_seed: int,
    step: int,
    names: list[str] | None = None,
    param_offsets: list[int] | None = None,
    compute_checksum: bool = True,
) -> dict[str, Any]:
    """Write FP32 ``masters`` back into ``parameters`` for one optimizer step.

    Returns an update manifest recording the configured ``rounding`` mode, the
    base ``seed``, and for every parameter its cumulative ``param_offset``, the
    derived ``seed``, the applied ``rounding``/``route``/``reason``. When
    ``compute_checksum`` is true (the default), the manifest also records each
    parameter's ``sha256`` and the aggregate adapter ``checksum``; computing them
    copies every parameter to the host, so per-step callers can disable it.

    ``param_offsets`` defaults to cumulative element offsets of ``parameters``.
    Callers may supply explicit offsets so replicated parameters share an offset
    while shards stay disjoint; offsets must be in ``[0, 2**31)`` and overlapping
    ranges are rejected.
    """

    if len(parameters) != len(masters):
        raise ValueError(
            f"parameter/master count mismatch: {len(parameters)} parameters vs "
            f"{len(masters)} masters"
        )
    if names is not None and len(names) != len(parameters):
        raise ValueError(f"parameter name count mismatch: {len(names)} vs {len(parameters)}")

    offsets = _validated_offsets(
        parameters,
        parameter_offsets(parameters) if param_offsets is None else param_offsets,
    )
    entries: list[dict[str, Any]] = []
    with torch.no_grad():
        for index, (parameter, master) in enumerate(zip(parameters, masters, strict=True)):
            name = names[index] if names is not None else f"param_{index}"
            seed = derive_seed(base_seed, step, index)
            if enabled:
                provenance: dict[str, str] = {}
                copy_stochastic_(
                    parameter,
                    master,
                    seed=seed,
                    param_offset=offsets[index],
                    provenance=provenance,
                )
                route = provenance["route"]
                reason = provenance.get("reason", "")
                rounding = _ROUNDING_RNE if route == _ROUTE_RNE else _ROUNDING_STOCHASTIC
            else:
                _validate_round_pair(parameter, master)
                parameter.copy_(master.to(parameter.dtype))
                route = _ROUTE_RNE
                reason = "stochastic rounding disabled"
                rounding = _ROUNDING_RNE
            entries.append(
                {
                    "name": name,
                    "index": index,
                    "param_offset": offsets[index],
                    "seed": seed,
                    "rounding": rounding,
                    "route": route,
                    "reason": reason,
                    "shape": [int(dim) for dim in parameter.shape],
                    "dtype": str(parameter.dtype),
                }
            )

    routes = {str(entry["route"]) for entry in entries}
    if len(routes) == 1:
        route_summary = next(iter(routes))
    elif routes:
        route_summary = _ROUTE_MIXED
    else:
        route_summary = _ROUTE_NONE
    manifest: dict[str, Any] = {
        "schema_version": UPDATE_MANIFEST_SCHEMA,
        "step": int(step),
        "rounding": _ROUNDING_STOCHASTIC if enabled else _ROUNDING_RNE,
        "seed": int(base_seed),
        "route": route_summary,
        "parameters": entries,
    }
    if compute_checksum:
        checksums, checksum = _parameter_checksums(parameters)
        for entry, parameter_checksum in zip(entries, checksums, strict=True):
            entry["sha256"] = parameter_checksum
        manifest["checksum"] = checksum
    return manifest
