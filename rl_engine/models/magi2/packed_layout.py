# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Packed-layout contract and inverse mapping for MAGI-2 Preview (RFC #1114 row 06).

Pure PyTorch contract matching SandAI's ``Magi2DataProxy`` / ``ModalityDispatcher``
layout as captured in RFC #1114 row 03 (``official_fixtures_t2va``), with zero
SandAI runtime imports.

Contract:
- A packed sequence concatenates ``N >= 1`` segments (neutral default names
  ``("segment_0", "segment_1", ...)``; ``build_official_t2va_layout`` uses the
  2 CFG branches ``("positive", "negative")``) described by 1-D integer
  ``cu_seqlens`` of length ``N + 1`` with ``cu_seqlens[0] == 0`` and
  ``cu_seqlens[-1] == total_valid_tokens``.
- Optional right-padding extends the packed buffer to ``total_tokens >=
  total_valid_tokens``; padding rows are isolated via ``valid_mask`` and never
  leak into unpacked segments or modality permutations.
- Modality tags follow ``Modality``: ``VIDEO=0``, ``AUDIO=1``, ``TEXT=2``,
  ``TIME=3``. Dispatch maps ``TIME -> TEXT`` and stably sorts valid tokens into
  ``[VIDEO | AUDIO | TEXT+TIME]`` order:
  - ``permute_mapping`` gathers canonical -> permuted:
    ``permuted = canonical.index_select(0, permute_mapping)``.
  - ``inv_permute_mapping`` maps each canonical index ``c`` to its position in
    the permuted buffer (matching ``official_fixtures_runner._branch_positions``),
    so ``canonical = permuted.index_select(0, inv_permute_mapping)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Mapping, Sequence

import torch

from rl_engine.models.magi2.evidence import TensorRecord
from rl_engine.models.magi2.official_fixtures import CFG_BRANCHES, FixtureRequest

LAYOUT_SCHEMA_VERSION = "magi2-packed-layout-v1"
ROW_NUMBER = "06"
ROW_NAME = "packed_layout"

DISPATCH_MODALITY_COUNT = 3


class Modality(IntEnum):
    """Canonical MAGI-2 Preview token modality tags."""

    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    TIME = 3


VALID_MODALITY_IDS: frozenset[int] = frozenset(int(m) for m in Modality)
_INT_DTYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64)
_INT32_MAX: int = int(torch.iinfo(torch.int32).max)


class PackedLayoutError(ValueError):
    """Raised when a packed layout, offset table, modality tag, or mapping is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PackedLayoutError(message)


def _check_int32_length(value: int, name: str) -> None:
    _require(
        value <= _INT32_MAX,
        f"{name} ({value}) exceeds int32 max ({_INT32_MAX})",
    )


def _require_int_1d(tensor: Any, name: str) -> torch.Tensor:
    _require(isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(tensor.ndim == 1, f"{name} must be 1-D, got shape {tuple(tensor.shape)}")
    _require(
        tensor.dtype in _INT_DTYPES,
        f"{name} must have dtype int32 or int64, got {tensor.dtype}",
    )
    return tensor


def _validate_cu_seqlens(cu_seqlens: torch.Tensor) -> tuple[torch.Tensor, int]:
    cu = _require_int_1d(cu_seqlens, "cu_seqlens").to(torch.int64)
    _require(cu.numel() >= 2, f"cu_seqlens must have length >= 2, got {cu.numel()}")
    vals = cu.detach().cpu().tolist()
    _require(vals[0] == 0, f"cu_seqlens must start at 0, got {vals[0]}")
    for idx in range(1, len(vals)):
        _require(
            vals[idx] >= vals[idx - 1],
            f"cu_seqlens must be non-decreasing at index {idx}: {vals[idx - 1]} -> {vals[idx]}",
        )
    _check_int32_length(int(vals[-1]), "cu_seqlens[-1]")
    return cu.to(torch.int32).contiguous(), int(vals[-1])


def _validate_modality_tags(
    modality_mapping: torch.Tensor,
    *,
    expected_valid_tokens: int,
    total_tokens: int,
    pad_modality_id: int | None = None,
) -> torch.Tensor:
    mm = _require_int_1d(modality_mapping, "modality_mapping").to(torch.int64)
    _require(
        mm.numel() in (expected_valid_tokens, total_tokens),
        f"modality_mapping length {mm.numel()} must match valid tokens "
        f"({expected_valid_tokens}) or total tokens ({total_tokens})",
    )
    valid_mm = mm[:expected_valid_tokens]
    if valid_mm.numel() > 0:
        min_tag = int(valid_mm.min().item())
        max_tag = int(valid_mm.max().item())
        _require(
            min_tag >= int(Modality.VIDEO) and max_tag <= int(Modality.TIME),
            "modality_mapping contains invalid tag(s) outside [0, 3]: "
            f"min={min_tag}, max={max_tag}",
        )
    if mm.numel() > expected_valid_tokens:
        pad_mm = mm[expected_valid_tokens:]
        if pad_modality_id is None:
            valid_pad = (pad_mm >= int(Modality.VIDEO)) & (pad_mm <= int(Modality.TIME))
            _require(
                bool(valid_pad.all().item()),
                "modality_mapping padding entries must be valid tags in [0, 3]",
            )
        else:
            _require(
                bool((pad_mm == pad_modality_id).all().item()),
                f"modality_mapping padding entries must equal pad_modality_id={pad_modality_id}",
            )
    return valid_mm.to(torch.int32).contiguous()


def _validate_permutation_pair(
    permute_mapping: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    expected_len: int,
) -> None:
    perm = _require_int_1d(permute_mapping, "permute_mapping").to(torch.int64)
    inv = _require_int_1d(inv_permute_mapping, "inv_permute_mapping").to(torch.int64)
    _require(
        perm.numel() == expected_len and inv.numel() == expected_len,
        f"permutation length mismatch: perm={perm.numel()}, inv={inv.numel()}, "
        f"expected={expected_len}",
    )
    if expected_len == 0:
        return
    device = perm.device
    _require(
        inv.device == device,
        f"permute_mapping ({device}) and inv_permute_mapping ({inv.device}) must share device",
    )
    _require(
        int(perm.min().item()) >= 0 and int(perm.max().item()) < expected_len,
        "permute_mapping contains out-of-range indices",
    )
    _require(
        int(inv.min().item()) >= 0 and int(inv.max().item()) < expected_len,
        "inv_permute_mapping contains out-of-range indices",
    )
    ident = torch.arange(expected_len, device=device, dtype=torch.int64)
    _require(
        torch.equal(inv.index_select(0, perm), ident),
        "inv_permute_mapping is not the inverse of permute_mapping (inv[perm] != arange)",
    )
    _require(
        torch.equal(perm.index_select(0, inv), ident),
        "permute_mapping is not the inverse of inv_permute_mapping (perm[inv] != arange)",
    )


def dispatch_modality_mapping(modality_mapping: torch.Tensor) -> torch.Tensor:
    """Map raw modality tags into dispatch groups (``TIME`` folds into ``TEXT``)."""
    mm = _require_int_1d(modality_mapping, "modality_mapping").to(torch.int64)
    if mm.numel() > 0:
        min_tag = int(mm.min().item())
        max_tag = int(mm.max().item())
        _require(
            min_tag >= int(Modality.VIDEO) and max_tag <= int(Modality.TIME),
            "modality_mapping contains invalid tag(s) outside [0, 3]: "
            f"min={min_tag}, max={max_tag}",
        )
    mapped = mm.clone()
    mapped[mapped == int(Modality.TIME)] = int(Modality.TEXT)
    return mapped.contiguous()


@dataclass(frozen=True)
class PackedSegment:
    """Canonical slice descriptor for one logical segment inside a packed batch."""

    index: int
    name: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class ModalityPermutation:
    """Stable modality-grouped permutation and exact inverse over valid packed tokens."""

    permute_mapping: torch.Tensor
    inv_permute_mapping: torch.Tensor
    modality_counts: tuple[int, int, int]
    modality_offsets: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        _require(
            len(self.modality_counts) == DISPATCH_MODALITY_COUNT,
            f"modality_counts must have length {DISPATCH_MODALITY_COUNT}",
        )
        _require(
            len(self.modality_offsets) == DISPATCH_MODALITY_COUNT + 1,
            f"modality_offsets must have length {DISPATCH_MODALITY_COUNT + 1}",
        )
        expected = sum(int(c) for c in self.modality_counts)
        _require(
            self.modality_offsets[0] == 0 and self.modality_offsets[-1] == expected,
            f"inconsistent modality_offsets {self.modality_offsets} for counts "
            f"{self.modality_counts}",
        )
        for idx, count in enumerate(self.modality_counts):
            _require(count >= 0, f"modality count at index {idx} must be non-negative")
            _require(
                self.modality_offsets[idx + 1] - self.modality_offsets[idx] == count,
                f"modality_offsets gap at index {idx} does not match count {count}",
            )
        _validate_permutation_pair(self.permute_mapping, self.inv_permute_mapping, expected)


def compute_modality_permutation(modality_mapping: torch.Tensor) -> ModalityPermutation:
    """Compute stable ``[VIDEO | AUDIO | TEXT+TIME]`` permutation and exact inverse."""
    mapped = dispatch_modality_mapping(modality_mapping)
    total = int(mapped.numel())
    counts: list[int] = []
    offsets: list[int] = [0]
    for group in range(DISPATCH_MODALITY_COUNT):
        cnt = int((mapped == group).sum().item())
        counts.append(cnt)
        offsets.append(offsets[-1] + cnt)

    if total == 0:
        empty = torch.empty((0,), device=mapped.device, dtype=torch.int64)
        return ModalityPermutation(
            permute_mapping=empty,
            inv_permute_mapping=empty.clone(),
            modality_counts=(0, 0, 0),
            modality_offsets=(0, 0, 0, 0),
        )

    # Stable sort preserves original segment and within-segment token order per modality.
    permute_mapping = torch.argsort(mapped, stable=True).to(torch.int64).contiguous()
    inv_permute_mapping = torch.empty_like(permute_mapping)
    inv_permute_mapping.scatter_(
        0,
        permute_mapping,
        torch.arange(total, device=mapped.device, dtype=torch.int64),
    )
    return ModalityPermutation(
        permute_mapping=permute_mapping,
        inv_permute_mapping=inv_permute_mapping,
        modality_counts=(counts[0], counts[1], counts[2]),
        modality_offsets=(offsets[0], offsets[1], offsets[2], offsets[3]),
    )


def permute_tokens(
    tensor: torch.Tensor, perm: ModalityPermutation, *, dim: int = 0
) -> torch.Tensor:
    """Gather valid canonical tokens into modality-grouped permuted order."""
    _require(isinstance(tensor, torch.Tensor), "tensor must be a torch.Tensor")
    axis = dim if dim >= 0 else tensor.ndim + dim
    _require(0 <= axis < tensor.ndim, f"invalid dim {dim} for shape {tuple(tensor.shape)}")
    expected = int(perm.permute_mapping.numel())
    _require(
        tensor.shape[axis] == expected,
        f"tensor dim {axis} length {tensor.shape[axis]} != permute_mapping length {expected}",
    )
    idx = perm.permute_mapping.to(device=tensor.device, dtype=torch.int64)
    return tensor.index_select(axis, idx).contiguous()


def unpermute_tokens(
    permuted: torch.Tensor, perm: ModalityPermutation, *, dim: int = 0
) -> torch.Tensor:
    """Restore modality-grouped permuted tokens back to canonical segment order."""
    _require(isinstance(permuted, torch.Tensor), "permuted must be a torch.Tensor")
    axis = dim if dim >= 0 else permuted.ndim + dim
    _require(0 <= axis < permuted.ndim, f"invalid dim {dim} for shape {tuple(permuted.shape)}")
    expected = int(perm.inv_permute_mapping.numel())
    _require(
        permuted.shape[axis] == expected,
        f"permuted dim {axis} length {permuted.shape[axis]} != "
        f"inv_permute_mapping length {expected}",
    )
    idx = perm.inv_permute_mapping.to(device=permuted.device, dtype=torch.int64)
    return permuted.index_select(axis, idx).contiguous()


@dataclass(frozen=True)
class PackedLayoutContract:
    """Validated packed layout, segment boundaries, padding mask, and modality inverse map."""

    cu_seqlens: torch.Tensor
    modality_mapping: torch.Tensor
    total_tokens: int
    segment_names: tuple[str, ...]
    permutation: ModalityPermutation
    valid_mask: torch.Tensor

    @property
    def num_segments(self) -> int:
        return int(self.cu_seqlens.numel()) - 1

    @property
    def total_valid_tokens(self) -> int:
        return int(self.cu_seqlens[-1].item())

    @property
    def pad_tokens(self) -> int:
        return self.total_tokens - self.total_valid_tokens

    @property
    def segments(self) -> tuple[PackedSegment, ...]:
        cu = self.cu_seqlens.detach().cpu().tolist()
        return tuple(
            PackedSegment(index=i, name=self.segment_names[i], start=int(cu[i]), end=int(cu[i + 1]))
            for i in range(self.num_segments)
        )

    def segment_by_name(self, name: str) -> PackedSegment:
        for seg in self.segments:
            if seg.name == name:
                return seg
        raise PackedLayoutError(f"unknown segment name {name!r}; available: {self.segment_names}")


def build_packed_layout(
    cu_seqlens: torch.Tensor,
    modality_mapping: torch.Tensor,
    *,
    total_tokens: int | None = None,
    segment_names: Sequence[str] | None = None,
    pad_modality_id: int | None = None,
    inv_permute_mapping: torch.Tensor | None = None,
) -> PackedLayoutContract:
    """Validate offsets, tags, padding, and inverse mapping into a ``PackedLayoutContract``."""
    cu, valid_tokens = _validate_cu_seqlens(cu_seqlens)
    num_segments = int(cu.numel()) - 1

    if total_tokens is None:
        _require(
            int(modality_mapping.numel()) == valid_tokens,
            f"cu_seqlens[-1] ({valid_tokens}) must equal modality_mapping length "
            f"({int(modality_mapping.numel())}) when total_tokens is omitted",
        )
        resolved_total = valid_tokens
    else:
        _require(
            isinstance(total_tokens, int) and not isinstance(total_tokens, bool),
            f"total_tokens must be an int, got {type(total_tokens).__name__}",
        )
        _check_int32_length(total_tokens, "total_tokens")
        _require(
            total_tokens >= valid_tokens,
            f"total_tokens ({total_tokens}) < cu_seqlens[-1] ({valid_tokens})",
        )
        resolved_total = total_tokens

    valid_mm = _validate_modality_tags(
        modality_mapping,
        expected_valid_tokens=valid_tokens,
        total_tokens=resolved_total,
        pad_modality_id=pad_modality_id,
    )
    _require(
        valid_mm.device == cu.device or cu.device.type == "cpu" or valid_mm.device.type == "cpu",
        f"cu_seqlens ({cu.device}) and modality_mapping ({valid_mm.device}) are on different GPUs",
    )
    device = valid_mm.device
    cu = cu.to(device)

    if segment_names is None:
        names = tuple(f"segment_{i}" for i in range(num_segments))
    else:
        names = tuple(segment_names)
        _require(
            len(names) == num_segments,
            f"expected {num_segments} segment_names, got {len(names)}",
        )
        _require(len(set(names)) == len(names), f"duplicate segment_names: {names}")

    perm = compute_modality_permutation(valid_mm)
    if inv_permute_mapping is not None:
        _validate_permutation_pair(perm.permute_mapping, inv_permute_mapping, valid_tokens)
        _require(
            torch.equal(
                inv_permute_mapping.to(device=device, dtype=torch.int64), perm.inv_permute_mapping
            ),
            "provided inv_permute_mapping does not match canonical stable modality ordering",
        )

    valid_mask = torch.zeros((resolved_total,), device=device, dtype=torch.bool)
    if valid_tokens > 0:
        valid_mask[:valid_tokens] = True

    return PackedLayoutContract(
        cu_seqlens=cu,
        modality_mapping=valid_mm,
        total_tokens=resolved_total,
        segment_names=names,
        permutation=perm,
        valid_mask=valid_mask,
    )


def branch_permuted_positions(layout: PackedLayoutContract, branch_idx: int) -> torch.Tensor:
    """Return ``inv_permute_mapping[start:end]`` for one segment (matches row 03)."""
    _require(
        isinstance(branch_idx, int) and not isinstance(branch_idx, bool),
        f"branch_idx must be an int, got {type(branch_idx).__name__}",
    )
    _require(
        0 <= branch_idx < layout.num_segments,
        f"branch_idx {branch_idx} out of range [0, {layout.num_segments})",
    )
    seg = layout.segments[branch_idx]
    return layout.permutation.inv_permute_mapping[seg.start : seg.end].contiguous()


def extract_branch_tensor(
    tensor: torch.Tensor,
    layout: PackedLayoutContract,
    branch_idx: int,
    *,
    order: str = "orig",
) -> torch.Tensor:
    """Extract one segment from a packed tensor in ``orig``, ``perm``, or ``perm_axis1`` order."""
    _require(isinstance(tensor, torch.Tensor), "tensor must be a torch.Tensor")
    seg = layout.segments[branch_idx] if 0 <= branch_idx < layout.num_segments else None
    _require(seg is not None, f"branch_idx {branch_idx} out of range [0, {layout.num_segments})")
    assert seg is not None
    if order == "orig":
        _require(
            tensor.shape[0] in (layout.total_valid_tokens, layout.total_tokens),
            f"orig tensor leading dim {tensor.shape[0]} inconsistent with layout "
            f"(valid={layout.total_valid_tokens}, total={layout.total_tokens})",
        )
        return tensor[seg.start : seg.end].contiguous()
    positions = branch_permuted_positions(layout, branch_idx).to(device=tensor.device)
    if order == "perm":
        _require(
            tensor.shape[0] == layout.total_valid_tokens,
            f"perm tensor leading dim {tensor.shape[0]} != valid tokens "
            f"({layout.total_valid_tokens})",
        )
        return tensor.index_select(0, positions).contiguous()
    if order == "perm_axis1":
        _require(
            tensor.ndim >= 2 and tensor.shape[1] == layout.total_valid_tokens,
            f"perm_axis1 tensor dim-1 inconsistent with valid tokens ({layout.total_valid_tokens})",
        )
        return tensor.index_select(1, positions).contiguous()
    raise PackedLayoutError(f"unknown order {order!r}; expected 'orig', 'perm', or 'perm_axis1'")


@dataclass(frozen=True)
class PackedBatch:
    """Packed token buffer together with its validated layout and optional metadata."""

    tokens: torch.Tensor
    layout: PackedLayoutContract
    coords_mapping: torch.Tensor | None = None
    time_token_sequence: torch.Tensor | None = None


def _cat_with_right_pad(
    tensors: Sequence[torch.Tensor],
    *,
    total_tokens: int,
    valid_tokens: int,
) -> torch.Tensor:
    """Concatenate segment tensors along dim 0 with optional zero right-padding.

    Always routes through ``torch.cat`` so even all-empty batches (with or
    without right-padding) preserve autograd connectivity to every input tensor
    with matching zero-shape gradients.
    """
    cat = torch.cat(list(tensors), dim=0)
    if total_tokens == valid_tokens:
        return cat.contiguous()
    pad = torch.zeros(
        (total_tokens - valid_tokens, *cat.shape[1:]),
        device=cat.device,
        dtype=cat.dtype,
    )
    return torch.cat([cat, pad], dim=0).contiguous()


def pack_segments(
    segments: Sequence[torch.Tensor],
    *,
    modality_mappings: Sequence[torch.Tensor],
    segment_names: Sequence[str] | None = None,
    pad_to: int | None = None,
    coords_mappings: Sequence[torch.Tensor] | None = None,
    time_token_sequences: Sequence[torch.Tensor] | None = None,
) -> PackedBatch:
    """Pack variable-length segments with optional right-padding into a ``PackedBatch``.

    Backward contract: ``tokens`` (and optional ``coords_mapping`` /
    ``time_token_sequence``) are assembled via ``torch.cat`` with an optional
    zero right-padding tail, so autograd remains connected to every input
    segment—including all-empty batches with or without ``pad_to``—producing
    matching zero-shape gradients for empty segments. Cumulative token lengths
    and ``pad_to`` must fit within ``int32``.
    """
    _require(len(segments) >= 1, "pack_segments requires at least one segment")
    _require(
        len(modality_mappings) == len(segments),
        f"modality_mappings count ({len(modality_mappings)}) != segments count ({len(segments)})",
    )
    if coords_mappings is not None:
        _require(
            len(coords_mappings) == len(segments),
            f"coords_mappings count ({len(coords_mappings)}) != segments count ({len(segments)})",
        )
    if time_token_sequences is not None:
        _require(
            len(time_token_sequences) == len(segments),
            f"time_token_sequences count ({len(time_token_sequences)}) != "
            f"segments count ({len(segments)})",
        )

    ref_seg = segments[0]
    _require(
        isinstance(ref_seg, torch.Tensor) and ref_seg.ndim >= 1, "segments must be >= 1-D tensors"
    )
    tail_shape = ref_seg.shape[1:]
    dtype = ref_seg.dtype
    device = ref_seg.device

    cu_list = [0]
    for i, (seg, mm) in enumerate(zip(segments, modality_mappings)):
        _require(isinstance(seg, torch.Tensor), f"segment {i} must be a torch.Tensor")
        _require(
            seg.shape[1:] == tail_shape and seg.dtype == dtype and seg.device == device,
            f"segment {i} shape/dtype/device mismatch: got {tuple(seg.shape)} {seg.dtype} "
            f"{seg.device}, expected (*, {tuple(tail_shape)}) {dtype} {device}",
        )
        mm_1d = _require_int_1d(mm, f"modality_mappings[{i}]")
        _require(
            mm_1d.numel() == seg.shape[0],
            f"modality_mappings[{i}] length {mm_1d.numel()} != segment {i} length {seg.shape[0]}",
        )
        if coords_mappings is not None:
            cm = coords_mappings[i]
            _require(
                isinstance(cm, torch.Tensor) and cm.shape[0] == seg.shape[0],
                f"coords_mappings[{i}] length mismatch vs segment {i} ({seg.shape[0]})",
            )
        if time_token_sequences is not None:
            ts = time_token_sequences[i]
            _require(
                isinstance(ts, torch.Tensor) and ts.shape[0] == seg.shape[0],
                f"time_token_sequences[{i}] length mismatch vs segment {i} ({seg.shape[0]})",
            )
        next_cu = cu_list[-1] + int(seg.shape[0])
        _check_int32_length(next_cu, "cumulative packed token count")
        cu_list.append(next_cu)

    valid_tokens = cu_list[-1]
    if pad_to is None:
        total_tokens = valid_tokens
    else:
        _require(
            isinstance(pad_to, int) and not isinstance(pad_to, bool) and pad_to >= 0,
            f"pad_to must be a non-negative int, got {pad_to!r}",
        )
        _check_int32_length(pad_to, "pad_to")
        _require(
            pad_to >= valid_tokens,
            f"pad_to ({pad_to}) is smaller than total valid tokens ({valid_tokens})",
        )
        total_tokens = pad_to

    cu = torch.tensor(cu_list, device=device, dtype=torch.int32)
    mm_cat = torch.cat([m.to(device=device, dtype=torch.int32) for m in modality_mappings], dim=0)
    layout = build_packed_layout(cu, mm_cat, total_tokens=total_tokens, segment_names=segment_names)

    packed = _cat_with_right_pad(
        segments,
        total_tokens=total_tokens,
        valid_tokens=valid_tokens,
    )

    packed_coords: torch.Tensor | None = None
    if coords_mappings is not None:
        packed_coords = _cat_with_right_pad(
            coords_mappings,
            total_tokens=total_tokens,
            valid_tokens=valid_tokens,
        )

    packed_time: torch.Tensor | None = None
    if time_token_sequences is not None:
        packed_time = _cat_with_right_pad(
            time_token_sequences,
            total_tokens=total_tokens,
            valid_tokens=valid_tokens,
        )

    return PackedBatch(
        tokens=packed,
        layout=layout,
        coords_mapping=packed_coords,
        time_token_sequence=packed_time,
    )


def validate_zero_padding(packed: torch.Tensor, layout: PackedLayoutContract) -> None:
    """Reject nonzero or NaN values inside the right-padding tail of *packed*."""
    _require(
        isinstance(packed, torch.Tensor) and packed.ndim >= 1, "packed must be a >= 1-D tensor"
    )
    if packed.shape[0] <= layout.total_valid_tokens:
        return
    pad = packed[layout.total_valid_tokens :]
    if pad.numel() == 0:
        return
    _require(
        bool((pad == 0).all().item()),
        "packed padding rows must be strictly zero (found nonzero or NaN entries)",
    )


def unpack_segments(
    packed: torch.Tensor,
    layout: PackedLayoutContract,
    *,
    check_padding: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Split a packed tensor back into its canonical per-segment tensors (excluding padding)."""
    _require(
        isinstance(packed, torch.Tensor) and packed.ndim >= 1, "packed must be a >= 1-D tensor"
    )
    _require(
        packed.shape[0] in (layout.total_valid_tokens, layout.total_tokens),
        f"packed leading dim {packed.shape[0]} inconsistent with layout "
        f"(valid={layout.total_valid_tokens}, total={layout.total_tokens})",
    )
    if check_padding:
        validate_zero_padding(packed, layout)
    return tuple(packed[seg.start : seg.end].contiguous() for seg in layout.segments)


def layout_evidence_records(layout: PackedLayoutContract) -> dict[str, TensorRecord]:
    """Produce row 04 ``TensorRecord`` entries capturing the packed layout hashes."""
    return {
        "packed_layout.cu_seqlens": TensorRecord.from_tensor(
            layout.cu_seqlens.detach().cpu(),
            key="packed_layout.cu_seqlens",
            modality="shared",
        ),
        "packed_layout.modality_mapping": TensorRecord.from_tensor(
            layout.modality_mapping.detach().cpu(),
            key="packed_layout.modality_mapping",
            modality="shared",
        ),
        "packed_layout.permute_mapping": TensorRecord.from_tensor(
            layout.permutation.permute_mapping.detach().cpu(),
            key="packed_layout.permute_mapping",
            modality="shared",
        ),
        "packed_layout.inv_permute_mapping": TensorRecord.from_tensor(
            layout.permutation.inv_permute_mapping.detach().cpu(),
            key="packed_layout.inv_permute_mapping",
            modality="shared",
        ),
    }


def build_official_t2va_layout(
    *,
    video_tokens: int,
    audio_tokens: int,
    text_tokens_by_branch: Sequence[int],
    device: str | torch.device = "cpu",
) -> PackedLayoutContract:
    """Construct the canonical T2VA packed layout matching row 03 ``Magi2DataProxy`` ordering.

    Each CFG branch places tokens in ``[VIDEO, AUDIO, TEXT]`` order.
    """
    _require(
        isinstance(video_tokens, int)
        and not isinstance(video_tokens, bool)
        and video_tokens >= 0
        and isinstance(audio_tokens, int)
        and not isinstance(audio_tokens, bool)
        and audio_tokens >= 0,
        "video/audio token counts must be non-negative ints",
    )
    _require(len(text_tokens_by_branch) >= 1, "text_tokens_by_branch must be non-empty")
    cu_vals = [0]
    for txt_len in text_tokens_by_branch:
        _require(
            isinstance(txt_len, int) and not isinstance(txt_len, bool) and txt_len >= 0,
            f"text token count must be a non-negative int, got {txt_len!r}",
        )
        next_cu = cu_vals[-1] + video_tokens + audio_tokens + txt_len
        _check_int32_length(next_cu, "cumulative official T2VA token count")
        cu_vals.append(next_cu)
    mm_parts: list[torch.Tensor] = []
    for txt_len in text_tokens_by_branch:
        seg_mm = torch.cat(
            [
                torch.full((video_tokens,), int(Modality.VIDEO), device=device, dtype=torch.int32),
                torch.full((audio_tokens,), int(Modality.AUDIO), device=device, dtype=torch.int32),
                torch.full((txt_len,), int(Modality.TEXT), device=device, dtype=torch.int32),
            ],
            dim=0,
        )
        mm_parts.append(seg_mm)
    cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
    mm = torch.cat(mm_parts, dim=0)
    names = CFG_BRANCHES if len(text_tokens_by_branch) == len(CFG_BRANCHES) else None
    return build_packed_layout(cu, mm, segment_names=names)


def validate_official_fixture_request(
    request: FixtureRequest,
    *,
    modality_mapping: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    gather_indices: Mapping[str, torch.Tensor] | None = None,
) -> PackedLayoutContract:
    """Validate a captured row 03 ``FixtureRequest`` against the packed-layout contract."""
    meta = request.packed_metadata
    branches = tuple(meta.get("branches") or CFG_BRANCHES)
    _require(branches == CFG_BRANCHES, f"expected CFG branches {CFG_BRANCHES}, got {branches}")

    v_shape = meta["video_latent_shape"]
    a_shape = meta["audio_latent_shape"]
    video_tokens = int(v_shape[2]) * int(v_shape[3]) * int(v_shape[4])
    audio_tokens = int(a_shape[1])
    pos_text_len = int(request.sealed_tensors["positive_text"].record.shape[1])
    neg_text_len = int(request.sealed_tensors["negative_text"].record.shape[1])

    expected_layout = build_official_t2va_layout(
        video_tokens=video_tokens,
        audio_tokens=audio_tokens,
        text_tokens_by_branch=(pos_text_len, neg_text_len),
    )

    sealed_total = int(request.sealed_tensors["token_sequence"].record.shape[0])
    _require(
        sealed_total == expected_layout.total_valid_tokens,
        f"seed {request.seed} token_sequence length {sealed_total} != expected "
        f"{expected_layout.total_valid_tokens}",
    )
    _require(
        int(request.sealed_tensors["modality_mapping"].record.shape[0]) == sealed_total,
        f"seed {request.seed} modality_mapping length mismatch",
    )
    _require(
        int(request.sealed_tensors["coords_mapping"].record.shape[0]) == sealed_total,
        f"seed {request.seed} coords_mapping length mismatch",
    )
    _require(
        int(request.sealed_tensors["time_token_sequence"].record.shape[0]) == sealed_total,
        f"seed {request.seed} time_token_sequence length mismatch",
    )
    _require(
        tuple(request.sealed_tensors["cu_seqlens"].record.shape) == (len(CFG_BRANCHES) + 1,),
        f"seed {request.seed} cu_seqlens shape mismatch",
    )

    layout = expected_layout
    if modality_mapping is not None or cu_seqlens is not None:
        _require(
            modality_mapping is not None and cu_seqlens is not None,
            "provide both modality_mapping and cu_seqlens when verifying raw request tensors",
        )
        assert modality_mapping is not None and cu_seqlens is not None
        layout = build_packed_layout(cu_seqlens, modality_mapping, total_tokens=sealed_total)
        _require(
            torch.equal(layout.cu_seqlens.cpu(), expected_layout.cu_seqlens.cpu()),
            f"seed {request.seed} cu_seqlens {layout.cu_seqlens.tolist()} != expected "
            f"{expected_layout.cu_seqlens.tolist()}",
        )
        _require(
            layout.permutation.modality_counts == expected_layout.permutation.modality_counts,
            f"seed {request.seed} modality counts mismatch: "
            f"{layout.permutation.modality_counts} vs "
            f"{expected_layout.permutation.modality_counts}",
        )

    records = layout_evidence_records(layout)
    expected_cu_sha = request.sealed_tensors["cu_seqlens"].record.sha256
    got_cu_sha = records["packed_layout.cu_seqlens"].sha256
    _require(
        got_cu_sha == expected_cu_sha,
        f"seed {request.seed} cu_seqlens SHA-256 mismatch: {got_cu_sha} != {expected_cu_sha}",
    )
    expected_mm_sha = request.sealed_tensors["modality_mapping"].record.sha256
    got_mm_sha = records["packed_layout.modality_mapping"].sha256
    _require(
        got_mm_sha == expected_mm_sha,
        f"seed {request.seed} modality_mapping SHA-256 mismatch: "
        f"{got_mm_sha} != {expected_mm_sha}",
    )

    if gather_indices is not None:
        for branch_idx, branch_name in enumerate(CFG_BRANCHES):
            _require(
                branch_name in gather_indices,
                f"missing gather_indices entry for branch {branch_name!r}",
            )
            got = gather_indices[branch_name].detach().to(device="cpu", dtype=torch.int64)
            want = branch_permuted_positions(layout, branch_idx).cpu()
            _require(
                torch.equal(got, want),
                f"seed {request.seed} branch {branch_name!r} gather indices do not match "
                "canonical inv_permute_mapping slice",
            )

    return layout


__all__ = [
    "DISPATCH_MODALITY_COUNT",
    "LAYOUT_SCHEMA_VERSION",
    "Modality",
    "ModalityPermutation",
    "PackedBatch",
    "PackedLayoutContract",
    "PackedLayoutError",
    "PackedSegment",
    "ROW_NAME",
    "ROW_NUMBER",
    "VALID_MODALITY_IDS",
    "branch_permuted_positions",
    "build_official_t2va_layout",
    "build_packed_layout",
    "compute_modality_permutation",
    "dispatch_modality_mapping",
    "extract_branch_tensor",
    "layout_evidence_records",
    "pack_segments",
    "permute_tokens",
    "unpack_segments",
    "validate_official_fixture_request",
    "validate_zero_padding",
]
