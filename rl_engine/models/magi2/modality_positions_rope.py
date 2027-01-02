# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview modality position tables and RoPE phase inputs (RFC #1114 row 07).

Implements the pure position/phase contract of SandAI ``MAGI-2-preview`` at
revision ``073c84f2102ec3c9287623113a103c14402770ad``:

- ``get_coords`` builds the 9-column coordinate table
  ``(t, h, w, T, H, W, ref_T, ref_H, ref_W)`` for a feature grid.
- ``SingleData`` coordinates concatenate video, audio and text blocks (plus
  optional reference-image special tokens/patches and a time token). Video uses
  ``(t_steps, h_steps, w_steps)`` with reference ``(t_steps, 32, 32)`` for
  ``spatial_rope_interpolation="inter"`` and the feature-grid shape for
  ``"extra"``. Audio uses ``ref_T = ceil_div(audio_len, 8)``; text is time
  shifted to ``[-text_len, -1]``.
- ``ElementWiseFourierEmbed`` maps the coordinates to FP32 RoPE phases with
  ``bands = freq_bands(head_dim // 8, temperature=10000.0, step=1)`` and
  returns ``[L, 6 * bands]`` as ``[sin(time, h, w), cos(time, h, w)]`` per row,
  which is the exact layout consumed by ``Attention`` via
  ``rope.tensor_split(2, -1)``.

Declared casts: coordinates and RoPE phases are FP32. The input token dtype is
FP32 in the released T2VA path; no implicit BF16/FP16 phase cast is performed.
Row 06 (``packed_layout``) owns segment offsets/permutations; this module builds
coordinates from per-branch layout metadata and can validate its layout against a
``PackedLayoutContract``-shaped object without importing it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

ROW_NUMBER = "07"
ROW_NAME = "modality_positions_rope"

DEFAULT_HEAD_DIM = 128
DEFAULT_ROPE_TEMPERATURE = 10000.0
COORD_COLUMNS = 9
COORD_COLUMNS_482B = 10
POSITION_LAYOUT_PREVIEW = "preview"
POSITION_LAYOUT_482B = "magi2_482b"
_POSITION_LAYOUTS = (POSITION_LAYOUT_PREVIEW, POSITION_LAYOUT_482B)
MAGI2_482B_NUM_BANDS = 12
MAGI2_482B_ROTARY_CHANNELS = 2 * 4 * MAGI2_482B_NUM_BANDS
_VIDEO_COLUMNS = 3
_TIME_TOKEN_COORDS = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
_SPATIAL_INTERPOLATIONS = ("extra", "inter")


class ModalityPositionsError(ValueError):
    """Raised when position metadata, coordinates, or RoPE phases violate the contract."""


def _raise_482b_unimplemented() -> None:
    raise NotImplementedError(
        "magi2_482b position tables (RFC #1654 row 06) are owned by the row 06 task; "
        "row 07 reserves only the interface"
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ModalityPositionsError(message)


def _check_positive_int(value: object, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{name} must be an int, got {type(value).__name__}",
    )
    assert isinstance(value, int)
    _require(value > 0, f"{name} must be positive, got {value}")
    return value


def _check_nonnegative_int(value: object, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{name} must be an int, got {type(value).__name__}",
    )
    assert isinstance(value, int)
    _require(value >= 0, f"{name} must be non-negative, got {value}")
    return value


def _check_int_triple(value: object, name: str) -> tuple[int, int, int]:
    _require(
        isinstance(value, (tuple, list)) and len(value) == 3,
        f"{name} must be a 3-tuple of ints, got {value!r}",
    )
    assert isinstance(value, (tuple, list))
    return (
        _check_nonnegative_int(value[0], f"{name}[0]"),
        _check_nonnegative_int(value[1], f"{name}[1]"),
        _check_nonnegative_int(value[2], f"{name}[2]"),
    )


@dataclass(frozen=True)
class RefImagePositionSpec:
    """One conditioning image's position contribution (row 31 I2VA support)."""

    token_count: int
    feat_shape: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _check_positive_int(self.token_count, "token_count")
        if self.feat_shape is not None:
            _require(
                isinstance(self.feat_shape, (tuple, list)) and len(self.feat_shape) == 2,
                f"feat_shape must be a 2-tuple, got {self.feat_shape!r}",
            )
            assert isinstance(self.feat_shape, (tuple, list))
            _check_positive_int(self.feat_shape[0], "feat_shape[0]")
            _check_positive_int(self.feat_shape[1], "feat_shape[1]")
            _require(
                self.token_count <= self.feat_shape[0] * self.feat_shape[1],
                f"token_count ({self.token_count}) exceeds feat_shape area "
                f"({self.feat_shape[0] * self.feat_shape[1]})",
            )

    def resolved_feat_shape(self) -> tuple[int, int]:
        if self.feat_shape is not None:
            return int(self.feat_shape[0]), int(self.feat_shape[1])
        side = int(math.ceil(math.sqrt(self.token_count)))
        return side, side


@dataclass(frozen=True)
class BranchPositionSpec:
    """Per-branch video/audio/text (and optional ref-image/time) layout metadata."""

    video_shape: tuple[int, int, int]
    audio_len: int
    text_len: int
    spatial_rope_interpolation: str = "extra"
    ref_images: tuple[RefImagePositionSpec, ...] = ()
    add_time_token: bool = False

    def __post_init__(self) -> None:
        _check_int_triple(self.video_shape, "video_shape")
        _check_nonnegative_int(self.audio_len, "audio_len")
        _check_nonnegative_int(self.text_len, "text_len")
        _require(
            self.spatial_rope_interpolation in _SPATIAL_INTERPOLATIONS,
            f"spatial_rope_interpolation must be one of {_SPATIAL_INTERPOLATIONS}, "
            f"got {self.spatial_rope_interpolation!r}",
        )
        _require(
            isinstance(self.ref_images, tuple)
            and all(isinstance(ref, RefImagePositionSpec) for ref in self.ref_images),
            "ref_images must be a tuple of RefImagePositionSpec",
        )
        _require(isinstance(self.add_time_token, bool), "add_time_token must be a bool")

    @property
    def video_tokens(self) -> int:
        t, h, w = self.video_shape
        return t * h * w

    def total_tokens(self) -> int:
        total = self.video_tokens + self.audio_len + self.text_len
        total += sum(1 + ref.token_count for ref in self.ref_images)
        total += 1 if self.add_time_token else 0
        return total


@dataclass(frozen=True)
class ModalityPositions:
    """Canonical packed coordinate table, modality tags, and branch offsets."""

    coords: Tensor
    modality_mapping: Tensor
    cu_seqlens: Tensor
    branch_token_counts: tuple[int, ...]

    @property
    def total_tokens(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_branches(self) -> int:
        return len(self.branch_token_counts)


@dataclass(frozen=True)
class PositionTables482B:
    """Reserved interface for MAGI-2 482B valid-row position tables (RFC #1654 row 06).

    ``coords`` keeps valid rows, while ``tables`` has shape ``[L, 96]``:
    four axes of 12 bands give 48 ``sin`` values followed by 48 ``cos`` values.
    """

    coords: Tensor
    tables: Tensor
    valid_tokens: int
    total_tokens: int

    @property
    def sin(self) -> Tensor:
        return self.tables[:, : self.tables.shape[1] // 2]

    @property
    def cos(self) -> Tensor:
        return self.tables[:, self.tables.shape[1] // 2 :]


def get_coords(
    shape: tuple[int, int, int],
    ref_feat_shape: tuple[int, int, int],
    *,
    offset_thw: tuple[float, float, float] = (0.0, 0.0, 0.0),
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    time_positions: Tensor | None = None,
) -> Tensor:
    """Build ``[T*H*W, 9]`` coordinates matching SandAI ``get_coords``."""
    _require(
        dtype == torch.float32,
        f"get_coords declares float32 coordinates, got dtype {dtype}; "
        "cast inputs explicitly instead of changing the coordinate dtype",
    )
    ori_t, ori_h, ori_w = _check_int_triple(shape, "shape")
    ref_t, ref_h, ref_w = _check_int_triple(ref_feat_shape, "ref_feat_shape")
    _require(
        isinstance(offset_thw, (tuple, list)) and len(offset_thw) == 3,
        f"offset_thw must be a 3-tuple, got {offset_thw!r}",
    )
    _require(
        all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            for item in offset_thw
        ),
        f"offset_thw entries must be finite numbers, got {offset_thw!r}",
    )
    offset_t, offset_h, offset_w = (float(item) for item in offset_thw)
    if time_positions is None:
        time_rng = torch.arange(ori_t, device=device, dtype=dtype) + offset_t
    else:
        _require(
            isinstance(time_positions, Tensor) and time_positions.ndim == 1,
            "time_positions must be a 1-D tensor",
        )
        assert isinstance(time_positions, Tensor)
        _require(
            time_positions.numel() == ori_t,
            f"time_positions length {time_positions.numel()} != ori_t {ori_t}",
        )
        time_rng = time_positions.to(device=device, dtype=dtype) + offset_t
    height_rng = torch.arange(ori_h, device=device, dtype=dtype) + offset_h
    width_rng = torch.arange(ori_w, device=device, dtype=dtype) + offset_w

    time_grid, height_grid, width_grid = torch.meshgrid(
        time_rng, height_rng, width_rng, indexing="ij"
    )
    coords_grid = torch.stack([time_grid, height_grid, width_grid], dim=-1)
    coords_flat = coords_grid.reshape(-1, 3)
    meta = torch.tensor(
        [ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], device=device, dtype=dtype
    ).expand(coords_flat.shape[0], -1)
    return torch.cat([coords_flat, meta], dim=-1)


def freq_bands(
    num_bands: int,
    *,
    temperature: float = DEFAULT_ROPE_TEMPERATURE,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return the inverse-frequency bands used by ``ElementWiseFourierEmbed``."""
    _check_positive_int(num_bands, "num_bands")
    _require(
        isinstance(temperature, (int, float))
        and not isinstance(temperature, bool)
        and math.isfinite(float(temperature))
        and float(temperature) > 0.0,
        f"temperature must be positive and finite, got {temperature!r}",
    )
    exp = torch.arange(0, num_bands, dtype=torch.int64, device=device).to(torch.float32) / num_bands
    return 1.0 / (float(temperature) ** exp)


def elementwise_fourier_embed(
    coords: Tensor,
    dim: int,
    *,
    temperature: float = DEFAULT_ROPE_TEMPERATURE,
    in_pixels: bool = False,
    out_dtype: torch.dtype = torch.float32,
    num_bands: int | None = None,
    position_layout: str = POSITION_LAYOUT_PREVIEW,
) -> Tensor:
    """Map ``[L, 9]`` Preview coordinates to FP32 RoPE phases matching SandAI.

    The returned tensor has shape ``[L, 6 * (dim // 8)]``:
    ``[sin(time, h, w), cos(time, h, w)]`` with each axis contributing
    ``dim // 8`` bands. ``position_layout="magi2_482b"`` reserves the RFC #1654
    row 06 four-axis interface; its implementation belongs to that task.
    """
    _require(
        position_layout in _POSITION_LAYOUTS,
        f"position_layout must be one of {_POSITION_LAYOUTS}, got {position_layout!r}",
    )
    if position_layout == POSITION_LAYOUT_482B:
        _raise_482b_unimplemented()
    _require(isinstance(coords, Tensor), "coords must be a torch.Tensor")
    _require(
        coords.ndim == 2 and coords.shape[1] == COORD_COLUMNS,
        f"coords must have shape [L, {COORD_COLUMNS}], got {tuple(coords.shape)}",
    )
    _require(
        coords.dtype == torch.float32,
        f"coords must be float32 (declared cast), got {coords.dtype}",
    )
    _require(_check_positive_int(dim, "dim") % 8 == 0, f"dim must be a multiple of 8, got {dim}")
    _require(
        not in_pixels,
        "in_pixels=True is not implemented by the released ElementWiseFourierEmbed",
    )
    _require(
        out_dtype == torch.float32,
        f"RoPE phases declare float32 output, got {out_dtype}",
    )
    if num_bands is None:
        num_bands = dim // 8
    else:
        num_bands = _check_positive_int(num_bands, "num_bands")

    coords_xyz = coords[:, :3]
    sizes = coords[:, 3:6]
    refs = coords[:, 6:9]
    scales = (refs - 1.0) / (sizes - 1.0)
    both_one = (refs == 1.0) & (sizes == 1.0)
    scales = scales.masked_fill(both_one, 1.0)
    _require(
        bool(torch.isfinite(scales).all().item()),
        "coordinate scales contain NaN/Inf; sizes/refs must satisfy the released contract",
    )
    centers = (sizes - 1.0) / 2.0
    centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=1)
    bands = freq_bands(num_bands, temperature=temperature, device=coords.device).to(out_dtype)
    proj = (coords_xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    sin_proj = proj.sin()
    cos_proj = proj.cos()
    return torch.cat((sin_proj, cos_proj), dim=1).flatten(1).to(out_dtype).contiguous()


def rope_phase_embedding(
    coords: Tensor,
    *,
    head_dim: int = DEFAULT_HEAD_DIM,
    temperature: float = DEFAULT_ROPE_TEMPERATURE,
    num_bands: int | None = None,
    position_layout: str = POSITION_LAYOUT_PREVIEW,
) -> Tensor:
    """Build the FP32 attention RoPE input (``sin`` then ``cos`` phases) for ``coords``."""
    _require(
        position_layout in _POSITION_LAYOUTS,
        f"position_layout must be one of {_POSITION_LAYOUTS}, got {position_layout!r}",
    )
    if position_layout == POSITION_LAYOUT_482B:
        _raise_482b_unimplemented()
    _require(
        coords.ndim == 2 and coords.shape[1] == COORD_COLUMNS,
        f"coords must have shape [L, {COORD_COLUMNS}], got {tuple(coords.shape)}",
    )
    _require(
        coords.dtype == torch.float32,
        f"coords must be float32 (declared cast), got {coords.dtype}",
    )
    return elementwise_fourier_embed(
        coords,
        head_dim,
        temperature=temperature,
        in_pixels=False,
        out_dtype=torch.float32,
        num_bands=num_bands,
        position_layout=position_layout,
    )


def _branch_coords_and_modality(
    spec: BranchPositionSpec, device: torch.device | str | None
) -> tuple[Tensor, Tensor]:
    t_steps, h_steps, w_steps = spec.video_shape
    video_ref_h, video_ref_w = (
        (32, 32)
        if spec.spatial_rope_interpolation == "inter"
        else (
            h_steps,
            w_steps,
        )
    )
    video_coords = get_coords(
        (t_steps, h_steps, w_steps),
        (t_steps, video_ref_h, video_ref_w),
        device=device,
    )
    magic_audio_ref_t = (spec.audio_len - 1) // 8 + 1 if spec.audio_len > 0 else 0
    audio_coords = get_coords(
        (spec.audio_len, 1, 1),
        (magic_audio_ref_t, 1, 1),
        device=device,
    )
    text_coords = get_coords(
        (spec.text_len, 1, 1),
        (1, 1, 1),
        offset_thw=(-float(spec.text_len), 0.0, 0.0),
        device=device,
    )

    coords_parts: list[Tensor] = [video_coords, audio_coords, text_coords]
    modality_parts: list[Tensor] = [
        torch.full((spec.video_tokens,), 0, dtype=torch.int32, device=device),
        torch.full((spec.audio_len,), 1, dtype=torch.int32, device=device),
        torch.full((spec.text_len,), 2, dtype=torch.int32, device=device),
    ]

    for k, ref in enumerate(spec.ref_images):
        t_off = float(t_steps + 2 + k)
        h_i, w_i = ref.resolved_feat_shape()
        special = torch.tensor(
            [[t_off, -1.0, -1.0, 1.0, float(h_i), float(w_i), 1.0, float(h_i), float(w_i)]],
            dtype=torch.float32,
            device=device,
        )
        image_coords = get_coords(
            (1, h_i, w_i),
            (1, h_i, w_i),
            offset_thw=(t_off, 0.0, 0.0),
            device=device,
        )[: ref.token_count]
        coords_parts.extend([special, image_coords])
        modality_parts.extend(
            [
                torch.full((1,), 2, dtype=torch.int32, device=device),
                torch.full((ref.token_count,), 0, dtype=torch.int32, device=device),
            ]
        )

    if spec.add_time_token:
        coords_parts.append(torch.tensor([_TIME_TOKEN_COORDS], dtype=torch.float32, device=device))
        modality_parts.append(torch.full((1,), 3, dtype=torch.int32, device=device))

    coords = torch.cat(coords_parts, dim=0).contiguous()
    modality_mapping = torch.cat(modality_parts, dim=0).to(torch.int32).contiguous()
    _require(
        coords.shape[0] == spec.total_tokens(),
        f"constructed {coords.shape[0]} coords for spec total_tokens={spec.total_tokens()}",
    )
    return coords, modality_mapping


def build_modality_positions(
    specs: Sequence[BranchPositionSpec],
    *,
    device: torch.device | str | None = None,
) -> ModalityPositions:
    """Build packed canonical coordinates, modality tags, and offsets for branches."""
    _require(
        isinstance(specs, Sequence) and len(specs) > 0,
        "specs must be a non-empty sequence of BranchPositionSpec",
    )
    coords_parts: list[Tensor] = []
    modality_parts: list[Tensor] = []
    branch_counts: list[int] = []
    for spec in specs:
        _require(isinstance(spec, BranchPositionSpec), "specs entries must be BranchPositionSpec")
        coords, modality = _branch_coords_and_modality(spec, device)
        coords_parts.append(coords)
        modality_parts.append(modality)
        branch_counts.append(int(coords.shape[0]))

    cu = [0]
    for count in branch_counts:
        cu.append(cu[-1] + count)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    positions = ModalityPositions(
        coords=torch.cat(coords_parts, dim=0).contiguous(),
        modality_mapping=torch.cat(modality_parts, dim=0).to(torch.int32).contiguous(),
        cu_seqlens=cu_seqlens,
        branch_token_counts=tuple(branch_counts),
    )
    _require(
        positions.total_tokens == int(cu_seqlens[-1].item()),
        "packed coords length does not match cu_seqlens[-1]",
    )
    return positions


def build_rope_phase_inputs(
    coords: Tensor,
    *,
    head_dim: int = DEFAULT_HEAD_DIM,
    temperature: float = DEFAULT_ROPE_TEMPERATURE,
    num_bands: int | None = None,
    position_layout: str = POSITION_LAYOUT_PREVIEW,
) -> Tensor:
    """Build FP32 RoPE phase inputs ``[L, 6 * (head_dim // 8)]`` from coords."""
    return rope_phase_embedding(
        coords,
        head_dim=head_dim,
        temperature=temperature,
        num_bands=num_bands,
        position_layout=position_layout,
    )


def build_position_tables_482b(
    record: object,
    *,
    head_dim: int = DEFAULT_HEAD_DIM,
    temperature: float = DEFAULT_ROPE_TEMPERATURE,
    device: torch.device | str | None = None,
) -> PositionTables482B:
    """Reserved interface for RFC #1654 row 06 482B position tables.

    The row 06 task owns the packed-record validation, padding handling, and
    four-axis 12-band table implementation behind this signature.
    """
    _raise_482b_unimplemented()


def build_modality_positions_and_rope(
    specs: Sequence[BranchPositionSpec],
    *,
    head_dim: int = DEFAULT_HEAD_DIM,
    temperature: float = DEFAULT_ROPE_TEMPERATURE,
    device: torch.device | str | None = None,
) -> tuple[ModalityPositions, Tensor]:
    """Build ``ModalityPositions`` together with its FP32 RoPE phase input table."""
    positions = build_modality_positions(specs, device=device)
    rope = build_rope_phase_inputs(positions.coords, head_dim=head_dim, temperature=temperature)
    return positions, rope


def validate_positions_against_layout(positions: ModalityPositions, layout: object) -> None:
    """Fail closed when positions disagree with a packed layout (row 06 contract).

    ``layout`` is duck-typed to avoid a hard import before row 06 merges; it must
    expose ``cu_seqlens``, ``modality_mapping``, and ``total_tokens``.
    """
    _require(isinstance(positions, ModalityPositions), "positions must be ModalityPositions")
    for attr in ("cu_seqlens", "modality_mapping", "total_tokens"):
        _require(hasattr(layout, attr), f"layout is missing required attribute {attr!r}")
    layout_cu = getattr(layout, "cu_seqlens")
    layout_mod = getattr(layout, "modality_mapping")
    _require(isinstance(layout_cu, Tensor), "layout.cu_seqlens must be a torch.Tensor")
    _require(isinstance(layout_mod, Tensor), "layout.modality_mapping must be a torch.Tensor")
    layout_valid_tokens = getattr(layout, "total_valid_tokens", None)
    if layout_valid_tokens is None:
        layout_valid_tokens = int(getattr(layout, "total_tokens"))
    _require(
        positions.total_tokens == int(layout_valid_tokens),
        f"position token count {positions.total_tokens} != layout valid tokens "
        f"{layout_valid_tokens}",
    )
    _require(
        layout_mod.numel() == positions.total_tokens,
        f"layout modality_mapping length {layout_mod.numel()} != valid tokens "
        f"{positions.total_tokens}",
    )
    _require(
        positions.cu_seqlens.to(torch.int64).tolist() == layout_cu.to(torch.int64).cpu().tolist(),
        "position cu_seqlens do not match layout.cu_seqlens",
    )
    _require(
        torch.equal(
            positions.modality_mapping.to(device=layout_mod.device, dtype=layout_mod.dtype),
            layout_mod,
        ),
        "position modality_mapping does not match layout.modality_mapping",
    )


def permute_position_tensors(
    coords: Tensor,
    rope: Tensor,
    permutation: object,
    *,
    inverse: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply a row-06 permutation/inverse to coords and RoPE phase rows.

    ``permutation`` may be a ``ModalityPermutation`` (attributes
    ``permute_mapping`` / ``inv_permute_mapping``) or a raw 1-D index mapping.
    With ``inverse=False`` the mapping gathers canonical rows into permuted
    order; ``inverse=True`` restores canonical order.
    """
    _require(isinstance(coords, Tensor) and isinstance(rope, Tensor), "coords/rope must tensors")
    _require(
        coords.ndim == 2 and coords.shape[1] == COORD_COLUMNS,
        f"coords must be [L, {COORD_COLUMNS}], got {tuple(coords.shape)}",
    )
    _require(rope.ndim == 2, f"rope must be 2-D, got {tuple(rope.shape)}")
    _require(
        coords.shape[0] == rope.shape[0],
        f"coords rows {coords.shape[0]} != rope rows {rope.shape[0]}",
    )
    if hasattr(permutation, "permute_mapping") or hasattr(permutation, "inv_permute_mapping"):
        attr = "inv_permute_mapping" if inverse else "permute_mapping"
        _require(hasattr(permutation, attr), f"permutation object is missing {attr!r}")
        mapping = getattr(permutation, attr)
    else:
        _require(
            not inverse,
            "inverse=True requires a ModalityPermutation with inv_permute_mapping",
        )
        mapping = permutation
    _require(isinstance(mapping, Tensor) and mapping.ndim == 1, "permutation mapping must be 1-D")
    _require(
        mapping.numel() == coords.shape[0],
        f"permutation length {mapping.numel()} != rows {coords.shape[0]}",
    )
    idx = mapping.to(device=coords.device, dtype=torch.int64)
    return (
        coords.index_select(0, idx).contiguous(),
        rope.index_select(0, idx.to(device=rope.device)).contiguous(),
    )


__all__ = [
    "BranchPositionSpec",
    "COORD_COLUMNS",
    "COORD_COLUMNS_482B",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_ROPE_TEMPERATURE",
    "MAGI2_482B_NUM_BANDS",
    "MAGI2_482B_ROTARY_CHANNELS",
    "ModalityPositions",
    "ModalityPositionsError",
    "POSITION_LAYOUT_482B",
    "POSITION_LAYOUT_PREVIEW",
    "PositionTables482B",
    "RefImagePositionSpec",
    "build_modality_positions",
    "build_modality_positions_and_rope",
    "build_position_tables_482b",
    "build_rope_phase_inputs",
    "elementwise_fourier_embed",
    "freq_bands",
    "get_coords",
    "permute_position_tensors",
    "rope_phase_embedding",
    "validate_positions_against_layout",
]
