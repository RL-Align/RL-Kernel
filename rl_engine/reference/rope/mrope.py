# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pure PyTorch golden reference for interleaved partial-rotary mRoPE (QW4-20).

Qwen4-35B-A3B QSA full-attention layers use:
- head_dim = 256, partial_rotary_factor = 0.25 -> rotary_dim = 64 (half = 32)
- theta = 1e7
- interleaved 3-axis mRoPE section [11, 11, 10] (T / H / W, sum = 32)
- GPT-NeoX rotate-half on the leading `rotary_dim` dimensions and bitwise
  passthrough on `[rotary_dim, head_dim)`.

Supports both head-major training layout `[B, H, S, D]` (with positions `[S]`,
`[B, S]`, or `[3, B, S]`) and token-major packed / rollout layout `[T, H, D]`
(with positions `[T]` or `[3, T]`), plus optional precomputed FP32
`cos_sin_cache` (`[max_pos, rotary_dim]`, `[cos | sin]` column layout).

Strict numeric contract (rebinds both train and rollout):
- Keeps `cos`/`sin` in FP32 (`cos_sin_cache` must be FP32), computes rotation
  in FP32 with IEEE-754 round-to-nearest-even arithmetic (no FMA contraction),
  and rounds once back to `x.dtype`.
- Not bit-identical to native vLLM or Hugging Face `transformers` in BF16/FP16:
  native vLLM casts `cos_sin_cache` to model dtype (`cache.to(dtype)`) and
  rotates in cache dtype with Triton's default FMA contraction, and HF casts
  `cos`/`sin` to `x.dtype` and rotates in `x.dtype`.
- `cos`/`sin` are evaluated via `torch.cos`/`torch.sin` on the caller's device.
  Because CPU and CUDA `torch.cos`/`torch.sin` can differ in the last bit(s)
  at large arguments, training and rollout must share the same cos/sin table
  builder and device type for bitwise parity.
- Device contract: the pure PyTorch reference (`NativeMRoPEOp`) moves
  `positions` to `x.device` via `positions.to(x.device)` when needed, whereas
  `mrope_cuda` fails closed and rejects CPU or cross-device `positions`. Both
  paths reject a `cos_sin_cache` on another device instead of copying it per
  call.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import torch
from torch import Tensor

QWEN4_HEAD_DIM = 256
QWEN4_ROTARY_DIM = 64
QWEN4_THETA = 10_000_000.0
QWEN4_MROPE_SECTION: tuple[int, int, int] = (11, 11, 10)
SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def validate_mrope_config(
    head_dim: int,
    rotary_dim: int,
    theta: float,
    mrope_section: Sequence[int],
    *,
    interleaved: bool = False,
) -> tuple[int, int, int]:
    """Validate rotary geometry and return a normalized 3-tuple mRoPE section."""
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) must not exceed head_dim ({head_dim})")
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"theta must be a finite positive float, got {theta}")
    section = tuple(int(s) for s in mrope_section)
    if len(section) != 3 or any(s < 0 for s in section):
        raise ValueError(f"mrope_section must be 3 non-negative ints, got {mrope_section!r}")
    half = rotary_dim // 2
    if sum(section) != half:
        raise ValueError(f"sum(mrope_section) ({sum(section)}) must equal rotary_dim // 2 ({half})")
    if interleaved and (
        (section[1] > 0 and section[1] * 3 - 2 >= half)
        or (section[2] > 0 and section[2] * 3 - 1 >= half)
    ):
        raise ValueError(
            f"interleaved mrope_section {section!r} exceeds available H/W slots "
            f"for rotary_dim // 2 = {half}"
        )
    return (section[0], section[1], section[2])


def interleave_mrope_axes(
    x: Tensor,
    mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
    *,
    interleaved: bool = True,
) -> Tensor:
    """Select per-frequency T/H/W entries from a `[3, ..., half]` tensor.

    Matches vLLM's `apply_interleaved_rope` / HF's `apply_interleaved_mrope`
    axis selection (interleaved) and standard Qwen2-VL section concatenation
    (non-interleaved) bit for bit.
    """
    if x.ndim < 2 or x.shape[0] != 3:
        raise ValueError(f"Expected 3-axis tensor [3, ..., half], got shape {tuple(x.shape)}")
    half = x.shape[-1]
    section = validate_mrope_config(half * 2, half * 2, 1.0, mrope_section, interleaved=interleaved)
    if not interleaved:
        return torch.cat(
            [chunk[axis] for axis, chunk in enumerate(x.split(section, dim=-1))],
            dim=-1,
        )

    channels = torch.arange(half, device=x.device)
    is_h = (channels % 3 == 1) & (channels < section[1] * 3)
    is_w = (channels % 3 == 2) & (channels < section[2] * 3)
    out = torch.where(is_h, x[1], x[0])
    return torch.where(is_w, x[2], out)


def resolve_mrope_layout(
    x: Tensor,
    positions: Tensor,
) -> tuple[bool, int, int, int, bool]:
    """Validate `(x, positions)` shapes unambiguously.

    Returns ``(token_major, num_heads, seq_len, table_batch, is_3axis)``:
    - 3-D ``x [T, H, D]`` (token-major): ``positions`` is ``[T]`` or ``[3, T]``.
    - 4-D ``x [B, H, S, D]`` (head-major): ``positions`` is ``[S]``, ``[B, S]``,
      or ``[3, B, S]``.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not isinstance(positions, Tensor):
        raise TypeError(f"positions must be a torch.Tensor, got {type(positions).__name__}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"x dtype must be float32/bfloat16/float16, got {x.dtype}")
    if positions.is_floating_point() or positions.is_complex() or positions.dtype == torch.bool:
        raise TypeError(f"positions must have an integer dtype, got {positions.dtype}")

    if x.ndim == 3:
        num_tokens, num_heads, _ = x.shape
        if positions.ndim == 1:
            if positions.shape[0] != num_tokens:
                raise ValueError(
                    f"1-D positions length {positions.shape[0]} != num_tokens {num_tokens}"
                )
            return True, num_heads, num_tokens, 1, False
        if positions.ndim == 2:
            if positions.shape != (3, num_tokens):
                raise ValueError(
                    f"2-D positions for 3-D x [T, H, D] must have shape (3, {num_tokens}), "
                    f"got {tuple(positions.shape)}"
                )
            return True, num_heads, num_tokens, 1, True
        raise ValueError(
            f"positions for 3-D x [T, H, D] must be [T] or [3, T], got {tuple(positions.shape)}"
        )

    if x.ndim == 4:
        batch, num_heads, seq_len, _ = x.shape
        if positions.ndim == 1:
            if positions.shape[0] != seq_len:
                raise ValueError(f"1-D positions length {positions.shape[0]} != seq_len {seq_len}")
            return False, num_heads, seq_len, 1, False
        if positions.ndim == 2:
            if positions.shape != (batch, seq_len):
                raise ValueError(
                    f"2-D positions for 4-D x [B, H, S, D] must have shape "
                    f"({batch}, {seq_len}), got {tuple(positions.shape)}"
                )
            return False, num_heads, seq_len, batch, False
        if positions.ndim == 3:
            if positions.shape != (3, batch, seq_len):
                raise ValueError(
                    f"3-D positions for 4-D x [B, H, S, D] must have shape "
                    f"(3, {batch}, {seq_len}), got {tuple(positions.shape)}"
                )
            return False, num_heads, seq_len, batch, True
        raise ValueError(
            f"positions for 4-D x [B, H, S, D] must be [S], [B, S], or [3, B, S], "
            f"got {tuple(positions.shape)}"
        )

    raise ValueError(f"x must be 3-D [T, H, D] or 4-D [B, H, S, D], got shape {tuple(x.shape)}")


def _should_bypass_tensor_cache(dev: torch.device) -> bool:
    """Bypass global tensor caches during tracing, TorchDispatch modes, or CUDA graph capture."""
    if torch.compiler.is_compiling():
        return True
    # Private PyTorch hook. If a release drops it, bypass the caches instead of
    # risking fake tensors from an undetected FakeTensorMode being cached.
    dispatch_stack_len = getattr(torch._C, "_len_torch_dispatch_stack", None)
    if dispatch_stack_len is None or dispatch_stack_len() > 0:
        return True
    return dev.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _make_axis_indices(
    section: tuple[int, int, int], interleaved: bool, dev: torch.device
) -> Tensor:
    half = sum(section)
    if not interleaved:
        return torch.cat(
            [
                torch.full((count,), axis, dtype=torch.long, device=dev)
                for axis, count in enumerate(section)
                if count > 0
            ]
        )
    channels = torch.arange(half, device=dev)
    is_h = (channels % 3 == 1) & (channels < section[1] * 3)
    is_w = (channels % 3 == 2) & (channels < section[2] * 3)
    axis = torch.where(is_h, 1, 0)
    return torch.where(is_w, 2, axis).to(dtype=torch.long)


def _make_inv_freq(half: int, theta: float, dev: torch.device) -> Tensor:
    return 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))


# Small static geometry tables (half elements each; ~256 B for Qwen4). Clear
# via `_cached_*.cache_clear()` if resetting a CUDA context in-process.
@lru_cache(maxsize=64)
def _cached_axis_indices(
    section: tuple[int, int, int], interleaved: bool, device_str: str
) -> Tensor:
    return _make_axis_indices(section, interleaved, torch.device(device_str))


@lru_cache(maxsize=64)
def _cached_inv_freq(half: int, theta: float, device_str: str) -> Tensor:
    return _make_inv_freq(half, theta, torch.device(device_str))


def _build_mrope_cos_sin_validated(
    positions: Tensor,
    *,
    rotary_dim: int,
    theta: float,
    section: tuple[int, int, int],
    interleaved: bool,
    is_3axis: bool,
    cos_sin_cache: Tensor | None,
    device: torch.device | None,
) -> tuple[Tensor, Tensor]:
    """Return FP32 ``(cos, sin)`` tables of shape ``[table_len, rotary_dim // 2]``.

    Callers validate the config and take ``is_3axis`` from ``resolve_mrope_layout``.
    With ``cos_sin_cache``, ``positions`` must lie in ``[0, cos_sin_cache.shape[0])``;
    ``gather`` rejects any other value (an error on CPU, a device-side assert on CUDA)
    without a host-side GPU-to-CPU sync. Without ``cos_sin_cache`` (formula path),
    negative positions are not rejected on the host and evaluate ``cos``/``sin`` at
    negative angles.

    ``cos`` and ``sin`` are evaluated on the caller's device; because CPU and CUDA
    ``torch.cos``/``torch.sin`` can differ in the last bit(s) at large arguments,
    train and rollout must share the same table builder and device type.
    This helper moves ``positions`` to ``device`` for ``NativeMRoPEOp``; callers
    that require fail-closed device placement (such as ``mrope_cuda``) validate
    ``positions.device`` before calling it.
    """
    half = rotary_dim // 2
    dev = positions.device if device is None else device
    pos_dev = positions.to(device=dev)
    resolved_dev = pos_dev.device
    bypass_cache = _should_bypass_tensor_cache(resolved_dev)
    dev_key = str(resolved_dev)

    if cos_sin_cache is not None:
        if not isinstance(cos_sin_cache, Tensor):
            raise TypeError("cos_sin_cache must be a torch.Tensor")
        if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rotary_dim:
            raise ValueError(
                f"cos_sin_cache must have shape [max_pos, {rotary_dim}], "
                f"got {tuple(cos_sin_cache.shape)}"
            )
        if cos_sin_cache.dtype != torch.float32:
            raise TypeError(f"cos_sin_cache must be float32, got {cos_sin_cache.dtype}")
        if cos_sin_cache.device != resolved_dev:
            raise RuntimeError(
                f"cos_sin_cache is on {cos_sin_cache.device}, expected {resolved_dev}. "
                "Build it with build_mrope_cos_sin_cache(..., device=...) or move it once "
                "with .to(); it is not copied per call."
            )
        if is_3axis:
            axis_idx = (
                _make_axis_indices(section, interleaved, resolved_dev)
                if bypass_cache
                else _cached_axis_indices(section, interleaved, dev_key)
            )
            sel_pos = (
                pos_dev.reshape(3, -1)
                .index_select(0, axis_idx)
                .transpose(0, 1)
                .to(dtype=torch.long)
            )
        else:
            sel_pos = pos_dev.reshape(-1, 1).to(dtype=torch.long).expand(-1, half)
        # gather, unlike advanced indexing, rejects -1 instead of wrapping to the last row.
        return (
            cos_sin_cache[:, :half].gather(0, sel_pos).contiguous(),
            cos_sin_cache[:, half:].gather(0, sel_pos).contiguous(),
        )

    inv_freq = (
        _make_inv_freq(half, float(theta), resolved_dev)
        if bypass_cache
        else _cached_inv_freq(half, float(theta), dev_key)
    )
    if is_3axis:
        axis_idx = (
            _make_axis_indices(section, interleaved, resolved_dev)
            if bypass_cache
            else _cached_axis_indices(section, interleaved, dev_key)
        )
        sel_pos = pos_dev.reshape(3, -1).index_select(0, axis_idx).transpose(0, 1)
        freqs = sel_pos.to(dtype=torch.float32) * inv_freq
        return freqs.cos().contiguous(), freqs.sin().contiguous()

    freqs = pos_dev.reshape(-1).to(dtype=torch.float32).unsqueeze(-1) * inv_freq
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def build_mrope_cos_sin_cache(
    max_position_embeddings: int,
    *,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build an FP32 ``[max_pos, rotary_dim]`` ``cos | sin`` cache for the strict contract.

    Uses the same ``[cos | sin]`` column layout as vLLM's cache, but keeps entries in
    FP32 rather than casting to model dtype. Build it on the activations' device:
    ``NativeMRoPEOp`` and ``mrope_cuda`` reject a cache on another device instead of
    copying it per call, and train and rollout must share the same table builder and
    device type because CPU and CUDA ``torch.cos``/``torch.sin`` can differ in the
    last bit(s) at large arguments.
    """
    if max_position_embeddings <= 0:
        raise ValueError(f"max_position_embeddings must be positive, got {max_position_embeddings}")
    validate_mrope_config(rotary_dim, rotary_dim, theta, (rotary_dim // 2, 0, 0))
    half = rotary_dim // 2
    dev = torch.device(device)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=dev)
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


class NativeMRoPEOp:
    """Pure PyTorch golden for RL-Kernel's strict FP32 partial-rotary mRoPE (QW4-20).

    Defaults match Qwen4-35B-A3B QSA layers: ``rotary_dim=64`` (on ``head_dim=256``),
    ``theta=1e7``, ``mrope_section=(11, 11, 10)``, ``interleaved=True``. Computes
    rotation in FP32 from an FP32 cos/sin table and rounds once to ``x.dtype``,
    defining the strict numeric contract that rebinds both train and rollout sides
    (not bit-identical to native BF16/FP16 vLLM or HF).

    As a reference operator, ``NativeMRoPEOp`` moves ``positions`` to ``x.device``
    via ``positions.to(x.device)`` while still rejecting cross-device
    ``cos_sin_cache``; ``mrope_cuda`` fails closed on both.
    """

    op_class = "elementwise"

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        return self.forward(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
        )

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        """Apply partial interleaved mRoPE; compute rotation in fp32, return ``x.dtype``."""
        return self._apply(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
            out_fp32=False,
        )

    def forward_fp32(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        """FP32 golden reference: rotation and passthrough output are fp32."""
        return self._apply(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
            out_fp32=True,
        )

    @staticmethod
    def _apply(
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int,
        theta: float,
        mrope_section: Sequence[int],
        interleaved: bool,
        cos_sin_cache: Tensor | None,
        out_fp32: bool,
    ) -> Tensor:
        head_dim = x.shape[-1]
        section = validate_mrope_config(
            head_dim, rotary_dim, theta, mrope_section, interleaved=interleaved
        )
        token_major, _num_heads, seq_len, table_batch, is_3axis = resolve_mrope_layout(x, positions)
        half = rotary_dim // 2
        cos_2d, sin_2d = _build_mrope_cos_sin_validated(
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            section=section,
            interleaved=interleaved,
            is_3axis=is_3axis,
            cos_sin_cache=cos_sin_cache,
            device=x.device,
        )

        if token_major:
            cos = cos_2d.view(seq_len, 1, half)
            sin = sin_2d.view(seq_len, 1, half)
        else:
            cos = cos_2d.view(table_batch, 1, seq_len, half)
            sin = sin_2d.view(table_batch, 1, seq_len, half)

        x_rot = x[..., :rotary_dim].float()
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        rot_out = torch.cat((out1, out2), dim=-1)

        if out_fp32:
            if rotary_dim == head_dim:
                return rot_out
            return torch.cat((rot_out, x[..., rotary_dim:].float()), dim=-1)

        rot_out = rot_out.to(dtype=x.dtype)
        if rotary_dim == head_dim:
            return rot_out
        return torch.cat((rot_out, x[..., rotary_dim:]), dim=-1)


__all__ = [
    "NativeMRoPEOp",
    "QWEN4_HEAD_DIM",
    "QWEN4_MROPE_SECTION",
    "QWEN4_ROTARY_DIM",
    "QWEN4_THETA",
    "build_mrope_cos_sin_cache",
    "interleave_mrope_axes",
    "resolve_mrope_layout",
    "validate_mrope_config",
]
