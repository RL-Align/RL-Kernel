# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 GDN/QSA Ulysses layout helpers, slicing and distributed wrappers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.qsa_block_select import qwen4_qsa_block_select_contract
from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesRoleObservation,
    UlyssesSPError,
    UlyssesSPTopology,
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
    ulysses_head_to_seq_sharded_many,
    ulysses_seq_to_head_sharded_many,
)
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT

_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_STATE_DTYPES = (torch.float32, torch.bfloat16)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nested_tensor(tensor: torch.Tensor) -> bool:
    """Detect nested tensors without touching shape metadata."""
    return bool(getattr(tensor, "is_nested", False))


def _observe_dense_role(
    name: str,
    tensor: Any,
    *,
    expected_global_heads: int,
    expected_head_dim: int,
) -> UlyssesRoleObservation:
    """Observe a dense role tensor; never call ``.shape`` on nested tensors."""
    if not isinstance(tensor, torch.Tensor):
        return UlyssesRoleObservation(
            name=name,
            tensor=None,
            expected_global_heads=expected_global_heads,
            expected_head_dim=expected_head_dim,
            original_shape=None,
            error=f"{name} must be a Tensor",
        )
    if _is_nested_tensor(tensor):
        return UlyssesRoleObservation(
            name=name,
            tensor=tensor,
            expected_global_heads=expected_global_heads,
            expected_head_dim=expected_head_dim,
            original_shape=None,
            error=f"{name} must be a dense tensor, not a nested tensor",
        )
    return UlyssesRoleObservation(
        name=name,
        tensor=tensor,
        expected_global_heads=expected_global_heads,
        expected_head_dim=expected_head_dim,
        original_shape=tuple(tensor.shape),
        error=None,
    )


def _positive_finite_scale(scale: float | None, *, default: float) -> float:
    if scale is None:
        return float(default)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise UlyssesSPError("scale must be a positive finite real number")
    value = float(scale)
    if not math.isfinite(value) or value <= 0:
        raise UlyssesSPError("scale must be a positive finite real number")
    return value


def _validate_channel_order(channel_order: Any) -> tuple[str, str, str]:
    if isinstance(channel_order, (str, bytes)) or not isinstance(channel_order, (list, tuple)):
        raise UlyssesSPError("channel_order must be a list/tuple permutation of ('q','k','v')")
    order = tuple(channel_order)
    if (
        len(order) != 3
        or set(order) != {"q", "k", "v"}
        or any(not isinstance(g, str) for g in order)
    ):
        raise UlyssesSPError("channel_order must be a permutation of ('q','k','v')")
    return order  # type: ignore[return-value]


@dataclass(frozen=True)
class GDNHeadSlicing:
    """Global/local GDN head and conv channel geometry for one SP rank."""

    num_k_heads: int
    num_v_heads: int
    key_dim: int
    value_dim: int
    sp_size: int
    sp_rank: int
    group_ratio: int
    local_k_heads: int
    local_v_heads: int
    k_head_range: tuple[int, int]
    v_head_range: tuple[int, int]
    channel_order: tuple[str, str, str]
    q_channel_range: tuple[int, int]
    k_channel_range: tuple[int, int]
    v_channel_range: tuple[int, int]
    channel_total: int
    local_channel_total: int

    @property
    def qk_head_range(self) -> tuple[int, int]:
        return self.k_head_range

    def local_channel_ranges(self) -> dict[str, tuple[int, int]]:
        """Local concatenation order (channel_order) -> (local_start, count)."""
        ranges: dict[str, tuple[int, int]] = {}
        cursor = 0
        global_by_group = {
            "q": self.q_channel_range,
            "k": self.k_channel_range,
            "v": self.v_channel_range,
        }
        for group in self.channel_order:
            count = global_by_group[group][1]
            ranges[group] = (cursor, count)
            cursor += count
        return ranges

    def global_channel_range(self, group: str) -> tuple[int, int]:
        return {
            "q": self.q_channel_range,
            "k": self.k_channel_range,
            "v": self.v_channel_range,
        }[group]


def gdn_head_slicing(
    num_k_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    sp_size: int,
    sp_rank: int,
    channel_order: Sequence[str] = ("q", "k", "v"),
) -> GDNHeadSlicing:
    """Validate and build the GDN head/channel slicing geometry."""
    for name, value in (
        ("num_k_heads", num_k_heads),
        ("num_v_heads", num_v_heads),
        ("key_dim", key_dim),
        ("value_dim", value_dim),
        ("sp_size", sp_size),
    ):
        if not _is_int(value) or value <= 0:
            raise UlyssesSPError(f"{name} must be a positive int")
    if not _is_int(sp_rank) or not (0 <= sp_rank < sp_size):
        raise UlyssesSPError("sp_rank must satisfy 0 <= sp_rank < sp_size")
    if num_v_heads % num_k_heads:
        raise UlyssesSPError("num_v_heads must be divisible by num_k_heads")
    if num_k_heads % sp_size or num_v_heads % sp_size:
        raise UlyssesSPError("sp_size must divide both head counts")
    order = _validate_channel_order(channel_order)
    group_ratio = num_v_heads // num_k_heads
    local_k = num_k_heads // sp_size
    local_v = num_v_heads // sp_size
    k_range = (sp_rank * local_k, local_k)
    v_range = (sp_rank * local_v, local_v)
    group_counts = {
        "q": num_k_heads * key_dim,
        "k": num_k_heads * key_dim,
        "v": num_v_heads * value_dim,
    }
    global_ranges: dict[str, tuple[int, int]] = {}
    base = 0
    for group in order:
        count = group_counts[group]
        if count % sp_size:
            raise UlyssesSPError("channel group count must be divisible by sp_size")
        local_count = count // sp_size
        global_ranges[group] = (base + sp_rank * local_count, local_count)
        base += count
    channel_total = sum(group_counts.values())
    local_channel_total = channel_total // sp_size
    return GDNHeadSlicing(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        sp_size=sp_size,
        sp_rank=sp_rank,
        group_ratio=group_ratio,
        local_k_heads=local_k,
        local_v_heads=local_v,
        k_head_range=k_range,
        v_head_range=v_range,
        channel_order=order,
        q_channel_range=global_ranges["q"],
        k_channel_range=global_ranges["k"],
        v_channel_range=global_ranges["v"],
        channel_total=channel_total,
        local_channel_total=local_channel_total,
    )


def _require_slicing(slicing: Any) -> GDNHeadSlicing:
    if not isinstance(slicing, GDNHeadSlicing):
        raise UlyssesSPError("slicing must be a GDNHeadSlicing")
    return slicing


def _validate_simulation_tensor(tensor: Any, name: str) -> torch.Tensor:
    """Shared CPU/dense/dtype contract for simulation wrapper tensors."""
    if not isinstance(tensor, torch.Tensor):
        raise UlyssesSPError(f"{name} must be a Tensor")
    if _is_nested_tensor(tensor):
        raise UlyssesSPError(f"{name} must be a dense tensor, not a nested tensor")
    if tensor.device.type != "cpu":
        raise UlyssesSPError("simulation tensors must be CPU tensors")
    if tensor.layout != torch.strided:
        raise UlyssesSPError(f"{name} must be a dense strided tensor")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise UlyssesSPError("simulation tensors must share FP32/BF16/FP16 dtype")
    return tensor


def slice_v_axis(tensor: torch.Tensor, axis: int, slicing: GDNHeadSlicing) -> torch.Tensor:
    """Slice the global V-head axis using a GDNHeadSlicing (generic dtype helper)."""
    slicing = _require_slicing(slicing)
    if not isinstance(tensor, torch.Tensor):
        raise UlyssesSPError("slice_v_axis requires a Tensor")
    if _is_nested_tensor(tensor):
        raise UlyssesSPError("slice_v_axis requires a dense tensor, not a nested tensor")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise UlyssesSPError("slice_v_axis requires FP32/BF16/FP16 tensor")
    if not _is_int(axis) or not (0 <= axis < tensor.ndim):
        raise UlyssesSPError("axis must be a non-bool int in [0, ndim)")
    if tensor.shape[axis] != slicing.num_v_heads:
        raise UlyssesSPError("tensor axis size must equal global num_v_heads")
    start, count = slicing.v_head_range
    return tensor.narrow(axis, start, count).contiguous()


def slice_gdn_state_v_heads(state: torch.Tensor, slicing: GDNHeadSlicing) -> torch.Tensor:
    """Slice a V-major [blocks, Hv, V, K] recurrent state to local V heads."""
    slicing = _require_slicing(slicing)
    if not isinstance(state, torch.Tensor):
        raise UlyssesSPError("state must be a Tensor")
    if _is_nested_tensor(state):
        raise UlyssesSPError("state must be a dense tensor, not a nested tensor")
    if state.dtype not in _STATE_DTYPES:
        raise UlyssesSPError("state dtype must be FP32/BF16")
    if state.ndim != 4 or state.shape[0] <= 0:
        raise UlyssesSPError("state must be 4-D [blocks, Hv, V, K] with blocks > 0")
    if state.shape[1] != slicing.num_v_heads:
        raise UlyssesSPError("state dim 1 must equal global num_v_heads")
    if tuple(state.shape[2:]) != (slicing.value_dim, slicing.key_dim):
        raise UlyssesSPError("state trailing dims must equal (value_dim, key_dim)")
    start, count = slicing.v_head_range
    return state.narrow(1, start, count).contiguous()


def _channel_slices(tensor: torch.Tensor, axis: int, slicing: GDNHeadSlicing) -> torch.Tensor:
    ranges = {group: slicing.global_channel_range(group) for group in slicing.channel_order}
    pieces = []
    for group in slicing.channel_order:
        start, count = ranges[group]
        pieces.append(tensor.narrow(axis, start, count))
    return torch.cat(pieces, dim=axis).contiguous()


def _state_to_dim_first(state: torch.Tensor, state_layout: str) -> torch.Tensor:
    if state_layout == "dim_first":
        return state
    if state_layout == "sd":
        return state.transpose(-1, -2).contiguous()
    raise UlyssesSPError("state_layout must be 'dim_first' or 'sd'")


def slice_conv_state(
    tensor: torch.Tensor,
    state_layout: str,
    slicing: GDNHeadSlicing,
    *,
    conv_width: int,
) -> torch.Tensor:
    """State-only conv-history slicing to local channel_order, returned dim-first."""
    slicing = _require_slicing(slicing)
    if not _is_int(conv_width) or conv_width <= 0:
        raise UlyssesSPError("conv_width must be a positive int")
    if not isinstance(tensor, torch.Tensor) or tensor.dtype not in _STATE_DTYPES:
        raise UlyssesSPError("conv state must be FP32/BF16 Tensor")
    if _is_nested_tensor(tensor):
        raise UlyssesSPError("conv state must be a dense tensor, not a nested tensor")
    if tensor.ndim != 3 or tensor.shape[0] <= 0:
        raise UlyssesSPError("conv state must be [blocks, C, W-1] or [blocks, W-1, C]")
    if state_layout not in {"dim_first", "sd"}:
        raise UlyssesSPError("state_layout must be 'dim_first' or 'sd'")
    if state_layout == "dim_first":
        if tuple(tensor.shape[1:]) != (slicing.channel_total, conv_width - 1):
            raise UlyssesSPError("conv state dim-first shape does not match geometry")
    else:
        if tuple(tensor.shape[1:]) != (conv_width - 1, slicing.channel_total):
            raise UlyssesSPError("conv state sd shape does not match geometry")
    dim_first = _state_to_dim_first(tensor, state_layout)
    return _channel_slices(dim_first, 1, slicing)


def slice_gdn_conv_channels(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    state: torch.Tensor,
    slicing: GDNHeadSlicing,
    *,
    conv_width: int,
    state_layout: str = "dim_first",
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Slice conv weight/bias/state to local channel_order; state returned dim-first."""
    slicing = _require_slicing(slicing)
    if not _is_int(conv_width) or conv_width <= 0:
        raise UlyssesSPError("conv_width must be a positive int")
    if state_layout not in {"dim_first", "sd"}:
        raise UlyssesSPError("state_layout must be 'dim_first' or 'sd'")
    if not isinstance(weight, torch.Tensor) or weight.dtype not in _FLOAT_DTYPES:
        raise UlyssesSPError("conv weight must be FP32/BF16/FP16 Tensor")
    if _is_nested_tensor(weight):
        raise UlyssesSPError("conv weight must be a dense tensor, not a nested tensor")
    if weight.ndim != 2 or tuple(weight.shape) != (slicing.channel_total, conv_width):
        raise UlyssesSPError("conv weight must have shape [C, W]")
    if not isinstance(state, torch.Tensor) or state.dtype not in _STATE_DTYPES:
        raise UlyssesSPError("conv state must be FP32/BF16 Tensor")
    if _is_nested_tensor(state):
        raise UlyssesSPError("conv state must be a dense tensor, not a nested tensor")
    tensors = [weight, state]
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dtype not in _FLOAT_DTYPES:
            raise UlyssesSPError("conv bias must be FP32/BF16/FP16 Tensor or None")
        if _is_nested_tensor(bias):
            raise UlyssesSPError("conv bias must be a dense tensor, not a nested tensor")
        if bias.ndim != 1 or bias.shape[0] != slicing.channel_total:
            raise UlyssesSPError("conv bias must have shape [C]")
        tensors.append(bias)
    if any(t.device != weight.device for t in tensors):
        raise UlyssesSPError("conv weight/bias/state must share one exact device")
    local_state = slice_conv_state(state, state_layout, slicing, conv_width=conv_width)
    local_weight = _channel_slices(weight, 0, slicing)
    local_bias = None if bias is None else _channel_slices(bias, 0, slicing)
    return local_weight, local_bias, local_state


def require_qwen4_qsa_indexer_sp(sp_size: int) -> None:
    """Refuse indexer/attention SP>1 until QW4-22/23 selection policy lands."""
    if not _is_int(sp_size) or sp_size <= 0:
        raise UlyssesSPError("sp_size must be a positive int")
    if sp_size > 1:
        raise UlyssesSPError(
            "Qwen4 QSA indexer/attention SP>1 is unsupported pending QW4-22/QW4-23"
        )


class Qwen4GDNSPLayout:
    """Qwen4 GDN Ulysses layout/wrapper helpers."""

    def __init__(
        self,
        topology: UlyssesSPTopology,
        channel_order: Sequence[str] = ("q", "k", "v"),
    ) -> None:
        if not isinstance(topology, UlyssesSPTopology):
            raise UlyssesSPError("topology must be UlyssesSPTopology")
        self.topology = topology
        self._channel_order = _validate_channel_order(channel_order)
        self.num_k_heads = int(OFFICIAL_FINGERPRINT["linear_num_key_heads"])
        self.num_v_heads = int(OFFICIAL_FINGERPRINT["linear_num_value_heads"])
        self.key_dim = int(OFFICIAL_FINGERPRINT["linear_key_head_dim"])
        self.value_dim = int(OFFICIAL_FINGERPRINT["linear_value_head_dim"])
        self.conv_width = int(OFFICIAL_FINGERPRINT["linear_conv_kernel_dim"])

    @property
    def channel_order(self) -> tuple[str, str, str]:
        return self._channel_order

    def require_supported(self) -> GDNHeadSlicing:
        try:
            return gdn_head_slicing(
                self.num_k_heads,
                self.num_v_heads,
                self.key_dim,
                self.value_dim,
                self.topology.sp_size,
                self.topology.sp_rank,
                channel_order=self._channel_order,
            )
        except UlyssesSPError:
            raise
        except (TypeError, ValueError) as exc:
            raise UlyssesSPError(str(exc)) from exc

    def _slicing(self) -> GDNHeadSlicing:
        return self.require_supported()

    @property
    def local_k_heads(self) -> int:
        return self._slicing().local_k_heads

    @property
    def local_v_heads(self) -> int:
        return self._slicing().local_v_heads

    @property
    def k_head_range(self) -> tuple[int, int]:
        return self._slicing().k_head_range

    @property
    def qk_head_range(self) -> tuple[int, int]:
        return self._slicing().k_head_range

    @property
    def v_head_range(self) -> tuple[int, int]:
        return self._slicing().v_head_range

    @property
    def q_channel_range(self) -> tuple[int, int]:
        return self._slicing().q_channel_range

    @property
    def k_channel_range(self) -> tuple[int, int]:
        return self._slicing().k_channel_range

    @property
    def v_channel_range(self) -> tuple[int, int]:
        return self._slicing().v_channel_range

    def local_channel_ranges(self) -> dict[str, tuple[int, int]]:
        return self._slicing().local_channel_ranges()

    def slice_v_axis(self, tensor: torch.Tensor, axis: int) -> torch.Tensor:
        return slice_v_axis(tensor, axis, self._slicing())

    def slice_a_log(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise UlyssesSPError("A_log must be an FP32 Tensor")
        if _is_nested_tensor(tensor):
            raise UlyssesSPError("A_log must be a dense tensor, not a nested tensor")
        if tensor.ndim != 1 or tensor.shape[0] != self.num_v_heads:
            raise UlyssesSPError("A_log must have shape [num_v_heads]")
        return self.slice_v_axis(tensor, 0)

    def slice_dt_bias(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise UlyssesSPError("dt_bias must be an FP32 Tensor")
        if _is_nested_tensor(tensor):
            raise UlyssesSPError("dt_bias must be a dense tensor, not a nested tensor")
        if tensor.ndim != 1 or tensor.shape[0] != self.num_v_heads:
            raise UlyssesSPError("dt_bias must have shape [num_v_heads]")
        return self.slice_v_axis(tensor, 0)

    def slice_state(self, state: torch.Tensor) -> torch.Tensor:
        return slice_gdn_state_v_heads(state, self._slicing())

    def slice_initial_state(self, state: torch.Tensor) -> torch.Tensor:
        return self.slice_state(state)

    def slice_conv_state(
        self, tensor: torch.Tensor, state_layout: str = "dim_first"
    ) -> torch.Tensor:
        return slice_conv_state(tensor, state_layout, self._slicing(), conv_width=self.conv_width)

    def slice_conv_parameters(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        state: torch.Tensor,
        state_layout: str = "dim_first",
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return slice_gdn_conv_channels(
            weight,
            bias,
            state,
            self._slicing(),
            conv_width=self.conv_width,
            state_layout=state_layout,
        )

    def slice_norm_weight(self, weight: torch.Tensor) -> tuple[torch.Tensor, str]:
        slicing = self._slicing()
        if not isinstance(weight, torch.Tensor) or weight.dtype not in _FLOAT_DTYPES:
            raise UlyssesSPError("norm weight must be FP32/BF16/FP16 Tensor")
        if _is_nested_tensor(weight):
            raise UlyssesSPError("norm weight must be a dense tensor, not a nested tensor")
        if weight.ndim == 1 and tuple(weight.shape) == (slicing.value_dim,):
            return weight.contiguous(), "replicated"
        if weight.ndim == 1 and weight.shape[0] == slicing.num_v_heads * slicing.value_dim:
            weight = weight.reshape(slicing.num_v_heads, slicing.value_dim)
        if weight.ndim == 2 and tuple(weight.shape) == (slicing.num_v_heads, slicing.value_dim):
            start, count = slicing.v_head_range
            return weight.narrow(0, start, count).contiguous(), "per_head"
        raise UlyssesSPError("norm weight must be [V], [Hv, V], or flat [Hv*V]")

    def reorder_local_conv_channels(
        self, tensor: torch.Tensor, *, channel_axis: int = 1
    ) -> torch.Tensor:
        slicing = self._slicing()
        if not isinstance(tensor, torch.Tensor):
            raise UlyssesSPError("tensor must be a Tensor")
        if _is_nested_tensor(tensor):
            raise UlyssesSPError("tensor must be a dense tensor, not a nested tensor")
        if not _is_int(channel_axis) or channel_axis != 1:
            raise UlyssesSPError("channel_axis must be the non-bool int 1")
        if tensor.ndim not in (2, 3):
            raise UlyssesSPError("tensor must be rank 2 [T, C] or rank 3 [T, C, K]")
        if tensor.shape[1] != slicing.local_channel_total:
            raise UlyssesSPError("tensor channel count must equal local_channel_total")
        local_ranges = slicing.local_channel_ranges()
        pieces = []
        for group in ("q", "k", "v"):
            start, count = local_ranges[group]
            pieces.append(tensor.narrow(1, start, count))
        return torch.cat(pieces, dim=1).contiguous()

    def local_contract(self, scale: float | None = None) -> GDNContract:
        slicing = self._slicing()
        resolved = _positive_finite_scale(scale, default=slicing.key_dim**-0.5)
        try:
            return GDNContract(
                slicing.local_k_heads,
                slicing.local_v_heads,
                slicing.key_dim,
                slicing.value_dim,
                scale=resolved,
            )
        except (TypeError, ValueError) as exc:
            raise UlyssesSPError(str(exc)) from exc

    def _observations(
        self,
        tensors: Sequence[torch.Tensor | None],
        *,
        direction: str,
        general_errors: list[str],
    ) -> list[UlyssesRoleObservation]:
        role_specs = (
            ("q", self.num_k_heads, self.key_dim),
            ("k", self.num_k_heads, self.key_dim),
            ("v", self.num_v_heads, self.value_dim),
            ("z", self.num_v_heads, self.value_dim),
            ("a", self.num_v_heads, 1),
            ("b", self.num_v_heads, 1),
        )
        observations: list[UlyssesRoleObservation] = []
        tensors_for_dtype = []
        tensors_for_device = []
        for (name, global_heads, head_dim), tensor in zip(role_specs, tensors, strict=True):
            original_shape = None
            error = None
            if tensor is None:
                error = f"{name} tensor is None"
            elif not isinstance(tensor, torch.Tensor):
                error = f"{name} must be a Tensor"
            elif _is_nested_tensor(tensor):
                error = f"{name} must be a dense tensor, not a nested tensor"
                tensors_for_dtype.append(tensor)
                tensors_for_device.append(tensor)
            else:
                original_shape = tuple(tensor.shape)
                tensors_for_dtype.append(tensor)
                tensors_for_device.append(tensor)
            observations.append(
                UlyssesRoleObservation(
                    name=name,
                    tensor=tensor,
                    expected_global_heads=global_heads,
                    expected_head_dim=head_dim,
                    original_shape=original_shape,
                    error=error,
                )
            )
        if tensors_for_dtype:
            if len({t.dtype for t in tensors_for_dtype}) != 1:
                general_errors.append("GDN roles must share one activation dtype")
            if len({t.device for t in tensors_for_device}) != 1:
                general_errors.append("GDN roles must share one exact device")
        return observations

    def to_head_sharded(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        group: Any = None,
        transport: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        general_errors: list[str] = []
        try:
            self.require_supported()
        except UlyssesSPError as exc:
            general_errors.append(str(exc))
        wire_tensors: list[torch.Tensor | None] = [q, k, v, z, None, None]
        for idx, tensor in ((4, a), (5, b)):
            name = "a" if idx == 4 else "b"
            if not isinstance(tensor, torch.Tensor):
                wire_tensors[idx] = None
                general_errors.append(f"{name} must be a Tensor")
            elif _is_nested_tensor(tensor):
                wire_tensors[idx] = None
                general_errors.append(f"{name} must be a dense strided tensor, not a nested tensor")
            elif tensor.layout != torch.strided:
                # Check layout before unsqueeze(): sparse tensors raise RuntimeError
                # there and would bypass synchronized preflight.
                wire_tensors[idx] = None
                general_errors.append(f"{name} must be a strided dense tensor")
            elif tensor.ndim != 2:
                wire_tensors[idx] = None
                general_errors.append(f"{name} must be 2-D wrapper shape")
            else:
                wire_tensors[idx] = tensor.unsqueeze(-1)
        observations = self._observations(
            wire_tensors, direction="seq_to_head", general_errors=general_errors
        )
        outputs = ulysses_seq_to_head_sharded_many(
            observations,
            self.topology,
            op="qwen4_gdn_sp",
            general_errors=general_errors,
            layout_meta={"channel_order": list(self._channel_order)},
            group=group,
            transport=transport,
        )
        return (
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3],
            outputs[4].squeeze(-1),
            outputs[5].squeeze(-1),
        )

    def to_sequence_sharded(
        self, out: torch.Tensor, *, group: Any = None, transport: Any = None
    ) -> torch.Tensor:
        general_errors: list[str] = []
        try:
            self.require_supported()
        except UlyssesSPError as exc:
            general_errors.append(str(exc))
        observations = [
            _observe_dense_role(
                "out",
                out,
                expected_global_heads=self.num_v_heads,
                expected_head_dim=self.value_dim,
            )
        ]
        return ulysses_head_to_seq_sharded_many(
            observations,
            self.topology,
            op="qwen4_gdn_sp",
            general_errors=general_errors,
            layout_meta={"channel_order": list(self._channel_order)},
            group=group,
            transport=transport,
        )[0]

    def simulate_to_head_sharded(
        self, per_rank_inputs: Sequence[Sequence[torch.Tensor]]
    ) -> list[tuple[torch.Tensor, ...]]:
        self._slicing()
        if isinstance(per_rank_inputs, (str, bytes)) or not isinstance(per_rank_inputs, Sequence):
            raise UlyssesSPError("per_rank_inputs must be a sequence")
        if len(per_rank_inputs) != self.topology.sp_size:
            raise UlyssesSPError("per_rank_inputs length must equal sp_size")
        parsed: list[tuple[torch.Tensor, ...]] = []
        shared_dtype: torch.dtype | None = None
        role_names = ("q", "k", "v", "z", "a", "b")
        for rank, item in enumerate(per_rank_inputs):
            if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 6:
                raise UlyssesSPError("each per-rank input must be a 6-tensor GDN tuple")
            tensors = tuple(
                _validate_simulation_tensor(tensor, name)
                for tensor, name in zip(item, role_names, strict=True)
            )
            q, k, v, z, a, b = tensors
            tokens = self.topology.shard_lengths[rank]
            if q.shape != (tokens, self.num_k_heads, self.key_dim):
                raise UlyssesSPError("q wrapper shape does not match topology")
            if k.shape != q.shape:
                raise UlyssesSPError("k wrapper shape does not match q")
            if v.shape != (tokens, self.num_v_heads, self.value_dim):
                raise UlyssesSPError("v wrapper shape does not match topology")
            if z.shape != v.shape:
                raise UlyssesSPError("z wrapper shape does not match v")
            if a.shape != (tokens, self.num_v_heads) or b.shape != (tokens, self.num_v_heads):
                raise UlyssesSPError("a/b wrapper shape must be [S_r, num_v_heads]")
            if len({t.dtype for t in tensors}) != 1:
                raise UlyssesSPError("simulation inputs must share FP32/BF16/FP16 dtype")
            if shared_dtype is None:
                shared_dtype = q.dtype
            elif q.dtype != shared_dtype:
                raise UlyssesSPError("simulation inputs must share one dtype across ranks")
            parsed.append(tensors)

        def _sim(role_index: int, num_heads: int, squeeze: bool = False) -> list[torch.Tensor]:
            role_inputs = [
                (item[role_index].unsqueeze(-1) if squeeze else item[role_index]) for item in parsed
            ]
            output = simulate_seq_to_head_sharded(role_inputs, self.topology, num_heads=num_heads)
            return [t.squeeze(-1) if squeeze else t for t in output]

        q_out = _sim(0, self.num_k_heads)
        k_out = _sim(1, self.num_k_heads)
        v_out = _sim(2, self.num_v_heads)
        z_out = _sim(3, self.num_v_heads)
        a_out = _sim(4, self.num_v_heads, squeeze=True)
        b_out = _sim(5, self.num_v_heads, squeeze=True)
        return [
            (q_out[r], k_out[r], v_out[r], z_out[r], a_out[r], b_out[r])
            for r in range(self.topology.sp_size)
        ]

    def simulate_to_sequence_sharded(
        self, per_rank_outputs: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        self._slicing()
        if isinstance(per_rank_outputs, (str, bytes)) or not isinstance(per_rank_outputs, Sequence):
            raise UlyssesSPError("per_rank_outputs must be a sequence")
        if len(per_rank_outputs) != self.topology.sp_size:
            raise UlyssesSPError("per_rank_outputs length must equal sp_size")
        expected_shape = (
            self.topology.total_tokens,
            self.num_v_heads // self.topology.sp_size,
            self.value_dim,
        )
        validated: list[torch.Tensor] = []
        shared_dtype: torch.dtype | None = None
        for tensor in per_rank_outputs:
            tensor = _validate_simulation_tensor(tensor, "simulation output")
            if tuple(tensor.shape) != expected_shape:
                raise UlyssesSPError("simulation output shape must be [T, local_v, V]")
            if shared_dtype is None:
                shared_dtype = tensor.dtype
            elif tensor.dtype != shared_dtype:
                raise UlyssesSPError("simulation outputs must share one dtype across ranks")
            validated.append(tensor)
        return simulate_head_to_seq_sharded(validated, self.topology, num_heads=self.num_v_heads)


class Qwen4QSASPLayout:
    """Qwen4 QSA Ulysses layout/wrapper helpers (dense proxy requires opt-in)."""

    def __init__(self, topology: UlyssesSPTopology, *, dense_proxy: bool = False) -> None:
        if not isinstance(topology, UlyssesSPTopology):
            raise UlyssesSPError("topology must be UlyssesSPTopology")
        if not isinstance(dense_proxy, bool):
            raise UlyssesSPError("dense_proxy must be bool")
        self.topology = topology
        self.dense_proxy = dense_proxy
        self.num_q_heads = int(OFFICIAL_FINGERPRINT["num_attention_heads"])
        self.num_kv_heads = int(OFFICIAL_FINGERPRINT["num_key_value_heads"])
        self.head_dim = int(OFFICIAL_FINGERPRINT["head_dim"])
        try:
            self._qsa_contract = qwen4_qsa_block_select_contract(OFFICIAL_FINGERPRINT)
        except (TypeError, ValueError) as exc:
            raise UlyssesSPError(str(exc)) from exc
        self.block_topk = self._qsa_contract.block_topk
        self.selection_width = self._qsa_contract.selection_width

    def require_supported(self) -> None:
        p = self.topology.sp_size
        if p > 1 and not self.dense_proxy:
            require_qwen4_qsa_indexer_sp(p)
        if self.num_q_heads % p or self.num_kv_heads % p:
            raise UlyssesSPError("sp_size must divide both QSA Q and KV head counts")

    @property
    def local_q_heads(self) -> int:
        self.require_supported()
        return self.num_q_heads // self.topology.sp_size

    @property
    def local_kv_heads(self) -> int:
        self.require_supported()
        return self.num_kv_heads // self.topology.sp_size

    @property
    def q_head_range(self) -> tuple[int, int]:
        self.require_supported()
        local = self.num_q_heads // self.topology.sp_size
        return self.topology.sp_rank * local, local

    @property
    def kv_head_range(self) -> tuple[int, int]:
        self.require_supported()
        local = self.num_kv_heads // self.topology.sp_size
        return self.topology.sp_rank * local, local

    def _observations(
        self,
        tensors: Sequence[torch.Tensor | None],
        general_errors: list[str],
    ) -> list[UlyssesRoleObservation]:
        specs = (
            ("q", self.num_q_heads, self.head_dim),
            ("k", self.num_kv_heads, self.head_dim),
            ("v", self.num_kv_heads, self.head_dim),
        )
        observations: list[UlyssesRoleObservation] = []
        valid = []
        for (name, global_heads, head_dim), tensor in zip(specs, tensors, strict=True):
            tensor_valid = isinstance(tensor, torch.Tensor)
            nested = tensor_valid and _is_nested_tensor(tensor)
            error = None
            original_shape = None
            if not tensor_valid:
                error = f"{name} must be a Tensor"
            elif nested:
                error = f"{name} must be a dense tensor, not a nested tensor"
            else:
                original_shape = tuple(tensor.shape)
            if tensor_valid and not nested:
                valid.append(tensor)
            observations.append(
                UlyssesRoleObservation(
                    name=name,
                    tensor=tensor if tensor_valid else None,
                    expected_global_heads=global_heads,
                    expected_head_dim=head_dim,
                    original_shape=original_shape,
                    error=error,
                )
            )
        if valid:
            if len({t.dtype for t in valid}) != 1:
                general_errors.append("QSA q/k/v must share one activation dtype")
            if len({t.device for t in valid}) != 1:
                general_errors.append("QSA q/k/v must share one exact device")
        return observations

    def to_head_sharded(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        group: Any = None,
        transport: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        general_errors: list[str] = []
        try:
            self.require_supported()
        except UlyssesSPError as exc:
            general_errors.append(str(exc))
        observations = self._observations([q, k, v], general_errors)
        outputs = ulysses_seq_to_head_sharded_many(
            observations,
            self.topology,
            op="qwen4_qsa_sp",
            general_errors=general_errors,
            layout_meta={},
            group=group,
            transport=transport,
        )
        return outputs[0], outputs[1], outputs[2]

    def to_sequence_sharded(
        self, out: torch.Tensor, *, group: Any = None, transport: Any = None
    ) -> torch.Tensor:
        general_errors: list[str] = []
        try:
            self.require_supported()
        except UlyssesSPError as exc:
            general_errors.append(str(exc))
        observations = [
            _observe_dense_role(
                "out",
                out,
                expected_global_heads=self.num_q_heads,
                expected_head_dim=self.head_dim,
            )
        ]
        return ulysses_head_to_seq_sharded_many(
            observations,
            self.topology,
            op="qwen4_qsa_sp",
            general_errors=general_errors,
            layout_meta={},
            group=group,
            transport=transport,
        )[0]

    def simulate_to_head_sharded(
        self, per_rank_inputs: Sequence[Sequence[torch.Tensor]]
    ) -> list[tuple[torch.Tensor, ...]]:
        self.require_supported()
        if isinstance(per_rank_inputs, (str, bytes)) or not isinstance(per_rank_inputs, Sequence):
            raise UlyssesSPError("per_rank_inputs must be a sequence")
        if len(per_rank_inputs) != self.topology.sp_size:
            raise UlyssesSPError("per_rank_inputs length must equal sp_size")
        parsed = []
        shared_dtype: torch.dtype | None = None
        role_names = ("q", "k", "v")
        for rank, item in enumerate(per_rank_inputs):
            if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
                raise UlyssesSPError("each per-rank input must be a 3-tensor QSA tuple")
            tensors = tuple(
                _validate_simulation_tensor(tensor, name)
                for tensor, name in zip(item, role_names, strict=True)
            )
            q, k, v = tensors
            tokens = self.topology.shard_lengths[rank]
            if q.shape != (tokens, self.num_q_heads, self.head_dim):
                raise UlyssesSPError("q wrapper shape does not match topology")
            if k.shape != (tokens, self.num_kv_heads, self.head_dim):
                raise UlyssesSPError("k wrapper shape does not match topology")
            if v.shape != k.shape:
                raise UlyssesSPError("v wrapper shape does not match k")
            if len({t.dtype for t in tensors}) != 1:
                raise UlyssesSPError("simulation inputs must share FP32/BF16/FP16 dtype")
            if shared_dtype is None:
                shared_dtype = q.dtype
            elif q.dtype != shared_dtype:
                raise UlyssesSPError("simulation inputs must share one dtype across ranks")
            parsed.append(tensors)
        q_out = simulate_seq_to_head_sharded(
            [item[0] for item in parsed], self.topology, num_heads=self.num_q_heads
        )
        k_out = simulate_seq_to_head_sharded(
            [item[1] for item in parsed], self.topology, num_heads=self.num_kv_heads
        )
        v_out = simulate_seq_to_head_sharded(
            [item[2] for item in parsed], self.topology, num_heads=self.num_kv_heads
        )
        return [(q_out[r], k_out[r], v_out[r]) for r in range(self.topology.sp_size)]

    def simulate_to_sequence_sharded(
        self, per_rank_outputs: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        self.require_supported()
        if isinstance(per_rank_outputs, (str, bytes)) or not isinstance(per_rank_outputs, Sequence):
            raise UlyssesSPError("per_rank_outputs must be a sequence")
        if len(per_rank_outputs) != self.topology.sp_size:
            raise UlyssesSPError("per_rank_outputs length must equal sp_size")
        expected_shape = (
            self.topology.total_tokens,
            self.num_q_heads // self.topology.sp_size,
            self.head_dim,
        )
        validated: list[torch.Tensor] = []
        shared_dtype: torch.dtype | None = None
        for tensor in per_rank_outputs:
            tensor = _validate_simulation_tensor(tensor, "simulation output")
            if tuple(tensor.shape) != expected_shape:
                raise UlyssesSPError("simulation output shape must be [T, local_q, D]")
            if shared_dtype is None:
                shared_dtype = tensor.dtype
            elif tensor.dtype != shared_dtype:
                raise UlyssesSPError("simulation outputs must share one dtype across ranks")
            validated.append(tensor)
        return simulate_head_to_seq_sharded(validated, self.topology, num_heads=self.num_q_heads)


__all__ = [
    "GDNHeadSlicing",
    "Qwen4GDNSPLayout",
    "Qwen4QSASPLayout",
    "gdn_head_slicing",
    "require_qwen4_qsa_indexer_sp",
    "slice_gdn_conv_channels",
    "slice_gdn_state_v_heads",
    "slice_v_axis",
]
