# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared Gated DeltaNet geometry and numerical execution contract."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

import torch


@dataclass(frozen=True)
class GDNContract:
    """V-major state and q|k|v packing; see docs/contracts/gdn.md for arithmetic."""

    num_k_heads: int
    num_v_heads: int
    key_dim: int
    value_dim: int
    scale: float
    use_qk_l2norm: bool = True
    profile: str = "vllm_decode_v1"

    def __post_init__(self) -> None:
        """Reject invalid geometry and unsupported profiles before tensor validation."""
        for name in ("num_k_heads", "num_v_heads", "key_dim", "value_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("num_v_heads must be divisible by num_k_heads")
        if (
            isinstance(self.scale, bool)
            or not isinstance(self.scale, (int, float))
            or not math.isfinite(self.scale)
        ):
            raise ValueError("scale must be a finite real number")
        if not isinstance(self.use_qk_l2norm, bool):
            raise ValueError("use_qk_l2norm must be bool")
        if self.profile != "vllm_decode_v1":
            raise ValueError("profile must be 'vllm_decode_v1'; other providers are unqualified")

    @property
    def qkv_width(self) -> int:
        return 2 * self.num_k_heads * self.key_dim + self.num_v_heads * self.value_dim

    def validate(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state: torch.Tensor,
        indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[int, ...]:
        """Validate shapes/dtypes/packing and return host sequence boundaries.

        The contract is device-neutral. The CPU reference additionally rejects
        non-CPU execution. Indices name distinct slots, including empty sequences.
        No slot is implicitly a null block, and no input is modified.
        """
        width = self.qkv_width
        if mixed_qkv.ndim != 2 or mixed_qkv.shape[1] != width:
            raise ValueError(f"mixed_qkv must have shape [T, {width}] (q|k|v)")
        if mixed_qkv.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("mixed_qkv must be FP32, BF16 or FP16")
        tokens = mixed_qkv.shape[0]
        for name, tensor, shape, dtype in (
            ("a", a, (tokens, self.num_v_heads), mixed_qkv.dtype),
            ("b", b, (tokens, self.num_v_heads), mixed_qkv.dtype),
            ("A_log", A_log, (self.num_v_heads,), torch.float32),
            ("dt_bias", dt_bias, (self.num_v_heads,), torch.float32),
        ):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != mixed_qkv.device:
                raise ValueError(f"{name} has an incompatible shape, dtype or device")
        if (
            state.ndim != 4
            or state.shape[1:] != (self.num_v_heads, self.value_dim, self.key_dim)
            or state.dtype not in (torch.float32, torch.bfloat16)
            or state.device != mixed_qkv.device
        ):
            raise ValueError("state must be FP32/BF16 [blocks, HV, V, K] on the input device")
        if (
            cu_seqlens.ndim != 1
            or cu_seqlens.numel() < 1
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or cu_seqlens.device.type != "cpu"
        ):
            raise ValueError("cu_seqlens must be a nonempty CPU int32/int64 vector")
        boundaries = tuple(cu_seqlens.tolist())
        if (
            boundaries[0] != 0
            or boundaries[-1] != tokens
            or any(end < start for start, end in zip(boundaries, boundaries[1:], strict=False))
        ):
            raise ValueError("cu_seqlens must be nondecreasing and span [0, T]")
        if (
            indices.shape != (len(boundaries) - 1,)
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.device != mixed_qkv.device
            or bool((indices < 0).any())
            or bool((indices >= state.shape[0]).any())
            or indices.unique().numel() != indices.numel()
        ):
            raise ValueError(
                "indices must name unique nonnegative in-range state slots, one per sequence"
            )
        return boundaries


class GDNProjectionRowLayout(str, Enum):
    """Declared row order of the model's GDN projections.

    ``FLAT_QKV`` is the HF Qwen3.5 / Qwen3.8 layout: ``in_proj_qkv`` rows are
    ``[q_0 .. q_{H-1} | k_0 .. k_{H-1} | v_0 .. v_{HV-1}]`` with each head
    contiguous. The separate ``in_proj_z``, ``in_proj_b`` and ``in_proj_a``
    projections use the same value-head order. This is already the contract's
    global ``q|k|v`` packing; TP sharding is the non-trivial row map.
    """

    FLAT_QKV = "flat_qkv"


@dataclass(frozen=True)
class GDNProjectionTPIndex:
    """Global projection row ids owned by one TP rank, in local contract order.

    Apply a vector with ``tensor.index_select(dim, index)`` on the projection
    output-row axis: ``in_proj_qkv`` uses ``qkv`` (with ``q``, ``k``, ``v`` as
    its sections), ``in_proj_z`` uses ``z``, and ``in_proj_b`` / ``in_proj_a``
    use ``b`` / ``a``. Concatenating the rank shards and scattering each rank's
    rows back by the same index vector reconstructs the global weight exactly.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    qkv: torch.Tensor
    z: torch.Tensor
    b: torch.Tensor
    a: torch.Tensor


@dataclass(frozen=True)
class GDNProjectionLayout:
    """Declared GDN projection row layout and its TP row maps.

    ``layout`` is required, with no implicit default, so a caller must declare
    the weight layout it plans to map. Layouts outside the declared enum are
    rejected instead of being guessed.
    """

    contract: GDNContract
    layout: GDNProjectionRowLayout | str

    def __post_init__(self) -> None:
        if not isinstance(self.contract, GDNContract):
            raise ValueError("contract must be a GDNContract")
        try:
            layout = GDNProjectionRowLayout(self.layout)
        except (TypeError, ValueError) as exc:
            declared = ", ".join(item.value for item in GDNProjectionRowLayout)
            raise ValueError(
                f"undeclared GDN projection layout {self.layout!r}; "
                f"declared layouts: {declared}"
            ) from exc
        object.__setattr__(self, "layout", layout)

    @property
    def key_width(self) -> int:
        return self.contract.num_k_heads * self.contract.key_dim

    @property
    def value_width(self) -> int:
        return self.contract.num_v_heads * self.contract.value_dim

    @property
    def qkv_width(self) -> int:
        return 2 * self.key_width + self.value_width

    @property
    def weight_rows(self) -> dict[str, int]:
        """Expected output-row count of each Qwen3.8-style GDN projection weight."""
        return {
            "in_proj_qkv": self.qkv_width,
            "in_proj_z": self.value_width,
            "in_proj_b": self.contract.num_v_heads,
            "in_proj_a": self.contract.num_v_heads,
        }

    def validate_weight_rows(self, rows: Mapping[str, int]) -> None:
        """Reject missing, extra or mis-sized projection weight row counts."""
        expected = self.weight_rows
        if not isinstance(rows, Mapping):
            raise ValueError("projection weight rows must be a mapping")
        if set(rows) != set(expected):
            missing = sorted(set(expected) - set(rows))
            extra = sorted(set(rows) - set(expected))
            raise ValueError(f"projection weight names mismatch; missing={missing}, extra={extra}")
        for name, width in expected.items():
            value = rows[name]
            if isinstance(value, bool) or not isinstance(value, int) or value != width:
                raise ValueError(f"{name} must have {width} output rows, got {value!r}")

    def _local_heads(self, tp_size: int) -> tuple[int, int]:
        if isinstance(tp_size, bool) or not isinstance(tp_size, int) or tp_size <= 0:
            raise ValueError("tp_size must be a positive integer")
        num_k_heads = self.contract.num_k_heads
        num_v_heads = self.contract.num_v_heads
        if num_k_heads % tp_size or num_v_heads % tp_size:
            raise ValueError(
                f"TP={tp_size} must evenly split {num_k_heads} QK and {num_v_heads} V heads"
            )
        return num_k_heads // tp_size, num_v_heads // tp_size

    def tp_index(self, tp_rank: int, tp_size: int) -> GDNProjectionTPIndex:
        """Build this rank's row maps for whole GQA head groups.

        Rank ``r`` owns contiguous QK heads and the matching contiguous value
        heads, kept in local ``q|k|v`` order. ``z``, ``b`` and ``a`` follow the
        same local value-head order as ``v``.
        """
        local_k_heads, local_v_heads = self._local_heads(tp_size)
        if (
            isinstance(tp_rank, bool)
            or not isinstance(tp_rank, int)
            or not (0 <= tp_rank < tp_size)
        ):
            raise ValueError(f"tp_rank must be an integer in [0, {tp_size})")
        key_dim = self.contract.key_dim
        value_dim = self.contract.value_dim
        k_start = tp_rank * local_k_heads
        v_start = tp_rank * local_v_heads

        q = torch.arange(k_start * key_dim, (k_start + local_k_heads) * key_dim, dtype=torch.int64)
        k = torch.arange(
            self.key_width + k_start * key_dim,
            self.key_width + (k_start + local_k_heads) * key_dim,
            dtype=torch.int64,
        )
        v = torch.arange(
            2 * self.key_width + v_start * value_dim,
            2 * self.key_width + (v_start + local_v_heads) * value_dim,
            dtype=torch.int64,
        )
        z = torch.arange(
            v_start * value_dim,
            (v_start + local_v_heads) * value_dim,
            dtype=torch.int64,
        )
        b = torch.arange(v_start, v_start + local_v_heads, dtype=torch.int64)
        return GDNProjectionTPIndex(
            q=q,
            k=k,
            v=v,
            qkv=torch.cat((q, k, v)),
            z=z,
            b=b,
            a=b.clone(),
        )
