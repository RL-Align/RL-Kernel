# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated DeltaNet projection channel layouts (RFC #642 Task 21).

The shared GDN operators take ``mixed_qkv`` as *flat* channels
``[Q_all | K_all | V_all]`` (``docs/contracts/gdn.md``). Engines store the same
channels in other orders:

========================= =================================================
layout                    channel order of the q/k/v projection and conv
========================= =================================================
``flat``                  ``[q_0..q_{H-1} | k_0..k_{H-1} | v_0..v_{HV-1}]``;
                          HF Qwen3.5/3.6 ``in_proj_qkv`` and ``conv1d``,
                          SGLang (``in_proj_qkvz`` rows ``[q|k|v|z]``)
``group_major``           per key head g: ``[q_g | k_g | v_g]`` with the
                          ``HV/H`` value heads of g; miles/Megatron Qwen3.5
                          (``linear_attn_layout.qkv_flat_to_group_major``)
``group_major_qkvz``      per key head g: ``[q_g | k_g | v_g | z_g]``;
                          HF Qwen3-Next fused ``in_proj_qkvz``
========================= =================================================

Under tensor parallelism vLLM (Qwen3.5/3.6/Qwen4 ``in_proj_qkvz`` and
``in_proj_ba``, ``gqa_interleaved_layout=False``) and SGLang fuse the separate
checkpoint projections per rank: rank r's ``in_proj_qkvz`` rows are
``[q_r | k_r | v_r | z_r]`` and its ``in_proj_ba`` rows ``[b_r | a_r]``, where
``_r`` is the rank's contiguous block of key heads (q, k) or value heads
(v, z, b, a). :func:`flat_qkvz_tp_index` and :func:`ba_tp_index` give those
rows as indices into the concatenated checkpoint tensors.

Every conversion is a channel permutation, returned as an index vector so the
same mapping is applied to projection weight rows, activations, the conv
weight and the conv state channel axis. A permutation moves values without
arithmetic, so it is exact. Each value head ``j`` reads Q/K head
``j // (HV / H)`` in every layout (repeat-interleave grouping, not tiling).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

LAYOUTS = ("flat", "group_major")


@dataclass(frozen=True)
class GDNProjectionGeometry:
    """Head counts and widths of one GDN layer (global, before TP sharding)."""

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int

    def __post_init__(self) -> None:
        for name in ("num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("num_v_heads must be divisible by num_k_heads")

    @classmethod
    def from_hf_config(cls, config) -> GDNProjectionGeometry:
        """Read ``linear_*`` fields; VLM configs nest them under ``text_config``."""
        if isinstance(config, dict):
            text = config.get("text_config")
        else:
            text = getattr(config, "text_config", None)
        if text is None:  # absent or unset: a text-only config
            text = config
        if isinstance(text, dict):
            get = text.__getitem__
        else:

            def get(name):
                return getattr(text, name)

        return cls(
            get("linear_num_key_heads"),
            get("linear_num_value_heads"),
            get("linear_key_head_dim"),
            get("linear_value_head_dim"),
        )

    @property
    def v_per_k(self) -> int:
        return self.num_v_heads // self.num_k_heads

    @property
    def key_dim(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def value_dim(self) -> int:
        return self.num_v_heads * self.head_v_dim

    @property
    def qkv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    def local(self, tp_size: int) -> GDNProjectionGeometry:
        """Per-rank geometry under head-sharded TP (whole key-head groups per rank)."""
        if isinstance(tp_size, bool) or not isinstance(tp_size, int) or tp_size <= 0:
            raise ValueError("tp_size must be a positive integer")
        if self.num_k_heads % tp_size:
            raise ValueError(f"{self.num_k_heads} key heads do not split across TP={tp_size}")
        return GDNProjectionGeometry(
            self.num_k_heads // tp_size,
            self.num_v_heads // tp_size,
            self.head_k_dim,
            self.head_v_dim,
        )


def _flat_sections(geom: GDNProjectionGeometry) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flat channel ids of q, k, v as ``[H, dk]``, ``[H, dk]``, ``[H, R*dv]``."""
    q = torch.arange(geom.key_dim).reshape(geom.num_k_heads, geom.head_k_dim)
    k = (geom.key_dim + torch.arange(geom.key_dim)).reshape(geom.num_k_heads, geom.head_k_dim)
    v = (2 * geom.key_dim + torch.arange(geom.value_dim)).reshape(geom.num_k_heads, -1)
    return q, k, v


def group_major_to_flat_index(geom: GDNProjectionGeometry) -> torch.Tensor:
    """``flat = group_major.index_select(axis, index)``."""
    return torch.argsort(flat_to_group_major_index(geom))


def flat_to_group_major_index(geom: GDNProjectionGeometry) -> torch.Tensor:
    """``group_major = flat.index_select(axis, index)``."""
    q, k, v = _flat_sections(geom)
    return torch.cat((q, k, v), dim=1).reshape(-1)


def reorder_qkv_channels(
    tensor: torch.Tensor, geom: GDNProjectionGeometry, *, src: str, dst: str, dim: int
) -> torch.Tensor:
    """Permute the q/k/v channel axis ``dim`` between ``flat`` and ``group_major``."""
    if src not in LAYOUTS or dst not in LAYOUTS:
        raise ValueError(f"layouts must be one of {LAYOUTS}")
    if tensor.shape[dim] != geom.qkv_dim:
        raise ValueError(f"axis {dim} must have {geom.qkv_dim} q/k/v channels")
    if src == dst:
        return tensor.clone()
    index = (
        flat_to_group_major_index(geom) if dst == "group_major" else group_major_to_flat_index(geom)
    )
    return tensor.index_select(dim, index.to(tensor.device))


def split_group_major_qkvz(
    tensor: torch.Tensor, geom: GDNProjectionGeometry, *, dim: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3-Next fused ``[q_g|k_g|v_g|z_g]`` rows -> (flat q|k|v, flat z)."""
    group = 2 * geom.head_k_dim + 2 * geom.v_per_k * geom.head_v_dim
    if tensor.shape[dim] != geom.num_k_heads * group:
        raise ValueError(f"axis {dim} must have {geom.num_k_heads * group} q/k/v/z channels")
    moved = tensor.movedim(dim, 0)
    grouped = moved.reshape(geom.num_k_heads, group, *moved.shape[1:])
    qkv_width = 2 * geom.head_k_dim + geom.v_per_k * geom.head_v_dim
    qkv = grouped[:, :qkv_width].reshape(geom.qkv_dim, *moved.shape[1:])
    z = grouped[:, qkv_width:].reshape(geom.value_dim, *moved.shape[1:])
    qkv = reorder_qkv_channels(qkv, geom, src="group_major", dst="flat", dim=0)
    return qkv.movedim(0, dim).contiguous(), z.movedim(0, dim).contiguous()


def flat_qkv_tp_index(geom: GDNProjectionGeometry, rank: int, tp_size: int) -> torch.Tensor:
    """Global flat channels owned by ``rank``, in that rank's local flat order.

    Rank r keeps key heads ``[r*H/tp, (r+1)*H/tp)`` and their value heads, laid
    out locally as ``[q_r | k_r | v_r]``: the SGLang column split of each
    section, and the flat view of miles' contiguous group-major chunk.
    """
    local = geom.local(tp_size)
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < tp_size:
        raise ValueError("rank must be in [0, tp_size)")
    q, k, v = _flat_sections(geom)
    heads = slice(rank * local.num_k_heads, (rank + 1) * local.num_k_heads)
    return torch.cat((q[heads].reshape(-1), k[heads].reshape(-1), v[heads].reshape(-1)))


def flat_qkvz_tp_index(geom: GDNProjectionGeometry, rank: int, tp_size: int) -> torch.Tensor:
    """Rows of ``cat([in_proj_qkv, in_proj_z])`` forming ``rank``'s fused ``in_proj_qkvz``.

    The result is ``[q_r | k_r | v_r | z_r]``: :func:`flat_qkv_tp_index`
    followed by the z rows of the rank's value heads (offset by ``qkv_dim``).
    """
    local = geom.local(tp_size)
    qkv = flat_qkv_tp_index(geom, rank, tp_size)
    z = geom.qkv_dim + rank * local.value_dim + torch.arange(local.value_dim)
    return torch.cat((qkv, z))


def ba_tp_index(geom: GDNProjectionGeometry, rank: int, tp_size: int) -> torch.Tensor:
    """Rows of ``cat([in_proj_b, in_proj_a])`` forming ``rank``'s fused ``in_proj_ba``."""
    local = geom.local(tp_size)
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < tp_size:
        raise ValueError("rank must be in [0, tp_size)")
    heads = rank * local.num_v_heads + torch.arange(local.num_v_heads)
    return torch.cat((heads, geom.num_v_heads + heads))


def split_flat_qkvz(
    tensor: torch.Tensor, geom: GDNProjectionGeometry, *, dim: int = -1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``[q|k|v|z]`` channels (one rank, ``geom`` local) -> (flat q|k|v, z) views."""
    if tensor.shape[dim] != geom.qkv_dim + geom.value_dim:
        raise ValueError(f"axis {dim} must have {geom.qkv_dim + geom.value_dim} q/k/v/z channels")
    qkv, z = tensor.split((geom.qkv_dim, geom.value_dim), dim=dim)
    return qkv, z
