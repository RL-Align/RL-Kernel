# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Experimental eager GDN cache copies; not registered with the vLLM plugin.

Caller owns slots, prefix/weight identity and stream ordering. This adapter
allocates temporary tensors and accepts CPU scheduler indices only. It is not
a CUDA graph implementation and does not select or invoke arithmetic kernels.
"""

import torch
from torch import Tensor

from rl_engine.contracts.operators.gdn import GDNContract


class EagerGDNCacheAdapter:
    """Operate on externally owned CPU/CUDA banks in the pinned SD/DS layouts.

    Geometry is TP-local, convolution channels already q|k|v ordered, and
    history oldest first. No speculative history or overlapping banks allowed.
    Slot zero is a null block and is never written. CUDA calls use the current
    stream on the bank device; callers must order producer/consumer streams.
    """

    def __init__(self, recurrent, convolution, *, contract, conv_layout, conv_width=4):
        if not isinstance(contract, GDNContract):
            raise ValueError("contract must be GDNContract")
        if conv_layout not in ("SD", "DS") or type(conv_width) is not int or conv_width < 1:
            raise ValueError("invalid convolution layout or width")
        channels = 2 * contract.num_k_heads * contract.key_dim
        channels += contract.num_v_heads * contract.value_dim
        if (
            recurrent.ndim != 4
            or recurrent.shape[0] < 1
            or recurrent.shape[1:] != (contract.num_v_heads, contract.value_dim, contract.key_dim)
            or recurrent.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("expected FP32/BF16 recurrent [slots, HV, V, K]")
        tail = (conv_width - 1, channels) if conv_layout == "SD" else (channels, conv_width - 1)
        if convolution.shape != (recurrent.shape[0], *tail):
            raise ValueError("convolution geometry does not match non-speculative profile")
        if convolution.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("unsupported convolution dtype")
        if recurrent.device.type not in ("cpu", "cuda") or convolution.device != recurrent.device:
            raise ValueError("banks must share a CPU or CUDA device")
        if any(not x.is_contiguous() or x.requires_grad for x in (recurrent, convolution)):
            raise ValueError("banks must be contiguous and have no gradients")
        if recurrent.untyped_storage().data_ptr() == convolution.untyped_storage().data_ptr():
            raise ValueError("banks must use separate storage")
        self.recurrent, self.convolution = recurrent, convolution
        self.conv_layout = conv_layout
        self.contract = contract

    def _slots(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        if self.recurrent.is_cuda:
            with torch.cuda.device(self.recurrent.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("eager GDN cache adapter does not support graph capture")
        if (
            indices.device.type != "cpu"
            or indices.ndim != 1
            or indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("provide CPU scheduler indices as an int32/int64 vector")
        ids = indices.tolist()
        if any(i < 0 or i >= self.recurrent.shape[0] for i in ids):
            raise ValueError("slot index out of range")
        active = [(row, slot) for row, slot in enumerate(ids) if slot != 0]
        if len({slot for _, slot in active}) != len(active):
            raise ValueError("active slots must be distinct")
        rows = torch.tensor([row for row, _ in active], dtype=torch.int64)
        slots = torch.tensor([slot for _, slot in active], dtype=torch.int64)
        return rows, slots.to(self.recurrent.device)

    def read(self, indices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return CPU batch-row mapping and independent device-local logical states."""
        rows, slots = self._slots(indices)
        recurrent = self.recurrent.index_select(0, slots)
        conv = self.convolution.index_select(0, slots)
        if self.conv_layout == "SD":
            conv = conv.transpose(1, 2)
        return rows, recurrent, conv.contiguous()

    def write(self, indices: Tensor, recurrent: Tensor, convolution: Tensor) -> None:
        """Commit active states in read order, with all input checks before writes."""
        _, slots = self._slots(indices)
        conv = self.convolution
        if self.conv_layout == "SD":
            conv = conv.transpose(1, 2)
        for src, dst in ((recurrent, self.recurrent), (convolution, conv)):
            if (
                src.shape != (slots.numel(), *dst.shape[1:])
                or src.dtype != dst.dtype
                or src.device != dst.device
                or src.requires_grad
            ):
                raise ValueError("state shape, dtype or device does not match cache")
        # Both sources must be saved before mutation, even for permuted bank views.
        recurrent, convolution = recurrent.clone(), convolution.clone()
        if self.conv_layout == "SD":
            convolution = convolution.transpose(1, 2)
        with torch.no_grad():
            self.recurrent.index_copy_(0, slots, recurrent)
            self.convolution.index_copy_(0, slots, convolution)

    def reset(self, indices: Tensor) -> None:
        """Zero both states for caller-authorized slots; null rows remain untouched."""
        _, slots = self._slots(indices)
        with torch.no_grad():
            self.recurrent.index_fill_(0, slots, 0)
            self.convolution.index_fill_(0, slots, 0)

    def fork(self, source_indices: Tensor, destination_indices: Tensor) -> None:
        """Copy matching active prefixes, preserving sources before any writes.

        Source and destination must have identical dummy-row positions. Prefix
        compatibility and fresh destination ownership are caller preconditions.
        """
        source_rows, source_slots = self._slots(source_indices)
        destination_rows, destination_slots = self._slots(destination_indices)
        if source_indices.shape != destination_indices.shape or not torch.equal(
            source_rows, destination_rows
        ):
            raise ValueError("source/destination active rows must match")
        # Both banks keep the same physical layout: no logical-axis round trip,
        # repeated index upload, or additional clone is needed. index_select
        # snapshots both sources before either destination write (overlap safe).
        recurrent = self.recurrent.index_select(0, source_slots)
        convolution = self.convolution.index_select(0, source_slots)
        with torch.no_grad():
            self.recurrent.index_copy_(0, destination_slots, recurrent)
            self.convolution.index_copy_(0, destination_slots, convolution)
