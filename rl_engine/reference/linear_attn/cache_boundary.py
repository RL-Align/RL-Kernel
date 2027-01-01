# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU specification of the QW4-19 physical cache boundary.

This is not a vLLM plugin or a CUDA graph path. The caller owns allocation,
request/prefix identity and synchronization. Geometry is local to one TP rank;
channels must already have the agreed q|k|v order. Speculation is unsupported.
"""

import torch
from torch import Tensor

from rl_engine.contracts.operators.gdn import GDNContract


class GDNCacheBoundary:
    """Copy between engine-owned banks and independent logical CPU states.

    ``SD`` stores convolution as [slots, history, channels]; ``DS`` stores
    [slots, channels, history]. Banks must be contiguous in their physical
    layout. No dtype conversion or recurrent-axis transpose is performed.
    Slot zero is reserved for the pinned vLLM GDN metadata's null block.
    """

    def __init__(
        self,
        recurrent: Tensor,
        convolution: Tensor,
        *,
        contract: GDNContract,
        conv_layout: str,
        conv_width: int = 4,
    ):
        if conv_layout not in ("SD", "DS"):
            raise ValueError("conv_layout must be SD or DS")
        if type(conv_width) is not int or conv_width < 1:
            raise ValueError("conv_width must be positive")
        channels = 2 * contract.num_k_heads * contract.key_dim
        channels += contract.num_v_heads * contract.value_dim
        if (
            recurrent.ndim != 4
            or recurrent.shape[0] < 1
            or recurrent.shape[1:] != (contract.num_v_heads, contract.value_dim, contract.key_dim)
            or recurrent.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("recurrent bank must be FP32/BF16 [slots, HV, V, K]")
        contract.check_state_dtype(recurrent.dtype)
        tail = (conv_width - 1, channels) if conv_layout == "SD" else (channels, conv_width - 1)
        if convolution.shape != (recurrent.shape[0], *tail):
            raise ValueError("convolution bank shape must match layout and non-speculative history")
        if convolution.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("unsupported convolution dtype")
        for bank in (recurrent, convolution):
            if bank.layout != torch.strided:
                raise ValueError("banks must use strided storage")
            if bank.device.type != "cpu" or not bank.is_contiguous() or bank.requires_grad:
                raise ValueError("banks must be contiguous CPU tensors without gradients")
        if recurrent.untyped_storage().data_ptr() == convolution.untyped_storage().data_ptr():
            raise ValueError("banks must use separate storage")
        self.recurrent = recurrent
        self.convolution = convolution
        self.conv_layout = conv_layout

    def active_rows(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        """Return original batch rows and contiguous physical slots, excluding zero.

        Input is CPU int32/int64, including strided vectors. Negative values
        (including the distinct PAD_SLOT_ID=-1 convention) are rejected rather
        than silently interpreted as this GDN boundary's null block.
        """
        if indices.device.type != "cpu" or indices.ndim != 1:
            raise ValueError("indices must be a CPU vector")
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("indices must be int32 or int64")
        if bool(((indices < 0) | (indices >= self.recurrent.shape[0])).any()):
            raise ValueError("indices out of range")
        rows = torch.nonzero(indices != 0, as_tuple=True)[0]
        slots = indices[rows].to(torch.int64).contiguous()
        if slots.unique().numel() != slots.numel():
            raise ValueError("active slots must be distinct")
        return rows, slots

    def read(self, indices: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return batch rows and independent contiguous [N,HV,V,K]/[N,C,H] copies."""
        rows, slots = self.active_rows(indices)
        recurrent = self.recurrent.index_select(0, slots)
        convolution = self.convolution.index_select(0, slots)
        if self.conv_layout == "SD":
            convolution = convolution.transpose(1, 2)
        return rows, recurrent, convolution.contiguous()

    def write(self, indices: Tensor, recurrent: Tensor, convolution: Tensor) -> None:
        """Write active-row states in read order; validate both before either copy.

        A sequential CPU operation, not an atomic two-bank transaction. Caller
        must ensure ownership, matching prefix/version, and exclusive access.
        """
        _, slots = self.active_rows(indices)
        logical_conv = self.convolution
        if self.conv_layout == "SD":
            logical_conv = logical_conv.transpose(1, 2)
        for value, bank in ((recurrent, self.recurrent), (convolution, logical_conv)):
            if value.layout != torch.strided:
                raise ValueError("states must use strided storage")
            if (
                value.shape != (slots.numel(), *bank.shape[1:])
                or value.dtype != bank.dtype
                or value.device != bank.device
                or value.requires_grad
            ):
                raise ValueError("states must match active-row shape, dtype and CPU device")
        if not torch.is_inference_mode_enabled() and (
            self.recurrent.is_inference() or self.convolution.is_inference()
        ):
            raise RuntimeError("mutating inference banks requires torch.inference_mode()")
        # Snapshot sources before writes, including when the caller passes bank views.
        recurrent = recurrent.clone()
        convolution = convolution.clone()
        if self.conv_layout == "SD":
            convolution = convolution.transpose(1, 2)
        with torch.no_grad():
            self.recurrent.index_copy_(0, slots, recurrent)
            self.convolution.index_copy_(0, slots, convolution)
