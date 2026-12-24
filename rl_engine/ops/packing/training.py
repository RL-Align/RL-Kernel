# SPDX-License-Identifier: Apache-2.0
"""One attention mapping per dense batch. Response and loss selectors stay independent."""

from dataclasses import dataclass

import torch

from rl_engine.reference.packing.pack import _PackFunction, _validate, pack_indices


@dataclass(frozen=True)
class TrainingLayout:
    shape: torch.Size
    indices: torch.Tensor
    cu_seqlens: torch.Tensor

    def pack(self, value):
        if value.shape[:2] != self.shape or value.device != self.indices.device:
            raise ValueError("dense input must match the layout shape and device")
        return _PackFunction.apply(value, self.indices)

    def unpack(self, packed, *, fill=0):
        if (
            packed.ndim < 1
            or packed.size(0) != self.indices.numel()
            or packed.device != self.indices.device
        ):
            raise ValueError("packed input must match the layout length and device")
        out = packed.new_full((self.shape.numel(), *packed.shape[1:]), fill)
        out.index_copy_(0, self.indices, packed)
        return out.view(*self.shape, *packed.shape[1:])

    def inverse(self):
        return self.unpack(torch.arange(self.indices.numel(), device=self.indices.device), fill=-1)

    def thd_kwargs(self):
        # Megatron's strict THD path requires positive lengths. Keep duplicates
        # in cu_seqlens for restoration and omit them only at this boundary.
        lengths = self.cu_seqlens.diff()
        if not self.indices.numel():
            raise ValueError("skip attention for an empty batch")
        if self.indices.numel() > torch.iinfo(torch.int32).max:
            raise OverflowError("THD offsets exceed int32")
        cu = torch.cat((self.cu_seqlens[:1], self.cu_seqlens[1:][lengths > 0])).int()
        maximum = int(lengths.max().item())
        return dict(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=maximum,
            max_seqlen_kv=maximum,
        )


@dataclass(frozen=True)
class PackedTrainingBatch:
    layout: TrainingLayout
    tokens: torch.Tensor
    position_ids: torch.Tensor
    response_mask: torch.Tensor
    loss_mask: torch.Tensor


class TrainingPack:
    device_type = "cpu"

    def __call__(self, tokens, attention_mask, position_ids, response_mask, loss_mask):
        if tokens.device.type != self.device_type or tokens.ndim != 2:
            raise ValueError("expected dense [B,S] tokens on the selected device")
        for value in (tokens, position_ids, response_mask, loss_mask):
            _validate(value, attention_mask)
            if value.ndim != 2:
                raise ValueError("expected dense [B,S] fields")
        if ((response_mask.bool() | loss_mask.bool()) & ~attention_mask.bool()).any():
            raise ValueError("response or loss selects padding")
        layout = TrainingLayout(attention_mask.shape, *pack_indices(attention_mask))
        return PackedTrainingBatch(
            layout,
            layout.pack(tokens),
            layout.pack(position_ids),
            layout.pack(response_mask),
            layout.pack(loss_mask),
        )
