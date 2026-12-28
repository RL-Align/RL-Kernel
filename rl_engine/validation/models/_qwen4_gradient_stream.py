# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Optional single-device gradient capture for the QW4-31 validator."""

from __future__ import annotations

import mmap
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from functools import partial
from typing import BinaryIO

import torch
from torch import Tensor, nn

GradientSink = Callable[[str, Tensor], None]
BLOCK_SIZE = 1 << 22


def logical_blocks(tensor: Tensor, limit: int = BLOCK_SIZE) -> Iterator[Tensor]:
    """Flatten only after slicing, so a strided view never needs a full-size copy."""
    if tensor.numel() <= limit:
        yield tensor.reshape(-1)
        return
    rows = limit // tensor[0].numel()
    if rows:
        for chunk in tensor.split(rows):
            yield chunk.reshape(-1)
    else:
        for row in tensor:
            yield from logical_blocks(row, limit)


class ReferenceGradients:
    """Index one private temporary file by parameter name, independent of backward order."""

    def __init__(self, file: BinaryIO):
        self.file = file
        self.index: dict[str, tuple[int, torch.Size, torch.dtype]] = {}

    @staticmethod
    def _bytes(tensor: Tensor) -> memoryview:
        # NumPy has no native BF16. Preserve bits and write only logical elements,
        # even if a packed projection returned a view into a larger allocation.
        raw = tensor.contiguous().view(
            torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32
        )
        return memoryview(raw.numpy()).cast("B")

    def write(self, name: str, grad: Tensor) -> None:
        self.index[name] = self.file.tell(), grad.shape, grad.dtype
        for block in logical_blocks(grad):
            if self.file.write(self._bytes(block)) != block.nbytes:
                raise OSError(f"{name}: incomplete gradient write")

    def read(self, name: str) -> Tensor:
        offset, shape, dtype = self.index[name]
        # A full LM head or expert projection can exceed a GiB. Let the OS
        # page the reference in as the comparator visits its logical blocks.
        count = shape.numel()
        if count > BLOCK_SIZE and offset % dtype.itemsize == 0:
            self.file.flush()
            start = offset - offset % mmap.ALLOCATIONGRANULARITY
            size = offset - start + count * dtype.itemsize
            if self.file.seek(0, 2) < start + size:
                raise OSError(f"{name}: incomplete gradient read")
            mapping = mmap.mmap(self.file.fileno(), size, access=mmap.ACCESS_COPY, offset=start)
            # frombuffer keeps the mapping alive for the lifetime of the tensor.
            return torch.frombuffer(mapping, dtype=dtype, count=count, offset=offset - start).view(
                shape
            )
        self.file.seek(offset)
        result = torch.empty(shape, dtype=dtype, device="cpu")
        if self.file.readinto(self._bytes(result)) != result.nbytes:
            raise OSError(f"{name}: incomplete gradient read")
        return result


def streamed_backward(
    logp: Tensor,
    seed: Tensor,
    trace: dict[str, Tensor],
    params: dict[str, nn.Parameter],
    sink: GradientSink,
    expected_unused: frozenset[str] = frozenset(),
) -> dict[str, Tensor]:
    """Export each final leaf gradient synchronously and restore the caller's gradients."""
    captured = {}
    seen = set()

    def boundary(name, grad):
        if name in captured:
            raise ValueError(f"{name}: multiple activation gradients")
        captured[name] = grad.detach().to("cpu", copy=True)

    def export(name, param):
        if name in expected_unused:
            raise ValueError(f"{name}: unexpected gradient")
        if name in seen:
            raise ValueError(f"{name}: multiple parameter gradients")
        seen.add(name)
        value = param.grad.detach().cpu()
        param.grad = None
        if not all(torch.isfinite(block).all() for block in logical_blocks(value)):
            raise ValueError(f"{name}: non-finite gradient")
        sink(name, value)

    with ExitStack() as stack:
        for name, tensor in trace.items():
            hook = tensor.register_hook(partial(boundary, name))
            stack.callback(hook.remove)
        for name, param in params.items():
            if getattr(param, "_post_accumulate_grad_hooks", None):
                raise ValueError(f"{name}: existing post-accumulate hooks are unsupported")
            stack.callback(setattr, param, "grad", param.grad)
            param.grad = None
            hook = param.register_post_accumulate_grad_hook(partial(export, f"param.{name}"))
            stack.callback(hook.remove)
        torch.autograd.backward(logp, seed, inputs=tuple(params.values()))
    for name in params:
        if f"param.{name}" not in seen and f"param.{name}" not in expected_unused:
            raise ValueError(f"param.{name}: missing gradient")
    return captured
