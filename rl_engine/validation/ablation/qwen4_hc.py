# SPDX-License-Identifier: Apache-2.0
"""Controlled cast and reduction variants for the Qwen4 hyper-connection."""

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

STREAMS = 4
HIDDEN = 2048
RANK = 256
WIDTH = STREAMS * HIDDEN
CAST_POINTS = ("down", "silu", "up")


def lowrank_trace(
    normalized: Tensor,
    down_weight: Tensor,
    up_weight: Tensor,
    *,
    omit_cast: str | None = None,
    stream_order: tuple[int, ...] = (0, 1, 2, 3),
) -> dict[str, Tensor]:
    """Return FP32 intermediates with the BF16 store boundaries emulated.

    The projection implementation is shared by all diagnostic variants.
    Injection logits keep their BF16 boundary even when testing the down cast
    before SiLU.
    """
    if normalized.dtype != torch.bfloat16:
        raise ValueError("normalized must be bfloat16 to emulate BF16 store boundaries")
    if omit_cast is not None and omit_cast not in CAST_POINTS:
        raise ValueError(f"unknown cast point {omit_cast!r}")
    if sorted(stream_order) != list(range(STREAMS)):
        raise ValueError("stream_order must be a permutation of the four streams")

    def store(value: Tensor, point: str) -> Tensor:
        return value if point == omit_cast else value.to(normalized.dtype).float()

    if normalized.ndim != 2 or up_weight.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("normalized, down_weight and up_weight must be matrices")
    if not normalized.shape[1] or normalized.shape[1] % STREAMS or not up_weight.shape[1]:
        raise ValueError("expected a positive four-stream width and rank")
    if down_weight.shape[1] != normalized.shape[1]:
        raise ValueError("down_weight input width must equal normalized width")
    if up_weight.shape[0] != normalized.shape[-1]:
        raise ValueError("up_weight output width must equal normalized width")
    rank = up_weight.shape[1]
    if down_weight.shape[0] < rank or rank < down_weight.shape[0] < rank + STREAMS:
        raise ValueError(
            "down_weight must provide the low-rank rows and optional 4-stream injection"
        )
    down = F.linear(normalized.float(), down_weight.float())
    result = {"down": store(down[:, :rank], "down")}
    if down.shape[1] >= rank + STREAMS:
        result["injection"] = down[:, rank : rank + STREAMS].to(normalized.dtype)
    result["silu"] = store(F.silu(result["down"] / STREAMS), "silu")
    result["up"] = store(F.linear(result["silu"], up_weight.float()), "up")
    values = normalized.float().unflatten(1, (STREAMS, -1))
    gates = result["up"].sigmoid().unflatten(1, (STREAMS, -1))
    acc = torch.zeros_like(values[:, 0])
    for stream in stream_order:
        acc = torch.addcmul(acc, values[:, stream], gates[:, stream])
    result["mixed"] = (acc / STREAMS).to(normalized.dtype)
    return result


def write_back_trace(
    residual: Tensor, block: Tensor, injection: Tensor, *, round_product: bool = False
) -> Tensor:
    """Hold the FP32 gain fixed and vary rounding at the residual update."""
    if residual.dtype != torch.bfloat16:
        raise ValueError("residual must be bfloat16 to emulate BF16 write-back rounding")
    streams = residual.float().unflatten(1, (STREAMS, -1))
    block = block.float().unsqueeze(1)
    gain = (2.0 * (injection.float() / STREAMS).sigmoid()).unsqueeze(-1)
    if round_product:
        updated = streams + (block * gain).to(residual.dtype).float()
    else:
        updated = torch.addcmul(streams, block, gain)
    return updated.flatten(1).to(residual.dtype)


def first_drift(
    reference: Mapping[str, Tensor], actual: Mapping[str, Tensor]
) -> dict[str, str | int] | None:
    """Find the first raw bit difference in execution order.

    Equal empty tensors have no differing bits. Benchmark callers must check
    that they actually measured a nonempty workload before claiming parity.
    """
    if tuple(reference) != tuple(actual):
        raise ValueError("trace tensor names or execution order differ")
    for name, expected in reference.items():
        got = actual[name]
        if got.shape != expected.shape or got.dtype != expected.dtype:
            raise ValueError(f"shape or dtype differs for {name}")
        expected_bits = expected.detach().contiguous().reshape(-1).view(torch.uint8)
        actual_bits = got.detach().contiguous().reshape(-1).view(torch.uint8)
        changed = (expected_bits != actual_bits).reshape(expected.numel(), expected.element_size())
        count = int(changed.any(dim=1).sum().item())
        if count:
            return {"tensor": name, "bit_mismatched_elements": count}
    return None
