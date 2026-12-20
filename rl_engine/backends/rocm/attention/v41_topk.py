# SPDX-License-Identifier: Apache-2.0
"""V4.1 Indexer selection on the item 17 stable Top-K kernel; ties go to the smaller column."""

import torch
import torch.nn.functional as F
import triton

from .indexer_topk import TritonIndexerTopKBackend

_backends = {}


def stable_topk(scores, k):
    """Best k non -inf columns of scores[..., N], ascending with -1 padding last."""
    *lead, width = scores.shape
    if scores.dtype != torch.float32 or scores.device.type != "cuda" or not torch.version.hip:
        raise ValueError("stable top-k requires FP32 scores on AMD ROCm")
    if not 0 < k <= width or (k < width and k & (k - 1)):
        raise ValueError("k must be a power of two unless it covers every column")
    flat = scores.reshape(-1, width).contiguous()
    backend = _backends.get(flat.device)
    if backend is None:
        with torch.cuda.device(flat.device):
            backend = _backends[flat.device] = TritonIndexerTopKBackend()
    lengths = torch.full((flat.shape[0],), width, dtype=torch.int32, device=flat.device)
    # tl.topk does not compile for k=1.
    picked = backend.select(flat, lengths, max(2, triton.next_power_of_2(k)))[:, :k]
    picked = torch.where(picked < 0, width, picked).sort(-1).values
    return torch.where(picked == width, -1, picked).reshape(*lead, k)


def candidate_block_ids(scores, lengths, topk, block):
    """Blocks ranked by their best score with the newest visible block pinned; stable_topk order."""
    width = scores.shape[-1]
    blocks = (
        F.pad(scores, (0, -width % block), value=-torch.inf).unflatten(-1, (-1, block)).amax(-1)
    )
    last = (torch.as_tensor(lengths, device=scores.device) - 1) // block
    blocks = blocks.masked_fill(
        torch.arange(blocks.shape[-1], device=scores.device) == last, torch.inf
    )
    return stable_topk(blocks, min(topk, blocks.shape[-1]))


def candidate_mask(picked, width, block):
    """Columns [..., width] that fall in the picked blocks (-1 entries pick nothing)."""
    count = -(-width // block)
    return (
        torch.zeros((*picked.shape[:-1], count + 1), device=picked.device, dtype=torch.bool)
        .scatter_(-1, torch.where(picked < 0, count, picked).long(), True)[..., :-1]
        .repeat_interleave(block, -1)[..., :width]
    )
