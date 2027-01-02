# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LingBot-VLA 2.0 frozen vision tower, RFC #1539 row 09."""

from torch import Tensor

from rl_engine.backends.cuda.attention import UnmaskedSelfAttentionOp
from rl_engine.ops.embedding.patch_position_embed import check_bf16


def vision_attention(q: Tensor, k: Tensor, v: Tensor, *, op: UnmaskedSelfAttentionOp) -> Tensor:
    """Attend within each image, in row 07's BF16 [images, 256, 16, 64] layout.

    Q and K already have the 2D rotation. Both rollout and training pass the same
    strict forward-only operator, shared with pi0.5 (RFC #1538 row 09).
    """
    if not isinstance(op, UnmaskedSelfAttentionOp):
        raise TypeError("vision_attention requires UnmaskedSelfAttentionOp")
    check_bf16("vision_attention", q=(q, 4), k=(k, 4), v=(v, 4))
    # Joining images on the patch axis would let one camera see the others.
    if q.shape[1:] != (256, 16, 64) or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("vision_attention requires q/k/v shaped [images, 256, 16, 64]")
    out = op(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)
