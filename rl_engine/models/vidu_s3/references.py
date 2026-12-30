# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Avatar reference identities (RFC #1015 row 27).

Avatar attention tags every key/query of the current video chunk and of the
history with the identity row ``r_embed[0]`` and every reference image ``i``
(1-based, in request order) with row ``r_embed[i]``. The embedding table of the
released backbones has 8 rows (``reference_embeddings``): row 0 is the identity,
rows ``1..7`` are usable reference ids. The released runtime accepts at most
:data:`RELEASED_MAX_REFERENCES` images per request; the strict path accepts up to
the table's capacity so the id arithmetic is covered for every row.

Reference tokens are pinned at ``T=0`` of the RoPE timeline with their own H/W
grid, so reference KV does not depend on how much history exists, and the
reference stream attends only to itself: its KV is a function of the reference
latents (and weights) alone. That is what makes it cacheable across evaluations
and chunks until the references change.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from rl_engine.models.vidu_s3.config import ViduS3Config

RELEASED_MAX_REFERENCES = 3


def capacity(cfg: ViduS3Config) -> int:
    """Largest reference count the identity table can tag (row 0 is the identity)."""
    return max(cfg.reference_embeddings - 1, 0)


def reference_ids(grids: Sequence[tuple[int, int, int]]) -> list[int]:
    """Per-token identity row: image ``i`` (1-based) tags all of its ``T*H*W`` tokens."""
    return [i for i, shape in enumerate(grids, 1) for _ in range(math.prod(shape))]


def check_references(
    cfg: ViduS3Config,
    grids: Sequence[tuple[int, int, int]],
    *,
    limit: int | None = None,
) -> None:
    """Fail closed on reference sets the identity table or the released runtime cannot take."""
    if not cfg.is_avatar:
        raise ValueError("reference identities are an Avatar feature")
    cap = capacity(cfg) if limit is None else min(limit, capacity(cfg))
    if len(grids) > cap:
        raise ValueError(f"{len(grids)} references exceed the limit of {cap}")
    for grid in grids:
        if len(grid) != 3 or min(grid) < 1:
            raise ValueError(f"reference grid {grid} must be positive (frames, height, width)")
