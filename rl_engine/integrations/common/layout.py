# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The canonical reduction layout a strict process is running under.

Every strict site reads these two variables and, when one is unset, falls back
to its *own* physical tensor-parallel size.  That fallback is how two sides of
one run can each pass their own check and still reduce in different trees:
nothing compares the two values.  The launch wrapper decides the layout; this
module is how a finished run can be shown to have kept it.
"""

from __future__ import annotations

import os

#: One canonical tree for the tensor-parallel reductions, read by every strict
#: site on both sides (Megatron's ffn and selected-logprob routes, the vLLM ffn,
#: o_proj and selected-logprob routes).
CANONICAL_TP_ENV = "RL_KERNEL_STRICT_CANONICAL_TP"

#: The training-side selected-logprob provider's canonical padded vocabulary.
CANONICAL_VOCAB_ENV = "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"

RECORDED_ENVIRON = (CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV)


def recorded_layout() -> dict[str, str] | None:
    """The layout this process would reduce with, exactly as it was read.

    Values stay strings so a record distinguishes what this code would have
    written from whatever a shell actually carried.  ``None`` means nothing was
    recorded -- which is not "the default applies": the default *is* the per-site
    fallback that produced the divergence.
    """
    recorded = {
        name: os.environ[name] for name in RECORDED_ENVIRON if os.environ.get(name, "").strip()
    }
    return recorded or None


__all__ = [
    "CANONICAL_TP_ENV",
    "CANONICAL_VOCAB_ENV",
    "RECORDED_ENVIRON",
    "recorded_layout",
]
