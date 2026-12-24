# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA graphs are off in strict v1 (plan 6.1 "Graphs"): CLI flags plus these assertions.

Ported from [I] ae646522b ``inkling2_strict/model.py:_restrict_cuda_graphs`` (there it
disabled phases; here a phase that is not disabled raises: the flags are required).
"""

from __future__ import annotations

import torch


def require_graphs_disabled() -> None:
    """Both resolved CUDA-graph phases must be ``disabled`` (no silent downgrade)."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec

    cfg = get_exec().graph.cuda_graph_config
    if cfg is None:
        # no resolved graph config at this pin's call site: fall back to the resolved CLI flags, never pass
        from sglang.srt.runtime_context import get_server_args

        args = get_server_args()
        if not (args.disable_prefill_cuda_graph is True and args.disable_decode_cuda_graph is True):
            raise RuntimeError("strict Muse Glimmer v1 runs eager: no graph config and graphs not disabled")
        return
    for phase_name in ("prefill", "decode"):
        phase = getattr(cfg, phase_name)
        if phase.backend != Backend.DISABLED:
            raise RuntimeError(
                f"strict Muse Glimmer v1 runs eager: {phase_name} CUDA graph backend is "
                f"{phase.backend}; start with --disable-prefill-cuda-graph --disable-decode-cuda-graph"
            )


def refuse_capture() -> None:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("strict Muse Glimmer v1 forward is not graph-capturable")
