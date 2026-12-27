# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Run one fixed softcapped logprob schedule in tests and benchmarks."""

import torch

from rl_engine.backends.shared.triton.logprob.softcapped_selected_logprob import (
    TritonSoftcappedSelectedLogprobOp,
    _SoftcappedSelectedLogprobTritonFunction,
)


class FixedScheduleLogprob(TritonSoftcappedSelectedLogprobOp):
    """Compare ROW and PARALLEL on identical inputs without changing automatic dispatch."""

    def __init__(self, *, parallel: bool):
        self.parallel = parallel

    def forward(
        self, logits: torch.Tensor, token_ids: torch.Tensor, *, softcap: float
    ) -> torch.Tensor:
        return _SoftcappedSelectedLogprobTritonFunction.apply(
            logits, token_ids, softcap, self.parallel
        )
