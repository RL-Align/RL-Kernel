# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Worker RPCs of the Hy4.1-flash rollout (``worker_extension_cls``)."""

from __future__ import annotations

from dataclasses import astuple
from typing import Any

from rl_engine.integrations.hy41_flash.rollout_logprobs import LogprobLedger


class Hy41FlashWorkerExtension:
    """Mixed into vLLM's worker, which owns ``model_runner``."""

    model_runner: Any

    def rlk_enable_ledger(self) -> bool:
        """Start recording at the sampler; ``False`` on a stage that does not sample."""
        sampler = getattr(self.model_runner, "sampler", None)
        if sampler is None:
            return False
        if not hasattr(sampler, "rlk_ledger"):
            raise RuntimeError(
                f"{type(sampler).__name__} keeps no log-prob ledger: start vLLM with "
                "RL_KERNEL_HY41_ROLLOUT=1 and without watermarking"
            )
        sampler.rlk_lora_state = self.model_runner.lora_state
        sampler.rlk_ledger = LogprobLedger()
        return True

    def rlk_logprob_ledger(self, request_ids: list[str], drop: bool) -> dict[str, tuple]:
        """``LedgerEntry`` fields by request; vLLM's RPC does not keep dataclass types."""
        ledger = getattr(getattr(self.model_runner, "sampler", None), "rlk_ledger", None)
        if ledger is None:
            return {}
        return {name: astuple(e) for name, e in ledger.entries(request_ids, drop).items()}

    def rlk_model_class(self) -> str:
        """The model class vLLM built, to confirm the plugin took effect."""
        return type(self.model_runner.get_model()).__name__
