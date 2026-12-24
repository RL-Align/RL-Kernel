# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Megatron-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


class MegatronIntegration(FrameworkOperatorIntegration):
    def __init__(
        self,
        plan: IntegrationPlan,
        *,
        rl_kernel_operators: Mapping[str, Callable[..., Any]],
    ) -> None:
        super().__init__(
            framework="megatron",
            target="training",
            plan=plan,
            rl_kernel_operators=rl_kernel_operators,
        )

    @staticmethod
    def packed_forward(
        model,
        tokens,
        attention_mask,
        position_ids,
        response_mask,
        loss_mask,
        *,
        cp_world_size=1,
        packed_seq_params=None,
    ):
        """Explicit dense Qwen input boundary for recomputation and training.

        Return packed model output, mapping and selectors. The caller can drop the
        batch after loss construction. Autograd retains only its live dependencies.
        No mapping or model activation is cached across rollout or optimizer steps.
        """
        from rl_engine.runtime.registry import kernel_registry

        if packed_seq_params is not None or cp_world_size != 1:
            raise ValueError("expected unpacked inputs and CP=1")
        pack = kernel_registry.get_op("training_pack", tokens.device)
        batch = pack(tokens, attention_mask, position_ids, response_mask, loss_mask)
        if not batch.tokens.numel():
            return None, batch.layout, batch.response_mask, batch.loss_mask
        from megatron.core.packed_seq_params import PackedSeqParams

        params = PackedSeqParams(**batch.layout.thd_kwargs())
        output = model(
            input_ids=batch.tokens.unsqueeze(0),
            position_ids=batch.position_ids.unsqueeze(0),
            attention_mask=None,
            packed_seq_params=params,
        )
        return output, batch.layout, batch.response_mask, batch.loss_mask

    def attention(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("attention", native, *args, **kwargs)

    def ffn(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("ffn", native, *args, **kwargs)

    def logp(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("logp", native, *args, **kwargs)


__all__ = ["MegatronIntegration"]
