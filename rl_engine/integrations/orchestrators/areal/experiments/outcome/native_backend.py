# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""AReaL numerics backend of the native arms (B0, B0+): fused RoPE, nothing else.

AReaL builds Megatron models without Transformer Engine's fused RoPE. The protocol's native
baseline has it (``fused_native_kernels: true``), so the native arms load this backend through
``actor.megatron.numerics_backend``, the same AReaL hook the RL-Kernel arms use. It sets the
flag before the model is built, checks the built model, and leaves every operator to AReaL.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from rl_engine.integrations.orchestrators.areal.backend import require_fused_rope, set_rope_fusion

IMPORT_PATH = f"{__name__}:FusedNativeBackend"


class FusedNativeBackend:
    name = "native-fused"

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        if options:
            raise ValueError(f"the native backend takes no options, got {sorted(options)}")

    def configure(self, engine: Any, tf_config: Any) -> Any:
        return set_rope_fusion(engine, tf_config, True)

    def on_model_built(self, engine: Any, models: Sequence[Any]) -> None:
        require_fused_rope(models)
        print("[RL-Kernel][outcome] native model built with fused RoPE", flush=True)

    def lm_head_logprobs_fn(self, engine: Any, default_fn: Callable[..., Any]) -> None:
        return None


__all__ = ["FusedNativeBackend", "IMPORT_PATH"]
