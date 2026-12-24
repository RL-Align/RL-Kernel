# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM-Omni worker extension: verl-omni's colocate extension plus RL-Kernel's H3 binding.

Selected with ``+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.worker_extension_cls``. verl puts
``engine_kwargs`` after its own ``worker_extension_cls``, so the override wins, and vLLM-Omni
imports the class by name in every diffusion worker. That import installs the strict transition.
"""

from __future__ import annotations

import tempfile
from typing import Any

from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension

from rl_engine.integrations.engines.rollout.vllm.h3_omni_model import disable_engine_dit
from rl_engine.integrations.engines.rollout.vllm.h3_omni_worker import H3OmniWorkerExtension

from .transition import install_strict_transition

install_strict_transition()


class RLKernelH3OmniWorkerExtension(vLLMOmniColocateWorkerExtension, H3OmniWorkerExtension):
    """Takes the weights verl-omni's colocated sync brings from the actor rank on the same GPU."""

    def update_weights_from_ipc(self, base_sync_done: bool = False, **kwargs: Any):
        """Every sync, the first included, ends in :meth:`add_lora`."""
        super().update_weights_from_ipc(base_sync_done=True, **kwargs)

    def add_lora(self, lora_request: Any) -> bool:
        """Bind RL-Kernel's DiT on first use, then load what ``RLKernelH3Engine`` sent."""
        options = dict(lora_request.peft_config)
        scale = options.pop("scale")
        try:
            if self._rlk_h3 is None:
                self.rlk_h3_install(**options, release_weights=True)
            if lora_request.lora_tensors:
                with tempfile.NamedTemporaryFile() as file:
                    for piece in lora_request.lora_tensors.values():
                        piece.cpu().numpy().tofile(file)
                    self.rlk_h3_load_lora(file.name, scale=scale)
        except Exception as e:
            # verl-omni drops this call's reply: fail the next request, not run it on an old LoRA.
            disable_engine_dit(self._rlk_pipeline().transformer, f"the LoRA sync failed: {e}")
            raise
        return True
