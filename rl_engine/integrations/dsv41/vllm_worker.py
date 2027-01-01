# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM worker and verl worker extension for the DSv4.1 rollout plugin: adapter sync and sleep.

As ``rl_engine.integrations.dsv4.vllm_worker`` (DSv4), on vLLM main. Selected through verl's
``actor_rollout_ref.rollout.engine_kwargs.vllm``:
``worker_cls=rl_engine.integrations.dsv41.vllm_worker.RlkWorker`` and
``worker_extension_cls=rl_engine.integrations.dsv41.vllm_worker.RlkWorkerExtension``. The model
plugin loads through RL-Kernel's ``vllm.general_plugins`` entry point with
``RL_KERNEL_DSV41_ROLLOUT=1`` (and is registered again here, for a process that imports this
module first).

- Adapter sync: verl streams what the ``rlkernel`` engine's ``get_per_tensor_param`` yields,
  the BF16 LoRA adapters only; they are installed on :class:`Dsv41Model`'s layers
  (``RlkDeepseekV41ForCausalLM.rlk_set_lora``), not through vLLM's LoRA manager. verl's
  ``model.lora_rank`` stays 0; the rank is the engine's (``rlkernel.lora_rank``).
  A worker takes only the next sync (``weight_protocol``), reads the installed adapters back, and
  refuses every request after a sync that failed.
- Sleep: the base weights load once, from the checkpoint, and are never re-sent, so a sleep
  keeps them (level 1) even when verl asks for level 2.
"""

from __future__ import annotations

import os

os.environ.setdefault("RL_KERNEL_DSV41_ROLLOUT", "1")

from rl_engine.integrations.dsv41 import vllm_model  # noqa: E402

vllm_model.register()

import torch  # noqa: E402
from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (  # noqa: E402
    BucketedWeightReceiver,
)
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension  # noqa: E402
from vllm.logger import init_logger  # noqa: E402
from vllm.v1.worker.gpu_worker import Worker  # noqa: E402

from rl_engine.integrations.orchestrators.verl.weight_protocol import (  # noqa: E402
    descriptor,
    read_stream,
)
from rl_engine.models.deepseek_v4.lora import adapters_from_tensors  # noqa: E402

logger = init_logger(__name__)
# Negative control for the bitwise metric: receive the adapters but keep the old ones.
ENV_SKIP_SYNC = "RL_KERNEL_DSV41_SKIP_ADAPTER_SYNC"
__all__ = ["RlkWorker", "RlkWorkerExtension"]


def _plugin_model(runner):
    model = runner.get_model()
    while not hasattr(model, "rlk_set_lora") and hasattr(model, "model"):
        model = model.model  # a wrapper (CUDA graphs, compile)
    return model


class RlkWorker(Worker):
    def sleep(self, level: int = 1) -> None:
        """Always level 1: keep the base weights (see the module docstring)."""
        super().sleep(1)


class RlkWorkerExtension(vLLMColocateWorkerExtension):
    def monkey_patch_model(self, vocab_size: int, banned_token_ids=None):
        """verl's logits mask (out-of-vocabulary tail, banned ids) only: its MoE
        weight-loader patch walks vLLM's own model, which the plugin does not build."""
        from verl.workers.rollout.vllm_rollout.utils import monkey_patch_compute_logits

        for model in self._iter_all_models():
            monkey_patch_compute_logits(model, vocab_size, banned_token_ids)

    def update_weights_from_ipc(
        self, peft_config: dict | None = None, base_sync_done=False, use_shm=False
    ):
        if not (peft_config and base_sync_done):
            raise NotImplementedError(
                "DSv4.1 rollout plugin: the base weights come from the checkpoint; "
                "only LoRA adapters are synced (rlkernel engine)"
            )
        if getattr(self, "device", None) is None:
            self.device = torch.device("cuda", self.local_rank)
        received: dict[str, torch.Tensor] = {}

        def on_bucket_received(weights, is_last: bool) -> None:
            # Copy out of the reused IPC buffer. The checks come later: verl's sender waits forever
            # for a receiver that raises in here.
            received.update((name, t.to(self.device, copy=True)) for name, t in weights)

        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(), device=self.device, use_shm=use_shm
        )
        model = _plugin_model(self.model_runner)
        model.rlk_synced = False
        receiver.receive_weights(on_bucket_received=on_bucket_received)
        tensors = read_stream(received, version=model.rlk_syncs, checkpoint=model.rlk_release)
        self.rlk_install(tensors, peft_config)
        model.rlk_syncs += 1
        model.rlk_synced = True
        graphs = model.rlk_graphs
        if graphs is not None:  # a warning, because verl sets vLLM's log level to WARN
            logger.warning(
                "rlkernel: %d forwards from graphs, %d eager", graphs.replays, model.rlk_eager
            )

    def rlk_install(self, tensors: dict, peft_config: dict) -> None:
        if os.environ.get(ENV_SKIP_SYNC) == "1":
            logger.warning("rlkernel: %s=1, adapters NOT installed", ENV_SKIP_SYNC)
            return
        model = _plugin_model(self.model_runner)
        layers = [layer.index for layer in model.rlk_model.layers]
        alpha = float(peft_config["lora_alpha"])
        model.rlk_set_lora(adapters_from_tensors(tensors, layers, alpha))
        installed = model.rlk_model.lora_parameters()  # in the order of the stream
        if [descriptor(t) for t in installed] != [descriptor(t) for t in tensors.values()]:
            raise RuntimeError("rlkernel: the installed adapters are not the actor's")
        logger.info("rlkernel: installed %d adapter tensors", len(tensors))
