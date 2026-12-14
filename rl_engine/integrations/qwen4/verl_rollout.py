# SPDX-License-Identifier: Apache-2.0
"""Opt-in verl replica. Call register() before resolving replicas in the trainer."""

import ray
import torch
from verl.workers.rollout.replica import RolloutReplicaRegistry
from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica

from .sync import Qwen4Sync, capture_qsa


class Qwen4WorkerExtension(vLLMColocateWorkerExtension):
    _qsa_capture = None

    def qwen4_commit(self, version):
        model = self.get_model()
        model.rlk_weight_version = version
        return model.rlk_weight_version

    def qwen4_record(self, version):
        model = self.get_model()
        if model.rlk_weight_version != version or self._qsa_capture is not None:
            raise RuntimeError("stale Qwen4 worker or unfinished capture")
        if self.rank == 0:
            self._qsa_capture = capture_qsa(model.language_model.model.layers)

    def qwen4_finish(self):
        if self._qsa_capture is None:
            return None
        rows, hooks = self._qsa_capture
        self._qsa_capture = None
        for hook in hooks:
            hook.remove()
        # collective_rpc has no nested ndarray type hints. vLLM would
        # decode the shape/dtype/buffer descriptor as a list of fields.
        return {i: torch.cat(parts).cpu().numpy().tobytes() for i, parts in rows.items() if parts}


class Qwen4Server(Qwen4Sync, vLLMHttpServer):
    def _get_worker_extension_cls(self):
        cfg = self.config
        if (
            not cfg.enforce_eager
            or not cfg.enable_rollout_routing_replay
            or not cfg.enable_prefix_caching
            or cfg.data_parallel_size != 1
            or cfg.pipeline_model_parallel_size != 1
            or (cfg.mtp and cfg.mtp.enable and cfg.mtp.enable_rollout)
        ):
            raise NotImplementedError(
                "Qwen4 replay needs eager R3, DP=PP=1, prefix caching and no MTP"
            )
        return f"{__name__}.Qwen4WorkerExtension"


class Qwen4Replica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(Qwen4Server)


def register():
    """Register in the current trainer process only, for a Qwen4-only rollout pool."""
    RolloutReplicaRegistry.register("vllm", lambda: Qwen4Replica)
