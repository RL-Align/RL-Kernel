# SPDX-License-Identifier: Apache-2.0
"""Opt-in verl replica. Call register() before resolving replicas in the trainer."""

import hashlib
import json

import ray
import torch
from verl.workers.rollout.base import _ROLLOUT_REGISTRY
from verl.workers.rollout.replica import RolloutReplicaRegistry
from verl.workers.rollout.vllm import ServerAdapter
from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica

from .sync import Qwen4Sync, capture_qsa


def _parameter_digest(model):
    """Hash live parameters in registration order, bounding host staging per tensor."""
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        header = (name, str(param.dtype), list(param.shape))
        digest.update(json.dumps(header, separators=(",", ":")).encode() + b"\0")
        # Split before copying. Avoid a second model-sized allocation on either device.
        for chunk in param.detach().reshape(-1).split(4 * 1024**2):
            digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


class Qwen4WorkerExtension(vLLMColocateWorkerExtension):
    _qsa_capture = None

    def __new__(cls, **kwargs):
        worker = super().__new__(cls, **kwargs)
        cfg = kwargs["vllm_config"]
        # vLLM preserves the released architecture name. Enable verl's existing
        # frozen-table loader and level-2 sleep tracking for that alias, too.
        if "Qwen4MoeForConditionalGeneration" in cfg.model_config.architectures:
            worker._is_engram_model = True
        if (
            cfg.engram_config
            and cfg.engram_config.disk_offload
            and not worker._engram_weights_loaded
        ):
            # vLLM's dummy disk loader skips binding the backing shards.
            raise NotImplementedError("disk-backed Qwen4 PLE requires checkpoint initialization")
        return worker

    def qwen4_commit(self, version):
        if self._is_engram_model and not self._engram_weights_loaded:
            raise RuntimeError("cannot publish Qwen4 weights before loading PLE")
        model = self.get_model()
        digest = _parameter_digest(model)
        model.rlk_weight_version = version
        return version, digest

    def qwen4_record(self, version):
        model = self.get_model()
        if model.rlk_weight_version != version or self._qsa_capture is not None:
            raise RuntimeError("stale Qwen4 worker or unfinished capture")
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


class Qwen4ServerAdapter(ServerAdapter):
    async def update_weights(
        self, weights, global_steps=None, wire_format="named_tensors", **kwargs
    ):
        await super().update_weights(weights, global_steps, wire_format, **kwargs)
        # verl omits the step only when waking unchanged weights after validation.
        # The base adapter already completed IPC and cleared all caches.
        if self._has_server and global_steps is None:
            await self.server_handle.restore_weight_version.remote()


class Qwen4Server(Qwen4Sync, vLLMHttpServer):
    def _get_worker_extension_cls(self):
        cfg = self.config
        if (
            (
                self.capture_qsa
                and not (
                    cfg.enforce_eager
                    and cfg.enable_rollout_routing_replay
                    and cfg.enable_prefix_caching
                )
            )
            or cfg.data_parallel_size != 1
            or cfg.pipeline_model_parallel_size != 1
            or (cfg.mtp and cfg.mtp.enable and cfg.mtp.enable_rollout)
        ):
            raise NotImplementedError(
                "Qwen4 needs DP=PP=1 and no MTP. Capture also needs eager R3 and prefix caching"
            )
        return f"{__name__}.Qwen4WorkerExtension"


class Qwen4ReplayServer(Qwen4Server):
    capture_qsa = True


class Qwen4Replica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(self.server_type)

    server_type = Qwen4Server


class Qwen4ReplayReplica(Qwen4Replica):
    server_type = Qwen4ReplayServer


def register(*, capture=False):
    """Register in the trainer and actor processes of a Qwen4-only rollout pool."""
    _ROLLOUT_REGISTRY[("vllm", "async")] = f"{__name__}.Qwen4ServerAdapter"
    RolloutReplicaRegistry.register("vllm", lambda: Qwen4ReplayReplica if capture else Qwen4Replica)
