# SPDX-License-Identifier: Apache-2.0
"""Opt-in measurement hooks for synchronous, colocated verl benchmark jobs."""

import json
import os
from pathlib import Path

import ray
import torch
from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import RolloutReplicaRegistry
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica

from .qwen4_perf import _workload, complete_step, measure_request


class MeasuredServer(vLLMHttpServer):
    _samples = None

    def start_measurement(self, engine):
        mode = os.environ.get("RL_KERNEL_QWEN4_ROLLOUT", "").strip()
        if (mode or "0") != {"veomni": "0", "rlkernel": "strict"}[engine]:
            raise ValueError("need native rollout for VeOmni and strict rollout for RL-Kernel")
        self._samples = []

    async def _generate_admitted(self, *args, **kwargs):
        request = await super()._generate_admitted(*args, **kwargs)
        if self._samples is not None and request is not None:
            self._samples.append(measure_request(request))
        return request

    def finish_measurement(self):
        samples, self._samples = self._samples, None
        return samples


class MeasuredReplica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(MeasuredServer)


def _reset_peak(worker):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)


def _read_peak(worker):
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated()


class MeasuredTrainer(PPOTrainerSync):
    """Keep the sync training schedule and collect exactly one row per trained step."""

    def on_train_begin(self):
        super().on_train_begin()
        cfg = self.config.actor_rollout_ref
        rollout = cfg.rollout
        mtp = cfg.model.get("mtp")
        if (
            rollout.name != "vllm"
            or rollout.disable_log_stats
            or not rollout.enable_rollout_routing_replay
        ):
            raise ValueError("need vLLM metrics and R3")
        if mtp and mtp.enable and mtp.enable_rollout:
            raise ValueError("the paired profile requires MTP off")
        self.path = Path(os.environ["RLK_QWEN4_PERF_OUTPUT"])
        config = json.loads(Path(os.environ["RLK_QWEN4_PERF_CONFIG"]).read_text())
        config.update(r3=True, mtp=False, memory_scope="actor_worker")
        self.measurements = dict(engine=cfg.actor.strategy, config=config, steps=[])

    def on_step_begin(self):
        super().on_step_begin()
        pool = self.llm_server_manager.get_pool_weight_transfer_targets
        self._servers = ray.get(pool.remote(LLMServerManager.HYBRID_POOL)).server_handles
        run = self.measurements
        ray.get([s.start_measurement.remote(run["engine"]) for s in self._servers])
        gpus = self.actor_rollout_wg.execute_all_sync("execute_with_func_generator", _reset_peak)
        if run["config"].setdefault("gpus", gpus) != gpus:
            raise ValueError("actor GPU layout changed")

    def on_step_end(self):
        super().on_step_end()
        self._peaks = self.actor_rollout_wg.execute_all_sync(
            "execute_with_func_generator", _read_peak
        )
        groups = ray.get([s.finish_measurement.remote() for s in self._servers])
        self._samples = [sample for group in groups for sample in group]

    def _compute_metrics(self, batch, metric_data, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metric_data, metrics, timing_raw, global_steps, epoch)
        step = complete_step(global_steps, metrics, self._samples, self._peaks)
        _workload(step, len(self.measurements["config"]["gpus"]))
        self.measurements["steps"].append(step)

    def on_train_end(self):
        super().on_train_end()
        with self.path.open("x") as stream:
            json.dump(self.measurements, stream, allow_nan=False)


# Only a benchmark job explicitly importing this module installs these overrides.
# Keep the "sync" name, which also controls the streaming dataloader's schedule.
TRAINER_REGISTRY["sync"] = MeasuredTrainer
RolloutReplicaRegistry.register("vllm", lambda: MeasuredReplica)
