# SPDX-License-Identifier: Apache-2.0
"""Opt-in measurement hooks for synchronous, colocated verl benchmark jobs."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from threading import Event

import ray
import torch
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import RolloutReplicaRegistry
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer, vLLMReplica

from .qwen4_perf import _ACTOR_FIELDS, _workload, complete_step, measure_request

_POLL_MS = 20

# Both plugins register the same verl replica. Load QW4-54 first in either
# import order so the measured server retains its refit and cache lifecycle.
_SYNC_PLUGIN = "rl_engine.integrations.qwen4.verl_plugin"
if _SYNC_PLUGIN in os.environ.get("VERL_USE_EXTERNAL_MODULES", "").split(","):
    import_module(_SYNC_PLUGIN)
    _Server = RolloutReplicaRegistry.get("vllm").server_type
    if _Server.capture_qsa:
        raise ValueError("QSA capture serializes requests and changes prefix reuse")
else:
    _Server = vLLMHttpServer


class MeasuredServer(_Server):
    _samples = None

    def start_measurement(self, engine):
        mode = os.environ.get("RL_KERNEL_QWEN4_ROLLOUT", "").strip()
        if (mode or "0") != {"veomni": "0", "rlkernel": "strict"}[engine]:
            raise ValueError("need native rollout for VeOmni and strict rollout for RL-Kernel")
        cfg = self.engine.vllm_config
        if (
            cfg.speculative_config is not None
            or not cfg.aux_output_config.enable_return_routed_experts
        ):
            raise ValueError("need live R3 with speculation disabled")
        self._samples = []
        self._active = 0
        self._peak = 0
        return dict(
            max_num_seqs=cfg.scheduler_config.max_num_seqs,
            max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
            chunked_prefill=cfg.scheduler_config.enable_chunked_prefill,
            enforce_eager=cfg.model_config.enforce_eager,
            graph_mode=str(cfg.compilation_config.cudagraph_mode),
            kv_cache_dtype=cfg.cache_config.cache_dtype,
            kv_cache_dtype_skip_layers=sorted(cfg.cache_config.kv_cache_dtype_skip_layers),
            prefix_caching=cfg.cache_config.enable_prefix_caching,
            tp=cfg.parallel_config.tensor_parallel_size,
            pp=cfg.parallel_config.pipeline_parallel_size,
            dp=cfg.parallel_config.data_parallel_size,
        )

    async def _generate_admitted(self, *args, **kwargs):
        samples = self._samples
        if samples is None:
            return await super()._generate_admitted(*args, **kwargs)
        self._active += 1
        self._peak = max(self._peak, self._active)
        try:
            request = await super()._generate_admitted(*args, **kwargs)
            if request is not None:
                samples.append(measure_request(request))
            return request
        finally:
            self._active -= 1

    def finish_measurement(self):
        if self._active:
            raise RuntimeError("unfinished rollout requests")
        samples, self._samples = self._samples, None
        return samples, self._peak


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


def _sample_devices(gpus, stop):
    # The single-node trainer samples by physical UUID, independent of Ray's
    # CUDA_VISIBLE_DEVICES remapping. Include vLLM and all other processes.
    import pynvml

    pynvml.nvmlInit()
    try:
        devices = [pynvml.nvmlDeviceGetHandleByUUID(gpu) for gpu in gpus]
        peaks = [0] * len(devices)
        while True:
            for i, device in enumerate(devices):
                peaks[i] = max(peaks[i], pynvml.nvmlDeviceGetMemoryInfo(device).used)
            if stop.wait(_POLL_MS / 1000):
                return peaks
    finally:
        pynvml.nvmlShutdown()


def _actor_settings(worker):
    cfg = worker.actor.engine.engine_config
    settings = {key: getattr(cfg, key) for key in _ACTOR_FIELDS}
    # verl dispatches replay by actor strategy. An engine may be configured
    # for R3 while the outer worker never passes routes to the actor.
    settings["router_replay"] = (
        cfg.router_replay.mode if worker.enable_routing_replay else "disabled"
    )
    settings.update(
        {
            key: value
            for key, value in vars(cfg).items()
            if key.endswith("_implementation")
            or key in ("strategy", "use_torch_compile", "full_determinism")
        }
    )
    return settings


class MeasuredTrainer(PPOTrainerSync):
    """Keep the sync training schedule and collect exactly one row per trained step."""

    def fit(self, streaming_dataloader):
        self._stop = Event()
        with ThreadPoolExecutor(max_workers=1) as self._pool:
            try:
                return super().fit(streaming_dataloader)
            finally:
                # DataLoaderExhausted and exceptions can both bypass on_step_end.
                self._stop.set()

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
        if mtp and mtp.enable and (mtp.enable_train or mtp.enable_rollout):
            raise ValueError("the paired profile requires MTP off")
        self.path = Path(os.environ["RLK_QWEN4_PERF_OUTPUT"])
        if self.path.exists():
            raise FileExistsError(self.path)
        self.journal = self.path.with_suffix(self.path.suffix + ".jsonl")
        config = json.loads(Path(os.environ["RLK_QWEN4_PERF_CONFIG"]).read_text())
        # execute_all_sync uses the method name on WorkerDict, bypassing spawn's role aliases.
        role = (
            Role.ActorRolloutRef
            if Role.ActorRolloutRef in self.role_worker_mapping
            else Role.ActorRollout
        )
        settings = self.actor_rollout_wg.execute_all_sync(
            f"{role}_execute_with_func_generator", _actor_settings
        )
        if (
            not settings
            or settings[0]["router_replay"] != "R3"
            or any(s != settings[0] for s in settings)
        ):
            raise ValueError("need matching actor settings with R3")
        config.update(r3=True, mtp=False, nvml_poll_ms=_POLL_MS)
        self.measurements = dict(
            engine=settings[0]["strategy"], actor_settings=settings[0], config=config, steps=[]
        )

    def on_step_begin(self):
        super().on_step_begin()
        pool = self.llm_server_manager.get_pool_weight_transfer_targets
        self._servers = ray.get(pool.remote(LLMServerManager.HYBRID_POOL)).server_handles
        run = self.measurements
        runtime = ray.get([s.start_measurement.remote(run["engine"]) for s in self._servers])
        gpus = self.actor_rollout_wg.execute_all_sync("execute_with_func_generator", _reset_peak)
        if not run["steps"]:
            run["config"].update(gpus=gpus, vllm=runtime)
            with self.journal.open("x") as stream:
                stream.write(
                    json.dumps({k: v for k, v in run.items() if k != "steps"}, allow_nan=False)
                    + "\n"
                )
        elif run["config"]["gpus"] != gpus or run["config"]["vllm"] != runtime:
            raise ValueError("GPU layout or runtime configuration changed")
        self._stop.clear()
        self._nvml = self._pool.submit(_sample_devices, gpus, self._stop)

    def on_step_end(self):
        super().on_step_end()
        self._peaks = self.actor_rollout_wg.execute_all_sync(
            "execute_with_func_generator", _read_peak
        )
        self._stop.set()
        self._devices = self._nvml.result()
        groups = ray.get([s.finish_measurement.remote() for s in self._servers])
        self._samples = [sample for group, _ in groups for sample in group]
        self._concurrency = [n for _, n in groups]

    def _compute_metrics(self, batch, metric_data, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metric_data, metrics, timing_raw, global_steps, epoch)
        step = complete_step(
            global_steps,
            metrics,
            self._samples,
            self._peaks,
            device_bytes=self._devices,
            concurrency=self._concurrency,
        )
        _workload(step, self.measurements["config"])
        with self.journal.open("a") as stream:
            stream.write(json.dumps(step, allow_nan=False) + "\n")
        self.measurements["steps"].append(step)

    def on_train_end(self):
        super().on_train_end()
        with self.path.open("x") as stream:
            json.dump(self.measurements, stream, allow_nan=False)


# Only a benchmark job explicitly importing this module installs these overrides.
# Keep the "sync" name, which also controls the streaming dataloader's schedule.
TRAINER_REGISTRY["sync"] = MeasuredTrainer
RolloutReplicaRegistry.register("vllm", lambda: MeasuredReplica)
