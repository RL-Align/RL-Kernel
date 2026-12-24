# SPDX-License-Identifier: Apache-2.0
"""Request collection at the verl/vLLM boundary."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest


@pytest.fixture
def hooks():
    pytest.importorskip("verl")
    pytest.importorskip("vllm")
    pytest.importorskip("transfer_queue")
    from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY
    from verl.workers.rollout.replica import RolloutReplicaRegistry

    with patch.dict(TRAINER_REGISTRY), patch.dict(RolloutReplicaRegistry._registry):
        from benchmarks.e2e import qwen4_verl

        yield qwen4_verl


def test_perf_server_collects_training_requests_only(monkeypatch, hooks):
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.v1.metrics.stats import RequestStateStats

    server = object.__new__(hooks.MeasuredServer)
    server._admitting = 0
    queue = Mock()
    request = RequestOutput(
        "sample",
        None,
        [1, 2],
        None,
        [CompletionOutput(0, "", [3, 4], None, None)],
        True,
        metrics=RequestStateStats(scheduled_ts=10, first_token_ts=10.25, last_token_ts=11),
    )
    queue.get_nowait.return_value = request
    server.engine = Mock(add_request=AsyncMock(return_value=queue))
    cfg = server.engine.vllm_config
    cfg.speculative_config = None
    cfg.aux_output_config.enable_return_routed_experts = True
    cfg.scheduler_config.max_num_seqs = 3
    cfg.cache_config.kv_cache_dtype_skip_layers = ["3"]
    monkeypatch.delenv("RL_KERNEL_QWEN4_ROLLOUT", raising=False)

    async def generate():
        server._admitting += 1
        assert await server._generate_admitted({}, None, "sample", None, 0) is request

    asyncio.run(generate())
    runtime = server.start_measurement("veomni")
    assert runtime["max_num_seqs"] == 3
    assert runtime["kv_cache_dtype_skip_layers"] == ["3"]
    asyncio.run(generate())
    (sample,), peak = server.finish_measurement()
    assert peak == 1
    assert (sample["prefill_s"], sample["decode_s"]) == (0.25, 0.75)
    asyncio.run(generate())
    assert server._samples is None
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "logprob")
    with pytest.raises(ValueError, match="strict"):
        server.start_measurement("rlkernel")


def test_completed_step_survives_interruption(hooks, tmp_path, monkeypatch):
    trainer = object.__new__(hooks.MeasuredTrainer)
    trainer.journal = tmp_path / "run.json.jsonl"
    trainer.measurements = {"config": {"gpus": ["gpu0"], "vllm": [{}]}, "steps": []}
    trainer._samples = [
        dict(prompt_tokens=1, output_tokens=2, prompt_sha256="a" * 64, prefill_s=1, decode_s=1)
    ]
    trainer._peaks, trainer._devices, trainer._concurrency = [10], [20], [1]

    def run(self, data):
        metrics = {"perf/total_num_tokens": 3, "perf/time_per_step": 2}
        self._compute_metrics(None, {}, metrics, {}, 1, 0)
        self._nvml = self._pool.submit(self._stop.wait, 5)
        raise RuntimeError("next step failed")

    monkeypatch.setattr(hooks.PPOTrainerSync, "fit", run)
    monkeypatch.setattr(hooks.PPOTrainerSync, "_compute_metrics", Mock())
    with pytest.raises(RuntimeError, match="next step failed"):
        trainer.fit(None)
    assert trainer._nvml.result()
    assert json.loads(trainer.journal.read_text()) == trainer.measurements["steps"][0]


def test_actor_replay_requires_verl_dispatch(hooks):
    from verl.workers.config.engine import EngineRouterReplayConfig, VeOmniEngineConfig

    cfg = VeOmniEngineConfig(router_replay=EngineRouterReplayConfig(mode="R3"))
    worker = SimpleNamespace(
        actor=SimpleNamespace(engine=SimpleNamespace(engine_config=cfg)),
        enable_routing_replay=False,
    )
    assert hooks._actor_settings(worker)["router_replay"] == "disabled"
    worker.enable_routing_replay = True
    assert hooks._actor_settings(worker)["router_replay"] == "R3"
