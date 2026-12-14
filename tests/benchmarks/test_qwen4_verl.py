# SPDX-License-Identifier: Apache-2.0
"""Request collection at the verl/vLLM boundary."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest


def test_perf_server_collects_training_requests_only(monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("vllm")
    pytest.importorskip("transfer_queue")
    from verl.trainer.ppo.v1.trainer_base import TRAINER_REGISTRY
    from verl.workers.rollout.replica import RolloutReplicaRegistry
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.v1.metrics.stats import RequestStateStats

    with patch.dict(TRAINER_REGISTRY), patch.dict(RolloutReplicaRegistry._registry):
        from benchmarks.e2e.qwen4_verl import MeasuredServer

    server = object.__new__(MeasuredServer)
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
    monkeypatch.delenv("RL_KERNEL_QWEN4_ROLLOUT", raising=False)

    async def generate():
        server._admitting += 1
        assert await server._generate_admitted({}, None, "sample", None, 0) is request

    asyncio.run(generate())
    server.start_measurement("veomni")
    asyncio.run(generate())
    (sample,) = server.finish_measurement()
    assert (sample["prefill_s"], sample["decode_s"]) == (0.25, 0.75)
    asyncio.run(generate())
    assert server._samples is None
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "logprob")
    with pytest.raises(ValueError, match="strict"):
        server.start_measurement("rlkernel")
