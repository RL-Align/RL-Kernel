# SPDX-License-Identifier: Apache-2.0
"""Boundaries that require an installed verl and vLLM."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import torch

pytest.importorskip("verl")
pytest.importorskip("vllm")


def test_validation_restores_unchanged_weights():
    from verl.workers.rollout.vllm import vllm_rollout

    from rl_engine.integrations.qwen4.verl_rollout import Qwen4Server, Qwen4ServerAdapter

    async def run():
        server = object.__new__(Qwen4Server)
        server.config = SimpleNamespace(
            external_kv_cache_invalidation="reset", tensor_model_parallel_size=1
        )
        server.global_steps = None
        server.node_rank = 0
        server.engine = SimpleNamespace(
            collective_rpc=AsyncMock(
                side_effect=[[None], [(6, "a")], [None], [(6, "a")], [None], [(7, "b")]]
            ),
            is_paused=AsyncMock(return_value=False),
            get_num_unfinished_requests=lambda: 0,
            pause_generation=AsyncMock(),
            resume_generation=AsyncMock(),
            reset_prefix_cache=AsyncMock(return_value=True),
            reset_mm_cache=AsyncMock(),
            reset_encoder_cache=AsyncMock(),
        )
        adapter = object.__new__(Qwen4ServerAdapter)
        adapter._has_server = True
        adapter.rollout_rank = adapter.replica_rank = 0
        adapter.zmq_handle = "unused"
        adapter.use_shm = False
        adapter.config = SimpleNamespace(
            checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1)
        )
        methods = ("collective_rpc", "clear_kv_cache", "set_global_steps", "restore_weight_version")
        adapter.server_handle = SimpleNamespace(
            **{name: SimpleNamespace(remote=getattr(server, name)) for name in methods}
        )
        with patch.object(vllm_rollout, "BucketedWeightSender") as sender:
            sender.return_value.async_send_weights = AsyncMock()
            await adapter.update_weights(iter(()), global_steps=6)
            await adapter.update_weights(iter(()))
            assert server.global_steps == 6 and server._phase == "ready"
            await adapter.update_weights(iter(()), global_steps=7)
            assert server.global_steps == 7 and server._phase == "ready"
            assert server.engine.reset_prefix_cache.await_count == 3

    asyncio.run(run())


def test_released_alias_uses_verl_frozen_table_loader(tmp_path, monkeypatch):
    import json

    from safetensors.torch import save_file
    from verl.workers.rollout.vllm.utils import vllm_utils

    from rl_engine.integrations.qwen4.verl_rollout import Qwen4WorkerExtension

    monkeypatch.setattr(vllm_utils, "set_death_signal", lambda: None)
    monkeypatch.setattr(vllm_utils.VLLMHijack, "hijack", lambda: None)
    cfg = SimpleNamespace(
        load_config=SimpleNamespace(load_format="dummy"),
        model_config=SimpleNamespace(
            architectures=["Qwen4MoeForConditionalGeneration"], model=str(tmp_path)
        ),
        quant_config=None,
        engram_config=None,
        speculative_config=None,
    )
    model = torch.nn.Module()
    model.ngram_embedding = torch.nn.Embedding(3, 2)
    key = "ngram_embedding.weight"
    expected = torch.arange(6).reshape(3, 2).float()
    save_file({key: expected}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors"}})
    )
    worker = Qwen4WorkerExtension.__new__(Qwen4WorkerExtension, vllm_config=cfg)
    worker.model_runner = SimpleNamespace(model=model, vllm_config=cfg)
    worker.get_model = lambda: model
    worker._update_weights = lambda batch, **kwargs: model.load_state_dict(dict(batch))
    with pytest.raises(RuntimeError, match="PLE"):
        worker.qwen4_commit(6)
    worker._sync_engram_weights_if_needed(received_engram_from_ipc=False)
    version, digest = worker.qwen4_commit(6)
    assert version == 6 and len(digest) == 64
    assert torch.equal(model.ngram_embedding.weight, expected)
    with torch.no_grad():
        model.ngram_embedding.weight[0, 0] += 1
    assert worker.qwen4_commit(6)[1] != digest
