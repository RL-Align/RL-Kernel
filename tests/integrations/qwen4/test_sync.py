# SPDX-License-Identifier: Apache-2.0
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from rl_engine.integrations.qwen4.sync import (
    Qwen4Sync,
    capture_qsa,
    replay_targets,
    teacher_forced_replay,
)


class Server:
    global_steps = 6
    config = SimpleNamespace(external_kv_cache_invalidation="reset", tensor_model_parallel_size=2)

    def __init__(self):
        self.engine = SimpleNamespace(reset_prefix_cache=AsyncMock(return_value=True))
        self.rpc = AsyncMock(return_value=[7, 7])

    async def collective_rpc(self, method, **kwargs):
        return await self.rpc(method, **kwargs)

    async def clear_kv_cache(self):
        await self._reset_prefix_cache()

    async def set_global_steps(self, step):
        self.global_steps = step


class Colocated(Qwen4Sync, Server):
    pass


def test_refit_requires_cache_and_all_worker_acks():
    async def run():
        server = Colocated()
        await server.collective_rpc("update_weights_from_ipc")
        server.engine.reset_prefix_cache.return_value = False
        with pytest.raises(RuntimeError, match="cache"):
            await server.clear_kv_cache()
        with pytest.raises(RuntimeError, match="cache"):
            await server.set_global_steps(7)
        assert server.global_steps == 6
        server.engine.reset_prefix_cache.return_value = True
        await server.clear_kv_cache()
        server.engine.reset_prefix_cache.assert_awaited_with(reset_connector=True)
        with pytest.raises(ValueError, match="version"):
            await server.set_global_steps(6)
        server.rpc.return_value = [7, 6]
        with pytest.raises(RuntimeError, match="worker"):
            await server.set_global_steps(7)
        assert server.global_steps == 6
        server.rpc.return_value = [7, 7]
        await server.set_global_steps(7)
        assert server.global_steps == 7
        with pytest.raises(RuntimeError, match="cache"):
            await server.set_global_steps(8)

    asyncio.run(run())


def test_partial_ipc_never_reopens_generation():
    async def run():
        server = Colocated()
        server.rpc.side_effect = OSError("transfer failed")
        with pytest.raises(OSError):
            await server.collective_rpc("update_weights_from_ipc")
        await server.clear_kv_cache()
        with pytest.raises(RuntimeError, match="cache"):
            await server.set_global_steps(7)
        with pytest.raises(RuntimeError, match="version"):
            await server.generate([5], {}, "sample")

    asyncio.run(run())


class Indexer(torch.nn.Module):
    def forward(self, scratch):
        return scratch, None


def test_chunks_keep_logical_order_and_detach_the_shared_buffer():
    indexers = {i: Indexer() for i in range(3, 40, 4)}
    layers = [None] * 40
    for i, indexer in indexers.items():
        layers[i] = SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))
    rows, handles = capture_qsa(layers)
    scratch = torch.full((8, 512), -1, dtype=torch.int32)
    scratch[3:7, 0] = 0
    scratch[7, :2] = torch.tensor([1, 0])
    for indexer in indexers.values():
        indexer(scratch[:7])
        indexer(scratch[7:])
    scratch.zero_()
    for hook in handles:
        hook.remove()
    blocks = {i: torch.cat(parts).numpy().tobytes() for i, parts in rows.items()}
    routes = torch.arange(8).expand(8, 40, 8).clone()
    output = SimpleNamespace(
        routed_experts=routes, extra_fields={"global_steps": 7, "qwen4_qsa": blocks}
    )
    targets, selections = replay_targets(output, weight_version=7, num_tokens=8, device="cpu")
    assert len(targets) == 40 and targets[39][-1].tolist() == list(range(8))
    assert selections[39][-1, :3].tolist() == [1, 0, -1]
    with pytest.raises(ValueError, match="version"):
        replay_targets(output, weight_version=8, num_tokens=8, device="cpu")
    output.extra_fields["qwen4_inputs"] = list(range(8))
    controller = Mock()
    with teacher_forced_replay(
        output, weight_version=7, input_ids=torch.arange(8), router=controller, indexers=indexers
    ):
        for indexer in indexers.values():
            assert indexer(scratch)[0][-1, :3].tolist() == [1, 0, -1]
    assert indexers[3](scratch)[0] is scratch
    controller.validate_replay.assert_called_once()
    assert torch.equal(controller.begin_microbatch.call_args.kwargs["targets"][39], targets[39])
    with pytest.raises(RuntimeError, match="missing QSA"):
        with teacher_forced_replay(
            output,
            weight_version=7,
            input_ids=torch.arange(8),
            router=controller,
            indexers=indexers,
        ):
            pass
    assert controller.clear.call_count == 2
    assert indexers[3](scratch)[0] is scratch
    original = blocks[3]
    blocks[3] = original[:-1]
    with pytest.raises(ValueError, match="payload"):
        replay_targets(output, weight_version=7, num_tokens=8, device="cpu")
    blocks[3] = bytes(4) + original[4:]
    with pytest.raises(ValueError, match="QSA"):
        replay_targets(output, weight_version=7, num_tokens=8, device="cpu")
    blocks[3] = original
    routes[0, 0, 0] = 1
    with pytest.raises(ValueError, match="R3"):
        replay_targets(output, weight_version=7, num_tokens=8, device="cpu")


def test_generate_transports_only_scored_rows_and_always_finishes():
    class Generate(Server):
        async def generate(self, prompt_ids, params, request_id):
            assert params["skip_reading_prefix_cache"] is True
            if request_id == "abort":
                raise asyncio.CancelledError
            return SimpleNamespace(
                routed_experts=torch.arange(8).expand(3, 40, 8),
                stop_reason="completed",
                num_preempted=0,
                extra_fields={"global_steps": self.global_steps},
                token_ids=[20, 30],
            )

    class Ready(Qwen4Sync, Generate):
        _phase = "ready"

    async def run():
        server = Ready()
        blocks = {
            i: torch.full((3, 512), -1, dtype=torch.int32).numpy().tobytes()
            for i in range(3, 40, 4)
        }
        server.rpc.side_effect = [None, [blocks, None], None, [None, None]]
        params = {"skip_reading_prefix_cache": False}
        output = await server.generate([2, 3], params, "ok")
        assert params == {"skip_reading_prefix_cache": False}
        assert output.extra_fields["qwen4_inputs"] == [2, 3, 20]
        with pytest.raises(asyncio.CancelledError):
            await server.generate([2, 3], {}, "abort")
        assert server.rpc.call_args.args == ("qwen4_finish",)

    asyncio.run(run())
