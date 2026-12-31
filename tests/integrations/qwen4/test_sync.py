# SPDX-License-Identifier: Apache-2.0
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from rl_engine.integrations.qwen4.sync import (
    Qwen4Sync,
    capture_qsa,
    replay_actor_forward,
    replay_targets,
    teacher_forced_replay,
)


class Server:
    global_steps = 6
    config = SimpleNamespace(external_kv_cache_invalidation="reset", tensor_model_parallel_size=2)

    def __init__(self):
        self.engine = SimpleNamespace(
            reset_prefix_cache=AsyncMock(return_value=True),
            get_num_unfinished_requests=Mock(return_value=0),
            pause_generation=AsyncMock(),
            is_paused=AsyncMock(return_value=False),
            resume_generation=AsyncMock(),
        )
        self.rpc = AsyncMock(return_value=[(7, "a"), (7, "b")])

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
        server.rpc.return_value = [(7, "a"), (6, "b")]
        with pytest.raises(RuntimeError, match="worker"):
            await server.set_global_steps(7)
        assert server.global_steps == 6
        server.rpc.return_value = [(7, "a"), (7, "b")]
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
            await server.resume_engine_generation()
        with pytest.raises(RuntimeError, match="version"):
            await server.generate([5], {}, "sample")

    asyncio.run(run())


def test_restore_requires_cache_and_reacknowledgement_of_previous_version():
    async def run():
        server = Colocated()
        server._weight_hashes = ("a", "b")
        await server.collective_rpc("update_weights_from_ipc")
        with pytest.raises(RuntimeError, match="cache"):
            await server.restore_weight_version()
        await server.clear_kv_cache()
        with pytest.raises(RuntimeError, match="disagreement"):
            await server.restore_weight_version()
        with pytest.raises(RuntimeError, match="version"):
            await server.generate([5], {}, "sample")
        server.rpc.return_value = [(6, "a"), (6, "changed")]
        with pytest.raises(RuntimeError, match="digest"):
            await server.restore_weight_version()
        with pytest.raises(RuntimeError, match="version"):
            server.get_weight_ack()
        server.engine.resume_generation.assert_not_awaited()
        server.rpc.return_value = [(6, "a"), (6, "b")]
        await server.restore_weight_version()
        server.rpc.assert_awaited_with("qwen4_commit", args=(6,))
        assert server.global_steps == 6 and server._phase == "ready"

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


def test_veomni_replays_blocks_before_expansion_and_keeps_native_last_row():
    blocks = torch.full((8, 512), -1, dtype=torch.int32)
    blocks[3:7, 0] = 0
    blocks[7, :2] = torch.tensor([1, 0])
    selections = {i: blocks.numpy().tobytes() for i in range(3, 40, 4)}
    routes = torch.arange(8).expand(9, 40, 8).clone()
    routes[-1].zero_()
    trajectory = dict(
        prompts=torch.arange(6),
        responses=torch.arange(6, 9),
        routed_experts=routes,
        extra_fields=dict(global_steps=7, qwen4_inputs=list(range(8)), qwen4_qsa=selections),
    )
    router = Mock()

    def native(scores, visible, count):
        assert scores.shape == (1, 1, 2)
        return scores.topk(count).indices, visible

    layers = [None] * 40
    for i in selections:
        indexer = SimpleNamespace(veomni_qsa_indexer=native)
        layers[i] = SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))

    def forward(input_ids):
        assert input_ids.tolist() == [list(range(9))]
        for i in selections:
            select = layers[i].self_attn.indexer.veomni_qsa_indexer
            scores = torch.tensor([1.0, 0.0]).expand(1, 9, 2)
            visible = torch.ones_like(scores, dtype=torch.bool)
            _, valid = select(scores[:, :7], visible[:, :7], 2)
            assert valid.sum(-1).tolist() == [[0, 0, 0, 1, 1, 1, 1]]
            ids, _ = select(scores[:, 7:], visible[:, 7:], 2)
            assert ids.tolist() == [[[1, 0], [0, 1]]]

    model = Mock(side_effect=forward)
    model.get_decoder.return_value.layers = layers
    replay_actor_forward(model, trajectory, weight_version=7, router=router)
    assert torch.equal(router.begin_microbatch.call_args.kwargs["targets"][0], routes[:, 0])
    assert all(layers[i].self_attn.indexer.veomni_qsa_indexer is native for i in selections)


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
        capture_qsa = True

    async def run():
        server = Ready()
        blocks = {
            i: torch.full((3, 512), -1, dtype=torch.int32).numpy().tobytes()
            for i in range(3, 40, 4)
        }
        server.rpc.side_effect = [None, [blocks, blocks], None, [blocks, {}], None, [None, None]]
        params = {"skip_reading_prefix_cache": False}
        output = await server.generate([2, 3], params, "ok")
        assert params == {"skip_reading_prefix_cache": False}
        assert output.extra_fields["qwen4_inputs"] == [2, 3, 20]
        with pytest.raises(RuntimeError, match="TP workers"):
            await server.generate([2, 3], {}, "drift")
        with pytest.raises(asyncio.CancelledError):
            await server.generate([2, 3], {}, "abort")
        assert server.rpc.call_args.args == ("qwen4_finish",)

    asyncio.run(run())


def test_engine_pause_covers_external_and_cancelled_requests():
    async def run():
        server = Colocated()
        engine = server.engine
        engine.get_num_unfinished_requests.return_value = 1
        drained = asyncio.Event()

        async def drain(**kwargs):
            await drained.wait()

        engine.pause_generation.side_effect = drain
        refit = asyncio.create_task(server.collective_rpc("update_weights_from_ipc"))
        await asyncio.sleep(0)
        engine.pause_generation.assert_awaited_once_with(mode="wait", clear_cache=False)
        server.rpc.assert_not_awaited()
        engine.get_num_unfinished_requests.return_value = 0
        drained.set()
        await refit
        await server.clear_kv_cache()
        engine.resume_generation.assert_not_awaited()
        await server.set_global_steps(7)
        engine.resume_generation.assert_awaited_once()
        engine.is_paused.return_value = True
        await server.collective_rpc("update_weights_from_ipc")
        await server.clear_kv_cache()
        with pytest.raises(RuntimeError, match="version"):
            server.get_weight_ack()
        await server.restore_weight_version()
        server.rpc.reset_mock()
        assert server.get_weight_ack() == (7, ("a", "b"))
        server.rpc.assert_not_called()
        engine.resume_generation.assert_awaited_once()

    asyncio.run(run())


def test_sync_only_preserves_concurrency_and_prefix_reads():
    class Generate(Server):
        async def generate(self, prompt_ids, params, request_id):
            assert params == {}
            await self.done.wait()

    class Ready(Qwen4Sync, Generate):
        _phase = "ready"

    async def run():
        server = Ready()
        server.done = asyncio.Event()
        tasks = [asyncio.create_task(server.generate([1], {}, str(i))) for i in range(2)]
        await asyncio.sleep(0)
        assert server._active_requests == 2
        refit = asyncio.create_task(server.collective_rpc("update_weights_from_ipc"))
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="version"):
            await server.generate([1], {}, "late")
        server.rpc.assert_not_awaited()
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        server.rpc.assert_not_awaited()
        server.done.set()
        await tasks[1]
        await refit
        assert not server._active_requests
        server.rpc.assert_awaited_once()

    asyncio.run(run())


def test_closed_async_gate_rejects_retries_without_joining_refit_drain():
    async def run():
        server = Colocated()
        server._submission_paused = server._rejecting = True
        server.engine.is_paused.return_value = True
        aborted = SimpleNamespace(stop_reason="aborted", token_ids=[])
        server._park_until_admitted = AsyncMock(return_value=aborted)
        await server.collective_rpc("update_weights_from_ipc")
        with pytest.raises(RuntimeError, match="committed"):
            server.get_weight_ack()
        assert await server.generate([1], {}, "retry") is aborted
        server._park_until_admitted.assert_awaited_once_with("retry")
        assert server._active_requests == 0
        await server.clear_kv_cache()
        await server.set_global_steps(7)
        assert server.get_weight_ack() == (7, ("a", "b"))
        server.engine.resume_generation.assert_not_awaited()

    asyncio.run(run())
