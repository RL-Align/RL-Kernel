# SPDX-License-Identifier: Apache-2.0
"""Raw per-sample rollout records and per-request seeds for the Plugin regression.

``RecordingAgentLoopManager`` replaces verl's AgentLoopManagerTQ through
``actor_rollout_ref.rollout.agent.agent_loop_manager_class``; verl itself is not patched.
"""

import contextvars
import os
from pathlib import Path

import ray
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ

from .generated_batches import request_seed, sample_key, write_json

# AgentLoopWorkerTQ is already a Ray actor class; its undecorated class is the first base of Ray's wrapper.  # noqa: E501
_WORKER_BASE = AgentLoopWorkerTQ.__ray_metadata__.modified_class.__mro__[1]
assert _WORKER_BASE.__name__ == "AgentLoopWorkerTQ"


def per_request_seed_enabled():
    """RLK_PLUGIN_PER_REQUEST_SEED=0 leaves sampling_params exactly as official verl builds them."""
    return os.environ.get("RLK_PLUGIN_PER_REQUEST_SEED", "1") == "1"


_SERVED = contextvars.ContextVar("rlk_served_servers", default=None)


class SeededAgentLoopWorker(_WORKER_BASE):  # type: ignore[misc,valid-type]  # base found at runtime
    """Only adds the per-request seed to the sampling parameters; nothing is recorded or synchronised."""  # noqa: E501

    def __init__(self, *args, **kwargs):
        # Ray pickles the wrappers it puts around an actor class's methods by value. The inherited
        # AgentLoopWorkerTQ.__init__ cannot be looked up by import (the module name is the Ray actor class), so  # noqa: E501
        # it would be copied together with its own class cell and its zero-argument super() would no longer  # noqa: E501
        # match the worker's class. A method defined here is pickled by reference.
        super().__init__(*args, **kwargs)

    async def _run_agent_loop(
        self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs
    ):
        if not trajectory["validate"] and per_request_seed_enabled():
            seed = request_seed(kwargs["index"], kwargs["session_id"])
            sampling_params, trajectory = dict(sampling_params, seed=seed), dict(
                trajectory, seed=seed
            )
        return await super()._run_agent_loop(
            sampling_params, trajectory, agent_name=agent_name, trace=trace, **kwargs
        )


class RecordingAgentLoopWorker(SeededAgentLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rlk_engine_of_server = {}
        self._rlk_in_flight = 0
        acquire = self.llm_client._acquire_server

        async def recorded(request_id, **extra):
            server_id, handle = await acquire(request_id, **extra)
            served = _SERVED.get()
            if served is not None:
                served.append((server_id, handle))
            return server_id, handle

        self.llm_client._acquire_server = recorded

    def _rlk_mark(self, name):
        from .hbm import mark_phase

        mark_phase(ray.util.get_node_ip_address(), f"agent-loop-worker-{os.getpid()}", name)

    async def _run_agent_loop(
        self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs
    ):
        if trajectory["validate"]:
            return await super()._run_agent_loop(
                sampling_params, trajectory, agent_name=agent_name, trace=trace, **kwargs
            )
        token = _SERVED.set([])
        if not self._rlk_in_flight:
            self._rlk_mark("generating")
        self._rlk_in_flight += 1
        try:
            return await super()._run_agent_loop(
                sampling_params,
                trajectory,
                agent_name=agent_name,
                trace=trace,
                **kwargs,
            )
        finally:
            self._rlk_in_flight -= 1
            if not self._rlk_in_flight:
                self._rlk_mark("idle")
            _SERVED.reset(token)

    async def _engine_index(self, server_id, handle):
        if server_id not in self._rlk_engine_of_server:
            self._rlk_engine_of_server[server_id] = await handle.__ray_call__.remote(
                lambda server: server.replica_rank
            )
        return self._rlk_engine_of_server[server_id]

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        await super()._agent_loop_postprocess(output, validate, **kwargs)
        if validate:
            return
        outputs = output if isinstance(output, list) else [output]
        final = outputs[-1]
        served = _SERVED.get() or []
        engines = [(sid, await self._engine_index(sid, handle)) for sid, handle in served]
        step, session = int(kwargs["global_steps"]), int(kwargs["session_id"])
        key = sample_key(kwargs["index"], session)
        record = dict(
            id=f"step{step}-{kwargs['uid']}-{session}",
            group_id=str(kwargs["uid"]),
            step=step,
            sample_index=str(kwargs["index"]),
            rollout_n=session,
            sample_key=key,
            seed=request_seed(kwargs["index"], session) if per_request_seed_enabled() else None,
            engine_index=[engine for _, engine in engines],
            server_address=[sid for sid, _ in engines],
            prompt_ids=list(final.prompt_ids),
            response_ids=list(final.response_ids),
            response_mask=list(final.response_mask),
            rollout_logprobs=(
                None if final.response_logprobs is None else list(final.response_logprobs)
            ),
            raw_reward=None if final.reward_score is None else float(final.reward_score),
            reward_evidence=final.extra_fields.get("reward_extra_info"),
            min_global_steps=final.extra_fields.get("min_global_steps"),
            max_global_steps=final.extra_fields.get("max_global_steps"),
            metrics=final.metrics.model_dump(),
            num_outputs=len(outputs),
        )
        root = Path(os.environ["RLK_PLUGIN_OUTPUT"])
        write_json(root / "generated-samples" / f"step{step}" / f"sample-{key}.json", record)


class SeededAgentLoopManager(AgentLoopManagerTQ):
    """Recording off: per-request seeds only."""

    worker_class = SeededAgentLoopWorker

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ray.remote(self.worker_class)


class RecordingAgentLoopManager(SeededAgentLoopManager):
    """Recording on: per-request seeds and raw per-sample records."""

    worker_class = RecordingAgentLoopWorker
