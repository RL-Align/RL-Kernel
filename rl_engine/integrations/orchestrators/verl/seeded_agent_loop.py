# SPDX-License-Identifier: Apache-2.0
"""Single-turn agent loop whose sampling seed is the sample's index in the rollout batch."""

from typing import Any

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop


class SeededSingleTurnAgentLoop(SingleTurnAgentLoop):
    """Give every request its own seed, so samples do not depend on the number of engines.

    Official verl sets a seed only under rollout.full_determinism, and then the same seed for every
    request of a replica. AgentLoopManager.generate_sequences assigns each sample a ``priority`` equal to its
    index in the whole batch, before the batch is split across agent loop workers, so it is the same
    whichever engine serves the request. ``sampling_params`` is already a per-sample copy.
    """

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs):
        priority = int(priority)
        return await super().run(dict(sampling_params, seed=priority), priority=priority, **kwargs)
