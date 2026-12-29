# SPDX-License-Identifier: Apache-2.0
"""verl replay buffer whose batch order is a function of the data only (imported by verl via pkg://)."""  # noqa: E501

import transfer_queue as tq
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

from rl_engine.integrations.orchestrators.verl.batch_order import (
    canonical_key_order,
    split_sample_key,
)


class OrderedReplayBuffer(ReplayBuffer):
    """ReplayBuffer with the batch ordered by (dataset index, session id, output index).

    The stock buffer lists keys in the order the samples finished, which changes the data-parallel balancing
    and the micro-batch order from run to run. verl does not pass the DAPO/refill settings to a custom
    sampler; the Plugin recipes do not use them (filter_groups off), so the defaults of the constructor apply.
    """  # noqa: E501

    def _materialize_batch(self, partition_id, selected_prompt_uids, partition_snapshot):
        batch = super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)
        fetched = tq.kv_batch_get(
            keys=batch.keys, partition_id=partition_id, select_fields=["index"]
        )
        dataset_index = {}
        column = fetched["index"]
        values = column.tolist() if hasattr(column, "tolist") else list(column)
        for key, value in zip(batch.keys, values, strict=True):
            uid = split_sample_key(key)[0]
            if dataset_index.setdefault(uid, value) != value:
                raise ValueError(f"samples of prompt {uid} carry different dataset indices")
        order = canonical_key_order(batch.keys, dataset_index)
        return KVBatchMeta(
            partition_id=batch.partition_id,
            keys=[batch.keys[i] for i in order],
            tags=[batch.tags[i] for i in order],
        )
