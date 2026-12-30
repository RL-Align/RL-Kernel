# SPDX-License-Identifier: Apache-2.0
"""The batch order is a function of the data: completion order and random prompt uids must not matter."""  # noqa: E501

import importlib.util
import random
import sys
import types
import uuid
from pathlib import Path

import pytest
import torch

from rl_engine.integrations.orchestrators.verl.batch_order import (
    canonical_key_order,
    canonical_row_order,
    reorder_tensordict,
    split_sample_key,
)


def make_run(seed, prompts=8, n=4):
    """One 'run': random uids per prompt and a random completion order of the same samples."""
    rng = random.Random(seed)
    uids = {p: str(uuid.UUID(int=rng.getrandbits(128), version=4)) for p in range(prompts)}
    samples = [(p, s) for p in range(prompts) for s in range(n)]
    rng.shuffle(samples)
    keys = [f"{uids[p]}_{s}_0" for p, s in samples]
    index = {uids[p]: f"dataset-row-{p:03d}-{p * 7919 % 101}" for p in range(prompts)}
    seq_len = {(p, s): 100 + (p * 31 + s * 17) % 40 for p, s in samples}
    return samples, keys, index, [seq_len[x] for x in samples]


def test_two_completion_orders_give_the_same_batch_order_and_rank_assignment():
    pytest.importorskip("verl")
    from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions

    results = []
    for seed in (1, 2):
        samples, keys, index, lengths = make_run(seed)
        order = canonical_key_order(keys, index)
        ordered = [(samples[i], lengths[i]) for i in order]
        partitions = get_seqlen_balanced_partitions(
            [x[1] for x in ordered], k_partitions=8, equal_size=True
        )
        results.append(
            (
                [x[0] for x in ordered],
                [[ordered[j][0] for j in part] for part in partitions],
            )
        )
    assert results[0][0] == results[1][0]  # same batch order
    assert (
        results[0][1] == results[1][1]
    )  # same samples on every rank, in the same micro-batch order
    # and the stock order really differs between the two runs
    assert make_run(1)[0] != make_run(2)[0]


def test_two_prompts_with_one_dataset_index_are_refused():
    keys = ["aaa_0_0", "bbb_0_0"]
    with pytest.raises(ValueError, match="share dataset index"):
        canonical_key_order(keys, {"aaa": "x", "bbb": "x"})


def test_sample_key_split_and_session_order():
    assert split_sample_key("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa_12_0") == (
        "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        12,
        0,
    )
    keys = [f"u_{s}_0" for s in (10, 2, 1)]
    assert [keys[i] for i in canonical_key_order(keys, {"u": "row"})] == [
        "u_1_0",
        "u_2_0",
        "u_10_0",
    ]


def test_row_order_is_by_tokens_and_stable():
    rows = [[5, 1], [3, 9, 9], [5, 1], [3, 9]]
    assert canonical_row_order(rows) == [3, 1, 0, 2]


def test_reorder_tensordict_keeps_every_field_type_aligned():
    from tensordict import NonTensorData, NonTensorStack, TensorDict

    rows = [torch.tensor([5, 6, 7]), torch.tensor([1, 2]), torch.tensor([9, 9, 9, 9])]
    data = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(rows, layout=torch.jagged),
            "dense": torch.tensor([0.0, 1.0, 2.0]),
            "scalar": NonTensorData(7, batch_size=[3]),
            "labels": NonTensorStack(NonTensorData("a"), NonTensorData("b"), NonTensorData("c")),
        },
        batch_size=3,
    )
    result = reorder_tensordict(data, [1, 2, 0])
    assert [r.tolist() for r in result["input_ids"].unbind()] == [[1, 2], [9, 9, 9, 9], [5, 6, 7]]
    assert result["dense"].tolist() == [1.0, 2.0, 0.0]
    assert list(result["labels"]) == ["b", "c", "a"]
    assert result.get("scalar").data == 7 and result.batch_size == torch.Size([3])


def test_replay_buffer_orders_the_batch_by_dataset_index(monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    import transfer_queue as tq
    from transfer_queue import KVBatchMeta
    from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

    path = Path(
        sys.modules["rl_engine.integrations.orchestrators.verl.batch_order"].__file__
    ).with_name("ordered_replay_buffer.py")
    spec = importlib.util.spec_from_file_location("ordered_replay_buffer_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    outputs = []
    for seed in (1, 2):
        samples, keys, index, _ = make_run(seed)
        tags = [{"status": "finished"} for _ in keys]
        monkeypatch.setattr(
            ReplayBuffer,
            "_materialize_batch",
            lambda self, *a, keys=keys, tags=tags: KVBatchMeta(
                partition_id="train", keys=keys, tags=tags
            ),
        )
        fetched = {k: index[k.rsplit("_", 2)[0]] for k in keys}

        def kv_batch_get(keys, partition_id, select_fields, fetched=fetched):
            assert select_fields == ["index"]
            return {"index": types.SimpleNamespace(tolist=lambda: [fetched[k] for k in keys])}

        monkeypatch.setattr(tq, "kv_batch_get", kv_batch_get)
        buffer = object.__new__(module.OrderedReplayBuffer)
        batch = buffer._materialize_batch("train", [], {})
        outputs.append([(index[k.rsplit("_", 2)[0]], split_sample_key(k)[1]) for k in batch.keys])
        assert len(batch.tags) == len(batch.keys)
    assert outputs[0] == outputs[1] == sorted(outputs[0])


@pytest.mark.parametrize("session_as_tensor", [True, False])
def test_rows_with_equal_tokens_are_ordered_by_sample_identity_whatever_the_incoming_order(
    session_as_tensor,
):
    from itertools import permutations

    from tensordict import NonTensorData, NonTensorStack, TensorDict

    from rl_engine.integrations.orchestrators.verl.batch_order import (
        canonical_batch,
        sample_identities,
    )

    samples = [
        ([5, 6, 7], ("uuid-b", 1)),
        ([5, 6, 7], ("uuid-a", 3)),
        ([5, 6, 7], ("uuid-a", 0)),
        ([1, 2], ("uuid-c", 0)),
    ]
    payload = {identity: float(position) for position, (_, identity) in enumerate(samples)}

    def batch(order):
        sessions = [identity[1] for _, identity in order]
        return TensorDict(
            dict(
                input_ids=torch.nested.as_nested_tensor(
                    [torch.tensor(row) for row, _ in order], layout=torch.jagged
                ),
                index=NonTensorStack(*[NonTensorData(identity[0]) for _, identity in order]),
                session_id=(
                    torch.tensor(sessions)
                    if session_as_tensor
                    else NonTensorStack(*[NonTensorData(s) for s in sessions])
                ),
                advantages=torch.tensor([payload[identity] for _, identity in order]),
            ),
            batch_size=[len(order)],
        )

    orders = set()
    for permutation in permutations(samples):
        ordered = canonical_batch(batch(permutation))
        identities = sample_identities(ordered)
        orders.add(tuple(identities))
        assert ordered["advantages"].tolist() == [payload[identity] for identity in identities]
    assert orders == {(("uuid-c", 0), ("uuid-a", 0), ("uuid-a", 3), ("uuid-b", 1))}


def test_equal_rows_without_sample_columns_keep_their_incoming_order():
    assert canonical_row_order([[3], [3], [1]]) == [2, 0, 1]
    assert canonical_row_order([[3], [3], [1]], tie_keys=[("b", 0), ("a", 0), ("c", 0)]) == [
        2,
        1,
        0,
    ]
