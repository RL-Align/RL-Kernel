# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU integration checks for QW4-68 at the rollout queue and actor boundaries."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.integrations.engines.rollout.qwen4_async import ResponseTrace
from rl_engine.integrations.orchestrators.verl.qwen4_async import (
    AsyncTrainerProfile,
    _read_rows,
    attach_policy_versions,
)


class Queue:
    def __init__(self):
        self.rows = {}
        self.tags = {}
        self.reads = []

    def put(self, key, split, gap, *, resumed=False):
        trace = ResponseTrace(key)
        ids = [11, 12, 13, 14, 15, 16]
        trace.record_chunk(ids[:split], policy_version=7)
        trace.record_chunk(ids[split:], policy_version=9)
        if resumed:
            trace.record_resume(len(ids) - split)
        mask = torch.tensor([1] * split + [0] * gap + [1] * (6 - split))
        field = {
            "responses": torch.tensor(ids[:split] + [90] * gap + ids[split:]),
            "response_mask": mask,
            "loss_mask": mask.clone(),
        }
        tag = {"global_steps": 1}  # The prompt's enqueue time is unrelated to the policy.
        attach_policy_versions(trace, key, field, tag)
        self.rows[key], self.tags[key] = field, tag

    def kv_batch_get(self, *, keys, partition_id, select_fields):
        assert partition_id == "train"
        self.reads.append(keys)
        return {
            name: torch.nested.as_nested_tensor(
                [self.rows[key][name] for key in keys], layout=torch.jagged
            )
            for name in select_fields
        }


class Manager:
    def __init__(self):
        self.events = []
        self.fail = False

    def update_weights(self, step):
        self.events.append(("publish", step))

    def wait_for_weight_update(self):
        if self.fail:
            raise RuntimeError("replica failed")
        self.events.append(("commit", self.events[-1][1]))


def profile(tmp_path, mode="colocate_async", limit=2):
    settings = {"mode": mode, "report_dir": str(tmp_path), "max_staleness": limit}
    return AsyncTrainerProfile({"trainer_mode": "colocate_async", "qw4_68": settings}, 1)


@pytest.fixture
def queued():
    queue = Queue()
    queue.put("a", 1, 2)
    queue.put("b", 5, 1, resumed=True)
    # The padding helper copies a real trajectory tag and injects a synthetic row.
    batch = SimpleNamespace(
        partition_id="train",
        keys=["b", "pad", "a"],
        tags=[queue.tags["b"], dict(queue.tags["a"], is_padding=True), queue.tags["a"]],
    )
    return queue, batch


@pytest.mark.parametrize("mode", ["colocate_async", "off_policy"])
def test_reordered_ragged_responses_before_scoring(tmp_path, queued, mode):
    queue, batch = queued
    tracker = profile(tmp_path, mode)
    manager = Manager()
    tracker.publish(manager, 7)
    tracker.publish(manager, 9)
    assert manager.events == [("publish", 7), ("commit", 7), ("publish", 9), ("commit", 9)]
    metrics = {}
    report = tracker.before_scoring(queue, batch, 9, metrics)
    assert queue.reads == [["b", "a"]]
    assert report["trainer"]["mode"] == mode
    assert report["trainer"]["refit_acked"] is True
    assert report["weight_ack"] == {"source": "manager"}
    assert report["comparison_only"] and not report["release_gate"]
    assert report["tokens_by_staleness"] == {"0": 6, "2": 6}
    first, second = report["trainer"]["samples"]
    assert [first["sample_id"], second["sample_id"]] == ["b", "a"]
    assert first["token_policy_versions"] == [7, 7, 7, 7, 7, -1, 9]
    assert second["token_policy_versions"] == [7, -1, -1, 9, 9, 9, 9, 9]
    assert metrics == {
        "qw4_68/active_tokens": 12,
        "qw4_68/stale_tokens": 6,
        "qw4_68/mixed_version_samples": 2,
        "qw4_68/max_token_staleness": 2,
    }
    assert json.loads((tmp_path / "step-00000009.json").read_text()) == report


def test_concurrent_reports_preserve_each_rank_retry_and_restart(tmp_path):
    ready = Barrier(2)

    def score(rank):
        queue = Queue()
        key = f"rank-{rank}"
        queue.put(key, rank + 1, 1)
        batch = SimpleNamespace(partition_id="train", keys=[key], tags=[queue.tags[key]])
        tracker = profile(tmp_path)
        tracker.publish(Manager(), 9)
        ready.wait(timeout=10)
        return tracker.before_scoring(queue, batch, 9, {})

    with ThreadPoolExecutor(max_workers=2) as pool:
        expected = list(pool.map(score, range(2)))
    original = (tmp_path / "step-00000009.json").read_bytes()
    assert json.loads(original) in expected

    queue = Queue()
    queue.put("retry", 3, 2)
    batch = SimpleNamespace(partition_id="train", keys=["retry"], tags=[queue.tags["retry"]])
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    for writer in (tracker, tracker, profile(tmp_path)):
        if writer is not tracker:
            writer.publish(Manager(), 9)
        expected.append(writer.before_scoring(queue, batch, 9, {}))

    assert (tmp_path / "step-00000009.json").read_bytes() == original
    files = list(tmp_path.glob("step-00000009*.json"))
    assert len(files) == len(expected) == len(list(tmp_path.iterdir()))
    for path in files:
        expected.remove(json.loads(path.read_text()))
    assert not expected


def test_failed_report_serialization_leaves_no_partial_file(tmp_path, queued, monkeypatch):
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)

    def fail(report, stream, **kwargs):
        stream.write("{")
        raise OSError("short write")

    monkeypatch.setattr(json, "dump", fail)
    with pytest.raises(OSError, match="short write"):
        tracker.before_scoring(*queued, 9, {})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("positions", [(0,), (1,), (0, 1)])
def test_joint_mask_corruption_rejected_at_queue_boundary(tmp_path, queued, positions):
    queue, batch = queued
    for name in ("response_mask", "loss_mask"):
        for pos in positions:
            queue.rows["a"][name][pos] ^= 1
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    metrics = {}
    with pytest.raises(ContractResolveError, match="response_mask"):
        tracker.before_scoring(queue, batch, 9, metrics)
    assert not metrics and not list(tmp_path.iterdir())
    with pytest.raises(ContractResolveError, match="token_policy_versions"):
        _read_rows(queue, batch)


def test_bool_masks_allow_tool_gaps_and_trailing_padding(tmp_path):
    queue = Queue()
    trace = ResponseTrace("tool")
    trace.record_chunk([11, 12], policy_version=0)
    mask = torch.tensor([True, False, True, False])
    row = {
        "responses": torch.tensor([11, 90, 12, 0]),
        "response_mask": mask,
        "loss_mask": mask.long(),
    }
    tag = {}
    attach_policy_versions(trace, "tool", row, tag)
    queue.rows["tool"], queue.tags["tool"] = row, tag
    batch = SimpleNamespace(partition_id="train", keys=["tool"], tags=[tag])
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 0)
    report = tracker.before_scoring(queue, batch, 0, {})
    assert report["active_tokens"] == 2
    assert report["trainer"]["samples"][0]["token_policy_versions"] == [0, -1, 0, -1]


@pytest.mark.parametrize("field", ["qw4_policy_versions", "responses", "loss_mask"])
def test_corrupted_row_stops_before_scoring(tmp_path, queued, field):
    queue, batch = queued
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    queue.rows["a"][field][0] -= 1
    with pytest.raises(ContractResolveError, match="in transit|loss_mask"):
        tracker.before_scoring(queue, batch, 9, {})
    assert not list(tmp_path.iterdir())


def test_swapped_rows_with_identical_tokens_and_masks(tmp_path):
    queue = Queue()
    queue.put("a", 1, 0)
    queue.put("b", 5, 0)
    queue.rows["a"], queue.rows["b"] = queue.rows["b"], queue.rows["a"]
    batch = SimpleNamespace(partition_id="train", keys=["a", "b"], tags=list(queue.tags.values()))
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    with pytest.raises(ContractResolveError, match="in transit"):
        tracker.before_scoring(queue, batch, 9, {})


def test_failed_refit_invalidates_previous_ack(tmp_path, queued):
    queue, batch = queued
    manager = Manager()
    tracker = profile(tmp_path)
    tracker.publish(manager, 9)
    with pytest.raises(ContractResolveError, match="acknowledged"):
        tracker.before_scoring(queue, batch, 10, {})
    manager.fail = True
    with pytest.raises(RuntimeError, match="replica failed"):
        tracker.publish(manager, 10)
    for version in (9, 10):
        with pytest.raises(ContractResolveError, match="acknowledged"):
            tracker.before_scoring(queue, batch, version, {})
    assert not queue.reads


def test_queue_cannot_override_trainer_limit(tmp_path, queued):
    queue, batch = queued
    tracker = profile(tmp_path, limit=1)
    tracker.publish(Manager(), 9)
    batch.tags[0]["max_staleness"] = 99
    with pytest.raises(ContractResolveError, match="exceeds"):
        tracker.before_scoring(queue, batch, 9, {})
    assert not list(tmp_path.iterdir())


def test_reject_ambiguous_publication_schedule(tmp_path):
    v1 = {"trainer_mode": "colocate_async", "qw4_68": {"report_dir": str(tmp_path)}}
    with pytest.raises(ContractResolveError, match="parameter_sync_step"):
        AsyncTrainerProfile(v1, 2)
    with pytest.raises(ContractResolveError, match="colocate_async"):
        AsyncTrainerProfile(dict(v1, trainer_mode="sync"), 1)


@pytest.mark.parametrize(
    "invalid",
    [
        {"mode": "sync_colocate"},
        {"max_staleness": True},
        {"max_staleness": -1},
        {"strict": True},
        {"weight_ack": "auto"},
        {"weight_ack": "qwen4"},
    ],
)
def test_bad_options_rejected_before_weight_publication(tmp_path, invalid):
    settings = {"report_dir": str(tmp_path), **invalid}
    with pytest.raises(ContractResolveError):
        AsyncTrainerProfile({"trainer_mode": "colocate_async", "qw4_68": settings}, 1)


def test_missing_tag_or_synthetic_only_batch_stops_before_scoring(tmp_path, queued):
    queue, batch = queued
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    batch.tags[0] = {}
    with pytest.raises(ContractResolveError, match="in transit"):
        tracker.before_scoring(queue, batch, 9, {})
    batch.tags = [{"is_padding": True} for _ in batch.keys]
    with pytest.raises(ContractResolveError, match="non-empty training batch"):
        tracker.before_scoring(queue, batch, 9, {})
    assert len(queue.reads) == 1


@pytest.mark.parametrize("key, marker", [("prompt", "is_prompt"), ("prompt_0", "is_session")])
def test_status_marker_in_actor_batch_fails_before_queue_read(tmp_path, queued, key, marker):
    queue, batch = queued
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    batch.keys.insert(1, key)
    batch.tags.insert(1, {marker: True, "status": "finished"})
    with pytest.raises(ContractResolveError, match="status marker"):
        tracker.before_scoring(queue, batch, 9, {})
    assert not queue.reads
    assert not list(tmp_path.iterdir())


def test_capture_rejects_relabelled_session():
    trace = ResponseTrace("prompt_0_0")
    trace.record_chunk([0], policy_version=0)
    field = {"responses": torch.tensor([0]), "response_mask": torch.tensor([1])}
    with pytest.raises(ContractResolveError, match="different trajectory"):
        attach_policy_versions(trace, "prompt_1_0", field, {})


def test_changed_retry_boundary_stops_before_scoring(tmp_path, queued):
    queue, batch = queued
    tracker = profile(tmp_path)
    tracker.publish(Manager(), 9)
    batch.tags[0]["qw4_resume_offsets"] = [1]
    with pytest.raises(ContractResolveError, match="in transit"):
        tracker.before_scoring(queue, batch, 9, {})
    assert not list(tmp_path.iterdir())


@pytest.fixture
def replicas(tmp_path, monkeypatch):
    import sys

    from rl_engine.integrations.qwen4.sync import Qwen4Sync

    manager = Manager()
    manager.backend = "naive"
    servers = [Qwen4Sync(), Qwen4Sync()]
    for server in servers:
        server._phase = "ready"
        server.global_steps = 9
        server._weight_hashes = ("a" * 64, "b" * 64)

    def targets(name):
        assert name == "hybrid" and manager.events[-1][0] == "commit"
        handles = [
            SimpleNamespace(get_weight_ack=SimpleNamespace(remote=s.get_weight_ack))
            for s in servers
        ]
        return SimpleNamespace(server_handles=handles, replica_world_sizes=[2] * len(handles))

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda refs: refs))
    pool = SimpleNamespace(get_pool_weight_transfer_targets=SimpleNamespace(remote=targets))
    settings = {"report_dir": str(tmp_path), "weight_ack": "qwen4"}
    tracker = AsyncTrainerProfile(
        {"trainer_mode": "colocate_async", "qw4_68": settings},
        1,
        pool=pool,
        pool_name="hybrid",
        tp_size=2,
    )
    return tracker, manager, servers


def test_qwen4_ack_preserves_rank_order_without_claiming_actor_digest(replicas, queued):
    tracker, manager, servers = replicas
    tracker.publish(manager, 9)
    report = tracker.before_scoring(*queued, 9, {})
    assert report["weight_ack"] == {
        "source": "qwen4",
        "version": 9,
        "replicas": 2,
        "tp_sha256": list(servers[0].get_weight_ack()[1]),
    }
    assert report["trainer"]["actor_weight_sha256"] is None
    assert report["trainer"]["rollout_weight_sha256"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"global_steps": 9},
        {"global_steps": 10.0},
        {"_phase": "cleared"},
        {"_phase": "failed"},
        {"_weight_hashes": None},
        {"_weight_hashes": ("a" * 64,)},
        {"_weight_hashes": ("a" * 64, "g" * 64)},
        {"_weight_hashes": ("b" * 64, "a" * 64)},
    ],
)
def test_bad_replica_invalidates_prior_ack(replicas, queued, tmp_path, change):
    tracker, manager, servers = replicas
    tracker.publish(manager, 9)
    for server in servers:
        server.global_steps = 10
    vars(servers[-1]).update(change)
    with pytest.raises((ContractResolveError, RuntimeError), match="Qwen4"):
        tracker.publish(manager, 10)
    for version in (9, 10):
        with pytest.raises(ContractResolveError, match="acknowledged"):
            tracker.before_scoring(*queued, version, {})
    assert not queued[0].reads and not list(tmp_path.iterdir())


def test_refreshes_pool_and_rejects_empty_replacement(replicas):
    tracker, manager, servers = replicas
    tracker.publish(manager, 9)
    servers.clear()
    with pytest.raises(ContractResolveError, match="non-empty"):
        tracker.publish(manager, 10)


def test_qwen4_requires_ipc_before_publishing(replicas):
    tracker, manager, _ = replicas
    manager.backend = "vllm_ipc"
    with pytest.raises(ContractResolveError, match="naive"):
        tracker.publish(manager, 9)
    assert not manager.events
