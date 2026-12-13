# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import hashlib
from pathlib import Path
import socket
import struct
from threading import Barrier, Lock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.integrations.common import weight_sync_identity as sync
from rl_engine.integrations.common.weights import (
    WEIGHT_SYNC_IDENTITY_KEY,
    LocalTensorCopyBridge,
    WeightBridgeUnavailableError,
    WeightLayout,
    WeightManifestValidationError,
    WeightUpdateRejectedError,
    _tensor_sha256,
    make_weight_bridge,
)
from rl_engine.integrations.engines.rollout.interface import RolloutExecutor

TARGET = "model.language_model.layers.0.self_attn.q_proj"
NORM = "model.language_model.norm.weight"
ADAPTER = {"target": TARGET, "rank": 1, "alpha_ieee754_le_hex": struct.pack("<d", 2.0).hex()}


def _golden():
    base = {
        f"{TARGET}.weight": torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=torch.bfloat16),
        NORM: torch.tensor([1.0, 0.5], dtype=torch.bfloat16),
    }
    adapter = {
        f"{TARGET}.lora_A.weight": torch.tensor([[0.5, -0.25]], dtype=torch.bfloat16),
        f"{TARGET}.lora_B.weight": torch.tensor([[0.125], [-0.5]], dtype=torch.bfloat16),
    }
    return (
        base,
        adapter,
        sync.WeightSyncPolicy(
            {
                f"{TARGET}.weight": sync.ShardSpec((2, 2), "column"),
                NORM: sync.ShardSpec((2,), "replicated"),
            },
            canonical_tp=8,
        ),
    )


def test_canonical_golden_digests():
    base, adapter, policy = _golden()
    full = sync.logical_weight_hashes(policy, {0: base})
    lora = sync.logical_weight_hashes(
        policy,
        {0: base | adapter},
        lora_mode="unmerged",
        lora_adapters=[ADAPTER],
    )
    assert (
        full.base_weight_hash == "7a03998a5f7585fb101c845404eee099e38a0c48fe76949a4b9694014cb34974"
    )
    assert full.lora_weight_hash is None
    assert (
        full.weight_sync_hash == "cc2c8cfc0b0b0d146111c59b3f08db0634c2d158ec121fa29b259b1434ee8e8b"
    )
    assert lora.base_weight_hash == full.base_weight_hash
    assert (
        lora.lora_weight_hash == "72ebf97d1f198b50ed247355884b6027fe57e57df3bb78ef7371431605a25e0e"
    )
    assert (
        lora.weight_sync_hash == "8c1d15359f97da14c530a633f16c147c73ddb18c3840e49d84c95909594073ba"
    )


@pytest.mark.parametrize(
    "view",
    [
        lambda t: t[1:3],
        lambda t: t[:, 1:3],
        lambda t: t[1, 1],
        lambda t: t[:0],
    ],
)
def test_tensor_sha256_only_hashes_logical_elements(view):
    tensor = view(torch.arange(16, dtype=torch.bfloat16).reshape(4, 4))
    raw = b"".join(
        struct.pack("<H", w)
        for w in tensor.clone().contiguous().view(torch.uint16).reshape(-1).tolist()
    )
    assert _tensor_sha256(tensor) == hashlib.sha256(raw).hexdigest()
    assert _tensor_sha256(tensor) == sync.tensor_logical_sha256(tensor)


def test_sharded_layout_requires_opt_in():
    layout = WeightLayout(kind="tp-sharded", world_size=2, rank=1, tensor_parallel_size=2)
    with pytest.raises(WeightBridgeUnavailableError):
        layout.validate_supported()
    layout.validate_supported(allow_tp_sharded=True)


@pytest.mark.parametrize("mode,merged", [("merged", False), ("none", True)])
def test_merged_lora_rejected(mode, merged):
    base, _, policy = _golden()
    with pytest.raises(WeightUpdateRejectedError, match="merged"):
        sync.logical_weight_hashes(policy, {0: base}, lora_mode=mode, merged_lora=merged)


@pytest.mark.parametrize("case", ["orphan", "shape", "metadata", "scaling"])
def test_invalid_lora_rejected(case):
    base, adapter, policy = _golden()
    tensors = base | adapter
    metadata = [ADAPTER]
    if case == "orphan":
        del tensors[f"{TARGET}.lora_B.weight"]
    if case == "shape":
        tensors[f"{TARGET}.lora_A.weight"] = torch.ones(2, 2, dtype=torch.bfloat16)
    if case == "metadata":
        metadata = []
    if case == "scaling":
        metadata = [{"target": TARGET, "rank": 1}]
    with pytest.raises(WeightManifestValidationError):
        sync.logical_weight_hashes(
            policy, {0: tensors}, lora_mode="unmerged", lora_adapters=metadata
        )


def test_publisher_self_signing_mutated_frozen_base_is_rejected():
    base, adapter, policy = _golden()
    pinned = sync.logical_weight_hashes(policy, {0: base}).base_weight_hash
    base[NORM][0] = 2
    bridge = LocalTensorCopyBridge()
    coordinator = sync.CrossTPWeightSyncCoordinator(policy, pinned_base_weight_hash=pinned)
    with pytest.raises(WeightUpdateRejectedError, match="pinned base"):
        coordinator.publish(
            {0: base | adapter},
            {0: bridge},
            weight_version=1,
            rollout_tp=1,
            lora_mode="unmerged",
            lora_adapters=[ADAPTER],
        )

    coordinator = sync.CrossTPWeightSyncCoordinator(policy, expect_frozen_base=False)
    manifest = coordinator.publish(
        {0: base | adapter},
        {0: bridge},
        weight_version=1,
        rollout_tp=1,
        lora_mode="unmerged",
        lora_adapters=[ADAPTER],
    )[0]
    verifier = sync.WeightSyncIdentityVerifier(policy, pinned_base_weight_hash=pinned)
    identity = verifier.validate_manifest(manifest)
    installed_lora = [{"target": TARGET, "rank": 1, "scaling": 2.0}]
    with pytest.raises(WeightUpdateRejectedError, match="pinned base"):
        verifier.verify(manifest, identity, bridge.import_update(manifest), installed_lora)


class _ThreadRanks:
    """Exercise collective sequencing on a CPU without a distributed backend."""

    def __init__(self, monkeypatch, size=2):
        self.size = size
        self.barrier = Barrier(size, timeout=10)
        self.lock = Lock()
        self.values = [None] * size
        self.original = sync._RankGroup
        monkeypatch.setattr(sync, "_RankGroup", self.group)

    def group(self, group, *, tp=None):
        return self.original(group, tp=tp) if tp == 1 else _ThreadRank(self, group)

    def reports(self, rank, value):
        with self.lock:
            self.values[rank] = value
        self.barrier.wait()
        results = self.values.copy()
        self.barrier.wait()
        return results


class _ThreadRank:
    def __init__(self, shared, rank):
        self.shared = shared
        self.rank = rank
        self.size = shared.size

    phase = sync._RankGroup.phase

    def reports(self, value):
        return self.shared.reports(self.rank, value)

    def gather(self, tensor, unique):
        reports = self.reports(tensor)
        return [reports[rank] for rank in unique] if self.rank == 0 else []


class _ParameterInstaller:
    def __init__(self, rank, atomic, corrupt_version):
        self.rank = rank
        self.supports_atomic_staging = atomic
        self.corrupt_version = corrupt_version
        self.params = {}
        self.staged = None
        self.lora = []
        self.staged_lora = None
        self.aborted = []
        self.imported_intact = False

    @staticmethod
    def _lora(manifest):
        return [
            {"target": a["target"], "rank": a["rank"], "scaling": sync.lora_scaling(a)}
            for a in manifest.metadata[WEIGHT_SYNC_IDENTITY_KEY]["lora_adapters"]
        ]

    def _copy(self, manifest, tensors):
        result = {
            name: torch.nn.Parameter(t.clone(), requires_grad=False) for name, t in tensors.items()
        }
        if self.rank == 1 and manifest.weight_version == self.corrupt_version:
            name = f"{TARGET}.lora_B.weight"
            before = _tensor_sha256(tensors[name])
            result[name].view(torch.int16).reshape(-1)[0].bitwise_xor_(1)
            self.imported_intact = before == _tensor_sha256(tensors[name])
        return result

    def install(self, manifest, tensors):
        self.params = self._copy(manifest, tensors)
        self.lora = self._lora(manifest)

    def stage_install(self, manifest, tensors):
        self.staged = self._copy(manifest, tensors)
        self.staged_lora = self._lora(manifest)

    def readback_installed_tensors(self, names=None):
        return self.params if self.staged is None else self.staged

    def readback_installed_lora_adapters(self):
        return self.lora if self.staged_lora is None else self.staged_lora

    def commit_staged(self, update_id):
        self.params, self.staged = self.staged, None
        self.lora, self.staged_lora = self.staged_lora, None

    def abort_staged(self, update_id):
        self.staged = self.staged_lora = None
        self.aborted.append(update_id)

    def release(self, update_id):
        pass


@pytest.mark.parametrize("atomic", [False, True], ids=["in-place", "atomic"])
def test_tp1_to_tp2_two_versions_rank1_installed_corruption(monkeypatch, atomic):
    _ThreadRanks(monkeypatch)
    base, lora, policy = _golden()
    pinned = sync.logical_weight_hashes(policy, {0: base}).base_weight_hash
    coordinator = sync.CrossTPWeightSyncCoordinator(policy, pinned_base_weight_hash=pinned)
    bridges = {r: LocalTensorCopyBridge(source_rank=r) for r in range(2)}
    manifests = {
        v: coordinator.publish(
            {0: base | {n: t * v for n, t in lora.items()}},
            bridges,
            weight_version=v,
            rollout_tp=2,
            lora_mode="unmerged",
            lora_adapters=[ADAPTER],
        )
        for v in (1, 2, 3)
    }

    def run(rank):
        verifier = sync.WeightSyncIdentityVerifier(
            policy,
            rollout_tp=2,
            group=rank,
            pinned_base_weight_hash=pinned,
        )
        adapter = _ParameterInstaller(rank, atomic, 2)
        active_version = None
        mutation_started = False

        def before_mutation():
            nonlocal mutation_started
            mutation_started = True

        def install(version):
            return sync.install_verified_weights(
                verifier,
                bridges[rank],
                adapter,
                manifests[version][rank],
                active_version=active_version,
                before_mutation=before_mutation,
            )

        _, provenance = install(1)
        active_version = provenance["weight_version"]
        original = {name: _tensor_sha256(tensor) for name, tensor in adapter.params.items()}
        mutation_started = False
        with pytest.raises(WeightUpdateRejectedError, match="installed lora_weight_hash"):
            install(2)
        rejected = manifests[2][rank].update_id
        assert bridges[rank].update_status(rejected) == "rejected"
        assert bridges[rank].active_weight_version == 1
        if rank == 1:
            assert adapter.imported_intact
        if atomic:
            assert not mutation_started
            assert adapter.aborted == [rejected]
            assert original == {n: _tensor_sha256(t) for n, t in adapter.params.items()}
        else:
            assert mutation_started
        _, provenance = install(3)
        assert provenance["weight_version"] == 3
        assert provenance["all_ranks_agreed"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, range(2)))


@pytest.mark.parametrize("mismatch", ["logical_sync_id", "weight_version"])
def test_all_ranks_reject_disagreement(monkeypatch, mismatch):
    _ThreadRanks(monkeypatch)
    base, _, policy = _golden()
    manifests = sync.CrossTPWeightSyncCoordinator(policy).publish(
        {0: base},
        {r: LocalTensorCopyBridge() for r in range(2)},
        weight_version=1,
        rollout_tp=2,
    )
    original = manifests[1]
    metadata = dict(original.metadata)
    identities = dict(metadata[WEIGHT_SYNC_IDENTITY_KEY])
    value = "other-update" if mismatch == "logical_sync_id" else 2
    identities[mismatch] = value
    metadata[WEIGHT_SYNC_IDENTITY_KEY] = identities
    manifests[1] = replace(
        original,
        metadata=metadata,
        weight_version=identities["weight_version"],
    )

    def validate(rank):
        verifier = sync.WeightSyncIdentityVerifier(policy, rollout_tp=2, group=rank)
        with pytest.raises(WeightUpdateRejectedError, match="disagree on logical weight update"):
            verifier.validate_manifest(manifests[rank])

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(validate, range(2)))


def test_missing_rank_reports_fail_closed():
    _, _, policy = _golden()
    with pytest.raises(WeightUpdateRejectedError, match="expected 2 rollout rank reports"):
        sync.WeightSyncIdentityVerifier(policy, rollout_tp=2)


@pytest.mark.parametrize("rollout_tp", [1, 2])
def test_distributed_coordinator_consumes_only_rank_local_shards(monkeypatch, rollout_tp):
    _ThreadRanks(monkeypatch)
    base, _, policy = _golden()
    shards = [
        {name: spec.shard(base[name], rank, 2).clone() for name, spec in policy.shard_specs.items()}
        for rank in range(2)
    ]
    publishers = {r: LocalTensorCopyBridge() for r in range(rollout_tp)}

    def publish(rank):
        return sync.CrossTPWeightSyncCoordinator(policy).publish_distributed(
            shards[rank],
            publishers if rank == 0 else None,
            group=rank,
            weight_version=1,
            rollout_tp=rollout_tp,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        manifests, nonleader = list(executor.map(publish, range(2)))
    assert not nonleader
    expected = sync.logical_weight_hashes(policy, {0: base})
    for rank, manifest in manifests.items():
        identity = manifest.metadata[WEIGHT_SYNC_IDENTITY_KEY]
        assert identity["trainer_tp"] == 2
        assert identity["expected_weight_sync_hash"] == expected.weight_sync_hash
        assert all(
            torch.equal(tensor, policy.shard_specs[name].shard(base[name], rank, rollout_tp))
            for name, tensor in publishers[rank].import_update(manifest).items()
        )


@pytest.mark.parametrize("kind,tp", [("replicated", 2), ("kv_replicated", 4)])
def test_all_ranks_reject_divergent_installed_replicas(monkeypatch, kind, tp):
    _ThreadRanks(monkeypatch, size=tp)
    spec = sync.ShardSpec((8, 2), kind, num_kv_heads=2 if kind == "kv_replicated" else None)
    policy = sync.WeightSyncPolicy({"weight": spec}, canonical_tp=8)
    bridge = {rank: LocalTensorCopyBridge() for rank in range(tp)}
    manifests = sync.CrossTPWeightSyncCoordinator(policy).publish(
        {0: {"weight": torch.ones(8, 2, dtype=torch.bfloat16)}},
        bridge,
        weight_version=1,
        rollout_tp=tp,
    )

    def verify(rank):
        manifest = manifests[rank]
        verifier = sync.WeightSyncIdentityVerifier(policy, rollout_tp=tp, group=rank)
        identity = verifier.validate_manifest(manifest)
        installed = bridge[rank].import_update(manifest)
        if rank == 1:
            installed["weight"].view(torch.int16).reshape(-1)[0].bitwise_xor_(1)
        with pytest.raises(WeightUpdateRejectedError, match="replica digest mismatch"):
            verifier.verify(manifest, identity, installed)

    with ThreadPoolExecutor(max_workers=tp) as executor:
        list(executor.map(verify, range(tp)))


def _lora_manifest(alpha=2.0, rank=1):
    base, adapter, policy = _golden()
    pinned = sync.logical_weight_hashes(policy, {0: base}).base_weight_hash
    metadata = {
        "target": TARGET,
        "rank": rank,
        "alpha_ieee754_le_hex": struct.pack("<d", alpha).hex(),
    }
    bridge = LocalTensorCopyBridge()
    manifest = sync.CrossTPWeightSyncCoordinator(policy, pinned_base_weight_hash=pinned).publish(
        {0: base | adapter},
        {0: bridge},
        weight_version=1,
        rollout_tp=1,
        lora_mode="unmerged",
        lora_adapters=[metadata],
    )[0]
    verifier = sync.WeightSyncIdentityVerifier(policy, pinned_base_weight_hash=pinned)
    return policy, bridge, manifest, verifier


@pytest.mark.parametrize(
    "readback,match",
    [
        ([{"target": TARGET, "rank": 1, "scaling": 1.0}], "scaling 1.0"),
        ([{"target": TARGET, "rank": 1, "scaling": torch.tensor(1.0)}], "scaling 1.0"),
        ([{"target": TARGET, "rank": 1, "scaling": -2.0}], "scaling -2.0"),
        ([], "installed LoRA targets"),
        (
            [
                {"target": TARGET, "rank": 1, "scaling": 2.0},
                {"target": NORM, "rank": 1, "scaling": 2.0},
            ],
            "installed LoRA targets",
        ),
        ([{"target": TARGET, "rank": 1}], "invalid installed LoRA"),
        ([{"target": TARGET, "rank": True, "scaling": 2.0}], "invalid installed LoRA"),
        (None, "requires readback of the installed adapter"),
    ],
)
def test_installed_lora_configuration_must_match_identity(readback, match):
    _, bridge, manifest, verifier = _lora_manifest()
    identity = verifier.validate_manifest(manifest)
    installed = bridge.import_update(manifest)
    good = [{"target": TARGET, "rank": 1, "scaling": torch.tensor(2.0, dtype=torch.float64)}]
    assert verifier.verify(manifest, identity, installed, good)["readback_verified"]
    with pytest.raises(WeightUpdateRejectedError, match=match):
        verifier.verify(manifest, identity, installed, readback)


def test_base_only_update_rejects_a_live_lora_adapter():
    base, _, policy = _golden()
    bridge = LocalTensorCopyBridge()
    manifest = sync.CrossTPWeightSyncCoordinator(policy).publish(
        {0: base}, {0: bridge}, weight_version=1, rollout_tp=1
    )[0]
    verifier = sync.WeightSyncIdentityVerifier(policy)
    identity = verifier.validate_manifest(manifest)
    installed = bridge.import_update(manifest)
    assert verifier.verify(manifest, identity, installed, [])["lora_mode"] == "none"
    with pytest.raises(WeightUpdateRejectedError, match="installed LoRA targets"):
        verifier.verify(
            manifest, identity, installed, [{"target": TARGET, "rank": 1, "scaling": 2.0}]
        )


@pytest.mark.parametrize("atomic", [False, True], ids=["in-place", "atomic"])
def test_stale_lora_scaling_with_identical_tensors_is_rejected(atomic):
    """Trainer alpha/rank is 2; rollout keeps scale 1. Every tensor byte matches."""
    _, bridge, manifest, verifier = _lora_manifest()

    class StaleScale(_ParameterInstaller):
        @staticmethod
        def _lora(manifest):
            return [{"target": TARGET, "rank": 1, "scaling": 1.0}]

    adapter = StaleScale(0, atomic, None)
    executor = RolloutExecutor(
        weight_bridge=bridge, weight_install_adapter=adapter, weight_sync_verifier=verifier
    )
    with pytest.raises(WeightUpdateRejectedError, match="scaling 1.0"):
        executor.update_weights(manifest)
    assert bridge.update_status(manifest.update_id) == "rejected"
    assert executor.weight_sync_provenance is None
    assert executor.sampling_blocked is not atomic
    installed = adapter.params if not atomic else adapter.aborted
    if not atomic:
        imported = bridge.get_manifest(manifest.update_id).tensors
        assert {n: _tensor_sha256(t) for n, t in installed.items()} == {
            n: d.sha256 for n, d in imported.items()
        }


@pytest.mark.parametrize("stage", ["prepare", "acknowledge", "post-acknowledge"])
@pytest.mark.parametrize("atomic", [False, True], ids=["in-place", "atomic"])
def test_one_rank_acknowledgement_failure_keeps_every_rank_consistent(monkeypatch, atomic, stage):
    _ThreadRanks(monkeypatch)
    base, lora, policy = _golden()
    pinned = sync.logical_weight_hashes(policy, {0: base}).base_weight_hash
    coordinator = sync.CrossTPWeightSyncCoordinator(policy, pinned_base_weight_hash=pinned)
    bridges = {r: LocalTensorCopyBridge(source_rank=r) for r in range(2)}
    manifests = {
        v: coordinator.publish(
            {0: base | {n: t * v for n, t in lora.items()}},
            bridges,
            weight_version=v,
            rollout_tp=2,
            lora_mode="unmerged",
            lora_adapters=[ADAPTER],
        )
        for v in (1, 2, 3)
    }
    method = "prepare_acknowledgement" if stage == "prepare" else "acknowledge"
    original = getattr(bridges[1], method)

    def flaky(update_id):
        if update_id != manifests[2][1].update_id:
            return original(update_id)
        if stage == "post-acknowledge":
            original(update_id)
        raise RuntimeError("acknowledgement lost")

    monkeypatch.setattr(bridges[1], method, flaky)

    def run(rank):
        bridge = bridges[rank]
        adapter = _ParameterInstaller(rank, atomic, None)
        executor = RolloutExecutor(
            weight_bridge=bridge,
            weight_install_adapter=adapter,
            weight_sync_verifier=sync.WeightSyncIdentityVerifier(
                policy, rollout_tp=2, group=rank, pinned_base_weight_hash=pinned
            ),
        )
        v1, v2, v3 = (manifests[v][rank].update_id for v in (1, 2, 3))
        executor.update_weights(manifests[1][rank])
        v1_params = {n: _tensor_sha256(t) for n, t in adapter.params.items()}

        with pytest.raises(WeightUpdateRejectedError, match="rank 1: RuntimeError"):
            executor.update_weights(manifests[2][rank])
        assert (executor.active_weight_version, executor.active_weight_update_id) == (1, v1)
        assert executor.weight_sync_provenance["weight_version"] == 1
        assert (bridge.active_weight_version, bridge.active_update_id) == (1, v1)
        assert bridge.update_status(v1) == "acknowledged"
        assert bridge.update_status(v2) == "rejected"
        # Atomic staging only swaps after every rank can acknowledge.
        swapped = not atomic or stage != "prepare"
        assert executor.sampling_blocked is swapped
        assert executor.tainted_update_id == (v2 if swapped else None)
        if not swapped:
            assert v1_params == {n: _tensor_sha256(t) for n, t in adapter.params.items()}
        executor.release_weight_update(v2)

        executor.update_weights(manifests[3][rank])
        assert (executor.active_weight_version, executor.active_weight_update_id) == (3, v3)
        assert (bridge.active_weight_version, bridge.active_update_id) == (3, v3)
        assert bridge.update_status(v3) == "acknowledged"
        assert bridge.update_status(v1) == "released"
        assert not executor.sampling_blocked
        executor.release_weights()

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, range(2)))


def test_strict_shard_without_identity_is_refused_by_executor_and_bridge():
    base, _, policy = _golden()
    bridges = {r: LocalTensorCopyBridge() for r in range(2)}
    manifests = sync.CrossTPWeightSyncCoordinator(policy).publish(
        {0: base}, bridges, weight_version=1, rollout_tp=2
    )

    def without_identity(manifest):
        metadata = dict(manifest.metadata)
        del metadata[WEIGHT_SYNC_IDENTITY_KEY]
        return replace(manifest, metadata=metadata)

    stripped = without_identity(manifests[1])
    assert stripped.metadata["layout"]["kind"] == "tp-sharded"
    with pytest.raises(WeightUpdateRejectedError, match="requires a weight-sync verifier"):
        RolloutExecutor(weight_bridge=bridges[1]).update_weights(stripped)
    assert bridges[1].update_status(stripped.update_id) == "rejected"

    edited = dict(manifests[0].metadata)
    edited[WEIGHT_SYNC_IDENTITY_KEY] = dict(edited[WEIGHT_SYNC_IDENTITY_KEY], trainer_tp=2)
    for bad in (without_identity(manifests[0]), replace(manifests[0], metadata=edited)):
        with pytest.raises(WeightManifestValidationError, match="strict weight-sync metadata"):
            bridges[0].import_update(bad)
    assert bridges[0].update_status(manifests[0].update_id) == "published"
    assert bridges[0].import_update(manifests[0])


@pytest.mark.parametrize("transport", ["local-clone", "shared-memory"])
def test_partial_publication_failure_can_retry_the_same_version(monkeypatch, transport):
    base, _, policy = _golden()
    publishers = {r: make_weight_bridge(transport) for r in range(2)}
    coordinator = sync.CrossTPWeightSyncCoordinator(policy)
    original = publishers[1].publish
    calls = []

    def flaky(*args, **kwargs):
        calls.append(kwargs["weight_version"])
        if len(calls) == 1:
            raise RuntimeError("transient publish failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(publishers[1], "publish", flaky)
    with pytest.raises(RuntimeError, match="transient"):
        coordinator.publish({0: base}, publishers, weight_version=7, rollout_tp=2)
    assert not publishers[0]._updates and not publishers[1]._updates

    manifests = coordinator.publish({0: base}, publishers, weight_version=7, rollout_tp=2)
    identities = [m.metadata[WEIGHT_SYNC_IDENTITY_KEY] for m in manifests.values()]
    assert {m.weight_version for m in manifests.values()} == {7}
    assert len({identity["logical_sync_id"] for identity in identities}) == 1
    # A completed version is still consumed on every target.
    with pytest.raises(WeightManifestValidationError, match="got 7, latest 7"):
        coordinator.publish({0: base}, publishers, weight_version=7, rollout_tp=2)
    for target, manifest in manifests.items():
        publishers[target].release(manifest.update_id)


@pytest.mark.parametrize("rollout_tp", [1, 2])
def test_distributed_publication_reads_each_trainer_tensor_once(monkeypatch, rollout_tp):
    _ThreadRanks(monkeypatch)
    base, _, policy = _golden()
    shards = [
        {name: spec.shard(base[name], rank, 2).clone() for name, spec in policy.shard_specs.items()}
        for rank in range(2)
    ]
    reads, lock = Counter(), Lock()
    original = sync._distributed_tensor

    def counting(group, policy, name, *args, **kwargs):
        with lock:
            reads[group.rank, name] += 1
        return original(group, policy, name, *args, **kwargs)

    monkeypatch.setattr(sync, "_distributed_tensor", counting)
    publishers = {r: LocalTensorCopyBridge() for r in range(rollout_tp)}

    def publish(rank):
        return sync.CrossTPWeightSyncCoordinator(policy).publish_distributed(
            shards[rank],
            publishers if rank == 0 else None,
            group=rank,
            weight_version=1,
            rollout_tp=rollout_tp,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        manifests, _ = list(executor.map(publish, range(2)))
    assert reads == {(rank, name): 1 for rank in range(2) for name in policy.shard_specs}
    assert set(manifests) == set(range(rollout_tp))


def test_point_to_point_uses_global_ranks_with_torch_2_4_signatures(monkeypatch):
    """torch 2.4.1 send/recv accept only global `dst`/`src`, not group_dst/group_src."""
    calls = []

    def send(tensor, dst=None, group=None, tag=0):
        calls.append(("send", dst, group))

    def recv(tensor, src=None, group=None, tag=0):
        calls.append(("recv", src, group))
        tensor.fill_(7)

    subgroup = object()
    monkeypatch.setattr(sync.dist, "send", send)
    monkeypatch.setattr(sync.dist, "recv", recv)
    monkeypatch.setattr(sync.dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(sync.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(sync.dist, "get_global_rank", lambda group, rank: 3 + rank)
    for rank in range(2):
        monkeypatch.setattr(sync.dist, "get_rank", lambda group, rank=rank: rank)
        group = sync._RankGroup(subgroup)
        group.reports = lambda value: [value, None]
        assert group.global_ranks == [3, 4]
        parts = group.gather(torch.zeros(2, dtype=torch.bfloat16), range(2))
        if rank == 0:
            assert parts[1].view(torch.uint8).tolist() == [7] * 4
    assert calls == [("recv", 4, subgroup), ("send", 3, subgroup)]


def _subgroup_worker(rank, rendezvous, world):
    """Trainer and rollout TP2 on global ranks 1 and 2 of a three-rank world."""
    dist.init_process_group(
        "gloo",
        init_method=Path(rendezvous).as_uri(),
        world_size=world,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    group = dist.new_group([1, 2], timeout=timedelta(seconds=45))
    try:
        if rank == 0:
            return
        base, _, policy = _golden()
        local = {
            name: spec.shard(base[name], rank - 1, 2).clone()
            for name, spec in policy.shard_specs.items()
        }
        publishers = (
            {r: make_weight_bridge("shared-memory") for r in range(2)} if rank == 1 else None
        )
        manifests = sync.CrossTPWeightSyncCoordinator(policy).publish_distributed(
            local, publishers, weight_version=1, rollout_tp=2, group=group
        )
        delivered = [None, None]
        dist.all_gather_object(delivered, manifests, group=group)
        manifest = delivered[0][rank - 1]
        expected = sync.logical_weight_hashes(policy, {0: base})
        assert manifest.metadata[WEIGHT_SYNC_IDENTITY_KEY]["expected_weight_sync_hash"] == (
            expected.weight_sync_hash
        )
        executor = RolloutExecutor(
            weight_bridge=make_weight_bridge("shared-memory"),
            weight_install_adapter=_ParameterInstaller(rank - 1, False, None),
            weight_sync_verifier=sync.WeightSyncIdentityVerifier(policy, rollout_tp=2, group=group),
        )
        executor.update_weights(manifest)
        assert executor.weight_sync_provenance["weight_sync_hash"] == expected.weight_sync_hash
        executor.release_weights()
        dist.barrier(group=group)
        for target, handle in (manifests or {}).items():
            publishers[target].release(handle.update_id)
    finally:
        dist.destroy_process_group()


def _require_gloo():
    if not dist.is_gloo_available():
        pytest.skip("requires the Gloo backend")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            pass
    except PermissionError:
        pytest.skip("Gloo requires IPv4 sockets, which are blocked in this environment")


def test_gloo_subgroup_starting_at_nonzero_global_rank(tmp_path):
    _require_gloo()
    mp.spawn(_subgroup_worker, nprocs=3, args=(tmp_path / "gloo-rendezvous", 3))


def _gloo_weight_update_worker(rank, rendezvous, exercise):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous.as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    publishers = {r: make_weight_bridge("shared-memory") for r in range(2)} if rank == 0 else {}
    bridge = make_weight_bridge("shared-memory")
    published = []
    try:
        base, _, policy = _golden()
        if rank == 0:
            coordinator = sync.CrossTPWeightSyncCoordinator(policy)
            for version in (1, 2):
                weights = {name: tensor * version for name, tensor in base.items()}
                published.append(
                    coordinator.publish(
                        {0: weights}, publishers, weight_version=version, rollout_tp=2
                    )
                )
        delivered = [published if rank == 0 else None]
        dist.broadcast_object_list(delivered, src=0)
        manifests = [update[rank] for update in delivered[0]]
        executor = RolloutExecutor(
            weight_bridge=bridge,
            weight_install_adapter=_ParameterInstaller(rank, True, None),
            weight_sync_verifier=sync.WeightSyncIdentityVerifier(policy, rollout_tp=2),
        )
        try:
            exercise(rank, executor, *manifests)
        finally:
            for manifest in manifests:
                bridge.release(manifest.update_id)
        dist.barrier()
    finally:
        for update in published:
            for target, manifest in update.items():
                publishers[target].release(manifest.update_id)
        dist.destroy_process_group()


def _assert_gloo_lost_acknowledgement(rank, executor, first, second):
    bridge = executor.bridge
    executor.update_weights(first)
    acknowledge = bridge.acknowledge

    def lose_receipt(update_id):
        acknowledge(update_id)
        raise RuntimeError("acknowledgement lost")

    with pytest.MonkeyPatch.context() as monkeypatch:
        if rank == 1:
            monkeypatch.setattr(bridge, "acknowledge", lose_receipt)
        with pytest.raises(WeightUpdateRejectedError, match="rank 1: RuntimeError"):
            executor.update_weights(second)

    assert executor.sampling_blocked
    assert executor.active_weight_version == 1
    assert executor.active_weight_update_id == first.update_id
    assert (bridge.active_weight_version, bridge.active_update_id) == (1, first.update_id)
    assert bridge.update_status(first.update_id) == "acknowledged"
    assert bridge.update_status(second.update_id) == "rejected"


def test_gloo_one_rank_loses_acknowledgement_after_applying_it(tmp_path):
    _require_gloo()
    mp.spawn(
        _gloo_weight_update_worker,
        nprocs=2,
        args=(tmp_path / "gloo-rendezvous", _assert_gloo_lost_acknowledgement),
    )


def _assert_superseded_release_failure(
    rank, executor, first, second, *, fail_at="bridge", retry_at="flush", third=None
):
    bridge = executor.bridge
    adapter = executor.weight_install_adapter
    release_from_bridge = bridge.release
    release_from_adapter = adapter.release
    fail_release = rank == 1
    adapter_released_first = False
    error = f"cannot release v1 from {fail_at}"

    def release_adapter(update_id):
        nonlocal adapter_released_first
        if update_id == first.update_id:
            if fail_release and fail_at == "adapter":
                raise OSError(error)
            assert not adapter_released_first, "v1 was already released from the adapter"
            adapter_released_first = True
        release_from_adapter(update_id)

    def release_bridge(update_id):
        if update_id == first.update_id and fail_release and fail_at == "bridge":
            raise OSError(error)
        release_from_bridge(update_id)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(adapter, "release", release_adapter)
        monkeypatch.setattr(bridge, "release", release_bridge)
        executor.update_weights(first)
        imported = executor.update_weights(second)
        assert imported is executor.shared_weights
        assert {name: _tensor_sha256(t) for name, t in imported.items()} == {
            name: descriptor.sha256 for name, descriptor in second.tensors.items()
        }
        assert executor.active_weight_version == 2
        assert executor.active_weight_update_id == second.update_id
        assert (bridge.active_weight_version, bridge.active_update_id) == (2, second.update_id)
        executor.assert_sampling_allowed()

        pending = (first.update_id,) if rank == 1 else ()
        errors = {first.update_id: error} if rank == 1 else {}
        assert executor.pending_weight_releases == pending
        assert executor.weight_release_errors == errors
        assert executor.flush_pending_weight_releases() == pending
        assert executor.pending_weight_releases == pending
        assert executor.weight_release_errors == errors
        status = "acknowledged" if rank == 1 else "released"
        assert bridge.update_status(first.update_id) == status

        fail_release = False
        if retry_at == "next-update":
            executor.update_weights(third)
            assert executor.active_weight_version == 3
            assert bridge.update_status(second.update_id) == "released"
            executor.assert_sampling_allowed()
        elif retry_at == "shutdown":
            executor.release_weights()
            assert executor.active_weight_update_id is None
            assert bridge.update_status(second.update_id) == "released"
        else:
            assert executor.flush_pending_weight_releases() == ()
            assert executor.active_weight_version == 2
            assert bridge.update_status(second.update_id) == "acknowledged"
            executor.assert_sampling_allowed()

        assert adapter_released_first
        assert bridge.update_status(first.update_id) == "released"
        assert executor.pending_weight_releases == ()
        assert executor.weight_release_errors == {}
        executor.release_weights()


@pytest.mark.parametrize(
    ("fail_at", "retry_at"), [("adapter", "next-update"), ("bridge", "shutdown")]
)
def test_one_rank_retries_superseded_release_after_activation(monkeypatch, fail_at, retry_at):
    _ThreadRanks(monkeypatch)
    base, _, policy = _golden()
    coordinator = sync.CrossTPWeightSyncCoordinator(policy)
    bridges = {rank: LocalTensorCopyBridge(source_rank=rank) for rank in range(2)}
    updates = [
        coordinator.publish(
            {0: {name: tensor * version for name, tensor in base.items()}},
            bridges,
            weight_version=version,
            rollout_tp=2,
        )
        for version in (1, 2, 3)
    ]

    def run(rank):
        executor = RolloutExecutor(
            weight_bridge=bridges[rank],
            weight_install_adapter=_ParameterInstaller(rank, False, None),
            weight_sync_verifier=sync.WeightSyncIdentityVerifier(policy, rollout_tp=2, group=rank),
        )
        first, second, third = (update[rank] for update in updates)
        _assert_superseded_release_failure(
            rank, executor, first, second, fail_at=fail_at, retry_at=retry_at, third=third
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [executor.submit(run, rank) for rank in range(2)]
        for result in (results[1], results[0]):
            result.result()


def test_gloo_one_rank_retries_superseded_release_after_activation(tmp_path):
    _require_gloo()
    mp.spawn(
        _gloo_weight_update_worker,
        nprocs=2,
        args=(tmp_path / "gloo-rendezvous", _assert_superseded_release_failure),
    )
