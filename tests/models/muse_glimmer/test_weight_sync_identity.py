# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import hashlib
import json
import socket
import struct
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.integrations.common.weight_sync_identity import (
    CrossTPWeightSyncCoordinator,
    WeightSyncIdentityVerifier,
    logical_weight_hashes,
    lora_scaling,
)
from rl_engine.integrations.common.weights import (
    WEIGHT_SYNC_IDENTITY_KEY,
    LocalTensorCopyBridge,
    WeightManifestValidationError,
    WeightUpdateRejectedError,
    make_weight_bridge,
)
from rl_engine.integrations.engines.rollout.interface import RolloutExecutor
from rl_engine.models.muse_glimmer import weight_sync
from rl_engine.models.muse_glimmer.weight_sync import (
    FINAL_NORM,
    make_muse_glimmer_weight_sync_policy,
    muse_glimmer_shard_specs,
    reload_final_norm_from_hf,
    verify_final_norm_exact,
)
from rl_engine.models.muse_glimmer.workload import (
    OFFICIAL_PROJECTION_GROUPING,
    MuseGlimmerWorkloadError,
    expected_layer_types,
    load_manifest,
    text_weight_schema,
)

_PREFIX = "model.language_model.layers.0"
_Q = f"{_PREFIX}.self_attn.q_proj"
_K = f"{_PREFIX}.self_attn.k_proj"
_O = f"{_PREFIX}.self_attn.o_proj"
_ADAPTERS = [
    {"target": name, "rank": 2, "alpha_ieee754_le_hex": struct.pack("<d", 4.0).hex()}
    for name in (_O, _Q, _K)
]
_TEXT_CONFIG = {
    "hidden_size": 8,
    "intermediate_size": 16,
    "head_dim": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 4,
    "layer_types": expected_layer_types(4),
    "vocab_size": 291,
}
_TPS = (1, 2, 4, 8)
_INDEX = "model.safetensors.index.json"


def _write_fixture(root: Path, norm: torch.Tensor, weights=None):
    shard = root / "fixture.safetensors"
    data = norm.view(torch.uint8).numpy().tobytes()
    header = json.dumps(
        {
            FINAL_NORM: {
                "dtype": "BF16",
                "shape": list(norm.shape),
                "data_offsets": [2, len(data) + 2],
            },
        }
    ).encode()
    shard.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00" + data)
    index = root / _INDEX
    weight_map = {name: shard.name for name in (weights if weights is not None else [FINAL_NORM])}
    index.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return shard, hashlib.sha256(shard.read_bytes()).hexdigest()


def _fixture_policy(root: Path, digest: str):
    reference = reload_final_norm_from_hf(
        root,
        require_pinned_checkpoint=False,
        expected_shard_sha256=digest,
        expected_shape=(_TEXT_CONFIG["hidden_size"],),
    )
    return reference, make_muse_glimmer_weight_sync_policy(reference, text_config=_TEXT_CONFIG)


@pytest.fixture
def checkpoint(tmp_path):
    norm = torch.linspace(0.05, 0.5, _TEXT_CONFIG["hidden_size"], dtype=torch.bfloat16)
    _, digest = _write_fixture(tmp_path, norm)
    return tmp_path, digest


def _logical_weights(specs, norm, version=1):
    weights = {}
    for name, spec in specs.items():
        index = sum(name.encode("ascii"))
        values = torch.arange(torch.Size(spec.shape).numel()).reshape(spec.shape)
        offset = version if ".lora_" in name else 0
        weights[name] = ((values + index + offset) % 97).to(torch.bfloat16)
    weights[FINAL_NORM] = norm
    return weights


def _shards(specs, weights, rank, tp):
    return {name: spec.shard(weights[name], rank, tp).clone() for name, spec in specs.items()}


def test_official_schema_and_physical_shards():
    manifest = load_manifest()
    specs = muse_glimmer_shard_specs()
    assert {name: spec.shape for name, spec in specs.items()} == text_weight_schema(
        manifest.text_config,
    )
    assert len(specs) == 627
    assert specs[FINAL_NORM].local_shape(8) == (6656,)
    assert specs[f"{_Q}.weight"].local_shape(8) == (512, 6656)
    assert specs[f"{_O}.weight"].local_shape(8) == (6656, 512)
    kv = specs[f"{_K}.weight"]
    assert [kv.local_shape(tp) for tp in _TPS] == [(256, 6656), *((128, 6656),) * 3]
    for name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        assert specs[name].shape == (202048, 6656)
        assert specs[name].local_shape(8) == (25344, 6656)


@pytest.mark.parametrize("trainer_tp", _TPS)
@pytest.mark.parametrize("rollout_tp", _TPS)
def test_muse_glimmer_tp_simulation(checkpoint, trainer_tp, rollout_tp):
    reference, policy = _fixture_policy(*checkpoint)
    specs, _ = policy.specs("unmerged", _ADAPTERS)
    weights = _logical_weights(specs, reference.tensor)
    base = {name: weights[name] for name in policy.shard_specs}
    pinned = logical_weight_hashes(policy, {0: base}).base_weight_hash
    expected = logical_weight_hashes(
        policy,
        {0: weights},
        lora_mode="unmerged",
        lora_adapters=_ADAPTERS,
    )
    trainer = {rank: _shards(specs, weights, rank, trainer_tp) for rank in range(trainer_tp)}
    assert (
        logical_weight_hashes(
            policy,
            trainer,
            lora_mode="unmerged",
            lora_adapters=list(reversed(_ADAPTERS)),
        )
        == expected
    )
    coordinator = CrossTPWeightSyncCoordinator(policy, pinned_base_weight_hash=pinned)
    bridges = {rank: LocalTensorCopyBridge() for rank in range(rollout_tp)}
    updates = coordinator.publish(
        trainer,
        bridges,
        weight_version=1,
        rollout_tp=rollout_tp,
        lora_mode="unmerged",
        lora_adapters=_ADAPTERS,
    )
    ids = set()
    for rank, update in updates.items():
        identity = update.metadata[WEIGHT_SYNC_IDENTITY_KEY]
        ids.add(identity["logical_sync_id"])
        assert identity["expected_weight_sync_hash"] == expected.weight_sync_hash
        target = _shards(specs, weights, rank, rollout_tp)
        for name, tensor in bridges[rank].import_update(update).items():
            assert torch.equal(tensor.view(torch.uint16), target[name].view(torch.uint16))
        bridges[rank].release(update.update_id)
    assert len(ids) == 1
    assert len({update.update_id for update in updates.values()}) == rollout_tp


@pytest.mark.parametrize(
    "name", [FINAL_NORM.replace(".norm.", ".layers.0.input_layernorm."), f"{_K}.weight"]
)
def test_replica_divergence_fails_closed(checkpoint, name):
    reference, policy = _fixture_policy(*checkpoint)
    specs = policy.shard_specs
    weights = _logical_weights(specs, reference.tensor)
    ranks = {rank: _shards(specs, weights, rank, 8) for rank in range(8)}
    ranks[1][name].view(torch.int16).reshape(-1)[0].bitwise_xor_(1)
    with pytest.raises(WeightManifestValidationError, match="replica digest mismatch"):
        logical_weight_hashes(policy, ranks)


@pytest.mark.parametrize("name", ["lm_head.weight", "model.language_model.embed_tokens.weight"])
def test_nonzero_vocab_padding_rejects_even_negative_zero(checkpoint, name):
    reference, policy = _fixture_policy(*checkpoint)
    specs = policy.shard_specs
    weights = _logical_weights(specs, reference.tensor)
    ranks = {rank: _shards(specs, weights, rank, 2) for rank in range(2)}
    # Rank one's entire shard is padding for this small fixture.
    ranks[1][name][0, 0] = -0.0
    assert ranks[1][name][0, 0].item() == 0.0
    with pytest.raises(WeightManifestValidationError, match="non-zero vocabulary padding"):
        logical_weight_hashes(policy, ranks)


def test_hf_final_norm_reload_and_round_trip_drift(checkpoint):
    reference, policy = _fixture_policy(*checkpoint)
    norm = reference.tensor
    assert reference.source == "hf_fixture_safetensors"
    assert reference.shard_sha256 == checkpoint[1]
    verify_final_norm_exact(norm, reference.tensor)
    weights = _logical_weights(policy.shard_specs, norm)
    coordinator = CrossTPWeightSyncCoordinator(policy)
    bridge = LocalTensorCopyBridge()
    for bad in (norm - 1, (norm - 1) + 1):
        with pytest.raises(MuseGlimmerWorkloadError, match="trusted HF bytes"):
            coordinator.publish(
                {0: weights | {FINAL_NORM: bad}}, {0: bridge}, weight_version=1, rollout_tp=1
            )
    assert coordinator.publish({0: weights}, {0: bridge}, weight_version=1, rollout_tp=1)


def test_wrong_checkpoint_and_unpinned_fixture_rejected(checkpoint):
    root, digest = checkpoint
    with pytest.raises(MuseGlimmerWorkloadError, match="cannot reload final_norm"):
        reload_final_norm_from_hf(root)
    with pytest.raises(MuseGlimmerWorkloadError, match="requires expected_shard_sha256"):
        reload_final_norm_from_hf(root, require_pinned_checkpoint=False)
    with pytest.raises(MuseGlimmerWorkloadError, match="sha256 differs"):
        _fixture_policy(root, "0" * 64)
    shard = root / "fixture.safetensors"
    shard.write_bytes(shard.read_bytes() + b"\x01")
    with pytest.raises(MuseGlimmerWorkloadError, match="sha256 differs"):
        _fixture_policy(root, digest)


def _pin_fixture(root: Path, manifest):
    """Write a schema-complete fixture checkpoint and point ``manifest``'s pins at it."""
    identity = manifest.raw["model_identity"]
    snapshot = identity["weight_snapshot"]
    original = torch.ones(manifest.text_config["hidden_size"], dtype=torch.bfloat16)
    shard, digest = _write_fixture(root, original, text_weight_schema(manifest.text_config))
    config = root / "config.json"
    config.write_text(
        json.dumps(
            {
                "architectures": [identity["architecture"]],
                "text_config": manifest.text_config,
            }
        ),
        encoding="utf-8",
    )
    identity["config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
    snapshot["index_sha256"] = hashlib.sha256((root / _INDEX).read_bytes()).hexdigest()
    snapshot["shards"] = [{"filename": shard.name, "sha256": digest}]
    return original, digest


@pytest.mark.parametrize("tamper", [None, "config.json", _INDEX, "fixture.safetensors"])
def test_default_loader_checks_all_checkpoint_pins(tmp_path, monkeypatch, tamper):
    # Test the pinned code path with a local manifest carrying the fixture's digests.
    manifest = deepcopy(load_manifest())
    original, digest = _pin_fixture(tmp_path, manifest)
    monkeypatch.setattr(weight_sync, "load_manifest", lambda: manifest)
    if tamper:
        path = tmp_path / tamper
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(MuseGlimmerWorkloadError, match="sha256 differs"):
            reload_final_norm_from_hf(tmp_path)
    else:
        reference = reload_final_norm_from_hf(tmp_path)
        assert reference.source == "hf_pinned_safetensors"
        assert reference.shard_sha256 == digest
        verify_final_norm_exact(reference.tensor, original)


def test_policy_follows_the_variant_and_rejects_another_variants_final_norm(tmp_path):
    # Pinned code path, with a 1.5 manifest carrying the fixture's digests passed explicitly.
    manifest = deepcopy(load_manifest(variant="1.5"))
    _, digest = _pin_fixture(tmp_path, manifest)
    reference = reload_final_norm_from_hf(tmp_path, manifest=manifest)
    assert (reference.source, reference.shard_sha256) == ("hf_pinned_safetensors", digest)
    policy = make_muse_glimmer_weight_sync_policy(reference, manifest=manifest)
    assert policy.workload_id == "museglimmer-1.5-30b-dense-text-v1"
    assert policy.final_norm_shard_sha256 == digest
    with pytest.raises(MuseGlimmerWorkloadError, match="outside the museglimmer-30b-dense-text-v1"):
        make_muse_glimmer_weight_sync_policy(reference)
    with pytest.raises(MuseGlimmerWorkloadError, match="config.json sha256 differs"):
        reload_final_norm_from_hf(tmp_path)


def test_trainer_and_rollout_on_different_variants_fail_at_first_sync(checkpoint):
    reference, rollout_policy = _fixture_policy(*checkpoint)
    trainer_policy = make_muse_glimmer_weight_sync_policy(
        reference, text_config=_TEXT_CONFIG, manifest=load_manifest(variant="1.5")
    )
    assert rollout_policy.workload_id == "museglimmer-30b-dense-text-v1"
    weights = _logical_weights(trainer_policy.shard_specs, reference.tensor)
    update = CrossTPWeightSyncCoordinator(trainer_policy).publish(
        {0: weights}, {0: LocalTensorCopyBridge()}, weight_version=1, rollout_tp=1
    )[0]
    WeightSyncIdentityVerifier(trainer_policy).validate_manifest(update)
    with pytest.raises(WeightUpdateRejectedError, match="inconsistent strict weight-sync metadata"):
        WeightSyncIdentityVerifier(rollout_policy).validate_manifest(update)


@pytest.mark.parametrize("projection", OFFICIAL_PROJECTION_GROUPING["fail_closed"])
def test_fused_projection_rejected_at_publication_and_manifest_import(checkpoint, projection):
    reference, policy = _fixture_policy(*checkpoint)
    weights = _logical_weights(policy.shard_specs, reference.tensor)
    fused = f"{_PREFIX}.self_attn.{projection}.weight"
    coordinator = CrossTPWeightSyncCoordinator(policy)
    bridge = LocalTensorCopyBridge()
    with pytest.raises(MuseGlimmerWorkloadError, match="fused projection"):
        coordinator.publish(
            {0: weights | {fused: weights[f"{_Q}.weight"]}},
            {0: bridge},
            weight_version=1,
            rollout_tp=1,
        )
    manifest = coordinator.publish({0: weights}, {0: bridge}, weight_version=1, rollout_tp=1)[0]
    bad = replace(manifest, tensors=manifest.tensors | {fused: manifest.tensors[f"{_Q}.weight"]})
    verifier = WeightSyncIdentityVerifier(policy)
    with pytest.raises(WeightUpdateRejectedError, match="fused projection"):
        verifier.validate_manifest(bad)


class _ParameterInstaller:
    def __init__(self, device="cpu", *, atomic=False, corrupt_version=None):
        self.device = device
        self.supports_atomic_staging = atomic
        self.corrupt_version = corrupt_version
        self.active = {}
        self.staged = None
        self.lora = []
        self.staged_lora = None
        self.imported_intact = False
        self.released = []

    @staticmethod
    def _lora(manifest):
        return [
            {"target": a["target"], "rank": a["rank"], "scaling": lora_scaling(a)}
            for a in manifest.metadata[WEIGHT_SYNC_IDENTITY_KEY]["lora_adapters"]
        ]

    def _copy(self, manifest, tensors, params):
        if params:
            for name, tensor in tensors.items():
                params[name].copy_(tensor)
        else:
            params = {
                name: torch.nn.Parameter(tensor.to(self.device, copy=True), requires_grad=False)
                for name, tensor in tensors.items()
            }
        if manifest.weight_version == self.corrupt_version:
            name = f"{_Q}.lora_B.weight"
            before = tensors[name].detach().clone()
            params[name].view(torch.int16).reshape(-1)[0].bitwise_xor_(1)
            self.imported_intact = torch.equal(
                tensors[name].view(torch.uint16), before.view(torch.uint16)
            )
        return params

    def install(self, manifest, tensors):
        self.active = self._copy(manifest, tensors, self.active)
        self.lora = self._lora(manifest)

    def stage_install(self, manifest, tensors):
        self.staged = self._copy(manifest, tensors, {})
        self.staged_lora = self._lora(manifest)

    def commit_staged(self, update_id):
        self.active, self.staged = self.staged, None
        self.lora, self.staged_lora = self.staged_lora, None

    def abort_staged(self, update_id):
        self.staged = self.staged_lora = None

    def readback_installed_tensors(self, names=None):
        return self.active if self.staged is None else self.staged

    def readback_installed_lora_adapters(self):
        return self.lora if self.staged_lora is None else self.staged_lora

    def release(self, update_id):
        self.released.append(update_id)


@pytest.mark.parametrize("stage", ["import", "readback"])
def test_fused_projection_in_import_or_readback_fails_closed(checkpoint, monkeypatch, stage):
    reference, policy = _fixture_policy(*checkpoint)
    weights = _logical_weights(policy.shard_specs, reference.tensor)
    bridge = LocalTensorCopyBridge()
    adapter = _ParameterInstaller()
    original = bridge.import_update if stage == "import" else adapter.readback_installed_tensors

    def fused(*args):
        return original(*args) | {f"{_PREFIX}.self_attn.qkv_proj.weight": weights[f"{_Q}.weight"]}

    if stage == "import":
        monkeypatch.setattr(bridge, "import_update", fused)
    else:
        monkeypatch.setattr(adapter, "readback_installed_tensors", fused)
    manifest = CrossTPWeightSyncCoordinator(policy).publish(
        {0: weights},
        {0: bridge},
        weight_version=1,
        rollout_tp=1,
    )[0]
    rollout = RolloutExecutor(
        weight_bridge=bridge,
        weight_install_adapter=adapter,
        weight_sync_verifier=WeightSyncIdentityVerifier(policy),
    )
    with pytest.raises(WeightUpdateRejectedError, match="fused projection"):
        rollout.update_weights(manifest)
    assert bridge.update_status(manifest.update_id) == "rejected"
    assert rollout.sampling_blocked


def _cross_process_consumer(transport, manifest, checkpoint, device):
    if device == "cuda":
        torch.cuda.set_device(0)
    reference, policy = _fixture_policy(*checkpoint)
    bridge = make_weight_bridge(transport)
    adapter = _ParameterInstaller(device)
    rollout = RolloutExecutor(
        weight_bridge=bridge,
        weight_install_adapter=adapter,
        weight_sync_verifier=WeightSyncIdentityVerifier(policy),
    )
    try:
        rollout.update_weights(manifest)
        assert bridge.update_status(manifest.update_id) == "acknowledged"
        assert rollout.weight_sync_provenance["transport"] == transport
        assert rollout.weight_sync_provenance["final_norm_shard_sha256"] == checkpoint[1]
        assert rollout.weight_sync_provenance["readback_verified"]
        verify_final_norm_exact(adapter.active[FINAL_NORM], reference.tensor)
        assert adapter.active[FINAL_NORM].device.type == device
    finally:
        rollout.release_weights()
        bridge.release(manifest.update_id)
    assert bridge.update_status(manifest.update_id) == "released"


def _check_cross_process_transport(transport, device, checkpoint):
    if device == "cuda":
        torch.cuda.set_device(0)
    reference, policy = _fixture_policy(*checkpoint)
    tensors = _logical_weights(policy.shard_specs, reference.tensor)
    bridge = make_weight_bridge(transport)
    target_device = "cpu" if transport == "shared-memory" else device
    manifest = CrossTPWeightSyncCoordinator(policy).publish(
        {0: tensors},
        {0: bridge},
        weight_version=1,
        rollout_tp=1,
        target_devices={0: target_device},
    )[0]
    context = mp.get_context("spawn")
    process = context.Process(
        target=_cross_process_consumer,
        args=(transport, manifest, checkpoint, device),
    )
    try:
        process.start()
        process.join(timeout=45)
        assert process.exitcode == 0, f"{transport} consumer exit code {process.exitcode}"
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            process.close()
        bridge.release(manifest.update_id)
    assert bridge.update_status(manifest.update_id) == "released"


def test_cross_process_cpu_shared_memory(checkpoint):
    _check_cross_process_transport("shared-memory", "cpu", checkpoint)


@pytest.mark.cuda_only
@pytest.mark.parametrize("transport", ["shared-memory", "cuda-vmm", "cuda-ipc"])
def test_cross_process_cuda_transport(checkpoint, transport):
    if not torch.cuda.is_available():
        pytest.skip("requires one CUDA GPU")
    _check_cross_process_transport(transport, "cuda", checkpoint)


def _rank_weights(specs, norm, rank, tp, version, device):
    """Create only this rank's shard, using its logical row and column coordinates."""
    tensors = {}
    for name, spec in specs.items():
        index = sum(name.encode("ascii"))
        shape = spec.local_shape(tp)
        part = rank // (tp // spec.parts(tp))
        if len(shape) == 1:
            positions = torch.arange(shape[0], device=device)
        else:
            row_start = part * shape[0] if spec.dim == 0 else 0
            col_start = part * shape[1] if spec.dim == 1 else 0
            rows = torch.arange(row_start, row_start + shape[0], device=device)
            columns = torch.arange(col_start, col_start + shape[1], device=device)
            positions = rows[:, None] * spec.shape[1] + columns[None, :]
        offset = version if ".lora_" in name else 0
        values = ((positions + index + offset) % 97).to(torch.bfloat16)
        if spec.kind == "vocab_parallel":
            values[rows >= spec.shape[0]] = 0
        tensors[name] = values
    tensors[FINAL_NORM] = norm.to(device)
    return tensors


@pytest.mark.parametrize("tp", _TPS)
def test_distributed_fixture_generates_only_the_expected_rank_shards(checkpoint, tp):
    reference, policy = _fixture_policy(*checkpoint)
    specs, _ = policy.specs("unmerged", _ADAPTERS)
    logical = _logical_weights(specs, reference.tensor, 2)
    for rank in range(tp):
        expected = _shards(specs, logical, rank, tp)
        actual = _rank_weights(specs, reference.tensor, rank, tp, 2, "cpu")
        assert all(torch.equal(actual[name], expected[name]) for name in specs)


def _run_rollout_update(rollout, adapter, manifest, expected, previous, rank, corrupt, atomic):
    bridge = rollout.bridge
    if corrupt:
        with pytest.raises(WeightUpdateRejectedError, match="installed lora_weight_hash"):
            rollout.update_weights(manifest)
        assert bridge.update_status(manifest.update_id) == "rejected"
        assert rollout.active_weight_version == 1
        assert rollout.active_weight_update_id == previous
        assert rollout.weight_sync_provenance["weight_version"] == 1
        if rank == 1:
            assert adapter.imported_intact
        if atomic:
            assert not rollout.sampling_blocked
            assert torch.equal(
                rollout.generate_candidates("sample"), expected[f"{_Q}.lora_B.weight"]
            )
        else:
            assert rollout.sampling_blocked
            assert rollout.tainted_update_id == manifest.update_id
            with pytest.raises(WeightUpdateRejectedError, match="sampling blocked"):
                rollout.generate_candidates("sample")
        rollout.release_weight_update(manifest.update_id)
        return

    rollout.update_weights(manifest)
    assert not rollout.sampling_blocked
    assert rollout.tainted_update_id is None
    assert rollout.active_weight_version == manifest.weight_version
    assert bridge.update_status(manifest.update_id) == "acknowledged"
    if previous is not None:
        assert bridge.update_status(previous) == "released"
        assert previous in adapter.released
    provenance = rollout.weight_sync_provenance
    identity = manifest.metadata[WEIGHT_SYNC_IDENTITY_KEY]
    assert provenance["rank"] == rank
    assert provenance["trainer_tp"] == identity["trainer_tp"]
    assert provenance["rollout_tp"] == identity["rollout_tp"]
    assert provenance["lora_mode"] == "unmerged"
    assert provenance["weight_sync_hash"] == identity["expected_weight_sync_hash"]
    assert provenance["logical_sync_id"] == identity["logical_sync_id"]
    assert provenance["all_ranks_agreed"] and provenance["per_rank_verified"]
    assert provenance["readback_verified"] and not provenance["fallback"]
    assert all(
        torch.equal(adapter.active[name].view(torch.uint16), values.view(torch.uint16))
        for name, values in expected.items()
    )


def _distributed_worker(
    rank,
    rendezvous,
    checkpoint,
    pinned,
    trainer_tp,
    rollout_tp,
    placement,
    corrupt_second,
    atomic,
):
    workers = max(trainer_tp, rollout_tp)
    device = "cpu"
    if placement != "cpu":
        ordinal = rank if placement == "multi-gpu" else 0
        torch.cuda.set_device(ordinal)
        device = f"cuda:{ordinal}"
    dist.init_process_group(
        "gloo",
        init_method=Path(rendezvous).as_uri(),
        world_size=workers,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    trainer_group = dist.new_group(list(range(trainer_tp)), timeout=timedelta(seconds=45))
    rollout_group = dist.new_group(list(range(rollout_tp)), timeout=timedelta(seconds=45))
    reference, policy = _fixture_policy(*checkpoint)
    norm = reference.tensor
    specs, _ = policy.specs("unmerged", _ADAPTERS)
    coordinator = CrossTPWeightSyncCoordinator(policy, pinned_base_weight_hash=pinned)
    publishers = (
        {r: make_weight_bridge("shared-memory") for r in range(rollout_tp)} if rank == 0 else None
    )
    previous_handles = {}
    live_handles = {}
    rollout = None
    if rank < rollout_tp:
        adapter = _ParameterInstaller(
            device,
            atomic=atomic,
            corrupt_version=2 if corrupt_second and rank == 1 else None,
        )
        rollout = RolloutExecutor(
            weight_bridge=make_weight_bridge("shared-memory"),
            weight_install_adapter=adapter,
            weight_sync_verifier=WeightSyncIdentityVerifier(
                policy,
                rollout_tp=rollout_tp,
                group=rollout_group,
                pinned_base_weight_hash=pinned,
            ),
        )
        rollout.sampler = SimpleNamespace(
            generate=lambda *a, **kw: adapter.active[f"{_Q}.lora_B.weight"]
        )
    received = [None]
    try:
        for version in range(1, 4 if corrupt_second else 3):
            if rank < trainer_tp:
                local_shards = _rank_weights(specs, norm, rank, trainer_tp, version, device)
                updates = coordinator.publish_distributed(
                    local_shards,
                    publishers,
                    weight_version=version,
                    rollout_tp=rollout_tp,
                    group=trainer_group,
                    lora_mode="unmerged",
                    lora_adapters=_ADAPTERS,
                )
                del local_shards
                live_handles.update(
                    {
                        manifest.update_id: (publishers[target], manifest)
                        for target, manifest in updates.items()
                    }
                )
            targets = [updates.get(r) for r in range(workers)] if rank == 0 else None
            received = [None]
            dist.scatter_object_list(received, targets, src=0)
            corrupt = corrupt_second and version == 2
            if rollout is not None:
                manifest = received[0]
                expected = _rank_weights(
                    specs,
                    norm,
                    rank,
                    rollout_tp,
                    1 if corrupt else version,
                    device,
                )
                _run_rollout_update(
                    rollout,
                    adapter,
                    manifest,
                    expected,
                    rollout.active_weight_update_id,
                    rank,
                    corrupt,
                    atomic,
                )
            dist.barrier()
            if rank == 0:
                superseded = updates if corrupt else previous_handles
                for target, handle in superseded.items():
                    publishers[target].release(handle.update_id)
                    assert publishers[target].update_status(handle.update_id) == "released"
                    live_handles.pop(handle.update_id)
                if not corrupt:
                    previous_handles = updates
        if rollout is not None:
            final = rollout.active_weight_update_id
            rollout.release_weights()
            assert rollout.bridge.update_status(final) == "released"
        dist.barrier()
    finally:
        if rollout is not None:
            rollout.release_weights()
            if received[0] is not None:
                rollout.bridge.release(received[0].update_id)
        for publisher, handle in live_handles.values():
            publisher.release(handle.update_id)
        dist.destroy_process_group()


def _run_distributed(checkpoint, trainer_tp, rollout_tp, placement, *, corrupt=False, atomic=False):
    if not dist.is_gloo_available():
        pytest.skip("requires the Gloo backend")
    if placement != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires one CUDA GPU")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            pass
    except PermissionError:
        pytest.skip("Gloo requires IPv4 sockets, which are blocked in this environment")
    reference, policy = _fixture_policy(*checkpoint)
    base = _logical_weights(policy.shard_specs, reference.tensor)
    pinned = logical_weight_hashes(policy, {0: base}).base_weight_hash
    rendezvous = checkpoint[0] / "gloo-rendezvous"
    mp.spawn(
        _distributed_worker,
        nprocs=max(trainer_tp, rollout_tp),
        args=(rendezvous, checkpoint, pinned, trainer_tp, rollout_tp, placement, corrupt, atomic),
    )


@pytest.mark.parametrize("atomic", [False, True], ids=["in-place", "atomic"])
def test_tp1_to_tp2_two_versions_rank1_installed_corruption(checkpoint, atomic):
    _run_distributed(checkpoint, 1, 2, "cpu", corrupt=True, atomic=atomic)


@pytest.mark.cuda_only
@pytest.mark.parametrize("atomic", [False, True], ids=["in-place", "atomic"])
def test_single_gpu_rank1_installed_corruption(checkpoint, atomic):
    _run_distributed(checkpoint, 1, 2, "single-gpu", corrupt=True, atomic=atomic)


@pytest.mark.cuda_only
@pytest.mark.parametrize("rollout_tp", [1, 2])
def test_single_gpu_cross_tp(checkpoint, rollout_tp):
    _run_distributed(checkpoint, 2, rollout_tp, "single-gpu")


@pytest.mark.cuda_only
@pytest.mark.multi_gpu
@pytest.mark.parametrize(("trainer_tp", "rollout_tp"), [(1, 2), (2, 2), (2, 1), (4, 2)])
def test_multi_gpu_cross_tp(checkpoint, trainer_tp, rollout_tp):
    required = max(trainer_tp, rollout_tp)
    if torch.cuda.device_count() < required:
        pytest.skip(f"requires {required} CUDA GPUs on a single node")
    _run_distributed(checkpoint, trainer_tp, rollout_tp, "multi-gpu")
