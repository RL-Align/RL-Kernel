# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import hashlib
import json
import struct
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from rl_engine.integrations.common.weight_sync_identity import (
    CrossTPWeightSyncCoordinator,
    WeightSyncIdentityVerifier,
    logical_weight_hashes,
)
from rl_engine.integrations.common.weights import (
    WEIGHT_SYNC_IDENTITY_KEY,
    LocalTensorCopyBridge,
    WeightManifestValidationError,
    WeightUpdateRejectedError,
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
    for index, (name, spec) in enumerate(sorted(specs.items())):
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


@pytest.mark.parametrize("tamper", [None, "config.json", _INDEX, "fixture.safetensors"])
def test_default_loader_checks_all_checkpoint_pins(tmp_path, monkeypatch, tamper):
    # Test the pinned code path with a local manifest carrying the fixture's digests.
    manifest = deepcopy(load_manifest())
    identity = manifest.raw["model_identity"]
    snapshot = identity["weight_snapshot"]
    original = torch.ones(manifest.text_config["hidden_size"], dtype=torch.bfloat16)
    shard, digest = _write_fixture(tmp_path, original, text_weight_schema(manifest.text_config))
    config = tmp_path / "config.json"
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
    snapshot["index_sha256"] = hashlib.sha256((tmp_path / _INDEX).read_bytes()).hexdigest()
    snapshot["shards"] = [{"filename": shard.name, "sha256": digest}]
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
        self.imported_intact = False
        self.released = []

    def _copy(self, manifest, tensors):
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
        self.active = self._copy(manifest, tensors)

    def stage_install(self, manifest, tensors):
        self.staged = self._copy(manifest, tensors)

    def commit_staged(self, update_id):
        self.active, self.staged = self.staged, None

    def abort_staged(self, update_id):
        self.staged = None

    def readback_installed_tensors(self, names=None):
        return self.active if self.staged is None else self.staged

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
