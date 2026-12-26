# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import pytest
import torch

from rl_engine.runtime.plan import Implementation
from rl_engine.runtime.semantic_registry import OperatorInstanceProvenance
from rl_engine.validation.capture import (
    CAPTURE_MANIFEST_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    TENSOR_BUNDLE_FILENAME,
    ArtifactRef,
    Axis,
    CaptureArtifactError,
    CaptureManifest,
    CaptureSchemaError,
    CaptureSide,
    ModelIdentity,
    OperatorProvenance,
    ProducerIdentity,
    RouteTag,
    ShardSpec,
    StateKind,
    TensorSpec,
    TopologySpec,
    WorkloadIdentity,
    anti_copy_errors,
    anti_copy_report,
    compare_captures,
    load_capture_dir,
    read_manifest,
    read_strict_json,
    reconstruct_all_tensors,
    route_tag_for,
    strict_json_dumps,
    strict_json_loads,
    validate_capture_dir,
    write_capture_bundle,
    write_strict_json,
)


def _operator(
    name: str = "op0",
    *,
    semantic_op: str = "linear",
    fallback: bool = False,
    fallback_reason: str | None = None,
) -> OperatorProvenance:
    instance = OperatorInstanceProvenance(
        semantic_op=semantic_op,
        backend_id="cpu",
        target="cpu",
        factory_reference="tests.capture.factory",
        concrete_implementation="tests.capture.Implementation",
        descriptor_fingerprint="d" * 64,
        implementation_fingerprint="i" * 64,
        instance_fingerprint="n" * 64,
        factory_options={"device": "cpu"},
        factory_options_fingerprint="f" * 64,
    )
    return OperatorProvenance(
        name=name,
        semantic_op=semantic_op,
        instance=instance,
        fallback=fallback,
        fallback_reason=fallback_reason,
    )


def _manifest(
    *,
    capture_id: str = "rollout-capture",
    side: CaptureSide = CaptureSide.ROLLOUT,
    source_path: str = "/tmp/source-rollout.py",
    implementation: Implementation = Implementation.PRODUCTION,
    route_tag: RouteTag = RouteTag.PRODUCTION_PRODUCTION,
    dtype: str = "float32",
    shape: tuple[int, ...] = (2, 3),
    axis: Axis = Axis.TOKEN,
    state_kind: StateKind = StateKind.ACTIVATION,
    active_token_keys: tuple[tuple[int, int], ...] = ((0, 0), (0, 1)),
    world_size: int = 1,
    shards: tuple[ShardSpec, ...] | None = None,
    replicated: bool = False,
    owner_rank: int | None = None,
    layer: int | None = 0,
    token: int | None = None,
    expert: int | None = None,
    slot: int | None = 1,
    tensor_name: str = "t0",
    operator_name: str = "op0",
    fallback: bool = False,
    fallback_reason: str | None = None,
    tensors: tuple[TensorSpec, ...] | None = None,
    operators: tuple[OperatorProvenance, ...] | None = None,
) -> CaptureManifest:
    if shards is None:
        if replicated:
            shards = tuple(
                ShardSpec(
                    rank=rank,
                    start=0,
                    length=shape[0],
                    payload_key=f"{tensor_name}:r{rank}",
                )
                for rank in range(world_size)
            )
        else:
            if shape[0] % world_size != 0:
                raise AssertionError("test helper requires shape[0] divisible by world_size")
            chunk = shape[0] // world_size
            shards = tuple(
                ShardSpec(
                    rank=rank,
                    start=rank * chunk,
                    length=chunk,
                    payload_key=f"{tensor_name}:r{rank}",
                )
                for rank in range(world_size)
            )
    if tensors is None:
        tensors = (
            TensorSpec(
                name=tensor_name,
                operator=operator_name,
                state_kind=state_kind,
                dtype=dtype,
                shape=shape,
                axis=axis,
                shards=shards,
                replicated=replicated,
                owner_rank=owner_rank,
                layer=layer,
                token=token,
                expert=expert,
                slot=slot,
            ),
        )
    if operators is None:
        operators = (
            _operator(
                operator_name,
                fallback=fallback,
                fallback_reason=fallback_reason,
            ),
        )
    return CaptureManifest(
        schema_version=CAPTURE_MANIFEST_SCHEMA_VERSION,
        capture_id=capture_id,
        side=side,
        route_tag=route_tag,
        model=ModelIdentity("synthetic-model", "rev-1", "float32"),
        workload=WorkloadIdentity("workload-1", active_token_keys),
        producer=ProducerIdentity(source_path, implementation),
        topology=TopologySpec(world_size),
        operators=operators,
        tensors=tensors,
        artifact=None,
    )


def _split_payloads(
    manifest: CaptureManifest,
    logical_by_name: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    payloads: dict[str, torch.Tensor] = {}
    for tensor_spec in manifest.tensors:
        logical = logical_by_name[tensor_spec.name]
        for shard in tensor_spec.shards:
            if tensor_spec.replicated:
                payloads[shard.payload_key] = logical.detach().clone()
            else:
                stop = shard.start + shard.length
                payloads[shard.payload_key] = logical[shard.start : stop].detach().clone()
    return payloads


def _write_capture(
    directory: Path,
    manifest: CaptureManifest,
    logical_by_name: Mapping[str, torch.Tensor],
) -> CaptureManifest:
    return write_capture_bundle(
        directory,
        manifest,
        _split_payloads(manifest, logical_by_name),
    )


def _rewrite_manifest(directory: Path, mutate: Any) -> None:
    manifest_path = directory / MANIFEST_FILENAME
    payload = read_strict_json(manifest_path)
    assert isinstance(payload, dict)
    mutate(payload)
    write_strict_json(manifest_path, payload)


def _rewrite_bundle(directory: Path, mutate: Any) -> None:
    bundle_path = directory / TENSOR_BUNDLE_FILENAME
    payload = torch.load(bundle_path, map_location="cpu", weights_only=True)
    mutate(payload)
    torch.save(payload, bundle_path)
    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    manifest_path = directory / MANIFEST_FILENAME
    manifest_payload = read_strict_json(manifest_path)
    manifest_payload["artifact"]["sha256"] = digest
    manifest_payload["artifact"]["size_bytes"] = bundle_path.stat().st_size
    write_strict_json(manifest_path, manifest_payload)


def test_strict_json_rejects_nan_and_duplicate_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        strict_json_dumps({"value": float("nan")})
    with pytest.raises(ValueError):
        strict_json_dumps({"value": float("inf")})
    with pytest.raises(CaptureArtifactError):
        strict_json_loads('{"a": NaN}')
    with pytest.raises(CaptureArtifactError):
        strict_json_loads('{"a": Infinity}')
    with pytest.raises(CaptureArtifactError):
        strict_json_loads('{"a": 1e999}')
    with pytest.raises(CaptureArtifactError):
        strict_json_loads('{"a": 1, "a": 2}')
    path = tmp_path / "strict.json"
    write_strict_json(path, {"b": 1, "a": 2})
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert list(json.loads(text)) == ["a", "b"]


def test_manifest_rejects_unknown_and_missing_keys(tmp_path: Path) -> None:
    manifest = _manifest()
    logical = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    sealed = _write_capture(tmp_path / "capture", manifest, {"t0": logical})
    assert sealed.artifact is not None

    unknown = read_strict_json(tmp_path / "capture" / MANIFEST_FILENAME)
    unknown["unexpected"] = True
    write_strict_json(tmp_path / "capture" / MANIFEST_FILENAME, unknown)
    with pytest.raises(ValueError):
        read_manifest(tmp_path / "capture" / MANIFEST_FILENAME)

    missing = read_strict_json(tmp_path / "capture" / MANIFEST_FILENAME)
    del missing["artifact"]
    write_strict_json(tmp_path / "capture" / MANIFEST_FILENAME, missing)
    with pytest.raises(ValueError):
        validate_capture_dir(tmp_path / "capture")

    nested_unknown = sealed.to_dict()
    nested_unknown["model"]["extra"] = 1
    with pytest.raises(CaptureSchemaError):
        CaptureManifest.from_dict(nested_unknown)

    nested_missing = sealed.to_dict()
    del nested_missing["model"]["revision"]
    with pytest.raises(CaptureSchemaError):
        CaptureManifest.from_dict(nested_missing)


def test_write_capture_bundle_round_trip(tmp_path: Path) -> None:
    manifest = _manifest()
    logical = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    directory = tmp_path / "capture"
    sealed = _write_capture(directory, manifest, {"t0": logical})

    assert (directory / MANIFEST_FILENAME).is_file()
    assert (directory / TENSOR_BUNDLE_FILENAME).is_file()
    bundle_bytes = (directory / TENSOR_BUNDLE_FILENAME).read_bytes()
    assert sealed.artifact is not None
    assert sealed.artifact.path == TENSOR_BUNDLE_FILENAME
    assert sealed.artifact.sha256 == hashlib.sha256(bundle_bytes).hexdigest()
    assert sealed.artifact.size_bytes == len(bundle_bytes)

    loaded = load_capture_dir(directory)
    assert loaded.manifest == sealed
    assert validate_capture_dir(directory) == sealed
    tensors = reconstruct_all_tensors(loaded)
    assert torch.equal(tensors["t0"], logical)
    assert strict_json_loads((directory / MANIFEST_FILENAME).read_text()) == sealed.to_dict()


def test_bundle_digest_and_size_tampering_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "capture"
    manifest = _manifest()
    logical = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    _write_capture(directory, manifest, {"t0": logical})

    valid_manifest = read_strict_json(directory / MANIFEST_FILENAME)
    wrong_digest = dict(valid_manifest)
    wrong_digest["artifact"] = {**valid_manifest["artifact"], "sha256": "1" * 64}
    write_strict_json(directory / MANIFEST_FILENAME, wrong_digest)
    with pytest.raises(CaptureArtifactError, match="sha256 mismatch"):
        validate_capture_dir(directory)

    wrong_size = dict(valid_manifest)
    wrong_size["artifact"] = {
        **valid_manifest["artifact"],
        "size_bytes": valid_manifest["artifact"]["size_bytes"] + 1,
    }
    write_strict_json(directory / MANIFEST_FILENAME, wrong_size)
    with pytest.raises(CaptureArtifactError, match="size mismatch"):
        validate_capture_dir(directory)

    write_strict_json(directory / MANIFEST_FILENAME, valid_manifest)
    with (directory / TENSOR_BUNDLE_FILENAME).open("ab") as handle:
        handle.write(b"\x00")
    with pytest.raises(CaptureArtifactError, match="size mismatch"):
        validate_capture_dir(directory)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda payload: payload.update({"schema_version": "bad"}), "schema_version"),
        (lambda payload: payload.update({"capture_id": "other"}), "capture_id"),
        (lambda payload: payload.update({"side": "train"}), "side"),
        (lambda payload: payload.update({"route_tag": "rl_kernel/rl_kernel"}), "route_tag"),
        (lambda payload: payload["origins"].update({"t0:r0": "other"}), "origin"),
        (lambda payload: payload.pop("origins"), "header keys"),
        (lambda payload: payload.update({"extra": 1}), "header keys"),
        (lambda payload: payload["tensors"].pop("t0:r0"), "origins keys"),
    ],
)
def test_bundle_header_and_origin_binding_rejected(
    tmp_path: Path,
    mutate: Any,
    match: str,
) -> None:
    directory = tmp_path / "capture"
    _write_capture(
        directory,
        _manifest(),
        {"t0": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
    )
    _rewrite_bundle(directory, mutate)
    with pytest.raises(CaptureArtifactError, match=match):
        validate_capture_dir(directory)


@pytest.mark.parametrize(
    ("train_impl", "rollout_impl", "expected"),
    [
        (Implementation.PRODUCTION, Implementation.PRODUCTION, RouteTag.PRODUCTION_PRODUCTION),
        (Implementation.PRODUCTION, Implementation.RL_KERNEL, RouteTag.PRODUCTION_RL_KERNEL),
        (Implementation.RL_KERNEL, Implementation.PRODUCTION, RouteTag.RL_KERNEL_PRODUCTION),
        (Implementation.RL_KERNEL, Implementation.RL_KERNEL, RouteTag.RL_KERNEL_RL_KERNEL),
    ],
)
def test_all_route_tags_use_train_rollout_truth_table(
    train_impl: Implementation,
    rollout_impl: Implementation,
    expected: RouteTag,
) -> None:
    assert route_tag_for(train_impl, rollout_impl) is expected
    assert RouteTag(f"{train_impl.value}/{rollout_impl.value}") is expected
    rollout_manifest = _manifest(
        side=CaptureSide.ROLLOUT,
        implementation=rollout_impl,
        route_tag=expected,
        source_path="/tmp/rollout.py",
    )
    train_manifest = _manifest(
        capture_id="train-capture",
        side=CaptureSide.TRAIN,
        implementation=train_impl,
        route_tag=expected,
        source_path="/tmp/train.py",
    )
    assert rollout_manifest.route_tag is expected
    assert train_manifest.route_tag is expected


def test_wrong_side_or_tag_producer_rejected() -> None:
    with pytest.raises(CaptureSchemaError):
        _manifest(
            side=CaptureSide.TRAIN,
            implementation=Implementation.RL_KERNEL,
            route_tag=RouteTag.PRODUCTION_RL_KERNEL,
        )
    with pytest.raises(CaptureSchemaError):
        _manifest(
            side=CaptureSide.ROLLOUT,
            implementation=Implementation.PRODUCTION,
            route_tag=RouteTag.PRODUCTION_RL_KERNEL,
        )
    with pytest.raises(CaptureSchemaError):
        _manifest(
            side=CaptureSide.TRAIN,
            implementation=Implementation.PRODUCTION,
            route_tag=RouteTag.RL_KERNEL_PRODUCTION,
        )
    with pytest.raises(CaptureSchemaError):
        _manifest(
            side=CaptureSide.ROLLOUT,
            implementation=Implementation.RL_KERNEL,
            route_tag=RouteTag.RL_KERNEL_PRODUCTION,
        )


def test_single_axis_shard_reconstruction(tmp_path: Path) -> None:
    manifest = _manifest(
        shape=(4, 3),
        world_size=2,
        active_token_keys=((0, 0), (0, 1), (0, 2), (0, 3)),
    )
    logical = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    directory = tmp_path / "capture"
    _write_capture(directory, manifest, {"t0": logical})
    loaded = load_capture_dir(directory)
    assert torch.equal(loaded.tensors["t0:r0"], logical[0:2])
    assert torch.equal(loaded.tensors["t0:r1"], logical[2:4])
    assert torch.equal(reconstruct_all_tensors(loaded)["t0"], logical)


def test_replicated_owner_rank_reconstruction(tmp_path: Path) -> None:
    replica = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    manifest = _manifest(
        shape=(2, 3),
        world_size=2,
        replicated=True,
        owner_rank=1,
    )
    directory = tmp_path / "capture"
    write_capture_bundle(
        directory,
        manifest,
        {"t0:r0": replica.clone(), "t0:r1": replica.clone()},
    )
    loaded = load_capture_dir(directory)
    reconstructed = reconstruct_all_tensors(loaded)["t0"]
    assert torch.equal(reconstructed, replica)

    manifest0 = _manifest(
        shape=(2, 3),
        world_size=2,
        replicated=True,
        owner_rank=None,
    )
    directory0 = tmp_path / "capture0"
    write_capture_bundle(
        directory0,
        manifest0,
        {"t0:r0": replica.clone(), "t0:r1": replica.clone()},
    )
    reconstructed0 = reconstruct_all_tensors(load_capture_dir(directory0))["t0"]
    assert torch.equal(reconstructed0, replica)


def test_replicated_diverging_non_owner_replica_rejected(tmp_path: Path) -> None:
    manifest = _manifest(
        shape=(2, 3),
        world_size=2,
        replicated=True,
        owner_rank=0,
    )
    owner = torch.zeros((2, 3), dtype=torch.float32)
    diverging = owner.clone()
    diverging[0, 0] = -0.0
    directory = tmp_path / "capture"
    write_capture_bundle(
        directory,
        manifest,
        {"t0:r0": owner, "t0:r1": diverging},
    )
    with pytest.raises(CaptureArtifactError, match="differs from owner rank"):
        validate_capture_dir(directory)


@pytest.mark.parametrize(
    ("world_size", "shape", "shards", "match"),
    [
        (
            2,
            (4, 3),
            (ShardSpec(rank=0, start=0, length=4, payload_key="p0"),),
            "shard ranks mismatch",
        ),
        (
            2,
            (4, 3),
            (
                ShardSpec(rank=0, start=0, length=2, payload_key="p0"),
                ShardSpec(rank=2, start=2, length=2, payload_key="p2"),
            ),
            "shard ranks mismatch",
        ),
        (
            2,
            (4, 3),
            (
                ShardSpec(rank=0, start=0, length=2, payload_key="p0"),
                ShardSpec(rank=0, start=2, length=2, payload_key="p1"),
            ),
            "duplicate shard ranks",
        ),
        (
            2,
            (4, 3),
            (
                ShardSpec(rank=0, start=0, length=3, payload_key="p0"),
                ShardSpec(rank=1, start=2, length=2, payload_key="p1"),
            ),
            "overlapping",
        ),
        (
            2,
            (4, 3),
            (
                ShardSpec(rank=0, start=0, length=1, payload_key="p0"),
                ShardSpec(rank=1, start=2, length=2, payload_key="p1"),
            ),
            "gap",
        ),
    ],
)
def test_invalid_shard_rank_partition_rejected(
    world_size: int,
    shape: tuple[int, ...],
    shards: tuple[ShardSpec, ...],
    match: str,
) -> None:
    with pytest.raises(CaptureSchemaError, match=match):
        _manifest(
            shape=shape,
            world_size=world_size,
            shards=shards,
            active_token_keys=((0, 0), (0, 1), (0, 2), (0, 3)),
        )


def test_bundle_shape_and_dtype_mismatches_rejected(tmp_path: Path) -> None:
    manifest = _manifest()
    logical = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    with pytest.raises(CaptureArtifactError, match="shape mismatch"):
        write_capture_bundle(
            tmp_path / "bad-shape",
            manifest,
            {"t0:r0": torch.zeros((3, 2), dtype=torch.float32)},
        )
    with pytest.raises(CaptureArtifactError, match="dtype mismatch"):
        write_capture_bundle(
            tmp_path / "bad-dtype",
            manifest,
            {"t0:r0": torch.zeros((2, 3), dtype=torch.float64)},
        )

    directory = tmp_path / "capture"
    _write_capture(directory, manifest, {"t0": logical})
    _rewrite_manifest(
        directory,
        lambda payload: payload["tensors"][0].update({"dtype": "float64"}),
    )
    with pytest.raises(CaptureArtifactError, match="dtype mismatch"):
        validate_capture_dir(directory)

    _rewrite_manifest(
        directory,
        lambda payload: payload["tensors"][0].update({"dtype": "float32", "shape": [2, 4]}),
    )
    with pytest.raises(CaptureArtifactError, match="shape mismatch"):
        validate_capture_dir(directory)


def test_unpadded_active_token_key_enforcement() -> None:
    with pytest.raises(CaptureSchemaError, match="unpadded"):
        _manifest(
            shape=(3, 3),
            active_token_keys=((0, 0), (0, 1)),
        )
    with pytest.raises(CaptureSchemaError, match="must not be empty"):
        WorkloadIdentity("workload-1", ())
    with pytest.raises(CaptureSchemaError, match="duplicate active token key"):
        WorkloadIdentity("workload-1", ((0, 0), (0, 0)))
    with pytest.raises(CaptureSchemaError):
        WorkloadIdentity("workload-1", ((-1, 0),))
    with pytest.raises(CaptureSchemaError, match="outside active token keys"):
        _manifest(
            shape=(2, 3),
            axis=Axis.LAYER,
            active_token_keys=((0, 0), (0, 1)),
            layer=None,
            token=2,
        )
    valid = _manifest(
        shape=(2, 3),
        axis=Axis.LAYER,
        active_token_keys=((0, 0), (0, 1)),
        layer=None,
        token=1,
    )
    assert valid.tensors[0].token == 1


@pytest.mark.parametrize(
    ("axis", "field_name"),
    [
        (Axis.LAYER, "layer"),
        (Axis.TOKEN, "token"),
        (Axis.EXPERT, "expert"),
        (Axis.SLOT, "slot"),
    ],
)
def test_static_coordinate_for_active_axis_rejected(axis: Axis, field_name: str) -> None:
    coordinates: dict[str, int | None] = {
        "layer": None,
        "token": None,
        "expert": None,
        "slot": None,
    }
    coordinates[field_name] = 0
    with pytest.raises(CaptureSchemaError, match=rf"tensor\.{field_name} must be null"):
        _manifest(axis=axis, **coordinates)


def test_anti_copy_guard_rejects_shared_identity_and_paths(tmp_path: Path) -> None:
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    same_id_rollout = tmp_path / "same-id-rollout"
    same_id_train = tmp_path / "same-id-train"
    _write_capture(same_id_rollout, _manifest(capture_id="same-id"), {"t0": tensor})
    _write_capture(
        same_id_train,
        _manifest(
            capture_id="same-id",
            side=CaptureSide.TRAIN,
            source_path="/tmp/other-source.py",
        ),
        {"t0": tensor},
    )
    report = anti_copy_report(
        load_capture_dir(same_id_rollout),
        load_capture_dir(same_id_train),
    )
    assert not report["ok"]
    assert any("identical capture_id" in error for error in report["errors"])
    assert compare_captures(same_id_rollout, same_id_train)["status"] == "invalid"

    same_source_rollout = tmp_path / "same-source-rollout"
    same_source_train = tmp_path / "same-source-train"
    _write_capture(
        same_source_rollout,
        _manifest(capture_id="rollout-source", source_path="/tmp/dir/../source.py"),
        {"t0": tensor},
    )
    _write_capture(
        same_source_train,
        _manifest(
            capture_id="train-source",
            side=CaptureSide.TRAIN,
            source_path="/tmp/source.py",
        ),
        {"t0": tensor},
    )
    report = anti_copy_report(
        load_capture_dir(same_source_rollout),
        load_capture_dir(same_source_train),
    )
    assert any("identical producer.source_path" in error for error in report["errors"])

    real_source = tmp_path / "real_source.py"
    real_source.write_text("print('x')\n", encoding="utf-8")
    symlink_source = tmp_path / "link_source.py"
    os.symlink(real_source, symlink_source)
    hardlink_source = tmp_path / "hard_source.py"
    os.link(real_source, hardlink_source)

    symlink_rollout = tmp_path / "symlink-rollout"
    symlink_train = tmp_path / "symlink-train"
    _write_capture(
        symlink_rollout,
        _manifest(capture_id="rollout-symlink", source_path=str(real_source)),
        {"t0": tensor},
    )
    _write_capture(
        symlink_train,
        _manifest(
            capture_id="train-symlink",
            side=CaptureSide.TRAIN,
            source_path=str(symlink_source),
        ),
        {"t0": tensor},
    )
    report = anti_copy_report(
        load_capture_dir(symlink_rollout),
        load_capture_dir(symlink_train),
    )
    assert any(
        "identical producer.source_path" in error or "os.path.samefile" in error
        for error in report["errors"]
    )

    hardlink_rollout = tmp_path / "hardlink-rollout"
    hardlink_train = tmp_path / "hardlink-train"
    _write_capture(
        hardlink_rollout,
        _manifest(capture_id="rollout-hardlink", source_path=str(real_source)),
        {"t0": tensor},
    )
    _write_capture(
        hardlink_train,
        _manifest(
            capture_id="train-hardlink",
            side=CaptureSide.TRAIN,
            source_path=str(hardlink_source),
        ),
        {"t0": tensor},
    )
    report = anti_copy_report(
        load_capture_dir(hardlink_rollout),
        load_capture_dir(hardlink_train),
    )
    assert any("os.path.samefile" in error for error in report["errors"])

    symlink_directory = tmp_path / "rollout-link"
    os.symlink(same_id_rollout, symlink_directory)
    loaded_rollout = load_capture_dir(same_id_rollout)
    loaded_symlink = load_capture_dir(symlink_directory)
    errors = anti_copy_errors(loaded_rollout, loaded_symlink)
    assert any("same capture directory" in error for error in errors)

    copied_rollout = tmp_path / "copied-rollout"
    copied_train = tmp_path / "copied-train"
    copied_manifest = _manifest(capture_id="copied-id")
    sealed = _write_capture(copied_rollout, copied_manifest, {"t0": tensor})
    assert sealed.artifact is not None
    copied_train.mkdir()
    (copied_train / TENSOR_BUNDLE_FILENAME).write_bytes(
        (copied_rollout / TENSOR_BUNDLE_FILENAME).read_bytes()
    )
    train_manifest = _manifest(
        capture_id="copied-id",
        side=CaptureSide.ROLLOUT,
        source_path="/tmp/copied-source.py",
    )
    copied_art = ArtifactRef(
        path=TENSOR_BUNDLE_FILENAME,
        sha256=sealed.artifact.sha256,
        size_bytes=sealed.artifact.size_bytes,
    )
    write_strict_json(
        copied_train / MANIFEST_FILENAME,
        {**train_manifest.to_dict(), "artifact": copied_art.to_dict()},
    )
    copied_errors = anti_copy_errors(
        load_capture_dir(copied_rollout),
        load_capture_dir(copied_train),
    )
    assert any("byte-identical tensors.pt artifact" in error for error in copied_errors)

    independent_rollout = tmp_path / "independent-rollout"
    independent_train = tmp_path / "independent-train"
    _write_capture(independent_rollout, _manifest(capture_id="independent-r"), {"t0": tensor})
    _write_capture(
        independent_train,
        _manifest(
            capture_id="independent-t",
            side=CaptureSide.TRAIN,
            source_path="/tmp/independent-train.py",
        ),
        {"t0": tensor},
    )
    independent = compare_captures(independent_rollout, independent_train)
    assert independent["status"] == "pass"
    assert independent["anti_copy"]["ok"] is True


@pytest.mark.parametrize(
    "value",
    (
        "gdn_recurrent_state",
        "gdn_conv_state",
        "kv_cache",
        "moe_router",
        "moe_expert",
        "moe_combine",
        "policy_logprob",
        "intermediate",
        "logits",
    ),
)
def test_state_kind_hybrid_values(value: str) -> None:
    assert StateKind(value).value == value


def test_fallback_metadata_consistency() -> None:
    from dataclasses import replace

    valid = _manifest(fallback=True, fallback_reason="declared cpu fallback")
    valid = replace(
        valid,
        artifact=ArtifactRef(path=TENSOR_BUNDLE_FILENAME, sha256="a" * 64, size_bytes=1),
    )
    assert valid.operators[0].fallback is True
    assert valid.operators[0].fallback_reason == "declared cpu fallback"
    round_trip = CaptureManifest.from_dict(valid.to_dict())
    assert round_trip.operators[0].fallback is True
    assert round_trip.operators[0].fallback_reason == "declared cpu fallback"
    with pytest.raises(CaptureSchemaError):
        _manifest(fallback=True, fallback_reason=None)
    with pytest.raises(CaptureSchemaError):
        _manifest(fallback=True, fallback_reason="")
    with pytest.raises(CaptureSchemaError):
        _manifest(fallback=False, fallback_reason="stale reason")
