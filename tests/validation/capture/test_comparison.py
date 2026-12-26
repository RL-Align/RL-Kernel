# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_comparison_roles
from rl_engine.runtime.plan import Implementation
from rl_engine.runtime.semantic_registry import OperatorInstanceProvenance
from rl_engine.validation.capture import (
    CAPTURE_MANIFEST_SCHEMA_VERSION,
    CAPTURE_REPORT_KIND,
    SYNTHETIC_DISCLAIMER,
    Axis,
    CaptureManifest,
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
    compare_captures,
    raw_bit_mismatch_mask,
    raw_bit_view,
    write_capture_bundle,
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


def _spec(
    name: str,
    *,
    dtype: str = "float32",
    shape: tuple[int, ...] = (2, 2),
    axis: Axis = Axis.TOKEN,
    state_kind: StateKind = StateKind.ACTIVATION,
    world_size: int = 1,
    shards: tuple[ShardSpec, ...] | None = None,
    replicated: bool = False,
    owner_rank: int | None = None,
    layer: int | None = 0,
    token: int | None = None,
    expert: int | None = None,
    slot: int | None = 1,
    operator: str = "op0",
) -> TensorSpec:
    if shards is None:
        if replicated:
            shards = tuple(
                ShardSpec(
                    rank=rank,
                    start=0,
                    length=shape[0],
                    payload_key=f"{name}:r{rank}",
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
                    payload_key=f"{name}:r{rank}",
                )
                for rank in range(world_size)
            )
    return TensorSpec(
        name=name,
        operator=operator,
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
    )


def _manifest(
    *,
    capture_id: str = "rollout-capture",
    side: CaptureSide = CaptureSide.ROLLOUT,
    source_path: str = "/tmp/rollout-source.py",
    route_tag: RouteTag = RouteTag.PRODUCTION_PRODUCTION,
    dtype: str = "float32",
    shape: tuple[int, ...] = (2, 2),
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
    fallback: bool = False,
    fallback_reason: str | None = None,
    tensors: tuple[TensorSpec, ...] | None = None,
    operators: tuple[OperatorProvenance, ...] | None = None,
) -> CaptureManifest:
    if tensors is None:
        tensors = (
            _spec(
                tensor_name,
                dtype=dtype,
                shape=shape,
                axis=axis,
                state_kind=state_kind,
                world_size=world_size,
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
        operators = (_operator(fallback=fallback, fallback_reason=fallback_reason),)
    return CaptureManifest(
        schema_version=CAPTURE_MANIFEST_SCHEMA_VERSION,
        capture_id=capture_id,
        side=side,
        route_tag=route_tag,
        model=ModelIdentity("synthetic-model", "rev-1", "float32"),
        workload=WorkloadIdentity("workload-1", active_token_keys),
        producer=ProducerIdentity(source_path, Implementation.PRODUCTION),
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
) -> None:
    write_capture_bundle(directory, manifest, _split_payloads(manifest, logical_by_name))


def _pair(
    tmp_path: Path,
    rollout_manifest: CaptureManifest,
    train_manifest: CaptureManifest,
    rollout_tensors: Mapping[str, torch.Tensor],
    train_tensors: Mapping[str, torch.Tensor],
) -> dict:
    rollout_dir = tmp_path / "rollout"
    train_dir = tmp_path / "train"
    _write_capture(rollout_dir, rollout_manifest, rollout_tensors)
    _write_capture(train_dir, train_manifest, train_tensors)
    return compare_captures(rollout_dir, train_dir)


def _train_manifest(**kwargs: object) -> CaptureManifest:
    defaults: dict[str, object] = {
        "capture_id": "train-capture",
        "side": CaptureSide.TRAIN,
        "source_path": "/tmp/train-source.py",
    }
    defaults.update(kwargs)
    return _manifest(**defaults)


@pytest.mark.parametrize(
    ("tensor", "expected_dtype"),
    [
        (torch.tensor([1.0, -2.5], dtype=torch.bfloat16), torch.int16),
        (torch.tensor([1.0, -2.5], dtype=torch.float16), torch.int16),
        (torch.tensor([1.0, -2.5], dtype=torch.float32), torch.int32),
        (torch.tensor([1.0, -2.5], dtype=torch.float64), torch.int64),
        (torch.tensor([-3, 0, 5], dtype=torch.int8), torch.int8),
        (torch.tensor([-30, 0, 50], dtype=torch.int16), torch.int16),
        (torch.tensor([-1, 0, 123456], dtype=torch.int32), torch.int32),
        (torch.tensor([-1, 0, 1234567890123], dtype=torch.int64), torch.int64),
        (torch.tensor([True, False, True], dtype=torch.bool), torch.bool),
    ],
)
def test_raw_bit_view_supported_dtypes(tensor: torch.Tensor, expected_dtype: torch.dtype) -> None:
    view = raw_bit_view(tensor)
    assert view.dtype is expected_dtype
    assert view.shape == (tensor.numel(),)
    assert view.is_contiguous()
    assert view.device.type == "cpu"
    expected = tensor.detach().cpu().contiguous().reshape(-1)
    if view.dtype != tensor.dtype:
        expected = expected.view(expected_dtype)
    assert torch.equal(view, expected)


def test_raw_bit_view_scalar_and_odd_unaligned_shapes() -> None:
    negative_zero = torch.tensor(-0.0, dtype=torch.float32)
    positive_zero = torch.tensor(0.0, dtype=torch.float32)
    scalar_view = raw_bit_view(negative_zero)
    assert scalar_view.shape == (1,)
    assert int(scalar_view.item()) == -2147483648
    scalar_mask = raw_bit_mismatch_mask(negative_zero, positive_zero)
    assert scalar_mask.shape == ()
    assert bool(scalar_mask.item())
    assert not bool(raw_bit_mismatch_mask(negative_zero, negative_zero.clone()).item())

    odd = torch.arange(3 * 5 * 7, dtype=torch.float32).reshape(3, 5, 7).transpose(0, 2)
    odd_view = raw_bit_view(odd)
    assert odd_view.shape == (3 * 5 * 7,)
    expected = odd.detach().cpu().contiguous().reshape(-1).view(torch.int32)
    assert torch.equal(odd_view, expected)
    mask = raw_bit_mismatch_mask(odd, odd.clone())
    assert mask.shape == odd.shape
    assert not bool(mask.any().item())


def test_raw_bit_rejects_unsupported_dtype_sparse_complex_and_quantized() -> None:
    sparse = torch.sparse_coo_tensor(
        torch.tensor([[0], [1]]),
        torch.tensor([1.0]),
        (2, 2),
    )
    with pytest.raises(ValueError):
        raw_bit_view(sparse)
    with pytest.raises(ValueError):
        raw_bit_view(torch.tensor([1.0 + 2.0j], dtype=torch.complex64))
    quantized = torch.quantize_per_tensor(
        torch.tensor([1.0, 2.0], dtype=torch.float32),
        scale=0.1,
        zero_point=0,
        dtype=torch.quint8,
    )
    with pytest.raises(ValueError):
        raw_bit_view(quantized)
    float8 = getattr(torch, "float8_e4m3fn", None)
    if float8 is not None:
        with pytest.raises(ValueError):
            raw_bit_view(torch.zeros((2,), dtype=float8))

    with pytest.raises(ValueError):
        raw_bit_mismatch_mask(
            torch.tensor([1.0], dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float64),
        )
    with pytest.raises(ValueError):
        raw_bit_mismatch_mask(
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        )


def test_raw_bit_mismatch_mask_distinguishes_nan_payloads() -> None:
    nan_one = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    nan_two = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    assert bool(torch.isnan(nan_one).item())
    assert bool(raw_bit_mismatch_mask(nan_one, nan_two).item())
    assert not bool(raw_bit_mismatch_mask(nan_one, nan_one.clone()).item())
    assert int(raw_bit_view(nan_one).item()) == 0x7FC00001


def test_high_level_negative_zero_mismatch(tmp_path: Path) -> None:
    rollout_manifest = _manifest()
    rollout_tensor = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float32)
    train_tensor = rollout_tensor.clone()
    train_tensor[0, 0] = -0.0
    report = _pair(
        tmp_path,
        rollout_manifest,
        _train_manifest(),
        {"t0": rollout_tensor},
        {"t0": train_tensor},
    )
    assert report["status"] == "mismatch"
    assert report["passed"] is False
    assert report["locator"] is not None
    assert report["locator"]["token"] == 0
    assert report["locator"]["slot"] == 1
    assert report["locator"]["rank_rollout"] == 0
    assert report["locator"]["rank_train"] == 0
    assert report["locator"]["tensor_name"] == "t0"
    assert report["locator"]["remaining_axis_coords"] == [0]
    assert report["locator"]["flat_index"] == 0
    assert report["token_key"] == [0, 0]
    assert report["logical_index"] == 0
    assert report["lhs_bits"] == "0x80000000"
    assert report["rhs_bits"] == "0x00000000"
    assert report["lhs_dtype"] == "float32"
    assert report["rhs_dtype"] == "float32"
    assert report["disclaimer"] == SYNTHETIC_DISCLAIMER


@pytest.mark.parametrize(
    ("dtype_name", "torch_dtype"),
    [
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
    ],
)
def test_high_level_bf16_fp16_one_ulp_negative_bits(
    tmp_path: Path,
    dtype_name: str,
    torch_dtype: torch.dtype,
) -> None:
    rollout_tensor = torch.ones((2, 2), dtype=torch_dtype)
    train_tensor = rollout_tensor.clone()
    rollout_tensor.view(torch.int16)[0, 0] = -32767  # 0x8001
    train_tensor.view(torch.int16)[0, 0] = -32768  # 0x8000 (-0.0)
    report = _pair(
        tmp_path,
        _manifest(dtype=dtype_name),
        _train_manifest(dtype=dtype_name),
        {"t0": rollout_tensor},
        {"t0": train_tensor},
    )
    assert report["status"] == "mismatch"
    assert report["passed"] is False
    assert report["mismatch_count"] == 1
    assert report["locator"]["flat_index"] == 0
    assert report["lhs_bits"] == "0x8000"
    assert report["rhs_bits"] == "0x8001"
    assert report["lhs_dtype"] == dtype_name
    assert report["rhs_dtype"] == dtype_name


def test_high_level_rejects_nan_and_inf_including_equal_nan_bits(tmp_path: Path) -> None:
    nan_tensor = torch.tensor([[0x7FC00001, 1.0], [2.0, 3.0]], dtype=torch.int32).view(
        torch.float32
    )
    report = _pair(
        tmp_path / "equal-nan",
        _manifest(),
        _train_manifest(),
        {"t0": nan_tensor},
        {"t0": nan_tensor.clone()},
    )
    assert report["status"] == "invalid"
    assert report["passed"] is False
    assert any("non-finite" in error for error in report["artifact_errors"])

    finite = torch.ones((2, 2), dtype=torch.float32)
    infinite = finite.clone()
    infinite[1, 1] = float("inf")
    report = _pair(
        tmp_path / "inf",
        _manifest(),
        _train_manifest(),
        {"t0": finite},
        {"t0": infinite},
    )
    assert report["status"] == "invalid"
    assert any("non-finite" in error for error in report["artifact_errors"])


def test_high_level_rejects_mixed_dtype_without_casting(tmp_path: Path) -> None:
    report = _pair(
        tmp_path,
        _manifest(dtype="float32"),
        _train_manifest(dtype="float64"),
        {"t0": torch.ones((2, 2), dtype=torch.float32)},
        {"t0": torch.ones((2, 2), dtype=torch.float64)},
    )
    assert report["status"] == "invalid"
    assert report["passed"] is False
    assert any("dtype mismatch" in error for error in report["artifact_errors"])
    assert report["locator"] is None


def test_high_level_rejects_shape_axis_and_state_kind_mismatches(tmp_path: Path) -> None:
    report = _pair(
        tmp_path / "shape",
        _manifest(shape=(2, 2)),
        _train_manifest(shape=(2, 3)),
        {"t0": torch.ones((2, 2), dtype=torch.float32)},
        {"t0": torch.ones((2, 3), dtype=torch.float32)},
    )
    assert report["status"] == "invalid"
    assert any("shape mismatch" in error for error in report["artifact_errors"])

    report = _pair(
        tmp_path / "axis",
        _manifest(shape=(2, 2), axis=Axis.TOKEN),
        _train_manifest(shape=(2, 2), axis=Axis.LAYER, layer=None),
        {"t0": torch.ones((2, 2), dtype=torch.float32)},
        {"t0": torch.ones((2, 2), dtype=torch.float32)},
    )
    assert report["status"] == "invalid"
    assert any("axis mismatch" in error for error in report["artifact_errors"])

    report = _pair(
        tmp_path / "state-kind",
        _manifest(state_kind=StateKind.ACTIVATION),
        _train_manifest(state_kind=StateKind.WEIGHT),
        {"t0": torch.ones((2, 2), dtype=torch.float32)},
        {"t0": torch.ones((2, 2), dtype=torch.float32)},
    )
    assert report["status"] == "invalid"
    assert any("state_kind mismatch" in error for error in report["artifact_errors"])


@pytest.mark.parametrize(
    ("field_name", "rollout_kwargs", "train_kwargs"),
    [
        ("layer", {"layer": 0}, {"layer": 1}),
        (
            "token",
            {"axis": Axis.LAYER, "layer": None, "token": 0},
            {"axis": Axis.LAYER, "layer": None, "token": 1},
        ),
        ("expert", {"expert": 0}, {"expert": 1}),
        ("slot", {"slot": 0}, {"slot": 1}),
    ],
)
def test_high_level_rejects_cross_side_static_coordinate_mismatch(
    tmp_path: Path,
    field_name: str,
    rollout_kwargs: dict[str, object],
    train_kwargs: dict[str, object],
) -> None:
    tensor = torch.ones((2, 2), dtype=torch.float32)
    report = _pair(
        tmp_path,
        _manifest(**rollout_kwargs),
        _train_manifest(**train_kwargs),
        {"t0": tensor},
        {"t0": tensor.clone()},
    )
    assert report["status"] == "invalid"
    assert report["passed"] is False
    expected_error = (
        f"{field_name} mismatch for tensor 't0': "
        f"rollout={rollout_kwargs[field_name]!r}, train={train_kwargs[field_name]!r}"
    )
    assert expected_error in report["artifact_errors"]
    assert report["locator"] is None


def test_high_level_rejects_unsupported_float8_payload(tmp_path: Path) -> None:
    float8 = getattr(torch, "float8_e4m3fn", None)
    if float8 is None:
        return
    report = _pair(
        tmp_path,
        _manifest(dtype="float8_e4m3fn"),
        _train_manifest(dtype="float8_e4m3fn"),
        {"t0": torch.zeros((2, 2), dtype=float8)},
        {"t0": torch.zeros((2, 2), dtype=float8)},
    )
    assert report["status"] == "invalid"
    assert any("unsupported dtype" in error for error in report["artifact_errors"])


def test_first_mismatch_tie_break_across_named_axes(tmp_path: Path) -> None:
    active_keys = ((10, 3), (20, 5))
    for axis in (Axis.LAYER, Axis.TOKEN, Axis.EXPERT, Axis.SLOT):
        static_layer = None if axis is Axis.LAYER else 0
        static_slot = None if axis is Axis.SLOT else 1
        z_spec = _spec(
            f"z_{axis.value}",
            shape=(2, 1),
            axis=axis,
            layer=static_layer,
            slot=static_slot,
        )
        a_spec = _spec(
            f"a_{axis.value}",
            shape=(2, 1),
            axis=axis,
            layer=static_layer,
            slot=static_slot,
        )
        rollout_z = torch.ones((2, 1), dtype=torch.float32)
        train_z = rollout_z.clone()
        train_z[0, 0] = 2.0
        rollout_a = torch.ones((2, 1), dtype=torch.float32)
        train_a = rollout_a.clone()
        train_a[1, 0] = 2.0
        report = _pair(
            tmp_path / axis.value,
            _manifest(tensors=(z_spec, a_spec), active_token_keys=active_keys),
            _train_manifest(tensors=(z_spec, a_spec), active_token_keys=active_keys),
            {"z_" + axis.value: rollout_z, "a_" + axis.value: rollout_a},
            {"z_" + axis.value: train_z, "a_" + axis.value: train_a},
        )
        assert report["status"] == "mismatch"
        assert report["locator"]["tensor_name"] == f"z_{axis.value}"
        assert report["locator"][axis.value] == 0
        if axis is Axis.TOKEN:
            assert report["token_key"] == [10, 3]


def test_first_mismatch_tie_break_across_ranks(tmp_path: Path) -> None:
    active_keys = ((0, 0), (0, 1))
    z_spec = _spec(
        "z_rank0",
        shape=(2, 1),
        axis=Axis.TOKEN,
        slot=2,
        world_size=2,
        shards=(
            ShardSpec(rank=0, start=0, length=1, payload_key="z:r0"),
            ShardSpec(rank=1, start=1, length=1, payload_key="z:r1"),
        ),
    )
    a_spec = _spec(
        "a_rank1",
        shape=(2, 1),
        axis=Axis.TOKEN,
        slot=2,
        world_size=2,
        shards=(
            ShardSpec(rank=1, start=0, length=1, payload_key="a:r1"),
            ShardSpec(rank=0, start=1, length=1, payload_key="a:r0"),
        ),
    )
    rollout_z = torch.ones((2, 1), dtype=torch.float32)
    train_z = rollout_z.clone()
    train_z[0, 0] = 5.0
    rollout_a = torch.ones((2, 1), dtype=torch.float32)
    train_a = rollout_a.clone()
    train_a[0, 0] = 7.0
    report = _pair(
        tmp_path,
        _manifest(
            tensors=(z_spec, a_spec),
            active_token_keys=active_keys,
            world_size=2,
        ),
        _train_manifest(
            tensors=(z_spec, a_spec),
            active_token_keys=active_keys,
            world_size=2,
        ),
        {"z_rank0": rollout_z, "a_rank1": rollout_a},
        {"z_rank0": train_z, "a_rank1": train_a},
    )
    assert report["status"] == "mismatch"
    assert report["locator"]["tensor_name"] == "z_rank0"
    assert report["locator"]["rank_rollout"] == 0
    assert report["locator"]["rank_train"] == 0


def test_first_mismatch_tie_break_remaining_coords_and_flat_index(tmp_path: Path) -> None:
    spec = _spec("inner", shape=(2, 2), axis=Axis.TOKEN, slot=1)
    rollout = torch.ones((2, 2), dtype=torch.float32)
    train = rollout.clone()
    train[0, 1] = 2.0
    train[0, 0] = 3.0
    report = _pair(
        tmp_path,
        _manifest(tensors=(spec,)),
        _train_manifest(tensors=(spec,)),
        {"inner": rollout},
        {"inner": train},
    )
    assert report["status"] == "mismatch"
    assert report["locator"]["remaining_axis_coords"] == [0]
    assert report["locator"]["flat_index"] == 0
    assert report["mismatch_count"] == 2


@pytest.mark.parametrize(
    ("post_backbone_name", "state_kind"),
    [
        ("logits", StateKind.LOGITS),
        ("policy_logprob", StateKind.POLICY_LOGPROB),
    ],
)
def test_first_mismatch_concrete_layer_sorts_before_missing_layer(
    tmp_path: Path,
    post_backbone_name: str,
    state_kind: StateKind,
) -> None:
    layer0_spec = _spec(
        "layer0_activation",
        shape=(2, 2),
        axis=Axis.TOKEN,
        layer=0,
        slot=None,
    )
    post_backbone_spec = _spec(
        post_backbone_name,
        shape=(2, 2),
        axis=Axis.TOKEN,
        state_kind=state_kind,
        layer=None,
        slot=None,
    )
    rollout_layer0 = torch.ones((2, 2), dtype=torch.float32)
    train_layer0 = rollout_layer0.clone()
    train_layer0[1, 1] = 2.0
    rollout_post = torch.ones((2, 2), dtype=torch.float32)
    train_post = rollout_post.clone()
    train_post[0, 0] = 3.0
    report = _pair(
        tmp_path / "both",
        _manifest(tensors=(layer0_spec, post_backbone_spec)),
        _train_manifest(tensors=(layer0_spec, post_backbone_spec)),
        {"layer0_activation": rollout_layer0, post_backbone_name: rollout_post},
        {"layer0_activation": train_layer0, post_backbone_name: train_post},
    )
    assert report["status"] == "mismatch"
    assert report["mismatch_count"] == 2
    assert report["locator"]["tensor_name"] == "layer0_activation"
    assert report["locator"]["layer"] == 0
    assert report["locator"]["slot"] is None

    report = _pair(
        tmp_path / "post-only",
        _manifest(tensors=(layer0_spec, post_backbone_spec)),
        _train_manifest(tensors=(layer0_spec, post_backbone_spec)),
        {"layer0_activation": rollout_layer0, post_backbone_name: rollout_post},
        {"layer0_activation": rollout_layer0.clone(), post_backbone_name: train_post},
    )
    assert report["status"] == "mismatch"
    assert report["locator"]["tensor_name"] == post_backbone_name
    assert report["locator"]["layer"] is None
    assert report["locator"]["token"] == 0
    assert report["locator"]["expert"] is None
    assert report["locator"]["slot"] is None


def test_declared_fallback_visible_and_comparison_roles_populated(tmp_path: Path) -> None:
    rollout_ops = (
        _operator(
            fallback=True,
            fallback_reason="declared cpu reference fallback",
        ),
    )
    train_ops = (_operator(),)
    rollout_tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    train_tensor = rollout_tensor.clone()
    train_tensor[1, 1] = 9.0
    report = _pair(
        tmp_path,
        _manifest(operators=rollout_ops),
        _train_manifest(operators=train_ops),
        {"t0": rollout_tensor},
        {"t0": train_tensor},
    )
    assert report["status"] == "mismatch"
    assert report["rollout_provenance"]["fallback"] is True
    assert report["rollout_provenance"]["fallback_reason"] == "declared cpu reference fallback"
    assert report["rollout_provenance"]["semantic_op"] == "linear"
    assert report["train_provenance"]["fallback"] is False
    assert report["train_provenance"]["fallback_reason"] is None
    expected_roles = resolve_comparison_roles(load_contract(), CAPTURE_REPORT_KIND)
    assert expected_roles.report_kind == "train_infer_logprob_parity"
    assert expected_roles.comparison_lhs_role == "training_style_teacher_forcing"
    assert expected_roles.comparison_rhs_role == "inference_style_rollout_decode"
    assert report["comparison_roles"] == expected_roles.to_dict()
    assert report["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert report["route_tag"] == "production/production"
    assert report["model"] == {
        "model_name": "synthetic-model",
        "revision": "rev-1",
        "dtype": "float32",
    }
    assert report["workload_id"] == "workload-1"
    assert report["rollout"] == {
        "capture_id": "rollout-capture",
        "side": "rollout",
        "implementation": "production",
    }
    assert report["train"] == {
        "capture_id": "train-capture",
        "side": "train",
        "implementation": "production",
    }
    assert report["tensors"] == [
        {
            "name": "t0",
            "state_kind": "activation",
            "dtype": "float32",
            "shape": [2, 2],
            "passed": False,
            "mismatch_count": 1,
        }
    ]


def test_independent_bitwise_equal_captures_pass(tmp_path: Path) -> None:
    tensor = torch.tensor([[1.0, -2.0], [3.5, 4.25]], dtype=torch.float32)
    report = _pair(
        tmp_path,
        _manifest(),
        _train_manifest(),
        {"t0": tensor},
        {"t0": tensor.clone()},
    )
    assert report["status"] == "pass"
    assert report["passed"] is True
    assert report["mismatch_count"] == 0
    assert report["locator"] is None
    assert report["token_key"] is None
    assert report["lhs_bits"] is None
    assert report["rhs_bits"] is None
    assert report["anti_copy"]["ok"] is True
    assert report["identity_errors"] == []
    assert report["artifact_errors"] == []
    assert (
        report["comparison_roles"]
        == resolve_comparison_roles(load_contract(), CAPTURE_REPORT_KIND).to_dict()
    )
    assert report["disclaimer"] == SYNTHETIC_DISCLAIMER
    assert report["route_tag"] == "production/production"
    assert report["model"] == {
        "model_name": "synthetic-model",
        "revision": "rev-1",
        "dtype": "float32",
    }
    assert report["workload_id"] == "workload-1"
    assert report["rollout"] == {
        "capture_id": "rollout-capture",
        "side": "rollout",
        "implementation": "production",
    }
    assert report["train"] == {
        "capture_id": "train-capture",
        "side": "train",
        "implementation": "production",
    }
    assert report["tensors"] == [
        {
            "name": "t0",
            "state_kind": "activation",
            "dtype": "float32",
            "shape": [2, 2],
            "passed": True,
            "mismatch_count": 0,
        }
    ]
