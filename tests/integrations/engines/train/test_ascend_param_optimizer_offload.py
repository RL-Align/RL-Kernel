# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from rl_engine.integrations.common.weights import (
    LocalTensorCopyBridge,
    WeightLayout,
    WeightUpdateManifest,
)
from rl_engine.integrations.engines.train import (
    DeviceRuntimeAdapter,
    DeviceSpec,
    EngineShardingStrategy,
    OffloadAccountingRecord,
    OffloadConfigError,
    OffloadIntegrityError,
    OffloadQuarantineError,
    OffloadScope,
    OffloadStateError,
    ShardingOffloadConfig,
    StateResidency,
    TrainStateOffloadController,
    build_deepspeed_offload_controller,
    build_fsdp_offload_controller,
)
from rl_engine.integrations.engines.train.megatron import (
    MegatronIntegration,
    create_megatron_offload_controller,
    sharding_offload_config_from_megatron,
)
from rl_engine.runtime.plan import IntegrationPlan


def _npu_available() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None or not callable(getattr(npu, "is_available", None)):
        return False
    try:
        return bool(npu.is_available())
    except Exception:
        return False


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    snap = tensor.detach().cpu()
    nbytes = int(snap.numel() * snap.element_size())
    if nbytes == 0:
        return b""
    if not snap.is_contiguous():
        snap = snap.contiguous()
    start = int(snap.storage_offset()) * int(snap.element_size())
    raw = torch.empty(0, dtype=torch.uint8).set_(snap.untyped_storage(), start, (nbytes,), (1,))
    return raw.numpy().tobytes()


class _TinyMLP(torch.nn.Module):
    def __init__(self, hidden_dim: int = 16, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(hidden_dim, hidden_dim * 2, bias=True, dtype=dtype)
        self.fc2 = torch.nn.Linear(hidden_dim * 2, hidden_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _seed_adamw(model: torch.nn.Module, dim: int = 8) -> torch.optim.AdamW:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model(torch.randn(2, dim)).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return opt


def _make_mock_npu_runtime(
    events: list[tuple[str, Any]],
    *,
    initial_mem_bytes: int = 16 * 1024 * 1024,
    fail_on_h2d_index: int | None = None,
) -> DeviceRuntimeAdapter:
    state = {"mem": initial_mem_bytes, "max_mem": initial_mem_bytes, "h2d_calls": 0}

    def transfer(
        tensor: torch.Tensor, target_device: DeviceSpec, *, pin_memory: bool = False
    ) -> torch.Tensor:
        nbytes = int(tensor.numel() * tensor.element_size())
        if target_device.type == "cpu":
            events.append(("transfer_d2h", str(target_device), pin_memory, nbytes))
            state["mem"] = max(0, state["mem"] - nbytes)
            return tensor.detach().to(device="cpu", copy=True)
        idx = state["h2d_calls"]
        state["h2d_calls"] += 1
        events.append(("transfer_h2d", str(target_device), idx, nbytes))
        if fail_on_h2d_index is not None and idx == fail_on_h2d_index:
            raise RuntimeError(f"simulated NPU OOM on H2D tensor #{idx}")
        state["mem"] += nbytes
        state["max_mem"] = max(state["max_mem"], state["mem"])
        return tensor.detach().to(device="cpu", copy=True)

    return DeviceRuntimeAdapter(
        synchronize=lambda d: events.append(("synchronize", str(d))),
        empty_cache=lambda d: events.append(("empty_cache", str(d))),
        memory_allocated=lambda _d: int(state["mem"]),
        max_memory_allocated=lambda _d: int(state["max_mem"]),
        transfer_tensor=transfer,
        hardware_executed=False,
        virtual_device_emulation=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [
        {"rank": True}, {"world_size": True}, {"data_parallel_size": True},
        {"tensor_parallel_size": False}, {"rank": -1}, {"rank": 2, "world_size": 2},
        {"world_size": 3, "data_parallel_size": 2, "tensor_parallel_size": 1},
        {"strategy": "custom_rl_kernel_zero"}, {"strategy": 3}, {"scope": "activations_only"},
        {"device": "meta"}, {"device": ""}, {"device": "cpu:0"}, {"host_device": "npu:0"},
        {"host_device": "cuda:0"}, {"host_device": "cpu:0"}, {"pipeline_model_parallel_size": True},
        {"pipeline_model_parallel_size": 0}, {"pin_memory": 1},
        {"verify_checksum_on_restore": "yes"},
        {"device": "cpu", "scope": OffloadScope.OPTIMIZER_ONLY, "pin_memory": True},
        {"device": "npu:0", "scope": OffloadScope.NONE, "pin_memory": True},
    ],
)
def test_sharding_offload_config_rejects_invalid_fields_fail_closed(kwargs: dict[str, Any]) -> None:
    with pytest.raises(OffloadConfigError):
        ShardingOffloadConfig(**kwargs)


@pytest.mark.unit
def test_config_provenance_and_engine_adapter_wiring() -> None:
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER,
        rank=1, world_size=8, data_parallel_size=4, tensor_parallel_size=2,
        device="npu:1", pin_memory=True, verify_checksum_on_restore=True,
    )
    prov = cfg.provenance
    assert prov["delegated_to_engine"] is True
    assert prov["custom_sharding_engine"] is False
    assert prov["engine_family"] == "megatron"
    assert "DistributedOptimizer" in prov["engine_mechanism"]
    assert cfg.to_dict()["provenance"] == prov

    model = _TinyMLP(8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    megatron_cfg = SimpleNamespace(
        use_distributed_optimizer=True, tensor_model_parallel_size=2, data_parallel_size=2
    )
    derived = sharding_offload_config_from_megatron(
        megatron_cfg, scope=OffloadScope.OPTIMIZER_ONLY, rank=0, world_size=4, device="npu:0",
        pin_memory=True,
    )
    assert derived.strategy is EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER
    assert (derived.tensor_parallel_size, derived.data_parallel_size) == (2, 2)

    hook_log: list[str] = []
    optimizer.offload_optimizer_states = lambda: hook_log.append("offload")  # type: ignore[attr-defined]
    optimizer.reload_optimizer_states = lambda: hook_log.append("reload")  # type: ignore[attr-defined]
    ctrl = create_megatron_offload_controller(
        model, megatron_config=megatron_cfg, optimizer=optimizer,
        scope=OffloadScope.OPTIMIZER_ONLY, rank=0, world_size=4, device="cpu",
    )
    integration = MegatronIntegration(IntegrationPlan.from_case_ids(), rl_kernel_operators={})
    assert integration.attach_offload_controller(ctrl) is ctrl
    ctrl.offload_optimizer()
    ctrl.restore_optimizer()
    assert hook_log == ["offload", "reload"]

    ds_ctrl = build_deepspeed_offload_controller(
        model, zero_stage=3, scope=OffloadScope.PARAMETERS_AND_OPTIMIZER, world_size=2
    )
    assert ds_ctrl.config.strategy is EngineShardingStrategy.DEEPSPEED_ZERO3
    assert ds_ctrl.config.shards_parameters is True
    with pytest.raises(OffloadConfigError):
        build_deepspeed_offload_controller(model, zero_stage=True)  # type: ignore[arg-type]

    fsdp_ctrl = build_fsdp_offload_controller(model, full_shard=True)
    assert fsdp_ctrl.config.strategy is EngineShardingStrategy.FSDP_FULL_SHARD
    with pytest.raises(OffloadConfigError):
        build_fsdp_offload_controller(model, full_shard=1)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_multistep_adamw_offload_restore_bitwise_parity(dtype: torch.dtype) -> None:
    torch.manual_seed(1234)
    base_model = _TinyMLP(16, dtype=dtype)
    off_model = _TinyMLP(16, dtype=dtype)
    off_model.load_state_dict(base_model.state_dict())
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=1e-2, weight_decay=0.01)
    off_opt = torch.optim.AdamW(off_model.parameters(), lr=1e-2, weight_decay=0.01)

    def simulated_sharded_gather(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {
            name: torch.cat(
                [p.detach()[: p.shape[0] // 2].clone(), p.detach()[p.shape[0] // 2 :].clone()],
                dim=0,
            )
            for name, p in mod.named_parameters()
        }

    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.DEEPSPEED_ZERO3,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER,
        rank=0, world_size=2, data_parallel_size=2, device="cpu", verify_checksum_on_restore=True,
    )
    ctrl = TrainStateOffloadController(
        off_model, cfg, optimizer=off_opt, gather_full_parameters_hook=simulated_sharded_gather
    )

    gen = torch.Generator().manual_seed(9876)
    last_snapshot: dict[str, torch.Tensor] = {}
    for step_idx in range(4):
        x = torch.randn((4, 16), generator=gen, dtype=dtype)
        y = torch.randn((4, 16), generator=gen, dtype=dtype)

        base_opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(base_model(x), y).backward()
        base_grads = {
            n: p.grad.detach().clone()
            for n, p in base_model.named_parameters()
            if p.grad is not None
        }
        base_opt.step()

        if ctrl.parameter_state is StateResidency.OFFLOADED_HOST:
            ctrl.restore_parameters()
        if ctrl.optimizer_state is StateResidency.OFFLOADED_HOST:
            ctrl.restore_optimizer()
        off_opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(off_model(x), y).backward()
        for name, param in off_model.named_parameters():
            assert param.grad is not None
            assert torch.equal(param.grad, base_grads[name])
            assert _raw_bytes(param.grad) == _raw_bytes(base_grads[name])
        ctrl.guarded_step()
        ctrl.offload_optimizer()
        ctrl.offload_parameters()
        ctrl.release_transient_buffers()
        last_snapshot = ctrl.export_full_weight_snapshot(preserve_residency=True)
        assert ctrl.parameter_state is StateResidency.OFFLOADED_HOST
        assert ctrl.optimizer_state is StateResidency.OFFLOADED_HOST
        ctrl.finalize_step_accounting(step_index=step_idx)

    ctrl.restore_parameters()
    ctrl.restore_optimizer()
    for (name, bp), (_, op) in zip(
        base_model.named_parameters(), off_model.named_parameters(), strict=True
    ):
        assert torch.equal(op.data, bp.data) and _raw_bytes(op.data) == _raw_bytes(bp.data)
        assert torch.equal(last_snapshot[name], bp.data)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(off_opt.state[op][key], base_opt.state[bp][key])
            assert _raw_bytes(off_opt.state[op][key]) == _raw_bytes(base_opt.state[bp][key])


@pytest.mark.unit
def test_stream_sync_ordering_and_step_guards_mocked_npu() -> None:
    events: list[tuple[str, Any]] = []
    runtime = _make_mock_npu_runtime(events, initial_mem_bytes=32 * 1024 * 1024)
    model = _TinyMLP(8)
    optimizer = _seed_adamw(model)
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER,
        rank=0, world_size=2, data_parallel_size=2, device="npu:0",
        pin_memory=True, verify_checksum_on_restore=True,
    )
    ctrl = TrainStateOffloadController(model, cfg, optimizer=optimizer, runtime=runtime)

    # Offload optimizer: D2H -> synchronize -> empty_cache.
    events.clear()
    ctrl.offload_optimizer()
    kinds = [ev[0] for ev in events]
    assert max(i for i, k in enumerate(kinds) if k == "transfer_d2h") < kinds.index("synchronize")
    assert kinds.index("synchronize") < kinds.index("empty_cache")
    assert all(ev[2] is True for ev in events if ev[0] == "transfer_d2h")
    with pytest.raises(OffloadStateError, match="optimizer state is in state 'offloaded_host'"):
        ctrl.guarded_step()
    with pytest.raises(OffloadStateError, match="cannot offload optimizer"):
        ctrl.offload_optimizer()

    # Offload parameters: D2H -> synchronize -> empty_cache.
    events.clear()
    ctrl.offload_parameters()
    kinds = [ev[0] for ev in events]
    assert max(i for i, k in enumerate(kinds) if k == "transfer_d2h") < kinds.index("synchronize")
    assert kinds.index("synchronize") < kinds.index("empty_cache")
    with pytest.raises(OffloadStateError, match="parameters are in state 'offloaded_host'"):
        ctrl.assert_ready_for_step()

    # Restore parameters & optimizer: H2D -> synchronize.
    events.clear()
    ctrl.restore_parameters()
    kinds = [ev[0] for ev in events]
    assert max(i for i, k in enumerate(kinds) if k == "transfer_h2d") < kinds.index("synchronize")
    with pytest.raises(OffloadStateError, match="optimizer state is in state 'offloaded_host'"):
        ctrl.assert_ready_for_step()

    events.clear()
    ctrl.restore_optimizer()
    kinds = [ev[0] for ev in events]
    assert max(i for i, k in enumerate(kinds) if k == "transfer_h2d") < kinds.index("synchronize")

    events.clear()
    ctrl.release_transient_buffers()
    assert [ev[0] for ev in events] == ["synchronize", "empty_cache"]
    ctrl.guarded_step()


@pytest.mark.unit
def test_partial_restore_quarantines_and_zero_mutation_rolls_back() -> None:
    # Partial parameter restore failure -> QUARANTINED fail-closed.
    model = _TinyMLP(8)
    optimizer = _seed_adamw(model)
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.FSDP_FULL_SHARD,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER, device="npu:0", pin_memory=True,
    )
    ctrl = TrainStateOffloadController(
        model, cfg, optimizer=optimizer, runtime=_make_mock_npu_runtime([], fail_on_h2d_index=1)
    )
    ctrl.offload_parameters()
    with pytest.raises(RuntimeError, match="simulated NPU OOM on H2D tensor #1"):
        ctrl.restore_parameters()
    assert ctrl.parameter_state is StateResidency.QUARANTINED
    for call in (
        ctrl.assert_ready_for_step, ctrl.guarded_step, ctrl.restore_parameters,
        ctrl.offload_optimizer, ctrl.export_full_weight_snapshot,
    ):
        with pytest.raises(OffloadQuarantineError):
            call()

    # Partial optimizer restore failure + scope enforcement.
    opt_model = _TinyMLP(8)
    opt2 = _seed_adamw(opt_model)
    opt_cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.OPTIMIZER_ONLY, device="npu:0", pin_memory=True,
    )
    opt_ctrl = TrainStateOffloadController(
        opt_model, opt_cfg, optimizer=opt2, runtime=_make_mock_npu_runtime([], fail_on_h2d_index=1)
    )
    with pytest.raises(OffloadStateError, match="parameter offload is disabled"):
        opt_ctrl.offload_parameters()
    opt_ctrl.offload_optimizer()
    with pytest.raises(RuntimeError, match="simulated NPU OOM on H2D tensor #1"):
        opt_ctrl.restore_optimizer()
    assert opt_ctrl.optimizer_state is StateResidency.QUARANTINED

    # Zero-mutation failure (tensor #0) rolls back cleanly to OFFLOADED_HOST.
    rb_model = _TinyMLP(8)
    rb_cfg = ShardingOffloadConfig(
        scope=OffloadScope.PARAMETERS_ONLY, device="npu:0", pin_memory=True
    )
    rb_ctrl = TrainStateOffloadController(
        rb_model, rb_cfg, runtime=_make_mock_npu_runtime([], fail_on_h2d_index=0)
    )
    rb_ctrl.offload_parameters()
    with pytest.raises(RuntimeError, match="H2D tensor #0"):
        rb_ctrl.restore_parameters()
    assert rb_ctrl.parameter_state is StateResidency.OFFLOADED_HOST
    rb_ctrl.runtime = _make_mock_npu_runtime([], fail_on_h2d_index=None)
    rb_ctrl.restore_parameters()
    assert rb_ctrl.parameter_state is StateResidency.RESIDENT_DEVICE

    # Checksum drift on host is caught and quarantined on restore.
    chk_model = _TinyMLP(8)
    chk_ctrl = TrainStateOffloadController(
        chk_model,
        ShardingOffloadConfig(
            scope=OffloadScope.PARAMETERS_ONLY, device="cpu", verify_checksum_on_restore=True
        ),
    )
    chk_ctrl.offload_parameters()
    with torch.no_grad():
        chk_model.fc1.weight.data.add_(1.0)
    with pytest.raises(OffloadIntegrityError, match="checksum mismatch"):
        chk_ctrl.restore_parameters()
    assert chk_ctrl.parameter_state is StateResidency.QUARANTINED


@pytest.mark.unit
def test_sharded_offloaded_gather_weight_publish_preserves_optimizer_state() -> None:
    torch.manual_seed(77)
    model = _TinyMLP(8)
    optimizer = _seed_adamw(model)
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.DEEPSPEED_ZERO3,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER,
        rank=0, world_size=2, data_parallel_size=2, device="cpu",
    )
    with pytest.raises(OffloadStateError, match="gather_full_parameters_hook"):
        TrainStateOffloadController(model, cfg, optimizer=optimizer).export_full_weight_snapshot()

    expected_full = {
        name: torch.cat([p.detach().clone(), torch.full_like(p.detach(), 0.25)], dim=0)
        for name, p in model.named_parameters()
    }
    gather_calls = 0

    def zero3_gather_hook(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
        nonlocal gather_calls
        gather_calls += 1
        return {
            name: torch.cat([p.detach(), torch.full_like(p.detach(), 0.25)], dim=0)
            for name, p in mod.named_parameters()
        }

    ctrl = TrainStateOffloadController(
        model, cfg, optimizer=optimizer, gather_full_parameters_hook=zero3_gather_hook
    )
    ctrl.offload_optimizer()
    ctrl.offload_parameters()
    opt_before = {
        (i, k): _raw_bytes(v)
        for i, p in enumerate(model.parameters())
        for k, v in optimizer.state[p].items()
        if isinstance(v, torch.Tensor)
    }

    bridge = LocalTensorCopyBridge(source_worker="ascend-train-rank0", source_rank=0)
    manifest = ctrl.prepare_weight_publish(bridge, weight_version=1)
    assert isinstance(manifest, WeightUpdateManifest) and gather_calls == 1

    layout = WeightLayout.from_metadata(manifest.metadata)
    layout.validate_supported()
    assert (layout.kind, layout.zero_stage, layout.tensor_parallel_size) == ("full-state", 3, 1)
    assert manifest.metadata["sharding_offload"]["export_method"] == "engine_gather_hook"
    assert manifest.metadata["sharding_offload"]["parameter_state_after_export"] == "offloaded_host"

    imported = bridge.import_update(manifest)
    for name, expected in expected_full.items():
        assert torch.equal(imported[name], expected)
        assert manifest.tensors[name].shape == tuple(expected.shape)

    assert ctrl.parameter_state is StateResidency.OFFLOADED_HOST
    assert ctrl.optimizer_state is StateResidency.OFFLOADED_HOST
    opt_after = {
        (i, k): _raw_bytes(v)
        for i, p in enumerate(model.parameters())
        for k, v in optimizer.state[p].items()
        if isinstance(v, torch.Tensor)
    }
    assert opt_after == opt_before


@pytest.mark.unit
def test_per_rank_accounting_record_json_strict_and_metric_separation() -> None:
    events: list[tuple[str, Any]] = []
    runtime = _make_mock_npu_runtime(events, initial_mem_bytes=8 * 1024 * 1024)
    model = _TinyMLP(16)
    optimizer = _seed_adamw(model, dim=16)
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER,
        rank=3, world_size=8, data_parallel_size=4, tensor_parallel_size=2,
        device="npu:3", pin_memory=True,
    )
    ctrl = TrainStateOffloadController(model, cfg, optimizer=optimizer, runtime=runtime)
    ctrl.offload_optimizer()
    ctrl.offload_parameters()
    ctrl.restore_parameters()
    ctrl.restore_optimizer()
    ctrl.guarded_step()
    record = ctrl.finalize_step_accounting(step_index=0)

    assert (record.rank, record.world_size, record.hardware_executed) == (3, 8, False)
    assert record.host_bytes_offloaded > 0 and record.device_memory_freed_bytes > 0
    assert record.device_memory_restored_delta_bytes > 0
    assert record.d2h_offload_time_ms >= 0.0 and record.h2d_restore_time_ms >= 0.0
    assert record.full_step_time_ms >= 0.0

    def _forbid_non_standard(tok: str) -> Any:
        raise AssertionError(f"non-strict JSON constant: {tok}")

    parsed = json.loads(record.to_json(), parse_constant=_forbid_non_standard)
    assert parsed["schema_version"] == "rlkernel.train_offload_accounting.v1"
    assert parsed["memory_metrics"]["claims_throughput_speedup"] is False
    assert parsed["semantics"]["memory_reduction_implies_speedup"] is False
    assert parsed["memory_metrics"]["device_memory_freed_bytes"] > 0
    assert parsed["timing_metrics"]["total_transfer_overhead_ms"] >= 0.0

    base_kw: dict[str, Any] = dict(
        rank=0, world_size=1, step_index=0, sharding_strategy="none", offload_scope="none",
        engine_mechanism="pytorch.native_resident", device="cpu", hardware_executed=False,
        device_memory_before_offload_bytes=0, device_memory_after_offload_bytes=0,
        device_memory_before_restore_bytes=0, device_memory_after_restore_bytes=0,
        peak_device_memory_bytes=0, host_bytes_offloaded=0,
        d2h_offload_time_ms=0.0, h2d_restore_time_ms=0.0, full_step_time_ms=0.0,
    )
    with pytest.raises(OffloadConfigError):
        OffloadAccountingRecord(**{**base_kw, "rank": True})
    with pytest.raises(OffloadConfigError):
        OffloadAccountingRecord(**{**base_kw, "d2h_offload_time_ms": float("nan")})


@pytest.mark.unit
def test_shared_flat_buffer_offload_preserves_aliasing_and_step_parity() -> None:
    base_flat = torch.nn.Parameter(torch.arange(4.0, dtype=torch.float32))
    base_model = torch.nn.Linear(2, 2, bias=False)
    base_model.weight = torch.nn.Parameter(base_flat.view(2, 2))
    base_opt = torch.optim.SGD([base_flat], lr=0.1)

    flat = torch.nn.Parameter(torch.arange(4.0, dtype=torch.float32))
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight = torch.nn.Parameter(flat.view(2, 2))
    opt = torch.optim.SGD([flat], lr=0.1)
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_ONLY, verify_checksum_on_restore=True,
    )
    ctrl = TrainStateOffloadController(model, cfg, optimizer=opt)
    assert model.weight.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()
    for _ in range(2):
        ctrl.offload_parameters()
        assert model.weight.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()
        ctrl.restore_parameters()
        ctrl.assert_ready_for_step()
        assert model.weight.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()
        base_flat.grad, flat.grad = torch.ones_like(base_flat), torch.ones_like(flat)
        base_opt.step()
        ctrl.guarded_step()
        assert torch.equal(model.weight, base_model.weight)
        assert _raw_bytes(model.weight) == _raw_bytes(base_model.weight)
        assert torch.equal(model.weight.reshape(-1), flat)

    # External aliasing breakage after restore fails assert_ready_for_step closed.
    model.weight.data = model.weight.data.clone()
    with pytest.raises(OffloadIntegrityError, match="shared backing storage broken"):
        ctrl.assert_ready_for_step()

    # Multi-view sliced/transposed flat buffer preserves offsets, strides, and step updates.
    big = torch.nn.Parameter(torch.arange(12.0, dtype=torch.float32))
    multi = torch.nn.Module()
    multi.w1, multi.w2 = torch.nn.Parameter(big[0:4].view(2, 2)), torch.nn.Parameter(
        big[4:8].view(2, 2).t()
    )
    m_ctrl = TrainStateOffloadController(multi, cfg, optimizer=torch.optim.SGD([big], lr=0.1))
    m_ctrl.offload_parameters()
    m_ctrl.restore_parameters()
    ptr = big.untyped_storage().data_ptr()
    assert multi.w1.untyped_storage().data_ptr() == ptr and multi.w1.storage_offset() == 0
    assert multi.w2.untyped_storage().data_ptr() == ptr and multi.w2.storage_offset() == 4
    assert multi.w2.stride() == (1, 2)
    before_big = big.detach().clone()
    big.grad = torch.ones_like(big)
    m_ctrl.guarded_step()
    expected_big = before_big - 0.1
    assert torch.allclose(big, expected_big)
    assert torch.allclose(multi.w1, expected_big[0:4].view(2, 2))
    assert torch.allclose(multi.w2, expected_big[4:8].view(2, 2).t())
    assert torch.equal(multi.w1, big[0:4].view(2, 2)) and torch.equal(
        multi.w2, big[4:8].view(2, 2).t()
    )


@pytest.mark.unit
def test_unowned_sharded_slice_rejects_before_mutation_and_native_hook_verifies_aliases() -> None:
    bucket = torch.arange(12.0, dtype=torch.float32)
    sharded_cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_ONLY,
    )
    for sl in (bucket[4:8].view(2, 2), bucket[0:4].view(2, 2)):
        m = torch.nn.Linear(2, 2, bias=False)
        m.weight = torch.nn.Parameter(sl)
        orig_ptr, orig_st = m.weight.data_ptr(), m.weight.untyped_storage().data_ptr()
        ctrl = TrainStateOffloadController(m, sharded_cfg)
        with pytest.raises(OffloadStateError, match="unowned backing storage"):
            ctrl.offload_parameters()
        assert ctrl.parameter_state is StateResidency.RESIDENT_DEVICE
        assert m.weight.data_ptr() == orig_ptr
        assert m.weight.untyped_storage().data_ptr() == orig_st
        assert orig_st == bucket.untyped_storage().data_ptr()

    with pytest.raises(OffloadConfigError, match="must be paired"):
        TrainStateOffloadController(
            torch.nn.Linear(2, 2, bias=False),
            ShardingOffloadConfig(scope=OffloadScope.PARAMETERS_ONLY),
            engine_offload_parameters_hook=lambda _m: None,
        )

    flat = torch.nn.Parameter(torch.arange(4.0, dtype=torch.float32))
    m2 = torch.nn.Linear(2, 2, bias=False)
    m2.weight = torch.nn.Parameter(flat.view(2, 2))
    opt2 = torch.optim.SGD([flat], lr=0.1)
    events: list[str] = []
    opt2.offload_model_params = lambda: events.append("offload_params")  # type: ignore[attr-defined]

    def _broken_reload() -> None:
        events.append("reload_params")
        m2.weight.data = m2.weight.data.clone()

    opt2.reload_model_params = _broken_reload  # type: ignore[attr-defined]
    meg_ctrl = create_megatron_offload_controller(
        m2, megatron_config=SimpleNamespace(use_distributed_optimizer=True),
        optimizer=opt2, scope=OffloadScope.PARAMETERS_ONLY,
    )
    meg_ctrl.offload_parameters()
    with pytest.raises(OffloadIntegrityError, match="shared backing storage broken"):
        meg_ctrl.restore_parameters()
    assert events == ["offload_params", "reload_params"]
    assert meg_ctrl.parameter_state is StateResidency.QUARANTINED


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_checksum_uses_logical_tensor_bytes_on_slices_and_strided_views(dtype: torch.dtype) -> None:
    bucket = torch.arange(12, dtype=torch.int64).to(dtype)
    chk_cfg = ShardingOffloadConfig(
        scope=OffloadScope.PARAMETERS_ONLY, verify_checksum_on_restore=True
    )
    for view in (
        bucket[4:8].view(2, 2), bucket[::2], bucket[4:8].view(2, 2).t(), bucket[5], bucket[4:4]
    ):
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(view)
        expected = mod.w.detach().clone()
        ctrl = TrainStateOffloadController(mod, chk_cfg)
        ctrl.offload_parameters()
        ctrl.restore_parameters()
        assert ctrl.parameter_state is StateResidency.RESIDENT_DEVICE
        assert torch.equal(mod.w, expected) and _raw_bytes(mod.w) == _raw_bytes(expected)

    mod2 = torch.nn.Linear(2, 2, bias=False)
    mod2.weight = torch.nn.Parameter(bucket[4:8].view(2, 2))
    ctrl2 = TrainStateOffloadController(mod2, chk_cfg)
    ctrl2.offload_parameters()
    with torch.no_grad():
        mod2.weight.data[0, 1] = mod2.weight.data[0, 1] + 1
    with pytest.raises(OffloadIntegrityError, match="checksum mismatch"):
        ctrl2.restore_parameters()
    assert ctrl2.parameter_state is StateResidency.QUARANTINED


@pytest.mark.unit
def test_restore_device_verification_and_step_optimizer_device_checks() -> None:
    from rl_engine.integrations.engines.train.offload import (
        _fingerprint_tensor, _matches_device, _verify_fingerprint,
    )

    assert _matches_device(torch.device("cuda:0"), DeviceSpec("cuda", 0)) is True
    assert _matches_device(torch.device("cuda:0"), DeviceSpec("cuda", None)) is True
    assert _matches_device(torch.device("cuda:0"), DeviceSpec("cuda", 1)) is False
    real_rt = DeviceRuntimeAdapter(
        synchronize=lambda _d: None, empty_cache=lambda _d: None,
        memory_allocated=lambda _d: 0, max_memory_allocated=lambda _d: 0,
        virtual_device_emulation=False,
    )
    # No-op parameter restore hook leaves tensors on CPU when npu:0 is expected -> QUARANTINED.
    p_ctrl = TrainStateOffloadController(
        _TinyMLP(4), ShardingOffloadConfig(scope=OffloadScope.PARAMETERS_ONLY, device="npu:0"),
        runtime=real_rt, engine_offload_parameters_hook=lambda _m: None,
        engine_restore_parameters_hook=lambda _m, _d: None,
    )
    p_ctrl.offload_parameters()
    with pytest.raises(OffloadIntegrityError, match="device mismatch"):
        p_ctrl.restore_parameters()
    assert p_ctrl.parameter_state is StateResidency.QUARANTINED

    # No-op optimizer restore hook leaves exp_avg on CPU -> QUARANTINED; 0-d CPU scalar passes.
    m_opt = _TinyMLP(4)
    o_ctrl = TrainStateOffloadController(
        m_opt, ShardingOffloadConfig(scope=OffloadScope.OPTIMIZER_ONLY, device="npu:0"),
        optimizer=_seed_adamw(m_opt, dim=4), runtime=real_rt,
        engine_offload_optimizer_hook=lambda _o: None,
        engine_restore_optimizer_hook=lambda _o, _d: None,
    )
    o_ctrl.offload_optimizer()
    with pytest.raises(OffloadIntegrityError, match="device mismatch"):
        o_ctrl.restore_optimizer()
    assert o_ctrl.optimizer_state is StateResidency.QUARANTINED

    m_sc = torch.nn.Linear(2, 2, bias=False)
    opt_sc = torch.optim.SGD(m_sc.parameters(), lr=0.1)
    opt_sc.state[m_sc.weight] = {"step": torch.tensor(1.0)}
    sc_ctrl = TrainStateOffloadController(
        m_sc, ShardingOffloadConfig(scope=OffloadScope.OPTIMIZER_ONLY, device="npu:0"),
        optimizer=opt_sc, runtime=real_rt, engine_offload_optimizer_hook=lambda _o: None,
        engine_restore_optimizer_hook=lambda _o, _d: None,
    )
    sc_ctrl.offload_optimizer()
    sc_ctrl.restore_optimizer()
    assert sc_ctrl.optimizer_state is StateResidency.RESIDENT_DEVICE

    # assert_ready_for_step catches wrong-device optimizer.state tensors and _verify_fingerprint
    # catches device index mismatches.
    m_cpu = _TinyMLP(4)
    opt_cpu = _seed_adamw(m_cpu, dim=4)
    cpu_ctrl = TrainStateOffloadController(
        m_cpu, ShardingOffloadConfig(scope=OffloadScope.OPTIMIZER_ONLY, device="cpu"),
        optimizer=opt_cpu,
    )
    cpu_ctrl.assert_ready_for_step()
    p0 = next(m_cpu.parameters())
    opt_cpu.state[p0]["exp_avg"] = torch.empty_like(opt_cpu.state[p0]["exp_avg"], device="meta")
    with pytest.raises(OffloadStateError, match="optimizer state .* resides on meta"):
        cpu_ctrl.assert_ready_for_step()

    t_cpu = torch.zeros(2)
    fp = _fingerprint_tensor(t_cpu, include_checksum=False)
    with pytest.raises(OffloadIntegrityError, match="device mismatch"):
        _verify_fingerprint(
            "param:w", t_cpu, fp, verify_checksum=False, expected_device=DeviceSpec("cuda", 1)
        )


@pytest.mark.unit
def test_shared_grad_bucket_offload_restore_then_zero_grad_and_step() -> None:
    flat_p = torch.nn.Parameter(torch.arange(8.0, dtype=torch.float32))
    grad_bucket = torch.ones(8, dtype=torch.float32)
    mod = torch.nn.Module()
    mod.w1, mod.w2 = torch.nn.Parameter(flat_p[0:4].view(2, 2)), torch.nn.Parameter(
        flat_p[4:8].view(2, 2)
    )
    mod.w1.grad, mod.w2.grad = grad_bucket[0:4].view(2, 2), grad_bucket[4:8].view(2, 2)
    flat_p.grad = grad_bucket
    opt = torch.optim.SGD([flat_p], lr=0.1)
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_ONLY, verify_checksum_on_restore=True,
    )
    ctrl = TrainStateOffloadController(mod, cfg, optimizer=opt)
    ctrl.offload_parameters()
    ctrl.restore_parameters()
    assert mod.w1.grad is not None and mod.w2.grad is not None
    assert mod.w1.grad.untyped_storage().data_ptr() == mod.w2.grad.untyped_storage().data_ptr()

    # zero_grad(set_to_none=True) after restore must not fail assert_ready_for_step / guarded_step.
    opt.zero_grad(set_to_none=True)
    mod.w1.grad = mod.w2.grad = None
    ctrl.assert_ready_for_step()

    before_flat = flat_p.detach().clone()

    def _step() -> bool:
        flat_p.grad = torch.ones_like(flat_p)
        opt.step()
        return True

    assert ctrl.guarded_step(_step) is True
    expected_flat = before_flat - 0.1
    assert torch.allclose(mod.w1, expected_flat[0:4].view(2, 2))
    assert torch.equal(mod.w1, flat_p[0:4].view(2, 2))

    # Grad alias breakage during restore itself still fails closed and quarantines.
    gb2 = torch.ones(8, dtype=torch.float32)
    m2 = torch.nn.Module()
    m2.w1, m2.w2 = torch.nn.Parameter(torch.zeros(2, 2)), torch.nn.Parameter(torch.zeros(2, 2))
    m2.w1.grad, m2.w2.grad = gb2[0:4].view(2, 2), gb2[4:8].view(2, 2)
    ctrl2 = TrainStateOffloadController(
        m2, cfg, engine_offload_parameters_hook=lambda _m: None,
        engine_restore_parameters_hook=lambda _m, _d: setattr(
            m2.w1, "grad", m2.w1.grad.clone()  # type: ignore[union-attr]
        ),
    )
    ctrl2.offload_parameters()
    with pytest.raises(OffloadIntegrityError, match="shared backing storage broken"):
        ctrl2.restore_parameters()
    assert ctrl2.parameter_state is StateResidency.QUARANTINED


@pytest.mark.unit
def test_optimizer_state_unowned_slice_and_alias_breakage_fail_closed() -> None:
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.OPTIMIZER_ONLY,
    )
    # Unowned sharded slice in optimizer.state fails closed before mutation.
    m = torch.nn.Linear(2, 2, bias=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    opt.state[m.weight] = {"exp_avg": torch.arange(12.0)[4:8].view(2, 2)}
    orig_ptr = opt.state[m.weight]["exp_avg"].untyped_storage().data_ptr()
    ctrl = TrainStateOffloadController(m, cfg, optimizer=opt)
    with pytest.raises(OffloadStateError, match="unowned backing storage"):
        ctrl.offload_optimizer()
    assert ctrl.optimizer_state is StateResidency.RESIDENT_DEVICE
    assert opt.state[m.weight]["exp_avg"].untyped_storage().data_ptr() == orig_ptr

    # Broken optimizer-state aliasing from engine restore hook quarantines optimizer.
    m2 = torch.nn.Linear(2, 2, bias=False)
    opt2 = torch.optim.SGD(m2.parameters(), lr=0.1)
    flat2 = torch.arange(8.0)
    opt2.state[m2.weight] = {"exp_avg": flat2[0:4].view(2, 2), "exp_avg_sq": flat2[4:8].view(2, 2)}
    ctrl2 = TrainStateOffloadController(
        m2, cfg, optimizer=opt2, engine_offload_optimizer_hook=lambda _o: None,
        engine_restore_optimizer_hook=lambda _o, _d: opt2.state[m2.weight].__setitem__(
            "exp_avg", opt2.state[m2.weight]["exp_avg"].clone()
        ),
    )
    ctrl2.offload_optimizer()
    with pytest.raises(OffloadIntegrityError, match="shared backing storage broken"):
        ctrl2.restore_optimizer()
    assert ctrl2.optimizer_state is StateResidency.QUARANTINED

    # Owned flat optimizer buffer preserves aliasing across offload/restore and guards step.
    m3 = torch.nn.Linear(2, 2, bias=False)
    opt3 = torch.optim.SGD(m3.parameters(), lr=0.1)
    flat3 = torch.arange(8.0)
    opt3.state[m3.weight] = {
        "flat_buf": flat3, "exp_avg": flat3[0:4].view(2, 2), "exp_avg_sq": flat3[4:8].view(2, 2),
    }
    ctrl3 = TrainStateOffloadController(m3, cfg, optimizer=opt3)
    ctrl3.offload_optimizer()
    ctrl3.restore_optimizer()
    assert (
        opt3.state[m3.weight]["exp_avg"].untyped_storage().data_ptr()
        == opt3.state[m3.weight]["flat_buf"].untyped_storage().data_ptr()
    )
    ctrl3.assert_ready_for_step()
    opt3.state[m3.weight]["exp_avg"] = opt3.state[m3.weight]["exp_avg"].clone()
    with pytest.raises(OffloadIntegrityError, match="shared backing storage broken"):
        ctrl3.assert_ready_for_step()


@pytest.mark.unit
def test_shared_storage_transfer_rejects_invalid_moved_layout() -> None:
    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_ONLY,
    )

    def _pooled_offset(
        t: torch.Tensor, _d: DeviceSpec, *, pin_memory: bool = False
    ) -> torch.Tensor:
        del pin_memory
        pool = torch.zeros(t.numel() + 32, dtype=torch.uint8)
        sl = pool[16 : 16 + t.numel()]
        sl.copy_(t)
        return sl

    for bad_transfer in (
        _pooled_offset,
        lambda t, _d, *, pin_memory=False: t.to(dtype=torch.int16),
    ):
        flat = torch.nn.Parameter(torch.arange(4.0, dtype=torch.float32))
        mod = torch.nn.Linear(2, 2, bias=False)
        mod.weight = torch.nn.Parameter(flat.view(2, 2))
        orig_ptr = flat.untyped_storage().data_ptr()
        ctrl = TrainStateOffloadController(
            mod, cfg, optimizer=torch.optim.SGD([flat], lr=0.1),
            runtime=DeviceRuntimeAdapter(transfer_tensor=bad_transfer),
        )
        with pytest.raises(OffloadIntegrityError, match="invalid backing-storage layout"):
            ctrl.offload_parameters()
        assert ctrl.parameter_state is StateResidency.RESIDENT_DEVICE
        assert flat.untyped_storage().data_ptr() == orig_ptr


@pytest.mark.unit
def test_megatron_parallel_dims_wire_device_guard_and_nonumpy_checksum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_engine.integrations.engines.train.offload import _tensor_sha256

    cfg_pp = sharding_offload_config_from_megatron(
        SimpleNamespace(tensor_model_parallel_size=2, pipeline_model_parallel_size=2), world_size=8
    )
    assert (
        cfg_pp.tensor_parallel_size, cfg_pp.pipeline_model_parallel_size, cfg_pp.data_parallel_size
    ) == (2, 2, 2)
    assert cfg_pp.provenance["pipeline_model_parallel_size"] == 2
    assert cfg_pp.to_dict()["pipeline_model_parallel_size"] == 2
    # pp > 1 requires an explicit full-weight gather hook (no silent single-stage export).
    pp_only_cfg = sharding_offload_config_from_megatron(
        SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=2), world_size=2
    )
    pp_model = _TinyMLP(4)
    with pytest.raises(OffloadStateError, match="gather_full_parameters_hook"):
        TrainStateOffloadController(pp_model, pp_only_cfg).export_full_weight_snapshot()
    pp_ctrl = TrainStateOffloadController(
        pp_model, pp_only_cfg, gather_full_parameters_hook=lambda m: dict(m.named_parameters())
    )
    assert set(pp_ctrl.export_full_weight_snapshot()) == {n for n, _ in pp_model.named_parameters()}
    cfg_cp = sharding_offload_config_from_megatron(
        SimpleNamespace(
            tensor_model_parallel_size=2, pipeline_model_parallel_size=2, context_parallel_size=2
        ),
        world_size=8,
    )
    assert (cfg_cp.tensor_parallel_size, cfg_cp.data_parallel_size) == (2, 1)
    with pytest.raises(OffloadConfigError, match="divisible by tp\\*pp\\*cp"):
        sharding_offload_config_from_megatron(
            SimpleNamespace(tensor_model_parallel_size=2, pipeline_model_parallel_size=2),
            world_size=6,
        )
    with pytest.raises(OffloadConfigError, match="dp\\*tp\\*pp\\*cp must divide world_size"):
        sharding_offload_config_from_megatron(
            SimpleNamespace(
                tensor_model_parallel_size=2, pipeline_model_parallel_size=2, data_parallel_size=2
            ),
            world_size=4,
        )

    model = _TinyMLP(4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    calls: list[str] = []
    opt.offload_optimizer_states = lambda: calls.append("offload")  # type: ignore[attr-defined]
    opt.reload_optimizer_states = lambda: calls.append("reload")  # type: ignore[attr-defined]
    meg_ctrl = create_megatron_offload_controller(
        model, megatron_config=SimpleNamespace(use_distributed_optimizer=True), optimizer=opt,
        scope=OffloadScope.OPTIMIZER_ONLY, device="npu:0", runtime=_make_mock_npu_runtime([]),
    )
    meg_ctrl.offload_optimizer()
    with pytest.raises(OffloadStateError, match="only restores to configured device npu:0"):
        meg_ctrl.restore_optimizer(device="npu:1")
    assert calls == ["offload"]

    samples = [
        torch.arange(12.0, dtype=torch.float32)[4:8].view(2, 2),
        torch.arange(12, dtype=torch.int64).to(torch.bfloat16)[::2],
        torch.arange(12.0, dtype=torch.float16)[4:8].view(2, 2).t(),
    ]
    expected_digests = [_tensor_sha256(t) for t in samples]
    monkeypatch.setattr(
        torch.Tensor, "numpy", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no numpy"))
    )
    assert [_tensor_sha256(t) for t in samples] == expected_digests


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU runtime (torch.npu) is unavailable")
def test_npu_live_pinned_offload_restore_adamw_parity_and_memory_accounting() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.reset_peak_memory_stats(device)

    torch.manual_seed(2026)
    base_model = _TinyMLP(64, dtype=torch.float32).to(device)
    off_model = _TinyMLP(64, dtype=torch.float32).to(device)
    off_model.load_state_dict(base_model.state_dict())
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=1e-2)
    off_opt = torch.optim.AdamW(off_model.parameters(), lr=1e-2)

    cfg = ShardingOffloadConfig(
        strategy=EngineShardingStrategy.MEGATRON_DISTRIBUTED_OPTIMIZER,
        scope=OffloadScope.PARAMETERS_AND_OPTIMIZER,
        device="npu:0",
        pin_memory=True,
        verify_checksum_on_restore=True,
    )
    ctrl = TrainStateOffloadController(off_model, cfg, optimizer=off_opt)
    gen = torch.Generator(device="cpu").manual_seed(42)
    for step_idx in range(3):
        x = torch.randn((8, 64), generator=gen).to(device)
        y = torch.randn((8, 64), generator=gen).to(device)
        base_opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(base_model(x), y).backward()
        base_opt.step()

        if ctrl.parameter_state is StateResidency.OFFLOADED_HOST:
            ctrl.restore_parameters(device=device)
        if ctrl.optimizer_state is StateResidency.OFFLOADED_HOST:
            ctrl.restore_optimizer(device=device)
        off_opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(off_model(x), y).backward()
        ctrl.guarded_step()
        ctrl.offload_optimizer()
        ctrl.offload_parameters()
        rec = ctrl.finalize_step_accounting(step_index=step_idx)
        assert rec.hardware_executed is True and rec.host_bytes_offloaded > 0
        assert rec.peak_device_memory_bytes >= int(torch.npu.max_memory_allocated(device))

    ctrl.restore_parameters(device=device)
    ctrl.restore_optimizer(device=device)
    for (name, bp), (_, op) in zip(
        base_model.named_parameters(), off_model.named_parameters(), strict=True
    ):
        assert torch.equal(op.detach().cpu(), bp.detach().cpu()), f"NPU mismatch: {name}"
        assert _raw_bytes(op) == _raw_bytes(bp)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert _raw_bytes(off_opt.state[op][key]) == _raw_bytes(base_opt.state[bp][key])
