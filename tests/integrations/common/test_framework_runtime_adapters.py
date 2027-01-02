# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import ast
import os
import sys
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import rl_engine.integrations.engines.rollout.vllm.operators as vllm_operators
import rl_engine.integrations.engines.train.megatron.operators as megatron_operators
import rl_engine.integrations.engines.train.megatron.runtime as megatron_runtime
from rl_engine.backends.cuda.attention.strict_runtime import StrictCUDAAttentionRuntime
from rl_engine.contracts.operators.attention import (
    STRICT_ATTENTION_FA4_SCHEDULE_ID,
    STRICT_ATTENTION_PRODUCTION_CORE_ID,
    AttentionContract,
    AttentionDType,
    AttentionMode,
    AttentionRole,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.integrations.common.operators import SemanticOperatorHandle
from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
from rl_engine.integrations.engines.rollout.vllm.operators import (
    VllmAttentionOperator,
    VllmLogpOperator,
    _vllm_kv_cache_views,
)
from rl_engine.integrations.engines.rollout.vllm.runtime import (
    _patch_qwen3_strict_model,
    _patch_strict_rocm_rotary_embedding,
    _register_attention_backend,
    configure_vllm_environment,
)
from rl_engine.integrations.engines.train.megatron.operators import (
    MegatronAttentionOperator,
    _megatron_zigzag_layout,
    _packed_local_sequence_layout,
)
from rl_engine.integrations.engines.train.megatron.runtime import (
    _STRICT_ATTENTION_COLUMN_FORWARD_MARKER,
    _STRICT_ATTENTION_PATCH_MARKER,
    _STRICT_ATTENTION_ROW_FORWARD_MARKER,
    _deterministic_reduce_from_tensor_model_parallel_region,
    _install_torch_dist_object_compatibility,
    _patch_strict_attention_projections,
    _patch_strict_te_rms_norm,
    install_megatron_integration,
)
from rl_engine.runtime.plan import (
    IntegrationPlan,
    configure_integration_environment,
    integration_plan_from_environment,
)


def test_vllm_tp1_ffn_reports_no_physical_collective(monkeypatch):
    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))
    backend = SimpleNamespace(prepare_packed_inference=lambda *args, **kwargs: (0, 1))
    handle = SimpleNamespace(get=lambda *args, **kwargs: backend, provenance={})
    operator = vllm_operators.VllmFFNOperator(handle)
    module = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.zeros(8, 4)),
        down_proj=SimpleNamespace(weight=torch.zeros(4, 4)),
    )
    assert operator.bind_packed_inference(module) == (0, 1)
    execution = operator.provenance["execution"]
    assert execution["tp_world_size"] == 1
    assert execution["deterministic_all_reduce_backend"] == "none"


def test_megatron_ffn_forwards_existing_packed_gate_up_weight(monkeypatch):
    calls = []
    fused_gate_up = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    down = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    hidden = torch.arange(16, dtype=torch.float32).reshape(2, 8)

    class Backend:
        def __call__(self, value, gate, up, down_weight, **kwargs):
            calls.append((value, gate, up, down_weight, kwargs))
            return value.clone()

    class Handle:
        provenance = {}

        def get(self, value, *, topology):
            assert value is hidden
            assert topology == {
                "world_size": 1,
                "tensor_parallel_size": 1,
                "context_parallel_size": 1,
            }
            return Backend()

    parallel_state = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_world_size=lambda: 1,
    )
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *args: None)
    monkeypatch.setattr(megatron_operators, "_megatron_parallel_state", lambda: parallel_state)
    module = SimpleNamespace(
        config=SimpleNamespace(
            add_bias_linear=False,
            gated_linear_unit=True,
            sequence_parallel=False,
        ),
        linear_fc1=SimpleNamespace(weight=fused_gate_up),
        linear_fc2=SimpleNamespace(weight=down),
        tp_group=None,
    )

    output, bias = megatron_operators.MegatronFFNOperator(Handle())(module, hidden)

    assert bias is None
    assert torch.equal(output, hidden)
    assert len(calls) == 1
    value, gate, up, down_weight, kwargs = calls[0]
    assert value is hidden
    assert torch.equal(gate, fused_gate_up[:4])
    assert torch.equal(up, fused_gate_up[4:])
    assert down_weight is down
    assert kwargs["fused_gate_up_weight"] is fused_gate_up
    assert kwargs["deterministic"] is True


def test_megatron_rocm_ffn_dispatches_without_global_backward_patch(monkeypatch):
    import rl_engine.backends.rocm.ffn as rocm_ffn
    import rl_engine.backends.rocm.ffn.ffn as backend_ffn

    calls = []
    fused_gate_up = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    down = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    hidden = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    original_backward = backend_ffn._DeterministicFFNFunction.backward

    class Backend:
        backend_id = megatron_operators.FFN_BACKEND_ID

        def __call__(self, *_args, **_kwargs):
            raise AssertionError("ROCm training must call its dedicated autograd function")

    class Handle:
        provenance = {}

        def get(self, _value, *, topology):
            assert topology == {
                "world_size": 1,
                "tensor_parallel_size": 1,
                "context_parallel_size": 1,
            }
            return Backend()

    def training_ffn(value, gate, up, down_weight, **kwargs):
        calls.append((value, gate, up, down_weight, kwargs))
        return value.clone()

    parallel_state = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_world_size=lambda: 1,
    )
    monkeypatch.setattr(torch.version, "hip", "test", raising=False)
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *args: None)
    monkeypatch.setattr(megatron_operators, "_megatron_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(rocm_ffn, "qwen3_ffn_training", training_ffn)
    module = SimpleNamespace(
        config=SimpleNamespace(
            add_bias_linear=False,
            gated_linear_unit=True,
            sequence_parallel=False,
        ),
        linear_fc1=SimpleNamespace(weight=fused_gate_up),
        linear_fc2=SimpleNamespace(weight=down),
        tp_group=None,
    )

    output, bias = megatron_operators.MegatronFFNOperator(Handle())(module, hidden)

    assert bias is None
    assert torch.equal(output, hidden)
    assert len(calls) == 1
    assert backend_ffn._DeterministicFFNFunction.backward is original_backward


def test_torch_dist_object_compatibility_deserializes_scalar_bytes_io(monkeypatch):
    strategy_name = "megatron.core.dist_checkpointing.strategies.torch"
    strategy = ModuleType(strategy_name)
    calls = []

    def replace(state_dict, flat_mapping, rename_mapping):
        calls.append((state_dict, flat_mapping, rename_mapping))
        return state_dict

    strategy._replace_sharded_keys_with_state_dict_keys = replace
    monkeypatch.setitem(sys.modules, strategy_name, strategy)

    _install_torch_dist_object_compatibility()
    installed = strategy._replace_sharded_keys_with_state_dict_keys
    _install_torch_dist_object_compatibility()
    payload = __import__("io").BytesIO()
    torch.save([{"recipe": "checkpoint object"}], payload)

    assert strategy._replace_sharded_keys_with_state_dict_keys is installed
    assert installed({"state": payload}, "flat", "rename") == {
        "state": [{"recipe": "checkpoint object"}]
    }
    assert calls == [({"state": [{"recipe": "checkpoint object"}]}, "flat", "rename")]


def test_framework_adapters_do_not_construct_registered_kernels_directly():
    root = Path(__file__).parents[3]
    source_paths = [
        root / "rl_engine/integrations/common/operators.py",
        root / "rl_engine/integrations/engines/rollout/vllm/operators.py",
        root / "rl_engine/integrations/engines/train/megatron/operators.py",
    ]
    tree = ast.Module(
        body=[node for path in source_paths for node in ast.parse(path.read_text()).body],
        type_ignores=[],
    )
    forbidden = {
        "AttentionAblationOp",
        "DeterministicCPAttentionReferenceOp",
        "Qwen3FFNOp",
        "StrictCUDAAttentionRuntime",
        "VocabParallelLogprobOp",
    }
    constructed = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }

    assert constructed.isdisjoint(forbidden)


def test_semantic_handle_uses_operator_bridge_and_exposes_instance_provenance():
    handle = SemanticOperatorHandle(
        target="training",
        semantic_op="attention",
        backend_id="rlkernel.attention.deterministic.v1",
    )
    tensor = torch.zeros(1, 1, 1, 8)

    first = handle.get(
        tensor,
        topology={
            "world_size": 1,
            "tensor_parallel_size": 1,
            "context_parallel_size": 1,
        },
    )
    second = handle.get(
        tensor,
        topology={
            "world_size": 1,
            "tensor_parallel_size": 1,
            "context_parallel_size": 1,
        },
    )

    assert first is second
    assert first.backend_id == "rlkernel.attention.deterministic.v1"
    assert handle.provenance is not None
    assert handle.provenance["semantic_op"] == "attention"
    assert handle.provenance["backend_id"] == first.backend_id


def test_plan_environment_is_shared_by_both_framework_installers(monkeypatch, tmp_path):
    for variable in (
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
        "RL_KERNEL_READBACK_DIR",
    ):
        monkeypatch.setenv(variable, "previous")
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="R/P", logp="R/R")
    configure_integration_environment(plan, readback_dir=str(tmp_path))

    assert integration_plan_from_environment() == plan
    assert Path(os.environ["RL_KERNEL_READBACK_DIR"]) == tmp_path


def test_vllm_rlkernel_attention_overrides_selected_flash_attn_backend(
    monkeypatch,
):
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.runtime._npu_available", lambda: False
    )
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    plan = IntegrationPlan.from_case_ids(attention="P/R")

    configure_vllm_environment(plan)

    expected = "ROCM_AITER_FA" if torch.version.hip is not None else "FLASH_ATTN"
    assert os.environ["VLLM_ATTENTION_BACKEND"] == expected


def test_vllm_rocm_attention_selects_aiter_metadata_backend(monkeypatch):
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.runtime._npu_available", lambda: False
    )
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    plan = IntegrationPlan.from_case_ids(attention="P/R")

    configure_vllm_environment(plan)

    assert os.environ["VLLM_ATTENTION_BACKEND"] == "ROCM_AITER_FA"


def test_vllm_rocm_registration_wraps_aiter_backend(monkeypatch):
    selected = []

    class BackendEnum:
        ROCM_AITER_FA = "ROCM_AITER_FA"
        FLASH_ATTN = "FLASH_ATTN"

    class AiterImpl:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def forward(self, *args, **kwargs):
            return args, kwargs

    class AiterBuilder:
        pass

    class AiterBackend:
        pass

    registry = ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = BackendEnum
    registry.register_backend = lambda backend, path: selected.append((backend, path))
    aiter = ModuleType("vllm.v1.attention.backends.rocm_aiter_fa")
    aiter.AiterFlashAttentionBackend = AiterBackend
    aiter.AiterFlashAttentionImpl = AiterImpl
    aiter.AiterFlashAttentionMetadataBuilder = AiterBuilder
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setitem(sys.modules, aiter.__name__, aiter)
    monkeypatch.setattr(torch.version, "hip", "7.1")

    plan = IntegrationPlan.from_case_ids(attention="P/R")

    class Integration:
        def __init__(self):
            self.plan = plan
            self.installed = {}
            self.hooks = []

        def install_operator(self, module, operator):
            self.installed[module] = operator

        def record_installed_hook(self, module, hook):
            self.hooks.append((module, hook))

    integration = Integration()
    _register_attention_backend(integration)

    assert selected == [
        (
            BackendEnum.ROCM_AITER_FA,
            "rl_engine.integrations.engines.rollout.vllm.runtime.RlKernelAttentionBackend",
        )
    ]
    assert "attention" in integration.installed
    assert integration.hooks == [
        (
            "attention",
            "rl_engine.integrations.engines.rollout.vllm.runtime.RlKernelAttentionBackend",
        )
    ]


def test_megatron_install_is_idempotent_in_one_actor():
    class Attention:
        def forward(self, value):
            return value

    class FFN:
        def forward(self, value):
            return value

    plan = IntegrationPlan.from_case_ids()
    clear_active_integration("megatron")
    try:
        first = install_megatron_integration(
            plan,
            attention_classes=(Attention,),
            ffn_classes=(FFN,),
        )
        second = install_megatron_integration(
            plan,
            attention_classes=(Attention,),
            ffn_classes=(FFN,),
        )
        assert first is second
    finally:
        clear_active_integration("megatron")


def test_megatron_zigzag_positions_preserve_global_cp_ownership():
    rank_zero = _megatron_zigzag_layout(4, cp_rank=0, cp_world_size=2)
    rank_one = _megatron_zigzag_layout(4, cp_rank=1, cp_world_size=2)

    assert rank_zero == ((0, 1, 6, 7), (0, 3), (0, 6), (0, 2, 4))
    assert rank_one == ((2, 3, 4, 5), (1, 2), (2, 4), (0, 2, 4))
    assert sorted(rank_zero[0] + rank_one[0]) == list(range(8))


def test_packed_layout_recovers_local_offsets_from_global_cu_seqlens():
    packed = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor([0, 8, 16], dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 8, 16], dtype=torch.int32),
    )

    local_offsets, global_lengths = _packed_local_sequence_layout(
        packed,
        cp_world_size=2,
        local_query_tokens=8,
        local_kv_tokens=8,
    )

    assert local_offsets == (0, 4, 8)
    assert global_lengths == (8, 8)


def test_megatron_packed_attention_runs_each_sequence_in_thd_order(monkeypatch):
    calls: list[dict[str, object]] = []

    class Operator:
        def bind_accelerator_runtime(self, tensor, *, process_group=None):
            assert tensor is query
            assert process_group == "cp-group"

        def __call__(self, q, k, v, **kwargs):
            del k, v
            calls.append(kwargs)
            return SimpleNamespace(
                out=q.clone(),
                provenance={
                    "actual_backend": "rlkernel.cuda.attention.fa4_ag_rs.v1",
                    "core_rows": [{"actual_backend": "rlkernel.cuda.attention.fa4.v1"}],
                },
            )

    operator = Operator()

    class Handle:
        provenance = {}

        def get(self, tensor, *, topology):
            assert tensor.shape == (8, 2, 4)
            assert topology["context_parallel_size"] == 2
            return operator

    parallel_state = SimpleNamespace(
        get_context_parallel_world_size=lambda: 2,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_group=lambda: "cp-group",
    )
    monkeypatch.setattr(megatron_operators, "_megatron_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(
        megatron_operators,
        "_require_attention_accelerator",
        lambda tensor: "cuda",
    )
    packed = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor([0, 8, 16], dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 8, 16], dtype=torch.int32),
    )
    query = torch.zeros(8, 2, 4, dtype=torch.bfloat16)
    key = torch.zeros(8, 1, 4, dtype=torch.bfloat16)

    output = MegatronAttentionOperator(handle=Handle())(
        SimpleNamespace(softmax_scale=0.5),
        query,
        key,
        key,
        None,
        packed_seq_params=packed,
        num_splits=1,
    )

    assert output.shape == (8, 8)
    assert len(calls) == 1
    assert [call["contract"].sharding.global_sequence_length for call in calls] == [
        8,
    ]
    assert calls[0]["query_position_ids"].tolist() == [
        [0, 1, 6, 7],
        [0, 1, 6, 7],
    ]


def test_megatron_attention_binds_rocm_core_and_schedule(monkeypatch):
    calls = []

    class Operator:
        def bind_accelerator_runtime(self, tensor, *, process_group=None):
            calls.append((tensor, process_group))

        def __call__(self, q, k, v, **kwargs):
            del k, v
            calls.append(kwargs)
            return SimpleNamespace(
                out=q.clone(),
                provenance={
                    "actual_backend": "rlkernel.rocm.attention.aiter_ck_ag_rs.v1",
                    "fallback": False,
                },
            )

    operator = Operator()

    class Handle:
        provenance = {}

        def get(self, tensor, *, topology):
            assert topology["context_parallel_size"] == 1
            return operator

    parallel_state = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setattr(megatron_operators, "_megatron_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(
        megatron_operators,
        "_require_attention_accelerator",
        lambda tensor: "rocm",
    )
    query = torch.zeros(4, 1, 2, 8, dtype=torch.bfloat16)
    key = torch.zeros(4, 1, 1, 8, dtype=torch.bfloat16)
    adapter = MegatronAttentionOperator(handle=Handle())

    output = adapter(SimpleNamespace(softmax_scale=0.25), query, key, key, None)

    assert output.shape == (4, 1, 16)
    assert calls[0] == (query, None)
    config = calls[1]["config"]
    assert config.strict_core_id == "rlkernel.attention.rocm.aiter_ck_dense_mha.v1"
    assert config.strict_schedule == "single_batch_aiter_ck_dense_mha_no_splitkv"
    assert calls[1]["communication_backend"] == "none"
    assert adapter.provenance["execution"]["runtime_platform"] == "rocm"


def test_vllm_attention_routes_paged_cache_to_rocm_runtime(monkeypatch):
    runtime_calls = []

    class Runtime:
        def forward_paged_with_lse(self, q, k, v, **kwargs):
            runtime_calls.append((q, k, v, kwargs))
            return SimpleNamespace(
                out=q.clone(),
                lse=torch.zeros(q.shape[:-1], dtype=torch.float32),
                provenance={
                    "actual_backend": "rlkernel.rocm.attention.aiter_ck_ag_rs.v1",
                    "fallback": False,
                },
            )

    class Operator:
        def bind_accelerator_runtime(self, tensor, *, process_group=None):
            assert process_group is None
            return Runtime()

    class Handle:
        provenance = {}

        def get(self, tensor, *, topology):
            assert topology["context_parallel_size"] == 1
            return Operator()

    monkeypatch.setattr(
        vllm_operators,
        "_require_attention_accelerator",
        lambda tensor: "rocm",
    )
    query = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    kv_cache = torch.zeros(2, 1, 4, 16, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[0]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        num_actual_tokens=1,
        max_seq_len=1,
    )
    impl = SimpleNamespace(head_size=8, num_heads=2, num_kv_heads=1, scale=8**-0.5)
    adapter = VllmAttentionOperator(handle=Handle())

    output = adapter(impl, object(), query, query, query, kv_cache, metadata)

    assert output.shape == (1, 16)
    assert len(runtime_calls) == 1
    assert runtime_calls[0][0].shape == (1, 2, 1, 8)
    assert torch.equal(runtime_calls[0][3]["cu_seqlens_q"], torch.tensor([0, 1]))
    assert torch.equal(runtime_calls[0][3]["kv_indptr"], torch.tensor([0, 1]))
    assert adapter.provenance["execution"]["runtime_platform"] == "rocm"
    assert (
        adapter.provenance["execution"]["materialization"]
        == "direct_vllm_paged_kv_to_aiter_batch_prefill_ck"
    )
    assert adapter.provenance["execution"]["dense_kv_materialized"] is False


def test_vllm_rocm_metadata_stays_on_device_and_is_reused_across_layers(monkeypatch):
    original_tolist = torch.Tensor.tolist
    tolist_calls = 0

    def counting_tolist(tensor):
        nonlocal tolist_calls
        tolist_calls += 1
        return original_tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    query = torch.zeros(2, 2, 8, dtype=torch.bfloat16)
    block_table = torch.tensor([[0], [1]], dtype=torch.int32)
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([3, 5], dtype=torch.int32),
        max_seq_len=5,
    )
    adapter = VllmAttentionOperator()
    first_layer = object()
    second_layer = object()

    first, _ = adapter._materialization_groups(
        metadata,
        query=query,
        block_table=block_table,
        block_size=8,
        num_actual=2,
        cache_owner=first_layer,
    )
    second, summary = adapter._materialization_groups(
        metadata,
        query=query,
        block_table=block_table,
        block_size=8,
        num_actual=2,
        cache_owner=second_layer,
    )

    assert first is second
    assert torch.equal(first[0]["seqused_k"], torch.tensor([3, 5], dtype=torch.int32))
    assert torch.equal(first[0]["cu_seqlens_q"], torch.tensor([0, 1, 2], dtype=torch.int32))
    assert torch.equal(first[0]["kv_indptr"], torch.tensor([0, 1, 2], dtype=torch.int32))
    assert tolist_calls == 0
    assert summary["metadata_reused_across_layers"] is True


def test_vllm_padded_graph_slots_read_inside_the_kv_cache():
    # Two live decode requests in a graph captured for four, padded the way vLLM pads them.
    query = torch.zeros(4, 2, 8, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
        seq_lens=torch.tensor([3, 9, 0, 0], dtype=torch.int32),
        max_seq_len=16,
    )
    block_table = torch.tensor([[4, 0], [5, 6], [-1, -1], [-1, -1]], dtype=torch.int32)

    (group,), _ = VllmAttentionOperator()._materialization_groups(
        metadata, query=query, block_table=block_table, block_size=8, num_actual=4
    )

    assert group["pages"].tolist() == [[4, 0], [5, 6], [0, 0], [0, 0]]
    assert group["seqused_k"].tolist() == [3, 9, 1, 1]
    assert group["pages"].is_contiguous()
    assert block_table[2:].eq(-1).all()


def test_vllm_current_flash_attention_kv_cache_layout_is_materialized():
    cache = torch.arange(2 * 3 * 4 * 10).reshape(2, 3, 4, 10)

    key, value = _vllm_kv_cache_views(cache, head_size=5)

    assert key.shape == (2, 4, 3, 5)
    assert value.shape == (2, 4, 3, 5)
    assert torch.equal(key, cache.transpose(1, 2)[..., :5])
    assert torch.equal(value, cache.transpose(1, 2)[..., 5:])


def test_vllm_rocm_native_kv_cache_with_two_heads_is_not_treated_as_pair_axis():
    cache = torch.arange(3 * 2 * 4 * 10).reshape(3, 2, 4, 10)

    key, value = _vllm_kv_cache_views(
        cache,
        head_size=5,
        num_kv_heads=2,
        platform="rocm",
    )

    assert key.shape == (3, 4, 2, 5)
    assert value.shape == (3, 4, 2, 5)
    assert torch.equal(key, cache.transpose(1, 2)[..., :5])
    assert torch.equal(value, cache.transpose(1, 2)[..., 5:])


def test_vllm_rocm_rlkernel_token_major_kv_cache_is_zero_copy():
    cache = torch.arange(3 * 4 * 2 * 10).reshape(3, 4, 2, 10)

    key, value = _vllm_kv_cache_views(
        cache,
        head_size=5,
        num_kv_heads=2,
        platform="rocm",
    )

    assert key.shape == (3, 4, 2, 5)
    assert value.shape == (3, 4, 2, 5)
    assert key.data_ptr() == cache.data_ptr()
    assert value.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
    assert torch.equal(key, cache[..., :5])
    assert torch.equal(value, cache[..., 5:])
    assert key.stride(1) >= key.size(2) * key.stride(2)


def test_vllm_rocm_kv_cache_pair_axis_is_materialized():
    cache = torch.arange(3 * 2 * 4 * 1 * 5).reshape(3, 2, 4, 1, 5)

    key, value = _vllm_kv_cache_views(
        cache,
        head_size=5,
        num_kv_heads=1,
        platform="rocm",
    )

    assert key.shape == (3, 4, 1, 5)
    assert value.shape == (3, 4, 1, 5)
    assert torch.equal(key, cache[:, 0])
    assert torch.equal(value, cache[:, 1])


def test_vllm_rocm_lhbnc_kv_cache_is_normalized_to_block_major():
    cache = torch.arange(2 * 1 * 3 * 4 * 5).reshape(2, 1, 3, 4, 5)

    key, value = _vllm_kv_cache_views(cache, head_size=5, num_kv_heads=1)

    assert key.shape == (3, 4, 1, 5)
    assert value.shape == (3, 4, 1, 5)
    assert torch.equal(key, cache[0].permute(1, 2, 0, 3))
    assert torch.equal(value, cache[1].permute(1, 2, 0, 3))


def test_vllm_rocm_flattened_kv_cache_is_unpacked():
    cache = torch.arange(3 * 2 * 4 * 15).reshape(3, 2, 4, 15)

    key, value = _vllm_kv_cache_views(
        cache,
        head_size=5,
        num_kv_heads=3,
        platform="rocm",
    )

    assert key.shape == (3, 4, 3, 5)
    assert value.shape == (3, 4, 3, 5)
    assert torch.equal(key.flatten(2), cache[:, 0])
    assert torch.equal(value.flatten(2), cache[:, 1])


def test_megatron_strict_attention_projections_install_without_debug_environment(
    monkeypatch,
):
    monkeypatch.setattr(megatron_runtime, "get_active_integration", lambda framework: object())
    monkeypatch.delenv("RL_KERNEL_MODEL_DEBUG_DIR", raising=False)

    class ColumnLinear:
        def __init__(self):
            self.allreduce_dgrad = True

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input.new_full((*input.shape[:-1], weight.shape[0]), -1)

    class RowLinear:
        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input.new_full((*input.shape[:-1], weight.shape[0]), -1)

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()

    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
    )
    attention = SelfAttention()
    value = torch.tensor([[1.0, 2.0]])
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    qkv = attention.linear_qkv._forward_impl(value, weight, bias=None)
    projection = attention.linear_proj._forward_impl(value, weight, bias=None)
    native = ColumnLinear()._forward_impl(value, weight, bias=None)

    assert torch.equal(qkv, torch.tensor([[1.0, 2.0, 3.0]]))
    assert torch.equal(projection, qkv)
    assert torch.equal(native, torch.full((1, 3), -1.0))
    assert attention.linear_qkv.allreduce_dgrad is False


def test_megatron_te_attention_projection_uses_injected_strict_tp_reduce(monkeypatch):
    monkeypatch.setattr(megatron_runtime, "get_active_integration", lambda framework: object())
    calls: list[torch.Tensor] = []

    class ColumnLinear:
        def __init__(self):
            self.layer_norm_weight = torch.ones(2)
            self.weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input @ weight.t()

        def forward(self, input):
            return self._forward_impl(input, self.weight), None

    class RowLinear:
        def __init__(self):
            self.weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input @ weight.t()

        def forward(self, input):
            return self._forward_impl(input, self.weight), None

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()

    def reduce_from_tp(value: torch.Tensor) -> torch.Tensor:
        calls.append(value)
        return value * 4

    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
        copy_to_tp=lambda value: value,
        reduce_from_tp=reduce_from_tp,
    )
    attention = SelfAttention()
    value = torch.tensor([[1.0, 2.0]])

    output, bias = attention.linear_proj.forward(value)

    assert bias is None
    assert len(calls) == 1
    assert torch.equal(calls[0], value)
    assert torch.equal(output, value * 4)


def test_megatron_attention_tp2_projection_reuses_canonical_tp4_subtrees(monkeypatch):
    monkeypatch.setattr(megatron_runtime, "get_active_integration", lambda framework: object())
    calls = []

    class ColumnLinear:
        def __init__(self):
            self.layer_norm_weight = torch.ones(4)
            self.weight = torch.eye(4)

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input @ weight.t()

        def forward(self, input):
            return self._forward_impl(input, self.weight), None

    class RowLinear:
        def __init__(self):
            self.weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input @ weight.t()

        def forward(self, input):
            return self._forward_impl(input, self.weight), None

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()

    def det_gemm(lhs, rhs):
        calls.append((lhs.clone(), rhs.clone()))
        return lhs @ rhs

    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "4")
    monkeypatch.setattr(
        "rl_engine.integrations.engines.train.megatron.runtime._module_tp_group",
        lambda module: object(),
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.train.megatron.runtime._tp_world_size",
        lambda group: 2,
    )
    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=det_gemm,
        copy_to_tp=lambda value: value,
        reduce_from_tp=lambda value: value,
    )
    attention = SelfAttention()
    value = torch.arange(4, dtype=torch.float32).reshape(1, 4)

    output, bias = attention.linear_proj.forward(value)

    assert bias is None
    assert torch.equal(output, value @ attention.linear_proj.weight.t())
    assert len(calls) == 2
    assert all(lhs.size(1) == 2 and rhs.size(0) == 2 for lhs, rhs in calls)


def test_megatron_strict_attention_projection_undo_restores_native_methods(monkeypatch):
    monkeypatch.setattr(megatron_runtime, "get_active_integration", lambda framework: object())

    class ColumnLinear:
        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input.new_full((*input.shape[:-1], weight.shape[0]), -1)

    class RowLinear:
        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input.new_full((*input.shape[:-1], weight.shape[0]), -2)

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()

    native = {
        (SelfAttention, "__init__"): SelfAttention.__init__,
        (ColumnLinear, "_forward_impl"): ColumnLinear._forward_impl,
        (RowLinear, "_forward_impl"): RowLinear._forward_impl,
    }
    markers = (
        _STRICT_ATTENTION_PATCH_MARKER,
        _STRICT_ATTENTION_COLUMN_FORWARD_MARKER,
        _STRICT_ATTENTION_ROW_FORWARD_MARKER,
    )
    value = torch.tensor([[1.0, 2.0]])
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    def patch():
        return _patch_strict_attention_projections(
            self_attention_cls=SelfAttention,
            column_linear_cls=ColumnLinear,
            row_linear_cls=RowLinear,
            det_gemm=lambda lhs, rhs: lhs @ rhs,
        )

    undo = patch()

    assert torch.equal(
        SelfAttention().linear_qkv._forward_impl(value, weight), torch.tensor([[1.0, 2.0, 3.0]])
    )
    assert patch() is None
    undo()

    for (owner, name), original in native.items():
        assert getattr(owner, name) is original
        assert not any(marker in vars(owner) for marker in markers)
    assert torch.equal(ColumnLinear()._forward_impl(value, weight), torch.full((1, 3), -1.0))
    assert torch.equal(RowLinear()._forward_impl(value, weight), torch.full((1, 3), -2.0))

    repatch_undo = patch()

    assert repatch_undo is not None
    repatch_undo()


@pytest.mark.parametrize(
    ("refused", "blocked"),
    [
        ("marker", _STRICT_ATTENTION_COLUMN_FORWARD_MARKER),
        ("attribute", "_forward_impl"),
    ],
)
def test_megatron_strict_attention_projection_mid_failure_leaves_no_markers(
    refused, blocked, monkeypatch
):
    monkeypatch.setattr(megatron_runtime, "get_active_integration", lambda framework: object())
    refused_once = [blocked]

    class RefuseColumnPatch(type):
        def __setattr__(cls, name, value):
            if name in refused_once:
                refused_once.remove(name)
                raise RuntimeError(f"column {refused} refused")
            super().__setattr__(name, value)

    class ColumnLinear(metaclass=RefuseColumnPatch):
        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input.new_full((*input.shape[:-1], weight.shape[0]), -1)

    class RowLinear:
        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input.new_full((*input.shape[:-1], weight.shape[0]), -2)

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()

    native = {
        (SelfAttention, "__init__"): SelfAttention.__init__,
        (ColumnLinear, "_forward_impl"): ColumnLinear._forward_impl,
        (RowLinear, "_forward_impl"): RowLinear._forward_impl,
    }
    markers = (
        _STRICT_ATTENTION_PATCH_MARKER,
        _STRICT_ATTENTION_COLUMN_FORWARD_MARKER,
        _STRICT_ATTENTION_ROW_FORWARD_MARKER,
    )
    value = torch.tensor([[1.0, 2.0]])
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    def patch():
        return _patch_strict_attention_projections(
            self_attention_cls=SelfAttention,
            column_linear_cls=ColumnLinear,
            row_linear_cls=RowLinear,
            det_gemm=lambda lhs, rhs: lhs @ rhs,
        )

    def assert_native():
        for (owner, name), original in native.items():
            assert getattr(owner, name) is original
            assert not any(marker in vars(owner) for marker in markers)

    # SelfAttention is patched first; the column replacement then fails either
    # at its marker or at the attribute itself, after the marker was stored.
    with pytest.raises(RuntimeError, match=f"column {refused} refused"):
        patch()

    assert_native()

    retry_undo = patch()

    assert torch.equal(
        SelfAttention().linear_qkv._forward_impl(value, weight), torch.tensor([[1.0, 2.0, 3.0]])
    )
    retry_undo()
    assert_native()


def test_failed_install_rollback_runs_every_undo_and_releases_readback(monkeypatch, tmp_path):
    class NativeAttention(torch.nn.Module):
        def forward(self, hidden):
            return hidden

    class FirstStrictSurface:
        pass

    class SecondStrictSurface:
        pass

    undone = []

    def patch_first_surface():
        FirstStrictSurface.forward = lambda self: "first"

        def undo():
            del FirstStrictSurface.forward
            undone.append("first")

        return undo

    def patch_second_surface():
        SecondStrictSurface.forward = lambda self: "second"

        def undo():
            undone.append("second")
            raise RuntimeError("undo failed")

        return undo

    def fail_hook_install(*args, **kwargs):
        raise RuntimeError("hook installation failed")

    released = []
    release_readback = FrameworkOperatorIntegration.release_readback

    def recording_release(self):
        released.append(self)
        release_readback(self)

    monkeypatch.setattr(megatron_runtime, "_patch_layer_alignment_diagnostics", patch_first_surface)
    monkeypatch.setattr(megatron_runtime, "_patch_strict_logp_output_layer", patch_second_surface)
    monkeypatch.setattr(megatron_runtime, "_patch_forward", fail_hook_install)
    monkeypatch.setattr(FrameworkOperatorIntegration, "release_readback", recording_release)
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="R/P")
    clear_active_integration("megatron")

    try:
        with pytest.raises(RuntimeError, match="hook installation failed") as excinfo:
            install_megatron_integration(plan, attention_classes=[NativeAttention], ffn_classes=[])
    finally:
        clear_active_integration("megatron")

    # The failing undo ran first and neither skipped the remaining undo nor
    # replaced the install failure.
    assert undone == ["second", "first"]
    assert not hasattr(FirstStrictSurface, "forward")
    assert not hasattr(NativeAttention, megatron_runtime._PATCH_MARKER)
    assert get_active_integration("megatron") is None
    if hasattr(excinfo.value, "add_note"):
        assert any("undo failed" in note for note in excinfo.value.__notes__)
    [integration] = released
    assert integration._readback_released is True
    assert integration._atexit_registered is False
    assert integration._persist_readback() is False
    assert list(tmp_path.iterdir()) == []


def test_megatron_strict_rms_norm_undo_does_not_shadow_an_inherited_forward():
    class NativeNorm:
        def forward(self, value):
            return value + 1

    class InheritedNorm(NativeNorm):
        pass

    undo = _patch_strict_te_rms_norm(InheritedNorm)

    assert undo is not None
    assert "forward" in vars(InheritedNorm)
    undo()

    assert "forward" not in vars(InheritedNorm)
    assert not [name for name in vars(InheritedNorm) if name.startswith("__rl_kernel_")]
    assert torch.equal(InheritedNorm().forward(torch.tensor([1.0])), torch.tensor([2.0]))


def test_megatron_deterministic_tp_reduce_keeps_identity_backward(monkeypatch):
    class Collective:
        def all_reduce(self, value):
            return value * 4

    monkeypatch.setattr(
        "rl_engine.distributed.algorithms.collectives.collective_for_group",
        lambda group, min_size_bytes: Collective(),
    )
    value = torch.tensor([1.0, 2.0], requires_grad=True)

    output = _deterministic_reduce_from_tensor_model_parallel_region(value, object())
    output.sum().backward()

    assert torch.equal(output, value.detach() * 4)
    assert torch.equal(value.grad, torch.ones_like(value))


def test_vllm_qwen3_strict_model_installs_without_debug_environment(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_MODEL_DEBUG_DIR", raising=False)

    class RMSNorm:
        def __init__(self):
            self.variance_size_override = None
            self.has_weight = True
            self.hidden_size = 2
            self.weight = torch.tensor([1.5, 0.5])
            self.variance_epsilon = 1e-6

        def forward_cuda(self, x, residual=None):
            del residual
            return x.new_full(x.shape, -1)

        def forward_native(self, x, residual=None):
            del residual
            return x.new_full(x.shape, -2)

    class LinearLayer:
        def __init__(self):
            self.weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    class LinearMethod:
        def apply(self, layer, x, bias=None):
            del bias
            return x.new_full((*x.shape[:-1], layer.weight.shape[0]), -1)

    class Attention:
        def __init__(self):
            self.qkv_proj = LinearLayer()
            self.o_proj = LinearLayer()

    _patch_qwen3_strict_model(
        rms_norm_cls=RMSNorm,
        linear_method_cls=LinearMethod,
        attention_cls=Attention,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
    )
    attention = Attention()
    method = LinearMethod()
    value = torch.tensor([[1.0, 2.0]])
    norm = RMSNorm()

    assert torch.equal(
        method.apply(attention.qkv_proj, value),
        torch.tensor([[1.0, 2.0, 3.0]]),
    )
    assert torch.equal(
        method.apply(LinearLayer(), value),
        torch.full((1, 3), -1.0),
    )
    assert torch.equal(
        norm.forward_cuda(value),
        torch.nn.functional.rms_norm(value, (2,), norm.weight, 1e-6),
    )


@pytest.mark.parametrize(
    "backend,expected_calls",
    [
        ("sm90", [(6, 4), (6, 4), (4, 4), (4, 4)]),
        ("cublaslt_nosplitk", [(12, 4), (4, 4), (4, 4)]),
    ],
)
def test_vllm_tp4_attention_projections_reuse_tp8_shards(monkeypatch, backend, expected_calls):
    if torch.version.hip is not None and backend == "cublaslt_nosplitk":
        pytest.skip("cuBLASLt projection scheduling is CUDA-only")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", backend)
    calls = []

    class RMSNorm:
        def __init__(self):
            self.variance_size_override = None
            self.has_weight = True
            self.weight = torch.ones(4)
            self.variance_epsilon = 1e-6

        def forward_cuda(self, x, residual=None):
            del residual
            return x

        def forward_native(self, x, residual=None):
            del residual
            return x

    class QKVLayer:
        tp_size = 4
        output_partition_sizes = [8, 2, 2]

        def __init__(self):
            self.weight = torch.arange(48, dtype=torch.float32).reshape(12, 4)

    class OutputLayer:
        tp_size = 4

        def __init__(self):
            self.weight = torch.arange(32, dtype=torch.float32).reshape(4, 8)

    class LinearMethod:
        def apply(self, layer, x, bias=None):
            del bias
            return x.new_full((*x.shape[:-1], layer.weight.shape[0]), -1)

    class Attention:
        def __init__(self):
            self.qkv_proj = QKVLayer()
            self.o_proj = OutputLayer()

    class DeterministicGemm:
        @staticmethod
        def linear(lhs, weight, out=None):
            calls.append(tuple(weight.shape))
            result = lhs @ weight.t()
            if out is not None:
                out.copy_(result)
                return out
            return result

    class Collective:
        backend_id = "test.fixed_tree"
        _handle = 1

        @staticmethod
        def prepare_direct_staging_views(shapes, dtype):
            list(shapes)
            del dtype

        @staticmethod
        def direct_staging_view(shape, dtype):
            del shape, dtype
            return None

    coordinator = SimpleNamespace(device_group=object())
    vllm_module = ModuleType("vllm")
    distributed_module = ModuleType("vllm.distributed")
    parallel_state_module = ModuleType("vllm.distributed.parallel_state")
    parallel_state_module.get_tp_group = lambda: coordinator
    distributed_module.parallel_state = parallel_state_module
    vllm_module.distributed = distributed_module
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed_module)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        parallel_state_module,
    )
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "8")
    monkeypatch.setenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "4")
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.runtime.collective_for_group",
        lambda group: Collective(),
    )

    _patch_qwen3_strict_model(
        rms_norm_cls=RMSNorm,
        linear_method_cls=LinearMethod,
        attention_cls=Attention,
        det_gemm=DeterministicGemm(),
    )
    attention = Attention()
    method = LinearMethod()
    hidden = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    attention_core = torch.arange(8, dtype=torch.float32).reshape(1, 8)

    qkv = method.apply(attention.qkv_proj, hidden)
    output = method.apply(attention.o_proj, attention_core)

    assert torch.equal(qkv, hidden @ attention.qkv_proj.weight.t())
    assert torch.equal(output, attention_core @ attention.o_proj.weight.t())
    assert calls == expected_calls


def test_vllm_rocm_rotary_reuses_one_table_for_query_and_key(monkeypatch):
    calls = []

    class FakeOperator:
        def build_position_table(self, max_positions, head_size, *, device, theta):
            calls.append(("table", max_positions, head_size))
            return torch.ones(8, 2), torch.zeros(8, 2)

        def forward_token_major(self, value, positions, cos, sin, *, head_dim):
            calls.append(("apply", tuple(value.shape), cos, sin))
            return value + 1

    class Rotary:
        head_size = 4
        rotary_dim = 4
        max_position_embeddings = 8

        def forward_cuda(self, positions, query, key=None):
            return query, key

    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        "rl_engine.backends.rocm.rope.rope.RocmDeterministicRoPEOp",
        FakeOperator,
    )
    _patch_strict_rocm_rotary_embedding(Rotary)
    rotary = Rotary()
    positions = torch.tensor([7, 2])
    query = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    key = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    query_out, key_out = rotary.forward_cuda(positions, query, key)
    assert torch.equal(query_out, query + 1)
    assert torch.equal(key_out, key + 1)
    assert calls[0] == ("table", 8, 4)
    assert calls[1][2] is calls[2][2]
    assert calls[1][3] is calls[2][3]

    query_only, absent_key = rotary.forward_cuda(positions, query)
    assert torch.equal(query_only, query + 1)
    assert absent_key is None
    assert [call[0] for call in calls] == ["table", "apply", "apply", "apply"]
    assert calls[3][2] is calls[1][2]


def test_vllm_logp_replaces_every_duplicate_sampled_token_column():
    logprobs_type = namedtuple(
        "LogprobsTensors",
        ("logprob_token_ids", "logprobs", "selected_token_ranks"),
    )

    @dataclass(frozen=True)
    class SamplerResult:
        sampled_token_ids: torch.Tensor
        logprobs_tensors: object

    operator = VllmLogpOperator(lambda *_args, **_kwargs: None)
    result = SamplerResult(
        sampled_token_ids=torch.tensor([[7], [8]]),
        logprobs_tensors=logprobs_type(
            logprob_token_ids=torch.tensor([[7, 7], [8, 9]]),
            logprobs=torch.tensor([[-0.1, -0.1], [-0.2, -0.3]]),
            selected_token_ranks=torch.tensor([1, 2]),
        ),
    )

    updated = operator._replace_sampled_value(
        result,
        token_ids=torch.tensor([7, 8]),
        selected=torch.tensor([-1.25, -2.5]),
        provenance={},
    )

    assert torch.equal(
        updated.logprobs_tensors.logprobs,
        torch.tensor([[-1.25, -1.25], [-2.5, -0.3]]),
    )


def _cp1_contract(tokens: int) -> AttentionContract:
    return AttentionContract(
        role=AttentionRole.TRAIN,
        mode=AttentionMode.PREFILL,
        dtype=AttentionDType.BF16,
        batch_size=1,
        query_sequence_length=tokens,
        head_dim=4,
        causal=True,
        causal_offsets=(0,),
        sharding=ShardingSpec(
            tp_rank=0,
            tp_world_size=1,
            cp_rank=0,
            cp_world_size=1,
            global_q_heads=2,
            global_kv_heads=1,
            local_q_head_start=0,
            local_q_heads=2,
            local_kv_head_start=0,
            local_kv_heads=1,
            global_sequence_length=tokens,
            local_sequence_length=tokens,
            global_block_indices=(0,),
            global_block_token_starts=(0,),
            local_block_offsets=(0, tokens),
        ),
        reduction=ReductionSpec(),
    )


def test_strict_cuda_runtime_pins_training_to_single_query_prefixes(monkeypatch):
    calls: list[tuple[int, int, bool]] = []

    class Core:
        core_id = STRICT_ATTENTION_PRODUCTION_CORE_ID
        strict_schedule = STRICT_ATTENTION_FA4_SCHEDULE_ID

        def forward_bshd_with_lse(self, q, k, v, *, causal, **kwargs):
            del v, kwargs
            calls.append((q.size(1), k.size(1), causal))
            return SimpleNamespace(
                out=q.clone(),
                lse=torch.zeros((q.size(0), q.size(2), q.size(1)), dtype=torch.float32),
                provenance={"actual_backend": "fake.cuda.fa4"},
            )

    monkeypatch.setattr(
        StrictCUDAAttentionRuntime, "_require_nvidia_cuda", lambda self, tensor: None
    )
    runtime = StrictCUDAAttentionRuntime(core=Core(), communication=object())
    q = torch.zeros(1, 2, 4, 4, dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 4, 4, dtype=torch.bfloat16)
    positions = torch.arange(4).unsqueeze(0)

    result = runtime.forward_with_lse(
        q,
        k,
        k,
        contract=_cp1_contract(4),
        causal=True,
        scale=0.5,
        cp_world_size=1,
        query_position_ids=positions,
        key_position_ids=positions,
    )

    assert calls == [(4, 4, True)]
    assert result.provenance["query_schedule"] == "full_sequence_causal_single_launch"


class _ReadbackOperator:
    backend_id = "rlkernel.attention.test"

    def __init__(self, provenance):
        self.provenance = provenance

    def __call__(self, value):
        return value


@pytest.mark.parametrize(
    ("provenance", "match"),
    [
        ({"runtime_platform": "cpu"}, "non-cuda"),
        ({"runtime_platform": "cuda", "actual_backend": "triton.attention"}, "triton"),
        ({"runtime_platform": "cuda", "triton_used": True}, "triton"),
    ],
)
def test_strict_readback_rejects_non_cuda_and_triton(provenance, match):
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={"attention": _ReadbackOperator(provenance)},
    )
    integration.record_installed_hook("attention", "test.attention")
    integration.execute("attention", lambda value: value, "x")

    with pytest.raises(RuntimeError, match=match):
        integration.assert_strict_ready()


def test_strict_readback_accepts_cuda_without_triton():
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={
            "attention": _ReadbackOperator(
                {
                    "runtime_platform": "cuda",
                    "actual_backend": "rlkernel.cuda.fa4",
                    "triton_used": False,
                }
            )
        },
    )
    integration.record_installed_hook("attention", "test.attention")
    integration.execute("attention", lambda value: value, "x")

    integration.assert_strict_ready()


def test_strict_readback_accepts_rocm_without_triton():
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={
            "attention": _ReadbackOperator(
                {
                    "runtime_platform": "rocm",
                    "actual_backend": "rlkernel.rocm.attention.aiter_ck_ag_rs.v1",
                    "triton_used": False,
                }
            )
        },
    )
    integration.record_installed_hook("attention", "test.attention")
    integration.execute("attention", lambda value: value, "x")

    integration.assert_strict_ready()


def test_strict_readback_preserves_rejected_candidates_and_detects_triton_execution():
    prior_rejections = [
        "TRITON_ATTENTION: backend_id=triton-attention does not match "
        "requested_backend=rlkernel.cuda.fa4"
    ]
    result_provenance = {
        "runtime_platform": "cuda",
        "actual_backend": "rlkernel.cuda.fa4",
        "prior_rejections": prior_rejections,
    }

    def attention(value):
        return SimpleNamespace(context=value, provenance=result_provenance)

    attention.provenance = {"provider": dict(result_provenance)}
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={"attention": attention},
    )
    integration.record_installed_hook("attention", "test.attention")
    integration.execute("attention", lambda value: value, "x")
    integration.assert_strict_ready()

    provenance = integration.readback()["operators"]["attention"]["provenance"]
    assert provenance["provider"]["prior_rejections"] == prior_rejections
    assert provenance["result"]["prior_rejections"] == prior_rejections

    result_provenance["actual_backend"] = "triton.attention"
    integration.execute("attention", lambda value: value, "x")
    with pytest.raises(RuntimeError, match="triton"):
        integration.assert_strict_ready()


def test_production_readback_infers_platform_from_real_execution_tensors():
    plan = IntegrationPlan.from_case_ids(attention="P/P")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={},
    )
    value = torch.zeros(2)

    integration.execute("attention", lambda tensor: tensor + 1, value)

    readback = integration.readback()["operators"]["attention"]
    assert readback["implementation"] == "production"
    assert readback["provenance"]["runtime_platform"] == "cpu"


def test_production_readback_uses_structural_result_provenance():
    plan = IntegrationPlan.from_case_ids(logp="P/P")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={},
    )
    request = SimpleNamespace(logits=torch.zeros(2, 4), target_ids=torch.zeros(2))

    def native(actual_request):
        return SimpleNamespace(
            logp=actual_request.logits[:, :1],
            provenance={"actual_backend": "production.logp.test"},
        )

    integration.execute("logp", native, request)

    provenance = integration.readback()["operators"]["logp"]["provenance"]
    assert provenance["actual_backend"] == "production.logp.test"
    assert provenance["runtime_platform"] == "cpu"


@pytest.mark.parametrize(
    ("execution_mode", "evidence", "match"),
    [
        ("eager", {"actual_backend": "megatron.production.logp"}, "actual_backend"),
        ("eager", {"actual_backend": 0}, "actual_backend"),
        ("eager", {"fallback_used": True}, "fallback_used"),
        ("eager", {"fallback_used": 0}, "fallback_used"),
        ("compiled_hip_graph", {}, "execution_mode"),
    ],
)
def test_strict_ready_rejects_contradictory_execution_evidence(
    monkeypatch, execution_mode, evidence, match
):
    operator = _ReadbackOperator({"runtime_platform": "cuda"})
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={"logp": operator},
        readback_dir="",
    )
    integration.record_installed_hook("logp", "test.logp")
    integration.record_execution("logp", operator)
    snapshot = integration.readback()
    record = snapshot["operators"]["logp"]
    record["backend_id"] = "rlkernel.adapter"
    record["execution_mode"] = execution_mode
    record["provenance"].update(evidence)
    monkeypatch.setattr(integration, "readback", lambda: snapshot)

    with pytest.raises(RuntimeError, match=match):
        integration.assert_strict_ready()
