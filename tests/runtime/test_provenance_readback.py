# SPDX-License-Identifier: Apache-2.0
"""CPU tests for model-neutral QW4-39 readback primitives and helpers."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

from rl_engine.runtime.provenance import readback as rb


def _probe(**overrides):
    values = dict(
        platform="cuda",
        architecture="sm90",
        device_type="cuda",
        device_name="NVIDIA H100",
        device_index=0,
        torch_version="2.15.0",
        hip_version=None,
        cuda_available=True,
        device_count=1,
        distributed_available=True,
        distributed_initialized=False,
        world_size=1,
        rank=0,
        current_device=lambda: 0,
        get_rank=lambda group: 0,
        get_world_size=lambda group: 1,
        get_backend=lambda group: "gloo",
        get_process_group_ranks=lambda group: [0],
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_tensor_observation_contract():
    t = torch.zeros(2, 3, dtype=torch.bfloat16)
    obs = rb.TensorObservation.from_tensor(t)
    assert obs.shape == (2, 3)
    assert obs.dtype == "bfloat16"
    assert obs.device == "cpu"
    assert obs.is_contiguous is True
    assert obs.storage_kind == "live"
    assert rb.TensorObservation.from_dict(obs.to_dict()) == obs

    meta = rb.TensorObservation.metadata(shape=[160_003_584, 128], dtype="bfloat16", device="cpu")
    assert meta.storage_kind == "metadata"
    assert meta.to_dict()["shape"] == [160_003_584, 128]

    with pytest.raises(ValueError):
        rb.TensorObservation((1,), "float8_e4m3fnuz", "cuda:0", True, "live")
    with pytest.raises(ValueError):
        rb.TensorObservation((1,), "bfloat16", "gpu:0", True, "live")
    with pytest.raises(ValueError):
        rb.TensorObservation.from_dict({**obs.to_dict(), "extra": 1})


def test_sp_layout_factory_and_digest():
    members = [2, 0, 1]
    mapping = {
        "sp_rank": 1,
        "sp_size": 3,
        "total_tokens": 5,
        "shard_lengths": [0, 2, 3],
        "local_token_start": 0,
        "local_token_end": 2,
    }
    layout = rb.SpLayoutReadback.from_mapping(mapping, sp_members=members)
    assert layout.shard_lengths == (0, 2, 3)
    payload = {
        **mapping,
        "shard_lengths": [0, 2, 3],
        "sp_members": members,
    }
    assert (
        layout.cross_rank_sha256 == hashlib.sha256(rb.canonical_json(payload).encode()).hexdigest()
    )
    assert rb.SpLayoutReadback.from_dict(layout.to_dict()) == layout

    with pytest.raises(ValueError):
        rb.SpLayoutReadback.from_mapping(mapping, sp_members=[0, 1])
    with pytest.raises(ValueError):
        rb.SpLayoutReadback.from_mapping(
            {**mapping, "cross_rank_sha256": layout.cross_rank_sha256},
            sp_members=members,
        )
    with pytest.raises(ValueError):
        rb.SpLayoutReadback.from_mapping({**mapping, "local_token_start": 1}, sp_members=members)
    with pytest.raises(ValueError):
        rb.SpLayoutReadback.from_dict({**layout.to_dict(), "sp_members": members})


def test_read_topology_uninitialized_sentinel_and_validation():
    groups = {axis: None for axis in rb.TOPOLOGY_AXES}
    topology = rb.read_qwen4_topology(groups=groups, probe=_probe())
    assert topology.world_size == 1 and topology.rank == 0
    assert topology.distributed_initialized is False
    assert topology.sp_layout is None
    for axis in rb.TOPOLOGY_AXES:
        axis_value = topology.groups[axis]
        assert axis_value.to_dict() == {
            "size": 1,
            "rank": 0,
            "transport": "none",
            "members": [],
        }
    assert rb.RuntimeTopologyReadback.from_dict(topology.to_dict()) == topology

    with pytest.raises(ValueError):
        rb.read_qwen4_topology(
            groups=groups,
            sp_layout=rb.SpLayoutReadback.from_mapping(
                {
                    "sp_rank": 0,
                    "sp_size": 2,
                    "total_tokens": 1,
                    "shard_lengths": [1, 0],
                    "local_token_start": 0,
                    "local_token_end": 1,
                },
                sp_members=[0, 1],
            ),
            probe=_probe(),
        )
    with pytest.raises(ValueError):
        rb.read_qwen4_topology(groups=groups, probe=_probe(cuda_available=False))
    with pytest.raises(ValueError):
        rb.read_qwen4_topology(groups=groups, probe=_probe(platform="rocm", architecture="gfx942"))
    with pytest.raises(ValueError):
        rb.read_qwen4_topology(
            groups=groups,
            probe=_probe(architecture="bad"),
        )


def test_read_topology_explicit_group_order_and_sp_layout():
    def fake_group_probe(**overrides):
        return _probe(
            distributed_initialized=True,
            world_size=2,
            rank=0,
            get_rank=lambda group: 0,
            get_world_size=lambda group: 2,
            get_backend=lambda group: "NCCL:0",
            get_process_group_ranks=lambda group: [0, 1],
            **overrides,
        )

    layout = rb.SpLayoutReadback.from_mapping(
        {
            "sp_rank": 0,
            "sp_size": 2,
            "total_tokens": 3,
            "shard_lengths": [1, 2],
            "local_token_start": 0,
            "local_token_end": 1,
        },
        sp_members=[0, 1],
    )
    groups = {axis: None for axis in rb.TOPOLOGY_AXES}
    groups["sp"] = object()
    topology = rb.read_qwen4_topology(groups=groups, sp_layout=layout, probe=fake_group_probe())
    assert topology.groups["sp"].transport == "nccl"
    assert topology.groups["sp"].members == (0, 1)
    expected = hashlib.sha256(
        rb.canonical_json(
            {
                "sp_rank": 0,
                "sp_size": 2,
                "total_tokens": 3,
                "shard_lengths": [1, 2],
                "local_token_start": 0,
                "local_token_end": 1,
                "sp_members": [0, 1],
            }
        ).encode()
    ).hexdigest()
    assert rb.canonical_sp_layout_sha256(topology) == expected

    # Members are kept in group-rank order, not sorted.
    order_probe = _probe(
        distributed_initialized=True,
        world_size=3,
        rank=2,
        get_rank=lambda group: 1,
        get_world_size=lambda group: 3,
        get_backend=lambda group: "nccl",
        get_process_group_ranks=lambda group: [0, 2, 1],
        device_count=2,
    )
    groups3 = {axis: None for axis in rb.TOPOLOGY_AXES}
    groups3["tp"] = object()
    topology3 = rb.read_qwen4_topology(groups=groups3, probe=order_probe)
    assert topology3.groups["tp"].members == (0, 2, 1)


def test_read_topology_real_gloo_single_rank():
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed unavailable")
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False) as handle:
        store_path = handle.name
    os.unlink(store_path)
    try:
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"file://{store_path}",
            rank=0,
            world_size=1,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"gloo init unavailable: {exc}")
    try:
        group = torch.distributed.new_group(ranks=[0], backend="gloo")
        probe = _probe(
            distributed_initialized=True,
            distributed_available=True,
            world_size=1,
            rank=0,
            get_rank=lambda g: torch.distributed.get_rank(g),
            get_world_size=lambda g: torch.distributed.get_world_size(g),
            get_backend=lambda g: torch.distributed.get_backend(g),
            get_process_group_ranks=lambda g: list(torch.distributed.get_process_group_ranks(g)),
        )
        groups = {axis: None for axis in rb.TOPOLOGY_AXES}
        groups["fsdp"] = group
        topology = rb.read_qwen4_topology(groups=groups, probe=probe)
        assert topology.groups["fsdp"].members == (0,)
        assert topology.groups["fsdp"].transport == "gloo"
    finally:
        torch.distributed.destroy_process_group()
        if os.path.exists(store_path):
            os.unlink(store_path)


def test_flattening_rules_and_collisions():
    payload = {
        "none": None,
        "empty_map": {},
        "empty_list": [],
        "fallback_reasons": [],
        "bool": True,
        "int": 3,
        "float": 1.5,
        "non_ascii": "é",
        "semantic_instance": {"b": 2, "a": 1},
        "deterministic_projection": {"x": 1},
        "execution": {
            "operator": {"actual_backend": "kernel.v1"},
            "sequences": [{"operator": {"actual_backend": "kernel.v1"}}],
            "captured_attention_phases": ["decode", "prefill"],
        },
        "provider": {"contract": {"sharding": {"rank": 0}}},
        "big_list": [[1], [2]],
    }
    flat = rb.flatten_provenance(payload, source="vime")
    assert "vime.none" not in flat
    assert "vime.empty_map" not in flat
    assert flat["vime.empty_list"] == "[]"
    assert "vime.fallback_reasons" not in flat
    assert flat["vime.bool"] == "true"
    assert flat["vime.non_ascii"] == '"\\u00e9"'
    assert flat["vime.semantic_instance_sha256"] == rb.sha256_hex(payload["semantic_instance"])
    assert flat["vime.deterministic_projection_sha256"] == rb.sha256_hex(
        payload["deterministic_projection"]
    )
    assert flat["vime.execution.operator.actual_backend"] == "kernel.v1"
    assert flat["vime.execution.sequences_sha256"] == rb.sha256_hex(
        payload["execution"]["sequences"]
    )
    assert flat["vime.execution.captured_attention_phases"] == '["decode","prefill"]'
    assert flat["vime.provider.contract.sharding_sha256"] == rb.sha256_hex(
        payload["provider"]["contract"]["sharding"]
    )
    assert flat["vime.big_list_sha256"] == rb.sha256_hex(payload["big_list"])
    with pytest.raises(ValueError):
        rb.flatten_provenance({"a.b": 1, "a": {"b": 2}}, source="x")
    with pytest.raises(ValueError):
        rb.flatten_provenance({"bad": {1, 2}}, source="x")


def test_classifiers_and_recipe_validation():
    assert rb.is_reference_like("pytorch-deterministic-cp-attention-reference")
    assert rb.is_reference_like("torch_distributed_balanced_tree")
    assert rb.is_reference_like("rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp")
    assert not rb.is_reference_like("rl_engine.ops.ffn.qwen3.Qwen3FFNOp")
    assert not rb.is_reference_like("aten.ple_hash.cuda")
    assert not rb.is_reference_like("qwen4.qsa.attention")

    assert rb.is_raw_module_or_class_path("rl_engine.ops.ffn.qwen3.Qwen3FFNOp")
    assert rb.is_raw_module_or_class_path("DetGemmOp")
    assert rb.is_operator_id("rlkernel.det_gemm.sm90.v1")
    assert not rb.is_operator_id("rl_engine.ops.ffn.qwen3.Qwen3FFNOp")
    assert not rb.is_operator_id("Upper.case")

    assert rb.validate_kv_recipe_id("e4m3-per16/rounding-v1")
    assert not rb.validate_kv_recipe_id("e4m3-per16/")
    assert not rb.validate_kv_recipe_id("e4m3-per16/reference")
    assert not rb.validate_kv_recipe_id("e4m3-per15/rounding-v1")
    assert rb.is_valid_namespaced_recipe_id("e4m3-per16/qwen4-v1")
    assert not rb.is_valid_namespaced_recipe_id("placeholder")

    assert rb.is_selector_dependent_aux_key("dispatch.attention_phase")
    assert rb.is_selector_dependent_aux_key("dispatch.pcp_cp_rank")
    assert rb.is_selector_dependent_aux_key("dispatch.actual_backend_source")
    assert not rb.is_selector_dependent_aux_key("operator_readback.execution_mode")

    assert rb.platform_token_mismatch("rlkernel.det_gemm.sm90.v1", "cuda") is False
    assert rb.platform_token_mismatch("rlkernel.det_gemm.sm90.v1", "rocm") is True
    assert rb.platform_token_mismatch("aiter.rocm.kernel", "cuda") is True
    assert rb.platform_token_mismatch("aten.ple_hash.rocm", "rocm") is False


def test_fallback_scan_and_backend_extraction():
    fallback, reasons = rb.scan_fallback(
        {
            "fallback": False,
            "nested": {"fallback_reason": "used native"},
            "prior_rejections": ["bad backend"],
        }
    )
    assert fallback is True
    assert reasons == ("used native",)
    assert rb.scan_fallback({"fallback": "no", "fallback_reasons": []}) == (False, ())
    assert rb.scan_fallback({"fallback_used": "true"})[0] is True

    vllm_ffn = {
        "interface": "vllm.qwen3.mlp.forward",
        "execution": {
            "actual_backend": "rlkernel.cuda.det_gemm_swiglu",
            "gemm_backend": "rlkernel.det_gemm.sm90.v1",
        },
    }
    assert rb.extract_actual_backend(vllm_ffn, role="gemm") == (
        "rlkernel.det_gemm.sm90.v1",
        "execution.gemm_backend",
    )
    assert rb.extract_actual_backend(vllm_ffn, role="moe.router") == (
        "rlkernel.cuda.det_gemm_swiglu",
        "execution.actual_backend",
    )
    packed = {
        "execution": {
            "sequences": [
                {"operator": {"actual_backend": "core.v1"}},
                {"operator": {"actual_backend": "core.v1"}},
            ],
            "actual_backend": "outer.v1",
        }
    }
    assert rb.extract_actual_backend(packed, role="qsa.attention.decode") == (
        "core.v1",
        "execution.sequences[*].operator.actual_backend",
    )
    partial = {
        "execution": {
            "sequences": [
                {"operator": {"actual_backend": "core.v1"}},
                {"operator": {}},
            ]
        }
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(partial, role="qsa.attention.decode")
    conflict = {
        "execution": {
            "sequences": [
                {"operator": {"actual_backend": "a.v1"}},
                {"operator": {"actual_backend": "b.v1"}},
            ]
        }
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(conflict, role="qsa.attention.decode")


def test_extract_actual_backend_conflicts_and_wrapper_relation():
    top = {
        "actual_backend": "rlkernel.cuda.core.v1",
        "execution": {"operator": {"actual_backend": "torch.reference"}},
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(top, role="qsa.attention.decode")

    sequence_conflict = {
        "actual_backend": "rlkernel.cuda.core.v1",
        "execution": {
            "sequences": [
                {"operator": {"actual_backend": "core.a.v1"}},
                {"operator": {"actual_backend": "core.b.v1"}},
            ]
        },
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(sequence_conflict, role="qsa.attention.decode")

    sequence_reference = {
        "actual_backend": "rlkernel.cuda.core.v1",
        "execution": {"sequences": [{"operator": {"actual_backend": "torch.reference"}}]},
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(sequence_reference, role="qsa.attention.decode")

    capability_conflict = {
        "actual_backend": "rlkernel.cuda.core.v1",
        "capability": {"backend_id": "rlkernel.cuda.other.v1"},
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(capability_conflict, role="gemm")

    wrapper_reference = {
        "execution": {
            "actual_backend": "torch.reference",
            "operator": {"actual_backend": "rlkernel.cuda.core.v1"},
        }
    }
    with pytest.raises(ValueError):
        rb.extract_actual_backend(wrapper_reference, role="qsa.attention.decode")

    consistent = {
        "actual_backend": "rlkernel.cuda.core.v1",
        "capability": {"backend_id": "rlkernel.cuda.core.v1"},
        "execution": {"operator": {"actual_backend": "rlkernel.cuda.core.v1"}},
    }
    assert rb.extract_actual_backend(consistent, role="qsa.attention.decode") == (
        "rlkernel.cuda.core.v1",
        "actual_backend",
    )
    wrapper_ok = {
        "execution": {
            "actual_backend": "rlkernel.cuda.attention.wrapper.v1",
            "operator": {"actual_backend": "rlkernel.cuda.attention.core.v1"},
        }
    }
    assert rb.extract_actual_backend(wrapper_ok, role="qsa.attention.decode") == (
        "rlkernel.cuda.attention.core.v1",
        "execution.operator.actual_backend",
    )


def test_fallback_scan_plural_nested_and_merge():
    assert rb.scan_fallback({"fallback_reasons": ["backend failed"]}) == (
        True,
        ("backend failed",),
    )
    assert rb.scan_fallback({"fallback_reasons": [["nested a"], ["nested b", "nested a"], []]}) == (
        True,
        ("nested a", "nested b"),
    )
    assert rb.scan_fallback({"fallback_reasons": []}) == (False, ())
    merged = {
        "first": {"fallback_reasons": ["reason one", "shared reason"]},
        "second": [
            {"fallback_reason": "shared reason"},
            {"fallback_reasons": ("reason two", "")},
        ],
    }
    assert rb.scan_fallback(merged) == (
        True,
        ("reason one", "reason two", "shared reason"),
    )
    assert rb.scan_fallback({"fallback": False, "fallback_reasons": ["x"]}) == (
        True,
        ("x",),
    )
    assert rb.scan_fallback({"fallback_reasons": [{"reason": "nested mapping reason"}]}) == (
        True,
        ("nested mapping reason",),
    )
    assert rb.scan_fallback({"fallback_reasons": [{"code": "E1"}]}) == (
        True,
        ('{"code":"E1"}',),
    )


def test_split_policy_and_head_sharding_raw_parsing():
    raw_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode=None,
        requested_split_size=-1,
        actual_mode=None,
        actual_split_size=None,
        splits=0,
        boundaries=((1, 1),),
        total_units=None,
        merge_order="bad",
        downcast_at="bad",
        source="reference",
        fallback=False,
        fallback_reasons=(),
    )
    assert rb.SplitPolicyReadback.from_dict(raw_split.to_dict()) == raw_split
    with pytest.raises(ValueError):
        rb.SplitPolicyReadback(
            split_kind="bad",
            requested_mode=None,
            requested_split_size=None,
            actual_mode=None,
            actual_split_size=None,
            splits=None,
            boundaries=None,
            total_units=None,
            merge_order=None,
            downcast_at=None,
            source=None,
            fallback=False,
            fallback_reasons=(),
        )
    head = rb.HeadShardingReadback(16, 4, (0, 1, 2, 3), "tp", 1, "contiguous")
    assert rb.HeadShardingReadback.from_dict(head.to_dict()) == head
    with pytest.raises(ValueError):
        rb.HeadShardingReadback(16, 4, (0, 1, 2, 3), "tp", 1, "cyclic")


def test_default_topology_probe_distributed_failure_is_explicit(monkeypatch):
    import torch

    def fail_probe():
        raise RuntimeError("distributed probe failed")

    monkeypatch.setattr(torch.distributed, "is_initialized", fail_probe)
    with pytest.raises(ValueError):
        rb._DefaultTopologyProbe()


def test_review4_normalized_field_helpers_and_aliases():
    assert rb.normalize_field_segments(" Dispatch.Attention_Phase ") == (
        "dispatch",
        "attention_phase",
    )
    assert rb.normalize_field_key("Vime.Execution.Mode") == "vime.execution.mode"
    for key in (
        "dispatch.attention_phase",
        "Dispatch.Attention_Phase",
        "DISPATCH.ATTENTION_PHASE",
        "dispatch.pcp_cp_rank",
        "Dispatch.PCP_CP_RANK",
        "dispatch.actual_backend_source",
        "Dispatch.Actual_Backend_Source",
        "vime.request.ATTENTION_PHASE",
        "vime.framework_layout",
        "vime.Execution.MODE",
    ):
        assert rb.is_selector_dependent_aux_key(key), key
    for key in ("operator_readback.execution_mode", "vime.request.mode_extra"):
        assert not rb.is_selector_dependent_aux_key(key), key

    assert rb.has_malformed_field_segments("a..b")
    assert rb.has_malformed_field_segments(".a")
    assert not rb.has_malformed_field_segments("execution.operator.actual_backend")
    assert [
        path
        for path, _ in rb.iter_normalized_mapping_entries(
            {"Execution.Operator": {"Actual_Backend": "core.v1"}}
        )
    ] == [
        ("execution", "operator"),
        ("execution", "operator", "actual_backend"),
    ]
    assert [
        path
        for path, _ in rb.iter_normalized_mapping_entries(
            {"execution": {"sequences": [{"operator": {"actual_backend": "core.v1"}}]}}
        )
    ] == [
        ("execution",),
        ("execution", "sequences"),
        ("execution", "sequences", "0", "operator"),
        ("execution", "sequences", "0", "operator", "actual_backend"),
    ]
    with pytest.raises(ValueError, match="malformed"):
        rb.collect_dotted_path_evidence(
            {"operator..actual_backend": "other.v1"}, "operator.actual_backend"
        )
    matches = rb.collect_dotted_path_evidence(
        {"Operator": {"Actual_Backend": "core.v1"}}, "operator.actual_backend"
    )
    assert matches == [("Operator.Actual_Backend", "core.v1")]
    matches = rb.collect_dotted_path_evidence(
        {"operator.actual_backend": "core.v1"}, "operator.actual_backend"
    )
    assert matches == [("operator.actual_backend", "core.v1")]
    with pytest.raises(ValueError, match="malformed"):
        rb.collect_dotted_path_evidence(
            {"operator.actual_backend.note": "core.v1"}, "operator.actual_backend"
        )

    base = {
        "actual_backend": "core.v1",
        "execution": {
            "sequences": [
                {"operator": {"Actual_Backend": "core.v1"}},
                {"operator.actual_backend": "core.v1"},
                {"Actual_Backend": "core.v1"},
            ]
        },
    }
    assert rb.extract_actual_backend(base, role="gemm") == (
        "core.v1",
        "actual_backend",
    )
    for sequence in (
        {"operator": {"Actual_Backend": "other.v1"}},
        {"operator.actual_backend": "other.v1"},
        {"operator..actual_backend": "other.v1"},
        {"Actual_Backend": "other.v1"},
        {"operator": {"actual_backend": "core.v1", "Actual_Backend": "other.v1"}},
        {"operator": {"actual_backend": "core.v1"}, "operator.actual_backend": "other.v1"},
    ):
        with pytest.raises(ValueError, match="backend|conflict"):
            rb.extract_actual_backend(
                {
                    "actual_backend": "core.v1",
                    "execution": {"sequences": [sequence]},
                },
                role="gemm",
            )


def test_extract_actual_backend_scalar_aliases_are_order_independent():
    backend = "rlkernel.qwen4.gemm.v1"
    conflict_orders = (
        {"operator": backend, "Operator": "torch.reference", "meta": {"note": 1}},
        {"Operator": "torch.reference", "operator": backend, "meta": {"note": 1}},
        {"meta": {"note": 1}, "Operator": "torch.reference", "operator": backend},
    )
    for execution in conflict_orders:
        with pytest.raises(ValueError, match="conflicting scalar actual backend"):
            rb.extract_actual_backend({"execution": execution}, role="gemm")
    for execution in conflict_orders:
        with pytest.raises(ValueError, match="conflicting scalar actual backend"):
            rb.extract_actual_backend(
                {
                    "actual_backend": backend,
                    "execution": {**execution, "meta.note": 1},
                },
                role="gemm",
            )
    for execution in (
        {"operator": backend, "Operator": backend, "meta": {"note": 1}},
        {"Operator": backend, "meta": {"note": 1}, "operator": backend},
    ):
        assert rb.extract_actual_backend({"execution": execution}, role="gemm") == (
            backend,
            "execution.operator",
        )
    for payload in (
        {"execution": {"operator": backend}, "operator": "other.v1"},
        {"operator": "other.v1", "execution": {"operator": backend}},
    ):
        with pytest.raises(ValueError, match="conflicting scalar actual backend"):
            rb.extract_actual_backend(payload, role="gemm")
    for payload in (
        {"execution": {"operator": backend}, "operator": backend},
        {"operator": backend, "execution": {"operator": backend}},
    ):
        assert rb.extract_actual_backend(payload, role="gemm") == (
            backend,
            "execution.operator",
        )


@pytest.mark.parametrize(
    "payload",
    (
        {
            "actual_backend": "rlkernel.cuda.good.v1",
            "operator": "torch.reference",
        },
        {
            "actual_backend": "rlkernel.cuda.good.v1",
            "execution": {"operator": "torch.reference"},
        },
        {
            "actual_backend": "rlkernel.cuda.good.v1",
            "operator": "unknown",
        },
        {
            "actual_backend": "rlkernel.cuda.good.v1",
            "execution": {"operator": "unknown"},
        },
        {
            "actual_backend": "rlkernel.cuda.good.v1",
            "execution": {"operator": "   "},
        },
        {"operator": "a.v1", "operator.actual_backend": "b.v1"},
        {"execution": {"operator": "a.v1", "operator.actual_backend": "b.v1"}},
    ),
)
def test_review10_scalar_backend_reference_placeholder_and_slot_conflicts(payload):
    with pytest.raises(ValueError):
        rb.extract_actual_backend(payload, role="qsa.attention.decode")


def test_review10_wrapper_scalar_provider_shapes_are_preserved():
    vime_provider = {
        "actual_backend": "rlkernel.qwen4.logp.v1",
        "operator": "vime.backend",
    }
    assert rb.extract_actual_backend(vime_provider, role="logp") == (
        "rlkernel.qwen4.logp.v1",
        "actual_backend",
    )
    real_ffn = {
        "interface": "vllm.qwen3.mlp.forward",
        "operator": "rlkernel.ffn.qwen3.deterministic.v1",
        "fallback": False,
        "execution": {
            "actual_backend": "rlkernel.cuda.det_gemm_swiglu",
            "gemm_backend": "rlkernel.det_gemm.sm90.v1",
        },
    }
    assert rb.extract_actual_backend(real_ffn, role="gemm") == (
        "rlkernel.det_gemm.sm90.v1",
        "execution.gemm_backend",
    )
    real_attention = {
        "interface": "vllm.attention.forward",
        "operator": "rlkernel.attention.deterministic.v1",
        "fallback": False,
        "execution": {
            "operator": {"actual_backend": "rlkernel.cuda.attention.fa4_ag_rs.v1"},
        },
    }
    assert rb.extract_actual_backend(real_attention, role="qsa.attention.decode") == (
        "rlkernel.cuda.attention.fa4_ag_rs.v1",
        "execution.operator.actual_backend",
    )


def test_review10_gemm_ordering_record_identity_and_wrapper_checks():
    assert rb.extract_actual_backend(
        {"execution": {"gemm_backend": "g.v1"}}, role="moe.router"
    ) == ("g.v1", "execution.gemm_backend")
    with pytest.raises(ValueError, match="gemm component backend"):
        rb.extract_actual_backend({"actual_backend": "a.v1", "gemm_backend": "b.v1"}, role="gemm")
    with pytest.raises(ValueError, match="scalar actual backend"):
        rb.extract_actual_backend({"operator": "o.v1", "gemm_backend": "g.v1"}, role="gemm")
    with pytest.raises(ValueError, match="conflicting actual backend identity"):
        rb.extract_actual_backend(
            {"semantic_instance": {"backend_id": "a.v1"}, "backend_id": "b.v1"},
            role="gemm",
        )
    with pytest.raises(ValueError, match="conflicting actual backend identity"):
        rb.extract_actual_backend(
            {"backend_id": "a.v1", "readback": {"backend_id": "b.v1"}}, role="gemm"
        )
    assert rb.extract_actual_backend(
        {
            "semantic_instance": {"backend_id": "a.v1"},
            "backend_id": "a.v1",
            "readback": {"backend_id": "a.v1"},
        },
        role="gemm",
    ) == ("a.v1", "semantic_instance.backend_id")
    assert rb.extract_actual_backend({"actual_backend": "a.v1"}, role="gemm") == (
        "a.v1",
        "actual_backend",
    )
    with pytest.raises(ValueError):
        rb.extract_actual_backend({"execution": {"actual_backend": "torch.reference"}}, role="gemm")


@pytest.mark.parametrize(
    "value",
    ([""], ["   "], ["x", ""], [" ", "y"]),
)
def test_review10_reason_tuples_reject_blank_entries(value):
    with pytest.raises(ValueError):
        rb.normalize_reason_tuple(value, "reasons")
    with pytest.raises(ValueError):
        rb.SplitPolicyReadback(
            split_kind="none",
            requested_mode="disabled",
            requested_split_size=None,
            actual_mode="disabled",
            actual_split_size=None,
            splits=1,
            boundaries=None,
            total_units=None,
            merge_order=None,
            downcast_at=None,
            source=None,
            fallback=False,
            fallback_reasons=tuple(value),
        )
    payload = {
        "split_kind": "none",
        "requested_mode": "disabled",
        "requested_split_size": None,
        "actual_mode": "disabled",
        "actual_split_size": None,
        "splits": 1,
        "boundaries": None,
        "total_units": None,
        "merge_order": None,
        "downcast_at": None,
        "source": None,
        "fallback": False,
        "fallback_reasons": list(value),
    }
    with pytest.raises(ValueError):
        rb.SplitPolicyReadback.from_dict(payload)


def test_review10_reason_tuple_preserves_non_blank_text():
    assert rb.normalize_reason_tuple([" b ", "a", "a"], "reasons") == (" b ", "a")
    assert rb.is_false_like_text("N/A") is True
    assert rb.is_false_like_text("not_applicable") is True
    assert rb.is_false_like_text("enabled") is False


@pytest.mark.parametrize("key", sorted(rb.FALLBACK_POLICY_KEYS))
@pytest.mark.parametrize(
    "value",
    (
        "false",
        "0",
        "no",
        "off",
        "none",
        "null",
        "n/a",
        "disabled",
        "true",
        "error",
        "forbid",
        "[]",
        "{}",
        False,
        True,
        0,
    ),
)
def test_review10_fallback_policy_keys_are_exempt(key, value):
    assert rb.scan_fallback({key: value}) == (False, ())
    assert rb.aux_fallback_violation(key, str(value)) is False


def test_review10_fallback_policy_whitelist_recurses_into_children():
    assert rb.scan_fallback({"fallback_policy": {"fallback": True}}) == (True, ())
    assert rb.scan_fallback({"allow_fallback": {"fallback_used": "true"}}) == (True, ())
    assert rb.scan_fallback({"fallback_policy": {"enabled": True}}) == (False, ())


@pytest.mark.parametrize(
    "key",
    ("fallback", "fallback_used", "used_fallback", "fallback_occurred", "x_fallback"),
)
@pytest.mark.parametrize(
    "value",
    (
        False,
        0,
        "false",
        "0",
        "no",
        "off",
        "none",
        "null",
        "nil",
        "n/a",
        "na",
        "disabled",
        "disable",
        "unused",
        "not_used",
        "never",
        "not_applicable",
        "",
        "[]",
        "{}",
        [],
        {},
    ),
)
def test_review10_fallback_occurrence_false_like_values(key, value):
    assert rb.scan_fallback({key: value}) == (False, ())
    assert rb.aux_fallback_violation(key, str(value)) is False


@pytest.mark.parametrize(
    "key",
    ("fallback", "fallback_used", "used_fallback", "fallback_occurred", "x_fallback"),
)
@pytest.mark.parametrize("value", (True, 1, "true", "yes", "error", "enabled", ["x"], {"x": 1}))
def test_review10_fallback_occurrence_truthy_values(key, value):
    assert rb.scan_fallback({key: value})[0] is True
    assert rb.aux_fallback_violation(key, str(value)) is True


def test_review10_fallback_reason_semantics_and_sentinels():
    assert rb.scan_fallback({"fallback": False, "fallback_reasons": ["x"]}) == (
        True,
        ("x",),
    )
    assert rb.scan_fallback({"fallback_reasons": []}) == (False, ())
    assert rb.scan_fallback({"fallback_reasons": "none"}) == (False, ())
    assert rb.scan_fallback({"fallback_reason": " disabled "}) == (False, ())
    assert rb.scan_fallback({"fallback_reasons": [""]})[0] is True
    assert rb.scan_fallback({"x": "fallback_used"})[0] is True
    assert rb.scan_fallback({"allow_fallback": "fallback_used"}) == (False, ())
    assert rb.aux_fallback_violation("x", "used_fallback") is True


@pytest.mark.parametrize(
    ("value", "platform", "expected"),
    (
        ("rlkernel.cuda.cublaslt.v1", "rocm", True),
        ("cudnn_attention", "rocm", True),
        ("cutlass_gemm", "rocm", True),
        ("nvrtc_compile", "rocm", True),
        ("nccl_allreduce", "rocm", True),
        ("sm90", "rocm", True),
        ("hopper_kernel", "rocm", True),
        ("cublaslt", "cuda", False),
        ("cutlass_gemm", "cuda", False),
        ("hipblaslt", "cuda", True),
        ("rocblas", "cuda", True),
        ("rccl", "cuda", True),
        ("aiter", "cuda", True),
        ("rocm_mfma", "cuda", True),
        ("gfx942", "cuda", True),
        ("mi300", "cuda", True),
        ("mi250", "cuda", True),
        ("cdna", "cuda", True),
        ("hip", "cuda", True),
        ("hipblaslt", "rocm", False),
        ("aiter.rocm.kernel", "rocm", False),
        ("triton_kernel", "cuda", False),
        ("triton_kernel", "rocm", False),
        ("flashinfer_batch_prefill_paged_kv", "cuda", False),
        ("flashinfer_batch_prefill_paged_kv", "rocm", False),
        ("cuda_rocm", "cuda", True),
        ("cuda_rocm", "rocm", True),
        ("cuda", "tpu", True),
    ),
)
def test_review10_platform_token_mismatch_closed_vendor_matrix(value, platform, expected):
    assert rb.platform_token_mismatch(value, platform) is expected


def test_review10_canonical_json_and_flatten_ensure_ascii_contract():
    assert rb.canonical_json({"x": "é"}) == '{"x":"é"}'
    assert rb.flatten_scalar_text("é") == '"\\u00e9"'
    assert rb.flatten_provenance({"x": "é", "xs": ["é"]}, source="vime") == {
        "vime.x": '"\\u00e9"',
        "vime.xs": '["\\u00e9"]',
    }
