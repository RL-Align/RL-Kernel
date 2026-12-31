# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_topology_cache."""

from __future__ import annotations

from dataclasses import replace

import torch

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _assert_code,
    _assert_entry_code,
    _codes,
    _complete_fixture,
    _entry,
    _gdn_layer,
    _gdn_layers,
    _head,
    _meta,
    _model,
    _nvfp4_paged_layers,
    _ple_cache,
    _ple_layer,
    _qsa_aux,
    _qsa_layer,
    _qsa_layers_bf16,
    _replace_aux,
    _resign,
    _set_entry,
    _strict,
    _topology,
    _topology_cuda,
    _training_fp4_layers,
    _with_aux,
)


def test_topology_and_head_sharding_negatives(fixture_catalog):
    prov = _complete_fixture(catalog=fixture_catalog)
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(2, 1, "gloo", (0, 1))
    topology = _topology(world_size=2, rank=1, initialized=True, axes=axes)
    bad = _resign(prov, topology=topology)
    _assert_code(bad, q4.TOPOLOGY_TRANSPORT)

    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(2, 1, "nccl", (0, 0))
    topology = _topology(world_size=2, rank=1, initialized=True, axes=axes)
    bad = _resign(prov, topology=topology)
    _assert_code(bad, q4.TOPOLOGY_MEMBERSHIP)

    # SP layout digest tamper.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["sp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    layout = rb.SpLayoutReadback.from_mapping(
        {
            "sp_rank": 0,
            "sp_size": 2,
            "total_tokens": 2,
            "shard_lengths": [1, 1],
            "local_token_start": 0,
            "local_token_end": 1,
        },
        sp_members=[1, 0],
    )
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes, sp_layout=layout)
    bad = _resign(prov, topology=topology)
    _assert_code(bad, q4.TOPOLOGY_SP_LAYOUT)
    tampered_layout = replace(layout, cross_rank_sha256="0" * 64)
    topology = _topology(
        world_size=2, rank=0, initialized=True, axes=axes, sp_layout=tampered_layout
    )
    bad = _resign(prov, topology=topology)
    _assert_code(bad, q4.TOPOLOGY_SP_LAYOUT)

    # SP+CP hard gate.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["sp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    axes["cp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes, sp_layout=layout)
    bad = _resign(prov, topology=topology)
    _assert_code(bad, q4.PROFILE_UNSUPPORTED_V1)


def test_gdn_qsa_ple_cache_negatives(fixture_catalog):
    prov = _complete_fixture(catalog=fixture_catalog)
    # Missing GDN layer.
    partial = q4.GDNCacheReadback.from_layers(_gdn_layers()[:-1])
    bad = _resign(prov, gdn_cache=partial)
    verdict = _strict(bad)
    assert q4.GDN_CACHE_INCOMPLETE in _codes(verdict)
    assert not verdict.complete
    # Non-q_k_v conv order profile.
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], conv_channel_order="q_v_k")
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    _assert_code(bad, q4.PROFILE_UNSUPPORTED_V1)
    # Device mismatch and occupancy.
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], conv_state=_meta((1, 8192, 3), device="cpu"), active_slots=None)
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    codes = _codes(_strict(bad))
    assert q4.CACHE_DEVICE_MISMATCH in codes and q4.CACHE_OCCUPANCY_MISSING in codes
    # Head sharding wrong official full heads.
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], key_heads=_head(15, 16, ids=tuple(range(16))))
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    _assert_code(bad, q4.HEAD_SHARDING_MISMATCH)

    # QSA malformed NVFP4 recipe -> OPERATOR_QUANT_RECIPE_UNKNOWN.
    nvfp4_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        nvfp4_layers.append(
            _qsa_layer(
                layer_id,
                kv_cache_dtype="nvfp4",
                kv_cache_layout="vllm_nvfp4_paged_row",
                kv_axis_order="pages_page_kvheads_row",
                quant_scale_rounding_id="bad-recipe",
                scale_dtype="e4m3fn",
                scale_group_size=16,
                kv_tensors=(
                    _meta((2, 4, 2, 144), dtype="uint8"),
                    _meta((2, 4, 2, 144), dtype="uint8"),
                ),
            )
        )
    bad = _resign(prov, qsa_cache=q4.QSACacheReadback.from_layers(nvfp4_layers))
    codes = _codes(_strict(bad))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN in codes
    assert q4.OPERATOR_QUANT_RECIPE_MISMATCH in codes

    # PLE frozen/placement/shard/FP8 negatives.
    bad = _resign(prov, ple_cache=_ple_cache(frozen=False))
    _assert_code(bad, q4.PLE_NOT_FROZEN)
    bad = _resign(
        prov,
        ple_cache=q4.PLECacheReadback.from_layers(
            (_ple_layer(placement="safetensors_stream", table=None, shard_count=2),)
        ),
    )
    _assert_code(bad, q4.PLE_SHARD_MISMATCH)

    fp8 = _ple_cache(
        storage_dtype="fp8", recipe="e4m3-per16/qwen4-ple-v1", scale_dtype="e4m3fn", group_size=16
    )
    bad = _resign(prov, ple_cache=fp8)
    _assert_code(bad, q4.PROFILE_UNSUPPORTED_V1)


def test_tp_head_sharding_fixture_and_mismatch(monkeypatch, fixture_catalog):
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes)
    gdn_layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        gdn_layers.append(
            _gdn_layer(
                layer_id,
                key_heads=_head(16, 8, axis="tp", ids=tuple(range(8))),
                value_heads=_head(32, 16, axis="tp", ids=tuple(range(16))),
                conv_state=_meta((1, 4096, 3)),
                recurrent_state=_meta((1, 16, 128, 128)),
            )
        )
    qsa_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        qsa_layers.append(
            _qsa_layer(
                layer_id,
                query_heads=_head(16, 8, axis="tp", ids=tuple(range(8))),
                kv_heads=_head(2, 1, axis="tp", ids=(0,)),
                indexer_query_heads=_head(4, 2, axis="tp", ids=(0, 1)),
                indexer_kv_heads=_head(1, 1, axis="tp", replication=2, ids=(0,)),
                kv_tensors=(_meta((2, 4, 1, 256)), _meta((2, 4, 1, 256))),
            )
        )
    gdn = q4.GDNCacheReadback.from_layers(gdn_layers)
    qsa = q4.QSACacheReadback.from_layers(qsa_layers)
    ple = _ple_cache()
    operators = {}
    for role in q4.ALL_ROLES:
        if role == "qsa.kv_quant" or role.endswith(".prefill"):
            continue
        phase_scope = "phase:decode" if role.endswith(".decode") else "all"
        entry = _entry(role, phase_scope=phase_scope, catalog=fixture_catalog)
        key = q4._derive_operator_key(
            role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
        )
        operators[key] = entry
    prov = q4.Qwen4RuntimeProvenance(
        schema=q4.QWEN4_RUNTIME_PROVENANCE_SCHEMA,
        model=_model(),
        topology=topology,
        gdn_cache=gdn,
        qsa_cache=qsa,
        ple_cache=ple,
        precision=q4.derive_precision_summary(gdn, qsa, ple),
        execution_side="training",
        observed_phases=("decode",),
        operators=operators,
    )
    verdict = _strict(prov)
    assert verdict.passed, verdict.issues
    bad_layer = replace(gdn_layers[0], key_heads=_head(16, 8, axis="none", ids=tuple(range(8))))
    bad_gdn = list(gdn_layers)
    bad_gdn[0] = bad_layer
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(bad_gdn))
    _assert_code(bad, q4.HEAD_SHARDING_MISMATCH)


def test_qsa_and_ple_fp8_recipe_precedence(fixture_catalog, fixture_prov):
    # Paged NVFP4 wrong two-plane shape -> strict recipe mismatch.
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(_nvfp4_paged_layers(tensor_shape=(2, 4, 2, 140))),
    )
    _assert_code(bad, q4.OPERATOR_QUANT_RECIPE_MISMATCH)

    # Training FP4 one-of packed/scales -> strict recipe mismatch (not constructor).
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(_training_fp4_layers(packed_one_of=True)),
    )
    _assert_code(bad, q4.OPERATOR_QUANT_RECIPE_MISMATCH)

    # FP16 training FP4 is diagnostic but strict profile-unsupported (both K/V checked).
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(_training_fp4_layers(dequant_dtype="float16")),
    )
    _assert_code(bad, q4.PROFILE_UNSUPPORTED_V1)

    mixed_layers = list(_training_fp4_layers())
    k_obs, v_obs = mixed_layers[0].kv_tensors
    mixed_layers[0] = replace(mixed_layers[0], kv_tensors=(k_obs, replace(v_obs, dtype="float16")))
    bad = _resign(fixture_prov, qsa_cache=q4.QSACacheReadback.from_layers(mixed_layers))
    _assert_code(bad, q4.PROFILE_UNSUPPORTED_V1)

    # FP8 indexer malformed recipe -> UNKNOWN before profile unsupported;
    # valid FP8 recipe -> PROFILE_UNSUPPORTED_V1.
    def fp8_indexer_layers(recipe):
        result = []
        for layer_id in q4.QSA_LAYER_IDS:
            result.append(
                _qsa_layer(
                    layer_id,
                    indexer_cache_dtype="fp8",
                    indexer_cache_layout="fp8_recorded",
                    indexer_quant_rounding_id=recipe,
                    indexer_scale_dtype="e4m3fn",
                    indexer_scale_group_size=16,
                    indexer_cache=_meta((2, 128), dtype="uint8"),
                )
            )
        return result

    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(fp8_indexer_layers("e4m3-per16/reference")),
    )
    codes = _codes(_strict(bad))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN in codes
    assert q4.PROFILE_UNSUPPORTED_V1 not in codes
    fp8_recipe = "e4m3-per16/qwen4-indexer-v1"
    fp8_operators = dict(fixture_prov.operators)
    idx_key = "qsa.indexer.decode@phase=decode"
    fp8_operators[idx_key] = replace(fp8_operators[idx_key], quant_scale_rounding_id=fp8_recipe)
    good_fp8 = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(fp8_indexer_layers(fp8_recipe)),
        operators=fp8_operators,
    )
    codes = _codes(_strict(good_fp8))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN not in codes
    assert q4.PROFILE_UNSUPPORTED_V1 in codes

    # PLE FP8 malformed recipe -> UNKNOWN; valid -> PROFILE_UNSUPPORTED_V1.
    def table():
        return _meta(
            (q4.ple_table_geometry()["rounded_logical_rows"], 128),
            dtype="float8_e4m3fn",
            device="cpu",
        )

    bad = _resign(
        fixture_prov,
        ple_cache=_ple_cache(
            storage_dtype="fp8",
            recipe="e4m3-per16/reference",
            scale_dtype="e4m3fn",
            group_size=16,
            table=table(),
        ),
    )
    codes = _codes(_strict(bad))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN in codes
    assert q4.PROFILE_UNSUPPORTED_V1 not in codes
    good_ple = _resign(
        fixture_prov,
        ple_cache=_ple_cache(
            storage_dtype="fp8",
            recipe="e4m3-per16/qwen4-ple-v1",
            scale_dtype="e4m3fn",
            group_size=16,
            table=table(),
        ),
    )
    codes = _codes(_strict(good_ple))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN not in codes
    assert q4.PROFILE_UNSUPPORTED_V1 in codes


def test_live_cpu_under_cuda_meta_and_gpu_table_negatives(fixture_catalog, fixture_prov):
    live_conv = rb.TensorObservation.from_tensor(torch.zeros((1, 8192, 3), dtype=torch.bfloat16))
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], conv_state=live_conv)
    bad = _resign(fixture_prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    _assert_code(bad, q4.CACHE_DEVICE_MISMATCH)
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], recurrent_state=_meta((1, 32, 128, 128), device="meta"))
    bad = _resign(fixture_prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    _assert_code(bad, q4.CACHE_DEVICE_MISMATCH)
    gpu_table = _meta(
        (q4.ple_table_geometry()["rounded_logical_rows"], 128), dtype="bfloat16", device="cuda:0"
    )
    bad = _resign(fixture_prov, ple_cache=_ple_cache(placement="pinned_host", table=gpu_table))
    _assert_code(bad, q4.PLE_PLACEMENT_MISMATCH)


def test_additional_issue_codes_and_empty_caches(fixture_catalog, fixture_prov):
    # Empty QSA and PLE caches fail completeness and derive precision null/False.
    qsa_empty = q4.QSACacheReadback.from_layers(())
    bad = _resign(fixture_prov, qsa_cache=qsa_empty)
    verdict = _strict(bad)
    assert q4.QSA_CACHE_INCOMPLETE in _codes(verdict)
    assert verdict.complete is False
    assert bad.precision.qsa_kv_fp4 is False
    ple_empty = q4.PLECacheReadback.from_layers(())
    bad = _resign(fixture_prov, ple_cache=ple_empty)
    _assert_code(bad, q4.PLE_CACHE_INCOMPLETE)

    assert bad.precision.ple_storage_dtype is None
    assert bad.precision.ple_frozen is None
    assert bad.precision.ple_placement is None

    # Unknown role entry -> ROLE_UNEXPECTED.
    weird = _entry("gemm", catalog=fixture_catalog)
    operators = dict(fixture_prov.operators)
    operators["unknown.role"] = weird
    _assert_code(_resign(fixture_prov, operators=operators), q4.OPERATOR_ROLE_UNEXPECTED)

    # Scope mismatch and partial layer coverage.
    key = "gemm"
    base = fixture_prov.operators[key]
    bad_entry = replace(base, layer_scope="output")
    _assert_entry_code(fixture_prov, key, bad_entry, q4.OPERATOR_LAYER_SCOPE)

    partial_operators = dict(fixture_prov.operators)
    partial_operators.pop(key)
    partial_entry = _entry(
        "gemm", layer_scope="layer:0", phase_scope="all", catalog=fixture_catalog
    )
    partial_operators["gemm@layer=0"] = partial_entry
    verdict = _strict(_resign(fixture_prov, operators=partial_operators))
    assert q4.OPERATOR_LAYER_COVERAGE in _codes(verdict)
    assert verdict.complete is False

    # Not production ready and wrong platform codes.
    _assert_entry_code(
        fixture_prov,
        key,
        replace(base, production_ready=False, reference_only=False),
        q4.OPERATOR_NOT_PRODUCTION_READY,
    )

    _assert_entry_code(
        fixture_prov, key, replace(base, platform="rocm"), q4.OPERATOR_PLATFORM_MISMATCH
    )

    # PLE placement mismatch when ple topology group size > 1.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["ple"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes)
    bad = _resign(fixture_prov, topology=topology)
    _assert_code(bad, q4.PLE_PLACEMENT_MISMATCH)


def test_rank2_tp_head_alignment_uses_global_ids():
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(4, 2, "nccl", (0, 1, 2, 3))
    topology = _topology(world_size=4, rank=2, initialized=True, axes=axes)
    gdn_layer = _gdn_layer(
        0,
        key_heads=_head(16, 4, axis="tp", ids=(8, 9, 10, 11)),
        value_heads=_head(32, 8, axis="tp", ids=tuple(range(16, 24))),
        conv_state=_meta((1, 2048, 3)),
        recurrent_state=_meta((1, 8, 128, 128)),
    )
    issues: list[q4.RuntimeProvenanceIssue] = []
    q4._validate_gdn_cache(q4.GDNCacheReadback.from_layers((gdn_layer,)), topology, issues)
    assert q4.HEAD_SHARDING_MISMATCH not in {issue.code for issue in issues}

    qsa_layer = _qsa_layer(
        3,
        query_heads=_head(16, 4, axis="tp", ids=(8, 9, 10, 11)),
        kv_heads=_head(2, 1, axis="tp", replication=2, ids=(1,)),
        indexer_query_heads=_head(4, 1, axis="tp", ids=(2,)),
        indexer_kv_heads=_head(1, 1, axis="tp", replication=4, ids=(0,)),
        kv_tensors=(_meta((2, 4, 1, 256)), _meta((2, 4, 1, 256))),
    )
    issues = []
    q4._validate_qsa_cache(q4.QSACacheReadback.from_layers((qsa_layer,)), topology, issues)
    assert q4.HEAD_SHARDING_MISMATCH not in {issue.code for issue in issues}


def test_multi_phase_lm_head_branch_and_nvfp4_qsa_positive(monkeypatch, fixture_catalog):
    # Multi-phase fixture with per-phase logp fused_lm_head true/false.
    gdn = q4.GDNCacheReadback.from_layers(_gdn_layers())
    qsa = q4.QSACacheReadback.from_layers(_qsa_layers_bf16())
    ple = _ple_cache()
    catalog = dict(fixture_catalog)
    catalog["logp"] = (replace(catalog["logp"][0], required_aux={}),)
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    operators = {}
    for role in q4.ALL_ROLES:
        if role == "qsa.kv_quant":
            continue
        if role == "logp":
            for phase, fused in (("prefill", "true"), ("decode", "false")):
                entry = _entry(
                    role,
                    phase_scope=f"phase:{phase}",
                    catalog=catalog,
                    auxiliary_evidence={"logp.fused_lm_head": fused},
                )
                operators[
                    q4._derive_operator_key(
                        role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
                    )
                ] = entry
            continue
        if role == "lm_head":
            entry = _entry(role, phase_scope="phase:decode", catalog=catalog)
            operators[
                q4._derive_operator_key(
                    role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
                )
            ] = entry
            continue
        if role.endswith(".prefill"):
            phase_scope = "phase:prefill"
        elif role.endswith(".decode"):
            phase_scope = "phase:decode"
        else:
            phase_scope = "all"
        entry = _entry(role, phase_scope=phase_scope, catalog=catalog)
        operators[
            q4._derive_operator_key(
                role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
            )
        ] = entry
    multi = q4.Qwen4RuntimeProvenance(
        schema=q4.QWEN4_RUNTIME_PROVENANCE_SCHEMA,
        model=_model(),
        topology=_topology_cuda(),
        gdn_cache=gdn,
        qsa_cache=qsa,
        ple_cache=ple,
        precision=q4.derive_precision_summary(gdn, qsa, ple),
        execution_side="training",
        observed_phases=("decode", "prefill"),
        operators=operators,
    )
    verdict = _strict(multi)
    assert verdict.passed, verdict.issues
    # lm_head entry covering forbidden prefill phase is rejected.
    bad_ops = dict(operators)
    bad_ops["lm_head"] = _entry("lm_head", phase_scope="all", catalog=catalog)
    bad_multi = _resign(multi, operators=bad_ops)
    _assert_code(bad_multi, q4.OPERATOR_PHASE_MISMATCH)

    # Positive NVFP4 qsa.kv_quant complete fixture.
    recipe = "e4m3-per16/rounding-v1"
    nv_catalog = dict(fixture_catalog)
    for role in (
        "qsa.attention.prefill",
        "qsa.attention.decode",
        "qsa.block_select.prefill",
        "qsa.block_select.decode",
        "qsa.kv_quant",
    ):
        nv_catalog[role] = (replace(nv_catalog[role][0], required_aux=_qsa_aux(role, "nvfp4")),)
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", nv_catalog)
    nv_qsa = q4.QSACacheReadback.from_layers(_nvfp4_paged_layers(recipe=recipe))
    nv_operators = {}
    for role in q4.ALL_ROLES:
        if role.endswith(".prefill"):
            continue
        phase_scope = "phase:decode" if role.endswith(".decode") else "all"
        overrides = {}
        if role in {"qsa.attention.decode", "qsa.kv_quant"}:
            overrides["quant_scale_rounding_id"] = recipe
            if role == "qsa.kv_quant":
                overrides["auxiliary_evidence"] = {
                    **_qsa_aux(role, "nvfp4"),
                    "qsa.kv_quant.kind": "paged_cache_write",
                }
            else:
                overrides["auxiliary_evidence"] = _qsa_aux(role, "nvfp4")
        entry = _entry(role, phase_scope=phase_scope, catalog=nv_catalog, **overrides)
        nv_operators[
            q4._derive_operator_key(
                role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
            )
        ] = entry
    nv_prov = q4.Qwen4RuntimeProvenance(
        schema=q4.QWEN4_RUNTIME_PROVENANCE_SCHEMA,
        model=_model(),
        topology=_topology_cuda(),
        gdn_cache=gdn,
        qsa_cache=nv_qsa,
        ple_cache=ple,
        precision=q4.derive_precision_summary(gdn, nv_qsa, ple),
        execution_side="training",
        observed_phases=("decode",),
        operators=nv_operators,
    )
    verdict = _strict(nv_prov)
    assert verdict.passed, verdict.issues

    # Positive training_fp4_roundtrip qsa.kv_quant fixture.
    train_qsa = q4.QSACacheReadback.from_layers(_training_fp4_layers())
    train_operators = {}
    for role in q4.ALL_ROLES:
        if role.endswith(".prefill"):
            continue
        phase_scope = "phase:decode" if role.endswith(".decode") else "all"
        overrides = {}
        if role in {"qsa.attention.decode", "qsa.kv_quant"}:
            overrides["quant_scale_rounding_id"] = recipe
            if role == "qsa.kv_quant":
                overrides["auxiliary_evidence"] = {
                    **_qsa_aux(role, "nvfp4"),
                    "qsa.kv_quant.kind": "fused_roundtrip",
                }
            else:
                overrides["auxiliary_evidence"] = _qsa_aux(role, "nvfp4")
        entry = _entry(role, phase_scope=phase_scope, catalog=nv_catalog, **overrides)
        train_operators[
            q4._derive_operator_key(
                role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
            )
        ] = entry
    train_prov = q4.Qwen4RuntimeProvenance(
        schema=q4.QWEN4_RUNTIME_PROVENANCE_SCHEMA,
        model=_model(),
        topology=_topology_cuda(),
        gdn_cache=gdn,
        qsa_cache=train_qsa,
        ple_cache=ple,
        precision=q4.derive_precision_summary(gdn, train_qsa, ple),
        execution_side="training",
        observed_phases=("decode",),
        operators=train_operators,
    )
    verdict = _strict(train_prov)
    assert verdict.passed, verdict.issues


def test_review39_p1_5_topology_evidence_consistency(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    # Execution topology evidence contradicting the topology axes fails strict.
    for aux_key, aux_value in (
        ("dispatch.execution.tp_world_size", "4"),
        ("vllm.execution.tp_world_size", "4"),
        ("operator_readback.provenance.execution.tp_world_size", "4"),
        ("vllm.execution.cp_world_size", "2"),
        ("vllm.execution.tp_rank", "1"),
        ("vllm.execution.tp_world_size", "not-an-int"),
    ):

        verdict = _strict(_set_entry(fixture_prov, "gemm", _with_aux(base, {aux_key: aux_value})))
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (aux_key, verdict)

    # Requested/config topology fields are distinct from actual execution evidence.

    verdict = _strict(
        _set_entry(
            fixture_prov,
            "gemm",
            _with_aux(
                base,
                {
                    "vime.request.tp_world_size": "4",
                    "operator_readback.provenance.request.tp_world_size": "4",
                    "vllm.execution.tp_world_size": "1",
                },
            ),
        )
    )
    assert verdict.passed, verdict.issues

    # PCP evidence must agree with the topology CP axis.
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    pcp_aux = dict(qsa_base.auxiliary_evidence)
    pcp_aux.update(
        {
            "dispatch.attention_phase": "decode",
            "dispatch.pcp_cp_world_size": "2",
            "dispatch.pcp_cp_rank": "1",
            "dispatch.pcp_kv_storage": "token_sharded",
            "dispatch.pcp_attention_queries": "disjoint_cp_partitions",
            "dispatch.pcp_attention_merge": "rank_ordered_output_gather_no_reduction",
        }
    )
    verdict = _strict(_set_entry(fixture_prov, qsa_key, _replace_aux(qsa_base, pcp_aux)))
    assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)
    assert not verdict.passed

    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["cp"] = rb.TopologyAxisReadback(2, 1, "nccl", (0, 1))
    cp_topology = _topology(world_size=2, rank=1, initialized=True, axes=axes)
    cp_prov = _resign(fixture_prov, topology=cp_topology)
    matched = _set_entry(cp_prov, qsa_key, _replace_aux(qsa_base, pcp_aux))
    verdict = _strict(matched)
    assert verdict.passed, verdict.issues
