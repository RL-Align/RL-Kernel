# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_schema_serialization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.models.qwen4 import spec as q4spec
from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _assert_code,
    _assert_entry_code,
    _codes,
    _complete_fixture,
    _entry,
    _fixture_catalog,
    _four_layer_fixture,
    _gdn_layer,
    _head,
    _meta,
    _model,
    _ple_cache,
    _qsa_layer,
    _raises_value_error,
    _resign,
    _strict,
    _topology,
)


def test_geometry_and_catalog_constants():
    geom = q4.ple_table_geometry()
    assert geom["logical_rows"] == 160_003_086
    assert geom["rounded_logical_rows"] == 160_003_584
    assert geom["rows_per_shard"] == 1_250_028
    assert geom["stride_rows"] == 1_250_304
    assert geom["strided_physical_rows"] == 160_038_912
    assert q4.QSA_COMPRESS_RATIO == 4
    assert q4.QSA_BLOCK_TOPK == 512
    assert q4.QSA_SELECTION_WIDTH == 2051
    assert len(q4.GDN_LAYER_IDS) == 30 and len(q4.QSA_LAYER_IDS) == 10
    assert q4.PLE_LAYER_ID == 2
    catalog = q4._base_qualified_catalog()
    assert set(catalog) == set(q4.ALL_ROLES)
    assert catalog["ple.hash"][0].actual_backend == "aten.ple_hash.cuda"
    assert catalog["ple.hash"][1].actual_backend == "aten.ple_hash.rocm"
    assert all(catalog[role] == () for role in q4.ALL_ROLES if role != "ple.hash")
    assert q4.QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS == {"cuda": (), "rocm": ()}


def test_geometry_constants_derive_from_model_spec():
    fp = q4spec.OFFICIAL_FINGERPRINT
    assert q4_common.GDN_KEY_HEADS == fp["linear_num_key_heads"]
    assert q4_common.GDN_VALUE_HEADS == fp["linear_num_value_heads"]
    assert q4_common.GDN_KEY_DIM == fp["linear_key_head_dim"]
    assert q4_common.GDN_VALUE_DIM == fp["linear_value_head_dim"]
    assert q4_common.GDN_CONV_HISTORY == fp["linear_conv_kernel_dim"] - 1
    assert q4_common.GDN_CONV_WIDTH == (
        2 * fp["linear_num_key_heads"] * fp["linear_key_head_dim"]
        + fp["linear_num_value_heads"] * fp["linear_value_head_dim"]
    )
    assert q4_common.QSA_QUERY_HEADS == fp["num_attention_heads"]
    assert q4_common.QSA_KV_HEADS == fp["num_key_value_heads"]
    assert q4_common.QSA_HEAD_DIM == fp["head_dim"]
    assert q4_common.QSA_INDEXER_QUERY_HEADS == fp["indexer_n_heads"]
    assert q4_common.QSA_INDEXER_KV_HEADS == fp["indexer_kv_heads"]
    assert q4_common.QSA_INDEXER_HEAD_DIM == fp["indexer_head_dim"]
    assert q4_common.NVFP4_SCALE_GROUP_SIZE == q4spec.TEXT_SEMANTICS["kv_scale_group_size"]
    assert q4_common.NVFP4_PACKED_BYTES == fp["head_dim"] // 2
    assert q4_common.NVFP4_SCALE_BYTES == (
        fp["head_dim"] // q4spec.TEXT_SEMANTICS["kv_scale_group_size"]
    )
    assert q4_common.NVFP4_ROW_BYTES == 144
    assert q4_common.PLE_LAYER_ID == fp["ple_layer_ids"][0]
    assert q4_common.PLE_EMBED_DIM == fp["ple_embed_dim"]
    assert q4_common.PLE_HEAD_COUNT == (fp["ngram_size"] - 1) * fp["heads_per_ngram"]
    assert q4_common.PLE_CONV_HISTORY == fp["ple_conv_kernel_size"] - 1
    assert q4_common.PLE_SHARD_COUNT == fp["split_ngram_parts"]
    assert q4_common.ALL_LAYER_IDS == tuple(range(len(q4spec.LAYER_TYPES)))
    assert q4_common.GDN_LAYER_IDS == tuple(
        i for i, kind in enumerate(q4spec.LAYER_TYPES) if kind == "linear_attention"
    )
    assert q4_common.QSA_LAYER_IDS == tuple(
        i for i, kind in enumerate(q4spec.LAYER_TYPES) if kind == "full_attention"
    )


def test_identity_factory_and_strict_negatives(fixture_catalog):
    fixtures = Path("tests/models/qwen4/fixtures")
    config_bytes = (fixtures / "config.json").read_bytes()
    tokenizer_bytes = (fixtures / "tokenizer_config.json").read_bytes()
    identity = q4.Qwen4ModelIdentityReadback.from_metadata(
        "huggingface",
        q4spec.REVISIONS["huggingface"],
        config_bytes,
        tokenizer_bytes,
        weight_sha256="c3" * 32,
        weight_hash_evidence="qw4-04-loader-receipt",
    )
    assert identity.config_sha256 == q4spec.CONFIG_SHA256
    _raises_value_error(
        q4.Qwen4ModelIdentityReadback.from_metadata,
        "huggingface",
        q4spec.REVISIONS["huggingface"],
        config_bytes + b" ",
        tokenizer_bytes,
        weight_sha256="c3" * 32,
        weight_hash_evidence="qw4-04-loader-receipt",
    )
    _raises_value_error(
        q4.Qwen4ModelIdentityReadback.from_metadata,
        "unknown",
        "0" * 40,
        config_bytes,
        tokenizer_bytes,
        weight_sha256="c3" * 32,
        weight_hash_evidence="qw4-04-loader-receipt",
    )

    prov = _complete_fixture(catalog=fixture_catalog)
    bad = _resign(prov, model=replace(prov.model, checkpoint_source="unknown"))
    _assert_code(bad, q4.MODEL_IDENTITY_UNPINNED)
    bad = _resign(prov, model=replace(prov.model, weight_sha256="0" * 64))
    _assert_code(bad, q4.MODEL_IDENTITY_UNPINNED)
    bad = _resign(prov, model=replace(prov.model, weight_hash_evidence="placeholder"))
    _assert_code(bad, q4.MODEL_IDENTITY_UNPINNED)


def test_complete_fixture_strict_positive_and_roundtrip(fixture_prov, monkeypatch):
    verdict = _strict(fixture_prov)
    assert verdict.passed, verdict.issues
    assert verdict.complete and verdict.fallback_free
    assert q4.assert_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True) == verdict

    payload = fixture_prov.to_dict()
    parsed = q4.Qwen4RuntimeProvenance.from_json(fixture_prov.to_json())
    assert parsed.to_dict() == payload
    assert parsed.fingerprint() == fixture_prov.fingerprint()
    assert len(fixture_prov.fingerprint()) == 64

    tampered = dict(payload)
    tampered["execution_side"] = "rollout"
    _raises_value_error(q4.Qwen4RuntimeProvenance.from_dict, tampered)
    _raises_value_error(q4.Qwen4RuntimeProvenance.from_json, '{"a":1,"a":2}')
    _raises_value_error(q4.Qwen4RuntimeProvenance.from_json, '{"a":NaN}')

    # Default catalog has only ple.hash and default strict rejects metadata.
    strict_metadata = _strict(fixture_prov, allow_metadata_only=False)
    assert not strict_metadata.passed
    assert q4.TENSOR_OBSERVATION_UNVERIFIED in _codes(strict_metadata)
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", q4._base_qualified_catalog())
    _assert_code(fixture_prov, q4.PROFILE_UNSUPPORTED_V1)


def test_qw4_05_endpoint_recipe_parity_and_precision_axes(fixture_prov):
    from rl_engine.contracts.profiles.precision.qwen4 import Endpoint

    ep = Endpoint(
        kv_fp4=True,
        kv_recipe_id="e4m3-per16/rounding-v1",
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256="a1" * 32,
    )
    assert rb.validate_kv_recipe_id(ep.kv_recipe_id or "")
    _raises_value_error(
        Endpoint,
        kv_fp4=True,
        kv_recipe_id="e4m3-per15/bad",
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256="a1" * 32,
    )
    # Local deny tokens are deliberately stricter than Endpoint syntax.
    assert not rb.validate_kv_recipe_id("e4m3-per16/reference")
    precision = fixture_prov.precision
    assert precision.gdn_state_dtype in q4.QW4_05_AXES["gdn_state_dtype"]
    assert precision.qsa_indexer_dtype in q4.QW4_05_AXES["qsa_indexer_dtype"]
    assert precision.ple_storage_dtype in q4.QW4_05_AXES["ple_storage_dtype"]


def test_runtime_modules_import_boundary_and_mapping_input(fixture_prov):
    import ast
    import types

    assert isinstance(q4, types.ModuleType)
    assert type(q4) is types.ModuleType
    assert hasattr(q4, "__path__")
    assert not hasattr(q4, "_FORWARD_TARGETS")
    assert len(q4.__all__) == len(set(q4.__all__))
    assert all(hasattr(q4, name) for name in q4.__all__)

    qwen4_sources = sorted(Path(q4.__file__).parent.glob("*.py"))
    for source in (*qwen4_sources, Path(rb.__file__)):
        tree = ast.parse(source.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("rl_engine.integrations")
                    if source.name == "readback.py":
                        assert not alias.name.startswith("rl_engine.runtime.provenance.qwen4")
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                assert not name.startswith("rl_engine.integrations")
                if source.name == "readback.py":
                    assert not name.startswith("rl_engine.runtime.provenance.qwen4")

    verdict = _strict(fixture_prov.to_dict())
    assert verdict.passed and verdict.complete and verdict.fallback_free
    with pytest.raises(AssertionError):
        q4.assert_qwen4_runtime_provenance(fixture_prov)
    _raises_value_error(
        q4.Qwen4RuntimeProvenance.from_json,
        fixture_prov.to_json().replace('"execution_side":"training"', '"execution_side":Infinity'),
    )


def test_catalog_missing_vs_empty_diagnostics(monkeypatch, fixture_prov):
    base = _fixture_catalog()
    missing = dict(base)
    missing.pop("gemm")
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", missing)
    verdict = _strict(fixture_prov)
    gemm_issues = [
        issue
        for issue in verdict.issues
        if issue.code == q4.PROFILE_UNSUPPORTED_V1 and "gemm" in issue.message
    ]
    assert gemm_issues
    assert any(issue.path.endswith(".catalog_key") for issue in gemm_issues)
    empty = dict(base)
    empty["gemm"] = ()
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", empty)
    verdict = _strict(fixture_prov)
    gemm_issues = [
        issue
        for issue in verdict.issues
        if issue.code == q4.PROFILE_UNSUPPORTED_V1 and "gemm" in issue.message
    ]
    assert gemm_issues
    assert any(issue.path.endswith(".catalog_entries") for issue in gemm_issues)

    # Unregistered aten.* identity emits deterministic OPERATOR_POLICY_INVALID.
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", base)
    key = "gemm"
    entry = replace(
        fixture_prov.operators[key],
        actual_backend="aten.unregistered.v1",
        requested_backend="aten.unregistered.v1",
    )
    _assert_entry_code(fixture_prov, key, entry, q4.OPERATOR_POLICY_INVALID)


def test_four_layer_joint_fixture_roundtrip_and_incomplete_coverage(fixture_catalog):
    prov = _four_layer_fixture(fixture_catalog)
    assert [layer.layer_id for layer in prov.gdn_cache.layers] == [0, 1, 2]
    assert [layer.layer_id for layer in prov.qsa_cache.layers] == [3]
    assert [layer.layer_id for layer in prov.ple_cache.layers] == [2]
    assert not prov.gdn_cache.complete and not prov.qsa_cache.complete
    assert prov.ple_cache.complete
    parsed = q4.Qwen4RuntimeProvenance.from_json(prov.to_json())
    assert parsed.to_dict() == prov.to_dict()
    assert parsed.fingerprint() == prov.fingerprint()
    verdict = _strict(prov)
    codes = _codes(verdict)
    assert q4.GDN_CACHE_INCOMPLETE in codes
    assert q4.QSA_CACHE_INCOMPLETE in codes
    assert q4.OPERATOR_LAYER_COVERAGE in codes
    assert not verdict.complete
    assert not verdict.passed


def test_complete_sp2_unequal_shard_fixture_positive(fixture_catalog):
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["sp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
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
    assert layout.total_tokens == 3 and layout.shard_lengths == (1, 2)
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes, sp_layout=layout)
    gdn_layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        gdn_layers.append(
            _gdn_layer(
                layer_id,
                key_heads=_head(16, 8, axis="sp", ids=tuple(range(8))),
                value_heads=_head(32, 16, axis="sp", ids=tuple(range(16))),
                conv_state=_meta((1, 4096, 3)),
                recurrent_state=_meta((1, 16, 128, 128)),
            )
        )
    qsa_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        qsa_layers.append(
            _qsa_layer(
                layer_id,
                query_heads=_head(16, 8, axis="sp", ids=tuple(range(8))),
                kv_heads=_head(2, 2, axis="sp", replication=2, ids=(0, 1)),
                indexer_query_heads=_head(4, 4, axis="sp", replication=2, ids=(0, 1, 2, 3)),
                indexer_kv_heads=_head(1, 1, axis="sp", replication=2, ids=(0,)),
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
    assert verdict.complete and verdict.fallback_free
