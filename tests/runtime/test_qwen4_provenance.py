# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for Qwen4 runtime provenance schema, validator, and adapters."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.qwen4 import spec as q4spec
from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb


def _head(
    full: int,
    local: int | None = None,
    *,
    axis: str = "none",
    replication: int = 1,
    ids: tuple[int, ...] | None = None,
):
    if local is None:
        local = full
    if ids is None:
        ids = tuple(range(local))
    return rb.HeadShardingReadback(full, local, ids, axis, replication, "contiguous")


def _meta(shape, dtype="bfloat16", device="cuda:0", contiguous=True):
    return rb.TensorObservation.metadata(
        shape=tuple(shape), dtype=dtype, device=device, is_contiguous=contiguous
    )


def _topology_cuda():
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    return rb.RuntimeTopologyReadback(
        platform="cuda",
        architecture="sm90",
        device="NVIDIA H100",
        device_index=0,
        torch_version="2.15.0",
        world_size=1,
        rank=0,
        distributed_initialized=False,
        groups=axes,
        sp_layout=None,
    )


def _topology(
    *,
    platform="cuda",
    architecture="sm90",
    world_size=1,
    rank=0,
    axes=None,
    sp_layout=None,
    initialized=False,
    device_index=0,
):
    if axes is None:
        axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    if platform == "rocm":
        architecture = "gfx942"
    return rb.RuntimeTopologyReadback(
        platform=platform,
        architecture=architecture,
        device="GPU",
        device_index=device_index,
        torch_version="2.15.0",
        world_size=world_size,
        rank=rank,
        distributed_initialized=initialized,
        groups=axes,
        sp_layout=sp_layout,
    )


def _model():
    return q4.Qwen4ModelIdentityReadback(
        checkpoint_source="huggingface",
        checkpoint_revision=q4spec.REVISIONS["huggingface"],
        config_sha256=q4spec.CONFIG_SHA256,
        tokenizer_sha256=q4spec.TOKENIZER_SHA256,
        weight_sha256="a1" * 32,
        weight_hash_evidence="qw4-04-loader-receipt",
    )


def _gdn_layers():
    layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        layers.append(
            q4.GDNLayerReadback(
                layer_id=layer_id,
                layer_type="gdn",
                key_heads=_head(16),
                value_heads=_head(32),
                slots=1,
                active_slots=(0,),
                conv_state=_meta((1, 8192, 3)),
                recurrent_state=_meta((1, 32, 128, 128)),
                conv_layout="dim_first",
                conv_channel_order="q_k_v",
                recurrent_layout="v_major",
            )
        )
    return tuple(layers)


def _qsa_layers_bf16():
    layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16),
                kv_heads=_head(2),
                indexer_query_heads=_head(4),
                indexer_kv_heads=_head(1),
                kv_cache_dtype="bfloat16",
                kv_cache_layout="paged_bf16_kv",
                kv_axis_order="pages_page_kvheads_head",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="paged_compressed_block_bfloat16",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id=None,
                scale_dtype=None,
                scale_group_size=None,
                page_size=4,
                num_pages=2,
                used_pages=1,
                kv_tensors=(
                    _meta((2, 4, 2, 256)),
                    _meta((2, 4, 2, 256)),
                ),
                kv_packed=None,
                kv_scales=None,
                indexer_cache=_meta((2, 1, 128)),
            )
        )
    return tuple(layers)


def _ple_layer(
    *,
    placement="pinned_host",
    shard_count=1,
    shard_index=0,
    frozen=True,
    storage_dtype="bfloat16",
    recipe=None,
    scale_dtype=None,
    group_size=None,
    table=None,
    conv_device="cuda:0",
):
    if table is None and placement != "safetensors_stream":
        table = _meta(
            (q4.ple_table_geometry()["rounded_logical_rows"], 128),
            dtype="bfloat16" if storage_dtype == "bfloat16" else "float8_e4m3fn",
            device="cpu" if placement == "pinned_host" else "cuda:0",
        )
    return q4.PLELayerReadback(
        layer_id=2,
        layer_type="ple",
        placement=placement,
        storage_dtype=storage_dtype,
        storage_quant_rounding_id=recipe,
        storage_scale_dtype=scale_dtype,
        storage_scale_group_size=group_size,
        frozen=frozen,
        shard_count=shard_count,
        shard_index=shard_index,
        table_metadata_source=(
            "safetensors_header" if placement == "safetensors_stream" else "loaded_tensor"
        ),
        table=table,
        conv_state=_meta((1, 2048, 3), device=conv_device),
        conv_layout="dim_first",
        slots=1,
        active_slots=(0,),
    )


def _ple_cache(**kwargs):
    return q4.PLECacheReadback.from_layers((_ple_layer(**kwargs),))


def _disabled_split():
    return rb.SplitPolicyReadback(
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
        fallback_reasons=(),
    )


def _qsa_aux(role: str, kv_precision: str = "bfloat16", *, include_generated: bool = True):
    if not role.startswith("qsa."):
        return {}
    aux = {}
    if include_generated:
        aux.update(
            {
                "qsa.readback_domain": "qwen4_qsa",
                "qsa.producer": "qwen4_qsa_runtime",
            }
        )
    if role in {"qsa.attention.prefill", "qsa.attention.decode"}:
        aux.update(
            {
                "qsa.domain": "qsa_block_sparse",
                "qsa.block_sparse": "true",
                "qsa.output_gate": "sigmoid",
                "qsa.indexer_required": "true",
                "qsa.kv_precision": kv_precision,
            }
        )
    return aux


def _fixture_catalog(platform="cuda"):
    catalog = {}
    for role in q4.ALL_ROLES:
        backend = f"rlkernel.qwen4.{role}.v1"
        kernel = f"kernel.{role}.v1"
        schedule = f"schedule.{role}.v1"
        required = _qsa_aux(role)
        if role == "logp":
            required = {"logp.fused_lm_head": "false"}
        acc = None if role in q4.NULL_ACCUMULATOR_ROLES else "float32"
        catalog[role] = (
            q4.QualifiedOperatorIdentity(
                actual_backend=backend,
                kernel_id=kernel,
                schedule_id=schedule,
                platforms=frozenset({platform}),
                required_aux=required,
                production_ready=True,
                reference_only=False,
                accumulator_dtype=acc,
            ),
        )
    return catalog


def _entry(
    role: str,
    *,
    layer_scope: str | None = None,
    phase_scope: str = "all",
    callsite_scope: str = "all",
    platform: str = "cuda",
    catalog=None,
    **overrides,
):
    catalog = catalog if catalog is not None else _fixture_catalog(platform)
    identity = catalog[role][0]
    if layer_scope is None:
        layer_scope = q4.ROLE_SCOPES[role]
    aux = _qsa_aux(role)
    if role == "logp":
        aux = {"logp.fused_lm_head": "false"}
    aux.update(identity.required_aux)
    values = dict(
        requested_backend=identity.actual_backend,
        actual_backend=identity.actual_backend,
        platform=platform,
        kernel_id=identity.kernel_id,
        schedule_id=identity.schedule_id,
        accumulator_dtype=identity.accumulator_dtype,
        quant_scale_rounding_id=None,
        split_policy=_disabled_split(),
        fallback=False,
        fallback_reasons=(),
        prior_rejections=(),
        production_ready=True,
        reference_only=False,
        layer_scope=layer_scope,
        phase_scope=phase_scope,
        callsite_scope=callsite_scope,
        auxiliary_evidence=aux,
    )
    values.update(overrides)
    return q4.Qwen4OperatorEntry(**values)


def _complete_fixture(platform="cuda", catalog=None):
    catalog = catalog if catalog is not None else _fixture_catalog(platform)
    gdn = q4.GDNCacheReadback.from_layers(_gdn_layers())
    qsa = q4.QSACacheReadback.from_layers(_qsa_layers_bf16())
    ple = _ple_cache()
    topology = _topology(platform=platform)
    precision = q4.derive_precision_summary(gdn, qsa, ple)
    observed = ("decode",)
    operators = {}
    for role in q4.ALL_ROLES:
        if role == "qsa.kv_quant":
            continue
        if role.endswith(".prefill"):
            continue
        if role.endswith(".decode"):
            phase_scope = "phase:decode"
        else:
            phase_scope = "all"
        entry = _entry(role, phase_scope=phase_scope, platform=platform, catalog=catalog)
        key = q4._derive_operator_key(
            role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
        )
        operators[key] = entry
    return q4.Qwen4RuntimeProvenance(
        schema=q4.QWEN4_RUNTIME_PROVENANCE_SCHEMA,
        model=_model(),
        topology=topology,
        gdn_cache=gdn,
        qsa_cache=qsa,
        ple_cache=ple,
        precision=precision,
        execution_side="training",
        observed_phases=observed,
        operators=operators,
    )


def _resign(prov: q4.Qwen4RuntimeProvenance, **changes):
    values = dict(
        schema=prov.schema,
        model=changes.get("model", prov.model),
        topology=changes.get("topology", prov.topology),
        gdn_cache=changes.get("gdn_cache", prov.gdn_cache),
        qsa_cache=changes.get("qsa_cache", prov.qsa_cache),
        ple_cache=changes.get("ple_cache", prov.ple_cache),
        execution_side=changes.get("execution_side", prov.execution_side),
        observed_phases=changes.get("observed_phases", prov.observed_phases),
        operators=changes.get("operators", prov.operators),
    )
    values["precision"] = q4.derive_precision_summary(
        values["gdn_cache"], values["qsa_cache"], values["ple_cache"]
    )
    return q4.Qwen4RuntimeProvenance(**values)


def _set_entry(prov, key: str, entry):
    operators = dict(prov.operators)
    operators[key] = entry
    return _resign(prov, operators=operators)


def _codes(verdict):
    return {issue.code for issue in verdict.issues}


@pytest.fixture
def fixture_catalog(monkeypatch):
    catalog = _fixture_catalog()
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    return catalog


@pytest.fixture
def fixture_prov(fixture_catalog):
    return _complete_fixture(catalog=fixture_catalog)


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
    with pytest.raises(ValueError):
        q4.Qwen4ModelIdentityReadback.from_metadata(
            "huggingface",
            q4spec.REVISIONS["huggingface"],
            config_bytes + b" ",
            tokenizer_bytes,
            weight_sha256="c3" * 32,
            weight_hash_evidence="qw4-04-loader-receipt",
        )
    with pytest.raises(ValueError):
        q4.Qwen4ModelIdentityReadback.from_metadata(
            "unknown",
            "0" * 40,
            config_bytes,
            tokenizer_bytes,
            weight_sha256="c3" * 32,
            weight_hash_evidence="qw4-04-loader-receipt",
        )

    prov = _complete_fixture(catalog=fixture_catalog)
    bad = _resign(
        prov,
        model=replace(prov.model, checkpoint_source="unknown"),
    )
    assert q4.MODEL_IDENTITY_UNPINNED in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )
    bad = _resign(prov, model=replace(prov.model, weight_sha256="0" * 64))
    assert q4.MODEL_IDENTITY_UNPINNED in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )
    bad = _resign(prov, model=replace(prov.model, weight_hash_evidence="placeholder"))
    assert q4.MODEL_IDENTITY_UNPINNED in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def test_complete_fixture_strict_positive_and_roundtrip(fixture_prov, monkeypatch):
    verdict = q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True)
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
    with pytest.raises(ValueError):
        q4.Qwen4RuntimeProvenance.from_dict(tampered)
    with pytest.raises(ValueError):
        q4.Qwen4RuntimeProvenance.from_json('{"a":1,"a":2}')
    with pytest.raises(ValueError):
        q4.Qwen4RuntimeProvenance.from_json('{"a":NaN}')

    # Default catalog has only ple.hash and default strict rejects metadata.
    strict_metadata = q4.validate_qwen4_runtime_provenance(fixture_prov)
    assert not strict_metadata.passed
    assert q4.TENSOR_OBSERVATION_UNVERIFIED in _codes(strict_metadata)
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", q4._base_qualified_catalog())
    strict_default = q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True)
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(strict_default)


def test_topology_and_head_sharding_negatives(fixture_catalog):
    prov = _complete_fixture(catalog=fixture_catalog)
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(2, 1, "gloo", (0, 1))
    topology = _topology(
        world_size=2,
        rank=1,
        initialized=True,
        axes=axes,
    )
    bad = _resign(prov, topology=topology)
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.TOPOLOGY_TRANSPORT in codes

    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(2, 1, "nccl", (0, 0))
    topology = _topology(world_size=2, rank=1, initialized=True, axes=axes)
    bad = _resign(prov, topology=topology)
    assert q4.TOPOLOGY_MEMBERSHIP in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )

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
    result = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    assert q4.TOPOLOGY_SP_LAYOUT in _codes(result)
    tampered_layout = replace(layout, cross_rank_sha256="0" * 64)
    topology = _topology(
        world_size=2, rank=0, initialized=True, axes=axes, sp_layout=tampered_layout
    )
    bad = _resign(prov, topology=topology)
    assert q4.TOPOLOGY_SP_LAYOUT in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )

    # SP+CP hard gate.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["sp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    axes["cp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes, sp_layout=layout)
    bad = _resign(prov, topology=topology)
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def test_gdn_qsa_ple_cache_negatives(fixture_catalog):
    prov = _complete_fixture(catalog=fixture_catalog)
    # Missing GDN layer.
    partial = q4.GDNCacheReadback.from_layers(_gdn_layers()[:-1])
    bad = _resign(prov, gdn_cache=partial)
    verdict = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    assert q4.GDN_CACHE_INCOMPLETE in _codes(verdict)
    assert not verdict.complete
    # Non-q_k_v conv order profile.
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], conv_channel_order="q_v_k")
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )
    # Device mismatch and occupancy.
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], conv_state=_meta((1, 8192, 3), device="cpu"), active_slots=None)
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.CACHE_DEVICE_MISMATCH in codes and q4.CACHE_OCCUPANCY_MISSING in codes
    # Head sharding wrong official full heads.
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], key_heads=_head(15, 16, ids=tuple(range(16))))
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    assert q4.HEAD_SHARDING_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )

    # QSA malformed NVFP4 recipe -> OPERATOR_QUANT_RECIPE_UNKNOWN.
    nvfp4_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        nvfp4_layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16),
                kv_heads=_head(2),
                indexer_query_heads=_head(4),
                indexer_kv_heads=_head(1),
                kv_cache_dtype="nvfp4",
                kv_cache_layout="vllm_nvfp4_paged_row",
                kv_axis_order="pages_page_kvheads_row",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="paged_compressed_block_bfloat16",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id="bad-recipe",
                scale_dtype="e4m3fn",
                scale_group_size=16,
                page_size=4,
                num_pages=2,
                used_pages=1,
                kv_tensors=(
                    _meta((2, 4, 2, 144), dtype="uint8"),
                    _meta((2, 4, 2, 144), dtype="uint8"),
                ),
                kv_packed=None,
                kv_scales=None,
                indexer_cache=_meta((2, 1, 128)),
            )
        )
    bad = _resign(prov, qsa_cache=q4.QSACacheReadback.from_layers(nvfp4_layers))
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN in codes
    assert q4.OPERATOR_QUANT_RECIPE_MISMATCH in codes

    # PLE frozen/placement/shard/FP8 negatives.
    bad = _resign(prov, ple_cache=_ple_cache(frozen=False))
    assert q4.PLE_NOT_FROZEN in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )
    bad = _resign(
        prov,
        ple_cache=q4.PLECacheReadback.from_layers(
            (_ple_layer(placement="safetensors_stream", table=None, shard_count=2),)
        ),
    )
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.PLE_SHARD_MISMATCH in codes
    fp8 = _ple_cache(
        storage_dtype="fp8",
        recipe="e4m3-per16/qwen4-ple-v1",
        scale_dtype="e4m3fn",
        group_size=16,
    )
    bad = _resign(prov, ple_cache=fp8)
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def test_operator_policy_domain_fallback_negatives(monkeypatch, fixture_catalog, fixture_prov):
    key = "gemm"
    base = fixture_prov.operators[key]
    for aux, code in (
        ({"attention.readback_domain": "standard_softmax"}, q4.OPERATOR_DOMAIN_MISMATCH),
        ({"fallback": "true"}, q4.OPERATOR_FALLBACK),
        ({"x": "fallback_used"}, q4.OPERATOR_FALLBACK),
        ({"operator_readback.implementation": "production"}, q4.OPERATOR_ROUTE_MISMATCH),
        ({"semantic.target": "rollout"}, q4.OPERATOR_ROUTE_MISMATCH),
    ):
        merged = dict(base.auxiliary_evidence)
        merged.update(aux)
        bad = _set_entry(fixture_prov, key, replace(base, auxiliary_evidence=merged))
        assert code in _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))

    bad_entry = replace(base, requested_backend="none")
    assert q4.OPERATOR_POLICY_INVALID in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )
    bad_entry = replace(base, requested_backend="other.backend")
    assert q4.OPERATOR_POLICY_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )
    bad_entry = replace(
        base, actual_backend="torch.reference.kernel", requested_backend="torch.reference.kernel"
    )
    codes = _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )
    assert q4.OPERATOR_REFERENCE_ONLY in codes
    bad_entry = replace(base, actual_backend="unknown.kernel")
    codes = _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )
    assert q4.OPERATOR_PLACEHOLDER in codes
    bad_entry = replace(base, accumulator_dtype="bfloat16")
    assert q4.OPERATOR_ACCUMULATOR_DTYPE in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )
    # QSA producer is required independently of catalog required_aux.
    qkey = "qsa.qk_norm"
    qbase = fixture_prov.operators[qkey]
    relaxed = dict(fixture_catalog)
    qidentity = relaxed[qkey][0]
    relaxed[qkey] = (
        replace(
            qidentity,
            required_aux={
                key: value for key, value in qidentity.required_aux.items() if key != "qsa.producer"
            },
        ),
    )
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", relaxed)
    assert q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True).passed
    aux = dict(qbase.auxiliary_evidence)
    aux.pop("qsa.producer")
    bad = _set_entry(fixture_prov, qkey, replace(qbase, auxiliary_evidence=aux))
    verdict = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    assert any(
        issue.code == q4.OPERATOR_QSA_EVIDENCE and "qsa.producer" in issue.path
        for issue in verdict.issues
    )
    # A catalog-pinned producer value mismatch is also rejected.
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", fixture_catalog)
    aux = dict(qbase.auxiliary_evidence)
    aux["qsa.producer"] = "other_qsa_producer"
    bad = _set_entry(fixture_prov, qkey, replace(qbase, auxiliary_evidence=aux))
    assert q4.OPERATOR_QSA_EVIDENCE in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def test_split_raw_negatives(monkeypatch, fixture_catalog, fixture_prov):
    key = "gemm"
    base = fixture_prov.operators[key]

    def validate_split(split, aux_extra=None):
        aux = dict(base.auxiliary_evidence)
        if aux_extra:
            aux.update(aux_extra)
        entry = replace(base, split_policy=split, auxiliary_evidence=aux)
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, entry), allow_metadata_only=True
        )

    missing = replace(_disabled_split(), requested_mode=None)
    assert q4.OPERATOR_SPLIT_REQUESTED_MISSING in _codes(validate_split(missing))
    auto = replace(_disabled_split(), requested_mode="auto")
    assert q4.OPERATOR_SPLIT_AUTO in _codes(validate_split(auto))
    bad_none = replace(_disabled_split(), requested_mode="fixed", requested_split_size=2)
    assert q4.OPERATOR_SPLIT_KIND_MISMATCH in _codes(validate_split(bad_none))
    bad_boundary = rb.SplitPolicyReadback(
        split_kind="reduction_k",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 1), (1, 5)),
        total_units=5,
        merge_order="k_ascending",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    canonical = f"rlkernel.qwen4.split.{key}.v1"
    monkeypatch.setattr(
        q4,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": (canonical,), "rocm": ()},
    )
    verdict = validate_split(bad_boundary, {"split.plan_backend": canonical})
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(verdict)
    good = replace(bad_boundary, boundaries=((0, 2), (2, 4)), total_units=4)
    assert q4.OPERATOR_SPLIT_BOUNDARIES not in _codes(
        validate_split(good, {"split.plan_backend": canonical})
    )
    forbidden = replace(good)
    verdict = validate_split(forbidden, {"split.plan_backend": "flashinfer_requested_only"})
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    verdict = validate_split(forbidden, {"split.plan_backend": "requested_only"})
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    # No allowlist -> profile unsupported.
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS", {"cuda": (), "rocm": ()})
    verdict = validate_split(good, {"split.plan_backend": canonical})
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(verdict)
    downcast = replace(good, downcast_at=None)
    monkeypatch.setattr(
        q4, "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS", {"cuda": (canonical,), "rocm": ()}
    )
    assert q4.OPERATOR_SPLIT_DOWNCAST in _codes(
        validate_split(downcast, {"split.plan_backend": canonical})
    )
    source = replace(good, source="reference")
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(
        validate_split(source, {"split.plan_backend": canonical})
    )


def test_phase_coverage_callsite_and_aggregate(monkeypatch, fixture_catalog, fixture_prov):
    # Removing a required role yields ROLE_MISSING and complete false.
    operators = dict(fixture_prov.operators)
    operators.pop("final_norm")
    bad = _resign(fixture_prov, operators=operators)
    verdict = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    assert q4.OPERATOR_ROLE_MISSING in _codes(verdict)
    assert not verdict.complete

    # Phase-suffixed role with phase_scope all is forbidden.
    key = "gdn.conv.decode@phase=decode"
    entry = fixture_prov.operators[key]
    bad_entry = replace(entry, phase_scope="all")
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # Phase-agnostic entry carrying a single-phase aux marker is rejected.
    key = "gemm"
    entry = fixture_prov.operators[key]
    aux = dict(entry.auxiliary_evidence)
    aux["dispatch.attention_phase"] = "decode"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, replace(entry, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # HC callsite partition vs homogeneous all and mixing conflict.
    hc_role = "hc.combine_norm"
    catalog = fixture_catalog
    all_entry = fixture_prov.operators[hc_role]
    attention_entry = _entry(
        hc_role,
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:attention",
        catalog=catalog,
    )
    moe_entry = _entry(
        hc_role,
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:moe",
        catalog=catalog,
    )
    operators = dict(fixture_prov.operators)
    operators.pop(hc_role)
    operators["hc.combine_norm@callsite=attention"] = attention_entry
    operators["hc.combine_norm@callsite=moe"] = moe_entry
    prov_part = _resign(fixture_prov, operators=operators)
    assert q4.validate_qwen4_runtime_provenance(prov_part, allow_metadata_only=True).passed
    operators["hc.combine_norm"] = all_entry
    prov_mixed = _resign(fixture_prov, operators=operators)
    assert q4.OPERATOR_ROLE_CONFLICT in _codes(
        q4.validate_qwen4_runtime_provenance(prov_mixed, allow_metadata_only=True)
    )

    # Aggregate full partition + fallback merge + selector-dependent aux omission.
    agg_entries = {
        "gemm@layer=0": _entry(
            "gemm", layer_scope="layer:0", phase_scope="phase:decode", catalog=catalog
        ),
        "gemm@layer=1": _entry(
            "gemm", layer_scope="layer:1", phase_scope="phase:decode", catalog=catalog
        ),
    }
    # Canvas for role gemm is all 40 layers, so partial partition must fail.
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks("gemm", agg_entries, observed_phases=("decode",))
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks("gdn.conv.decode", agg_entries, observed_phases=("decode",))
    # Build a tiny full partition by using a non-suffixed role with one-layer scope:
    # ple.gate_conv uses ple_layers = (2,) and observed phase decode.
    e = _entry("ple.gate_conv", phase_scope="all", catalog=catalog)
    agg = q4.aggregate_role_readbacks(
        "ple.gate_conv", {"ple.gate_conv": e}, observed_phases=("decode",)
    )
    assert agg.layer_scope == "ple_layers"
    assert agg.phase_scope == "all" and agg.callsite_scope == "all"

    # Aggregate execution_mode difference is a semantic divergence, not excluded.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:attention",
        auxiliary_evidence={**e.auxiliary_evidence, "operator_readback.execution_mode": "eager"},
        catalog=catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="all",
        callsite_scope="callsite:moe",
        auxiliary_evidence={
            **e.auxiliary_evidence,
            "operator_readback.execution_mode": "compiled_cuda_graph",
        },
        catalog=catalog,
    )
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks(
            "hc.combine_norm",
            {
                "hc.combine_norm@callsite=attention": att,
                "hc.combine_norm@callsite=moe": moe,
            },
            observed_phases=("decode",),
        )


def test_dispatch_adapter_shapes_and_errors(monkeypatch, fixture_catalog, fixture_prov):
    role = "qsa.attention.decode"
    key_aux = dict(
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
    )
    registry_payload = {
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.qsa.attention.decode.v1",
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "prior_rejections": [],
        "capability": {
            "backend_id": "rlkernel.qwen4.qsa.attention.decode.v1",
            "implementation_kind": "production",
        },
        "contract": {"reduction": {"acc_dtype": "fp32"}},
    }
    record = q4.operator_backend_from_dispatch_provenance(
        registry_payload,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=key_aux["kernel_id"],
        schedule_id=key_aux["schedule_id"],
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert record.operator_key == "qsa.attention.decode@phase=decode"
    assert record.entry.auxiliary_evidence["dispatch.provenance_source"] == "registry"
    assert record.entry.auxiliary_evidence["dispatch.actual_backend_source"] == "actual_backend"
    assert record.entry.auxiliary_evidence["registry.capability_sha256"]
    assert record.entry.auxiliary_evidence["registry.contract_sha256"]
    assert record.entry.requested_backend == "auto"
    validated = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, record.operator_key, record.entry),
        allow_metadata_only=True,
    )
    assert validated.passed, validated.issues
    # acc_dtype source cross-check rejects mismatch.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {**registry_payload, "contract": {"reduction": {"acc_dtype": "bf16"}}},
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=key_aux["kernel_id"],
            schedule_id=key_aux["schedule_id"],
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            provenance_source="registry",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )
    # Real attention execution.operator accum_dtype source cross-check.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **registry_payload,
                "execution": {"operator": {"accum_dtype": "bf16"}},
            },
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=key_aux["kernel_id"],
            schedule_id=key_aux["schedule_id"],
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            provenance_source="registry",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )
    # Platform mismatch in source provenance raises.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {**registry_payload, "platform": "rocm"},
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=key_aux["kernel_id"],
            schedule_id=key_aux["schedule_id"],
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            provenance_source="registry",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )
    # attention_mode decode attests phase and maps to dispatch.attention_phase.
    mode_record = q4.operator_backend_from_dispatch_provenance(
        {**registry_payload, "attention_mode": "decode"},
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=key_aux["kernel_id"],
        schedule_id=key_aux["schedule_id"],
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert mode_record.entry.auxiliary_evidence["dispatch.attention_phase"] == "decode"
    # Direct Vime ProviderResult matches both registry and vime inference and
    # therefore requires explicit provenance_source="vime".
    vime_payload = {
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.qsa.attention.decode.v1",
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {"backend_id": "rlkernel.qwen4.qsa.attention.decode.v1"},
        "contract": {"x": 1},
        "request": {"tp_world_size": 1},
        "execution": {"role": "vime_training_selected_logprob"},
        "cp_row_ownership": {"layout": "x"},
        "num_vocab_tiles": 1,
    }
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            vime_payload,
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=key_aux["kernel_id"],
            schedule_id=key_aux["schedule_id"],
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )
    vime_record = q4.operator_backend_from_dispatch_provenance(
        vime_payload,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=key_aux["kernel_id"],
        schedule_id=key_aux["schedule_id"],
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="vime",
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert vime_record.entry.auxiliary_evidence["vime.execution.role"] == (
        "vime_training_selected_logprob"
    )
    assert vime_record.entry.auxiliary_evidence["dispatch.actual_backend_source"] == (
        "actual_backend"
    )

    # QSA-prefixed descriptor using semantic_op=attention is not standard,
    # whereas a standard attention ID is rejected for a qsa role.
    qsa_descriptor = {
        "interface": "vllm.attention.forward",
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.qsa.attention.decode.v1",
        "platform": "cuda",
        "fallback": False,
        "semantic_instance": {
            "backend_id": "qwen4.qsa.attention",
            "semantic_op": "attention",
            "implementation_reference": "qwen4.qsa.attention.op",
        },
        "capability": {"backend_id": "rlkernel.qwen4.qsa.attention.decode.v1"},
        "contract": {},
    }
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **qsa_descriptor,
                "actual_backend": "single_batch_fa4_kernel_sm100_no_splitkv",
            },
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=key_aux["kernel_id"],
            schedule_id=key_aux["schedule_id"],
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            provenance_source="vllm",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )


def test_operator_readback_adapter_rocm_platform_and_validator(
    monkeypatch, fixture_catalog, fixture_prov
):
    role = "gemm"
    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id="rlkernel.qwen4.gemm.v1",
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "rocm",
            "runtime_platform": "cuda",
            "execution": {"actual_backend": "rlkernel.qwen4.gemm.v1"},
            "fallback": False,
        },
    )
    record = q4.operator_backend_from_operator_readback(
        readback,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )
    aux = record.entry.auxiliary_evidence
    assert aux["operator_readback.platform_source"] == "authored_platform"
    assert "operator_readback.provenance.runtime_platform" not in aux
    assert "operator_readback.provenance.execution.runtime_platform" not in aux

    # Nested execution.runtime_platform is accepted as authored platform source.
    readback2 = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                "execution": {
                    "actual_backend": "rlkernel.qwen4.gemm.v1",
                    "runtime_platform": "rocm",
                },
                "fallback": False,
            },
        }
    )
    record2 = q4.operator_backend_from_operator_readback(
        readback2,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )
    assert (
        record2.entry.auxiliary_evidence["operator_readback.platform_source"] == "runtime_platform"
    )
    # Helper-injected top-level runtime_platform on ROCm is accepted and omitted.
    readback3 = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                "runtime_platform": "cuda",
                "execution": {"actual_backend": "rlkernel.qwen4.gemm.v1"},
                "fallback": False,
            },
        }
    )
    record3 = q4.operator_backend_from_operator_readback(
        readback3,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="rlkernel.qwen4.gemm.v1",
        production_ready=True,
        reference_only=False,
    )
    assert record3.entry.auxiliary_evidence["operator_readback.platform_source"] == (
        "helper_injected_runtime_platform"
    )
    assert "operator_readback.provenance.runtime_platform" not in record3.entry.auxiliary_evidence

    # Wrong authored platform raises.
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            readback,
            role=role,
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.gemm.v1",
            schedule_id="schedule.gemm.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="rlkernel.qwen4.gemm.v1",
            production_ready=True,
            reference_only=False,
        )


def test_gemm_adapter_probes_and_fallback(monkeypatch):
    from rl_engine.ops.gemm import det_gemm as gemm_mod

    role = "gemm"

    def call(**overrides):
        kwargs = dict(
            role=role,
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.gemm.v1",
            schedule_id="schedule.gemm.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            fallback=False,
            fallback_reasons=(),
            production_ready=True,
            reference_only=False,
        )
        kwargs.update(overrides)
        return q4.operator_backend_from_gemm_backend(**kwargs)

    monkeypatch.setattr(gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.sm90.v1")
    monkeypatch.setattr(
        gemm_mod,
        "det_gemm_fallback_reason",
        lambda: "cuBLASLt no-split-K startup contract is unavailable",
    )
    record = call(gemm_sm90_probe=lambda: True)
    assert record.entry.fallback is True
    assert "cuBLASLt no-split-K startup contract is unavailable" in record.entry.fallback_reasons

    monkeypatch.setattr(gemm_mod, "det_gemm_fallback_reason", lambda: None)
    record = call(gemm_sm90_probe=lambda: True)
    assert record.entry.fallback is False
    with pytest.raises(ValueError):
        call(gemm_sm90_probe=lambda: False)
    # Unconfigured/default sm90 probe is fail-closed (host-independent).
    monkeypatch.setattr(q4, "_default_sm90_probe", lambda: False)
    with pytest.raises(ValueError):
        call()

    monkeypatch.setattr(
        gemm_mod,
        "det_gemm_backend_id",
        lambda: "rlkernel.det_gemm.cublaslt_nosplitk.v1",
    )
    record = call(gemm_contract_probe=lambda: True)
    assert record.entry.actual_backend == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
    with pytest.raises(ValueError):
        call(gemm_contract_probe=lambda: False)

    monkeypatch.setattr(
        gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.triton_mfma_rocm.v1"
    )
    assert (
        call(platform="rocm", gemm_rocm_mfma_probe=lambda: True).entry.actual_backend
        == "rlkernel.det_gemm.triton_mfma_rocm.v1"
    )
    with pytest.raises(ValueError):
        call(platform="rocm", gemm_rocm_mfma_probe=lambda: False)


def test_attention_plan_adapter(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    role = "qsa.attention.decode"
    plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    record = q4.operator_backend_from_attention_plan(
        plan,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        accumulator_dtype="float32",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert record.entry.split_policy.split_kind == "none"
    assert "split.plan_backend" not in record.entry.auxiliary_evidence
    plan_validated = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, record.operator_key, record.entry),
        allow_metadata_only=True,
    )
    assert plan_validated.passed, plan_validated.issues
    with pytest.raises(ValueError):
        q4.operator_backend_from_attention_plan(
            plan,
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id="kernel.qsa.attention.decode.v1",
            schedule_id="schedule.qsa.attention.decode.v1",
            actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
            requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
            production_ready=True,
            reference_only=False,
            accumulator_dtype="bfloat16",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )

    active = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=4,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=4,
        boundaries=((0, 4), (4, 8)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    monkeypatch.setattr(
        q4,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    active_record = q4.operator_backend_from_attention_plan(
        active,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        accumulator_dtype="float32",
        expected_fallback=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert active_record.entry.split_policy.split_kind == "kv_tokens"
    assert active_record.entry.split_policy.total_units == 8
    assert active_record.entry.auxiliary_evidence["split.plan_backend"] == (
        "rlkernel.qwen4.split.qsa.v1"
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_attention_plan(
            active,
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id="kernel.qsa.attention.decode.v1",
            schedule_id="schedule.qsa.attention.decode.v1",
            actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
            requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
            production_ready=True,
            reference_only=False,
            expected_fallback=True,
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )
    fallback_plan = replace(
        active, fallback=True, fallback_reason="fallback to safe path", backend="reference"
    )
    fb_record = q4.operator_backend_from_attention_plan(
        fallback_plan,
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id="kernel.qsa.attention.decode.v1",
        schedule_id="schedule.qsa.attention.decode.v1",
        actual_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        requested_backend="rlkernel.qwen4.qsa.attention.decode.v1",
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    assert fb_record.entry.fallback is True
    assert fb_record.entry.auxiliary_evidence["split.plan_backend"] == "reference"


def test_semantic_adapter_relations_and_flags():
    from rl_engine.runtime.semantic_registry import (
        OperatorBackendDescriptor,
        OperatorInstanceProvenance,
        OperatorRequirements,
        OperatorResolution,
        OperatorResolutionTrace,
    )

    descriptor = OperatorBackendDescriptor(
        semantic_op="ffn",
        backend_id="rlkernel.qwen4.ffn.test.v1",
        supported_targets=frozenset({"training"}),
        supported_devices=frozenset({"cpu"}),
        supported_dtypes=frozenset({"float32"}),
        supported_topologies={},
        determinism_or_alignment_properties={"strict_observable": True},
        lifecycle="process",
        implementation_class_or_factory="rl_engine.ops.ffn.qwen3.Qwen3FFNOp",
        fallback_policy="error",
        version_or_build_fingerprint="v1",
    )
    instance = OperatorInstanceProvenance(
        semantic_op="ffn",
        backend_id=descriptor.backend_id,
        target="training",
        factory_reference="rl_engine.ops.ffn.qwen3.Qwen3FFNOp",
        concrete_implementation="rl_engine.ops.ffn.qwen3.Qwen3FFNOp",
        descriptor_fingerprint=descriptor.descriptor_fingerprint,
        implementation_fingerprint="a1" * 32,
        instance_fingerprint="b2" * 32,
    )
    trace = OperatorResolutionTrace(
        semantic_op="ffn",
        requested_backend="auto",
        target="training",
        strict=True,
        status="resolved",
        concrete_backend=descriptor.backend_id,
        implementation_reference=descriptor.implementation_reference,
        descriptor_fingerprint=descriptor.descriptor_fingerprint,
        capability_decisions=(),
        fallback_attempts=(),
    )
    resolution = OperatorResolution(
        descriptor=descriptor,
        requirements=OperatorRequirements(device="cpu", dtype="float32"),
        target="training",
        strict=True,
        trace=trace,
    )
    record = q4.operator_backend_from_semantic_instance(
        resolution,
        instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="auto",
        production_ready=True,
        reference_only=False,
    )
    assert record.entry.actual_backend == descriptor.backend_id
    assert record.entry.auxiliary_evidence["semantic.target"] == "training"
    assert record.entry.auxiliary_evidence["semantic.requested_backend"] == "auto"
    assert record.entry.production_ready is True and record.entry.reference_only is False

    bad_instance = replace(instance, backend_id="other.backend")
    with pytest.raises(ValueError):
        q4.operator_backend_from_semantic_instance(
            resolution,
            bad_instance,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.gemm.v1",
            schedule_id="schedule.gemm.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            production_ready=True,
            reference_only=False,
        )
    # Explicit requested_backend must agree with trace.requested_backend.
    with pytest.raises(ValueError):
        q4.operator_backend_from_semantic_instance(
            resolution,
            instance,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.gemm.v1",
            schedule_id="schedule.gemm.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="production",
            production_ready=True,
            reference_only=False,
        )
    # Reference-token concrete implementation forces reference flags and
    # contradicts explicit production flags.
    ref_descriptor = replace(
        descriptor,
        semantic_op="ffn",
        backend_id="rlkernel.qwen4.ffn.ref.v1",
        implementation_class_or_factory="pytorch.ffn.Op",
    )
    ref_instance = replace(
        instance,
        backend_id=ref_descriptor.backend_id,
        factory_reference="pytorch.ffn.Op",
        concrete_implementation="pytorch.ffn.Op",
        descriptor_fingerprint=ref_descriptor.descriptor_fingerprint,
    )
    ref_trace = replace(
        trace,
        concrete_backend=ref_descriptor.backend_id,
        implementation_reference="pytorch.ffn.Op",
        descriptor_fingerprint=ref_descriptor.descriptor_fingerprint,
    )
    ref_resolution = replace(resolution, descriptor=ref_descriptor, trace=ref_trace)
    with pytest.raises(ValueError):
        q4.operator_backend_from_semantic_instance(
            ref_resolution,
            ref_instance,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.gemm.v1",
            schedule_id="schedule.gemm.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="rlkernel.qwen4.ffn.ref.v1",
            production_ready=True,
            reference_only=False,
        )
    ref_record = q4.operator_backend_from_semantic_instance(
        ref_resolution,
        ref_instance,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="auto",
    )
    assert ref_record.entry.production_ready is False
    assert ref_record.entry.reference_only is True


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
    with pytest.raises(ValueError):
        Endpoint(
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


def test_tp_head_sharding_fixture_and_mismatch(monkeypatch, fixture_catalog):
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes)
    gdn_layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        gdn_layers.append(
            q4.GDNLayerReadback(
                layer_id=layer_id,
                layer_type="gdn",
                key_heads=_head(16, 8, axis="tp", ids=tuple(range(8))),
                value_heads=_head(32, 16, axis="tp", ids=tuple(range(16))),
                slots=1,
                active_slots=(0,),
                conv_state=_meta((1, 4096, 3)),
                recurrent_state=_meta((1, 16, 128, 128)),
                conv_layout="dim_first",
                conv_channel_order="q_k_v",
                recurrent_layout="v_major",
            )
        )
    qsa_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        qsa_layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16, 8, axis="tp", ids=tuple(range(8))),
                kv_heads=_head(2, 1, axis="tp", ids=(0,)),
                indexer_query_heads=_head(4, 2, axis="tp", ids=(0, 1)),
                indexer_kv_heads=_head(1, 1, axis="tp", replication=2, ids=(0,)),
                kv_cache_dtype="bfloat16",
                kv_cache_layout="paged_bf16_kv",
                kv_axis_order="pages_page_kvheads_head",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="paged_compressed_block_bfloat16",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id=None,
                scale_dtype=None,
                scale_group_size=None,
                page_size=4,
                num_pages=2,
                used_pages=1,
                kv_tensors=(_meta((2, 4, 1, 256)), _meta((2, 4, 1, 256))),
                kv_packed=None,
                kv_scales=None,
                indexer_cache=_meta((2, 1, 128)),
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
    verdict = q4.validate_qwen4_runtime_provenance(prov, allow_metadata_only=True)
    assert verdict.passed, verdict.issues
    bad_layer = replace(
        gdn_layers[0],
        key_heads=_head(16, 8, axis="none", ids=tuple(range(8))),
    )
    bad_gdn = list(gdn_layers)
    bad_gdn[0] = bad_layer
    bad = _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(bad_gdn))
    assert q4.HEAD_SHARDING_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def _nvfp4_paged_layers(*, recipe="e4m3-per16/rounding-v1", tensor_shape=(2, 4, 2, 144)):
    layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16),
                kv_heads=_head(2),
                indexer_query_heads=_head(4),
                indexer_kv_heads=_head(1),
                kv_cache_dtype="nvfp4",
                kv_cache_layout="vllm_nvfp4_paged_row",
                kv_axis_order="pages_page_kvheads_row",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="paged_compressed_block_bfloat16",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id=recipe,
                scale_dtype="e4m3fn",
                scale_group_size=16,
                page_size=4,
                num_pages=2,
                used_pages=1,
                kv_tensors=(
                    _meta(tensor_shape, dtype="uint8"),
                    _meta(tensor_shape, dtype="uint8"),
                ),
                kv_packed=None,
                kv_scales=None,
                indexer_cache=_meta((2, 1, 128)),
            )
        )
    return layers


def _training_fp4_layers(*, dequant_dtype="bfloat16", packed_one_of=False, kv_packed=None):
    layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        packed = kv_packed
        if packed is None and packed_one_of:
            packed = (
                _meta((1, 2, 128), dtype="uint8"),
                _meta((1, 2, 128), dtype="uint8"),
            )
        layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16),
                kv_heads=_head(2),
                indexer_query_heads=_head(4),
                indexer_kv_heads=_head(1),
                kv_cache_dtype="nvfp4",
                kv_cache_layout="training_fp4_roundtrip",
                kv_axis_order="tokens_kvheads_head",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="training_recorded",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id="e4m3-per16/rounding-v1",
                scale_dtype="e4m3fn",
                scale_group_size=16,
                page_size=None,
                num_pages=None,
                used_pages=None,
                kv_tensors=(
                    _meta((1, 2, 256), dtype=dequant_dtype),
                    _meta((1, 2, 256), dtype=dequant_dtype),
                ),
                kv_packed=packed,
                kv_scales=None,
                indexer_cache=None,
            )
        )
    return layers


def test_qsa_and_ple_fp8_recipe_precedence(fixture_catalog, fixture_prov):
    # Paged NVFP4 wrong two-plane shape -> strict recipe mismatch.
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(_nvfp4_paged_layers(tensor_shape=(2, 4, 2, 140))),
    )
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.OPERATOR_QUANT_RECIPE_MISMATCH in codes

    # Training FP4 one-of packed/scales -> strict recipe mismatch (not constructor).
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(_training_fp4_layers(packed_one_of=True)),
    )
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.OPERATOR_QUANT_RECIPE_MISMATCH in codes

    # FP16 training FP4 is diagnostic but strict profile-unsupported (both K/V checked).
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(_training_fp4_layers(dequant_dtype="float16")),
    )
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.PROFILE_UNSUPPORTED_V1 in codes
    mixed_layers = list(_training_fp4_layers())
    k_obs, v_obs = mixed_layers[0].kv_tensors
    mixed_layers[0] = replace(mixed_layers[0], kv_tensors=(k_obs, replace(v_obs, dtype="float16")))
    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(mixed_layers),
    )
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
    assert q4.PROFILE_UNSUPPORTED_V1 in codes

    # FP8 indexer malformed recipe -> UNKNOWN before profile unsupported;
    # valid FP8 recipe -> PROFILE_UNSUPPORTED_V1.
    def fp8_indexer_layers(recipe):
        result = []
        for layer_id in q4.QSA_LAYER_IDS:
            result.append(
                q4.QSALayerReadback(
                    layer_id=layer_id,
                    layer_type="qsa",
                    query_heads=_head(16),
                    kv_heads=_head(2),
                    indexer_query_heads=_head(4),
                    indexer_kv_heads=_head(1),
                    kv_cache_dtype="bfloat16",
                    kv_cache_layout="paged_bf16_kv",
                    kv_axis_order="pages_page_kvheads_head",
                    indexer_cache_dtype="fp8",
                    indexer_cache_layout="fp8_recorded",
                    indexer_quant_rounding_id=recipe,
                    indexer_scale_dtype="e4m3fn",
                    indexer_scale_group_size=16,
                    quant_scale_rounding_id=None,
                    scale_dtype=None,
                    scale_group_size=None,
                    page_size=4,
                    num_pages=2,
                    used_pages=1,
                    kv_tensors=(_meta((2, 4, 2, 256)), _meta((2, 4, 2, 256))),
                    kv_packed=None,
                    kv_scales=None,
                    indexer_cache=_meta((2, 128), dtype="uint8"),
                )
            )
        return result

    bad = _resign(
        fixture_prov,
        qsa_cache=q4.QSACacheReadback.from_layers(fp8_indexer_layers("e4m3-per16/reference")),
    )
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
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
    codes = _codes(q4.validate_qwen4_runtime_provenance(good_fp8, allow_metadata_only=True))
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
    codes = _codes(q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True))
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
    codes = _codes(q4.validate_qwen4_runtime_provenance(good_ple, allow_metadata_only=True))
    assert q4.OPERATOR_QUANT_RECIPE_UNKNOWN not in codes
    assert q4.PROFILE_UNSUPPORTED_V1 in codes


def test_operator_readback_rocm_strict_through_validator(monkeypatch):
    catalog = _fixture_catalog("rocm")
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    prov = _complete_fixture(platform="rocm", catalog=catalog)
    role = "gemm"
    identity = catalog[role][0]
    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=identity.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "runtime_platform": "cuda",
            "execution": {"actual_backend": identity.actual_backend},
            "fallback": False,
        },
    )
    record = q4.operator_backend_from_operator_readback(
        readback,
        role=role,
        layer_scope="all_layers",
        phase_scope="all",
        platform="rocm",
        kernel_id=identity.kernel_id,
        schedule_id=identity.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=identity.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    updated = _set_entry(prov, role, record.entry)
    verdict = q4.validate_qwen4_runtime_provenance(updated, allow_metadata_only=True)
    assert verdict.passed, verdict.issues
    assert verdict.complete and verdict.fallback_free


def test_phase_attestation_helper_rules():
    decode_payload = {"execution": {"attention_phase": "decode"}}
    assert q4._extract_phase_attestation(decode_payload, phase_scope="phase:decode") == {
        "dispatch.attention_phase": "decode"
    }
    with pytest.raises(ValueError):
        q4._extract_phase_attestation(decode_payload, phase_scope="phase:prefill")
    with pytest.raises(ValueError):
        q4._extract_phase_attestation(decode_payload, phase_scope="all")
    with pytest.raises(ValueError):
        q4._extract_phase_attestation({"attention_phase": "mixed"}, phase_scope="phase:decode")
    with pytest.raises(ValueError):
        q4._extract_phase_attestation({"attention_phase": "prefill"}, phase_scope="phase:prefill")
    assert q4._extract_phase_attestation(
        {
            "attention_phase": "chunked_prefill",
            "chunked_prefill_attested": True,
        },
        phase_scope="phase:chunked_prefill",
    ) == {
        "dispatch.attention_phase": "chunked_prefill",
        "dispatch.chunked_prefill_attested": "true",
    }
    pcp = {
        "execution": {
            "attention_phase": "decode",
            "framework_layout": "vllm_pcp_interleaved_kv",
            "cp_world_size": 2,
            "cp_rank": 1,
            "kv_storage": "token_sharded",
            "attention_queries": "disjoint_cp_partitions",
            "attention_merge": "rank_ordered_output_gather_no_reduction",
        }
    }
    aux = q4._extract_phase_attestation(pcp, phase_scope="phase:decode")
    assert aux["dispatch.attention_phase"] == "decode"
    assert aux["dispatch.pcp_cp_world_size"] == "2"
    assert aux["dispatch.pcp_cp_rank"] == "1"
    incomplete = {"execution": {**pcp["execution"]}}
    incomplete["execution"].pop("attention_merge")
    with pytest.raises(ValueError):
        q4._extract_phase_attestation(incomplete, phase_scope="phase:decode")
    with pytest.raises(ValueError):
        q4._extract_phase_attestation(
            {"prefill_request_count": 1, "decode_request_count": 1},
            phase_scope="phase:decode",
        )
    assert (
        q4._extract_phase_attestation(
            {"framework_layout": "vllm_paged_kv", "fallback": False},
            phase_scope="all",
        )
        == {}
    )
    assert q4._extract_phase_attestation(
        {
            "execution": {
                "attention_phase": "decode",
                "captured_attention_phases": ["decode", "prefill"],
            }
        },
        phase_scope="phase:decode",
    ) == {"dispatch.attention_phase": "decode"}
    with pytest.raises(ValueError):
        q4._extract_phase_attestation(
            {"execution": {"captured_attention_phases": ["decode", "prefill"]}},
            phase_scope="phase:decode",
        )


def test_dispatch_target_and_real_vime_shapes(fixture_catalog):
    role = "logp"
    aux = {"logp.fused_lm_head": "false"}
    provider_result = {
        "interface": "vime.selected_logprob_provider",
        "operator": "vime.backend",
        "actual_backend": "rlkernel.qwen4.logp.v1",
        "fallback": False,
        "runtime_platform": "cuda",
        "provider": {
            "target": "training",
            "contract": {"sharding": {"rank": 0}},
            "request": {"tp_world_size": 1},
        },
        "linear_logp": {"target": "training", "execution": {"role": "linear_logp"}},
    }
    record = q4.operator_backend_from_dispatch_provenance(
        provider_result,
        role=role,
        layer_scope="output",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.logp.v1",
        schedule_id="schedule.logp.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend="auto",
        production_ready=True,
        reference_only=False,
        auxiliary_evidence=aux,
    )
    assert record.entry.auxiliary_evidence["dispatch.target"] == "training"
    assert record.entry.auxiliary_evidence["dispatch.provenance_source"] == "vime"
    assert record.entry.auxiliary_evidence["vime.provider.target"] == "training"
    assert record.entry.auxiliary_evidence["vime.provider.contract.sharding_sha256"]
    # Nested target disagreement is rejected; explicit target must match.
    conflict = {
        **provider_result,
        "linear_logp": {"target": "rollout", "execution": {"role": "linear_logp"}},
    }
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            conflict,
            role=role,
            layer_scope="output",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.logp.v1",
            schedule_id="schedule.logp.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            production_ready=True,
            reference_only=False,
            auxiliary_evidence=aux,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            provider_result,
            role=role,
            layer_scope="output",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.logp.v1",
            schedule_id="schedule.logp.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            target="rollout",
            production_ready=True,
            reference_only=False,
            auxiliary_evidence=aux,
        )


def test_additional_issue_codes_and_empty_caches(fixture_catalog, fixture_prov):
    # Empty QSA and PLE caches fail completeness and derive precision null/False.
    qsa_empty = q4.QSACacheReadback.from_layers(())
    bad = _resign(fixture_prov, qsa_cache=qsa_empty)
    verdict = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    assert q4.QSA_CACHE_INCOMPLETE in _codes(verdict)
    assert verdict.complete is False
    assert bad.precision.qsa_kv_fp4 is False
    ple_empty = q4.PLECacheReadback.from_layers(())
    bad = _resign(fixture_prov, ple_cache=ple_empty)
    verdict = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    assert q4.PLE_CACHE_INCOMPLETE in _codes(verdict)
    assert bad.precision.ple_storage_dtype is None
    assert bad.precision.ple_frozen is None
    assert bad.precision.ple_placement is None

    # Unknown role entry -> ROLE_UNEXPECTED.
    weird = _entry("gemm", catalog=fixture_catalog)
    operators = dict(fixture_prov.operators)
    operators["unknown.role"] = weird
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert q4.OPERATOR_ROLE_UNEXPECTED in _codes(verdict)

    # Scope mismatch and partial layer coverage.
    key = "gemm"
    base = fixture_prov.operators[key]
    bad_entry = replace(base, layer_scope="output")
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_LAYER_SCOPE in _codes(verdict)
    partial_operators = dict(fixture_prov.operators)
    partial_operators.pop(key)
    partial_entry = _entry(
        "gemm", layer_scope="layer:0", phase_scope="all", catalog=fixture_catalog
    )
    partial_operators["gemm@layer=0"] = partial_entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=partial_operators), allow_metadata_only=True
    )
    assert q4.OPERATOR_LAYER_COVERAGE in _codes(verdict)
    assert verdict.complete is False

    # Not production ready and wrong platform codes.
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, replace(base, production_ready=False, reference_only=False)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_NOT_PRODUCTION_READY in _codes(verdict)
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, replace(base, platform="rocm")),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_PLATFORM_MISMATCH in _codes(verdict)

    # PLE placement mismatch when ple topology group size > 1.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["ple"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes)
    bad = _resign(fixture_prov, topology=topology)
    assert q4.PLE_PLACEMENT_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def test_aggregate_merge_and_plan_cp_gate(monkeypatch, fixture_catalog, fixture_prov):
    # Aggregate selector-dependent aux omitted and fallback reasons merged by OR.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        fallback=True,
        fallback_reasons=("attn fallback",),
        auxiliary_evidence={
            "dispatch.actual_backend_source": "actual_backend",
            "dispatch.attention_phase": "decode",
            "note": "same",
        },
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        fallback=False,
        fallback_reasons=(),
        prior_rejections=("prior",),
        auxiliary_evidence={
            "dispatch.actual_backend_source": "execution.actual_backend",
            "dispatch.attention_phase": "decode",
            "note": "same",
        },
        catalog=fixture_catalog,
    )
    agg = q4.aggregate_role_readbacks(
        "hc.combine_norm",
        {
            "hc.combine_norm@phase=decode@callsite=attention": att,
            "hc.combine_norm@phase=decode@callsite=moe": moe,
        },
        observed_phases=("decode",),
    )
    assert agg.fallback is True
    assert agg.fallback_reasons == ("attn fallback",)
    assert agg.prior_rejections == ("prior",)
    assert "dispatch.actual_backend_source" not in agg.auxiliary_evidence
    assert "dispatch.attention_phase" not in agg.auxiliary_evidence
    assert agg.auxiliary_evidence["note"] == "same"

    # Plan adapter: active kv_tokens at CP>1 raw entry is profile unsupported.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["cp"] = rb.TopologyAxisReadback(2, 0, "nccl", (0, 1))
    topology = _topology(world_size=2, rank=0, initialized=True, axes=axes)
    cp_prov = _resign(fixture_prov, topology=topology)
    key = "qsa.attention.decode@phase=decode"
    base = cp_prov.operators[key]
    active_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode="disabled",
        requested_split_size=None,
        actual_mode="disabled",
        actual_split_size=None,
        splits=1,
        boundaries=((0, 8),),
        total_units=8,
        merge_order=None,
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(cp_prov, key, replace(base, split_policy=active_split)),
        allow_metadata_only=True,
    )
    assert q4.PROFILE_UNSUPPORTED_V1 in _codes(verdict)

    # Split fallback raw record emits OPERATOR_FALLBACK and fallback_free false.
    fb_split = replace(
        active_split,
        fallback=True,
        fallback_reasons=("split fallback",),
    )
    entry = replace(
        base,
        split_policy=fb_split,
        fallback=True,
        fallback_reasons=("split fallback",),
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_FALLBACK in _codes(verdict)
    assert verdict.fallback_free is False


def test_round27_edge_cases(fixture_catalog, fixture_prov):
    # Flatten: empty fallback_reason string omitted, None list entries are JSON null.
    flat = rb.flatten_provenance(
        {"fallback_reason": "", "fallback_reasons": [], "query_position_range": [None, None]},
        source="vllm",
    )
    assert "vllm.fallback_reason" not in flat
    assert "vllm.fallback_reasons" not in flat
    assert flat["vllm.query_position_range"] == "[null,null]"
    assert rb.is_reference_like(
        "rl_engine.backends.cuda.attention.deterministic_attn.DeterministicAttentionOp"
    )

    # attention_mode can attest a phase (and maps to dispatch.attention_phase).
    assert q4._extract_phase_attestation(
        {
            "attention_mode": "prefill",
            "chunked_prefill_attested": "false",
        },
        phase_scope="phase:prefill",
    ) == {
        "dispatch.attention_phase": "prefill",
        "dispatch.chunked_prefill_attested": "false",
    }

    # Explicit size-1 SP group with a non-None sp_layout is rejected.
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["sp"] = rb.TopologyAxisReadback(1, 0, "gloo", (0,))
    bad_layout = rb.SpLayoutReadback(
        sp_rank=0,
        sp_size=1,
        total_tokens=1,
        shard_lengths=(1,),
        local_token_start=0,
        local_token_end=1,
        cross_rank_sha256="a1" * 32,
    )
    topology = _topology(world_size=1, rank=0, initialized=True, axes=axes, sp_layout=bad_layout)
    bad = _resign(fixture_prov, topology=topology)
    assert q4.TOPOLOGY_SP_LAYOUT in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )

    # Flattened provenance target paths are route-checked.
    key = "gemm"
    base = fixture_prov.operators[key]
    aux = dict(base.auxiliary_evidence)
    aux["operator_readback.provenance.linear_logp.target"] = "rollout"
    bad_entry = replace(base, auxiliary_evidence=aux)
    assert q4.OPERATOR_ROUTE_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )

    # Operator-readback target disagreement with provenance raises before record.
    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=base.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "target": "rollout",
            "execution": {"actual_backend": base.actual_backend},
            "fallback": False,
        },
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            readback,
            role=key,
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
        )

    # Non-empty explicit fallback_reason sets fallback true even when scan is false.
    payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    record = q4.operator_backend_from_dispatch_provenance(
        payload,
        role=key,
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        fallback_reason="caller reported fallback",
        provenance_source="registry",
    )
    assert record.entry.fallback is True
    assert record.entry.fallback_reasons == ("caller reported fallback",)

    # Fallback reason invariants.
    bad_entry = replace(
        base,
        fallback=False,
        fallback_reasons=("unexpected reason",),
    )
    assert q4.OPERATOR_FALLBACK in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )
    split_false_reason = replace(_disabled_split(), fallback_reasons=("bad",))
    bad_entry = replace(base, split_policy=split_false_reason)
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_entry), allow_metadata_only=True
        )
    )


def _nccl_membership_worker(rank, world_size, init_file):
    from datetime import timedelta

    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        groups = {axis: None for axis in rb.TOPOLOGY_AXES}
        groups["dp"] = dist.group.WORLD
        topology = rb.read_qwen4_topology(groups=groups)
        assert topology.world_size == world_size
        assert topology.rank == rank
        dp = topology.groups["dp"]
        assert dp.size == world_size and dp.rank == rank
        assert dp.members == tuple(range(world_size))
        assert dp.transport == "nccl"
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU unavailable")
def test_gpu_guarded_live_observations_and_topology(monkeypatch):
    groups = {axis: None for axis in rb.TOPOLOGY_AXES}
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        groups["dp"] = torch.distributed.group.WORLD
    topology = rb.read_qwen4_topology(groups=groups)
    assert topology.platform in rb.PLATFORMS
    assert topology.architecture.startswith(("sm", "gfx"))
    device = f"cuda:{topology.device_index}"
    catalog = _fixture_catalog(topology.platform)
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    gdn_layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        conv = torch.zeros((1, 8192, 3), device=device, dtype=torch.bfloat16)
        recurrent = torch.zeros((1, 32, 128, 128), device=device, dtype=torch.bfloat16)
        obs_conv = rb.TensorObservation.from_tensor(conv)
        obs_recurrent = rb.TensorObservation.from_tensor(recurrent)
        assert obs_conv.storage_kind == "live" and obs_conv.device == device
        assert obs_recurrent.storage_kind == "live"
        gdn_layers.append(
            q4.GDNLayerReadback(
                layer_id=layer_id,
                layer_type="gdn",
                key_heads=_head(16),
                value_heads=_head(32),
                slots=1,
                active_slots=(0,),
                conv_state=obs_conv,
                recurrent_state=obs_recurrent,
                conv_layout="dim_first",
                conv_channel_order="q_k_v",
                recurrent_layout="v_major",
            )
        )
    qsa_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        k = torch.zeros((2, 4, 2, 256), device=device, dtype=torch.bfloat16)
        v = torch.zeros((2, 4, 2, 256), device=device, dtype=torch.bfloat16)
        indexer = torch.zeros((2, 1, 128), device=device, dtype=torch.bfloat16)
        qsa_layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16),
                kv_heads=_head(2),
                indexer_query_heads=_head(4),
                indexer_kv_heads=_head(1),
                kv_cache_dtype="bfloat16",
                kv_cache_layout="paged_bf16_kv",
                kv_axis_order="pages_page_kvheads_head",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="paged_compressed_block_bfloat16",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id=None,
                scale_dtype=None,
                scale_group_size=None,
                page_size=4,
                num_pages=2,
                used_pages=1,
                kv_tensors=(
                    rb.TensorObservation.from_tensor(k),
                    rb.TensorObservation.from_tensor(v),
                ),
                kv_packed=None,
                kv_scales=None,
                indexer_cache=rb.TensorObservation.from_tensor(indexer),
            )
        )
    ple_conv = torch.zeros((1, 2048, 3), device=device, dtype=torch.bfloat16)
    ple_layer = q4.PLELayerReadback(
        layer_id=2,
        layer_type="ple",
        placement="safetensors_stream",
        storage_dtype="bfloat16",
        storage_quant_rounding_id=None,
        storage_scale_dtype=None,
        storage_scale_group_size=None,
        frozen=True,
        shard_count=1,
        shard_index=0,
        table_metadata_source="safetensors_header",
        table=None,
        conv_state=rb.TensorObservation.from_tensor(ple_conv),
        conv_layout="dim_first",
        slots=1,
        active_slots=(0,),
    )
    gdn = q4.GDNCacheReadback.from_layers(gdn_layers)
    qsa = q4.QSACacheReadback.from_layers(qsa_layers)
    ple = q4.PLECacheReadback.from_layers((ple_layer,))
    assert gdn.complete and qsa.complete and ple.complete
    operators = {}
    for role in q4.ALL_ROLES:
        if role == "qsa.kv_quant" or role.endswith(".prefill"):
            continue
        phase_scope = "phase:decode" if role.endswith(".decode") else "all"
        entry = _entry(
            role,
            phase_scope=phase_scope,
            platform=topology.platform,
            catalog=catalog,
        )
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
    verdict = q4.assert_qwen4_runtime_provenance(prov)
    assert verdict.passed and verdict.complete and verdict.fallback_free
    parsed = q4.Qwen4RuntimeProvenance.from_json(prov.to_json())
    assert parsed.to_dict() == prov.to_dict()
    assert parsed.gdn_cache.layers[0].conv_state.storage_kind == "live"
    # Wrong-device live tensor observations fail strict validation.
    cpu_conv = rb.TensorObservation.from_tensor(torch.zeros((1, 8192, 3), dtype=torch.bfloat16))
    bad_gdn = list(gdn_layers)
    bad_gdn[0] = replace(bad_gdn[0], conv_state=cpu_conv)
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(bad_gdn))
    )
    assert q4.CACHE_DEVICE_MISMATCH in _codes(verdict)
    cpu_ple_conv = rb.TensorObservation.from_tensor(torch.zeros((1, 2048, 3), dtype=torch.bfloat16))
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(
            prov,
            ple_cache=q4.PLECacheReadback.from_layers(
                (replace(ple_layer, conv_state=cpu_ple_conv),)
            ),
        )
    )
    assert q4.CACHE_DEVICE_MISMATCH in _codes(verdict)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_available(),
    reason="two-CUDA NCCL test requires 2 GPUs and torch.distributed",
)
def test_gpu_two_card_nccl_membership(tmp_path):
    import torch.multiprocessing as mp

    init_file = tmp_path / "nccl_init"
    mp.spawn(_nccl_membership_worker, args=(2, str(init_file)), nprocs=2, join=True)


def test_runtime_modules_import_boundary_and_mapping_input(fixture_prov):
    import ast

    for module in (q4, rb):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("rl_engine.integrations")
                    if module is rb:
                        assert alias.name != "rl_engine.runtime.provenance.qwen4"
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                assert not name.startswith("rl_engine.integrations")
                if module is rb:
                    assert name != "rl_engine.runtime.provenance.qwen4"

    verdict = q4.validate_qwen4_runtime_provenance(fixture_prov.to_dict(), allow_metadata_only=True)
    assert verdict.passed and verdict.complete and verdict.fallback_free
    with pytest.raises(AssertionError):
        q4.assert_qwen4_runtime_provenance(fixture_prov)
    with pytest.raises(ValueError):
        q4.Qwen4RuntimeProvenance.from_json(
            fixture_prov.to_json().replace(
                '"execution_side":"training"', '"execution_side":Infinity'
            )
        )


def test_catalog_missing_vs_empty_diagnostics(monkeypatch, fixture_prov):
    base = _fixture_catalog()
    missing = dict(base)
    missing.pop("gemm")
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", missing)
    verdict = q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True)
    gemm_issues = [
        issue
        for issue in verdict.issues
        if issue.code == q4.PROFILE_UNSUPPORTED_V1 and "gemm" in issue.message
    ]
    assert gemm_issues
    assert any(issue.path.endswith(".catalog_key") for issue in gemm_issues)
    empty = dict(base)
    empty["gemm"] = ()
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", empty)
    verdict = q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True)
    gemm_issues = [
        issue
        for issue in verdict.issues
        if issue.code == q4.PROFILE_UNSUPPORTED_V1 and "gemm" in issue.message
    ]
    assert gemm_issues
    assert any(issue.path.endswith(".catalog_entries") for issue in gemm_issues)

    # Unregistered aten.* identity emits deterministic OPERATOR_POLICY_INVALID.
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", base)
    key = "gemm"
    entry = replace(
        fixture_prov.operators[key],
        actual_backend="aten.unregistered.v1",
        requested_backend="aten.unregistered.v1",
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(verdict)


def test_live_cpu_under_cuda_meta_and_gpu_table_negatives(fixture_catalog, fixture_prov):
    live_conv = rb.TensorObservation.from_tensor(torch.zeros((1, 8192, 3), dtype=torch.bfloat16))
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], conv_state=live_conv)
    bad = _resign(fixture_prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    assert q4.CACHE_DEVICE_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )
    layers = list(_gdn_layers())
    layers[0] = replace(layers[0], recurrent_state=_meta((1, 32, 128, 128), device="meta"))
    bad = _resign(fixture_prov, gdn_cache=q4.GDNCacheReadback.from_layers(layers))
    assert q4.CACHE_DEVICE_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )
    gpu_table = _meta(
        (q4.ple_table_geometry()["rounded_logical_rows"], 128),
        dtype="bfloat16",
        device="cuda:0",
    )
    bad = _resign(fixture_prov, ple_cache=_ple_cache(placement="pinned_host", table=gpu_table))
    assert q4.PLE_PLACEMENT_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
    )


def test_round28_semantic_target_fallback_prior_and_vime_linear(fixture_catalog, fixture_prov):
    # Dispatch/operator-readback extract semantic_instance.target real shape.
    base = fixture_prov.operators["gemm"]
    payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "semantic_instance": {"target": "training"},
    }
    record = q4.operator_backend_from_dispatch_provenance(
        payload,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="registry",
    )
    assert record.entry.auxiliary_evidence["dispatch.target"] == "training"

    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=base.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "execution": {"actual_backend": base.actual_backend},
            "semantic_instance": {"target": "rollout"},
            "fallback": False,
            "prior_rejections": ["skipped by requested policy"],
        },
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            readback,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
        )
    # Non-fallback prior_rejections do not populate fallback_reasons.
    readback_ok = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                "platform": "cuda",
                "execution": {"actual_backend": base.actual_backend},
                "semantic_instance": {"target": "training"},
                "fallback": False,
                "prior_rejections": ["skipped by requested policy"],
            },
        }
    )
    ok_record = q4.operator_backend_from_operator_readback(
        readback_ok,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    assert ok_record.entry.fallback is False
    assert ok_record.entry.fallback_reasons == ()
    assert ok_record.entry.prior_rejections == ("skipped by requested policy",)

    # Vime linear-provider branch provenance matches no inference rule and
    # requires explicit provenance_source='vime'.
    linear_payload = {
        "actual_backend": base.actual_backend,
        "target": "training",
        "runtime_platform": "cuda",
        "fallback": False,
        "execution": {"role": "vime_training_linear_logp"},
        "request": {"tp_world_size": 1},
    }
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            linear_payload,
            role="logp",
            layer_scope="output",
            phase_scope="all",
            platform="cuda",
            kernel_id="kernel.logp.v1",
            schedule_id="schedule.logp.v1",
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend="auto",
            production_ready=True,
            reference_only=False,
            auxiliary_evidence={"logp.fused_lm_head": "false"},
        )
    linear_record = q4.operator_backend_from_dispatch_provenance(
        linear_payload,
        role="logp",
        layer_scope="output",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.logp.v1",
        schedule_id="schedule.logp.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="vime",
        requested_backend="auto",
        production_ready=True,
        reference_only=False,
        auxiliary_evidence={"logp.fused_lm_head": "false"},
    )
    assert linear_record.entry.auxiliary_evidence["vime.execution.role"] == (
        "vime_training_linear_logp"
    )

    # Existing reference-named logp backend stays reference-like/fail-closed.
    key = "logp"
    logp_entry = fixture_prov.operators[key]
    bad_logp = replace(
        logp_entry,
        actual_backend="pytorch-vocab-parallel-logp-ws2",
        requested_backend="pytorch-vocab-parallel-logp-ws2",
    )
    codes = _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, bad_logp), allow_metadata_only=True
        )
    )
    assert q4.OPERATOR_REFERENCE_ONLY in codes

    # Forbidden split.* aux keys other than split.plan_backend are rejected.
    entry = fixture_prov.operators["gemm"]
    aux = dict(entry.auxiliary_evidence)
    aux["split.plan_source"] = "contract_exact"
    codes = _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(entry, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in codes

    # attention_mode single-phase marker on a phase-agnostic entry raises.
    with pytest.raises(ValueError):
        q4._extract_phase_attestation({"attention_mode": "decode"}, phase_scope="all")


def test_rank2_tp_head_alignment_uses_global_ids():
    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["tp"] = rb.TopologyAxisReadback(4, 2, "nccl", (0, 1, 2, 3))
    topology = _topology(world_size=4, rank=2, initialized=True, axes=axes)
    gdn_layer = q4.GDNLayerReadback(
        layer_id=0,
        layer_type="gdn",
        key_heads=_head(16, 4, axis="tp", ids=(8, 9, 10, 11)),
        value_heads=_head(32, 8, axis="tp", ids=tuple(range(16, 24))),
        slots=1,
        active_slots=(0,),
        conv_state=_meta((1, 2048, 3)),
        recurrent_state=_meta((1, 8, 128, 128)),
        conv_layout="dim_first",
        conv_channel_order="q_k_v",
        recurrent_layout="v_major",
    )
    issues: list[q4.RuntimeProvenanceIssue] = []
    q4._validate_gdn_cache(q4.GDNCacheReadback.from_layers((gdn_layer,)), topology, issues)
    assert q4.HEAD_SHARDING_MISMATCH not in {issue.code for issue in issues}

    qsa_layer = q4.QSALayerReadback(
        layer_id=3,
        layer_type="qsa",
        query_heads=_head(16, 4, axis="tp", ids=(8, 9, 10, 11)),
        kv_heads=_head(2, 1, axis="tp", replication=2, ids=(1,)),
        indexer_query_heads=_head(4, 1, axis="tp", ids=(2,)),
        indexer_kv_heads=_head(1, 1, axis="tp", replication=4, ids=(0,)),
        kv_cache_dtype="bfloat16",
        kv_cache_layout="paged_bf16_kv",
        kv_axis_order="pages_page_kvheads_head",
        indexer_cache_dtype="bfloat16",
        indexer_cache_layout="paged_compressed_block_bfloat16",
        indexer_quant_rounding_id=None,
        indexer_scale_dtype=None,
        indexer_scale_group_size=None,
        quant_scale_rounding_id=None,
        scale_dtype=None,
        scale_group_size=None,
        page_size=4,
        num_pages=2,
        used_pages=1,
        kv_tensors=(_meta((2, 4, 1, 256)), _meta((2, 4, 1, 256))),
        kv_packed=None,
        kv_scales=None,
        indexer_cache=_meta((2, 1, 128)),
    )
    issues = []
    q4._validate_qsa_cache(q4.QSACacheReadback.from_layers((qsa_layer,)), topology, issues)
    assert q4.HEAD_SHARDING_MISMATCH not in {issue.code for issue in issues}


def test_code_review_round1_fixes(monkeypatch, fixture_catalog, fixture_prov):
    # Unobserved phase entry is rejected, not silently ignored.
    observed_key = "gemm@phase=prefill"
    base = fixture_prov.operators["gemm"]
    prefill_entry = _entry("gemm", phase_scope="phase:prefill", catalog=fixture_catalog)
    operators = dict(fixture_prov.operators)
    operators[observed_key] = prefill_entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    assert verdict.complete is False

    # OperatorReadback phase-scoped entries need no fabricated phase aux.
    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=base.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "execution": {"actual_backend": base.actual_backend},
            "fallback": False,
        },
    )
    phase_record = q4.operator_backend_from_operator_readback(
        readback,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    assert not any(
        key.startswith("dispatch.attention_phase")
        or key.startswith("dispatch.chunked_prefill_attested")
        for key in phase_record.entry.auxiliary_evidence
    )
    # Recorded provenance requested_backend must agree with explicit value.
    conflicting = SimpleNamespace(
        **{
            **vars(readback),
            "provenance": {
                **readback.provenance,
                "requested_backend": "reference",
            },
        }
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            conflicting,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
        )

    # Serialized empty/null provenance_sha256 is rejected.
    payload = fixture_prov.to_dict()
    payload["provenance_sha256"] = ""
    with pytest.raises(ValueError):
        q4.Qwen4RuntimeProvenance.from_dict(payload)
    payload["provenance_sha256"] = None
    with pytest.raises(ValueError):
        q4.Qwen4RuntimeProvenance.from_dict(payload)
    with pytest.raises(ValueError):
        q4.validate_qwen4_runtime_provenance(payload, allow_metadata_only=True)
    with pytest.raises(ValueError):
        replace(fixture_prov, provenance_sha256=None)
    tampered_ops = dict(fixture_prov.operators)
    tampered_ops["gemm"] = replace(tampered_ops["gemm"], prior_rejections=("tampered",))
    tampered = _resign(fixture_prov, operators=tampered_ops).to_dict()
    tampered["provenance_sha256"] = None
    with pytest.raises(ValueError):
        q4.validate_qwen4_runtime_provenance(tampered, allow_metadata_only=True)
    # Type-exact serialized parsing.
    bad_entry = fixture_prov.operators["gemm"].to_dict()
    bad_entry["fallback_reasons"] = "abc"
    with pytest.raises(ValueError):
        q4.Qwen4OperatorEntry.from_dict(bad_entry)
    bad_entry = fixture_prov.operators["gemm"].to_dict()
    bad_entry["prior_rejections"] = 5
    with pytest.raises(ValueError):
        q4.Qwen4OperatorEntry.from_dict(bad_entry)
    bad_entry = fixture_prov.operators["gemm"].to_dict()
    bad_entry["auxiliary_evidence"] = [["a", "b"]]
    with pytest.raises(ValueError):
        q4.Qwen4OperatorEntry.from_dict(bad_entry)
    qsa_payload = fixture_prov.qsa_cache.to_dict()
    qsa_payload["page_size"] = 4.0
    with pytest.raises(ValueError):
        q4.QSACacheReadback.from_dict(qsa_payload)
    ple_payload = fixture_prov.ple_cache.to_dict()
    ple_payload["frozen"] = 1
    with pytest.raises(ValueError):
        q4.PLECacheReadback.from_dict(ple_payload)

    # Phase default zero counts/empty captured arrays are phase-agnostic and pass.
    aux = dict(base.auxiliary_evidence)
    aux["prefill_request_count"] = "0"
    aux["decode_request_count"] = "0"
    aux["captured_attention_phases"] = "[]"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues
    aux["prefill_request_count"] = "1"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    with pytest.raises(ValueError):
        q4._extract_phase_attestation({"mode": "generate"}, phase_scope="all")
    with pytest.raises(ValueError):
        q4._extract_phase_attestation({"attention_mode": "pcp"}, phase_scope="all")

    # Dispatch decode rejects chunked attestation true and invalid PCP metadata.
    key = "qsa.attention.decode@phase=decode"
    qsa_entry = fixture_prov.operators[key]
    bad_aux = dict(qsa_entry.auxiliary_evidence)
    bad_aux["dispatch.provenance_source"] = "vllm"
    bad_aux["dispatch.attention_phase"] = "decode"
    bad_aux["dispatch.chunked_prefill_attested"] = "true"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, replace(qsa_entry, auxiliary_evidence=bad_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    pcp_aux = dict(qsa_entry.auxiliary_evidence)
    pcp_aux.update(
        {
            "dispatch.provenance_source": "vllm",
            "dispatch.attention_phase": "decode",
            "dispatch.pcp_cp_world_size": "junk",
            "dispatch.pcp_cp_rank": "junk",
            "dispatch.pcp_kv_storage": "junk",
            "dispatch.pcp_attention_queries": "junk",
            "dispatch.pcp_attention_merge": "junk",
        }
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, replace(qsa_entry, auxiliary_evidence=pcp_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # Non-split entry fallback true with split fallback false is allowed.
    split_entry = fixture_prov.operators["gemm"]
    fb_entry = replace(
        split_entry,
        fallback=True,
        fallback_reasons=("non-split fallback",),
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", fb_entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_FALLBACK in _codes(verdict)
    assert q4.OPERATOR_SPLIT_MISMATCH not in _codes(verdict)

    # QSA-prefixed descriptor reusing semantic_op=attention is not flagged and
    # validates strict-positive through the dispatch adapter.
    qsa_actual = fixture_prov.operators["qsa.attention.decode@phase=decode"]
    qsa_descriptor_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_actual.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_actual.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "semantic_instance": {
            "backend_id": "qwen4.qsa.attention",
            "semantic_op": "attention",
            "implementation_reference": "qwen4.qsa.attention.op",
        },
    }
    qsa_record = q4.operator_backend_from_dispatch_provenance(
        qsa_descriptor_payload,
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_actual.kernel_id,
        schedule_id=qsa_actual.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux("qsa.attention.decode", include_generated=False),
    )
    qsa_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, qsa_record.operator_key, qsa_record.entry),
        allow_metadata_only=True,
    )
    assert qsa_verdict.passed, qsa_verdict.issues

    # Immutable mappings prevent stale-fingerprint mutation.
    with pytest.raises(TypeError):
        fixture_prov.operators["injected"] = base  # type: ignore[index]
    with pytest.raises(TypeError):
        base.auxiliary_evidence["injected"] = "true"  # type: ignore[index]
    assert fixture_prov.operators["gemm"] is base


def test_multi_phase_lm_head_branch_and_nvfp4_qsa_positive(monkeypatch, fixture_catalog):
    # Multi-phase fixture with per-phase logp fused_lm_head true/false.
    gdn = q4.GDNCacheReadback.from_layers(_gdn_layers())
    qsa = q4.QSACacheReadback.from_layers(_qsa_layers_bf16())
    ple = _ple_cache()
    catalog = dict(fixture_catalog)
    catalog["logp"] = (replace(catalog["logp"][0], required_aux={}),)
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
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
    verdict = q4.validate_qwen4_runtime_provenance(multi, allow_metadata_only=True)
    assert verdict.passed, verdict.issues
    # lm_head entry covering forbidden prefill phase is rejected.
    bad_ops = dict(operators)
    bad_ops["lm_head"] = _entry("lm_head", phase_scope="all", catalog=catalog)
    bad_multi = _resign(multi, operators=bad_ops)
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bad_multi, allow_metadata_only=True)
    )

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
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", nv_catalog)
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
        entry = _entry(
            role,
            phase_scope=phase_scope,
            catalog=nv_catalog,
            **overrides,
        )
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
    verdict = q4.validate_qwen4_runtime_provenance(nv_prov, allow_metadata_only=True)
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
        entry = _entry(
            role,
            phase_scope=phase_scope,
            catalog=nv_catalog,
            **overrides,
        )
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
    verdict = q4.validate_qwen4_runtime_provenance(train_prov, allow_metadata_only=True)
    assert verdict.passed, verdict.issues


def test_default_aten_positive_and_split_forbidden_variants(
    monkeypatch, fixture_catalog, fixture_prov
):
    catalog = dict(fixture_catalog)
    catalog["ple.hash"] = q4._base_qualified_catalog()["ple.hash"]
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    prov = _complete_fixture(catalog=catalog)
    verdict = q4.validate_qwen4_runtime_provenance(prov, allow_metadata_only=True)
    assert verdict.passed, verdict.issues

    # Forbidden plan backend variants take precedence even if allowlisted.
    base = fixture_prov.operators["gemm"]
    split = rb.SplitPolicyReadback(
        split_kind="reduction_k",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="k_ascending",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    for bad_backend in ("deterministic_cp_fallback", "contract_reference"):
        monkeypatch.setattr(
            q4,
            "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
            {"cuda": (bad_backend,), "rocm": ()},
        )
        aux = dict(base.auxiliary_evidence)
        aux["split.plan_backend"] = bad_backend
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(
                fixture_prov,
                "gemm",
                replace(base, split_policy=split, auxiliary_evidence=aux),
            ),
            allow_metadata_only=True,
        )
        assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)


def test_review39_p2_metadata_flag_and_plural_fallback(fixture_prov):
    for bad_flag in ("false", "true", 1, 0, None, []):
        with pytest.raises(ValueError):
            q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=bad_flag)
        with pytest.raises(ValueError):
            q4.assert_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=bad_flag)
    assert q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True).passed

    payload = {
        "requested_backend": "auto",
        "actual_backend": "rlkernel.qwen4.gemm.v1",
        "platform": "cuda",
        "fallback": False,
        "fallback_reasons": ["backend failed"],
        "capability": {
            "backend_id": "rlkernel.qwen4.gemm.v1",
            "implementation_kind": "production",
        },
        "contract": {},
    }
    record = q4.operator_backend_from_dispatch_provenance(
        payload,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id="kernel.gemm.v1",
        schedule_id="schedule.gemm.v1",
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="registry",
    )
    assert record.entry.fallback is True
    assert "backend failed" in record.entry.fallback_reasons


def test_review39_p1_2_backend_and_flag_conflicts(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="registry",
    )
    good_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    good_record = q4.operator_backend_from_dispatch_provenance(good_payload, **dispatch_kwargs)
    assert good_record.entry.actual_backend == base.actual_backend

    # Top-level qualified backend cannot hide a conflicting nested operator backend.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **good_payload,
                "execution": {"operator": {"actual_backend": "torch.reference"}},
            },
            **dispatch_kwargs,
        )
    # Packed sequence consistency is checked even when a higher path exists.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **good_payload,
                "execution": {
                    "sequences": [
                        {"operator": {"actual_backend": "core.a.v1"}},
                        {"operator": {"actual_backend": "core.b.v1"}},
                    ]
                },
            },
            **dispatch_kwargs,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **good_payload,
                "execution": {
                    "sequences": [
                        {"operator": {"actual_backend": base.actual_backend}},
                        {"operator": {}},
                    ]
                },
            },
            **dispatch_kwargs,
        )

    # Source production/reference flags cannot be overridden by explicit arguments.
    flagged_payload = {
        **good_payload,
        "execution": {
            "operator": {
                "actual_backend": base.actual_backend,
                "production_ready": False,
                "reference_only": True,
            }
        },
    }
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            flagged_payload,
            **dispatch_kwargs,
            production_ready=True,
            reference_only=False,
        )
    flagged_no_cap = {k: v for k, v in flagged_payload.items() if k != "capability"}
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            flagged_no_cap,
            **dispatch_kwargs,
            production_ready=True,
            reference_only=False,
        )
    # profile_only source is never real execution evidence.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **good_payload,
                "execution": {"profile_only": True, "actual_backend": base.actual_backend},
            },
            **dispatch_kwargs,
        )

    # Wrapper and component backends may legally differ when both are qualified
    # non-reference identities; the component is selected for the GEMM role.
    wrapper_payload = {
        "requested_backend": "auto",
        "interface": "vllm.qwen3.mlp.forward",
        "fallback": False,
        "execution": {
            "actual_backend": "rlkernel.cuda.det_gemm_swiglu",
            "gemm_backend": base.actual_backend,
            "runtime_platform": "cuda",
        },
    }
    wrapper_kwargs = dict(dispatch_kwargs)
    wrapper_kwargs["provenance_source"] = "vllm"
    wrapper_record = q4.operator_backend_from_dispatch_provenance(
        wrapper_payload,
        **wrapper_kwargs,
        production_ready=True,
        reference_only=False,
    )
    assert wrapper_record.entry.actual_backend == base.actual_backend
    assert wrapper_record.entry.auxiliary_evidence["vllm.execution.actual_backend"] == (
        "rlkernel.cuda.det_gemm_swiglu"
    )
    wrapper_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, wrapper_record.operator_key, wrapper_record.entry),
        allow_metadata_only=True,
    )
    assert wrapper_verdict.passed, wrapper_verdict.issues

    # OperatorReadback adapter applies the same backend/flag/profile checks.
    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "execution": {"operator": {"actual_backend": "torch.reference"}},
                    "fallback": False,
                }
            ),
            **readback_kwargs,
            production_ready=True,
            reference_only=False,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "execution": {
                        "sequences": [
                            {"operator": {"actual_backend": "a.v1"}},
                            {"operator": {"actual_backend": "b.v1"}},
                        ]
                    },
                    "fallback": False,
                }
            ),
            **readback_kwargs,
            production_ready=True,
            reference_only=False,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "execution": {
                        "actual_backend": base.actual_backend,
                        "production_ready": False,
                        "reference_only": True,
                    },
                    "fallback": False,
                }
            ),
            **readback_kwargs,
            production_ready=True,
            reference_only=False,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "execution": {
                        "profile_only": True,
                        "actual_backend": base.actual_backend,
                    },
                    "fallback": False,
                }
            ),
            **readback_kwargs,
            production_ready=True,
            reference_only=False,
        )

    # Serialized records preserve fail-closed source flag/profile evidence.
    for aux_key, aux_value, code in (
        (
            "operator_readback.provenance.execution.production_ready",
            "false",
            q4.OPERATOR_NOT_PRODUCTION_READY,
        ),
        (
            "operator_readback.provenance.execution.reference_only",
            "true",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "dispatch.execution.profile_only",
            "true",
            q4.OPERATOR_POLICY_MISMATCH,
        ),
        (
            "operator_readback.provenance.execution.operator.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "operator_readback.provenance.execution.operator.actual_backend",
            "rlkernel.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
        ),
        (
            "operator_readback.provenance.execution.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
    ):
        aux = dict(base.auxiliary_evidence)
        aux[aux_key] = aux_value
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert code in _codes(verdict)
    wrapper_aux = {
        **base.auxiliary_evidence,
        "vllm.execution.actual_backend": "rlkernel.cuda.det_gemm_swiglu",
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=wrapper_aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues


def test_review39_p1_1_split_plan_cross_check(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    role = "qsa.attention.decode"
    key = "qsa.attention.decode@phase=decode"
    base = fixture_prov.operators[key]
    active_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 4)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    plan_dict = active_plan.to_dict()
    payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "split_kv": plan_dict,
    }
    dispatch_kwargs = dict(
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    # Actual fixed split evidence cannot be overridden by a caller-declared disabled policy.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            payload, split_policy=_disabled_split(), **dispatch_kwargs
        )
    # OperatorReadback adapter applies the same cross-check.
    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=base.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "actual_backend": base.actual_backend,
            "fallback": False,
            "split_kv": plan_dict,
        },
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            readback,
            role=role,
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux(role, include_generated=False),
        )

    # Serialized records also fail when auxiliary split-plan evidence contradicts
    # the structured split policy.
    plan_flat = rb.flatten_provenance({"split_kv": plan_dict}, source="registry")
    serialized_aux = {**base.auxiliary_evidence, **plan_flat}
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            key,
            replace(base, split_policy=_disabled_split(), auxiliary_evidence=serialized_aux),
        ),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    assert not verdict.passed

    # A consistent active policy matches the source plan and synthesizes plan backend.
    monkeypatch.setattr(
        q4,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    active_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="global_block_index",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    record = q4.operator_backend_from_dispatch_provenance(
        payload, split_policy=active_split, **dispatch_kwargs
    )
    assert record.entry.auxiliary_evidence["split.plan_backend"] == ("rlkernel.qwen4.split.qsa.v1")
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, record.entry), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues

    # Matching mode/size/count but different boundaries is still rejected.
    bad_boundary_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 3)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    ).to_dict()
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {**payload, "split_kv": bad_boundary_plan},
            split_policy=active_split,
            **dispatch_kwargs,
        )
    # Multi-plan and plan-set evidence is rejected before strict entry construction.
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {**payload, "actual_split_kv_plans": [plan_dict, plan_dict]},
            split_policy=active_split,
            **dispatch_kwargs,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {
                **payload,
                "actual_split_kv_plan_set": {"entries": [plan_dict], "batch_size": 1},
            },
            split_policy=active_split,
            **dispatch_kwargs,
        )
    unverified_aux = {
        **base.auxiliary_evidence,
        "vllm.actual_split_kv_plans_sha256": "ab" * 32,
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            key,
            replace(base, split_policy=_disabled_split(), auxiliary_evidence=unverified_aux),
        ),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)


def test_review39_p1_3_operator_readback_phase_attribution(fixture_prov):
    from rl_engine.integrations.common.runtime import OperatorReadback

    base = fixture_prov.operators["gemm"]

    def make_readback(phase_fields):
        return OperatorReadback(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance={
                "platform": "cuda",
                "execution": {
                    "actual_backend": base.actual_backend,
                    **phase_fields,
                },
                "fallback": False,
            },
        )

    adapter_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    # Source phase evidence cannot be attributed to a contradictory declared phase.
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback({"attention_phase": "prefill"}),
            phase_scope="phase:decode",
            **adapter_kwargs,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback({"attention_phase": "mixed"}),
            phase_scope="phase:decode",
            **adapter_kwargs,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback({"attention_mode": "prefill"}),
            phase_scope="phase:decode",
            **adapter_kwargs,
        )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            make_readback({"captured_attention_phases": ["prefill", "decode"]}),
            phase_scope="phase:decode",
            **adapter_kwargs,
        )
    matching = q4.operator_backend_from_operator_readback(
        make_readback({"attention_phase": "prefill"}),
        phase_scope="phase:prefill",
        **adapter_kwargs,
    )
    assert matching.entry.phase_scope == "phase:prefill"
    assert (
        matching.entry.auxiliary_evidence["operator_readback.provenance.execution.attention_phase"]
        == "prefill"
    )
    # Generic operator readback without phase fields still uses explicit phase_scope.
    generic = q4.operator_backend_from_operator_readback(
        make_readback({}),
        phase_scope="phase:decode",
        **adapter_kwargs,
    )
    assert generic.entry.phase_scope == "phase:decode"

    # Serialized entries with flattened source phase evidence are checked too.
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    good_aux = {
        **base.auxiliary_evidence,
        "operator_readback.provenance.execution.attention_phase": "decode",
    }
    good_entry = replace(base, phase_scope="phase:decode", auxiliary_evidence=good_aux)
    operators["gemm@phase=decode"] = good_entry
    good_prov = _resign(fixture_prov, operators=operators)
    verdict = q4.validate_qwen4_runtime_provenance(good_prov, allow_metadata_only=True)
    assert verdict.passed, verdict.issues
    for aux_key, aux_value in (
        ("operator_readback.provenance.execution.attention_phase", "prefill"),
        ("operator_readback.provenance.execution.attention_phase", "mixed"),
        ("operator_readback.provenance.execution.attention_mode", "prefill"),
        ("operator_readback.provenance.execution.mode", "mixed"),
        ("operator_readback.provenance.execution.captured_attention_phases", '["prefill"]'),
        ("operator_readback.provenance.execution.chunked_prefill_attested", "true"),
        ("operator_readback.provenance.execution.prefill_request_count", "1"),
    ):
        aux = dict(good_aux)
        aux[aux_key] = aux_value
        bad = _set_entry(
            good_prov,
            "gemm@phase=decode",
            replace(good_entry, auxiliary_evidence=aux),
        )
        verdict = q4.validate_qwen4_runtime_provenance(bad, allow_metadata_only=True)
        assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict), (aux_key, aux_value, verdict)


def test_review39_p1_4_aggregate_preserves_strict_failures(fixture_catalog, fixture_prov):
    # A. Missing required QSA auxiliary evidence cannot be filled by another layer.
    entries = {}
    for index, layer_id in enumerate(q4.QSA_LAYER_IDS):
        aux = _qsa_aux("qsa.mrope") if index == 0 else {}
        entries[f"qsa.mrope@layer={layer_id}"] = _entry(
            "qsa.mrope",
            layer_scope=f"layer:{layer_id}",
            phase_scope="all",
            auxiliary_evidence=aux,
            catalog=fixture_catalog,
        )
    operators = dict(fixture_prov.operators)
    operators.pop("qsa.mrope")
    operators.update(entries)
    raw = _resign(fixture_prov, operators=operators)
    raw_verdict = q4.validate_qwen4_runtime_provenance(raw, allow_metadata_only=True)
    assert q4.OPERATOR_QSA_EVIDENCE in _codes(raw_verdict)
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks("qsa.mrope", entries, observed_phases=("decode",))

    # B. Illegal fallback evidence cannot be silently discarded during aggregation.
    key = "ple.gate_conv"
    base = fixture_prov.operators[key]
    illegal_fallback = _entry(
        "ple.gate_conv",
        phase_scope="all",
        fallback=False,
        fallback_reasons=("backend failed",),
        catalog=fixture_catalog,
    )
    raw_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, illegal_fallback),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_FALLBACK in _codes(raw_verdict)
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks(key, {key: illegal_fallback}, observed_phases=("decode",))
    missing_reason = _entry(
        "ple.gate_conv",
        phase_scope="all",
        fallback=True,
        fallback_reasons=(),
        catalog=fixture_catalog,
    )
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks(key, {key: missing_reason}, observed_phases=("decode",))
    split_fb = replace(
        _disabled_split(),
        fallback=True,
        fallback_reasons=("split fallback",),
    )
    bad_split_fallback = replace(
        base,
        split_policy=split_fb,
        fallback=False,
        fallback_reasons=(),
    )
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks(key, {key: bad_split_fallback}, observed_phases=("decode",))

    # Phase-dependent evidence is validated before selector-dependent aux is dropped.
    phase_bad = _entry(
        "ple.gate_conv",
        phase_scope="all",
        auxiliary_evidence={
            "dispatch.attention_phase": "decode",
            "note": "same",
        },
        catalog=fixture_catalog,
    )
    raw_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, phase_bad), allow_metadata_only=True
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(raw_verdict)
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks(key, {key: phase_bad}, observed_phases=("decode",))

    # Active non-fallback split entry missing split.plan_backend cannot be filled.
    active_split = rb.SplitPolicyReadback(
        split_kind="reduction_k",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="k_ascending",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    missing_plan_backend = replace(base, split_policy=active_split)
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks(key, {key: missing_plan_backend}, observed_phases=("decode",))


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
        aux = dict(base.auxiliary_evidence)
        aux[aux_key] = aux_value
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (aux_key, verdict)

    # Requested/config topology fields are distinct from actual execution evidence.
    aux = dict(base.auxiliary_evidence)
    aux["vime.request.tp_world_size"] = "4"
    aux["operator_readback.provenance.request.tp_world_size"] = "4"
    aux["vllm.execution.tp_world_size"] = "1"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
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
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, qsa_key, replace(qsa_base, auxiliary_evidence=pcp_aux)),
        allow_metadata_only=True,
    )
    assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)
    assert not verdict.passed

    axes = {axis: rb.TopologyAxisReadback(1, 0, "none", ()) for axis in rb.TOPOLOGY_AXES}
    axes["cp"] = rb.TopologyAxisReadback(2, 1, "nccl", (0, 1))
    cp_topology = _topology(world_size=2, rank=1, initialized=True, axes=axes)
    cp_prov = _resign(fixture_prov, topology=cp_topology)
    matched = _set_entry(cp_prov, qsa_key, replace(qsa_base, auxiliary_evidence=pcp_aux))
    verdict = q4.validate_qwen4_runtime_provenance(matched, allow_metadata_only=True)
    assert verdict.passed, verdict.issues


def _four_layer_fixture(catalog):
    gdn = q4.GDNCacheReadback.from_layers(
        tuple(layer for layer in _gdn_layers() if layer.layer_id in (0, 1, 2))
    )
    qsa = q4.QSACacheReadback.from_layers(
        tuple(layer for layer in _qsa_layers_bf16() if layer.layer_id == 3)
    )
    ple = _ple_cache()
    topology = _topology_cuda()
    layers_by_scope = {
        "gdn_layers": (0, 1, 2),
        "qsa_layers": (3,),
        "ple_layers": (2,),
        "all_layers": (0, 1, 2, 3),
    }
    operators = {}
    for role in q4.ALL_ROLES:
        if role == "qsa.kv_quant" or role.endswith(".prefill"):
            continue
        phase_scope = "phase:decode" if role.endswith(".decode") else "all"
        scope = q4.ROLE_SCOPES[role]
        layer_ids = layers_by_scope.get(scope)
        if layer_ids is None:
            entry = _entry(role, phase_scope=phase_scope, catalog=catalog)
            key = q4._derive_operator_key(
                role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
            )
            operators[key] = entry
            continue
        for layer_id in layer_ids:
            entry = _entry(
                role,
                layer_scope=f"layer:{layer_id}",
                phase_scope=phase_scope,
                catalog=catalog,
            )
            key = q4._derive_operator_key(
                role, entry.layer_scope, entry.phase_scope, entry.callsite_scope
            )
            operators[key] = entry
    return q4.Qwen4RuntimeProvenance(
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
    verdict = q4.validate_qwen4_runtime_provenance(prov, allow_metadata_only=True)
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
            q4.GDNLayerReadback(
                layer_id=layer_id,
                layer_type="gdn",
                key_heads=_head(16, 8, axis="sp", ids=tuple(range(8))),
                value_heads=_head(32, 16, axis="sp", ids=tuple(range(16))),
                slots=1,
                active_slots=(0,),
                conv_state=_meta((1, 4096, 3)),
                recurrent_state=_meta((1, 16, 128, 128)),
                conv_layout="dim_first",
                conv_channel_order="q_k_v",
                recurrent_layout="v_major",
            )
        )
    qsa_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        qsa_layers.append(
            q4.QSALayerReadback(
                layer_id=layer_id,
                layer_type="qsa",
                query_heads=_head(16, 8, axis="sp", ids=tuple(range(8))),
                kv_heads=_head(2, 2, axis="sp", replication=2, ids=(0, 1)),
                indexer_query_heads=_head(4, 4, axis="sp", replication=2, ids=(0, 1, 2, 3)),
                indexer_kv_heads=_head(1, 1, axis="sp", replication=2, ids=(0,)),
                kv_cache_dtype="bfloat16",
                kv_cache_layout="paged_bf16_kv",
                kv_axis_order="pages_page_kvheads_head",
                indexer_cache_dtype="bfloat16",
                indexer_cache_layout="paged_compressed_block_bfloat16",
                indexer_quant_rounding_id=None,
                indexer_scale_dtype=None,
                indexer_scale_group_size=None,
                quant_scale_rounding_id=None,
                scale_dtype=None,
                scale_group_size=None,
                page_size=4,
                num_pages=2,
                used_pages=1,
                kv_tensors=(_meta((2, 4, 2, 256)), _meta((2, 4, 2, 256))),
                kv_packed=None,
                kv_scales=None,
                indexer_cache=_meta((2, 1, 128)),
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
    verdict = q4.validate_qwen4_runtime_provenance(prov, allow_metadata_only=True)
    assert verdict.passed, verdict.issues
    assert verdict.complete and verdict.fallback_free


def test_review39_round1_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base = fixture_prov.operators["gemm"]

    # Auxiliary component backend_id evidence from real Vime entropy provenance is
    # not same-level actual backend evidence and must not be rejected.
    aux = dict(base.auxiliary_evidence)
    aux["vime.execution.entropy.backend_id"] = "rlkernel.strict-lse-metric-entropy.v1"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Requested-only split fields in aux are ignored without an actual plan.
    aux = dict(base.auxiliary_evidence)
    aux["vllm.requested_split_kv_policy"] = "disabled"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Real FlashInfer _split_kv_provenance shape through the dispatch adapter.
    qsa_role = "qsa.attention.decode"
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    disabled_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    flashinfer_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "split_kv_policy": "disabled",
        "requested_split_kv_policy": "disabled",
        "requested_split_kv_size": None,
        "actual_split_kv_plans": [disabled_plan.to_dict()],
        "batch_invariant_required": True,
        "batch_invariant_claim": "strict_runtime_verified",
    }
    dispatch_kwargs = dict(
        role=qsa_role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(qsa_role, include_generated=False),
    )
    flash_record = q4.operator_backend_from_dispatch_provenance(
        flashinfer_payload, split_policy=_disabled_split(), **dispatch_kwargs
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, qsa_key, flash_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Active split plan must carry boundary evidence (no count-only bypass).
    active_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 4)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    active_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="global_block_index",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    active_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    no_boundaries = active_plan.to_dict()
    no_boundaries.pop("actual_split_boundaries")
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            {**active_payload, "split_kv": no_boundaries},
            split_policy=active_split,
            **dispatch_kwargs,
        )
    active_flat = rb.flatten_provenance({"split_kv": active_plan.to_dict()}, source="registry")
    active_flat.pop("registry.split_kv.actual_split_boundaries_sha256", None)
    serialized_aux = {**qsa_base.auxiliary_evidence, **active_flat}
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            qsa_key,
            replace(qsa_base, split_policy=active_split, auxiliary_evidence=serialized_aux),
        ),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)
    assert not verdict.passed

    # Aggregation cannot fill requested_backend=rl_kernel's implementation aux.
    att_aux = {"operator_readback.implementation": "rl_kernel"}
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        requested_backend="rl_kernel",
        auxiliary_evidence=att_aux,
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        requested_backend="rl_kernel",
        auxiliary_evidence={},
        catalog=fixture_catalog,
    )
    entries = {
        "hc.combine_norm@phase=decode@callsite=attention": att,
        "hc.combine_norm@phase=decode@callsite=moe": moe,
    }
    operators = dict(fixture_prov.operators)
    operators.pop("hc.combine_norm")
    operators.update(entries)
    raw = _resign(fixture_prov, operators=operators)
    raw_verdict = q4.validate_qwen4_runtime_provenance(raw, allow_metadata_only=True)
    assert q4.OPERATOR_POLICY_MISMATCH in _codes(raw_verdict)
    with pytest.raises(ValueError):
        q4.aggregate_role_readbacks("hc.combine_norm", entries, observed_phases=("decode",))

    # Topology aliases and bare row-ownership fields are checked against topology.
    for aux_key, aux_value in (
        ("vime.token_row_ownership.world_size", "4"),
        ("vime.token_row_ownership.rank", "3"),
        ("vime.execution.world_size", "4"),
        ("vime.execution.tensor_parallel_size", "4"),
        ("vime.execution.context_parallel_size", "2"),
    ):
        aux = dict(base.auxiliary_evidence)
        aux[aux_key] = aux_value
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (aux_key, verdict)
    aux = dict(base.auxiliary_evidence)
    aux["vime.request.tensor_parallel_size"] = "4"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues


def test_review39_round2_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )

    def packed_payload(sequence_operator, *, outer_tp=1):
        return {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "execution": {
                "actual_backend": base.actual_backend,
                "attention_phase": "decode",
                "tp_world_size": outer_tp,
                "sequences": [{"operator": sequence_operator}],
            },
        }

    for sequence_operator in (
        {
            "actual_backend": base.actual_backend,
            "attention_phase": "prefill",
        },
        {
            "actual_backend": base.actual_backend,
            "attention_mode": "mixed",
        },
        {
            "actual_backend": base.actual_backend,
            "core_actual_backends": ["torch.reference"],
        },
        {
            "actual_backend": base.actual_backend,
            "tp_world_size": 4,
            "tp_rank": 1,
        },
    ):
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(
                packed_payload(sequence_operator),
                **{**dispatch_kwargs, "phase_scope": "phase:decode"},
            )
    # Sequence-only topology evidence is lifted into aux and checked against topology.
    sequence_topology_payload = packed_payload(
        {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            "tp_rank": 1,
        }
    )
    record = q4.operator_backend_from_dispatch_provenance(
        sequence_topology_payload, **dispatch_kwargs
    )
    assert record.entry.auxiliary_evidence["megatron.execution.sequences_operator.tp_rank"] == "1"
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators["gemm@phase=decode"] = record.entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)

    # Serialized core_actual_backends and nested component backend evidence fail closed.
    for aux_key, aux_value, expected_code in (
        (
            "vllm.execution.operator.core_actual_backends",
            '["torch.reference"]',
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "vllm.execution.operator.core_actual_backends",
            '["core.a.v1","core.b.v1"]',
            q4.OPERATOR_POLICY_MISMATCH,
        ),
        (
            "vime.core.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "megatron.provider.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "result.actual_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
        (
            "operator_readback.backend_id",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
        ),
    ):
        aux = dict(base.auxiliary_evidence)
        aux[aux_key] = aux_value
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert expected_code in _codes(verdict), (aux_key, aux_value, verdict)

    # OperatorReadback backend_id reference evidence is rejected at the adapter too.
    readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id="torch.reference",
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "execution": {"actual_backend": base.actual_backend},
            "fallback": False,
        },
    )
    with pytest.raises(ValueError):
        q4.operator_backend_from_operator_readback(
            readback,
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
        )

    # Non-phase `.mode` keys in split/config/request provenance are not phase markers.
    aux = dict(base.auxiliary_evidence)
    aux["vime.request.mode"] = "rollout_logprob"
    aux["vime.contract.split_kv.mode"] = "fixed"
    aux["operator_readback.provenance.split_kv.mode"] = "disabled"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues
    split_spec_readback = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=base.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "execution": {"actual_backend": base.actual_backend},
            "split_kv": {
                "mode": "disabled",
                "fixed_split_size": None,
                "strict_consistency": True,
            },
            "fallback": False,
        },
    )
    spec_record = q4.operator_backend_from_operator_readback(
        split_spec_readback,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", spec_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # OperatorReadback source-top-level bare topology fields are checked.
    for aux_key, aux_value in (
        ("operator_readback.provenance.world_size", "4"),
        ("operator_readback.provenance.rank", "3"),
    ):
        aux = dict(base.auxiliary_evidence)
        aux[aux_key] = aux_value
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (aux_key, verdict)

    # Legacy CP attention summary with a single complete nested plan is validated.
    active_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 4)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    active_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="global_block_index",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    monkeypatch.setattr(
        q4,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    qsa_role = "qsa.attention.decode"
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    summary_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "requested_split_kv_policy": "fixed",
        "requested_split_kv_size": 2,
        "actual_split_kv_policy": "fixed",
        "actual_split_kv_plans": [active_plan.to_dict()],
    }
    summary_record = q4.operator_backend_from_dispatch_provenance(
        summary_payload,
        role=qsa_role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=active_split,
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(qsa_role, include_generated=False),
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, qsa_key, summary_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues


def test_review39_round3_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def readback_kwargs(**overrides):
        values = dict(
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
        )
        values.update(overrides)
        return values

    # P1-1: nested plan evidence inside a single-entry plan list must not hide
    # behind merged top-level summary fields.
    active_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 4)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    disabled_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    nested_split_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        **disabled_plan.to_dict(),
        "actual_split_kv_plans": [{"split_kv": active_plan.to_dict()}],
    }
    with pytest.raises(ValueError, match="split"):
        q4.operator_backend_from_dispatch_provenance(nested_split_payload, **dispatch_kwargs)
    with pytest.raises(ValueError, match="split"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    **disabled_plan.to_dict(),
                    "actual_split_kv_plans": [{"split_kv": active_plan.to_dict()}],
                }
            ),
            **readback_kwargs(),
        )

    # P1-2: capability implementation_kind and deep backend evidence fail closed
    # in both adapters before flattening hashes them.
    capability_reference_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "reference",
        },
        "contract": {},
    }
    with pytest.raises(ValueError, match="capability"):
        q4.operator_backend_from_dispatch_provenance(
            capability_reference_payload, **dispatch_kwargs
        )
    with pytest.raises(ValueError, match="capability"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    "capability": {
                        "backend_id": base.actual_backend,
                        "implementation_kind": "reference",
                    },
                }
            ),
            **readback_kwargs(),
        )
    capability_reference_record = q4.operator_backend_from_operator_readback(
        make_readback(
            {
                "platform": "cuda",
                "actual_backend": base.actual_backend,
                "fallback": False,
                "capability": {
                    "backend_id": base.actual_backend,
                    "implementation_kind": "reference",
                },
            }
        ),
        **{**readback_kwargs(), "production_ready": None, "reference_only": None},
    )
    assert capability_reference_record.entry.production_ready is False
    assert capability_reference_record.entry.reference_only is True

    deep_backend_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "execution": {
            "operator": {"core": {"actual_backend": "torch.reference"}},
        },
    }
    with pytest.raises(ValueError, match="reference"):
        q4.operator_backend_from_dispatch_provenance(deep_backend_payload, **dispatch_kwargs)
    with pytest.raises(ValueError, match="reference"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    "execution": {
                        "operator": {"core": {"actual_backend": "torch.reference"}},
                    },
                }
            ),
            **readback_kwargs(),
        )
    deep_backend_ok_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "execution": {
            "operator": {"core": {"actual_backend": base.actual_backend, "rows": 8}},
        },
    }
    deep_ok_record = q4.operator_backend_from_dispatch_provenance(
        deep_backend_ok_payload, **dispatch_kwargs
    )
    deep_ok_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", deep_ok_record.entry), allow_metadata_only=True
    )
    assert deep_ok_verdict.passed, deep_ok_verdict.issues
    aux = dict(base.auxiliary_evidence)
    aux["vllm.capability.implementation_kind"] = "reference"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_REFERENCE_ONLY in _codes(verdict)

    # P1-3: per-sequence captured_attention_phases conflicts are not masked by
    # set-union across sequences.
    phase_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "execution": {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            "sequences": [
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "captured_attention_phases": ["decode"],
                    }
                },
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "captured_attention_phases": ["prefill"],
                    }
                },
            ],
        },
    }
    phase_kwargs = {**dispatch_kwargs, "phase_scope": "phase:decode"}
    with pytest.raises(ValueError, match="captured_attention_phases"):
        q4.operator_backend_from_dispatch_provenance(phase_payload, **phase_kwargs)
    with pytest.raises(ValueError, match="captured_attention_phases"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "attention_phase": "decode",
                    "fallback": False,
                    "execution": {
                        "actual_backend": base.actual_backend,
                        "attention_phase": "decode",
                        "sequences": [
                            {
                                "operator": {
                                    "actual_backend": base.actual_backend,
                                    "captured_attention_phases": ["decode"],
                                }
                            },
                            {
                                "operator": {
                                    "actual_backend": base.actual_backend,
                                    "captured_attention_phases": ["prefill"],
                                }
                            },
                        ],
                    },
                }
            ),
            **readback_kwargs(phase_scope="phase:decode"),
        )
    good_phase_payload = {
        **phase_payload,
        "execution": {
            **phase_payload["execution"],
            "sequences": [
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "captured_attention_phases": ["decode"],
                    }
                },
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "captured_attention_phases": ["decode"],
                    }
                },
            ],
        },
    }
    good_phase_record = q4.operator_backend_from_dispatch_provenance(
        good_phase_payload, **phase_kwargs
    )
    assert good_phase_record.operator_key == "gemm@phase=decode"

    # P1-4: aggregation fails closed on split auxiliary evidence that strict rejects.
    split_mode_entry = _entry(
        "gemm",
        phase_scope="all",
        auxiliary_evidence={"split.mode": "fixed"},
        catalog=fixture_catalog,
    )
    raw_split_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", split_mode_entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(raw_split_verdict)
    split_entries = {}
    for layer_id in q4.ALL_LAYER_IDS:
        entry = _entry(
            "gemm",
            layer_scope=f"layer:{layer_id}",
            phase_scope="phase:decode",
            auxiliary_evidence={"split.mode": "fixed"} if layer_id == 0 else {},
            catalog=fixture_catalog,
        )
        split_entries[f"gemm@layer={layer_id}@phase=decode"] = entry
    with pytest.raises(ValueError, match="split"):
        q4.aggregate_role_readbacks("gemm", split_entries, observed_phases=("decode",))

    # P1-5: deep topology evidence under a hashed mapping is lifted into aux and
    # validated against the TP1 fixture topology by both adapters.
    deep_topology_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "execution": {"operator": {"core": {"tp_world_size": 4}}},
    }
    deep_topology_record = q4.operator_backend_from_dispatch_provenance(
        deep_topology_payload, **dispatch_kwargs
    )
    assert deep_topology_record.operator_key == "gemm"
    assert (
        deep_topology_record.entry.auxiliary_evidence[
            "megatron.execution.operator.core.tp_world_size"
        ]
        == "4"
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", deep_topology_record.entry),
        allow_metadata_only=True,
    )
    assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)
    assert not verdict.passed
    deep_topology_readback = q4.operator_backend_from_operator_readback(
        make_readback(
            {
                "platform": "cuda",
                "actual_backend": base.actual_backend,
                "fallback": False,
                "execution": {"operator": {"core": {"tp_world_size": 4}}},
            }
        ),
        **readback_kwargs(),
    )
    assert deep_topology_readback.operator_key == "gemm"
    assert (
        deep_topology_readback.entry.auxiliary_evidence[
            "operator_readback.provenance.execution.operator.core.tp_world_size"
        ]
        == "4"
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", deep_topology_readback.entry),
        allow_metadata_only=True,
    )
    assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)
    assert not verdict.passed
    with pytest.raises(ValueError, match="topology"):
        q4.operator_backend_from_dispatch_provenance(
            {
                **deep_topology_payload,
                "execution": {
                    "tp_world_size": 1,
                    "operator": {"core": {"tp_world_size": 4}},
                },
            },
            **dispatch_kwargs,
        )
    with pytest.raises(ValueError, match="integer"):
        q4.operator_backend_from_dispatch_provenance(
            {
                **deep_topology_payload,
                "execution": {"operator": {"core": {"tp_world_size": "4"}}},
            },
            **dispatch_kwargs,
        )
    requested_topology_payload = {
        **deep_topology_payload,
        "execution": {
            "operator": {"core": {"request": {"tp_world_size": 4}}},
        },
    }
    requested_record = q4.operator_backend_from_dispatch_provenance(
        requested_topology_payload, **dispatch_kwargs
    )
    assert not any(
        key.endswith(".tp_world_size") for key in requested_record.entry.auxiliary_evidence
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", requested_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Operator key regression: legal TP1 sequence topology must not overwrite
    # OperatorReadbackRecord.operator_key; insert via record.operator_key.
    packed_kwargs = {**dispatch_kwargs, "phase_scope": "phase:decode"}
    packed_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "execution": {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            "tp_world_size": 1,
            "sequences": [
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "attention_phase": "decode",
                        "tp_world_size": 1,
                        "tp_rank": 0,
                    }
                }
            ],
        },
    }
    packed_record = q4.operator_backend_from_dispatch_provenance(packed_payload, **packed_kwargs)
    assert packed_record.operator_key == q4._derive_operator_key(
        "gemm", "all_layers", "phase:decode", "all"
    )
    assert packed_record.operator_key == "gemm@phase=decode"
    assert (
        packed_record.entry.auxiliary_evidence["megatron.execution.sequences_operator.tp_rank"]
        == "0"
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators[packed_record.operator_key] = packed_record.entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues
    packed_readback = q4.operator_backend_from_operator_readback(
        make_readback(
            {
                "platform": "cuda",
                "actual_backend": base.actual_backend,
                "fallback": False,
                "execution": {
                    "actual_backend": base.actual_backend,
                    "attention_phase": "decode",
                    "tp_world_size": 1,
                    "sequences": [
                        {
                            "operator": {
                                "actual_backend": base.actual_backend,
                                "attention_phase": "decode",
                                "tp_world_size": 1,
                                "tp_rank": 0,
                            }
                        }
                    ],
                },
            }
        ),
        **readback_kwargs(phase_scope="phase:decode"),
    )
    assert packed_readback.operator_key == "gemm@phase=decode"
    assert (
        packed_readback.entry.auxiliary_evidence[
            "operator_readback.provenance.execution.sequences_operator.tp_rank"
        ]
        == "0"
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators[packed_readback.operator_key] = packed_readback.entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues

    # Over-tightening: required_aux from non-matching identities must not leak
    # into aggregation for a matching CUDA identity.
    cuda_identity = fixture_catalog["gemm"][0]
    rocm_identity = replace(
        cuda_identity,
        platforms=frozenset({"rocm"}),
        required_aux={"rocm.only.evidence": "rocm-v1"},
    )
    custom_catalog = dict(fixture_catalog)
    custom_catalog["gemm"] = (cuda_identity, rocm_identity)
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", custom_catalog)
    raw_verdict = q4.validate_qwen4_runtime_provenance(fixture_prov, allow_metadata_only=True)
    assert raw_verdict.passed, raw_verdict.issues
    aggregate_entries = {}
    for layer_id in q4.ALL_LAYER_IDS:
        entry = _entry(
            "gemm",
            layer_scope=f"layer:{layer_id}",
            phase_scope="phase:decode",
            catalog=custom_catalog,
        )
        aggregate_entries[f"gemm@layer={layer_id}@phase=decode"] = entry
    aggregated = q4.aggregate_role_readbacks("gemm", aggregate_entries, observed_phases=("decode",))
    assert aggregated.actual_backend == cuda_identity.actual_backend
    assert "rocm.only.evidence" not in aggregated.auxiliary_evidence
    cuda_required = replace(cuda_identity, required_aux={"cuda.only.evidence": "cuda-v1"})
    custom_catalog_missing = dict(fixture_catalog)
    custom_catalog_missing["gemm"] = (cuda_required, rocm_identity)
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", custom_catalog_missing)
    missing_entries = {}
    for layer_id in q4.ALL_LAYER_IDS:
        entry = _entry(
            "gemm",
            layer_scope=f"layer:{layer_id}",
            phase_scope="phase:decode",
            auxiliary_evidence={},
            catalog=custom_catalog_missing,
        )
        missing_entries[f"gemm@layer={layer_id}@phase=decode"] = entry
    with pytest.raises(ValueError, match="identity"):
        q4.aggregate_role_readbacks("gemm", missing_entries, observed_phases=("decode",))


def test_review39_round3_reviewer_followups(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def readback_kwargs(**overrides):
        values = dict(
            role="gemm",
            layer_scope="all_layers",
            phase_scope="all",
            platform="cuda",
            kernel_id=base.kernel_id,
            schedule_id=base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            requested_backend=base.actual_backend,
            production_ready=True,
            reference_only=False,
        )
        values.update(overrides)
        return values

    # F1: mixed-case deep topology keys must still be compared by strict.
    for topo_key in ("TP_WORLD_SIZE", "Tp_Rank"):
        value = 4 if "SIZE" in topo_key.upper() else 1
        payload = {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "execution": {"operator": {"core": {topo_key: value}}},
        }
        record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        assert record.entry.auxiliary_evidence[
            f"megatron.execution.operator.core.{topo_key}"
        ] == str(value)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (topo_key, verdict.issues)
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    "execution": {"operator": {"core": {topo_key: value}}},
                }
            ),
            **readback_kwargs(),
        )
        assert readback_record.entry.auxiliary_evidence[
            f"operator_readback.provenance.execution.operator.core.{topo_key}"
        ] == str(value)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", readback_record.entry),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (topo_key, verdict.issues)

    # F2: sequence-level and nested sequence topology evidence is also lifted and
    # checked; conflicting sequence-level evidence fails closed.
    for sequence in (
        {"tp_world_size": 4, "operator": {"actual_backend": base.actual_backend}},
        {
            "operator": {"actual_backend": base.actual_backend},
            "meta": {"tp_world_size": 4},
        },
    ):
        payload = {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "execution": {"sequences": [sequence]},
        }
        record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (sequence, verdict.issues)
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    "execution": {"sequences": [sequence]},
                }
            ),
            **readback_kwargs(),
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", readback_record.entry),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (sequence, verdict.issues)
    with pytest.raises(ValueError, match="topology"):
        q4.operator_backend_from_dispatch_provenance(
            {
                "requested_backend": "auto",
                "actual_backend": base.actual_backend,
                "platform": "cuda",
                "fallback": False,
                "execution": {
                    "tp_world_size": 1,
                    "sequences": [
                        {
                            "tp_world_size": 4,
                            "operator": {"actual_backend": base.actual_backend},
                        }
                    ],
                },
            },
            **dispatch_kwargs,
        )

    # F3: nested capability implementation_kind=reference fails closed in both
    # adapters, and nested capability strict aux is rejected.
    for nested_capability in (
        {"implementation_kind": "production", "sub": {"implementation_kind": "reference"}},
    ):
        with pytest.raises(ValueError, match="capability"):
            q4.operator_backend_from_dispatch_provenance(
                {
                    "requested_backend": "auto",
                    "actual_backend": base.actual_backend,
                    "platform": "cuda",
                    "fallback": False,
                    "capability": nested_capability,
                },
                **dispatch_kwargs,
            )
        with pytest.raises(ValueError, match="capability"):
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        "platform": "cuda",
                        "actual_backend": base.actual_backend,
                        "fallback": False,
                        "capability": nested_capability,
                    }
                ),
                **readback_kwargs(),
            )
    with pytest.raises(ValueError, match="capability"):
        q4.operator_backend_from_dispatch_provenance(
            {
                "requested_backend": "auto",
                "actual_backend": base.actual_backend,
                "platform": "cuda",
                "fallback": False,
                "execution": {
                    "operator": {
                        "capability": {"implementation_kind": "reference"},
                    }
                },
            },
            **dispatch_kwargs,
        )
    with pytest.raises(ValueError, match="capability"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    "execution": {
                        "capability": {"implementation_kind": "reference"},
                    },
                }
            ),
            **readback_kwargs(),
        )
    with pytest.raises(ValueError, match="capability"):
        q4.operator_backend_from_dispatch_provenance(
            {
                "requested_backend": "auto",
                "actual_backend": base.actual_backend,
                "platform": "cuda",
                "fallback": False,
                "capability": "production",
            },
            **dispatch_kwargs,
        )
    aux = dict(base.auxiliary_evidence)
    aux["vllm.capability.sub.implementation_kind"] = "reference"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_REFERENCE_ONLY in _codes(verdict)

    # F7: reference backend evidence inside semantic_instance descriptors is not
    # exempt from adapter or strict reference checks.
    for semantic_descriptor in (
        {"actual_backend": "torch.reference"},
        {"backend_id": "torch.reference"},
    ):
        with pytest.raises(ValueError, match="reference"):
            q4.operator_backend_from_dispatch_provenance(
                {
                    "requested_backend": "auto",
                    "actual_backend": base.actual_backend,
                    "platform": "cuda",
                    "fallback": False,
                    "semantic_instance": semantic_descriptor,
                },
                **dispatch_kwargs,
            )
        with pytest.raises(ValueError, match="reference"):
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        "platform": "cuda",
                        "actual_backend": base.actual_backend,
                        "fallback": False,
                        "semantic_instance": semantic_descriptor,
                    }
                ),
                **readback_kwargs(),
            )
    aux = dict(base.auxiliary_evidence)
    aux["vime.semantic_instance.backend_id"] = "torch.reference"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_REFERENCE_ONLY in _codes(verdict)

    # F4: deep phase markers inside hashed mappings are inspected by both adapters.
    deep_phase_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "execution": {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            "operator": {"core": {"captured_attention_phases": ["prefill"]}},
        },
    }
    phase_kwargs = {**dispatch_kwargs, "phase_scope": "phase:decode"}
    with pytest.raises(ValueError, match="captured_attention_phases"):
        q4.operator_backend_from_dispatch_provenance(deep_phase_payload, **phase_kwargs)
    with pytest.raises(ValueError, match="captured_attention_phases"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "attention_phase": "decode",
                    "fallback": False,
                    "execution": {
                        "actual_backend": base.actual_backend,
                        "attention_phase": "decode",
                        "operator": {"core": {"captured_attention_phases": ["prefill"]}},
                    },
                }
            ),
            **readback_kwargs(phase_scope="phase:decode"),
        )
    deep_sequence_phase_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "execution": {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            "sequences": [
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "attention_phase": "decode",
                        "core": {"captured_attention_phases": ["prefill"]},
                    }
                }
            ],
        },
    }
    with pytest.raises(ValueError, match="captured_attention_phases"):
        q4.operator_backend_from_dispatch_provenance(deep_sequence_phase_payload, **phase_kwargs)

    # F6: unrelated sequence-level metadata named mode is not treated as a phase
    # marker.
    ragged_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "execution": {
            "actual_backend": base.actual_backend,
            "attention_phase": "decode",
            "sequences": [
                {
                    "mode": "ragged",
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "attention_phase": "decode",
                    },
                }
            ],
        },
    }
    ragged_record = q4.operator_backend_from_dispatch_provenance(ragged_payload, **phase_kwargs)
    assert ragged_record.operator_key == "gemm@phase=decode"

    # R1: deep phase evidence in nested sequences and dotted keys is inspected
    # by both adapters, and strict checks deep phase aux paths.
    for deep_execution in (
        {"operator": {"core": {"sequences": [{"captured_attention_phases": ["prefill"]}]}}},
        {"operator.core.captured_attention_phases": ["prefill"]},
    ):
        deep_phase_payload = {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "attention_phase": "decode",
            "execution": {
                "actual_backend": base.actual_backend,
                "attention_phase": "decode",
                **deep_execution,
            },
        }
        with pytest.raises(ValueError, match="captured_attention_phases"):
            q4.operator_backend_from_dispatch_provenance(deep_phase_payload, **phase_kwargs)
        with pytest.raises(ValueError, match="captured_attention_phases"):
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        "platform": "cuda",
                        "attention_phase": "decode",
                        "fallback": False,
                        "execution": {
                            "actual_backend": base.actual_backend,
                            "attention_phase": "decode",
                            **deep_execution,
                        },
                    }
                ),
                **readback_kwargs(phase_scope="phase:decode"),
            )
    bad_phase_entry = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "vime.execution.operator.core.captured_attention_phases": '["prefill"]',
        },
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators["gemm@phase=decode"] = bad_phase_entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # R2: split-plan fields encoded with dotted source keys are validated rather
    # than silently stripped; requested-only dotted fields remain inert.
    dotted_split_fields = {
        "split_kv.requested_split_kv_policy": "fixed",
        "split_kv.requested_split_kv_size": 2,
        "split_kv.actual_split_kv_policy": "fixed",
        "split_kv.actual_split_kv_size": 2,
        "split_kv.actual_split_kv_count": 2,
        "split_kv.actual_split_boundaries": [[0, 2], [2, 4]],
        "split_kv.split_kv_merge_order": "global_block_index",
        "split_kv.split_kv_downcast_at": "final_write",
        "split_kv.split_kv_backend": "rlkernel.qwen4.split.qsa.v1",
        "split_kv.split_kv_plan_source": "contract_exact",
        "split_kv.split_kv_fallback": False,
    }
    with pytest.raises(ValueError, match="split"):
        q4.operator_backend_from_dispatch_provenance(
            {
                "requested_backend": "auto",
                "actual_backend": base.actual_backend,
                "platform": "cuda",
                "fallback": False,
                **dotted_split_fields,
            },
            **dispatch_kwargs,
        )
    with pytest.raises(ValueError, match="split"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "actual_backend": base.actual_backend,
                    "fallback": False,
                    **dotted_split_fields,
                }
            ),
            **readback_kwargs(),
        )
    requested_only_record = q4.operator_backend_from_dispatch_provenance(
        {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "split_kv.requested_split_kv_policy": "disabled",
            "split_kv.requested_split_kv_size": None,
        },
        **dispatch_kwargs,
    )
    assert requested_only_record.operator_key == "gemm"

    # R3: capability keys are normalized consistently across semantic scan and
    # flag extraction.
    for capability_payload in (
        {"Implementation_Kind": "reference", "backend_id": base.actual_backend},
        {" implementation_kind ": "reference", "backend_id": base.actual_backend},
    ):
        with pytest.raises(ValueError, match="capability"):
            q4.operator_backend_from_dispatch_provenance(
                {
                    "requested_backend": "auto",
                    "actual_backend": base.actual_backend,
                    "platform": "cuda",
                    "fallback": False,
                    "capability": capability_payload,
                },
                **dispatch_kwargs,
            )
        with pytest.raises(ValueError, match="capability"):
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        "platform": "cuda",
                        "actual_backend": base.actual_backend,
                        "fallback": False,
                        "capability": capability_payload,
                    }
                ),
                **readback_kwargs(),
            )
    normalized_capability_record = q4.operator_backend_from_dispatch_provenance(
        {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "capability": {
                "Implementation_Kind": "production",
                "Backend_ID": base.actual_backend,
            },
        },
        **dispatch_kwargs,
    )
    assert normalized_capability_record.entry.production_ready is True

    # R4: semantic implementation/reference fields are scanned for reference
    # identities while non-reference raw module paths remain allowed.
    for semantic_field in (
        "implementation_reference",
        "concrete_implementation",
        "factory_reference",
        "concrete_backend",
    ):
        with pytest.raises(ValueError, match="reference"):
            q4.operator_backend_from_dispatch_provenance(
                {
                    "requested_backend": "auto",
                    "actual_backend": base.actual_backend,
                    "platform": "cuda",
                    "fallback": False,
                    "semantic_instance": {semantic_field: "torch.reference"},
                },
                **dispatch_kwargs,
            )
        with pytest.raises(ValueError, match="reference"):
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        "platform": "cuda",
                        "actual_backend": base.actual_backend,
                        "fallback": False,
                        "semantic_instance": {semantic_field: "torch.reference"},
                    }
                ),
                **readback_kwargs(),
            )
    semantic_raw_path = "rl_engine.ops.ffn.qwen3.Qwen3FFNOp"
    semantic_ok_record = q4.operator_backend_from_dispatch_provenance(
        {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "semantic_instance": {
                "implementation_reference": semantic_raw_path,
                "concrete_implementation": semantic_raw_path,
                "factory_reference": semantic_raw_path,
            },
        },
        **dispatch_kwargs,
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", semantic_ok_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # R5: nested non-phase mode metadata is not treated as a phase marker.
    nested_mode_record = q4.operator_backend_from_dispatch_provenance(
        {
            "requested_backend": "auto",
            "actual_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "session": {"mode": "training"},
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core": {"mode": "eager"}},
            },
        },
        **dispatch_kwargs,
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", nested_mode_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # F5: non-phase .mode auxiliary keys remain selector-dependent during
    # aggregation instead of causing spurious conflicts.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        auxiliary_evidence={
            "vime.request.mode": "rollout_a",
            "vime.contract.split_kv.mode": "split_a",
        },
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        auxiliary_evidence={
            "vime.request.mode": "rollout_b",
            "vime.contract.split_kv.mode": "split_b",
        },
        catalog=fixture_catalog,
    )
    mode_entries = {
        "hc.combine_norm@phase=decode@callsite=attention": att,
        "hc.combine_norm@phase=decode@callsite=moe": moe,
    }
    operators = dict(fixture_prov.operators)
    operators.pop("hc.combine_norm")
    operators.update(mode_entries)
    raw_verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert raw_verdict.passed, raw_verdict.issues
    mode_agg = q4.aggregate_role_readbacks(
        "hc.combine_norm", mode_entries, observed_phases=("decode",)
    )
    assert "vime.request.mode" not in mode_agg.auxiliary_evidence
    assert "vime.contract.split_kv.mode" not in mode_agg.auxiliary_evidence


def test_review39_review3_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def check_both_adapters_raise(payload, message, **overrides):
        dispatch_values = {**dispatch_kwargs, **overrides}
        readback_values = {**readback_kwargs, **overrides}
        readback_prov = {key: value for key, value in payload.items() if key != "requested_backend"}
        with pytest.raises(ValueError, match=message):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_values)
        with pytest.raises(ValueError, match=message):
            q4.operator_backend_from_operator_readback(
                make_readback(readback_prov), **readback_values
            )

    disabled_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )

    # P1-1: parent requested evidence is merged into single planar list entry even
    # when the parent carries no direct actual fields; contradictory requested vs
    # actual split mode without fallback fails closed.
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    for plan_entry in (
        disabled_plan.to_dict(),
        {
            key: value
            for key, value in disabled_plan.to_dict().items()
            if key not in {"requested_split_kv_policy", "requested_split_kv_size"}
        },
    ):
        check_both_adapters_raise(
            {
                **base_payload,
                "requested_split_kv_policy": "fixed",
                "requested_split_kv_size": 2,
                "actual_split_kv_plans": [plan_entry],
            },
            "split",
        )
    # Real producer shape with matching requested/disabled evidence remains valid.
    disabled_payload = {
        **base_payload,
        "requested_split_kv_policy": "disabled",
        "requested_split_kv_size": None,
        "actual_split_kv_plans": [disabled_plan.to_dict()],
    }
    disabled_record = q4.operator_backend_from_dispatch_provenance(
        disabled_payload, **dispatch_kwargs
    )
    assert disabled_record.operator_key == "gemm"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, disabled_record.operator_key, disabled_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues
    disabled_readback = q4.operator_backend_from_operator_readback(
        make_readback(
            {key: value for key, value in disabled_payload.items() if key != "requested_backend"}
        ),
        **readback_kwargs,
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, disabled_readback.operator_key, disabled_readback.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Nested plan-set inside a single plan list entry is still rejected when the
    # parent also carries direct actual fields.
    nested_plan_set_payload = {
        **base_payload,
        **disabled_plan.to_dict(),
        "actual_split_kv_plans": [
            {
                **disabled_plan.to_dict(),
                "actual_split_kv_plan_set": {"entries": [disabled_plan.to_dict()]},
            }
        ],
    }
    check_both_adapters_raise(nested_plan_set_payload, "plan set")

    # Directly supplied unverified plan digests are rejected instead of stripped.
    for digest_key in ("actual_split_kv_plans_sha256", "strict_core_row_plans_sha256"):
        check_both_adapters_raise(
            {**base_payload, digest_key: "ab" * 32},
            "digest",
        )

    # P1-2: normalized capability field names and dotted semantic evidence fail
    # closed in both adapters before flattening can hash them.
    for capability in (
        {"Backend_ID": "rlkernel.other.v1", "implementation_kind": "production"},
        {"Backend_ID": "rlkernel.other.v1", "Implementation_Kind": "production"},
    ):
        check_both_adapters_raise(
            {
                "requested_backend": "auto",
                "platform": "cuda",
                "fallback": False,
                "capability": capability,
                "contract": {},
                "execution": {"operator": {"actual_backend": base.actual_backend}},
            },
            "backend",
        )
    for execution_extra in (
        {"operator.profile_only": True},
        {"operator.reference_only": True},
        {"operator.production_ready": False},
        {"operator.actual_backend": "rlkernel.other.v1"},
        {"capability.Backend_ID": "rlkernel.other.v1"},
    ):
        check_both_adapters_raise(
            {**base_payload, "execution": execution_extra},
            "provenance|backend|reference|production_ready|profile_only",
        )
    check_both_adapters_raise(
        {**base_payload, "operator.reference_only": True},
        "reference_only",
    )
    for capability in (
        {"Backend_ID": base.actual_backend, "Implementation_Kind": "production"},
        {"backend_id": base.actual_backend, "implementation_kind": "production"},
    ):
        payload = {
            "requested_backend": "auto",
            "platform": "cuda",
            "fallback": False,
            "capability": capability,
            "contract": {},
            "execution": {"operator": {"actual_backend": base.actual_backend}},
        }
        record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        )
        for candidate in (record, readback_record):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, candidate.operator_key, candidate.entry),
                allow_metadata_only=True,
            )
            assert verdict.passed, verdict.issues
    dotted_ok_payload = {
        **base_payload,
        "execution": {
            "operator.actual_backend": base.actual_backend,
            "operator.production_ready": True,
            "operator.reference_only": False,
        },
    }
    dotted_ok = q4.operator_backend_from_dispatch_provenance(dotted_ok_payload, **dispatch_kwargs)
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, dotted_ok.operator_key, dotted_ok.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # P1-3: raw and serialized phase evidence enforce the same multi-phase
    # ambiguity rule.
    phase_prov = {
        "platform": "cuda",
        "fallback": False,
        "execution": {
            "actual_backend": base.actual_backend,
            "captured_attention_phases": ["decode", "prefill"],
        },
    }
    with pytest.raises(ValueError, match="captured_attention_phases"):
        q4.operator_backend_from_operator_readback(
            make_readback(phase_prov),
            **{**readback_kwargs, "phase_scope": "phase:decode"},
        )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators["gemm@phase=decode"] = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "operator_readback.provenance.captured_attention_phases": json.dumps(
                ["decode", "prefill"]
            ),
        },
    )
    bad_phase_prov = _resign(fixture_prov, operators=operators)
    verdict = q4.validate_qwen4_runtime_provenance(bad_phase_prov, allow_metadata_only=True)
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    assert not verdict.passed
    operators["gemm@phase=decode"] = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "operator_readback.provenance.execution.attention_phase": "decode",
            "operator_readback.provenance.captured_attention_phases": json.dumps(
                ["decode", "prefill"]
            ),
        },
    )
    good_phase_prov = _resign(fixture_prov, operators=operators)
    verdict = q4.validate_qwen4_runtime_provenance(good_phase_prov, allow_metadata_only=True)
    assert verdict.passed, verdict.issues
    operators["gemm@phase=decode"] = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "operator_readback.provenance.execution.attention_phase": "decode",
            "operator_readback.provenance.execution.core.captured_attention_phases": json.dumps(
                ["prefill"]
            ),
        },
    )
    deep_phase_prov = _resign(fixture_prov, operators=operators)
    verdict = q4.validate_qwen4_runtime_provenance(deep_phase_prov, allow_metadata_only=True)
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # P1-5: list traversal keeps semantic path segments for topology recognition
    # while using separate indexed output segments.
    for topology_payload in (
        {**base_payload, "topology": [{"world_size": 4, "rank": 3}]},
        {**base_payload, "execution": {"topology": [{"world_size": 4, "rank": 3}]}},
    ):
        record = q4.operator_backend_from_dispatch_provenance(topology_payload, **dispatch_kwargs)
        assert any(
            key.endswith(".topology.0.world_size") for key in record.entry.auxiliary_evidence
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, record.operator_key, record.entry),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)
        assert not verdict.passed
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in topology_payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, readback_record.operator_key, readback_record.entry),
            allow_metadata_only=True,
        )
        assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict)
        assert not verdict.passed

    for legal_config, expect_aux in (
        ({"execution": {"config": [{"tp_world_size": 4}]}}, False),
        ({"execution": {"config": {"tp_world_size": 4}}}, True),
        ({"config": [{"tp_world_size": 4}]}, False),
    ):
        payload = {**base_payload, **legal_config}
        record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        has_requested_aux = any(
            key.endswith("tp_world_size")
            for key in record.entry.auxiliary_evidence
            if ".config" in key
        )
        assert has_requested_aux is expect_aux
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, record.operator_key, record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, readback_record.operator_key, readback_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues


def test_review39_review3_round1_counterexamples(monkeypatch, fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }

    def make_readback(prov, *, backend_id=None):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend if backend_id is None else backend_id,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def both_raise(payload, message, **overrides):
        readback_prov = {key: value for key, value in payload.items() if key != "requested_backend"}
        with pytest.raises(ValueError, match=message):
            q4.operator_backend_from_dispatch_provenance(
                payload, **{**dispatch_kwargs, **overrides}
            )
        with pytest.raises(ValueError, match=message):
            q4.operator_backend_from_operator_readback(
                make_readback(readback_prov), **{**readback_kwargs, **overrides}
            )

    disabled_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    active_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 4)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )

    # F1: split field-key values are still recursively visited, so a nested active
    # plan cannot hide behind a requested field key/path.
    for hidden_value in (
        {"requested_split_kv_policy": active_plan.to_dict()},
        {"requested_split_kv_policy": [active_plan.to_dict()]},
        {"requested_split_kv_size": {"actual_split_kv_plans": [active_plan.to_dict()]}},
    ):
        both_raise({**base_payload, **hidden_value}, "split")

    # F2: list containers and intermediate dotted capability paths are scanned.
    for hidden_value in (
        {
            "execution": [
                {
                    "capability": {
                        "Backend_ID": "rlkernel.other.v1",
                        "Implementation_Kind": "production",
                    }
                }
            ]
        },
        {"execution": [{"operator.actual_backend": "rlkernel.other.v1"}]},
        {
            "execution": {
                "sequences": [
                    {
                        "operator": {
                            "capability": {
                                "backend_id": "rlkernel.other.v1",
                                "implementation_kind": "production",
                            }
                        }
                    }
                ]
            }
        },
        {
            "capability": {
                "a.backend_id": "rlkernel.other.v1",
                "implementation_kind": "production",
            }
        },
    ):
        both_raise({**base_payload, **hidden_value}, "backend")

    # F3: split field/list/set/digest keys are normalized case-insensitively.
    for hidden_value in (
        {"Actual_Split_KV_Plans_SHA256": "ab" * 32},
        {"Split_KV_Plan_Set": {"entries": [disabled_plan.to_dict()]}},
        {key.upper(): value for key, value in active_plan.to_dict().items()},
    ):
        both_raise({**base_payload, **hidden_value}, "split")
    uppercase_disabled = {key.upper(): value for key, value in disabled_plan.to_dict().items()}
    uppercase_record = q4.operator_backend_from_dispatch_provenance(
        {**base_payload, **uppercase_disabled}, **dispatch_kwargs
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, uppercase_record.operator_key, uppercase_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues
    serialized_aux = {
        **base.auxiliary_evidence,
        "vllm.Actual_Split_KV_Plans_SHA256": "ab" * 32,
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=serialized_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)

    # F4: mapping-valued source flags fail closed and strict rejects nested flag aux.
    for flag_value in (
        {"reference_only": {"value": True}},
        {"production_ready": {"value": False}},
    ):
        both_raise({**base_payload, **flag_value}, "bool")
    nested_flag_aux = {
        **base.auxiliary_evidence,
        "megatron.reference_only.value": "true",
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=nested_flag_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(verdict)

    # F5/F6: raw and serialized phase semantics agree, including sequence-local
    # explicit markers and case-normalized dispatch markers.
    f5_execution = {
        "actual_backend": base.actual_backend,
        "captured_attention_phases": ["decode", "prefill"],
        "sequences": [
            {
                "operator": {
                    "attention_phase": "decode",
                    "actual_backend": base.actual_backend,
                }
            }
        ],
    }
    dispatch_phase = q4.operator_backend_from_dispatch_provenance(
        {
            **base_payload,
            "attention_phase": "decode",
            "execution": f5_execution,
        },
        **{**dispatch_kwargs, "phase_scope": "phase:decode"},
    )
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    operators[dispatch_phase.operator_key] = dispatch_phase.entry
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues
    with pytest.raises(ValueError, match="phase"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "fallback": False,
                    "execution": f5_execution,
                }
            ),
            **{**readback_kwargs, "phase_scope": "phase:decode"},
        )
    ops = dict(fixture_prov.operators)
    ops.pop("gemm")
    ops["gemm@phase=decode"] = replace(
        base,
        phase_scope="phase:decode",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "Dispatch.Attention_Phase": "prefill",
        },
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=ops), allow_metadata_only=True
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)

    # F7: dotted top-level capability fields behave like the capability mapping.
    dotted_capability_payload = {
        "requested_backend": "auto",
        "platform": "cuda",
        "fallback": False,
        "capability.backend_id": base.actual_backend,
        "capability.implementation_kind": "reference",
        "execution": {"operator": {"actual_backend": base.actual_backend}},
    }
    dotted_reference = q4.operator_backend_from_operator_readback(
        make_readback(
            {
                key: value
                for key, value in dotted_capability_payload.items()
                if key != "requested_backend"
            }
        ),
        **{**readback_kwargs, "production_ready": None, "reference_only": None},
    )
    assert dotted_reference.entry.production_ready is False
    assert dotted_reference.entry.reference_only is True

    # F8: sibling requested-only summary evidence applies to an actual plan list.
    sibling_requested = {
        **base_payload,
        "split": {
            "requested_split_kv_policy": "fixed",
            "requested_split_kv_size": 2,
        },
        "actual_split_kv_plans": [
            {
                key: value
                for key, value in disabled_plan.to_dict().items()
                if key not in {"requested_split_kv_policy", "requested_split_kv_size"}
            }
        ],
    }
    both_raise(sibling_requested, "split")


def test_review39_review3_round2_counterexamples(fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base = fixture_prov.operators["gemm"]
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def both_raise(payload, message, **overrides):
        readback_prov = {key: value for key, value in payload.items() if key != "requested_backend"}
        with pytest.raises(ValueError, match=message):
            q4.operator_backend_from_dispatch_provenance(
                payload, **{**dispatch_kwargs, **overrides}
            )
        with pytest.raises(ValueError, match=message):
            q4.operator_backend_from_operator_readback(
                make_readback(readback_prov), **{**readback_kwargs, **overrides}
            )

    # F1: mixed-case dispatch tails are normalized and validated by strict.
    operators = dict(fixture_prov.operators)
    operators.pop("gemm")
    phase_base_aux = {
        **base.auxiliary_evidence,
        "dispatch.attention_phase": "decode",
    }
    for mixed_dispatch in (
        {"dispatch.Attention_Phase": "prefill"},
        {"dispatch.ATTENTION_PHASE": "prefill"},
        {"dispatch.Chunked_Prefill_Attested": "true"},
    ):
        entry = replace(
            base,
            phase_scope="phase:decode",
            auxiliary_evidence={**phase_base_aux, **mixed_dispatch},
        )
        ops = dict(operators)
        ops["gemm@phase=decode"] = entry
        verdict = q4.validate_qwen4_runtime_provenance(
            _resign(fixture_prov, operators=ops), allow_metadata_only=True
        )
        assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict), mixed_dispatch
    pcp_entry = replace(
        base,
        phase_scope="all",
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "dispatch.PCP_CP_WORLD_SIZE": "99",
            "dispatch.PCP_CP_RANK": "0",
            "dispatch.PCP_KV_STORAGE": "junk",
            "dispatch.PCP_ATTENTION_QUERIES": "junk",
            "dispatch.PCP_ATTENTION_MERGE": "junk",
        },
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", pcp_entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_PHASE_MISMATCH in _codes(verdict)
    with pytest.raises(ValueError, match="phase"):
        q4.operator_backend_from_dispatch_provenance(
            {
                **base_payload,
                "attention_phase": "decode",
                "execution": {
                    "attention_phase": "decode",
                    "operator": {"actual_backend": base.actual_backend},
                },
            },
            **{
                **dispatch_kwargs,
                "phase_scope": "phase:decode",
                "auxiliary_evidence": {"dispatch.Chunked_Prefill_Attested": "true"},
            },
        )
    with pytest.raises(ValueError, match="phase"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    "platform": "cuda",
                    "fallback": False,
                    "actual_backend": base.actual_backend,
                    "attention_phase": "decode",
                }
            ),
            **{
                **readback_kwargs,
                "phase_scope": "phase:decode",
                "auxiliary_evidence": {"dispatch.Attention_Phase": "prefill"},
            },
        )

    # F2: dotted suffix escapes on capability/backend semantic paths fail closed.
    for suffix_payload in (
        {
            **base_payload,
            "capability": {
                "backend_id.note": "rlkernel.other.v1",
                "implementation_kind": "production",
            },
        },
        {
            **base_payload,
            "capability": {
                "a.backend_id.note": "rlkernel.other.v1",
                "implementation_kind": "production",
            },
        },
        {
            **base_payload,
            "execution": {"operator.actual_backend.note": "rlkernel.other.v1"},
        },
        {**base_payload, "capability.implementation_kind.note": "reference"},
    ):
        both_raise(suffix_payload, "malformed|backend|capability")
    malformed_aux = {
        **base.auxiliary_evidence,
        "megatron.capability.backend_id.note": "rlkernel.other.v1",
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=malformed_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(verdict)
    malformed_kind_aux = {
        **base.auxiliary_evidence,
        "megatron.capability.implementation_kind.note": "reference",
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=malformed_kind_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(verdict)

    # F3: dotted flag subtrees fail closed instead of being hashed away.
    for flag_payload in (
        {**base_payload, "production_ready.note": True},
        {**base_payload, "execution": {"production_ready.note": True}},
        {**base_payload, "execution": {"reference_only.note": True}},
        {
            **base_payload,
            "capability": {
                "reference_only.note": True,
                "backend_id": base.actual_backend,
                "implementation_kind": "production",
            },
        },
    ):
        both_raise(flag_payload, "malformed|flag")

    # F4: uppercase default no-op markers remain accepted on phase_scope=all.
    for noop_provenance in (
        {"execution": {"CAPTURED_ATTENTION_PHASES": []}},
        {"execution": {"PREFILL_REQUEST_COUNT": 0}},
    ):
        payload = {**base_payload, **noop_provenance}
        record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, record.operator_key, record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, readback_record.operator_key, readback_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues
    noop_aux = {
        **base.auxiliary_evidence,
        "megatron.CAPTURED_ATTENTION_PHASES": "[]",
        "megatron.PREFILL_REQUEST_COUNT": "0",
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=noop_aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # F5: split digest/set/boundary-digest dotted suffixes fail closed.
    disabled_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    for split_suffix in (
        {"actual_split_kv_plans_sha256.note": "ab" * 32},
        {"actual_split_boundaries_sha256.note": "cd" * 32},
        {"actual_split_kv_plan_set.note": {"entries": [disabled_plan.to_dict()]}},
    ):
        both_raise({**base_payload, **split_suffix}, "split|digest")
    for aux_key in (
        "megatron.actual_split_kv_plans_sha256.note",
        "megatron.actual_split_boundaries_sha256.note",
    ):
        aux = {**base.auxiliary_evidence, aux_key: "ab" * 32}
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict), aux_key


def test_review4_p1_1_split_numeric_evidence_and_boundary_digest(
    monkeypatch, fixture_catalog, fixture_prov
):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    role = "qsa.attention.decode"
    key = "qsa.attention.decode@phase=decode"
    base = fixture_prov.operators[key]
    active_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.FIXED,
        requested_split_size=2,
        actual_mode=SplitKVMode.FIXED,
        actual_split_size=2,
        boundaries=((0, 2), (2, 4)),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="rlkernel.qwen4.split.qsa.v1",
        source="contract_exact",
        fallback=False,
    )
    active_split = rb.SplitPolicyReadback(
        split_kind="kv_tokens",
        requested_mode="fixed",
        requested_split_size=2,
        actual_mode="fixed",
        actual_split_size=2,
        splits=2,
        boundaries=((0, 2), (2, 4)),
        total_units=4,
        merge_order="global_block_index",
        downcast_at="final_write",
        source="contract_exact",
        fallback=False,
        fallback_reasons=(),
    )
    monkeypatch.setattr(
        q4,
        "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
        {"cuda": ("rlkernel.qwen4.split.qsa.v1",), "rocm": ()},
    )
    dispatch_kwargs = dict(
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=active_split,
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    readback_kwargs = dict(
        role=role,
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=active_split,
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "actual_split_kv_plans": [active_plan.to_dict()],
    }
    readback_base = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    # Sibling accumulator-dtype evidence (including case/dotted/nested aliases)
    # must participate in split-plan conflict detection instead of being stripped.
    for extra in (
        {"split_kv": {"split_kv_accum_dtype": "float16"}},
        {"split_kv": {"Split_KV_Accum_Dtype": "FP16"}},
        {"Split_KV": {"split_kv_accum_dtype": "FLOAT16"}},
        {"split_kv.split_kv_accum_dtype": "float16"},
        {"meta": {"split_kv": {"SPLIT_KV_ACCUM_DTYPE": "float16"}}},
        {
            "actual_split_kv_plans": [active_plan.to_dict()],
            "split.kv": {"split_kv_accum_dtype": "float16"},
        },
    ):
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError, match="split|float32|accum"):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError, match="split|float32|accum"):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )

    # Malformed dotted boundary-digest suffixes fail closed even when the digest
    # value happens to match the plan boundaries.
    good_plan_digest = rb.sha256_hex([[0, 2], [2, 4]])
    for extra in (
        {"actual_split_boundaries_sha256.note": good_plan_digest},
        {"meta": {"actual_split_boundaries_sha256.note": good_plan_digest}},
    ):
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError, match="split|digest|malformed"):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError, match="split|digest|malformed"):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )

    # Consistent float32 sibling evidence remains accepted by both adapters and strict.
    for extra in (
        {"split_kv": {"split_kv_accum_dtype": "float32"}},
        {"split_kv": {"Split_KV_Accum_Dtype": "FLOAT32"}},
    ):
        dispatch_record = q4.operator_backend_from_dispatch_provenance(
            {**base_payload, **extra}, **dispatch_kwargs
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, dispatch_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({**readback_base, **extra}), **readback_kwargs
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, key, readback_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues

    # Serialized plans with both structured boundaries and a boundary digest must
    # validate the digest independently instead of masking it with an elif branch.
    split_fields = {
        "registry.split_kv.actual_split_kv_policy": "fixed",
        "registry.split_kv.actual_split_kv_size": "2",
        "registry.split_kv.actual_split_kv_count": "2",
        "registry.split_kv.actual_split_boundaries": "[[0,2],[2,4]]",
        "registry.split_kv.split_kv_merge_order": "global_block_index",
        "registry.split_kv.split_kv_downcast_at": "final_write",
        "registry.split_kv.split_kv_backend": "rlkernel.qwen4.split.qsa.v1",
        "registry.split_kv.split_kv_plan_source": "contract_exact",
        "registry.split_kv.split_kv_fallback": "false",
        "registry.split_kv.split_kv_accum_dtype": "float32",
        "split.plan_backend": "rlkernel.qwen4.split.qsa.v1",
    }
    good_boundary_hash = rb.sha256_hex([[0, 2], [2, 4]])

    def serialized_verdict(extra_fields):
        aux = {
            **base.auxiliary_evidence,
            **split_fields,
            **extra_fields,
        }
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(
                fixture_prov,
                key,
                replace(base, split_policy=active_split, auxiliary_evidence=aux),
            ),
            allow_metadata_only=True,
        )

    wrong_digest = serialized_verdict(
        {
            "registry.split_kv.actual_split_boundaries_sha256": "ab" * 32,
        }
    )
    assert not wrong_digest.passed
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(wrong_digest)
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(wrong_digest)
    case_alias_wrong = serialized_verdict(
        {
            "Registry.Split_KV.Actual_Split_Boundaries_SHA256": "cd" * 32,
        }
    )
    assert not case_alias_wrong.passed
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(case_alias_wrong)
    correct = serialized_verdict(
        {
            "registry.split_kv.actual_split_boundaries_sha256": good_boundary_hash,
        }
    )
    assert correct.passed, correct.issues
    conflicting_backend_alias = serialized_verdict({"Split.Plan_Backend": "rlkernel.other.v1"})
    assert not conflicting_backend_alias.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(
        conflicting_backend_alias
    ) or q4.OPERATOR_SPLIT_MISMATCH in _codes(conflicting_backend_alias)
    split_mode_alias = serialized_verdict({"Split.Mode": "fixed"})
    assert not split_mode_alias.passed
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(split_mode_alias)

    # Disabled serialized plans also validate a supplied digest against their own
    # structured boundaries (no policy boundary list is present for kind none).
    disabled_plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    disabled_aux = {
        **base.auxiliary_evidence,
        **rb.flatten_provenance(
            {"split_kv": disabled_plan.to_dict()},
            source="registry",
        ),
        "registry.split_kv.actual_split_boundaries": "[[0,8]]",
        "registry.split_kv.actual_split_boundaries_sha256": "ab" * 32,
    }
    disabled_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            key,
            replace(base, split_policy=_disabled_split(), auxiliary_evidence=disabled_aux),
        ),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(disabled_verdict)

    # A disabled serialized plan with an unverifiable boundary digest and no
    # structured boundaries must also fail closed.
    unverifiable_disabled_aux = {
        **base.auxiliary_evidence,
        **rb.flatten_provenance(
            {"split_kv": disabled_plan.to_dict()},
            source="registry",
        ),
    }
    unverifiable_disabled_aux.pop("registry.split_kv.actual_split_boundaries", None)
    unverifiable_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            key,
            replace(
                base,
                split_policy=_disabled_split(),
                auxiliary_evidence=unverifiable_disabled_aux,
            ),
        ),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_BOUNDARIES in _codes(unverifiable_verdict)


def test_review4_p1_2_packed_sequence_backend_alias_matrix(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    conflict = "rlkernel.other.v1"

    def check_both_raise(payload, match="backend|conflict|malformed"):
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )

    sequence_shapes = (
        {"operator": {"actual_backend": conflict}},
        {"operator": {"Actual_Backend": conflict}},
        {"operator": {"ACTUAL_BACKEND": conflict}},
        {"Operator": {"Actual_Backend": conflict}},
        {"operator.actual_backend": conflict},
        {"Operator.Actual_Backend": conflict},
        {"Actual_Backend": conflict},
        {"operator..actual_backend": conflict},
        {".operator.actual_backend": conflict},
        {
            "operator": {
                "actual_backend": base.actual_backend,
                "Actual_Backend": conflict,
            }
        },
        {
            "operator": {"actual_backend": base.actual_backend},
            "operator.actual_backend": conflict,
        },
        {
            "operator": {"actual_backend": base.actual_backend},
            "Actual_Backend": conflict,
        },
    )
    for sequence in sequence_shapes:
        payload = {
            **base_payload,
            "execution": {
                "actual_backend": base.actual_backend,
                "sequences": [sequence],
            },
        }
        check_both_raise(payload)

    # Alias conflict across multiple packed sequences is rejected too.
    multi_sequence = {
        **base_payload,
        "execution": {
            "actual_backend": base.actual_backend,
            "sequences": [
                {"operator": {"actual_backend": conflict}},
                {"operator.actual_backend": conflict},
            ],
        },
    }
    check_both_raise(multi_sequence)

    # Malformed dotted suffixes fail closed.
    malformed = {
        **base_payload,
        "execution": {
            "actual_backend": base.actual_backend,
            "sequences": [{"operator.actual_backend.note": conflict}],
        },
    }
    check_both_raise(malformed, match="malformed|backend")

    # Consistent case/dotted aliases and matching direct aliases remain accepted.
    for sequence in (
        {
            "operator": {
                "actual_backend": base.actual_backend,
                "Actual_Backend": base.actual_backend,
            }
        },
        {"operator.actual_backend": base.actual_backend},
        {"Operator.Actual_Backend": base.actual_backend},
        {
            "operator": {"actual_backend": base.actual_backend},
            "Actually_Unrelated": "x",
        },
    ):
        payload = {
            **base_payload,
            "execution": {
                "actual_backend": base.actual_backend,
                "sequences": [sequence],
            },
        }
        dispatch_record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", dispatch_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", readback_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, verdict.issues


def test_review4_p1_4_aggregate_preserves_aux_policy_failures(fixture_catalog, fixture_prov):
    def aggregate_entries(att_aux):
        att = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:attention",
            auxiliary_evidence=att_aux,
            catalog=fixture_catalog,
        )
        moe = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:moe",
            catalog=fixture_catalog,
        )
        return {
            "hc.combine_norm@phase=decode@callsite=attention": att,
            "hc.combine_norm@phase=decode@callsite=moe": moe,
        }

    failure_cases = (
        ("vllm.reference_only.mode", "true", q4.OPERATOR_POLICY_INVALID),
        ("VLLM.Reference_Only.Mode", "true", q4.OPERATOR_POLICY_INVALID),
        ("vllm.reference_only.phase", "decode", q4.OPERATOR_POLICY_INVALID),
        ("actual_backend.mode", "x", q4.OPERATOR_POLICY_INVALID),
        ("Actual_Backend.Phase", "x", q4.OPERATOR_POLICY_INVALID),
        ("capability.implementation_kind.mode", "x", q4.OPERATOR_POLICY_INVALID),
        (
            "Capability.Implementation_Kind.Phase",
            "x",
            q4.OPERATOR_POLICY_INVALID,
        ),
        ("profile_only.mode", "true", q4.OPERATOR_POLICY_MISMATCH),
    )
    for aux_key, aux_value, expected_code in failure_cases:
        entries = aggregate_entries({aux_key: aux_value})
        operators = dict(fixture_prov.operators)
        operators.pop("hc.combine_norm")
        operators.update(entries)
        raw_verdict = q4.validate_qwen4_runtime_provenance(
            _resign(fixture_prov, operators=operators), allow_metadata_only=True
        )
        assert expected_code in _codes(raw_verdict), (aux_key, raw_verdict.issues)
        with pytest.raises(ValueError, match="strict entry invariants"):
            q4.aggregate_role_readbacks("hc.combine_norm", entries, observed_phases=("decode",))

    # Case-normalized selector-dependent metadata remains aggregatable/droppable.
    att = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:attention",
        auxiliary_evidence={
            "vime.request.Mode": "rollout_a",
            "vime.contract.split_kv.mode": "split_a",
        },
        catalog=fixture_catalog,
    )
    moe = _entry(
        "hc.combine_norm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        callsite_scope="callsite:moe",
        auxiliary_evidence={
            "Vime.Request.Mode": "rollout_b",
            "vime.contract.split_kv.mode": "split_b",
        },
        catalog=fixture_catalog,
    )
    entries = {
        "hc.combine_norm@phase=decode@callsite=attention": att,
        "hc.combine_norm@phase=decode@callsite=moe": moe,
    }
    operators = dict(fixture_prov.operators)
    operators.pop("hc.combine_norm")
    operators.update(entries)
    raw_verdict = q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=operators), allow_metadata_only=True
    )
    assert raw_verdict.passed, raw_verdict.issues
    aggregate = q4.aggregate_role_readbacks("hc.combine_norm", entries, observed_phases=("decode",))
    assert all(
        not rb.is_selector_dependent_aux_key(key) or key not in aggregate.auxiliary_evidence
        for key in (
            "vime.request.Mode",
            "Vime.Request.Mode",
            "vime.contract.split_kv.mode",
        )
    )


def test_review4_p2_case_insensitive_phase_selector_and_aggregation(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    marker_shapes = (
        {"attention_phase": "decode"},
        {"Attention_Phase": "decode"},
        {"ATTENTION_PHASE": "decode"},
        {"execution": {"Attention_Phase": "decode"}},
        {"dispatch.Attention_Phase": "decode"},
        {
            "Attention_Phase": "decode",
            "execution": {
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "Attention_Phase": "decode",
                        }
                    }
                ]
            },
        },
    )
    for marker in marker_shapes:
        payload = {**base_payload, **marker}
        record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        assert record.operator_key == "gemm@phase=decode"
        raw_record_operators = dict(fixture_prov.operators)
        raw_record_operators.pop("gemm")
        raw_record_operators[record.operator_key] = record.entry
        raw_verdict = q4.validate_qwen4_runtime_provenance(
            _resign(fixture_prov, operators=raw_record_operators),
            allow_metadata_only=True,
        )
        assert raw_verdict.passed, (marker, raw_verdict.issues)
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {record.operator_key: record.entry}, observed_phases=("decode",)
        )
        assert not any(
            rb.is_selector_dependent_aux_key(key) for key in aggregate.auxiliary_evidence
        )
        aggregate_operators = dict(fixture_prov.operators)
        aggregate_operators["gemm"] = aggregate
        aggregate_verdict = q4.validate_qwen4_runtime_provenance(
            _resign(fixture_prov, operators=aggregate_operators),
            allow_metadata_only=True,
        )
        assert aggregate_verdict.passed, (marker, aggregate_verdict.issues)

    # OperatorReadback case-alias phase markers follow the same raw/aggregate rule.
    readback_phase = SimpleNamespace(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=base.actual_backend,
        call_count=1,
        execution_mode="eager",
        provenance={
            "platform": "cuda",
            "actual_backend": base.actual_backend,
            "fallback": False,
            "Attention_Phase": "decode",
        },
    )
    readback_record = q4.operator_backend_from_operator_readback(
        readback_phase,
        role="gemm",
        layer_scope="all_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )
    raw_operators = dict(fixture_prov.operators)
    raw_operators.pop("gemm")
    raw_operators[readback_record.operator_key] = readback_record.entry
    assert q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=raw_operators), allow_metadata_only=True
    ).passed
    readback_aggregate = q4.aggregate_role_readbacks(
        "gemm",
        {readback_record.operator_key: readback_record.entry},
        observed_phases=("decode",),
    )
    assert not any(
        rb.is_selector_dependent_aux_key(key) for key in readback_aggregate.auxiliary_evidence
    )
    aggregate_operators = dict(fixture_prov.operators)
    aggregate_operators["gemm"] = readback_aggregate
    assert q4.validate_qwen4_runtime_provenance(
        _resign(fixture_prov, operators=aggregate_operators),
        allow_metadata_only=True,
    ).passed


def test_review4_round1_source_field_alias_cross_checks(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    alias_conflicts = (
        {"Accumulator_Dtype": "float16"},
        {"execution.operator.accumulator_dtype": "float16"},
        {"Execution": {"Operator": {"Accumulator_Dtype": "float16"}}},
        {"contract": {"Reduction": {"Acc_Dtype": "float16"}}},
        {"split_kv_accum_dtype": "float16"},
        {"Kernel_ID": "kernel.other.v1"},
        {"execution.operator.kernel_id": "kernel.other.v1"},
        {"Execution": {"Operator": {"Schedule_ID": "schedule.other.v1"}}},
        {"Requested_Backend": "rl_kernel"},
        {"execution.operator.requested_backend": "rl_kernel"},
        {"execution": {"Platform": "rocm"}},
        {"Execution": {"Platform": "rocm"}},
        {
            "execution": {
                "operator": {"core_actual_backends": [base.actual_backend]},
                "Operator": {"Core_Actual_Backends": ["rlkernel.other.v1"]},
            }
        },
    )
    for extra in alias_conflicts:
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )

    # Matching case/dotted/nested aliases remain accepted and cross-checked.
    consistent_payload = {
        **base_payload,
        "Accumulator_Dtype": "FLOAT32",
        "Kernel_ID": base.kernel_id,
        "Schedule_ID": base.schedule_id,
        "Requested_Backend": "auto",
        "Execution": {
            "Operator": {
                "Accumulator_Dtype": "fp32",
                "Kernel_ID": base.kernel_id,
                "Schedule_ID": base.schedule_id,
                "Requested_Backend": "auto",
            },
            "Platform": "cuda",
        },
        "Contract": {"Reduction": {"Acc_Dtype": "fp32"}},
    }
    dispatch_record = q4.operator_backend_from_dispatch_provenance(
        consistent_payload, **dispatch_kwargs
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", dispatch_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues
    readback_record = q4.operator_backend_from_operator_readback(
        make_readback({k: v for k, v in consistent_payload.items() if k != "requested_backend"}),
        **{**readback_kwargs, "requested_backend": "auto"},
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", readback_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Case-alias route targets are recorded and then rejected by strict route rules.
    target_record = q4.operator_backend_from_dispatch_provenance(
        {**base_payload, "Target": "rollout"}, **dispatch_kwargs
    )
    assert target_record.entry.auxiliary_evidence["dispatch.target"] == "rollout"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", target_record.entry),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_ROUTE_MISMATCH in _codes(verdict)


def test_review4_round1_aux_alias_lookups_and_malformed_paths(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]

    split_mode_aux = {**base.auxiliary_evidence, "Split.Mode": "fixed"}
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=split_mode_aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict)

    split_backend_aux = {
        **base.auxiliary_evidence,
        "Split.Plan_Backend": "rlkernel.other.v1",
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=split_backend_aux)),
        allow_metadata_only=True,
    )
    assert not verdict.passed

    logp_key = "logp"
    logp_base = fixture_prov.operators[logp_key]
    canonical_fused = logp_base.auxiliary_evidence["logp.fused_lm_head"]
    conflicting_fused = "true" if canonical_fused == "false" else "false"
    logp_conflict_aux = {
        **logp_base.auxiliary_evidence,
        "Logp.Fused_LM_Head": conflicting_fused,
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            logp_key,
            replace(logp_base, auxiliary_evidence=logp_conflict_aux),
        ),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(verdict)

    logp_alias_aux = {
        key: value
        for key, value in logp_base.auxiliary_evidence.items()
        if key != "logp.fused_lm_head"
    }
    logp_alias_aux["Logp.Fused_LM_Head"] = canonical_fused
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(
            fixture_prov,
            logp_key,
            replace(logp_base, auxiliary_evidence=logp_alias_aux),
        ),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    for aux_key, aux_value, expected_code in (
        ("QSA.Readback_Domain", "standard_softmax", q4.OPERATOR_POLICY_INVALID),
        ("Attention.Readback_Domain", "x", q4.OPERATOR_DOMAIN_MISMATCH),
        ("Operator_Readback.Implementation", "production", q4.OPERATOR_ROUTE_MISMATCH),
        ("Operator_Readback.Platform_Source", "bogus", q4.OPERATOR_PLATFORM_MISMATCH),
        ("operator..actual_backend", qsa_base.actual_backend, q4.OPERATOR_POLICY_INVALID),
        ("actual..backend_id", qsa_base.actual_backend, q4.OPERATOR_POLICY_INVALID),
        ("dispatch..attention_phase", "prefill", q4.OPERATOR_POLICY_INVALID),
    ):
        aux = {**qsa_base.auxiliary_evidence, aux_key: aux_value}
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, qsa_key, replace(qsa_base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert expected_code in _codes(verdict), (aux_key, verdict.issues)

    # Case-alias required QSA evidence satisfies normalized lookups.
    qsa_alias_aux = {
        key: value
        for key, value in qsa_base.auxiliary_evidence.items()
        if key != "qsa.readback_domain"
    }
    qsa_alias_aux["QSA.Readback_Domain"] = "qwen4_qsa"
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, qsa_key, replace(qsa_base, auxiliary_evidence=qsa_alias_aux)),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues


def test_review4_round1_aggregate_malformed_and_alias_preservation(fixture_catalog, fixture_prov):
    def aggregate_entries(att_aux, moe_aux):
        att = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:attention",
            auxiliary_evidence=att_aux,
            catalog=fixture_catalog,
        )
        moe = _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:moe",
            auxiliary_evidence=moe_aux,
            catalog=fixture_catalog,
        )
        return {
            "hc.combine_norm@phase=decode@callsite=attention": att,
            "hc.combine_norm@phase=decode@callsite=moe": moe,
        }

    malformed_entries = aggregate_entries({"operator..actual_backend": "rlkernel.other.v1"}, {})
    with pytest.raises(ValueError, match="strict entry invariants"):
        q4.aggregate_role_readbacks(
            "hc.combine_norm", malformed_entries, observed_phases=("decode",)
        )
    for att_aux, moe_aux in (
        ({"vime.request.mode": "a"}, {"Vime.Request.Mode": "b"}),
        ({"vime.request.mode": "a"}, {"vime.request.Mode": "b"}),
    ):
        entries = aggregate_entries(att_aux, moe_aux)
        aggregate = q4.aggregate_role_readbacks(
            "hc.combine_norm", entries, observed_phases=("decode",)
        )
        assert "vime.request.mode" not in aggregate.auxiliary_evidence
        assert "Vime.Request.Mode" not in aggregate.auxiliary_evidence
        assert "vime.request.Mode" not in aggregate.auxiliary_evidence


def test_review4_round2_backend_domain_core_whitespace_and_pcp_aliases(
    fixture_catalog, fixture_prov
):
    base = fixture_prov.operators["gemm"]
    base_payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov, backend_id=None):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend if backend_id is None else backend_id,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def both_raise(payload, match, *, dk=None, rk=None):
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_dispatch_provenance(
                payload, **{**dispatch_kwargs, **(dk or {})}
            )
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **{**readback_kwargs, **(rk or {})},
            )

    # Malformed dotted-suffix backend evidence paths fail closed in adapters/strict.
    for extra in (
        {"execution": {"operator": {"backend_id.note": "torch.reference"}}},
        {"meta": {"operator.actual_backend.note": "torch.reference"}},
        {"execution": {"operator": {"implementation_reference.note": "torch.reference"}}},
        {"execution": {"operator": {"concrete_implementation.note": "torch.reference"}}},
    ):
        both_raise({**base_payload, **extra}, "malformed|backend")
    for aux_key in (
        "vllm.execution.operator.backend_id.note",
        "vllm.execution.operator.implementation_reference.note",
        "vllm.core_actual_backends.note",
    ):
        aux = {**base.auxiliary_evidence, aux_key: "torch.reference"}
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
            allow_metadata_only=True,
        )
        assert q4.OPERATOR_POLICY_INVALID in _codes(verdict), (aux_key, verdict.issues)

    # Case/dotted/nested standard-attention indicators cannot be relabelled as QSA.
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    qsa_dk = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
    )
    qsa_rk = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=qsa_base.actual_backend,
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
    )
    for extra in (
        {"Attention_Backend": "flashinfer"},
        {"Framework_Layout": "vllm_paged_kv"},
        {"Semantic_Op": "attention"},
        {"Semantic.Op": "attention"},
        {"execution": {"Framework_Layout": "vllm_paged_kv"}},
        {"semantic": {"operator": "standard_softmax_attention"}},
    ):
        both_raise(
            {**qsa_payload, **extra},
            "standard-softmax",
            dk=qsa_dk,
            rk=qsa_rk,
        )

    # core_actual_backends conflicts across sequence/outer/nested occurrences fail closed.
    for extra in (
        {
            "execution": {
                "actual_backend": base.actual_backend,
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "core_actual_backends": [base.actual_backend],
                        }
                    },
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "core_actual_backends": ["rlkernel.other.v1"],
                        }
                    },
                ],
            }
        },
        {
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core_actual_backends": [base.actual_backend]},
                "sequences": [
                    {
                        "operator": {
                            "actual_backend": base.actual_backend,
                            "core_actual_backends": ["rlkernel.other.v1"],
                        }
                    }
                ],
            }
        },
        {
            "operator": {"core_actual_backends": [base.actual_backend]},
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core_actual_backends": ["rlkernel.other.v1"]},
            },
        },
        {
            "meta": {"deep": {"core_actual_backends": [base.actual_backend]}},
            "execution": {
                "actual_backend": base.actual_backend,
                "operator": {"core_actual_backends": ["rlkernel.other.v1"]},
            },
        },
    ):
        both_raise({**base_payload, **extra}, "core_actual_backends")

    aux = {
        **base.auxiliary_evidence,
        "vllm.execution.operator.core_actual_backends": f'["{base.actual_backend}"]',
        "vime.execution.sequences.core_actual_backends": '["rlkernel.other.v1"]',
    }
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", replace(base, auxiliary_evidence=aux)),
        allow_metadata_only=True,
    )
    assert q4.OPERATOR_POLICY_MISMATCH in _codes(verdict)

    # Leading/trailing whitespace keys are normalized consistently instead of
    # producing invalid flattened auxiliary keys.
    spaced_payload = {
        " requested_backend ": "auto",
        " actual_backend ": base.actual_backend,
        " platform ": "cuda",
        "fallback": False,
        " capability ": {
            " backend_id ": base.actual_backend,
            " implementation_kind ": "production",
        },
        " contract ": {},
    }
    dispatch_record = q4.operator_backend_from_dispatch_provenance(
        spaced_payload, **dispatch_kwargs
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", dispatch_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues
    readback_record = q4.operator_backend_from_operator_readback(
        make_readback(
            {k: v for k, v in spaced_payload.items() if k.strip() != "requested_backend"}
        ),
        **readback_kwargs,
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", readback_record.entry),
        allow_metadata_only=True,
    )
    assert verdict.passed, verdict.issues

    # Malformed split suffix keys fail closed even when their values are None.
    for extra in (
        {"actual_split_boundaries_sha256.note": None},
        {"split_kv_accum_dtype.note": None},
        {"meta": {"actual_split_kv_plans_sha256.note": None}},
    ):
        both_raise({**base_payload, **extra}, "split|digest")

    # PCP metadata extraction accepts case/dotted aliases.
    pcp_payload = {
        "Attention_Phase": "decode",
        "Framework_Layout": "vllm_pcp_interleaved_kv",
        "Execution": {
            "CP_World_Size": 2,
            "CP_Rank": 1,
            "KV_Storage": "token_sharded",
            "Attention_Queries": "disjoint_cp_partitions",
            "Attention_Merge": "rank_ordered_output_gather_no_reduction",
        },
    }
    pcp_aux = q4._extract_phase_attestation(pcp_payload, phase_scope="phase:decode")
    assert pcp_aux["dispatch.pcp_cp_world_size"] == "2"
    assert pcp_aux["dispatch.pcp_cp_rank"] == "1"
    dotted_pcp = {
        "Attention_Phase": "decode",
        "Framework_Layout": "vllm_pcp_interleaved_kv",
        "Execution.CP_World_Size": 2,
        "Execution.CP_Rank": 1,
        "Execution.KV_Storage": "token_sharded",
        "Execution.Attention_Queries": "disjoint_cp_partitions",
        "Execution.Attention_Merge": "rank_ordered_output_gather_no_reduction",
    }
    assert (
        q4._extract_phase_attestation(dotted_pcp, phase_scope="phase:decode")[
            "dispatch.pcp_cp_rank"
        ]
        == "1"
    )

    # Source inference accepts normalized case aliases.
    infer_payload = {
        "Capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "Contract": {},
        "Actual_Backend": base.actual_backend,
        "Requested_Backend": "auto",
        "Platform": "cuda",
        "fallback": False,
    }
    infer_kwargs = {k: v for k, v in dispatch_kwargs.items() if k != "provenance_source"}
    infer_record = q4.operator_backend_from_dispatch_provenance(infer_payload, **infer_kwargs)
    assert infer_record.entry.actual_backend == base.actual_backend


def _review5_gemm_bundle(fixture_prov):
    base = fixture_prov.operators["gemm"]
    payload = {
        "requested_backend": base.actual_backend,
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    return base, payload, dispatch_kwargs, readback_kwargs, make_readback


def test_review5_p1_1_evidence_parity_raw_aux_serialized_aggregate(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    def dispatch_aux(extra):
        return q4.operator_backend_from_dispatch_provenance(
            base_payload, **{**dispatch_kwargs, "auxiliary_evidence": extra}
        )

    def readback_aux(extra):
        return q4.operator_backend_from_operator_readback(
            make_readback(readback_payload),
            **{**readback_kwargs, "auxiliary_evidence": extra},
        )

    def strict_for(entry):
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
        )

    def issue_codes(verdict):
        return sorted({issue.code for issue in verdict.issues})

    aux_cases = (
        (
            "vllm.execution.operator.accumulator_dtype",
            "float16",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
            "float32",
        ),
        (
            "vllm.execution.operator.accumulator_dtype",
            "fp16",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
            "FLOAT32",
        ),
        (
            "vllm.execution.operator.implementation_reference",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
            "rlkernel.qwen4.gemm.impl.v1",
        ),
        (
            "vllm.execution.operator.concrete_implementation",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
            "rlkernel.qwen4.gemm.concrete.v1",
        ),
        (
            "vllm.execution.operator.factory_reference",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
            "rlkernel.qwen4.gemm.factory.v1",
        ),
        (
            "vllm.execution.operator.concrete_backend",
            "torch.reference",
            q4.OPERATOR_REFERENCE_ONLY,
            "rlkernel.qwen4.gemm.concrete_backend.v1",
        ),
        (
            "vllm.execution.operator.kernel_id",
            "kernel.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.kernel_id,
        ),
        (
            "vllm.execution.operator.schedule_id",
            "schedule.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.schedule_id,
        ),
        (
            "vllm.execution.operator.requested_backend",
            "rl_kernel",
            q4.OPERATOR_POLICY_MISMATCH,
            base.requested_backend,
        ),
        (
            "vllm.execution.sequences.0.actual_backend",
            "rlkernel.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.actual_backend,
        ),
    )
    for aux_key, bad_value, expected_code, good_value in aux_cases:
        bad_entry = replace(
            base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: bad_value}
        )
        verdict = strict_for(bad_entry)
        assert not verdict.passed
        assert expected_code in issue_codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert not serialized_verdict.passed
        assert expected_code in issue_codes(serialized_verdict)
        for candidate in (
            dispatch_aux({aux_key: bad_value}).entry,
            readback_aux({aux_key: bad_value}).entry,
        ):
            candidate_verdict = strict_for(candidate)
            assert not candidate_verdict.passed, (aux_key, candidate_verdict.issues)
            assert expected_code in issue_codes(candidate_verdict)
            with pytest.raises(ValueError, match=expected_code):
                q4.aggregate_role_readbacks(
                    "gemm", {"gemm": candidate}, observed_phases=("decode",)
                )
        with pytest.raises(ValueError, match=expected_code):
            q4.aggregate_role_readbacks("gemm", {"gemm": bad_entry}, observed_phases=("decode",))

        good_entry = replace(
            base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: good_value}
        )
        good_verdict = strict_for(good_entry)
        assert good_verdict.passed, (aux_key, good_verdict.issues)
        good_serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", good_entry).to_json()
        )
        good_serialized_verdict = q4.validate_qwen4_runtime_provenance(
            good_serialized, allow_metadata_only=True
        )
        assert good_serialized_verdict.passed, good_serialized_verdict.issues
        for candidate in (
            dispatch_aux({aux_key: good_value}).entry,
            readback_aux({aux_key: good_value}).entry,
        ):
            candidate_verdict = strict_for(candidate)
            assert candidate_verdict.passed, (aux_key, candidate_verdict.issues)
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {"gemm": good_entry}, observed_phases=("decode",)
        )
        assert strict_for(aggregate).passed

    # Raw provenance equivalents fail closed/admit at both adapters consistently.
    raw_bad = (
        {"execution": {"operator": {"accumulator_dtype": "float16"}}},
        {"execution": {"operator": {"implementation_reference": "torch.reference"}}},
        {"execution": {"operator": {"kernel_id": "kernel.other.v1"}}},
        {"execution": {"operator": {"schedule_id": "schedule.other.v1"}}},
        {"execution": {"operator": {"requested_backend": "rl_kernel"}}},
        {"execution": {"sequences": [{"actual_backend": "rlkernel.other.v1"}]}},
    )
    for extra in raw_bad:
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
    raw_good = {
        "execution": {
            "operator": {
                "accumulator_dtype": "FLOAT32",
                "implementation_reference": "rlkernel.qwen4.gemm.impl.v1",
                "kernel_id": base.kernel_id,
                "schedule_id": base.schedule_id,
                "requested_backend": base.actual_backend,
            },
            "sequences": [{"actual_backend": base.actual_backend}],
        }
    }
    good_payload = {**base_payload, **raw_good}
    for candidate in (
        q4.operator_backend_from_dispatch_provenance(good_payload, **dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in good_payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        ),
    ):
        verdict = strict_for(candidate.entry)
        assert verdict.passed, verdict.issues


def test_review5_p1_2_scalar_backend_alias_order_deterministic(fixture_prov):
    base = fixture_prov.operators["gemm"]
    dispatch_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
    )
    readback_kwargs = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=base.actual_backend,
        production_ready=True,
        reference_only=False,
    )

    def make_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def make_payload(execution_items):
        return {
            "requested_backend": base.actual_backend,
            "platform": "cuda",
            "fallback": False,
            "capability": {"implementation_kind": "production"},
            "execution": dict(execution_items),
        }

    conflicting_items = (
        ("operator", base.actual_backend),
        ("Operator", "torch.reference"),
        ("meta", {"note": 1}),
    )
    for order in itertools.permutations(conflicting_items):
        payload = make_payload(order)
        with pytest.raises(ValueError, match="conflicting scalar actual backend"):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        readback_payload = {k: v for k, v in payload.items() if k != "requested_backend"}
        with pytest.raises(ValueError, match="conflicting scalar actual backend"):
            q4.operator_backend_from_operator_readback(
                make_readback(readback_payload), **readback_kwargs
            )

    matching_items = (
        ("operator", base.actual_backend),
        ("Operator", base.actual_backend),
        ("meta", {"note": 1}),
    )
    for order in itertools.permutations(matching_items):
        payload = make_payload(order)
        dispatch_record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        assert dispatch_record.entry.actual_backend == base.actual_backend
        assert (
            dispatch_record.entry.auxiliary_evidence["dispatch.actual_backend_source"]
            == "execution.operator"
        )
        readback_payload = {k: v for k, v in payload.items() if k != "requested_backend"}
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback(readback_payload), **readback_kwargs
        )
        assert readback_record.entry.actual_backend == base.actual_backend


def test_review5_p1_3_qsa_descriptor_and_merged_aux_domain(fixture_catalog, fixture_prov):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_dispatch_kwargs = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        provenance_source="megatron",
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )
    qsa_readback_kwargs = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        requested_backend=qsa_base.actual_backend,
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def qsa_readback_payload(payload):
        return {k: v for k, v in payload.items() if k != "requested_backend"}

    def both_qsa_raise(payload, match):
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_dispatch_provenance(payload, **qsa_dispatch_kwargs)
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_readback_payload(payload)), **qsa_readback_kwargs
            )

    non_qsa_sequence = {"operator": {"semantic_op": "attention"}}
    qsa_sequence = {"operator": {"backend_id": "qwen4.qsa.attention"}}
    mixed_payloads = (
        {"execution": {"sequences": [non_qsa_sequence]}},
        {"execution": {"sequences": [non_qsa_sequence, qsa_sequence]}},
        {"execution": {"sequences": [qsa_sequence, non_qsa_sequence]}},
        {
            "execution": {
                "sequences": [
                    {"operator": {"semantic_op": "attention", "backend_id": "qwen4.qsa.attention"}},
                    non_qsa_sequence,
                ]
            }
        },
    )
    for extra in mixed_payloads:
        payload = {**qsa_payload, **extra}
        assert q4._detect_standard_attention(payload)
        both_qsa_raise(payload, "standard-softmax")
    assert q4._detect_standard_attention(
        {
            "execution.sequences.0.operator.semantic_op": "attention",
            "execution.sequences.1.operator.backend_id": "qwen4.qsa.attention",
        }
    )
    assert not q4._detect_standard_attention(
        {
            "semantic.op": "attention",
            "semantic.backend_id": "qwen4.qsa.attention",
        }
    )
    assert q4._detect_standard_attention(
        {"semantic_op": "attention", "capability": {"backend_id": "qwen4.qsa.attention"}}
    )

    qsa_descriptor = {
        "semantic_instance": {
            "backend_id": "qwen4.qsa.attention",
            "semantic_op": "attention",
            "implementation_reference": "qwen4.qsa.attention.op",
        }
    }
    descriptor_payload = {**qsa_payload, **qsa_descriptor}
    for record in (
        q4.operator_backend_from_dispatch_provenance(descriptor_payload, **qsa_dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_qsa_readback(qsa_readback_payload(descriptor_payload)),
            **qsa_readback_kwargs,
        ),
    ):
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, qsa_key, record.entry), allow_metadata_only=True
        )
        assert verdict.passed, verdict.issues

    # Standard-attention indicators carried by merged auxiliary evidence must be
    # rejected on strict, serialized, adapter, and aggregate paths alike.
    standard_aux_cases = (
        ("vllm.execution.operator.attention_backend", "flashinfer"),
        (
            "vllm.execution.operator.attention_backend",
            "single_batch_fa4_kernel_sm100_no_splitkv",
        ),
        ("vllm.Framework_Layout", "vllm_paged_kv"),
        ("vllm.semantic_operator", "standard_softmax_attention"),
        ("vllm.execution.operator.semantic_op", "attention"),
        ("vllm.execution.sequences.0.semantic_op", "attention"),
    )
    for aux_key, aux_value in standard_aux_cases:
        aux = {**qsa_base.auxiliary_evidence, aux_key: aux_value}
        bad_entry = replace(qsa_base, auxiliary_evidence=aux)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, qsa_key, bad_entry), allow_metadata_only=True
        )
        assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(verdict), (aux_key, verdict.issues)
        assert not verdict.passed
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(serialized_verdict)
        with pytest.raises(ValueError, match="standard-softmax"):
            q4.operator_backend_from_dispatch_provenance(
                qsa_payload,
                **{
                    **qsa_dispatch_kwargs,
                    "auxiliary_evidence": {**required_aux, aux_key: aux_value},
                },
            )
        with pytest.raises(ValueError, match="standard-softmax"):
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_readback_payload(qsa_payload)),
                **{
                    **qsa_readback_kwargs,
                    "auxiliary_evidence": {**required_aux, aux_key: aux_value},
                },
            )
        qnorm = fixture_prov.operators["qsa.qk_norm"]
        qnorm_bad = replace(
            qnorm, auxiliary_evidence={**qnorm.auxiliary_evidence, aux_key: aux_value}
        )
        qnorm_verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "qsa.qk_norm", qnorm_bad), allow_metadata_only=True
        )
        assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(qnorm_verdict)
        with pytest.raises(ValueError, match="OPERATOR_DOMAIN_MISMATCH"):
            q4.aggregate_role_readbacks(
                "qsa.qk_norm", {"qsa.qk_norm": qnorm_bad}, observed_phases=("decode",)
            )

    # A QSA-prefixed descriptor in merged auxiliary evidence still exempts its
    # own semantic_op=attention.
    qsa_aux_descriptor = {
        "vllm.semantic_instance.backend_id": "qwen4.qsa.attention",
        "vllm.semantic_instance.semantic_op": "attention",
    }
    for record in (
        q4.operator_backend_from_dispatch_provenance(
            qsa_payload,
            **{
                **qsa_dispatch_kwargs,
                "auxiliary_evidence": {**required_aux, **qsa_aux_descriptor},
            },
        ),
        q4.operator_backend_from_operator_readback(
            make_qsa_readback(qsa_readback_payload(qsa_payload)),
            **{
                **qsa_readback_kwargs,
                "auxiliary_evidence": {**required_aux, **qsa_aux_descriptor},
            },
        ),
    ):
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, qsa_key, record.entry), allow_metadata_only=True
        )
        assert verdict.passed, verdict.issues


def test_review5_p2_split_dtype_and_topology_space_equivalence(fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    def both_records(payload, *, dk=None, rk=None):
        dispatch_record = q4.operator_backend_from_dispatch_provenance(
            payload, **{**dispatch_kwargs, **(dk or {})}
        )
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **{**readback_kwargs, **(rk or {})},
        )
        return dispatch_record, readback_record

    plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    assert plan.to_dict()["split_kv_accum_dtype"] == "fp32"
    plan_float32 = {**plan.to_dict(), "split_kv_accum_dtype": "float32"}
    for plan_entry in (plan.to_dict(), plan_float32):
        base_split_payload = {**base_payload, "actual_split_kv_plans": [plan_entry]}
        for extra in (
            {"split_kv": {"split_kv_accum_dtype": "float32"}},
            {"split_kv.split_kv_accum_dtype": "float32"},
            {"split_kv": {"split_kv_accum_dtype": "fp32"}},
            {"Split_KV.Split_KV_Accum_Dtype": "FLOAT32"},
            {"split_kv": {"Split_KV_Accum_Dtype": "float32"}},
        ):
            payload = {**base_split_payload, **extra}
            for record in both_records(payload):
                assert record.operator_key == "gemm"
                verdict = q4.validate_qwen4_runtime_provenance(
                    _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
                )
                assert verdict.passed, verdict.issues
        conflict_payload = {
            **base_split_payload,
            "split_kv.split_kv_accum_dtype": "float16",
        }
        with pytest.raises(ValueError, match="split|dtype|float32"):
            q4.operator_backend_from_dispatch_provenance(conflict_payload, **dispatch_kwargs)
        with pytest.raises(ValueError, match="split|dtype|float32"):
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {k: v for k, v in conflict_payload.items() if k != "requested_backend"}
                ),
                **readback_kwargs,
            )

    # Topology keys with surrounding whitespace are normalized when lifted into aux.
    spaced_cases = (
        {"topology": {" TP_World_Size ": 1}},
        {"execution": {" TP_World_Size ": 1}},
        {" TP_World_Size ": 1},
        {"execution": {"operator": {"core": {" TP_World_Size ": 1}}}},
    )
    for extra in spaced_cases:
        payload = {**base_payload, **extra}
        for record in both_records(payload):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
            )
            assert verdict.passed, (extra, verdict.issues)
            aux = record.entry.auxiliary_evidence
            assert all(segment == segment.strip() for key in aux for segment in key.split("."))
            matching = [key for key in aux if rb.normalize_field_key(key).endswith("tp_world_size")]
            assert matching, (extra, aux)
            assert all(aux[key] == "1" for key in matching)
    for extra in (
        {"execution": {" TP_World_Size ": 4}},
        {" TP_World_Size ": 4},
    ):
        payload = {**base_payload, **extra}
        for record in both_records(payload):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
            )
            assert q4.TOPOLOGY_MEMBERSHIP in _codes(verdict), (extra, verdict.issues)
            assert not verdict.passed


def test_review5_field_insertion_order_invariance(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    # Top-level payload key insertion order must not change the verdict.
    scalar_positive = (
        ("operator", base.actual_backend),
        ("Operator", base.actual_backend),
    )
    top_items = (
        ("requested_backend", base.actual_backend),
        ("platform", "cuda"),
        ("fallback", False),
        ("execution", dict(scalar_positive)),
    )
    for order in itertools.permutations(top_items):
        payload = dict(order)
        dispatch_record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", dispatch_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, (order, verdict.issues)
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **{**readback_kwargs, "requested_backend": base.actual_backend},
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", readback_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, (order, verdict.issues)

    # Nested raw mapping key insertion order permutation.
    raw_operator_items = (
        ("accumulator_dtype", "float32"),
        ("implementation_reference", "rlkernel.qwen4.gemm.impl.v1"),
        ("kernel_id", base.kernel_id),
        ("schedule_id", base.schedule_id),
    )
    expected_issue_signature = None
    for order in itertools.permutations(raw_operator_items):
        payload = {
            **base_payload,
            "execution": {"operator": dict(order)},
        }
        dispatch_record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", dispatch_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, (order, verdict.issues)
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", readback_record.entry),
            allow_metadata_only=True,
        )
        assert verdict.passed, (order, verdict.issues)
        bad_payload = {
            **base_payload,
            "execution": {
                "operator": {
                    **dict(order),
                    "kernel_id": "kernel.other.v1",
                }
            },
        }
        try:
            q4.operator_backend_from_dispatch_provenance(bad_payload, **dispatch_kwargs)
            raise AssertionError("expected ValueError")
        except ValueError:
            expected_issue_signature = expected_issue_signature or "raise"
        assert expected_issue_signature == "raise"

    # Auxiliary evidence insertion order permutation keeps strict issue sets stable.
    bad_aux_items = (
        ("vllm.execution.operator.kernel_id", "kernel.other.v1"),
        ("vllm.execution.operator.accumulator_dtype", "float16"),
        ("vllm.execution.operator.implementation_reference", "torch.reference"),
    )
    good_aux_items = (
        ("vllm.execution.operator.kernel_id", base.kernel_id),
        ("vllm.execution.operator.accumulator_dtype", "float32"),
        ("vllm.execution.operator.implementation_reference", "rlkernel.qwen4.gemm.impl.v1"),
    )
    expected_bad_issues = None
    for order in itertools.permutations(bad_aux_items):
        aux = dict(order)
        dispatch_record = q4.operator_backend_from_dispatch_provenance(
            base_payload, **{**dispatch_kwargs, "auxiliary_evidence": aux}
        )
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback(readback_payload),
            **{**readback_kwargs, "auxiliary_evidence": aux},
        )
        for record in (dispatch_record, readback_record):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
            )
            signature = tuple(sorted((issue.code, issue.path) for issue in verdict.issues))
            assert not verdict.passed
            if expected_bad_issues is None:
                expected_bad_issues = signature
            assert signature == expected_bad_issues
    for order in itertools.permutations(good_aux_items):
        aux = dict(order)
        dispatch_record = q4.operator_backend_from_dispatch_provenance(
            base_payload, **{**dispatch_kwargs, "auxiliary_evidence": aux}
        )
        readback_record = q4.operator_backend_from_operator_readback(
            make_readback(readback_payload),
            **{**readback_kwargs, "auxiliary_evidence": aux},
        )
        for record in (dispatch_record, readback_record):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
            )
            assert verdict.passed, (order, verdict.issues)


def test_review5_round1_scope_hashed_and_provider_parity(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    def strict_for(entry):
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
        )

    # Provider-scoped nested fields outside documented raw scopes remain ignored
    # consistently by raw adapters and strict auxiliary validation.
    provider_payload = {
        **base_payload,
        "requested_backend": "auto",
        "provider": {
            "requested_backend": base.actual_backend,
            "actual_backend": base.actual_backend,
            "strict_core_id": "core.other.v1",
            "strict_schedule": "schedule.other.v1",
            "accum_dtype": "float16",
            "details": {"accumulator_dtype": "float16"},
        },
    }
    for candidate in (
        q4.operator_backend_from_dispatch_provenance(provider_payload, **dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in provider_payload.items() if k != "requested_backend"}),
            **{**readback_kwargs, "requested_backend": "auto"},
        ),
    ):
        verdict = strict_for(candidate.entry)
        assert verdict.passed, verdict.issues

    # Hashed/opaque subtrees are cross-checked before flattening hashes them.
    raw_hashed_bad = (
        {"semantic_instance": {"kernel_id": "kernel.other.v1"}},
        {"semantic_instance": {"schedule_id": "schedule.other.v1"}},
        {"semantic_instance": {"accum_dtype": "float16"}},
        {"semantic_instance": {"requested_backend": "rl_kernel"}},
        {"execution": {"operator": {"details": {"accumulator_dtype": "float16"}}}},
        {"deterministic_projection": {"requested_backend": "rl_kernel"}},
    )
    for extra in raw_hashed_bad:
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
    raw_hashed_good = (
        {
            "semantic_instance": {
                "kernel_id": base.kernel_id,
                "schedule_id": base.schedule_id,
                "accumulator_dtype": "float32",
                "requested_backend": base.actual_backend,
            }
        },
        {"execution": {"operator": {"details": {"accumulator_dtype": "float32"}}}},
        {"deterministic_projection": {"requested_backend": base.actual_backend}},
    )
    for extra in raw_hashed_good:
        payload = {**base_payload, **extra}
        for candidate in (
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            ),
        ):
            verdict = strict_for(candidate.entry)
            assert verdict.passed, verdict.issues

    aux_scoped_cases = (
        (
            "vllm.semantic_instance.kernel_id",
            "kernel.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.kernel_id,
        ),
        (
            "vllm.semantic_instance.schedule_id",
            "schedule.other.v1",
            q4.OPERATOR_POLICY_MISMATCH,
            base.schedule_id,
        ),
        (
            "vllm.semantic_instance.accum_dtype",
            "float16",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
            "float32",
        ),
        (
            "vllm.semantic_instance.requested_backend",
            "rl_kernel",
            q4.OPERATOR_POLICY_MISMATCH,
            base.requested_backend,
        ),
        (
            "vllm.execution.operator.details.accumulator_dtype",
            "float16",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
            "float32",
        ),
        (
            "vllm.deterministic_projection.requested_backend",
            "rl_kernel",
            q4.OPERATOR_POLICY_MISMATCH,
            base.requested_backend,
        ),
    )
    for aux_key, bad_value, expected_code, good_value in aux_scoped_cases:
        bad_entry = replace(
            base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: bad_value}
        )
        verdict = strict_for(bad_entry)
        assert expected_code in _codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert expected_code in _codes(serialized_verdict)
        for candidate in (
            q4.operator_backend_from_dispatch_provenance(
                base_payload, **{**dispatch_kwargs, "auxiliary_evidence": {aux_key: bad_value}}
            ).entry,
            q4.operator_backend_from_operator_readback(
                make_readback(readback_payload),
                **{**readback_kwargs, "auxiliary_evidence": {aux_key: bad_value}},
            ).entry,
        ):
            verdict = strict_for(candidate)
            assert expected_code in _codes(verdict), (aux_key, verdict.issues)
        with pytest.raises(ValueError, match=expected_code):
            q4.aggregate_role_readbacks("gemm", {"gemm": bad_entry}, observed_phases=("decode",))

        good_entry = replace(
            base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: good_value}
        )
        verdict = strict_for(good_entry)
        assert verdict.passed, (aux_key, verdict.issues)
        for candidate in (
            q4.operator_backend_from_dispatch_provenance(
                base_payload, **{**dispatch_kwargs, "auxiliary_evidence": {aux_key: good_value}}
            ).entry,
            q4.operator_backend_from_operator_readback(
                make_readback(readback_payload),
                **{**readback_kwargs, "auxiliary_evidence": {aux_key: good_value}},
            ).entry,
        ):
            verdict = strict_for(candidate)
            assert verdict.passed, (aux_key, verdict.issues)

    # Dotted/canonical QSA descriptor aliases classify identically; parent/child
    # mixed scopes do not create an exemption bypass.
    for descriptor in (
        {"semantic_op": "attention", "backend_id": "qwen4.qsa.attention"},
        {"semantic.op": "attention", "backend_id": "qwen4.qsa.attention"},
        {"semantic_op": "attention", "semantic.backend_id": "qwen4.qsa.attention"},
        {"semantic.op": "attention", "semantic.backend_id": "qwen4.qsa.attention"},
    ):
        assert not q4._detect_standard_attention(descriptor), descriptor
    for bypass in (
        {
            "semantic.op": "attention",
            "semantic": {"x": {"backend_id": "qwen4.qsa.attention"}},
        },
        {
            "semantic_op": "attention",
            "semantic": {"x": {"backend_id": "qwen4.qsa.attention"}},
        },
        {
            "semantic_op": "attention",
            "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
        },
        {
            "execution": {
                "semantic_op": "attention",
                "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
            }
        },
        {
            "execution.semantic_op": "attention",
            "execution.semantic_instance.backend_id": "qwen4.qsa.attention",
        },
    ):
        assert q4._detect_standard_attention(bypass), bypass

    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_common = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )
    qsa_dispatch = dict(provenance_source="megatron", **qsa_common)

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    qsa_readback = dict(requested_backend=qsa_base.actual_backend, **qsa_common)
    bypass_aux = {
        "vime.semantic_op": "attention",
        "vime.semantic_instance.backend_id": "qwen4.qsa.attention",
    }
    for payload in (
        {"semantic_op": "attention", "semantic_instance": {"backend_id": "qwen4.qsa.attention"}},
        {
            "execution": {
                "semantic_op": "attention",
                "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
            }
        },
        {
            "execution.semantic_op": "attention",
            "execution.semantic_instance.backend_id": "qwen4.qsa.attention",
        },
    ):
        with pytest.raises(ValueError, match="standard-softmax"):
            q4.operator_backend_from_dispatch_provenance({**qsa_payload, **payload}, **qsa_dispatch)
        with pytest.raises(ValueError, match="standard-softmax"):
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(
                    {
                        k: v
                        for k, v in {**qsa_payload, **payload}.items()
                        if k != "requested_backend"
                    }
                ),
                **qsa_readback,
            )
    with pytest.raises(ValueError, match="standard-softmax"):
        q4.operator_backend_from_dispatch_provenance(
            qsa_payload,
            **{**qsa_dispatch, "auxiliary_evidence": {**required_aux, **bypass_aux}},
        )
    with pytest.raises(ValueError, match="standard-softmax"):
        q4.operator_backend_from_operator_readback(
            make_qsa_readback({k: v for k, v in qsa_payload.items() if k != "requested_backend"}),
            **{**qsa_readback, "auxiliary_evidence": {**required_aux, **bypass_aux}},
        )
    bypass_entry = replace(
        qsa_base, auxiliary_evidence={**qsa_base.auxiliary_evidence, **bypass_aux}
    )
    bypass_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, qsa_key, bypass_entry), allow_metadata_only=True
    )
    assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(bypass_verdict)
    bypass_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, qsa_key, bypass_entry).to_json()
    )
    assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(
        q4.validate_qwen4_runtime_provenance(bypass_serialized, allow_metadata_only=True)
    )
    qnorm = fixture_prov.operators["qsa.qk_norm"]
    qnorm_bypass = replace(qnorm, auxiliary_evidence={**qnorm.auxiliary_evidence, **bypass_aux})
    with pytest.raises(ValueError, match="OPERATOR_DOMAIN_MISMATCH"):
        q4.aggregate_role_readbacks(
            "qsa.qk_norm", {"qsa.qk_norm": qnorm_bypass}, observed_phases=("decode",)
        )


def test_review5_round2_aux_anchor_numeric_and_sequence_scope(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    def strict_for(entry):
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
        )

    def both_gemm(payload, *, dk=None, rk=None):
        return (
            q4.operator_backend_from_dispatch_provenance(
                payload, **{**dispatch_kwargs, **(dk or {})}
            ),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **{**readback_kwargs, **(rk or {})},
            ),
        )

    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_common = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
    )
    qsa_dispatch = dict(provenance_source="megatron", auxiliary_evidence=required_aux, **qsa_common)
    qsa_readback = dict(
        requested_backend=qsa_base.actual_backend, auxiliary_evidence=required_aux, **qsa_common
    )

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    # Mixed nested/dotted QSA descriptor encodings agree with raw detection and
    # survive flattening/aux/serialization/aggregation unchanged.
    mixed_descriptors = (
        {
            "semantic_instance": {"backend_id": "qwen4.qsa.attention"},
            "semantic_instance.semantic_op": "attention",
        },
        {
            "semantic_instance": {"semantic_op": "attention"},
            "semantic_instance.backend_id": "qwen4.qsa.attention",
        },
        {
            "semantic_instance.backend_id": "qwen4.qsa.attention",
            "semantic_instance.semantic_op": "attention",
        },
        {
            "semantic_instance": {
                "backend_id": "qwen4.qsa.attention",
                "semantic_op": "attention",
            }
        },
    )
    for extra in mixed_descriptors:
        payload = {**qsa_payload, **extra}
        assert not q4._detect_standard_attention(payload), extra
        for record in (
            q4.operator_backend_from_dispatch_provenance(payload, **qsa_dispatch),
            q4.operator_backend_from_operator_readback(
                make_qsa_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **qsa_readback,
            ),
        ):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, qsa_key, record.entry), allow_metadata_only=True
            )
            assert verdict.passed, (extra, verdict.issues)
            serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, qsa_key, record.entry).to_json()
            )
            serialized_verdict = q4.validate_qwen4_runtime_provenance(
                serialized, allow_metadata_only=True
            )
            assert serialized_verdict.passed, serialized_verdict.issues

    # Depth>=3 hashed descriptor field mixed with visible dotted sibling keeps
    # the same QSA exemption across adapters and strict/aggregate validation.
    deep_qsa_descriptor = {
        "execution": {"operator": {"details": {"backend_id": "qwen4.qsa.attention"}}},
        "execution.operator.details.semantic_op": "attention",
    }
    deep_payload = {**base_payload, **deep_qsa_descriptor}
    assert not q4._detect_standard_attention(deep_payload)
    for record in both_gemm(deep_payload):
        verdict = strict_for(record.entry)
        assert verdict.passed, verdict.issues
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {"gemm": record.entry}, observed_phases=("decode",)
        )
        aggregate_verdict = strict_for(aggregate)
        assert aggregate_verdict.passed, aggregate_verdict.issues

    # Dotted numeric segments are never stripped during aux recognition: raw and
    # aux paths compare the same relative normalized paths.
    numeric_conflicts = (
        ("provider.details.0.kernel_id", "kernel.other.v1", q4.OPERATOR_POLICY_MISMATCH),
        (
            "provider.details.0.requested_backend",
            "rl_kernel",
            q4.OPERATOR_POLICY_MISMATCH,
        ),
    )
    for dotted_key, value, expected_code in numeric_conflicts:
        payload = {**base_payload, dotted_key: value}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
        flat = rb.flatten_provenance({dotted_key: value}, source="megatron")
        assert len(flat) == 1
        aux_key, aux_value = next(iter(flat.items()))
        bad_entry = replace(
            base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: aux_value}
        )
        verdict = strict_for(bad_entry)
        assert expected_code in _codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        assert expected_code in _codes(
            q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True)
        )
        with pytest.raises(ValueError, match=expected_code):
            q4.aggregate_role_readbacks("gemm", {"gemm": bad_entry}, observed_phases=("decode",))

    zero_index_payload = {
        **base_payload,
        "execution": {"0": {"kernel_id": "kernel.other.v1"}},
    }
    for record in both_gemm(zero_index_payload):
        verdict = strict_for(record.entry)
        assert verdict.passed, verdict.issues
    zero_flat = rb.flatten_provenance(
        {"execution": {"0": {"kernel_id": "kernel.other.v1"}}}, source="megatron"
    )
    zero_key, zero_value = next(iter(zero_flat.items()))
    zero_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, zero_key: zero_value})
    assert strict_for(zero_entry).passed

    # Only exact packed-sequence positions classify as direct actual_backend;
    # nested component and unrelated provider sequences stay component scoped.
    nested_sequence_payload = {
        **base_payload,
        "execution": {
            "sequences": [
                {
                    "operator": {
                        "actual_backend": base.actual_backend,
                        "core": {"actual_backend": "rlkernel.other.v1"},
                    }
                }
            ]
        },
    }
    for record in both_gemm(nested_sequence_payload):
        verdict = strict_for(record.entry)
        assert verdict.passed, verdict.issues
    nested_aux = replace(
        base,
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "vllm.execution.sequences.0.operator.core.actual_backend": "rlkernel.other.v1",
        },
    )
    assert strict_for(nested_aux).passed
    provider_sequences_payload = {
        **base_payload,
        "provider": {"sequences": {"actual_backend": "rlkernel.other.v1"}},
    }
    for record in both_gemm(provider_sequences_payload):
        verdict = strict_for(record.entry)
        assert verdict.passed, verdict.issues
    command_aux = replace(
        base,
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "vllm.command.sequences.actual_backend": "rlkernel.other.v1",
        },
    )
    assert strict_for(command_aux).passed
    for bad_aux_key in (
        "vllm.execution.sequences.0.actual_backend",
        "vllm.execution.sequences.0.operator.actual_backend",
    ):
        bad = replace(
            base,
            auxiliary_evidence={**base.auxiliary_evidence, bad_aux_key: "rlkernel.other.v1"},
        )
        verdict = strict_for(bad)
        assert q4.OPERATOR_POLICY_MISMATCH in _codes(verdict), (bad_aux_key, verdict.issues)

    # Source prefixes do not affect QSA descriptor scope matching when raw base
    # aux and caller auxiliary_evidence split the same descriptor.
    split_prefix_payload = {
        **qsa_payload,
        "semantic_instance.backend_id": "qwen4.qsa.attention",
    }
    assert not q4._detect_standard_attention(split_prefix_payload)
    for extra_aux in (
        {"semantic_instance.semantic_op": "attention"},
        {"megatron.semantic_instance.semantic_op": "attention"},
    ):
        for record in (
            q4.operator_backend_from_dispatch_provenance(
                split_prefix_payload,
                **{
                    **qsa_dispatch,
                    "auxiliary_evidence": {**required_aux, **extra_aux},
                },
            ),
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(
                    {k: v for k, v in split_prefix_payload.items() if k != "requested_backend"}
                ),
                **{
                    **qsa_readback,
                    "auxiliary_evidence": {**required_aux, **extra_aux},
                },
            ),
        ):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, qsa_key, record.entry), allow_metadata_only=True
            )
            assert verdict.passed, (extra_aux, verdict.issues)


def test_review6_p1_1_sequence_fields_and_malformed_suffix_paths(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    def strict_for(entry):
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
        )

    def issue_codes(verdict):
        return sorted({issue.code for issue in verdict.issues})

    def both_records(payload, *, aux=None):
        dk = dispatch_kwargs if aux is None else {**dispatch_kwargs, "auxiliary_evidence": aux}
        rk = readback_kwargs if aux is None else {**readback_kwargs, "auxiliary_evidence": aux}
        return (
            q4.operator_backend_from_dispatch_provenance(payload, **dk),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **rk,
            ),
        )

    # execution.sequences[0] direct fields are visible to both raw adapters and
    # fail closed with the same normalized path depth as flattened aux keys.
    for field, bad, good, expected_code in (
        ("accumulator_dtype", "float16", "fp32", q4.OPERATOR_ACCUMULATOR_DTYPE),
        ("kernel_id", "kernel.other.v1", base.kernel_id, q4.OPERATOR_POLICY_MISMATCH),
        ("schedule_id", "schedule.other.v1", base.schedule_id, q4.OPERATOR_POLICY_MISMATCH),
    ):
        bad_payload = {**base_payload, "execution": {"sequences": [{field: bad}]}}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(bad_payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in bad_payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
        good_payload = {**base_payload, "execution": {"sequences": [{field: good}]}}
        for record in both_records(good_payload):
            verdict = strict_for(record.entry)
            assert verdict.passed, (field, verdict.issues)

        aux_key = f"vllm.execution.sequences.0.{field}"
        bad_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: bad})
        verdict = strict_for(bad_entry)
        assert not verdict.passed
        assert expected_code in issue_codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert not serialized_verdict.passed
        assert expected_code in issue_codes(serialized_verdict)
        with pytest.raises(ValueError, match=expected_code):
            q4.aggregate_role_readbacks("gemm", {"gemm": bad_entry}, observed_phases=("decode",))
        for record in both_records(base_payload, aux={aux_key: bad}):
            candidate_verdict = strict_for(record.entry)
            assert expected_code in issue_codes(candidate_verdict), candidate_verdict.issues
            with pytest.raises(ValueError, match=expected_code):
                q4.aggregate_role_readbacks(
                    "gemm", {"gemm": record.entry}, observed_phases=("decode",)
                )

        good_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: good})
        assert strict_for(good_entry).passed
        good_serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", good_entry).to_json()
        )
        assert q4.validate_qwen4_runtime_provenance(
            good_serialized, allow_metadata_only=True
        ).passed
        for record in both_records(base_payload, aux={aux_key: good}):
            assert strict_for(record.entry).passed, (field, record.entry.auxiliary_evidence)

    # Dotted and nested malformed suffixes inside opaque/hashed scopes fail
    # closed on raw, caller aux, serialized, and aggregate paths.
    for field in ("kernel_id", "accumulator_dtype", "requested_backend"):
        dotted_payload = {**base_payload, f"semantic_instance.{field}.note": "bad"}
        nested_payload = {
            **base_payload,
            "semantic_instance": {field: {"note": "bad"}},
        }
        for payload in (dotted_payload, nested_payload):
            for fn in (
                lambda p=payload: q4.operator_backend_from_dispatch_provenance(
                    p, **dispatch_kwargs
                ),
                lambda p=payload: q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in p.items() if k != "requested_backend"}),
                    **readback_kwargs,
                ),
            ):
                with pytest.raises(ValueError):
                    fn()

        aux_key = f"vllm.semantic_instance.{field}.note"
        bad_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: "bad"})
        verdict = strict_for(bad_entry)
        assert not verdict.passed
        assert q4.OPERATOR_POLICY_INVALID in issue_codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert q4.OPERATOR_POLICY_INVALID in issue_codes(serialized_verdict)
        with pytest.raises(ValueError, match="OPERATOR_POLICY_INVALID"):
            q4.aggregate_role_readbacks("gemm", {"gemm": bad_entry}, observed_phases=("decode",))
        for record in both_records(base_payload, aux={aux_key: "bad"}):
            candidate_verdict = strict_for(record.entry)
            assert q4.OPERATOR_POLICY_INVALID in issue_codes(candidate_verdict)
            with pytest.raises(ValueError, match="OPERATOR_POLICY_INVALID"):
                q4.aggregate_role_readbacks(
                    "gemm", {"gemm": record.entry}, observed_phases=("decode",)
                )

    # Depth >= 3 hashed-scope malformed suffixes agree across raw and aux paths.
    for extra in (
        {"execution": {"operator": {"details": {"kernel_id": {"note": "bad"}}}}},
        {"execution.operator.details.kernel_id.note": "bad"},
    ):
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
    hashed_aux_key = "vllm.execution.operator.details.kernel_id.note"
    hashed_entry = replace(
        base, auxiliary_evidence={**base.auxiliary_evidence, hashed_aux_key: "bad"}
    )
    verdict = strict_for(hashed_entry)
    assert q4.OPERATOR_POLICY_INVALID in issue_codes(verdict), verdict.issues
    serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", hashed_entry).to_json()
    )
    assert q4.OPERATOR_POLICY_INVALID in issue_codes(
        q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True)
    )
    with pytest.raises(ValueError, match="OPERATOR_POLICY_INVALID"):
        q4.aggregate_role_readbacks("gemm", {"gemm": hashed_entry}, observed_phases=("decode",))


def test_review6_p1_2_high_priority_backend_masks_scalar_alias_conflict(fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    # A valid higher-priority top-level actual_backend must not skip scalar
    # case/dotted alias consistency checks, regardless of key order or hashing.
    for meta_key, meta_value in (
        ("meta", {"note": 1}),
        ("meta.note", 1),
        (None, None),
    ):
        items = [
            ("operator", base.actual_backend),
            ("Operator", "torch.reference"),
        ]
        if meta_key is not None:
            items.append((meta_key, meta_value))
        for order in itertools.permutations(items):
            payload = {
                **base_payload,
                "actual_backend": base.actual_backend,
                "execution": dict(order),
            }
            with pytest.raises(ValueError, match="conflicting scalar actual backend"):
                q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
            with pytest.raises(ValueError, match="conflicting scalar actual backend"):
                q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                    **readback_kwargs,
                )
            with pytest.raises(ValueError, match="conflicting scalar actual backend"):
                rb.extract_actual_backend(payload, role="gemm")

    # Blank/whitespace scalar alias evidence is rejected consistently regardless
    # of higher-priority direct backend or dotted-key hashing.
    for blank in ("", "   "):
        for meta_key in ("meta", "meta.note"):
            meta_value = {"note": 1} if meta_key == "meta" else 1
            payload = {
                **base_payload,
                "actual_backend": base.actual_backend,
                "execution": {
                    "operator": blank,
                    "Operator": base.actual_backend,
                    meta_key: meta_value,
                },
            }
            with pytest.raises(ValueError, match="invalid scalar backend"):
                q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
            with pytest.raises(ValueError, match="invalid scalar backend"):
                q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                    **readback_kwargs,
                )
            with pytest.raises(ValueError, match="invalid scalar backend"):
                rb.extract_actual_backend(payload, role="gemm")

    # Matching scalar aliases remain accepted before/after flattening hashes the
    # execution mapping, and JSON roundtrip keeps the same positive verdict.
    for meta_key, meta_value in (
        ("meta", {"note": 1}),
        ("meta.note", 1),
        (None, None),
    ):
        execution = {
            "operator": base.actual_backend,
            "Operator": base.actual_backend,
        }
        if meta_key is not None:
            execution[meta_key] = meta_value
        payload = {
            **base_payload,
            "actual_backend": base.actual_backend,
            "execution": execution,
        }
        for record in (
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            ),
        ):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
            )
            assert verdict.passed, verdict.issues
            serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, "gemm", record.entry).to_json()
            )
            serialized_verdict = q4.validate_qwen4_runtime_provenance(
                serialized, allow_metadata_only=True
            )
            assert serialized_verdict.passed, serialized_verdict.issues
            aggregate = q4.aggregate_role_readbacks(
                "gemm", {"gemm": record.entry}, observed_phases=("decode",)
            )
            assert q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", aggregate), allow_metadata_only=True
            ).passed


def test_review6_p1_3_independent_descriptor_scope_isolation(fixture_catalog, fixture_prov):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_common = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )
    qsa_dispatch = dict(provenance_source="megatron", **qsa_common)
    qsa_readback = dict(requested_backend=qsa_base.actual_backend, **qsa_common)

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def qsa_readback_payload(payload):
        return {k: v for k, v in payload.items() if k != "requested_backend"}

    bypass_descriptors = (
        {
            "execution.operator.semantic_op": "attention",
            "semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic_op": "attention",
            "other.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution": {"operator": {"semantic_op": "attention"}},
            "semantic": {"execution": {"operator": {"backend_id": "qwen4.qsa.attention"}}},
        },
    )
    for extra in bypass_descriptors:
        payload = {**qsa_payload, **extra}
        assert q4._detect_standard_attention(payload), extra
        with pytest.raises(ValueError, match="standard-softmax"):
            q4.operator_backend_from_dispatch_provenance(payload, **qsa_dispatch)
        with pytest.raises(ValueError, match="standard-softmax"):
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_readback_payload(payload)), **qsa_readback
            )

    # Merged auxiliary evidence enforces the same exact descriptor scopes.
    aux_bypass_cases = (
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic_op": "attention",
            "semantic.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic_op": "attention",
            "other.execution.operator.backend_id": "qwen4.qsa.attention",
        },
    )
    for aux_extra in aux_bypass_cases:
        bad_entry = replace(
            qsa_base, auxiliary_evidence={**qsa_base.auxiliary_evidence, **aux_extra}
        )
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, qsa_key, bad_entry), allow_metadata_only=True
        )
        assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(verdict), (aux_extra, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(serialized_verdict)
        with pytest.raises(ValueError, match="OPERATOR_DOMAIN_MISMATCH"):
            q4.aggregate_role_readbacks(
                "qsa.qk_norm",
                {
                    "qsa.qk_norm": replace(
                        fixture_prov.operators["qsa.qk_norm"],
                        auxiliary_evidence={
                            **fixture_prov.operators["qsa.qk_norm"].auxiliary_evidence,
                            **aux_extra,
                        },
                    )
                },
                observed_phases=("decode",),
            )

    # Supported field-suffix aliases within one descriptor remain exempt.
    same_descriptor_cases = (
        {
            "execution.operator.semantic_op": "attention",
            "execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "semantic.op": "attention",
            "semantic.backend_id": "qwen4.qsa.attention",
        },
        {
            "execution.operator.semantic.op": "attention",
            "execution.operator.semantic.backend_id": "qwen4.qsa.attention",
        },
        {
            "semantic_instance": {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
            }
        },
    )
    same_descriptor_flat_aux = (
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
        },
        {
            "vllm.semantic.op": "attention",
            "vllm.semantic.backend_id": "qwen4.qsa.attention",
        },
        {
            "vllm.execution.operator.semantic.op": "attention",
            "vllm.execution.operator.semantic.backend_id": "qwen4.qsa.attention",
        },
        {
            "vllm.semantic_instance.semantic_op": "attention",
            "vllm.semantic_instance.backend_id": "qwen4.qsa.attention",
        },
    )
    for extra, flat_aux in zip(same_descriptor_cases, same_descriptor_flat_aux, strict=True):
        payload = {**qsa_payload, **extra}
        assert not q4._detect_standard_attention(payload), extra
        for record in (
            q4.operator_backend_from_dispatch_provenance(payload, **qsa_dispatch),
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_readback_payload(payload)), **qsa_readback
            ),
        ):
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, qsa_key, record.entry), allow_metadata_only=True
            )
            assert verdict.passed, (extra, verdict.issues)
            serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, qsa_key, record.entry).to_json()
            )
            serialized_verdict = q4.validate_qwen4_runtime_provenance(
                serialized, allow_metadata_only=True
            )
            assert serialized_verdict.passed, serialized_verdict.issues
        qnorm = fixture_prov.operators["qsa.qk_norm"]
        qnorm_entry = replace(
            qnorm,
            auxiliary_evidence={**qnorm.auxiliary_evidence, **flat_aux},
        )
        qnorm_verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "qsa.qk_norm", qnorm_entry), allow_metadata_only=True
        )
        assert qnorm_verdict.passed, (extra, qnorm_verdict.issues)
        aggregate = q4.aggregate_role_readbacks(
            "qsa.qk_norm", {"qsa.qk_norm": qnorm_entry}, observed_phases=("decode",)
        )
        assert q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "qsa.qk_norm", aggregate), allow_metadata_only=True
        ).passed


def test_review6_p1_4_split_alias_type_order_invariance(fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    plan_dict = plan.to_dict()

    def plan_entry_with(pairs):
        entry = dict(plan_dict)
        for existing in list(entry):
            if any(existing.lower() == key.lower() for key, _ in pairs):
                entry.pop(existing)
        for key, value in pairs:
            entry[key] = value
        return entry

    def both_records(payload):
        return (
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            ),
        )

    # Python-equivalent invalid values (True == 1, 0 == False, [False, 4] == [0, 4])
    # must not be masked by insertion order; each occurrence is type-validated first.
    invalid_alias_cases = (
        (
            ("actual_split_kv_count", True),
            ("Actual_Split_KV_Count", 1),
        ),
        (
            ("split_kv_fallback", 0),
            ("Split_KV_Fallback", False),
        ),
        (
            ("actual_split_boundaries", [[False, 4]]),
            ("Actual_Split_Boundaries", [[0, 4]]),
        ),
    )
    for first, second in invalid_alias_cases:
        for ordered in ((first, second), (second, first)):
            entry = plan_entry_with(ordered)
            payload = {**base_payload, "actual_split_kv_plans": [entry]}
            with pytest.raises(ValueError):
                q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
            with pytest.raises(ValueError):
                q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                    **readback_kwargs,
                )

    # Valid matching aliases in both orders remain accepted across all paths.
    valid_alias_cases = (
        (
            ("actual_split_kv_count", 1),
            ("Actual_Split_KV_Count", 1),
        ),
        (
            ("split_kv_fallback", False),
            ("Split_KV_Fallback", False),
        ),
        (
            ("actual_split_boundaries", [[0, 8]]),
            ("Actual_Split_Boundaries", [[0, 8]]),
        ),
    )
    for first, second in valid_alias_cases:
        for ordered in ((first, second), (second, first)):
            entry = plan_entry_with(ordered)
            payload = {**base_payload, "actual_split_kv_plans": [entry]}
            for record in both_records(payload):
                verdict = q4.validate_qwen4_runtime_provenance(
                    _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
                )
                assert verdict.passed, (ordered, verdict.issues)
                serialized = q4.Qwen4RuntimeProvenance.from_json(
                    _set_entry(fixture_prov, "gemm", record.entry).to_json()
                )
                assert q4.validate_qwen4_runtime_provenance(
                    serialized, allow_metadata_only=True
                ).passed
                aggregate = q4.aggregate_role_readbacks(
                    "gemm", {"gemm": record.entry}, observed_phases=("decode",)
                )
                assert q4.validate_qwen4_runtime_provenance(
                    _set_entry(fixture_prov, "gemm", aggregate), allow_metadata_only=True
                ).passed


def test_review6_p2_equivalent_dtype_aliases_across_paths(fixture_catalog, fixture_prov):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    plan_payload = {**base_payload, "actual_split_kv_plans": [plan.to_dict()]}
    records = (
        q4.operator_backend_from_dispatch_provenance(plan_payload, **dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in plan_payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        ),
    )
    equivalent_alias_cases = (
        (
            "split_kv_accum_dtype",
            {
                "vllm.split_kv.split_kv_accum_dtype": "float32",
                "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
            },
        ),
        (
            "accumulator_dtype",
            {
                "vllm.accumulator_dtype": "float32",
                "VLLM.ACCUMULATOR_DTYPE": "fp32",
            },
        ),
        (
            "split_kv_fallback",
            {
                "vllm.split_kv.split_kv_fallback": "false",
                "VLLM.SPLIT_KV.SPLIT_KV_FALLBACK": "False",
            },
        ),
        (
            "split_kv_count",
            {
                "vllm.split_kv.actual_split_kv_count": "1",
                "VLLM.SPLIT_KV.ACTUAL_SPLIT_KV_COUNT": "01",
            },
        ),
        (
            "split_boundaries",
            {
                "vllm.split_kv.actual_split_boundaries": "[[0,8]]",
                "VLLM.SPLIT_KV.ACTUAL_SPLIT_BOUNDARIES": "[[0, 8]]",
            },
        ),
    )
    for record in records:
        base_verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
        )
        assert base_verdict.passed, base_verdict.issues
        for label, extra_aux in equivalent_alias_cases:
            entry = replace(
                record.entry,
                auxiliary_evidence={**record.entry.auxiliary_evidence, **extra_aux},
            )
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
            )
            assert verdict.passed, (label, verdict.issues)
            serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, "gemm", entry).to_json()
            )
            serialized_verdict = q4.validate_qwen4_runtime_provenance(
                serialized, allow_metadata_only=True
            )
            assert serialized_verdict.passed, (label, serialized_verdict.issues)
            aggregate = q4.aggregate_role_readbacks(
                "gemm", {"gemm": entry}, observed_phases=("decode",)
            )
            assert q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", aggregate), allow_metadata_only=True
            ).passed
        conflict_aux = {
            "vllm.split_kv.split_kv_accum_dtype": "float16",
            "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
        }
        conflict_entry = replace(
            record.entry,
            auxiliary_evidence={**record.entry.auxiliary_evidence, **conflict_aux},
        )
        conflict_verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", conflict_entry), allow_metadata_only=True
        )
        assert not conflict_verdict.passed
        assert q4.OPERATOR_POLICY_INVALID in _codes(conflict_verdict)
        with pytest.raises(ValueError, match="OPERATOR_POLICY_INVALID"):
            q4.aggregate_role_readbacks(
                "gemm", {"gemm": conflict_entry}, observed_phases=("decode",)
            )

    # Non-finite JSON in split boundary auxiliary evidence fails closed through
    # the verdict/issue path instead of raising during alias canonicalization.
    for malformed_boundaries in (
        "[NaN, 8]",
        "[Infinity, 8]",
        "[-Infinity, 8]",
        "[[0, 1e400]]",
    ):
        for aux_key in (
            "vllm.split_kv.actual_split_boundaries",
            "foo.actual_split_boundaries",
        ):
            malformed_entry = replace(
                records[0].entry,
                auxiliary_evidence={
                    **records[0].entry.auxiliary_evidence,
                    aux_key: malformed_boundaries,
                },
            )
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", malformed_entry), allow_metadata_only=True
            )
            assert not verdict.passed
            assert q4.OPERATOR_SPLIT_MISMATCH in _codes(verdict), (
                aux_key,
                malformed_boundaries,
                verdict.issues,
            )
            serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, "gemm", malformed_entry).to_json()
            )
            serialized_verdict = q4.validate_qwen4_runtime_provenance(
                serialized, allow_metadata_only=True
            )
            assert q4.OPERATOR_SPLIT_MISMATCH in _codes(serialized_verdict)
            with pytest.raises(ValueError, match="OPERATOR_SPLIT_MISMATCH"):
                q4.aggregate_role_readbacks(
                    "gemm", {"gemm": malformed_entry}, observed_phases=("decode",)
                )

    # Serialized disabled plan carrying only vllm-prefixed split evidence with
    # case aliases and equivalent dtype spellings validates on all paths.
    vllm_split_aux = {
        "vllm.split_kv.requested_split_kv_policy": "disabled",
        "vllm.split_kv.actual_split_kv_policy": "disabled",
        "vllm.split_kv.actual_split_kv_count": "1",
        "vllm.split_kv.actual_split_boundaries": "[[0,8]]",
        "vllm.split_kv.actual_split_boundaries_sha256": rb.sha256_hex([[0, 8]]),
        "vllm.split_kv.split_kv_merge_order": "global_block_index",
        "vllm.split_kv.split_kv_downcast_at": "final_write",
        "vllm.split_kv.split_kv_backend": "reference",
        "vllm.split_kv.split_kv_plan_source": "contract_exact",
        "vllm.split_kv.split_kv_fallback": "false",
        "vllm.split_kv.split_kv_accum_dtype": "float32",
        "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
    }
    serialized_entry = replace(
        base, auxiliary_evidence={**base.auxiliary_evidence, **vllm_split_aux}
    )
    serialized_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", serialized_entry), allow_metadata_only=True
    )
    assert serialized_verdict.passed, serialized_verdict.issues
    roundtripped = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", serialized_entry).to_json()
    )
    assert q4.validate_qwen4_runtime_provenance(roundtripped, allow_metadata_only=True).passed
    aggregated = q4.aggregate_role_readbacks(
        "gemm", {"gemm": serialized_entry}, observed_phases=("decode",)
    )
    assert q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", aggregated), allow_metadata_only=True
    ).passed

    # Multi-entry aggregation merges normalized aliases using canonical dtype
    # values instead of raw strings.
    callsite_entries = {
        "hc.combine_norm@phase=decode@callsite=attention": _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:attention",
            auxiliary_evidence={
                **_qsa_aux("hc.combine_norm", include_generated=False),
                "vllm.accumulator_dtype": "float32",
            },
            catalog=fixture_catalog,
        ),
        "hc.combine_norm@phase=decode@callsite=moe": _entry(
            "hc.combine_norm",
            layer_scope="all_layers",
            phase_scope="phase:decode",
            callsite_scope="callsite:moe",
            auxiliary_evidence={
                **_qsa_aux("hc.combine_norm", include_generated=False),
                "VLLM.ACCUMULATOR_DTYPE": "fp32",
            },
            catalog=fixture_catalog,
        ),
    }
    merged_callsites = q4.aggregate_role_readbacks(
        "hc.combine_norm", callsite_entries, observed_phases=("decode",)
    )
    merged_verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "hc.combine_norm", merged_callsites),
        allow_metadata_only=True,
    )
    assert merged_verdict.passed, merged_verdict.issues

    # Raw sibling aliases with equivalent dtype spellings remain accepted and
    # produce strict/JSON/aggregate-valid entries from both adapters.
    raw_equivalent_payload = {
        **plan_payload,
        "split_kv": {"split_kv_accum_dtype": "float32"},
        "Split_KV.Split_KV_Accum_Dtype": "fp32",
    }
    for record in (
        q4.operator_backend_from_dispatch_provenance(raw_equivalent_payload, **dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_readback(
                {k: v for k, v in raw_equivalent_payload.items() if k != "requested_backend"}
            ),
            **readback_kwargs,
        ),
    ):
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
        )
        assert verdict.passed, verdict.issues
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", record.entry).to_json()
        )
        assert q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True).passed
        aggregate = q4.aggregate_role_readbacks(
            "gemm", {"gemm": record.entry}, observed_phases=("decode",)
        )
        assert q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", aggregate), allow_metadata_only=True
        ).passed


def test_review6_hash_boundary_equivalence(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    def strict_for(entry):
        return q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
        )

    def both_adapters(payload, *, aux=None):
        dk = dispatch_kwargs if aux is None else {**dispatch_kwargs, "auxiliary_evidence": aux}
        rk = readback_kwargs if aux is None else {**readback_kwargs, "auxiliary_evidence": aux}
        return (
            q4.operator_backend_from_dispatch_provenance(payload, **dk),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **rk,
            ),
        )

    # Visible scoped paths, hashed depth>=3 subtrees, and their flattened aux
    # equivalents produce the same reject/accept verdicts before and after hash.
    cases = (
        (
            "execution.operator.accumulator_dtype",
            {"execution": {"operator": {"accumulator_dtype": "float16"}}},
            "vllm.execution.operator.accumulator_dtype",
            "float16",
            "fp32",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
        ),
        (
            "execution.operator.details.accumulator_dtype",
            {"execution": {"operator": {"details": {"accumulator_dtype": "float16"}}}},
            "vllm.execution.operator.details.accumulator_dtype",
            "float16",
            "fp32",
            q4.OPERATOR_ACCUMULATOR_DTYPE,
        ),
        (
            "semantic_instance.kernel_id",
            {"semantic_instance": {"kernel_id": "kernel.other.v1"}},
            "vllm.semantic_instance.kernel_id",
            "kernel.other.v1",
            base.kernel_id,
            q4.OPERATOR_POLICY_MISMATCH,
        ),
        (
            "execution.operator.details.kernel_id",
            {"execution.operator.details.kernel_id": "kernel.other.v1"},
            "vllm.execution.operator.details.kernel_id",
            "kernel.other.v1",
            base.kernel_id,
            q4.OPERATOR_POLICY_MISMATCH,
        ),
    )
    for label, extra, aux_key, bad_value, good_value, expected_code in cases:
        bad_payload = {**base_payload, **extra}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(bad_payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in bad_payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
        bad_entry = replace(
            base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: bad_value}
        )
        verdict = strict_for(bad_entry)
        assert not verdict.passed, (label, verdict.issues)
        assert expected_code in _codes(verdict), (label, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert expected_code in _codes(serialized_verdict), label
        with pytest.raises(ValueError, match=expected_code):
            q4.aggregate_role_readbacks("gemm", {"gemm": bad_entry}, observed_phases=("decode",))

        # Replace the bad leaf with the matching good value while preserving encoding.
        if label == "semantic_instance.kernel_id":
            good_payload = {**base_payload, "semantic_instance": {"kernel_id": good_value}}
        elif label == "execution.operator.accumulator_dtype":
            good_payload = {
                **base_payload,
                "execution": {"operator": {"accumulator_dtype": good_value}},
            }
        elif label == "execution.operator.details.accumulator_dtype":
            good_payload = {
                **base_payload,
                "execution": {"operator": {"details": {"accumulator_dtype": good_value}}},
            }
        else:
            good_payload = {
                **base_payload,
                "execution.operator.details.kernel_id": good_value,
            }
        for record in both_adapters(good_payload):
            assert strict_for(record.entry).passed, (label, record.entry.auxiliary_evidence)
            good_serialized = q4.Qwen4RuntimeProvenance.from_json(
                _set_entry(fixture_prov, "gemm", record.entry).to_json()
            )
            assert q4.validate_qwen4_runtime_provenance(
                good_serialized, allow_metadata_only=True
            ).passed
            aggregate = q4.aggregate_role_readbacks(
                "gemm", {"gemm": record.entry}, observed_phases=("decode",)
            )
            assert strict_for(aggregate).passed, label


def _review7_strict_entry(fixture_prov, entry, *, role="gemm", key="gemm"):
    return q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, key, entry), allow_metadata_only=True
    )


def _review7_assert_four_path_reject(
    fixture_prov,
    base,
    aux_extra,
    expected_code,
    *,
    role="gemm",
    key="gemm",
    base_payload=None,
    dispatch_kwargs=None,
    readback_kwargs=None,
    make_readback=None,
    observed_phases=("decode",),
):
    entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **aux_extra})
    verdict = _review7_strict_entry(fixture_prov, entry, role=role, key=key)
    assert not verdict.passed, (aux_extra, verdict.issues)
    assert expected_code in _codes(verdict), (aux_extra, verdict.issues)
    serialized = q4.Qwen4RuntimeProvenance.from_json(_set_entry(fixture_prov, key, entry).to_json())
    serialized_verdict = q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True)
    assert not serialized_verdict.passed
    assert expected_code in _codes(serialized_verdict), (aux_extra, serialized_verdict.issues)
    with pytest.raises(ValueError, match=expected_code):
        q4.aggregate_role_readbacks(role, {key: entry}, observed_phases=observed_phases)
    if base_payload is not None:
        dk = dispatch_kwargs if dispatch_kwargs is not None else {}
        rk = readback_kwargs if readback_kwargs is not None else {}
        readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}
        for record in (
            q4.operator_backend_from_dispatch_provenance(
                base_payload, **{**dk, "auxiliary_evidence": aux_extra}
            ),
            q4.operator_backend_from_operator_readback(
                make_readback(readback_payload),
                **{**rk, "auxiliary_evidence": aux_extra},
            ),
        ):
            candidate_verdict = _review7_strict_entry(
                fixture_prov, record.entry, role=role, key=key
            )
            assert not candidate_verdict.passed, (aux_extra, candidate_verdict.issues)
            assert expected_code in _codes(candidate_verdict), (
                aux_extra,
                candidate_verdict.issues,
            )
            with pytest.raises(ValueError, match=expected_code):
                q4.aggregate_role_readbacks(
                    role, {key: record.entry}, observed_phases=observed_phases
                )
    return entry


def _review7_assert_four_path_accept(
    fixture_prov,
    entry,
    *,
    role="gemm",
    key="gemm",
    observed_phases=("decode",),
):
    verdict = _review7_strict_entry(fixture_prov, entry, role=role, key=key)
    assert verdict.passed, verdict.issues
    serialized = q4.Qwen4RuntimeProvenance.from_json(_set_entry(fixture_prov, key, entry).to_json())
    serialized_verdict = q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True)
    assert serialized_verdict.passed, serialized_verdict.issues
    aggregate = q4.aggregate_role_readbacks(role, {key: entry}, observed_phases=observed_phases)
    aggregate_verdict = _review7_strict_entry(fixture_prov, aggregate, role=role, key=key)
    assert aggregate_verdict.passed, aggregate_verdict.issues


def _review7_nested_mapping(dotted_key: str, value) -> dict:
    result = value
    for part in reversed(dotted_key.split(".")):
        result = {part: result}
    return result


def test_review7_p1_1_malformed_suffix_four_path_matrix(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )

    malformed_cases = (
        ("semantic_instance.kernel_id.accumulator_dtype", "float32"),
        ("semantic_instance.accumulator_dtype.kernel_id", base.kernel_id),
        ("semantic_instance.requested_backend.requested_backend", base.actual_backend),
        ("semantic_instance.schedule_id.kernel_id", base.kernel_id),
        ("semantic_instance.kernel_id.schedule_id", base.schedule_id),
        ("execution.operator.kernel_id.schedule_id", base.schedule_id),
        ("execution.operator.schedule_id.kernel_id", base.kernel_id),
        ("execution.operator.accumulator_dtype.schedule_id", base.schedule_id),
        ("execution.operator.requested_backend.kernel_id", base.kernel_id),
        ("semantic_instance.details.kernel_id.accumulator_dtype", "float32"),
        ("execution.operator.details.kernel_id.accumulator_dtype", "float32"),
        ("execution.operator.backend_id.semantic_op", "attention"),
        ("execution.operator.semantic_op.backend_id", "qwen4.qsa.attention"),
        ("execution.operator.framework_layout.note", "vllm_paged_kv"),
        ("capability.implementation_kind.note", "production"),
        ("production_ready.note", "true"),
        ("execution.operator.tp_world_size.note", "1"),
        ("execution.world_size.note", "4"),
        ("world_size.note", "4"),
        ("execution.rank.note", "4"),
        ("execution.operator.attention_phase.note", "decode"),
        ("execution.operator.mode.note", "prefill"),
        ("mode.note", "prefill"),
        (
            "semantic_instance.operator.note",
            "rlkernel.attention.reference.v1",
        ),
        (
            "execution.operator.operator.note",
            "rlkernel.attention.reference.v1",
        ),
        ("capability.kernel_id.note", "rlkernel.attention.reference.v1"),
        ("qsa.producer.note", "qwen4_qsa_runtime"),
        ("logp.fused_lm_head.note", "false"),
        ("operator_readback.implementation.note", "rl_kernel"),
        ("operator_readback.platform_source.note", "authored_platform"),
        ("execution.platform.note", "cuda"),
        ("execution.target.note", "training"),
        ("profile_only.note", "false"),
        ("dispatch.provenance_source.note", "megatron"),
        ("execution.sequences.0.operator.mode.note", "decode"),
        ("foo.bar.accumulator_dtype.note", "bad"),
        ("foo.bar.accumulator_dtype.kernel_id", base.kernel_id),
        ("foo.bar.accumulator_dtype.requested_backend", base.actual_backend),
        ("capability.accumulator_dtype.note", "bad"),
        ("capability.accumulator_dtype.kernel_id", base.kernel_id),
        ("operator_readback.actual_backend_source.note", "execution.operator"),
        ("operator_readback.provenance.case_id.note", "c"),
        ("operator_readback.provenance.implementation.note", "rl_kernel"),
        ("operator_readback.provenance.framework.note", "vime"),
        ("operator_readback.provenance.platform_source.note", "authored_platform"),
    )
    for dotted_key, value in malformed_cases:
        # Raw dotted and nested encodings fail closed on both adapters.
        for raw_payload in (
            {**base_payload, dotted_key: value},
            {**base_payload, **_review7_nested_mapping(dotted_key, value)},
        ):
            with pytest.raises(ValueError):
                q4.operator_backend_from_dispatch_provenance(raw_payload, **dispatch_kwargs)
            with pytest.raises(ValueError):
                q4.operator_backend_from_operator_readback(
                    make_readback(
                        {k: v for k, v in raw_payload.items() if k != "requested_backend"}
                    ),
                    **readback_kwargs,
                )
        # Auxiliary, serialized, aggregation, and caller-aux adapter paths agree.
        for prefix in ("vllm.", "operator_readback.provenance."):
            aux_key = f"{prefix}{dotted_key}"
            _review7_assert_four_path_reject(
                fixture_prov,
                base,
                {aux_key: value},
                q4.OPERATOR_POLICY_INVALID,
                base_payload=base_payload,
                dispatch_kwargs=dispatch_kwargs,
                readback_kwargs=readback_kwargs,
                make_readback=make_readback,
            )

    # Split evidence malformed suffix variants reject with split issue code.
    for aux_key, value in (
        ("vllm.split_kv.actual_split_kv_count.split_kv_fallback", "false"),
        ("vllm.split_kv.split_kv_fallback.actual_split_kv_count", "1"),
        ("vllm.split_kv.actual_split_boundaries_sha256.note", "ab" * 32),
    ):
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            {aux_key: value},
            q4.OPERATOR_SPLIT_MISMATCH,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )
        relative = aux_key.split(".", 1)[1]
        raw_payload = {**base_payload, relative: value}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(raw_payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in raw_payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )

    # Proper field names (including nested/dotted/case aliases) remain accepted
    # on every path and are not misclassified as malformed extensions.
    good_nested = {
        "semantic_instance": {
            "kernel_id": base.kernel_id,
            "schedule_id": base.schedule_id,
            "accumulator_dtype": "float32",
            "requested_backend": base.actual_backend,
        }
    }
    good_dotted = {
        "semantic_instance.Kernel_ID": base.kernel_id,
        "semantic_instance.Schedule_ID": base.schedule_id,
        "semantic_instance.Accumulator_DType": "FLOAT32",
        "semantic_instance.Requested_Backend": base.actual_backend,
        "execution.operator.details.accumulator_dtype": "fp32",
    }
    for extra in (good_nested, good_dotted):
        payload = {**base_payload, **extra}
        records = (
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            ),
        )
        for record in records:
            _review7_assert_four_path_accept(fixture_prov, record.entry)

    good_aux = {
        "vllm.semantic_instance.kernel_id": base.kernel_id,
        "vllm.semantic_instance.schedule_id": base.schedule_id,
        "vllm.semantic_instance.accumulator_dtype": "float32",
        "vllm.semantic_instance.requested_backend": base.actual_backend,
        "vllm.execution.operator.details.accumulator_dtype": "fp32",
    }
    good_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **good_aux})
    _review7_assert_four_path_accept(fixture_prov, good_entry)
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}
    for record in (
        q4.operator_backend_from_dispatch_provenance(
            base_payload, **{**dispatch_kwargs, "auxiliary_evidence": good_aux}
        ),
        q4.operator_backend_from_operator_readback(
            make_readback(readback_payload),
            **{**readback_kwargs, "auxiliary_evidence": good_aux},
        ),
    ):
        _review7_assert_four_path_accept(fixture_prov, record.entry)


def test_review7_round1_pcp_aux_malformed_suffix_fails_closed(fixture_catalog, fixture_prov):
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    pcp_aux = {
        "dispatch.attention_phase": "decode",
        "dispatch.chunked_prefill_attested": "false",
        "dispatch.pcp_cp_world_size": "1",
        "dispatch.pcp_cp_rank": "0",
        "dispatch.pcp_kv_storage": "token_sharded",
        "dispatch.pcp_attention_queries": "disjoint_cp_partitions",
        "dispatch.pcp_attention_merge": ("rank_ordered_output_gather_no_reduction"),
    }
    good_entry = replace(qsa_base, auxiliary_evidence={**qsa_base.auxiliary_evidence, **pcp_aux})
    good_verdict = _review7_strict_entry(
        fixture_prov, good_entry, role="qsa.attention.decode", key=qsa_key
    )
    assert good_verdict.passed, good_verdict.issues
    for bad_key in (
        "dispatch.pcp_cp_world_size.note",
        "dispatch.pcp_cp_rank.note",
        "dispatch.pcp_kv_storage.note",
        "dispatch.pcp_attention_queries.note",
        "dispatch.pcp_attention_merge.note",
        "dispatch.pcp_unknown",
    ):
        bad_entry = replace(
            qsa_base,
            auxiliary_evidence={
                **qsa_base.auxiliary_evidence,
                **pcp_aux,
                bad_key: "99",
            },
        )
        verdict = _review7_strict_entry(
            fixture_prov, bad_entry, role="qsa.attention.decode", key=qsa_key
        )
        assert not verdict.passed, (bad_key, verdict.issues)
        assert q4.OPERATOR_POLICY_INVALID in _codes(verdict), (bad_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, bad_entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert q4.OPERATOR_POLICY_INVALID in _codes(serialized_verdict), (
            bad_key,
            serialized_verdict.issues,
        )
    raw_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
        "execution.cp_world_size.note": 1,
    }
    with pytest.raises(ValueError):
        q4.operator_backend_from_dispatch_provenance(
            raw_payload,
            role="qsa.attention.decode",
            layer_scope="qsa_layers",
            phase_scope="phase:decode",
            platform="cuda",
            kernel_id=qsa_base.kernel_id,
            schedule_id=qsa_base.schedule_id,
            accumulator_dtype="float32",
            split_policy=_disabled_split(),
            provenance_source="megatron",
            readback_domain="qwen4_qsa",
            source_producer="qwen4_qsa_runtime",
            auxiliary_evidence=_qsa_aux("qsa.attention.decode", include_generated=False),
        )


def test_review7_p1_2_scalar_backend_alias_four_path_matrix(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    conflicting_aux_cases = (
        {
            "megatron.operator": base.actual_backend,
            "megatron.execution.operator": "torch.reference",
        },
        {
            "megatron.Operator": base.actual_backend,
            "MEGATRON.Execution.Operator": "torch.reference",
        },
        {
            "vime.operator": base.actual_backend,
            "vime.execution.operator": "torch.reference",
        },
        {
            "operator_readback.provenance.operator": base.actual_backend,
            "operator_readback.provenance.execution.operator": "torch.reference",
        },
    )
    for aux_extra in conflicting_aux_cases:
        for ordered in (aux_extra, dict(reversed(list(aux_extra.items())))):
            _review7_assert_four_path_reject(
                fixture_prov,
                base,
                ordered,
                q4.OPERATOR_POLICY_INVALID,
                base_payload=base_payload,
                dispatch_kwargs=dispatch_kwargs,
                readback_kwargs=readback_kwargs,
                make_readback=make_readback,
            )

    for aux_extra in (
        {"megatron.execution.operator": "   "},
        {"vime.operator": "  "},
        {"operator_readback.provenance.execution.operator": "  "},
    ):
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            aux_extra,
            q4.OPERATOR_POLICY_INVALID,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )

    # Raw equivalents reject with the shared scalar-alias messages regardless of
    # key order or hashing.
    for extra, match in (
        (
            {"operator": base.actual_backend, "execution": {"operator": "torch.reference"}},
            "conflicting scalar actual backend",
        ),
        (
            {
                "Operator": base.actual_backend,
                "Execution": {"Operator": "torch.reference", "meta.note": 1},
            },
            "conflicting scalar actual backend",
        ),
        ({"execution": {"operator": "   "}}, "invalid scalar backend"),
        ({"execution": {"Operator": "", "meta.note": 1}}, "invalid scalar backend"),
    ):
        payload = {**base_payload, **extra}
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        with pytest.raises(ValueError, match=match):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )
        with pytest.raises(ValueError, match=match):
            rb.extract_actual_backend(payload, role="gemm")

    # Matching scalar aliases and single non-reference provider tokens remain
    # accepted on all four paths (including hash boundary and JSON roundtrip).
    for aux_extra in (
        {
            "megatron.operator": base.actual_backend,
            "megatron.execution.operator": base.actual_backend,
        },
        {"vime.operator": "vime.backend"},
    ):
        good_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **aux_extra})
        _review7_assert_four_path_accept(fixture_prov, good_entry)

    matching_raw = {
        **base_payload,
        "operator": base.actual_backend,
        "execution": {
            "operator": base.actual_backend,
            "meta.note": 1,
        },
    }
    for record in (
        q4.operator_backend_from_dispatch_provenance(matching_raw, **dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in matching_raw.items() if k != "requested_backend"}),
            **readback_kwargs,
        ),
    ):
        _review7_assert_four_path_accept(fixture_prov, record.entry)
    for record in (
        q4.operator_backend_from_dispatch_provenance(
            base_payload,
            **{
                **dispatch_kwargs,
                "auxiliary_evidence": {
                    "megatron.operator": base.actual_backend,
                    "megatron.execution.operator": base.actual_backend,
                },
            },
        ),
        q4.operator_backend_from_operator_readback(
            make_readback(readback_payload),
            **{
                **readback_kwargs,
                "auxiliary_evidence": {
                    "megatron.operator": base.actual_backend,
                    "megatron.execution.operator": base.actual_backend,
                },
            },
        ),
    ):
        _review7_assert_four_path_accept(fixture_prov, record.entry)


def test_review7_p1_3_descriptor_alias_consistency_before_hash_and_aux(
    fixture_catalog, fixture_prov
):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_common = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=required_aux,
    )
    qsa_dispatch = dict(provenance_source="megatron", **qsa_common)
    qsa_readback = dict(requested_backend=qsa_base.actual_backend, **qsa_common)

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def qsa_payload_without_requested(payload):
        return {k: v for k, v in payload.items() if k != "requested_backend"}

    conflict_extras = (
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "other.v1",
                }
            }
        },
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "other.v1",
                    "meta.note": 1,
                }
            }
        },
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "backend_id": "qwen4.qsa.attention",
                    "Backend_ID": "other.v1",
                    "meta": {"note": 1},
                }
            }
        },
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "semantic.op": "qsa_attention",
                }
            }
        },
        {
            "execution": {
                "operator": {
                    "semantic_op": "attention",
                    "semantic.op": "qsa_attention",
                    "meta.note": 1,
                }
            }
        },
        {"semantic_op": "attention", "semantic.op": "qsa_attention"},
        {
            "semantic_instance": {
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "other.v1",
                "meta.note": 1,
            }
        },
        {
            "semantic_instance": {
                "semantic_op": "attention",
                "semantic.op": "qsa_attention",
                "meta.note": 1,
            }
        },
    )
    for extra in conflict_extras:
        payload = {**qsa_payload, **extra}
        with pytest.raises(ValueError, match="conflicting"):
            q4.operator_backend_from_dispatch_provenance(payload, **qsa_dispatch)
        with pytest.raises(ValueError, match="conflicting"):
            q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_payload_without_requested(payload)), **qsa_readback
            )

    # Hash-triggering meta branches must not change the verdict: the conflicting
    # payload is rejected both before and after flattening would hash it.
    conflict_with_meta = {
        **qsa_payload,
        "execution": {
            "operator": {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "other.v1",
                "meta.note": 1,
            }
        },
    }
    conflict_without_meta = {
        **qsa_payload,
        "execution": {
            "operator": {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "other.v1",
            }
        },
    }
    for payload in (conflict_with_meta, conflict_without_meta):
        with pytest.raises(ValueError, match="conflicting backend_id"):
            q4.operator_backend_from_dispatch_provenance(payload, **qsa_dispatch)

    aux_conflict_cases = (
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
            "vllm.execution.operator.Backend_ID": "other.v1",
        },
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
            "vllm.execution.operator.Backend_ID": "other.v1",
            "vllm.execution.operator.meta.note": "1",
        },
        {
            "vllm.execution.operator.semantic_op": "attention",
            "vllm.execution.operator.semantic.op": "qsa_attention",
        },
        {
            "vllm.semantic_op": "attention",
            "vllm.semantic.op": "qsa_attention",
        },
        {
            "operator_readback.provenance.execution.operator.semantic_op": "attention",
            "operator_readback.provenance.execution.operator.backend_id": "qwen4.qsa.attention",
            "operator_readback.provenance.execution.operator.Backend_ID": "other.v1",
        },
        {
            "vllm.semantic_instance.semantic_op": "attention",
            "vllm.semantic_instance.semantic.op": "qsa_attention",
        },
    )
    for aux_extra in aux_conflict_cases:
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            aux_extra,
            q4.OPERATOR_POLICY_INVALID,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )

    # Consistent descriptor aliases remain accepted across hash boundaries, aux,
    # serialization, and aggregation.
    consistent_descriptor = {
        "execution": {
            "operator": {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "qwen4.qsa.attention",
            }
        }
    }
    consistent_descriptor_hashed = {
        "execution": {
            "operator": {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
                "Backend_ID": "qwen4.qsa.attention",
                "meta.note": 1,
            }
        }
    }
    for extra in (consistent_descriptor, consistent_descriptor_hashed):
        payload = {**base_payload, **extra}
        for record in (
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            ),
        ):
            _review7_assert_four_path_accept(fixture_prov, record.entry)

    consistent_aux = {
        "vllm.execution.operator.semantic_op": "attention",
        "vllm.execution.operator.backend_id": "qwen4.qsa.attention",
        "vllm.execution.operator.Backend_ID": "qwen4.qsa.attention",
        "vllm.execution.operator.meta.note": "1",
    }
    good_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **consistent_aux})
    _review7_assert_four_path_accept(fixture_prov, good_entry)

    qsa_consistent = {**qsa_payload, **consistent_descriptor_hashed}
    for record in (
        q4.operator_backend_from_dispatch_provenance(qsa_consistent, **qsa_dispatch),
        q4.operator_backend_from_operator_readback(
            make_qsa_readback(qsa_payload_without_requested(qsa_consistent)), **qsa_readback
        ),
    ):
        verdict = _review7_strict_entry(
            fixture_prov, record.entry, role="qsa.attention.decode", key=qsa_key
        )
        assert verdict.passed, verdict.issues
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, record.entry).to_json()
        )
        assert q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True).passed

    # Independent descriptor scopes stay isolated; a QSA-prefixed descriptor in
    # another scope cannot exempt a standard-attention semantic_op.
    isolated = {
        **qsa_payload,
        "execution.operator.semantic_op": "attention",
        "semantic.execution.operator.backend_id": "qwen4.qsa.attention",
    }
    assert q4._detect_standard_attention(isolated)
    with pytest.raises(ValueError, match="standard-softmax"):
        q4.operator_backend_from_dispatch_provenance(isolated, **qsa_dispatch)
    with pytest.raises(ValueError, match="standard-softmax"):
        q4.operator_backend_from_operator_readback(
            make_qsa_readback(qsa_payload_without_requested(isolated)), **qsa_readback
        )
    isolated_aux = {
        "vllm.execution.operator.semantic_op": "attention",
        "vllm.semantic.execution.operator.backend_id": "qwen4.qsa.attention",
    }
    isolated_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **isolated_aux})
    isolated_verdict = _review7_strict_entry(fixture_prov, isolated_entry)
    assert q4.OPERATOR_DOMAIN_MISMATCH in _codes(isolated_verdict)


def test_review7_p2_oversized_integer_aux_evidence_fails_closed(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    huge = "9" * 4400

    split_cases = (
        ("vllm.split_kv.actual_split_kv_count", q4.OPERATOR_SPLIT_MISMATCH),
        ("vllm.split_kv.requested_split_kv_size", q4.OPERATOR_SPLIT_MISMATCH),
        ("VLLM.Split_KV.Requested_Split_KV_Size", q4.OPERATOR_SPLIT_MISMATCH),
        ("foo.actual_split_kv_count", q4.OPERATOR_SPLIT_MISMATCH),
    )
    for aux_key, expected_code in split_cases:
        aux_extra = {aux_key: huge}
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            aux_extra,
            expected_code,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )
        relative = (
            aux_key.split(".", 1)[1]
            if aux_key.split(".", 1)[0].lower() in {"vllm", "megatron", "vime", "registry"}
            else aux_key
        )
        raw_payload = {**base_payload, relative: huge}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(raw_payload, **dispatch_kwargs)
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in raw_payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            )

    # Oversized digit strings in other aux integer surfaces also return issues
    # instead of raising Python's integer conversion error.
    for aux_key, expected_code in (
        ("vllm.execution.operator.tp_world_size", q4.TOPOLOGY_MEMBERSHIP),
        ("vllm.execution.operator.prefill_request_count", q4.OPERATOR_PHASE_MISMATCH),
        ("dispatch.pcp_cp_world_size", q4.OPERATOR_PHASE_MISMATCH),
    ):
        entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, aux_key: huge})
        verdict = _review7_strict_entry(fixture_prov, entry)
        assert not verdict.passed
        assert expected_code in _codes(verdict), (aux_key, verdict.issues)
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, "gemm", entry).to_json()
        )
        serialized_verdict = q4.validate_qwen4_runtime_provenance(
            serialized, allow_metadata_only=True
        )
        assert expected_code in _codes(serialized_verdict), (aux_key, serialized_verdict.issues)

    # Huge numeric boundary JSON also fails closed via the verdict path,
    # including values beyond the documented 64-digit bound.
    for malformed_boundaries in (
        f"[0,{huge}]",
        f"[[0,{huge}]]",
        f"[[0,{'9' * 65}]]",
        f"[0,{'9' * 65}]",
    ):
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            {"vllm.split_kv.actual_split_boundaries": malformed_boundaries},
            q4.OPERATOR_SPLIT_MISMATCH,
            base_payload=base_payload,
            dispatch_kwargs=dispatch_kwargs,
            readback_kwargs=readback_kwargs,
            make_readback=make_readback,
        )

    # Oversized serialized @layer keys and matching layer_scope must return
    # verdicts/errors rather than raising Python's int conversion limit.
    huge_key = "gemm@layer=" + huge
    try:
        huge_layer_verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, huge_key, base), allow_metadata_only=True
        )
    except ValueError as exc:
        if "Exceeds the limit" in str(exc):
            raise AssertionError(f"serialized @layer leaked int limit: {exc}") from exc
        raise
    assert not huge_layer_verdict.passed
    assert q4.OPERATOR_LAYER_SCOPE in _codes(huge_layer_verdict)
    huge_layer_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, huge_key, base).to_json()
    )
    huge_layer_serialized_verdict = q4.validate_qwen4_runtime_provenance(
        huge_layer_serialized, allow_metadata_only=True
    )
    assert q4.OPERATOR_LAYER_SCOPE in _codes(huge_layer_serialized_verdict)
    huge_layer_entry = replace(base, layer_scope="layer:" + huge)
    with pytest.raises(ValueError, match="layer selector"):
        q4.aggregate_role_readbacks(
            "gemm", {huge_key: huge_layer_entry}, observed_phases=("decode",)
        )
    with pytest.raises(ValueError, match="invalid layer_scope"):
        q4.operator_backend_from_dispatch_provenance(
            base_payload, **{**dispatch_kwargs, "layer_scope": "layer:" + huge}
        )


_SEMANTIC_EVIDENCE_CONVERGENCE_CASES = (
    (
        "accumulator_dtype_conflict",
        q4.OPERATOR_ACCUMULATOR_DTYPE,
        (
            {"execution": {"operator": {"accumulator_dtype": "float16"}}},
            {"Execution": {"Operator": {"Accumulator_DType": "FLOAT16"}}},
            {"execution.operator.accumulator_dtype": "float16"},
            {"semantic_instance": {"accumulator_dtype": "float16"}},
            {"semantic_instance.acc_dtype": "fp16"},
            {"execution": {"operator": {"details": {"accumulator_dtype": "float16"}}}},
            {"execution.operator.details.accumulator_dtype": "float16"},
            {"deterministic_projection": {"accum_dtype": "fp16"}},
            {
                "execution": {"operator": {"accumulator_dtype": "float16"}},
                "Accumulator_DType": "float16",
            },
        ),
        (
            {"vllm.execution.operator.accumulator_dtype": "float16"},
            {"vllm.semantic_instance.acc_dtype": "fp16"},
            {"vllm.execution.operator.details.accumulator_dtype": "float16"},
            {"operator_readback.provenance.semantic_instance.accumulator_dtype": "float16"},
            {"vllm.deterministic_projection.accum_dtype": "fp16"},
            {
                "vllm.execution.operator.accumulator_dtype": "float16",
                "VLLM.ACCUMULATOR_DTYPE": "fp16",
            },
        ),
        "float32",
    ),
    (
        "kernel_id_conflict",
        q4.OPERATOR_POLICY_MISMATCH,
        (
            {"execution": {"operator": {"kernel_id": "kernel.other.v1"}}},
            {"Execution": {"Operator": {"Kernel_ID": "kernel.other.v1"}}},
            {"semantic_instance": {"kernel_id": "kernel.other.v1"}},
            {"deterministic_projection": {"strict_core_id": "kernel.other.v1"}},
            {"execution": {"operator": {"details": {"core_id": "kernel.other.v1"}}}},
            {
                "execution": {"operator": {"kernel_id": "kernel.other.v1"}},
                "Kernel_ID": "kernel.other.v1",
            },
        ),
        (
            {"vllm.execution.operator.kernel_id": "kernel.other.v1"},
            {"vllm.semantic_instance.kernel_id": "kernel.other.v1"},
            {"vllm.execution.operator.details.core_id": "kernel.other.v1"},
            {
                "operator_readback.provenance.deterministic_projection."
                "strict_core_id": "kernel.other.v1"
            },
            {
                "vllm.execution.operator.kernel_id": "kernel.other.v1",
                "VLLM.SEMANTIC_INSTANCE.KERNEL_ID": "kernel.other.v1",
            },
        ),
        None,
    ),
    (
        "requested_backend_conflict",
        q4.OPERATOR_POLICY_MISMATCH,
        (
            {"execution": {"operator": {"requested_backend": "rl_kernel"}}},
            {"semantic_instance": {"requested_backend": "rl_kernel"}},
            {"deterministic_projection": {"requested_backend": "rl_kernel"}},
            {"execution.operator.requested_backend": "rl_kernel"},
            {
                "execution": {"operator": {"requested_backend": "rl_kernel"}},
                "Requested_Backend": "rl_kernel",
            },
        ),
        (
            {"vllm.execution.operator.requested_backend": "rl_kernel"},
            {"vllm.semantic_instance.requested_backend": "rl_kernel"},
            {"vllm.deterministic_projection.requested_backend": "rl_kernel"},
            {
                "vllm.execution.operator.requested_backend": "rl_kernel",
                "VLLM.REQUESTED_BACKEND": "rl_kernel",
            },
        ),
        None,
    ),
)


@pytest.mark.parametrize(
    "label, expected_code, raw_variants, aux_variants, good_value",
    _SEMANTIC_EVIDENCE_CONVERGENCE_CASES,
)
def test_review7_scalar_evidence_encoding_hash_and_order_convergence(
    fixture_catalog,
    fixture_prov,
    label,
    expected_code,
    raw_variants,
    aux_variants,
    good_value,
):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    for extra in raw_variants:
        for order in itertools.permutations(tuple(extra.items())):
            permuted = {**base_payload, **dict(order)}
            with pytest.raises(ValueError):
                q4.operator_backend_from_dispatch_provenance(permuted, **dispatch_kwargs)
            with pytest.raises(ValueError):
                q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in permuted.items() if k != "requested_backend"}),
                    **readback_kwargs,
                )

    for aux_extra in aux_variants:
        order_signatures = set()
        for order in itertools.permutations(tuple(aux_extra.items())):
            ordered_aux = dict(order)
            entries = [replace(base, auxiliary_evidence={**base.auxiliary_evidence, **ordered_aux})]
            for record in (
                q4.operator_backend_from_dispatch_provenance(
                    base_payload, **{**dispatch_kwargs, "auxiliary_evidence": ordered_aux}
                ),
                q4.operator_backend_from_operator_readback(
                    make_readback(readback_payload),
                    **{**readback_kwargs, "auxiliary_evidence": ordered_aux},
                ),
            ):
                entries.append(record.entry)
            for entry in entries:
                verdict = _review7_strict_entry(fixture_prov, entry)
                assert not verdict.passed, (label, ordered_aux)
                assert expected_code in _codes(verdict), (label, ordered_aux, verdict.issues)
                serialized = q4.Qwen4RuntimeProvenance.from_json(
                    _set_entry(fixture_prov, "gemm", entry).to_json()
                )
                serialized_verdict = q4.validate_qwen4_runtime_provenance(
                    serialized, allow_metadata_only=True
                )
                assert expected_code in _codes(serialized_verdict), (
                    label,
                    ordered_aux,
                    serialized_verdict.issues,
                )
                with pytest.raises(ValueError, match=expected_code):
                    q4.aggregate_role_readbacks(
                        "gemm", {"gemm": entry}, observed_phases=("decode",)
                    )
            base_verdict = _review7_strict_entry(fixture_prov, entries[0])
            order_signatures.add(
                tuple(sorted((issue.code, issue.path) for issue in base_verdict.issues))
            )
        assert len(order_signatures) == 1, (label, aux_extra, order_signatures)

    # Positive equivalents with every encoding remain accepted across all paths.
    good_raw_extras = []
    if good_value is not None:
        good_raw_extras.extend(
            (
                {"execution": {"operator": {"accumulator_dtype": good_value}}},
                {"Execution": {"Operator": {"Accumulator_DType": "FLOAT32"}}},
                {"semantic_instance": {"accumulator_dtype": good_value}},
                {"execution.operator.details.accumulator_dtype": "fp32"},
            )
        )
    elif label == "kernel_id_conflict":
        good_raw_extras.extend(
            (
                {"execution": {"operator": {"kernel_id": base.kernel_id}}},
                {"semantic_instance": {"kernel_id": base.kernel_id}},
                {"execution.operator.details.core_id": base.kernel_id},
                {"Execution": {"Operator": {"Kernel_ID": base.kernel_id}}},
            )
        )
    else:
        good_raw_extras.extend(
            (
                {"execution": {"operator": {"requested_backend": base.actual_backend}}},
                {"semantic_instance": {"requested_backend": base.actual_backend}},
                {"execution.operator.requested_backend": base.actual_backend},
            )
        )
    for extra in good_raw_extras:
        payload = {**base_payload, **extra}
        for record in (
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs),
            q4.operator_backend_from_operator_readback(
                make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                **readback_kwargs,
            ),
        ):
            _review7_assert_four_path_accept(fixture_prov, record.entry)

    if good_value is not None:
        good_aux = {"vllm.semantic_instance.accumulator_dtype": "FLOAT32"}
    elif label == "kernel_id_conflict":
        good_aux = {"vllm.semantic_instance.kernel_id": base.kernel_id}
    else:
        good_aux = {"vllm.semantic_instance.requested_backend": base.actual_backend}
    good_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **good_aux})
    _review7_assert_four_path_accept(fixture_prov, good_entry)


def test_review7_python_equal_alias_types_and_split_evidence_convergence(
    fixture_catalog, fixture_prov
):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    plan = SplitKVExecutionPlan(
        requested_mode=SplitKVMode.DISABLED,
        requested_split_size=None,
        actual_mode=SplitKVMode.DISABLED,
        actual_split_size=None,
        boundaries=((0, 8),),
        merge_order=ReductionOrder.GLOBAL_BLOCK_INDEX,
        downcast_at=DowncastPoint.FINAL_WRITE,
        backend="reference",
        source="contract_exact",
        fallback=False,
    )
    plan_dict = plan.to_dict()

    def plan_with(pairs):
        entry = dict(plan_dict)
        for existing in list(entry):
            if any(existing.lower() == key.lower() for key, _ in pairs):
                entry.pop(existing)
        for key, value in pairs:
            entry[key] = value
        return entry

    invalid_alias_pairs = (
        (("actual_split_kv_count", True), ("Actual_Split_KV_Count", 1)),
        (("actual_split_kv_count", 1), ("Actual_Split_KV_Count", True)),
        (("split_kv_fallback", 0), ("Split_KV_Fallback", False)),
        (("split_kv_fallback", False), ("Split_KV_Fallback", 0)),
        (("actual_split_boundaries", [[False, 4]]), ("Actual_Split_Boundaries", [[0, 4]])),
        (("actual_split_boundaries", [[0, 4]]), ("Actual_Split_Boundaries", [[False, 4]])),
    )
    for first, second in invalid_alias_pairs:
        for ordered in ((first, second), (second, first)):
            payload = {
                **base_payload,
                "actual_split_kv_plans": [plan_with(ordered)],
            }
            with pytest.raises(ValueError):
                q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
            with pytest.raises(ValueError):
                q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                    **readback_kwargs,
                )

    # Equivalent dtype/boolean/int/boundary encodings agree across raw, aux,
    # serialized, and aggregate paths.
    good_plan_payload = {**base_payload, "actual_split_kv_plans": [plan_dict]}
    plan_records = (
        q4.operator_backend_from_dispatch_provenance(good_plan_payload, **dispatch_kwargs),
        q4.operator_backend_from_operator_readback(
            make_readback({k: v for k, v in good_plan_payload.items() if k != "requested_backend"}),
            **readback_kwargs,
        ),
    )
    for record in plan_records:
        _review7_assert_four_path_accept(fixture_prov, record.entry)

    equivalent_aux = (
        {
            "vllm.split_kv.split_kv_accum_dtype": "float32",
            "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
        },
        {
            "vllm.split_kv.actual_split_kv_count": "1",
            "VLLM.SPLIT_KV.ACTUAL_SPLIT_KV_COUNT": "01",
        },
        {
            "vllm.split_kv.split_kv_fallback": "false",
            "VLLM.SPLIT_KV.SPLIT_KV_FALLBACK": "False",
        },
        {
            "vllm.split_kv.actual_split_boundaries": "[[0,8]]",
            "VLLM.SPLIT_KV.ACTUAL_SPLIT_BOUNDARIES": "[[0, 8]]",
        },
    )
    for aux_extra in equivalent_aux:
        entries = [
            replace(
                plan_records[0].entry,
                auxiliary_evidence={
                    **plan_records[0].entry.auxiliary_evidence,
                    **aux_extra,
                },
            )
        ]
        for record in (
            q4.operator_backend_from_dispatch_provenance(
                good_plan_payload,
                **{**dispatch_kwargs, "auxiliary_evidence": aux_extra},
            ),
            q4.operator_backend_from_operator_readback(
                make_readback(
                    {k: v for k, v in good_plan_payload.items() if k != "requested_backend"}
                ),
                **{**readback_kwargs, "auxiliary_evidence": aux_extra},
            ),
        ):
            entries.append(record.entry)
        for entry in entries:
            _review7_assert_four_path_accept(fixture_prov, entry)

    # Conflicts across case aliases reject on every path and aggregate merge.
    conflict_aux = {
        "vllm.split_kv.split_kv_accum_dtype": "float16",
        "VLLM.SPLIT_KV.SPLIT_KV_ACCUM_DTYPE": "fp32",
    }
    _review7_assert_four_path_reject(
        fixture_prov,
        base,
        conflict_aux,
        q4.OPERATOR_POLICY_INVALID,
        base_payload=base_payload,
        dispatch_kwargs=dispatch_kwargs,
        readback_kwargs=readback_kwargs,
        make_readback=make_readback,
    )


def test_review8_p1_cross_source_conflicts_reject_before_hash_and_across_paths(
    fixture_catalog, fixture_prov
):
    # QSA descriptor conflict split across raw provenance and caller aux must
    # reject before hashing can erase either side.
    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_common = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
    )
    qsa_readback_base = dict(requested_backend=qsa_base.actual_backend, **qsa_common)

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def qsa_payload_without_requested(payload):
        return {k: v for k, v in payload.items() if k != "requested_backend"}

    def qsa_adapters(raw_extra, caller_aux):
        payload = {**qsa_payload, **raw_extra}
        auxiliary_evidence = {**required_aux, **caller_aux}
        return (
            lambda: q4.operator_backend_from_dispatch_provenance(
                payload,
                **{
                    **qsa_common,
                    "provenance_source": "megatron",
                    "auxiliary_evidence": auxiliary_evidence,
                },
            ),
            lambda: q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_payload_without_requested(payload)),
                **{**qsa_readback_base, "auxiliary_evidence": auxiliary_evidence},
            ),
        )

    raw_descriptor_conflicts = (
        {"execution": {"operator": {"backend_id": "other.v1"}}},
        {"execution": {"operator": {"backend_id": "other.v1", "meta.note": 1}}},
        {"Execution": {"Operator": {"Backend_ID": "other.v1", "meta.note": 1}}},
        {"execution.operator": {"backend_id": "other.v1", "meta.note": 1}},
    )
    caller_descriptor_conflicts = (
        {
            "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
            "megatron.execution.operator.semantic_op": "attention",
        },
        {
            "megatron.execution.operator.backend_id": "qwen4.qsa.attention",
            "megatron.execution.operator.semantic.op": "attention",
        },
    )
    for raw_extra in raw_descriptor_conflicts:
        for caller_aux in caller_descriptor_conflicts:
            for adapter in qsa_adapters(raw_extra, caller_aux):
                with pytest.raises(ValueError, match="conflicting backend_id"):
                    adapter()

    # Reverse split: raw carries the QSA descriptor inside a hashed subtree and
    # caller aux provides the conflicting value.
    for adapter in qsa_adapters(
        {"execution": {"operator": {"backend_id": "qwen4.qsa.attention", "meta.note": 1}}},
        {"megatron.execution.operator.Backend_ID": "other.v1"},
    ):
        with pytest.raises(ValueError, match="conflicting backend_id"):
            adapter()

    # Consistent cross-source descriptor aliases remain accepted across hash
    # boundaries, serialization, and strict validation.
    consistent_qsa = {
        "execution": {
            "operator": {
                "backend_id": "qwen4.qsa.attention",
                "semantic_op": "attention",
                "meta.note": 1,
            }
        }
    }
    consistent_qsa_aux = {
        "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
        "megatron.execution.operator.semantic_op": "attention",
    }
    for adapter in qsa_adapters(consistent_qsa, consistent_qsa_aux):
        record = adapter()
        verdict = _review7_strict_entry(
            fixture_prov, record.entry, role="qsa.attention.decode", key=qsa_key
        )
        assert verdict.passed, verdict.issues
        serialized = q4.Qwen4RuntimeProvenance.from_json(
            _set_entry(fixture_prov, qsa_key, record.entry).to_json()
        )
        assert q4.validate_qwen4_runtime_provenance(serialized, allow_metadata_only=True).passed

    # Cross-source descriptor conflict in a serialized entry and aggregate entry
    # remains a strict/aggregation failure.
    qsa_conflict_entry = replace(
        qsa_base,
        auxiliary_evidence={
            **qsa_base.auxiliary_evidence,
            **required_aux,
            "megatron.execution.operator.backend_id": "other.v1",
            "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
            "megatron.execution.operator.semantic_op": "attention",
        },
    )
    qsa_verdict = _review7_strict_entry(
        fixture_prov, qsa_conflict_entry, role="qsa.attention.decode", key=qsa_key
    )
    assert not qsa_verdict.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(qsa_verdict)
    qsa_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, qsa_key, qsa_conflict_entry).to_json()
    )
    qsa_serialized_verdict = q4.validate_qwen4_runtime_provenance(
        qsa_serialized, allow_metadata_only=True
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(qsa_serialized_verdict)

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    def gemm_adapters(raw_extra, caller_aux):
        payload = {**base_payload, **raw_extra}
        return (
            lambda: q4.operator_backend_from_dispatch_provenance(
                payload, **{**dispatch_kwargs, "auxiliary_evidence": caller_aux}
            ),
            lambda: q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        **readback_payload,
                        **{k: v for k, v in raw_extra.items() if k != "requested_backend"},
                    }
                ),
                **{**readback_kwargs, "auxiliary_evidence": caller_aux},
            ),
        )

    scalar_conflict_cases = (
        (
            {"execution": {"operator": base.actual_backend}},
            {"megatron.operator": "torch.reference"},
        ),
        (
            {"execution": {"operator": base.actual_backend, "meta.note": 1}},
            {"megatron.operator": "torch.reference"},
        ),
        (
            {"execution": {"operator": "torch.reference", "meta.note": 1}},
            {"megatron.operator": base.actual_backend},
        ),
        (
            {"execution": {"operator": base.actual_backend, "meta.note": 1}},
            {"megatron.execution.operator": "torch.reference"},
        ),
        (
            {"Execution": {"Operator": base.actual_backend, "meta.note": 1}},
            {"vime.operator": "torch.reference"},
        ),
        (
            {"operator": base.actual_backend},
            {"megatron.execution.operator": "torch.reference"},
        ),
    )
    for raw_extra, caller_aux in scalar_conflict_cases:
        for adapter in gemm_adapters(raw_extra, caller_aux):
            with pytest.raises(ValueError, match="conflicting scalar actual backend evidence"):
                adapter()

    # Matching scalar backend aliases across raw and caller aux stay valid;
    # conflicting aliases reject on strict, serialized, and aggregate paths.
    for raw_extra, caller_aux in (
        (
            {"execution": {"operator": base.actual_backend, "meta.note": 1}},
            {"megatron.operator": base.actual_backend},
        ),
        (
            {"operator": base.actual_backend},
            {"megatron.execution.operator": base.actual_backend},
        ),
    ):
        for adapter in gemm_adapters(raw_extra, caller_aux):
            _review7_assert_four_path_accept(fixture_prov, adapter().entry)

    scalar_conflict_entry = replace(
        base,
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "megatron.execution.operator": base.actual_backend,
            "megatron.operator": "torch.reference",
        },
    )
    scalar_verdict = _review7_strict_entry(fixture_prov, scalar_conflict_entry)
    assert not scalar_verdict.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(scalar_verdict)
    scalar_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", scalar_conflict_entry).to_json()
    )
    scalar_serialized_verdict = q4.validate_qwen4_runtime_provenance(
        scalar_serialized, allow_metadata_only=True
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(scalar_serialized_verdict)
    with pytest.raises(ValueError, match=q4.OPERATOR_POLICY_INVALID):
        q4.aggregate_role_readbacks(
            "gemm", {"gemm": scalar_conflict_entry}, observed_phases=("decode",)
        )

    descriptor_conflict_entry = replace(
        base,
        auxiliary_evidence={
            **base.auxiliary_evidence,
            "megatron.execution.operator.backend_id": "other.v1",
            "megatron.execution.operator.Backend_ID": base.actual_backend,
        },
    )
    descriptor_verdict = _review7_strict_entry(fixture_prov, descriptor_conflict_entry)
    assert not descriptor_verdict.passed
    assert q4.OPERATOR_POLICY_INVALID in _codes(descriptor_verdict)
    descriptor_serialized = q4.Qwen4RuntimeProvenance.from_json(
        _set_entry(fixture_prov, "gemm", descriptor_conflict_entry).to_json()
    )
    descriptor_serialized_verdict = q4.validate_qwen4_runtime_provenance(
        descriptor_serialized, allow_metadata_only=True
    )
    assert q4.OPERATOR_POLICY_INVALID in _codes(descriptor_serialized_verdict)
    with pytest.raises(ValueError, match=q4.OPERATOR_POLICY_INVALID):
        q4.aggregate_role_readbacks(
            "gemm", {"gemm": descriptor_conflict_entry}, observed_phases=("decode",)
        )


def test_review8_p2_requested_only_split_size_requires_positive_integer(
    fixture_catalog, fixture_prov
):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    for aux_key in (
        "vllm.requested_split_kv_size",
        "vllm.split_kv.requested_split_kv_size",
        "VLLM.Split_KV.Requested_Split_KV_Size",
    ):
        for size in ("0", "-1"):
            _review7_assert_four_path_reject(
                fixture_prov,
                base,
                {aux_key: size},
                q4.OPERATOR_SPLIT_MISMATCH,
                base_payload=base_payload,
                dispatch_kwargs=dispatch_kwargs,
                readback_kwargs=readback_kwargs,
                make_readback=make_readback,
            )

    for raw_key in ("requested_split_kv_size", "split_kv.requested_split_kv_size"):
        for size in (0, -1):
            payload = {**base_payload, raw_key: size}
            with pytest.raises(ValueError, match="positive int"):
                q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
            with pytest.raises(ValueError, match="positive int"):
                q4.operator_backend_from_operator_readback(
                    make_readback({k: v for k, v in payload.items() if k != "requested_backend"}),
                    **readback_kwargs,
                )

    for aux_extra in (
        {"vllm.requested_split_kv_size": "2"},
        {"vllm.split_kv.requested_split_kv_size": "8"},
    ):
        good_entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **aux_extra})
        _review7_assert_four_path_accept(fixture_prov, good_entry)
        for record in (
            q4.operator_backend_from_dispatch_provenance(
                base_payload, **{**dispatch_kwargs, "auxiliary_evidence": aux_extra}
            ),
            q4.operator_backend_from_operator_readback(
                make_readback(readback_payload),
                **{**readback_kwargs, "auxiliary_evidence": aux_extra},
            ),
        ):
            _review7_assert_four_path_accept(fixture_prov, record.entry)


def test_review9_p1_raw_non_string_descriptor_values_conflict_pre_hash(
    fixture_catalog, fixture_prov
):
    class Op(Enum):
        MATMUL = "matmul"
        ATTENTION = "attention"
        LINEAR = "linear"

    qsa_key = "qsa.attention.decode@phase=decode"
    qsa_base = fixture_prov.operators[qsa_key]
    qsa_payload = {
        "requested_backend": "auto",
        "actual_backend": qsa_base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "attention_phase": "decode",
        "capability": {
            "backend_id": qsa_base.actual_backend,
            "implementation_kind": "production",
        },
        "contract": {},
    }
    required_aux = _qsa_aux("qsa.attention.decode", include_generated=False)
    qsa_common = dict(
        role="qsa.attention.decode",
        layer_scope="qsa_layers",
        phase_scope="phase:decode",
        platform="cuda",
        kernel_id=qsa_base.kernel_id,
        schedule_id=qsa_base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split(),
        production_ready=True,
        reference_only=False,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
    )
    qsa_readback_base = dict(requested_backend=qsa_base.actual_backend, **qsa_common)

    def make_qsa_readback(prov):
        return SimpleNamespace(
            framework="vime",
            target="training",
            module="m",
            case_id="c",
            implementation="rl_kernel",
            backend_id=qsa_base.actual_backend,
            call_count=1,
            execution_mode="eager",
            provenance=prov,
        )

    def qsa_payload_without_requested(payload):
        return {k: v for k, v in payload.items() if k != "requested_backend"}

    def qsa_adapters(raw_extra, caller_aux):
        payload = {**qsa_payload, **raw_extra}
        auxiliary_evidence = {**required_aux, **caller_aux}
        return (
            lambda: q4.operator_backend_from_dispatch_provenance(
                payload,
                **{
                    **qsa_common,
                    "provenance_source": "megatron",
                    "auxiliary_evidence": auxiliary_evidence,
                },
            ),
            lambda: q4.operator_backend_from_operator_readback(
                make_qsa_readback(qsa_payload_without_requested(payload)),
                **{**qsa_readback_base, "auxiliary_evidence": auxiliary_evidence},
            ),
        )

    qsa_caller_aux = {
        "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
        "megatron.execution.operator.semantic.op": "attention",
    }
    qsa_conflict_values = (
        Op.MATMUL,
        1,
    )
    for value in qsa_conflict_values:
        for meta in (False, True):
            meta_fields = {"meta.note": 1} if meta else {}
            for raw_extra in (
                {"execution": {"operator": {"semantic_op": value, **meta_fields}}},
                {"execution": {"operator": {"semantic.op": value, **meta_fields}}},
                {
                    "execution.operator.semantic_op": value,
                    **({"execution.operator.meta.note": 1} if meta else {}),
                },
            ):
                for adapter in qsa_adapters(raw_extra, qsa_caller_aux):
                    with pytest.raises(ValueError, match="conflicting semantic_op aliases"):
                        adapter()

    # Reverse split with a non-string caller auxiliary descriptor value.
    for aux_value in (Op.MATMUL, 1):
        for meta in (False, True):
            raw_descriptor = {
                "semantic_op": "attention",
                "backend_id": "qwen4.qsa.attention",
            }
            if meta:
                raw_descriptor["meta.note"] = 1
            caller_aux = {
                "megatron.execution.operator.Backend_ID": "qwen4.qsa.attention",
                "megatron.execution.operator.semantic.op": aux_value,
            }
            for adapter in qsa_adapters({"execution": {"operator": raw_descriptor}}, caller_aux):
                with pytest.raises(ValueError, match="conflicting semantic_op aliases"):
                    adapter()

    # Unsupported raw descriptor value types fail closed before hashing.
    for unsupported in (object(), {"nested": 1}, [1]):
        for meta in (False, True):
            raw_descriptor = {"semantic_op": unsupported}
            if meta:
                raw_descriptor["meta.note"] = 1
            for adapter in qsa_adapters(
                {"execution": {"operator": raw_descriptor}}, qsa_caller_aux
            ):
                with pytest.raises(ValueError, match="unsupported .*value type"):
                    adapter()

    # Non-string scalar values at other recognized standard-attention
    # indicator fields also normalize before hashing instead of being dropped.
    class StandardAttentionValue(Enum):
        INTERFACE = "vllm.attention.forward"
        LAYOUT = "vllm_paged_kv"
        BACKEND = "flashinfer"
        IDENTITY = "rlkernel.attention.reference.v1"

    standard_indicator_extras = (
        {"execution": {"operator": {"interface": StandardAttentionValue.INTERFACE}}},
        {
            "execution": {
                "operator": {
                    "interface": StandardAttentionValue.INTERFACE,
                    "meta.note": 1,
                }
            }
        },
        {"semantic_instance": {"interface": StandardAttentionValue.INTERFACE}},
        {
            "execution": {
                "operator": {
                    "framework.layout": StandardAttentionValue.LAYOUT,
                    "meta.note": 1,
                }
            }
        },
        {"execution": {"operator": {"attention.backend": StandardAttentionValue.BACKEND}}},
        {
            "execution": {
                "operator": {
                    "identity": StandardAttentionValue.IDENTITY,
                    "meta.note": 1,
                }
            }
        },
        {"execution": {"operator": {"interface": "vllm.attention.forward", "meta.note": 1}}},
        {"semantic_instance": {"interface": "vllm.attention.forward"}},
    )
    for raw_extra in standard_indicator_extras:
        for adapter in qsa_adapters(raw_extra, qsa_caller_aux):
            with pytest.raises(ValueError, match="standard-softmax"):
                adapter()

    # Same-value controls match string semantics across hash, adapter, strict,
    # and JSON roundtrip paths.
    for semantic_op in (Op.ATTENTION, "attention"):
        for meta in (False, True):
            raw_descriptor = {
                "semantic_op": semantic_op,
                "backend_id": "qwen4.qsa.attention",
            }
            if meta:
                raw_descriptor["meta.note"] = 1
            for adapter in qsa_adapters(
                {"execution": {"operator": raw_descriptor}}, qsa_caller_aux
            ):
                record = adapter()
                verdict = _review7_strict_entry(
                    fixture_prov, record.entry, role="qsa.attention.decode", key=qsa_key
                )
                assert verdict.passed, verdict.issues
                serialized = q4.Qwen4RuntimeProvenance.from_json(
                    _set_entry(fixture_prov, qsa_key, record.entry).to_json()
                )
                assert q4.validate_qwen4_runtime_provenance(
                    serialized, allow_metadata_only=True
                ).passed

    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}

    def gemm_adapters(raw_extra, caller_aux):
        payload = {**base_payload, **raw_extra}
        return (
            lambda: q4.operator_backend_from_dispatch_provenance(
                payload, **{**dispatch_kwargs, "auxiliary_evidence": caller_aux}
            ),
            lambda: q4.operator_backend_from_operator_readback(
                make_readback(
                    {
                        **readback_payload,
                        **{k: v for k, v in raw_extra.items() if k != "requested_backend"},
                    }
                ),
                **{**readback_kwargs, "auxiliary_evidence": caller_aux},
            ),
        )

    gemm_caller_aux = {"megatron.execution.operator.semantic.op": "linear"}
    for value in qsa_conflict_values:
        for meta in (False, True):
            meta_fields = {"meta.note": 1} if meta else {}
            for raw_extra in (
                {"execution": {"operator": {"semantic_op": value, **meta_fields}}},
                {"execution": {"operator": {"semantic.op": value, **meta_fields}}},
            ):
                for adapter in gemm_adapters(raw_extra, gemm_caller_aux):
                    with pytest.raises(ValueError, match="conflicting semantic_op aliases"):
                        adapter()

    # Matching enum/int descriptor values flatten like strings and remain valid
    # across adapters, JSON roundtrip, aggregation, and post-merge metadata strict.
    for raw_value, aux_value in (
        (Op.LINEAR, "linear"),
        (1, "1"),
        ("linear", "linear"),
    ):
        for meta in (False, True):
            raw_descriptor = {"semantic_op": raw_value}
            if meta:
                raw_descriptor["meta.note"] = 1
            caller_aux = {
                "megatron.execution.operator.semantic.op": aux_value,
            }
            for adapter in gemm_adapters({"execution": {"operator": raw_descriptor}}, caller_aux):
                record = adapter()
                _review7_assert_four_path_accept(fixture_prov, record.entry)


def test_review10_aux_scalar_backend_reference_placeholder_and_slot_matrix(
    fixture_catalog, fixture_prov
):
    base = fixture_prov.operators["gemm"]
    for aux_key in (
        "operator",
        "execution.operator",
        "megatron.operator",
        "vime.execution.operator",
        "registry.operator",
        "vllm.execution.operator",
        "operator_readback.provenance.operator",
        "operator_readback.provenance.execution.operator",
    ):
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            {aux_key: "torch.reference"},
            q4.OPERATOR_REFERENCE_ONLY,
        )
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            {aux_key: "unknown"},
            q4.OPERATOR_PLACEHOLDER,
        )
        _review7_assert_four_path_reject(
            fixture_prov,
            base,
            {aux_key: "   "},
            q4.OPERATOR_POLICY_INVALID,
        )

    for aux_extra in (
        {
            "megatron.operator": "other.v1",
            "megatron.operator.actual_backend": base.actual_backend,
        },
        {
            "vime.execution.operator": "other.v1",
            "vime.execution.operator.actual_backend": base.actual_backend,
        },
        {
            "operator": "other.v1",
            "operator.actual_backend": base.actual_backend,
        },
    ):
        _review7_assert_four_path_reject(fixture_prov, base, aux_extra, q4.OPERATOR_POLICY_MISMATCH)

    for aux_extra in (
        {
            "megatron.operator": base.actual_backend,
            "megatron.operator.actual_backend": base.actual_backend,
        },
        {
            "vime.execution.operator": base.actual_backend,
            "vime.execution.operator.actual_backend": base.actual_backend,
        },
        {"vime.operator": "vime.backend"},
    ):
        entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, **aux_extra})
        _review7_assert_four_path_accept(fixture_prov, entry)


def test_review10_raw_scalar_bypass_rejected_across_adapters(fixture_catalog, fixture_prov):
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    for raw_extra in (
        {"operator": "torch.reference"},
        {"execution": {"operator": "torch.reference"}},
        {"operator": "unknown"},
        {"execution": {"operator": "unknown"}},
        {"operator": "a.v1", "operator.actual_backend": base.actual_backend},
    ):
        payload = {**base_payload, **raw_extra}
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
        readback_payload = {k: v for k, v in payload.items() if k != "requested_backend"}
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback(readback_payload), **readback_kwargs
            )
        with pytest.raises(ValueError):
            rb.extract_actual_backend(payload, role="gemm")


def test_review10_real_wrapper_and_provider_scalar_shapes_remain_strict_valid(
    fixture_catalog, fixture_prov
):
    base, base_payload, dispatch_kwargs, _, _ = _review5_gemm_bundle(fixture_prov)
    payload = {
        **base_payload,
        "interface": "vllm.qwen3.mlp.forward",
        "operator": "rlkernel.ffn.qwen3.deterministic.v1",
        "fallback": False,
        "execution": {
            "actual_backend": "rlkernel.cuda.det_gemm_swiglu",
            "gemm_backend": base.actual_backend,
            "runtime_platform": "cuda",
        },
    }
    record = q4.operator_backend_from_dispatch_provenance(payload, **dispatch_kwargs)
    assert record.entry.actual_backend == base.actual_backend
    assert record.entry.auxiliary_evidence["megatron.execution.actual_backend"] == (
        "rlkernel.cuda.det_gemm_swiglu"
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues


def test_review10_blank_reason_rejections_all_entrypoints(
    fixture_catalog, fixture_prov, monkeypatch
):
    base = fixture_prov.operators["gemm"]
    for blank in ("", " ", "\t"):
        with pytest.raises(ValueError):
            replace(base, fallback_reasons=(blank,))
        with pytest.raises(ValueError):
            replace(base, prior_rejections=(blank,))
        with pytest.raises(ValueError):
            q4.Qwen4OperatorEntry.from_dict({**base.to_dict(), "fallback_reasons": [blank]})
        with pytest.raises(ValueError):
            q4.Qwen4OperatorEntry.from_dict({**base.to_dict(), "prior_rejections": [blank]})
        with pytest.raises(ValueError):
            replace(_disabled_split(), fallback_reasons=(blank,))
        with pytest.raises(ValueError):
            rb.SplitPolicyReadback.from_dict(
                {**_disabled_split().to_dict(), "fallback_reasons": [blank]}
            )
    base, base_payload, dispatch_kwargs, readback_kwargs, make_readback = _review5_gemm_bundle(
        fixture_prov
    )
    readback_payload = {k: v for k, v in base_payload.items() if k != "requested_backend"}
    for blank in ("", " ", "\t"):
        with pytest.raises(ValueError):
            q4.operator_backend_from_dispatch_provenance(
                {**base_payload, "fallback_reasons": [blank]}, **dispatch_kwargs
            )
        with pytest.raises(ValueError):
            q4.operator_backend_from_operator_readback(
                make_readback({**readback_payload, "prior_rejections": [blank]}),
                **readback_kwargs,
            )
    from rl_engine.ops.gemm import det_gemm as gemm_mod

    monkeypatch.setattr(gemm_mod, "det_gemm_backend_id", lambda: "rlkernel.det_gemm.sm90.v1")
    monkeypatch.setattr(gemm_mod, "det_gemm_fallback_reason", lambda: None)
    for blank in ("", " ", "\t"):
        with pytest.raises(ValueError):
            q4.operator_backend_from_gemm_backend(
                role="gemm",
                layer_scope="all_layers",
                phase_scope="all",
                platform="cuda",
                kernel_id=base.kernel_id,
                schedule_id=base.schedule_id,
                accumulator_dtype="float32",
                split_policy=_disabled_split(),
                requested_backend="auto",
                fallback=False,
                fallback_reasons=(blank,),
                production_ready=True,
                reference_only=False,
                gemm_sm90_probe=lambda: True,
            )


def test_review10_aux_fallback_policy_whitelist_and_false_like(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    policy_true = ("true", "1", "yes", "error", "strict", "forbid")
    false_like = (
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
        "[]",
        "{}",
    )
    for key in sorted(rb.FALLBACK_POLICY_KEYS):
        for value in (*policy_true, *false_like):
            entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, key: value})
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
            )
            assert q4.OPERATOR_FALLBACK not in _codes(verdict), (key, value, verdict.issues)
            assert verdict.passed, (key, value, verdict.issues)
    for key in (
        "fallback",
        "fallback_used",
        "used_fallback",
        "backend_fallback",
        "fallback_occurred",
    ):
        for value in policy_true:
            entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, key: value})
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
            )
            assert q4.OPERATOR_FALLBACK in _codes(verdict), (key, value, verdict.issues)
        for value in false_like:
            entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, key: value})
            verdict = q4.validate_qwen4_runtime_provenance(
                _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
            )
            assert q4.OPERATOR_FALLBACK not in _codes(verdict), (key, value, verdict.issues)
            assert verdict.passed, (key, value, verdict.issues)
    sentinel_entry = replace(
        base, auxiliary_evidence={**base.auxiliary_evidence, "x": "used_fallback"}
    )
    assert q4.OPERATOR_FALLBACK in _codes(
        q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", sentinel_entry), allow_metadata_only=True
        )
    )

    _, base_payload, dispatch_kwargs, _, _ = _review5_gemm_bundle(fixture_prov)
    policy_payload = {
        **base_payload,
        "allow_fallback": True,
        "fallback_policy": "error",
        "no_fallback": "enabled",
    }
    record = q4.operator_backend_from_dispatch_provenance(policy_payload, **dispatch_kwargs)
    assert record.entry.fallback is False
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", record.entry), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues
    with pytest.raises(ValueError, match="fallback"):
        q4.operator_backend_from_dispatch_provenance(
            {**base_payload, "fallback_policy": {"fallback": True}}, **dispatch_kwargs
        )


def test_review10_route_target_closed_allowlist(fixture_catalog, fixture_prov):
    base = fixture_prov.operators["gemm"]
    metrics_entry = replace(
        base, auxiliary_evidence={**base.auxiliary_evidence, "metrics.target": "rollout"}
    )
    verdict = q4.validate_qwen4_runtime_provenance(
        _set_entry(fixture_prov, "gemm", metrics_entry), allow_metadata_only=True
    )
    assert verdict.passed, verdict.issues
    for key in (
        "semantic.target",
        "dispatch.target",
        "operator_readback.target",
        "vime.provider.target",
        "vime.linear_logp.target",
        "megatron.provider.target",
        "operator_readback.provenance.linear_logp.target",
        "vime.execution.provider_target",
        "semantic_instance.target",
    ):
        entry = replace(base, auxiliary_evidence={**base.auxiliary_evidence, key: "rollout"})
        verdict = q4.validate_qwen4_runtime_provenance(
            _set_entry(fixture_prov, "gemm", entry), allow_metadata_only=True
        )
        assert q4.OPERATOR_ROUTE_MISMATCH in _codes(verdict), (key, verdict.issues)


def test_review10_typed_unresolved_backend_and_probe_exception_scope(
    fixture_catalog, fixture_prov, monkeypatch
):
    assert issubclass(rb.ActualBackendUnresolvedError, ValueError)
    with pytest.raises(rb.ActualBackendUnresolvedError):
        rb.extract_actual_backend({}, role="gemm")
    base, _, _, readback_kwargs, make_readback = _review5_gemm_bundle(fixture_prov)
    minimal = {
        "platform": "cuda",
        "fallback": False,
    }
    record = q4.operator_backend_from_operator_readback(
        make_readback({**minimal, "target": "training"}),
        **readback_kwargs,
    )
    assert record.entry.actual_backend == base.actual_backend
    assert record.entry.auxiliary_evidence["operator_readback.actual_backend_source"] == (
        "readback.backend_id"
    )
    with pytest.raises(ValueError, match="conflicting scalar actual backend evidence"):
        q4.operator_backend_from_operator_readback(
            make_readback(
                {
                    **minimal,
                    "target": "training",
                    "operator": base.actual_backend,
                    "Operator": "torch.reference",
                }
            ),
            **readback_kwargs,
        )

    import sys
    import types

    import rl_engine.backends as backends_package

    fake_module = types.ModuleType("rl_engine.backends.extension")

    def runtime_boom():
        raise RuntimeError("missing extension entrypoint")

    def value_boom():
        raise ValueError("unexpected probe failure")

    fake_module._C = types.SimpleNamespace(det_gemm_sm90_compiled=runtime_boom)
    fake_module._EXT_AVAILABLE = True
    monkeypatch.setitem(sys.modules, "rl_engine.backends.extension", fake_module)
    monkeypatch.setattr(backends_package, "extension", fake_module, raising=False)
    assert q4._default_sm90_probe() is False
    fake_module._C = types.SimpleNamespace(det_gemm_sm90_compiled=value_boom)
    with pytest.raises(ValueError, match="unexpected probe failure"):
        q4._default_sm90_probe()
