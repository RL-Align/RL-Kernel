# SPDX-License-Identifier: Apache-2.0
"""Shared Qwen4 runtime provenance test helpers and fixtures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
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


def _gdn_layer(layer_id, **overrides):
    values = dict(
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
    values.update(overrides)
    return q4.GDNLayerReadback(**values)


def _qsa_layer(layer_id, **overrides):
    values = dict(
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
        kv_tensors=(_meta((2, 4, 2, 256)), _meta((2, 4, 2, 256))),
        kv_packed=None,
        kv_scales=None,
        indexer_cache=_meta((2, 1, 128)),
    )
    values.update(overrides)
    return q4.QSALayerReadback(**values)


def _gdn_layers():
    layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        layers.append(_gdn_layer(layer_id))
    return tuple(layers)


def _qsa_layers_bf16():
    layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        layers.append(_qsa_layer(layer_id))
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
        aux.update({"qsa.readback_domain": "qwen4_qsa", "qsa.producer": "qwen4_qsa_runtime"})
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


def _nvfp4_paged_layers(*, recipe="e4m3-per16/rounding-v1", tensor_shape=(2, 4, 2, 144)):
    layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        layers.append(
            _qsa_layer(
                layer_id,
                kv_cache_dtype="nvfp4",
                kv_cache_layout="vllm_nvfp4_paged_row",
                kv_axis_order="pages_page_kvheads_row",
                quant_scale_rounding_id=recipe,
                scale_dtype="e4m3fn",
                scale_group_size=16,
                kv_tensors=(_meta(tensor_shape, dtype="uint8"), _meta(tensor_shape, dtype="uint8")),
            )
        )
    return layers


def _training_fp4_layers(*, dequant_dtype="bfloat16", packed_one_of=False, kv_packed=None):
    layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        packed = kv_packed
        if packed is None and packed_one_of:
            packed = (_meta((1, 2, 128), dtype="uint8"), _meta((1, 2, 128), dtype="uint8"))
        layers.append(
            _qsa_layer(
                layer_id,
                kv_cache_dtype="nvfp4",
                kv_cache_layout="training_fp4_roundtrip",
                kv_axis_order="tokens_kvheads_head",
                indexer_cache_layout="training_recorded",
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
                indexer_cache=None,
            )
        )
    return layers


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
                role, layer_scope=f"layer:{layer_id}", phase_scope=phase_scope, catalog=catalog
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


def _review5_gemm_bundle(fixture_prov):
    base = fixture_prov.operators["gemm"]
    payload = {
        "requested_backend": base.actual_backend,
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {"backend_id": base.actual_backend, "implementation_kind": "production"},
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
                make_readback(readback_payload), **{**rk, "auxiliary_evidence": aux_extra}
            ),
        ):
            candidate_verdict = _review7_strict_entry(
                fixture_prov, record.entry, role=role, key=key
            )
            assert not candidate_verdict.passed, (aux_extra, candidate_verdict.issues)
            assert expected_code in _codes(candidate_verdict), (aux_extra, candidate_verdict.issues)
            with pytest.raises(ValueError, match=expected_code):
                q4.aggregate_role_readbacks(
                    role, {key: record.entry}, observed_phases=observed_phases
                )
    return entry


def _review7_assert_four_path_accept(
    fixture_prov, entry, *, role="gemm", key="gemm", observed_phases=("decode",)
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


def _serialized(prov, key=None, entry=None):
    target = prov if entry is None else _set_entry(prov, key, entry)
    return q4.Qwen4RuntimeProvenance.from_json(target.to_json())


def _serialized_code(prov, key, entry, code):
    verdict = _strict(_serialized(prov, key, entry))
    assert code in _codes(verdict), verdict.issues
    return verdict


def _four_path_reject_bundle(fixture_prov, bundle, aux_extra, code, **kwargs):
    base, base_payload, dk, rk, make = bundle
    return _review7_assert_four_path_reject(
        fixture_prov,
        base,
        aux_extra,
        code,
        base_payload=base_payload,
        dispatch_kwargs=dk,
        readback_kwargs=rk,
        make_readback=make,
        **kwargs,
    )


def _four_path_accept_bundle(fixture_prov, bundle, entry, **kwargs):
    return _review7_assert_four_path_accept(fixture_prov, entry, **kwargs)


def _bundle_ctx(fixture_prov):
    bundle = _review5_gemm_bundle(fixture_prov)
    base, base_payload, dk, rk, make = bundle
    return bundle, _Ctx(fixture_prov, base, dk=dk, rk=rk, make=make)


_OMIT = object()


def _ready_ctx(fixture_prov, key="gemm", base=None, *, make=None):
    base = fixture_prov.operators[key] if base is None else base
    return _Ctx(
        fixture_prov,
        base,
        key,
        dk=_dispatch_kwargs(base, production_ready=True, reference_only=False),
        rk=_readback_kwargs(base, production_ready=True, reference_only=False),
        make=make,
    )


def _qsa_dispatch_kwargs(
    base,
    role="qsa.attention.decode",
    *,
    split_policy=_OMIT,
    phase_scope="phase:decode",
    include_aux=True,
    **overrides,
):
    values = dict(
        role=role,
        layer_scope="qsa_layers",
        phase_scope=phase_scope,
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split() if split_policy is _OMIT else split_policy,
        provenance_source="registry",
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    if "auxiliary_evidence" not in overrides and not include_aux:
        values.pop("auxiliary_evidence", None)
    values.update(overrides)
    return values


def _qsa_readback_kwargs(
    base,
    role="qsa.attention.decode",
    *,
    split_policy=_OMIT,
    phase_scope="phase:decode",
    include_aux=True,
    **overrides,
):
    values = dict(
        role=role,
        layer_scope="qsa_layers",
        phase_scope=phase_scope,
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        split_policy=_disabled_split() if split_policy is _OMIT else split_policy,
        requested_backend=base.actual_backend,
        readback_domain="qwen4_qsa",
        source_producer="qwen4_qsa_runtime",
        auxiliary_evidence=_qsa_aux(role, include_generated=False),
    )
    if "auxiliary_evidence" not in overrides and not include_aux:
        values.pop("auxiliary_evidence", None)
    values.update(overrides)
    return values


def _qsa_source(base, **overrides):
    payload = _source_payload(
        base,
        attention_phase="decode",
        capability={"backend_id": base.actual_backend, "implementation_kind": "production"},
        contract={},
    )
    payload.update(overrides)
    return payload


def _qsa_ctx(
    fixture_prov,
    key="qsa.attention.decode@phase=decode",
    *,
    base=None,
    provenance_source="megatron",
    ready=True,
    include_aux=True,
):
    base = fixture_prov.operators[key] if base is None else base
    extra = {"production_ready": True, "reference_only": False} if ready else {}
    return _Ctx(
        fixture_prov,
        base,
        key=key,
        dk=_qsa_dispatch_kwargs(
            base, provenance_source=provenance_source, include_aux=include_aux, **extra
        ),
        rk=_qsa_readback_kwargs(base, include_aux=include_aux, **extra),
    )


class _Ctx:
    def __init__(self, fixture_prov, base=None, key="gemm", *, dk=None, rk=None, make=None):
        self.prov = fixture_prov
        self.key = key
        self.base = fixture_prov.operators[key] if base is None else base
        self.dk = _dispatch_kwargs(self.base) if dk is None else dk
        self.rk = _readback_kwargs(self.base) if rk is None else rk
        self.make = _bind_make_readback(self.base) if make is None else make

    @staticmethod
    def _strip(payload):
        if isinstance(payload, Mapping) and "requested_backend" in payload:
            return {k: v for k, v in payload.items() if k != "requested_backend"}
        return payload

    def strict(self, entry, key=None):
        return _strict_entry(self.prov, self.key if key is None else key, entry)

    def passed(self, entry, key=None):
        return _assert_passed(self.strict(entry, key))

    def passed_prov(self, prov):
        return _assert_passed(_strict(prov))

    def code(self, entry, expected, key=None):
        return _assert_entry_code(self.prov, self.key if key is None else key, entry, expected)

    def dispatch(self, payload, **overrides):
        return _dispatch(payload, {**self.dk, **overrides})

    def readback(self, payload, **overrides):
        return _readback(self.make, self._strip(payload), {**self.rk, **overrides})

    def both(self, payload, **overrides):
        return self.dispatch(payload, **overrides), self.readback(payload, **overrides)

    def reject_dispatch(self, payload, match=None, **overrides):
        _raises_dispatch(payload, {**self.dk, **overrides}, match=match)

    def reject_readback(self, payload, match=None, **overrides):
        _raises_readback(self.make, self._strip(payload), {**self.rk, **overrides}, match=match)

    def reject_both(self, payload, match=None, **overrides):
        self.reject_dispatch(payload, match=match, **overrides)
        self.reject_readback(payload, match=match, **overrides)

    def aux_code(self, aux, expected):
        verdict = self.strict(_with_aux(self.base, aux))
        assert expected in _codes(verdict), verdict.issues
        return verdict


def _dispatch_kwargs(
    base, *, split_policy="default", production_ready=_OMIT, reference_only=_OMIT, **overrides
):
    values = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        provenance_source="megatron",
    )
    if split_policy == "default":
        values["split_policy"] = _disabled_split()
    elif split_policy is not _OMIT:
        values["split_policy"] = split_policy
    if production_ready is not _OMIT:
        values["production_ready"] = production_ready
    if reference_only is not _OMIT:
        values["reference_only"] = reference_only
    values.update(overrides)
    return values


def _readback_kwargs(
    base, *, split_policy="default", production_ready=_OMIT, reference_only=_OMIT, **overrides
):
    values = dict(
        role="gemm",
        layer_scope="all_layers",
        phase_scope="all",
        platform="cuda",
        kernel_id=base.kernel_id,
        schedule_id=base.schedule_id,
        accumulator_dtype="float32",
        requested_backend=base.actual_backend,
    )
    if split_policy == "default":
        values["split_policy"] = _disabled_split()
    elif split_policy is not _OMIT:
        values["split_policy"] = split_policy
    if production_ready is not _OMIT:
        values["production_ready"] = production_ready
    if reference_only is not _OMIT:
        values["reference_only"] = reference_only
    values.update(overrides)
    return values


def _bind_readback_kwargs(base):
    return lambda **overrides: _readback_kwargs(base, **overrides)


def _make_readback(prov, *, backend_id, **overrides):
    values = dict(
        framework="vime",
        target="training",
        module="m",
        case_id="c",
        implementation="rl_kernel",
        backend_id=backend_id,
        call_count=1,
        execution_mode="eager",
        provenance=prov,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _bind_make_readback(base):
    return lambda prov, **overrides: _make_readback(
        prov, backend_id=base.actual_backend, **overrides
    )


def _registry_payload(base, *, implementation_kind="production", **overrides):
    payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
        "capability": {
            "backend_id": base.actual_backend,
            "implementation_kind": implementation_kind,
        },
        "contract": {},
    }
    payload.update(overrides)
    return payload


def _strict(prov, *, allow_metadata_only=True, **kwargs):
    return q4.validate_qwen4_runtime_provenance(
        prov, allow_metadata_only=allow_metadata_only, **kwargs
    )


def _strict_entry(prov, key, entry, **kwargs):
    return _strict(_set_entry(prov, key, entry), **kwargs)


def _assert_entry_code(prov, key, entry, code, **kwargs):
    verdict = _strict_entry(prov, key, entry, **kwargs)
    assert code in _codes(verdict), verdict.issues
    return verdict


def _assert_code(prov, code, **kwargs):
    verdict = _strict(prov, **kwargs)
    assert code in _codes(verdict), verdict.issues
    return verdict


def _assert_passed(verdict):
    assert verdict.passed, verdict.issues
    return verdict


def _replace_aux(entry, aux):
    return replace(entry, auxiliary_evidence=aux)


def _rb_doc(base, *, backend_id=None, **overrides):
    return _make_readback(
        _readback_payload(base, **overrides),
        backend_id=base.actual_backend if backend_id is None else backend_id,
    )


def _with_aux(entry, *updates):
    merged = dict(entry.auxiliary_evidence)
    for update in updates:
        if isinstance(update, Mapping):
            merged.update(update)
        else:
            key, value = update
            merged[key] = value
    return replace(entry, auxiliary_evidence=merged)


def _assert_agg_raise(role, entries, match=None, phases=("decode",)):
    _raises_value_error(
        q4.aggregate_role_readbacks, role, entries, observed_phases=phases, match=match
    )


def _resolve_case_value(base, value):
    if value == "@kernel_id":
        return base.kernel_id
    if value == "@schedule_id":
        return base.schedule_id
    if value == "@actual_backend":
        return base.actual_backend
    return value


def _assert_aux_cases(prov, base, cases, *, key="gemm"):
    for aux, code in cases:
        verdict = _strict_entry(prov, key, _with_aux(base, aux))
        assert code in _codes(verdict), (aux, code, verdict.issues)
        assert not verdict.passed


def _bind_adapters(base, dispatch_kwargs=None, readback_kwargs=None):
    dk = _dispatch_kwargs(base) if dispatch_kwargs is None else dispatch_kwargs
    rk = _readback_kwargs(base) if readback_kwargs is None else readback_kwargs

    def dispatch(payload, **overrides):
        return q4.operator_backend_from_dispatch_provenance(payload, **{**dk, **overrides})

    def readback(payload, **overrides):
        prov = {k: v for k, v in payload.items() if k != "requested_backend"}
        return q4.operator_backend_from_operator_readback(
            _make_readback(prov, backend_id=base.actual_backend), **{**rk, **overrides}
        )

    return dispatch, readback


def _kwdict_from_keywords(keywords):
    pass


def _dispatch(payload, kwargs):
    return q4.operator_backend_from_dispatch_provenance(payload, **kwargs)


def _readback(make_readback, payload, kwargs):
    return q4.operator_backend_from_operator_readback(make_readback(payload), **kwargs)


def _direct_readback(base, payload, kwargs):
    return q4.operator_backend_from_operator_readback(
        _make_readback(payload, backend_id=base.actual_backend), **kwargs
    )


def _raises_dispatch(payload, kwargs, match=None):
    _raises_value_error(
        q4.operator_backend_from_dispatch_provenance, payload, match=match, **kwargs
    )


def _raises_readback(make_readback, payload, kwargs, match=None):
    _raises_value_error(
        q4.operator_backend_from_operator_readback, make_readback(payload), match=match, **kwargs
    )


def _raises_direct_readback(base, payload, kwargs, match=None):
    _raises_value_error(
        q4.operator_backend_from_operator_readback,
        _make_readback(payload, backend_id=base.actual_backend),
        match=match,
        **kwargs,
    )


def _raises_value_error(fn, *args, match=None, **kwargs):
    with pytest.raises(ValueError, match=match):
        fn(*args, **kwargs)


def _split_plan(*, active=False, disabled=False, **overrides):
    from rl_engine.contracts.operators.attention import (
        DowncastPoint,
        ReductionOrder,
        SplitKVExecutionPlan,
        SplitKVMode,
    )

    if active:
        values = dict(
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
    elif disabled:
        values = dict(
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
    else:
        values = {}
    values.update(overrides)
    return SplitKVExecutionPlan(**values)


def _source_payload(base, **overrides):
    payload = {
        "requested_backend": "auto",
        "actual_backend": base.actual_backend,
        "platform": "cuda",
        "fallback": False,
    }
    payload.update(overrides)
    return payload


def _readback_payload(base, **overrides):
    payload = {"platform": "cuda", "actual_backend": base.actual_backend, "fallback": False}
    payload.update(overrides)
    return payload


def _kv_split_policy(**overrides):
    values = dict(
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
    values.update(overrides)
    return rb.SplitPolicyReadback(**values)


__all__ = [
    "_codes",
    "_complete_fixture",
    "_disabled_split",
    "_entry",
    "_fixture_catalog",
    "_four_layer_fixture",
    "_gdn_layers",
    "_head",
    "_meta",
    "_model",
    "_nccl_membership_worker",
    "_nvfp4_paged_layers",
    "_ple_cache",
    "_ple_layer",
    "_qsa_aux",
    "_qsa_layers_bf16",
    "_resign",
    "_review5_gemm_bundle",
    "_review7_assert_four_path_accept",
    "_review7_assert_four_path_reject",
    "_review7_nested_mapping",
    "_review7_strict_entry",
    "_set_entry",
    "_topology",
    "_topology_cuda",
    "_training_fp4_layers",
    "_OMIT",
    "_dispatch_kwargs",
    "_readback_kwargs",
    "_bind_readback_kwargs",
    "_make_readback",
    "_bind_make_readback",
    "_registry_payload",
    "_strict",
    "_strict_entry",
    "_assert_entry_code",
    "_assert_code",
    "_assert_passed",
    "_raises_value_error",
    "_split_plan",
    "_source_payload",
    "_readback_payload",
    "_kv_split_policy",
    "_with_aux",
    "_assert_aux_cases",
    "_bind_adapters",
    "_dispatch",
    "_readback",
    "_direct_readback",
    "_raises_dispatch",
    "_raises_readback",
    "_raises_direct_readback",
    "_replace_aux",
    "_rb_doc",
    "_Ctx",
    "_ready_ctx",
    "_qsa_dispatch_kwargs",
    "_qsa_readback_kwargs",
    "_serialized",
    "_serialized_code",
    "_four_path_reject_bundle",
    "_four_path_accept_bundle",
    "_bundle_ctx",
    "_assert_agg_raise",
    "_qsa_source",
    "_qsa_ctx",
    "_gdn_layer",
    "_qsa_layer",
    "_resolve_case_value",
]
