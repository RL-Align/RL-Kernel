# SPDX-License-Identifier: Apache-2.0
"""Qwen4 runtime provenance tests: test_gpu_live."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from rl_engine.runtime.provenance import qwen4 as q4
from rl_engine.runtime.provenance import readback as rb
from rl_engine.runtime.provenance.qwen4 import common as q4_common

from ._helpers import (
    _assert_code,
    _entry,
    _fixture_catalog,
    _gdn_layer,
    _model,
    _nccl_membership_worker,
    _qsa_layer,
    _resign,
)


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
    monkeypatch.setattr(q4_common, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    gdn_layers = []
    for layer_id in q4.GDN_LAYER_IDS:
        conv = torch.zeros((1, 8192, 3), device=device, dtype=torch.bfloat16)
        recurrent = torch.zeros((1, 32, 128, 128), device=device, dtype=torch.bfloat16)
        obs_conv = rb.TensorObservation.from_tensor(conv)
        obs_recurrent = rb.TensorObservation.from_tensor(recurrent)
        assert obs_conv.storage_kind == "live" and obs_conv.device == device
        assert obs_recurrent.storage_kind == "live"
        gdn_layers.append(_gdn_layer(layer_id, conv_state=obs_conv, recurrent_state=obs_recurrent))
    qsa_layers = []
    for layer_id in q4.QSA_LAYER_IDS:
        k = torch.zeros((2, 4, 2, 256), device=device, dtype=torch.bfloat16)
        v = torch.zeros((2, 4, 2, 256), device=device, dtype=torch.bfloat16)
        indexer = torch.zeros((2, 1, 128), device=device, dtype=torch.bfloat16)
        qsa_layers.append(
            _qsa_layer(
                layer_id,
                kv_tensors=(
                    rb.TensorObservation.from_tensor(k),
                    rb.TensorObservation.from_tensor(v),
                ),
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
        entry = _entry(role, phase_scope=phase_scope, platform=topology.platform, catalog=catalog)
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
    _assert_code(
        _resign(prov, gdn_cache=q4.GDNCacheReadback.from_layers(bad_gdn)),
        q4.CACHE_DEVICE_MISMATCH,
        allow_metadata_only=False,
    )

    cpu_ple_conv = rb.TensorObservation.from_tensor(torch.zeros((1, 2048, 3), dtype=torch.bfloat16))
    _assert_code(
        _resign(
            prov,
            ple_cache=q4.PLECacheReadback.from_layers(
                (replace(ple_layer, conv_state=cpu_ple_conv),)
            ),
        ),
        q4.CACHE_DEVICE_MISMATCH,
    )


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
