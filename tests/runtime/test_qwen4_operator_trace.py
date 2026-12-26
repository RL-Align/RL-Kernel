# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest
import torch
from setuptools import find_packages

from rl_engine.models.qwen4.spec import MTP_PROFILE, OFFICIAL_FINGERPRINT, VISION_PROFILE
from rl_engine.models.qwen4.trace_topology import (
    FULL_NUM_LAYERS,
    HC_STREAM_COUNT,
    MTP_NUM_LAYERS,
    PLE_LAYER_IDS,
    VIT_NUM_LAYERS,
    validate_layer_site,
)
from rl_engine.runtime.provenance.qwen4_trace import (
    HEADER_ANNOTATION_FIELDS,
    HEADER_CONTRACT_FIELDS,
    LayerType,
    OperatorTrace,
    OperatorTraceRecord,
    OpName,
    RuntimeProvenance,
    TensorRole,
    Topology,
    TraceSite,
    assert_strict_provenance,
    combine_shard_hashes,
    compare_traces,
    gather_and_hash_token_rows,
    hash_canonical_row,
    hash_tensor,
    hash_token_rows,
    resolve_kernel_id,
)

DIGEST = "0" * 64
HEADER = RuntimeProvenance(
    "revision",
    DIGEST,
    "cuda",
    "cuda",
    "schedule",
    "float32",
    "per16/rne",
    "float32",
    "bfloat16",
    "device",
    "bfloat16",
    "fixed",
    Topology(1, 2, 1, 1, 1),
    False,
    weight_version=7,
    num_layers=40,
)
_STATE_FIELD_BY_OP = {
    "gdn_scan": "gdn_state_hash",
    "ple_conv": "ple_conv_state_hash",
    "qsa_block_select": "qsa_selected_block_hash",
    "qsa_kv_fp4": "kv_fp4_scale_hash",
    "moe_router": "route_replay_hash",
}


def row(layer, kind, sublayer, **overrides):
    defaults = dict(
        layer_id=layer,
        layer_type=kind,
        sublayer=sublayer,
        hc_stream=None,
        tensor_role="output",
        requested_backend="cuda",
        actual_backend="cuda",
        kernel_id="kernel",
        fallback_used=False,
        accumulation_dtype="float32",
        schedule_id="schedule",
        split_policy="fixed",
        tensor_hash=DIGEST,
        weight_hash=DIGEST,
        request_id="req_0",
        logical_position=0,
    )
    defaults.update(overrides)
    return OperatorTraceRecord(**defaults)


def backbone(count, *, request_id="req_0", logical_position=0):
    pos_kw = dict(request_id=request_id, logical_position=logical_position)
    rows = [
        row(0, "embedding", "token_embedding", **pos_kw),
        row(0, "embedding", "hc_expand", hc_stream=0, **pos_kw),
    ]
    for layer in range(count):
        if layer in PLE_LAYER_IDS:
            rows.append(row(layer, "ple", "ple_conv", ple_conv_state_hash=DIGEST, **pos_kw))
        kind = "qsa" if layer % 4 == 3 else "gdn"
        rows.append(row(layer, kind, "hc_combine", **pos_kw))
        if kind == "qsa":
            rows.extend(
                [
                    row(layer, kind, "qsa_block_select", qsa_selected_block_hash=DIGEST, **pos_kw),
                    row(layer, kind, "qsa_kv_fp4", kv_fp4_scale_hash=DIGEST, **pos_kw),
                    row(layer, kind, "qsa_out_proj", **pos_kw),
                ]
            )
        else:
            rows.extend(
                [
                    row(layer, kind, "gdn_scan", gdn_state_hash=DIGEST, **pos_kw),
                    row(layer, kind, "gdn_out_norm", **pos_kw),
                    row(layer, kind, "gdn_out_proj", **pos_kw),
                ]
            )
        rows.extend(
            [
                row(layer, kind, "moe_router", route_replay_hash=DIGEST, **pos_kw),
                row(layer, kind, "moe_shared_expert", **pos_kw),
            ]
        )
    terminal = count - 1
    rows.extend(
        [
            row(terminal, "output", "hc_reduce", hc_stream=0, **pos_kw),
            row(terminal, "output", "final_rms_norm", **pos_kw),
            row(terminal, "output", "lm_head", **pos_kw),
            row(terminal, "output", "selected_token_logprob", **pos_kw),
        ]
    )
    return OperatorTrace(replace(HEADER, num_layers=count), tuple(rows))


def test_topology_derived_from_qwen4_spec():
    assert FULL_NUM_LAYERS == OFFICIAL_FINGERPRINT["num_hidden_layers"] == 40
    assert HC_STREAM_COUNT == OFFICIAL_FINGERPRINT["hc_count"] == 4
    # Checkpoint fingerprint keeps 1-based [2], while trace topology uses 0-based (1,).
    assert OFFICIAL_FINGERPRINT["ple_layer_ids"] == [2]
    assert PLE_LAYER_IDS == tuple(i - 1 for i in OFFICIAL_FINGERPRINT["ple_layer_ids"]) == (1,)
    assert MTP_NUM_LAYERS == MTP_PROFILE["num_hidden_layers"] == 1
    assert VIT_NUM_LAYERS == VISION_PROFILE["depth"] == 27


def test_ple_zero_based_layer_indexing_matches_vllm_and_veomni():
    for depth in (4, 40):
        validate_layer_site(1, LayerType.PLE, OpName.PLE_CONV, None, num_layers=depth)
        with pytest.raises(ValueError, match=r"PLE requires layer_id in \(1,\)"):
            validate_layer_site(2, LayerType.PLE, OpName.PLE_CONV, None, num_layers=depth)
    ple_rec = row(1, "ple", "ple_conv", tensor_role="ple", ple_conv_state_hash=DIGEST)
    gdn_rec = row(1, "gdn", "gdn_scan", gdn_state_hash=DIGEST)
    moe_rec = row(1, "gdn", "moe_router", route_replay_hash=DIGEST)
    trace = OperatorTrace(HEADER, (ple_rec, gdn_rec, moe_rec))
    assert {r.layer_id for r in trace.records} == {1}
    assert_strict_provenance(trace)


def test_header_field_partition_is_complete_and_disjoint():
    all_fields = {f.name for f in fields(RuntimeProvenance)}
    contract = set(HEADER_CONTRACT_FIELDS)
    annotations = set(HEADER_ANNOTATION_FIELDS)
    assert contract.isdisjoint(annotations)
    assert contract | annotations == all_fields


@pytest.mark.parametrize("count", [4, 40])
def test_ordered_backbone(count):
    trace = backbone(count)
    assert sum(r.sublayer == "gdn_scan" for r in trace.records) == count * 3 // 4
    assert sum(r.sublayer == "qsa_block_select" for r in trace.records) == count // 4
    assert [r.layer_id for r in trace.records if r.layer_type == "ple"] == [1]
    assert_strict_provenance(trace)
    result = compare_traces(trace, OperatorTrace.from_json(trace.to_json()))
    assert result.aligned and not result.has_drift and not result.has_policy_violation


@pytest.mark.parametrize(
    ("layer", "kind", "sublayer"),
    [
        (0, "qsa", "qsa_qkv"),
        (3, "gdn", "gdn_scan"),
        (0, "ple", "ple_proj"),
        (2, "ple", "ple_proj"),
        (True, "gdn", "hc_norm"),
        (40, "gdn", "hc_norm"),
        (-1, "qsa", "hc_norm"),
        (1, "mtp", "mtp_proj"),
        (27, "vit", "vit_norm"),
        (1, "embedding", "token_embedding"),
        (2, "output", "lm_head"),
        (7, "qsa", "lm_head"),
        (0, "gdn", "unknown"),
    ],
)
def test_invalid_layers(layer, kind, sublayer):
    with pytest.raises(ValueError):
        row(layer, kind, sublayer)


def test_num_layers_enforces_terminal_output_and_bounds():
    with pytest.raises(ValueError, match="output requires terminal backbone"):
        OperatorTrace(replace(HEADER, num_layers=40), (row(3, "output", "lm_head"),))
    with pytest.raises(ValueError, match="outside qsa layer 3"):
        OperatorTrace(replace(HEADER, num_layers=40), (row(3, "qsa", "lm_head"),))
    with pytest.raises(ValueError, match="outside gdn stack"):
        OperatorTrace(
            replace(HEADER, num_layers=4),
            (row(4, "gdn", "gdn_scan", gdn_state_hash=DIGEST),),
        )
    valid_4 = OperatorTrace(replace(HEADER, num_layers=4), (row(3, "output", "lm_head"),))
    assert valid_4.header.num_layers == 4
    valid_4_qsa_terminal = OperatorTrace(replace(HEADER, num_layers=4), (row(3, "qsa", "lm_head"),))
    assert valid_4_qsa_terminal.records[0].op_name is OpName.LM_HEAD


def test_trace_site_three_arg_ergonomics_and_fail_closed_validation():
    qsa_rec = row(3, "qsa", "qsa_out_proj")
    assert TraceSite(3, OpName.QSA_OUT_PROJ, TensorRole.OUTPUT) == qsa_rec.site
    assert TraceSite(3, "qsa_out_proj", "output") == qsa_rec.site
    gdn_moe = row(0, "gdn", "moe_router", route_replay_hash=DIGEST)
    mtp_moe = row(0, "mtp", "moe_router", route_replay_hash=DIGEST)
    assert TraceSite(0, OpName.MOE_ROUTER, TensorRole.OUTPUT) == gdn_moe.site
    assert TraceSite(0, OpName.MOE_ROUTER, TensorRole.OUTPUT, LayerType.MTP) == mtp_moe.site
    assert gdn_moe.site != mtp_moe.site

    for bad_args in (
        (-1, "moe_router", "output"),
        (0, "gdn_scan", "output", "vit"),
        (2, "ple_conv", "ple"),
        (0, "gdn_proj", "output", "gdn", 0),
        (0, OpName.GDN_OUT_PROJ, LayerType.GDN, TensorRole.GDN),
    ):
        with pytest.raises(ValueError):
            TraceSite(*bad_args)


@pytest.mark.parametrize("bad_num_layers", [0, 8, 39, True, "40"])
def test_invalid_num_layers(bad_num_layers):
    with pytest.raises(ValueError, match="num_layers"):
        replace(HEADER, num_layers=bad_num_layers)


@pytest.mark.parametrize("bad_wv", [-1, True, "", "   ", None, 1.5])
def test_invalid_weight_version(bad_wv):
    with pytest.raises(ValueError, match="weight_version"):
        replace(HEADER, weight_version=bad_wv)


@pytest.mark.parametrize(
    ("layer", "kind", "sublayer"),
    [
        (0, "mtp", "mtp_attention"),
        (26, "vit", "vit_mlp"),
        (39, "qsa", "lm_head"),
    ],
)
def test_stack_boundaries(layer, kind, sublayer):
    assert row(layer, kind, sublayer).layer_id == layer


@pytest.mark.parametrize("stream", [True, -1, 4])
def test_invalid_stream(stream):
    with pytest.raises(ValueError, match="hc_stream"):
        replace(row(0, "gdn", "hc_norm"), hc_stream=stream)


def test_stream_only_on_hc():
    assert replace(row(0, "gdn", "hc_norm"), hc_stream=3).hc_stream == 3
    assert replace(row(0, "gdn", "moe_hc_norm"), hc_stream=2).hc_stream == 2
    with pytest.raises(ValueError, match="hc_stream"):
        replace(row(0, "gdn", "gdn_proj"), hc_stream=0)


def test_padding_and_invalid_position_rejected():
    with pytest.raises(ValueError, match="padding"):
        row(0, "gdn", "hc_norm", is_padding=True)
    for bad_pos in (-1, True, "0"):
        with pytest.raises(ValueError, match="logical_position"):
            row(0, "gdn", "hc_norm", logical_position=bad_pos)
    with pytest.raises(ValueError, match="tensor_role"):
        row(0, "gdn", "hc_norm", tensor_role="arbitrary_free_text")


def test_duplicate_alignment_key_rejected_fail_closed():
    rec = row(0, "gdn", "gdn_scan", gdn_state_hash=DIGEST)
    with pytest.raises(ValueError, match="duplicate alignment_key"):
        OperatorTrace(HEADER, (rec, rec))


def test_site_distinguishes_gdn_vs_mtp_moe_and_hc_streams():
    gdn_moe = row(0, "gdn", "moe_router", route_replay_hash=DIGEST)
    mtp_moe = row(0, "mtp", "moe_router", route_replay_hash=DIGEST)
    hc_rows = tuple(row(0, "gdn", "hc_combine", hc_stream=s) for s in range(4))
    gdn_scan = row(0, "gdn", "gdn_scan", gdn_state_hash=DIGEST)
    trace = OperatorTrace(HEADER, (gdn_moe, mtp_moe, gdn_scan) + hc_rows)
    assert len({r.alignment_key for r in trace.records}) == 7
    assert_strict_provenance(trace)


@pytest.mark.parametrize(
    ("layer", "kind", "sub", "changes", "field"),
    [
        (0, "gdn", "gdn_conv", {"qsa_selected_block_hash": DIGEST}, "qsa_selected_block_hash"),
        (3, "qsa", "qsa_qkv", {"gdn_state_hash": DIGEST}, "gdn_state_hash"),
        (3, "qsa", "qsa_indexer", {"ple_conv_state_hash": DIGEST}, "ple_conv_state_hash"),
        (1, "ple", "ple_conv", {}, "ple_conv_state_hash"),
        (0, "gdn", "gdn_scan", {}, "gdn_state_hash"),
        (3, "qsa", "qsa_block_select", {}, "qsa_selected_block_hash"),
        (3, "qsa", "qsa_kv_fp4", {}, "kv_fp4_scale_hash"),
        (0, "gdn", "moe_router", {"route_replay_hash": "bad"}, "route_replay_hash"),
    ],
)
def test_state_contract(layer, kind, sub, changes, field):
    with pytest.raises(ValueError, match=field):
        row(layer, kind, sub, **changes)


def test_qsa_layer_wide_state_coverage_and_order_independence():
    kv = row(3, "qsa", "qsa_kv_fp4", kv_fp4_scale_hash=DIGEST)
    sel = row(3, "qsa", "qsa_block_select", qsa_selected_block_hash=DIGEST)
    proj = row(3, "qsa", "qsa_out_proj")
    kv_first = OperatorTrace(replace(HEADER, num_layers=4), (kv, sel, proj))
    sel_first = OperatorTrace(replace(HEADER, num_layers=4), (sel, kv, proj))
    assert_strict_provenance(kv_first)
    assert compare_traces(kv_first, sel_first, strict=True).aligned

    incomplete = OperatorTrace(replace(HEADER, num_layers=4), (sel, proj))
    with pytest.raises(ValueError, match="kv_fp4_scale_hash"):
        assert_strict_provenance(incomplete)
    cmp_incomplete = compare_traces(incomplete, incomplete, strict=True)
    assert not cmp_incomplete.aligned
    assert not cmp_incomplete.has_drift
    assert cmp_incomplete.has_policy_violation
    assert any(v.code == "missing_layer_state_hash" for v in cmp_incomplete.policy_violations)


def test_chunk_boundary_state_coverage_across_positions_in_layer():
    hdr = replace(HEADER, num_layers=4)
    chunk_rows = tuple(
        row(0, "gdn", "gdn_out_proj", request_id="req_A", logical_position=p) for p in range(4)
    ) + (
        row(0, "gdn", "gdn_scan", request_id="req_A", logical_position=3, gdn_state_hash=DIGEST),
    )
    chunk_trace = OperatorTrace(hdr, chunk_rows)
    assert_strict_provenance(chunk_trace)
    assert compare_traces(chunk_trace, chunk_trace, strict=True).aligned

    no_state = OperatorTrace(hdr, chunk_rows[:-1])
    with pytest.raises(ValueError, match="gdn_state_hash"):
        assert_strict_provenance(no_state)
    res = compare_traces(no_state, no_state, strict=True)
    assert not res.aligned and not res.has_drift and res.has_policy_violation
    assert any(v.code == "missing_layer_state_hash" for v in res.policy_violations)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64, torch.uint8])
def test_hash_logical_values(dtype):
    view = torch.arange(12).to(dtype).reshape(3, 4)[:, ::2]
    singleton = torch.arange(4).to(dtype)[1:2:2]
    empty_slice = torch.arange(4).to(dtype)[0:0:2]
    assert hash_tensor(singleton) == hash_tensor(torch.tensor([1], dtype=dtype))
    assert hash_tensor(empty_slice) == hash_tensor(torch.empty(0, dtype=dtype))
    assert hash_tensor(empty_slice) != hash_tensor(torch.empty((0, 2), dtype=dtype))
    assert not view.is_contiguous()
    assert hash_tensor(view) == hash_tensor(view.contiguous())
    assert hash_tensor(view) != hash_tensor(view.flatten())


def test_hash_tensor_exact_framing_prefix_and_numpy_free_fallback(monkeypatch):
    one = torch.tensor([1.0], dtype=torch.float32)
    offset_slice = torch.arange(10, dtype=torch.bfloat16)[2:]
    empty = torch.empty(0, dtype=torch.float32)
    expected_one = hash_tensor(one)
    expected_slice = hash_tensor(offset_slice)
    expected_empty = hash_tensor(empty)
    assert expected_one.startswith("edc1ca1031a4")

    def _no_numpy(_self):
        raise RuntimeError("Numpy is not available")

    monkeypatch.setattr(torch.Tensor, "numpy", _no_numpy)
    assert hash_tensor(one) == expected_one
    assert hash_tensor(offset_slice) == expected_slice
    assert hash_tensor(empty) == expected_empty


def test_canonical_row_token_rows_and_shard_combine():
    train_tensor = torch.arange(2 * 4 * 6, dtype=torch.bfloat16).reshape(2, 4, 6)
    active_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.int64)
    rollout_ragged = torch.cat([train_tensor[0, :3], train_tensor[1, :2]], dim=0)
    train_hashes = hash_token_rows(train_tensor, contract_dtype="bfloat16", active_mask=active_mask)
    rollout_hashes = hash_token_rows(rollout_ragged, contract_dtype=torch.bfloat16)
    assert len(train_hashes) == 5
    assert train_hashes == rollout_hashes
    assert train_hashes[0] == hash_canonical_row(
        train_tensor[0, 0], contract_dtype="bfloat16", logical_shape=(6,)
    )

    heads_4d = torch.arange(2 * 3 * 2 * 4, dtype=torch.float32).reshape(2, 3, 2, 4)
    mask_2d = torch.tensor([[True, True, False], [True, False, False]])
    heads_ragged = torch.cat([heads_4d[0, :2], heads_4d[1, :1]], dim=0)
    assert hash_token_rows(
        heads_4d, contract_dtype="float32", active_mask=mask_2d, row_ndim=2
    ) == hash_token_rows(heads_ragged, contract_dtype="float32", row_ndim=2)

    with pytest.raises(ValueError, match="contract_dtype"):
        hash_canonical_row(train_tensor[0, 0], contract_dtype="float32")
    with pytest.raises(ValueError, match="contract_dtype"):
        hash_token_rows(train_tensor, contract_dtype="float32")

    h0 = hash_tensor(torch.tensor([1.0]))
    h1 = hash_tensor(torch.tensor([2.0]))
    assert combine_shard_hashes([h0, h1], axis="tp", num_shards=2) != combine_shard_hashes(
        [h1, h0], axis="tp", num_shards=2
    )
    with pytest.raises(ValueError, match="num_shards"):
        combine_shard_hashes([h0, h1], num_shards=3)


def test_tp_sharded_gather_and_hf_head_order_equivalence():
    torch.manual_seed(7)
    train_bhtd = torch.randn(2, 8, 4, 16, dtype=torch.bfloat16)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    train_hashes = hash_token_rows(
        train_bhtd, contract_dtype="bfloat16", active_mask=mask, row_ndim=2, head_first=True
    )

    # head_first=True TP shards ([B, H_local, T, D]) default shard_dim to -3 (num_heads),
    # while still accepting explicit shard_dim=-1 for head_dim sharding.
    bhtd_head_shards = list(torch.chunk(train_bhtd, 4, dim=1))
    assert (
        gather_and_hash_token_rows(
            bhtd_head_shards,
            contract_dtype="bfloat16",
            active_mask=mask,
            row_ndim=2,
            head_first=True,
        )
        == train_hashes
    )
    bhtd_dim_shards = list(torch.chunk(train_bhtd, 2, dim=-1))
    assert (
        gather_and_hash_token_rows(
            bhtd_dim_shards,
            shard_dim=-1,
            contract_dtype="bfloat16",
            active_mask=mask,
            row_ndim=2,
            head_first=True,
        )
        == train_hashes
    )
    with pytest.raises(ValueError, match="head_first"):
        gather_and_hash_token_rows(bhtd_head_shards, row_ndim=2, head_first=1)

    hf_bthd = train_bhtd.transpose(1, 2).contiguous()
    rollout_ragged = torch.cat([hf_bthd[0, :3], hf_bthd[1, :2]], dim=0)
    tp_shards = list(torch.chunk(rollout_ragged, 4, dim=1))
    rollout_hashes = gather_and_hash_token_rows(tp_shards, contract_dtype="bfloat16", row_ndim=2)
    assert len(train_hashes) == 5
    assert train_hashes == rollout_hashes

    mutated = [s.clone() for s in tp_shards]
    v = mutated[2][3, 1, 5]
    mutated[2][3, 1, 5] = torch.nextafter(v, v + torch.tensor(1.0, dtype=torch.bfloat16))
    mutated_hashes = gather_and_hash_token_rows(
        mutated, shard_dim=-2, contract_dtype="bfloat16", row_ndim=2
    )
    assert [i for i, (a, b) in enumerate(zip(train_hashes, mutated_hashes)) if a != b] == [3]

    hidden_train = torch.randn(2, 4, 16, dtype=torch.float32)
    hidden_ragged = torch.cat([hidden_train[0, :3], hidden_train[1, :2]], dim=0)
    hidden_shards = list(torch.chunk(hidden_ragged, 4, dim=-1))
    assert hash_token_rows(
        hidden_train, contract_dtype="float32", active_mask=mask
    ) == gather_and_hash_token_rows(hidden_shards, shard_dim=-1, contract_dtype="float32")


def test_scalar_bits_and_grad():
    x = torch.tensor(-0.0, requires_grad=True)
    assert hash_tensor(x) != hash_tensor(torch.tensor(+0.0))
    assert hash_tensor(x) != hash_tensor(x.detach().view(torch.int32))
    assert x.requires_grad and x.is_leaf and x.grad is None and x.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device required")
def test_gpu_matches_cpu():
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    assert hash_tensor(x.cuda().T) == hash_tensor(x.T)


@pytest.mark.parametrize("axis", ["fsdp", "ep", "sp", "ple_parallel", "tp"])
@pytest.mark.parametrize("bad", [False, 0, -1])
def test_topology(axis, bad):
    with pytest.raises(ValueError, match=axis):
        replace(HEADER.topology, **{axis: bad})


def test_strict_gate_reports_each_violation():
    record = replace(row(0, "gdn", "hc_norm"), actual_backend="cpu", fallback_used=True)
    trace = OperatorTrace(replace(HEADER, fallback_state=True, actual_backend="cpu"), (record,))
    with pytest.raises(ValueError) as exc:
        assert_strict_provenance(trace)
    for message in (
        "header.fallback_state",
        "header backend",
        "record[0].fallback_used",
        "record[0] backend",
    ):
        assert message in str(exc.value)


def test_strict_compare_intercepts_identical_fallback_and_disallowed_backend():
    clean = backbone(4)
    fb_rows = tuple(
        replace(r, fallback_used=True) if idx == 0 else r for idx, r in enumerate(clean.records)
    )
    fb_trace = OperatorTrace(clean.header, fb_rows)
    strict_res = compare_traces(fb_trace, fb_trace, strict=True)
    assert not strict_res.aligned
    assert not strict_res.has_drift
    assert strict_res.has_policy_violation
    assert len(strict_res.policy_violations) == 2
    assert {v.side for v in strict_res.policy_violations} == {"train", "rollout"}
    assert compare_traces(fb_trace, fb_trace, strict=False).aligned

    sub_rows = tuple(
        replace(r, requested_backend="cuda", actual_backend="triton") if idx == 0 else r
        for idx, r in enumerate(clean.records)
    )
    sub_trace = OperatorTrace(clean.header, sub_rows)
    sub_res = compare_traces(sub_trace, sub_trace, strict=True)
    assert not sub_res.aligned
    assert not sub_res.has_drift
    assert sub_res.has_policy_violation
    assert all(v.code == "backend_substitution" for v in sub_res.policy_violations)

    auto_rows = tuple(
        replace(r, requested_backend="auto", actual_backend="pytorch_eager") if idx == 0 else r
        for idx, r in enumerate(clean.records)
    )
    auto_trace = OperatorTrace(
        replace(clean.header, requested_backend="auto", actual_backend="cuda"), auto_rows
    )
    allow_res = compare_traces(
        auto_trace, auto_trace, strict=True, allowed_backends={"cuda", "triton"}
    )
    assert not allow_res.aligned
    assert not allow_res.has_drift
    assert allow_res.has_policy_violation
    assert all(v.code == "backend_not_allowed" for v in allow_res.policy_violations)

    # Partial Mapping without '*' fails closed on uncovered ops instead of failing open.
    partial_res = compare_traces(clean, clean, strict=True, allowed_backends={"gdn_scan": {"cuda"}})
    assert not partial_res.aligned and partial_res.has_policy_violation
    assert all(v.code == "backend_not_allowed" for v in partial_res.policy_violations)

    for bad_allowlist in (
        "cuda",
        set(),
        {},
        {"gdn_scan": "cuda"},
        {"gdn_scan": b"cuda"},
        {"*": {"cuda"}, "qsa": "cuda"},
        {"*": {"cuda"}, "gdn_typo": {"cuda"}},
        {"*": {"cuda"}, "default": {"triton"}},
        {"*": {"cuda": False}},
        {TensorRole.OUTPUT: {"cuda"}},
        {"*": [""]},
        {"*": set()},
    ):
        with pytest.raises(ValueError, match="allowed_backends"):
            compare_traces(clean, clean, strict=True, allowed_backends=bad_allowlist)
    assert compare_traces(
        clean, clean, strict=True, allowed_backends={"gdn_scan": {"cuda"}, "*": {"cuda"}}
    ).aligned


def test_simultaneous_drift_and_policy_violation_reported_together():
    clean = backbone(4)
    train_rows = list(clean.records)
    rollout_rows = list(clean.records)
    train_rows[0] = replace(train_rows[0], requested_backend="cuda", actual_backend="pytorch_eager")
    rollout_rows[2] = replace(rollout_rows[2], tensor_hash="b" * 64)
    res = compare_traces(
        OperatorTrace(clean.header, tuple(train_rows)),
        OperatorTrace(clean.header, tuple(rollout_rows)),
        strict=True,
        allowed_backends={"cuda", "triton"},
    )
    assert not res.aligned
    assert res.has_drift
    assert res.has_policy_violation
    assert res.first_drift_key == rollout_rows[2].alignment_key
    assert res.differences == ("tensor_hash",)
    assert {v.code for v in res.policy_violations} == {
        "backend_substitution",
        "backend_not_allowed",
    }


def _layer_site_plan(layer: int, *, qsa_kv_first: bool) -> list[tuple[str, str]]:
    sites: list[tuple[str, str]] = []
    if layer in PLE_LAYER_IDS:
        sites.append(("ple", "ple_conv"))
    if layer % 4 == 3:
        qsa_ops = (
            ("qsa_kv_fp4", "qsa_block_select", "qsa_out_proj", "moe_router")
            if qsa_kv_first
            else ("qsa_block_select", "qsa_kv_fp4", "qsa_out_proj", "moe_router")
        )
        sites.extend(("qsa", op) for op in qsa_ops)
    else:
        sites.extend(("gdn", op) for op in ("gdn_scan", "gdn_out_proj", "moe_router"))
    return sites


def _build_heterogeneous_pair(num_layers: int, *, flip_target: tuple[str, int, int, str] | None):
    """Build realistic padded layer-major train vs prefill+decode token-major rollout traces."""
    torch.manual_seed(42)
    req_lengths = {"req_A": 4, "req_B": 2}
    max_t = 5
    hidden = 8
    active_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    token_coords = [("req_A", p) for p in range(req_lengths["req_A"])] + [
        ("req_B", p) for p in range(req_lengths["req_B"])
    ]

    train_header = RuntimeProvenance(
        checkpoint_revision="rev-qwen4",
        weight_hash=DIGEST,
        requested_backend="auto",
        actual_backend="triton",
        kernel_schedule_id="veomni_chunk64",
        accumulator_dtype="float32",
        quant_scale_rounding_id="per16/rne",
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_placement="device",
        ple_dtype="bfloat16",
        split_policy="fsdp_chunked",
        topology=Topology(fsdp=8, ep=4, sp=2, ple_parallel=1, tp=1),
        fallback_state=False,
        weight_version=12,
        num_layers=num_layers,
    )
    rollout_header = replace(
        train_header,
        requested_backend="auto",
        actual_backend="cuda",
        kernel_schedule_id="vllm_prefill_decode",
        ple_placement="cpu_offload",
        split_policy="vllm_paged_auto",
        topology=Topology(fsdp=1, ep=1, sp=1, ple_parallel=1, tp=4),
    )

    site_tensors: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for layer in range(num_layers):
        for _, op in _layer_site_plan(layer, qsa_kv_first=False):
            base = torch.randn(2, max_t, hidden, dtype=torch.float32)
            roll = base.clone()
            if flip_target is not None:
                t_req, t_pos, t_layer, t_op = flip_target
                if layer == t_layer and op == t_op:
                    b_idx = 0 if t_req == "req_A" else 1
                    val = roll[b_idx, t_pos, 3]
                    roll[b_idx, t_pos, 3] = torch.nextafter(val, val + 1)
            site_tensors[(layer, op)] = (base, roll)

    def make_record(layer: int, kind: str, op: str, req_id: str, pos: int, digest: str, **exec_kw):
        state_field = _STATE_FIELD_BY_OP.get(op)
        states = {state_field: DIGEST} if state_field is not None else {}
        return row(
            layer,
            kind,
            op,
            requested_backend="auto",
            tensor_hash=digest,
            request_id=req_id,
            logical_position=pos,
            **exec_kw,
            **states,
        )

    train_rows: list[OperatorTraceRecord] = []
    for layer in range(num_layers):
        for kind, op in _layer_site_plan(layer, qsa_kv_first=False):
            t_tensor, _ = site_tensors[(layer, op)]
            hashes = hash_token_rows(t_tensor, contract_dtype="float32", active_mask=active_mask)
            for (req_id, pos), digest in zip(token_coords, hashes):
                train_rows.append(
                    make_record(
                        layer,
                        kind,
                        op,
                        req_id,
                        pos,
                        digest,
                        actual_backend="triton",
                        kernel_id=f"veomni.{op}.chunked",
                        schedule_id="train_chunk64",
                        split_policy="fsdp_chunked",
                    )
                )

    rollout_rows: list[OperatorTraceRecord] = []

    def emit_rollout_slice(req_id: str, positions: list[int], layer: int) -> None:
        b_idx = 0 if req_id == "req_A" else 1
        for kind, op in _layer_site_plan(layer, qsa_kv_first=True):
            _, r_tensor = site_tensors[(layer, op)]
            hashes = hash_token_rows(r_tensor[b_idx, positions, :], contract_dtype="float32")
            for pos, digest in zip(positions, hashes):
                rollout_rows.append(
                    make_record(
                        layer,
                        kind,
                        op,
                        req_id,
                        pos,
                        digest,
                        actual_backend="cuda",
                        kernel_id=f"vllm.{op}.paged",
                        schedule_id="decode_step",
                        split_policy="vllm_paged",
                    )
                )

    for layer in range(num_layers):
        emit_rollout_slice("req_B", [0, 1], layer)
        emit_rollout_slice("req_A", [0, 1], layer)
    for decode_pos in (2, 3):
        for layer in range(num_layers):
            emit_rollout_slice("req_A", [decode_pos], layer)

    return OperatorTrace(train_header, tuple(train_rows)), OperatorTrace(
        rollout_header, tuple(rollout_rows)
    )


@pytest.mark.parametrize("num_layers", [4, 40])
def test_heterogeneous_train_vs_rollout_alignment(num_layers):
    train, rollout = _build_heterogeneous_pair(num_layers, flip_target=None)
    result = compare_traces(train, rollout, strict=True, allowed_backends={"cuda", "triton"})
    assert result.aligned
    assert not result.has_drift
    assert not result.has_policy_violation
    assert "topology" in result.annotations["header"]
    assert "records" in result.annotations


def test_heterogeneous_one_bit_negative_control_pinpoints_exact_site():
    target = ("req_A", 3, 3, "qsa_out_proj")
    train, rollout = _build_heterogeneous_pair(4, flip_target=target)
    result = compare_traces(train, rollout, strict=True, allowed_backends={"cuda", "triton"})
    assert not result.aligned
    assert result.has_drift
    assert not result.has_policy_violation
    expected_site = TraceSite(
        layer_id=3,
        op_name=OpName.QSA_OUT_PROJ,
        tensor_role=TensorRole.OUTPUT,
        layer_type=LayerType.QSA,
        hc_stream=None,
    )
    assert result.first_drift_key == ("req_A", 3, expected_site)
    assert result.differences == ("tensor_hash",)
    assert result.annotations["first_drift_site"]["train"]["kernel_id"] == (
        "veomni.qsa_out_proj.chunked"
    )
    assert result.annotations["first_drift_site"]["rollout"]["kernel_id"] == (
        "vllm.qsa_out_proj.paged"
    )


def test_causal_order_beats_alphabetical_visit_and_post_attn_hc_inversion():
    base_rows = (
        row(0, "gdn", "hc_combine", tensor_role="output"),
        row(0, "gdn", "gdn_conv"),
        row(0, "gdn", "gdn_proj"),
        row(0, "gdn", "gdn_scan", gdn_state_hash=DIGEST),
        row(0, "gdn", "gdn_out_proj", tensor_role="gdn"),
        # PR #1121 / #1272 post-attention (pre-MoE) HC combine & injection:
        row(0, "gdn", "hc_combine", tensor_role="hc_hidden"),
        row(0, "gdn", "hc_lowrank_mix", tensor_role="hc_injection"),
        row(0, "gdn", "moe_combine"),
        row(0, "gdn", "moe_router", route_replay_hash=DIGEST),
    )
    hdr = replace(HEADER, num_layers=4)
    train = OperatorTrace(hdr, base_rows)
    drifted = tuple(
        replace(r, tensor_hash="c" * 64) if r.sublayer in ("gdn_conv", "gdn_proj") else r
        for r in reversed(base_rows)
    )
    res = compare_traces(train, OperatorTrace(hdr, drifted), strict=True)
    assert res.first_drift_key is not None
    assert res.first_drift_key[2].op_name is OpName.GDN_PROJ

    # Drifting gdn_out_proj AND downstream post-attention hc_combine(hc_hidden)
    # must pinpoint gdn_out_proj first, never the downstream pre-MoE hc_combine.
    drifted_post_attn = tuple(
        (
            replace(r, tensor_hash="e" * 64)
            if (r.sublayer == "gdn_out_proj" or r.tensor_role in ("hc_hidden", "hc_injection"))
            else r
        )
        for r in reversed(base_rows)
    )
    res_post = compare_traces(train, OperatorTrace(hdr, drifted_post_attn), strict=True)
    assert res_post.first_drift_key is not None
    assert res_post.first_drift_key[2].op_name is OpName.GDN_OUT_PROJ

    drifted_moe = tuple(
        replace(r, tensor_hash="d" * 64) if r.sublayer in ("moe_combine", "moe_router") else r
        for r in reversed(base_rows)
    )
    res_moe = compare_traces(train, OperatorTrace(hdr, drifted_moe), strict=True)
    assert res_moe.first_drift_key is not None
    assert res_moe.first_drift_key[2].op_name is OpName.MOE_ROUTER

    # Tie-break between remapped hc_combine(hc_hidden) and explicit moe_hc_combine(hc_hidden)
    # must be injective and independent of record visit order.
    hc_alias = row(0, "gdn", "hc_combine", tensor_role="hc_hidden")
    hc_explicit = row(0, "gdn", "moe_hc_combine", tensor_role="hc_hidden")
    drifted_pair = (
        replace(hc_alias, tensor_hash="f" * 64),
        replace(hc_explicit, tensor_hash="f" * 64),
    )
    fwd_cmp = compare_traces(
        OperatorTrace(hdr, (hc_alias, hc_explicit, base_rows[3])),
        OperatorTrace(hdr, (*drifted_pair, base_rows[3])),
        strict=True,
    )
    rev_cmp = compare_traces(
        OperatorTrace(hdr, (hc_explicit, hc_alias, base_rows[3])),
        OperatorTrace(hdr, (*reversed(drifted_pair), base_rows[3])),
        strict=True,
    )
    assert fwd_cmp.first_drift_key == rev_cmp.first_drift_key == hc_alias.alignment_key


@pytest.mark.parametrize(
    ("stage", "field_name"),
    [
        ("gdn_scan", "tensor_hash"),
        ("moe_router", "route_replay_hash"),
        ("qsa_block_select", "qsa_selected_block_hash"),
    ],
)
def test_first_drift(stage, field_name):
    trace = backbone(40)
    rows = list(trace.records)
    index = next(i for i, r in enumerate(rows) if r.layer_id >= 2 and r.sublayer == stage)
    x = torch.tensor(1.0)
    rows[index] = replace(rows[index], **{field_name: hash_tensor(x)})
    train = replace(trace, records=tuple(rows))
    rows[index] = replace(rows[index], **{field_name: hash_tensor(torch.nextafter(x, x + 1))})
    rows[-1] = replace(rows[-1], weight_hash="a" * 64)
    drift = compare_traces(train, replace(trace, records=tuple(rows)))
    assert not drift.aligned and drift.has_drift
    assert drift.first_drift_key == rows[index].alignment_key
    assert drift.train_key == drift.rollout_key == rows[index].key
    assert drift.differences == (field_name,)


def test_order_length_and_header_contract_vs_annotation():
    trace = backbone(4)
    reordered = replace(trace, records=tuple(reversed(trace.records)))
    assert compare_traces(trace, reordered, strict=True).aligned

    short = replace(trace, records=trace.records[:-1])
    short_res = compare_traces(trace, short, strict=True)
    assert not short_res.aligned and short_res.has_drift
    assert short_res.rollout_key is None
    assert short_res.first_drift_key == trace.records[-1].alignment_key
    assert short_res.differences == ("missing_in_rollout",)

    changed = replace(trace, header=replace(trace.header, gdn_state_dtype="bfloat16"))
    assert compare_traces(trace, changed).differences == ("header.gdn_state_dtype",)

    wv_diff = replace(trace, header=replace(trace.header, weight_version=8))
    assert compare_traces(trace, wv_diff).differences == ("header.weight_version",)

    wv_type_diff = replace(trace, header=replace(trace.header, weight_version="7"))
    assert compare_traces(trace, wv_type_diff).differences == ("header.weight_version",)

    diff_env = replace(
        trace,
        header=replace(
            trace.header,
            accumulator_dtype="fp32",
            topology=Topology(8, 4, 2, 1, 1),
            kernel_schedule_id="other_schedule",
            split_policy="other_split",
            ple_placement="cpu",
        ),
    )
    env_res = compare_traces(trace, diff_env, strict=True)
    assert env_res.aligned and not env_res.has_drift
    assert set(env_res.annotations["header"]) == {
        "accumulator_dtype",
        "topology",
        "kernel_schedule_id",
        "split_policy",
        "ple_placement",
    }


def test_cross_pr_1136_1121_and_1272_compatibility():
    rec = row(0, "gdn", "gdn_scan", gdn_state_hash=DIGEST)
    flat = asdict(rec)
    required_1136_keys = (
        "layer_id",
        "layer_type",
        "sublayer",
        "tensor_role",
        "requested_backend",
        "actual_backend",
        "kernel_id",
        "fallback_used",
        "tensor_hash",
    )
    for k in required_1136_keys:
        assert k in flat
    for str_k in ("layer_type", "sublayer", "tensor_role"):
        assert isinstance(flat[str_k], str) and flat[str_k].strip()
    # Python 3.11+ str()/f-string must render raw string values, not EnumClass.MEMBER.
    assert f"{flat['layer_type']}/{flat['sublayer']}/{flat['tensor_role']}" == (
        "gdn/gdn_scan/output"
    )

    roles_1121_and_1272 = (
        ("ple", "ple", "ple_conv", 1, {"ple_conv_state_hash": DIGEST}),
        ("output", "gdn", "hc_combine", 1, {}),
        ("gdn", "gdn", "gdn_out_proj", 1, {}),
        ("hc_hidden", "gdn", "hc_combine", 1, {}),
        ("hc_injection", "gdn", "hc_lowrank_mix", 1, {}),
        ("output", "gdn", "moe_hc_combine", 1, {}),
        ("output", "gdn", "moe_hc_lowrank_mix", 1, {}),
        ("moe", "gdn", "moe_combine", 1, {}),
        ("routed", "gdn", "moe_routed_experts", 1, {"route_replay_hash": DIGEST}),
        ("shared", "gdn", "moe_shared_expert", 1, {}),
        ("shared_gate", "gdn", "moe_shared_expert", 1, {}),
        ("qsa_blocks", "qsa", "qsa_block_select", 3, {"qsa_selected_block_hash": DIGEST}),
        ("qsa", "qsa", "qsa_out_proj", 3, {}),
    )
    recs = [
        row(layer_id, kind, sub, tensor_role=role, **states)
        for role, kind, sub, layer_id, states in roles_1121_and_1272
    ]
    assert len({r.alignment_key for r in recs}) == len(roles_1121_and_1272)


def test_envelope_tampering():
    trace = backbone(4)
    envelope = json.loads(trace.to_json())
    envelope["payload"]["records"][0]["layer_id"] = 1
    with pytest.raises(ValueError, match="SHA256"):
        OperatorTrace.from_json(json.dumps(envelope))
    with pytest.raises(ValueError, match="SHA256"):
        OperatorTrace.from_json(trace.to_json(), expected_sha256="f" * 64)


def test_package_discovery():
    root = Path(__file__).resolve().parents[2]
    assert "rl_engine.runtime.provenance" in find_packages(where=str(root), include=["rl_engine*"])


def test_resolve_kernel_id_uses_provenance_identity():
    from rl_engine.reference.gemm.det_gemm import NativeGemmOp

    assert (
        resolve_kernel_id(NativeGemmOp())
        == "rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp"
    )
    assert resolve_kernel_id("custom.kernel.v1") == "custom.kernel.v1"
    for bad in ("", "   ", None, 1, NativeGemmOp):
        with pytest.raises(ValueError, match="kernel_id"):
            resolve_kernel_id(bad)
