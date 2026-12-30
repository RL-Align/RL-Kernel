# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3.8-27B operator trace and its strict completeness check (RFC #954 row 04)."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest
import torch

from rl_engine.models.qwen3_8 import operator_sites as qwen
from rl_engine.models.qwen3_8 import reference_trace as reference
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode_policy
from rl_engine.runtime.provenance import operator_trace as trace

GDN_FAMILIES = {
    "rmsnorm",
    "dense_gemm",
    "gdn_causal_conv",
    "gdn_gates_l2norm",
    "gdn_recurrence",
    "gdn_gated_norm",
    "swiglu_ffn",
}
ATTENTION_FAMILIES = {
    "rmsnorm",
    "dense_gemm",
    "qk_rmsnorm",
    "partial_mrope",
    "attention_core",
    "attn_output_gate",
    "swiglu_ffn",
}


def _complete(sites, *, rank=0):
    """One well-formed record per site, standing in for a runtime."""

    records = []
    for site in sites:
        records.append(
            trace.OperatorTraceRecord(
                side=site.side,
                phase=site.phase,
                layer_id=site.layer_id,
                layer_type=site.layer_type,
                family=site.family,
                tensor_role=site.tensor_role,
                rank=rank,
                requested_backend="test.backend",
                actual_backend="test.backend",
                kernel_id="test.kernel.v1",
                dtype="bfloat16",
                accumulator="fp32",
                split_policy="none",
                fallback=False,
                state_slot=0 if site.needs_state_slot else None,
                kv_page=0 if site.needs_kv_page else None,
            )
        )
    return records


@pytest.fixture(scope="module")
def sites():
    return qwen.operator_sites(4)


def test_four_layer_sites_list_every_family_on_both_sides(sites):
    for side in ("train", "rollout"):
        for phase in trace.SIDE_PHASES[side]:
            by_layer = {}
            for site in sites:
                if site.side == side and site.phase == phase:
                    by_layer.setdefault(site.layer_id, set()).add(site.family)
            assert by_layer[0] == by_layer[1] == by_layer[2] == GDN_FAMILIES
            assert by_layer[3] == ATTENTION_FAMILIES
            assert by_layer[None] == {"embedding", "rmsnorm", "lm_head_selected_logp"}


def test_eight_layers_repeat_the_four_layer_groups():
    types = qwen.layer_types(8)
    assert types == qwen.layer_types(4) * 2
    keys = [site.key for site in qwen.operator_sites(8)]
    assert len(keys) == len(set(keys))


def test_stateful_operators_need_a_slot_or_page_only_in_rollout(sites):
    needs = {(s.side, s.family) for s in sites if s.needs_state_slot or s.needs_kv_page}
    assert needs == {
        ("rollout", "gdn_causal_conv"),
        ("rollout", "gdn_recurrence"),
        ("rollout", "attention_core"),
    }


def test_complete_trace_passes_strict(sites):
    assert trace.check_operator_trace(_complete(sites), sites, mode="strict") == []


@pytest.mark.parametrize("name", ["requested_backend", "actual_backend", "kernel_id", "dtype"])
@pytest.mark.parametrize("value", [None, "", "unknown"])
def test_strict_fails_on_a_missing_text_field(sites, name, value):
    records = _complete(sites)
    records[0] = replace(records[0], **{name: value})
    with pytest.raises(trace.OperatorTraceError, match=f"missing {name}"):
        trace.check_operator_trace(records, sites, mode="strict")


@pytest.mark.parametrize("name", ["accumulator", "split_policy", "fallback"])
def test_strict_fails_on_a_missing_contract_field(sites, name):
    records = _complete(sites)
    records[-1] = replace(records[-1], **{name: None})
    with pytest.raises(trace.OperatorTraceError, match=f"missing {name}"):
        trace.check_operator_trace(records, sites, mode="strict")


@pytest.mark.parametrize("name", ["state_slot", "kv_page"])
def test_strict_fails_without_the_state_slot_or_kv_page(sites, name):
    records = _complete(sites)
    index = next(i for i, record in enumerate(records) if getattr(record, name) is not None)
    records[index] = replace(records[index], **{name: None})
    with pytest.raises(trace.OperatorTraceError, match=f"missing {name}"):
        trace.check_operator_trace(records, sites, mode="strict")


@pytest.mark.parametrize("side", ["train", "rollout"])
def test_strict_fails_when_one_operator_is_absent(sites, side):
    records = _complete(sites)
    gone = next(
        r for r in records if r.side == side and r.family == "gdn_recurrence" and r.layer_id == 2
    )
    records.remove(gone)
    with pytest.raises(trace.OperatorTraceError, match="layer 2 gdn_recurrence.*no record"):
        trace.check_operator_trace(records, sites, mode="strict")


def test_strict_fails_on_an_empty_side(sites):
    records = [r for r in _complete(sites) if r.side == "train"]
    with pytest.raises(trace.OperatorTraceError, match="rollout/prefill"):
        trace.check_operator_trace(records, sites, mode="strict")


def test_strict_fails_on_fallback_and_on_a_different_backend(sites):
    records = _complete(sites)
    records[1] = replace(records[1], fallback=True, fallback_reason="no cuBLASLt")
    records[2] = replace(records[2], actual_backend="other.backend")
    problems = trace.operator_trace_problems(records, sites)
    assert any("fallback (no cuBLASLt)" in p for p in problems)
    assert any("requested test.backend, ran other.backend" in p for p in problems)


def test_strict_fails_on_an_operator_the_model_does_not_have(sites):
    records = _complete(sites)
    records.append(replace(records[0], family="split_kv_merge"))
    with pytest.raises(trace.OperatorTraceError, match="unexpected operator"):
        trace.check_operator_trace(records, sites, mode="strict")


def test_optional_chunked_prefill_is_checked_only_when_recorded(sites):
    records = [r for r in _complete(sites) if r.phase != "chunked_prefill"]
    assert trace.operator_trace_problems(records, sites) == []
    chunk = next(s for s in sites if s.phase == "chunked_prefill")
    records += [replace(_complete([chunk])[0], kernel_id=None)]
    assert len(trace.operator_trace_problems(records, sites)) == 1


def test_every_rank_must_cover_every_site(sites):
    records = _complete(sites, rank=0) + _complete(sites, rank=1)[1:]  # one train operator
    problems = trace.operator_trace_problems(records, sites, world_size=2)
    assert problems and all("rank 1" in p for p in problems)
    assert "outside 0..0" in trace.operator_trace_problems(records, sites, world_size=1)[0]


def test_mode_decides_between_raising_reporting_and_skipping(sites, monkeypatch):
    records = _complete(sites)[1:]
    assert trace.check_operator_trace(records, sites, mode="audit")
    assert trace.check_operator_trace(records, sites, mode="auto") == []
    assert trace.check_operator_trace(records, sites, mode="off") == []
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    with pytest.raises(trace.OperatorTraceError):
        trace.check_operator_trace(records, sites)


def test_only_strict_requires_a_complete_trace():
    required = {m for m in RLKernelMode if rl_kernel_mode_policy(m).require_complete_trace}
    assert required == {RLKernelMode.STRICT}


def test_trace_files_round_trip_and_keep_missing_fields_missing(tmp_path, sites):
    writer = trace.OperatorTrace("train")
    site = sites[0]
    values = dict(
        phase=site.phase,
        layer_id=site.layer_id,
        layer_type=site.layer_type,
        family=site.family,
        tensor_role=site.tensor_role,
    )
    writer.record(**values, kernel_id="k")
    writer.record(**values, kernel_id="k")
    path = tmp_path / "train.json"
    writer.write(path)
    assert json.loads(path.read_text())["records"][0]["calls"] == 2
    (record,) = trace.load_records([path])
    assert record == writer.records[0] and record.accumulator is None

    payload = json.loads(path.read_text())
    payload["records"][0]["extra"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(trace.OperatorTraceError, match="unknown record fields"):
        trace.load_records([path])


@pytest.mark.parametrize("calls", [0, -1, None, True, 1.0, "1"])
def test_trace_files_with_a_site_that_never_ran_are_rejected(tmp_path, sites, calls):
    path = tmp_path / "trace.json"
    row = asdict(_complete(sites[:1])[0])
    path.write_text(json.dumps({"schema": trace.SCHEMA, "records": [row | {"calls": 1}]}))
    assert trace.operator_trace_problems(trace.load_records([path]), sites[:1]) == []
    bad = row if calls is None else row | {"calls": calls}
    path.write_text(json.dumps({"schema": trace.SCHEMA, "records": [bad]}))
    with pytest.raises(trace.OperatorTraceError, match="calls must be a positive integer"):
        trace.load_records([path])


@pytest.mark.parametrize("env", ["off", "auto", "audit"])
def test_check_command_fails_on_problems_outside_strict(tmp_path, sites, monkeypatch, env):
    monkeypatch.setenv("RL_KERNEL_MODE", env)
    path = tmp_path / "trace.json"
    records = [asdict(record) | {"calls": 1} for record in _complete(sites)]
    for rows, expected in ((records, 0), (records[1:], 1)):
        path.write_text(json.dumps({"schema": trace.SCHEMA, "records": rows}))
        assert qwen.main([str(path), "--num-layers", "4"]) == expected


@pytest.mark.parametrize("env", [None, "strict"])
def test_check_command_raises_under_strict(tmp_path, monkeypatch, env):
    if env is None:
        monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    else:
        monkeypatch.setenv("RL_KERNEL_MODE", env)
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"schema": trace.SCHEMA, "records": []}))
    with pytest.raises(trace.OperatorTraceError, match="problem"):
        qwen.main([str(path), "--num-layers", "4"])


def _tiny_reference_model():
    """The first four layers of the real schedule at toy widths, on transformers."""

    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        layer_types=qwen.layer_types(4),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.75,
            "mrope_section": [2, 2, 2],
        },
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(config)


@pytest.fixture(scope="module")
def reference_traces():
    model = _tiny_reference_model()
    input_ids = torch.arange(1, 13)[None]
    return (
        reference.trace_train(model, input_ids),
        reference.trace_rollout(model, input_ids, prefill=6, chunk=3),
    )


def test_reference_run_covers_every_site_on_both_sides(reference_traces, sites):
    records = [record for side in reference_traces for record in side.records]
    problems = trace.operator_trace_problems(records, sites)
    assert [p for p in problems if "no record" in p or "unexpected" in p] == []
    ran = {(r.side, r.phase) for r in records}
    assert ran == {
        ("train", "forward"),
        ("train", "backward"),
        ("rollout", "prefill"),
        ("rollout", "chunked_prefill"),
        ("rollout", "decode"),
    }
    assert {r.family for r in records} == GDN_FAMILIES | ATTENTION_FAMILIES | {
        "embedding",
        "lm_head_selected_logp",
    }


def test_reference_run_names_no_backward_kernel(reference_traces):
    records = [record for side in reference_traces for record in side.records]
    assert all((r.kernel_id is None) == (r.phase == "backward") for r in records)


def test_reference_run_cannot_pass_strict(reference_traces, sites):
    records = [record for side in reference_traces for record in side.records]
    with pytest.raises(trace.OperatorTraceError, match="missing accumulator, split_policy"):
        trace.check_operator_trace(records, sites, mode="strict")


def test_reference_capture_restores_the_patched_functions():
    model = _tiny_reference_model()
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    owners = [modeling] + [
        layer.linear_attn for layer in model.model.layers if layer.block_type == "linear_attention"
    ]
    names = (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule",
        "apply_rotary_pos_emb",
        "eager_attention_forward",
    )
    before = [getattr(owner, name, None) for owner in owners for name in names]
    with reference.capture(model, trace.OperatorTrace("train")):
        pass
    assert [getattr(owner, name, None) for owner in owners for name in names] == before
