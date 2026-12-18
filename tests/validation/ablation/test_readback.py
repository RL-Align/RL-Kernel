# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for readback evidence aggregation and strict validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_engine.validation.ablation.readback import (
    EXPECTED_PROMPT_LOGP_ROUTE,
    READBACK_EVIDENCE_SCHEMA_VERSION,
    REQUIRED_GROUP_SUBPATHS,
    ReadbackCollector,
    ReadbackEvidence,
    ReadbackPolicy,
    ReadbackVerificationError,
)
from rl_engine.validation.ablation.selection import GROUP_IDS, UNIT_IDS, GroupSelection
from rl_engine.validation.cross_config.schema import ScoreSide


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _strict_group_selection() -> GroupSelection:
    return GroupSelection.from_groups(GROUP_IDS)


def _strict_unit_selection() -> GroupSelection:
    return GroupSelection.from_units({unit: "rl_kernel" for unit in UNIT_IDS})


def _valid_prompt_logp_evidence(tokens: int = 5) -> dict:
    return {
        "prompt_logp_route": EXPECTED_PROMPT_LOGP_ROUTE,
        "prompt_tokens_scored": tokens,
        "prompt_logp_calls": 1,
        "prompt_logp_fallback": False,
    }


def _valid_group_entries(*, include_g5_noop: bool = True) -> dict:
    entries = {}
    for gid in ("G1", "G2", "G3", "G4"):
        subpaths = {
            sub: {
                "actual_backend": f"rlkernel.{gid.lower()}.{sub}",
                "call_count": 2,
                "fallback": False,
            }
            for sub in REQUIRED_GROUP_SUBPATHS[gid]
        }
        entries[gid] = {
            "actual_backend": f"rlkernel.{gid.lower()}",
            "call_count": 2,
            "fallback": False,
            "subpaths": subpaths,
        }
    if include_g5_noop:
        entries["G5"] = {
            "actual_backend": "none",
            "call_count": 0,
            "fallback": False,
            "tp_world": 1,
            "cp_world": 1,
        }
    else:
        entries["G5"] = {
            "actual_backend": "rlkernel.g5.comm",
            "call_count": 2,
            "fallback": False,
            "tp_world": 2,
            "cp_world": 1,
        }
    return entries


def test_collect_empty_dir_honest_unverified_when_unenforced_and_raises_when_enforced(tmp_path):
    collector = ReadbackCollector()
    selection = _strict_group_selection()

    unenforced = collector.collect(
        tmp_path / "missing",
        side=ScoreSide.ROLLOUT,
        selection=selection,
        enforce=False,
    )
    assert isinstance(unenforced, ReadbackEvidence)
    assert unenforced.schema_version == READBACK_EVIDENCE_SCHEMA_VERSION
    assert unenforced.schema_mode == "empty"
    assert unenforced.runtime_granularity == "none"
    assert unenforced.files == ()
    assert unenforced.missing_requested_units == GROUP_IDS
    assert unenforced.valid is False
    assert unenforced.unverified_strict is True
    assert any("no matching readback files" in err for err in unenforced.errors)
    assert any("missing execution" in err for err in unenforced.errors)

    with pytest.raises(ReadbackVerificationError, match="no matching readback files"):
        collector.collect(
            tmp_path / "missing",
            side=ScoreSide.ROLLOUT,
            selection=selection,
            enforce=True,
        )


def test_strict_group_rejects_legacy_operators_readback(tmp_path):
    _write_json(
        tmp_path / "vllm-rollout-101.json",
        {
            "framework": "vllm",
            "target": "rollout",
            "operators": {
                "attention": {"backend_id": "rlkernel.attention.flashinfer", "call_count": 3},
                "ffn": {"backend_id": "rlkernel.ffn.cutlass", "call_count": 2},
                "logp": {"backend_id": "pytorch-vocab-parallel-logp", "call_count": 1},
            },
        },
    )

    collector = ReadbackCollector()
    evidence = collector.collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_group_selection(),
        enforce=False,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
        expected_active_tokens=5,
    )
    assert evidence.runtime_granularity == "unit"
    assert evidence.schema_mode == "operators"
    assert evidence.group_readback_degraded is True
    assert evidence.valid is False
    assert evidence.unverified_strict is True
    assert any("degraded to legacy unit operators" in err for err in evidence.errors)

    with pytest.raises(ReadbackVerificationError, match="legacy unit operators"):
        collector.collect(
            tmp_path,
            side=ScoreSide.ROLLOUT,
            selection=_strict_group_selection(),
            enforce=True,
            prompt_logp_evidence=_valid_prompt_logp_evidence(),
            expected_active_tokens=5,
        )


def test_collect_merges_vllm_multiprocess_operators_and_ignores_other_side(tmp_path):
    _write_json(
        tmp_path / "vllm-rollout-100.json",
        {"framework": "vllm", "target": "rollout", "operators": {}, "fallbacks": []},
    )
    _write_json(
        tmp_path / "vllm-rollout-101.json",
        {
            "framework": "vllm",
            "target": "rollout",
            "operators": {
                "attention": {
                    "backend_id": "rlkernel.attention.flashinfer",
                    "call_count": 3,
                    "provenance": {"triton_used": False, "fallback": False},
                },
                "ffn": {
                    "backend_id": "rlkernel.ffn.cutlass",
                    "call_count": 2,
                    "provenance": {"uses_triton": False},
                },
            },
        },
    )
    _write_json(
        tmp_path / "vllm-rollout-102.json",
        {
            "framework": "vllm",
            "target": "rollout",
            "operators": {
                "attention": {"backend_id": "rlkernel.attention.fa3", "call_count": 5},
                "logp": {"backend_id": "pytorch-vocab-parallel-logp", "call_count": 1},
            },
        },
    )
    _write_json(
        tmp_path / "megatron-training-200.json",
        {
            "framework": "megatron",
            "target": "training",
            "operators": {
                "attention": {
                    "backend_id": "native.te",
                    "call_count": 99,
                    "provenance": {"fallback": True},
                }
            },
        },
    )

    evidence = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_unit_selection(),
        enforce=True,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
        expected_active_tokens=5,
    )

    assert evidence.side == "rollout"
    assert evidence.framework == "vllm"
    assert evidence.files == (
        "vllm-rollout-100.json",
        "vllm-rollout-101.json",
        "vllm-rollout-102.json",
    )
    assert evidence.schema_mode == "operators"
    assert evidence.runtime_granularity == "unit"
    assert evidence.per_unit_call_counts == {"attention": 8, "ffn": 2, "logp": 1}
    assert evidence.per_unit_backends == {
        "attention": ("rlkernel.attention.fa3", "rlkernel.attention.flashinfer"),
        "ffn": ("rlkernel.ffn.cutlass",),
        "logp": ("pytorch-vocab-parallel-logp",),
    }
    assert evidence.fallback_detected is False
    assert evidence.missing_requested_units == ()
    assert evidence.valid is True
    assert evidence.unverified_strict is False
    with pytest.raises(TypeError):
        evidence.per_unit_call_counts["attention"] = 0  # type: ignore[index]
    payload = evidence.to_dict()
    assert payload["schema_mode"] == "operators"


def test_collect_groups_subpaths_required_and_g4_missing_selected_logp_fails(tmp_path):
    groups = _valid_group_entries(include_g5_noop=True)
    del groups["G4"]["subpaths"]["selected_logp"]
    _write_json(
        tmp_path / "megatron-training-1.json",
        {"framework": "megatron", "target": "training", "groups": groups},
    )

    evidence = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_group_selection(),
        enforce=False,
    )
    assert evidence.valid is False
    assert evidence.unverified_strict is True
    assert any("G4.selected_logp" in err for err in evidence.errors)

    groups_ok = _valid_group_entries(include_g5_noop=True)
    _write_json(
        tmp_path / "megatron-training-1.json",
        {"framework": "megatron", "target": "training", "groups": groups_ok},
    )
    ok = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_group_selection(),
        enforce=True,
        tp_world=1,
        cp_world=1,
    )
    assert ok.valid is True
    assert ok.unverified_strict is False


def test_collect_groups_rejects_missing_g5_topology_fields_and_supports_injected_policy(tmp_path):
    groups = _valid_group_entries(include_g5_noop=True)
    del groups["G5"]["tp_world"]
    del groups["G5"]["cp_world"]
    _write_json(
        tmp_path / "vllm-rollout-10.json",
        {"framework": "vllm", "target": "rollout", "groups": groups},
    )

    missing_topo = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_group_selection(),
        enforce=False,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
        tp_world=1,
        cp_world=1,
    )
    assert missing_topo.valid is False
    assert "G5" in missing_topo.missing_requested_units

    groups_explicit = _valid_group_entries(include_g5_noop=True)
    _write_json(
        tmp_path / "vllm-rollout-10.json",
        {"framework": "vllm", "target": "rollout", "groups": groups_explicit},
    )
    valid_tp1 = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_group_selection(),
        enforce=True,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
        tp_world=1,
        cp_world=1,
    )
    assert valid_tp1.valid is True

    # Caller topology TP=2 still rejects a tp_world=1 G5 no-op claim.
    multi_gpu = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_group_selection(),
        enforce=False,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
        tp_world=2,
        cp_world=1,
    )
    assert multi_gpu.valid is False
    assert "G5" in multi_gpu.missing_requested_units

    # Injected custom policy can override no_op_predicate cleanly.
    custom_policy = ReadbackPolicy(no_op_predicate=lambda unit, entry: False)
    rejected_by_policy = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_group_selection(),
        enforce=False,
        policy=custom_policy,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
        tp_world=1,
        cp_world=1,
    )
    assert rejected_by_policy.valid is False
    assert "G5" in rejected_by_policy.missing_requested_units


def test_multipid_checks_operators_even_when_another_pid_has_groups(tmp_path):
    _write_json(
        tmp_path / "vllm-rollout-100.json",
        {
            "framework": "vllm",
            "target": "rollout",
            "groups": _valid_group_entries(include_g5_noop=True),
        },
    )
    _write_json(
        tmp_path / "vllm-rollout-101.json",
        {
            "framework": "vllm",
            "target": "rollout",
            "operators": {
                "attention": {
                    "backend_id": "rlkernel.attention",
                    "call_count": 1,
                    "provenance": {"triton_used": True, "fallback": True},
                }
            },
        },
    )

    evidence = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=_strict_group_selection(),
        enforce=False,
        prompt_logp_evidence=_valid_prompt_logp_evidence(),
    )
    assert evidence.fallback_detected is True
    assert evidence.valid is False
    assert evidence.unverified_strict is True
    joined = "\n".join(evidence.errors)
    assert "fallback detected" in joined
    assert "triton" in joined


def test_multipid_ignores_init_only_unobserved_when_other_pid_executed(tmp_path):
    _write_json(
        tmp_path / "megatron-training-100.json",
        {
            "framework": "megatron",
            "target": "training",
            "groups": {
                gid: {
                    "actual_backend": "unobserved",
                    "call_count": 0,
                    "fallback": False,
                }
                for gid in GROUP_IDS
            },
        },
    )
    _write_json(
        tmp_path / "megatron-training-101.json",
        {
            "framework": "megatron",
            "target": "training",
            "groups": _valid_group_entries(include_g5_noop=True),
        },
    )

    ok = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_group_selection(),
        enforce=True,
    )
    assert ok.valid is True

    # If only the init-only record exists, it must fail as missing execution.
    (tmp_path / "megatron-training-101.json").unlink()
    only_init = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_group_selection(),
        enforce=False,
    )
    assert only_init.valid is False
    assert set(only_init.missing_requested_units) == set(GROUP_IDS)


def test_triton_detection_ignores_file_paths_and_catches_nested_subpath_fallback(tmp_path):
    groups = _valid_group_entries(include_g5_noop=True)
    groups["G1"]["provenance"] = {"source_file": "/opt/triton_cache/kernels/rmsnorm.py"}
    _write_json(
        tmp_path / "megatron-training-1.json",
        {
            "framework": "megatron",
            "target": "training",
            "checkpoint_path": "/data/models/triton-qwen3/weights",
            "groups": groups,
        },
    )

    clean = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_group_selection(),
        enforce=True,
    )
    assert clean.valid is True

    groups["G4"]["subpaths"]["selected_logp"]["fallback"] = True
    _write_json(
        tmp_path / "megatron-training-1.json",
        {"framework": "megatron", "target": "training", "groups": groups},
    )
    sub_fb = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_group_selection(),
        enforce=False,
    )
    assert sub_fb.fallback_detected is True
    assert sub_fb.valid is False


def test_rollout_prompt_logp_evidence_gate(tmp_path):
    _write_json(
        tmp_path / "vllm-rollout-1.json",
        {
            "framework": "vllm",
            "target": "rollout",
            "groups": _valid_group_entries(include_g5_noop=True),
        },
    )
    collector = ReadbackCollector()
    sel = _strict_group_selection()

    missing = collector.collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=sel,
        enforce=False,
        prompt_logp_evidence=None,
        expected_active_tokens=5,
    )
    assert missing.valid is False
    assert missing.unverified_strict is True
    assert any("prompt_logp_evidence" in err for err in missing.errors)

    wrong_route = collector.collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=sel,
        enforce=False,
        prompt_logp_evidence={
            "prompt_logp_route": "vllm.prompt_logprobs",
            "prompt_tokens_scored": 5,
            "prompt_logp_calls": 1,
            "prompt_logp_fallback": False,
        },
        expected_active_tokens=5,
    )
    assert wrong_route.valid is False
    assert any("rlkernel.prompt_selected_logp" in err for err in wrong_route.errors)

    short_tokens = collector.collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=sel,
        enforce=False,
        prompt_logp_evidence={
            "prompt_logp_route": EXPECTED_PROMPT_LOGP_ROUTE,
            "prompt_tokens_scored": 1,
            "prompt_logp_calls": 1,
            "prompt_logp_fallback": False,
        },
        expected_active_tokens=5,
    )
    assert short_tokens.valid is False
    assert any("prompt_tokens_scored" in err for err in short_tokens.errors)

    fallback_ev = collector.collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=sel,
        enforce=False,
        prompt_logp_evidence={
            "prompt_logp_route": EXPECTED_PROMPT_LOGP_ROUTE,
            "prompt_tokens_scored": 5,
            "prompt_logp_calls": 1,
            "prompt_logp_fallback": True,
        },
        expected_active_tokens=5,
    )
    assert fallback_ev.valid is False
    assert any("prompt_logp_fallback" in err for err in fallback_ev.errors)

    passing = collector.collect(
        tmp_path,
        side=ScoreSide.ROLLOUT,
        selection=sel,
        enforce=True,
        prompt_logp_evidence=_valid_prompt_logp_evidence(tokens=5),
        expected_active_tokens=5,
    )
    assert passing.valid is True
    assert passing.unverified_strict is False


def test_collect_rejects_malformed_json_and_triton_used_boolean(tmp_path):
    _write_json(
        tmp_path / "megatron-training-1.json",
        {
            "framework": "megatron",
            "target": "training",
            "operators": {
                "attention": {
                    "backend_id": "rlkernel.attn",
                    "call_count": 1,
                    "provenance": {"triton_used": True},
                },
                "ffn": {"backend_id": "rlkernel.ffn", "call_count": 1},
                "logp": {"backend_id": "rlkernel.logp", "call_count": 1},
            },
        },
    )
    (tmp_path / "corrupt.json").write_text("{not valid json", encoding="utf-8")

    evidence = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=_strict_unit_selection(),
        enforce=False,
    )
    assert evidence.valid is False
    assert evidence.unverified_strict is True
    joined = "\n".join(evidence.errors)
    assert "malformed readback JSON corrupt.json" in joined
    assert "triton execution disallowed" in joined
