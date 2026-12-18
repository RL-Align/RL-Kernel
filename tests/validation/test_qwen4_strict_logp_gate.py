# SPDX-License-Identifier: Apache-2.0
"""Tests for QW4-53 strict Qwen4-35B-A3B logprob gate and CLI."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair
from rl_engine.validation.models.qwen4_strict_logp_gate import (
    LayerTraceRecord,
    WeightVersionMeta,
    evaluate_qwen4_strict_logp_gate,
    evaluate_rollout_logprob_diff_payload,
    hash_token_rows,
    merge_gate_reports,
    tensor_sha256,
)
from scripts.check_qwen4_vllm_gate import _reconcile_dump_meta

SHA = "b" * 64
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_qwen4_vllm_gate.py"


def _strict_precision(*, kv_fp4: bool = True, expert: str = "bfloat16") -> PrecisionPair:
    ep = Endpoint(
        kv_fp4=kv_fp4,
        kv_recipe_id="e4m3-per16/rounding-v1" if kv_fp4 else None,
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256=SHA,
    )
    return PrecisionPair(ep, ep, expert, "cuda", "disabled")


def _sample_traces() -> list[LayerTraceRecord]:
    return [
        LayerTraceRecord(
            layer_id=0,
            layer_type="gdn",
            sublayer="gdn_recurrence",
            hc_stream=0,
            tensor_role="hidden",
            requested_backend="cuda",
            actual_backend="cuda",
            kernel_id="rl_engine.kernels.cuda.gdn_chunk_v1",
            fallback_used=False,
            tensor_hash=tensor_sha256(torch.tensor([1.0, 2.0], dtype=torch.bfloat16)),
            gdn_state_hash="gdn_state_ok",
        ),
        LayerTraceRecord(
            layer_id=2,
            layer_type="ple",
            sublayer="ple_lookup",
            hc_stream=0,
            tensor_role="ple",
            requested_backend="cuda",
            actual_backend="cuda",
            kernel_id="rl_engine.kernels.cuda.ple_lookup_v1",
            fallback_used=False,
            tensor_hash="ple_hash_ok",
            ple_conv_state_hash="ple_conv_ok",
            weight_hash="ple_frozen_bytes",
        ),
        LayerTraceRecord(
            layer_id=3,
            layer_type="qsa",
            sublayer="qsa_attn",
            hc_stream=None,
            tensor_role="hidden",
            requested_backend="cuda",
            actual_backend="cuda",
            kernel_id="rl_engine.kernels.cuda.qsa_paged_v1",
            fallback_used=False,
            tensor_hash="qsa_hash_ok",
            route_replay_hash="r3_route_ok",
            qsa_selected_block_hash="qsa_top512_ok",
            kv_fp4_scale_hash="kv_fp4_scale_ok",
        ),
    ]


def _sync_version(ver: int = 12) -> WeightVersionMeta:
    return WeightVersionMeta(
        trainer_mode="sync_colocate",
        actor_weight_version=ver,
        rollout_weight_version=ver,
        refit_acked=True,
        actor_weight_sha256=SHA,
        rollout_weight_sha256=SHA,
    )


def _eval(**overrides: object) -> dict[str, Any]:
    lp = torch.tensor([-0.5, -1.0], dtype=torch.float32)
    traces = _sample_traces()
    kwargs: dict[str, object] = {
        "rollout_logprobs": lp,
        "actor_logprobs": lp,
        "weight_version": _sync_version(),
        "rollout_traces": traces,
        "actor_traces": traces,
    }
    kwargs.update(overrides)
    return evaluate_qwen4_strict_logp_gate(**kwargs)  # type: ignore[arg-type]


def _backbone(size: int) -> list[LayerTraceRecord]:
    gdn, ple, qsa = _sample_traces()
    return [*(replace(qsa if i % 4 == 3 else gdn, layer_id=i) for i in range(size)), ple]


@pytest.mark.parametrize("field", ["schedule_id", "split_policy", "accumulation_dtype"])
def test_execution_metadata_cannot_mask_tensor_drift(field: str) -> None:
    row = _sample_traces()[0]
    other = LayerTraceRecord.from_mapping({**asdict(row), field: "alternate"})
    report = _eval(rollout_traces=[row], actor_traces=[other])
    assert report["passed"] and report["first_drift"] is None
    assert report["kernel_annotations"][0][f"actor_{field}"] == "alternate"
    drift = _eval(rollout_traces=[row], actor_traces=[replace(other, tensor_hash="changed")])
    assert drift["first_drift"]["reason"] == "tensor_hash_mismatch"


@pytest.mark.parametrize("size", [4, 40])
def test_release_checks_full_backbone_and_merged_union(size: int) -> None:
    rows = _backbone(size)
    precision = _strict_precision()

    def evaluate(
        trace: list[LayerTraceRecord], *, release: bool = True, **opts: object
    ) -> dict[str, Any]:
        return _eval(
            rollout_traces=trace,
            actor_traces=trace,
            precision_pair=precision,
            require_release_profile=release,
            num_layers=size,
            **opts,
        )

    assert evaluate(rows)["passed"]
    ple_drift = _eval(
        rollout_traces=rows,
        actor_traces=[*rows[:-1], replace(rows[-1], ple_conv_state_hash="drifted_ple")],
        precision_pair=precision,
        require_release_profile=True,
        num_layers=size,
    )
    assert not ple_drift["passed"]
    assert ple_drift["first_drift"]["reason"] == "ple_conv_state_hash_mismatch"

    incomplete = [rows[0], *rows[2:]]
    bad = evaluate(incomplete, expected_layer_ids=[0])
    assert not bad["passed"] and "coverage" in str(bad["failure_reasons"])
    wrong = evaluate([*rows[:-2], replace(rows[0], layer_id=size - 1), rows[-1]])
    assert not wrong["passed"]

    left, right = evaluate(rows[:2], release=False), evaluate(rows[2:], release=False)
    complete = merge_gate_reports([left, right], require_release_profile=True, num_layers=size)
    assert complete["passed"]
    merged = merge_gate_reports([left, left], require_release_profile=True, num_layers=size)
    assert not merged["passed"] and "coverage" in str(merged["failure_reasons"])


def test_payload_cannot_downgrade_release_to_fixture() -> None:
    rows = _backbone(4)
    payload = dict(
        rollout_log_probs=torch.ones(2),
        actor_log_probs=torch.ones(2),
        rollout_traces=rows,
        actor_traces=rows,
        weight_version=_sync_version(),
        precision_pair=_strict_precision(),
        num_layers=4,
    )
    report = evaluate_rollout_logprob_diff_payload(payload, require_release_profile=True)
    assert not report["passed"] and "coverage" in str(report["failure_reasons"])


def test_strict_gate_passes_on_exact_match() -> None:
    rollout_lp = torch.tensor([[-1.25, -0.5, -2.0, -0.1]], dtype=torch.float32)
    actor_lp = rollout_lp.clone()
    actor_lp[0, 3] = -9.5  # mismatch only at masked (False) position must be excluded
    mask = torch.tensor([[True, True, True, False]])
    traces = _backbone(40)
    report = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=rollout_lp,
        actor_logprobs=actor_lp,
        active_mask=mask,
        weight_version=_sync_version(),
        rollout_traces=traces,
        actor_traces=traces,
        precision_pair=_strict_precision(kv_fp4=True),
        require_release_profile=True,
    )
    assert report["passed"] is True
    assert report["failure_reasons"] == []
    assert report["logprobs"]["mismatch_count"] == 0
    assert report["logprobs"]["tokens_compared"] == 3
    assert report["logprobs"]["k3_kl"] == 0.0
    assert report["first_drift"] is None
    assert len(report["layers"]) == 41


def test_small_kl_nonzero_bit_mismatch_fails_closed() -> None:
    rollout_lp = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32)
    actor_lp = rollout_lp.clone()
    actor_lp[1] += 1e-4  # tiny KL (~5e-9), still a bit mismatch
    traces = _sample_traces()
    report = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=rollout_lp,
        actor_logprobs=actor_lp,
        weight_version=_sync_version(),
        rollout_traces=traces,
        actor_traces=traces,
    )
    assert report["passed"] is False
    assert report["logprobs"]["mismatch_count"] == 1
    assert report["logprobs"]["k3_kl"] < 1e-4
    assert any("selected_logprob bit mismatch" in r for r in report["failure_reasons"])


@pytest.mark.parametrize(
    ("trace_idx", "field", "bad_value", "expected_reason"),
    [
        (0, "gdn_state_hash", "gdn_state_bad", "gdn_state_hash_mismatch"),
        (1, "weight_hash", "ple_mutated", "weight_hash_mismatch"),
        (2, "route_replay_hash", "r3_route_bad", "route_replay_hash_mismatch"),
        (2, "qsa_selected_block_hash", "qsa_top512_bad", "qsa_selected_block_hash_mismatch"),
        (2, "kv_fp4_scale_hash", "kv_fp4_scale_bad", "kv_fp4_scale_hash_mismatch"),
    ],
)
def test_first_drift_pinpoints_qwen4_state_and_selection_mismatches(
    trace_idx: int, field: str, bad_value: str, expected_reason: str
) -> None:
    r_traces = _sample_traces()
    a_traces = list(_sample_traces())
    target = a_traces[trace_idx]
    a_traces[trace_idx] = LayerTraceRecord(**{**target.__dict__, field: bad_value})

    report = _eval(rollout_traces=r_traces, actor_traces=a_traces)
    assert report["passed"] is False
    fd = report["first_drift"]
    assert fd is not None
    assert fd["layer_id"] == target.layer_id
    assert fd["layer_type"] == target.layer_type
    assert fd["reason"] == expected_reason


def test_silent_fallback_and_version_or_profile_violations_fail_closed() -> None:
    r_traces = _sample_traces()
    r_traces[0] = LayerTraceRecord(
        **{**r_traces[0].__dict__, "fallback_used": True, "actual_backend": "triton"}
    )
    report = _eval(
        weight_version={
            "trainer_mode": "colocate_async",
            "actor_weight_version": 10,
            "rollout_weight_version": 9,
            "refit_acked": False,
        },
        rollout_traces=r_traces,
        precision_pair=_strict_precision(kv_fp4=True, expert="mxfp8"),
        require_release_profile=True,
    )
    assert report["passed"] is False
    joined = "\n".join(report["failure_reasons"])
    assert "colocate_async" in joined
    assert "refit_acked=False" in joined
    assert "weight_version mismatch" in joined
    assert "precision_profile" in joined
    assert "rollout_fallback_used" in joined


def test_verl_rollout_logprob_diff_payload_and_merge() -> None:
    # Asymmetric inputs prove old_log_probs -> rollout and actor_log_probs -> actor (not swapped)
    lp0_r = torch.tensor([-1.0, -2.0], dtype=torch.float32)
    lp0_a = torch.tensor([-1.0, -2.0], dtype=torch.float32)
    r0 = evaluate_rollout_logprob_diff_payload(
        {
            "rollout_log_probs": None,
            "old_log_probs": lp0_r,
            "actor_log_probs": lp0_a,
            "weight_version": _sync_version(3).__dict__,
            "rollout_traces": _sample_traces(),
            "actor_traces": _sample_traces(),
        }
    )
    # Asymmetric delta=+1.0 (actor - rollout) produces k3_kl = (exp(1)-2)/2 ~ 0.3591,
    # whereas swapping sides (delta=-1.0) would yield exp(-1)/2 ~ 0.1839.
    lp1_r = torch.tensor([-2.5, -2.5], dtype=torch.float32)
    lp1_a = torch.tensor([-1.5, -2.5], dtype=torch.float32)
    r1 = evaluate_rollout_logprob_diff_payload(
        {
            "old_log_probs": lp1_r,
            "actor_log_probs": lp1_a,
            "weight_version": _sync_version(3).__dict__,
            "rollout_traces": _sample_traces(),
            "actor_traces": _sample_traces(),
        }
    )
    merged = merge_gate_reports([r0, r1])
    assert r0["passed"] is True
    assert r1["passed"] is False
    assert r1["logprobs"]["mismatch_count"] == 1
    assert r1["logprobs"]["k3_kl"] == pytest.approx((2.718281828459045 - 2.0) / 2.0, rel=1e-5)
    assert merged["passed"] is False
    assert merged["logprobs"]["tokens_compared"] == 4
    assert merged["logprobs"]["mismatch_count"] == 1
    assert len(merged["per_rank"]) == 2

    # ref_log_probs alone must NOT silently substitute for actor_log_probs
    with pytest.raises(ValueError, match="actor_log_probs"):
        evaluate_rollout_logprob_diff_payload(
            {
                "old_log_probs": lp0_r,
                "ref_log_probs": lp0_a,
                "weight_version": _sync_version(3).__dict__,
                "rollout_traces": _sample_traces(),
                "actor_traces": _sample_traces(),
            }
        )


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(SCRIPT.parents[1])}
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_compare_logprob_diff_and_non_bi(tmp_path: Path) -> None:
    lp = torch.tensor([-0.75, -1.25, -2.5], dtype=torch.float32)
    wv = _sync_version(4).__dict__
    traces = [t.__dict__ for t in _backbone(40)]
    short_traces = [t.__dict__ for t in _backbone(4)]
    prec = _strict_precision().to_dict()
    dump_obj = {
        "selected_logprobs": lp,
        "weight_version": wv,
        "traces": traces,
        "precision_pair": prec,
    }
    torch.save(dump_obj, tmp_path / "rollout.pt")
    torch.save(dump_obj, tmp_path / "actor.pt")

    out_json = tmp_path / "report.json"
    compare_args = (
        "compare",
        "--dump",
        str(tmp_path),
        "--require-release-profile",
        "--out",
        str(out_json),
    )
    res = _run_cli(*compare_args)
    assert res.returncode == 0, res.stderr
    assert json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True

    # A truncated 4-layer dump fails both compare and merge under --require-release-profile.
    short_dump = {**dump_obj, "traces": short_traces}
    torch.save(short_dump, tmp_path / "rollout.pt")
    torch.save(short_dump, tmp_path / "actor.pt")
    short_json = tmp_path / "short.json"
    res = _run_cli("compare", "--dump", str(tmp_path), "--out", str(short_json))
    assert res.returncode == 0, res.stderr
    merged_path = tmp_path / "merged.json"
    res = _run_cli("merge", str(short_json), "--require-release-profile", "--out", str(merged_path))
    assert res.returncode == 1
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    assert not merged["passed"] and "coverage" in str(merged["failure_reasons"])

    res = _run_cli(*compare_args)
    assert res.returncode == 1
    incomplete = json.loads(out_json.read_text(encoding="utf-8"))
    assert not incomplete["passed"] and "coverage" in str(incomplete["failure_reasons"])

    # Restore full 40-layer dump for non-finite / drift / mask tests.
    torch.save(dump_obj, tmp_path / "rollout.pt")
    invalid = {**dump_obj, "selected_logprobs": torch.full_like(lp, float("nan"))}
    torch.save(invalid, tmp_path / "actor.pt")
    res = _run_cli(*compare_args)
    assert res.returncode == 1
    failed = json.loads(out_json.read_text(encoding="utf-8"))
    assert not failed["passed"] and failed["logprobs"]["max_abs_diff"] is None

    # Only the actor score changes. Reading either file twice would hide this drift.
    torch.save({**dump_obj, "selected_logprobs": lp + 1e-3}, tmp_path / "actor.pt")
    res = _run_cli(*compare_args)
    assert res.returncode == 1, res.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["logprobs"]["mismatch_count"] == 3
    assert any("selected_logprob bit mismatch" in r for r in report["failure_reasons"])

    # A narrower response mask cannot override the matching active masks in compare.
    masked = {**dump_obj, "active_mask": [1, 1, 1]}
    conflict = {**masked, "response_mask": [1, 0, 1]}
    for rollout, actor in ((masked, conflict), (conflict, masked)):
        torch.save(rollout, tmp_path / "rollout.pt")
        torch.save(actor, tmp_path / "actor.pt")
        res = _run_cli(*compare_args)
        assert res.returncode != 0
        assert "response_mask and active_mask disagree" in res.stderr

    # Negative-control payload includes full valid metadata so failure is strictly from logprob diff
    bad_payload = tmp_path / "diff.pt"
    torch.save(
        {
            "rollout_log_probs": lp,
            "actor_log_probs": lp + 1e-3,
            "weight_version": wv,
            "rollout_traces": traces,
            "actor_traces": traces,
            "precision_pair": prec,
        },
        bad_payload,
    )
    fail_json = tmp_path / "fail.json"
    res_fail = _run_cli(
        "logprob-diff",
        "--input",
        str(bad_payload),
        "--require-release-profile",
        "--out",
        str(fail_json),
    )
    assert res_fail.returncode == 1
    fail_report = json.loads(fail_json.read_text(encoding="utf-8"))
    assert fail_report["passed"] is False
    assert fail_report["logprobs"]["mismatch_count"] == 3
    assert any("selected_logprob bit mismatch" in r for r in fail_report["failure_reasons"])

    # Combining --require-release-profile and --non-bi must be rejected (no false-pass release path)
    res_conflict = _run_cli(
        "logprob-diff", "--input", str(bad_payload), "--require-release-profile", "--non-bi"
    )
    assert res_conflict.returncode == 2
    assert "cannot be combined" in res_conflict.stderr

    non_bi_json = tmp_path / "non_bi.json"
    res_non_bi = _run_cli(
        "logprob-diff", "--input", str(bad_payload), "--non-bi", "--out", str(non_bi_json)
    )
    assert res_non_bi.returncode == 0
    assert "diagnostic only" in res_non_bi.stderr
    non_bi_report = json.loads(non_bi_json.read_text(encoding="utf-8"))
    assert non_bi_report["diagnostic_only"] is True
    assert non_bi_report["passed"] is False
    assert non_bi_report["logprobs"]["mismatch_count"] == 3


def test_fail_closed_regressions_for_release_profile_merge_types_and_site_key(
    tmp_path: Path,
) -> None:
    lp = torch.tensor([-0.5, -1.0], dtype=torch.float32)
    # 1. Missing traces fails closed by default
    empty_trace_rep = _eval(
        rollout_traces=(),
        actor_traces=(),
        precision_pair=_strict_precision(),
        require_release_profile=True,
    )
    assert empty_trace_rep["passed"] is False
    assert any("trace evidence missing" in r for r in empty_trace_rep["failure_reasons"])

    # 2. Missing precision_pair with require_release_profile=True must fail closed
    rep = _eval(require_release_profile=True)
    assert rep["passed"] is False
    assert any("missing precision_pair" in r for r in rep["failure_reasons"])

    # 3. Missing required per-layer provenance hash fails closed (None == None cannot pass)
    with pytest.raises(ValueError, match="missing required provenance hashes"):
        LayerTraceRecord(
            layer_id=3,
            layer_type="qsa",
            sublayer="qsa_attn",
            hc_stream=None,
            tensor_role="hidden",
            requested_backend="cuda",
            actual_backend="cuda",
            kernel_id="rl_engine.kernels.cuda.qsa_paged_v1",
            fallback_used=False,
            tensor_hash="qsa_hash_ok",
        )

    # 4. tensor_sha256 supports 0-dim scalars, dtype/shape sensitivity, and per-token-row alignment
    assert len(tensor_sha256(torch.tensor(1.0, dtype=torch.float32))) == 64
    assert tensor_sha256(torch.arange(2, dtype=torch.float32)[::2]) == tensor_sha256(
        torch.tensor([0.0])
    )
    assert tensor_sha256(torch.zeros((2, 2), dtype=torch.bfloat16)) != tensor_sha256(
        torch.zeros((1, 2), dtype=torch.float32)
    )
    veomni_bth = torch.arange(32, dtype=torch.bfloat16).reshape(1, 4, 8)
    vllm_th = veomni_bth.reshape(4, 8)
    assert hash_token_rows(veomni_bth) == hash_token_rows(vllm_th)

    # 5. Cross-rank weight_version disagreement, malformed metadata, overflow k3_kl, and empty rank
    r0 = _eval(weight_version=_sync_version(5))
    r1 = _eval(weight_version=_sync_version(6))
    merged = merge_gate_reports([r0, r1])
    assert merged["passed"] is False
    assert any("rank 1 weight_version mismatch" in r for r in merged["failure_reasons"])

    bad_wv_rep = _eval(weight_version={})
    assert bad_wv_rep["passed"] is False
    assert any("weight_version" in r for r in bad_wv_rep["failure_reasons"])

    overflow_rep = _eval(actor_logprobs=lp + 1000.0)
    assert overflow_rep["passed"] is False
    assert any("non-finite k3_kl" in r for r in overflow_rep["failure_reasons"])

    empty_lp_rank = _eval(actor_logprobs=lp[:1], weight_version=_sync_version(5))
    merged_with_empty = merge_gate_reports([empty_lp_rank, r0])
    assert merged_with_empty["passed"] is False
    assert merged_with_empty["logprobs"]["excluded_ranks"] == [0]
    assert merged_with_empty["logprobs"]["tokens_compared"] == lp.numel()
    assert merged_with_empty["logprobs"]["max_abs_diff"] == 0.0
    assert merged_with_empty["logprobs"]["pearson"] == pytest.approx(1.0)

    # 6. site_key mismatch fails closed without polluting selection_mismatches
    site_rep = _eval(rollout_traces=_sample_traces()[:1], actor_traces=_sample_traces()[2:3])
    assert site_rep["passed"] is False
    assert site_rep["first_drift"]["reason"] == "site_key_mismatch"
    assert any("site_key_mismatch" in r for r in site_rep["failure_reasons"])
    assert site_rep["selection_mismatches"] == {
        "route_replay": 0,
        "qsa_selected_block": 0,
        "kv_fp4_scale": 0,
        "gdn_state": 0,
    }

    # 7. CLI rejects one-sided metadata presence
    torch.save(
        {
            "selected_logprobs": lp,
            "weight_version": _sync_version(1).__dict__,
            "precision_pair": _strict_precision().to_dict(),
        },
        tmp_path / "rollout.pt",
    )
    torch.save(
        {"selected_logprobs": lp, "weight_version": _sync_version(1).__dict__},
        tmp_path / "actor.pt",
    )
    res_one_sided = _run_cli("compare", "--dump", str(tmp_path))
    assert res_one_sided.returncode != 0
    assert "disagree on presence of 'precision_pair'" in res_one_sided.stderr


@pytest.mark.parametrize("digest", [None, "", "a" * 63, "F" * 64, "z" * 64, "a" * 64])
def test_strict_snapshot_must_match_precision_endpoints(digest: str | None) -> None:
    report = _eval(
        weight_version=replace(
            _sync_version(), actor_weight_sha256=digest, rollout_weight_sha256=digest
        ),
        precision_pair=_strict_precision(),
    )
    expected = "weight_sha256 mismatch" if digest == "a" * 64 else "actor_weight_sha256 must be"
    assert report["passed"] is False
    assert any(expected in r for r in report["failure_reasons"])

    # Actor vs rollout digest mismatch must fail closed even without precision_pair
    split_rep = _eval(weight_version=replace(_sync_version(), rollout_weight_sha256="a" * 64))
    assert split_rep["passed"] is False
    assert any("weight_sha256 mismatch" in r for r in split_rep["failure_reasons"])


def test_merge_rejects_different_backends_with_same_profile_id() -> None:
    pair = _strict_precision()
    reports = []
    for endpoint in (pair, replace(pair, backend="rocm")):
        report = _eval(precision_pair=endpoint)
        assert report["passed"] is True
        assert report["precision"] == endpoint.to_dict()
        reports.append(report)
    assert reports[0]["precision"]["profile_id"] == reports[1]["precision"]["profile_id"]
    merged = merge_gate_reports(reports)
    assert merged["passed"] is False
    assert any("rank 1 precision mismatch" in r for r in merged["failure_reasons"])

    # merge with require_release_profile=True rejects non-release rank reports
    non_release = _eval()  # no precision_pair
    assert merge_gate_reports([non_release])["passed"] is True
    merged_rel = merge_gate_reports([non_release], require_release_profile=True)
    assert merged_rel["passed"] is False
    assert any("missing precision_pair" in r for r in merged_rel["failure_reasons"])

    # expected_layer_ids enforces full layer coverage
    cov_rep = _eval(expected_layer_ids=[0, 1, 2, 3])
    assert cov_rep["passed"] is False
    assert any("missing expected layer coverage: [1]" in r for r in cov_rep["failure_reasons"])


@pytest.mark.parametrize("field", ["requested_backend", "actual_backend"])
@pytest.mark.parametrize("value", ["", "  ", None, 0])
def test_trace_mapping_rejects_invalid_backend(field: str, value: object) -> None:
    row = {**_sample_traces()[0].__dict__, field: value}
    with pytest.raises(ValueError, match=field):
        LayerTraceRecord.from_mapping(row)


def test_trace_requires_explicit_fallback_evidence() -> None:
    row = dict(_sample_traces()[0].__dict__)
    del row["fallback_used"]
    with pytest.raises(KeyError, match="fallback_used"):
        LayerTraceRecord.from_mapping(row)
    with pytest.raises(ValueError, match="fallback_used"):
        LayerTraceRecord.from_mapping({**row, "fallback_used": 0})


def test_response_mask_cannot_hide_active_token_drift() -> None:
    payload = {
        "rollout_log_probs": torch.tensor([-1.0, -2.0]),
        "actor_log_probs": torch.tensor([-1.0, -3.0]),
        "response_mask": [1, 0],
        "active_mask": [True, True],
        "weight_version": _sync_version(),
        "rollout_traces": _sample_traces(),
        "actor_traces": _sample_traces(),
    }
    with pytest.raises(ValueError, match="response_mask and active_mask disagree"):
        evaluate_rollout_logprob_diff_payload(payload)
    with pytest.raises(ValueError, match="zeros and ones"):
        evaluate_rollout_logprob_diff_payload({**payload, "response_mask": [1, 2]})
    report = evaluate_rollout_logprob_diff_payload({**payload, "active_mask": [True, False]})
    assert report["passed"] is True
    assert report["logprobs"]["tokens_compared"] == 1


@pytest.mark.parametrize("field,value", [("layer_id", True), ("hc_stream", 0.5)])
def test_trace_site_identity_is_not_coerced(field: str, value: object) -> None:
    row = {**_sample_traces()[0].__dict__, field: value}
    with pytest.raises(ValueError, match=field):
        LayerTraceRecord.from_mapping(row)


def test_kernel_and_backend_differences_are_annotations_not_drift() -> None:
    row = _sample_traces()[0]
    # Train (chunked GDN) vs rollout (recurrent decode) using different kernels with equal hashes
    # must pass and surface the difference as a kernel_annotation.
    diff_kernel = replace(
        row, kernel_id="vllm.gdn_recurrent_decode", requested_backend="rocm", actual_backend="rocm"
    )
    report = _eval(rollout_traces=[row], actor_traces=[diff_kernel])
    assert report["passed"] is True
    assert report["first_drift"] is None
    assert len(report["kernel_annotations"]) == 1
    assert report["kernel_annotations"][0]["actor_kernel_id"] == "vllm.gdn_recurrent_decode"
    assert merge_gate_reports([report])["passed"] is True

    # requested_backend != actual_backend remains a hard failure even with equal tensor hashes.
    for req, act in (("rocm", "cuda"), ("cuda", "rocm")):
        bad = _eval(
            rollout_traces=[row],
            actor_traces=[replace(row, requested_backend=req, actual_backend=act)],
        )
        assert bad["passed"] is False
        assert any(f"actor_backend_mismatch ({req}!={act})" in r for r in bad["failure_reasons"])


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"mode": "off_policy"}, "trainer_mode and mode disagree"),
        ({"mode": "sync_colocate", "trainer_mode": None}, "trainer_mode"),
        ({"refit_acked": "false"}, "refit_acked must be a boolean"),
        ({"actor_weight_version": True}, "weight versions must be integers"),
        ({"samples": [{"token_policy_versions": [1, 2]}]}, "samples"),
        ({"weight_sha256": SHA}, "legacy weight_sha256"),
    ],
)
def test_weight_version_mapping_rejections(patch: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        WeightVersionMeta.from_mapping({**_sync_version(1).__dict__, **patch})


def test_merge_rejects_inconsistent_rank_verdicts() -> None:
    report = _eval()
    assert merge_gate_reports([report])["passed"] is True
    patches: tuple[dict[str, object], ...] = (
        {"passed": "false"},
        {"layers": []},
        {"layers": [{**report["layers"][0], "nodes_compared": True}]},
        {"logprobs": {**report["logprobs"], "pearson": 0.0}},
        {"diagnostic_only": True},
        {"selection_mismatches": {"gdn_state": 1}},
        {"layers": [{**report["layers"][0], "nodes_differ": 1}]},
        {"logprobs": {**report["logprobs"], "max_abs_diff": float("inf")}},
        {"logprobs": {**report["logprobs"], "k3_kl": float("nan")}},
        {"logprobs": {**report["logprobs"], "pearson": float("nan")}},
        {"weight_version": None},
        {"logprobs": {**report["logprobs"], "tokens_compared": 0}},
        {"logprobs": {**report["logprobs"], "mismatch_count": 1}},
        {"first_drift": {"index": 0, "layer_id": 0}},
    )
    for patch in patches:
        merged = merge_gate_reports([{**report, **patch}])
        assert merged["passed"] is False, patch
        assert any("rank 0" in r for r in merged["failure_reasons"])


@pytest.mark.parametrize("side", ["rollout_logprobs", "actor_logprobs"])
def test_gate_rejects_lossy_casts(side: str) -> None:
    lp = torch.tensor([-1.0], dtype=torch.float32)
    inputs = {"rollout_logprobs": lp, "actor_logprobs": lp}
    inputs[side] = lp.double() + 1e-12
    assert torch.equal(inputs[side].float(), lp)
    report = _eval(**inputs)
    assert report["passed"] is False
    assert any("float32" in reason for reason in report["failure_reasons"])


def test_cli_rejects_pickled_objects_with_serialization_hint(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.pt"
    torch.save({"weight_version": _sync_version()}, path)
    result = _run_cli("logprob-diff", "--input", str(path))
    assert result.returncode != 0
    assert "dataclasses.asdict" in result.stderr


@pytest.mark.parametrize(
    "field,value", [("refit_acked", 1), ("actor_weight_version", True), ("kv_fp4", 1)]
)
def test_dump_meta_checks_both_sides_before_equality(field: str, value: object) -> None:
    valid = {
        "weight_version": _sync_version(1).__dict__,
        "precision_pair": _strict_precision().to_dict(),
    }
    bad = copy.deepcopy(valid)
    target = bad["precision_pair"]["train"] if field == "kv_fp4" else bad["weight_version"]
    target[field] = value
    assert valid == bad
    for left, right in ((valid, bad), (bad, valid)):
        with pytest.raises(ValueError, match="boolean|integers"):
            _reconcile_dump_meta(left, right)


def test_release_requires_typed_logprobs() -> None:
    payload = {
        "weight_version": _sync_version(),
        "precision_pair": _strict_precision(),
        "rollout_traces": _sample_traces(),
        "actor_traces": _sample_traces(),
        "rollout_log_probs": [-1.0],
        "actor_log_probs": [-1.0 + 1e-12],
    }
    assert evaluate_rollout_logprob_diff_payload(payload)["passed"]
    report = evaluate_rollout_logprob_diff_payload(payload, require_release_profile=True)
    assert not report["passed"]
    assert "typed float32" in report["failure_reasons"][0]


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("logprobs", "tokens_compared", None),
        ("logprobs", "mismatch_count", "bad"),
        ("logprobs", "max_abs_diff", None),
        ("logprobs", "k3_kl", float("nan")),
        ("layers", "rollout_kernel_ids", []),
        ("layers", "actor_kernel_ids", [""]),
        ("layers", "nodes_differ", False),
        ("selection_mismatches", "route_replay", True),
        ("selection_mismatches", "gdn_state", 1),
        ("", "selection_mismatches", {}),
        ("", "first_drift", {"index": 1}),
        ("", "failure_reasons", None),
    ],
)
def test_merge_excludes_malformed_rank_before_aggregation(
    section: str, field: str, value: object
) -> None:
    lp = torch.tensor([-1.0])
    report = _eval(rollout_logprobs=lp, actor_logprobs=lp)
    bad = json.loads(json.dumps(report))
    target = bad[section] if section else bad
    if section == "layers":
        target = target[0]
    target[field] = value
    merged = merge_gate_reports([bad, report])
    assert not merged["passed"]
    assert merged["failure_reasons"][0].startswith("rank 0")
    assert merged["logprobs"]["excluded_ranks"] == [0]
    assert merged["logprobs"]["tokens_compared"] == 1
    assert merged["layers"] == report["layers"]
    assert merged["weight_version"] == report["weight_version"]
    assert [r["passed"] for r in merged["per_rank"]] == [False, True]


@pytest.mark.parametrize("name", ["schedule_id", "split_policy", "accumulation_dtype"])
def test_trace_mapping_preserves_optional_execution_fields(name: str) -> None:
    data = _sample_traces()[0].__dict__
    assert getattr(LayerTraceRecord.from_mapping({**data, name: "value"}), name) == "value"
    with pytest.raises(ValueError, match=name):
        LayerTraceRecord.from_mapping({**data, name: " "})


def test_dump_metadata_compares_resolved_fields_only() -> None:
    weight, precision = _sync_version(), _strict_precision()
    raw = asdict(weight)
    raw["mode"] = raw.pop("trainer_mode")
    left = {"weight_version": {**raw, "extra": torch.ones(2)}, "precision_pair": asdict(precision)}
    right = {
        "weight_version": {**asdict(weight), "extra": torch.ones(2)},
        "precision_pair": precision.to_dict(),
    }
    for a, b in ((left, right), (right, left)):
        assert _reconcile_dump_meta(a, b) == (None, weight, precision)
    with pytest.raises(ValueError, match="weight_version disagree"):
        _reconcile_dump_meta(left, {**right, "weight_version": asdict(_sync_version(99))})
    with pytest.raises(ValueError, match="precision_pair disagree"):
        _reconcile_dump_meta(
            left, {**right, "precision_pair": asdict(_strict_precision(kv_fp4=False))}
        )
