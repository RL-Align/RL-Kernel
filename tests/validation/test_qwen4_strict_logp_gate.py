# SPDX-License-Identifier: Apache-2.0
"""Tests for QW4-53 strict Qwen4-35B-A3B logprob gate and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair
from rl_engine.validation.models.qwen4_strict_logp_gate import (
    LayerTraceRecord,
    WeightVersionMeta,
    evaluate_qwen4_strict_logp_gate,
    evaluate_rollout_logprob_diff_payload,
    merge_gate_reports,
    tensor_sha256,
)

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
        weight_sha256=SHA,
    )


def test_strict_gate_passes_on_exact_match() -> None:
    lp = torch.tensor([[-1.25, -0.5, -2.0, -0.1]], dtype=torch.float32)
    mask = torch.tensor([[True, True, True, False]])
    traces = _sample_traces()
    report = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp,
        actor_logprobs=lp.clone(),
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
    assert len(report["layers"]) == 3


def test_small_kl_nonzero_bit_mismatch_fails_closed() -> None:
    rollout_lp = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32)
    actor_lp = rollout_lp.clone()
    actor_lp[1] += 1e-4  # tiny KL (~5e-9), still a bit mismatch
    report = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=rollout_lp,
        actor_logprobs=actor_lp,
        weight_version=_sync_version(),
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
        (2, "kernel_id", "vllm.fallback.qsa", "kernel_id_mismatch"),
    ],
)
def test_first_drift_pinpoints_qwen4_state_and_selection_mismatches(
    trace_idx: int, field: str, bad_value: str, expected_reason: str
) -> None:
    lp = torch.tensor([-0.5, -1.0], dtype=torch.float32)
    r_traces = _sample_traces()
    a_traces = list(_sample_traces())
    target = a_traces[trace_idx]
    a_traces[trace_idx] = LayerTraceRecord(**{**target.__dict__, field: bad_value})

    report = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp,
        actor_logprobs=lp,
        weight_version=_sync_version(),
        rollout_traces=r_traces,
        actor_traces=a_traces,
    )
    assert report["passed"] is False
    fd = report["first_drift"]
    assert fd is not None
    assert fd["layer_id"] == target.layer_id
    assert fd["layer_type"] == target.layer_type
    assert fd["reason"] == expected_reason


def test_silent_fallback_and_version_or_profile_violations_fail_closed() -> None:
    lp = torch.tensor([-0.5, -1.0], dtype=torch.float32)
    r_traces = _sample_traces()
    r_traces[0] = LayerTraceRecord(
        **{**r_traces[0].__dict__, "fallback_used": True, "actual_backend": "triton"}
    )
    report = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp,
        actor_logprobs=lp,
        weight_version={
            "trainer_mode": "colocate_async",
            "actor_weight_version": 10,
            "rollout_weight_version": 9,
            "refit_acked": False,
        },
        rollout_traces=r_traces,
        actor_traces=_sample_traces(),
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
    lp0 = torch.tensor([-1.0, -2.0], dtype=torch.float32)
    lp1 = torch.tensor([-1.5, -2.5], dtype=torch.float32)
    r0 = evaluate_rollout_logprob_diff_payload(
        {
            "old_log_probs": lp0,
            "ref_log_probs": lp0,
            "weight_version": _sync_version(3).__dict__,
            "rollout_traces": _sample_traces(),
            "actor_traces": _sample_traces(),
        }
    )
    lp1_bad = lp1.clone()
    lp1_bad[0] += 1e-3
    r1 = evaluate_rollout_logprob_diff_payload(
        {
            "rollout_log_probs": lp1,
            "actor_log_probs": lp1_bad,
            "weight_version": _sync_version(3).__dict__,
            "rollout_traces": _sample_traces(),
            "actor_traces": _sample_traces(),
        }
    )
    merged = merge_gate_reports([r0, r1])
    assert r0["passed"] is True
    assert r1["passed"] is False
    assert merged["passed"] is False
    assert merged["logprobs"]["tokens_compared"] == 4
    assert merged["logprobs"]["mismatch_count"] == 1
    assert len(merged["per_rank"]) == 2


def test_cli_compare_logprob_diff_and_non_bi(tmp_path: Path) -> None:
    lp = torch.tensor([-0.75, -1.25, -2.5], dtype=torch.float32)
    wv = _sync_version(4).__dict__
    traces = [t.__dict__ for t in _sample_traces()]
    dump_obj = {"selected_logprobs": lp, "weight_version": wv, "traces": traces}
    torch.save(dump_obj, tmp_path / "rollout.pt")
    torch.save(dump_obj, tmp_path / "actor.pt")

    out_json = tmp_path / "report.json"
    env = {**os.environ, "PYTHONPATH": str(SCRIPT.parents[1])}
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "compare", "--dump", str(tmp_path), "--out", str(out_json)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True

    # Negative-control --non-bi returns 0 even when mismatch is detected
    bad_payload = tmp_path / "diff.pt"
    torch.save(
        {"rollout_log_probs": lp, "actor_log_probs": lp + 1e-3, "weight_version": wv},
        bad_payload,
    )
    res_fail = subprocess.run(
        [sys.executable, str(SCRIPT), "logprob-diff", "--input", str(bad_payload)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res_fail.returncode == 1

    res_non_bi = subprocess.run(
        [sys.executable, str(SCRIPT), "logprob-diff", "--input", str(bad_payload), "--non-bi"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res_non_bi.returncode == 0


def test_fail_closed_regressions_for_release_profile_merge_types_and_site_key(
    tmp_path: Path,
) -> None:
    lp = torch.tensor([-0.5, -1.0], dtype=torch.float32)
    # 1. Missing precision_pair with require_release_profile=True must fail closed
    rep = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp,
        actor_logprobs=lp,
        weight_version=_sync_version(),
        require_release_profile=True,
    )
    assert rep["passed"] is False
    assert any("missing precision_pair" in r for r in rep["failure_reasons"])

    # 2. Cross-rank weight_version disagreement fails merged report
    r0 = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp, actor_logprobs=lp, weight_version=_sync_version(5)
    )
    r1 = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp, actor_logprobs=lp, weight_version=_sync_version(6)
    )
    merged = merge_gate_reports([r0, r1])
    assert merged["passed"] is False
    assert any("rank 1 weight_version mismatch" in r for r in merged["failure_reasons"])

    # 3. String "false" for refit_acked or bool for weight version must raise
    with pytest.raises(ValueError, match="refit_acked must be a boolean"):
        WeightVersionMeta.from_mapping(
            {
                "trainer_mode": "sync_colocate",
                "actor_weight_version": 1,
                "rollout_weight_version": 1,
                "refit_acked": "false",
            }
        )
    with pytest.raises(ValueError, match="weight versions must be integers"):
        WeightVersionMeta.from_mapping(
            {
                "trainer_mode": "sync_colocate",
                "actor_weight_version": True,
                "rollout_weight_version": 1,
                "refit_acked": True,
            }
        )

    # 4. site_key mismatch does not pollute selection_mismatches
    r_tr = _sample_traces()[:1]
    a_tr = _sample_traces()[2:3]
    site_rep = evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=lp,
        actor_logprobs=lp,
        weight_version=_sync_version(),
        rollout_traces=r_tr,
        actor_traces=a_tr,
    )
    assert site_rep["first_drift"]["reason"] == "site_key_mismatch"
    assert site_rep["selection_mismatches"] == {
        "route_replay": 0,
        "qsa_selected_block": 0,
        "kv_fp4_scale": 0,
        "gdn_state": 0,
    }

    # 5. CLI rejects disagreeing rollout.pt vs actor.pt weight_version
    torch.save(
        {"selected_logprobs": lp, "weight_version": _sync_version(1).__dict__},
        tmp_path / "rollout.pt",
    )
    torch.save(
        {"selected_logprobs": lp, "weight_version": _sync_version(2).__dict__},
        tmp_path / "actor.pt",
    )
    env = {**os.environ, "PYTHONPATH": str(SCRIPT.parents[1])}
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "compare", "--dump", str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode != 0
    assert "disagree" in res.stderr
