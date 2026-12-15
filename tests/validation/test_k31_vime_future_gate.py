# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the Kimi-K3.1 Vime future gate (RFC #924 item 45).

``_good_smoke`` below is a *synthetic* schema fixture.  It proves the validator accepts a
well-formed artifact; it is not evidence that Vime ever ran K3.1.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from benchmarks.benchmark_kimi_k31_vime_future_gate import verify_evidence_entry
from rl_engine.validation import k31_vime_future_gate as gate
from rl_engine.validation.k31_framework_support_gate import CAPABILITY_AXES, K31_FRAMEWORK_RECORDS

H40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
H64 = "0123456789abcdef" * 4


def _h(seed: str) -> str:
    """Deterministic distinct 64-hex string."""
    import hashlib

    return hashlib.sha256(seed.encode()).hexdigest()


def _good_smoke() -> dict:
    trainer, rollout, trace = _h("trainer"), _h("rollout"), _h("trace")
    return {
        "schema_version": gate.VIME_SMOKE_SCHEMA_VERSION,
        "platform": "cuda",
        "vime": {"repo": "RL-Align/vime", "commit": H40},
        "rl_kernel": {"commit": "b" * 39 + "c"},
        "checkpoint": {"repo_id": "moonshotai/Kimi-K3.1-Pro", "revision": "c" * 39 + "d"},
        "rollout_engine": {"name": "vllm", "version": "0.34.0", "supports_k31_architecture": True},
        "optimizer_update": {
            "policy_version_before": 4,
            "policy_version_after": 5,
            "optimizer_steps": 1,
            "weights_sha256_before": _h("w0"),
            "weights_sha256_after": _h("w1"),
            "rollout_refreshed_policy_version": 5,
        },
        "logprobs": {
            "tokens_compared": 4096,
            "mismatched_tokens": 0,
            "trainer_source": "independent_recompute",
            "copied_from_rollout": False,
            "trainer_policy_version": 4,
            "rollout_policy_version": 4,
            "trainer_forward_calls": 1,
            "trainer_logprobs_sha256": trainer,
            "rollout_logprobs_sha256": rollout,
            "recompute_trace_sha256": trace,
        },
        "artifacts": {
            "vime_train_log": _h("train_log"),
            "rollout_log": _h("rollout_log"),
            "optimizer_update_log": _h("update_log"),
            "trainer_logprobs": trainer,
            "rollout_logprobs": rollout,
            "recompute_trace": trace,
        },
        "covered_requirement_ids": [r.id for r in gate.K31_VIME_REQUIREMENTS],
    }


def _errors(artifact) -> list[str]:
    result = gate.validate_smoke_artifact(artifact)
    assert result.valid == (not result.errors)
    return list(result.errors)


# ------------------------------------------------------------------------- default gate state
def test_gate_is_blocked_by_default():
    result = gate.evaluate_vime_gate()
    assert result["status"] == gate.GATE_BLOCKED
    assert result["baseline_claim_allowed"] is False
    assert result["smoke_supplied"] is False
    assert result["unmet_requirement_ids"] == [r.id for r in gate.K31_VIME_REQUIREMENTS]
    assert result["framework_gate_consistent"] is True


def test_baseline_claim_is_refused_without_a_valid_smoke():
    with pytest.raises(gate.VimeFutureGateError, match="no Vime K3.1 baseline claim"):
        gate.assert_vime_baseline_claim_allowed()
    broken = _good_smoke()
    del broken["optimizer_update"]
    with pytest.raises(gate.VimeFutureGateError):
        gate.assert_vime_baseline_claim_allowed(broken)
    result = gate.evaluate_vime_gate(broken)
    assert result["status"] == gate.GATE_BLOCKED
    assert result["smoke_supplied"] is True and result["smoke_valid"] is False
    assert result["smoke_errors"]


@pytest.mark.parametrize("bad", [None, {}, [], "smoke", 7, {"schema_version": "x"}])
def test_non_artifacts_are_rejected(bad):
    assert _errors(bad)
    assert gate.evaluate_vime_gate(bad)["baseline_claim_allowed"] is False


def test_well_formed_smoke_validates_and_unblocks_the_gate():
    assert _errors(_good_smoke()) == []
    result = gate.evaluate_vime_gate(_good_smoke())
    assert result["status"] == gate.GATE_SMOKE_VALIDATED
    assert result["baseline_claim_allowed"] is True
    assert result["unmet_requirement_ids"] == []
    # item 02 still says unsupported: the gate tells the caller to update it.
    assert result["framework_gate_update_required"] is True
    gate.assert_vime_baseline_claim_allowed(_good_smoke())


# ---- every schema field fails closed
def _paths():
    smoke = _good_smoke()
    for top in gate.SMOKE_TOP_FIELDS:
        yield (top,)
        if isinstance(smoke[top], dict):
            for sub in smoke[top]:
                yield (top, sub)


def _ids(path):
    return ".".join(path)


@pytest.mark.parametrize("path", list(_paths()), ids=_ids)
def test_missing_field_fails_closed(path):
    smoke = _good_smoke()
    target = smoke
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    errors = _errors(smoke)
    assert errors, f"deleting {_ids(path)} was accepted"
    assert gate.evaluate_vime_gate(smoke)["status"] == gate.GATE_BLOCKED


@pytest.mark.parametrize("path", [p for p in _paths() if len(p) == 2], ids=_ids)
def test_wrong_type_field_fails_closed(path):
    smoke = _good_smoke()
    smoke[path[0]][path[1]] = object()
    assert _errors(smoke)


@pytest.mark.parametrize("section", list(gate.SMOKE_SECTION_FIELDS))
def test_unexpected_field_fails_closed(section):
    smoke = _good_smoke()
    smoke[section]["surprise"] = 1
    assert any("unexpected field" in e for e in _errors(smoke))
    top = _good_smoke()
    top["surprise"] = 1
    assert any("unexpected field" in e for e in _errors(top))


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda s: s.update(schema_version="v0"), "schema_version"),
        (lambda s: s.update(platform="tpu"), "platform"),
        (lambda s: s["vime"].update(repo="vllm-project/vime"), "vime.repo"),
        (lambda s: s["vime"].update(commit="main"), "vime.commit"),
        (lambda s: s["vime"].update(commit="0" * 40), "vime.commit"),
        (lambda s: s["vime"].update(commit="A" * 40), "vime.commit"),
        (lambda s: s["rl_kernel"].update(commit=H40[:39]), "rl_kernel.commit"),
        (lambda s: s["checkpoint"].update(repo_id="moonshotai/Kimi-K2"), "checkpoint.repo_id"),
        (lambda s: s["checkpoint"].update(revision="main"), "checkpoint.revision"),
        (lambda s: s["rollout_engine"].update(name="tgi"), "rollout_engine.name"),
        (lambda s: s["rollout_engine"].update(version=""), "rollout_engine.version"),
        (lambda s: s["rollout_engine"].update(version="unknown"), "rollout_engine.version"),
        (lambda s: s["rollout_engine"].update(supports_k31_architecture=False), "supports_k31"),
        (lambda s: s["rollout_engine"].update(supports_k31_architecture=1), "supports_k31"),
        (lambda s: s["optimizer_update"].update(policy_version_after=4), "policy_version_after"),
        (lambda s: s["optimizer_update"].update(policy_version_after=True), "policy_version_after"),
        (lambda s: s["optimizer_update"].update(policy_version_before=-1), "policy_version_before"),
        (lambda s: s["optimizer_update"].update(optimizer_steps=0), "optimizer_steps"),
        (lambda s: s["optimizer_update"].update(optimizer_steps=True), "optimizer_steps"),
        (
            lambda s: s["optimizer_update"].update(weights_sha256_after=_h("w0")),
            "not a real update",
        ),
        (lambda s: s["optimizer_update"].update(weights_sha256_before="1" * 64), "weights_sha256"),
        (lambda s: s["optimizer_update"].update(rollout_refreshed_policy_version=4), "refreshed"),
        (lambda s: s["logprobs"].update(tokens_compared=0), "tokens_compared"),
        (lambda s: s["logprobs"].update(mismatched_tokens=-1), "mismatched_tokens"),
        (lambda s: s["logprobs"].update(mismatched_tokens=5000), "mismatched_tokens"),
        (lambda s: s["logprobs"].update(trainer_policy_version=5), "trainer_policy_version"),
        (lambda s: s["logprobs"].update(rollout_policy_version=3), "rollout_policy_version"),
        (lambda s: s["logprobs"].update(trainer_forward_calls=0), "trainer_forward_calls"),
        (lambda s: s["logprobs"].update(trainer_logprobs_sha256="abc"), "trainer_logprobs_sha256"),
        (lambda s: s["logprobs"].update(rollout_logprobs_sha256=None), "rollout_logprobs_sha256"),
        (lambda s: s["artifacts"].update(vime_train_log="xyz"), "vime_train_log"),
        (lambda s: s["artifacts"].update(extra_log="xyz"), "extra_log"),
        (lambda s: s["artifacts"].update(trainer_logprobs=_h("other")), "trainer_logprobs"),
        (lambda s: s["artifacts"].update(recompute_trace=_h("other")), "recompute_trace"),
        (lambda s: s.update(covered_requirement_ids=["V01"]), "does not cover"),
        (lambda s: s.update(covered_requirement_ids="V01"), "covered_requirement_ids"),
        (lambda s: s["covered_requirement_ids"].append("V99"), "unknown ids"),
    ],
)
def test_inconsistent_values_fail_closed(mutate, fragment):
    smoke = _good_smoke()
    mutate(smoke)
    errors = _errors(smoke)
    assert errors and any(fragment in e for e in errors), errors
    assert gate.evaluate_vime_gate(smoke)["baseline_claim_allowed"] is False


# ------------------------------------------------------------------------------ copied logprobs
@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s["logprobs"].update(copied_from_rollout=True),
        lambda s: s["logprobs"].update(copied_from_rollout="false"),
        lambda s: s["logprobs"].update(trainer_source="rollout_copy"),
        lambda s: s["logprobs"].update(trainer_source="rollout"),
        lambda s: s["logprobs"].update(trainer_forward_calls=0),
        lambda s: s["logprobs"].update(recompute_trace_sha256=_h("rollout")),
        lambda s: s["logprobs"].update(recompute_trace_sha256=_h("trainer")),
        lambda s: s["logprobs"].update(trainer_policy_version=3),
    ],
)
def test_copied_rollout_logprobs_are_rejected(mutate):
    smoke = _good_smoke()
    mutate(smoke)
    assert _errors(smoke)
    with pytest.raises(gate.VimeFutureGateError):
        gate.assert_vime_baseline_claim_allowed(smoke)


def test_identical_logprob_hash_needs_independent_provenance():
    """Strict zero-mismatch runs may hash equal, but only with a distinct recompute trace."""
    smoke = _good_smoke()
    smoke["logprobs"]["rollout_logprobs_sha256"] = smoke["logprobs"]["trainer_logprobs_sha256"]
    smoke["artifacts"]["rollout_logprobs"] = smoke["artifacts"]["trainer_logprobs"]
    assert _errors(smoke) == []
    smoke["logprobs"]["mismatched_tokens"] = 3
    assert any("inconsistent" in e for e in _errors(smoke))
    smoke["logprobs"]["mismatched_tokens"] = 0
    smoke["logprobs"]["trainer_forward_calls"] = 0
    assert _errors(smoke)


# --------------------------------------------------------------- consistency with the item-02 gate
def _records_with_vime(**capabilities):
    out = []
    for record in K31_FRAMEWORK_RECORDS:
        if record.framework == "vime":
            caps = dict(record.capabilities)
            caps.update(capabilities)
            record = dataclasses.replace(record, capabilities=caps)
        out.append(record)
    return tuple(out)


def test_framework_gate_agrees_with_this_gate_today():
    assert gate.check_framework_gate_consistency() == ()
    vime = next(r for r in K31_FRAMEWORK_RECORDS if r.framework == "vime")
    assert set(vime.capabilities) == set(CAPABILITY_AXES)
    assert set(vime.capabilities.values()) == {"unsupported"}
    assert vime.repo == gate.VIME_REPO and vime.role == "future_gate"
    assert not vime.merged_to_main and vime.pinned_head_sha == ""


@pytest.mark.parametrize("axis", CAPABILITY_AXES)
@pytest.mark.parametrize("tier", ["main", "pr", "draft_pr", "custom_image"])
def test_vime_marked_supported_without_smoke_fails(axis, tier):
    records = _records_with_vime(**{axis: tier})
    errors = gate.check_framework_gate_consistency(records)
    assert errors and axis in errors[0]
    result = gate.evaluate_vime_gate(records=records)
    assert result["framework_gate_consistent"] is False
    assert result["status"] == gate.GATE_BLOCKED
    # an invalid smoke does not excuse it either
    bad = _good_smoke()
    bad["logprobs"]["copied_from_rollout"] = True
    assert gate.check_framework_gate_consistency(records, bad)


def test_vime_supported_with_valid_smoke_is_consistent():
    records = _records_with_vime(**{axis: "pr" for axis in CAPABILITY_AXES})
    assert gate.check_framework_gate_consistency(records, _good_smoke()) == ()
    result = gate.evaluate_vime_gate(_good_smoke(), records=records)
    assert result["status"] == gate.GATE_SMOKE_VALIDATED
    assert result["framework_gate_update_required"] is False


def test_framework_gate_structural_problems_are_inconsistent():
    no_vime = tuple(r for r in K31_FRAMEWORK_RECORDS if r.framework != "vime")
    assert gate.check_framework_gate_consistency(no_vime)
    vime = next(r for r in K31_FRAMEWORK_RECORDS if r.framework == "vime")
    for change in (
        {"repo": "someone/else"},
        {
            "role": "secondary_rocm_comparator",
            "main_head_sha": gate.VIME_MAIN_SHA,
            "pinned_head_sha": gate.VIME_MAIN_SHA,
        },
        {"merged_to_main": True},
    ):
        records = tuple(
            dataclasses.replace(r, **change) if r.framework == "vime" else r
            for r in K31_FRAMEWORK_RECORDS
        )
        assert gate.check_framework_gate_consistency(records), change
    assert vime.framework == "vime"


# ----------------------------------------------------------------------- evidence well-formedness
def test_requirements_validate_and_ids_are_unique():
    gate.validate_requirements()
    ids = [r.id for r in gate.K31_VIME_REQUIREMENTS]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)
    assert gate.K31_VIME_REQUIREMENTS[0].id == "V01"


def test_every_k31_gap_named_by_the_rfc_row_is_a_requirement():
    text = " ".join(r.area.lower() + " " + r.vime_gap.lower() for r in gate.K31_VIME_REQUIREMENTS)
    for needle in (
        "model registry",
        "converter",
        "kda",
        "conv state",
        "gated dsa",
        "indexer",
        "attnres",
        "situ-glu",
        "896",
        "top-16",
        "e_score_correction_bias",
        "mxfp4",
        "compressed-tensors",
        "lora",
        "adapter-only",
        "vllm",
        "moonvit",
        "smoke",
    ):
        assert needle in text, needle


def test_every_requirement_has_evidence_and_required_prs():
    for req in gate.K31_VIME_REQUIREMENTS:
        assert req.status in gate.REQUIREMENT_STATUSES
        assert req.evidence and req.required_prs
        for ev in req.evidence:
            assert len(ev.sha) == 40 and ev.sha in gate.AUDITED_REPOS[ev.repo]
            if ev.kind == gate.EVIDENCE_PRESENT:
                assert ev.line >= 1 and ev.path and ev.excerpt
                assert ev.citation() == f"{ev.repo}@{ev.sha[:8]}:{ev.path}:{ev.line}"
            else:
                assert ev.patterns
                cite = ev.citation()
                assert cite.startswith("absent: searched patterns") and ev.sha in cite
        for pr in req.required_prs:
            assert pr.side in gate.PR_SIDES
            assert pr.label()
        assert any(pr.side == "vime" or pr.side == "rl_kernel" for pr in req.required_prs)


def test_vime_evidence_is_pinned_to_the_audited_main_head():
    vime_refs = [
        ev for req in gate.K31_VIME_REQUIREMENTS for ev in req.evidence if ev.repo == gate.VIME_REPO
    ]
    assert vime_refs and all(ev.sha == gate.VIME_MAIN_SHA for ev in vime_refs)
    assert len(gate.VIME_COMPANION_BASE_SHA) == len(gate.VIME_COMPANION_TESTED_SHA) == 40


def test_rl_kernel_required_prs_match_the_rfc_snapshot():
    seen = set()
    for req in gate.K31_VIME_REQUIREMENTS:
        for pr in req.required_prs:
            if pr.side == "rl_kernel" and pr.rfc_item:
                name, number, state = gate.RFC_ITEM_SNAPSHOT[pr.rfc_item]
                assert (pr.pr_number, pr.state) == (number, state), (req.id, pr.rfc_item)
                seen.add(pr.rfc_item)
    # spot-check numbers straight from the issue table
    assert gate.RFC_ITEM_SNAPSHOT[11][1] == 930 and gate.RFC_ITEM_SNAPSHOT[24][1] == 935
    assert gate.RFC_ITEM_SNAPSHOT[23][1] == 931 and gate.RFC_ITEM_SNAPSHOT[16][1] == 932
    assert gate.RFC_ITEM_SNAPSHOT[26] == ("lm_head_selected_logp", None, "open")
    assert {11, 15, 20, 23, 24, 25, 58} <= seen


def test_provider_matrix_marks_every_unbound_op_missing():
    rows = {row.op: row for row in gate.K31_VIME_PROVIDER_MATRIX}
    present = {op for op, row in rows.items() if row.vime_provider == gate.PROVIDER_PRESENT}
    assert len(present) == 2  # selected logprob and the ROCm-only attention core
    for op, row in rows.items():
        if op not in present:
            assert row.vime_provider == gate.PROVIDER_MISSING and not row.provider_path
    joined = " ".join(rows)
    for needle in ("KDA", "DSA", "AttnRes", "SiTU", "MoE", "MXFP4", "MoonViT"):
        assert needle in joined
    for row in rows.values():
        assert row.rlk_prs() and all(i in gate.RFC_ITEM_SNAPSHOT for i in row.rfc_items)


def _evidence(**kw):
    base = dict(
        kind=gate.EVIDENCE_PRESENT,
        repo=gate.VIME_REPO,
        sha=gate.VIME_MAIN_SHA,
        path="a.py",
        line=1,
        excerpt="x",
    )
    base.update(kw)
    return gate.EvidenceRef(**base)


@pytest.mark.parametrize(
    "kw",
    [
        {"repo": "nobody/nothing"},
        {"sha": "f" * 40},
        {"sha": gate.VIME_MAIN_SHA[:8]},
        {"path": ""},
        {"line": 0},
        {"excerpt": "  "},
        {"kind": "maybe"},
        {"patterns": ("x",)},
        {"kind": gate.EVIDENCE_ABSENT, "path": "", "line": 0, "excerpt": "", "patterns": ()},
        {"kind": gate.EVIDENCE_ABSENT, "line": 0, "excerpt": "", "patterns": ("(",)},
        {"kind": gate.EVIDENCE_ABSENT, "patterns": ("x",)},  # still carries line/excerpt
    ],
)
def test_malformed_evidence_is_rejected(kw):
    with pytest.raises(gate.VimeFutureGateError):
        _evidence(**kw).validate()


def test_malformed_requirements_and_prs_are_rejected():
    good = gate.K31_VIME_REQUIREMENTS[0]
    for change in (
        {"id": "X1"},
        {"status": "done"},
        {"evidence": ()},
        {"required_prs": ()},
        {"vime_gap": " "},
    ):
        with pytest.raises(gate.VimeFutureGateError):
            dataclasses.replace(good, **change).validate()
    with pytest.raises(gate.VimeFutureGateError):
        gate.validate_requirements((good, good))
    with pytest.raises(gate.VimeFutureGateError):
        gate.validate_requirements(())
    bad_prs = [
        gate.RequiredPR("elsewhere", "r", "s"),
        gate.RequiredPR("vime", "r", "s", state="merged"),
        gate.RequiredPR("vime", "r", "s", state="in_review"),
        gate.RequiredPR("vime", "r", "s", rfc_item=99),
        gate.RequiredPR("vime", "r", "s", pr_number=-1),
        gate.RequiredPR("rl_kernel", "r", "s", rfc_item=11, pr_number=1, state="in_review"),
        gate.RequiredPR("rl_kernel", "r", "s", rfc_item=11),
        gate.RequiredPR("rl_kernel", "r", "s", pr_number=5, state="in_review"),
    ]
    for pr in bad_prs:
        with pytest.raises(gate.VimeFutureGateError):
            pr.validate()


def test_evaluate_rejects_malformed_requirement_lists():
    broken = dataclasses.replace(gate.K31_VIME_REQUIREMENTS[0], required_prs=())
    with pytest.raises(gate.VimeFutureGateError):
        gate.evaluate_vime_gate(requirements=(broken,))


# ------------------------------------------------ evidence verifier (used by the benchmark CLI)
def _snapshot(tmp_path, files: dict[str, str], sha=gate.VIME_MAIN_SHA):
    base = tmp_path / gate.VIME_REPO.replace("/", "__") / sha
    for rel, text in files.items():
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return tmp_path


def test_evidence_verifier_checks_lines_and_absence(tmp_path):
    root = _snapshot(tmp_path, {"a.py": "first\nsecond x here\n", "sub/b.py": "nothing\n"})
    assert verify_evidence_entry(root, _evidence(line=2, excerpt="second x"))["ok"]
    assert not verify_evidence_entry(root, _evidence(line=1, excerpt="second x"))["ok"]
    assert not verify_evidence_entry(root, _evidence(line=9, excerpt="x"))["ok"]
    assert not verify_evidence_entry(root, _evidence(path="missing.py"))["ok"]
    absent = dict(kind=gate.EVIDENCE_ABSENT, line=0, excerpt="", path="")
    assert verify_evidence_entry(root, _evidence(patterns=("kimi",), **absent))["ok"]
    hit = verify_evidence_entry(root, _evidence(patterns=("SECOND",), **absent))
    assert not hit["ok"] and "hit" in hit["detail"]
    scoped = _evidence(scope="sub", patterns=("second",), **absent)
    assert verify_evidence_entry(root, scoped)["ok"]
    partial = dataclasses.replace(scoped, scope="sub missing")
    assert not verify_evidence_entry(root, partial)["ok"]
    assert not verify_evidence_entry(root, _evidence(line=0, excerpt="second x"))["ok"]
    empty = _evidence(scope="sub/none", patterns=("x",), **absent)
    assert not verify_evidence_entry(root, empty)["ok"]
    no_snapshot = _evidence(sha=gate.VIME_MAIN_SHA)
    assert not verify_evidence_entry(tmp_path / "elsewhere", no_snapshot)["ok"]


def test_evidence_verifier_path_listing_mode(tmp_path):
    base = tmp_path / gate.MBRIDGE_REPO.replace("/", "__") / gate.MBRIDGE_PIN_SHA
    base.mkdir(parents=True)
    (base / ".tree.txt").write_text("mbridge/models/qwen3.py\nmbridge/models/glm4.py\n")
    ev = gate.EvidenceRef(
        gate.EVIDENCE_ABSENT,
        gate.MBRIDGE_REPO,
        gate.MBRIDGE_PIN_SHA,
        patterns=("kimi",),
        search=gate.SEARCH_PATHS,
    )
    assert verify_evidence_entry(tmp_path, ev)["ok"]
    (base / ".tree.txt").write_text("mbridge/models/kimi_k3.py\n")
    assert not verify_evidence_entry(tmp_path, ev)["ok"]


def test_gate_result_is_json_serializable():
    import json

    text = json.dumps(gate.evaluate_vime_gate())
    assert gate.GATE_BLOCKED in text and "V13" in text
    assert copy.deepcopy(gate.evaluate_vime_gate())["status"] == gate.GATE_BLOCKED
