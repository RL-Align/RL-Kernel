"""CPU tests for bundle path and content integrity."""

import json

import pytest

from tools.validation.kimi_k31_evidence_bundle import REQUIRED, evidence_path, make_manifest, verify

REV = "a" * 40
MATCH = {"seed": 42}


def fixture(root):
    data = {
        "comparison.json": {"schema": "kimi-k31.comparison-check.v1", "conditions_match": True,
                            "native_run_id": "n", "strict_run_id": "s", "match": MATCH},
        "strict/consistency.json": {"schema": "kimi-k31.multiupdate-report.v1", "pass": True,
                                   "updates": 3, "tokens": 10, "mismatched_tokens": 0, "run_id": "s"},
        "performance.json": {"schema": "kimi-k31.perf-report.v1",
                             "native": {"run_id": "n"}, "strict": {"run_id": "s"}},
    }
    for arm, run_id in (("native", "n"), ("strict", "s")):
        data[f"{arm}/run.json"] = {"schema": "kimi-k31.comparison-run.v1", "arm": arm,
                                  "run_id": run_id, "state": "observed", "rlk_revision": REV,
                                  "match": MATCH}
    for name in REQUIRED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data[name]) if name in data else "synthetic test evidence\n")
    return make_manifest(root, list(REQUIRED), REV)


def test_integrity(tmp_path):
    manifest = fixture(tmp_path)
    verify(tmp_path, manifest)
    (tmp_path / "native/runtime.log").write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        verify(tmp_path, manifest)


def test_missing_files(tmp_path):
    # Exercise the completeness gate, not the empty-input guard.
    (tmp_path / "comparison.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required CUDA evidence"):
        make_manifest(tmp_path, ["comparison.json"], REV)


def test_paths(tmp_path):
    with pytest.raises(ValueError):
        evidence_path(tmp_path, "../outside")
    (tmp_path / "real").write_text("test")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(ValueError, match="Symlink"):
        evidence_path(tmp_path, "link")


def test_reject_run_conditions_different_from_report(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "strict/run.json"
    run = json.loads(path.read_text())
    run["match"]["seed"] += 1
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="Mismatched strict conditions"):
        make_manifest(tmp_path, list(REQUIRED), REV)


def test_reject_failed_consistency(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "strict/consistency.json"
    evidence = json.loads(path.read_text())
    evidence["pass"] = False
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="strict update evidence"):
        make_manifest(tmp_path, list(REQUIRED), REV)


def test_probe_integrity_rejects_missing_or_changed_artifact(tmp_path):
    from tools.validation.kimi_k31_evidence_bundle import make_probe_manifest

    artifact = tmp_path / "probe.log"
    artifact.write_text("test fixture\n")
    manifest = make_probe_manifest(tmp_path, [artifact.name], REV)
    verify(tmp_path, manifest)
    artifact.write_text("different\n")
    with pytest.raises(ValueError, match="changed"):
        verify(tmp_path, manifest)
    artifact.unlink()
    with pytest.raises(ValueError, match="Missing"):
        verify(tmp_path, manifest)


def test_probe_schema_cannot_claim_full_acceptance(tmp_path):
    from tools.validation.kimi_k31_evidence_bundle import make_probe_manifest

    (tmp_path / "probe.log").write_text("test fixture\n")
    manifest = make_probe_manifest(tmp_path, ["probe.log"], REV)
    manifest["schema"] = "kimi-k31.cuda-bundle.v1"
    with pytest.raises(ValueError, match="required CUDA evidence"):
        verify(tmp_path, manifest)

@pytest.mark.parametrize("bad_manifest", [
    [], None, "invalid", {"schema": []}, {"schema": "kimi-k31.cuda-bundle.v1"},
    {"schema": "kimi-k31.cuda-bundle.v1", "rlk_revision": REV, "artifacts": []},
    {"schema": "kimi-k31.cuda-bundle.v1", "rlk_revision": REV, "artifacts": {"x": None}},
])
def test_reject_malformed_manifest(tmp_path, bad_manifest):
    with pytest.raises(ValueError, match="Invalid manifest"):
        verify(tmp_path, bad_manifest)


@pytest.mark.parametrize("field,value", [
    ("updates", "3"), ("updates", True), ("tokens", "10"), ("tokens", False),
    ("mismatched_tokens", "0"), ("mismatched_tokens", False),
])
def test_reject_invalid_consistency_counts(tmp_path, field, value):
    fixture(tmp_path)
    path = tmp_path / "strict/consistency.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    evidence[field] = value
    path.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(ValueError, match="strict update evidence"):
        make_manifest(tmp_path, list(REQUIRED), REV)


def test_reject_missing_comparison_run_id(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "comparison.json"
    conditions = json.loads(path.read_text(encoding="utf-8"))
    conditions.pop("native_run_id")
    path.write_text(json.dumps(conditions), encoding="utf-8")
    with pytest.raises(ValueError, match="native run ID"):
        make_manifest(tmp_path, list(REQUIRED), REV)
