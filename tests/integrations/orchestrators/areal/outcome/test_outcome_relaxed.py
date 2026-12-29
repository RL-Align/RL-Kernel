# SPDX-License-Identifier: Apache-2.0
"""Arm B2: the recorded selection, the evidence of the run, and the pilot-b launch (CPU)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    consistency_gate,
    launcher,
    pilot_a,
    relaxed,
    run_arm,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.arms import ArmUnavailable
from rl_engine.runtime import groups as group_module
from rl_engine.runtime.groups import GroupSwitchPlan, OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan
from tests.integrations.orchestrators.areal.outcome.test_outcome_adapter_launcher import EXAMPLE

pytestmark = pytest.mark.unit

PATHS = {
    "G1": ("rmsnorm", "rope"),
    "G2": ("qkv_proj", "o_proj", "ffn"),
    "G3": ("attention_core",),
    "G4": ("lm_head", "selected_logp"),
}
GROUPS = "G1,G3,G4"
REQUESTED = relaxed.selection_record(IntegrationPlan.from_groups(GROUPS).group_plan)["groups"]


def _readback(target: str, groups: str = GROUPS, *, silent=(), fallback=()) -> dict:
    """A real grouped readback of one worker that ran every path of its groups."""

    plan = IntegrationPlan.from_groups(groups)
    integration = FrameworkOperatorIntegration(
        framework="fake", target=target, plan=plan, rl_kernel_operators={}
    )
    for name in groups.split(","):
        for path in PATHS[name]:
            integration.record_group_hook(OperatorGroup(name), path, "fake")
            if path in silent:
                continue
            native = path in fallback
            integration.record_group_execution(
                OperatorGroup(name),
                path,
                f"fake.production.{path}" if native else f"rlkernel.{path}.v1",
                fallback_reason="unsupported dtype" if native else None,
            )
    return integration.readback()


def _run_dir(tmp_path: Path, *, training=4, rollout=4, **changes) -> Path:
    run = tmp_path / "pilot_b-B2-s1"
    readbacks = run / relaxed.READBACK_DIR
    readbacks.mkdir(parents=True)
    layout = {"train_tp": 4, "train_cp": 1, "rollout_tp": 4, "rollout_dp": 1}
    (run / "run_spec.json").write_text(json.dumps(layout))
    selection = relaxed.selection_record(IntegrationPlan.from_groups(GROUPS).group_plan)
    selection["preset"] = {"name": "p", "version": "1", "sha256": "ab"}
    (run / relaxed.SELECTION_FILE).write_text(json.dumps(selection))
    for target, count in (("training", training), ("rollout", rollout)):
        for rank in range(count):
            payload = changes.get(f"{target}{rank}") or _readback(target)
            (readbacks / f"{target}-{rank}.json").write_text(json.dumps(payload))
    return run


# ---------------------------------------------------------------------- selection


def test_a_group_list_has_no_preset_identity():
    record = relaxed.selection_record(IntegrationPlan.from_groups("G1,G4").group_plan)
    assert record["preset"] is None and record["bitwise_claim"] is False
    assert record["groups"] == {
        "G1": "rl_kernel", "G2": "native", "G3": "native", "G4": "rl_kernel", "G5": "native",
    }  # fmt: skip


def test_a_preset_is_recorded_as_its_registry_describes_it(monkeypatch):
    plan = IntegrationPlan.from_mode("relaxed", preset="dense-no-g5").group_plan
    identity = {"preset": {"name": "dense-no-g5", "version": "9", "sha256": "ab"}}
    monkeypatch.setattr(
        GroupSwitchPlan, "to_preset_selection_record", lambda self: identity, raising=False
    )
    assert relaxed.selection_record(plan) == identity
    monkeypatch.delattr(GroupSwitchPlan, "to_preset_selection_record")
    with pytest.raises(ArmUnavailable, match="no recorded version and hash"):
        relaxed.selection_record(plan)


# ----------------------------------------------------------------------- evidence


def test_a_run_that_kept_its_preset(tmp_path):
    run = _run_dir(tmp_path)
    evidence = relaxed.write_evidence(run)
    assert evidence["status"] == "as_preset", evidence
    assert evidence["adherence_verified"] and not evidence["deviates_from_preset"]
    assert evidence["preset"] == {"name": "p", "version": "1", "sha256": "ab"}
    assert evidence["groups"]["G4"]["training"]["subpath_calls"] == {
        "lm_head": 4,
        "selected_logp": 4,
    }
    assert json.loads((run / relaxed.EVIDENCE_FILE).read_text()) == evidence
    assert relaxed.main([str(run)]) == 0


@pytest.mark.parametrize(
    ("change", "status", "text"),
    [
        ({"rollout2": _readback("rollout", fallback=("rope",))}, "deviated", "G1 rollout: 1 fall"),
        ({"training0": _readback("training", "G1,G2,G3,G4")}, "deviated", "native group ran"),
        ({"rollout0": _readback("rollout", "G1,G3")}, "deviated", "G4 rollout: enabled"),
        ({"training": 3}, "evidence_missing", "training: 3 of 4 workers"),
        (
            {"rollout3": _readback("rollout", silent=("lm_head",))},
            "evidence_missing",
            "G4.lm_head/rollout: ran in 3 of 4 workers",
        ),
        ({"rollout": 0}, "evidence_missing", "G3/rollout"),
        ({"training": 0, "rollout": 0}, "no_evidence", "G1/training"),
    ],
)
def test_a_run_that_did_not_is_never_as_preset(tmp_path, change, status, text):
    run = _run_dir(tmp_path, **change)
    evidence = relaxed.write_evidence(run)
    assert evidence["status"] == status
    assert not evidence["adherence_verified"]
    assert any(text in line for line in evidence["reasons"] + evidence["evidence_missing"])
    assert relaxed.main([str(run)]) == 1


def test_a_process_without_a_model_is_not_counted(tmp_path):
    idle = _readback("rollout", silent=[path for paths in PATHS.values() for path in paths])
    run = _run_dir(tmp_path, rollout=5, rollout4=idle)
    evidence = relaxed.write_evidence(run)
    assert evidence["status"] == "as_preset", evidence["evidence_missing"]
    assert evidence["groups"]["G1"]["rollout"]["workers"] == 5
    assert evidence["groups"]["G1"]["rollout"]["subpath_workers"] == {"rmsnorm": 4, "rope": 4}


def test_a_required_path_that_never_ran_is_missing():
    workers = [
        ("t.json", _readback("training", silent=("rope",))),
        ("r.json", _readback("rollout")),
    ]
    evidence = relaxed.evidence_from_readbacks(REQUESTED, workers)
    assert evidence["status"] == "evidence_missing"
    assert evidence["evidence_missing"] == ["G1.rope/training"]


def test_an_unreadable_readback_is_not_ignored(tmp_path):
    run = _run_dir(tmp_path)
    (run / relaxed.READBACK_DIR / "torn.json").write_text('{"target": "roll')
    evidence = relaxed.write_evidence(run)
    assert evidence["status"] == "evidence_missing"
    assert evidence["evidence_missing"] == ["unreadable readback torn.json"]


def test_a_run_without_a_selection_is_not_relaxed(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a relaxed run"):
        relaxed.write_evidence(tmp_path)


# -------------------------------------------------------------------- strict gate


@pytest.mark.parametrize(
    ("options", "sides"),
    [
        ({}, ["rollout", "training"]),
        ({"silent": ("rope",)}, []),
        ({"fallback": ("rope",)}, []),
    ],
)
def test_the_strict_gate_reads_rope_from_the_grouped_readback(tmp_path, options, sides):
    for target in ("training", "rollout"):
        path = tmp_path / f"{target}.json"
        path.write_text(json.dumps(_readback(target, **options)))
    summary = consistency_gate.readback_summary(tmp_path)
    assert summary["rope_roles"] == sides and summary["unreadable"] == []
    problems = consistency_gate.readback_problems(summary, required=True)
    assert (problems == []) is bool(sides)


# ------------------------------------------------------------------- pilot b launch


@pytest.fixture
def inputs(tmp_path):
    model = tmp_path / "Qwen3-8B-Base"
    model.mkdir()
    config = {"vocab_size": 151936, "architectures": ["Qwen3ForCausalLM"]}
    (model / "config.json").write_text(json.dumps(config))
    (tmp_path / "data" / "dapo-math-17k").mkdir(parents=True)
    example = tmp_path / "AReaL" / launcher.EXAMPLE_CONFIG
    example.parent.mkdir(parents=True)
    example.write_text(EXAMPLE)
    git = ["git", "-C", str(tmp_path / "AReaL"), "-c", "user.name=t", "-c", "user.email=t@t"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "--no-verify", "-m", "x"]):
        subprocess.run([*git, *command], check=True)
    rest = [
        "--model", str(model), "--data", str(tmp_path / "data"), "--areal-root",
        str(tmp_path / "AReaL"), "--no-validate", "--launcher", "adapter",
    ]  # fmt: skip
    return tmp_path / "runs", rest


@pytest.fixture
def registered_preset(monkeypatch):
    """The protocol's preset with G1, G3 and G4, whatever this tree registers."""

    enabled = frozenset(OperatorGroup(name) for name in GROUPS.split(","))
    presets = {"relaxed-dense-v0": (group_module.ModelFamily.DENSE, enabled)}
    monkeypatch.setattr(group_module, "GROUP_PRESETS", presets)
    record = relaxed.selection_record(IntegrationPlan.from_groups(GROUPS).group_plan)
    record["preset"] = {"name": "relaxed-dense-v0", "version": "1", "sha256": "ab"}
    monkeypatch.setattr(
        GroupSwitchPlan, "to_preset_selection_record", lambda self: record, raising=False
    )


def test_a_group_list_is_not_pilot_b(inputs):
    out, rest = inputs
    argv = ["--arm", "B2", "--run-id", "smoke", "--out", str(out), "--", *rest, "--groups", GROUPS]
    assert pilot_a.main(argv) == pilot_a.EXIT_NOT_MATCHED
    check = json.loads((out / "smoke" / "matching-preflight.json").read_text())
    differences = [diff["key"] for diff in check["controls"]["protocol"]["differences"]]
    assert "spec.deviations_from_protocol.groups" in differences


def test_pilot_b_needs_a_recorded_areal_commit(inputs, registered_preset):
    out, rest = inputs
    shutil.rmtree(Path(rest[rest.index("--areal-root") + 1]) / ".git")
    argv = ["--arm", "B2", "--run-id", "b2", "--out", str(out), "--preflight-only", "--", *rest]
    assert pilot_a.main(argv) == pilot_a.EXIT_NOT_MATCHED
    check = json.loads((out / "b2" / "matching-preflight.json").read_text())
    assert check["mismatched_controls"] == ["software_revisions"]
    assert any("AReaL commit is not recorded" in note for note in check["notes"])


def test_pilot_b_launches_against_the_b0_plan_and_judges_the_run(
    inputs, registered_preset, monkeypatch
):
    out, rest = inputs
    execute = launcher.execute

    def run(plan, *, timeout_minutes=0, dry_run=False):
        record = execute(plan, dry_run=True)
        if not dry_run:
            row = {"global_step": 0, "index": 0, "epoch": 0, "step": 0, "stats": {}}
            row.update(wall_time=2.0, trainer_started=1.0)
            plan.stats_path.write_text(json.dumps(row) + "\n")
            directory = Path(plan.arm_env["RL_KERNEL_READBACK_DIR"])
            directory.mkdir(parents=True, exist_ok=True)
            for target in ("training", "rollout"):
                for rank in range(4):
                    text = json.dumps(_readback(target))
                    (directory / f"{target}-{rank}.json").write_text(text)
        return record

    monkeypatch.setattr(launcher, "execute", run)
    pilot_a.main(["--arm", "B2", "--run-id", "b2", "--out", str(out), "--", *rest])

    preflight = json.loads((out / "b2" / "matching-preflight.json").read_text())
    assert preflight["matched"], preflight["mismatched_controls"]
    assert [d["key"] for d in preflight["b2_expected_differences"]] == ["spec.phase"]
    spec = json.loads((out / "b2" / "run_spec.json").read_text())
    assert spec["phase"] == "pilot_b"
    assert spec["deviations_from_protocol"] == {}
    selection = json.loads((out / "b2" / relaxed.SELECTION_FILE).read_text())
    evidence = json.loads((out / "b2" / relaxed.EVIDENCE_FILE).read_text())
    assert selection["rl_kernel_groups"] == ["G1", "G3", "G4"]
    assert evidence["status"] == "as_preset"
    assert evidence["preset"]["name"] == "relaxed-dense-v0"
    gate = json.loads((out / "b2" / "consistency.json").read_text())
    assert gate["expect"] == "observe"  # relaxed is never held to the zero-mismatch gate


@pytest.mark.parametrize("arm", ["B0", "B1", "B2"])
def test_full_comparison_arms_are_checked_against_b0_in_the_same_phase(
    inputs, registered_preset, arm
):
    out, rest = inputs
    argv = ["--arm", arm, "--run-id", "x", "--out", str(out), "--preflight-only", "--", *rest]
    assert pilot_a.main([*argv, "--phase", "full_async"]) == 0
    check = json.loads((out / "x" / "matching-preflight.json").read_text())
    assert check["matched"] and check["reference"]["source"] == "plan"
    assert "b2_expected_differences" not in check


def test_only_pilot_b_may_run_on_another_tree_than_b0(inputs, registered_preset):
    out, rest = inputs
    for phase, code in (("pilot_b", 0), ("full_async", pilot_a.EXIT_NOT_MATCHED)):
        native = "pilot_a" if phase == "pilot_b" else phase
        b0 = out / f"b0-{phase}"
        run_arm.main(["--arm", "B0", "--phase", native, "--run-id", b0.name, "--out", str(out),
                      "--dry-run", *rest])  # fmt: skip
        revisions = json.loads((b0 / "revisions.json").read_text())
        revisions["rl_kernel"]["tree_id"] = "another tree"
        (b0 / "revisions.json").write_text(json.dumps(revisions))
        argv = ["--arm", "B2", "--run-id", f"b2-{phase}", "--out", str(out), "--reference",
                str(b0), "--preflight-only", "--", *rest, "--phase", phase]  # fmt: skip
        assert pilot_a.main(argv) == code
        check = json.loads((out / f"b2-{phase}" / "matching-preflight.json").read_text())
        assert check["mismatched_controls"] == ([] if code == 0 else ["software_revisions"])


def test_run_arm_takes_b2_from_the_protocol_and_refuses_what_it_cannot_run(inputs, monkeypatch):
    out, rest = inputs
    base = ["--out", str(out), "--dry-run", *rest]
    seen = {}

    class Recorder:
        name = "recorder"

        def plan(self, spec, arm, run_dir, **_kwargs):
            seen["arm"] = arm
            raise ArmUnavailable("recorded")

    monkeypatch.setitem(launcher.LAUNCHERS, "adapter", Recorder)
    with pytest.raises(SystemExit, match="recorded"):
        run_arm.main(["--arm", "B2", "--phase", "pilot_b", "--run-id", "x", *base])
    assert seen["arm"].preset == "relaxed-dense-v0" and seen["arm"].groups is None
    with pytest.raises(SystemExit, match="selects a relaxed arm's groups"):
        run_arm.main(["--arm", "B1", "--run-id", "x", "--groups", "G1", *base])
