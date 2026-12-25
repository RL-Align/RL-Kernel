# SPDX-License-Identifier: Apache-2.0
"""Pilot summary on run directories: which run stands for an arm, what it is matched against,
B2's exemptions, frozen targets and provenance (CPU, synthetic runs, through the CLI)."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import shutil
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments import protocol as P
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    matching,
    pilot_summary,
    report,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view
from tests.integrations.orchestrators.areal.outcome.test_outcome_pilot_summary import (
    B0,
    _b2_files,
    _write_run,
    ramp,
    record,
    summarize,
)

pytestmark = pytest.mark.unit

EARLY, LATE, LATEST = (f"2026-01-0{day}T00:00:00Z" for day in (1, 2, 3))


@pytest.fixture(scope="module")
def view():
    return load_view()


def cli(out, *dirs, extra=()):
    code = pilot_summary.main(
        ["--runs", *map(str, dirs), "--out", str(out), "--no-figures", *map(str, extra)]
    )
    assert code == 0
    return json.loads((out / "pilot_summary.json").read_text(encoding="utf-8"))


def reasons(summary) -> str:
    return "\n".join(summary["decision"]["provisional"])


def write_b2(root, view, **kwargs):
    run = _write_run(root, record(view, "B2", ramp(155), step_s=10.5), rlk="d" * 40, **kwargs)
    selection, evidence = _b2_files(False)
    (run / "preset_selection.json").write_text(json.dumps(selection))
    (run / "preset_evidence.json").write_text(json.dumps(evidence))
    return run


# --------------------------------------------------------------------------- run selection


def test_first_completed_run_is_used_in_any_order(view, tmp_path):
    """Two completed runs share run id pilot_a-B0-s1; the later one scores differently."""

    root = tmp_path / "runs"
    first = _write_run(root, record(view, "B0", B0), launched=EARLY)
    second = _write_run(root, record(view, "B0", ramp(95)), name="again", launched=LATE)
    b1 = _write_run(root, record(view, "B1", ramp(190), step_s=12.0))
    results = [
        cli(tmp_path / f"out{i}", *order)
        for i, order in enumerate(itertools.permutations((first, second, b1)))
    ]
    assert len({json.dumps(r["decision"], sort_keys=True) for r in results}) == 1
    for result in results:
        assert result["arms"]["B0"]["directory"] == "pilot_a-B0-s1"
        assert result["arms"]["B0"]["run"] == "pilot_a-B0-s1-20260101T000000"
        (other,) = result["reported_only"]
        assert other["run"] == "pilot_a-B0-s1-20260102T000000" and other["directory"] == "again"
        assert "2 completed runs" in reasons(result)


def test_stopped_run_with_the_same_run_id_is_listed_not_used(view, tmp_path):
    """Pilot a's public records: a stopped and a completed B0, both with run_id pilot_a-B0-s1."""

    root = tmp_path / "runs"
    stopped = _write_run(root, record(view, "B0", ramp(95), status="cancelled", steps=110),
                         name="pilot_a-B0-s1-cancelled", launched=EARLY)  # fmt: skip
    used = _write_run(root, record(view, "B0", B0), launched=LATE)
    b1 = _write_run(root, record(view, "B1", ramp(190), step_s=12.0), launched=LATE)
    result = cli(tmp_path / "out", stopped, used, b1)
    assert result["arms"]["B0"]["run"] == "pilot_a-B0-s1-20260102T000000"
    assert "B0 seed 1 has 2 runs" in reasons(result) and "cancelled at 110/300" in reasons(result)
    alone = cli(tmp_path / "alone", used, b1, used)  # the same directory twice is one run
    assert "has 2 runs" not in reasons(alone) and alone["reported_only"] == []


def test_more_than_one_rerun_breaks_the_policy(view, tmp_path):
    root = tmp_path / "runs"
    attempts = [
        _write_run(
            root, record(view, "B0", B0, status="failed", steps=50), name=f"a{i}", launched=when
        )  # fmt: skip
        for i, when in enumerate((EARLY, LATE))
    ]
    used = _write_run(root, record(view, "B0", B0), launched=LATEST)
    b1 = _write_run(root, record(view, "B1", ramp(190), step_s=12.0))
    assert "launched 3 times; the protocol allows one rerun" in reasons(
        cli(tmp_path / "out", *attempts, used, b1)
    )


# --------------------------------------------------------------------------- matched controls


def _record_matching(reference, candidate, view, allow=(), **changes):
    result = matching.compare(
        matching.RunArtefacts.from_dir(reference),
        matching.RunArtefacts.from_dir(candidate),
        protocol=view.data,
        allow_revision_keys=allow,
    )
    (candidate / "matching.json").write_text(json.dumps({**result, **changes}))
    return result


def test_recorded_matching_must_be_about_the_b0_used(view, tmp_path):
    root = tmp_path / "runs"
    old = _write_run(root, record(view, "B0", B0, status="failed", steps=50), name="old",
                     launched=EARLY)  # fmt: skip
    new = _write_run(root, record(view, "B0", B0), launched=LATE)
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), launched=LATE)
    _record_matching(new, b1, view)
    good = cli(tmp_path / "good", old, new, b1)["arms"]["B1"]["controls"]
    assert good["ok"] is True and good["source"] == "matching.json + redone"
    assert good["reference"] == "pilot_a-B0-s1-20260102T000000"

    _record_matching(old, b1, view)  # same settings and run id, but the failed launch
    stale = cli(tmp_path / "stale", old, new, b1)
    assert stale["arms"]["B1"]["controls"]["ok"] is not True
    assert "its reference is pilot_a-B0-s1-20260101T000000" in reasons(stale)


def test_b1_revision_names_allowed_at_launch_are_stated(view, tmp_path):
    """B1 ran on another fork commit than B0: the summary says so, as it does for B2."""

    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), rlk="d" * 40)
    _record_matching(b0, b1, view, allow=["rl_kernel.git.commit"])
    out = cli(tmp_path / "out", b0, b1)
    controls = out["arms"]["B1"]["controls"]
    assert controls["ok"] is True
    assert controls["allowed_revision_differences"] == ["revisions.rl_kernel.git.commit"]
    (text,) = out["decision"]["amendments"]
    assert text.startswith("B1 runs on RL-Kernel ddddddddd, pilot a's B0 on bbbbbbbbb")
    assert "revisions.rl_kernel.git.commit. No other revision" in text
    markdown = (tmp_path / "out" / "PILOT_SUMMARY.md").read_text(encoding="utf-8")
    assert "1 revision names allowed" in markdown and "Protocol amendment:" in markdown

    same = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), name="same", launched=LATE)
    _record_matching(b0, same, view)
    assert cli(tmp_path / "same", b0, same)["decision"]["amendments"] == []


def test_b1_amendment_does_not_hide_other_differences(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), rlk="d" * 40,
                    config={"gconfig": {"n_samples": 4}})  # fmt: skip
    _record_matching(b0, b1, view, allow=["rl_kernel.git.commit"])
    out = cli(tmp_path / "differ", b0, b1)
    controls = out["arms"]["B1"]["controls"]
    assert controls["ok"] is False
    (text,) = out["decision"]["amendments"]
    assert "No other revision" not in text
    assert f"Other controls differ too: {', '.join(controls['mismatched_controls'])}" in text

    # The settings needed to compare again are gone: the recorded result alone proves nothing.
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), rlk="d" * 40, name="bare",
                    launched=LATE)  # fmt: skip
    _record_matching(b0, b1, view, allow=["rl_kernel.git.commit"])
    (b1 / "run_spec.json").unlink()
    out = cli(tmp_path / "bare", b0, b1)
    assert out["arms"]["B1"]["controls"]["ok"] is None
    (text,) = out["decision"]["amendments"]
    assert "No other revision" not in text and "is not verified" in text


def test_recorded_matching_without_trial_names_is_not_counted(view, tmp_path):
    """Same run id and same settings, so only a trial name could tell the two B0 launches apart."""

    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0))
    result = _record_matching(b0, b1, view)
    old_style = {k: v for k, v in result.items() if k != "trials"}
    old_style["reference"] = {"run": "pilot_a-B0-s1", "arm": "B0"}
    old_style["candidate"] = {"run": "pilot_a-B1-s1", "arm": "B1"}
    (b1 / "matching.json").write_text(json.dumps(old_style))
    out = cli(tmp_path / "out", b0, b1)
    controls = out["arms"]["B1"]["controls"]
    assert controls["ok"] is None and controls["source"] == "redone"
    assert "does not name its reference's trial" in reasons(out)


def test_recorded_match_does_not_hide_a_different_b0(view, tmp_path):
    """A stale matching.json says matched; the B0 used here ran with other sampling."""

    root = tmp_path / "runs"
    other = _write_run(root, record(view, "B0", B0), name="other", launched=EARLY)
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), launched=LATE)
    result = _record_matching(other, b1, view)
    # As recorded before matching.json carried trial names: only the shared run id.
    old_style = {k: v for k, v in result.items() if k != "trials"}
    old_style["reference"] = {"run": "pilot_a-B0-s1", "arm": "B0"}
    (b1 / "matching.json").write_text(json.dumps(old_style))
    used = _write_run(root, record(view, "B0", B0), launched=LATE,
                      config={"gconfig": {"n_samples": 4}})  # fmt: skip
    controls = cli(tmp_path / "out", used, b1)["arms"]["B1"]["controls"]
    assert controls["ok"] is False
    assert controls["differing_keys"] == ["config.gconfig.n_samples"]


def test_recorded_matching_alone_is_not_verified(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0))
    _record_matching(b0, b1, view)
    (b0 / "launch" / "config.yaml").unlink()
    result = cli(tmp_path / "out", b0, b1)
    assert result["arms"]["B1"]["controls"]["ok"] is None
    assert "not verified against the B0 run used" in reasons(result)


CODE = {"grader": "g" * 16, "software.csrc": "k" * 16, "software.backends": "b" * 16,
        "software.capture": "c" * 16}  # fmt: skip


@pytest.mark.parametrize(
    ("kwargs", "key"),
    [
        ({"code": {**CODE, "software.capture": "z" * 16}}, "code.software.capture"),
        ({"git": {"dirty": True}}, "revisions.rl_kernel.git.dirty"),
        ({"spec_overrides": {"extra_env": {"RL_KERNEL_AREAL_VLLM_SERVER_ARGS": "{}"}}},
         "spec.extra_env.RL_KERNEL_AREAL_VLLM_SERVER_ARGS"),
        ({"code": {**CODE, "software.new_module": "z" * 16}}, "code.software.new_module"),
    ],
)  # fmt: skip
def test_b2_exemptions_are_exact_keys(view, tmp_path, kwargs, key):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0), code=CODE)
    result = cli(tmp_path / "out", b0, write_b2(root, view, **{"code": CODE, **kwargs}))
    controls = result["arms"]["B2"]["controls"]
    assert controls["ok"] is False and controls["differing_keys"] == [key]
    assert key in reasons(result)


def test_b2_exemption_is_stated_as_a_protocol_amendment(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0), code=CODE)
    newer = {**CODE, "software.csrc": "n" * 16, "software.backends": "n" * 16}
    env = {"extra_env": {"RL_KERNEL_MODE": "relaxed", "RL_KERNEL_GROUPS": "G1,G3,G4"}}
    b2 = write_b2(root, view, code=newer, spec_overrides=env)
    # A wider exemption recorded at launch is judged by this list, not taken over.
    recorded = matching.compare(matching.RunArtefacts.from_dir(b0),
                                matching.RunArtefacts.from_dir(b2), protocol=view.data)  # fmt: skip
    (b2 / "matching.json").write_text(json.dumps(pilot_summary.b2_view(recorded)))
    result = cli(tmp_path / "out", b0, b2)
    controls = result["arms"]["B2"]["controls"]
    assert controls["ok"] is True, controls
    (amendment,) = result["decision"]["amendments"]
    assert "B2 runs on RL-Kernel ddddddddd, pilot a's B0 on bbbbbbbbb" in amendment
    for key in ("arm.launcher", "code.software.csrc", "revisions.rl_kernel.git.commit"):
        assert key in amendment
    assert "spec.phase" not in amendment  # the phase is the arm's own, not an amendment
    text = (tmp_path / "out" / "comment-872.md").read_text(encoding="utf-8")
    assert "Protocol amendment:" in text and amendment in text


AREAL_A = {"commit": None}  # as in every published pilot-a record
AREAL_B2 = {**pilot_summary.B2_AREAL, "dirty": False, "describe": "v2.1.1-4-gee91b917"}


def _set_areal(run: Path, areal: dict) -> Path:
    revisions = json.loads((run / "revisions.json").read_text())
    revisions["areal"] = areal
    revisions["packages"]["areal"] = "2.1.1"
    record_file = run / "run_record.json"
    (run / "revisions.json").write_text(json.dumps(revisions))
    record_file.write_text(
        json.dumps({**json.loads(record_file.read_text()), "revisions": revisions})
    )
    return run


@pytest.mark.parametrize(
    "reference", [AREAL_A, {**pilot_summary.PILOT_A_AREAL, "dirty": False, "describe": "b7ae4034"}]
)
def test_b2_runs_on_pilot_a_areal_plus_the_hook(view, tmp_path, reference):
    b0 = _set_areal(_write_run(tmp_path / "runs", record(view, "B0", B0), code=CODE), reference)
    b2 = _set_areal(write_b2(tmp_path / "runs", view, code=CODE), AREAL_B2)
    recorded = matching.compare(matching.RunArtefacts.from_dir(b0),
                                matching.RunArtefacts.from_dir(b2), protocol=view.data)  # fmt: skip
    (b2 / "matching.json").write_text(json.dumps(pilot_summary.b2_view(recorded)))
    result = cli(tmp_path / "out", b0, b2)
    assert result["arms"]["B2"]["controls"]["ok"] is True, result["arms"]["B2"]["controls"]
    (areal,) = [text for text in result["decision"]["amendments"] if "on AReaL" in text]
    assert "B2 runs on AReaL ee91b9175" in areal
    theirs = "b7ae40347" if reference["commit"] else "2.1.1 (commit not recorded)"
    assert f"pilot a's B0 on {theirs}." in areal


@pytest.mark.parametrize(
    ("areal", "key"),
    [
        ({**AREAL_B2, "commit": "1" * 40}, "revisions.areal.commit"),
        ({**AREAL_B2, "tree": "1" * 40}, "revisions.areal.tree"),
        ({**AREAL_B2, "dirty": True}, "revisions.areal.dirty"),
        ({**AREAL_B2, "describe": "v2.1.2"}, "revisions.areal.describe"),
        ({**AREAL_B2, "remote": "x"}, "revisions.areal.remote"),
    ],
)
def test_any_other_areal_is_a_mismatch(view, tmp_path, areal, key):
    b0 = _set_areal(_write_run(tmp_path / "runs", record(view, "B0", B0)), AREAL_A)
    b2 = _set_areal(write_b2(tmp_path / "runs", view), areal)
    controls = cli(tmp_path / "out", b0, b2)["arms"]["B2"]["controls"]
    assert controls["ok"] is False and controls["differing_keys"] == [key]


def test_the_areal_exemption_is_only_from_pilot_a(view, tmp_path):
    b0 = _set_areal(_write_run(tmp_path / "runs", record(view, "B0", B0)), {"commit": "1" * 40})
    b2 = _set_areal(write_b2(tmp_path / "runs", view), AREAL_B2)
    controls = cli(tmp_path / "out", b0, b2)["arms"]["B2"]["controls"]
    assert controls["ok"] is False and "revisions.areal.commit" in controls["differing_keys"]


def test_two_unrecorded_areal_commits_are_not_a_match(view, tmp_path):
    b0 = _set_areal(_write_run(tmp_path / "runs", record(view, "B0", B0), code=CODE), AREAL_A)
    b2 = _set_areal(write_b2(tmp_path / "runs", view, code=CODE), AREAL_A)
    recorded = matching.compare(matching.RunArtefacts.from_dir(b0),
                                matching.RunArtefacts.from_dir(b2), protocol=view.data)  # fmt: skip
    (b2 / "matching.json").write_text(json.dumps(pilot_summary.b2_view(recorded)))
    result = cli(tmp_path / "out", b0, b2)
    assert result["arms"]["B2"]["controls"]["ok"] is None
    assert "B2's AReaL commit is not recorded" in reasons(result)


def test_b2_view_reclassifies_a_wider_recorded_exemption():
    diff = {"key": "code.software.capture", "reference": "a", "candidate": "b"}
    recorded = {
        "controls": {"software_revisions": {"compared": 1, "differences": []}},
        "b2_expected_differences": [diff],
        "matched": True,
        "mismatched_controls": [],
    }
    result = pilot_summary.b2_view(recorded)
    assert result["matched"] is False and result["b2_expected_differences"] == []


def test_dirty_trees_make_any_arm_provisional(view, tmp_path):
    root = tmp_path / "runs"
    dirty = {"git": {"dirty": True}}  # both dirty: equal, so matching alone does not see it
    b0 = _write_run(root, record(view, "B0", B0), **dirty)
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0), **dirty)
    text = reasons(cli(tmp_path / "out", b0, b1))
    assert "B0 ran from a dirty RL-Kernel tree" in text
    assert "B1 ran from a dirty RL-Kernel tree" in text


# --------------------------------------------------------------------------- B2 preset


def test_b2_without_preset_selection_is_provisional_despite_evidence(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(root, record(view, "B1", ramp(190), step_s=12.0))
    b2 = write_b2(root, view)
    complete = cli(tmp_path / "complete", b0, b1, b2)
    assert "preset" not in reasons(complete)
    (b2 / "preset_selection.json").unlink()  # the evidence still says as_preset
    result = cli(tmp_path / "out", b0, b1, b2)
    assert result["arms"]["B2"]["preset"]["adherence"] == "no_selection"
    assert "preset_selection.json missing" in reasons(result)


def test_b2_with_another_preset_is_provisional(view, tmp_path):
    root = tmp_path / "runs"
    b0, b2 = _write_run(root, record(view, "B0", B0)), write_b2(root, view)
    selection, _ = _b2_files(False)
    selection["preset"]["name"] = "dense-no-g5"
    (b2 / "preset_selection.json").write_text(json.dumps(selection))
    assert "the protocol's B2 is relaxed-dense-v0" in reasons(cli(tmp_path / "out", b0, b2))


# --------------------------------------------------------------------------- targets, provenance


@pytest.fixture
def seed1(view, tmp_path):
    root = tmp_path / "runs"
    dirs = [
        _write_run(root, record(view, "B0", B0)),
        _write_run(root, record(view, "B1", ramp(95), step_s=12.0)),
    ]
    cli(tmp_path / "s1", *dirs)
    return dirs, tmp_path / "s1" / "pilot_summary.json"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema="rlkernel.areal.outcome.report.v2"), "schema"),
        (lambda d: d.update(protocol="areal-dense-v0 0.2.0 (accepted)"), "protocol"),
        (lambda d: d.update(seed=2), "seed 2, the pilot seed is 1"),
        (lambda d: d["targets"].update(math500=1.7), "frozen_targets.math500"),
        (lambda d: d["targets"].update(math500=None), "no math500 target"),
        (lambda d: d["targets"].update(gsm8k=0.5), "frozen_targets.gsm8k"),
        (lambda d: d["arms"]["B0"].update(status="failed"), "its B0 run is failed"),
        (lambda d: d.update(targets_source="frozen from seed 1 B0 (x)"), "its targets come from"),
        (lambda d: d["provenance"].update(targets_rule_sha256="0" * 64), "defines targets"),
    ],
)
def test_frozen_targets_file_is_validated(seed1, tmp_path, capsys, change, message):
    dirs, path = seed1
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli(tmp_path / "out", *dirs, extra=("--frozen-targets-from", path))
    assert message in capsys.readouterr().err


def test_frozen_targets_are_provisional_and_traceable(seed1, view, tmp_path):
    dirs, path = seed1
    result = cli(tmp_path / "out", *dirs, extra=("--frozen-targets-from", path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["targets_file"] == {"file": "pilot_summary.json", "sha256": digest}
    assert "its status is proposal" in reasons(result)
    # protocol.py rejects frozen targets in a proposal: the reason states a real departure.
    frozen = {**view.data["targets"], "frozen_targets": result["targets"]}
    assert P.validate_protocol({**view.data, "targets": frozen})
    text = (tmp_path / "out" / "PILOT_SUMMARY.md").read_text(encoding="utf-8")
    assert digest[:16] in text


def test_protocol_file_and_generator_are_recorded(seed1, tmp_path):
    dirs, path = seed1
    default = json.loads(path.read_text(encoding="utf-8"))["provenance"]
    assert default["protocol_file"].endswith("areal/protocol_v0.yaml")
    assert default["protocol_sha256"] == hashlib.sha256(
        P.DEFAULT_PROTOCOL_PATH.read_bytes()
    ).hexdigest()  # fmt: skip
    # Same id, version and status, other file (as the seeds-2/3 protocol of pilot a).
    copy = tmp_path / "protocol_v0_pilot_a_seeds.yaml"
    shutil.copy(P.DEFAULT_PROTOCOL_PATH, copy)
    text = copy.read_text(encoding="utf-8")
    pilot_a = "arms: [B0, B1]\n    rollout_mode: async\n    steps: 300\n    seeds: [1"
    assert text.count(pilot_a + "]") == 1
    copy.write_text(text.replace(pilot_a + "]", pilot_a + ", 2, 3]"), encoding="utf-8")
    result = cli(tmp_path / "out", *dirs, extra=("--protocol", copy))
    origin = result["provenance"]
    assert origin["protocol_file"] == "protocol_v0_pilot_a_seeds.yaml"  # no absolute path
    assert origin["protocol_sha256"] == hashlib.sha256(copy.read_bytes()).hexdigest()
    assert origin["protocol_sha256"] != default["protocol_sha256"]
    assert origin["targets_rule_sha256"] == default["targets_rule_sha256"]
    assert set(origin["generated_by"] or {"commit": 0, "dirty": 0}) >= {"commit", "dirty"}
    out = (tmp_path / "out" / "comment-872.md").read_text(encoding="utf-8")
    assert origin["protocol_sha256"][:16] in out and str(tmp_path) not in out


def test_unregistered_seed_is_provisional(view):
    runs = [
        pilot_summary.PilotRun(record(view, arm, B0, seed=2), arm) for arm in ("B0", "B1")
    ]  # fmt: skip
    summary = pilot_summary.build_summary(runs, view, seed=2)
    assert "seed 2 is not registered for pilot_a" in reasons(summary)


# --------------------------------------------------------------------------- reported numbers


def test_setup_and_revisions_come_from_the_records(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(root, record(view, "B1", ramp(95), step_s=12.0))
    for run in (b0, b1):
        rec = json.loads((run / "run_record.json").read_text())
        rec["revisions"]["areal"] = {"commit": None}  # as in every published record
        rec["revisions"]["packages"]["areal"] = "2.1.1"
        rec["revisions"]["gpus"] = {"models": ["NVIDIA H200"]}
        rec["layout"].update(n_nodes=1, n_gpus_per_node=8, rollout_tp=2)
        (run / "run_record.json").write_text(json.dumps(rec))
    cli(tmp_path / "out", b0, b1)
    text = (tmp_path / "out" / "comment-872.md").read_text(encoding="utf-8")
    assert "Qwen3-8B-Base, DAPO-Math-17k" in text and "vLLM TP2 on 1 × 8 H200" in text
    assert "AReaL 2.1.1 (commit not recorded)" in text and "None" not in text


def test_time_ratio_bracket_is_one_evaluation_wide(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=12.0))
    (b1,) = s["decision"]["results"]
    startup, target = 400.0, 160 * 10 + 400.0
    assert b1["time_ratio"] == pytest.approx((160 * 12 + startup) / target)
    assert b1["time_ratio_bracket"]["earlier"] == pytest.approx((150 * 12 + startup) / target)
    assert b1["time_ratio_bracket"]["later"] == pytest.approx((170 * 12 + startup) / target)


def _drifting(rng, drift, factor=1.0):
    return [factor * d + rng.uniform(-0.5, 0.5) for d in drift]


def _numbered(durations):
    return list(enumerate(durations, start=2))


def test_block_interval_pairs_the_arms_on_shared_drift():
    """Both arms follow the same slow drift (same prompts): it cancels in the ratio."""

    rng = random.Random(0)
    drift = [10 + 4 * (i // 50 % 2) for i in range(300)]
    base, candidate = _drifting(rng, drift), _drifting(rng, drift, 1.2)
    _, low, high = report.ratio_with_ci(base, candidate)
    block_low, block_high = pilot_summary.block_ratio_ci(_numbered(base), _numbered(candidate))
    assert block_low < 1.2 < block_high
    assert block_high - block_low < (high - low) / 3


def test_block_interval_is_wide_when_the_drift_is_not_shared():
    rng = random.Random(0)
    drift = [10 + 4 * (i // 50 % 2) for i in range(300)]
    other = [10 + 4 * ((i + 50) // 50 % 2) for i in range(300)]
    base, candidate = _drifting(rng, drift), _drifting(rng, other, 1.2)
    _, low, high = report.ratio_with_ci(base, candidate)
    block_low, block_high = pilot_summary.block_ratio_ci(_numbered(base), _numbered(candidate))
    assert block_low < 1.2 < block_high
    assert block_high - block_low > 2 * (high - low)


def test_block_interval_needs_runs_that_pair():
    rng = random.Random(0)
    base = _drifting(rng, [10.0] * 300)
    candidate = _drifting(rng, [12.0] * 300)
    base, candidate = _numbered(base), _numbered(candidate)
    interval = pilot_summary.block_ratio_ci(base, candidate)
    assert interval is not None
    assert pilot_summary.block_ratio_ci(base[:40], candidate[:40]) is None  # under two blocks
    assert pilot_summary.block_ratio_ci(base, candidate[:299]) is None  # one run is shorter
    # As many updates in both runs, but each lacks a different one.
    assert pilot_summary.block_ratio_ci(base[:99] + base[100:], candidate[:-1]) is None
    # Both lack the same one: they still pair.
    gap = pilot_summary.block_ratio_ci(base[:99] + base[100:], candidate[:99] + candidate[100:])
    assert gap is not None and gap == pytest.approx(interval, abs=0.02)


def test_steady_updates_keep_their_numbers():
    steps = [{"updates": u, "duration_s": 10.0 + u} for u in range(1, 6)]
    steps[2]["excluded_s"] = 13.0  # update 3 has no time left
    assert report.steady_updates({"steps": steps}) == [(2, 12.0), (4, 14.0), (5, 15.0)]
    assert report.steady_durations({"steps": steps}) == [12.0, 14.0, 15.0]
