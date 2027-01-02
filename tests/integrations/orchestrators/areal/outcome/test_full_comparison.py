# SPDX-License-Identifier: Apache-2.0
"""Full comparison (task 20): selection, matrix, budget, resumable queue, launch. CPU only.

Synthetic run directories exercise every queue transition. The H100 runs of tasks 17 and 18
(``fixtures/h100``) check the budget, the run classification and the matched check: their settings
are as recorded, their update times are the recorded means.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import full_comparison as fc
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    full_plan,
    launcher,
    matching,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol
from tests.integrations.orchestrators.areal.outcome.test_outcome_launcher import _run_arm_inputs
from tests.integrations.orchestrators.areal.outcome.test_pilot_a_matching import _prototype

pytestmark = pytest.mark.unit

H100 = Path(__file__).parent / "fixtures" / "h100"
ROUND1 = Path(__file__).parent / "fixtures" / "round1"
PILOT = Path(__file__).parent / "fixtures" / "pilot_a_seed3"
B0_ASYNC = "t17-pilot_a-B0-s1"
B0_SYNC = "t17-full_sync_control-B0-s1"
B1_ATTEMPT1 = "t18-pilot_a-B1-s1-attempt1"
REAL_EXECUTE = launcher.execute
T18_KEYS = ["rl_kernel.git", "rl_kernel.tree_id"]
TARGETS = {"values": {"math500": 0.66, "aime2024": 0.19}, "source": "test"}


@pytest.fixture(scope="module")
def view():
    return load_view()


def _record(name: str) -> dict:
    """The run record of an H100 run, its updates written out from the recorded segment means."""

    record = json.loads((H100 / "runs.json").read_text())[name]
    record["evals"] = {
        bench: [{"updates": int(u), "score": score} for u, score in points.items()]
        for bench, points in record["evals"].items()
    }
    steps, clock, train, tokens = [], record["startup_s"], 0.0, 0
    for segment in record.pop("segments"):
        for _ in range(segment["updates"]):
            clock += segment["duration_s"]
            train += segment["duration_s"] - segment["excluded_s"]
            tokens += segment["tokens"]
            steps.append(
                {
                    "updates": len(steps) + 1,
                    "duration_s": segment["duration_s"],
                    "excluded_s": segment["excluded_s"],
                    "timeperf": {"save": segment["save_s"]},
                    "launch_clock_s": clock,
                    "train_clock_s": train,
                    "cum_generated_tokens": tokens,
                }
            )
    return {**record, "steps": steps}


@pytest.fixture(scope="module")
def h100(tmp_path_factory):
    """The H100 runs as run directories, each with its ``run_record.json``."""

    root = tmp_path_factory.mktemp("h100")
    for name in (B0_ASYNC, B0_SYNC, B1_ATTEMPT1):
        if (H100 / name).is_dir():
            shutil.copytree(H100 / name, root / name)
        (root / name).mkdir(exist_ok=True)
        (root / name / "run_record.json").write_text(json.dumps(_record(name)))
    return root


def _summary(outcome="confirm_arm", arms=("B0", "B0+", "B1"), provisional=()):
    return {
        "schema": "rlkernel.areal.outcome.pilot_summary.v1",
        "decision": {
            "outcome": outcome,
            "provisional": list(provisional),
            "next_runs": {
                "phase": "full_async",
                "arms": list(arms),
                "seeds": [1, 2, 3],
            },
        },
    }


PRESET = {
    "preset": {"name": "relaxed-dense-v0", "version": "0", "sha256": "ab" * 32},
    "groups": {
        "G1": "rl_kernel",
        "G2": "native",
        "G3": "rl_kernel",
        "G4": "native",
        "G5": "rl_kernel",
    },
    "rl_kernel_groups": ["G1", "G3", "G5"],
    "native_groups": ["G2", "G4"],
}


# --------------------------------------------------------------------------- selection


def test_selection_comes_from_the_pilot_summary():
    sel = full_plan.selection_from_summary(_summary())
    assert sel.arms == ("B1",) and sel.source == "pilot_summary" and sel.summary_sha256
    relaxed = full_plan.selection_from_summary(
        _summary("confirm_relaxed_first", ("B0", "B0+", "B2"))
    )
    assert relaxed.arms == ("B2",)
    for bad in (_summary("no_gain"), {"decision": {}}, _summary(arms=("B0", "B0+"))):
        with pytest.raises(full_plan.SelectionError):
            full_plan.selection_from_summary(bad)
    with pytest.raises(full_plan.SelectionError, match="task 22"):
        full_plan.selection_from_summary(_summary("optimize_strict_first"))
    assert full_plan.selection_from_summary(
        _summary("optimize_strict_first"), after_task22=True
    ).arms == ("B1",)


def test_a_provisional_decision_needs_a_recorded_reason():
    summary = _summary(provisional=["B0 did not reach the math500 target"])
    with pytest.raises(full_plan.SelectionError, match="provisional"):
        full_plan.selection_from_summary(summary)
    sel = full_plan.selection_from_summary(summary, accept_provisional="coordinator, #872")
    assert sel.accepted_provisional == "coordinator, #872" and sel.provisional


def test_gate_refuses_until_arms_b2_preset_and_targets_are_pinned(view):
    assert full_plan.pin_problems(None, view)
    b1 = full_plan.explicit_selection(["B1"], "test")
    assert any("targets not frozen" in p for p in full_plan.pin_problems(b1, view))
    b1 = full_plan.with_targets(b1, TARGETS)
    assert full_plan.pin_problems(b1, view) == []
    b2 = full_plan.with_targets(full_plan.explicit_selection(["B1", "B2"], "test"), TARGETS)
    assert any("not pinned" in p for p in full_plan.pin_problems(b2, view))
    pin = full_plan.preset_pin_from(PRESET)
    assert full_plan.pin_problems(full_plan.with_preset_pin(b2, pin), view) == []
    wrong = full_plan.with_preset_pin(b2, {**pin, "name": "relaxed-dense-v9"})
    assert any("not the protocol" in p for p in full_plan.pin_problems(wrong, view))
    assert full_plan.pin_problems(full_plan.explicit_selection(["B0+", "B9"], "x"), view)
    with pytest.raises(full_plan.SelectionError):
        full_plan.explicit_selection(["B1"], "")


def test_targets_are_frozen_from_the_pilot_a_b0_record_or_the_protocol(view):
    record = _record(B0_ASYNC)  # task 17 pilot a B0, H100
    targets = full_plan.frozen_targets(view, record)
    assert targets["source"] == "pilot_a_b0" and targets["run_id"] == "pilot_a-B0-s1"
    assert targets["values"]["math500"] == pytest.approx(0.6635, abs=1e-4)
    assert targets["values"]["aime2024"] == pytest.approx(0.1919, abs=1e-4)
    assert full_plan.frozen_targets(view) is None  # protocol still empty, no record
    with pytest.raises(full_plan.SelectionError, match="not pilot_a/B0"):
        full_plan.frozen_targets(view, _record(B0_SYNC))  # not the freeze_after run
    no_scores = {**record, "evals": {}}
    with pytest.raises(full_plan.SelectionError, match="no target"):
        full_plan.frozen_targets(view, no_scores)
    frozen = copy.deepcopy(view.data)
    frozen["targets"]["frozen_targets"] = dict(targets["values"])
    fview = type(view)(frozen)
    assert full_plan.frozen_targets(fview, record)["source"] == "protocol"  # both agree
    frozen["targets"]["frozen_targets"]["math500"] = 0.7
    fview = type(view)(frozen)
    with pytest.raises(full_plan.SelectionError, match="differ"):
        full_plan.frozen_targets(fview, record)
    pinned = full_plan.with_targets(full_plan.explicit_selection(["B1"], "t"), targets)
    assert any("differ from the protocol" in p for p in full_plan.pin_problems(pinned, fview))


def test_preset_differences_name_every_changed_field():
    pin = full_plan.preset_pin_from(PRESET)
    assert full_plan.preset_differences(pin, PRESET) == []
    other = copy.deepcopy(PRESET)
    other["preset"]["sha256"] = "cd" * 32
    other["groups"]["G2"] = "rl_kernel"
    diffs = full_plan.preset_differences(pin, other)
    assert any(d.startswith("sha256") for d in diffs) and any(d.startswith("groups") for d in diffs)
    assert full_plan.preset_differences(pin, {"preset": {}})


# --------------------------------------------------------------------------- matrix


def test_matrix_pairs_every_arm_with_a_native_run_of_its_seed(view):
    cells = full_plan.build_matrix(view, ["B1"])
    ids = [c.cell_id for c in cells]
    assert len([c for c in cells if c.phase == "full_async"]) == 9  # (B0, B0+, B1) x 3 seeds
    assert [c.cell_id for c in cells if c.phase == "full_sync_control"] == [
        "full_sync_control-B0-s1",
        "full_sync_control-B1-s1",
    ]
    assert "full_async-B0plus-s2" in ids and not any("+" in i for i in ids)
    for seed in (1, 2, 3):
        group = [c for c in cells if c.phase == "full_async" and c.seed == seed]
        assert group[0].arm == "B0"  # the pair reference runs first
        assert {c.steps for c in group} == {300} and {c.mode for c in group} == {"async"}
    # the non-native order rotates over seeds
    orders = [
        tuple(c.arm for c in cells if c.phase == "full_async" and c.seed == s)[1:]
        for s in (1, 2, 3)
    ]
    assert len(set(orders)) == 2 and orders[0] == orders[2]
    pairs = full_plan.pairs(cells)
    assert len(pairs) == 7 and all(p["native"].endswith(f"-B0-s{p['seed']}") for p in pairs)
    sync = [c for c in cells if c.phase == "full_sync_control"]
    assert {c.steps for c in sync} == {150} and {c.mode for c in sync} == {"sync"}
    both = full_plan.build_matrix(view, ["B1", "B2"])
    assert len(both) == 12 + 3


def test_run_ids_and_attempts():
    assert full_plan.run_id("full_async", "B0+", 2) == "full_async-B0plus-s2"
    assert full_plan.run_id("full_async", "B1", 3, attempt=2) == "full_async-B1-s3-a2"


# --------------------------------------------------------------------------- budget (real records)


def test_measured_h100_timings_set_limits_and_allocations(view):
    b0 = _record(B0_ASYNC)
    timing = full_plan.timing_from_record(b0)
    assert timing.mode == "async" and timing.steps == 300
    assert timing.startup_s == pytest.approx(280.39, abs=0.01)
    assert timing.steady_s == pytest.approx(56.908, abs=0.005)  # without the first update
    assert timing.minutes(300, 1.0) == pytest.approx(303, abs=6)  # elapsed 303 min on H100
    ratio, n = full_plan.step_ratio(b0, _record(B1_ATTEMPT1))
    assert ratio == pytest.approx(1.40, abs=0.01) and n == 27
    sync = full_plan.timing_from_record(_record(B0_SYNC))
    assert sync.mode == "sync" and sync.minutes(150, 1.0) == pytest.approx(227, abs=6)

    timings = {"async": timing, "sync": sync}
    measured = {"B1": (ratio, "T18 attempt 1")}
    one = full_plan.budget(view, full_plan.explicit_selection(["B1"], "t"), timings, measured)
    limits = {c["cell_id"]: c["time_limit_min"] for c in one["cells"]}
    assert limits["full_async-B1-s1"] > limits["full_async-B0plus-s1"] > limits["full_async-B0-s1"]
    # The limit is never below the expected time, and B1's follows the measured ratio, not 1.27.
    for c in one["cells"]:
        assert c["time_limit_min"] > c["expected_min"]
    assert one["arm_costs"]["B1"]["expected_ratio"] == pytest.approx(1.40, abs=0.01)
    assert one["totals"]["allocations"] == 4  # one seed per allocation, then the sync control
    assert 550 < one["totals"]["expected_gpu_h"] < 700
    two = full_plan.budget(view, full_plan.explicit_selection(["B1", "B2"], "t"), timings, measured)
    assert two["totals"]["allocations"] == 6 and two["totals"]["expected_gpu_h"] > 800


def test_allocation_split_follows_the_queue_rule():
    cells = [
        full_plan.Cell(
            "full_async",
            arm,
            1,
            "async",
            300,
            i,
            time_limit_min=limit,
            expected_min=exp,
            eval_expected_min=90,
        )
        for i, (arm, limit, exp) in enumerate(
            [("B0", 400, 300), ("B1", 560, 420), ("B0+", 420, 320)]
        )
    ]
    allocations = full_plan.split_allocations(cells, allocation_min=1000, first_setup_extra_min=0)
    for alloc in allocations:
        assert alloc.used_min <= 1000
    # 15 setup + B0 300 leaves 685 >= B1's 560 + 15; then 265 < B0+'s 435: a new allocation.
    assert [i["id"] for i in allocations[0].items] == [
        "full_async-B0-s1",
        "full_async-B1-s1",
    ]
    assert allocations[1].items[0] == {
        "kind": "train",
        "id": "full_async-B0plus-s1",
        "need": 435,
        "takes": 320,
    }
    assert [i["kind"] for i in allocations[1].items[1:]] == ["eval"] * 3
    big = [
        full_plan.Cell(
            "full_async",
            "B1",
            1,
            "async",
            300,
            0,
            time_limit_min=2000,
            expected_min=1500,
        )
    ]
    with pytest.raises(ValueError, match="more than one allocation"):
        full_plan.split_allocations(big)


# --------------------------------------------------------------------------- queue (synthetic runs)


def _plan(view, arms=("B1",), preset=None, expected=None):
    sel = full_plan.with_targets(full_plan.explicit_selection(list(arms), "test"), TARGETS)
    if preset is not None:
        sel = full_plan.with_preset_pin(sel, full_plan.preset_pin_from(preset))
    timings = {
        "async": full_plan.timing_from_record(_record(B0_ASYNC)),
        "sync": full_plan.timing_from_record(_record(B0_SYNC)),
    }
    budget = full_plan.budget(view, sel, timings)
    cells = [full_plan.Cell.from_dict(c) for c in budget["cells"]]
    return fc.make_plan(
        view, sel, cells, protocol_sha256="x" * 64, expected=expected, budget=budget
    )


def _fake_run(
    run_dir: Path,
    *,
    status="completed",
    steps=300,
    planned=300,
    stop=None,
    gate="PASS",
    matched=True,
    check=None,
    evals=None,
) -> None:
    (run_dir / "launch").mkdir(parents=True, exist_ok=True)
    (run_dir / "launch" / "stats.jsonl").write_text("{}\n" * steps)
    (run_dir / "run_record.json").write_text(
        json.dumps({"status": status, "steps_completed": steps, "steps_planned": planned})
    )
    (run_dir / "consistency.json").write_text(json.dumps({"verdict": gate, "problems": []}))
    controls = {
        "other": {
            "compared": 1,
            "differences": (
                []
                if matched
                else [{"key": "config.gconfig.top_p", "reference": 1.0, "candidate": 0.9}]
            ),
            "matched": matched,
        }
    }
    (run_dir / "matching.json").write_text(
        json.dumps(
            {
                "matched": matched,
                "mismatched_controls": [] if matched else ["other"],
                "controls": controls,
            }
        )
    )
    if stop:
        (run_dir / "STOP.txt").write_text(stop + "\n")
    if check:
        (run_dir / "check.json").write_text(json.dumps({"verdict": check, "problems": ["x"]}))
    for bench, update in evals or ():
        p = run_dir / "eval" / bench / f"step_{update:05d}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"updates": update, "score": 0.5}))


def _run(queue, view, **kwargs):
    item = fc.next_item(queue, view)
    assert item["kind"] == "train", item
    fc.start(queue, item["cell"])
    _fake_run(queue.run_dir(item["run_id"]), **kwargs)
    return item, fc.finish(queue, item["run_id"], view)


def test_queue_runs_pairs_in_order_and_resumes(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    assert fc.gate(queue, view) == []
    item, attempt = _run(queue, view)
    assert item["cell"] == "full_async-B0-s1" and item["reference"] is None
    assert attempt["outcome"] == "done" and attempt["counts_as"] == "first"
    # The next cell of seed 1 is matched against the completed B0 run of seed 1.
    item = fc.next_item(queue, view)
    assert item["seed"] == 1 and item["arm"] != "B0"
    assert item["reference"] == str(queue.run_dir("full_async-B0-s1"))
    assert item["time_limit_min"] > 0 and item["expect"] in ("strict", "observe")
    # A fresh Queue object (a new login shell) sees the same state: resumable.
    again = fc.next_item(fc.Queue(tmp_path), view)
    assert again == item
    fc.start(queue, item["cell"])
    assert fc.next_item(queue, view)["kind"] == "running"  # never a second launch
    with pytest.raises(SystemExit):
        fc.start(queue, item["cell"])
    manifest = json.loads((queue.run_dir("full_async-B0-s1") / "manifest.json").read_text())
    assert manifest["schema"] == fc.MANIFEST_SCHEMA and manifest["pair"] is None
    assert manifest["outcome"] == "done" and manifest["selection_arms"] == ["B1"]


def test_start_keeps_the_queue_order_when_called_directly(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    # An arm before its seed's B0: refused, and nothing is recorded.
    with pytest.raises(SystemExit, match="native cell full_async-B0-s1 is pending"):
        fc.start(queue, "full_async-B1-s1")
    assert queue.state()["cells"] == {}
    # A second cell while one is running: refused, also a B0 cell of another seed.
    fc.start(queue, "full_async-B0-s1")
    for cell in ("full_async-B1-s1", "full_async-B0-s2"):
        with pytest.raises(SystemExit, match="full_async-B0-s1 is running"):
            fc.start(queue, cell)
    # A cell that waits for its owner stops the queue; a decision frees it.
    _fake_run(queue.run_dir("full_async-B0-s1"), gate="FAIL")
    fc.finish(queue, "full_async-B0-s1", view)
    with pytest.raises(SystemExit, match="full_async-B0-s1 is needs_owner"):
        fc.start(queue, "full_async-B1-s1")
    fc.owner_decision(queue, "full_async-B0-s1", "retain", "test", view)
    assert fc.start(queue, "full_async-B1-s1")["attempt"] == 1


def test_start_out_of_order_needs_force_and_a_reason(tmp_path, view, capsys):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    base = ["start", "--root", str(tmp_path), "--cell", "full_async-B1-s1"]
    for extra in ([], ["--force"], ["--reason", "second allocation"]):
        with pytest.raises(SystemExit):
            fc.main([*base, *extra])
    assert queue.state()["cells"] == {}
    assert fc.main([*base, "--force", "--reason", "second allocation"]) == 0
    forced = json.loads(capsys.readouterr().out)["forced"]
    assert forced["reason"] == "second allocation" and "B0-s1 is pending" in forced["over"]
    assert queue.state()["history"][-1]["forced"] == forced
    arms = fc.comparison(queue, view, checks=False)["phases"]["full_async"]["seeds"]["1"]["arms"]
    assert arms["B1"]["attempts"][0]["forced"] == forced
    # Force never starts a second attempt of a running cell, and an in-order start records nothing.
    with pytest.raises(SystemExit, match="is running, not pending"):
        fc.main([*base, "--force", "--reason", "again"])
    _fake_run(queue.run_dir("full_async-B1-s1"))
    fc.finish(queue, "full_async-B1-s1", view)
    assert "forced" not in fc.start(queue, "full_async-B0-s1", "not needed")


@pytest.mark.parametrize(
    "outcome, run",
    [
        ("gate_failed", {"gate": "FAIL"}),
        ("not_matched", {"matched": False}),
        ("not_trusted", {"check": "NOT_TRUSTED"}),
        ("timeout", {"status": "timeout", "stop": "stopped: longer than 397 min"}),
    ],
)
def test_a_cell_reports_a_rejected_run_only_after_the_owner_retained_it(
    tmp_path, view, outcome, run
):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    item, attempt = _run(queue, view, **run)
    assert attempt["outcome"] == outcome

    def cell():
        report = fc.comparison(queue, view, checks=False)
        return report["phases"]["full_async"]["seeds"]["1"]["arms"]["B0"]

    assert cell()["state"] == "needs_owner" and cell()["primary"] is None
    assert cell()["decisions"] == []
    fc.owner_decision(queue, item["cell"], "retain", "reported", view)
    assert cell()["primary"] == item["run_id"] and cell()["decisions"][0]["reason"] == "reported"
    # Its arms are matched against that run, not against B0's plan, once it has its settings.
    assert fc.next_item(queue, view)["reference"] is None
    (queue.run_dir(item["run_id"]) / "run_spec.json").write_text("{}")
    assert fc.next_item(queue, view)["reference"] == str(queue.run_dir(item["run_id"]))


def test_a_decision_updates_the_files_task_21_reads(tmp_path, view, capsys):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    # An arm that was started out of order has no native run to name yet.
    fc.start(queue, "full_async-B1-s1", "second allocation")
    _fake_run(queue.run_dir("full_async-B1-s1"))
    fc.finish(queue, "full_async-B1-s1", view)
    item, _ = _run(queue, view, gate="FAIL")

    def cell():
        report = json.loads((tmp_path / "comparison.json").read_text())
        return report["phases"]["full_async"]["seeds"]["1"]["arms"]["B0"]

    def pair():
        path = queue.run_dir("full_async-B1-s1") / "manifest.json"
        return json.loads(path.read_text())["pair"]["native_run_id"]

    assert (cell()["state"], cell()["primary"], pair()) == ("needs_owner", None, None)
    command = ["--root", str(tmp_path), "--cell", item["cell"], "--reason", "reported"]
    assert fc.main(["requeue", *command]) == 0
    assert (cell()["state"], cell()["primary"]) == ("pending", None)
    second, _ = _run(queue, view, gate="FAIL")
    assert fc.main(["retain", *command]) == 0
    assert (cell()["state"], cell()["primary"]) == ("retained", second["run_id"])
    assert [d["action"] for d in cell()["decisions"]] == ["requeue", "retain"]
    assert pair() == second["run_id"]
    assert "retained" in capsys.readouterr().out


def test_a_retained_run_is_evaluated(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    item, _ = _run(queue, view, gate="FAIL")
    fc.owner_decision(queue, item["cell"], "requeue", "again", view)
    second, _ = _run(queue, view, gate="FAIL")
    fc.owner_decision(queue, item["cell"], "retain", "reported", view)
    for _ in range(2):  # the arms of the seed
        _run(queue, view)
    # The run the cell reports, not the attempt that was replaced.
    nxt = fc.next_item(queue, view)
    assert nxt["kind"] == "eval" and nxt["run_id"] == second["run_id"] != item["run_id"]
    assert nxt["native_run_id"] == second["run_id"]


def test_a_seed_whose_native_failed_twice_waits_for_the_owner(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    for _ in range(2):
        _run(queue, view, status="failed", steps=40)
    blocked = fc.next_item(queue, view)
    assert blocked["kind"] == "blocked" and blocked["cell"] == "full_async-B0-s1"
    assert "failed 2 times" in blocked["note"] and "seed 1" in blocked["note"]
    with pytest.raises(SystemExit, match="native cell full_async-B0-s1 is exhausted"):
        fc.start(queue, "full_async-B1-s1")
    fc.owner_decision(queue, "full_async-B0-s1", "requeue", "node replaced", view)
    item, _ = _run(queue, view)
    assert item["run_id"] == "full_async-B0-s1-a3"
    assert fc.next_item(queue, view)["reference"] == str(queue.run_dir(item["run_id"]))


def test_rerun_policy_one_rerun_cancel_does_not_count(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    _run(queue, view)  # B0 s1 done
    cell = fc.next_item(queue, view)["cell"]
    _, first = _run(queue, view, status="failed", steps=40)
    assert first["outcome"] == "failed"
    item, second = _run(
        queue,
        view,
        status="running",
        steps=12,
        stop="stopped: scheduling decision at 2026-12-08T01:00:00Z",
    )
    assert item["cell"] == cell and item["counts_as"] == "rerun" and item["run_id"].endswith("-a2")
    assert second["outcome"] == "cancelled"
    item, third = _run(queue, view, status="failed", steps=50)
    # attempt 3 replaces the cancelled rerun; its failure is the second: the cell is exhausted
    assert item["counts_as"] == "requeue_after_cancel" and item["run_id"].endswith("-a3")
    state = queue.state()["cells"][cell]
    assert state["state"] == "exhausted" and len(state["attempts"]) == 3
    assert fc.next_item(queue, view)["cell"] != cell
    report = fc.comparison(queue, view, checks=False)
    arms = report["phases"]["full_async"]["seeds"]["1"]["arms"]
    entry = next(v for v in arms.values() if v["cell"] == cell)
    assert entry["state"] == "exhausted" and entry["primary"] is None
    fc.owner_decision(queue, cell, "retain", "failed twice", view)
    assert fc.primary_run(queue.state(), cell) == item["run_id"]
    assert [a["outcome"] for a in entry["attempts"]] == [
        "failed",
        "cancelled",
        "failed",
    ]
    assert [a["counts_as"] for a in entry["attempts"]] == [
        "first",
        "rerun",
        "requeue_after_cancel",
    ]


def test_a_cancelled_first_attempt_keeps_the_rerun(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    item, first = _run(queue, view, status="running", steps=5, stop="stopped: node drained")
    assert first["outcome"] == "cancelled"
    item, second = _run(queue, view, status="failed", steps=5)
    assert item["counts_as"] == "requeue_after_cancel"
    item, third = _run(queue, view)
    assert item["counts_as"] == "rerun" and third["outcome"] == "done"
    assert fc.primary_run(queue.state(), item["cell"]) == item["run_id"]


def test_owner_outcomes_block_the_queue_until_requeue_or_retain(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    item, attempt = _run(
        queue, view, status="timeout", steps=250, stop="stopped: longer than 397 min"
    )
    assert attempt["outcome"] == "timeout"
    blocked = fc.next_item(queue, view)
    assert blocked["kind"] == "blocked" and blocked["cell"] == item["cell"]
    with pytest.raises(SystemExit):
        fc.owner_decision(queue, item["cell"], "requeue", "", view)
    fc.owner_decision(
        queue, item["cell"], "requeue", "longer limit, owner 2026-12-09", view, limit_min=480
    )
    nxt = fc.next_item(queue, view)
    assert nxt["cell"] == item["cell"] and nxt["time_limit_min"] == 480
    _, gate = _run(queue, view, gate="FAIL")
    assert gate["outcome"] == "gate_failed"
    fc.owner_decision(queue, item["cell"], "retain", "finding reported to the owner", view)
    assert queue.state()["cells"][item["cell"]]["state"] == "retained"
    assert fc.next_item(queue, view)["kind"] == "train"


def test_classify(tmp_path):
    cases = {
        "done": {},
        "failed": {"status": "failed", "steps": 3},
        "timeout": {
            "status": "timeout",
            "stop": "stopped: projected 700 min > 549 min after 20 updates",
        },
        "cancelled": {"status": "timeout", "stop": "stopped: scheduling decision"},
        "gate_failed": {"gate": "FAIL"},
        "not_matched": {"matched": False},
        "not_trusted": {"check": "NOT_TRUSTED"},
    }
    for outcome, kwargs in cases.items():
        run = tmp_path / outcome
        _fake_run(run, **kwargs)
        assert fc.classify(run)[0] == outcome, outcome
    never = tmp_path / "never"
    never.mkdir()
    (never / "matching-preflight.json").write_text(
        (tmp_path / "not_matched" / "matching.json").read_text()
    )
    assert fc.classify(never)[0] == "not_matched"
    # An arm's by-construction difference is listed apart, not a mismatch.
    assert fc.classify(tmp_path / "not_matched", ["config.gconfig.top_p"])[0] == "done"


def test_evaluation_items_follow_their_seed_and_count_files(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    for _ in range(3):
        _run(queue, view)
    item = fc.next_item(queue, view)
    assert item["kind"] == "eval" and item["run_id"] == "full_async-B0-s1"
    assert item["expected_files"] == 3 * 31
    run = queue.run_dir(item["run_id"])
    before = json.loads((run / "run_record.json").read_text())
    points = fc.eval_expected(view, 300)
    # As many files as expected, but two of them of another run: not done.
    wrong = {("math500", 310), ("aime2024", 320)}
    _fake_run(run, evals=(points - {("math500", 300), ("gsm8k", 0)}) | wrong)
    ev = fc.finish_eval(queue, item["run_id"], view)
    assert not ev["done"] and (ev["files"], ev["expected"]) == (91, 93)
    assert ev["missing"] == ["gsm8k/step_0", "math500/step_300"]
    assert ev["unexpected"] == ["aime2024/step_320", "math500/step_310"]
    assert ev["problem"] == (
        "missing gsm8k/step_0, math500/step_300; unexpected aime2024/step_320, math500/step_310"
    )
    shutil.rmtree(run / "eval")
    _fake_run(run, evals=points)
    ev = fc.finish_eval(queue, item["run_id"], view)
    assert ev["done"] and ev["problem"] is None and ev["unexpected"] == []
    # The record written at the end of training now has the scores, and nothing else changed.
    after = json.loads((run / "run_record.json").read_text())
    evals = after.pop("evals")
    assert {name: len(p) for name, p in evals.items()} == dict.fromkeys(view.benchmark_ids, 31)
    assert evals["math500"][1] == {"updates": 10, "score": 0.5} and after == before
    nxt = fc.next_item(queue, view)
    assert nxt["kind"] == "eval" and nxt["run_id"] != item["run_id"]
    for _ in range(fc.MAX_EVAL_TRIES):
        fc.finish_eval(queue, nxt["run_id"], view)  # no files written
    assert fc.next_item(queue, view)["kind"] == "blocked"


def test_an_unreadable_evaluation_file_is_not_done(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    item, _ = _run(queue, view, evals=fc.eval_expected(view, 300))
    broken = queue.run_dir(item["run_id"]) / "eval" / "math500" / "step_00000.json"
    broken.write_text('{"updates": 0')
    for tries in range(1, fc.MAX_EVAL_TRIES + 1):
        ev = fc.finish_eval(queue, item["run_id"], view)
        assert not ev["done"] and ev["tries"] == tries and "unreadable" in ev["problem"]
    broken.write_text(json.dumps({"updates": 0, "score": 0.5}))
    ev = fc.finish_eval(queue, item["run_id"], view)
    assert ev["done"] and ev["problem"] is None


def test_unexpected_evaluation_files_are_not_done_and_are_named(tmp_path, view, capsys):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    extra = {("math500", 5)}  # off the cadence: it would enter the scores of the report
    for _ in range(3):
        item, _ = _run(queue, view, evals=fc.eval_expected(view, 300) | extra)
    command = ["finish-eval", "--root", str(tmp_path), "--run-id", item["run_id"]]
    assert fc.main(command) == 0
    assert "93/93 files (unexpected math500/step_5)" in capsys.readouterr().out
    ev = queue.state()["evals"][item["run_id"]]
    assert not ev["done"] and ev["missing"] == [] and ev["unexpected"] == ["math500/step_5"]
    for run_id in ("full_async-B0-s1", "full_async-B0-s1"):
        fc.finish_eval(queue, run_id, view)
    blocked = fc.next_item(queue, view)
    assert blocked["kind"] == "blocked" and "unexpected math500/step_5" in blocked["note"]
    (queue.run_dir(item["run_id"]) / "eval" / "math500" / "step_00005.json").unlink()
    assert fc.finish_eval(queue, item["run_id"], view)["done"]


def test_an_unreadable_evaluation_of_a_compared_run_is_reported(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    for _ in range(3):  # B0 and the arms of seed 1, so the matched checks read every run
        item, _ = _run(queue, view, evals=fc.eval_expected(view, 300))
    (queue.run_dir(item["run_id"]) / "eval" / "math500" / "step_00000.json").write_text("{")
    ev = fc.finish_eval(queue, item["run_id"], view)
    assert not ev["done"] and "unreadable" in ev["problem"]
    arms = fc.matched_checks(queue, view)["full_async"]["per_seed"]["1"]["arms"]
    notes = arms[item["arm"]]["notes"]
    assert any("eval/math500/step_00000.json" in note for note in notes), notes


def test_plan_is_pinned_once(tmp_path, view):
    queue = fc.Queue(tmp_path)
    fc.init(queue, _plan(view))
    fc.init(queue, _plan(view))  # same plan: fine
    with pytest.raises(SystemExit, match="already pinned"):
        fc.init(queue, _plan(view, arms=("B1", "B2"), preset=PRESET))


def test_b2_runs_must_use_the_pinned_preset(tmp_path, view):
    queue = fc.Queue(tmp_path)
    plan = _plan(view, arms=("B2",), preset=PRESET)
    assert plan["expected_differences"] == {"B2": ["spec.extra_env.RL_KERNEL_"]}
    fc.init(queue, plan)
    _run(queue, view)  # B0 s1
    while (item := fc.next_item(queue, view))["arm"] != "B2":
        fc.start(queue, item["cell"])
        _fake_run(queue.run_dir(item["run_id"]))
        fc.finish(queue, item["run_id"], view)
    fc.start(queue, item["cell"])
    run = queue.run_dir(item["run_id"])
    _fake_run(run)
    other = copy.deepcopy(PRESET)
    other["preset"]["version"] = "1"
    (run / "preset_selection.json").write_text(json.dumps(other))
    attempt = fc.finish(queue, item["run_id"], view)
    assert attempt["outcome"] == "not_matched" and "version" in attempt["reason"]


def test_cli_gate_and_next_shell(tmp_path, view, capsys, h100):
    root = tmp_path / "cmp"
    assert fc.main(["gate", "--root", str(root)]) == fc.EXIT_NOT_PINNED
    summary = tmp_path / "pilot_summary.json"
    summary.write_text(json.dumps(_summary(arms=("B0", "B0+", "B2"))))
    args = [
        "init",
        "--root",
        str(root),
        "--pilot-summary",
        str(summary),
        "--b0-async",
        str(h100 / B0_ASYNC / "run_record.json"),
        "--b0-sync",
        str(h100 / B0_SYNC / "run_record.json"),
        "--ratio-record",
        f"B1={h100 / B1_ATTEMPT1 / 'run_record.json'}",
    ]
    assert fc.main(args) == fc.EXIT_NOT_PINNED  # B2 without its preset, no targets
    assert fc.main(["next", "--root", str(root), "--shell"]) == fc.EXIT_NOT_PINNED
    assert not (root / "queue" / "plan.json").exists()  # a refused init pins nothing
    preset = tmp_path / "preset_selection.json"
    preset.write_text(json.dumps(PRESET))
    assert fc.main([*args, "--preset-selection", str(preset)]) == fc.EXIT_NOT_PINNED
    target = ["--target-record", str(h100 / B0_ASYNC / "run_record.json")]
    assert fc.main([*args, "--preset-selection", str(preset), *target]) == 0
    capsys.readouterr()
    assert fc.main(["next", "--root", str(root), "--shell"]) == 0
    out = capsys.readouterr().out
    assert "T20_KIND='train'" in out and "T20_RUN_ID='full_async-B0-s1'" in out
    assert "T20_TIME_LIMIT_MIN='" in out and "T20_EXPECTED_MIN='" in out
    plan = json.loads((root / "queue" / "plan.json").read_text())
    assert plan["selection"]["preset_pin"]["name"] == "relaxed-dense-v0"
    assert plan["selection"]["frozen_targets"]["source"] == "pilot_a_b0"
    assert len(plan["protocol_sha256"]) == 64 and plan["budget"]["totals"]["allocations"] == 4


# --------------------------------------------------------------------------- real H100 artefacts


def test_real_t18_attempt_1_is_a_cancelled_run_not_a_failure(h100):
    outcome, reason = fc.classify(h100 / B1_ATTEMPT1)
    assert outcome == "cancelled" and "scheduling" in reason  # its record says "timeout"
    assert _record(B1_ATTEMPT1)["status"] == "timeout"
    assert fc.classify(h100 / B0_ASYNC) == ("done", "completed")


def test_real_b0_b1_artefacts_match_and_a_seed_change_is_the_only_difference(tmp_path, h100):
    protocol = load_protocol()
    b0 = matching.RunArtefacts.from_dir(h100 / B0_ASYNC)
    b1 = matching.RunArtefacts.from_dir(h100 / B1_ATTEMPT1)
    result = matching.compare(b0, b1, protocol=protocol, allow_revision_keys=T18_KEYS)
    assert result["matched"], result["mismatched_controls"]
    assert {d["key"] for d in result["allowed_revision_differences"]} == {
        "revisions.rl_kernel.git.commit",
        "revisions.rl_kernel.git.describe",
        "revisions.rl_kernel.git.tree",
        "revisions.rl_kernel.tree_id",
    }
    # The same B0 with seed 2 everywhere the seed is recorded: only the seed differs.
    seed2 = tmp_path / "full_async-B0-s2"
    shutil.copytree(h100 / B0_ASYNC, seed2)
    spec = json.loads((seed2 / "run_spec.json").read_text())
    spec["seed"] = 2
    spec["config_overrides"]["seed"] = 2
    (seed2 / "run_spec.json").write_text(json.dumps(spec))
    import yaml

    config = yaml.safe_load((seed2 / "launch" / "config.yaml").read_text())
    config["seed"] = 2
    (seed2 / "launch" / "config.yaml").write_text(yaml.safe_dump(config))
    raw = matching.compare(b0, matching.RunArtefacts.from_dir(seed2), protocol=protocol)
    assert "data_order_and_split" in raw["mismatched_controls"]
    filtered = fc.seed_filter(raw, (1, 2))
    assert filtered["matched"]
    assert {d["key"] for d in filtered["seed_differences"]} == {
        "spec.seed",
        "spec.config_overrides.seed",
        "config.seed",
    }
    # A seed change plus anything else is still a mismatch.
    spec["max_new_tokens"] = 4096
    (seed2 / "run_spec.json").write_text(json.dumps(spec))
    again = fc.seed_filter(
        matching.compare(b0, matching.RunArtefacts.from_dir(seed2), protocol=protocol),
        (1, 2),
    )
    assert not again["matched"]


# --------------------------------------------------------------------------- launch (fake launcher)


@pytest.fixture
def launch_inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, launcher.PROTOTYPE_LAUNCH_MODULE, _prototype())
    args = _run_arm_inputs(tmp_path)
    rest = [a for i, a in enumerate(args) if a != "--out" and args[i - 1] != "--out"]
    return [*rest, "--steps", "10"]  # the round-1 fixtures have 10 updates


def _finish_launch(run_dir: Path, fixture: Path, readback: bool = False) -> None:
    (run_dir / "launch").mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "stats.jsonl", run_dir / "launch" / "stats.jsonl")
    if readback:  # the worker evidence the strict gate requires (see test_pilot_a_matching)
        directory = run_dir / "launch" / "readback"
        directory.mkdir()
        for framework, side in (("megatron", "training"), ("vllm", "rollout")):
            (directory / f"{framework}-{side}-1.json").write_text(
                json.dumps({"framework": framework, "target": side, "fallbacks": []})
            )
            (directory / f"cuda-rope-{side}-2.json").write_text(
                json.dumps({"module": "rope", "role": side})
            )
    (run_dir / "launch" / "run.json").write_text(json.dumps({"returncode": 0, "status": "exited"}))


def test_launch_matches_every_arm_of_a_seed_and_across_seeds(
    tmp_path, view, launch_inputs, monkeypatch
):

    def fake_execute(plan, **kwargs):
        if kwargs.get("dry_run"):
            return REAL_EXECUTE(plan, **kwargs)
        launcher.write_plan(plan)
        native = plan.arm_dir.parent.name.split("-")[1] in ("B0", "B0plus")
        _finish_launch(
            plan.arm_dir.parent,
            ROUND1 / "Y3-async-native-fused" if native else PILOT / "pilot_a-B1-s3",
            readback=not native,
        )
        return {"status": "exited", "returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    queue = fc.Queue(tmp_path / "cmp")
    fc.init(queue, _plan(view))
    done = []
    while len(done) < 4:  # seed 1 (B0, B0+, B1) and B0 of seed 2
        item = fc.next_item(queue, view)
        if item["kind"] == "eval":
            fc.finish_eval(queue, item["run_id"], view)  # no eval files in this test
            with queue.locked() as state:
                state["evals"][item["run_id"]]["done"] = True
            continue
        fc.start(queue, item["cell"])
        code = fc.launch(queue, item["run_id"], list(launch_inputs))
        assert code == 0, item
        attempt = fc.finish(queue, item["run_id"], view)
        # 10-update runs deviate from the protocol (--steps) but every arm deviates the same way
        assert attempt["outcome"] == "done", attempt
        done.append(item)
    assert [d["cell"] for d in done][0] == "full_async-B0-s1"
    run = queue.run_dir("full_async-B1-s1")
    pre = json.loads((run / "matching-preflight.json").read_text())
    assert pre["matched"] and pre["reference"]["source"] == "run"
    assert json.loads((run / "consistency.json").read_text())["verdict"] == "PASS"
    plus = json.loads((queue.run_dir("full_async-B0plus-s1") / "matching.json").read_text())
    assert plus["matched"]
    assert set(plus["protocol_arm_keys"]) == {
        "actor.use_decoupled_loss",
        "actor.rejection_sampling",
        "actor.prox_logp_method",
    }
    report = json.loads((queue.root / "comparison.json").read_text())
    seed1 = report["matched"]["full_async"]["per_seed"]["1"]
    assert seed1["native"] == "full_async-B0-s1"
    assert set(seed1["arms"]) == {"B0+", "B1"} and all(a["matched"] for a in seed1["arms"].values())
    assert report["frozen_targets"] == TARGETS["values"]
    cross = report["matched"]["full_async"]["cross_seed_native"]["2"]
    assert cross["matched"] and "spec.seed" in cross["seed_differences"]
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["pair"] == {
        "native_cell": "full_async-B0-s1",
        "native_run_id": "full_async-B0-s1",
    }
    assert manifest["matched_preflight"] and manifest["consistency"] == "PASS"
    assert manifest["frozen_targets"] == TARGETS["values"]
