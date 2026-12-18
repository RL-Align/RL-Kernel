# SPDX-License-Identifier: Apache-2.0
"""Protocol view, run spec and arm mapping of the AReaL outcome experiments (CPU)."""

from __future__ import annotations

import pytest

from rl_engine.integrations.orchestrators.areal.experiments import protocol as P
from rl_engine.integrations.orchestrators.areal.experiments.outcome import arms, spec
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view
from rl_engine.integrations.orchestrators.areal.experiments.outcome.run_arm import (
    KEY_FOR_FIELD,
    protocol_run_values,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def view():
    return load_view()


def test_view_reads_the_task16_protocol(view):
    assert view.source == P.DEFAULT_PROTOCOL_PATH.name
    assert view.primary in view.scored_benchmarks
    assert all(view.benchmark(b).role != "smoke" for b in view.scored_benchmarks)
    assert view.consecutive >= 1 and view.final_window >= 1
    assert view.clock == P.CLOCK
    steps = view.eval_steps(3 * view.cadence)
    assert (0 in steps) is view.eval_at_step_0 and steps[-1] == 3 * view.cadence
    assert view.margin(view.primary) is not None


def test_protocol_run_values_follow_the_phase(view):
    fields, flat = protocol_run_values(view, "B0", "pilot_a", 1)
    phase = view.phase("pilot_a")
    assert fields["steps"] == phase["steps"] and fields["mode"] == phase["rollout_mode"]
    assert fields["checkpoint_every"] == view.cadence
    assert fields["max_prompt_length"] == view.max_prompt_tokens
    assert flat["seed"] == 1
    for field, key in KEY_FOR_FIELD.items():
        if key in flat:
            assert fields[field] == flat[key]
    sync, sync_flat = protocol_run_values(view, "B0", "full_sync_control", 1)
    assert sync["mode"] == "sync" and sync_flat["rollout.max_head_offpolicyness"] == 0


def test_arms_differ_only_in_correction_keys(view):
    b0 = view.arm_overrides("B0", "full_async", 1)
    plus = view.arm_overrides("B0+", "full_async", 1)
    differing = {k for k in set(b0) | set(plus) if b0.get(k) != plus.get(k)}
    assert differing and differing <= P.ARM_ONLY_KEYS
    assert b0["actor.use_decoupled_loss"] is False


def test_arm_mapping_matches_protocol_consistency_modes(view):
    for name, arm in arms.ARMS.items():
        arms.check_against_protocol(arm, view.data["arms"][name])
    with pytest.raises(ValueError, match="consistency_mode"):
        arms.check_against_protocol(arms.get_arm("B1"), {"consistency_mode": "off"})
    with pytest.raises(ValueError, match="unknown arm"):
        arms.get_arm("B3")


def test_baseline_file_holds_layout_only():
    baseline = spec.load_baseline()
    assert {"n_nodes", "train_tp", "rollout_tp", "vllm_execution"} <= set(baseline)
    assert not {"steps", "n_samples", "max_new_tokens", "batch_size"} & set(baseline)
    built = spec.build_spec(
        run_id="r", arm="B0", model="/m", train_data="/d/dapo-math-17k", baseline=baseline
    )
    assert built.n_gpus == 8
    assert spec.RunSpec.from_dict(built.to_dict()) == built


def test_baseline_rejects_per_run_keys(tmp_path):
    path = tmp_path / "b.yaml"
    path.write_text("schema_version: 1\nmodel: /x\n")
    with pytest.raises(ValueError, match="per-run"):
        spec.load_baseline(path)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"train_data": "/d/gsm8k"}, "dapo-math-17k"),
        ({"rollout_dp": 2}, "allocation"),
        ({"mode": "async", "max_offpolicyness": 0}, "max_offpolicyness"),
        ({"vllm_execution": "compiled"}, "vllm_execution"),
        ({"run_id": "a/b"}, "run_id"),
    ],
)
def test_spec_validation(changes, message):
    values = {"run_id": "r", "arm": "B0", "model": "/m", "train_data": "/d/dapo-math-17k"}
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        spec.RunSpec(**values).validate()
