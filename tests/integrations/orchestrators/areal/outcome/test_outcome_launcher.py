# SPDX-License-Identifier: Apache-2.0
"""Launch interface of the outcome experiments, with a stand-in for the prototype (CPU)."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments import protocol as P
from rl_engine.integrations.orchestrators.areal.experiments.outcome import arms, launcher, spec

pytestmark = pytest.mark.unit


def _fake_prototype() -> types.ModuleType:
    """The parts of the prototype's launch.py the PrototypeLauncher calls."""

    module = types.ModuleType("fake_launch")

    @dataclass(frozen=True)
    class ExperimentSpec:
        model: str
        mode: str = "sync"
        steps: int = 5
        seed: int = 1
        train_tp: int = 4
        train_cp: int = 1
        rollout_tp: int = 4
        rollout_dp: int = 1
        n_gpus_per_node: int = 8
        n_nodes: int = 1
        scheduler: str = "local"
        batch_size: int = 32
        n_samples: int = 4
        max_new_tokens: int = 1024
        max_offpolicyness: int = 1
        lm_head_chunk_size: int = 4096
        max_num_seqs: int = 128
        max_tokens_per_mb: int = 16384
        vllm_execution: str = "eager"
        real_vocab_size: int | None = None
        padded_vocab_size: int | None = None
        dataset_path: str | None = None
        extra_env: dict = field(default_factory=dict)
        native_rope_fusion: bool = False

        def validate(self) -> None:
            pass

    def arm_environment(experiment, arm, *, readback_dir, stats_path):
        env = {"RL_KERNEL_AREAL_STATS_JSONL": str(stats_path), "ARM": arm}
        if experiment.native_rope_fusion:
            env["RLK_AREAL_NATIVE_ROPE_FUSION"] = "1"
        return env

    def build_config(base, experiment, arm, *, arm_dir, env_vars, trial_name):
        config = json.loads(json.dumps(base))
        config.update(
            experiment_name="rlk-verify",
            trial_name=trial_name,
            cluster={"fileroot": str(arm_dir / "fileroot")},
            actor={
                "env": dict(env_vars),
                "use_decoupled_loss": True,  # the prototype turns it on for every arm
                "rejection_sampling": {"action": "mask", "upper": 5.0},
            },
            total_train_steps=experiment.steps,
        )
        return config

    module.ExperimentSpec = ExperimentSpec
    module.arm_environment = arm_environment
    module.build_config = build_config
    module.read_vocabulary = lambda model: (151936, False)
    module.scrubbed_environment = lambda environ: {
        k: v for k, v in environ.items() if not k.startswith("RL_KERNEL_")
    }
    return module


def _spec(view, arm="B0", phase="pilot_a", **changes) -> spec.RunSpec:
    from rl_engine.integrations.orchestrators.areal.experiments.outcome.run_arm import (
        protocol_run_values,
    )

    fields, flat = protocol_run_values(view, arm, phase, 1)
    values = dict(run_id=f"{arm}-s1", arm=arm, model="/m", train_data="/d/dapo-math-17k")
    values.update(fields)
    values["config_overrides"] = flat
    values.update(changes)
    built = spec.RunSpec(**values)
    built.validate()
    return built


@pytest.fixture(scope="module")
def view():
    from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
        load_view,
    )

    return load_view()


def _config(view, tmp_path, arm, phase="full_async") -> dict:
    proto = launcher.PrototypeLauncher(_fake_prototype())
    plan = proto.plan(
        _spec(view, arm, phase), arms.get_arm(arm), tmp_path / arm, areal_root=Path("/a"),
        base_config={"saver": {"freq_steps": None}},
    )  # fmt: skip
    return plan


def test_plan_applies_protocol_overrides_last(view, tmp_path):
    plan = _config(view, tmp_path, "B0", "pilot_a")
    config = plan.config
    assert config["actor"]["use_decoupled_loss"] is False  # protocol B0 beats the prototype
    assert config["actor"]["rejection_sampling"] is None
    assert config["saver"]["freq_steps"] == view.cadence
    assert config["evaluator"]["freq_steps"] is None
    assert config["train_dataset"]["path"] == "/d/dapo-math-17k"
    assert config["seed"] == 1
    assert (
        config["gconfig"]["n_samples"]
        == view.data["training"]["areal_overrides"]["gconfig.n_samples"]
    )
    assert plan.arm_env["RLK_AREAL_NATIVE_ROPE_FUSION"] == "1"  # fused native
    assert plan.command[1:3] == ["-m", launcher.PROTOTYPE_TRAINER_MODULE]
    assert plan.command[3].endswith("outcome/train_dapo.py")
    assert plan.checkpoint_root.parts[-1] == "default"


def test_b0_plus_differs_from_b0_only_in_correction_keys(view, tmp_path):
    def flat(config, prefix=""):
        out = {}
        for key, value in config.items():
            if isinstance(value, dict) and key not in ("rejection_sampling",):
                out.update(flat(value, f"{prefix}{key}."))
            else:
                out[f"{prefix}{key}"] = value
        return out

    b0 = flat(_config(view, tmp_path, "B0").config)
    plus = flat(_config(view, tmp_path, "B0+").config)
    differing = {k for k in set(b0) | set(plus) if b0.get(k) != plus.get(k)}
    differing -= {"trial_name", "cluster.fileroot"}
    differing = {k for k in differing if not k.startswith("actor.env.")}
    assert differing and differing <= P.ARM_ONLY_KEYS
    assert plus["actor.rejection_sampling"]["action"] == "clamp"


def test_relaxed_arm_is_refused_until_a_launcher_supports_it(view, tmp_path):
    proto = launcher.PrototypeLauncher(_fake_prototype())
    assert proto.unsupported_reason(arms.get_arm("B1")) is None
    with pytest.raises(arms.ArmUnavailable, match="relaxed"):
        proto.plan(
            _spec(view, "B2", "pilot_b"), arms.get_arm("B2"), tmp_path, areal_root=Path("/a"),
            base_config={},
        )  # fmt: skip


def test_missing_prototype_module_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, launcher.PROTOTYPE_LAUNCH_MODULE, None)
    with pytest.raises(arms.ArmUnavailable, match="perf/areal-training-overhead-round1"):
        _ = launcher.PrototypeLauncher().launch


def test_other_launch_module_at_the_prototype_path_is_reported(monkeypatch):
    other = types.ModuleType("adapter_launch")
    other.prepare = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, launcher.PROTOTYPE_LAUNCH_MODULE, other)
    with pytest.raises(arms.ArmUnavailable, match="not the prototype launcher"):
        _ = launcher.PrototypeLauncher().launch


def _plan(tmp_path: Path, command: list[str]) -> launcher.LaunchPlan:
    arm_dir = tmp_path / "launch"
    arm_dir.mkdir(parents=True)
    return launcher.LaunchPlan(
        launcher="test", arm_dir=arm_dir, config={"a": 1}, env={"PATH": "/usr/bin:/bin"},
        arm_env={}, command=command, cwd=tmp_path, trial_name="t", checkpoint_root=tmp_path,
    )  # fmt: skip


def test_execute_records_exit_status_and_dry_run(tmp_path):
    record = launcher.execute(_plan(tmp_path / "dry", ["false"]), dry_run=True)
    assert record["status"] == "dry_run"
    assert (tmp_path / "dry" / "launch" / "config.yaml").is_file()

    plan = _plan(tmp_path / "fail", [sys.executable, "-c", "import sys; sys.exit(3)"])
    record = launcher.execute(plan)
    saved = json.loads((plan.arm_dir / "run.json").read_text())
    assert record["returncode"] == saved["returncode"] == 3
    assert saved["status"] == "exited" and saved["elapsed_seconds"] >= 0


def test_execute_timeout(tmp_path):
    plan = _plan(tmp_path, [sys.executable, "-c", "import time; time.sleep(30)"])
    record = launcher.execute(plan, timeout_minutes=0.01)
    assert record["status"] == "timeout"


def _run_arm_inputs(tmp_path: Path) -> list[str]:
    model = tmp_path / "Qwen3-8B-Base"
    model.mkdir()
    (model / "config.json").write_text(
        '{"vocab_size": 151936, "architectures": ["Qwen3ForCausalLM"]}'
    )
    data = tmp_path / "data"
    (data / "dapo-math-17k").mkdir(parents=True)
    areal = tmp_path / "AReaL"
    (areal / "examples" / "math").mkdir(parents=True)
    (areal / launcher.EXAMPLE_CONFIG).write_text("saver: {freq_steps: null}\n")
    return [
        "--out", str(tmp_path / "runs"), "--model", str(model), "--data", str(data),
        "--areal-root", str(areal), "--no-validate",
    ]  # fmt: skip


def test_run_arm_dry_run_then_capture_and_report(view, tmp_path, monkeypatch):
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
        capture,
        report,
        run_arm,
    )

    monkeypatch.setitem(sys.modules, launcher.PROTOTYPE_LAUNCH_MODULE, _fake_prototype())
    args = _run_arm_inputs(tmp_path)
    assert run_arm.main(["--arm", "B0", "--run-id", "b0-s1", "--dry-run", *args]) == 0
    run_dir = tmp_path / "runs" / "b0-s1"
    saved = json.loads((run_dir / "run_spec.json").read_text())
    assert saved["phase"] == "pilot_a" and saved["steps"] == view.phase("pilot_a")["steps"]
    assert saved["protocol_id"] == view.protocol_id and saved["deviations_from_protocol"] == {}
    assert saved["config_overrides"]["actor.use_decoupled_loss"] is False
    revisions = json.loads((run_dir / "revisions.json").read_text())
    assert revisions["model"]["architectures"] == ["Qwen3ForCausalLM"]
    assert json.loads((run_dir / "launch" / "run.json").read_text())["status"] == "dry_run"

    # A smoke run: its deviations are recorded and reach the AReaL keys.
    smoke = ["--arm", "B0", "--run-id", "smoke", "--dry-run", "--steps", "3",
             "--set", "max_new_tokens=1024", *args]  # fmt: skip
    assert run_arm.main(smoke) == 0
    smoke_spec = json.loads((tmp_path / "runs" / "smoke" / "run_spec.json").read_text())
    assert smoke_spec["deviations_from_protocol"] == {"steps": 3, "max_new_tokens": 1024}
    assert smoke_spec["config_overrides"]["gconfig.max_new_tokens"] == 1024

    with pytest.raises(SystemExit, match="relaxed"):
        run_arm.main(["--arm", "B2", "--phase", "pilot_b", "--run-id", "b2", "--dry-run", *args])
    with pytest.raises(ValueError, match="not part of phase"):
        run_arm.main(["--arm", "B0+", "--run-id", "x", "--dry-run", *args])  # pilot_a: B0, B1

    # Simulate the finished run: per-step stats and held-out evaluations.
    steps = 30
    with (run_dir / "launch" / "stats.jsonl").open("w") as handle:
        for step in range(steps):
            stats = {
                "timeperf/train_step": 30.0,
                "ppo_actor/update/version_stats/n_valid_generated_tokens": 2e5,
            }
            row = {
                "wall_time": 500.0 + 30 * step,
                "trainer_started": 0.0,
                "global_step": step,
                "index": 0,
                "stats": stats,
            }
            handle.write(json.dumps(row) + "\n")
    (run_dir / "launch" / "run.json").write_text(json.dumps({"returncode": 0}))
    for bench in view.benchmark_ids:
        for updates, score in ((0, 0.2), (10, 0.5), (20, 0.52), (30, 0.51)):
            path = run_dir / "eval" / bench / f"step_{updates:05d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"updates": updates, "score": score}))
    record = capture.capture(run_dir, steps_planned=steps)
    record["steps_planned"] = steps
    assert record["status"] == "completed" and record["n_gpus"] == 8
    built = report.build_report([record], view)
    (group,) = built["groups"]
    (row,) = group["rows"]
    assert row["label"] == "Native"
    # target = 0.2 + fraction x (mean(0.5, 0.52, 0.51) - 0.2); first of 3 consecutive >= it
    final = (0.5 + 0.52 + 0.51) / 3
    assert group["targets"][view.primary] == pytest.approx(0.2 + view.gain_fraction * (final - 0.2))
    assert row["steps_to_target"] == 10
