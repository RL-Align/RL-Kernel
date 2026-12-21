# SPDX-License-Identifier: Apache-2.0
"""Matched-controls check and the pilot-a launch wrapper (task 18), CPU only.

The stand-in prototype mirrors the real ``launch.build_config`` layout: the per-arm worker
environment and command sit in ``actor/rollout.scheduling_spec``, and the vLLM server
arguments (CUDA graph mode) are an environment variable every arm sets.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    capture,
    launcher,
    matching,
    pilot_a,
)
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol
from tests.integrations.orchestrators.areal.outcome.test_outcome_launcher import (
    _fake_prototype,
    _run_arm_inputs,
)

pytestmark = pytest.mark.unit

ROUND1 = Path(__file__).parent / "fixtures" / "round1"
PILOT = Path(__file__).parent / "fixtures" / "pilot_a_seed3"
REAL_EXECUTE = launcher.execute
GRAPH_ARGS = '{"optimization_level":0,"compilation_config":"FULL_DECODE_ONLY"}'


def _prototype(graph_args: str = GRAPH_ARGS):
    module = _fake_prototype()

    def arm_environment(experiment, arm, *, readback_dir, stats_path):
        env = {"RL_KERNEL_AREAL_STATS_JSONL": str(stats_path),
               "RL_KERNEL_AREAL_VLLM_SERVER_ARGS": graph_args}  # fmt: skip
        if arm == "native":
            env["VLLM_PLUGINS"] = ""
            if experiment.native_rope_fusion:
                env["RLK_AREAL_NATIVE_ROPE_FUSION"] = "1"
        else:
            env.update({"RL_KERNEL_AREAL_MODE": "strict", "VLLM_PLUGINS": "rl_kernel",
                        "RL_KERNEL_READBACK_DIR": str(readback_dir)})  # fmt: skip
        return env

    def build_config(base, experiment, arm, *, arm_dir, env_vars, trial_name):
        config = copy.deepcopy(dict(base))
        config.update(
            experiment_name="rlk-verify",
            trial_name=trial_name,
            seed=experiment.seed,
            cluster={"fileroot": str(arm_dir / "fileroot"), "n_nodes": experiment.n_nodes},
            stats_logger={"fileroot": str(arm_dir / "fileroot")},
            actor={
                "use_decoupled_loss": True,
                "backend": "megatron:d1p1t4",
                "path": experiment.model,
            },  # fmt: skip
            rollout={"backend": "vllm:d1p1t4"},
            vllm={"max_num_seqs": experiment.max_num_seqs, "enforce_eager": False},
            total_train_steps=experiment.steps,
        )
        spec = {"task_type": "worker", "gpu": 1, "env_vars": dict(env_vars)}
        config["actor"]["scheduling_spec"] = [{**spec, "cmd": f"worker --arm {arm}"}]
        config["rollout"]["scheduling_spec"] = [{**spec, "cmd": "rpc_server"}]
        return config

    module.arm_environment = arm_environment
    module.build_config = build_config
    return module


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, launcher.PROTOTYPE_LAUNCH_MODULE, _prototype())
    args = _run_arm_inputs(tmp_path)
    out = Path(args[args.index("--out") + 1])
    rest = [a for i, a in enumerate(args) if a != "--out" and args[i - 1] != "--out"]
    return out, rest


@pytest.fixture(scope="module")
def protocol():
    return load_protocol()


def _launch(out: Path, run_id: str, arm: str, rest: list[str], *extra: str) -> int:
    return pilot_a.main(["--arm", arm, "--run-id", run_id, "--out", str(out), *extra, "--", *rest])


def test_preflight_without_reference_matches_b1_against_the_b0_plan(inputs):
    out, rest = inputs
    assert _launch(out, "pilot_a-B1-s1", "B1", rest, "--preflight-only") == 0
    run = out / "pilot_a-B1-s1"
    result = json.loads((run / "matching-preflight.json").read_text())
    assert result["matched"], result["mismatched_controls"]
    assert result["reference"] == {"run": "pilot_a-B1-s1-ref-plan", "arm": "B0", "source": "plan"}
    for name in (
        "effective_batch",
        "staleness_setting",
        "rollout_and_eval_sampling",
        "cuda_graph_mode",
        "hardware_and_layout",
        "software_revisions",
        "optimizer",
    ):
        assert result["controls"][name]["compared"] > 0, name  # fmt: skip
    arm_only = result["arm_only"]["candidate"]
    assert any(k.endswith("env_vars.RL_KERNEL_AREAL_MODE") for k in arm_only)
    assert any(k.endswith("scheduling_spec.0.cmd") for k in arm_only)
    assert result["protocol_arm_keys"] == []  # B0 and B1 share every training key
    assert result["controls"]["software_revisions"]["compared"] > 0
    assert "launcher" not in result["arm_only"]["candidate"]["arm.json"]
    # the preflight never launches
    assert not (run / "launch").exists()
    assert (run / "preflight" / "pilot_a-B1-s1" / "code_fingerprint.json").is_file()


def test_preflight_against_a_reference_run_stops_on_a_mismatch(inputs, monkeypatch):
    out, rest = inputs
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import run_arm

    assert run_arm.main(["--arm", "B0", "--run-id", "pilot_a-B0-s1", "--out", str(out),
                         "--dry-run", *rest]) == 0  # fmt: skip
    reference = out / "pilot_a-B0-s1"
    launched = []

    def execute(plan, **kwargs):
        if kwargs.get("dry_run"):
            return REAL_EXECUTE(plan, **kwargs)
        launched.append(plan)
        return {"status": "exited", "returncode": 0}

    monkeypatch.setattr(launcher, "execute", execute)
    code = _launch(out, "b1-long", "B1", [*rest, "--set", "max_new_tokens=4096"],
                   "--reference", str(reference))  # fmt: skip
    assert code == pilot_a.EXIT_NOT_MATCHED and not launched
    result = json.loads((out / "b1-long" / "matching-preflight.json").read_text())
    assert "rollout_and_eval_sampling" in result["mismatched_controls"]
    assert "protocol" in result["mismatched_controls"]  # the deviation itself is recorded
    keys = {d["key"] for d in result["controls"]["rollout_and_eval_sampling"]["differences"]}
    assert "config.gconfig.max_new_tokens" in keys

    # Same settings: matched against the run, not just the plan.
    assert _launch(out, "b1-ok", "B1", rest, "--reference", str(reference), "--preflight-only") == 0
    result = json.loads((out / "b1-ok" / "matching-preflight.json").read_text())
    assert result["matched"] and result["reference"]["source"] == "run"


def test_cuda_graph_mode_is_a_matched_control_inside_the_worker_env(inputs, monkeypatch):
    out, rest = inputs
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import run_arm

    assert run_arm.main(["--arm", "B0", "--run-id", "ref", "--out", str(out), "--dry-run",
                         *rest]) == 0  # fmt: skip
    monkeypatch.setitem(sys.modules, launcher.PROTOTYPE_LAUNCH_MODULE, _prototype("{}"))
    code = _launch(out, "eager", "B1", rest, "--reference", str(out / "ref"), "--preflight-only")
    assert code == pilot_a.EXIT_NOT_MATCHED
    result = json.loads((out / "eager" / "matching-preflight.json").read_text())
    assert result["mismatched_controls"] == ["cuda_graph_mode"]


def _finish(run_dir: Path, fixture: str, root: Path = ROUND1, readback: bool = False) -> None:
    (run_dir / "launch").mkdir(parents=True, exist_ok=True)
    shutil.copy(root / fixture / "stats.jsonl", run_dir / "launch" / "stats.jsonl")
    if readback:  # what the strict workers write at exit (framework) and first call (RoPE)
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


def test_launch_runs_then_gates_and_rechecks(inputs, monkeypatch):
    out, rest = inputs
    rest = [*rest, "--steps", "10"]  # the round-1 and pilot fixtures have 10 updates
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import run_arm

    assert run_arm.main(["--arm", "B0", "--run-id", "b0", "--out", str(out), "--dry-run",
                         *rest]) == 0  # fmt: skip
    _finish(out / "b0", "Y3-async-native-fused")

    def fake_execute(plan, **kwargs):
        if kwargs.get("dry_run"):
            return REAL_EXECUTE(plan, **kwargs)
        launcher.write_plan(plan)
        _finish(plan.arm_dir.parent, "pilot_a-B1-s3", PILOT, readback=True)  # complete strict
        return {"status": "exited", "returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    assert _launch(out, "b1", "B1", rest, "--reference", str(out / "b0")) == 0
    run = out / "b1"
    gate = json.loads((run / "consistency.json").read_text())
    assert gate["verdict"] == "PASS" and gate["expect"] == "strict"
    after = json.loads((run / "matching.json").read_text())
    assert after["matched"] and after["stage"] == "after_run"
    assert json.loads((run / "run_record.json").read_text())["status"] == "completed"

    # A strict run with same-version mismatches fails the launch.
    def bad_execute(plan, **kwargs):
        if kwargs.get("dry_run"):
            return REAL_EXECUTE(plan, **kwargs)
        launcher.write_plan(plan)
        _finish(plan.arm_dir.parent, "Y3-async-native-fused")
        return {"status": "exited", "returncode": 0}

    monkeypatch.setattr(launcher, "execute", bad_execute)
    assert _launch(out, "b1-bad", "B1", rest, "--reference", str(out / "b0")) == 1
    assert json.loads((out / "b1-bad" / "consistency.json").read_text())["verdict"] == "FAIL"


def test_existing_stats_are_never_overwritten(inputs):
    out, rest = inputs
    _finish(out / "done", "Y2-async-rlk-round1")
    with pytest.raises(SystemExit, match="already has stats"):
        _launch(out, "done", "B1", rest)


def _artefacts(name: str, arm: str, **revisions) -> matching.RunArtefacts:
    rev = {"rl_kernel": {"git": {"commit": "a" * 40, "dirty": False},
                         "c_ext": {"sha256_16": "c" * 16}, "tree_id": "t17 a"},
           "areal": {"commit": "b" * 40}, "packages": {"vllm": "0.19.1"},
           "gpus": {"visible": 4, "models": ["H100"]}, "created": "now"}  # fmt: skip
    for dotted, value in revisions.items():
        node = rev
        *path, last = dotted.split("__")
        for key in path:
            node = node[key]
        node[last] = value
    return matching.RunArtefacts(
        name=name,
        spec={"arm": arm, "run_id": name, "seed": 1, "batch_size": 32},
        config={"trial_name": name, "actor": {"optimizer": {"lr": 1e-6}}},
        revisions=rev,
        arm={"name": arm},
        code={"grader": "g" * 16},
    )


def test_allowed_revision_keys_and_kernel_hash(protocol):
    b0 = _artefacts("b0", "B0")
    b1 = _artefacts("b1", "B1", rl_kernel__git__commit="d" * 40, rl_kernel__tree_id="t18 d",
                    created="later", gpus__visible=8)  # fmt: skip
    strict = matching.compare(b0, b1, protocol=protocol)
    assert strict["mismatched_controls"] == ["software_revisions"]
    allowed = matching.compare(
        b0, b1, protocol=protocol, allow_revision_keys=["rl_kernel.git", "rl_kernel.tree_id"]
    )
    assert allowed["matched"]
    assert {d["key"] for d in allowed["allowed_revision_differences"]} == {
        "revisions.rl_kernel.git.commit", "revisions.rl_kernel.tree_id"
    }  # fmt: skip
    # The built kernels are never an allowed difference.
    rebuilt = _artefacts("b1", "B1", rl_kernel__c_ext={"sha256_16": "e" * 16})
    result = matching.compare(b0, rebuilt, protocol=protocol, allow_revision_keys=["rl_kernel.git"])
    assert result["mismatched_controls"] == ["software_revisions"]


def test_the_launcher_is_matched_not_arm_only(protocol):
    # RFC #872: B1 may use the prototype launcher before task 4, as long as B0 did too.
    b0, b1 = _artefacts("b0", "B0"), _artefacts("b1", "B1")
    b0.arm["launcher"] = b1.arm["launcher"] = "prototype"
    result = matching.compare(b0, b1, protocol=protocol)
    assert result["matched"] and "launcher" not in result["arm_only"]["candidate"]["arm.json"]
    b1.arm["launcher"] = "adapter"
    result = matching.compare(b0, b1, protocol=protocol)
    assert result["mismatched_controls"] == ["software_revisions"]
    assert result["controls"]["software_revisions"]["differences"][0]["key"] == "arm.launcher"


def _with_blocks(run: matching.RunArtefacts, actor_args: str, rollout_args: str) -> None:
    """Both per-arm worker blocks, each with its own vLLM server arguments."""

    for block, args in (("actor", actor_args), ("rollout", rollout_args)):
        env = {"RL_KERNEL_AREAL_VLLM_SERVER_ARGS": args, "RL_KERNEL_AREAL_MODE": run.arm["name"]}
        run.config.setdefault(block, {})["scheduling_spec"] = [
            {"gpu": 1, "env_vars": env, "cmd": f"worker {run.arm['name']}"}
        ]


@pytest.mark.parametrize("block", ["actor", "rollout"])
def test_vllm_server_args_are_compared_in_every_block(protocol, block):
    """Each scheduling block's server arguments are a matched control of their own: a later
    block must not hide a difference in an earlier one."""

    b0, b1 = _artefacts("b0", "B0"), _artefacts("b1", "B1")
    _with_blocks(b0, GRAPH_ARGS, GRAPH_ARGS)
    _with_blocks(b1, GRAPH_ARGS, GRAPH_ARGS)
    same = matching.compare(b0, b1, protocol=protocol)
    assert same["matched"], same["mismatched_controls"]
    assert same["controls"]["cuda_graph_mode"]["compared"] == 2
    eager = '{"enforce_eager":true}'
    _with_blocks(b1, *((eager, GRAPH_ARGS) if block == "actor" else (GRAPH_ARGS, eager)))
    result = matching.compare(b0, b1, protocol=protocol)
    assert result["mismatched_controls"] == ["cuda_graph_mode"]
    (difference,) = result["controls"]["cuda_graph_mode"]["differences"]
    assert difference["key"] == f"env.RL_KERNEL_AREAL_VLLM_SERVER_ARGS.{block}.scheduling_spec.0"
    assert (difference["reference"], difference["candidate"]) == (GRAPH_ARGS, eager)


def test_vllm_server_args_missing_from_one_block_is_a_difference(protocol):
    b0, b1 = _artefacts("b0", "B0"), _artefacts("b1", "B1")
    _with_blocks(b0, GRAPH_ARGS, GRAPH_ARGS)
    _with_blocks(b1, GRAPH_ARGS, GRAPH_ARGS)
    del b1.config["actor"]["scheduling_spec"][0]["env_vars"]["RL_KERNEL_AREAL_VLLM_SERVER_ARGS"]
    result = matching.compare(b0, b1, protocol=protocol)
    assert result["mismatched_controls"] == ["cuda_graph_mode"]
    assert result["controls"]["cuda_graph_mode"]["differences"][0]["missing_in"] == "candidate"


def test_grader_and_code_fingerprints(protocol, tmp_path):
    b0, b1 = _artefacts("b0", "B0"), _artefacts("b1", "B1")
    b1.code = {"grader": "h" * 16}
    assert matching.compare(b0, b1, protocol=protocol)["mismatched_controls"] == [
        "reward_and_grader"
    ]
    b1.code = None
    result = matching.compare(b0, b1, protocol=protocol)
    assert result["matched"] and any("code not compared" in n for n in result["notes"])
    b1.code = dict(b0.code or {})
    b0.graders, b1.graders = ["x"], ["y"]
    assert "reward_and_grader" in matching.compare(b0, b1, protocol=protocol)["mismatched_controls"]


def test_b0_plus_differs_only_in_protocol_arm_keys(protocol):
    b0, plus = _artefacts("b0", "B0+"), _artefacts("b1", "B0")
    b0.config["actor"]["use_decoupled_loss"] = True
    plus.config["actor"]["use_decoupled_loss"] = False
    result = matching.compare(plus, b0, protocol=protocol)
    assert result["matched"]
    assert "actor.use_decoupled_loss" in result["protocol_arm_keys"]
    assert "config.actor.use_decoupled_loss" in result["arm_only"]["candidate"]


def test_code_fingerprint_of_this_tree_and_data_manifest(tmp_path):
    from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import REPO_ROOT

    fingerprint = matching.code_fingerprint(REPO_ROOT)
    assert fingerprint["grader"] and fingerprint["protocol.yaml"]
    assert fingerprint["software.csrc"] and fingerprint["software.csrc"].split(":")[1] != "0"
    assert matching.code_fingerprint(tmp_path)["grader"] is None

    (tmp_path / "dapo-math-17k").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": {"dapo-math-17k/train.parquet": {"sha256": "s", "rows": 3}}})
    )
    assert matching.data_fingerprint(tmp_path / "dapo-math-17k") == {
        "dapo-math-17k/train.parquet": {"sha256": "s", "rows": 3}
    }
    assert matching.data_fingerprint(tmp_path / "missing" / "dapo-math-17k") is None


@pytest.mark.parametrize(
    "source, key, control",
    [
        ("config", "actor.optimizer.lr", "optimizer"),
        ("config", "actor.ppo_n_minibatches", "effective_batch"),
        ("config", "actor.eps_clip", "algorithm_and_hyperparameters"),
        ("config", "rollout.max_head_offpolicyness", "staleness_setting"),
        ("config", "gconfig.n_samples", "effective_batch"),
        ("config", "gconfig.top_p", "rollout_and_eval_sampling"),
        ("config", "actor.scheduling_spec.0.gpu", "hardware_and_layout"),
        ("env", "RL_KERNEL_AREAL_VLLM_SERVER_ARGS", "cuda_graph_mode"),
        ("revisions", "packages.vllm", "software_revisions"),
        ("revisions", "model.config_sha256_16", "checkpoint"),
        ("code", "grader", "reward_and_grader"),
        ("code", "software.csrc", "software_revisions"),
        ("spec", "deviations_from_protocol.steps", "protocol"),
        ("config", "experiment_name", "other"),
    ],
)
def test_control_for(source, key, control):
    assert matching.control_for(source, key) == control


def test_capture_of_round1_fixture_is_unchanged_by_the_new_files(tmp_path):
    # pilot_a writes consistency/matching files next to the run; capture ignores them.
    run = tmp_path / "r"
    _finish(run, "Y2-async-rlk-round1")
    (run / "consistency.json").write_text("{}")
    assert capture.capture(run, steps_planned=10)["status"] == "completed"
