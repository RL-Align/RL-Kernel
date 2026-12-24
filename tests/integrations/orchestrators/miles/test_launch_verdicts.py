# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the launcher verdict (plan W9 test_launch_verdicts.py: pass, missing step, every
control flips) on synthetic run directories, plus env/recipe fail-closed rules."""

import json
from pathlib import Path

import pytest

from rl_engine.integrations.common.logprob_gate import MARKER_SCHEMA
from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch, recipe

SHA = "a" * 64
SHA2 = "b" * 64


def _marker(side, module, strict=True, contract="c1"):
    return dict(schema=MARKER_SCHEMA, side=side, engine="x", module=module, cls="M", strict=strict,
                contract=contract, tree="t", variant="1.0", tp_rank=0, tp_world=1,
                gen2={"overlay": True, "gen2": True, "ops": []})


def make_run(tmp: Path, *, steps=2, mismatches=0, k3=0.0, abs_diff=0.0, rollout_native=False, k=0,
             installs=None, exports=None, drop_step=False, gen2=True):
    (tmp / "gate").mkdir(parents=True)
    (tmp / "readback").mkdir()
    (tmp / "ci").mkdir()
    (tmp / "run.json").write_text(json.dumps(dict(steps=steps, train_wall_s=10.0 * steps, gen2=gen2)))
    with open(tmp / "gate" / "gate-rank0.jsonl", "w") as fh:
        for rid in range(steps - (1 if drop_step else 0)):
            fh.write(json.dumps(dict(rollout_id=rid, tokens=100, mismatches=mismatches, nonfinite=0, k3_sum=k3,
                                     adapter_sha256=SHA, selftest_k=k)) + "\n")
    (tmp / "readback" / "marker-trainer-h-1.json").write_text(json.dumps(_marker("trainer", "rl_engine.t")))
    rmod = "sglang.srt.models.muse_glimmer" if rollout_native else "rl_engine.integrations.engines.rollout.sglang.models.muse_glimmer"
    lines = [dict(model_module=rmod, model_class="M", contract="c1", strict_marker=not rollout_native, tp_rank=0,
                  tp_world=1, variant="1.0", tree="t", gen2={"overlay": True, "gen2": True, "ops": []})]
    for inst in installs if installs is not None else [dict(slot_sha256=SHA, streamed_sha256=SHA)] * steps:
        lines.append(dict(kind="lora_install", **inst))
    with open(tmp / "readback" / "sglang-gpu1-9.jsonl", "w") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")
    with open(tmp / "readback" / "adapter-trainer-rank0.jsonl", "w") as fh:
        for e in exports if exports is not None else [SHA] * steps:
            fh.write(json.dumps(dict(sha256=e)) + "\n")
    series = [[i, abs_diff] for i in range(steps)]
    with open(tmp / "ci" / "x.jsonl", "w") as fh:
        for key, s in (("train/train_rollout_logprob_abs_diff", series), ("train/train_rollout_kl", [[i, 0.0] for i in range(steps)]),
                       ("train/ppo_kl", [[i, 0.0] for i in range(steps)]), ("train/grad_norm", [[i, 0.5] for i in range(steps)])):
            fh.write(json.dumps(dict(metric=key, series=s)) + "\n")
    return tmp


def test_clean_run_passes(tmp_path):
    v = launch.report_run(make_run(tmp_path))
    assert v["status"] == "PASS", v["problems"]
    assert (tmp_path / "bundle_gate.rc").read_text() == "0\n"
    assert v["wall_per_step_s"] == 10.0 and v["miles"]["nonzero_grad_steps"] == 2


def test_missing_step_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, drop_step=True))
    assert v["status"] == "FAIL" and any("rollout steps" in p for p in v["problems"])


def test_mismatch_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, mismatches=3, k3=1e-9))
    assert v["status"] == "FAIL" and v["mismatches"] == 6


def test_miles_abs_diff_nonzero_fails(tmp_path):
    assert launch.report_run(make_run(tmp_path, abs_diff=1e-7))["status"] == "FAIL"


def test_missing_markers_fail(tmp_path):
    run = make_run(tmp_path)
    (run / "readback" / "marker-trainer-h-1.json").unlink()
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("no trainer marker" in p for p in v["problems"])


def test_adapter_ack_mismatch_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, exports=[SHA, SHA2]))
    assert v["status"] == "FAIL" and any("trainer export" in p for p in v["problems"])


def test_nc_a_flips(tmp_path):
    run = make_run(tmp_path, mismatches=5, k3=1e-6, exports=[SHA, SHA2])
    assert launch.report_run(run, expect_flip="nc-a")["status"] == "PASS-AS-CONTROL"


def test_nc_b_flips(tmp_path):
    run = make_run(tmp_path, mismatches=5, k3=1e-6, rollout_native=True, installs=[])
    assert launch.report_run(run, expect_flip="nc-b", passthrough=True)["status"] == "PASS-AS-CONTROL"


def test_nc_c_flips_exactly_k(tmp_path):
    run = make_run(tmp_path, mismatches=8, k3=1e-12, k=8)
    assert launch.report_run(run, expect_flip="nc-c")["status"] == "PASS-AS-CONTROL"


def test_control_that_passes_is_a_broken_gate(tmp_path):
    assert launch.report_run(make_run(tmp_path), expect_flip="nc-c")["status"] == "BROKEN-GATE"


def test_nc_c_wrong_count_is_not_a_flip(tmp_path):
    run = make_run(tmp_path, mismatches=7, k3=1e-12, k=8)
    assert launch.report_run(run, expect_flip="nc-c")["status"] == "FAIL"


def test_no_gate_records_fails(tmp_path):
    run = make_run(tmp_path)
    (run / "gate" / "gate-rank0.jsonl").unlink()
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("no gate records" in p for p in v["problems"])


def test_contracts_must_agree(tmp_path):
    run = make_run(tmp_path)
    (run / "readback" / "marker-trainer-h-1.json").write_text(json.dumps(_marker("trainer", "rl_engine.t", contract="c2")))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("contract ids differ" in p for p in v["problems"])


def test_gated_env_sets_gen2_both_sides_and_controls():
    e = menv.gated_env(gate_dir="/g", readback_dir="/r", base={})
    assert e["RL_KERNEL_MUSE_OVERLAY"] == "1" and e["RL_KERNEL_MUSE_GEN2"] == "1"
    assert e["CUBLASLT_WORKSPACE_SIZE"] == "1" and e["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    assert e["TORCH_DIST_USE_NCCL2"] == "0"  # stock NCCL on the trainer, as SGLang pins it
    assert menv.gated_env(gate_dir="/g", readback_dir="/r", control="nc-a", base={})["RL_KERNEL_MUSE_SKIP_ADAPTER_SYNC"] == "1"
    assert menv.gated_env(gate_dir="/g", readback_dir="/r", control="nc-b", base={})["RL_KERNEL_MUSE_SGLANG_MODE"] == "passthrough"
    c = menv.gated_env(gate_dir="/g", readback_dir="/r", control="nc-c", selftest=4, base={})
    assert c["RL_KERNEL_MUSE_GATE_SELFTEST"] == "4" and c["RL_KERNEL_MUSE_GATE_MODE"] == "observe"
    with pytest.raises(menv.StrictEnvError):
        menv.gated_env(gate_dir="/g", readback_dir="/r", control="nc-d", base={})
    with pytest.raises(menv.StrictEnvError, match="pinned"):
        menv.gated_env(gate_dir="/g", readback_dir="/r", base={"RL_KERNEL_MUSE_ALLOW_UNPINNED": "1"})


def test_unknown_muse_env_refused():
    with pytest.raises(menv.StrictEnvError, match="unknown"):
        menv.check_known({"RL_KERNEL_MUSE_TYPO": "1"})


def test_recipe_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match=r"TP>1 not yet qualified \(milestone TP-F\)"):
        recipe.load_config(None, {"tp": 2})
    bad = tmp_path / "c.yaml"
    bad.write_text("topology: disagg\nmystery: 1\n")
    with pytest.raises(recipe.RecipeError, match="unknown keys"):
        recipe.load_config(str(bad))
    with pytest.raises(recipe.RecipeError, match="target"):
        recipe.load_config(None, {"lora_targets": ["*.self_attn.gate_proj"]})
    with pytest.raises(recipe.RecipeError, match="131072"):
        recipe.load_config(None, {"sglang_context_length": 262144})


def test_recipe_argv_one_update_per_step_and_gate():
    argv = recipe.miles_argv(recipe.load_config(None), model="m", data="d", reward_fn="r.f", steps=3, out="/o")
    s = " ".join(argv)
    assert "--global-batch-size 64" in s and "--num-steps-per-rollout 1" in s
    assert "--custom-tis-function-path rl_engine.integrations.orchestrators.miles.gate.exact_gate" in s
    assert "--titan-model-name rlk_muse_glimmer" in s and "--update-weight-transfer-mode broadcast" in s


def test_launcher_unknown_flag_and_control_refused():
    with pytest.raises(SystemExit):
        launch.main(["run", "--model", "m", "--data", "d", "--reward-fn", "r", "--steps", "1", "--out", "o", "--tp", "2"])
    with pytest.raises(SystemExit):
        launch.main(["run", "--model", "m", "--data", "d", "--reward-fn", "r", "--steps", "1", "--out", "o",
                     "--control", "nc-x"])
