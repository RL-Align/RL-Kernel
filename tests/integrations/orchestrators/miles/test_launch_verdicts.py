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
BASE = "d" * 64
GEN2_IDS = [f"muse_glimmer.gen2.{op}[k@abcdef012]" for op in ("seg8", "qkvg", "gateup", "resf1", "lora")]
OV_IDS = [f"muse_overlay.{op}[v1]" for op in ("gated_attn", "lmhead_logp", "res_f1")]
IDS = sorted(["muse_glimmer.l1[cuda]", "muse_glimmer.lora.p1", *GEN2_IDS, *OV_IDS])
CONTRACT = "+".join(IDS)
GEN2_ENV = {"RL_KERNEL_MUSE_OVERLAY": "1", "RL_KERNEL_MUSE_GEN2": "1", "RL_KERNEL_MUSE_GEN2_OPS": None,
            "RL_KERNEL_MUSE_OVERLAY_OPS": None}
LAYERS = 4


def _variant():
    from rl_engine.models.muse_glimmer.workload import get_variant

    return get_variant("1.0").name


def _marker(side, module, strict=True, contract=CONTRACT, gen2=None):
    return dict(schema=MARKER_SCHEMA, side=side, engine="x", module=module, cls="M", strict=strict,
                contract=contract, tree="t1", variant=_variant(), tp_rank=0, tp_world=1,
                gen2=GEN2_ENV if gen2 is None else gen2)


def _evidence(side, step, adapter, mode="score", layers=LAYERS, fallback_free=True):
    return dict(schema="rlk.muse.forward_evidence.v1", side=side, engine="x", mode=mode, variant=_variant(),
                rows=3, layers=layers, fallback_free=fallback_free, kernel_ids=IDS, adapter_sha256=adapter,
                weight_version=step + 1, base_sha256=BASE, tp_rank=0, tp_world=1)


def _dump(run, call, train, rollout):
    import torch

    d = run / "dump" / "policy_loss_debug"
    d.mkdir(parents=True, exist_ok=True)
    samples = [dict(old_log_probs=torch.tensor(t), rollout_log_probs=torch.tensor(r),
                    local_loss_mask=torch.ones(len(t))) for t, r in zip(train, rollout)]
    torch.save(dict(rank=0, call=call, samples=samples), d / f"rank_0_call_{call}.pt")


def make_run(tmp: Path, *, steps=2, mismatches=0, k3=0.0, abs_diff=0.0, ppo_kl=0.0, grad=0.5, rollout_native=False,
             k=0, installs=None, exports=None, drop_step=False, gen2=True, marker_gen2=None, trainer_digest=None,
             fallback_free=True, short_series=False, ack=None, bwd_kernel="rlkernel.det_gemm.cublaslt_nosplitk.v1",
             views='{"checked": 51, "mismatched": [], "padding": {"rows": 704, "nonzero": 0}}'):
    (tmp / "gate").mkdir(parents=True)
    if views is not None:
        (tmp / "train.log").write_text(f"x [pid] RLK sglang-strict: weight views vs checkpoint: {views}\n")
    (tmp / "readback").mkdir()
    (tmp / "ci").mkdir()
    (tmp / "run.json").write_text(json.dumps(dict(steps=steps, train_wall_s=10.0 * steps, gen2=gen2,
                                                  stage=dict(layers=LAYERS, variant="1.0"))))
    exports = exports if exports is not None else [SHA] * steps
    with open(tmp / "gate" / "gate-rank0.jsonl", "w") as fh:
        for rid in range(steps - (1 if drop_step else 0)):
            pos = list(range(k))
            a = ack if ack is not None else True
            fh.write(json.dumps(dict(rank=0, microbatch=rid, rollout_id=rid, tokens=3, response_tokens=3, mismatches=mismatches, nonfinite=0,
                                     k3_sum=k3, adapter_sha256=SHA, selftest_k=k, selftest_positions=pos,
                                     adapter_ack=a)) + "\n")
            _dump(tmp, rid, [[-1.0, -2.0, -3.0]], [[-1.0, -2.0, -3.0]])
    gen2_m = marker_gen2 if marker_gen2 is not None else (GEN2_ENV if gen2 else {k_: None for k_ in GEN2_ENV})
    (tmp / "readback" / "marker-trainer-h-1.json").write_text(json.dumps(_marker("trainer", "rl_engine.t", gen2=gen2_m)))
    rmod = "sglang.srt.models.muse_glimmer" if rollout_native else "rl_engine.integrations.engines.rollout.sglang.models.muse_glimmer"
    head = dict(model_module=rmod, model_class="M", contract=CONTRACT, strict_marker=not rollout_native, tp_rank=0,
                tp_world=1, variant=_variant(), tree="t1", gen2=gen2_m)
    lines = [dict(head, kind="forward", **{**_evidence("rollout", -1, None), "weight_version": None})]  # health check
    for i, inst in enumerate(installs if installs is not None else [dict(slot_sha256=SHA, streamed_sha256=SHA)] * steps):
        lines.append(dict(kind="lora_install", weight_version=i + 1, rank=32, alpha=64.0, **inst))
        if not rollout_native:
            lines.append(dict(head, kind="forward", fixed_leaf_calls=0,
                              **_evidence("rollout", i, inst["slot_sha256"], mode="decode")))
    with open(tmp / "readback" / "sglang-gpu1-9.jsonl", "w") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")
    with open(tmp / "readback" / "adapter-trainer-rank0.jsonl", "w") as fh:
        for i, e in enumerate(exports):
            fh.write(json.dumps(dict(export_index=i, rollout_id=i - 1, sha256=e, rank=0)) + "\n")
    with open(tmp / "readback" / "trainer-rank0-7.jsonl", "w") as fh:
        for rid in range(steps):
            rec = _evidence("trainer", rid, trainer_digest or exports[min(rid, len(exports) - 1)], fallback_free=fallback_free)
            fh.write(json.dumps(dict(t=0, forward=rid, rollout_id=rid, fixed_leaf_calls=0, record=rec)) + "\n")
    with open(tmp / "readback" / "trainer-bwd-rank0.jsonl", "w") as fh:
        for rid in range(steps):
            fh.write(json.dumps(dict(rollout_id=rid, rank=0, snapshot={"dx": {"kernel_id": bwd_kernel}})) + "\n")
    n = steps - 1 if short_series else steps
    with open(tmp / "ci" / "x.jsonl", "w") as fh:
        for key, v in (("train/train_rollout_logprob_abs_diff", abs_diff), ("train/train_rollout_kl", 0.0),
                       ("train/ppo_kl", ppo_kl), ("train/grad_norm", grad)):
            fh.write(json.dumps(dict(metric=key, series=[[i, v] for i in range(n)])) + "\n")
    return tmp


def test_clean_run_passes(tmp_path):
    v = launch.report_run(make_run(tmp_path))
    assert v["status"] == "PASS", v["problems"]
    assert (tmp_path / "bundle_gate.rc").read_text() == "0\n"
    assert v["wall_per_step_s"] == 10.0 and v["miles"]["nonzero_grad_steps"] == 2


def test_no_gen2_is_dev_pass_rc1(tmp_path):
    v = launch.report_run(make_run(tmp_path, gen2=False))
    assert v["status"] == "DEV-PASS", v["problems"]
    assert (tmp_path / "bundle_gate.rc").read_text() == "1\n"


def test_gen2_asked_but_markers_lack_it_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, marker_gen2={k: None for k in GEN2_ENV}))
    assert v["status"] == "FAIL" and any("markers do not show it" in p for p in v["problems"])


def test_missing_step_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, drop_step=True))
    assert v["status"] == "FAIL" and any("rollout steps" in p for p in v["problems"])


def test_mismatch_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, mismatches=3, k3=1e-9))
    assert v["status"] == "FAIL" and v["mismatches"] == 6


@pytest.mark.parametrize("over,needle", [
    (dict(abs_diff=1e-7), "train_rollout_logprob_abs_diff"),
    (dict(ppo_kl=1e-9), "ppo_kl"),
    (dict(grad=0.0), "grad_norm > 0"),
    (dict(grad=float("nan")), "non-finite"),
    (dict(short_series=True), "values for 2 steps"),
])
def test_miles_metrics_fail(tmp_path, over, needle):
    v = launch.report_run(make_run(tmp_path, **over))
    assert v["status"] == "FAIL" and any(needle in p for p in v["problems"]), v["problems"]


def test_missing_markers_fail(tmp_path):
    run = make_run(tmp_path)
    (run / "readback" / "marker-trainer-h-1.json").unlink()
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("no trainer marker" in p for p in v["problems"])


def test_adapter_ack_mismatch_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, exports=[SHA, SHA2]))
    assert v["status"] == "FAIL" and any("trainer export" in p for p in v["problems"])


def test_missing_exports_fail(tmp_path):
    v = launch.report_run(make_run(tmp_path, exports=[SHA]))
    assert v["status"] == "FAIL" and any("1 exports for 2" in p for p in v["problems"]), v["problems"]


def test_stale_trainer_digest_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, trainer_digest=SHA2))
    assert v["status"] == "FAIL" and any("readback" in p for p in v["problems"]), v["problems"]


def test_fallback_in_trainer_evidence_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, fallback_free=False))
    assert v["status"] == "FAIL" and any("readback" in p for p in v["problems"]), v["problems"]


def test_gen1_backward_under_gen2_fails(tmp_path):
    v = launch.report_run(make_run(tmp_path, bwd_kernel="muse_glimmer.cuda.fixed_leaf_tree"))
    assert v["status"] == "FAIL" and any("fixed_leaf" in p for p in v["problems"]), v["problems"]


def _nc_a(tmp_path, **over):
    # the first push is installed, later pushes are skipped: slots keep the initial adapter
    installs = [dict(slot_sha256=SHA, streamed_sha256=SHA), dict(slot_sha256=SHA, streamed_sha256=SHA2),
                dict(slot_sha256=SHA, streamed_sha256=SHA2)]
    return make_run(tmp_path, steps=3, mismatches=0, installs=installs, exports=[SHA, SHA2, SHA2], **over)


def test_nc_a_flips(tmp_path):
    run = _nc_a(tmp_path)
    for f in (run / "gate").glob("*.jsonl"):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        for r in rows:
            if r["rollout_id"] >= 1:
                r.update(mismatches=5, k3_sum=1e-6, adapter_ack=False)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    v = launch.report_run(run, expect_flip="nc-a")
    assert v["status"] == "PASS-AS-CONTROL", (v["control_signature"], v["problems"])


def test_crashed_nc_a_is_not_a_flip(tmp_path):
    run = _nc_a(tmp_path)
    v = launch.report_run(run, expect_flip="nc-a", train_rc=1)
    assert v["status"] == "FAIL" and any("incomplete" in m for m in v["control_signature"])


def test_nc_b_flips(tmp_path):
    run = make_run(tmp_path, mismatches=5, k3=1e-6, rollout_native=True, installs=[])
    v = launch.report_run(run, expect_flip="nc-b", passthrough=True)
    assert v["status"] == "PASS-AS-CONTROL", (v["control_signature"], v["problems"])


def test_nc_c_flips_exactly_k(tmp_path):
    run = make_run(tmp_path, mismatches=8, k3=1e-12, k=8)
    v = launch.report_run(run, expect_flip="nc-c")
    assert v["status"] == "PASS-AS-CONTROL", (v["control_signature"], v["problems"])


def test_nc_c_zero_k3_is_not_a_flip(tmp_path):
    run = make_run(tmp_path, mismatches=8, k3=0.0, k=8)
    assert launch.report_run(run, expect_flip="nc-c")["status"] == "FAIL"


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


def test_inherited_switches_checked_not_stripped():
    planned = menv.gated_env(gate_dir="/g", readback_dir="/r", base={})
    with pytest.raises(menv.StrictEnvError):
        menv.check_inherited({"RL_KERNEL_MUSE_TYPO": "1"}, planned)
    with pytest.raises(menv.StrictEnvError):
        menv.check_inherited({"RL_KERNEL_MUSE_GEN2": "0"}, planned)
    assert menv.check_inherited({"RL_KERNEL_MUSE_GEN2": "1"}, planned) == {}


def test_gated_env_refuses_op_subsets():
    for name in ("RL_KERNEL_MUSE_GEN2_OPS", "RL_KERNEL_MUSE_OVERLAY_OPS"):
        with pytest.raises(menv.StrictEnvError, match="every gen-2"):
            menv.gated_env(gate_dir="/g", readback_dir="/r", base={name: "seg8"})


def test_launcher_refuses_colocate_save_and_m2_mismatch(tmp_path):
    common = ["--model", "m", "--data", "d", "--reward-fn", "r.py:f", "--steps", "1", "--out", str(tmp_path)]
    with pytest.raises(launch.LaunchError, match="colocate"):
        launch.plan(launch._parser().parse_args(["run", *common, "--override", '{"topology": "colocate"}']))
    with pytest.raises(launch.LaunchError, match="lora/arguments.py"):
        launch.plan(launch._parser().parse_args(["run", *common, "--save", "/x"]))
    with pytest.raises(launch.LaunchError, match="rollout-batch-size"):
        launch.plan(launch._parser().parse_args(["run", *common, "--rollout-batch-size", "3"]))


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


def test_full_checkpoint_stage_names_variant_and_layers(tmp_path):
    """M3-lite: a full checkpoint (tokenizer present, not staged) carries variant + layer count, so the
    verdict's per-layer readback and marker-variant checks run (no 'unknown layer count')."""
    from pathlib import Path

    from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch

    for key, path in launch.SOURCES.items():
        if not (Path(path) / "config.json").is_file():
            pytest.skip(f"{path} not on this host")
        staged, info = launch.stage_model(str(path), tmp_path)
        assert staged == Path(path).resolve() and info["staged"] is False
        assert info["variant"] == key and info["layers"] == 52
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "tokenizer.json").write_text("{}")
    (bad / "config.json").write_text('{"num_hidden_layers": 52}')
    with pytest.raises(Exception, match="not a registered"):
        launch.stage_model(str(bad), tmp_path)


@pytest.mark.parametrize("views", [None, '{"checked": 0, "mismatched": []}',
                                   '{"checked": 51, "mismatched": ["model.layers.0.mlp.down_proj.weight"]}',
                                   '{"checked": 51, "mismatched": [], "padding": {"rows": 704, "nonzero": 3}}'])
def test_views_check_must_have_run_and_be_clean(tmp_path, views):
    """FIX_REVIEW M-1: --no-verify-weights (no report line) or a dirty report never gives PASS."""
    v = launch.report_run(make_run(tmp_path, views=views))
    assert v["status"] == "FAIL" and any("views-vs-checkpoint" in p for p in v["problems"]), v["problems"]


def test_report_subcommand_reads_train_rc(tmp_path, capsys):
    """FIX_REVIEW M-3: re-reporting a crashed run (run.json train_rc != 0) is FAIL; no train_rc -> FAIL."""
    run = make_run(tmp_path / "a")
    rj = json.loads((run / "run.json").read_text())
    assert launch.main(["report", "--out", str(run)]) == 1  # no train_rc recorded
    (run / "run.json").write_text(json.dumps({**rj, "train_rc": 0}))
    assert launch.main(["report", "--out", str(run)]) == 0
    (run / "run.json").write_text(json.dumps({**rj, "train_rc": -9}))
    assert launch.main(["report", "--out", str(run)]) == 1
    assert "train.py exited -9" in capsys.readouterr().out


@pytest.mark.parametrize("drop", ["steps", "stage"])
def test_missing_launch_record_fields_fail(tmp_path, drop):
    """FIX_REVIEW m-5: without run.json steps/variant the verdict cannot PASS."""
    run = make_run(tmp_path)
    rj = json.loads((run / "run.json").read_text())
    rj.pop(drop)
    (run / "run.json").write_text(json.dumps(rj))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("run.json" in p for p in v["problems"]), v["problems"]
