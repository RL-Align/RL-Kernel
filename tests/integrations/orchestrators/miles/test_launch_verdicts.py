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


def _dump(run, call, train, rollout, rank=0):
    import torch

    d = run / "dump" / "policy_loss_debug"
    d.mkdir(parents=True, exist_ok=True)
    samples = [dict(old_log_probs=torch.tensor(t), rollout_log_probs=torch.tensor(r),
                    local_loss_mask=torch.ones(len(t))) for t, r in zip(train, rollout)]
    torch.save(dict(rank=rank, call=call, samples=samples), d / f"rank_{rank}_call_{call}.pt")


def _gen2_snapshot(**over):
    from rl_engine.integrations.common import muse_strict

    snap = {k: {"kernel_id": v, "execution_count": 64} for k, v in muse_strict.GEN2_BACKWARD_KERNELS.items()}
    snap.update(over)
    return snap


def _wid(step, rank, *, opt=1, fwd=64, lora_prev=None):
    base = f"ck:{rank:064x}"
    lora = f"{step:064x}"
    d = {e: [base] for e in ("fwd_nograd", "fwd", "bwd", "opt_pre")}
    ld = {e: [lora] for e in ("fwd_nograd", "fwd", "bwd", "opt_pre")}
    d["opt_post"], ld["opt_post"] = [base], [f"{step + 1:064x}"]
    return dict(step=step, rank=rank, mode=["checksum", "sha256"],
                n=dict(fwd_nograd=fwd, fwd=fwd, bwd=fwd, opt_pre=opt, opt_post=opt), digests=d, lora_digests=ld,
                prev_post=[base, lora] if step > 1 else None, optimizer_step=step, optimizer_state_step=step)


def make_run(tmp: Path, *, steps=2, mismatches=0, k3=0.0, abs_diff=0.0, ppo_kl=0.0, grad=0.5, rollout_native=False,
             k=0, installs=None, exports=None, drop_step=False, gen2=True, marker_gen2=None, trainer_digest=None,
             fallback_free=True, short_series=False, ack=None, bwd_snapshot=None, weight_guard=None,
             views='{"checked": 51, "mismatched": [], "padding": {"rows": 704, "nonzero": 0}}',
             dp=1, engines=1, export_ranks=(0,), verify_env=True, wid=True):
    """A synthetic run dir; ``dp`` trainer ranks (FSDP2) and ``engines`` SGLang TP1 engines (plan item 23)."""
    (tmp / "gate").mkdir(parents=True)
    if views is not None:
        (tmp / "train.log").write_text(f"x [pid] RLK sglang-strict: weight views vs checkpoint: {views}\n")
    (tmp / "readback").mkdir()
    (tmp / "ci").mkdir()
    cfg = dict(recipe.DEFAULTS, trainer_gpus=dp, rollout_gpus=engines)
    env = {menv.SGLANG_VERIFY_WEIGHTS: "/m"} if verify_env else {}
    (tmp / "run.json").write_text(json.dumps(dict(steps=steps, train_wall_s=10.0 * steps, gen2=gen2, config=cfg,
                                                  layout=recipe.layout(cfg), environment=env,
                                                  stage=dict(layers=LAYERS, variant="1.0"))))
    exports = exports if exports is not None else [SHA] * steps
    for rank in range(dp):
        with open(tmp / "gate" / f"gate-rank{rank}.jsonl", "w") as fh:
            for rid in range(steps - (1 if drop_step else 0)):
                pos = list(range(k))
                a = ack if ack is not None else True
                fh.write(json.dumps(dict(rank=rank, microbatch=rid, rollout_id=rid, tokens=3, response_tokens=3,
                                         mismatches=mismatches, nonfinite=0, k3_sum=k3, adapter_sha256=SHA,
                                         selftest_k=k, selftest_positions=pos, adapter_ack=a)) + "\n")
                _dump(tmp, rid, [[-1.0, -2.0, -3.0]], [[-1.0, -2.0, -3.0]], rank=rank)
    gen2_m = marker_gen2 if marker_gen2 is not None else (GEN2_ENV if gen2 else {k_: None for k_ in GEN2_ENV})
    for rank in range(dp):
        name = "marker-trainer-h-1.json" if rank == 0 else f"marker-trainer-h-{rank + 1}.json"
        (tmp / "readback" / name).write_text(json.dumps(_marker("trainer", "rl_engine.t", gen2=gen2_m)))
    rmod = "sglang.srt.models.muse_glimmer" if rollout_native else "rl_engine.integrations.engines.rollout.sglang.models.muse_glimmer"
    head = dict(model_module=rmod, model_class="M", contract=CONTRACT, strict_marker=not rollout_native, tp_rank=0,
                tp_world=1, variant=_variant(), tree="t1", gen2=gen2_m)
    for e in range(engines):
        lines = [dict(head, kind="forward", **{**_evidence("rollout", -1, None), "weight_version": None})]  # health check
        for i, inst in enumerate(installs if installs is not None else [dict(slot_sha256=SHA, streamed_sha256=SHA)] * steps):
            lines.append(dict(kind="lora_install", weight_version=i + 1, rank=32, alpha=64.0, **inst))
            if not rollout_native:
                lines.append(dict(head, kind="forward", fixed_leaf_calls=0,
                                  **_evidence("rollout", i, inst["slot_sha256"], mode="decode")))
        name = "sglang-gpu1-9.jsonl" if e == 0 else f"sglang-gpu{dp + e}-{100 + e}.jsonl"
        with open(tmp / "readback" / name, "w") as fh:
            for line in lines:
                fh.write(json.dumps(line) + "\n")
    for rank in export_ranks:
        with open(tmp / "readback" / f"adapter-trainer-rank{rank}.jsonl", "w") as fh:
            for i, e in enumerate(exports):
                fh.write(json.dumps(dict(export_index=i, rollout_id=i - 1, sha256=e, rank=rank)) + "\n")
    for rank in range(dp):
        with open(tmp / "readback" / f"trainer-rank{rank}-{7 + rank}.jsonl", "w") as fh:
            for rid in range(steps):
                rec = _evidence("trainer", rid, trainer_digest or exports[min(rid, len(exports) - 1)], fallback_free=fallback_free)
                fh.write(json.dumps(dict(t=0, forward=rid, rollout_id=rid, fixed_leaf_calls=0, record=rec)) + "\n")
        guard = weight_guard if weight_guard is not None else dict(layers=LAYERS, grad_forwards=64 // dp, armed=LAYERS * 64 // dp,
                                                                   checked=LAYERS * 64 // dp, skipped=0, ok=True)
        with open(tmp / "readback" / f"trainer-bwd-rank{rank}.jsonl", "w") as fh:
            for rid in range(steps):
                fh.write(json.dumps(dict(rollout_id=rid, rank=rank, snapshot=bwd_snapshot or _gen2_snapshot(),
                                         weight_guard=guard)) + "\n")
        if wid:
            (tmp / "weight_identity").mkdir(exist_ok=True)
            with open(tmp / "weight_identity" / f"rank{rank}.jsonl", "w") as fh:
                for step in range(1, steps + 1):
                    fh.write(json.dumps(_wid(step, rank, fwd=64 // dp)) + "\n")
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
    snap = _gen2_snapshot(muse_gen2_seg8={"kernel_id": "muse_glimmer.cuda.fixed_leaf_tree", "execution_count": 3})
    v = launch.report_run(make_run(tmp_path, bwd_snapshot=snap))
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


# ----------------------------------------------------------------------------- 8x layout (plan item 23)
CFG_8X = Path(__file__).resolve().parents[4] / "configs/integrations/orchestrators/miles/muse_glimmer_8x_disagg.yaml"


def test_8x_config_layout():
    lay = recipe.layout(recipe.load_config(str(CFG_8X)))
    assert lay == dict(topology="disagg", total_gpus=8, trainer_gpus=[0, 1, 2, 3], engine_gpus=[4, 5, 6, 7],
                       engines=4, engine_tp=1, trainer_dp=4, trainer_tp=1, global_batch=64, samples_per_dp_rank=16,
                       microbatches_per_dp_rank=16, optimizer_updates_per_rollout_step=1)
    m2 = recipe.layout(recipe.load_config(None))
    assert (m2["total_gpus"], m2["engines"], m2["trainer_dp"], m2["engine_gpus"]) == (2, 1, 1, [1])


@pytest.mark.parametrize("over,match", [
    ({"trainer_gpus": 4, "rollout_gpus": 5}, "9 GPUs > 8"),
    ({"trainer_gpus": 3}, "does not split evenly over DP 3"),
    ({"trainer_gpus": 4, "micro_batch_size": 32}, "DP 4 x micro batch 32"),
    ({"rollout_gpus": 0}, "positive int"),
    ({"topology": "colocate", "trainer_gpus": 2, "rollout_gpus": 1}, "colocate shares"),
])
def test_layout_fails_closed(over, match):
    with pytest.raises(recipe.RecipeError, match=match):
        recipe.load_config(None, over)
    with pytest.raises(RuntimeError, match=r"TP>1 not yet qualified \(milestone TP-F\)"):
        recipe.load_config(str(CFG_8X), {"tp": 2})


GOLDEN_8X_TAIL = [
    "--tensor-model-parallel-size", "1", "--pipeline-model-parallel-size", "1", "--context-parallel-size", "1",
    "--micro-batch-size", "1", "--log-probs-backend", "torch", "--update-weight-buffer-size", "536870912",
    "--actor-num-nodes", "1", "--actor-num-gpus-per-node", "4", "--rollout-num-gpus-per-engine", "1",
]


def test_8x_plan_golden_argv(tmp_path):
    reward = tmp_path / "reward_fn.py"
    reward.write_text("def f(*a):\n    return 0.0\n")
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n")
    ns = launch._parser().parse_args(["plan", "--config", str(CFG_8X), "--model", "m", "--data", str(data),
                                      "--reward-fn", f"{reward}:f", "--steps", "20", "--out", str(tmp_path / "o")])
    p = launch.plan(ns)
    argv = p["argv"]
    assert p["gpus"] == 8 and p["layout"]["engines"] == 4 and p["layout"]["trainer_dp"] == 4
    i = argv.index("--tensor-model-parallel-size")
    assert argv[i:i + len(GOLDEN_8X_TAIL)] == GOLDEN_8X_TAIL
    s = " ".join(argv)
    for flag in ("--rollout-num-gpus 4", "--update-weight-transfer-mode broadcast", "--global-batch-size 64",
                 "--rollout-batch-size 8", "--n-samples-per-prompt 8", "--num-steps-per-rollout 1",
                 "--update-weights-interval 1", "--seq-length 16384", "--sglang-context-length 16384",
                 "--sglang-mem-fraction-static 0.85", "--titan-model-name rlk_muse_glimmer", "--num-rollout 20",
                 "--custom-tis-function-path rl_engine.integrations.orchestrators.miles.gate.exact_gate"):
        assert flag in s, flag
    assert "--colocate" not in argv
    env = json.loads(argv[argv.index("--train-env-vars") + 1])
    assert env["RL_KERNEL_MUSE_GEN2"] == "1" and env["RL_KERNEL_MUSE_OVERLAY"] == "1"
    assert env[menv.SGLANG_VERIFY_WEIGHTS] == str(Path("m").resolve())


def test_launch_refuses_too_few_gpus():
    lay = recipe.layout(recipe.load_config(str(CFG_8X)))
    with pytest.raises(launch.LaunchError, match="needs 8 GPUs"):
        launch._check_gpus(lay, {"CUDA_VISIBLE_DEVICES": "0,1"})
    assert launch._check_gpus(lay, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}) == 8


def test_no_verify_weights_is_refused_on_a_gated_run(tmp_path):
    """FIX_REVIEW M-1: the flag never reaches a gated verdict; a record without the switch fails."""
    common = ["--model", "m", "--data", "d", "--reward-fn", "r.py:f", "--steps", "1", "--out", str(tmp_path)]
    with pytest.raises(launch.LaunchError, match="no-verify-weights is refused"):
        launch.plan(launch._parser().parse_args(["run", *common, "--no-verify-weights"]))
    v = launch.report_run(make_run(tmp_path / "r", verify_env=False))
    assert v["status"] == "FAIL" and any("SGLANG_VERIFY_WEIGHTS" in p for p in v["problems"]), v["problems"]


def test_8x_clean_run_passes(tmp_path):
    v = launch.report_run(make_run(tmp_path, dp=4, engines=4, export_ranks=(0, 1, 2, 3)))
    assert v["status"] == "PASS", v["problems"]
    assert v["layout"]["engines"] == 4 and len(v["adapters"]["installs"]) == 4
    assert v["one_update"]["steps"][0]["opt"] == {0: 1, 1: 1, 2: 1, 3: 1}
    assert launch.report_run(make_run(tmp_path / "r0", dp=4, engines=4))["status"] == "PASS"  # rank 0 exports only


def _drop(path):
    path.unlink()
    return path


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: _drop(r / "readback" / "sglang-gpu7-103.jsonl"), "for 4 engines"),
    (lambda r: _drop(r / "gate" / "gate-rank2.jsonl"), "expected every DP rank"),
    (lambda r: _drop(r / "readback" / "marker-trainer-h-3.json"), "3 trainer markers for trainer DP 4"),
    (lambda r: _drop(r / "readback" / "trainer-bwd-rank1.jsonl"), "one per DP rank"),
    (lambda r: _drop(r / "weight_identity" / "rank3.jsonl"), "weight identity missing"),
])
def test_8x_missing_rank_or_engine_fails(tmp_path, mutate, needle):
    run = make_run(tmp_path, dp=4, engines=4)
    mutate(run)
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any(needle in p for p in v["problems"]), v["problems"]


def test_8x_engine_without_forwards_or_installs_fails(tmp_path):
    run = make_run(tmp_path, dp=4, engines=4)
    f = run / "readback" / "sglang-gpu6-102.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("kind") != "forward" or r.get("adapter_sha256") is None))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("without an adapter forward" in p for p in v["problems"]), v["problems"]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows[:1]))
    v = launch.report_run(run)
    assert any("sglang-gpu6-102.jsonl: 0 installs" in p for p in v["problems"]), v["problems"]


def test_8x_engine_install_digest_and_export_rank_disagreement_fail(tmp_path):
    run = make_run(tmp_path / "a", dp=4, engines=4)
    f = run / "readback" / "sglang-gpu5-101.jsonl"
    f.write_text(f.read_text().replace(f'"streamed_sha256": "{SHA}"', f'"streamed_sha256": "{SHA2}"', 1))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("sglang-gpu5-101.jsonl: install 0" in p for p in v["problems"]), v["problems"]
    run = make_run(tmp_path / "b", dp=4, engines=4, export_ranks=(0, 2))
    f = run / "readback" / "adapter-trainer-rank2.jsonl"
    f.write_text(f.read_text().replace(SHA, SHA2, 1))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("rank 2 exported a different" in p for p in v["problems"]), v["problems"]
    v = launch.report_run(make_run(tmp_path / "c", dp=2, engines=4, export_ranks=(0, 3)))
    assert v["status"] == "FAIL" and any("only ranks 0..1" in p for p in v["problems"]), v["problems"]


def test_8x_two_optimizer_steps_or_short_batch_fails(tmp_path):
    run = make_run(tmp_path, dp=4, engines=4)
    f = run / "weight_identity" / "rank1.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["n"]["opt_pre"] = 2
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("optimizer steps per rank" in p for p in v["problems"]), v["problems"]
    run = make_run(tmp_path / "b", dp=4, engines=4)
    f = run / "weight_identity" / "rank0.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for r in rows:
        r["n"].update(fwd=8, bwd=8, fwd_nograd=8)
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    v = launch.report_run(run)
    assert v["status"] == "FAIL" and any("expected 64 microbatches over 4 ranks" in p for p in v["problems"]), v["problems"]


@pytest.mark.parametrize("snap,needle", [
    ({"fused_post_norm_residual_pre_norm": {"kernel_id": "rl_engine._C.fused_add_norm_backward+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32",
                                            "execution_count": 9}}, "muse_gen2_seg8: no record"),
    ("extra", "not a gated gen-2 backward kind"),
    ("zero", "execution_count 0"),
])
def test_gen2_backward_is_a_positive_list(tmp_path, snap, needle):
    """FIX_REVIEW m-2: an unrecorded / unknown backward no longer passes by the absence of fixed_leaf."""
    if snap == "extra":
        snap = _gen2_snapshot(other={"kernel_id": "torch.native", "execution_count": 1})
    elif snap == "zero":
        snap = _gen2_snapshot(muse_gen2_seg8={"kernel_id": "rlkernel.det_gemm.cublaslt_nosplitk.v1", "execution_count": 0})
    v = launch.report_run(make_run(tmp_path, bwd_snapshot=snap))
    assert v["status"] == "FAIL" and any(needle in p for p in v["problems"]), v["problems"]


def test_weight_guard_report_required(tmp_path):
    """FIX_REVIEW m-1: a step whose item-27 guard skipped a layer (or has no report) fails."""
    bad = dict(layers=LAYERS, grad_forwards=64, armed=LAYERS * 64 - 1, checked=LAYERS * 64 - 1, skipped=1, ok=False)
    v = launch.report_run(make_run(tmp_path / "a", weight_guard=bad))
    assert v["status"] == "FAIL" and any("weight guard not ok" in p for p in v["problems"]), v["problems"]
    run = make_run(tmp_path / "b")
    f = run / "readback" / "trainer-bwd-rank0.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    f.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "weight_guard"}) + "\n" for r in rows))
    assert launch.report_run(run)["status"] == "FAIL"


def test_8x_recipe_argv_equals_the_golden_file():
    """golden_8x_argv.json = the 8x train.py argv (contract_miles.py parses the same argv with the real Miles
    95d7d277 parser). A change to the recipe or the 8x config must update both on purpose."""
    golden = json.loads((Path(__file__).with_name("golden_8x_argv.json")).read_text())
    argv = recipe.miles_argv(recipe.load_config(str(CFG_8X)), model="<MODEL>", data="<DATA>",
                             reward_fn="reward_fn.miles_reward", steps=20, out="<OUT>")
    assert argv == golden
