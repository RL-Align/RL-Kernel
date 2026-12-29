# SPDX-License-Identifier: Apache-2.0
"""INK-56 joint regression, CPU tier: the layers of the strict stack must agree with each other.

Each layer (strict model, Miles trainer binding, SGLang rollout binding, WS2 / ablations,
the pair gates) has its own tests. These tests pin what no single layer owns: the tables
and environment names every layer copies, the readback one layer writes and another reads,
the launch recipe of both arms, and the GPU tier's own gate list. They need no GPU and no
Miles or SGLang install.
"""

import importlib
import importlib.util
import json
import socket
from pathlib import Path

import pytest

from rl_engine.integrations.common import inkling2_strict_env as common
from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import env as sgl_env
from rl_engine.models.inkling2.strict import arith as strict_arith
from rl_engine.validation.models.inkling2 import joint_regression as jr

ROOT = Path(__file__).resolve().parents[3]
ARITHS = ("v1", "v2", "v3")


# ----- one contract, three copies -------------------------------------------------------------


def test_the_contract_tables_are_one_table():
    for module in (sgl_env, strict_arith):
        assert module.ARITH_BACKENDS == common.ARITH_BACKENDS, module.__name__
        assert module.DEFAULT_ARITH == common.DEFAULT_ARITH, module.__name__
    assert sgl_env.ARITH_LOGPROB == common.ARITH_LOGPROB
    assert tuple(common.ARITH_BACKENDS) == tuple(common.ARITH_LOGPROB) == ARITHS


def test_the_variable_names_are_one_namespace():
    names = {
        "STRICT": ("STRICT", sgl_env.STRICT, common.STRICT),
        "ARITH": ("ARITH", sgl_env.ARITH, common.ARITH, strict_arith.ARITH_ENV),
        "READBACK": (sgl_env.READBACK_DIR, common.READBACK_DIR),
        "GEMM": (sgl_env.GEMM_BACKEND, common.GEMM_BACKEND, strict_arith.GEMM_BACKEND_ENV),
        "ATTN": (
            sgl_env.ATTENTION_BACKEND,
            common.ATTENTION_BACKEND,
            strict_arith.ATTENTION_BACKEND_ENV,
        ),
        "MOE": (sgl_env.MOE_BACKEND, common.MOE_BACKEND, strict_arith.MOE_BACKEND_ENV),
    }
    for key, group in names.items():
        values = {v for v in group if v != key}
        assert len(values) == 1, (key, group)
        assert next(iter(values)).startswith(common.PREFIX)
    assert sgl_env.PREFIX == common.PREFIX == strict_arith.PREFIX


@pytest.mark.parametrize("arith", ARITHS)
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"RL_KERNEL_INKLING2_MOE_BACKEND": "reference"},
        {"RL_KERNEL_INKLING2_GEMM_BACKEND": "det", "RL_KERNEL_INKLING2_ATTENTION_BACKEND": "x"},
    ],
)
def test_trainer_rollout_and_model_read_the_same_backends(arith, extra):
    env = {common.ARITH: arith, **extra}
    expected = common.backend_names(env)
    assert sgl_env.backend_names(env) == expected
    assert strict_arith.backend_names(env)["gemm"] == expected["gemm"]
    assert strict_arith.backend_names(env)["overrides"] == expected["overrides"]
    assert bool(expected["overrides"]) == bool(
        extra
        and any(
            extra[k] != common.ARITH_BACKENDS[arith][op]
            for op, k in (
                ("gemm", common.GEMM_BACKEND),
                ("attention", common.ATTENTION_BACKEND),
                ("moe", common.MOE_BACKEND),
            )
            if k in extra
        )
    )


@pytest.mark.parametrize("bad", ["v0", "v4", "V2", "2"])
def test_every_layer_refuses_an_unknown_contract(bad):
    for fn in (common.backend_names, sgl_env.backend_names, strict_arith.backend_names):
        with pytest.raises(ValueError):
            fn({common.ARITH: bad})


@pytest.mark.parametrize("value", ["2", "true", "yes"])
def test_strict_switch_is_zero_or_one_everywhere(value):
    for fn in (common.strict_enabled, sgl_env.strict_enabled):
        with pytest.raises(ValueError):
            fn({common.STRICT: value})


def test_every_contract_backend_is_registered_in_the_strict_model():
    from rl_engine.models.inkling2.strict import attention, moe, ops

    for arith, names in common.ARITH_BACKENDS.items():
        attention.get_attention_backend(names["attention"])
        moe.get_moe_backend(names["moe"])
        if names["gemm"] not in ops._GEMM_BACKENDS:
            ops._register_tc()
        assert names["gemm"] in ops._GEMM_BACKENDS, (arith, names)


# ----- the readback one side writes and the report reads --------------------------------------


def _trainer_line(arith, t, **over):
    names = common.backend_names({common.ARITH: arith})
    line = {
        "t": t,
        "side": "trainer",
        "rank": 0,
        "forward": 1,
        "grad": True,
        "tokens": 8,
        "logical_visits": 48,
        "complete": True,
        "fallback_free": True,
        "fallbacks": [],
        "arith": arith,
        "backends": {k: names[k] for k in ("gemm", "attention", "moe", "logprob")},
        "ptxas": common.ptxas_record({}),
    }
    line.update(over)
    return line


def _sglang_lines(tmp_path, monkeypatch, arith, extra_env=None):
    from types import SimpleNamespace

    import torch

    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import recorder

    monkeypatch.setenv(sgl_env.ARITH, arith)
    monkeypatch.setenv(sgl_env.READBACK_DIR, str(tmp_path / "readback"))
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)
    seg = SimpleNamespace(row_start=0, row_end=2, prefix_len=0, seq_len=2)
    cache = SimpleNamespace(num_rows=2, is_decode=False, requests=[seg])
    out = SimpleNamespace(
        evidence={
            "fallback_free": True,
            "logical_visits": 48,
            "complete": True,
            "records": [{"fallback": None, "kernel": "k"}] * 48,
        },
        routes=torch.zeros(2, 48, 8, dtype=torch.int32),
    )
    fb = SimpleNamespace(rids=["r"], req_pool_indices=torch.tensor([0]))
    recorder.record_forward(fb, cache, out)


def test_sglang_readback_and_trainer_readback_agree_on_the_contract(tmp_path, monkeypatch):
    import time

    from rl_engine.validation.models.inkling2 import miles_run_report as rr

    t0 = time.time()
    _sglang_lines(tmp_path, monkeypatch, "v3")
    root = tmp_path / "readback"
    (root / "trainer-rank0.jsonl").write_text(json.dumps(_trainer_line("v3", time.time())) + "\n")
    lines = rr.read_readback(root)
    assert {x["side"] for x in lines} == {"sglang", "trainer"}
    got = rr.step_provenance(lines, [1], {1: t0 - 1}, {1: time.time() + 1})[1]
    assert got["fallback_free"] and got["logical_visits"] == 48
    assert got["contract_agrees"] and got["arith"] == ["v3"]
    assert got["readback_sides"] == ["sglang", "trainer"]


def test_a_trainer_on_another_contract_is_caught_by_the_report(tmp_path, monkeypatch):
    import time

    from rl_engine.validation.models.inkling2 import miles_run_report as rr

    t0 = time.time()
    _sglang_lines(tmp_path, monkeypatch, "v3")
    root = tmp_path / "readback"
    (root / "trainer-rank0.jsonl").write_text(json.dumps(_trainer_line("v2", time.time())) + "\n")
    got = rr.step_provenance(rr.read_readback(root), [1], {1: t0 - 1}, {1: time.time() + 1})[1]
    assert not got["contract_agrees"] and got["arith"] == ["v2", "v3"]


def test_a_backend_override_is_never_a_gate_run(tmp_path, monkeypatch):
    import time

    from rl_engine.validation.models.inkling2 import miles_run_report as rr

    t0 = time.time()
    _sglang_lines(tmp_path, monkeypatch, "v2", {sgl_env.MOE_BACKEND: "reference"})
    got = rr.step_provenance(
        rr.read_readback(tmp_path / "readback"), [1], {1: t0 - 1}, {1: time.time() + 1}
    )[1]
    assert not got["fallback_free"] and got["fallbacks"] == ["override:moe=reference"]


def test_a_step_without_readback_is_not_fallback_free():
    from rl_engine.validation.models.inkling2 import miles_run_report as rr

    got = rr.step_provenance([], [1], {1: 0.0}, {1: 1.0})[1]
    assert not got["fallback_free"] and got["logical_visits"] == 0 and not got["contract_agrees"]


# ----- both arms of the paired run ------------------------------------------------------------


def test_native_and_strict_arms_run_the_same_recipe(tmp_path):
    from rl_engine.integrations.orchestrators.miles import inkling2_recipe as recipe

    kw = dict(
        miles_root=tmp_path,
        model_dir=tmp_path,
        data_dir=tmp_path,
        output_dir=tmp_path / "o",
        platform="cuda",
        steps=1,
    )
    native = recipe.plan(mode="native", **kw)
    for arith in ARITHS:
        strict = recipe.plan(mode="strict", arith=arith, **kw)
        assert strict["argv"] == native["argv"] and strict["cwd"] == native["cwd"]
        diff = {k for k in strict["manifest"] if strict["manifest"][k] != native["manifest"][k]}
        assert diff == {"mode", "arith", "environment"}
        assert native["env"] == {}
        env = strict["env"]
        assert env[common.STRICT] == "1" and env[common.ARITH] == arith
        assert set(env) == {common.STRICT, common.ARITH, "PYTHONPATH", common.READBACK_DIR}
        assert str(common.BOOTSTRAP_DIR) in env["PYTHONPATH"].split(":")
    with pytest.raises(ValueError):
        recipe.plan(mode="strict", arith="v9", **kw)
    with pytest.raises(ValueError):  # strict is set by environment only on CUDA
        recipe.plan(mode="strict", qualified_entry=tmp_path / "x.py", **kw)
    assert len(recipe.MILES_REVISION) == 40


def test_bootstrap_lives_where_the_launch_env_says():
    assert (common.BOOTSTRAP_DIR / "sitecustomize.py").is_file()
    pkg = common.RL_KERNEL_ROOT / "rl_engine/integrations/engines/rollout/sglang/inkling2_strict"
    assert (pkg / "model.py").is_file() and sgl_env.PACKAGE.replace(".", "/") in str(pkg)


# ----- the pair gates (INK-66, INK-72) --------------------------------------------------------

_DIG = "a" * 64


def _e2e(mode, steps=1, mismatches=0, **row):
    ident = dict(
        platform="cuda",
        hardware="B200",
        gpu_count=8,
        checkpoint_sha256=_DIG,
        dataset_sha256=_DIG,
        recipe_sha256=_DIG,
        miles_revision="m",
        sglang_revision="s",
        precision="bf16-dequant",
        steps=steps,
        ep=8,
        rollout_tp=1,
    )
    rows = []
    for i in range(1, steps + 1):
        r = dict(
            step=i,
            replay_sha256=_DIG,
            selected_tokens=100,
            bit_mismatches=mismatches if mode == "strict" else 5,
            loss=1.0,
            reward=0.5,
            kl=0.0,
        )
        if mode == "strict":
            r.update(fallback_free=True, logical_visits=48)
        r.update(row)
        rows.append(r)
    return {**ident, "mode": mode, "capture_mode": "real-weight", "step_metrics": rows}


def _perf(mode, step_seconds):
    ident = {
        k: _e2e(mode)[k]
        for k in (
            "platform",
            "hardware",
            "gpu_count",
            "checkpoint_sha256",
            "recipe_sha256",
            "dataset_sha256",
            "miles_revision",
            "sglang_revision",
            "precision",
            "ep",
            "rollout_tp",
        )
    }
    ident.update(steps=2, warmup_steps=1, mode=mode, capture_mode="real-weight")
    ident["samples"] = [
        dict(
            generated_tokens=1000,
            step_seconds=step_seconds,
            prefill_ms=1.0,
            decode_ms=1.0,
            peak_memory_bytes=10,
        )
    ]
    return ident


def test_pair_gate_accepts_a_zero_mismatch_strict_arm():
    from rl_engine.validation.models.inkling2.e2e_acceptance import validate_pair

    out = validate_pair(_e2e("native"), _e2e("strict"), platform="cuda", steps=1)
    assert out["strict_zero_mismatch"] and out["counts"]["native"]["bit_mismatches"] == 5


@pytest.mark.parametrize(
    "bad",
    [dict(fallback_free=False), dict(logical_visits=47), dict(replay_sha256="x")],
)
def test_pair_gate_refuses_missing_strict_evidence(bad):
    from rl_engine.validation.models.inkling2.e2e_acceptance import validate_pair

    with pytest.raises(ValueError):
        validate_pair(_e2e("native"), _e2e("strict", **bad), platform="cuda", steps=1)


def test_pair_gate_reports_a_mismatch_instead_of_hiding_it():
    from rl_engine.validation.models.inkling2.e2e_acceptance import validate_pair

    out = validate_pair(_e2e("native"), _e2e("strict", mismatches=1), platform="cuda", steps=1)
    assert not out["strict_zero_mismatch"]


def test_performance_gate_matches_arms_and_reports_the_ratio():
    from rl_engine.validation.models.inkling2.performance import compare_performance

    out = compare_performance(_perf("native", 10.0), _perf("strict", 20.0))
    assert out["strict_over_native"]["tokens_per_second"] == pytest.approx(0.5)
    assert not out["throughput_target_met"]
    other = _perf("strict", 20.0)
    other["recipe_sha256"] = "b" * 64
    with pytest.raises(ValueError):
        compare_performance(_perf("native", 10.0), other)


# ----- the GPU tier's own gate list -----------------------------------------------------------


def test_gate_ids_are_unique_and_slots_fit_the_node():
    ids = [g.id for g in jr.GATES]
    assert len(ids) == len(set(ids))
    assert {g.slot for g in jr.GATES if g.slot >= 0} <= set(range(jr.SLOTS))
    assert {g.verdict for g in jr.GATES} <= set(jr.VERDICTS)


def test_every_layer_and_every_contract_is_covered_in_both_profiles():
    for profile in jr.PROFILES:
        gates = jr.gates_for(profile)
        assert {"strict-model", "miles-binding", "sglang-binding", "ablations"} <= {
            g.layer for g in gates
        }
        for layer in ("strict-model", "sglang-binding", "ablations"):
            assert {"v2", "v3"} <= {g.arith for g in gates if g.layer == layer}, (profile, layer)
    full_arith = {g.arith for g in jr.gates_for("full") if g.layer == "sglang-binding"}
    assert "v1" in full_arith
    assert {g.id for g in jr.gates_for("quick")} < {g.id for g in jr.gates_for("full")}


def test_sglang_gates_cover_the_documented_stages_and_arith():
    stages = {g.id.split(".")[1]: g.arith for g in jr.GATES if g.layer == "sglang-binding"}
    assert set(stages) == {f"S{i}" for i in (0, 1, 2, 3, 4, 5, 6, 7)}
    assert {stages[s] for s in ("S4", "S5")} == {"v2"} and {stages[s] for s in ("S6", "S7")} == {
        "v3"
    }
    assert stages["S2"] == stages["S3"] == "v1"
    for g in jr.GATES:  # the stage the command runs is the stage the gate names
        if g.layer == "sglang-binding":
            assert g.cmd.endswith("stage.sh " + g.id.split(".")[1])


def test_commands_set_the_arith_their_gate_names():
    for g in jr.GATES:
        if g.arith and g.layer in ("strict-model", "ablations"):
            assert f"ARITH={g.arith} " in g.cmd, g.id
        if g.slot >= 0:
            assert "$GPU" in g.cmd, g.id  # every GPU gate is pinned to its slot's card


def test_plan_lists_each_gpu_gate_once_in_slot_order():
    for profile in jr.PROFILES:
        rows = jr.plan(profile)
        assert [r[0] for r in rows] == sorted(r[0] for r in rows)
        assert [r[1] for r in rows] == [
            g.id
            for g in sorted((g for g in jr.gates_for(profile) if g.slot >= 0), key=lambda g: g.slot)
        ]
        t = jr.minutes(profile)
        assert t["wall"] == max(t["slots"].values()) + t["node_after"] > 0
    assert jr.minutes("quick")["wall"] < jr.minutes("full")["wall"]


def test_the_cpu_tier_suites_exist():
    for path in jr.CPU_SUITES:
        assert (ROOT / path).exists(), path


@pytest.mark.parametrize(
    "name",
    [
        "rl_engine.models.inkling2.strict",
        "rl_engine.integrations.common.inkling2_strict_env",
        "rl_engine.integrations.common.inkling2_weight_sync",
        "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.env",
        "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.weights",
        "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.recorder",
        "rl_engine.integrations.engines.rollout.sglang.inkling2_strict.cache",
        "rl_engine.integrations.orchestrators.miles.inkling2_recipe",
        "rl_engine.validation.models.inkling2.miles_run_report",
        "rl_engine.validation.models.inkling2.miles_ab_summary",
        "rl_engine.validation.models.inkling2.joint_regression",
    ],
)
def test_every_layer_imports_without_a_gpu_or_the_frameworks(name):
    importlib.import_module(name)


# ----- verdicts on synthetic run outputs ------------------------------------------------------


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _green_run(work, tag, profile="full"):
    """Lay out what a green run of every gate of ``profile`` leaves behind."""
    _write(work / f"runs/P0-{tag}/stage.log", "CHECKPOINT_IDENTICAL\n")
    _write(work / f"runs/P1-{tag}/stage.log", "".join(f"pytest ARITH={a} rc=0\n" for a in ARITHS))
    for a in ARITHS:
        _write(work / f"runs/P2-{a}-{tag}/gate.txt", "PASS bitwise.x\nALL_PASS\ninfo: x\n")
        _write(
            work / f"ink56-abl-{tag}-{a}/verdicts.txt",
            "".join(f"A{i} PASS {i}\n" for i in range(8)),
        )
    _write(
        work / f"runs/ink56-sglang-S0-{tag}/stage.log",
        "CHECKPOINT_IDENTICAL\npackage [] visits 48\n",
    )
    for s in range(1, 8):
        _write(work / f"runs/ink56-sglang-S{s}-{tag}/gate.txt", "PASS a\nALL_PASS\n")
    m1 = work / f"ink56/runs/m1_binding-{tag}"
    _write(m1 / "tiny.json", json.dumps({"bit_mismatches": 0, "calls": [{"grad_nonfinite": 0}]}))
    for a in ARITHS:
        _write(
            m1 / f"real_{a}.json",
            json.dumps({"bit_mismatches": 0, "nonfinite": 0, "ops": {"attention": "triton"}}),
        )
    _write(work / f"joint/{tag}/gates/ws2.W0.log", _w0_log())


def _w0_log(skip=(), failed=()):
    """What w0_preflight.sh prints: under `set -x`, so every command is echoed too."""
    names = ["cpu"] + [f"test_inkling2_{k}_{n}" for n in (4, 2, 1) for k in ("ep", "fsdp")]
    out = ""
    for name in names:
        if name not in skip:
            line = f"pytest {name} rc={int(name in failed)}"
            out += f"+ echo '{line}'\n{line}\n1 passed in 1.00s\n"
    return out


def test_a_green_run_is_one_pass(tmp_path):
    _green_run(tmp_path, "t")
    out = jr.summarize(tmp_path, "t", "full", env={})
    statuses = {r["gate"]: r["status"] for r in out["gates"]}
    assert statuses.pop("e2e.report") == jr.NOT_RUN  # optional: no pair given
    assert set(statuses.values()) == {jr.PASS}, statuses
    assert out["ok"] and "PASS" in jr.markdown(out).splitlines()[0]


def test_an_empty_run_is_not_a_pass(tmp_path):
    out = jr.summarize(tmp_path, "t", "quick", env={})
    assert not out["ok"] and all(r["status"] == jr.NOT_RUN for r in out["gates"])
    assert "e2e.report" not in out["failing"]


@pytest.mark.parametrize(
    "path,text,gate",
    [
        ("runs/P0-t/stage.log", "CHECKPOINT_DIFFERS\n", "strict.P0"),
        (
            "runs/P1-t/stage.log",
            "pytest ARITH=v1 rc=0\npytest ARITH=v2 rc=1\npytest ARITH=v3 rc=0\n",
            "strict.P1",
        ),
        ("runs/P2-v3-t/gate.txt", "FAIL bitwise.x\nNOT_GREEN\n", "strict.P2.v3"),
        ("runs/ink56-sglang-S6-t/gate.txt", "FAIL bit_mismatch 3\nNOT_GREEN\n", "sglang.S6"),
        ("runs/ink56-sglang-S0-t/stage.log", "CHECKPOINT_IDENTICAL\nvisits 47\n", "sglang.S0"),
        ("ink56-abl-t-v2/verdicts.txt", "A0 PASS 1\nA1 FAIL 2\n", "abl.v2"),
        ("ink56/runs/m1_binding-t/real_v3.json", json.dumps({"bit_mismatches": 2}), "miles.M1"),
        (
            "ink56/runs/m1_binding-t/tiny.json",
            json.dumps({"bit_mismatches": 0, "x": {"grad_nonfinite": 4}}),
            "miles.M1",
        ),
        (
            "ink56/runs/m1_binding-t/real_v2.json",
            json.dumps({"bit_mismatches": 0, "ops": {"a": "native:x"}}),
            "miles.M1",
        ),
        ("joint/t/gates/ws2.W0.log", "gpu_check busy: visible=4 gpu0=2000MiB\n", "ws2.W0"),
        ("joint/t/gates/ws2.W0.log", _w0_log(skip=("test_inkling2_ep_4",)), "ws2.W0"),
        ("joint/t/gates/ws2.W0.log", _w0_log(failed=("test_inkling2_fsdp_1",)), "ws2.W0"),
    ],
)
def test_one_failing_gate_fails_the_summary_and_only_that_gate(tmp_path, path, text, gate):
    _green_run(tmp_path, "t")
    _write(tmp_path / path, text)
    out = jr.summarize(tmp_path, "t", "full", env={})
    assert not out["ok"] and out["failing"] == [gate], out["failing"]


def test_the_report_gate_runs_validate_pair_and_compare_performance(tmp_path):
    files = {}
    for name, obj in {
        "ne": _e2e("native"),
        "se": _e2e("strict"),
        "np": _perf("native", 10.0),
        "sp": _perf("strict", 12.0),
        "bad": _e2e("strict", mismatches=3),
    }.items():
        files[name] = str(tmp_path / f"{name}.json")
        Path(files[name]).write_text(json.dumps(obj))
    env = {
        "JOINT_NATIVE_E2E": files["ne"],
        "JOINT_NATIVE_PERF": files["np"],
        "JOINT_STRICT_E2E": files["se"],
        "JOINT_STRICT_PERF": files["sp"],
    }
    gate = next(g for g in jr.GATES if g.id == "e2e.report")
    status, detail = jr.v_e2e_report(tmp_path, "t", gate, env)
    assert status == jr.PASS and "0.833" in detail
    status, detail = jr.v_e2e_report(tmp_path, "t", gate, {**env, "JOINT_STRICT_E2E": files["bad"]})
    assert status == jr.FAIL and "3" in detail


def test_summarize_cli_exit_code_and_files(tmp_path, capsys):
    _green_run(tmp_path / "w", "t")
    rc = jr.main(
        [
            "summarize",
            "--work",
            str(tmp_path / "w"),
            "--tag",
            "t",
            "--profile",
            "full",
            "--out",
            str(tmp_path / "o"),
        ]
    )
    assert rc == 0 and "JOINT_PASS" in capsys.readouterr().out
    assert json.loads((tmp_path / "o/summary.json").read_text())["ok"]
    (tmp_path / "w/runs/P0-t/stage.log").write_text("nope")
    assert (
        jr.main(["summarize", "--work", str(tmp_path / "w"), "--tag", "t", "--profile", "full"])
        == 1
    )


def test_sglang_probe_refuses_a_port_in_use(monkeypatch, tmp_path):
    """Another job's server on the port must not be taken for ours."""
    path = Path(__file__).resolve().parents[3] / "scripts/inkling2_sglang_strict_check.py"
    spec = importlib.util.spec_from_file_location("ink_sglang_check", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    started = []
    monkeypatch.setattr(check.subprocess, "Popen", lambda *a, **k: started.append(a))
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        with pytest.raises(SystemExit, match="is in use"):
            check.Server("model", "native", other.getsockname()[1], str(tmp_path / "log"), [])
    assert not started
