# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The two-arm runner: it orchestrates, and it reports what each arm wrote."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.orchestrators.areal import acceptance
from rl_engine.integrations.orchestrators.areal.config import PADDED_VOCAB_ENV, REAL_VOCAB_ENV

REAL_VOCAB_SIZE = 151643
CANONICAL_VOCAB_SIZE = 151936

AREAL_CONFIG = """
scheduler:
  type: local
actor:
  backend: megatron:d1p1t1
  scheduling_spec:
    - cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars: {}
rollout:
  backend: vllm:d1p1t1
"""


@pytest.fixture(autouse=True)
def isolate_vocab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV, PADDED_VOCAB_ENV, REAL_VOCAB_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def areal_config(tmp_path: Path) -> Path:
    path = tmp_path / "areal.yaml"
    path.write_text(AREAL_CONFIG, encoding="utf-8")
    return path


def _write_readback(directory: Path, name: str, target: str, module: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        json.dumps(
            {
                "framework": "megatron",
                "target": target,
                "plan": {"cases": {module: {"case_id": "R/R"}}},
                "installed_hooks": {module: "x"},
                "fallbacks": [],
                "operators": {
                    module: {"call_count": 3, "backend_id": f"rlkernel.{module}"},
                },
            }
        ),
        encoding="utf-8",
    )


def test_both_arms_run_and_are_recorded(areal_config: Path, tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def run(command, environment):
        seen.append(list(command))
        yaml_path = Path(command[command.index("--config") + 1])
        if yaml_path.parent.parent.name == "strict":
            assert environment[REAL_VOCAB_ENV] == str(REAL_VOCAB_SIZE)
            assert environment[PADDED_VOCAB_ENV] == str(CANONICAL_VOCAB_SIZE)
        else:
            assert REAL_VOCAB_ENV not in environment
            assert PADDED_VOCAB_ENV not in environment
        return 0

    result = acceptance.run_arms(
        areal_config=areal_config,
        work_dir=tmp_path / "work",
        script="examples/math/gsm8k_rl.py",
        run=run,
        real_vocab_size=REAL_VOCAB_SIZE,
        canonical_vocab_size=CANONICAL_VOCAB_SIZE,
    )

    assert list(result["arms"]) == ["off", "strict"]
    assert len(seen) == 2
    # each arm gets its own directory, so one cannot mask the other
    assert "/off/generated/" in " ".join(seen[0])
    assert "/strict/generated/" in " ".join(seen[1])
    comparison = json.loads((tmp_path / "work" / acceptance.COMPARISON_NAME).read_text())
    assert sorted(comparison["arms"]) == ["off", "strict"]


def test_a_summary_reports_calls_and_backends(areal_config: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"

    def run(command, environment):
        joined = " ".join(command)
        yaml_path = Path(command[command.index("--config") + 1])
        readbacks = yaml_path.parent.parent / "readbacks"
        if "/strict/" in joined:
            _write_readback(readbacks, "megatron-training-1.json", "training", "attention")
        return 0

    result = acceptance.run_arms(
        areal_config=areal_config,
        work_dir=work,
        script="s.py",
        run=run,
        real_vocab_size=REAL_VOCAB_SIZE,
        canonical_vocab_size=CANONICAL_VOCAB_SIZE,
    )

    strict = result["arms"]["strict"]
    assert strict["files"] == 1
    assert strict["verify"]["ok"] is False
    assert strict["verify"]["expected_targets"] == ["training", "rollout"]
    assert strict["verify"]["missing_targets"] == ["rollout"]
    assert strict["verify"]["files"][0]["path"].endswith("megatron-training-1.json")
    assert strict["targets"] == {"training": 1}
    assert strict["calls"] == {"training/attention": 3}
    assert strict["backends"] == {"training/attention": "rlkernel.attention"}
    assert result["arms"]["off"]["files"] == 0


def test_describe_names_the_arm_and_its_counts(areal_config: Path, tmp_path: Path) -> None:
    def run(command, environment):
        yaml_path = Path(command[command.index("--config") + 1])
        _write_readback(
            yaml_path.parent.parent / "readbacks", "vllm-rollout-1.json", "rollout", "ffn"
        )
        return 0

    result = acceptance.run_arms(
        areal_config=areal_config,
        work_dir=tmp_path / "work",
        script="s.py",
        run=run,
        real_vocab_size=REAL_VOCAB_SIZE,
        canonical_vocab_size=CANONICAL_VOCAB_SIZE,
    )
    text = acceptance.describe(result)

    assert "strict:" in text and "off:" in text
    assert "rollout/ffn" in text


def test_variants_cross_the_modes_into_one_arm_each(tmp_path: Path) -> None:
    """The acceptance matrix is modes x scheduling variants, one directory per cell."""
    sync = tmp_path / "sync.yaml"
    async_ = tmp_path / "async.yaml"
    for path in (sync, async_):
        path.write_text(AREAL_CONFIG, encoding="utf-8")
    seen: list[str] = []

    def run(command, environment):
        seen.append(" ".join(command))
        return 0

    result = acceptance.run_arms(
        areal_config=sync,
        work_dir=tmp_path / "work",
        modes=("off", "strict"),
        script="s.py",
        run=run,
        real_vocab_size=REAL_VOCAB_SIZE,
        canonical_vocab_size=CANONICAL_VOCAB_SIZE,
        variants={"sync": sync, "async": async_},
    )

    assert list(result["arms"]) == ["off-sync", "strict-sync", "off-async", "strict-async"]
    assert len(seen) == 4
    for label in result["arms"]:
        assert (tmp_path / "work" / label / "readbacks").is_dir()
    assert result["arms"]["strict-async"]["mode"] == "strict"
    assert result["arms"]["strict-async"]["variant"] == "async"


@pytest.mark.parametrize(
    "vocab_args",
    [
        ("--real-vocab-size", str(REAL_VOCAB_SIZE)),
        ("--canonical-vocab-size", str(CANONICAL_VOCAB_SIZE)),
        (
            "--real-vocab-size",
            str(REAL_VOCAB_SIZE),
            "--canonical-vocab-size",
            str(CANONICAL_VOCAB_SIZE),
        ),
    ],
)
def test_cli_forwards_only_explicit_sizes_to_strict_arms(
    areal_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vocab_args: tuple[str, ...]
) -> None:
    args_by_mode: dict[str, list[str]] = {}

    def record_launch(argv, *, run=None, on_verify=None):
        args_by_mode[argv[argv.index("--mode") + 1]] = argv
        return 0

    monkeypatch.setattr(acceptance.launch, "main", record_launch)

    assert (
        acceptance.main(
            ["--areal-config", str(areal_config), "--work-dir", str(tmp_path / "work"), *vocab_args]
        )
        == 0
    )
    strict_args = args_by_mode["strict"]
    for flag in ("--real-vocab-size", "--canonical-vocab-size"):
        assert flag not in args_by_mode["off"]
        if flag in vocab_args:
            expected = vocab_args[vocab_args.index(flag) + 1]
            assert strict_args[strict_args.index(flag) + 1] == expected
        else:
            assert flag not in strict_args


@pytest.mark.parametrize(("strict_exit", "expected_exit"), [(12, 1), (0, 0)])
def test_cli_propagates_arm_failures_and_records_exit_codes(
    areal_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strict_exit: int,
    expected_exit: int,
) -> None:
    def launch_arm(argv, *, run=None, on_verify=None):
        return strict_exit if argv[argv.index("--mode") + 1] == "strict" else 0

    monkeypatch.setattr(acceptance.launch, "main", launch_arm)
    work = tmp_path / "work"
    exit_code = acceptance.main(["--areal-config", str(areal_config), "--work-dir", str(work)])

    assert exit_code == expected_exit
    comparison = json.loads((work / acceptance.COMPARISON_NAME).read_text(encoding="utf-8"))
    assert comparison["arms"]["off"]["exit_code"] == 0
    assert comparison["arms"]["strict"]["exit_code"] == strict_exit


def test_failed_arm_controls_cli_exit_and_is_recorded(areal_config, tmp_path, monkeypatch):
    calls = []

    def run(argv, *, run=None, on_verify=None):
        calls.append(argv)
        return 12 if argv[argv.index("--mode") + 1] == "strict" else 0

    monkeypatch.setattr(acceptance.launch, "main", run)
    assert (
        acceptance.main(
            [
                "--areal-config",
                str(areal_config),
                "--work-dir",
                str(tmp_path),
                "--injection",
                "sitecustomize",
                "--variant",
                "default",
                "--variant",
                "strict-no-attention",
                "--canonical-tp",
                "1",
                "--areal-override",
                "total_train_steps=2",
            ]
        )
        == 1
    )
    assert len(calls) == 4
    assert all("sitecustomize" in argv and "total_train_steps=2" in argv for argv in calls)
    assert "--canonical-tp" not in calls[0]
    assert "--canonical-tp" in calls[-1] and "strict-no-attention" in calls[-1]
    result = json.loads((tmp_path / "acceptance.json").read_text())
    assert result["arms"]["strict-strict-no-attention"]["exit_code"] == 12


@pytest.mark.parametrize("bad", ["{", "null", "{}", '{"target":"training","plan":null}'])
def test_layer6_bad_readback_and_startup_exit_leave_complete_failure_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    def launch_arm(argv, *, run=None, on_verify=None):
        directory = Path(argv[argv.index("--readback-dir") + 1])
        if argv[argv.index("--mode") + 1] == "off":
            (directory / "bad.json").write_text(bad)
            return 0
        raise SystemExit("startup failed")

    monkeypatch.setattr(acceptance.launch, "main", launch_arm)
    work = tmp_path / "work"
    assert acceptance.main(["--areal-config", "missing", "--work-dir", str(work)]) == 1
    report = json.loads((work / "acceptance.json").read_text())
    assert report["arms"]["off"]["exit_code"] == 1
    assert report["arms"]["strict"]["exit_code"] == 1
    assert report["arms"]["off"]["errors"]
    assert "startup failed" in report["arms"]["strict"]["errors"][0]


@pytest.mark.parametrize("alias", ["direct", "relative", "symlink", "hardlink"])
def test_comparison_alias_is_refused_before_any_arm(tmp_path, monkeypatch, alias):
    work = tmp_path / "work"
    work.mkdir()
    comparison = work / acceptance.COMPARISON_NAME
    comparison.write_text(AREAL_CONFIG, encoding="utf-8")
    config = comparison
    if alias == "relative":
        monkeypatch.chdir(tmp_path)
        config = Path("work") / comparison.name
    elif alias == "symlink":
        config = tmp_path / "input.yaml"
        config.symlink_to(comparison)
    elif alias == "hardlink":
        config = tmp_path / "input.yaml"
        config.hardlink_to(comparison)
    entries = set(tmp_path.rglob("*"))

    def run(*args):
        pytest.fail("an aliased comparison must never launch an arm")

    with pytest.raises(SystemExit, match=r"acceptance.json .* must differ from --areal-config"):
        acceptance.run_arms(areal_config=config, work_dir=work, script="train.py", run=run)
    assert config.read_text(encoding="utf-8") == AREAL_CONFIG
    assert set(tmp_path.rglob("*")) == entries


def test_comparison_aliasing_later_arm_artifact_is_refused_before_any_arm(tmp_path, areal_config):
    work = tmp_path / "work"
    generated_yaml = work / "strict" / "generated" / acceptance.launch.CONFIG_YAML_NAME
    generated_yaml.parent.mkdir(parents=True)
    comparison = work / acceptance.COMPARISON_NAME
    comparison.symlink_to(generated_yaml)
    entries = set(tmp_path.rglob("*"))

    def run(*args):
        pytest.fail("an aliased comparison must never launch an arm")

    with pytest.raises(SystemExit, match=r"strict --output .* must differ from acceptance.json"):
        acceptance.run_arms(areal_config=areal_config, work_dir=work, script="train.py", run=run)
    assert set(tmp_path.rglob("*")) == entries
