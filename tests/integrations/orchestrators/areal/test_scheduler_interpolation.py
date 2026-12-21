# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from rl_engine.integrations.orchestrators.areal import launch, topology


def _write_config(path: Path, scheduler_type: object) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "scheduler": {"type": scheduler_type},
                "scheduler_from_env": "${oc.env:AREAL_TEST_SCHEDULER}",
                "unrelated": "${oc.env:AREAL_TEST_UNSET}",
                "actor": {"backend": "megatron:d1p1t1", "scheduling_spec": [{}]},
                "rollout": {"backend": "vllm:d1p1t1"},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "scheduler_type", ["${oc.env:AREAL_TEST_SCHEDULER}", "${scheduler_from_env}"]
)
@pytest.mark.parametrize(
    ("strategy", "scheduler", "expected", "single_controller"),
    [
        ("cmd", "local", "cmd", True),
        ("cmd", "slurm", None, False),
        ("env", "local", "env", False),
        ("env", "slurm", "env", False),
        ("native", "local", "native", True),
        ("native", "ray", "native", False),
        ("auto", "local", "cmd", True),
        ("auto", "slurm", "env", False),
    ],
)
def test_scheduler_type_interpolation(
    tmp_path, monkeypatch, scheduler_type, strategy, scheduler, expected, single_controller
):
    monkeypatch.setenv("AREAL_TEST_SCHEDULER", scheduler)
    monkeypatch.delenv("AREAL_TEST_UNSET", raising=False)
    config = _write_config(tmp_path / "input.yaml", scheduler_type)
    kwargs = {
        "areal_config": config,
        "mode": "off",
        "injection": strategy,
        "work_dir": tmp_path / "work",
        "script": "train.py",
    }

    if expected is None:
        with pytest.raises(SystemExit, match="scheduler.type is 'slurm'"):
            launch.prepare(**kwargs)
        return

    plan = launch.prepare(**kwargs)
    assert plan.injection == expected
    assert plan.command[1] == ("train.py" if single_controller else "-m")
    rewritten = yaml.safe_load(plan.yaml_path.read_text())
    assert rewritten["scheduler"]["type"] == scheduler_type
    assert rewritten["unrelated"] == "${oc.env:AREAL_TEST_UNSET}"


@pytest.mark.parametrize("scheduler_type", [None, 3, "???", "custom"])
def test_nonlocal_scheduler_types_keep_the_spmd_fallback(tmp_path, scheduler_type):
    plan = launch.prepare(
        areal_config=_write_config(tmp_path / "input.yaml", scheduler_type),
        mode="off",
        work_dir=tmp_path / "work",
    )
    assert plan.injection == "env"
    assert plan.command[1:3] == ["-m", launch.DEFAULT_LAUNCHER_MODULE]


def test_unresolvable_scheduler_type_reports_the_field(tmp_path, monkeypatch):
    monkeypatch.delenv("AREAL_TEST_SCHEDULER", raising=False)
    with pytest.raises(SystemExit, match="cannot resolve scheduler.type"):
        launch.prepare(
            areal_config=_write_config(tmp_path / "input.yaml", "${scheduler_from_env}"),
            mode="off",
            work_dir=tmp_path / "work",
        )


@pytest.mark.parametrize("scheduler", ["local", "slurm", "ray"])
@pytest.mark.parametrize("as_omegaconf", [False, True])
def test_topology_resolves_scheduler_type(tmp_path, monkeypatch, scheduler, as_omegaconf):
    monkeypatch.setenv("AREAL_TEST_SCHEDULER", scheduler)
    config = _write_config(tmp_path / "input.yaml", "${scheduler_from_env}")
    document = yaml.safe_load(config.read_text())
    root = OmegaConf.create(document) if as_omegaconf else document
    assert topology.resolve_scheduler_type(root) == scheduler
    assert document["scheduler"]["type"] == "${scheduler_from_env}"
