# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The two-arm runner: it orchestrates, and it reports what each arm wrote."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal import acceptance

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
        return 0

    result = acceptance.run_arms(
        areal_config=areal_config,
        work_dir=tmp_path / "work",
        script="examples/math/gsm8k_rl.py",
        run=run,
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

    result = acceptance.run_arms(areal_config=areal_config, work_dir=work, script="s.py", run=run)

    strict = result["arms"]["strict"]
    assert strict["files"] == 1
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
        variants={"sync": sync, "async": async_},
    )

    assert list(result["arms"]) == ["off-sync", "strict-sync", "off-async", "strict-async"]
    assert len(seen) == 4
    for label in result["arms"]:
        assert (tmp_path / "work" / label / "readbacks").is_dir()
    assert result["arms"]["strict-async"]["mode"] == "strict"
    assert result["arms"]["strict-async"]["variant"] == "async"
