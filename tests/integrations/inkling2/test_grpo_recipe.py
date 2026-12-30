# SPDX-License-Identifier: Apache-2.0
import pytest

from rl_engine.integrations.common import inkling2_strict_env as strict_env
from rl_engine.integrations.orchestrators.miles.inkling2_recipe import (
    MILES_REVISION,
    launch_environment,
    plan,
)


def test_pinned_native_plan(tmp_path):
    run = plan(
        tmp_path, tmp_path, tmp_path, tmp_path / "a", platform="cuda", mode="native", steps=100
    )
    assert run["manifest"]["ep"] == 8
    assert run["manifest"]["response_length"] == 4096
    assert run["manifest"]["miles_revision"].startswith("1e1d3fe8") and len(MILES_REVISION) == 40
    assert "execute(ScriptArgs" in run["argv"][2]
    assert "prepare(" not in run["argv"][2]
    assert run["env"] == {} and run["manifest"]["environment"] == {}


def test_cuda_strict_is_the_same_recipe_plus_environment(tmp_path):
    args = (tmp_path, tmp_path, tmp_path, tmp_path / "out")
    native = plan(*args, platform="cuda", mode="native", steps=10)
    strict = plan(*args, platform="cuda", mode="strict", steps=10)
    assert strict["argv"] == native["argv"] and strict["cwd"] == native["cwd"]
    assert strict["env"][strict_env.STRICT] == "1"
    assert strict["env"][strict_env.READBACK_DIR] == str((tmp_path / "out" / "readback").resolve())
    paths = strict["env"]["PYTHONPATH"].split(":")
    assert paths[:2] == [str(strict_env.BOOTSTRAP_DIR), str(strict_env.RL_KERNEL_ROOT)]
    assert strict["manifest"]["environment"] == strict["env"]
    with pytest.raises(ValueError, match="environment only"):
        plan(*args, platform="cuda", mode="strict", steps=10, qualified_entry=tmp_path / "w.py")


def test_expert_parallel_degree(tmp_path):
    args = (tmp_path, tmp_path, tmp_path, tmp_path / "out")
    default = plan(*args, platform="cuda", mode="strict", steps=1)
    assert plan(*args, platform="cuda", mode="strict", steps=1, ep=8)["argv"] == default["argv"]
    for ep in (2, 4):
        for mode in ("native", "strict"):
            run = plan(*args, platform="cuda", mode=mode, steps=1, ep=ep)
            assert run["manifest"]["ep"] == ep and run["manifest"]["gpus"] == 8
            extra = ["--expert-model-parallel-size", str(ep)]
            assert run["argv"] == default["argv"] + extra
    for ep in (0, 1, 3, 16):
        with pytest.raises(ValueError, match="divide"):
            plan(*args, platform="cuda", mode="strict", steps=1, ep=ep)
    with pytest.raises(ValueError, match="one expert group"):
        plan(*args, platform="rocm", mode="strict", steps=200, ep=4, qualified_entry="w.py")


def test_both_arms_route_round_robin(tmp_path):
    args = (tmp_path, tmp_path, tmp_path, tmp_path / "out")
    for mode in ("native", "strict"):
        for ep in (2, 4, 8):
            run = plan(*args, platform="cuda", mode=mode, steps=10, ep=ep)
            # argv: python -c ENTRY gpus steps model data output, then the extra Miles arguments
            extra = run["argv"][8:]
            assert extra[:2] == ["--sglang-router-policy", "round_robin"]
            assert extra.count("--sglang-router-policy") == 1
            assert run["manifest"]["router_policy"] == "round_robin"


def test_launch_environment_drops_inherited_strict_variables():
    base = {
        strict_env.STRICT: "1",
        strict_env.READBACK_DIR: "/x",
        "PYTHONPATH": "/opt/deps",
        "A": "b",
    }
    native = launch_environment({}, base)
    assert not strict_env.recorded(native) and native["A"] == "b"
    strict = launch_environment({strict_env.STRICT: "1", "PYTHONPATH": "/rlk"}, base)
    assert strict["PYTHONPATH"] == "/rlk:/opt/deps" and strict_env.recorded(strict) == {
        strict_env.STRICT: "1"
    }


@pytest.mark.parametrize("mode", ["native", "strict"])
def test_rocm_needs_a_qualified_entry(tmp_path, mode):
    args = (tmp_path, tmp_path, tmp_path, tmp_path / "b")
    with pytest.raises(RuntimeError, match="qualified"):
        plan(*args, platform="rocm", mode=mode, steps=200)
    run = plan(*args, platform="rocm", mode=mode, steps=200, qualified_entry=tmp_path / "worker.py")
    assert run["manifest"]["platform"] == "rocm"
    assert run["argv"][-2] == "--manifest"


def test_strict_arm_records_the_arithmetic_contract(tmp_path):
    args = (tmp_path, tmp_path, tmp_path, tmp_path / "out")
    default = plan(*args, platform="cuda", mode="strict", steps=10)
    assert default["env"][strict_env.ARITH] == "v2" and default["manifest"]["arith"] == "v2"
    v1 = plan(*args, platform="cuda", mode="strict", steps=10, arith="v1")
    assert v1["env"][strict_env.ARITH] == "v1" and v1["manifest"]["arith"] == "v1"
    v2 = plan(*args, platform="cuda", mode="strict", steps=10, arith="v2")
    assert v2["env"][strict_env.ARITH] == "v2" and v2["manifest"]["environment"] == v2["env"]
    assert plan(*args, platform="cuda", mode="native", steps=10)["manifest"]["arith"] is None
    with pytest.raises(ValueError):
        plan(*args, platform="cuda", mode="strict", steps=10, arith="v9")
