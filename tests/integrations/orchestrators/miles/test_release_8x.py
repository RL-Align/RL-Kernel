# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the RELEASE v1 8x layout (plan 0.1 item 23): the config loads through the closed recipe key set
and the launcher plans 4 strict SGLang TP1 engines + a TorchTitan FSDP2 DP4 trainer with the gated settings."""

from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles import hooks as hn
from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch, recipe

REPO = Path(__file__).resolve().parents[4]
CONFIG = REPO / "configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml"


def _plan(tmp_path, *extra):
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n")
    reward = tmp_path / "m2_rewards.py"
    reward.write_text("async def miles_reward(args, sample, **kw):\n    return 0.0\n")
    argv = ["plan", "--config", str(CONFIG), "--model", str(tmp_path / "model"), "--data", str(data),
            "--reward-fn", f"{reward}:miles_reward", "--steps", "21", "--out", str(tmp_path / "out"), *extra]
    return launch.plan(launch._parser().parse_args(argv))


def _flag(argv, name):
    assert argv.count(name) == 1, name
    return argv[argv.index(name) + 1]


def test_8x_config_loads_through_the_closed_key_set():
    cfg = recipe.load_config(str(CONFIG))
    assert (cfg["topology"], cfg["trainer_gpus"], cfg["rollout_gpus"], cfg["tp"]) == ("disagg", 4, 4, 1)
    assert cfg["seq_length"] == cfg["sglang_context_length"] == 16384
    assert cfg["rollout_batch_size"] * cfg["n_samples_per_prompt"] == 64
    assert (cfg["lora_rank"], cfg["lora_alpha"]) == (32, 64)
    assert tuple(cfg["lora_targets"]) == hn.ALLOWED_TARGETS


def test_8x_plan_is_four_tp1_engines_and_dp4_gen2_both_sides(tmp_path):
    p = _plan(tmp_path)
    argv, env = p["argv"], p["env"]
    assert p["gpus"] == 8
    want = {"--actor-num-gpus-per-node": "4", "--rollout-num-gpus": "4", "--rollout-num-gpus-per-engine": "1",
            "--tensor-model-parallel-size": "1", "--seq-length": "16384", "--sglang-context-length": "16384",
            "--global-batch-size": "64", "--num-steps-per-rollout": "1", "--update-weights-interval": "1",
            "--lora-rank": "32", "--lora-alpha": "64", "--target-modules": ",".join(hn.ALLOWED_TARGETS),
            "--custom-tis-function-path": hn.GATE_PATH, "--update-weight-transfer-mode": "broadcast",
            "--titan-model-name": menv.TITAN_MODEL_NAME}
    assert {k: _flag(argv, k) for k in want} == want
    assert "--colocate" not in argv
    for k, v in {menv.STRICT: "1", menv.SGLANG_MODE: "strict", menv.OVERLAY: "1", menv.GEN2: "1", **menv.CUBLAS_ENV}.items():
        assert env[k] == v, k
    assert menv.GEN2_OPS not in env and menv.OVERLAY_OPS not in env


def test_8x_plan_refuses_tp2_and_colocate(tmp_path):
    with pytest.raises(RuntimeError, match="TP-F"):
        _plan(tmp_path, "--override", '{"tp": 2}')
    with pytest.raises(launch.LaunchError, match="colocate"):
        _plan(tmp_path, "--override", '{"topology": "colocate"}')


@pytest.mark.parametrize("sm100, control, expected", [(True, None, True), (True, "nc-b", False), (False, None, False)])
def test_only_a_strict_server_on_an_sm100_build_drops_the_flashinfer_autotune(
    monkeypatch, tmp_path, sm100, control, expected
):
    monkeypatch.setattr(launch, "sm100_build", lambda: sm100)
    argv = _plan(tmp_path, *(["--control", control] if control else []))["argv"]
    assert ("--sglang-disable-flashinfer-autotune" in argv) is expected
