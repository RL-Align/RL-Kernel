# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The DSv4 / DSv4.1 verl engine provider against verl's provider boundary (RL-Align/verl)."""

import json

import pytest

engine_provider = pytest.importorskip(
    "verl.utils.engine_provider", reason="needs RL-Align/verl with the engine provider boundary"
)
OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from rl_engine.integrations.dsv4 import verl_provider  # noqa: E402

NAME = "rl_engine.integrations.dsv4.verl_provider.provider"


def checkpoint(tmp_path, arch):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [arch]}))
    return str(tmp_path)


def run_config(path, mode="strict", rank=16, **overrides):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "engine_provider": {"name": NAME, "mode": mode},
                "actor": {
                    "strategy": "rlkernel",
                    "rlkernel": {"lora_rank": rank, "lora_alpha": 32},
                },
                "model": {"path": path, "external_lib": None, "lora_rank": 0, "lora": {}},
                "rollout": {
                    "name": "vllm",
                    "load_format": "auto",
                    "calculate_log_probs": True,
                    "engine_kwargs": {"vllm": {"enable_flashinfer_autotune": False}},
                },
            }
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, force_add=True)
    OmegaConf.set_struct(config, True)
    return config


@pytest.mark.parametrize(
    "arch, family", [("DeepseekV4ForCausalLM", "dsv4"), ("DeepseekV41ForCausalLM", "dsv41")]
)
def test_binds_family(tmp_path, monkeypatch, arch, family):
    monkeypatch.delenv(verl_provider.ENV_NON_BI, raising=False)
    config = run_config(checkpoint(tmp_path, arch))
    spec = engine_provider.apply_engine_provider(config)
    arr = config.actor_rollout_ref
    assert spec.backend_id == f"rl-kernel/{family}/rlkernel"
    assert spec.contract_id == verl_provider.CONTRACTS[family]
    assert spec.bitwise_rollout_logprobs
    assert arr.model.external_lib == "rl_engine.integrations.dsv4.verl_engine"
    vllm = arr.rollout.engine_kwargs.vllm
    assert vllm.worker_cls == f"rl_engine.integrations.{family}.vllm_worker.RlkWorker"
    assert (
        vllm.worker_extension_cls
        == f"rl_engine.integrations.{family}.vllm_worker.RlkWorkerExtension"
    )
    assert vllm.enable_flashinfer_autotune is False
    assert engine_provider.provider_owns_adapters(arr.model.lora)
    assert (arr.model.lora.rank, arr.model.lora.alpha) == (16, 32.0)
    assert arr.model.lora_rank == 0


def test_non_bi_ablation_drops_the_claim(tmp_path, monkeypatch):
    monkeypatch.setenv(verl_provider.ENV_NON_BI, "1")
    config = run_config(checkpoint(tmp_path, "DeepseekV4ForCausalLM"), mode="audit")
    spec = engine_provider.apply_engine_provider(config)
    assert not spec.bitwise_rollout_logprobs
    assert spec.backend_id.endswith("+rollout-non-bi")
    metrics = {"training/rollout_logprobs_mismatch_count": 1234}
    assert engine_provider.EngineProviderStepCheck(config)(metrics, step=1) is None
    assert "engine_provider/bitwise_violation" not in metrics


def test_no_adapters_without_rank(tmp_path):
    config = run_config(checkpoint(tmp_path, "DeepseekV4ForCausalLM"), rank=0)
    spec = engine_provider.apply_engine_provider(config)
    assert spec.adapter is None
    assert not engine_provider.provider_owns_adapters(config.actor_rollout_ref.model.lora)


def test_verl_lora_rank_conflicts(tmp_path):
    config = run_config(
        checkpoint(tmp_path, "DeepseekV4ForCausalLM"), **{"actor_rollout_ref.model.lora_rank": 16}
    )
    with pytest.raises(ValueError, match="lora_rank"):
        engine_provider.apply_engine_provider(config)


def test_strict_fails_a_mismatched_step(tmp_path, monkeypatch):
    monkeypatch.delenv(verl_provider.ENV_NON_BI, raising=False)
    config = run_config(checkpoint(tmp_path, "DeepseekV41ForCausalLM"))
    engine_provider.apply_engine_provider(config)
    check = engine_provider.EngineProviderStepCheck(config)
    assert check({"training/rollout_logprobs_mismatch_count": 0}, step=1) is None
    error = check({"training/rollout_logprobs_mismatch_count": 1}, step=2)
    assert isinstance(error, engine_provider.EngineProviderContractError)
