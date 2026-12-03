# SPDX-License-Identifier: Apache-2.0
"""CPU checks of AReaL's pre-model capability boundary."""

from dataclasses import replace

import pytest

from rl_engine.integrations.orchestrators.areal.capabilities import (
    ArealCapabilities,
    validate_capabilities,
)
from rl_engine.models.qwen3.spec import OFFICIAL_FINGERPRINT
from rl_engine.runtime.plan import Implementation, IntegrationPlan

pytestmark = pytest.mark.unit


@pytest.fixture
def baseline():
    model = {
        **OFFICIAL_FINGERPRINT,
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
    }
    return ArealCapabilities(
        training_model=model,
        rollout_model=dict(model),
        training_dtype="torch.bfloat16",
        rollout_dtype="bf16",
        training_tp=4,
        training_cp=1,
        training_pp=1,
        training_ep=1,
        rollout_tp=4,
        rollout_pp=1,
        rollout_ep=1,
        rollout_prefill_cp=1,
        rollout_decode_cp=1,
        training_cuda_capability=(9, 0),
        rollout_cuda_capability=(9, 0),
        sequence_parallel=False,
        apply_rope_fusion=False,
        fp8_enabled=False,
        enable_chunked_logits=True,
        vllm_v1=True,
    )


@pytest.fixture
def strict_plan():
    return IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")


def test_strict_accepts_initial_profile(baseline, strict_plan):
    result = validate_capabilities("strict", strict_plan, baseline)
    assert result.plan is strict_plan
    assert result.issues == ()


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"training_dtype": "float16"}, "training.dtype"),
        ({"rollout_dtype": None}, "rollout.dtype"),
        ({"training_tp": 2}, "training.tp"),
        ({"training_cp": 2}, "training.cp"),
        ({"training_pp": 2}, "training.pp"),
        ({"training_ep": 2}, "training.ep"),
        ({"training_ep": None}, "training.ep"),
        ({"rollout_pp": 2}, "rollout.pp"),
        ({"rollout_pp": None}, "rollout.pp"),
        ({"rollout_ep": 2}, "rollout.ep"),
        ({"training_model": None}, "training.model"),
        ({"rollout_model": None}, "rollout.model"),
        ({"rollout_tp": 2}, "rollout.tp"),
        ({"rollout_prefill_cp": 2}, "rollout.prefill_cp"),
        ({"rollout_decode_cp": 2}, "rollout.decode_cp"),
        ({"training_cuda_capability": (12, 0)}, "training.cuda_capability"),
        ({"rollout_cuda_capability": None}, "rollout.cuda_capability"),
        ({"sequence_parallel": True}, "training.sequence_parallel"),
        ({"sequence_parallel": None}, "training.sequence_parallel"),
        ({"apply_rope_fusion": True}, "training.apply_rope_fusion"),
        ({"fp8_enabled": True}, "training.fp8_enabled"),
        ({"enable_chunked_logits": False}, "training.enable_chunked_logits"),
        ({"vllm_v1": False}, "rollout.vllm_v1"),
    ],
)
def test_strict_rejects_unsupported_or_unknown_settings(baseline, strict_plan, changes, field):
    with pytest.raises(ValueError, match="AReaL strict configuration") as error:
        validate_capabilities("strict", strict_plan, replace(baseline, **changes))
    assert f"{field}=" in str(error.value)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"model_type": "qwen3_moe"}, "model.model_type"),
        ({"architectures": ["Qwen3MoeForCausalLM"]}, "model.architectures"),
        ({"num_hidden_layers": 28}, "model.num_hidden_layers"),
        ({"quantization_config": {"quant_method": "fp8"}}, "model.quantized"),
        ({"tie_word_embeddings": True}, "model.tie_word_embeddings"),
        ({"hidden_act": "gelu"}, "model.hidden_act"),
        ({"attention_bias": True}, "model.attention_bias"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 2}}, "model.rope_scaling"),
        ({"rope_theta": 10_000}, "model.rope_theta"),
        ({"rope_theta": 10**400}, "model.rope_theta"),
        ({"rope_scaling": False}, "model.rope_scaling"),
        ({"rope_theta": None}, "model.rope_theta"),
        (
            {"rope_parameters": {"rope_type": "default", "type": "linear"}},
            "model.rope_parameters",
        ),
    ],
)
@pytest.mark.parametrize("role", ["training", "rollout"])
def test_strict_checks_checkpoint_metadata(baseline, strict_plan, changes, field, role):
    model_field = f"{role}_model"
    unsupported = replace(baseline, **{model_field: getattr(baseline, model_field) | changes})
    with pytest.raises(ValueError, match="AReaL strict configuration") as error:
        validate_capabilities("strict", strict_plan, unsupported)
    assert f"{role}.{field}=" in str(error.value)


def test_strict_rejects_a_partial_plan(baseline):
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    with pytest.raises(ValueError, match="all-R/R"):
        validate_capabilities("strict", plan, baseline)


def test_relaxed_falls_back_only_for_affected_enabled_modules(baseline, caplog):
    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R")
    unsupported = replace(baseline, apply_rope_fusion=True, enable_chunked_logits=False)
    result = validate_capabilities("relaxed", plan, unsupported)

    assert result.plan.cases["attention"].case_id == "P/P"
    assert result.plan.cases["ffn"].case_id == "R/R"
    assert result.plan.cases["logp"].case_id == "P/P"
    assert plan.cases["attention"].case_id == "R/R"
    assert result.to_dict()["fallback_routes"] == ["attention"]
    assert result.to_dict()["issues"] == [
        {
            "field": "training.apply_rope_fusion",
            "actual": True,
            "expected": False,
            "routes": ("attention",),
        }
    ]
    assert "AReaL relaxed fallback for attention" in caplog.text


def test_relaxed_downgrades_all_selected_modules_for_shared_incompatibility(baseline):
    plan = IntegrationPlan.from_case_ids(attention="R/R", logp="R/R")
    result = validate_capabilities("relaxed", plan, replace(baseline, rollout_tp=2))
    assert result.plan == IntegrationPlan.from_case_ids()
    assert result.to_dict()["fallback_routes"] == ["attention", "logp"]


@pytest.mark.parametrize("mode", ["off", "observe"])
def test_native_modes_do_not_apply_strict_capability_constraints(mode, baseline, caplog):
    plan = IntegrationPlan.from_case_ids()
    result = validate_capabilities(
        mode, plan, replace(baseline, training_model=None, rollout_model=None, training_tp=None)
    )
    assert result.plan is plan
    assert result.issues == ()
    assert not caplog.records


def test_relaxed_rejects_one_sided_routes(baseline):
    plan = IntegrationPlan.from_case_ids(attention="R/P")
    with pytest.raises(ValueError, match="matching training and rollout routes"):
        validate_capabilities("relaxed", plan, baseline)


def test_strict_accepts_default_rope_in_new_hf_config(baseline, strict_plan):
    model = dict(
        baseline.training_model, rope_parameters={"rope_type": "default", "rope_theta": 1_000_000}
    )
    del model["rope_theta"]
    assert not validate_capabilities(
        "strict", strict_plan, replace(baseline, training_model=model)
    ).issues


@pytest.mark.parametrize("mode", ["off", "observe"])
def test_native_modes_reject_rl_kernel_routes(mode, baseline, strict_plan):
    with pytest.raises(ValueError, match="all-P/P"):
        validate_capabilities(mode, strict_plan, baseline)


def test_relaxed_rollout_model_mismatch_falls_back_on_both_sides(baseline):
    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R")
    unsupported = replace(baseline, rollout_model=baseline.rollout_model | {"attention_bias": True})
    result = validate_capabilities("relaxed", plan, unsupported)

    assert result.plan.cases["attention"].case_id == "P/P"
    assert result.plan.cases["ffn"].case_id == "R/R"
    assert [issue.field for issue in result.issues] == ["rollout.model.attention_bias"]


@pytest.mark.parametrize("strict", [False, True])
def test_relaxed_requires_a_mixed_requested_plan(baseline, strict_plan, strict):
    plan = strict_plan if strict else IntegrationPlan.from_case_ids()
    with pytest.raises(ValueError, match="both native and RL-Kernel groups"):
        validate_capabilities("relaxed", plan, baseline)


def test_strict_rejects_a_case_label_that_disagrees_with_dispatch(baseline, strict_plan):
    cases = dict(strict_plan.cases)
    cases["attention"] = replace(
        cases["attention"], training=Implementation.PRODUCTION, rollout=Implementation.PRODUCTION
    )
    with pytest.raises(ValueError, match="inconsistent attention case"):
        validate_capabilities("strict", IntegrationPlan(cases), baseline)


@pytest.fixture
def group_plan():
    if not hasattr(IntegrationPlan, "from_groups"):
        pytest.skip("requires the Task 2 group-plan API from #909")
    return IntegrationPlan.from_groups


def test_relaxed_accepts_g1_without_a_legacy_route(baseline, group_plan):
    plan = group_plan(["G1"])

    result = validate_capabilities("relaxed", plan, baseline)

    assert result.plan is plan
    assert result.to_dict()["fallback_routes"] == []


def test_relaxed_removes_g5_when_its_g2_prerequisite_falls_back(baseline, group_plan):
    plan = group_plan(["G1", "G2", "G3", "G5"])
    incompatible = replace(
        baseline, rollout_model=baseline.rollout_model | {"attention_bias": True}
    )

    result = validate_capabilities("relaxed", plan, incompatible)

    assert result.plan.to_dict()["group_plan"]["enabled_groups"] == ["G1", "G3"]
    assert plan.to_dict()["group_plan"]["enabled_groups"] == ["G1", "G2", "G3", "G5"]
    assert result.to_dict()["fallback_routes"] == ["G2", "G5"]
    assert [issue.field for issue in result.issues] == [
        "rollout.model.attention_bias",
        "groups.G5",
    ]


def test_relaxed_all_groups_fallback_keeps_native_observation(baseline, group_plan):
    plan = group_plan(["G1"])

    result = validate_capabilities("relaxed", plan, replace(baseline, apply_rope_fusion=True))

    effective = result.plan.to_dict()["group_plan"]
    assert effective["mode"] == "observe"
    assert effective["enabled_groups"] == []
    assert result.to_dict()["fallback_routes"] == ["G1"]


def test_relaxed_fallback_records_deviation_from_a_named_preset(baseline, group_plan):
    plan = IntegrationPlan.from_mode("relaxed", preset="dense-no-g5")

    result = validate_capabilities("relaxed", plan, replace(baseline, apply_rope_fusion=True))

    effective = result.plan.to_dict()["group_plan"]
    assert effective["enabled_groups"] == ["G2", "G3", "G4"]
    assert effective["preset"] is None
    assert not effective["validated"]
    assert result.to_dict()["deviated_from_preset"]


def test_group_plan_mode_must_agree_with_requested_mode(baseline, group_plan):
    with pytest.raises(ValueError, match="does not match the group plan"):
        validate_capabilities("observe", group_plan(["G1"]), baseline)
