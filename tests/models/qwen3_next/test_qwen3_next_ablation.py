# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks of the Qwen3-Next ablation rows: refusal rules, identities, switch points."""

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def clean_state():
    ablation._reset_for_tests()
    yield
    ablation._reset_for_tests()


def strict_identity():
    return {
        "scheduler_profile_certificate": {"path": "/x/result.json", "sha256": "0" * 64},
        "source_commit": "c" * 40,
        "checkpoint": "/models/qwen3-next",
        "provider_config": {"profile": "qwen3_next_tp4_shared_eager_v1", "sources": {}},
        "topology": {"ep": 1},
    }


# --------------------------------------------------------------------------- rows


def test_every_row_changes_exactly_its_own_components():
    assert ablation.ROWS["A1"].components == frozenset()
    singles = {name: row for name, row in ablation.ROWS.items() if name not in ("A1", "A11")}
    assert all(len(row.components) == 1 for row in singles.values())
    covered = set().union(*(row.components for row in singles.values()))
    assert covered == set(ablation.COMPONENTS)
    assert ablation.ROWS["A11"].components == set(ablation.COMPONENTS) - {"gdn_conv"}


@pytest.mark.parametrize("value", ["A2", "A4b", "A11"])
def test_parse_accepts_one_known_row(value):
    assert ablation.parse(value) == value
    assert ablation.label(value) == f"ablation({value})"


@pytest.mark.parametrize("value", ["", "A0", "A2,A3", "a2", "A12", None, ["A2"]])
def test_parse_refuses_unknown_empty_or_combined_rows(value):
    with pytest.raises(ValueError, match="Unknown Qwen3-Next ablation"):
        ablation.parse(value)


def test_a_process_holds_one_row_for_its_lifetime():
    assert not ablation.active("dense_gemm")
    assert ablation.activate("A2", engine="vime") == "A2"
    assert ablation.active("dense_gemm") and not ablation.active("tp_reduce")
    assert ablation.activate("A2", engine="vime") == "A2"
    with pytest.raises(ValueError, match="cannot switch"):
        ablation.activate("A3", engine="vime")
    with pytest.raises(ValueError, match="cannot switch"):
        ablation.activate("A2", engine="vllm")


def test_activation_needs_a_known_engine_and_component():
    with pytest.raises(ValueError, match="engine"):
        ablation.activate("A2", engine="sglang")
    with pytest.raises(ValueError, match="component"):
        ablation.active("flash")


def test_strict_identity_activates_nothing():
    assert ablation.activate_for_identity(strict_identity(), engine="vllm") is None
    assert ablation.current() is None
    assert not any(ablation.active(name) for name in ablation.COMPONENTS)


# --------------------------------------------------------------------------- profile


def test_profile_refuses_an_ablated_identity_with_a_certificate(monkeypatch):
    from rl_engine.integrations.orchestrators.vime.experiments.qwen3_next import profile

    identity = strict_identity()
    identity["provider_config"]["ablation"] = "A3"
    for mode in ("0", "1"):
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", mode)
        with pytest.raises(ValueError, match="cannot carry a scheduler certificate"):
            profile.activate_for_identity(identity)
    assert ablation.current() is None and not profile.profile_is_certified()


def test_profile_runs_ablations_in_qualification_mode_only(monkeypatch):
    from rl_engine.integrations.orchestrators.vime.experiments.qwen3_next import profile

    identity = strict_identity()
    identity.pop("scheduler_profile_certificate")
    identity["provider_config"]["ablation"] = "A3"
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with pytest.raises(ValueError, match="qualification mode BI=0"):
        profile.activate_for_identity(identity)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    assert profile.activate_for_identity(identity) == "qualification"
    assert ablation.current() == "A3" and ablation.engine() == "vllm"
    assert ablation.active("tp_reduce") and not profile.profile_is_certified()


def test_profile_refuses_an_unknown_ablation_name(monkeypatch):
    from rl_engine.integrations.orchestrators.vime.experiments.qwen3_next import profile

    identity = {"provider_config": {"ablation": "A2,A3"}}
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(ValueError, match="Unknown Qwen3-Next ablation"):
        profile.activate_for_identity(identity)


# --------------------------------------------------------------------------- switch points


def test_tp_reduction_switches_to_the_stock_collective(monkeypatch):
    from rl_engine.distributed.algorithms import collectives
    from rl_engine.models.qwen3_next import qwen3_next_tp

    calls = []

    class Strict:
        def all_reduce(self, value):
            calls.append("strict")
            return value

    monkeypatch.setattr(collectives, "collective_for_group", lambda *a, **k: Strict())
    monkeypatch.setattr(ablation, "stock_reduce", lambda value, group: calls.append("stock"))
    value = torch.ones(3)
    qwen3_next_tp._reduce(value, object())
    ablation.activate("A2", engine="vime")
    qwen3_next_tp._reduce(value, object())
    ablation._reset_for_tests()
    ablation.activate("A3", engine="vime")
    qwen3_next_tp._reduce(value, object())
    assert calls == ["strict", "strict", "stock"]


def test_gated_norm_switches_only_under_its_row(monkeypatch):
    from rl_engine.backends.cuda.norm import rmsnorm
    from rl_engine.integrations.engines.train.vllm import qwen3_next_provider

    seen = []

    class Strict:
        def __call__(self, x, weight, gate, *, eps):
            seen.append(("strict", tuple(x.shape)))
            return x

    monkeypatch.setattr(rmsnorm, "Qwen3NextRMSNormGatedCudaOp", Strict)

    def stock(x, weight, gate, eps):
        seen.append(("stock", tuple(x.shape)))
        return x

    monkeypatch.setattr(ablation, "stock_gated_norm", stock)
    recurrent, z = torch.zeros(5, 8, 128), torch.zeros(5, 8, 128)
    assert qwen3_next_provider.gated_norm(recurrent, None, z, 1e-6).shape == z.shape
    ablation.activate("A8b", engine="vllm")
    assert qwen3_next_provider.gated_norm(recurrent, None, z, 1e-6).shape == z.shape
    assert seen == [("strict", (40, 128)), ("stock", (40, 128))]


def test_zero_centred_norm_switches_only_under_its_row():
    from rl_engine.models.qwen3_next.qwen3_next_tp_blocks import _zero_centred_norm

    strict = object()
    assert _zero_centred_norm(strict) is strict
    ablation.activate("A8a", engine="vime")
    stock = _zero_centred_norm(strict)
    value, weight = torch.randn(3, 4, 256), torch.randn(256)
    torch.testing.assert_close(stock(value, weight, eps=1e-6), _hf_norm(value, weight))


def _hf_norm(value, weight, eps=1e-6):
    variance = value.float().pow(2).mean(-1, keepdim=True)
    return (value.float() * torch.rsqrt(variance + eps) * (1 + weight.float())).to(value.dtype)


def test_rope_switches_per_engine(monkeypatch):
    from rl_engine.models.qwen3_next.qwen3_next_tp_blocks import TP4FullAttention

    module = type("M", (), {"rope_theta": 10000000.0})()
    value, positions = torch.randn(6, 4, 256), torch.arange(6)
    strict = TP4FullAttention._rotate(module, value, positions)
    monkeypatch.setattr(ablation, "stock_rotate_replay", lambda v, p, f: ("replay", f.shape))
    monkeypatch.setattr(ablation, "stock_rotate_rollout", lambda m, v, p: ("rollout", m))
    ablation.activate("A10", engine="vime")
    assert TP4FullAttention._rotate(module, value, positions) == ("replay", (32,))
    ablation._reset_for_tests()
    ablation.activate("A10", engine="vllm")
    assert TP4FullAttention._rotate(module, value, positions) == ("rollout", module)
    ablation._reset_for_tests()
    assert torch.equal(TP4FullAttention._rotate(module, value, positions), strict)


def test_engine_arguments_change_only_what_the_row_names():
    from rl_engine.integrations.engines.rollout.vllm import qwen3_next_native_rollout as rollout

    identity = strict_identity()
    strict = rollout.engine_arguments(identity, "Arch")
    assert strict["attention_config"] == {"backend": "CUSTOM"}
    assert strict["additional_config"]["gdn_prefill_backend"] == "triton"
    for row, check in (
        ("A4", lambda a: a["additional_config"]["gdn_prefill_backend"] == "auto"),
        ("A4b", lambda a: a["additional_config"]["gdn_prefill_backend"] == "auto"),
        ("A7", lambda a: "attention_config" not in a),
    ):
        ablated = copy.deepcopy(identity)
        ablated["provider_config"]["ablation"] = row
        arguments = rollout.engine_arguments(ablated, "Arch")
        assert check(arguments)
        changed = {k for k in strict if strict[k] != arguments.get(k)} | (
            set(strict) ^ set(arguments)
        )
        assert changed <= {"additional_config", "attention_config"}
    for row in ("A2", "A3", "A9"):
        ablated = copy.deepcopy(identity)
        ablated["provider_config"]["ablation"] = row
        arguments = rollout.engine_arguments(ablated, "Arch")
        assert {k: v for k, v in arguments.items() if k != "additional_config"} == {
            k: v for k, v in strict.items() if k != "additional_config"
        }
        assert arguments["additional_config"]["gdn_prefill_backend"] == "triton"


# --------------------------------------------------------------------------- stock arithmetic


def test_megatron_router_equals_full_softmax_renormalised_top_k():
    ablation.activate("A5", engine="vime")
    logits = torch.randn(7, 512, dtype=torch.float32)
    weights, indices = ablation.stock_routes(logits)
    full = torch.softmax(logits, dim=-1)
    top, expected = torch.topk(full, 10, dim=-1)
    assert torch.equal(indices, expected)
    torch.testing.assert_close(weights, top / top.sum(-1, keepdim=True))


def test_replay_combine_is_an_fp32_weighted_sum():
    ablation.activate("A5", engine="vime")
    outputs = torch.randn(3, 10, 16).to(torch.bfloat16)
    weights = torch.rand(3, 10)
    expected = (outputs.float() * weights[..., None]).sum(1).to(torch.bfloat16)
    assert torch.equal(ablation.stock_combine(outputs, weights), expected)


def test_rollout_stock_logprob_is_fp32_log_softmax():
    logits = torch.randn(4, 50).to(torch.bfloat16)
    targets = torch.tensor([1, 7, 0, 49])
    values = ablation.stock_logprob_rollout(logits, targets)
    expected = torch.log_softmax(logits.float(), -1)[torch.arange(4), targets]
    assert values.dtype == torch.float32
    torch.testing.assert_close(values, expected)


def test_stock_replay_attention_refuses_a_partial_prefix():
    q, k = torch.zeros(1, 4, 2, 256), torch.zeros(1, 1, 5, 256)
    with pytest.raises(ValueError, match="position zero"):
        ablation.stock_attention_replay(q, k, k)


# --------------------------------------------------------------------------- l2 runner


@pytest.fixture
def ablation_tool():
    sys.path.insert(0, str(ROOT / "tools/validation/models/qwen3_next"))
    import qwen3_next_ablation as tool

    return tool


def test_ablation_manifest_is_a_labelled_qualification_twin(tmp_path, ablation_tool):
    l2_dir, attempt = tmp_path / "l2", tmp_path / "l2/attempts/1"
    (l2_dir / "inputs").mkdir(parents=True)
    attempt.mkdir(parents=True)
    (l2_dir / "inputs/frozen.pt").write_bytes(b"fixture")
    (attempt / "provider-binary.json").write_text("{}")
    l2 = {
        "stage": "l2",
        "run_id": "l2-run",
        "source_commit": "a" * 40,
        "scheduler_profile_certificate": {"path": "/x", "sha256": "0" * 64},
        "provider_config": {"profile": "p", "sources": {"f": "d"}},
        "status": "passed",
    }
    out = tmp_path / "out"
    out.mkdir()
    path, manifest = ablation_tool.ablation_manifest(l2_dir, l2, attempt, "A4", out)
    assert json.loads(path.read_text()) == manifest
    assert "scheduler_profile_certificate" not in manifest and "status" not in manifest
    assert manifest["stage"] == "ablation" and manifest["label"] == "ablation(A4)"
    assert manifest["provider_config"] == {**l2["provider_config"], "ablation": "A4"}
    assert manifest["input_fixture"] == str(l2_dir / "inputs/frozen.pt")
    assert set(manifest["prebuilt_provider_binary"]) == {"path", "sha256"}
    assert l2["provider_config"] == {"profile": "p", "sources": {"f": "d"}}
    with pytest.raises(ValueError, match="Unknown"):
        ablation_tool.ablation_manifest(l2_dir, l2, attempt, "A2,A3", tmp_path / "other")


def test_raw_bit_ablation_matrix_checks_against_its_baseline_generation():
    # A raw-bit pass (A1) runs the full L2 validation; the baseline generation was made
    # by the certified identity, which the ablation twin matches except label/certificate.
    from rl_engine.validation.models.qwen3_next.qwen3_next_l2 import same_baseline_provider

    baseline = strict_identity()
    twin = copy.deepcopy(baseline)
    del twin["scheduler_profile_certificate"]
    twin["provider_config"]["ablation"] = "A1"
    assert same_baseline_provider(baseline, baseline)
    assert same_baseline_provider(baseline, twin)
    certified_twin = {
        **twin,
        "scheduler_profile_certificate": baseline["scheduler_profile_certificate"],
    }
    assert not same_baseline_provider(baseline, certified_twin)
    other = copy.deepcopy(twin)
    other["provider_config"]["sources"] = {"f": "changed"}
    assert not same_baseline_provider(baseline, other)
    unlabelled = copy.deepcopy(twin)
    del unlabelled["provider_config"]["ablation"]
    assert not same_baseline_provider(baseline, unlabelled)
    moved = {**twin, "checkpoint": "/models/other"}
    assert not same_baseline_provider(baseline, moved)


@pytest.mark.parametrize("skip", [False, True])
def test_skip_profile_reaches_the_qualification_process(tmp_path, monkeypatch, ablation_tool, skip):
    calls = []
    monkeypatch.setattr(
        ablation_tool, "load_l2", lambda path: (tmp_path, {"python": "py"}, tmp_path)
    )
    monkeypatch.setattr(
        ablation_tool, "ablation_manifest", lambda *args: (tmp_path / "manifest.json", {})
    )
    monkeypatch.setattr(ablation_tool, "ablation_environment", lambda *args: {})

    def run(command, **kwargs):
        calls.append(command)
        out = Path(command[command.index("--out") + 1])
        (out / "ablation-result.json").write_text(json.dumps({"summary": {}}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ablation_tool.subprocess, "run", run)
    argv = ["--l2-run", str(tmp_path), "--row", "A2", "--out", str(tmp_path / "out")]
    assert ablation_tool.main(argv + (["--skip-profile"] if skip else [])) == 0
    assert ("--skip-profile" in calls[0]) is skip


def test_ablation_run_can_never_be_a_chain_predecessor(tmp_path):
    sys.path.insert(0, str(ROOT / "tools/validation/models/qwen3_next"))
    from qwen3_next_runtime import STAGES

    assert "ablation" not in STAGES
    assert all(spec[2] != "ablation" for spec in STAGES.values())


def test_summary_reports_first_drift_and_magnitudes(ablation_tool):
    ids = ["p0008-b1-full", "p0064-b1-full"]

    def case(equal, node, family, delta):
        return {
            "raw_bit_equal": {"logprobs": equal},
            "first_divergent_node": node,
            "first_drift_family": family,
            "batch_prefill_invariant": {"rollout": True, "recompute": equal},
            "logits": {"relative_l2": delta},
            "logprobs": {"max_abs": delta, "mean_abs": delta / 2},
            "argmax_agreement": 1.0 if equal else 0.9,
        }

    cases = {
        ids[0]: case(True, None, None, 0.0),
        ids[1]: case(False, {"layer": 3, "node": "mixer"}, "full_attention", 0.02),
    }
    report = {"case_ids": ids, "cases": {ids[0]: {"passed": True}, ids[1]: {"passed": False}}}
    summary = ablation_tool.summarize(report, cases)
    assert summary["cells_logprobs_bitwise_equal"] == 1
    assert summary["cells_all_bitwise_equal"] == 1
    assert summary["first_drift"] == {
        "layer": 3,
        "node": "mixer",
        "case": ids[1],
        "family": "full_attention",
    }
    assert math.isclose(summary["max_abs_logprob_delta"], 0.02)
    assert summary["batch_prefill_invariant_cells"] == {"rollout": 2, "recompute": 1}


def test_logprob_only_drift_is_attributed_to_the_head(ablation_tool):
    ids = ["p0008-b1-full"]
    cases = {
        ids[0]: {
            "raw_bit_equal": {"logprobs": False},
            "first_divergent_node": {"layer": None, "node": "logprobs"},
            "first_drift_family": "lm_head_logprob",
            "batch_prefill_invariant": {"rollout": True, "recompute": True},
            "logits": {"relative_l2": 0.0},
            "logprobs": {"max_abs": 1e-6, "mean_abs": 1e-7},
            "argmax_agreement": 1.0,
        }
    }
    summary = ablation_tool.summarize(
        {"case_ids": ids, "cases": {ids[0]: {"passed": False}}}, cases
    )
    assert summary["first_drift"]["family"] == "lm_head_logprob"
    assert summary["first_drift"]["layer"] is None


@pytest.mark.parametrize("row", [None, "A4", "A4b"])
def test_vllm_gdn_rows_start_new_sequences_from_zero_in_the_cache(monkeypatch, row):
    # vLLM's own GDN core reads the cache directly and treats a one-token first chunk as a
    # decode, so under A4/A4b the reset slots are zeroed in the cache itself; the strict
    # path zeroes them on a copy and leaves the cache to the write-back.
    vllm_gdn = pytest.importorskip("rl_engine.integrations.engines.rollout.vllm.qwen3_next_vllm")
    if row is not None:
        ablation.activate(row, engine="vllm")
    metadata = type("Metadata", (), {"num_actual_tokens": 3})()
    monkeypatch.setattr(
        vllm_gdn,
        "get_forward_context",
        lambda: type("Context", (), {"attn_metadata": {"layer": metadata}})(),
    )
    reset = torch.tensor([2])
    monkeypatch.setattr(
        vllm_gdn,
        "metadata_sequences",
        lambda value, tokens: (torch.tensor([1, 2]), torch.tensor([0, 2, 3]), reset),
    )
    monkeypatch.setattr(vllm_gdn, "is_conv_state_dim_first", lambda: True)
    seen = {}

    def forward(module, hidden, state, indices, cu):
        seen.update(
            conv_is_cache=state.convolution.data_ptr() == module.kv_cache[0].data_ptr(),
            cache_reset=module.kv_cache[1][2].abs().sum().item(),
            state_reset=state.recurrent[2].abs().sum().item(),
            kept=state.recurrent[1].abs().sum().item(),
        )
        return hidden.clone(), state

    monkeypatch.setattr(vllm_gdn.TP4GDN, "forward", forward)
    layer = type("Layer", (), {})()
    layer.prefix = "layer"
    layer.kv_cache = (torch.ones(4, 6, 3), torch.ones(4, 2, 2, 2))
    hidden = torch.randn(3, 8)
    output = torch.empty_like(hidden)
    vllm_gdn.SharedQwenGDN._forward_into(layer, hidden, output)
    assert seen["state_reset"] == 0 and seen["kept"] > 0
    if row is None:
        assert not seen["conv_is_cache"] and seen["cache_reset"] > 0
    else:
        assert seen["conv_is_cache"] and seen["cache_reset"] == 0
