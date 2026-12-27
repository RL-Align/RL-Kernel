# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 54: fixture schema, observer helpers and the evidence builder (CPU only).

The evidence builder is driven with synthetic observer files of a valid 3-update run, a
stale-adapter run and a skipped-sync run; the multi-update checker (#993) must accept the
first and refuse the other two, and the report must attribute the controls to lag, not to
kernel mismatch.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import multiupdate_observer as obs
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.bootstrap import (
    sitecustomize as boot,
)
from rl_engine.validation.kimi_k31 import hf_fixture, multiupdate_evidence

# --------------------------------------------------------------------------- fixture


@pytest.mark.parametrize("layers", [4, 13])
def test_fixture_keys_match_release_schema(layers):
    from rl_engine.models.kimi_k31.config import KimiK31Config

    cfg = hf_fixture.fixture_config(layers)
    specs = list(hf_fixture.iter_tensor_specs(cfg))
    names = [n for n, _, _ in specs]
    assert len(names) == len(set(names))
    kc = KimiK31Config.from_dict(cfg, allow_reduced_fixture=True)
    expected = set()
    for i in range(layers):
        expected |= set(kc.iter_expected_layer_keys(i))
    assert {n for n in names if ".layers." in n} == expected
    # 896 routed experts, MXFP4 packed + E8M0 scales, as released
    assert cfg["text_config"]["num_experts"] == 896
    assert cfg["text_config"]["quantization_config"]["format"] == "mxfp4-pack-quantized"
    packed = [s for n, d, s in specs if n.endswith(".weight_packed")]
    assert packed and all(d == "U8" for n, d, _ in specs if n.endswith("weight_scale"))
    assert len(packed) == 3 * 896 * sum(
        hf_fixture.layer_role(cfg, i).endswith("moe") for i in range(layers)
    )


def test_fixture_template_provenance_and_init_rules():
    t = hf_fixture.load_template()
    assert t["source"]["revision"] == "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
    assert set(t["roles"]) == {"kda_dense", "kda_moe", "dsa_moe"}
    kind = hf_fixture.init_kind
    assert kind("language_model.model.layers.3.input_layernorm.weight", "BF16") == "ones"
    assert kind("language_model.model.layers.3.self_attn.indexer.k_norm.bias", "BF16") == "zeros"
    assert kind("language_model.model.layers.0.self_attn.o_norm.weight", "F32") == "ones"
    assert kind("language_model.model.layers.0.self_attn.A_log", "F32") == "uniform_half"
    assert kind("language_model.model.layers.0.self_attn.q_conv1d.weight", "F32") == "conv"
    assert kind("language_model.model.embed_tokens.weight", "BF16") == "embedding"
    assert kind("language_model.lm_head.weight", "BF16") == "fan_in"
    w = "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_packed"
    assert kind(w, "U8") == "mxfp4_packed"
    assert hf_fixture.tensor_seed(1, "a") != hf_fixture.tensor_seed(1, "b")


# --------------------------------------------------------------------------- observer


def test_bootstrap_mirrors_observer_targets():
    assert tuple(boot.OBSERVER_TARGETS) == tuple(obs.TARGETS)
    assert set(obs.HOOKS) == set(obs.TARGETS)


def test_observer_helpers():
    import torch

    bits = obs.f32_bits(torch.tensor([-0.0, 1.0, -2.5]))
    assert bits == ["80000000", "3f800000", "c0200000"]
    assert [obs.bits_to_f32(b) for b in bits] == [-0.0, 1.0, -2.5]
    assert obs.policy_digest({"b": "2", "a": "1"}) == obs.policy_digest({"a": "1", "b": "2"})
    assert obs.control({}) == ("none", 2)
    assert obs.control(
        {"RL_KERNEL_KIMI_K31_MULTIUPDATE_CONTROL": "skip_sync",
         "RL_KERNEL_KIMI_K31_MULTIUPDATE_CONTROL_SYNC": "3"}
    ) == ("skip_sync", 3)  # fmt: skip
    with pytest.raises(ValueError):
        obs.control({"RL_KERNEL_KIMI_K31_MULTIUPDATE_CONTROL": "bogus"})
    assert obs.control_active("stale_adapter", 2, 2, "stale_adapter")
    assert not obs.control_active("stale_adapter", 2, 1, "stale_adapter")
    assert obs.is_lora_name("decoder.layers.0.mlp.linear_fc1.lora_B.weight")
    assert not obs.is_lora_name("decoder.layers.0.mlp.linear_fc1.weight")
    # Miles' native Megatron LoRA leaves
    assert obs.is_lora_name("vp_stages.0.decoder.layers.1.mlp.experts.lora.w1_A")
    assert obs.is_lora_name("vp_stages.0.output_layer.lora.head_B")
    assert not obs.is_lora_name("vp_stages.0.decoder.layers.0.self_attention.A_log")
    assert not obs.is_lora_name("vp_stages.0.decoder.layers.0.self_attention.dt_bias")
    t = torch.arange(6, dtype=torch.float32)
    assert obs.sha256_tensor(t) == hashlib.sha256(t.numpy().tobytes()).hexdigest()


def test_served_versions_from_miles_span_records():
    spans = [{"spans": [{"version": "2", "abs_start": 127, "abs_end": 2431}], "prefill_spans": [],
              "output_start": 127, "prompt_tokens": 127}]  # fmt: skip
    assert obs.served_versions(spans) == ["2"]
    assert obs.served_versions(str(spans)) == ["2"]  # as older observer files stored it
    two = [{"spans": [{"version": "9"}, {"version": "10"}], "prefill_spans": [{"version": "9"}]}]
    assert obs.served_versions(two) == ["9", "10"]
    assert obs.served_versions(3) == ["3"] and obs.served_versions("3") == ["3"]
    assert obs.served_versions(None) is None


def test_observer_inactive_without_dir(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_KIMI_K31_MULTIUPDATE_DIR", raising=False)

    class M:
        def train_one_step(self):  # pragma: no cover - never wrapped
            return None

    m = M()
    obs.on_import("miles.backends.megatron_utils.model", m)
    assert not getattr(m.train_one_step, "_rlk_k31_mu", False)


# --------------------------------------------------------------------------- evidence


def _bits(x: float) -> str:
    return struct.pack(">f", x).hex()


def _adapter(version: int) -> dict[str, str]:
    return {f"lora_A_{i}": hashlib.sha256(f"{version}:{i}".encode()).hexdigest() for i in range(3)}


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def synthetic_run(
    root: Path, control: str = "none", rollouts: int = 4, start: int = 2, diverge: bool = False
) -> Path:
    """Observer files of a run with ``rollouts`` rollouts on 2 trainer / 2 SGLang ranks.

    ``diverge``: every token carries a small kernel gap, and at step ``start`` the second
    sample's rollout logp jumps by 1 from position 3 on (one request diverging on its own).
    """
    run = root / f"run-{control}"
    ev = run / "evidence"
    sent_prev = None
    syncs, acks, steps, logp = [], [], [], []
    served_version = {}
    for s in range(rollouts):
        skip = control == "skip_sync" and s >= start
        stale = control == "stale_adapter" and s >= start
        sent = _adapter(s)
        received = sent_prev if stale else sent
        syncs.append(
            {"event": "weight_sync", "sync_index": s, "weight_version": str(s + 1), "skipped": skip,
             "stale_injected": stale, "adapter_sha256": {} if skip else sent,
             "lora_changed_elements": 0 if s == 0 else 10,
             "lora_shards": [{}] * 3, "lora_shard_digest": f"l{s}", "base_shard_digest": "base",
             "base_non_finite": 0, "seconds": 1.0}  # fmt: skip
        )
        if not skip:
            digest = {"miles": obs.policy_digest(received)}
            acks.append({"event": "lora_applied", "success": True, "adapter_policy_digest": digest})
            served_version[s] = str(s + 1)
        else:
            served_version[s] = served_version[s - 1]
        sent_prev = sent
        steps.append({"event": "optimizer_step", "step": s, "grad_norm": 0.5 + s})
        lagged = skip or stale
        samples = []
        for i in range(3 if diverge else 2):
            t = [-1.0 - 0.1 * j for j in range(5)]
            r = [x + (0.25 if lagged else 0.0) for x in t]
            if diverge:
                r = [x + 0.03125 + (1.0 if s == start and i == 1 and j >= 3 else 0.0)
                     for j, x in enumerate(r)]  # fmt: skip
            samples.append(
                {"sample_index": 10 * s + i, "weight_version": served_version[s],
                 "response_tokens": [100 + j for j in range(5)],
                 "trainer_logp_bits": [_bits(x) for x in t],
                 "rollout_logp_bits": [_bits(x) for x in r],
                 "loss_mask": [1] * 5}  # fmt: skip
            )
        logp.append({"event": "rollout", "rollout_id": s, "samples": samples})
    for rank in (0, 1):
        _write(ev / f"trainer-syncs-r{rank}.jsonl", syncs)
        _write(ev / f"trainer-steps-r{rank}.jsonl", steps)
    _write(ev / "trainer-logp-r0.jsonl", logp)
    for tp in (0, 1):
        _write(ev / f"rollout-acks-tp{tp}-p{tp}.jsonl", acks)
    (run / "launch.json").write_text(json.dumps({"control": control}))
    return run


def test_evidence_valid_run_passes_checker(tmp_path):
    rep = multiupdate_evidence.build(synthetic_run(tmp_path), "trainer-be", "rollout-be")
    s = rep["summary"]
    assert s["updates"] == 3 and s["valid_updates"] == 3 and s["all_updates_valid"]
    assert s["every_rollout_on_trainer_policy"] and s["stale_or_lagged_steps"] == []
    assert s["checker_accepted"] and s["checker_pass"], s["checker_error"]
    assert s["kernel_mismatch_tokens"] == 0 and s["kernel_compared_tokens"] == 40
    steps = json.loads((tmp_path / "run-none/row54/steps.json").read_text())
    assert steps["schema"] == "kimi-k31.multiupdate.v1" and len(steps["rollouts"]) == 4


def test_evidence_flags_a_sample_that_diverges_alone(tmp_path):
    rep = multiupdate_evidence.build(synthetic_run(tmp_path, diverge=True), "t", "r")
    s = rep["summary"]
    assert s["checker_accepted"] and not s["checker_pass"]
    assert s["step0_mean_abs_diff"] == pytest.approx(0.03125)
    # only step 2's second sample stands out; the whole-step mean alone would hide which one
    assert list(s["outlier_samples"]) == ["2"]
    [[index, mean]] = s["outlier_samples"]["2"]
    assert index == 21 and mean == pytest.approx(0.03125 + 2 / 5)
    step2 = rep["steps"][2]
    assert step2["sample_mean_abs_diff_median"] == pytest.approx(0.03125)
    assert all(not x["outlier_samples"] for k, x in enumerate(rep["steps"]) if k != 2)


@pytest.mark.parametrize("control", ["stale_adapter", "skip_sync"])
def test_evidence_controls_detected_as_lag(tmp_path, control):
    rep = multiupdate_evidence.build(synthetic_run(tmp_path, control), "t", "r")
    s = rep["summary"]
    assert not s["checker_accepted"], "checker must refuse a stale rollout"
    assert s["stale_or_lagged_steps"] == [2, 3]
    assert not s["every_rollout_on_trainer_policy"]
    # lagged steps are not counted as kernel mismatch
    assert s["kernel_mismatch_tokens"] == 0 and s["kernel_compared_tokens"] == 20
    # from the first lagged sync on, no update reaches the rollout: a skipped sync has no
    # digest and no ack (two missing digests are not an ack), a stale one acks other bytes
    assert s["valid_updates"] == 1 and not s["all_updates_valid"]
    assert [u["rollout_acked_new_adapter"] for u in rep["updates"]] == [True, False, False]
    lagged = {x["step"]: x for x in rep["steps"]}
    if control == "skip_sync":
        assert [lagged[k]["version_lag"] for k in (2, 3)] == [1, 2]
        assert [lagged[k]["adapter_lag"] for k in (2, 3)] == [1, 2]
    else:
        # the label moves on, the bytes lag one version
        assert [lagged[k]["version_lag"] for k in (2, 3)] == [0, 0]
        assert [lagged[k]["adapter_lag"] for k in (2, 3)] == [1, 1]
        assert not lagged[2]["same_policy"] and lagged[2]["mismatched_tokens"] == 10


# -------------------------------------------------------------- rollout acks under rollout EP


def _ep_acks(tmp_path, monkeypatch, *, corrupt_rank: int | None = None) -> list[dict]:
    """Two EP ranks of SGLang's updater: each keeps its rows of the per-expert stack."""
    import torch

    stack = torch.arange(24, dtype=torch.float32).view(4, 2, 3)
    shared = torch.ones(2, 3)
    out = []
    for rank in range(2):

        class SchedulerWeightUpdaterManager:
            tp_rank = rank

            def __init__(self):
                self._lora_stash = {}

            def _local_rows_of_routed_expert_stack(self, key, tensor):
                return slice(self.tp_rank * 2, self.tp_rank * 2 + 2) if tensor.dim() == 3 else None

            def stash(self, name, tensor):
                rows = self._local_rows_of_routed_expert_stack(name, tensor)
                kept = tensor if rows is None else tensor[rows].clone()
                self._lora_stash.setdefault("lora", {})[name] = kept

            def _apply_lora_stash(self, expected):
                self._lora_stash = {}
                return True, "Success"

        d = tmp_path / str(rank)
        monkeypatch.setenv("RL_KERNEL_KIMI_K31_MULTIUPDATE_DIR", str(d))
        monkeypatch.setattr(obs, "_ROLLOUT", None)
        module = type("M", (), {})
        module.SchedulerWeightUpdaterManager = SchedulerWeightUpdaterManager
        obs._hook_sglang_updater(module)
        m = SchedulerWeightUpdaterManager()
        m.stash("experts.w1.lora_B", stack)
        m.stash("o_proj.lora_A", shared)
        if rank == corrupt_rank:
            m._lora_stash["lora"]["experts.w1.lora_B"][0, 0, 0] += 1
        assert m._apply_lora_stash(None) == (True, "Success")
        (f,) = d.glob("rollout-acks-*.jsonl")
        (ack,) = [json.loads(x) for x in f.read_text().splitlines()]
        out.append(ack)
    sent = {
        "experts.w1.lora_B": obs.sha256_tensor(stack),
        "o_proj.lora_A": obs.sha256_tensor(shared),
    }
    return [obs.policy_digest(sent), *out]


def test_ep_ranks_ack_the_adapter_the_trainer_sent(tmp_path, monkeypatch):
    sent, a, b = _ep_acks(tmp_path, monkeypatch)
    assert a["adapter_policy_digest"] == b["adapter_policy_digest"] == {"lora": sent}
    assert a["ep_rows"] == {"experts.w1.lora_B": [0, 2]}
    assert b["ep_rows"] == {"experts.w1.lora_B": [2, 4]}


def test_ep_rank_holding_other_rows_does_not_ack(tmp_path, monkeypatch):
    sent, a, b = _ep_acks(tmp_path, monkeypatch, corrupt_rank=1)
    assert a["adapter_policy_digest"] == {"lora": sent}
    assert b["adapter_policy_digest"] != {"lora": sent}
    assert b["ep_rows"] == {}
