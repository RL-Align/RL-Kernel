# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash I2 verl + mlite_actor GRPO training (RFC #1408 row 24, native part)."""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from rl_engine.integrations.hy41_flash.grpo_step_runner import (
    GrpoLossConfig,
    build_verl_grpo_batch,
    compute_clipped_grpo_loss,
    compute_grpo_group_advantages,
    run_hy41_grpo_step,
    slice_nested_response_logprobs,
)
from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
    MANIFEST_SCHEMA_VERSION,
    RFC1408_CANONICAL_ORIENTATION,
    RFC1408_MANIFEST_SCHEMA_VERSION,
    AdapterManifest,
    Hy41TrainingIntegrationError,
    audit_frozen_base_and_engram,
    build_expert_layer_lora_targets,
    compute_adapter_pair_checksum,
    compute_base_model_digest,
    compute_peft_adapter_digest,
    export_unmerged_lora_adapter,
    snapshot_frozen_digests,
    snapshot_lora_weights,
    validate_lora_target_names,
    verify_effective_lora_update,
    verify_frozen_weights_unchanged,
)
from rl_engine.integrations.hy41_flash.verl_mlite_actor import (
    Hy41VerlMliteActorConfig,
    assert_dsv4_verl_engine_isolated,
    build_verl_mlite_actor_engine,
)

_PRIMES = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179)


def _safetensors_available() -> bool:
    try:
        import safetensors  # noqa: F401

        return True
    except Exception:
        return False


def _verl_mlite_and_i1_available() -> bool:
    try:
        import megatron.lite  # noqa: F401
        import safetensors  # noqa: F401
        import verl  # noqa: F401
        import verl_mlite.engine.mlite_engine  # noqa: F401

        from rl_engine.integrations.hy41_flash import mlite_registry  # noqa: F401

        return True
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ToyLoraAdapter(nn.Module):
    def __init__(self, in_f: int, out_f: int, rank: int = 4) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.randn(rank, in_f) * 0.05)
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank))


class _ToyHy41FrozenModel(nn.Module):
    """Minimal CPU model exercising base + Engram freeze & LoRA export contracts."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Parameter(torch.randn(16, 8), requires_grad=False)
        self.engram_layer_weight = nn.Parameter(torch.randn(8, 8), requires_grad=False)
        self.register_buffer("engram_layer_lookup", torch.arange(16, dtype=torch.int32))
        self.q_a_adapter = _ToyLoraAdapter(8, 6, rank=4)
        self.linear_gate_adapter = _ToyLoraAdapter(8, 6, rank=4)

    def export_unmerged_lora_tensors(self, *, cpu: bool = True) -> dict[str, torch.Tensor]:
        del cpu
        return {
            "base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight": (
                self.q_a_adapter.lora_a.detach().cpu().contiguous()
            ),
            "base_model.model.model.layers.0.self_attn.q_a_proj.lora_B.weight": (
                self.q_a_adapter.lora_b.detach().cpu().contiguous()
            ),
            "base_model.model.model.layers.0.self_attn.linear_gate.lora_A.weight": (
                self.linear_gate_adapter.lora_a.detach().cpu().contiguous()
            ),
            "base_model.model.model.layers.0.self_attn.linear_gate.lora_B.weight": (
                self.linear_gate_adapter.lora_b.detach().cpu().contiguous()
            ),
        }


def test_hy41_i2_config_and_target_validation_negative_controls_cpu():
    """Verify I2 actor config enforces verl+mlite isolation and rejects DSv4/forbidden targets."""
    good_targets = (
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.linear_gate",
        "model.layers.1.mlp.routed_expert_down_proj",
        "model.layers.1.mlp.routed_expert_up_proj",
    )
    cfg = Hy41VerlMliteActorConfig(
        hf_model_path="/tmp/fake_ckpt",
        lora_targets=good_targets,
        lora_rank=4,
        lora_alpha=8.0,
    )
    assert cfg.to_verl_mlite_impl_cfg()["freeze_base_and_engram"] is True
    # Default actor preserves #1619's deterministic=True TF32-off FP32 boundary guard.
    assert cfg.full_determinism is False
    assert cfg.deterministic_fp32_boundaries is True
    assert cfg.to_verl_mlite_impl_cfg()["deterministic"] is True
    cfg_nondet = Hy41VerlMliteActorConfig(
        hf_model_path="/tmp/fake_ckpt",
        lora_targets=good_targets,
        deterministic_fp32_boundaries=False,
        full_determinism=False,
    )
    assert cfg_nondet.to_verl_mlite_impl_cfg()["deterministic"] is False
    cfg_full_det = Hy41VerlMliteActorConfig(
        hf_model_path="/tmp/fake_ckpt",
        lora_targets=good_targets,
        deterministic_fp32_boundaries=False,
        full_determinism=True,
    )
    assert cfg_full_det.to_verl_mlite_impl_cfg()["deterministic"] is True

    # Negative control 1: wrong strategy / DSv4 fallback / rlkernel backend refused.
    with pytest.raises(Hy41TrainingIntegrationError, match="strategy='mlite'"):
        Hy41VerlMliteActorConfig(
            hf_model_path="/tmp/fake", lora_targets=good_targets, strategy="rlkernel"
        )
    with pytest.raises(Hy41TrainingIntegrationError, match="dsv4"):
        Hy41VerlMliteActorConfig(
            hf_model_path="/tmp/fake",
            lora_targets=good_targets,
            custom_backend_module="rl_engine.integrations.dsv4.verl_engine",
        )
    with pytest.raises(Hy41TrainingIntegrationError, match="hy41_flash"):
        Hy41VerlMliteActorConfig(
            hf_model_path="/tmp/fake", lora_targets=good_targets, model_name="deepseek_v4"
        )
    with pytest.raises(Hy41TrainingIntegrationError, match="freeze_base_and_engram"):
        Hy41VerlMliteActorConfig(
            hf_model_path="/tmp/fake", lora_targets=good_targets, freeze_base_and_engram=False
        )

    # Negative control 1b: non-finite/non-positive hyperparameters & recompute forwarding.
    for bad_kwargs in (
        {"lora_alpha": float("nan")},
        {"lora_alpha": 0.0},
        {"lr": 0.0},
        {"lr": float("inf")},
        {"weight_decay": -0.1},
        {"clip_grad": -1.0},
        {"total_training_steps": 0},
    ):
        with pytest.raises(Hy41TrainingIntegrationError):
            Hy41VerlMliteActorConfig(
                hf_model_path="/tmp/fake", lora_targets=good_targets, **bad_kwargs
            )
    cfg_recomp = Hy41VerlMliteActorConfig(
        hf_model_path="/tmp/fake_ckpt",
        lora_targets=good_targets,
        recompute=("attention",),
    )
    assert cfg_recomp.to_verl_mlite_impl_cfg()["recompute"] == ("attention",)

    # Negative control 2: frozen/renamed/incomplete expert LoRA targets refused.
    for bad_target in (
        "model.layers.1.engram_layer.value_proj",
        "lm_head",
        "model.embed_tokens",
        "model.layers.0.self_attn.compressed_indexer.key_value_projection",
        "model.layers.1.mlp.gate",
        "model.layers.0.hc_attn_layer.hc_pre",
        "model.layers.0.self_attn.gate_proj",  # Transformers alias for linear_gate
        "model.layers.1.mlp.pre_expert_proj",  # Transformers alias for routed_expert_down_proj
        "model.layers.1.mlp.experts.gate_up_proj",  # packed experts forbidden
        "model.layers.00.self_attn.q_a_proj",  # leading zero rejected
        "model.layers.1.mlp.experts.00.gate_proj",  # leading zero rejected
    ):
        with pytest.raises(Hy41TrainingIntegrationError):
            validate_lora_target_names((bad_target,))

    # Incomplete / out-of-range expert target coverage rejected when n_routed_experts is given.
    with pytest.raises(Hy41TrainingIntegrationError, match="expert LoRA projections missing"):
        validate_lora_target_names(("model.layers.1.mlp.experts.0.gate_proj",), n_routed_experts=8)
    with pytest.raises(Hy41TrainingIntegrationError, match="n_routed_experts must be >= 1"):
        validate_lora_target_names(good_targets, n_routed_experts=0)

    # Complete expert layer target list validates cleanly; extra out-of-range expert is rejected.
    full_expert_targets = build_expert_layer_lora_targets(1, n_routed_experts=8)
    assert len(full_expert_targets) == 24
    assert (
        validate_lora_target_names(full_expert_targets, n_routed_experts=8) == full_expert_targets
    )
    with pytest.raises(Hy41TrainingIntegrationError, match="out-of-range expert LoRA"):
        validate_lora_target_names(
            full_expert_targets + ("model.layers.1.mlp.experts.8.gate_proj",),
            n_routed_experts=8,
        )


def test_hy41_i2_freeze_audit_effective_update_and_grpo_math_cpu():
    """Verify freeze audit, frozen digest check, zero-update rejection, and GRPO loss math."""
    model = _ToyHy41FrozenModel()
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=1e-2)

    report = audit_frozen_base_and_engram(
        model,
        opt,
        expected_targets=(
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.linear_gate",
        ),
    )
    assert report.trainable_lora_parameters == 4
    assert report.engram_parameters_frozen == 1
    assert report.optimizer_tracked_parameters == 4

    # Negative control: same count of expected_targets but wrong canonical target names rejected.
    with pytest.raises(Hy41TrainingIntegrationError, match="target set mismatch"):
        audit_frozen_base_and_engram(
            model,
            opt,
            expected_targets=(
                "model.layers.0.self_attn.q_a_proj",
                "model.layers.0.self_attn.o_proj",
            ),
        )

    # Negative control: frozen base parameter aliased to trainable LoRA parameter rejected!
    aliased_model = _ToyHy41FrozenModel()
    aliased_model.embed = aliased_model.q_a_adapter.lora_a
    with pytest.raises(Hy41TrainingIntegrationError, match="Parameter alias violation"):
        audit_frozen_base_and_engram(aliased_model)

    # Positive control: 0-D scalar buffer hashes cleanly in compute_base_model_digest.
    model.register_buffer("scalar_step_buf", torch.tensor(7, dtype=torch.int64))
    assert len(compute_base_model_digest(model)) == 64

    # Negative control: trainable Engram leak detected immediately.
    model.engram_layer_weight.requires_grad_(True)
    with pytest.raises(Hy41TrainingIntegrationError, match="Engram parameters must stay frozen"):
        audit_frozen_base_and_engram(model, opt)
    model.engram_layer_weight.requires_grad_(False)

    # Negative control: base parameter leaked into optimizer detected immediately.
    bad_opt = torch.optim.AdamW(lora_params + [model.embed], lr=1e-2)
    with pytest.raises(Hy41TrainingIntegrationError, match="frozen base/Engram parameter"):
        audit_frozen_base_and_engram(model, bad_opt)

    # Negative control: zero effective LoRA update rejected.
    frozen_before = snapshot_frozen_digests(model)
    lora_before = snapshot_lora_weights(model)
    verify_frozen_weights_unchanged(model, frozen_before)
    with pytest.raises(Hy41TrainingIntegrationError, match="Zero effective LoRA update"):
        verify_effective_lora_update(model, lora_before)

    # Negative control: moving ONLY A while B == 0 leaves effective delta (B @ A) == 0 -> rejected!
    with torch.no_grad():
        model.q_a_adapter.lora_a.add_(0.25)
    with pytest.raises(Hy41TrainingIntegrationError, match="Zero effective LoRA update"):
        verify_effective_lora_update(model, lora_before)

    # Positive control: moving LoRA B changes effective delta B @ A -> passes!
    with torch.no_grad():
        model.q_a_adapter.lora_b.add_(0.01)
    deltas = verify_effective_lora_update(model, lora_before)
    assert deltas["base_model.model.model.layers.0.self_attn.q_a_proj.lora_B.weight"] > 0.005

    # Negative control: cancelling scale (A *= 2, B *= 0.5) leaves B @ A unchanged -> rejected!
    lora_mid = snapshot_lora_weights(model)
    with torch.no_grad():
        model.q_a_adapter.lora_a.mul_(2.0)
        model.q_a_adapter.lora_b.mul_(0.5)
    with pytest.raises(Hy41TrainingIntegrationError, match="Zero effective LoRA update"):
        verify_effective_lora_update(model, lora_mid)

    # Negative control: mutating frozen base weight caught by digest check.
    with torch.no_grad():
        model.embed.add_(1e-4)
    with pytest.raises(Hy41TrainingIntegrationError, match="mutated"):
        verify_frozen_weights_unchanged(model, frozen_before)

    # GRPO group advantage + multi-prompt sign preservation + left-shifted nested slicing checks.
    adv = compute_grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert torch.allclose(adv.mean(), torch.tensor(0.0), atol=1e-6)
    with pytest.raises(Hy41TrainingIntegrationError, match="all-zero advantages"):
        compute_grpo_group_advantages([1.0, 1.0, 1.0, 1.0])

    # Multi-prompt regression test: prompt A has rewards [10, 8], prompt B has [2, 0].
    # Batch-wide normalization would make 8.0 positive (+0.78) and 2.0 negative (-0.78)!
    # Per-prompt-group normalization MUST preserve intra-prompt signs: [+, -, +, -].
    mp_adv = compute_grpo_group_advantages(
        [10.0, 8.0, 2.0, 0.0], group_ids=["prompt_A", "prompt_A", "prompt_B", "prompt_B"]
    )
    assert float(mp_adv[0]) > 0.0 and float(mp_adv[1]) < 0.0
    assert float(mp_adv[2]) > 0.0 and float(mp_adv[3]) < 0.0
    assert torch.allclose(mp_adv[:2].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(mp_adv[2:].mean(), torch.tensor(0.0), atol=1e-6)

    # Interleaved prompt groups produce the exact same per-prompt advantages.
    interleaved = compute_grpo_group_advantages(
        [10.0, 2.0, 8.0, 0.0], group_ids=["prompt_A", "prompt_B", "prompt_A", "prompt_B"]
    )
    assert torch.allclose(interleaved, torch.tensor([mp_adv[0], mp_adv[2], mp_adv[1], mp_adv[3]]))

    # Single-trajectory prompt group and invalid eps must fail closed.
    with pytest.raises(Hy41TrainingIntegrationError, match="requires at least 2 trajectories"):
        compute_grpo_group_advantages([1.0, 0.0], group_ids=["prompt_A", "prompt_B"])
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(Hy41TrainingIntegrationError, match="eps must be finite > 0"):
            compute_grpo_group_advantages([1.0, 0.0], eps=bad_eps)

    flat_lp = torch.arange(15, dtype=torch.float32)  # seq0: p=3,r=4 (7); seq1: p=5,r=3 (8)
    sliced = slice_nested_response_logprobs(flat_lp, [3, 5], [4, 3])
    assert sliced.shape == (2, 4)
    assert sliced[0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert sliced[1].tolist() == [11.0, 12.0, 13.0, 0.0]
    # Negative controls: max_response_len < max(response_lens) and mismatched jagged offsets.
    with pytest.raises(Hy41TrainingIntegrationError, match="smaller than max"):
        slice_nested_response_logprobs(flat_lp, [3, 5], [4, 3], max_response_len=2)
    jagged_lp = torch.nested.as_nested_tensor(
        [torch.arange(7, dtype=torch.float32), torch.arange(8, dtype=torch.float32)],
        layout=torch.jagged,
    )
    with pytest.raises(Hy41TrainingIntegrationError, match="jagged sequence lengths"):
        slice_nested_response_logprobs(jagged_lp, [4, 4], [4, 3])

    # GrpoLossConfig validation rejects NaN/Inf/non-positive parameters.
    for bad_cfg in (
        {"clip_ratio": float("nan")},
        {"clip_ratio": 0.0},
        {"entropy_coeff": float("inf")},
        {"advantage_eps": 0.0},
    ):
        with pytest.raises(Hy41TrainingIntegrationError):
            GrpoLossConfig(**bad_cfg)

    # Clipped GRPO loss refuses detached actor_log_probs, shape mismatches, NaN/inf active entries,
    # handles inf in masked-out padding slots without NaN, and measures binding clipping.
    old_lp = torch.tensor([[-1.0, -2.0], [-1.5, float("inf")]])
    actor_lp = torch.tensor([[-1.0, -2.0], [-1.5, -0.5]], requires_grad=True)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    adv_mat = torch.tensor([[1.0, 1.0], [-1.0, float("nan")]])
    loss, metrics = compute_clipped_grpo_loss(
        actor_log_probs=actor_lp, old_log_probs=old_lp, advantages=adv_mat, response_mask=mask
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert actor_lp.grad is not None and torch.isfinite(actor_lp.grad).all()
    assert float(actor_lp.grad.abs().max().item()) > 0.0
    assert abs(metrics["actor/ppo_kl"]) < 1e-6
    assert "actor/total_loss" in metrics

    # Binding clipfrac: ratio > 1+eps with negative advantage is NOT clipped (surr1 < surr2).
    actor_high = torch.tensor([[-0.5, -0.5]], requires_grad=True)
    old_low = torch.tensor([[-1.5, -1.5]])
    _, m_neg = compute_clipped_grpo_loss(
        actor_log_probs=actor_high,
        old_log_probs=old_low,
        advantages=torch.tensor([[-1.0, -1.0]]),
        response_mask=torch.ones(1, 2),
        clip_ratio=0.2,
    )
    assert m_neg["actor/pg_clipfrac"] == 0.0
    _, m_pos = compute_clipped_grpo_loss(
        actor_log_probs=actor_high,
        old_log_probs=old_low,
        advantages=torch.tensor([[1.0, 1.0]]),
        response_mask=torch.ones(1, 2),
        clip_ratio=0.2,
    )
    assert m_pos["actor/pg_clipfrac"] == 1.0

    with pytest.raises(Hy41TrainingIntegrationError, match="shape mismatch"):
        compute_clipped_grpo_loss(
            actor_log_probs=actor_lp,
            old_log_probs=old_lp[:1],
            advantages=adv_mat,
            response_mask=mask,
        )
    with pytest.raises(Hy41TrainingIntegrationError, match="must require gradients"):
        compute_clipped_grpo_loss(
            actor_log_probs=old_lp.detach(),
            old_log_probs=old_lp,
            advantages=adv_mat,
            response_mask=mask,
        )


@pytest.mark.skipif(not _safetensors_available(), reason="requires safetensors")
def test_hy41_i2_peft_adapter_export_manifest_and_digest_cpu(tmp_path: Path):
    """Exported PEFT adapter has valid manifest and exact SHA-256 matching PR #1470."""
    model = _ToyHy41FrozenModel()
    with torch.no_grad():
        model.q_a_adapter.lora_b.fill_(0.02)
    base_digest = compute_base_model_digest(model)
    out_dir = tmp_path / "adapter_v1"
    manifest = export_unmerged_lora_adapter(
        model,
        out_dir,
        adapter_version=1,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest=base_digest,
        config_fingerprint="cfg-fp-test",
        global_step=1,
    )
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.schema_version != RFC1408_MANIFEST_SCHEMA_VERSION
    assert manifest.adapter_dtype == "bf16"
    assert manifest.unmerged is True
    assert manifest.adapter_version == 1
    assert manifest.adapter_digest == compute_peft_adapter_digest(out_dir)
    loaded = AdapterManifest.load(out_dir / "adapter_manifest.json")
    assert loaded == manifest

    # Converter emits #1504's RFC #1408 entries schema using canonical #1504 adapter_pair_checksum.
    from safetensors.torch import load_file

    saved_tensors = load_file(str(out_dir / "adapter_model.safetensors"))
    rfc_dict = manifest.to_rfc1408_manifest_dict(shard="tp0")
    assert rfc_dict["schema_version"] == RFC1408_MANIFEST_SCHEMA_VERSION
    assert rfc_dict["frozen_base_digest"] == base_digest
    assert rfc_dict["adapter_digest"] == manifest.adapter_digest
    assert rfc_dict["version"] == 1
    assert len(rfc_dict["entries"]) == 2
    for entry in rfc_dict["entries"]:
        assert entry["dtype"] == "bf16"
        assert entry["orientation"] == RFC1408_CANONICAL_ORIENTATION
        assert entry["unmerged"] is True
        assert entry["shard"] == "tp0"
        assert entry["layer"] == 0
        assert entry["shape"] == [6, 8]
        target = entry["target"]
        a_t = saved_tensors[f"base_model.model.{target}.lora_A.weight"]
        b_t = saved_tensors[f"base_model.model.{target}.lora_B.weight"]
        # Verify exact #1504 adapter_pair_checksum byte format!
        h = hashlib.sha256()
        for tag, t in ((b"A:", a_t), (b"B:", b_t)):
            t_cpu = t.detach().contiguous().cpu()
            h.update(tag)
            h.update(str(tuple(t_cpu.shape)).encode("ascii"))
            h.update(str(t_cpu.dtype).encode("ascii"))
            h.update(t_cpu.view(torch.uint8).numpy().tobytes())
        expected_1504_sum = h.hexdigest()
        assert entry["checksum"] == expected_1504_sum
        assert compute_adapter_pair_checksum(a_t, b_t) == expected_1504_sum

    # Negative control: mixed-dtype export with dtype=None fails closed before writing files!
    class _MixedDtypeToyModel(_ToyHy41FrozenModel):
        def export_unmerged_lora_tensors(self, *, cpu: bool = True) -> dict[str, torch.Tensor]:
            tensors = super().export_unmerged_lora_tensors(cpu=cpu)
            k_a = "base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight"
            tensors[k_a] = tensors[k_a].to(torch.bfloat16)
            return tensors

    mixed_dir = tmp_path / "mixed_dtype_bad"
    with pytest.raises(Hy41TrainingIntegrationError, match="Mixed LoRA tensor dtypes"):
        export_unmerged_lora_adapter(
            _MixedDtypeToyModel(),
            mixed_dir,
            adapter_version=2,
            lora_rank=4,
            lora_alpha=8.0,
            base_model_digest=base_digest,
            config_fingerprint="cfg-fp-test",
            global_step=2,
            dtype=None,
        )
    assert not (mixed_dir / "adapter_model.safetensors").exists()

    # PEFT export manifest loader rejects #1504's schema_version, string "false", and bad rank.
    with pytest.raises(Hy41TrainingIntegrationError, match="Unsupported adapter manifest schema"):
        AdapterManifest.from_dict(rfc_dict)
    bad_unmerged = manifest.to_dict()
    bad_unmerged["unmerged"] = "false"
    with pytest.raises(Hy41TrainingIntegrationError, match="unmerged=True"):
        AdapterManifest.from_dict(bad_unmerged)
    bad_rank = manifest.to_dict()
    bad_rank["lora_rank"] = 16
    with pytest.raises(Hy41TrainingIntegrationError, match="LoRA rank mismatch"):
        AdapterManifest.from_dict(bad_rank)
    with pytest.raises(Hy41TrainingIntegrationError, match="LoRA rank mismatch"):
        export_unmerged_lora_adapter(
            model,
            tmp_path / "wrong_rank",
            adapter_version=1,
            lora_rank=16,
            lora_alpha=8.0,
            base_model_digest=base_digest,
            config_fingerprint="cfg-fp-test",
            global_step=1,
        )

    peft_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert peft_cfg["modules_to_save"] is None
    assert peft_cfg["peft_type"] == "LORA"
    assert set(peft_cfg["target_modules"]) == {
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.linear_gate",
    }


@pytest.mark.skipif(not _safetensors_available(), reason="requires safetensors")
def test_hy41_i2_export_runs_1470_check_adapter_on_model_config_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify export_unmerged_lora_adapter resolves model.config and rejects bad shapes/layers."""
    import sys
    import types

    # Build a faithful #1470 lora_targets contract (or use real #1470 if co-installed).
    calls: list[dict[str, Any]] = []
    try:
        from rl_engine.integrations.hy41_flash import lora_targets as real_lt

        orig_check = real_lt.check_adapter

        def _spy_check(layout, shapes, peft_config=None):
            calls.append({"layout": layout, "shapes": dict(shapes)})
            return orig_check(layout, shapes, peft_config)

        monkeypatch.setattr(real_lt, "check_adapter", _spy_check)
    except ImportError:
        fake_lt = types.ModuleType("rl_engine.integrations.hy41_flash.lora_targets")

        class _LoraTargetError(ValueError):
            pass

        class _FlashLoraLayout:
            def __init__(self, hidden: int, q_rank: int, dense: tuple[bool, ...]) -> None:
                self.hidden = hidden
                self.q_rank = q_rank
                self.dense = dense

            @classmethod
            def from_config(cls, cfg: Any) -> _FlashLoraLayout:
                get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
                kinds = get("mlp_layer_types")
                return cls(
                    hidden=int(get("hidden_size")),
                    q_rank=int(get("q_lora_rank")),
                    dense=tuple(k == "dense" for k in kinds),
                )

        def _check_adapter(layout, shapes, peft_config=None):
            del peft_config
            calls.append({"layout": layout, "shapes": dict(shapes)})
            for key, shape in shapes.items():
                if key.endswith("layers.0.self_attn.q_a_proj.lora_A.weight"):
                    if tuple(shape)[1] != layout.hidden:
                        raise _LoraTargetError(f"bad lora_A in_features {shape}")
                if key.endswith("layers.0.self_attn.q_a_proj.lora_B.weight"):
                    if tuple(shape)[0] != layout.q_rank:
                        raise _LoraTargetError(f"bad lora_B out_features {shape}")
                if ".layers.1.mlp.gate_proj." in key and not layout.dense[1]:
                    raise _LoraTargetError("dense mlp.gate_proj refused on MoE layer 1")
                if ".layers.0.mlp.routed_expert_down_proj." in key and layout.dense[0]:
                    raise _LoraTargetError("MoE routed_expert_down_proj refused on dense layer 0")
            return []

        fake_lt.LoraTargetError = _LoraTargetError  # type: ignore[attr-defined]
        fake_lt.FlashLoraLayout = _FlashLoraLayout  # type: ignore[attr-defined]
        fake_lt.check_adapter = _check_adapter  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "rl_engine.integrations.hy41_flash.lora_targets", fake_lt)

    class _CfgObj:
        """Mimics #1619 Hy41FlashModel.config attributes (no .cfg / .raw_text_config)."""

        num_hidden_layers = 2
        layer_types = ("indexed_attention", "sliding_attention")
        mlp_layer_types = ("dense", "sparse")
        hidden_size = 8
        q_lora_rank = 6
        kv_lora_rank = 4
        qk_rope_head_dim = 4
        qk_nope_head_dim = 2
        swa_qk_nope_head_dim = 2
        v_head_dim = 3
        swa_v_head_dim = 3
        num_attention_heads = 2
        swa_num_attention_heads = 2
        intermediate_size = 16
        moe_intermediate_size = 8
        n_shared_experts = 1
        routed_expert_hidden_size = 8
        n_routed_experts = 4

    class _ConfigurableToyModel(_ToyHy41FrozenModel):
        def __init__(self, extra_tensors: dict[str, torch.Tensor] | None = None) -> None:
            super().__init__()
            self.config = _CfgObj()
            self._extra = extra_tensors

        def export_unmerged_lora_tensors(self, *, cpu: bool = True) -> dict[str, torch.Tensor]:
            if self._extra is not None:
                return self._extra
            return super().export_unmerged_lora_tensors(cpu=cpu)

    # 1. Valid model.config + valid shapes passes AND genuinely invokes check_adapter().
    good_model = _ConfigurableToyModel()
    export_unmerged_lora_adapter(
        good_model,
        tmp_path / "good",
        adapter_version=1,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest="a" * 64,
        config_fingerprint="fp",
        global_step=1,
    )
    assert len(calls) == 1

    # 2. Bad shape (wrong out_features for q_a_proj: 12 != q_lora_rank=6) is rejected!
    bad_shape_model = _ConfigurableToyModel(
        {
            "base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight": torch.randn(4, 8),
            "base_model.model.model.layers.0.self_attn.q_a_proj.lora_B.weight": torch.randn(12, 4),
        }
    )
    with pytest.raises(Hy41TrainingIntegrationError, match="Rollout adapter layout validation"):
        export_unmerged_lora_adapter(
            bad_shape_model,
            tmp_path / "bad_shape",
            adapter_version=1,
            lora_rank=4,
            lora_alpha=8.0,
            base_model_digest="a" * 64,
            config_fingerprint="fp",
            global_step=1,
        )
    assert not (tmp_path / "bad_shape" / "adapter_model.safetensors").exists()

    # 3. Wrong layer kind (dense mlp.gate_proj on MoE layer 1) is rejected!
    bad_layer_model = _ConfigurableToyModel(
        {
            "base_model.model.model.layers.1.mlp.gate_proj.lora_A.weight": torch.randn(4, 8),
            "base_model.model.model.layers.1.mlp.gate_proj.lora_B.weight": torch.randn(16, 4),
        }
    )
    with pytest.raises(Hy41TrainingIntegrationError, match="Rollout adapter layout validation"):
        export_unmerged_lora_adapter(
            bad_layer_model,
            tmp_path / "bad_layer",
            adapter_version=1,
            lora_rank=4,
            lora_alpha=8.0,
            base_model_digest="a" * 64,
            config_fingerprint="fp",
            global_step=1,
        )


def _write_reduced_f4_f12_checkpoint(root: Path, *, layout: str = "F4") -> dict[str, Any]:
    from safetensors.torch import save_file

    from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig
    from rl_engine.integrations.hy41_flash.mlite_model import Hy41FlashModel

    if layout == "F4":
        layer_types = ["deepseek_sparse_attention"] * 2 + ["sliding_attention"] * 2
        engram_ids = [2]
        n_experts, top_k = 8, 4
    else:
        layer_types = (
            ["deepseek_sparse_attention"] * 2
            + ["sliding_attention"] * 3
            + ["deepseek_sparse_attention"]
            + ["sliding_attention"] * 3
            + ["deepseek_sparse_attention"]
            + ["sliding_attention"] * 2
        )
        engram_ids = [2, 12]
        n_experts, top_k = 16, 4

    num_layers = len(layer_types)
    text_cfg = {
        "model_type": "hy_v4_flash",
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "routed_expert_hidden_size": 64,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "swa_num_attention_heads": 4,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 64,
        "v_head_dim": 64,
        "swa_qk_nope_head_dim": 32,
        "swa_qk_rope_head_dim": 64,
        "swa_v_head_dim": 64,
        "layer_types": layer_types,
        "mlp_layer_types": ["dense"] + ["sparse"] * (num_layers - 1),
        "first_k_dense_replace": 1,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": top_k,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": True,
        "swiglu_limit": 10.0,
        "sliding_window": 512,
        "index_topk": 2048,
        "index_head_dim": 32,
        "index_n_heads": 4,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 512,
        "enable_ihc": True,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "gated_mla": True,
        "learnable_sink": True,
        "sandwich_norm": True,
        "enable_lm_head_fp32": True,
        "engram_layer_ids": engram_ids,
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 32,
        "engram_n_head_per_ngram": 8,
        "engram_layer_head_vocab_sizes": {
            str(lid): [list(_PRIMES[:8]), list(_PRIMES[8:])] for lid in engram_ids
        },
        "engram_pad_id": 0,
        "engram_seed": 0,
        "engram_lookup_table_size": 512,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "deepseek_sparse_attention": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
        },
    }
    raw_cfg = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": text_cfg,
        "vision_config": {"model_type": "hy_v4_flash", "hidden_size": 64},
        "tie_word_embeddings": False,
    }
    cfg = Hy41FlashConfig.from_hf_dict(raw_cfg)
    model = Hy41FlashModel(cfg)
    weights: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype == torch.int32:
            weights[name] = torch.arange(tensor.numel(), dtype=torch.int32).reshape_as(tensor)
            continue
        h = hashlib.sha256(f"{layout}:{name}".encode()).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)
        if name.endswith("weight") and "norm" in name:
            val = torch.ones(tensor.shape, dtype=torch.float32)
        elif name.endswith("hc_scale") or name.endswith("hc_head_scale"):
            val = torch.ones(tensor.shape, dtype=torch.float32)
        else:
            val = torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * 0.05
        weights[name] = val.to(tensor.dtype).contiguous()
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    save_file(weights, str(root / "model.safetensors"), metadata={"format": "pt"})
    return raw_cfg


@pytest.mark.skipif(
    not (_verl_mlite_and_i1_available() and torch.cuda.is_available()),
    reason="requires real verl, verl_mlite, I1 mlite_registry (row 23), and CUDA GPU",
)
@pytest.mark.parametrize("layout", ["F4", "F12"])
def test_hy41_i2_real_verl_mlite_grpo_step_and_negative_controls_gpu(tmp_path: Path, layout: str):
    """Run real verl + MegatronLiteEngine GRPO step on GPU (F4 & F12) + negative controls."""
    import torch.distributed as dist

    from rl_engine.integrations.hy41_flash.mlite_registry import unregister_hy41_mlite_model

    ckpt_dir = tmp_path / f"ckpt_{layout.lower()}"
    raw_cfg = _write_reduced_f4_f12_checkpoint(ckpt_dir, layout=layout)
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])

    started_pg = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True

        # Complete per-expert layer coverage + MLA/linear_gate/routed_expert_{down,up}_proj.
        lora_targets = (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.linear_gate",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.1.mlp.routed_expert_up_proj",
        ) + build_expert_layer_lora_targets(1, n_routed_experts=n_experts)

        actor_cfg = Hy41VerlMliteActorConfig(
            hf_model_path=str(ckpt_dir),
            lora_targets=lora_targets,
            lora_rank=4,
            lora_alpha=8.0,
            lr=1e-2,
            weight_decay=0.0,
            clip_grad=1.0,
            total_training_steps=4,
            dtype="bfloat16",
            n_routed_experts=n_experts,
        )
        engine = build_verl_mlite_actor_engine(actor_cfg, initialize=True)
        assert_dsv4_verl_engine_isolated()

        # Verify registered HF AutoConfig class is module-scoped (pickle + deepcopy safe for Ray)
        # and accepts arbitrary Mapping instances (e.g. Hydra DictConfig) for text_config.
        import copy
        import pickle
        import types

        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(str(ckpt_dir))
        assert pickle.loads(pickle.dumps(hf_cfg)).to_dict() == hf_cfg.to_dict()
        assert copy.deepcopy(hf_cfg).to_dict() == hf_cfg.to_dict()
        hf_from_mapping = type(hf_cfg)(
            text_config=types.MappingProxyType({"hidden_size": 128, "vocab_size": 512})
        )
        assert hf_from_mapping.text_config.hidden_size == 128
        # Verify #1619 deterministic TF32-off guard remained ON by default on the built model!
        assert engine.module.deterministic is True

        # Multi-prompt GRPO batch (2 prompts x 2 responses = 4 trajectories) split across
        # micro_batch_size=2 (2 real microbatches) to test BOTH per-prompt group normalization
        # and multi-microbatch gradient / metric parity on GPU!
        p0 = [5, 12, 27, 44, 61]
        p1 = [9, 18, 33, 52]
        prompts_4 = [p0, p0, p1, p1]
        resps_4 = [
            [71, 84, 95, 102, 118, 129],
            [72, 85, 96, 103, 119],
            [63, 77, 88, 99, 111],
            [64, 78, 89, 100],
        ]
        rewards_4 = [10.0, 8.0, 2.0, 0.0]

        # Negative controls on build_verl_grpo_batch: zero-active microbatch & invalid temperature.
        with pytest.raises(Hy41TrainingIntegrationError, match="zero active tokens"):
            build_verl_grpo_batch(
                prompt_ids_list=prompts_4,
                response_ids_list=resps_4,
                rewards=rewards_4,
                micro_batch_size=2,
                response_masks=[[1.0] * 6, [1.0] * 5, [0.0] * 5, [0.0] * 4],
            )
        with pytest.raises(Hy41TrainingIntegrationError, match="temperature must be finite > 0"):
            build_verl_grpo_batch(
                prompt_ids_list=prompts_4,
                response_ids_list=resps_4,
                rewards=rewards_4,
                temperature=0.0,
            )

        batch_mb1 = build_verl_grpo_batch(
            prompt_ids_list=prompts_4,
            response_ids_list=resps_4,
            rewards=rewards_4,
            micro_batch_size=4,
            temperature=1.0,
        )
        batch = build_verl_grpo_batch(
            prompt_ids_list=prompts_4,
            response_ids_list=resps_4,
            rewards=rewards_4,
            micro_batch_size=2,
            temperature=1.0,
        )
        # Verify per-prompt-group advantage signs [+, -, +, -] (not batch-wide [+, +, -, -]).
        assert float(batch["advantages"][0, 0]) > 0.0
        assert float(batch["advantages"][1, 0]) < 0.0
        assert float(batch["advantages"][2, 0]) > 0.0
        assert float(batch["advantages"][3, 0]) < 0.0

        # Regression check: single-microbatch (M=1) vs multi-microbatch (M=2 with unequal token
        # counts 11 vs 9) must yield matching gradient norms (verifies batch_num_tokens scaling).
        if layout == "F4":
            saved_lora = {
                n: p.detach().clone()
                for n, p in engine.module.named_parameters()
                if p.requires_grad
            }
            saved_opt = copy.deepcopy(engine.handle._optimizer.state_dict())
            res_mb1 = run_hy41_grpo_step(
                engine,
                batch_mb1,
                step=1,
                lora_rank=actor_cfg.lora_rank,
                lora_alpha=actor_cfg.lora_alpha,
                n_routed_experts=n_experts,
                loss_cfg=GrpoLossConfig(clip_ratio=0.2),
                expected_lora_targets=lora_targets,
            )
            mb1_grad_norm = res_mb1.grad_norm
            mb1_loss = res_mb1.loss
            # Restore exact initial LoRA weights & optimizer state before running M=2!
            with torch.no_grad():
                for n, p in engine.module.named_parameters():
                    if n in saved_lora:
                        p.copy_(saved_lora[n])
            engine.handle._optimizer.load_state_dict(saved_opt)
            if getattr(engine.handle, "_lr_scheduler", None) is not None:
                engine.handle._lr_scheduler.last_epoch = 0

        # Negative control: bypassed old-policy recompute must fail closed.
        with pytest.raises(Hy41TrainingIntegrationError, match="Bypassed old-policy"):
            run_hy41_grpo_step(engine, batch, recompute_old_log_probs=False)

        # Negative control: pre-injected old_log_probs must fail closed.
        injected = batch.clone(recurse=False)
        injected["old_log_probs"] = torch.zeros(4, 6, dtype=torch.float32)
        with pytest.raises(Hy41TrainingIntegrationError, match="Pre-injected"):
            run_hy41_grpo_step(engine, injected)

        # Positive control: real 2-pass multi-microbatch GRPO step + frozen check + PEFT export.
        adapter_dir = tmp_path / f"adapter_v1_{layout.lower()}"
        res = run_hy41_grpo_step(
            engine,
            batch,
            step=1,
            adapter_export_dir=adapter_dir,
            adapter_version=1,
            lora_rank=actor_cfg.lora_rank,
            lora_alpha=actor_cfg.lora_alpha,
            n_routed_experts=n_experts,
            loss_cfg=GrpoLossConfig(clip_ratio=0.2),
            expected_lora_targets=lora_targets,
        )
        assert res.old_log_probs.shape == (4, 6)
        assert res.actor_log_probs.shape == (4, 6)
        assert res.adapter_manifest is not None
        assert res.adapter_manifest.schema_version == MANIFEST_SCHEMA_VERSION
        assert res.adapter_manifest.adapter_dtype == "bf16"
        assert res.adapter_manifest.unmerged is True
        assert res.adapter_manifest.adapter_digest == compute_peft_adapter_digest(adapter_dir)
        assert res.lora_max_abs_delta > 0.0
        assert res.grad_norm > 0.0
        assert res.old_vs_actor_max_abs_diff < 1e-4
        assert res.old_policy_capture_id != res.grad_actor_capture_id
        assert res.freeze_audit.engram_parameters_frozen > 0
        if layout == "F4":
            assert abs(res.loss - mb1_loss) < 1e-4
            rel_gn = abs(res.grad_norm - mb1_grad_norm) / max(mb1_grad_norm, 1e-6)
            assert rel_gn < 2e-2, f"M=1 grad_norm={mb1_grad_norm} vs M=2 grad_norm={res.grad_norm}"

        # Negative control: non-finite grad_norm must fail closed BEFORE lr_scheduler_step().
        orig_opt_step = engine.optimizer_step
        orig_sched_step = engine.lr_scheduler_step
        sched_calls = 0

        def _spy_sched() -> None:
            nonlocal sched_calls
            sched_calls += 1
            orig_sched_step()

        engine.optimizer_step = lambda: float("inf")
        engine.lr_scheduler_step = _spy_sched
        try:
            with pytest.raises(Hy41TrainingIntegrationError, match="Non-finite gradient norm"):
                run_hy41_grpo_step(
                    engine,
                    batch,
                    step=2,
                    lora_rank=actor_cfg.lora_rank,
                    lora_alpha=actor_cfg.lora_alpha,
                    expected_lora_targets=lora_targets,
                )
            assert sched_calls == 0
        finally:
            engine.optimizer_step = orig_opt_step
            engine.lr_scheduler_step = orig_sched_step

        # Negative control: zero LR produces zero effective update -> fail closed.
        for pg in engine.handle._optimizer.param_groups:
            pg["lr"] = 0.0
        with pytest.raises(Hy41TrainingIntegrationError, match="Zero effective LoRA update"):
            run_hy41_grpo_step(
                engine,
                batch,
                step=2,
                lora_rank=actor_cfg.lora_rank,
                lora_alpha=actor_cfg.lora_alpha,
                expected_lora_targets=lora_targets,
            )
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


def _verl_only_available() -> bool:
    try:
        import tensordict  # noqa: F401
        import verl  # noqa: F401

        return True
    except Exception:
        return False


@pytest.mark.skipif(not _verl_only_available(), reason="requires verl and tensordict")
def test_hy41_i2_grpo_step_missing_metadata_and_reordered_fallback_negative_controls():
    """Verify fail-closed scaling metadata checks and reordered-input fallback rejection."""
    import contextlib
    import types

    from verl.utils import tensordict_utils as tu

    class _StubEngine:
        """Minimal engine exercising run_hy41_grpo_step microbatch metadata & order guards."""

        def __init__(
            self,
            *,
            supply_bnt: bool = True,
            supply_dp: bool = True,
            bnt_override: float | None = None,
            mb_order: tuple[tuple[int, ...], ...] = ((0, 1), (2, 3)),
            drop_sample_indices: bool = False,
            omit_model_output_logprobs: bool = True,
        ) -> None:
            self.module = _ToyHy41FrozenModel()
            with torch.no_grad():
                self.module.q_a_adapter.lora_b.fill_(0.05)
                self.module.linear_gate_adapter.lora_b.fill_(0.05)
            lora_params = [p for p in self.module.parameters() if p.requires_grad]
            self._opt = torch.optim.AdamW(lora_params, lr=1e-2)
            self.handle = types.SimpleNamespace(_optimizer=self._opt, _extras={})
            self.supply_bnt = supply_bnt
            self.supply_dp = supply_dp
            self.bnt_override = bnt_override
            self.mb_order = mb_order
            self.drop_sample_indices = drop_sample_indices
            self.omit_model_output_logprobs = omit_model_output_logprobs

        @contextlib.contextmanager
        def eval_mode(self):
            with torch.no_grad():
                yield

        @contextlib.contextmanager
        def train_mode(self):
            with torch.enable_grad():
                yield

        def optimizer_zero_grad(self) -> None:
            self._opt.zero_grad(set_to_none=True)

        def optimizer_step(self) -> float:
            self._opt.step()
            return 1.0

        def lr_scheduler_step(self) -> None:
            pass

        def _fake_nested_lp(self, data: Any, *, require_grad: bool) -> torch.Tensor:
            rows = []
            scale = (
                self.module.q_a_adapter.lora_b.sum() * 1e-3
                if require_grad
                else torch.tensor(0.0, dtype=torch.float32)
            )
            for idx in range(int(data.batch_size[0])):
                seq_len = int(data["input_ids"][idx].numel())
                row = torch.full((seq_len,), -1.0, dtype=torch.float32) + scale
                rows.append(row)
            return torch.nested.as_nested_tensor(rows, layout=torch.jagged)

        def forward_backward_batch(
            self, data: Any, loss_function=None, forward_only: bool = False
        ) -> dict[str, Any]:
            if forward_only:
                return {
                    "model_output": {"log_probs": self._fake_nested_lp(data, require_grad=False)}
                }

            total_tokens = float(data["padded_response_mask"].sum().item())
            for row_ids in self.mb_order:
                mb = data[list(row_ids)].clone(recurse=False)
                if self.drop_sample_indices and "_hy41_sample_indices" in mb.keys():
                    del mb["_hy41_sample_indices"]
                if self.supply_bnt:
                    tu.assign_non_tensor(
                        mb,
                        batch_num_tokens=(
                            total_tokens if self.bnt_override is None else self.bnt_override
                        ),
                    )
                if self.supply_dp:
                    tu.assign_non_tensor(mb, dp_size=1)
                mb_lp = self._fake_nested_lp(mb, require_grad=True)
                loss, _ = loss_function({"log_probs": mb_lp}, mb, None)
                loss.backward()

            if self.omit_model_output_logprobs:
                return {"model_output": {}}
            return {"model_output": {"log_probs": self._fake_nested_lp(data, require_grad=False)}}

    prompts = [[1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6]]
    resps = [[7, 8, 9], [7, 8], [10, 11, 12, 13], [10, 11]]
    rewards = [2.0, 0.0, 3.0, 1.0]
    batch = build_verl_grpo_batch(prompts, resps, rewards, micro_batch_size=2)

    # 1. Missing batch_num_tokens must fail closed (no silent fallback to microbatch tok_weight).
    with pytest.raises(Hy41TrainingIntegrationError, match="Missing required 'batch_num_tokens'"):
        run_hy41_grpo_step(_StubEngine(supply_bnt=False), batch)

    # 2. Missing dp_size must fail closed.
    with pytest.raises(Hy41TrainingIntegrationError, match="Missing required 'dp_size'"):
        run_hy41_grpo_step(_StubEngine(supply_dp=False), batch)

    # 3. Wrong batch_num_tokens under dp_size=1 must fail closed.
    with pytest.raises(Hy41TrainingIntegrationError, match="does not match summed local active"):
        run_hy41_grpo_step(_StubEngine(bnt_override=999.0), batch)

    # 4. Reordered microbatches ([2, 3] before [0, 1]) in fallback path must fail closed!
    with pytest.raises(Hy41TrainingIntegrationError, match=r"observed sample order \[2, 3, 0, 1\]"):
        run_hy41_grpo_step(_StubEngine(mb_order=((2, 3), (0, 1))), batch)

    # 5. Missing _hy41_sample_indices in fallback path must fail closed!
    with pytest.raises(Hy41TrainingIntegrationError, match="_hy41_sample_indices"):
        run_hy41_grpo_step(_StubEngine(drop_sample_indices=True), batch)

    # 6. Positive control: canonical order [0, 1, 2, 3] with valid scaling metadata succeeds!
    res = run_hy41_grpo_step(_StubEngine(mb_order=((0, 1), (2, 3))), batch)
    assert res.actor_log_probs.shape == res.old_log_probs.shape


@pytest.mark.skipif(
    not (_verl_mlite_and_i1_available() and torch.cuda.is_available()),
    reason="requires real verl, verl_mlite, I1 mlite_registry (row 23), and CUDA GPU",
)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_hy41_i2_strongly_imbalanced_microbatch_per_param_grad_and_update_parity_gpu(
    tmp_path: Path, dtype: str
):
    """Compare EVERY LoRA parameter grad & optimizer update on 8x imbalanced [32, 256] MBs."""
    import copy

    import torch.distributed as dist

    from rl_engine.integrations.hy41_flash.mlite_registry import unregister_hy41_mlite_model

    ckpt_dir = tmp_path / f"ckpt_imbal_{dtype}"
    raw_cfg = _write_reduced_f4_f12_checkpoint(ckpt_dir, layout="F4")
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])

    started_pg = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True

        lora_targets = (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.linear_gate",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.1.mlp.routed_expert_up_proj",
        ) + build_expert_layer_lora_targets(1, n_routed_experts=n_experts)

        actor_cfg = Hy41VerlMliteActorConfig(
            hf_model_path=str(ckpt_dir),
            lora_targets=lora_targets,
            lora_rank=4,
            lora_alpha=8.0,
            lr=1e-2,
            weight_decay=0.0,
            clip_grad=0.0,  # unclipped so raw per-parameter grads & AdamW steps compare directly
            total_training_steps=4,
            dtype=dtype,
            n_routed_experts=n_experts,
        )
        engine = build_verl_mlite_actor_engine(actor_cfg, initialize=True)

        # Seed small nonzero LoRA B weights so BOTH lora_A and lora_B receive nontrivial grads!
        gen_b = torch.Generator(device="cpu").manual_seed(1620)
        with torch.no_grad():
            for n, p in engine.module.named_parameters():
                if p.requires_grad and "lora_b" in n:
                    init_b = torch.randn(p.shape, generator=gen_b, dtype=torch.float32) * 0.02
                    p.copy_(init_b.to(device=p.device, dtype=p.dtype))

        # Strongly imbalanced 2-microbatch split: MB0 has 16+16=32 active response tokens,
        # MB1 has 128+128=256 active response tokens (exact 8x token-count ratio).
        p0 = [5, 12, 27, 44, 61, 73]
        p1 = [9, 18, 33, 52, 67, 81]
        prompts_4 = [p0, p0, p1, p1]
        gen_tok = torch.Generator(device="cpu").manual_seed(2408)
        resps_4 = [
            torch.randint(10, 490, (16,), generator=gen_tok).tolist(),
            torch.randint(10, 490, (16,), generator=gen_tok).tolist(),
            torch.randint(10, 490, (128,), generator=gen_tok).tolist(),
            torch.randint(10, 490, (128,), generator=gen_tok).tolist(),
        ]
        rewards_4 = [10.0, 0.0, 5.0, 1.0]

        batch_full = build_verl_grpo_batch(
            prompts_4, resps_4, rewards_4, micro_batch_size=4, temperature=1.0
        )
        batch_mb2 = build_verl_grpo_batch(
            prompts_4, resps_4, rewards_4, micro_batch_size=2, temperature=1.0
        )

        saved_lora = {
            n: p.detach().clone() for n, p in engine.module.named_parameters() if p.requires_grad
        }
        saved_opt = copy.deepcopy(engine.handle._optimizer.state_dict())

        def _run_and_capture(
            batch_in: Any,
        ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
            captured_grads: dict[str, torch.Tensor] = {}
            orig_step = engine.optimizer_step

            def _capture_step() -> float:
                for n, p in engine.module.named_parameters():
                    if p.requires_grad:
                        captured_grads[n] = (
                            torch.zeros_like(p, dtype=torch.float32)
                            if p.grad is None
                            else p.grad.detach().float().clone()
                        )
                return float(orig_step())

            engine.optimizer_step = _capture_step
            try:
                res = run_hy41_grpo_step(
                    engine,
                    batch_in,
                    step=1,
                    lora_rank=actor_cfg.lora_rank,
                    lora_alpha=actor_cfg.lora_alpha,
                    n_routed_experts=n_experts,
                    loss_cfg=GrpoLossConfig(clip_ratio=0.2),
                    expected_lora_targets=lora_targets,
                )
            finally:
                engine.optimizer_step = orig_step
            deltas = {
                n: (p.detach().float() - saved_lora[n].float()).clone()
                for n, p in engine.module.named_parameters()
                if p.requires_grad
            }
            return captured_grads, deltas, res.loss

        grads_full, deltas_full, loss_full = _run_and_capture(batch_full)

        # Restore exact initial weights, optimizer state, and scheduler before M=2 run.
        with torch.no_grad():
            for n, p in engine.module.named_parameters():
                if n in saved_lora:
                    p.copy_(saved_lora[n])
        engine.handle._optimizer.load_state_dict(saved_opt)
        if getattr(engine.handle, "_lr_scheduler", None) is not None:
            engine.handle._lr_scheduler.last_epoch = 0

        grads_mb2, deltas_mb2, loss_mb2 = _run_and_capture(batch_mb2)

        assert abs(loss_mb2 - loss_full) < (1e-5 if dtype == "float32" else 1e-3)
        assert set(grads_full.keys()) == set(grads_mb2.keys())
        assert len(grads_full) == 2 * len(lora_targets)

        grad_tol = 1e-5 if dtype == "float32" else 1e-2
        update_tol = 5e-4 if dtype == "float32" else 1.5e-1
        nonzero_checked = 0
        for name in sorted(grads_full.keys()):
            g_ref, g_got = grads_full[name], grads_mb2[name]
            d_ref, d_got = deltas_full[name], deltas_mb2[name]
            g_norm = float(torch.linalg.vector_norm(g_ref).item())
            if g_norm == 0.0:
                assert float(torch.linalg.vector_norm(g_got).item()) == 0.0
                assert float((d_got - d_ref).abs().max().item()) == 0.0
                continue
            nonzero_checked += 1
            g_rel = float(torch.linalg.vector_norm(g_got - g_ref).item()) / g_norm
            d_norm = float(torch.linalg.vector_norm(d_ref).item())
            d_rel = float(torch.linalg.vector_norm(d_got - d_ref).item()) / max(d_norm, 1e-12)
            assert g_rel < grad_tol, f"[{dtype}] grad rel_l2={g_rel:.3e} >= {grad_tol} on {name}"
            # AdamW step 1 computes -lr * g / (|g| + eps), so an isolated BF16 rounding sign
            # flip on a near-zero gradient element (|g| ~ 1e-7) jumps by 2*lr on that element;
            # verify both bounded d_rel and >=99% per-element update agreement.
            assert (
                d_rel < update_tol
            ), f"[{dtype}] update rel_l2={d_rel:.3e} >= {update_tol} on {name}"
            elem_match = float(
                torch.isclose(d_got, d_ref, rtol=2e-2, atol=1e-4).float().mean().item()
            )
            assert elem_match >= (
                1.0 if dtype == "float32" else 0.99
            ), f"[{dtype}] update elem match={elem_match:.4f} on {name}"

        # Both lora_A and lora_B on shared/attention/latent projections + routed experts updated.
        assert nonzero_checked == 2 * len(lora_targets)
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_hy41_i2_advantage_eps_wiring_fail_closed_internals_and_cross_pr_parity_cpu(tmp_path: Path):
    """Verify advantage_eps plumbing, fail-closed handle checks, and canonical digest parity."""
    import importlib
    import math
    import types

    from rl_engine.integrations.hy41_flash.grpo_step_runner import (
        GrpoLossConfig,
        build_verl_grpo_batch,
        run_hy41_grpo_step,
    )
    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        compute_adapter_pair_checksum,
        compute_peft_adapter_digest,
        export_unmerged_lora_adapter,
    )

    # 1. GrpoLossConfig.advantage_eps MUST flow into build_verl_grpo_batch advantages!
    prompts = [[1, 2, 3], [1, 2, 3]]
    resps = [[4, 5], [6, 7]]
    rewards = [1.0, 0.0]
    b_small_eps = build_verl_grpo_batch(
        prompts, resps, rewards, loss_cfg=GrpoLossConfig(advantage_eps=1e-6)
    )
    b_large_eps = build_verl_grpo_batch(
        prompts, resps, rewards, loss_cfg=GrpoLossConfig(advantage_eps=1.0)
    )
    adv_small = float(b_small_eps["advantages"][0][0].item())
    adv_large = float(b_large_eps["advantages"][0][0].item())
    assert adv_small > adv_large > 0.0
    assert math.isclose(adv_small / adv_large, (0.5 + 1.0) / (0.5 + 1e-6), rel_tol=1e-4)

    # 2. Private engine handle internals missing -> fail closed with Hy41TrainingIntegrationError
    #    (never a raw AttributeError).
    bad_engine = types.SimpleNamespace(module=_ToyHy41FrozenModel(), handle=types.SimpleNamespace())
    with pytest.raises(Hy41TrainingIntegrationError, match="missing '_optimizer'"):
        run_hy41_grpo_step(bad_engine, b_small_eps)

    # 3. Canonical parity against #1504 adapter_pair_checksum & #1470 prefix_cache.adapter_digest
    #    whenever those sibling modules are co-installed on PYTHONPATH.
    a_t = torch.randn(4, 8, dtype=torch.bfloat16)
    b_t = torch.randn(6, 4, dtype=torch.bfloat16)
    try:
        lora_mod = importlib.import_module("rl_engine.models.hy41_flash.lora")
        canon_pair_fn = getattr(lora_mod, "adapter_pair_checksum", None)
    except ImportError:
        canon_pair_fn = None
    if callable(canon_pair_fn):
        assert compute_adapter_pair_checksum(a_t, b_t) == canon_pair_fn(a_t, b_t)

    export_dir = tmp_path / "parity_export"
    toy = _ToyHy41FrozenModel()
    export_unmerged_lora_adapter(
        toy,
        export_dir,
        adapter_version=0,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest=compute_base_model_digest(toy),
        config_fingerprint="cfg-parity",
        global_step=0,
    )
    try:
        pc_mod = importlib.import_module("rl_engine.integrations.hy41_flash.prefix_cache")
        canon_digest_fn = getattr(pc_mod, "adapter_digest", None)
    except ImportError:
        canon_digest_fn = None
    if callable(canon_digest_fn):
        assert compute_peft_adapter_digest(export_dir) == canon_digest_fn(export_dir)


def _dp2_grpo_worker(
    rank: int,
    world_size: int,
    init_method: str,
    ckpt_dir_str: str,
    lora_targets: tuple[str, ...],
    n_experts: int,
    q_out: Any,
) -> None:
    """Run real 2-GPU (dp_size=2) MegatronLiteEngine GRPO step and return grads/weights."""
    import os

    import torch.distributed as dist

    from rl_engine.integrations.hy41_flash.grpo_step_runner import (
        GrpoLossConfig,
        build_verl_grpo_batch,
        run_hy41_grpo_step,
    )
    from rl_engine.integrations.hy41_flash.mlite_registry import unregister_hy41_mlite_model
    from rl_engine.integrations.hy41_flash.verl_mlite_actor import (
        Hy41VerlMliteActorConfig,
        build_verl_mlite_actor_engine,
    )

    try:
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl", init_method=init_method, world_size=world_size, rank=rank
        )
        actor_cfg = Hy41VerlMliteActorConfig(
            hf_model_path=ckpt_dir_str,
            lora_targets=lora_targets,
            lora_rank=4,
            lora_alpha=8.0,
            lr=1e-2,
            weight_decay=0.0,
            clip_grad=100.0,
            total_training_steps=4,
            dtype="float32",
            n_routed_experts=n_experts,
        )
        engine = build_verl_mlite_actor_engine(actor_cfg, initialize=True)
        # Seed identical deterministic non-zero LoRA A/B weights on every rank.
        torch.manual_seed(16202)
        with torch.no_grad():
            for _n, p in sorted(engine.module.named_parameters()):
                if p.requires_grad:
                    p.normal_(0.0, 0.05)

        # Global 4-sample imbalanced batch split 2 samples per DP rank (2 ranks -> dp_size=2).
        all_prompts = [[7, 19, 31], [7, 19, 31], [11, 23, 37, 53], [11, 23, 37, 53]]
        all_resps = [
            [101, 102],
            [103, 104, 105, 106, 107, 108],
            [109, 110, 111],
            [112, 113, 114, 115, 116],
        ]
        all_rewards = [3.0, 1.0, 4.0, 0.0]
        # Compute advantages on identical global groups, then shard rows cleanly across DP ranks.
        full_batch = build_verl_grpo_batch(
            all_prompts, all_resps, all_rewards, micro_batch_size=2, temperature=1.0
        )
        row_slice = [0, 1] if rank == 0 else [2, 3]
        local_batch = full_batch[row_slice].clone(recurse=False)
        from verl.utils import tensordict_utils as tu

        tu.assign_non_tensor(local_batch, micro_batch_size=2, temperature=1.0)

        captured_grads: dict[str, torch.Tensor] = {}
        orig_step = engine.optimizer_step

        def _cap_step() -> float:
            for n, p in engine.module.named_parameters():
                if p.requires_grad:
                    captured_grads[n] = (
                        torch.zeros_like(p, dtype=torch.float32).cpu()
                        if p.grad is None
                        else p.grad.detach().float().cpu().clone()
                    )
            return float(orig_step())

        engine.optimizer_step = _cap_step
        try:
            res = run_hy41_grpo_step(
                engine,
                local_batch,
                step=1,
                lora_rank=actor_cfg.lora_rank,
                lora_alpha=actor_cfg.lora_alpha,
                n_routed_experts=n_experts,
                loss_cfg=GrpoLossConfig(clip_ratio=0.2),
                expected_lora_targets=lora_targets,
            )
        finally:
            engine.optimizer_step = orig_step

        post_weights = {
            n: p.detach().float().cpu().clone()
            for n, p in engine.module.named_parameters()
            if p.requires_grad
        }
        q_out.put(
            {
                "ok": True,
                "rank": rank,
                "dp_size": int(engine.get_data_parallel_size()),
                "grads": captured_grads,
                "weights": post_weights,
                "loss": float(res.loss),
            }
        )
    except Exception:  # pragma: no cover
        import traceback

        q_out.put({"ok": False, "rank": rank, "traceback": traceback.format_exc()})
    finally:
        unregister_hy41_mlite_model()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_hy41_i2_dp2_vs_dp1_gradient_and_weight_parity_gpu(tmp_path: Path):
    """Real 2-GPU (dp_size=2) GRPO step MUST match dp_size=1 gradients & updated weights.

    Empirically verifies that ``scaled_loss = loss * (tok_weight / batch_num_tokens) * dp_size``
    cancels Megatron-Lite's ``ReduceOp.AVG`` in ``_make_dp_finalize_grads`` with zero scale drift.
    """
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA GPUs for real dp_size=2 parity test")
    try:
        import megatron.lite  # noqa: F401
        import verl  # noqa: F401
        import verl_mlite  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"requires verl + megatron-lite + verl_mlite: {exc}")

    import multiprocessing as mp
    import os

    import torch.distributed as dist

    from rl_engine.integrations.hy41_flash.grpo_step_runner import (
        GrpoLossConfig,
        build_verl_grpo_batch,
        run_hy41_grpo_step,
    )
    from rl_engine.integrations.hy41_flash.mlite_registry import unregister_hy41_mlite_model
    from rl_engine.integrations.hy41_flash.verl_mlite_actor import (
        Hy41VerlMliteActorConfig,
        build_verl_mlite_actor_engine,
    )

    ckpt_dir = tmp_path / "ckpt_dp2"
    raw_cfg = _write_reduced_f4_f12_checkpoint(ckpt_dir, layout="F4")
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])
    lora_targets = (
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.linear_gate",
        "model.layers.1.mlp.routed_expert_down_proj",
    )

    # 1. Run real world_size=2 (dp_size=2) in spawned processes.
    ctx = mp.get_context("spawn")
    q_out = ctx.Queue()
    init_method = f"tcp://127.0.0.1:{_free_port()}"
    procs = [
        ctx.Process(
            target=_dp2_grpo_worker,
            args=(r, 2, init_method, str(ckpt_dir), lora_targets, n_experts, q_out),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    dp2_results = [q_out.get(timeout=180) for _ in range(2)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    dp2_results.sort(key=lambda d: d["rank"])
    for r in dp2_results:
        assert r["ok"], r.get("traceback")
        assert r["dp_size"] == 2

    # 2. Run dp_size=1 reference on the exact same 4-sample global batch & initial LoRA weights.
    started_pg = False
    try:
        if not dist.is_initialized():
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            torch.cuda.set_device(0)
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True
        actor_cfg = Hy41VerlMliteActorConfig(
            hf_model_path=str(ckpt_dir),
            lora_targets=lora_targets,
            lora_rank=4,
            lora_alpha=8.0,
            lr=1e-2,
            weight_decay=0.0,
            clip_grad=100.0,
            total_training_steps=4,
            dtype="float32",
            n_routed_experts=n_experts,
        )
        engine1 = build_verl_mlite_actor_engine(actor_cfg, initialize=True)
        torch.manual_seed(16202)
        with torch.no_grad():
            for _n, p in sorted(engine1.module.named_parameters()):
                if p.requires_grad:
                    p.normal_(0.0, 0.05)

        all_prompts = [[7, 19, 31], [7, 19, 31], [11, 23, 37, 53], [11, 23, 37, 53]]
        all_resps = [
            [101, 102],
            [103, 104, 105, 106, 107, 108],
            [109, 110, 111],
            [112, 113, 114, 115, 116],
        ]
        all_rewards = [3.0, 1.0, 4.0, 0.0]
        batch_dp1 = build_verl_grpo_batch(
            all_prompts, all_resps, all_rewards, micro_batch_size=4, temperature=1.0
        )

        grads_dp1: dict[str, torch.Tensor] = {}
        orig_step = engine1.optimizer_step

        def _cap1() -> float:
            for n, p in engine1.module.named_parameters():
                if p.requires_grad:
                    grads_dp1[n] = (
                        torch.zeros_like(p, dtype=torch.float32).cpu()
                        if p.grad is None
                        else p.grad.detach().float().cpu().clone()
                    )
            return float(orig_step())

        engine1.optimizer_step = _cap1
        try:
            run_hy41_grpo_step(
                engine1,
                batch_dp1,
                step=1,
                lora_rank=actor_cfg.lora_rank,
                lora_alpha=actor_cfg.lora_alpha,
                n_routed_experts=n_experts,
                loss_cfg=GrpoLossConfig(clip_ratio=0.2),
                expected_lora_targets=lora_targets,
            )
        finally:
            engine1.optimizer_step = orig_step

        weights_dp1 = {
            n: p.detach().float().cpu().clone()
            for n, p in engine1.module.named_parameters()
            if p.requires_grad
        }
        # Both DP=2 ranks must have identical reduced grads & post-step weights matching DP=1!
        for r in dp2_results:
            for name, g_ref in grads_dp1.items():
                g_got = r["grads"][name]
                g_norm = float(torch.linalg.vector_norm(g_ref).item())
                assert g_norm > 0.0, f"Expected non-zero grad on {name}"
                rel_err = float(torch.linalg.vector_norm(g_got - g_ref).item()) / g_norm
                assert rel_err < 1e-4, f"DP=2 rank {r['rank']} grad rel_err={rel_err:.3e} on {name}"
                torch.testing.assert_close(
                    r["weights"][name], weights_dp1[name], atol=1e-4, rtol=1e-3
                )
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()
