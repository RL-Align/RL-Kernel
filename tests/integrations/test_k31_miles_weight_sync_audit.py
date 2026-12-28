# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 Miles adapter-only weight-sync audit (RFC #924 item 41)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.miles.k31_weight_sync_audit import (
    MilesK31WeightSyncAuditor,
    MilesWeightSyncAuditError,
    audit_adapter_shard,
    audit_adapter_shard_ref,
    freeze_guard_base_weight,
    has_cuda_kernels,
    is_allowed_k31_adapter_key,
)

CUDA_AVAILABLE = torch.cuda.is_available() and has_cuda_kernels()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires K3.1 item 41 CUDA kernels")


def test_adapter_key_filter_fail_closed():
    assert is_allowed_k31_adapter_key("layers.4.mlp.experts.lora_A.weight")
    assert is_allowed_k31_adapter_key("layers.12.self_attn.q_a_proj.lora_b.weight")
    assert not is_allowed_k31_adapter_key("layers.4.mlp.experts.gate_proj.weight_packed")
    assert not is_allowed_k31_adapter_key("layers.4.mlp.experts.gate_proj.weight_scale")
    assert not is_allowed_k31_adapter_key("model.embed_tokens.weight")
    assert not is_allowed_k31_adapter_key("lm_head.weight")


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(28, 32, 3584), (7, 13, 19)])
def test_audit_adapter_shard_matches_ref_exact(dtype, shape):
    torch.manual_seed(41)
    prev = torch.randn(shape, device="cuda", dtype=torch.float32).to(dtype).contiguous()
    cur = prev.clone()

    # Identical fast path -> 0 changed elements
    g0 = audit_adapter_shard(cur, prev, salt=0x123456789ABCDEF0, use_cuda_kernel=True)
    r0 = audit_adapter_shard_ref(cur, prev, salt=0x123456789ABCDEF0)
    assert g0.non_finite_count == 0
    assert g0.changed_elements == r0.changed_elements == 0
    assert g0.max_abs_delta == 0.0 and g0.l2_delta == 0.0

    # Real optimizer delta
    cur = (prev.float() + 0.01 * torch.randn_like(prev, dtype=torch.float32)).to(dtype).contiguous()
    g1 = audit_adapter_shard(cur, prev, salt=0x123456789ABCDEF0, use_cuda_kernel=True)
    r1 = audit_adapter_shard_ref(cur, prev, salt=0x123456789ABCDEF0)
    assert g1.non_finite_count == 0
    assert g1.changed_elements == r1.changed_elements
    assert abs(g1.max_abs_delta - r1.max_abs_delta) < 1e-5
    assert abs(g1.l2_delta - r1.l2_delta) / max(r1.l2_delta, 1e-6) < 1e-4
    assert g1.digest_u64 != g0.digest_u64

    # Non-finite detection
    cur_nf = cur.clone()
    cur_nf.reshape(-1)[0] = float("nan")
    cur_nf.reshape(-1)[-1] = float("inf")
    gnf = audit_adapter_shard(cur_nf, prev, salt=1, use_cuda_kernel=True)
    assert gnf.non_finite_count == 2


@requires_cuda
def test_base_weight_freeze_guard_mxfp4_and_bf16():
    torch.manual_seed(4100)
    mxfp4_codes = torch.randint(0, 256, (28, 3072, 1792), device="cuda", dtype=torch.uint8)
    d0, nf0 = freeze_guard_base_weight(mxfp4_codes, salt=99)
    d1, nf1 = freeze_guard_base_weight(mxfp4_codes, salt=99)
    assert d0 == d1 and nf0 == 0 and nf1 == 0

    # Single-bit tamper must be caught
    tampered = mxfp4_codes.clone()
    tampered[13, 100, 55] ^= 0x01
    d_bad, _ = freeze_guard_base_weight(tampered, salt=99)
    assert d_bad != d0


@requires_cuda
def test_miles_full_multi_step_adamw_sync_and_fail_closed_gates():
    torch.manual_seed(202641)
    ep_world = 8
    per_rank = 896 // ep_world  # 112 experts per EP rank
    auditor = MilesK31WeightSyncAuditor(ep_world=ep_world, num_experts=896, strict=True)

    # 1. Register frozen MXFP4 base weight
    base_mxfp4 = torch.randint(0, 256, (16, 1024, 512), device="cuda", dtype=torch.uint8)
    auditor.register_frozen_base_weight("layers.4.mlp.experts.w1.weight_packed", base_mxfp4)

    # 2. Adapter-only sync across 3 real AdamW optimizer steps (v0 pre-update, v1, v2, v3)
    param_name = "layers.4.mlp.experts.lora_A.weight"
    trainer_shards = [
        torch.nn.Parameter(
            torch.randn((per_rank, 16, 256), device="cuda", dtype=torch.float32) * 0.02
        )
        for _ in range(ep_world)
    ]
    rollout_shards = [p.detach().to(torch.bfloat16).clone() for p in trainer_shards]
    opt = torch.optim.AdamW(trainer_shards, lr=1e-2)

    # Step 0: pre-update v0 sync
    for r in range(ep_world):
        cur_bf16 = trainer_shards[r].detach().to(torch.bfloat16).contiguous()
        auditor.audit_trainer_pre_send(
            policy_version=0,
            optimizer_step=0,
            ep_rank=r,
            param_name=param_name,
            cur_shard=cur_bf16,
            prev_shard=None,
            expect_update_delta=False,
        )
        rollout_shards[r].copy_(cur_bf16)
        auditor.audit_rollout_post_receive(
            policy_version=0,
            ep_rank=r,
            param_name=param_name,
            received_shard=rollout_shards[r],
        )
    summary0 = auditor.verify_complete_ep_refresh(policy_version=0, param_name=param_name)
    assert summary0["complete"] is True and summary0["covered_experts"] == 896

    # Steps 1..3: real AdamW updates + verified post-update refresh
    for step in (1, 2, 3):
        prev_bf16 = [p.detach().to(torch.bfloat16).clone() for p in trainer_shards]
        opt.zero_grad()
        loss = sum((p * p).sum() for p in trainer_shards)
        loss.backward()
        opt.step()

        for r in range(ep_world):
            cur_bf16 = trainer_shards[r].detach().to(torch.bfloat16).contiguous()
            rec_t = auditor.audit_trainer_pre_send(
                policy_version=step,
                optimizer_step=step,
                ep_rank=r,
                param_name=param_name,
                cur_shard=cur_bf16,
                prev_shard=prev_bf16[r],
                expect_update_delta=True,
            )
            assert rec_t.telemetry.changed_elements > 0
            old_r = rollout_shards[r].clone()
            rollout_shards[r].copy_(cur_bf16)
            rec_r = auditor.audit_rollout_post_receive(
                policy_version=step,
                ep_rank=r,
                param_name=param_name,
                received_shard=rollout_shards[r],
                prev_rollout_shard=old_r,
            )
            assert rec_r.telemetry.digest_u64 == rec_t.telemetry.digest_u64
            assert rec_r.telemetry.changed_elements > 0

        summary = auditor.verify_complete_ep_refresh(policy_version=step, param_name=param_name)
        assert summary["complete"] is True
        assert auditor.verify_frozen_base_weight(
            "layers.4.mlp.experts.w1.weight_packed", base_mxfp4
        )

    # 3. Fail-closed checks:
    # (a) Reject non-adapter base weight in sync manifest
    with pytest.raises(MilesWeightSyncAuditError):
        auditor.audit_trainer_pre_send(
            policy_version=4,
            optimizer_step=4,
            ep_rank=0,
            param_name="layers.4.mlp.experts.w1.weight_packed",
            cur_shard=base_mxfp4,
        )
    # (b) Reject stale adapter (0 delta when update expected)
    same = trainer_shards[0].detach().to(torch.bfloat16).contiguous()
    with pytest.raises(MilesWeightSyncAuditError):
        auditor.audit_trainer_pre_send(
            policy_version=4,
            optimizer_step=4,
            ep_rank=0,
            param_name=param_name,
            cur_shard=same,
            prev_shard=same.clone(),
            expect_update_delta=True,
        )
    # (c) Reject 1-bit wire corruption on rollout receive
    fresh = (same.float() + 0.05).to(torch.bfloat16).contiguous()
    auditor.audit_trainer_pre_send(
        policy_version=4,
        optimizer_step=4,
        ep_rank=0,
        param_name=param_name,
        cur_shard=fresh,
        prev_shard=same,
        expect_update_delta=True,
    )
    corrupted = fresh.clone()
    corrupted.view(torch.uint8).reshape(-1)[77] ^= 0x01
    with pytest.raises(MilesWeightSyncAuditError):
        auditor.audit_rollout_post_receive(
            policy_version=4,
            ep_rank=0,
            param_name=param_name,
            received_shard=corrupted,
        )
    # (d) Reject partial EP shard lag (only rank 0 updated to v4, ranks 1..7 still at v3)
    auditor.audit_rollout_post_receive(
        policy_version=4,
        ep_rank=0,
        param_name=param_name,
        received_shard=fresh,
    )
    with pytest.raises(MilesWeightSyncAuditError):
        auditor.verify_complete_ep_refresh(policy_version=4, param_name=param_name)
    # (e) Reject base weight tampering
    base_bad = base_mxfp4.clone()
    base_bad[0, 0, 0] ^= 0x01
    with pytest.raises(MilesWeightSyncAuditError):
        auditor.verify_frozen_base_weight("layers.4.mlp.experts.w1.weight_packed", base_bad)


@requires_cuda
def test_receipt_can_be_delivered_to_a_separate_rollout_auditor():
    trainer = MilesK31WeightSyncAuditor(ep_world=2)
    rollout = MilesK31WeightSyncAuditor(ep_world=2)
    shard = torch.ones(448 * 4 + 1, dtype=torch.bfloat16, device="cuda")[1:].view(448, 4)
    name = "layers.4.mlp.experts.lora_A.weight"
    receipt = trainer.audit_trainer_pre_send(
        policy_version=1, optimizer_step=1, ep_rank=0, param_name=name, cur_shard=shard
    )
    with pytest.raises(MilesWeightSyncAuditError, match="invalid trainer receipt"):
        MilesK31WeightSyncAuditor(ep_world=4).register_trainer_receipt(receipt)
    rollout.register_trainer_receipt(receipt)
    actual = rollout.audit_rollout_post_receive(
        policy_version=1, ep_rank=0, param_name=name, received_shard=shard.clone()
    )
    assert actual.telemetry == receipt.telemetry
