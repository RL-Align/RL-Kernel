# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sequence-parallel / context-parallel logprob and loss reduction tests."""

from __future__ import annotations

import queue
import tempfile
import traceback
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    LogprobDType,
    LogprobRole,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.contracts.operators.loss import (
    GRPOLossContract,
    KLEstimator,
    LossContractError,
    LossReductionSpec,
    LossShardingSpec,
    ObjectiveSpec,
    TokenNormalizer,
)
from rl_engine.reference.definitions import (
    _parse_token_shard_bounds,
    masked_mean,
    masked_sum,
    sp_masked_mean,
    sp_masked_sum,
)
from rl_engine.reference.loss.distributed_grpo_loss import (
    DistributedGRPOLossOp,
    _is_cartesian_mesh,
    _validate_transport_device,
)
from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp

NUM_SEQUENCES = 6
PADDED_SEQ_LEN = 24
GROUP_BOUNDARIES = (0, 3, NUM_SEQUENCES)
REAL_VOCAB = 128
PADDED_VOCAB = 128
NUM_VOCAB_TILES = 4
BETA = 0.04
SEED = 20260919

_SPAWN_TIMEOUT_S = 180
_MEMORY_FRACTION = 0.02


def _bits(tensor: torch.Tensor) -> list[int]:
    view_dtype = {
        torch.float32: torch.int32,
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
    }[tensor.dtype]
    return tensor.detach().cpu().contiguous().view(view_dtype).reshape(-1).tolist()


def _scalar_bits(tensor: torch.Tensor) -> int:
    return int(_bits(tensor.float())[0])


def _cuda_device_count() -> int:
    try:
        return torch.cuda.device_count()
    except Exception:  # pragma: no cover
        return 0


def _requires_gpus(count: int):
    return pytest.mark.skipif(
        _cuda_device_count() < count,
        reason=f"needs {count} CUDA devices for a real {count}-rank NCCL check",
    )


def _global_sp_problem(device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16):
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    policy = torch.randn(
        NUM_SEQUENCES, PADDED_SEQ_LEN, PADDED_VOCAB, generator=gen, dtype=dtype
    ).to(device)
    ref = torch.randn(NUM_SEQUENCES, PADDED_SEQ_LEN, PADDED_VOCAB, generator=gen, dtype=dtype).to(
        device
    )
    action_ids = torch.randint(
        0, REAL_VOCAB, (NUM_SEQUENCES, PADDED_SEQ_LEN), generator=gen, dtype=torch.long
    ).to(device)
    old_logps = (-torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen, dtype=torch.float32)).to(
        device
    )
    rewards = torch.randn(NUM_SEQUENCES, generator=gen, dtype=torch.float32).to(device)

    mask_list: list[list[bool]] = []
    for seq in range(NUM_SEQUENCES):
        real_len = PADDED_SEQ_LEN - seq * 2
        mask_list.append([slot < real_len for slot in range(PADDED_SEQ_LEN)])
    mask = torch.tensor(mask_list, dtype=torch.bool, device=device)
    return {
        "policy": policy,
        "ref": ref,
        "action_ids": action_ids,
        "old_logps": old_logps,
        "rewards": rewards,
        "mask": mask,
    }


def _build_cp_contract(
    *,
    cp_rank: int,
    cp_world_size: int,
    token_shard_bounds: tuple[tuple[int, int], ...],
    active_mask_2d: torch.Tensor,
    objective: ObjectiveSpec | None = None,
    reduction: LossReductionSpec | None = None,
) -> GRPOLossContract:
    start, end = token_shard_bounds[cp_rank]
    local_mask = tuple(bool(x) for x in active_mask_2d[:, start:end].reshape(-1).tolist())
    num_local_tokens = len(local_mask)
    logprob = LogprobContract(
        role=LogprobRole.TRAIN,
        dtype=LogprobDType.BF16,
        mask=MaskSpec(num_tokens=num_local_tokens, active_mask=local_mask),
        sharding=ShardingSpec(
            tp_rank=0,
            tp_world_size=1,
            cp_rank=cp_rank,
            cp_world_size=cp_world_size,
            vocab_shard_bounds=((0, PADDED_VOCAB),),
            real_vocab_size=REAL_VOCAB,
            padded_vocab_size=PADDED_VOCAB,
        ),
        reduction=ReductionSpec(),
    )
    sharding = LossShardingSpec(
        dp_rank=0,
        dp_world_size=1,
        cp_rank=cp_rank,
        cp_world_size=cp_world_size,
        num_sequences=NUM_SEQUENCES,
        padded_seq_len=PADDED_SEQ_LEN,
        sequence_shard_bounds=((0, NUM_SEQUENCES),),
        token_shard_bounds=token_shard_bounds,
        group_boundaries=GROUP_BOUNDARIES,
    )
    return GRPOLossContract(
        logprob=logprob,
        sharding=sharding,
        objective=objective if objective is not None else ObjectiveSpec(beta=BETA),
        reduction=reduction if reduction is not None else LossReductionSpec(),
    )


# --------------------------------------------------------------------------- #
# Single-device / fallback unit checks
# --------------------------------------------------------------------------- #
class TestSPHelpersFallback:
    def test_mesh_rejects_crossed_replicas_with_matching_coordinates(self):
        dp = ((0, 4), (2, 6), (1, 5), (3, 7))
        for crossed, cp in (
            (False, ((0, 2), (4, 6), (1, 3), (5, 7))),
            (True, ((0, 3), (4, 6), (1, 2), (5, 7))),
        ):
            dp_of = {rank: group for group in dp for rank in group}
            cp_of = {rank: group for group in cp for rank in group}
            # Reproduce the DP then CP gather from each rank's perspective.
            for rank in range(8):
                rows = [(r, (dp_of[r], cp_of[r])) for c in cp_of[rank] for r in dp_of[c]]
                assert _is_cartesian_mesh(rows) == (not crossed)

    def test_rejects_quantized_old_logps_before_logprob(self):
        data = _global_sp_problem()
        contract = _build_cp_contract(
            cp_rank=0,
            cp_world_size=1,
            token_shard_bounds=((0, PADDED_SEQ_LEN),),
            active_mask_2d=data["mask"],
        )
        old = torch.quantize_per_tensor(data["old_logps"].flatten(), 0.1, 0, torch.qint8)
        with pytest.raises(ValueError, match="old_logps must be a dense, non-quantized"):
            DistributedGRPOLossOp().apply(
                data["policy"].flatten(0, 1),
                data["action_ids"].flatten(),
                old,
                data["rewards"],
                contract=contract,
                ref_local_logits=data["ref"].flatten(0, 1),
                validate=False,
            )

    def test_sp_masked_sum_and_mean_match_single_gpu_when_no_group(self):
        gen = torch.Generator().manual_seed(17)
        values = torch.randn(4, 12, generator=gen, dtype=torch.bfloat16, requires_grad=True)
        mask = torch.rand(4, 12, generator=gen) > 0.3

        ref_sum = masked_sum(values, mask)
        got_sum = sp_masked_sum(values, mask, seq_dim=1)
        assert _scalar_bits(got_sum) == _scalar_bits(ref_sum)

        ref_mean = masked_mean(values, mask)
        got_mean = sp_masked_mean(values, mask, seq_dim=1)
        assert _scalar_bits(got_mean) == _scalar_bits(ref_mean)

        ref_grad = torch.autograd.grad(ref_mean, values, retain_graph=True)[0]
        got_grad = torch.autograd.grad(got_mean, values)[0]
        assert _bits(got_grad) == _bits(ref_grad)

    def test_sp_helpers_validate_dims_and_mask_shape(self):
        x = torch.randn(2, 6)
        with pytest.raises(ValueError, match="seq_dim="):
            sp_masked_sum(x, seq_dim=3)
        with pytest.raises(ValueError, match="mask shape"):
            sp_masked_mean(x, mask=torch.ones(2, 5, dtype=torch.bool), seq_dim=1)

    def test_sp_helpers_fail_closed_without_initialized_dist(self):
        x = torch.randn(2, 6)
        with pytest.raises(RuntimeError, match="torch.distributed"):
            sp_masked_sum(x, sp_group=object(), seq_dim=1)
        with pytest.raises(RuntimeError, match="torch.distributed"):
            sp_masked_mean(x, sp_group=object(), seq_dim=1)

    def test_sp_helpers_and_ops_reject_bounds_without_sp_group(self):
        x = torch.randn(2, 6)
        for bounds in (((0, 3), (3, 6)), ((0, 6),)):
            with pytest.raises(ValueError, match="requires a non-None sp_group"):
                sp_masked_mean(x, token_shard_bounds=bounds, seq_dim=1)
            with pytest.raises(ValueError, match="requires a non-None sp_group"):
                sp_masked_sum(x, token_shard_bounds=bounds, seq_dim=1)
            with pytest.raises(ValueError, match="requires a non-None sp_group"):
                NativeGRPOLossOp().apply(
                    torch.randn(2, 6, 8),
                    torch.randn(2, 6, 8),
                    torch.zeros(2, 6, dtype=torch.long),
                    torch.zeros(2, 6),
                    torch.zeros(2),
                    torch.ones(2, 6, dtype=torch.bool),
                    token_shard_bounds=bounds,
                )

    @pytest.mark.parametrize(
        "bad_bounds",
        [
            ((0, 5.9),),
            ((0, True),),
            ((0, 6, 99),),
        ],
    )
    def test_sp_helpers_reject_non_pair_or_non_int_bounds(self, bad_bounds):
        x = torch.randn(2, 6)
        with pytest.raises(ValueError, match="token_shard_bounds"):
            sp_masked_mean(x, token_shard_bounds=bad_bounds, seq_dim=1)
        with pytest.raises(ValueError, match="token_shard_bounds"):
            _parse_token_shard_bounds(bad_bounds, 1)

    def test_transport_device_guard_allows_gloo_and_rejects_nccl_cpu(self, monkeypatch):
        cpu_logits = torch.zeros(2, 4)
        _validate_transport_device(cpu_logits, [])

        import torch.distributed as dist

        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_backend", lambda _group=None: "gloo")
        _validate_transport_device(cpu_logits, [("CP", object())])

        monkeypatch.setattr(dist, "get_backend", lambda _group=None: "nccl")
        with pytest.raises(
            LossContractError, match="NCCL CP collective requires CUDA policy_local_logits"
        ):
            _validate_transport_device(cpu_logits, [("CP", object())])

    @pytest.mark.parametrize("mask_shape", [(4, 1), (1, 12)])
    def test_sp_helpers_support_broadcastable_masks(self, mask_shape):
        gen = torch.Generator().manual_seed(29)
        values = torch.randn(4, 12, generator=gen, dtype=torch.bfloat16, requires_grad=True)
        mask = torch.rand(*mask_shape, generator=gen) > 0.3

        ref_sum = masked_sum(values, mask)
        got_sum = sp_masked_sum(values, mask, seq_dim=1)
        assert _scalar_bits(got_sum) == _scalar_bits(ref_sum)

        ref_mean = masked_mean(values, mask.expand_as(values))
        got_mean = sp_masked_mean(values, mask, seq_dim=1)
        assert _scalar_bits(got_mean) == _scalar_bits(ref_mean)

        ref_grad = torch.autograd.grad(ref_mean, values, retain_graph=True)[0]
        got_grad = torch.autograd.grad(got_mean, values)[0]
        assert _bits(got_grad) == _bits(ref_grad)

    def test_sp_helpers_canonicalize_strided_input_layout(self):
        # Strided inputs with large opposite-signed entries ([1e20, 1], [-1e20, 1])
        # must match their contiguous logical layout bit-for-bit.
        base = torch.tensor([[1e20, -1e20], [1.0, 1.0]], dtype=torch.float32)
        strided = base.t()
        assert not strided.is_contiguous()
        contig = strided.contiguous()
        assert _scalar_bits(sp_masked_sum(strided, seq_dim=1)) == _scalar_bits(
            sp_masked_sum(contig, seq_dim=1)
        )
        assert _scalar_bits(sp_masked_mean(strided, seq_dim=1)) == _scalar_bits(
            sp_masked_mean(contig, seq_dim=1)
        )


# --------------------------------------------------------------------------- #
# 2-GPU NCCL helpers
# --------------------------------------------------------------------------- #
def _run_two_rank_worker(rank, world_size, init_method, result_queue, fn_name, case_args):
    payload: dict = {"rank": rank}
    try:
        import torch.distributed as dist

        device_index = rank % torch.cuda.device_count()
        torch.cuda.set_device(device_index)
        torch.cuda.set_per_process_memory_fraction(_MEMORY_FRACTION, device_index)
        device = torch.device("cuda", device_index)
        dist.init_process_group(
            backend="nccl", init_method=init_method, world_size=world_size, rank=rank
        )
        cp_group = dist.new_group(ranks=[0, 1])

        if fn_name == "distributed_grpo_cp":
            token_bounds, normalizer, kl_estimator, mode = case_args
            data = _global_sp_problem(device=device, dtype=torch.bfloat16)
            validate_flag = not mode.startswith("validate_false")
            if mode == "validate_mode_mismatch" and rank == 1:
                validate_flag = False
            objective = ObjectiveSpec(
                beta=0.0 if mode == "ref_mismatch_beta0" else BETA,
                kl_estimator=kl_estimator,
            )
            if mode == "preflight" and rank == 1:
                objective = ObjectiveSpec(beta=BETA * 2.0, kl_estimator=kl_estimator)
            cp_ws = 1 if (mode == "cp_degree_mismatch" and rank == 0) else 2
            rank_bounds = (
                ((0, 7), (7, 24))
                if (mode == "validate_false_token_bounds_mismatch" and rank == 1)
                else (((0, PADDED_SEQ_LEN),) if cp_ws == 1 else token_bounds)
            )
            effective_normalizer = (
                TokenNormalizer.PER_SEQUENCE_THEN_MEAN
                if (mode == "validate_false_reduction_mismatch" and rank == 1)
                else normalizer
            )
            contract = _build_cp_contract(
                cp_rank=0 if cp_ws == 1 else rank,
                cp_world_size=cp_ws,
                token_shard_bounds=rank_bounds,
                active_mask_2d=data["mask"],
                objective=objective,
                reduction=LossReductionSpec(
                    token_normalizer=effective_normalizer,
                    fixed_normalizer_constant=(
                        128 if effective_normalizer is TokenNormalizer.FIXED_CONSTANT else None
                    ),
                ),
            )
            start, end = rank_bounds[0 if cp_ws == 1 else rank]
            local_policy = (
                data["policy"][:, start:end, :]
                .reshape(-1, PADDED_VOCAB)
                .clone()
                .requires_grad_(True)
            )
            if mode == "validate_false_bad_dtype" and rank == 1:
                local_policy = local_policy.detach().float().requires_grad_(True)
            local_ref = data["ref"][:, start:end, :].reshape(-1, PADDED_VOCAB).clone()
            if mode == "ref_mismatch_beta0" and rank == 1:
                local_ref = None
            local_actions = data["action_ids"][:, start:end].reshape(-1).clone()
            if mode == "cpu_action_ids_ok":
                local_actions = local_actions.cpu()
            local_old = data["old_logps"][:, start:end].reshape(-1).clone()
            if mode == "cpu_old_logps" and rank == 1:
                local_old = local_old.cpu()
            rewards = data["rewards"].clone()
            if rank == 1 and mode in ("all_cpu_nccl", "validate_false_all_cpu_nccl"):
                local_policy = local_policy.detach().cpu().requires_grad_(True)
                if local_ref is not None:
                    local_ref = local_ref.cpu()
                local_actions = local_actions.cpu()
                local_old = local_old.cpu()
                rewards = rewards.cpu()
            if rank == 1:
                if mode == "validate_false_sparse_actions":
                    local_actions = local_actions.to_sparse()
                elif mode == "sparse_old_logps":
                    local_old = local_old.to_sparse()
                elif mode in ("sparse_rewards", "validate_false_sparse_rewards"):
                    rewards = rewards.to_sparse()
            if mode == "cpu_rewards" and rank == 1:
                rewards = rewards.cpu()
            if mode in ("reward_mismatch", "validate_false_reward_mismatch") and rank == 1:
                rewards = rewards + 1.0
            if mode == "bad_target" and rank == 1:
                active_idx = (data["mask"][:, start:end].reshape(-1)).nonzero(as_tuple=False)[0, 0]
                local_actions[active_idx] = REAL_VOCAB + 5
            vocab_tiles = None if (mode == "bad_num_vocab_tiles" and rank == 1) else NUM_VOCAB_TILES

            res = DistributedGRPOLossOp().apply(
                local_policy,
                local_actions,
                local_old,
                rewards,
                contract=contract,
                ref_local_logits=local_ref,
                cp_group=cp_group,
                num_vocab_tiles=vocab_tiles,
                validate=validate_flag,
            )
            res.loss.backward()
            assert local_policy.grad is not None
            payload.update(
                {
                    "ok": True,
                    "start": start,
                    "end": end,
                    "per_sequence_policy_bits": _bits(res.per_sequence_policy),
                    "per_sequence_kl_bits": _bits(res.per_sequence_kl),
                    "per_sequence_counts": res.per_sequence_active_tokens.cpu().tolist(),
                    "loss_bits": _scalar_bits(res.loss),
                    "policy_loss_bits": _scalar_bits(res.policy_loss),
                    "kl_bits": _scalar_bits(res.kl),
                    "grad_bits": _bits(
                        local_policy.grad.reshape(NUM_SEQUENCES, end - start, PADDED_VOCAB)
                    ),
                }
            )
        elif fn_name == "distributed_grpo_dp_bounds_mismatch":
            data = _global_sp_problem(device=device, dtype=torch.bfloat16)
            seq_bounds = ((0, 3), (3, NUM_SEQUENCES)) if rank == 0 else ((0, 2), (2, NUM_SEQUENCES))
            seq_start, seq_end = seq_bounds[rank]
            local_mask = tuple(
                bool(x) for x in data["mask"][seq_start:seq_end].reshape(-1).tolist()
            )
            logprob = LogprobContract(
                role=LogprobRole.TRAIN,
                dtype=LogprobDType.BF16,
                mask=MaskSpec(num_tokens=len(local_mask), active_mask=local_mask),
                sharding=ShardingSpec(
                    tp_rank=0,
                    tp_world_size=1,
                    cp_rank=0,
                    cp_world_size=1,
                    vocab_shard_bounds=((0, PADDED_VOCAB),),
                    real_vocab_size=REAL_VOCAB,
                    padded_vocab_size=PADDED_VOCAB,
                ),
                reduction=ReductionSpec(),
            )
            sharding = LossShardingSpec(
                dp_rank=rank,
                dp_world_size=2,
                cp_rank=0,
                cp_world_size=1,
                num_sequences=NUM_SEQUENCES,
                padded_seq_len=PADDED_SEQ_LEN,
                sequence_shard_bounds=seq_bounds,
                group_boundaries=GROUP_BOUNDARIES,
            )
            contract = GRPOLossContract(
                logprob=logprob,
                sharding=sharding,
                objective=ObjectiveSpec(beta=BETA),
                reduction=LossReductionSpec(),
            )
            local_policy = (
                data["policy"][seq_start:seq_end]
                .reshape(-1, PADDED_VOCAB)
                .clone()
                .requires_grad_(True)
            )
            local_ref = data["ref"][seq_start:seq_end].reshape(-1, PADDED_VOCAB).clone()
            local_actions = data["action_ids"][seq_start:seq_end].reshape(-1).clone()
            local_old = data["old_logps"][seq_start:seq_end].reshape(-1).clone()
            local_rewards = data["rewards"][seq_start:seq_end].clone()
            DistributedGRPOLossOp().apply(
                local_policy,
                local_actions,
                local_old,
                local_rewards,
                contract=contract,
                ref_local_logits=local_ref,
                dp_group=cp_group,
                num_vocab_tiles=NUM_VOCAB_TILES,
                validate=False,
            )
            payload["ok"] = True
        elif fn_name == "sp_masked_ops":
            token_bounds, pass_bounds, mask_mode = case_args
            gen = torch.Generator(device="cpu").manual_seed(91)
            full_val = torch.randn(
                NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen, dtype=torch.float32
            )
            if mask_mode == "full":
                full_mask = torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25
            elif mask_mode == "broadcast":
                full_mask = torch.rand(NUM_SEQUENCES, 1, generator=gen) > 0.25
            else:
                full_mask = None
            start, end = token_bounds[rank]
            local_val = full_val[:, start:end].clone().to(device).requires_grad_(True)
            if full_mask is None:
                local_mask = None
            elif mask_mode == "broadcast":
                local_mask = full_mask.clone().to(device)
            else:
                local_mask = full_mask[:, start:end].clone().to(device)
            bounds_arg = token_bounds if pass_bounds else None

            s = sp_masked_sum(
                local_val, local_mask, sp_group=cp_group, token_shard_bounds=bounds_arg, seq_dim=1
            )
            m = sp_masked_mean(
                local_val, local_mask, sp_group=cp_group, token_shard_bounds=bounds_arg, seq_dim=1
            )
            m.backward()
            payload.update(
                {
                    "ok": True,
                    "start": start,
                    "end": end,
                    "sum_bits": _scalar_bits(s),
                    "mean_bits": _scalar_bits(m),
                    "grad_bits": _bits(local_val.grad),
                }
            )
        elif fn_name == "sp_shared_weight_grad":
            token_bounds = case_args[0]
            hidden_dim = 8
            gen = torch.Generator(device="cpu").manual_seed(123)
            x_full = torch.randn(
                NUM_SEQUENCES, PADDED_SEQ_LEN, hidden_dim, generator=gen, dtype=torch.float32
            )
            w_init = torch.randn(hidden_dim, 1, generator=gen, dtype=torch.float32)
            full_mask = torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25
            start, end = token_bounds[rank]
            x_local = x_full[:, start:end, :].clone().to(device)
            w_local = w_init.clone().to(device).requires_grad_(True)
            vals_local = (x_local @ w_local).squeeze(-1)
            vals_local.retain_grad()
            local_mask = full_mask[:, start:end].clone().to(device)

            loss_local = sp_masked_mean(vals_local, local_mask, sp_group=cp_group, seq_dim=1)
            loss_local.backward()
            assert vals_local.grad is not None and w_local.grad is not None
            payload.update(
                {
                    "ok": True,
                    "start": start,
                    "end": end,
                    "mean_bits": _scalar_bits(loss_local),
                    "vals_grad_bits": _bits(vals_local.grad),
                    "w_grad": w_local.grad.detach().cpu().reshape(-1).tolist(),
                }
            )
        elif fn_name == "sp_bounds_mismatch":
            mode = case_args[0]
            local_val = torch.randn(NUM_SEQUENCES, 12, device=device, dtype=torch.float32)
            local_mask = None
            seq_dim = 1
            bounds_arg = None
            if mode == "width_mismatch":
                bounds_arg = ((0, 12), (12, 23))
            elif mode == "rank_disagree":
                bounds_arg = ((0, 12), (12, 24)) if rank == 0 else ((0, 7), (7, 24))
            elif mode == "bad_mask":
                local_mask = torch.ones(NUM_SEQUENCES, 11 if rank == 1 else 12, device=device)
            elif mode == "bad_seq_dim":
                seq_dim = 5 if rank == 1 else 1
            elif mode == "seq_dim_disagree":
                local_val = torch.randn(2, 2, device=device, dtype=torch.float32)
                seq_dim = 0 if rank == 0 else 1
            elif mode == "cpu_values" and rank == 1:
                local_val = local_val.cpu()
            elif mode == "sparse_coo" and rank == 1:
                local_val = torch.sparse_coo_tensor(
                    torch.tensor([[0], [0]], device=device),
                    torch.tensor([1.0], device=device),
                    (NUM_SEQUENCES, 12),
                )
            sp_masked_mean(
                local_val,
                local_mask,
                sp_group=cp_group,
                token_shard_bounds=bounds_arg,
                seq_dim=seq_dim,
            )
            payload["ok"] = True
        elif fn_name == "sp_mixed_mask_strided":
            is_strided = case_args[0]
            if is_strided:
                base = torch.tensor([[1e20, -1e20], [1.0, 1.0]], dtype=torch.float32, device=device)
                local_val = base.t()[:, rank : rank + 1]
                local_mask = None
            else:
                gen = torch.Generator(device="cpu").manual_seed(91)
                full_val = torch.randn(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen)
                full_mask = torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25
                start, end = ((0, 12), (12, 24))[rank]
                local_val = full_val[:, start:end].clone().to(device)
                local_mask = None if rank == 0 else full_mask[:, start:end].clone().to(device)
            m = sp_masked_mean(local_val, local_mask, sp_group=cp_group, seq_dim=1)
            payload.update({"ok": True, "mean_bits": _scalar_bits(m)})
        elif fn_name == "grpo_op_sp_failure":
            op_kind, mode = case_args
            data = _global_sp_problem(device=device, dtype=torch.bfloat16)
            if op_kind == "native":
                op = NativeGRPOLossOp()
            else:
                from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

                op = TritonGRPOLossOp()
            start, end = ((0, 12), (12, 24))[rank]
            local_policy = data["policy"][:, start:end, :].clone().requires_grad_(True)
            local_ref = data["ref"][:, start:end, :].clone()
            local_actions = data["action_ids"][:, start:end].clone()
            local_old = data["old_logps"][:, start:end].clone()
            local_mask = data["mask"][:, start:end].clone()
            boundaries = GROUP_BOUNDARIES
            if mode == "bad_action_id" and rank == 1:
                active_pos = local_mask.nonzero(as_tuple=False)[0]
                local_actions[active_pos[0], active_pos[1]] = REAL_VOCAB
            elif mode == "bad_old_logps_shape" and rank == 1:
                local_old = local_old[:, :-1]
            elif mode == "bad_group_bounds" and rank == 1:
                boundaries = (0, 2)
            elif mode == "different_groups" and rank == 1:
                boundaries = (0, 2, NUM_SEQUENCES)
            elif mode == "different_rewards" and rank == 1:
                data["rewards"] = data["rewards"] + 1.0
            if mode == "different_advantages":
                op.apply(
                    local_policy,
                    local_ref,
                    local_actions,
                    local_old,
                    data["rewards"] + rank,
                    local_mask,
                    sp_group=cp_group,
                )
                payload["ok"] = True
                return
            op.forward(
                local_policy,
                local_ref,
                local_actions,
                local_old,
                data["rewards"],
                local_mask,
                clip_eps=0.1 if mode == "different_clip" and rank == 1 else 0.2,
                beta=0.0 if mode == "different_beta" and rank == 1 else BETA,
                group_boundaries=boundaries,
                sp_group=cp_group,
            )
            payload["ok"] = True
        elif fn_name == "grpo_op_sp":
            op_kind, token_bounds, pass_bounds, dtype_name = case_args
            dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
            data = _global_sp_problem(device=device, dtype=dtype)
            if op_kind == "native":
                op = NativeGRPOLossOp()
            else:
                from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

                op = TritonGRPOLossOp()
            start, end = token_bounds[rank]
            local_policy = data["policy"][:, start:end, :].clone().requires_grad_(True)
            local_ref = data["ref"][:, start:end, :].clone()
            local_actions = data["action_ids"][:, start:end].clone()
            local_old = data["old_logps"][:, start:end].clone()
            local_mask = data["mask"][:, start:end].clone()
            bounds_arg = token_bounds if pass_bounds else None

            loss, pol_loss, kl = op.forward(
                local_policy,
                local_ref,
                local_actions,
                local_old,
                data["rewards"],
                local_mask,
                clip_eps=0.2,
                beta=BETA,
                group_boundaries=GROUP_BOUNDARIES,
                sp_group=cp_group,
                token_shard_bounds=bounds_arg,
            )
            loss.backward()
            assert local_policy.grad is not None
            payload.update(
                {
                    "ok": True,
                    "start": start,
                    "end": end,
                    "loss_bits": _scalar_bits(loss),
                    "policy_loss_bits": _scalar_bits(pol_loss),
                    "kl_bits": _scalar_bits(kl),
                    "grad_bits": _bits(local_policy.grad),
                }
            )
    except Exception as exc:
        payload["ok"] = False
        payload["error_type"] = type(exc).__name__
        payload["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
        result_queue.put(payload)


def _run_two_ranks(fn_name: str, case_args: tuple):
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    with tempfile.TemporaryDirectory(prefix="rlk_sp_nccl_") as tmpdir:
        init_method = f"file://{Path(tmpdir) / 'rendezvous'}"
        procs = [
            ctx.Process(
                target=_run_two_rank_worker,
                args=(rank, 2, init_method, result_queue, fn_name, case_args),
            )
            for rank in range(2)
        ]
        for proc in procs:
            proc.start()

        results = []
        for _ in range(2):
            try:
                results.append(result_queue.get(timeout=_SPAWN_TIMEOUT_S))
            except queue.Empty as exc:
                for proc in procs:
                    if proc.is_alive():
                        proc.kill()
                raise TimeoutError("2-GPU NCCL SP worker timed out") from exc
        for proc in procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.kill()
    results.sort(key=lambda item: item["rank"])
    return results


# --------------------------------------------------------------------------- #
# Real 2-GPU NCCL bitwise equivalence tests
# --------------------------------------------------------------------------- #
@_requires_gpus(2)
class TestDistributedGRPOLossCPBitwise:
    @pytest.mark.parametrize(
        "token_bounds",
        [
            pytest.param(((0, 12), (12, 24)), id="even"),
            pytest.param(((0, 7), (7, 24)), id="uneven"),
        ],
    )
    @pytest.mark.parametrize(
        "normalizer",
        [
            TokenNormalizer.GLOBAL_ACTIVE_TOKENS,
            TokenNormalizer.PER_SEQUENCE_THEN_MEAN,
            TokenNormalizer.FIXED_CONSTANT,
        ],
    )
    @pytest.mark.parametrize(
        "kl_estimator",
        [KLEstimator.K3_UNBIASED, KLEstimator.K1_LOG_RATIO],
    )
    def test_cp2_matches_cp1_bitwise(self, token_bounds, normalizer, kl_estimator):
        device = torch.device("cuda", 0)
        data = _global_sp_problem(device=device, dtype=torch.bfloat16)
        objective = ObjectiveSpec(beta=BETA, kl_estimator=kl_estimator)
        reduction = LossReductionSpec(
            token_normalizer=normalizer,
            fixed_normalizer_constant=(
                128 if normalizer is TokenNormalizer.FIXED_CONSTANT else None
            ),
        )
        cp1_contract = _build_cp_contract(
            cp_rank=0,
            cp_world_size=1,
            token_shard_bounds=((0, PADDED_SEQ_LEN),),
            active_mask_2d=data["mask"],
            objective=objective,
            reduction=reduction,
        )
        policy_full = data["policy"].reshape(-1, PADDED_VOCAB).clone().requires_grad_(True)
        base = DistributedGRPOLossOp().apply(
            policy_full,
            data["action_ids"].reshape(-1),
            data["old_logps"].reshape(-1),
            data["rewards"],
            contract=cp1_contract,
            ref_local_logits=data["ref"].reshape(-1, PADDED_VOCAB),
            num_vocab_tiles=NUM_VOCAB_TILES,
        )
        base.loss.backward()
        assert policy_full.grad is not None
        base_grad = policy_full.grad.reshape(NUM_SEQUENCES, PADDED_SEQ_LEN, PADDED_VOCAB)

        rank_results = _run_two_ranks(
            "distributed_grpo_cp",
            (token_bounds, normalizer, kl_estimator, "none"),
        )
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["per_sequence_counts"] == base.per_sequence_active_tokens.cpu().tolist()
            assert item["per_sequence_policy_bits"] == _bits(base.per_sequence_policy)
            assert item["per_sequence_kl_bits"] == _bits(base.per_sequence_kl)
            assert item["loss_bits"] == _scalar_bits(base.loss)
            assert item["policy_loss_bits"] == _scalar_bits(base.policy_loss)
            assert item["kl_bits"] == _scalar_bits(base.kl)
            start, end = item["start"], item["end"]
            assert item["grad_bits"] == _bits(base_grad[:, start:end, :])

    def test_cp_preflight_rejects_mismatched_rank(self):
        rank_results = _run_two_ranks(
            "distributed_grpo_cp",
            (
                ((0, 12), (12, 24)),
                TokenNormalizer.GLOBAL_ACTIVE_TOKENS,
                KLEstimator.K3_UNBIASED,
                "preflight",
            ),
        )
        assert all(not item.get("ok") for item in rank_results)
        assert any("CP axis" in item.get("error", "") for item in rank_results)

    def test_cp_preflight_rejects_unequal_rewards(self):
        rank_results = _run_two_ranks(
            "distributed_grpo_cp",
            (
                ((0, 12), (12, 24)),
                TokenNormalizer.GLOBAL_ACTIVE_TOKENS,
                KLEstimator.K3_UNBIASED,
                "reward_mismatch",
            ),
        )
        assert all(not item.get("ok") for item in rank_results)
        assert all("unequal rewards" in item.get("error", "") for item in rank_results)

    def test_cp_rejects_local_target_error_across_all_ranks(self):
        rank_results = _run_two_ranks(
            "distributed_grpo_cp",
            (
                ((0, 12), (12, 24)),
                TokenNormalizer.GLOBAL_ACTIVE_TOKENS,
                KLEstimator.K3_UNBIASED,
                "bad_target",
            ),
        )
        assert all(not item.get("ok") for item in rank_results)
        assert all("active target_ids" in item.get("error", "") for item in rank_results)

    @pytest.mark.parametrize(
        ("failure_mode", "expected_substr"),
        [
            ("cp_degree_mismatch", "cp_group world size"),
            ("ref_mismatch_beta0", "ref_local_logits presence"),
            ("cpu_old_logps", "old_logps device"),
            ("cpu_rewards", "rewards device"),
            ("validate_false_sparse_actions", "action_ids must be a dense"),
            ("sparse_old_logps", "old_logps must be a dense"),
            ("sparse_rewards", "rewards must be a dense"),
            ("validate_false_sparse_rewards", "rewards must be a dense"),
            ("validate_false_reward_mismatch", "unequal rewards"),
            ("validate_false_bad_dtype", "does not match the contract dtype"),
            ("bad_num_vocab_tiles", "num_vocab_tiles"),
            ("validate_mode_mismatch", "validate mode"),
            ("validate_false_token_bounds_mismatch", "unequal shard geometry"),
            ("validate_false_reduction_mismatch", "unequal shard geometry"),
            ("all_cpu_nccl", "NCCL CP collective requires CUDA policy_local_logits"),
            ("validate_false_all_cpu_nccl", "NCCL CP collective requires CUDA policy_local_logits"),
        ],
    )
    def test_cp_rejects_collective_contract_and_input_mismatches_without_hanging(
        self, failure_mode, expected_substr
    ):
        rank_results = _run_two_ranks(
            "distributed_grpo_cp",
            (
                ((0, 12), (12, 24)),
                TokenNormalizer.GLOBAL_ACTIVE_TOKENS,
                KLEstimator.K3_UNBIASED,
                failure_mode,
            ),
        )
        assert all(not item.get("ok") for item in rank_results)
        assert all(expected_substr in item.get("error", "") for item in rank_results)

    def test_dp_validate_false_rejects_sequence_bounds_mismatch(self):
        rank_results = _run_two_ranks("distributed_grpo_dp_bounds_mismatch", ())
        assert all(not item.get("ok") for item in rank_results)
        assert all("unequal shard geometry" in item.get("error", "") for item in rank_results)

    @pytest.mark.parametrize("mode", ["validate_false_ok", "cpu_action_ids_ok"])
    def test_cp2_positive_compat_modes_match_cp1_bitwise(self, mode):
        device = torch.device("cuda", 0)
        data = _global_sp_problem(device=device, dtype=torch.bfloat16)
        cp1_contract = _build_cp_contract(
            cp_rank=0,
            cp_world_size=1,
            token_shard_bounds=((0, PADDED_SEQ_LEN),),
            active_mask_2d=data["mask"],
        )
        policy_full = data["policy"].reshape(-1, PADDED_VOCAB).clone().requires_grad_(True)
        base = DistributedGRPOLossOp().apply(
            policy_full,
            data["action_ids"].reshape(-1),
            data["old_logps"].reshape(-1),
            data["rewards"],
            contract=cp1_contract,
            ref_local_logits=data["ref"].reshape(-1, PADDED_VOCAB),
            num_vocab_tiles=NUM_VOCAB_TILES,
            validate=(mode != "validate_false_ok"),
        )
        base.loss.backward()
        assert policy_full.grad is not None
        base_grad = policy_full.grad.reshape(NUM_SEQUENCES, PADDED_SEQ_LEN, PADDED_VOCAB)

        rank_results = _run_two_ranks(
            "distributed_grpo_cp",
            (
                ((0, 12), (12, 24)),
                TokenNormalizer.GLOBAL_ACTIVE_TOKENS,
                KLEstimator.K3_UNBIASED,
                mode,
            ),
        )
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["loss_bits"] == _scalar_bits(base.loss)
            assert item["policy_loss_bits"] == _scalar_bits(base.policy_loss)
            assert item["kl_bits"] == _scalar_bits(base.kl)
            start, end = item["start"], item["end"]
            assert item["grad_bits"] == _bits(base_grad[:, start:end, :])


@_requires_gpus(2)
class TestSPHelpersAndGRPOOpsBitwise:
    @pytest.mark.parametrize(
        ("token_bounds", "pass_bounds"),
        [
            pytest.param(((0, 12), (12, 24)), False, id="even-inferred"),
            pytest.param(((0, 7), (7, 24)), True, id="uneven-explicit"),
            pytest.param(((0, 7), (7, 24)), False, id="uneven-inferred"),
        ],
    )
    @pytest.mark.parametrize("mask_mode", ["full", "broadcast", "none"])
    def test_sp_masked_sum_and_mean_2gpu_bitwise(self, token_bounds, pass_bounds, mask_mode):
        device = torch.device("cuda", 0)
        gen = torch.Generator(device="cpu").manual_seed(91)
        full_val = (
            torch.randn(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen, dtype=torch.float32)
            .to(device)
            .requires_grad_(True)
        )
        if mask_mode == "full":
            full_mask = (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25).to(device)
            ref_mask = full_mask
        elif mask_mode == "broadcast":
            full_mask = (torch.rand(NUM_SEQUENCES, 1, generator=gen) > 0.25).to(device)
            ref_mask = full_mask.expand_as(full_val)
        else:
            full_mask = None
            ref_mask = None
        ref_sum = masked_sum(full_val, ref_mask)
        ref_mean = masked_mean(full_val, ref_mask)
        ref_mean.backward()
        assert full_val.grad is not None

        rank_results = _run_two_ranks("sp_masked_ops", (token_bounds, pass_bounds, mask_mode))
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["sum_bits"] == _scalar_bits(ref_sum)
            assert item["mean_bits"] == _scalar_bits(ref_mean)
            start, end = item["start"], item["end"]
            assert item["grad_bits"] == _bits(full_val.grad[:, start:end])

    def test_sp_shared_weight_grad_sum_contract_2gpu(self):
        token_bounds = ((0, 7), (7, 24))
        device = torch.device("cuda", 0)
        hidden_dim = 8
        gen = torch.Generator(device="cpu").manual_seed(123)
        x_full = torch.randn(
            NUM_SEQUENCES, PADDED_SEQ_LEN, hidden_dim, generator=gen, dtype=torch.float32
        ).to(device)
        w_ref = (
            torch.randn(hidden_dim, 1, generator=gen, dtype=torch.float32)
            .to(device)
            .requires_grad_(True)
        )
        full_mask = (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25).to(device)

        vals_ref = (x_full @ w_ref).squeeze(-1)
        vals_ref.retain_grad()
        loss_ref = masked_mean(vals_ref, full_mask)
        loss_ref.backward()
        assert vals_ref.grad is not None and w_ref.grad is not None

        rank_results = _run_two_ranks("sp_shared_weight_grad", (token_bounds,))
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["mean_bits"] == _scalar_bits(loss_ref)
            start, end = item["start"], item["end"]
            assert item["vals_grad_bits"] == _bits(vals_ref.grad[:, start:end])

        summed_w_grad = torch.tensor(rank_results[0]["w_grad"]) + torch.tensor(
            rank_results[1]["w_grad"]
        )
        assert torch.allclose(summed_w_grad, w_ref.grad.cpu().reshape(-1), atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize(
        ("mode", "expected_error_type"),
        [
            ("width_mismatch", "ValueError"),
            ("rank_disagree", "ValueError"),
            ("bad_mask", "ValueError"),
            ("bad_seq_dim", "ValueError"),
            ("seq_dim_disagree", "ValueError"),
            ("sparse_coo", ("RuntimeError", "NotImplementedError")),
            ("cpu_values", "ValueError"),
        ],
    )
    def test_sp_masked_mean_rejects_bounds_mismatch_collectively(self, mode, expected_error_type):
        rank_results = _run_two_ranks("sp_bounds_mismatch", (mode,))
        assert all(not item.get("ok") for item in rank_results)
        allowed = (
            (expected_error_type,) if isinstance(expected_error_type, str) else expected_error_type
        )
        assert all(item.get("error_type") in allowed for item in rank_results)
        if mode == "cpu_values":
            assert all(
                "NCCL SP reduction requires CUDA values" in item["error"] for item in rank_results
            )

    def test_sp_masked_mean_mixed_mask_none_2gpu_bitwise(self):
        device = torch.device("cuda", 0)
        gen = torch.Generator(device="cpu").manual_seed(91)
        full_val = torch.randn(
            NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen, dtype=torch.float32
        ).to(device)
        full_mask = (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25).to(device)
        expected_mask = torch.cat(
            [
                torch.ones(NUM_SEQUENCES, 12, dtype=torch.bool, device=device),
                full_mask[:, 12:24],
            ],
            dim=1,
        )
        ref_mean = sp_masked_mean(full_val, expected_mask, seq_dim=1)
        rank_results = _run_two_ranks("sp_mixed_mask_strided", (False,))
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["mean_bits"] == _scalar_bits(ref_mean)

    def test_sp_masked_mean_strided_2gpu_bitwise(self):
        device = torch.device("cuda", 0)
        base = torch.tensor([[1e20, -1e20], [1.0, 1.0]], dtype=torch.float32, device=device)
        ref_mean = sp_masked_mean(base.t().contiguous(), seq_dim=1)
        rank_results = _run_two_ranks("sp_mixed_mask_strided", (True,))
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["mean_bits"] == _scalar_bits(ref_mean)

    @pytest.mark.parametrize(
        ("op_kind", "mode", "expected_substr"),
        [
            ("native", "different_rewards", "SP ranks disagree on rewards"),
            ("native", "different_groups", "SP ranks disagree on rewards"),
            ("native", "different_advantages", "SP ranks disagree on sample_advantages"),
            ("native", "different_clip", "SP ranks disagree on sample_advantages"),
            ("triton", "different_beta", "SP ranks disagree on sample_advantages"),
            ("triton", "different_rewards", "SP ranks disagree on rewards"),
            ("native", "bad_action_id", "active (unmasked) positions"),
            ("native", "bad_old_logps_shape", "must match the size of tensor"),
            ("native", "bad_group_bounds", "group sizes sum to"),
            ("triton", "bad_old_logps_shape", "old_logps shape"),
            ("triton", "bad_group_bounds", "group_boundaries"),
        ],
    )
    def test_grpo_loss_ops_with_sp_group_reject_rank_local_errors_collectively(
        self, op_kind, mode, expected_substr
    ):
        if op_kind == "triton":
            pytest.importorskip("triton")
        rank_results = _run_two_ranks("grpo_op_sp_failure", (op_kind, mode))
        assert all(not item.get("ok") for item in rank_results)
        assert all(expected_substr in item.get("error", "") for item in rank_results)

    @pytest.mark.parametrize("op_kind", ["native", "triton"])
    @pytest.mark.parametrize(
        ("token_bounds", "pass_bounds"),
        [
            pytest.param(((0, 12), (12, 24)), False, id="even-inferred"),
            pytest.param(((0, 7), (7, 24)), True, id="uneven-explicit"),
            pytest.param(((0, 7), (7, 24)), False, id="uneven-inferred"),
        ],
    )
    @pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
    def test_grpo_loss_ops_with_sp_group_match_single_gpu_bitwise(
        self, op_kind, token_bounds, pass_bounds, dtype_name
    ):
        device = torch.device("cuda", 0)
        dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
        data = _global_sp_problem(device=device, dtype=dtype)
        if op_kind == "native":
            op = NativeGRPOLossOp()
        else:
            pytest.importorskip("triton")
            from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

            op = TritonGRPOLossOp()
        policy_full = data["policy"].clone().requires_grad_(True)

        base_loss, base_pol, base_kl = op.forward(
            policy_full,
            data["ref"],
            data["action_ids"],
            data["old_logps"],
            data["rewards"],
            data["mask"],
            clip_eps=0.2,
            beta=BETA,
            group_boundaries=GROUP_BOUNDARIES,
        )
        base_loss.backward()
        assert policy_full.grad is not None

        rank_results = _run_two_ranks(
            "grpo_op_sp", (op_kind, token_bounds, pass_bounds, dtype_name)
        )
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["loss_bits"] == _scalar_bits(base_loss)
            assert item["policy_loss_bits"] == _scalar_bits(base_pol)
            assert item["kl_bits"] == _scalar_bits(base_kl)
            start, end = item["start"], item["end"]
            assert item["grad_bits"] == _bits(policy_full.grad[:, start:end, :])
