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

from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp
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
    LossReductionSpec,
    LossShardingSpec,
    ObjectiveSpec,
    TokenNormalizer,
)
from rl_engine.reference.definitions import (
    masked_mean,
    masked_sum,
    sp_masked_mean,
    sp_masked_sum,
)
from rl_engine.reference.loss.distributed_grpo_loss import DistributedGRPOLossOp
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
            token_bounds, normalizer, kl_estimator, mismatch = case_args
            data = _global_sp_problem(device=device, dtype=torch.bfloat16)
            objective = ObjectiveSpec(beta=BETA, kl_estimator=kl_estimator)
            if mismatch and rank == 1:
                objective = ObjectiveSpec(beta=BETA * 2.0, kl_estimator=kl_estimator)
            reduction = LossReductionSpec(
                token_normalizer=normalizer,
                fixed_normalizer_constant=(
                    128 if normalizer is TokenNormalizer.FIXED_CONSTANT else None
                ),
            )
            contract = _build_cp_contract(
                cp_rank=rank,
                cp_world_size=2,
                token_shard_bounds=token_bounds,
                active_mask_2d=data["mask"],
                objective=objective,
                reduction=reduction,
            )
            start, end = token_bounds[rank]
            local_policy = (
                data["policy"][:, start:end, :]
                .reshape(-1, PADDED_VOCAB)
                .clone()
                .requires_grad_(True)
            )
            local_ref = data["ref"][:, start:end, :].reshape(-1, PADDED_VOCAB).clone()
            local_actions = data["action_ids"][:, start:end].reshape(-1).clone()
            local_old = data["old_logps"][:, start:end].reshape(-1).clone()

            res = DistributedGRPOLossOp().apply(
                local_policy,
                local_actions,
                local_old,
                data["rewards"],
                contract=contract,
                ref_local_logits=local_ref,
                cp_group=cp_group,
                num_vocab_tiles=NUM_VOCAB_TILES,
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
        elif fn_name == "sp_masked_ops":
            token_bounds, use_mask = case_args
            gen = torch.Generator(device="cpu").manual_seed(91)
            full_val = torch.randn(
                NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen, dtype=torch.float32
            )
            full_mask = (
                (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25)
                if use_mask
                else None
            )
            start, end = token_bounds[rank]
            local_val = full_val[:, start:end].clone().to(device).requires_grad_(True)
            local_mask = (
                full_mask[:, start:end].clone().to(device) if full_mask is not None else None
            )
            bounds_arg = None if token_bounds == ((0, 12), (12, 24)) else token_bounds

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
        elif fn_name == "grpo_op_sp":
            op_kind, token_bounds, dtype_name = case_args
            dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
            data = _global_sp_problem(device=device, dtype=dtype)
            op = NativeGRPOLossOp() if op_kind == "native" else TritonGRPOLossOp()
            start, end = token_bounds[rank]
            local_policy = data["policy"][:, start:end, :].clone().requires_grad_(True)
            local_ref = data["ref"][:, start:end, :].clone()
            local_actions = data["action_ids"][:, start:end].clone()
            local_old = data["old_logps"][:, start:end].clone()
            local_mask = data["mask"][:, start:end].clone()
            bounds_arg = None if token_bounds == ((0, 12), (12, 24)) else token_bounds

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
            (token_bounds, normalizer, kl_estimator, False),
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
                True,
            ),
        )
        assert all(not item.get("ok") for item in rank_results)
        assert any("CP axis" in item.get("error", "") for item in rank_results)


@_requires_gpus(2)
class TestSPHelpersAndGRPOOpsBitwise:
    @pytest.mark.parametrize(
        "token_bounds",
        [
            pytest.param(((0, 12), (12, 24)), id="even"),
            pytest.param(((0, 7), (7, 24)), id="uneven"),
        ],
    )
    @pytest.mark.parametrize("use_mask", [True, False])
    def test_sp_masked_sum_and_mean_2gpu_bitwise(self, token_bounds, use_mask):
        device = torch.device("cuda", 0)
        gen = torch.Generator(device="cpu").manual_seed(91)
        full_val = (
            torch.randn(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen, dtype=torch.float32)
            .to(device)
            .requires_grad_(True)
        )
        full_mask = (
            (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25).to(device)
            if use_mask
            else None
        )
        ref_sum = masked_sum(full_val, full_mask)
        ref_mean = masked_mean(full_val, full_mask)
        ref_mean.backward()
        assert full_val.grad is not None

        rank_results = _run_two_ranks("sp_masked_ops", (token_bounds, use_mask))
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["sum_bits"] == _scalar_bits(ref_sum)
            assert item["mean_bits"] == _scalar_bits(ref_mean)
            start, end = item["start"], item["end"]
            assert item["grad_bits"] == _bits(full_val.grad[:, start:end])

    @pytest.mark.parametrize("op_kind", ["native", "triton"])
    @pytest.mark.parametrize(
        "token_bounds",
        [
            pytest.param(((0, 12), (12, 24)), id="even"),
            pytest.param(((0, 7), (7, 24)), id="uneven"),
        ],
    )
    @pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
    def test_grpo_loss_ops_with_sp_group_match_single_gpu_bitwise(
        self, op_kind, token_bounds, dtype_name
    ):
        device = torch.device("cuda", 0)
        dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
        data = _global_sp_problem(device=device, dtype=dtype)
        op = NativeGRPOLossOp() if op_kind == "native" else TritonGRPOLossOp()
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

        rank_results = _run_two_ranks("grpo_op_sp", (op_kind, token_bounds, dtype_name))
        for item in rank_results:
            assert item["ok"], item.get("error")
            assert item["loss_bits"] == _scalar_bits(base_loss)
            assert item["policy_loss_bits"] == _scalar_bits(base_pol)
            assert item["kl_bits"] == _scalar_bits(base_kl)
            start, end = item["start"], item["end"]
            assert item["grad_bits"] == _bits(policy_full.grad[:, start:end, :])
