# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Issue #563 Task 49: Sampling policy and Ascend NPU dispatch."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.backends.ascend.sampling import DeterministicSamplingAscendOp
from rl_engine.backends.cpu.sampling import PyTorchDeterministicSamplingOp
from rl_engine.ops.sampling import (
    TIE_BREAKING_RULE,
    TRANSFORM_RULES,
    SamplerBackend,
    SamplingPolicy,
    apply_sampling_policy,
    compute_policy_logprobs,
    compute_policy_probs,
    dispatch_sampling_op,
    sample_tokens,
)
from rl_engine.platforms.constants import constants
from rl_engine.platforms.device import device_ctx
from rl_engine.runtime.registry import KernelRegistry, OpBackend, kernel_registry


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


requires_npu = pytest.mark.skipif(
    not _npu_available(),
    reason="requires Huawei Ascend NPU with torch_npu installed",
)


def _ascend_cpu_op() -> DeterministicSamplingAscendOp:
    return DeterministicSamplingAscendOp(require_npu=False)


class TestSamplingPolicyTransforms:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
    def test_temperature_scaling_matches_fp32_log_softmax(self, dtype, temperature):
        gen = torch.Generator(device="cpu").manual_seed(101)
        logits = torch.randn(4, 32, generator=gen).to(dtype=dtype)
        result = _ascend_cpu_op().apply_policy(logits, SamplingPolicy(temperature=temperature))

        scaled = logits.float() / temperature if temperature != 1.0 else logits.float()
        expected_lp = torch.log_softmax(scaled, dim=-1)
        assert result.log_probs.dtype == torch.float32
        assert result.probs.dtype == torch.float32
        assert result.keep_mask.all()
        assert torch.equal(result.log_probs, expected_lp)
        assert torch.equal(result.probs, torch.exp(expected_lp))

    def test_top_k_ascending_token_id_tie_breaking(self):
        # Tokens 1, 2, 3 tied at 2.0 -> top_k=2 keeps {1, 2}; -0.0/0.0 tied -> keeps {0, 1}.
        logits = torch.tensor(
            [[1.0, 2.0, 2.0, 2.0, 0.5], [-0.0, 0.0, 0.0, -1.0, -2.0]], dtype=torch.float32
        )
        result = _ascend_cpu_op().apply_policy(logits, SamplingPolicy(top_k=2))
        assert result.keep_mask.tolist() == [
            [False, True, True, False, False],
            [True, True, False, False, False],
        ]
        assert torch.allclose(result.probs[0], torch.tensor([0.0, 0.5, 0.5, 0.0, 0.0]), atol=1e-7)
        assert torch.allclose(result.probs[1], torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]), atol=1e-7)
        assert torch.isneginf(result.log_probs[~result.keep_mask]).all()

    def test_top_p_ascending_token_id_tie_breaking_and_min_keep(self):
        op = _ascend_cpu_op()
        # Equal logits (0.25 each): top_p=0.5 keeps lowest IDs {0, 1}.
        res_half = op.apply_policy(torch.full((1, 4), 1.5), SamplingPolicy(top_p=0.5))
        assert res_half.keep_mask.tolist() == [[True, True, False, False]]
        assert torch.allclose(res_half.probs[0], torch.tensor([0.5, 0.5, 0.0, 0.0]), atol=1e-7)

        peaked = torch.tensor([[3.0, 1.0, 0.0, -2.0]])
        assert op.apply_policy(peaked, SamplingPolicy(top_p=0.01)).keep_mask.tolist() == [
            [True, False, False, False]
        ]
        assert op.apply_policy(
            peaked, SamplingPolicy(top_p=0.01, min_tokens_to_keep=2)
        ).keep_mask.tolist() == [[True, True, False, False]]
        assert op.apply_policy(peaked, SamplingPolicy(top_p=1.0)).keep_mask.all()

    def test_combined_temperature_top_k_and_top_p(self):
        logits = torch.tensor([[0.0, 4.0, 3.0, 2.0, 1.0]])
        res = _ascend_cpu_op().apply_policy(
            logits, SamplingPolicy(temperature=0.5, top_k=3, top_p=0.9)
        )
        # Scaled: [0, 8, 6, 4, 2] -> top_k=3 keeps {1, 2, 3} -> top_p=0.9 keeps {1, 2}.
        assert res.keep_mask.tolist() == [[False, True, True, False, False]]
        expected_lp = torch.log_softmax(
            torch.tensor([[float("-inf"), 8.0, 6.0, float("-inf"), float("-inf")]]), dim=-1
        )
        assert torch.equal(res.log_probs, expected_lp)

    def test_greedy_temperature_zero_and_top_k_one_match_with_tie_break(self):
        logits = torch.tensor([[1.0, 3.0, 3.0, 2.0], [-5.0, -1.0, -1.0, -1.0]])
        op = _ascend_cpu_op()
        greedy_t0 = op.sample_with_logprobs(
            logits, SamplingPolicy(temperature=0.0, top_p=0.5, top_k=3)
        )
        greedy_k1 = op.sample_with_logprobs(logits, SamplingPolicy(temperature=0.7, top_k=1))
        assert greedy_t0.token_ids.tolist() == [1, 1]
        assert torch.equal(greedy_t0.token_ids, greedy_k1.token_ids)
        assert torch.equal(greedy_t0.token_logprobs, torch.zeros(2, dtype=torch.float32))
        assert torch.equal(greedy_t0.log_probs, greedy_k1.log_probs)
        assert torch.equal(greedy_t0.probs, greedy_k1.probs)
        assert torch.equal(greedy_t0.keep_mask, greedy_k1.keep_mask)

    def test_top_k_zero_disables_and_large_top_k_clamps(self):
        p_zero = SamplingPolicy(top_k=0)
        assert p_zero.top_k is None
        logits = torch.randn(2, 6)
        base = apply_sampling_policy(logits, SamplingPolicy(top_k=None)).log_probs
        assert torch.equal(base, apply_sampling_policy(logits, p_zero).log_probs)
        assert torch.equal(base, apply_sampling_policy(logits, SamplingPolicy(top_k=99)).log_probs)


class TestRolloutTrainingBitwiseParity:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize(
        "policy",
        [
            SamplingPolicy(temperature=1.0),
            SamplingPolicy(temperature=0.7),
            SamplingPolicy(temperature=1.2, top_k=8),
            SamplingPolicy(temperature=0.8, top_p=0.85),
            SamplingPolicy(temperature=0.6, top_k=12, top_p=0.9),
            SamplingPolicy(temperature=0.0),
            SamplingPolicy(temperature=0.9, top_k=1),
        ],
    )
    def test_zero_bit_mismatch_between_rollout_and_training_recompute(self, dtype, policy):
        gen = torch.Generator(device="cpu").manual_seed(2026)
        logits = torch.randn(6, 48, generator=gen).to(dtype=dtype)

        rollout_out = _ascend_cpu_op().sample_with_logprobs(logits, policy=policy, seed=77)
        cpu_out = PyTorchDeterministicSamplingOp().sample_with_logprobs(
            logits, policy=policy, seed=77
        )
        assert torch.equal(rollout_out.token_ids, cpu_out.token_ids)
        assert torch.equal(rollout_out.token_logprobs, cpu_out.token_logprobs)
        assert torch.equal(rollout_out.log_probs, cpu_out.log_probs)
        assert torch.equal(rollout_out.probs, cpu_out.probs)

        train_logits = logits.clone().detach().requires_grad_(True)
        snapshot = train_logits.detach().clone()
        recomputed_sel = compute_policy_logprobs(
            train_logits, policy=policy, token_ids=rollout_out.token_ids
        )
        assert torch.equal(rollout_out.token_logprobs, recomputed_sel)
        assert torch.equal(rollout_out.log_probs, compute_policy_logprobs(train_logits, policy))
        assert torch.equal(rollout_out.probs, compute_policy_probs(train_logits, policy))
        assert torch.equal(train_logits.detach(), snapshot)

        recomputed_sel.sum().backward()
        assert train_logits.grad is not None
        assert torch.isfinite(train_logits.grad).all()
        assert (train_logits.grad[~rollout_out.keep_mask] == 0).all()


class TestDeterminismAndInvariance:
    def test_fixed_generator_and_seed_repeatability(self):
        logits = torch.zeros(8, 32)
        op = _ascend_cpu_op()
        policy = SamplingPolicy(temperature=0.9, top_k=16, top_p=0.9)

        g1 = torch.Generator(device="cpu").manual_seed(12345)
        g2 = torch.Generator(device="cpu").manual_seed(12345)
        out_g1 = op.sample_with_logprobs(logits, policy=policy, generator=g1)
        out_g2 = op.sample_with_logprobs(logits, policy=policy, generator=g2)
        assert torch.equal(out_g1.token_ids, out_g2.token_ids)
        assert torch.equal(out_g1.token_logprobs, out_g2.token_logprobs)

        out_s1 = op.sample_with_logprobs(logits, policy=policy, seed=99)
        out_s2 = op.sample_with_logprobs(logits, policy=policy, seed=99)
        out_s3 = op.sample_with_logprobs(logits, policy=policy, seed=100)
        assert torch.equal(out_s1.token_ids, out_s2.token_ids)
        assert not torch.equal(out_s1.token_ids, out_s3.token_ids)

    def test_generator_and_seed_do_not_corrupt_global_rng(self):
        logits = torch.randn(4, 24)
        op = _ascend_cpu_op()
        policy = SamplingPolicy(temperature=0.8, top_k=10, top_p=0.9)

        torch.manual_seed(555)
        state_before = torch.get_rng_state()
        out_a = op.sample_with_logprobs(logits, policy=policy, seed=42)
        assert torch.equal(torch.get_rng_state(), state_before)

        gen = torch.Generator(device="cpu").manual_seed(42)
        out_b = op.sample_with_logprobs(logits, policy=policy, generator=gen)
        assert torch.equal(torch.get_rng_state(), state_before)
        assert torch.equal(out_a.token_ids, out_b.token_ids)

        _ = torch.randn(100)
        assert torch.equal(
            out_a.token_ids, op.sample_with_logprobs(logits, policy=policy, seed=42).token_ids
        )

    def test_batch_order_and_batch_size_invariance(self):
        gen = torch.Generator(device="cpu").manual_seed(777)
        logits = torch.randn(6, 64, generator=gen)
        policy = SamplingPolicy(temperature=0.75, top_k=20, top_p=0.9)
        op = _ascend_cpu_op()
        row_seeds = [10, 20, 30, 40, 50, 60]

        batched = op.sample_with_logprobs(logits, policy=policy, seed=row_seeds)
        perm = [4, 1, 5, 0, 3, 2]
        permuted = op.sample_with_logprobs(
            logits[perm], policy=policy, seed=[row_seeds[i] for i in perm]
        )
        assert torch.equal(permuted.keep_mask, batched.keep_mask[perm])
        assert torch.equal(permuted.log_probs, batched.log_probs[perm])
        assert torch.equal(permuted.probs, batched.probs[perm])
        assert torch.equal(permuted.token_ids, batched.token_ids[perm])
        assert torch.equal(permuted.token_logprobs, batched.token_logprobs[perm])

        single = op.sample_with_logprobs(logits[3:4], policy=policy, seed=[row_seeds[3]])
        assert torch.equal(single.keep_mask[0], batched.keep_mask[3])
        assert torch.equal(single.log_probs[0], batched.log_probs[3])
        assert torch.equal(single.token_ids[0], batched.token_ids[3])
        assert torch.equal(single.token_logprobs[0], batched.token_logprobs[3])

    def test_vocab_padding_invariance_even_with_nonfinite_padding(self):
        gen = torch.Generator(device="cpu").manual_seed(888)
        real_vocab, padded_vocab = 73, 128
        real_logits = torch.randn(5, real_vocab, generator=gen)
        padded_logits = torch.full((5, padded_vocab), float("nan"))
        padded_logits[:, :real_vocab] = real_logits
        padded_logits[:, real_vocab] = float("inf")
        padded_logits[:, real_vocab + 1] = 1e9

        valid_mask = torch.zeros(padded_vocab, dtype=torch.bool)
        valid_mask[:real_vocab] = True
        policy = SamplingPolicy(temperature=0.8, top_k=16, top_p=0.92)
        op = _ascend_cpu_op()

        out_real = op.sample_with_logprobs(real_logits, policy=policy, seed=314)
        out_pad = op.sample_with_logprobs(
            padded_logits, policy=policy, valid_mask=valid_mask, seed=314
        )
        assert torch.equal(out_pad.keep_mask[:, :real_vocab], out_real.keep_mask)
        assert not out_pad.keep_mask[:, real_vocab:].any()
        assert torch.equal(out_pad.log_probs[:, :real_vocab], out_real.log_probs)
        assert torch.isneginf(out_pad.log_probs[:, real_vocab:]).all()
        assert torch.equal(out_pad.probs[:, :real_vocab], out_real.probs)
        assert (out_pad.probs[:, real_vocab:] == 0.0).all()
        assert torch.equal(out_pad.token_ids, out_real.token_ids)
        assert torch.equal(out_pad.token_logprobs, out_real.token_logprobs)


class TestFailClosedValidation:
    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_nonfinite_unmasked_logits(self, bad_val):
        logits = torch.zeros(2, 8)
        logits[1, 3] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            _ascend_cpu_op().sample(logits, seed=1)

    def test_rejects_temperature_overflow_to_inf(self):
        with pytest.raises(ValueError, match="non-finite"):
            apply_sampling_policy(torch.tensor([[1e38, 0.0]]), SamplingPolicy(temperature=1e-4))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"temperature": v} for v in (-0.5, float("nan"), float("inf"), True, False)
        ]
        + [{"top_k": v} for v in (-1, 2.5, True, False)]
        + [{"top_p": v} for v in (0.0, -0.1, 1.01, float("nan"), float("inf"), True, False)]
        + [{"min_tokens_to_keep": v} for v in (0, -2, True)],
    )
    def test_rejects_invalid_policy_parameters(self, kwargs):
        with pytest.raises((ValueError, TypeError)):
            SamplingPolicy(**kwargs)

    def test_rejects_wrong_rank_dtype_empty_vocab_and_bad_args(self):
        op = _ascend_cpu_op()
        with pytest.raises(ValueError, match="rank 2"):
            op.sample(torch.randn(8))
        with pytest.raises(ValueError, match="rank 2"):
            op.sample(torch.randn(2, 3, 8))
        with pytest.raises(TypeError, match="dtype"):
            op.sample(torch.randint(0, 10, (2, 8)))
        with pytest.raises(TypeError, match="dtype"):
            op.sample(torch.randn(2, 8, dtype=torch.float64))
        with pytest.raises(ValueError, match="vocab"):
            op.sample(torch.empty((2, 0)))
        with pytest.raises(ValueError, match="at least one valid token"):
            op.sample(torch.randn(2, 4), valid_mask=torch.zeros(2, 4, dtype=torch.bool))
        with pytest.raises(ValueError, match="not both"):
            op.sample(torch.randn(2, 4), policy=SamplingPolicy(temperature=0.7), temperature=0.9)
        with pytest.raises(ValueError, match="generator or seed"):
            op.sample(torch.randn(2, 4), generator=torch.Generator().manual_seed(1), seed=1)
        with pytest.raises(TypeError, match="bool"):
            op.sample(torch.randn(2, 4), seed=True)
        with pytest.raises(ValueError, match="deterministic=True"):
            op.sample(torch.randn(2, 4), deterministic=False)

    def test_empty_batch_handled_cleanly_while_preserving_validation(self):
        op = _ascend_cpu_op()
        empty = torch.empty((0, 16), dtype=torch.bfloat16)
        policy = SamplingPolicy(temperature=0.7, top_k=5, top_p=0.9)

        out = op.sample_with_logprobs(empty, policy=policy, seed=7)
        assert out.token_ids.shape == (0,) and out.token_ids.dtype == torch.long
        assert out.token_logprobs.shape == (0,) and out.token_logprobs.dtype == torch.float32
        assert out.log_probs.shape == (0, 16) and out.probs.shape == (0, 16)
        assert out.keep_mask.shape == (0, 16)

        recomputed = compute_policy_logprobs(
            empty, policy=policy, token_ids=torch.empty((0,), dtype=torch.long)
        )
        assert recomputed.shape == (0,) and recomputed.dtype == torch.float32
        with pytest.raises(ValueError, match="top_k"):
            op.sample(empty, top_k=-3)

    def test_ascend_op_fails_closed_on_wrong_device(self):
        cpu_logits = torch.randn(2, 8)
        with pytest.raises(RuntimeError, match="requires NPU tensors"):
            DeterministicSamplingAscendOp().sample(cpu_logits, seed=0)

        sampler = SamplerBackend(
            device="npu",
            requested_backend="ascend.sampling.deterministic.v1",
            strict=True,
            registry=KernelRegistry(),
        )
        with pytest.raises(RuntimeError, match="requires NPU tensors"):
            sampler.sample(cpu_logits, seed=0)


class TestRegistryAndDispatcherRouting:
    @pytest.mark.parametrize(
        ("platform", "expected_backend_id", "expected_cls"),
        [
            ("npu", "ascend.sampling.deterministic.v1", DeterministicSamplingAscendOp),
            ("cuda", "pytorch.sampling.deterministic.v1", PyTorchDeterministicSamplingOp),
            ("rocm", "pytorch.sampling.deterministic.v1", PyTorchDeterministicSamplingOp),
            ("cpu", "pytorch.sampling.deterministic.v1", PyTorchDeterministicSamplingOp),
        ],
    )
    def test_registry_records_traceable_selection_per_platform(
        self, platform, expected_backend_id, expected_cls
    ):
        registry = KernelRegistry()
        dispatch = dispatch_sampling_op(platform=platform, strict=True, registry=registry)
        assert isinstance(dispatch.op, expected_cls)
        assert dispatch.capability.backend_id == expected_backend_id
        assert dispatch.provenance["actual_backend"] == expected_backend_id
        assert dispatch.provenance["platform"] == platform
        assert dispatch.provenance["deterministic"] is True
        assert dispatch.provenance["tie_breaking_rule"] == TIE_BREAKING_RULE
        assert tuple(dispatch.provenance["transform_rules"]) == TRANSFORM_RULES
        assert dispatch.provenance["fallback"] is False

        last = registry.last_sampling_provenance(platform=platform)
        assert last is not None and last["actual_backend"] == expected_backend_id
        assert len(registry.sampling_dispatch_history) == 1

    def test_semantic_catalog_registers_ascend_and_pytorch_sampling(self):
        ascend_desc = kernel_registry.semantic.backend_descriptor(
            "sampling", "ascend.sampling.deterministic.v1"
        )
        assert ascend_desc is not None and "npu" in ascend_desc.supported_devices
        assert ascend_desc.determinism_or_alignment_properties["deterministic"] is True
        assert (
            ascend_desc.determinism_or_alignment_properties["tie_breaking_rule"]
            == TIE_BREAKING_RULE
        )

        pytorch_desc = kernel_registry.semantic.backend_descriptor(
            "sampling", "pytorch.sampling.deterministic.v1"
        )
        assert pytorch_desc is not None
        assert {"cpu", "cuda", "rocm", "npu"}.issubset(pytorch_desc.supported_devices)

    def test_strict_mode_forbids_silent_fallback_on_npu(self, monkeypatch):
        registry = KernelRegistry()
        original_load = registry._load_backend

        def fail_ascend(backend):
            return None if backend is OpBackend.ASCEND_DETERMINISTIC_SAMPLING else original_load(
                backend
            )

        monkeypatch.setattr(registry, "_load_backend", fail_ascend)
        monkeypatch.setenv("RL_KERNEL_MODE", "strict")
        with pytest.raises(RuntimeError, match="Strict sampling dispatch"):
            registry.get_sampling_op(platform="npu")

        registry_nonstrict = KernelRegistry()
        monkeypatch.setattr(registry_nonstrict, "_load_backend", fail_ascend)
        fallback = registry_nonstrict.get_sampling_op(platform="npu", strict=False)
        assert isinstance(fallback.op, PyTorchDeterministicSamplingOp)
        assert fallback.provenance["fallback"] is True
        assert any(
            "ASCEND_DETERMINISTIC_SAMPLING" in r for r in fallback.provenance["prior_rejections"]
        )

    def test_cross_platform_explicit_backend_request_fails_closed(self):
        with pytest.raises(RuntimeError, match="No sampling backend supports"):
            KernelRegistry().get_sampling_op(
                platform="cpu",
                requested_backend="ascend.sampling.deterministic.v1",
                strict=True,
            )

    def test_mocked_npu_device_context_selects_ascend_sampler_backend(self, monkeypatch):
        monkeypatch.setattr(device_ctx, "device_type", "npu")
        monkeypatch.setattr(device_ctx, "is_rocm", False)
        sampler = SamplerBackend(registry=KernelRegistry(), strict=True)
        assert sampler.platform == "npu"
        assert sampler.backend == constants.BackendLib.CANN.value
        assert isinstance(sampler.dispatch_result.op, DeterministicSamplingAscendOp)
        assert sampler.provenance["actual_backend"] == "ascend.sampling.deterministic.v1"
        assert sampler.provenance["platform"] == "npu"
        assert sampler.provenance["tie_breaking_rule"] == TIE_BREAKING_RULE

    def test_shared_sample_tokens_and_sampler_backend_cpu_parity(self):
        registry = KernelRegistry()
        logits = torch.randn(4, 32)
        policy = SamplingPolicy(temperature=0.8, top_k=10, top_p=0.9)

        out = sample_tokens(logits, policy=policy, seed=21, strict=True, registry=registry)
        sampler = SamplerBackend(device="cpu", strict=True, registry=registry)
        sampler_out = sampler.sample_with_logprobs(logits, policy=policy, seed=21)
        recomputed = sampler.compute_policy_logprobs(
            logits, policy=policy, token_ids=out.token_ids
        )
        assert out.provenance["actual_backend"] == "pytorch.sampling.deterministic.v1"
        assert out.provenance["platform"] == "cpu"
        assert torch.equal(out.token_ids, sampler_out.token_ids)
        assert torch.equal(out.token_logprobs, recomputed)
        assert math.isfinite(float(out.token_logprobs.sum().item()))


@requires_npu
class TestAscendLiveNPU:
    def test_live_npu_dispatch_determinism_and_training_parity(self):
        gen = torch.Generator(device="cpu").manual_seed(49)
        logits = torch.randn(4, 64, generator=gen, dtype=torch.bfloat16).to("npu")
        policy = SamplingPolicy(temperature=0.7, top_k=16, top_p=0.9)

        out_a = sample_tokens(logits, policy=policy, seed=42, strict=True)
        out_b = sample_tokens(logits, policy=policy, seed=42, strict=True)
        recomputed = compute_policy_logprobs(logits, policy=policy, token_ids=out_a.token_ids)
        assert out_a.provenance["actual_backend"] == "ascend.sampling.deterministic.v1"
        assert out_a.provenance["platform"] == "npu"
        assert out_a.token_ids.device.type == "npu"
        assert torch.equal(out_a.token_ids, out_b.token_ids)
        assert torch.equal(out_a.token_logprobs, recomputed)
