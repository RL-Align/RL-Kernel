# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Issue #563 Task 49: Sampling policy and Ascend NPU dispatch."""

from __future__ import annotations

import math
import sys
import types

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
    sampling_keep_mask,
    vocab_parallel_sampling_keep_mask,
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
        logits = torch.randn(4, 32, generator=torch.Generator().manual_seed(101)).to(dtype=dtype)
        pol = SamplingPolicy(temperature=temperature)
        res = _ascend_cpu_op().apply_policy(logits, pol)
        scaled = logits.float() / temperature if temperature != 1.0 else logits.float()
        assert res.log_probs.dtype == torch.float32 and res.probs.dtype == torch.float32
        assert res.keep_mask.all()
        assert torch.allclose(res.log_probs, torch.log_softmax(scaled, -1), atol=1e-6, rtol=1e-6)
        assert torch.equal(res.log_probs, compute_policy_logprobs(logits, pol))
        assert torch.equal(res.probs, torch.exp(res.log_probs))

    def test_top_k_preserves_boundary_ties_like_vllm(self):
        logits = torch.tensor([[1.0, 2.0, 2.0, 2.0, 0.5], [-0.0, 0.0, 0.0, -1.0, -2.0]])
        res = _ascend_cpu_op().apply_policy(logits, SamplingPolicy(top_k=2))
        assert res.keep_mask.tolist() == [
            [False, True, True, True, False],
            [True, True, True, False, False],
        ]
        assert torch.equal(res.keep_mask, sampling_keep_mask(logits, top_k=2))
        t = 1.0 / 3.0
        assert torch.allclose(res.probs[0], torch.tensor([0.0, t, t, t, 0.0]), atol=1e-7)
        assert torch.allclose(res.probs[1], torch.tensor([t, t, t, 0.0, 0.0]), atol=1e-7)
        assert torch.isneginf(res.log_probs[~res.keep_mask]).all()

    def test_top_p_ascending_nucleus_and_min_keep(self):
        op, eq = _ascend_cpu_op(), torch.full((1, 4), 1.5)
        res = op.apply_policy(eq, SamplingPolicy(top_p=0.5))
        assert res.keep_mask.tolist() == [[False, False, True, True]]
        assert torch.equal(res.keep_mask, sampling_keep_mask(eq, top_p=0.5))
        assert torch.allclose(res.probs[0], torch.tensor([0.0, 0.0, 0.5, 0.5]), atol=1e-7)
        pk = torch.tensor([[3.0, 1.0, 0.0, -2.0]])
        assert op.apply_policy(pk, SamplingPolicy(top_p=0.01)).keep_mask.tolist() == [
            [True, False, False, False]
        ]
        assert op.apply_policy(
            pk, SamplingPolicy(top_p=0.01, min_tokens_to_keep=2)
        ).keep_mask.tolist() == [[True, True, False, False]]
        assert op.apply_policy(pk, SamplingPolicy(top_p=1.0)).keep_mask.all()

    def test_combined_temperature_top_k_and_top_p(self):
        logits = torch.tensor([[0.0, 4.0, 3.0, 2.0, 1.0]])
        res = _ascend_cpu_op().apply_policy(logits, SamplingPolicy(0.5, top_k=3, top_p=0.9))
        assert res.keep_mask.tolist() == [[False, True, True, False, False]]
        assert torch.equal(
            res.keep_mask, sampling_keep_mask(logits, temperature=0.5, top_k=3, top_p=0.9)
        )
        ni = float("-inf")
        exp = torch.log_softmax(torch.tensor([[ni, 8.0, 6.0, ni, ni]]), -1)
        assert torch.equal(res.log_probs, exp)

    def test_greedy_temperature_zero_and_top_k_one_contract(self):
        x, op = torch.tensor([[1.0, 3.0, 3.0, 2.0], [-5.0, -1.0, -1.0, -1.0]]), _ascend_cpu_op()
        gp = SamplingPolicy(temperature=0.0, top_p=0.5, top_k=3)
        g0 = op.sample_with_logprobs(x, gp, seed=7)
        assert g0.token_ids.tolist() == [1, 1]
        assert torch.equal(g0.token_ids, op.sample_with_logprobs(x, gp, seed=99).token_ids)
        assert g0.keep_mask.all()
        assert torch.equal(g0.keep_mask, sampling_keep_mask(x, temperature=0.0, top_p=0.5, top_k=3))
        assert torch.equal(
            g0.token_logprobs, compute_policy_logprobs(x, gp, token_ids=g0.token_ids)
        )
        tk1 = op.apply_policy(x, SamplingPolicy(temperature=0.7, top_k=1))
        assert tk1.keep_mask.tolist() == [[False, True, True, False], [False, True, True, True]]
        assert torch.equal(tk1.keep_mask, sampling_keep_mask(x, temperature=0.7, top_k=1))
        uk1 = op.sample_with_logprobs(
            torch.tensor([[1.0, 3.0, 2.0, 0.0]]), SamplingPolicy(temperature=0.7, top_k=1), seed=3
        )
        assert uk1.token_ids.tolist() == [1]
        assert torch.equal(uk1.token_logprobs, torch.zeros(1, dtype=torch.float32))

    def test_top_k_zero_disables_and_large_top_k_clamps(self):
        p_zero = SamplingPolicy(top_k=0)
        assert p_zero.top_k is None
        assert SamplingPolicy(top_p=1.0).top_p is None
        logits = torch.randn(2, 6)
        base = apply_sampling_policy(logits, SamplingPolicy(top_k=None)).log_probs
        assert torch.equal(base, apply_sampling_policy(logits, p_zero).log_probs)
        assert torch.equal(base, apply_sampling_policy(logits, SamplingPolicy(top_k=99)).log_probs)

    def test_shared_sampling_keep_mask_vllm_top_p_one_and_zero_host_sync(self, monkeypatch):
        # Raw sampling_keep_mask keeps vLLM apply_top_k_top_p semantics: top_p=1.0 drops
        # zero-probability tokens (cumulative <= 0), whereas SamplingPolicy normalizes top_p=1.0.
        underflow = torch.tensor([[0.0, -1000.0, -2.0]])
        assert sampling_keep_mask(underflow, top_p=1.0).tolist() == [[True, False, True]]
        assert apply_sampling_policy(underflow, SamplingPolicy(top_p=1.0)).keep_mask.all()

        # No-valid_mask fast path must perform zero .item() host syncs on rollout/TP paths.
        logits = torch.randn(4, 32, generator=torch.Generator().manual_seed(7))
        p = torch.linspace(0.8, 1.0, 4)
        k = torch.full((4,), 16, dtype=torch.long)
        monkeypatch.setattr(
            torch.Tensor,
            "item",
            lambda _self: (_ for _ in ()).throw(AssertionError("unexpected .item() host sync")),
        )
        m1 = sampling_keep_mask(logits, temperature=0.7, top_k=k, top_p=p)
        m2 = sampling_keep_mask(logits, temperature=0.0, top_k=4, top_p=0.9)
        m3 = vocab_parallel_sampling_keep_mask(
            logits, real_vocab_size=24, temperature=0.7, top_k=8, top_p=0.9
        )
        assert m1.shape == (4, 32) and m2.shape == (4, 32) and m3.shape == (4, 32)


def _independent_fp64_reference(
    logits: torch.Tensor, policy: SamplingPolicy
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference using raw torch ops and FP64 log_softmax (no policy helpers)."""
    scaled = logits.detach().float()
    if not policy.is_greedy and policy.temperature != 1.0:
        scaled = scaled / policy.temperature
    keep = torch.isfinite(scaled)
    if not policy.is_greedy and (policy.top_k is not None or policy.top_p is not None):
        vals, idx = scaled.sort(dim=-1, descending=False, stable=True)
        n = vals.size(-1)
        if policy.top_k is not None:
            k = min(max(policy.top_k, policy.min_tokens_to_keep), n)
            vals = vals.masked_fill(vals < vals[:, n - k : n - k + 1], float("-inf"))
        if policy.top_p is not None:
            cdf = torch.softmax(vals, dim=-1).cumsum(dim=-1)
            rem = cdf <= (1.0 - policy.top_p)
            rem[:, -min(policy.min_tokens_to_keep, n) :] = False
            vals = vals.masked_fill(rem, float("-inf"))
        keep = torch.zeros_like(keep).scatter_(1, idx, torch.isfinite(vals))
    masked64 = scaled.double().masked_fill(~keep, float("-inf"))
    return keep, torch.log_softmax(masked64, dim=-1).float()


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
        r_out = _ascend_cpu_op().sample_with_logprobs(logits, policy=policy, seed=77)

        # Verify against independent raw-torch / FP64 reference (distinct code path).
        ref_keep, ref_lp = _independent_fp64_reference(logits, policy)
        assert torch.equal(r_out.keep_mask, ref_keep)
        assert torch.allclose(r_out.log_probs[ref_keep], ref_lp[ref_keep], atol=1e-6, rtol=1e-6)
        assert torch.isneginf(r_out.log_probs[~ref_keep]).all()
        assert ref_keep.gather(-1, r_out.token_ids.unsqueeze(-1)).all()
        ref_sel = ref_lp.gather(-1, r_out.token_ids.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(r_out.token_logprobs, ref_sel, atol=1e-6, rtol=1e-6)

        # Verify trainer recomputation parity & autograd flow.
        tl = logits.clone().detach().requires_grad_(True)
        snap = tl.detach().clone()
        re_sel = compute_policy_logprobs(tl, policy=policy, token_ids=r_out.token_ids)
        assert torch.equal(r_out.token_logprobs, re_sel)
        assert torch.equal(r_out.log_probs, compute_policy_logprobs(tl, policy))
        assert torch.equal(r_out.probs, compute_policy_probs(tl, policy))
        assert torch.equal(tl.detach(), snap)
        re_sel.sum().backward()
        assert tl.grad is not None and torch.isfinite(tl.grad).all()
        assert (tl.grad[~r_out.keep_mask] == 0).all()


class TestDeterminismAndInvariance:
    def test_fixed_generator_and_seed_repeatability(self):
        logits, op = torch.zeros(8, 32), _ascend_cpu_op()
        pol = SamplingPolicy(temperature=0.9, top_k=16, top_p=0.9)
        g1, g2 = torch.Generator().manual_seed(12345), torch.Generator().manual_seed(12345)
        og1 = op.sample_with_logprobs(logits, policy=pol, generator=g1)
        og2 = op.sample_with_logprobs(logits, policy=pol, generator=g2)
        assert torch.equal(og1.token_ids, og2.token_ids)
        assert torch.equal(og1.token_logprobs, og2.token_logprobs)
        os1 = op.sample_with_logprobs(logits, policy=pol, seed=99)
        os2 = op.sample_with_logprobs(logits, policy=pol, seed=99)
        os3 = op.sample_with_logprobs(logits, policy=pol, seed=100)
        assert torch.equal(os1.token_ids, os2.token_ids)
        assert not torch.equal(os1.token_ids, os3.token_ids)

    def test_generator_and_seed_do_not_corrupt_global_rng(self):
        logits, op = torch.randn(4, 24), _ascend_cpu_op()
        pol = SamplingPolicy(temperature=0.8, top_k=10, top_p=0.9)
        torch.manual_seed(555)
        st = torch.get_rng_state()
        oa = op.sample_with_logprobs(logits, pol, seed=42)
        assert torch.equal(torch.get_rng_state(), st)
        ob = op.sample_with_logprobs(logits, pol, generator=torch.Generator().manual_seed(42))
        assert torch.equal(torch.get_rng_state(), st) and torch.equal(oa.token_ids, ob.token_ids)
        _ = torch.randn(100)
        assert torch.equal(oa.token_ids, op.sample_with_logprobs(logits, pol, seed=42).token_ids)

    def test_batch_order_and_batch_size_invariance(self):
        logits = torch.randn(6, 64, generator=torch.Generator().manual_seed(777))
        pol, op = SamplingPolicy(temperature=0.75, top_k=20, top_p=0.9), _ascend_cpu_op()
        seeds = [10, 20, 30, 40, 50, 60]
        batched = op.sample_with_logprobs(logits, policy=pol, seed=seeds)
        perm = [4, 1, 5, 0, 3, 2]
        permuted = op.sample_with_logprobs(logits[perm], policy=pol, seed=[seeds[i] for i in perm])
        single = op.sample_with_logprobs(logits[3:4], policy=pol, seed=[seeds[3]])
        for attr in ("keep_mask", "log_probs", "probs", "token_ids", "token_logprobs"):
            assert torch.equal(getattr(permuted, attr), getattr(batched, attr)[perm])
            assert torch.equal(getattr(single, attr)[0], getattr(batched, attr)[3])

    def test_vocab_padding_invariance_even_with_nonfinite_padding(self):
        rv, pv = 73, 128
        real = torch.randn(5, rv, generator=torch.Generator().manual_seed(888))
        pad = torch.full((5, pv), float("nan"))
        pad[:, :rv], pad[:, rv], pad[:, rv + 1] = real, float("inf"), 1e9
        vmask = torch.arange(pv) < rv
        pol, op = SamplingPolicy(temperature=0.8, top_k=16, top_p=0.92), _ascend_cpu_op()
        or_ = op.sample_with_logprobs(real, policy=pol, seed=314)
        op_ = op.sample_with_logprobs(pad, policy=pol, valid_mask=vmask, seed=314)
        assert torch.equal(op_.keep_mask[:, :rv], or_.keep_mask) and not op_.keep_mask[:, rv:].any()
        assert torch.equal(op_.log_probs[:, :rv], or_.log_probs)
        assert torch.isneginf(op_.log_probs[:, rv:]).all()
        assert torch.equal(op_.probs[:, :rv], or_.probs) and (op_.probs[:, rv:] == 0.0).all()
        assert torch.equal(op_.token_ids, or_.token_ids)
        assert torch.equal(op_.token_logprobs, or_.token_logprobs)

    @pytest.mark.parametrize(
        ("kwargs", "expected_mask"),
        [
            ({"top_k": 2}, [[True, True, True, True]]),
            ({"top_p": 0.5}, [[False, False, True, True]]),
        ],
    )
    def test_cross_entrypoint_parity_tied_zeros_vllm_and_tp(
        self, monkeypatch, kwargs, expected_mask
    ):
        from collections import namedtuple
        from dataclasses import dataclass
        from types import SimpleNamespace

        import rl_engine.integrations.engines.rollout.vllm.operators as vllm_ops

        logits = torch.zeros(1, 4, dtype=torch.float32)
        policy = SamplingPolicy(**kwargs)
        pres = apply_sampling_policy(logits, policy)
        k_old = sampling_keep_mask(logits, **kwargs)
        k_tp = vocab_parallel_sampling_keep_mask(logits, real_vocab_size=4, **kwargs)
        a_out = _ascend_cpu_op().sample_with_logprobs(logits, policy=policy, seed=11)
        s_out = sample_tokens(
            logits, policy=policy, seed=11, strict=True, registry=KernelRegistry()
        )
        old_lp = logits.masked_fill(~k_old, float("-inf")).log_softmax(-1)

        assert pres.keep_mask.tolist() == expected_mask
        for mask in (k_old, k_tp, a_out.keep_mask, s_out.keep_mask):
            assert torch.equal(mask, pres.keep_mask)
        for lp in (
            pres.log_probs,
            compute_policy_logprobs(logits, policy),
            a_out.log_probs,
            s_out.log_probs,
        ):
            assert torch.equal(lp, old_lp)

        monkeypatch.setattr(vllm_ops, "_require_logp_accelerator", lambda *_: "cuda")
        monkeypatch.setattr(torch.version, "hip", None)
        ctx = SimpleNamespace(
            hidden=torch.zeros(1, 2),
            lm_head_weight=torch.zeros(4, 2),
            tp_group=None,
            vocab_start_index=0,
            global_vocab_size=4,
            real_vocab_size=4,
        )
        monkeypatch.setattr(vllm_ops, "take_rollout_linear_logp_context", lambda: ctx)
        picked = int(s_out.token_ids.item())
        cap: dict[str, torch.Tensor] = {}

        class _Wrapper:
            backend_id = "test"
            provenance = {
                "deterministic_linear_logp": True,
                "actual_backend": "test",
                "strict_entrypoint": "sm90_deterministic_top_p_logp_from_local_logits_tp",
            }

            def from_local_logits(self, loc, ids, **_kw):
                cap["mask"] = torch.isfinite(loc)
                cap["lp"] = loc.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                return cap["lp"]

        @dataclass
        class _Res:
            sampled_token_ids: torch.Tensor
            logprobs_tensors: object

        monkeypatch.setattr(vllm_ops, "LinearLogpWrapper", _Wrapper)
        meta = SimpleNamespace(
            temperature=1.0, top_k=kwargs.get("top_k"), top_p=kwargs.get("top_p"), all_random=False
        )
        tid = torch.tensor([[picked]])
        lp_t = namedtuple("LP", "logprob_token_ids logprobs")(tid, torch.zeros(1, 1))
        op = vllm_ops.VllmLogpOperator(
            lambda *_a, **_kw: _Res(tid, lp_t), worker_sampler=True, strict_linear_logp=True
        )
        out_vllm = op(SimpleNamespace(), logits.clone(), meta)
        assert torch.equal(cap["mask"], pres.keep_mask)
        assert torch.equal(cap["lp"], s_out.token_logprobs)
        assert torch.equal(out_vllm.logprobs_tensors.logprobs[:, 0], s_out.token_logprobs)

    def test_cross_entrypoint_parity_nonuniform_ties_and_per_row_params(self):
        logits = torch.tensor(
            [[0.0, 1.0, 1.0, 2.0, -1.0], [1.0, 2.0, 2.0, 2.0, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5]]
        )
        temps = torch.tensor([0.7, 1.2, 0.0])
        ks, ps = torch.tensor([2, 2, 1]), torch.tensor([0.85, 0.6, 0.5])
        batched = sampling_keep_mask(logits, temperature=temps, top_k=ks, top_p=ps)
        for r in range(3):
            kw = dict(temperature=float(temps[r]), top_k=int(ks[r]), top_p=float(ps[r]))
            res = apply_sampling_policy(logits[r : r + 1], SamplingPolicy(**kw))
            tp_mask = vocab_parallel_sampling_keep_mask(logits[r : r + 1], real_vocab_size=5, **kw)
            assert torch.equal(batched[r : r + 1], res.keep_mask)
            assert torch.equal(tp_mask, res.keep_mask)

    @pytest.mark.parametrize("pad_val", [0.0, float("nan")])
    @pytest.mark.parametrize(
        "policy",
        [
            SamplingPolicy(temperature=1.0, top_k=0, top_p=1.0),
            SamplingPolicy(temperature=0.8, top_k=2, top_p=0.9),
        ],
    )
    def test_codex_padding_invariance_default_and_active_policy(self, pad_val, policy):
        # Exact Codex counterexample: seed=743, 3x3 (incl. 4th batch) + 1/5/61 padding.
        gen = torch.Generator(device="cpu").manual_seed(743)
        for _ in range(8):
            x = torch.randn((3, 3), generator=gen) * 3.0
            base = apply_sampling_policy(x, policy)
            for pad in (1, 5, 61):
                fill = torch.full((3, pad), pad_val)
                rt = apply_sampling_policy(
                    torch.cat([x, fill], dim=1), policy, valid_mask=torch.arange(3 + pad) < 3
                )
                assert torch.equal(rt.keep_mask[:, :3], base.keep_mask)
                assert not rt.keep_mask[:, 3:].any()
                assert torch.equal(rt.log_probs[:, :3], base.log_probs)
                assert torch.equal(rt.probs[:, :3], base.probs)
                assert torch.isneginf(rt.log_probs[:, 3:]).all()

                rh = apply_sampling_policy(
                    torch.cat([fill, x], dim=1), policy, valid_mask=torch.arange(3 + pad) >= pad
                )
                assert torch.equal(rh.log_probs[:, pad:], base.log_probs)
                assert torch.equal(rh.keep_mask[:, pad:], base.keep_mask)

    @pytest.mark.parametrize("real_vocab", [128, 1000, 4096])
    @pytest.mark.parametrize("pad_val", [0.0, float("nan")])
    def test_large_vocab_and_2d_padding_invariance_with_autograd(self, real_vocab, pad_val):
        gen = torch.Generator(device="cpu").manual_seed(743 + real_vocab)
        x = torch.randn((2, real_vocab), generator=gen)
        base = apply_sampling_policy(x)
        pad = 37
        y = torch.cat([x, torch.full((2, pad), pad_val)], dim=1).requires_grad_(True)
        res = apply_sampling_policy(y, valid_mask=torch.arange(real_vocab + pad) < real_vocab)
        assert torch.equal(res.log_probs[:, :real_vocab], base.log_probs)
        assert torch.equal(res.probs[:, :real_vocab], base.probs)
        res.log_probs[:, :real_vocab].sum().backward()
        assert y.grad is not None and torch.isfinite(y.grad).all()
        assert (y.grad[:, real_vocab:] == 0.0).all()

    def test_heterogeneous_2d_valid_mask_padding_invariance(self):
        gen = torch.Generator(device="cpu").manual_seed(909)
        r0 = torch.randn((1, 3), generator=gen) * 3.0
        r1 = torch.randn((1, 5), generator=gen) * 3.0
        b0, b1 = apply_sampling_policy(r0), apply_sampling_policy(r1)
        padded, mask = torch.full((2, 8), float("nan")), torch.zeros((2, 8), dtype=torch.bool)
        padded[0, [1, 3, 6]], mask[0, [1, 3, 6]] = r0[0], True
        padded[1, [0, 2, 4, 5, 7]], mask[1, [0, 2, 4, 5, 7]] = r1[0], True
        res = apply_sampling_policy(padded, valid_mask=mask)
        assert torch.equal(res.log_probs[0, [1, 3, 6]], b0.log_probs[0])
        assert torch.equal(res.log_probs[1, [0, 2, 4, 5, 7]], b1.log_probs[0])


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
        op, ok = _ascend_cpu_op(), torch.randn(2, 4)
        cases = [
            (ValueError, "rank 2", (torch.randn(8),), {}),
            (ValueError, "rank 2", (torch.randn(2, 3, 8),), {}),
            (TypeError, "dtype", (torch.randint(0, 10, (2, 8)),), {}),
            (TypeError, "dtype", (torch.randn(2, 8, dtype=torch.float64),), {}),
            (ValueError, "vocab", (torch.empty((2, 0)),), {}),
            (ValueError, "at least one valid token", (ok,), {"valid_mask": torch.zeros(2, 4) > 0}),
            (ValueError, "not both", (ok,), {"policy": SamplingPolicy(0.7), "temperature": 0.9}),
            (ValueError, "generator or seed", (ok,), {"generator": torch.Generator(), "seed": 1}),
            (TypeError, "bool", (ok,), {"seed": True}),
            (ValueError, "deterministic=True", (ok,), {"deterministic": False}),
        ]
        for exc, match, args, kwargs in cases:
            with pytest.raises(exc, match=match):
                op.sample(*args, **kwargs)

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

    def test_sampling_keep_mask_validates_valid_mask_before_all_fast_path(self):
        logits = torch.randn(2, 4)
        for bad_shape in (
            torch.ones(5, dtype=torch.bool),
            torch.ones(3, 4, dtype=torch.bool),
            torch.ones(1, 4, dtype=torch.bool),
        ):
            with pytest.raises(ValueError, match="mismatches logits"):
                sampling_keep_mask(logits, top_k=2, top_p=0.9, valid_mask=bad_shape)

        with pytest.raises(ValueError, match="at least one valid token"):
            sampling_keep_mask(logits, top_k=2, valid_mask=torch.zeros(4, dtype=torch.bool))

        partial_empty = torch.tensor([[True, False, True, False], [False, False, False, False]])
        with pytest.raises(ValueError, match="at least one valid token"):
            sampling_keep_mask(logits, top_k=2, top_p=0.9, valid_mask=partial_empty)

        with pytest.raises(TypeError, match="bool torch.Tensor"):
            sampling_keep_mask(logits, valid_mask=torch.ones(4, dtype=torch.int64))


class TestRegistryAndDispatcherRouting:
    @pytest.mark.parametrize(
        ("platform", "expected_id", "expected_cls"),
        [
            ("npu", "ascend.sampling.deterministic.v1", DeterministicSamplingAscendOp),
            ("cuda", "pytorch.sampling.deterministic.v1", PyTorchDeterministicSamplingOp),
            ("rocm", "pytorch.sampling.deterministic.v1", PyTorchDeterministicSamplingOp),
            ("cpu", "pytorch.sampling.deterministic.v1", PyTorchDeterministicSamplingOp),
        ],
    )
    def test_registry_records_traceable_selection_per_platform(
        self, platform, expected_id, expected_cls
    ):
        reg = KernelRegistry()
        d = dispatch_sampling_op(platform=platform, strict=True, registry=reg)
        assert isinstance(d.op, expected_cls) and d.capability.backend_id == expected_id
        p = d.provenance
        assert p["actual_backend"] == expected_id and p["platform"] == platform
        assert p["deterministic"] is True and p["fallback"] is False
        assert p["tie_breaking_rule"] == TIE_BREAKING_RULE
        assert tuple(p["transform_rules"]) == TRANSFORM_RULES
        last = reg.last_sampling_provenance(platform=platform)
        assert last is not None and last["actual_backend"] == expected_id
        assert len(reg.sampling_dispatch_history) == 1

    def test_semantic_catalog_registers_ascend_and_pytorch_sampling(self):
        asc = kernel_registry.semantic.backend_descriptor(
            "sampling", "ascend.sampling.deterministic.v1"
        )
        assert asc is not None and "npu" in asc.supported_devices
        props = asc.determinism_or_alignment_properties
        assert props["deterministic"] is True and props["tie_breaking_rule"] == TIE_BREAKING_RULE
        pt = kernel_registry.semantic.backend_descriptor(
            "sampling", "pytorch.sampling.deterministic.v1"
        )
        assert pt is not None and {"cpu", "cuda", "rocm", "npu"}.issubset(pt.supported_devices)

    def test_strict_mode_forbids_silent_fallback_on_npu(self, monkeypatch):
        reg = KernelRegistry()
        orig = reg._load_backend
        fail = lambda b: None if b is OpBackend.ASCEND_DETERMINISTIC_SAMPLING else orig(b)  # noqa: E731
        monkeypatch.setattr(reg, "_load_backend", fail)
        monkeypatch.setenv("RL_KERNEL_MODE", "strict")
        with pytest.raises(RuntimeError, match="Strict sampling dispatch"):
            reg.get_sampling_op(platform="npu")
        reg2 = KernelRegistry()
        monkeypatch.setattr(reg2, "_load_backend", fail)
        fb = reg2.get_sampling_op(platform="npu", strict=False)
        assert isinstance(fb.op, PyTorchDeterministicSamplingOp)
        assert fb.provenance["fallback"] is True
        assert any("ASCEND_DETERMINISTIC_SAMPLING" in r for r in fb.provenance["prior_rejections"])

    def test_cross_platform_explicit_backend_request_fails_closed(self):
        with pytest.raises(RuntimeError, match="No sampling backend supports"):
            KernelRegistry().get_sampling_op(
                platform="cpu", requested_backend="ascend.sampling.deterministic.v1", strict=True
            )

    def test_mocked_npu_device_context_selects_ascend_sampler_backend(self, monkeypatch):
        monkeypatch.setattr(device_ctx, "device_type", "npu")
        monkeypatch.setattr(device_ctx, "is_rocm", False)
        s = SamplerBackend(registry=KernelRegistry(), strict=True)
        assert s.platform == "npu" and s.backend == constants.BackendLib.NATIVE.value
        assert isinstance(s.dispatch_result.op, DeterministicSamplingAscendOp)
        assert s.dispatch_result.capability.implementation_kind == "reference"
        assert s.provenance["actual_backend"] == "ascend.sampling.deterministic.v1"
        assert s.provenance["backend_lib"] == constants.BackendLib.NATIVE.value
        assert s.provenance["platform"] == "npu"
        assert s.provenance["tie_breaking_rule"] == TIE_BREAKING_RULE

    def test_shared_sample_tokens_and_sampler_backend_cpu_parity(self):
        reg, logits = KernelRegistry(), torch.randn(4, 32)
        pol = SamplingPolicy(temperature=0.8, top_k=10, top_p=0.9)
        out = sample_tokens(logits, policy=pol, seed=21, strict=True, registry=reg)
        sampler = SamplerBackend(device="cpu", strict=True, registry=reg)
        sout = sampler.sample_with_logprobs(logits, policy=pol, seed=21)
        recomp = sampler.compute_policy_logprobs(logits, policy=pol, token_ids=out.token_ids)
        assert out.provenance["actual_backend"] == "pytorch.sampling.deterministic.v1"
        assert out.provenance["platform"] == "cpu"
        assert torch.equal(out.token_ids, sout.token_ids)
        assert torch.equal(out.token_logprobs, recomp)
        assert math.isfinite(float(out.token_logprobs.sum().item()))

    def test_default_device_npu_sampler_fails_closed_on_cpu_logits_without_mutation(
        self, monkeypatch
    ):
        monkeypatch.setattr(device_ctx, "device_type", "npu")
        monkeypatch.setattr(device_ctx, "is_rocm", False)
        cpu_logits = torch.randn(2, 8)
        for strict in (True, False):
            sampler = SamplerBackend(strict=strict, registry=KernelRegistry())
            orig_dispatch, orig_prov = sampler.dispatch_result, sampler.provenance
            for fn in (
                lambda s=sampler: s.sample(cpu_logits, seed=0),
                lambda s=sampler: s.sample_with_logprobs(cpu_logits, seed=0),
                lambda s=sampler: s.apply_policy(cpu_logits),
            ):
                with pytest.raises(RuntimeError, match="requires NPU tensors"):
                    fn()
            assert sampler.dispatch_result is orig_dispatch
            assert sampler.platform == "npu"
            assert sampler.backend == constants.BackendLib.NATIVE.value
            assert sampler.provenance == orig_prov

    def test_accelerator_mismatch_fails_closed_and_nonstrict_cpu_redispatch_is_stateless(
        self, monkeypatch
    ):
        cpu_logits = torch.randn(2, 8)
        cuda_sampler = SamplerBackend(device="cuda", strict=True, registry=KernelRegistry())
        with pytest.raises(RuntimeError, match="requires CUDA tensors"):
            cuda_sampler.sample(cpu_logits, seed=0)

        reg = KernelRegistry()
        monkeypatch.setattr(device_ctx, "device_type", "cpu")
        monkeypatch.setattr(device_ctx, "is_rocm", False)
        cpu_sampler = SamplerBackend(strict=False, registry=reg)
        orig_dispatch = cpu_sampler.dispatch_result
        monkeypatch.setattr(
            reg, "_platform_for_device", lambda dev: "cuda" if dev is not None else "cpu"
        )
        out = cpu_sampler.sample_with_logprobs(cpu_logits, seed=5)
        assert out.provenance["platform"] == "cuda"
        assert out.provenance["actual_backend"] == "pytorch.sampling.deterministic.v1"
        assert out.provenance["backend_lib"] == constants.BackendLib.NATIVE.value
        assert cpu_sampler.dispatch_result is orig_dispatch
        assert cpu_sampler.provenance["platform"] == "cpu"

    def test_cuda_auto_uses_flashinfer_while_explicit_or_strict_bypasses_it(self, monkeypatch):
        logits = torch.randn(3, 12, generator=torch.Generator().manual_seed(49))

        # Case 1: default CUDA auto (non-strict) selects FlashInfer and invokes it when installed.
        calls: list[str] = []
        fi, fi_s = types.ModuleType("flashinfer"), types.ModuleType("flashinfer.sampling")
        fi_s.top_k_renorm_probs = lambda probs, _k: (calls.append("top_k"), probs)[1]
        fi_s.top_p_sampling_from_probs = lambda probs, _p, deterministic=True: (
            calls.append("top_p"),
            torch.zeros(probs.shape[0], dtype=torch.long),
        )[1]
        fi.sampling = fi_s
        monkeypatch.setitem(sys.modules, "flashinfer", fi)
        monkeypatch.setitem(sys.modules, "flashinfer.sampling", fi_s)

        for req in ("auto", None):
            calls.clear()
            auto_s = SamplerBackend(
                device="cuda", requested_backend=req, strict=False, registry=KernelRegistry()
            )
            assert auto_s.backend == constants.BackendLib.FLASHINFER.value
            toks = auto_s.sample(logits, top_k=4, top_p=0.9, temperature=0.8)
            assert toks.shape == (3,) and calls == ["top_k", "top_p"]

        # Case 2: explicit pytorch backend (strict or non-strict) and strict auto bypass FlashInfer
        # and still enforce validate_sampling_logits.
        fi_s.top_k_renorm_probs = lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("flashinfer must not run")
        )
        fi_s.top_p_sampling_from_probs = fi_s.top_k_renorm_probs
        for req, strict in (
            ("pytorch.sampling.deterministic.v1", False),
            ("pytorch.sampling.deterministic.v1", True),
            ("auto", True),
        ):
            reg = KernelRegistry()
            sampler = SamplerBackend(
                device="cuda", requested_backend=req, strict=strict, registry=reg
            )
            assert sampler.backend == constants.BackendLib.NATIVE.value
            assert sampler.dispatch_result.capability.backend_id == (
                "pytorch.sampling.deterministic.v1"
            )
            monkeypatch.setattr(reg, "_platform_for_device", lambda _dev: "cuda")
            assert sampler.sample(logits, top_k=4, top_p=0.9, temperature=0.8).shape == (3,)
            bad = logits.clone()
            bad[0, 0] = float("nan")
            with pytest.raises(ValueError, match="non-finite"):
                sampler.sample(bad, top_p=0.9, temperature=0.8)

        # Case 3: flashinfer absent -> strict CUDA sampler still succeeds via registry pytorch op.
        monkeypatch.setitem(sys.modules, "flashinfer", None)
        monkeypatch.setitem(sys.modules, "flashinfer.sampling", None)
        reg3 = KernelRegistry()
        sampler3 = SamplerBackend(
            device="cuda",
            requested_backend="pytorch.sampling.deterministic.v1",
            strict=True,
            registry=reg3,
        )
        monkeypatch.setattr(reg3, "_platform_for_device", lambda _dev: "cuda")
        assert sampler3.sample(logits, top_p=0.9, temperature=0.8).shape == (3,)

    def test_sampling_dispatch_history_is_bounded_deque(self):
        reg = KernelRegistry()
        cap = reg.SAMPLING_DISPATCH_HISTORY_MAXLEN
        assert cap == 1024
        for i in range(cap + 50):
            reg.get_sampling_op(platform="cpu" if i % 2 == 0 else "cuda", strict=True)
        reg.get_sampling_op(platform="npu", strict=True)
        hist = reg.sampling_dispatch_history
        assert isinstance(hist, tuple) and len(hist) == cap
        assert reg.last_sampling_provenance()["platform"] == "npu"
        assert hist[-1]["platform"] == "npu"


@requires_npu
class TestAscendLiveNPU:
    def test_live_npu_dispatch_determinism_and_training_parity(self):
        logits = torch.randn(
            4, 64, generator=torch.Generator().manual_seed(49), dtype=torch.bfloat16
        ).to("npu")
        pol = SamplingPolicy(temperature=0.7, top_k=16, top_p=0.9)
        oa = sample_tokens(logits, policy=pol, seed=42, strict=True)
        ob = sample_tokens(logits, policy=pol, seed=42, strict=True)
        recomp = compute_policy_logprobs(logits, policy=pol, token_ids=oa.token_ids)
        assert oa.provenance["actual_backend"] == "ascend.sampling.deterministic.v1"
        assert oa.provenance["platform"] == "npu" and oa.token_ids.device.type == "npu"
        assert torch.equal(oa.token_ids, ob.token_ids)
        assert torch.equal(oa.token_logprobs, recomp)
